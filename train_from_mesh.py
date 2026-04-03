import os
import numpy as np
import torch
from random import randint
from gaussiansplatting.utils.loss_utils import l1_loss, ssim
from gaussiansplatting.gaussian_renderer import render
import sys
from threestudio.utils.perceptual import PerceptualLoss

# from gaussiansplatting.scene import Scene, GaussianModel
from gaussiansplatting.scene.vanilla_gaussian_model import GaussianModel as Vanilla_GaussianModel
from gaussiansplatting.scene.gaussian_model import GaussianModel

from gaussiansplatting.utils.general_utils import safe_state
import uuid
from tqdm import tqdm, trange
from gaussiansplatting.utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from gaussiansplatting.arguments import ModelParams, PipelineParams, OptimizationParams
from gaussiansplatting.utils.graphics_utils import BasicPointCloud
from mediapy import write_image

from threestudio.utils.render import render_multiview_images_from_mesh
from threestudio.utils.mesh import load_mesh_as_pcd_trimesh
from omegaconf import OmegaConf
from threestudio.models.prompt_processors.stable_diffusion_prompt_processor import StableDiffusionPromptProcessor
# === 引入 transformers 库 ===
from transformers import pipeline
import torchvision.transforms.functional as TF

def replace_filename(path, new_filename):
    dir_name = os.path.dirname(path)
    new_path = os.path.join(dir_name, new_filename)
    return new_path


def get_scene_radius(c2ws, scale: float = 1.1):
    camera_centers = c2ws[..., :3, 3]
    camera_centers = np.linalg.norm(
        camera_centers - np.mean(camera_centers, axis=0, keepdims=True), axis=-1
    )
    return np.max(camera_centers) * scale


def training(
        dataset,
        opt,
        pipe,
        den_percent,
        prompt,
        per_editing_step,
        coarse_iteration,
        coarse_path,
        save_path,
        hori_cams,
        cams,
        gt_images,
        mesh_file,
        camera_extent,
        args
):
    # poses = None
    # cams = []
    # gt_images = []
    val_dir = replace_filename(save_path, "val")
    os.makedirs(val_dir, exist_ok=True)
    gt_images = torch.from_numpy(gt_images)
    gt_images = gt_images.moveaxis(-1, 1)

    opt.position_lr_init = 0
    opt.position_lr_final = 0
    opt.scaling_lr = 0
    opt.rotation_lr = 0
    opt.opacity_lr = 0
    opt.feature_lr = 0.00625

    background = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")
    gaussians = GaussianModel(3, 1, 1, 1.5)

    xyz, color = load_mesh_as_pcd_trimesh(mesh_file, 200000)
    pcd = BasicPointCloud(xyz, color, None)

    gaussians.create_from_pcd(pcd, camera_extent)
    # scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)

    prompt_processor = StableDiffusionPromptProcessor(
        {
            "pretrained_model_name_or_path": "runwayml/stable-diffusion-v1-5",
            "prompt": prompt,
        }
    )
    prompt_utils = prompt_processor()
    prompt_processor_1024 = StableDiffusionPromptProcessor(
        {
            "pretrained_model_name_or_path": "stabilityai/stable-diffusion-2-1-base",
            "prompt": prompt,
        }
    )
    prompt_utils_1024 = prompt_processor_1024()

    if "n2n" in args.guide:
        from threestudio.models.guidance.instructpix2pix_guidance import InstructPix2PixGuidance
        pix2pix = InstructPix2PixGuidance(OmegaConf.create(
            {
                "min_step_percent": 0.02,
                "max_step_percent": 0.98
            }))

    edit_frames = {}
    origin_frames = {}
    H, W = cams[0].image_height, cams[0].image_width
    device = "cuda"

    perceptual_loss = PerceptualLoss().eval().to(device)

# === 加载 Depth Anything ===
    print("正在加载 Depth Anything 模型，请稍候...")
    # 使用 small 版本速度快，效果也够用。显存够可以用 "LiheYoung/depth-anything-base-hf"
    depth_estimator = pipeline(task="depth-estimation", model="LiheYoung/depth-anything-small-hf", device=0)
    print("Depth Anything 加载完成！")
    # ========================================

    for iteration in trange(opt.iterations + 1):
        gaussians.update_learning_rate(iteration)
        if iteration < coarse_iteration:
            cur_index = randint(0, len(cams) - 1)
            cam = cams[cur_index]
            gt_image = gt_images[cur_index].cuda()
        else:
            cur_index = randint(0, len(hori_cams) - 1)
            cam = hori_cams[cur_index]

        render_pkg = render(cam, gaussians, pipe, background)
        image, viewspace_point_tensor, visibility_filter, radii = (
            render_pkg["render"],
            render_pkg["viewspace_points"],
            render_pkg["visibility_filter"],
            render_pkg["radii"],
        )
        loss = 0

        if iteration < coarse_iteration:
            Ll1 = l1_loss(image, gt_image)
            loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (
                    1.0 - ssim(image, gt_image)
            )
            loss.backward()
        else:
            if "n2n" in args.guide:
                if cur_index not in edit_frames or (
                        iteration % per_editing_step == 0
                ):
                    result = pix2pix(
                        image[None].permute(0, 2, 3, 1),  #
                        origin_frames[cur_index][None].permute(0, 2, 3, 1),
                        prompt_utils,
                    )
                    edited_image = torch.nn.functional.interpolate(
                        result["edit_images"].permute(0, 3, 1, 2),
                        (H, W),
                        mode="bilinear",
                        align_corners=False,
                    )[0]
                    edit_frames[cur_index] = edited_image.detach()
                    print("edited image index", cur_index)

                gt_image = edit_frames[cur_index]

                loss_l1 = torch.nn.functional.l1_loss(image, gt_image)
                loss_p = perceptual_loss(
                    image[None].contiguous(),
                    gt_image[None].contiguous(),
                ).sum()
                # === 计算深度 Loss ===
                # 1. 获取 3DGS 渲染出的深度 (假设 render_pkg 里有 'depth' 键值)
                # 注意：如果报错 KeyError 'depth'，请检查 render 函数的返回值，通常都有
                pred_depth = render_pkg["depth_3dgs"]

                # 2. 让老师(Depth Anything)看图算出“真值”深度
                # 这里的 image 是当前渲染出的图
                with torch.no_grad():
                    # 转换格式适配 pipeline
                    pil_img = TF.to_pil_image(image.clamp(0, 1))
                    depth_out = depth_estimator(pil_img)
                    
                    # 转回 Tensor 并归一化到 0-1
                    teacher_depth = torch.from_numpy(np.array(depth_out["depth"])).float().to(device)
                    teacher_depth = teacher_depth / 255.0 # 归一化
                    
                    # 调整尺寸匹配 (防止尺寸不一致报错)
                    if teacher_depth.shape != pred_depth.shape:
                         teacher_depth = torch.nn.functional.interpolate(
                             teacher_depth[None, None, ...], 
                             size=pred_depth.shape[-2:], 
                             mode='bilinear', align_corners=False
                         ).squeeze()

                # 3. 归一化对齐 (Scale Alignment)
                # 因为单目深度是相对的，我们需要把两者拉到同一个尺度比较
                pred_norm = (pred_depth - pred_depth.min()) / (pred_depth.max() - pred_depth.min() + 1e-8)
                teacher_norm = (teacher_depth - teacher_depth.min()) / (teacher_depth.max() - teacher_depth.min() + 1e-8)

                # 4. 算 Loss
                loss_depth = torch.nn.functional.l1_loss(pred_norm, teacher_norm)

                # 5. 加到总 Loss (给个权重，比如 0.5 或 1.0)
                # 原来的: loss += 10 * loss_l1 + 10 * loss_p
                loss += 10 * loss_l1 + 10 * loss_p + (1.0 * loss_depth)
                # ===================================================

            if "anchor" in args.guide:
                anchor_out = gaussians.anchor_loss()
                loss += 0 * anchor_out['loss_anchor_color'] + 5 * anchor_out['loss_anchor_geo'] + 0 * anchor_out[
                    'loss_anchor_opacity'] + 5 * anchor_out['loss_anchor_scale']

            loss.backward()

        with torch.no_grad():
            if iteration == coarse_iteration - 1:
                print("Begin Refine")
                gaussians.save_ply(coarse_path)
                for cam_index, cam in enumerate(hori_cams):
                    render_pkg = render(cam, gaussians, pipe, background)
                    origin_frames[cam_index] = render_pkg["render"]

            # Progress bar
            if iteration % 100 == 0:
                print("\n[ITER {}] Saving Rendered Images".format(iteration))
                # scene.save(iteration)
                out_image = (
                        image.moveaxis(0, -1).cpu().numpy().clip(0.0, 1.0) * 255
                ).astype(np.uint8)
                gt_out_image = (
                        gt_image.detach().moveaxis(0, -1).cpu().numpy().clip(0.0, 1.0) * 255
                ).astype(np.uint8)
                write_image(os.path.join(val_dir, f"gt_{iteration}.png"), gt_out_image)
                write_image(os.path.join(val_dir, f"{iteration}.png"), out_image)

            # Densification
            if iteration < opt.iterations-300:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(
                    gaussians.max_radii2D[visibility_filter], radii[visibility_filter]
                )
                gaussians.add_densification_stats(
                    viewspace_point_tensor.grad, visibility_filter
                )

                if (
                        iteration > opt.densify_from_iter
                        and iteration % opt.densification_interval == 0
                ):
                    size_threshold = (
                        20 if iteration > coarse_iteration else None
                    )
                    gaussians.densify_and_prune(
                        opt.densify_grad_threshold,
                        den_percent,
                        0.005,
                        # TODO: calculate camera extent
                        camera_extent,
                        size_threshold,
                    )

                if (iteration % opt.opacity_reset_interval == 0 and iteration > 0) or (
                        dataset.white_background and iteration == opt.densify_from_iter
                ):
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

    gaussians.save_ply(save_path)
    # if ".obj" in save_path:
    #     gaussians.save_ply(save_path.replace(".obj",".ply"))


if __name__ == "__main__":
    max_steps = 1800
    parser = ArgumentParser()
    lp = ModelParams(parser)
    op = OptimizationParams(parser, max_steps= max_steps)
    pp = PipelineParams(parser)


    parser.add_argument("--save_path", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--mesh", type=str, required=True)
    parser.add_argument("--guide", type=str, default="n2n")

    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--per_editing_step", type=int, default=50000000)
    parser.add_argument("--den_percent", type=float, default=0.0)
    parser.add_argument("--coarse_iteration", type=int, default=900)


    args = parser.parse_args(sys.argv[1:])
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    coarse_path = replace_filename(args.save_path, "coarse_gs.obj")
    # TODO: add more arguments
    cams, images, camera_extent = render_multiview_images_from_mesh(args.mesh,
                                                                    save_path=replace_filename(args.save_path,
                                                                                               "mesh_rendering.mp4"))
    hori_cams, _, _ = render_multiview_images_from_mesh(args.mesh, horizontal=True,
                                                        save_path=replace_filename(args.save_path,
                                                                                   "horizontal_mesh_rendering.mp4"))
    # hard code
    args.iterations = max_steps
    args.densify_grad_threshold = 0.00005
    args.opacity_reset_interval = 100000000

    # if not os.path.exists(coarse_path):w
    training(
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        args.den_percent,
        args.prompt,
        args.per_editing_step,
        args.coarse_iteration,
        coarse_path,
        args.save_path,
        hori_cams,
        cams,
        images,
        args.mesh,
        camera_extent,
        args
    )
