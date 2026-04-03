# from dataclasses import dataclass, field

# from tqdm import tqdm

# import torch
# import threestudio
# import os

# from threestudio.utils.clip_metrics import ClipSimilarity

# from threestudio.systems.GassuianEditor import GaussianEditor
# # === 新增 ===
# from transformers import pipeline
# import torchvision.transforms.functional as TF
# import torch.nn.functional as F
# import numpy as np
# # ===========

# @threestudio.register("gsedit-system-edit")
# class GaussianEditor_Edit(GaussianEditor):
#     @dataclass
#     class Config(GaussianEditor.Config):
#         local_edit: bool = False

#         seg_prompt: str = ""

#         second_guidance_type: str = "dds"
#         second_guidance: dict = field(default_factory=dict)
#         dds_target_prompt_processor: dict = field(default_factory=dict)
#         dds_source_prompt_processor: dict = field(default_factory=dict)

#         clip_prompt_origin: str = ""
#         clip_prompt_target: str = ""  # only for metrics

#     cfg: Config

#     def configure(self) -> None:
#         super().configure()
#         if len(self.cfg.cache_dir) > 0:
#             self.cache_dir = os.path.join("edit_cache", self.cfg.cache_dir)
#         else:
#             self.cache_dir = os.path.join("edit_cache", self.cfg.gs_source.replace("/", "-"))
#         # === 【新增 2】加载 Depth Anything 模型 ===
#         # 建议：这里默认开启，或者你可以去 Config 类里加一个 enable_depth_prior 参数
#         self.enable_depth_prior = True 
        
#         if self.enable_depth_prior:
#             threestudio.info("正在加载 Depth Anything 模型 (用于几何约束)...")
#             try:
#                 # device=0 这里暂时硬编码，如果多卡可能需要 self.device (但 pipeline 需要 int 或 str)
#                 # 使用 small 版本节省显存
#                 self.depth_estimator = pipeline(
#                     task="depth-estimation", 
#                     model="LiheYoung/depth-anything-small-hf", 
#                     device=0 
#                 )
#                 threestudio.info("Depth Anything 加载完成！")
#             except Exception as e:
#                 threestudio.warn(f"Depth Anything 加载失败: {e}。将跳过深度约束。")
#                 self.enable_depth_prior = False
#         # ==========================================

#     def on_fit_start(self) -> None:
#         super().on_fit_start()
#         self.render_all_view(cache_name="origin_render")

#         if len(self.cfg.seg_prompt) > 0:
#             self.update_mask()

#         if len(self.cfg.prompt_processor) > 0:
#             self.prompt_processor = threestudio.find(self.cfg.prompt_processor_type)(
#                 self.cfg.prompt_processor
#             )
#         if len(self.cfg.dds_target_prompt_processor) > 0:
#             self.dds_target_prompt_processor = threestudio.find(
#                 self.cfg.prompt_processor_type
#             )(self.cfg.dds_target_prompt_processor)
#         if len(self.cfg.dds_source_prompt_processor) > 0:
#             self.dds_source_prompt_processor = threestudio.find(
#                 self.cfg.prompt_processor_type
#             )(self.cfg.dds_source_prompt_processor)
#         if self.cfg.loss.lambda_l1 > 0 or self.cfg.loss.lambda_p > 0:
#             self.guidance = threestudio.find(self.cfg.guidance_type)(self.cfg.guidance)
#         if self.cfg.loss.lambda_dds > 0:
#             self.second_guidance = threestudio.find(self.cfg.second_guidance_type)(
#                 self.cfg.second_guidance
#             )

#     def training_step(self, batch, batch_idx):
#         self.gaussian.update_learning_rate(self.true_global_step)

#         batch_index = batch["index"]
#         if isinstance(batch_index, int):
#             batch_index = [batch_index]
#         out = self(batch, local=self.cfg.local_edit)

#         images = out["comp_rgb"]

#         loss = 0.0
#         # nerf2nerf loss
#         if self.cfg.loss.lambda_l1 > 0 or self.cfg.loss.lambda_p > 0:
#             prompt_utils = self.prompt_processor()
#             gt_images = []
#             for img_index, cur_index in enumerate(batch_index):
#                 if cur_index not in self.edit_frames or (
#                         self.cfg.per_editing_step > 0
#                         and self.cfg.edit_begin_step
#                         < self.global_step
#                         < self.cfg.edit_until_step
#                         and self.global_step % self.cfg.per_editing_step == 0
#                 ):
#                     result = self.guidance(
#                         images[img_index][None],
#                         self.origin_frames[cur_index],
#                         prompt_utils,
#                     )

#                     self.edit_frames[cur_index] = result["edit_images"].detach().clone()
#                     # print("edited image index", cur_index)

#                 gt_images.append(self.edit_frames[cur_index])
#             gt_images = torch.concatenate(gt_images, dim=0)

#             guidance_out = {
#                 "loss_l1": torch.nn.functional.l1_loss(images, gt_images),
#                 "loss_p": self.perceptual_loss(
#                     images.permute(0, 3, 1, 2).contiguous(),
#                     gt_images.permute(0, 3, 1, 2).contiguous(),
#                 ).sum(),
#             }
#             for name, value in guidance_out.items():
#                 self.log(f"train/{name}", value)
#                 if name.startswith("loss_"):
#                     loss += value * self.C(
#                         self.cfg.loss[name.replace("loss_", "lambda_")]
#                     )

#         # dds loss
#         if self.cfg.loss.lambda_dds > 0:
#             dds_target_prompt_utils = self.dds_target_prompt_processor()
#             dds_source_prompt_utils = self.dds_source_prompt_processor()

#             second_guidance_out = self.second_guidance(
#                 out["comp_rgb"],
#                 torch.concatenate(
#                     [self.origin_frames[idx] for idx in batch_index], dim=0
#                 ),
#                 dds_target_prompt_utils,
#                 dds_source_prompt_utils,
#             )
#             for name, value in second_guidance_out.items():
#                 self.log(f"train/{name}", value)
#                 if name.startswith("loss_"):
#                     loss += value * self.C(
#                         self.cfg.loss[name.replace("loss_", "lambda_")]
#                     )
        
#         # === 【新增 3】深度一致性约束 (Depth Consistency Loss) ===
#         # 加一个预热，前 500 步不加深度约束，让形状先大致长出来
#         if self.enable_depth_prior and self.true_global_step > 500:
#             # 1. 获取 3DGS 渲染出的深度
#             # 【修正1】父类返回的 key 是 'depth'，形状是 [B, H, W, 1]
#             pred_depth = out.get('depth') 
            
#             if pred_depth is not None:
#                 # 2. 准备 RGB 输入 (images 是 [B, H, W, 3])
#                 curr_rgb = images[0].permute(2, 0, 1).clamp(0, 1) # [3, H, W]
                
#                 with torch.no_grad():
#                     # 让老师看图
#                     pil_img = TF.to_pil_image(curr_rgb)
#                     depth_out = self.depth_estimator(pil_img)
                    
#                     # 处理 Teacher Depth
#                     teacher_depth = torch.from_numpy(np.array(depth_out["depth"])).float().to(self.device)
#                     teacher_depth = teacher_depth / 255.0 
                    
#                     # 【2】正确获取目标尺寸 (H, W)
#                     # pred_depth shape: [B, H, W, 1], 我们要 H 和 W
#                     target_h, target_w = pred_depth.shape[1], pred_depth.shape[2]
                    
#                     # 调整 Teacher 尺寸以匹配 Student
#                     # [H, W] -> [1, 1, H, W] for interpolate
#                     teacher_depth = teacher_depth.unsqueeze(0).unsqueeze(0)
                    
#                     if teacher_depth.shape[-2:] != (target_h, target_w):
#                         teacher_depth = F.interpolate(
#                             teacher_depth, 
#                             size=(target_h, target_w), 
#                             mode='bilinear', align_corners=False
#                         )
                    
#                     # [1, 1, H, W] -> [H, W]
#                     teacher_depth = teacher_depth.squeeze()

#                 # 3. 对齐 Student 维度
#                 # Student: [B, H, W, 1] -> 取 batch 0 并去掉最后一维 -> [H, W]
#                 student_depth_squeezed = pred_depth[0, ..., 0]

#                 # # 4. 归一化 (Scale Alignment) - 这一步至关重要
#                 # pred_norm = (student_depth_squeezed - student_depth_squeezed.min()) / (student_depth_squeezed.max() - student_depth_squeezed.min() + 1e-8)
#                 # teacher_norm = (teacher_depth - teacher_depth.min()) / (teacher_depth.max() - teacher_depth.min() + 1e-8)
#                 # 4. Z-score 标准化 (Scale and Shift Alignment)
#                 pred_mean = student_depth_squeezed.mean()
#                 pred_std = student_depth_squeezed.std()

#                 teacher_mean = teacher_depth.mean()
#                 teacher_std = teacher_depth.std()

#                 # 减去均值，除以标准差 (加 1e-8 防止方差为0报错)
#                 pred_norm = (student_depth_squeezed - pred_mean) / (pred_std + 1e-8)
#                 teacher_norm = (teacher_depth - teacher_mean) / (teacher_std + 1e-8)
#                 # === 【新增：每 500 步存一张深度图来看看】 ===
#                 if self.true_global_step % 500 == 0:
#                     import os
#                     import torchvision
#                     os.makedirs("debug_depth", exist_ok=True)
#                     # 将 [H, W] 增加通道维度变为 [1, H, W] 并保存
#                     torchvision.utils.save_image(pred_norm.unsqueeze(0), f"debug_depth/student_step_{self.true_global_step}.png")
#                     torchvision.utils.save_image(teacher_norm.unsqueeze(0), f"debug_depth/teacher_step_{self.true_global_step}.png")
#                 # ==========================================
                
#                 # 5. 计算 Loss (L1)
#                 loss_depth = F.l1_loss(pred_norm, teacher_norm)
                
#                 # 记录和叠加 Loss
#                 self.log("train/loss_depth", loss_depth, prog_bar=True)
#                 loss += 0.1 * loss_depth # 权重可调
#         # ===================================================
        
#         if (
#                 self.cfg.loss.lambda_anchor_color > 0
#                 or self.cfg.loss.lambda_anchor_geo > 0
#                 or self.cfg.loss.lambda_anchor_scale > 0
#                 or self.cfg.loss.lambda_anchor_opacity > 0
#         ):
#             anchor_out = self.gaussian.anchor_loss()
#             for name, value in anchor_out.items():
#                 self.log(f"train/{name}", value)
#                 if name.startswith("loss_"):
#                     loss += value * self.C(
#                         self.cfg.loss[name.replace("loss_", "lambda_")]
#                     )

#         for name, value in self.cfg.loss.items():
#             self.log(f"train_params/{name}", self.C(value))

#         return {"loss": loss}

#     def on_validation_epoch_end(self):
#         if len(self.cfg.clip_prompt_target) > 0:
#             self.compute_clip()

#     def compute_clip(self):
#         clip_metrics = ClipSimilarity().to(self.gaussian.get_xyz.device)
#         total_cos = 0
#         with torch.no_grad():
#             for id in tqdm(self.view_list):
#                 cur_cam = self.trainer.datamodule.train_dataset.scene.cameras[id]
#                 cur_batch = {
#                     "index": id,
#                     "camera": [cur_cam],
#                     "height": self.trainer.datamodule.train_dataset.height,
#                     "width": self.trainer.datamodule.train_dataset.width,
#                 }
#                 out = self(cur_batch)["comp_rgb"]
#                 _, _, cos_sim, _ = clip_metrics(self.origin_frames[id].permute(0, 3, 1, 2), out.permute(0, 3, 1, 2),
#                                                 self.cfg.clip_prompt_origin, self.cfg.clip_prompt_target)
#                 total_cos += abs(cos_sim.item())
#         print(self.cfg.clip_prompt_origin, self.cfg.clip_prompt_target, total_cos / len(self.view_list))
#         self.log("train/clip_sim", total_cos / len(self.view_list))




from dataclasses import dataclass, field

from tqdm import tqdm

import torch
import threestudio
import os

from threestudio.utils.clip_metrics import ClipSimilarity

from threestudio.systems.GassuianEditor import GaussianEditor

@threestudio.register("gsedit-system-edit")
class GaussianEditor_Edit(GaussianEditor):
    @dataclass
    class Config(GaussianEditor.Config):
        local_edit: bool = False

        seg_prompt: str = ""

        second_guidance_type: str = "dds"
        second_guidance: dict = field(default_factory=dict)
        dds_target_prompt_processor: dict = field(default_factory=dict)
        dds_source_prompt_processor: dict = field(default_factory=dict)

        clip_prompt_origin: str = ""
        clip_prompt_target: str = ""  # only for metrics

    cfg: Config

    def configure(self) -> None:
        super().configure()
        if len(self.cfg.cache_dir) > 0:
            self.cache_dir = os.path.join("edit_cache", self.cfg.cache_dir)
        else:
            self.cache_dir = os.path.join("edit_cache", self.cfg.gs_source.replace("/", "-"))

    def on_fit_start(self) -> None:
        super().on_fit_start()
        self.render_all_view(cache_name="origin_render")

        if len(self.cfg.seg_prompt) > 0:
            self.update_mask()

        if len(self.cfg.prompt_processor) > 0:
            self.prompt_processor = threestudio.find(self.cfg.prompt_processor_type)(
                self.cfg.prompt_processor
            )
        if len(self.cfg.dds_target_prompt_processor) > 0:
            self.dds_target_prompt_processor = threestudio.find(
                self.cfg.prompt_processor_type
            )(self.cfg.dds_target_prompt_processor)
        if len(self.cfg.dds_source_prompt_processor) > 0:
            self.dds_source_prompt_processor = threestudio.find(
                self.cfg.prompt_processor_type
            )(self.cfg.dds_source_prompt_processor)
        if self.cfg.loss.lambda_l1 > 0 or self.cfg.loss.lambda_p > 0:
            self.guidance = threestudio.find(self.cfg.guidance_type)(self.cfg.guidance)
        if self.cfg.loss.lambda_dds > 0:
            self.second_guidance = threestudio.find(self.cfg.second_guidance_type)(
                self.cfg.second_guidance
            )

    def training_step(self, batch, batch_idx):
        self.gaussian.update_learning_rate(self.true_global_step)

        batch_index = batch["index"]
        if isinstance(batch_index, int):
            batch_index = [batch_index]
        out = self(batch, local=self.cfg.local_edit)

        images = out["comp_rgb"]

        loss = 0.0
        # nerf2nerf loss
        if self.cfg.loss.lambda_l1 > 0 or self.cfg.loss.lambda_p > 0:
            prompt_utils = self.prompt_processor()
            gt_images = []
            for img_index, cur_index in enumerate(batch_index):
                if cur_index not in self.edit_frames or (
                        self.cfg.per_editing_step > 0
                        and self.cfg.edit_begin_step
                        < self.global_step
                        < self.cfg.edit_until_step
                        and self.global_step % self.cfg.per_editing_step == 0
                ):
                    result = self.guidance(
                        images[img_index][None],
                        self.origin_frames[cur_index],
                        prompt_utils,
                    )

                    self.edit_frames[cur_index] = result["edit_images"].detach().clone()
                    # print("edited image index", cur_index)

                gt_images.append(self.edit_frames[cur_index])
            gt_images = torch.concatenate(gt_images, dim=0)

            guidance_out = {
                "loss_l1": torch.nn.functional.l1_loss(images, gt_images),
                "loss_p": self.perceptual_loss(
                    images.permute(0, 3, 1, 2).contiguous(),
                    gt_images.permute(0, 3, 1, 2).contiguous(),
                ).sum(),
            }
            for name, value in guidance_out.items():
                self.log(f"train/{name}", value)
                if name.startswith("loss_"):
                    loss += value * self.C(
                        self.cfg.loss[name.replace("loss_", "lambda_")]
                    )

        # dds loss
        if self.cfg.loss.lambda_dds > 0:
            dds_target_prompt_utils = self.dds_target_prompt_processor()
            dds_source_prompt_utils = self.dds_source_prompt_processor()

            second_guidance_out = self.second_guidance(
                out["comp_rgb"],
                torch.concatenate(
                    [self.origin_frames[idx] for idx in batch_index], dim=0
                ),
                dds_target_prompt_utils,
                dds_source_prompt_utils,
            )
            for name, value in second_guidance_out.items():
                self.log(f"train/{name}", value)
                if name.startswith("loss_"):
                    loss += value * self.C(
                        self.cfg.loss[name.replace("loss_", "lambda_")]
                    )

        if (
                self.cfg.loss.lambda_anchor_color > 0
                or self.cfg.loss.lambda_anchor_geo > 0
                or self.cfg.loss.lambda_anchor_scale > 0
                or self.cfg.loss.lambda_anchor_opacity > 0
        ):
            anchor_out = self.gaussian.anchor_loss()
            for name, value in anchor_out.items():
                self.log(f"train/{name}", value)
                if name.startswith("loss_"):
                    loss += value * self.C(
                        self.cfg.loss[name.replace("loss_", "lambda_")]
                    )

        for name, value in self.cfg.loss.items():
            self.log(f"train_params/{name}", self.C(value))

        return {"loss": loss}

    def on_validation_epoch_end(self):
        if len(self.cfg.clip_prompt_target) > 0:
            self.compute_clip()

    def compute_clip(self):
        clip_metrics = ClipSimilarity().to(self.gaussian.get_xyz.device)
        total_cos = 0
        with torch.no_grad():
            for id in tqdm(self.view_list):
                cur_cam = self.trainer.datamodule.train_dataset.scene.cameras[id]
                cur_batch = {
                    "index": id,
                    "camera": [cur_cam],
                    "height": self.trainer.datamodule.train_dataset.height,
                    "width": self.trainer.datamodule.train_dataset.width,
                }
                out = self(cur_batch)["comp_rgb"]
                _, _, cos_sim, _ = clip_metrics(self.origin_frames[id].permute(0, 3, 1, 2), out.permute(0, 3, 1, 2),
                                                self.cfg.clip_prompt_origin, self.cfg.clip_prompt_target)
                total_cos += abs(cos_sim.item())
        print(self.cfg.clip_prompt_origin, self.cfg.clip_prompt_target, total_cos / len(self.view_list))
        self.log("train/clip_sim", total_cos / len(self.view_list))

