import os
import glob
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from tqdm import tqdm

def depth_to_normal(depth_map):
    """把深度图转换为法线图 (与你训练时用的逻辑绝对对齐)"""
    device = depth_map.device
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
    
    depth_padded = F.pad(depth_map, (1, 1, 1, 1), mode='replicate')
    grad_x = F.conv2d(depth_padded, sobel_x)
    grad_y = F.conv2d(depth_padded, sobel_y)
    
    normal = torch.cat([-grad_x, -grad_y, torch.ones_like(grad_x)], dim=1)
    normal = F.normalize(normal, p=2, dim=1)
    return normal

def compute_tv_loss(tensor):
    """计算全变分 (Total Variation) 衡量坑洼程度"""
    h_tv = torch.abs(tensor[..., 1:, :] - tensor[..., :-1, :]).mean()
    w_tv = torch.abs(tensor[..., :, 1:] - tensor[..., :, :-1]).mean()
    return h_tv + w_tv

def compute_normal_smoothness(normal_map):
    """计算法线平滑度 (相邻法线向量夹角的剧烈程度)"""
    n1_x = normal_map[..., :-1, :]
    n2_x = normal_map[..., 1:, :]
    
    n1_y = normal_map[..., :, :-1]
    n2_y = normal_map[..., :, 1:]
    
    sim_x = F.cosine_similarity(n1_x, n2_x, dim=1).mean()
    sim_y = F.cosine_similarity(n1_y, n2_y, dim=1).mean()
    
    smoothness_error = (1.0 - sim_x) + (1.0 - sim_y)
    return smoothness_error

if __name__ == "__main__":
    # ==========================================
    # 1. 全局评估配置 (请根据你的实际任务修改路径)
    # ==========================================
    ablation_paths = {
        "Baseline (无约束)": "/home/lingyijia/GaussianEditor/outputs/face-clown-baseline/Turn_him_into_a_clown@20260418-235507/save/it5000-test",
        "Depth Only (仅深度)": "/home/lingyijia/GaussianEditor/outputs/face-clown-depth/Turn_him_into_a_clown@20260419-002523/save/it5000-test",
        "Ours (Depth+Normal)": "/home/lingyijia/GaussianEditor/outputs/face-clown-depth-normal/Turn_him_into_a_clown@20260419-005910/save/it5000-test"
    }

    final_results = {}

    # ==========================================
    # 2. 遍历消融实验目录计算 3D 几何指标
    # ==========================================
    for exp_name, test_dir in ablation_paths.items():
        print(f"\n>>> 开始评估: {exp_name}")
        if not os.path.exists(test_dir):
            print(f"[警告] 找不到路径: {test_dir}，跳过该项。")
            continue
            
        image_paths = glob.glob(os.path.join(test_dir, "*.png"))
        if not image_paths:
            print(f"[警告] 目录为空: {test_dir}，跳过该项。")
            continue

        depth_tv_list = []
        normal_error_list = []

        for img_path in tqdm(image_paths, desc="Processing Views"):
            # 1. 读取拼接图 (RGB -> Grayscale -> Numpy)
            img_pil = Image.open(img_path).convert("L") 
            W_total, H = img_pil.size
            
            # 2. 自动裁剪出 Depth 区域
            num_images_in_grid = W_total // H 
            W = H 
            
            # 定位 Depth 的位置
            if num_images_in_grid == 3:
                # ====== 【核心修改】 ======
                # 之前是 1 (中图伪彩色)，现在必须改为 2 (右图真实黑白深度)
                depth_index = 2 
                # =========================
            elif num_images_in_grid == 4:
                depth_index = 3 
            else:
                depth_index = num_images_in_grid - 1
                
            left = depth_index * W
            right = (depth_index + 1) * W
            
            # 切割并转为 Tensor [1, 1, H, W]
            depth_crop = img_pil.crop((left, 0, right, H))
            depth_tensor = torch.from_numpy(np.array(depth_crop)).float() / 255.0
            depth_tensor = depth_tensor.unsqueeze(0).unsqueeze(0)
            
            # 3. 计算 Depth TV
            tv_error = compute_tv_loss(depth_tensor).item()
            depth_tv_list.append(tv_error)
            
            # 4. 派生法线并计算 Normal Smoothness
            normal_tensor = depth_to_normal(depth_tensor)
            norm_error = compute_normal_smoothness(normal_tensor).item()
            normal_error_list.append(norm_error)

        # 保存该分支的结果
        avg_depth_tv = sum(depth_tv_list) / len(depth_tv_list)
        avg_norm_err = sum(normal_error_list) / len(normal_error_list)
        
        final_results[exp_name] = {
            "Depth_TV": avg_depth_tv,
            "Normal_TV": avg_norm_err
        }

    # ==========================================
    # 3. 打印消融实验定量的对比表格
    # ==========================================
    print("\n" + "="*80)
    print("3D 几何平滑度定量评估完成")
    print("-" * 80)
    print(f"{'模型版本 (Model)':<25} | {'Depth TV (深度全变分) ↓':<25} | {'Normal TV (法线误差) ↓':<20}")
    print("-" * 80)
    for exp_name, metrics in final_results.items():
        print(f"{exp_name:<25} | {metrics['Depth_TV']:<27.6f} | {metrics['Normal_TV']:<20.6f}")
    print("="*80)
    print("指标说明：数值越低，代表 3D 表面越平滑，伪影和飞点越少。Ours 应当显著低于 Baseline。")