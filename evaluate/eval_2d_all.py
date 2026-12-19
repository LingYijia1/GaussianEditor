import os
import glob
import torch
import clip
from PIL import Image
import torch.nn.functional as F
from tqdm import tqdm

def get_normalized_features(model, preprocess, img_path, device, is_concatenated=False):
    """提取图像特征并进行 L2 归一化。加入智能裁剪逻辑。"""
    img_pil = Image.open(img_path).convert("RGB")
    
    # 如果是 3DGS 生成的长条拼接图，只切出最左边的第一块 (RGB)
    if is_concatenated:
        W_total, H = img_pil.size
        # 假设单张图是正方形 (宽高比为 W=H)，如果你的图不是正方形，可以改为 W_total // 3
        W = H 
        img_pil = img_pil.crop((0, 0, W, H))

    img = preprocess(img_pil).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = model.encode_image(img)
        feat = feat / feat.norm(dim=1, keepdim=True)
    return feat

if __name__ == "__main__":
    # ==========================================
    # 1. 全局评估配置 (请根据你的实际任务修改)
    # ==========================================
    source_prompt = "a person" 
    target_prompt = "a hulk" 
    
    orig_dir = "/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face/images"
    
    # 将你的消融实验输出路径放入字典，键名为表格中展示的模型名称
    ablation_paths = {
        "Baseline (无约束)": "/home/lingyijia/GaussianEditor/outputs/face-hulk-baseline/Turn_him_into_Hulk@20260419-224434/save/it6000-test",
        "Depth Only (仅深度)": "/home/lingyijia/GaussianEditor/outputs/face-hulk-depth/Turn_him_into_Hulk@20260419-232133/save/it6000-test",
        "Ours (Depth+Normal)": "/home/lingyijia/GaussianEditor/outputs/face-hulk-depth-normal/Turn_him_into_Hulk@20260420-000154/save/it6000-test"
    }

    # ==========================================
    # 2. 初始化 CLIP 模型与文本特征
    # ==========================================
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"正在加载 CLIP 模型 (ViT-L/14) 到 {device}...")
    model, preprocess = clip.load("ViT-L/14", device=device)
    model.eval()

    print("提取并归一化文本指导特征...")
    with torch.no_grad():
        # 原语义特征
        text_orig_token = clip.tokenize([source_prompt]).to(device)
        feat_text_orig = model.encode_text(text_orig_token)
        feat_text_orig = feat_text_orig / feat_text_orig.norm(dim=1, keepdim=True)
        
        # 目标语义特征
        text_edit_token = clip.tokenize([target_prompt]).to(device)
        feat_text_target = model.encode_text(text_edit_token)
        feat_text_target = feat_text_target / feat_text_target.norm(dim=1, keepdim=True)
        
        # 文本变化方向向量 (Delta T)
        delta_T = feat_text_target - feat_text_orig

    # 用于保存最终的对比数据
    final_results = {}

    # ==========================================
    # 3. 遍历消融实验目录计算全量指标
    # ==========================================
    for exp_name, edit_dir in ablation_paths.items():
        print(f"\n>>> 开始评估: {exp_name}")
        if not os.path.exists(edit_dir):
            print(f"[警告] 找不到路径: {edit_dir}，跳过该项。")
            continue
            
        edit_images = glob.glob(os.path.join(edit_dir, "*.png"))
        if not edit_images:
            print(f"[警告] 目录为空: {edit_dir}，跳过该项。")
            continue

        clip_sim_list = []
        ctids_list = []
        delta_I_list = []

        for edit_img_path in tqdm(edit_images, desc="Processing Views"):
            basename = os.path.basename(edit_img_path)
            idx_str = basename.split('.')[0]
            if not idx_str.isdigit(): continue
                
            orig_idx = int(idx_str) + 1
            orig_img_path = os.path.join(orig_dir, f"frame_{orig_idx:05d}.jpg")
            
            if not os.path.exists(orig_img_path): continue

            # --- 核心修复：原图不裁剪 (False)，渲染图裁剪第一块 (True) ---
            feat_orig = get_normalized_features(model, preprocess, orig_img_path, device, is_concatenated=False)
            feat_edit = get_normalized_features(model, preprocess, edit_img_path, device, is_concatenated=True)
            
            sim_clip = F.cosine_similarity(feat_edit, feat_text_target, dim=1).item()
            clip_sim_list.append(sim_clip)

            delta_I = feat_edit - feat_orig
            sim_dir = F.cosine_similarity(delta_I, delta_T, dim=1).item()
            ctids_list.append(sim_dir)

            delta_I_list.append(delta_I)

        # --- 指标 3: CDC (多视角方向一致性) ---
        delta_I_stack = torch.cat(delta_I_list, dim=0)
        delta_I_norm = F.normalize(delta_I_stack, p=2, dim=1) # 对变化向量再次归一化用于算夹角
        similarity_matrix = torch.mm(delta_I_norm, delta_I_norm.t())
        
        # 排除对角线（自己与自己比）
        N = similarity_matrix.shape[0]
        mask = torch.ones((N, N), dtype=torch.bool, device=device)
        mask.fill_diagonal_(False)
        cdc_score = similarity_matrix[mask].mean().item()

        # 计算均值并记录
        avg_clip_sim = sum(clip_sim_list) / len(clip_sim_list)
        avg_ctids = sum(ctids_list) / len(ctids_list)
        
        final_results[exp_name] = {
            "CTIDS": avg_ctids,
            "CLIP_Sim": avg_clip_sim,
            "CDC": cdc_score
        }

    # ==========================================
    # 4. 打印消融实验定量的对比表格
    # ==========================================
    print("\n" + "="*80)
    print(f"2D 语义定量评估完成 | 任务指令: '{source_prompt}' -> '{target_prompt}'")
    print("-" * 80)
    print(f"{'模型版本 (Model)':<25} | {'CTIDS (动态编辑精度) ↑':<20} | {'CLIP Sim (静态相似度) ↑':<20} | {'CDC (多视角一致性) ↑':<20}")
    print("-" * 80)
    for exp_name, metrics in final_results.items():
        print(f"{exp_name:<25} | {metrics['CTIDS']:<24.4f} | {metrics['CLIP_Sim']:<23.4f} | {metrics['CDC']:<20.4f}")
    print("="*80)
    