import os
import glob
import torch
import clip
from PIL import Image
import torch.nn.functional as F
from tqdm import tqdm

def load_image_feature(model, preprocess, img_path, device):
    img = preprocess(Image.open(img_path)).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = model.encode_image(img)
        # IN2N 官方做法：提取后进行 L2 归一化
        feat = feat / feat.norm(dim=1, keepdim=True)
    return feat

if __name__ == "__main__":
    # ====== 1. 路径配置 ======
    orig_dir = "/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face/images"
    edit_dir = "/home/lingyijia/GaussianEditor/outputs/edit-n2n/smile-no-7000/save/it7000-test"
    
    # ====== 2. 语义指令配置 ======
    # CLIP Similarity 只需要看目标指令
    target_prompt = "a smiling person" 
    
    # ====== 3. 初始化模型 ======
    # 采用 IN2N 官方的 ViT-L/14
    print("正在加载 CLIP 模型 (ViT-L/14)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-L/14", device=device)
    model.eval()

    # 提取目标文本特征并归一化
    text_token = clip.tokenize([target_prompt]).to(device)
    with torch.no_grad():
        target_text_feat = model.encode_text(text_token)
        target_text_feat = target_text_feat / target_text_feat.norm(dim=1, keepdim=True)

    # ====== 4. 获取图像并计算特征 ======
    edit_images = glob.glob(os.path.join(edit_dir, "*.png"))
    if not edit_images:
        raise FileNotFoundError(f"在 {edit_dir} 中未找到 .png，请检查路径。")
    
    clip_similarities = []
    delta_I_list = [] # 存储所有视角的图像变化向量

    print(f"找到 {len(edit_images)} 张视图，开始计算特征...")
    
    for edit_img_path in tqdm(edit_images):
        basename = os.path.basename(edit_img_path)
        idx_str = basename.split('.')[0]
        if not idx_str.isdigit(): continue
            
        # 映射回原图名称
        orig_idx = int(idx_str) + 1
        orig_img_path = os.path.join(orig_dir, f"frame_{orig_idx:05d}.jpg")
        
        if not os.path.exists(orig_img_path): continue

        # 提取原图和编辑图的特征
        feat_orig = load_image_feature(model, preprocess, orig_img_path, device)
        feat_edit = load_image_feature(model, preprocess, edit_img_path, device)
        
        # --- 指标 1：单视角的 CLIP Similarity ---
        # 已经归一化过，直接算点积或余弦相似度
        sim_clip = F.cosine_similarity(feat_edit, target_text_feat, dim=1).item()
        clip_similarities.append(sim_clip)

        # --- 准备指标 2：存储变化向量 (Delta I) ---
        delta_I = feat_edit - feat_orig
        delta_I_list.append(delta_I)

    # ====== 5. 计算多视角方向一致性 (CDC) ======
    print("正在计算 CDC (多视角一致性矩阵)...")
    # 将所有 Delta I 拼接成一个大矩阵 [N, 768] (ViT-L 的特征维度是 768)
    delta_I_stack = torch.cat(delta_I_list, dim=0)
    
    # 归一化所有的 Delta I 向量
    delta_I_norm = F.normalize(delta_I_stack, p=2, dim=1)
    
    # 计算 N x N 的两两余弦相似度矩阵
    # 矩阵乘法：[N, 768] x [768, N] = [N, N]
    similarity_matrix = torch.mm(delta_I_norm, delta_I_norm.t())
    
    # 我们需要排除对角线（自己和自己的相似度永远是 1）
    N = similarity_matrix.shape[0]
    mask = torch.ones((N, N), dtype=torch.bool, device=device)
    mask.fill_diagonal_(False)
    
    # 提取所有非对角线元素并求平均
    cdc_score = similarity_matrix[mask].mean().item()
    avg_clip_sim = sum(clip_similarities) / len(clip_similarities)

    # ====== 6. 输出最终报告 ======
    print("\n" + "="*50)
    print(f"评估完成！有效视角数: {N}")
    print(f"目标语义: '{target_prompt}'")
    print("-" * 50)
    print(f"【CLIP Similarity (静态绝对相似度)】: {avg_clip_sim:.4f}")
    print(f"【CDC (多视角方向一致性)】          : {cdc_score:.4f}")
    print("="*50)