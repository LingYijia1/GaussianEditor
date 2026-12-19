import os
import glob
import torch
import clip
from PIL import Image
import torch.nn.functional as F
from tqdm import tqdm # 用于显示进度条

def calculate_ctids_batch(model, preprocess, device, img_orig_path, img_edit_path, text_orig, text_edit):
    """单次计算核心逻辑"""
    img_orig = preprocess(Image.open(img_orig_path)).unsqueeze(0).to(device)
    img_edit = preprocess(Image.open(img_edit_path)).unsqueeze(0).to(device)
    text_orig_token = clip.tokenize([text_orig]).to(device)
    text_edit_token = clip.tokenize([text_edit]).to(device)
    
    with torch.no_grad():
        feat_img_orig = model.encode_image(img_orig)
        feat_img_edit = model.encode_image(img_edit)
        feat_text_orig = model.encode_text(text_orig_token)
        feat_text_edit = model.encode_text(text_edit_token)
        
        dir_img = feat_img_edit - feat_img_orig
        dir_text = feat_text_edit - feat_text_orig
        
        ctids_score = F.cosine_similarity(dir_img, dir_text, dim=1)
    return ctids_score.item()

if __name__ == "__main__":
    # ====== 1. 路径配置 ======
    orig_dir = "/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face/images"
    # edit_dir = "/home/lingyijia/GaussianEditor/outputs/edit-n2n/face-normal/save/it7000-test"
    edit_dir = "/home/lingyijia/GaussianEditor/outputs/edit-n2n/smile-no-7000/save/it7000-test"
    # ====== 2. 语义指令配置 ======
    # 核心提醒：CLIP 评估时，最好使用描述性语句，而非 InstructPix2Pix 的指令式语句。
    # 比如你的指令是 "Make him smile"，评估时 target_prompt 最好写成 "a smiling person"
    source_prompt = "a person" 
    target_prompt = "a smiling person" 
    
    # ====== 3. 初始化模型 ======
    print("正在加载 CLIP 模型 ...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-L/14", device=device)
    
    # ====== 4. 获取所有输出图像并处理映射 ======
    edit_images = glob.glob(os.path.join(edit_dir, "*.png"))
    if not edit_images:
        raise FileNotFoundError(f"在 {edit_dir} 中没有找到任何 .png 图像，请检查路径。")
    
    scores = []
    print(f"找到 {len(edit_images)} 张测试视图，开始计算 CTIDS...")
    
    for edit_img_path in tqdm(edit_images):
        # 提取文件名数字，例如 "0.png" -> 0
        basename = os.path.basename(edit_img_path)
        idx_str = basename.split('.')[0]
        
        # 容错：跳过可能存在的非纯数字命名的文件（如 rgb.png, depth.png）
        if not idx_str.isdigit():
            continue
            
        idx = int(idx_str)
        
        # 映射回原图名称：0 -> frame_00001.jpg
        orig_idx = idx + 1
        orig_img_name = f"frame_{orig_idx:05d}.jpg"
        orig_img_path = os.path.join(orig_dir, orig_img_name)
        
        if not os.path.exists(orig_img_path):
            print(f"\n[警告] 找不到对应的原图: {orig_img_path}，跳过此视角。")
            continue
            
        # 计算得分
        score = calculate_ctids_batch(model, preprocess, device, orig_img_path, edit_img_path, source_prompt, target_prompt)
        scores.append(score)

    # ====== 5. 输出最终定量指标 ======
    if scores:
        avg_score = sum(scores) / len(scores)
        print("\n" + "="*50)
        print(f"评估完成！共成功计算 {len(scores)} 个视角。")
        print(f"原语义: '{source_prompt}' -> 目标语义: '{target_prompt}'")
        print(f"【平均 CTIDS 得分】: {avg_score:.4f}")
        print("="*50)
    else:
        print("\n[错误] 没有成功计算任何视角的得分，请检查文件映射逻辑。")