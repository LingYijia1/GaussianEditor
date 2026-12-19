import os
import glob
import json
import torch
import clip
import csv  # 新增
from PIL import Image
import torch.nn.functional as F
from tqdm import tqdm
from collections import defaultdict

def get_normalized_features(model, preprocess, img_path, device, is_concatenated=False):
    """提取图像特征并进行 L2 归一化。"""
    img_pil = Image.open(img_path).convert("RGB")
    
    if is_concatenated:
        W_total, H = img_pil.size
        W = H 
        img_pil = img_pil.crop((0, 0, W, H))

    img = preprocess(img_pil).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = model.encode_image(img)
        feat = feat / feat.norm(dim=1, keepdim=True)
    return feat

def evaluate_single_experiment(exp_data, model, preprocess, device):
    """处理单个实验并返回各算法的指标字典"""
    source_prompt = exp_data["source_prompt"]
    target_prompt = exp_data["target_prompt"]
    orig_dir = exp_data["orig_dir"]
    ablation_paths = exp_data["ablation_paths"]

    with torch.no_grad():
        text_orig_token = clip.tokenize([source_prompt]).to(device)
        feat_text_orig = model.encode_text(text_orig_token)
        feat_text_orig = feat_text_orig / feat_text_orig.norm(dim=1, keepdim=True)
        
        text_edit_token = clip.tokenize([target_prompt]).to(device)
        feat_text_target = model.encode_text(text_edit_token)
        feat_text_target = feat_text_target / feat_text_target.norm(dim=1, keepdim=True)
        
        delta_T = feat_text_target - feat_text_orig

    results = {}

    for method_name, edit_dir in ablation_paths.items():
        if not os.path.exists(edit_dir):
            continue
            
        edit_images = glob.glob(os.path.join(edit_dir, "*.png"))
        if not edit_images:
            continue

        clip_sim_list, ctids_list, delta_I_list = [], [], []

        for edit_img_path in tqdm(edit_images, desc=f"Evaluating {method_name}", leave=False):
            basename = os.path.basename(edit_img_path)
            idx_str = basename.split('.')[0]
            if not idx_str.isdigit(): continue
                
            orig_idx = int(idx_str) + 1
            orig_img_path = os.path.join(orig_dir, f"frame_{orig_idx:05d}.jpg")
            
            if not os.path.exists(orig_img_path): continue

            feat_orig = get_normalized_features(model, preprocess, orig_img_path, device, is_concatenated=False)
            feat_edit = get_normalized_features(model, preprocess, edit_img_path, device, is_concatenated=True)
            
            sim_clip = F.cosine_similarity(feat_edit, feat_text_target, dim=1).item()
            clip_sim_list.append(sim_clip)

            delta_I = feat_edit - feat_orig
            sim_dir = F.cosine_similarity(delta_I, delta_T, dim=1).item()
            ctids_list.append(sim_dir)
            delta_I_list.append(delta_I)

        if not clip_sim_list:
            continue

        delta_I_stack = torch.cat(delta_I_list, dim=0)
        delta_I_norm = F.normalize(delta_I_stack, p=2, dim=1)
        similarity_matrix = torch.mm(delta_I_norm, delta_I_norm.t())
        
        N = similarity_matrix.shape[0]
        mask = torch.ones((N, N), dtype=torch.bool, device=device)
        mask.fill_diagonal_(False)
        cdc_score = similarity_matrix[mask].mean().item()

        results[method_name] = {
            "CTIDS": sum(ctids_list) / len(ctids_list),
            "CLIP_Sim": sum(clip_sim_list) / len(clip_sim_list),
            "CDC": cdc_score
        }

    return results

if __name__ == "__main__":
    # 配置路径
    json_path = "/home/lingyijia/GaussianEditor/evaluate/eval_config.json"
    detail_csv_path = "evaluation_details.csv"
    summary_csv_path = "evaluation_summary.csv"

    with open(json_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    experiments = config.get("experiments", [])
    if not experiments:
        print("Error: No experiments found.")
        exit()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-L/14", device=device)
    model.eval()

    global_metrics = defaultdict(lambda: defaultdict(list))

    # 初始化详细结果 CSV
    with open(detail_csv_path, 'w', newline='', encoding='utf-8') as f_detail:
        writer_detail = csv.writer(f_detail)
        writer_detail.writerow(["Task Name", "Method", "CTIDS", "CLIP_Sim", "CDC"])

        for exp in experiments:
            task_name = exp.get("task_name", "Unknown Task")
            print(f"\nProcessing Task: {task_name}")

            exp_results = evaluate_single_experiment(exp, model, preprocess, device)
            
            for method_name, metrics in exp_results.items():
                # 写入 CSV 每一行
                writer_detail.writerow([
                    task_name, 
                    method_name, 
                    f"{metrics['CTIDS']:.4f}", 
                    f"{metrics['CLIP_Sim']:.4f}", 
                    f"{metrics['CDC']:.4f}"
                ])
                
                # 累加全局数据
                global_metrics[method_name]["CTIDS"].append(metrics['CTIDS'])
                global_metrics[method_name]["CLIP_Sim"].append(metrics['CLIP_Sim'])
                global_metrics[method_name]["CDC"].append(metrics['CDC'])

    # 处理并保存全局汇总结果
    print(f"\nFinal Summary saved to {summary_csv_path}")
    with open(summary_csv_path, 'w', newline='', encoding='utf-8') as f_summary:
        writer_summary = csv.writer(f_summary)
        writer_summary.writerow(["Method", "Avg CTIDS", "Avg CLIP_Sim", "Avg CDC"])

        for method_name, metrics_dict in global_metrics.items():
            avg_ctids = sum(metrics_dict["CTIDS"]) / len(metrics_dict["CTIDS"])
            avg_clip_sim = sum(metrics_dict["CLIP_Sim"]) / len(metrics_dict["CLIP_Sim"])
            avg_cdc = sum(metrics_dict["CDC"]) / len(metrics_dict["CDC"])
            
            writer_summary.writerow([
                method_name, 
                f"{avg_ctids:.4f}", 
                f"{avg_clip_sim:.4f}", 
                f"{avg_cdc:.4f}"
            ])
            print(f"Method: {method_name:<20} | CTIDS: {avg_ctids:.4f} | CLIP: {avg_clip_sim:.4f} | CDC: {avg_cdc:.4f}")