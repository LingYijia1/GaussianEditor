#!/bin/bash

# 遇到错误立刻阻断退出
set -e 

# 定义 7 个要跑的文本指令 (Prompts)
PROMPTS=(
    "Turn him into a zombie."
    "Turn him into a werewolf"
    "Turn him into an old lady"
    "Turn him into Hulk"
    "Turn him into elf"
    "Turn him into Albert Einstein"
    "Turn him into a clown"
)

# 定义对应的简写名称 (用于生成整洁的输出文件夹名)
NAMES=(
    "zombie"
    "werewolf"
    "old_lady"
    "hulk"
    "elf"
    "einstein"
    "clown"
)

echo "=================================================================="
echo "开始执行批量测试任务 (共 7 个场景)"
echo "全局配置: Ours (Depth+Normal), GPU: 1, Steps: 2000, 物理锁: geo=50"
echo "=================================================================="

# 循环遍历并依次执行
for i in "${!PROMPTS[@]}"; do
    CURRENT_PROMPT="${PROMPTS[$i]}"
    SHORT_NAME="${NAMES[$i]}"
    EXP_NAME="face-${SHORT_NAME}-ours-2000"

    echo ""
    echo ">>> 正在启动任务 [$((i+1))/7]: ${CURRENT_PROMPT}"
    echo ">>> 输出文件夹名称: ${EXP_NAME}"
    echo "------------------------------------------------------------------"

    python -u launch.py --config configs/edit-n2n.yaml --train --gpu 1 \
        name="${EXP_NAME}" \
        system.constraint_mode="depth_normal" \
        trainer.max_steps=2000 \
        system.prompt_processor.prompt="${CURRENT_PROMPT}" \
        system.seg_prompt="man" \
        system.max_densify_percent=0.01 \
        system.anchor_weight_init_g0=0.05 \
        system.anchor_weight_init=0.1 \
        system.anchor_weight_multiplier=1.3 \
        system.gs_lr_scaler=5 \
        system.gs_final_lr_scaler=5 \
        system.color_lr_scaler=5 \
        system.opacity_lr_scaler=2 \
        system.scaling_lr_scaler=2 \
        system.rotation_lr_scaler=2 \
        system.loss.lambda_anchor_color=0 \
        system.loss.lambda_anchor_geo=50 \
        system.loss.lambda_anchor_scale=50 \
        system.loss.lambda_anchor_opacity=50 \
        system.densify_from_iter=100 \
        system.densify_until_iter=1501 \
        system.densification_interval=100 \
        data.source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face" \
        system.gs_source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face/face.ply" \
        system.loggers.wandb.enable=false

    echo "------------------------------------------------------------------"
    echo "任务 [$((i+1))/7]: ${CURRENT_PROMPT} 执行完毕！"
done

echo "=================================================================="
echo "所有 7 个编辑任务已顺利完成！"
echo "=================================================================="