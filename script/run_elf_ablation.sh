#!/bin/bash

# 设置遇到错误立即停止
set -e 

echo "================================================="
echo "任务 1/3: 启动 Baseline (无约束，仅靠官方 Anchor 维持)"
echo "底层逻辑: 测试在 geo=50 的极限拉扯下，5000 步是否会发生微观撕裂。"
echo "================================================="
python launch.py --config configs/edit-n2n.yaml --train --gpu 1 \
    name="face-elf-baseline" \
    system.constraint_mode="none" \
    trainer.max_steps=5000 \
    system.prompt_processor.prompt="Turn him into elf" \
    system.seg_prompt="man" \
    system.max_densify_percent=0.03 \
    system.anchor_weight_init_g0=0.0 \
    system.anchor_weight_init=0.02 \
    system.anchor_weight_multiplier=1.3 \
    system.loss.lambda_anchor_color=5 \
    system.loss.lambda_anchor_geo=50 \
    system.loss.lambda_anchor_scale=50 \
    system.loss.lambda_anchor_opacity=50 \
    system.densify_from_iter=100 \
    system.densify_until_iter=5000 \
    system.densification_interval=300 \
    data.source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face" \
    system.gs_source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face/face.ply" \
    system.loggers.wandb.enable=false

echo "================================================="
echo "任务 2/3: 启动 Depth 约束 (单流约束)"
echo "================================================="
python launch.py --config configs/edit-n2n.yaml --train --gpu 1 \
    name="face-elf-depth" \
    system.constraint_mode="depth" \
    trainer.max_steps=5000 \
    system.prompt_processor.prompt="Turn him into elf" \
    system.seg_prompt="man" \
    system.max_densify_percent=0.03 \
    system.anchor_weight_init_g0=0.0 \
    system.anchor_weight_init=0.02 \
    system.anchor_weight_multiplier=1.3 \
    system.loss.lambda_anchor_color=5 \
    system.loss.lambda_anchor_geo=50 \
    system.loss.lambda_anchor_scale=50 \
    system.loss.lambda_anchor_opacity=50 \
    system.densify_from_iter=100 \
    system.densify_until_iter=5000 \
    system.densification_interval=300 \
    data.source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face" \
    system.gs_source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face/face.ply" \
    system.loggers.wandb.enable=false

echo "================================================="
echo "任务 3/3: 启动 Depth+Normal 约束 (Ours)"
echo "底层逻辑: 在同样的 geo=50 约束下，验证双流约束能否赋予模型表面张力，防止撕裂。"
echo "================================================="
python launch.py --config configs/edit-n2n.yaml --train --gpu 1 \
    name="face-elf-ours" \
    system.constraint_mode="depth_normal" \
    trainer.max_steps=5000 \
    system.prompt_processor.prompt="Turn him into elf" \
    system.seg_prompt="man" \
    system.max_densify_percent=0.03 \
    system.anchor_weight_init_g0=0.0 \
    system.anchor_weight_init=0.02 \
    system.anchor_weight_multiplier=1.3 \
    system.loss.lambda_anchor_color=5 \
    system.loss.lambda_anchor_geo=50 \
    system.loss.lambda_anchor_scale=50 \
    system.loss.lambda_anchor_opacity=50 \
    system.densify_from_iter=100 \
    system.densify_until_iter=5000 \
    system.densification_interval=300 \
    data.source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face" \
    system.gs_source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face/face.ply" \
    system.loggers.wandb.enable=false

echo "================================================="
echo "精灵 (Elf) 严格控制变量消融实验执行完毕！"
echo "================================================="