#!/bin/bash

# 底层逻辑：设置遇到任何错误（如某一个任务显存 OOM 溢出）就立刻终止整个脚本，防止后续任务基于错误状态强行运行。
set -e 

echo "================================================="
echo "任务 1/3: 启动 Baseline (无约束)"
echo "================================================="
python launch.py --config configs/edit-n2n.yaml --train --gpu 3 \
    name="face-clown-baseline" \
    system.constraint_mode="none" \
    data.source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face" \
    system.gs_source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face/face.ply" \
    trainer.max_steps=5000 \
    system.prompt_processor.prompt="Turn him into a clown" \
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
    system.loggers.wandb.enable=false

echo "================================================="
echo "任务 2/3: 启动 Depth 约束"
echo "================================================="
python launch.py --config configs/edit-n2n.yaml --train --gpu 3 \
    name="face-clown-depth" \
    system.constraint_mode="depth" \
    data.source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face" \
    system.gs_source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face/face.ply" \
    trainer.max_steps=5000 \
    system.prompt_processor.prompt="Turn him into a clown" \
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
    system.loggers.wandb.enable=false

echo "================================================="
echo "任务 3/3: 启动 Depth+Normal 约束 (Ours)"
echo "================================================="
python launch.py --config configs/edit-n2n.yaml --train --gpu 3 \
    name="face-clown-depth-normal" \
    system.constraint_mode="depth_normal" \
    data.source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face" \
    system.gs_source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face/face.ply" \
    trainer.max_steps=5000 \
    system.prompt_processor.prompt="Turn him into a clown" \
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
    system.loggers.wandb.enable=false

echo "================================================="
echo "所有消融实验已全部执行完毕！"
echo "================================================="