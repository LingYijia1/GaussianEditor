#!/bin/bash

# 设置遇到任何错误立刻终止脚本
set -e 

echo "================================================="
echo "任务 1/3: 启动 Baseline (无约束)"
echo "================================================="
python launch.py --config configs/edit-n2n.yaml --train --gpu 3 \
    name="face-lady-baseline" \
    system.constraint_mode="none" \
    data.source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face" \
    system.gs_source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face/face.ply" \
    system.seg_prompt="face" \
    system.prompt_processor.prompt="Turn him into an old lady" \
    trainer.max_steps=5000 \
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
echo "任务 2/3: 启动 Depth 约束 "
echo "================================================="
python launch.py --config configs/edit-n2n.yaml --train --gpu 3 \
    name="face-lady-depth" \
    system.constraint_mode="depth" \
    data.source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face" \
    system.gs_source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face/face.ply" \
    system.seg_prompt="face" \
    system.prompt_processor.prompt="Turn him into an old lady" \
    trainer.max_steps=5000 \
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
echo "任务 3/3: 启动 Depth+Normal 约束 (Ours) "
echo "================================================="
python launch.py --config configs/edit-n2n.yaml --train --gpu 3 \
    name="face-lady-depth-normal" \
    system.constraint_mode="depth_normal" \
    data.source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face" \
    system.gs_source="/home/lingyijia/GaussianEditor/data/InstructNeRF2NeRF_PLY_Files/face/face.ply" \
    system.seg_prompt="face" \
    system.prompt_processor.prompt="Turn him into an old lady" \
    trainer.max_steps=5000 \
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
echo "老奶奶特征迁移任务的消融实验已全部执行完毕！"
echo "================================================="