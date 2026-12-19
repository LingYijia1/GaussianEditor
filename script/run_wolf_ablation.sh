#!/bin/bash
set -e 

echo "================================================="
echo "【狼人 Werewolf】任务 1/3: Baseline (无约束, 仅靠 geo=50 维持)"
echo "================================================="
python launch.py --config configs/edit-n2n.yaml --train --gpu 2 \
    name="face-werewolf-baseline" \
    system.constraint_mode="none" \
    trainer.max_steps=5000 \
    system.prompt_processor.prompt="Turn him into a werewolf" \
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

echo "================================================="
echo "【狼人 Werewolf】任务 2/3: Depth 约束"
echo "================================================="
python launch.py --config configs/edit-n2n.yaml --train --gpu 2 \
    name="face-werewolf-depth" \
    system.constraint_mode="depth" \
    trainer.max_steps=5000 \
    system.prompt_processor.prompt="Turn him into a werewolf" \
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

echo "================================================="
echo "【狼人 Werewolf】任务 3/3: Ours (Depth+Normal 约束)"
echo "================================================="
python launch.py --config configs/edit-n2n.yaml --train --gpu 2 \
    name="face-werewolf-ours" \
    system.constraint_mode="depth_normal" \
    trainer.max_steps=5000 \
    system.prompt_processor.prompt="Turn him into a werewolf" \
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

echo "================================================="
echo "狼人消融实验执行完毕！"
echo "================================================="