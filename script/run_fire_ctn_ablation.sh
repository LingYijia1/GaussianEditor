#!/bin/bash
set -e 

echo "================================================="
echo "【CTN 草地起火】任务 1/3: Baseline (无物理约束, 仅靠 geo=5 软锁)"
echo "底层逻辑: 测试在 ControlNet 引擎下，2000 步是否足以撕裂草地几何。"
echo "================================================="
python launch.py --config configs/edit-ctn.yaml --train --gpu 3 \
    name="bicycle-fire-ctn-baseline" \
    system.constraint_mode="none" \
    trainer.max_steps=2000 \
    system.cache_dir="ground_fire" \
    system.seg_prompt="grass" \
    system.prompt_processor.prompt="make the grass on fire" \
    system.max_densify_percent=0.01 \
    system.anchor_weight_init_g0=1 \
    system.anchor_weight_init=0.5 \
    system.anchor_weight_multiplier=1.5 \
    system.loss.lambda_anchor_color=0 \
    system.loss.lambda_anchor_geo=5 \
    system.loss.lambda_anchor_scale=5 \
    system.loss.lambda_anchor_opacity=0 \
    system.densify_from_iter=100 \
    system.densify_until_iter=2000 \
    system.densification_interval=300 \
    data.source="/home/lingyijia/GaussianEditor/dataset/bicycle" \
    system.gs_source="/home/lingyijia/GaussianEditor/dataset/bicycle/point_cloud/iteration_7000/point_cloud.ply" \
    system.loggers.wandb.enable=false

echo "================================================="
echo "【CTN 草地起火】任务 2/3: Depth 单流约束"
echo "================================================="
python launch.py --config configs/edit-ctn.yaml --train --gpu 3 \
    name="bicycle-fire-ctn-depth" \
    system.constraint_mode="depth" \
    trainer.max_steps=2000 \
    system.cache_dir="ground_fire" \
    system.seg_prompt="grass" \
    system.prompt_processor.prompt="make the grass on fire" \
    system.max_densify_percent=0.01 \
    system.anchor_weight_init_g0=1 \
    system.anchor_weight_init=0.5 \
    system.anchor_weight_multiplier=1.5 \
    system.loss.lambda_anchor_color=0 \
    system.loss.lambda_anchor_geo=5 \
    system.loss.lambda_anchor_scale=5 \
    system.loss.lambda_anchor_opacity=0 \
    system.densify_from_iter=100 \
    system.densify_until_iter=2000 \
    system.densification_interval=300 \
    data.source="/home/lingyijia/GaussianEditor/dataset/bicycle" \
    system.gs_source="/home/lingyijia/GaussianEditor/dataset/bicycle/point_cloud/iteration_7000/point_cloud.ply" \
    system.loggers.wandb.enable=false

echo "================================================="
echo "【CTN 草地起火】任务 3/3: Ours (Depth+Normal 双流约束)"
echo "底层逻辑: 验证双流约束是否能在 ControlNet 跨引擎赛道中，依然提供完美的表面张力。"
echo "================================================="
python launch.py --config configs/edit-ctn.yaml --train --gpu 3 \
    name="bicycle-fire-ctn-ours" \
    system.constraint_mode="depth_normal" \
    trainer.max_steps=2000 \
    system.cache_dir="ground_fire" \
    system.seg_prompt="grass" \
    system.prompt_processor.prompt="make the grass on fire" \
    system.max_densify_percent=0.01 \
    system.anchor_weight_init_g0=1 \
    system.anchor_weight_init=0.5 \
    system.anchor_weight_multiplier=1.5 \
    system.loss.lambda_anchor_color=0 \
    system.loss.lambda_anchor_geo=5 \
    system.loss.lambda_anchor_scale=5 \
    system.loss.lambda_anchor_opacity=0 \
    system.densify_from_iter=100 \
    system.densify_until_iter=2000 \
    system.densification_interval=300 \
    data.source="/home/lingyijia/GaussianEditor/dataset/bicycle" \
    system.gs_source="/home/lingyijia/GaussianEditor/dataset/bicycle/point_cloud/iteration_7000/point_cloud.ply" \
    system.loggers.wandb.enable=false

echo "================================================="
echo "CTN 跨引擎赛道：草地起火消融实验执行完毕！"
echo "================================================="