# Geometry-Guided Text Editing of 3D Gaussian Scenes

This project extends GaussianEditor with monocular depth and depth-derived normal guidance for instruction-based 3D Gaussian editing. [Upstream GaussianEditor](https://github.com/buaacyw/GaussianEditor) · [License](LICENSE.txt)

## Install

On a Linux machine with an NVIDIA GPU, clone the repository using a GitHub account that has access and create the Conda environment.

~~~bash
git clone https://github.com/LingYijia1/GaussianEditor.git
cd GaussianEditor
conda env create -f environment.yaml
conda activate GaussianEditor
~~~

## Edit a scene

Set SCENE_DIR to the directory containing the input images and COLMAP reconstruction. Set GAUSSIAN_PLY to its pretrained 3DGS point cloud in PLY format.

~~~bash
SCENE_DIR="/path/to/face"
GAUSSIAN_PLY="/path/to/face.ply"

python launch.py --config configs/edit-n2n.yaml --train --gpu 0 \
  name=face-smile \
  "data.source=$SCENE_DIR" \
  "system.gs_source=$GAUSSIAN_PLY" \
  system.seg_prompt=man \
  "system.prompt_processor.prompt=Make him smile" \
  system.constraint_mode=depth_normal \
  trainer.max_steps=1500
~~~

Use the same inputs and prompt for all three modes when comparing the geometry losses.

| Mode | Geometry guidance |
| --- | --- |
| none | No depth or normal loss |
| depth | Depth loss |
| depth_normal | Depth and normal losses |

The ablation scripts use paths and GPU IDs from the original server. Update those values before running a script.

~~~bash
bash script/run_hulk_ablation.sh
~~~

## Evaluate edited views

Set the source and edited render paths in [evaluate/eval_config.json](evaluate/eval_config.json), then set the config path in [evaluate/eval_all.py](evaluate/eval_all.py) to match your checkout.

~~~bash
python evaluate/eval_all.py
~~~

The evaluator writes per-task and averaged CLIP similarity, CTIDS, and CDC to CSV files in the current directory.
