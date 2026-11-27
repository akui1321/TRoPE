# TRoPE: Topology-aware Relative Positional Encoding for 4D Generation

<a href='https://akui1321.github.io/TRoPE/'><img src='https://img.shields.io/badge/Project-Page-green'></a>
<a href='https://arxiv.org/pdf/2611.23933'><img src='https://img.shields.io/badge/Paper-arXiv-red'></a>
<a href='https://huggingface.co/chengzgui/TRoPE'><img src='https://img.shields.io/badge/Weights-Hugging%20Face-yellow'></a>
<a href='https://huggingface.co/datasets/chengzgui/MeshSticking-4D'><img src='https://img.shields.io/badge/Dataset-MeshSticking--4D-yellow'></a>

This repo provides the official implementation of **TRoPE**, a topology-aware relative positional encoding for video-to-4D mesh generation. Given a reference mesh and a monocular video, TRoPE makes mesh connectivity explicit in motion retrieval to reduce sticking artifacts and improve motion fidelity.

![teaser](./assets/teaser.png)

## Installation

TRoPE builds upon [Motion 3-to-4](https://github.com/Inception3D/Motion324), which serves as the base model. We recommend Python 3.11, PyTorch 2.4.1 and CUDA 12.4, following the Motion324 environment.

Run the following commands from the TRoPE repository root:

```bash
# Create a conda environment
conda create -n trope python=3.11
conda activate trope

# Prepare Motion324
git clone https://github.com/Inception3D/Motion324.git ../Motion324
git -C ../Motion324 checkout 6dc121d81c58ebd06aae8c071c553b742b04c28e

# Install dependencies
pip install -r ../Motion324/requirements.txt
pip install -r requirements.txt
```

## Usage

Download the pretrained TRoPE checkpoint from [Hugging Face](https://huggingface.co/chengzgui/TRoPE) and run the example below:

```bash
hf download chengzgui/TRoPE TRoPE.pt --local-dir checkpoints

python src/trope.py \
  --motion324-root ../Motion324 \
  --checkpoint checkpoints/TRoPE.pt \
  --mesh examples/0/mesh.glb \
  --video examples/0/video.mp4 \
  --no-segmentation \
  --output outputs/0
```

The results are saved to `outputs/0`, including the mesh sequence in `meshes/` and trajectories in `prediction.npz`. Exported meshes use the input mesh coordinates; NPZ trajectories use Motion324's normalized coordinates.

The default uses 12 driving frames. Use `--frames`, `--start-frame` and `--stride` to select a different interval.

Render the output mesh sequence from different views using [Blender 4.4](https://www.blender.org/download/):

```bash
blender --background --factory-startup --python src/render.py -- \
  --input outputs/0/meshes --output outputs/0/renders \
  --views -20 70 160 250 --elevation 15 --fps 6
```

## Prepare Data

For inference, place the following inputs in one folder:

- `mesh.glb`: the reference mesh corresponding to the first selected video frame.
- `video.mp4`: the driving video. A directory of RGB images is also supported.

You can find an example setup in `./examples/0`. For a video already prepared with a black background, add `--no-segmentation`.

For training, download [MeshSticking-4D](https://huggingface.co/datasets/chengzgui/MeshSticking-4D) and extract the training split:

```bash
hf download chengzgui/MeshSticking-4D --repo-type dataset \
  --include download.py downloads.json samples.csv --local-dir MeshSticking-4D
python MeshSticking-4D/download.py --split train --output data
```

The downloader generates `data/train_weighted.lst`. For a training subset, follow the instructions on the dataset page and use `data/train_subset_weighted.lst`.

Training data follows this layout:

```text
data/
├── pcds/<name>_pointclouds/
│   ├── faces.npy
│   ├── uv_face_texture.npz
│   └── frame_*.npy
└── images/<name>_images/
    └── camera_*/frame_*.jpg
```

Each line in the split list contains one `<name>`. Mesh frames must share vertex indexing, and image filenames must match the mesh frame numbers. The UV file contains `face_uvs` and `texture_array`. PNG images are also supported.

## Training

Download the original Motion324 checkpoint from its [model page](https://huggingface.co/River-Chen/Motion324/tree/main), then fine-tune TRoPE:

```bash
hf download River-Chen/Motion324 ckpt_0000000000060000.pt --local-dir checkpoints/Motion324

python src/train.py \
  --motion324-root ../Motion324 \
  --init-checkpoint checkpoints/Motion324/ckpt_0000000000060000.pt \
  --data-root data \
  --train-split data/train_weighted.lst \
  --output outputs/train
```

Training settings are provided in `configs/trope.yaml`. Add `--val-split /path/to/val.lst` to save `best.pt` by validation coordinate MSE.

## Evaluation

We provide the six correspondence-based metrics (EucD, WVE, FMVE, EETE25, SFR and MSD) under `eval/`.

```bash
python eval/evaluate.py \
  --prediction outputs/0/prediction.npz \
  --target /path/to/ground_truth.npz \
  --output outputs/0/metrics.json
```

Prepare predictions as `prediction: [T, V, 3]` and ground truth as `gt: [T, V, 3]` with `faces: [F, 3]` in NPZ files. Predictions and ground truth must use the same coordinates, frames and vertex indexing. Directories with matching NPZ filenames can also be evaluated.

If the GT file includes `pairs: [P, 2]` and `events: [E, 3]`, the evaluator uses those events. Each event is `(pair_index, contact_frame, separation_frame)`. Otherwise, events are constructed from GT trajectories and reference connectivity. Distance metrics are reported as normalized distance × 1,000, and SFR as a percentage.

## Notes

- Add `--seam-consistency` during inference to apply the reference seam displacement averaging used on Motion324-Subset.
- Third-party code, pretrained models, and benchmarks remain subject to their respective licenses and applicable terms of use.
- If you have questions or find bugs, feel free to open an issue or email the first author (chengzhuogui@zju.edu.cn).

## Acknowledgements

Our repo is built on top of several awesome projects and works, including [Motion 3-to-4](https://github.com/Inception3D/Motion324) and [R-DMesh](https://github.com/Tencent-Hunyuan/R-DMesh).

## Cite

If you find TRoPE useful for your research and applications, please cite us using this BibTeX:

```bibtex
@article{gui2026trope,
  title={{TRoPE}: Topology-aware Relative Positional Encoding for {4D} Generation},
  author={Gui, Chengzhuo and Zhou, Zhenglin and Ma, Fan and Yang, Zongxin and Yang, Yi},
  journal={arXiv preprint arXiv:2611.23933},
  year={2026},
}
```
