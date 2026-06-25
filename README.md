# OmniDRC

OmniDRC is an early-stage design rule checking (DRC) hotspot prediction framework for VLSI physical design. It predicts a tile-wise DRC risk map from physical layout features and combines omnidirectional congestion perception, topology-numerical collaborative optimization, and physical variation robustness.

This repository contains the training and evaluation code used for OmniDRC on the CircuitNet-N28 DRC task.

## Highlights

- **Omnidirectional congestion perception** with four-order row/column selective scanning.
- **Topology-numerical collaborative optimization** with Smooth L1 and Dice losses.
- **Physical variation robustness** with layout-preserving geometric transformations and Gaussian blur.
- Support for ablation modes including `noscan`, `1dir`, `bi1d`, `rowcol`, and `4dir`.

## Repository Structure

```text
OmniDRC/
|-- datasets/              # Dataset loaders and augmentation pipeline
|-- files/                 # Train/test split files for CircuitNet N14/N28
|-- models/                # OmniDRC model and baseline model definitions
|-- utils/                 # Config, loss, and metric utilities
|-- configs/               # Example JSON configuration files
|-- pretrained_weights/    # Put pretrained checkpoints here, not tracked by git
|-- work_dir/              # Training/testing outputs, not tracked by git
|-- train.py               # Training entry point
|-- test.py                # Evaluation entry point
|-- Run_Train_and_Test.py  # Experiment workflow helper
|-- harvest_sota_metrics.py
|-- requirements.txt
`-- environment.yml
```

## Environment

The original experiments were run with Python 3.8, PyTorch 2.4.1, CUDA 11.8, `mamba-ssm`, `causal-conv1d`, and `mmcv-full`.

A typical conda setup is:

```bash
conda create -n omnidrc python=3.8 -y
conda activate omnidrc
conda install -y pytorch==2.4.1 torchvision torchaudio==2.4.1 pytorch-cuda=11.8 -c pytorch -c nvidia
pip install -r requirements.txt
```

Alternatively, create the base conda environment from `environment.yml` and then install the pip dependencies:

```bash
conda env create -f environment.yml
conda activate omnidrc
pip install -r requirements.txt
```

`mamba-ssm`, `causal-conv1d`, and `mmcv-full` are sensitive to CUDA/PyTorch versions. If installation fails, install the wheel versions that match your CUDA, PyTorch, and Python versions.

## Data Preparation

OmniDRC uses the DRC task of CircuitNet-N28. Download the DRC data from the official CircuitNet project and organize it as:

```text
data/CircuitNet/N28/DRC/
|-- feature/
|   |-- *.npy
|   `-- ...
`-- label/
    |-- *.npy
    `-- ...
```

The split files in `files/` contain relative paths such as:

```text
feature/example.npy,label/example.npy
```

If your data is stored elsewhere, pass `--dataroot /path/to/CircuitNet/N28/DRC` when running training or testing.

## Pretrained Backbone

The default configuration looks for an optional VMamba checkpoint at:

```text
pretrained_weights/vmamba_tiny_e292.pth
```

If this file is absent, OmniDRC prints a warning and trains from scratch. For reproducing the paper setting, place the VMamba checkpoint at the default path or override it with:

```bash
--load_ckpt_path /path/to/vmamba_tiny_e292.pth
```

Checkpoint files are intentionally not tracked by git. If pretrained or trained weights need to be shared, use a GitHub Release, cloud drive, or model-hosting link instead of committing `.pth` files to the repository.

## Training

Train OmniDRC with the default N28 configuration:

```bash
python train.py \
  --task drc_mamba_unet \
  --dataroot data/CircuitNet/N28/DRC \
  --save_path work_dir/omnidrc_n28/train \
  --loss_type HybridLoss \
  --l1_loss_weight 1.0 \
  --dice_loss_weight 20.0 \
  --smooth_l1_beta 1.0 \
  --aug_pipeline Flip Rotation GaussianBlur \
  --scan_mode 4dir
```

You can also load the example JSON configuration:

```bash
python train.py --arg_file configs/omnidrc_n28.json --save_path work_dir/omnidrc_n28/train
```

## Evaluation

Evaluate a trained checkpoint:

```bash
python test.py \
  --task drc_mamba_unet \
  --dataroot data/CircuitNet/N28/DRC \
  --pretrained work_dir/omnidrc_n28/train/model_iters_final.pth \
  --save_path work_dir/omnidrc_n28/test \
  --plot_roc
```

When `--plot_roc` is enabled, predictions and `roc_prc.csv` are generated for ROC/PRC analysis.

## TPR at 5% FPR

For comparison with CircuitNet-style DRC hotspot prediction results, report TPR under `FPR <= 5%` from the generated `roc_prc.csv`:

```bash
python harvest_sota_metrics.py --help
```

If your version of the script does not expose command-line arguments, edit the experiment list in `harvest_sota_metrics.py` and run it from the repository root.

## Notes

- Dataset files, model checkpoints, and experiment outputs are not included in this repository.
- The train/test split files are provided for reproducibility, but users must download CircuitNet data separately.
- The default task is `drc_mamba_unet`.

## Citation

The paper is under submission. Citation information will be updated after publication.

## Acknowledgements

This implementation builds on public research code and APIs from CircuitNet, PyTorch, VMamba/Mamba-style vision models, and OpenMMLab MMCV.
