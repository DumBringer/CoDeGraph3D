# CoDeGraph3D and MuSc3D

Official code release for our spotlight paper at MIDL 2026 on 3D brain MRI anomaly detection.

Paper: [Openreview](https://openreview.net/forum?id=ig5Mz0cIL5&filter=excludedInvitations%3AMIDL.io%2F2026%2FConference%2FSubmission282%2F-%2FChat&nesting=3&sort=date-desc)

## Overview

This repository contains two inference pipelines:

- `run_CoDeGraph3D.py`: graph-based anomaly scoring, specially designed for consistent anomalies.
- `run_MuSc3D.py`: simplified direct scoring without graph filtering.

Both methods operate on assembled datasets built from healthy IXI scans and tumor-bearing BraTS-METS scans.

In our current brain MRI experiments, we do not observe consistent enough anomalies to justify the extra graph step. We therefore recommend `run_MuSc3D.py` as the default choice because it is faster and uses less VRAM.

## Repository structure

- `run_CoDeGraph3D.py`: CLI entrypoint for CoDeGraph3D scoring.
- `run_MuSc3D.py`: CLI entrypoint for MuSc3D scoring.
- `benchmark_t2w_monai.py`: evaluation script for patient-level and voxel-level metrics.
- `dataset/create_METS.py`: script used to assemble IXI and BraTS METS datasets for testing dataset.
- `dataset/METS.py`: dataset loader for datasets created in create_METS.py.
- `CoDeGraph3D.py`: main graph-aware processing pipeline.
- `MuSc3D.py`: simplified processing pipeline.

## Installation

We recommend Python 3.10+. (our implementation is tested on Python 3.12)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Data preparation pipeline

The full preprocessing workflow is:

1. Download IXI and BraTS-METS.
2. Register IXI volumes to the SRI24 space.
3. Skull-strip the registered IXI volumes with HD-BET.
4. Build the assembled datasets with `dataset/create_METS.py`.
5. Run `run_MuSc3D.py` or `run_CoDeGraph3D.py` to generate anomaly scores.
6. Run `benchmark_t2w_monai.py` to report the final metrics.

## Required inputs

Before running the scoring scripts, prepare the following:

- BraTS-METS data with subject folders containing `*-t2w.nii.gz`, `*-t1n.nii.gz`, and `*-seg.nii.gz`.
- IXI T2 volumes registered to SRI24 and saved in a flat folder.
- IXI T1 volumes registered to SRI24 and saved in a flat folder if you also want the T1 version of the dataset.
- Skull-stripped IXI volumes produced after registration.

## Preprocessing details

### 1. Download datasets

- IXI: healthy control MRI scans.
- BraTS-METS: metastatic brain tumor MRI samples with segmentation labels.

### 2. Register IXI to SRI24
Register each IXI volume to the SRI24 template using `dataset/registration_sri24.py`. After registration, keep the registered IXI T2 and IXI T1 volumes in flat folders.


### 3. Skull stripping with HD-BET

Run HD-BET after registration. For example:

```bash
hd-bet -i /home/tai/Documents/path/to/ixi_t2 -o /home/tai/Documents/path/to/ixi_t2_skull_stripped
```
-i is the folder of registration IXI volumes, -o is the output folder. Apply the same procedure to the IXI T1 volumes if needed.

### 4. Create the assembled dataset

The dataset generation script currently uses hard-coded paths near the top of `dataset/create_METS.py`, so update those paths before running it.

Example expected inputs for `dataset/create_METS.py`:

- `/home/tai/Documents/path/to/ixi_t2_skull_stripped`
- `/home/tai/Documents/path/to/ixi_t1_skull_stripped`

In particular, check and modify:

- `brats_root`: directly download from MICCAI challenge.
- `ixi_t2_root`: ixi t2 vols from step 3.
- `ixi_t1_root`: ixi t1 vols from step 3.
- `output_root_t2`
- `output_root_t1`

Then run:

```bash
python dataset/create_METS.py
```

This script:

- selects pre-treatment BraTS-METS subjects,
- samples IXI subjects,
- creates assembled datasets between IXI and BraTS-METS with `test`, `gt`, `train`, and `brats_train` folders, where `train` contains healthy IXI scans for unsupervised anomaly detection methods such as DAE, and `brats_train` is used for supervised methods.
- writes selected subject lists for reproducibility.

## Expected dataset layout

For T2 scoring, the generated dataset should look like this:

```text
METS_T2_test/
  test/
    BraTS_001_t2w.nii.gz
    IXI_001_t2w.nii.gz
    ...
  gt/
    BraTS_001_seg.nii.gz
    ...
  train/
    IXI_train_001_t2w.nii.gz
    ...
  brats_train/
    BraTS-MET-xxxxx-000-t2w.nii.gz
    BraTS-MET-xxxxx-000-seg.nii.gz
    ...
```

`dataset/METS.py` expects test images named `*_t2w.nii.gz` or `*_t1w.nii.gz`, with BraTS masks in `gt/` named `*_seg.nii.gz`.

## Run inference

### MuSc3D

Use MuSc3D to generate anomaly scores without graph filtering:

```bash
python run_MuSc3D.py \
  --test-dir /path/to/METS_T2_test/test \
  --gt-dir /path/to/METS_T2_test/gt \
  --output results/musc3d_scores.npz
```

### CoDeGraph3D

Use CoDeGraph3D to generate graph-filtered anomaly scores:

```bash
python run_CoDeGraph3D.py \
  --test-dir /path/to/METS_T2_test/test \
  --gt-dir /path/to/METS_T2_test/gt \
  --output results/codegraph3d_scores.npz
```

Implementation note: the Tukey-fence threshold used by the graph filtering logic is defined in `utils/graph_utils.py` as `TUKEY_FENCE`. If this value is set very high, for example `6` or larger, the graph-based exclusion becomes weak and the behavior of `CoDeGraph3D.py` approaches `MuSc3D.py`.

Both scripts save an `.npz` file with the score array under the key `sorted_score`.

## Run evaluation

After generating anomaly scores, evaluate them with:

```bash
python benchmark_t2w_monai.py \
  --test-dir /path/to/METS_T2_test/test \
  --gt-dir /path/to/METS_T2_test/gt \
  --scores-path results/codegraph3d_scores.npz
```

The evaluation script reports:

- patient-level AUROC,
- patient-level AP,
- patient-level F1,
- voxel-level AUROC,
- voxel-level AP,
- max Dice,
- IoU,
- best threshold.

## Citation

If you use this code or the dataset preparation procedure in your research, please cite our MIDL 2026 spotlight paper and the corresponding IXI, BraTS-METS, SRI24, and HD-BET resources.
