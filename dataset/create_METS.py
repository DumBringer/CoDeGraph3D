import math
import os
import random
import shutil
import re
from pathlib import Path

import nibabel as nib

# Reproducibility
RANDOM_SEED = 8989
rng = random.Random(RANDOM_SEED)

# Paths
brats_root = Path("/home/tai/Downloads/MICCAI/MICCAI")
ixi_t2_root = Path("/home/tai/Documents/path/to/ixi_t2_skull_stripped")  # flat folder with *SRI.nii.gz
ixi_t1_root = Path("/home/tai/Documents/path/to/ixi_t1_skull_stripped")  # flat folder with *SRI.nii.gz

output_root_t2 = Path.home() / "Documents/path/to/METS_T2_test"
test_dir_t2 = output_root_t2 / "test"
gt_dir_t2 = output_root_t2 / "gt"
train_dir_t2 = output_root_t2 / "train"
brats_train_dir_t2 = output_root_t2 / "brats_train"

output_root_t1 = Path.home() / "Documents/path/to/METS_T1_test"
test_dir_t1 = output_root_t1 / "test"
gt_dir_t1 = output_root_t1 / "gt"
train_dir_t1 = output_root_t1 / "train"
brats_train_dir_t1 = output_root_t1 / "brats_train"

# Create dirs
for path in [
    output_root_t2,
    test_dir_t2,
    gt_dir_t2,
    train_dir_t2,
    brats_train_dir_t2,
    output_root_t1,
    test_dir_t1,
    gt_dir_t1,
    train_dir_t1,
    brats_train_dir_t1,
]:
    path.mkdir(exist_ok=True)

print(f"Using random seed {RANDOM_SEED}")

PRE_TREATMENT_SHAPE = (240, 240, 155)  # in BraTS-METS 2025
BRATS_SAMPLE_FRACTION = 0.2
IXI_TEST_FRACTION = 0.2
IXI_TRAIN_COUNT = 10000


def get_nifti_shape(path: Path):
    try:
        return nib.load(str(path)).shape
    except Exception as exc:
        print(f"Warning: Failed to read {path}: {exc}")
        return None


def _strip_nii_suffix(name: str) -> str:
    if name.endswith(".nii.gz"):
        return name[: -len(".nii.gz")]
    if name.endswith(".nii"):
        return name[: -len(".nii")]
    return name


def extract_patient_id(path: Path) -> str:
    """Extract IXI patient id from filename."""
    stem = _strip_nii_suffix(path.name)
    match = re.search(r"IXI\d+", stem)
    if match:
        return match.group(0)
    for delimiter in ("-", "_"):
        if delimiter in stem:
            return stem.split(delimiter)[0]
    return stem


# ---- BraTS selection ----
brats_dirs = sorted([p for p in brats_root.iterdir() if p.is_dir()])
pre_treatment_subjects = []
for subj_dir in brats_dirs:
    subj_name = subj_dir.name
    t2_src = subj_dir / f"{subj_name}-t2w.nii.gz"
    t1_src = subj_dir / f"{subj_name}-t1n.nii.gz"
    seg_src = subj_dir / f"{subj_name}-seg.nii.gz"
    if not (t2_src.exists() and t1_src.exists() and seg_src.exists()):
        print(f"Skipping {subj_name}: missing T1, T2 or segmentation")
        continue
    shape = get_nifti_shape(t2_src)
    if shape == PRE_TREATMENT_SHAPE:
        pre_treatment_subjects.append(subj_dir)

print(f"\u2705 Total pre_treatment: {len(pre_treatment_subjects)}")
if not pre_treatment_subjects:
    raise RuntimeError("No pre-treatment BraTS subjects with shape 240x240x155 were found.")

brats_selection_count = max(1, math.floor(len(pre_treatment_subjects) * BRATS_SAMPLE_FRACTION))
selected_brats = rng.sample(pre_treatment_subjects, brats_selection_count)
unselected_brats = [p for p in pre_treatment_subjects if p not in selected_brats]

print(
    f"Selected {len(selected_brats)} / {len(pre_treatment_subjects)} pre-treatment BraTS subjects"
)
selected_brats_names = sorted([p.name for p in selected_brats])
selected_brats_path = output_root_t2 / "selected_brats_subjects.txt"
selected_brats_path.write_text("\n".join(selected_brats_names) + "\n")
print(f"Saved selected BraTS subjects to {selected_brats_path}")
for i, subj_dir in enumerate(sorted(selected_brats, key=lambda p: p.name), 1):
    subj_name = subj_dir.name
    t2_src = subj_dir / f"{subj_name}-t2w.nii.gz"
    t1_src = subj_dir / f"{subj_name}-t1n.nii.gz"
    seg_src = subj_dir / f"{subj_name}-seg.nii.gz"
    t2_dst = os.path.join(test_dir_t2, f"BraTS_{i:03d}_t2w.nii.gz")
    t1_dst = os.path.join(test_dir_t1, f"BraTS_{i:03d}_t1w.nii.gz")
    seg_dst_t2 = os.path.join(gt_dir_t2, f"BraTS_{i:03d}_seg.nii.gz")
    seg_dst_t1 = os.path.join(gt_dir_t1, f"BraTS_{i:03d}_seg.nii.gz")
    print(f"Copying BraTS subject {subj_name} -> {os.path.basename(t2_dst)} / {os.path.basename(t1_dst)}")
    shutil.copy(t2_src, t2_dst)
    shutil.copy(t1_src, t1_dst)
    shutil.copy(seg_src, seg_dst_t2)
    shutil.copy(seg_src, seg_dst_t1)

print(f"Copied {len(selected_brats)} BraTS volumes and masks")

# Save remaining BraTS subjects for training
print(f"\u2705 There are total {len(unselected_brats)} unselected brats")
for subj_dir in sorted(unselected_brats, key=lambda p: p.name):
    subj_name = subj_dir.name
    t2_src = subj_dir / f"{subj_name}-t2w.nii.gz"
    t1_src = subj_dir / f"{subj_name}-t1n.nii.gz"
    seg_src = subj_dir / f"{subj_name}-seg.nii.gz"
    t2_dst = brats_train_dir_t2 / f"{subj_name}-t2w.nii.gz"
    t1_dst = brats_train_dir_t1 / f"{subj_name}-t1w.nii.gz"
    seg_dst_t2 = brats_train_dir_t2 / f"{subj_name}-seg.nii.gz"
    seg_dst_t1 = brats_train_dir_t1 / f"{subj_name}-seg.nii.gz"
    print(f"Saving unselected BraTS subject {subj_name} -> brats_train")
    shutil.copy(t2_src, t2_dst)
    shutil.copy(t1_src, t1_dst)
    shutil.copy(seg_src, seg_dst_t2)
    shutil.copy(seg_src, seg_dst_t1)

# ---- IXI selection ----
t2_candidates = sorted(ixi_t2_root.glob("*.nii.gz"))
t1_candidates = sorted(ixi_t1_root.glob("*.nii.gz"))

if not t2_candidates:
    raise RuntimeError(f"No IXI T2 volumes found. Check t2 root {ixi_t2_root}")
if not t1_candidates:
    raise RuntimeError(f"No IXI T1 volumes found. Check t1 root {ixi_t1_root}")

t2_by_id = {}
for path in t2_candidates:
    patient_id = extract_patient_id(path)
    t2_by_id.setdefault(patient_id, path)

t1_by_id = {}
for path in t1_candidates:
    patient_id = extract_patient_id(path)
    t1_by_id.setdefault(patient_id, path)

matched_ids = sorted(set(t2_by_id) & set(t1_by_id))
if not matched_ids:
    raise RuntimeError("No overlapping IXI patients found between T1 and T2 roots.")

matched_pairs = [(pid, t2_by_id[pid], t1_by_id[pid]) for pid in matched_ids]
rng.shuffle(matched_pairs)

ixi_test_count = max(1, math.floor(len(matched_pairs) * IXI_TEST_FRACTION))
test_ixi_pairs = matched_pairs[:ixi_test_count]
remaining_ixi_pairs = matched_pairs[ixi_test_count:]

if not remaining_ixi_pairs:
    raise RuntimeError(
        "Not enough IXI volumes remaining after selecting the 20% test split."
    )

if len(remaining_ixi_pairs) <= IXI_TRAIN_COUNT:
    train_ixi_pairs = remaining_ixi_pairs
else:
    train_ixi_pairs = rng.sample(remaining_ixi_pairs, IXI_TRAIN_COUNT)

print(f"IXI split -> test: {len(test_ixi_pairs)}, train: {len(train_ixi_pairs)}")
selected_ixi_test_path = output_root_t2 / "selected_ixi_test_subjects.txt"
selected_ixi_train_path = output_root_t2 / "selected_ixi_train_subjects.txt"
selected_ixi_test_names = sorted([pid for pid, _, _ in test_ixi_pairs])
selected_ixi_train_names = sorted([pid for pid, _, _ in train_ixi_pairs])
selected_ixi_test_path.write_text("\n".join(selected_ixi_test_names) + "\n")
selected_ixi_train_path.write_text("\n".join(selected_ixi_train_names) + "\n")
print(f"Saved selected IXI test subjects to {selected_ixi_test_path}")
print(f"Saved selected IXI train subjects to {selected_ixi_train_path}")

for i, (_, t2_src, t1_src) in enumerate(sorted(test_ixi_pairs, key=lambda x: x[0]), 1):
    t2_dst = os.path.join(test_dir_t2, f"IXI_{i:03d}_t2w.nii.gz")
    t1_dst = os.path.join(test_dir_t1, f"IXI_{i:03d}_t1w.nii.gz")
    shutil.copy(t2_src, t2_dst)
    shutil.copy(t1_src, t1_dst)

for i, (_, t2_src, t1_src) in enumerate(sorted(train_ixi_pairs, key=lambda x: x[0]), 1):
    t2_dst = os.path.join(train_dir_t2, f"IXI_train_{i:03d}_t2w.nii.gz")
    t1_dst = os.path.join(train_dir_t1, f"IXI_train_{i:03d}_t1w.nii.gz")
    shutil.copy(t2_src, t2_dst)
    shutil.copy(t1_src, t1_dst)

print(
    "Copied {train_count} IXI volumes to train set".format(
        train_count=len(train_ixi_pairs)
    )
)
