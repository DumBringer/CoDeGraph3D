import numpy as np
import nibabel as nib
import torch
from pathlib import Path
from torch.utils.data import Dataset
from typing import List, Optional


class METSDataset(Dataset):
    """
    Dataset loader for the mixed BraTS/IXI METS collection.

    Parameters
    ----------
    data_dir:
        Directory that contains ``*_t2w.nii.gz`` (preferred) or ``*_t1w.nii.gz``
        volumes. Use the METS ``test`` folder to read BraTS + IXI data, or the METS
        ``train`` folder to read the IXI-only training set.
    gt_dir:
        Directory that stores the BraTS segmentation files. Only required for the
        ``test`` split (or whenever BraTS volumes are present).
    split:
        Either ``"test"`` (default) or ``"train"``. The split only controls validation
        of the provided paths and is recorded so downstream code can modify behaviour.
    num_samples:
        Optional cap on the number of volumes to load. When < 0, every file in
        ``data_dir`` is used.
    quick_experiment:
        When ``True`` the loader automatically selects a handful of samples
        (controlled by ``quick_experiment_count``) so you can quickly verify new
        pipelines without processing the full dataset. Ignored when
        ``num_samples`` is ``None`` so the full set is used.
    quick_experiment_count:
        Number of samples to pick when ``quick_experiment`` is ``True``.
    seed:
        Random seed used when subsampling with ``num_samples`` or quick mode. When
        ``None`` the subset defaults to the lexicographic order of the filenames.
    """

    def __init__(
        self,
        data_dir,
        gt_dir: Optional[str] = None,
        split: str = "test",
        num_samples: Optional[int] = -1,
        quick_experiment: bool = False,
        quick_experiment_count: int = 4,
        seed: Optional[int] = None,
    ):
        self.data_dir = Path(data_dir)
        self.gt_dir = Path(gt_dir) if gt_dir is not None else None
        self.split = split.lower()
        if self.split not in {"test", "train"}:
            raise ValueError("split must be either 'test' or 'train'")
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory {self.data_dir} does not exist")
        if self.split == "test" and self.gt_dir is None:
            raise ValueError("gt_dir must be provided when split='test'")

        modality_files = sorted(self.data_dir.glob("*_t2w.nii.gz"))
        self.modality = "t2w"
        if not modality_files:
            modality_files = sorted(self.data_dir.glob("*_t1w.nii.gz"))
            self.modality = "t1w"

        if not modality_files:
            raise FileNotFoundError(
                f"No volumes matching '*_t2w.nii.gz' or '*_t1w.nii.gz' were found in {self.data_dir}"
            )

        use_all = (num_samples < 0)
        requested = None
        if quick_experiment and not use_all:
            if quick_experiment_count <= 0:
                raise ValueError("quick_experiment_count must be > 0")
            requested = quick_experiment_count
        elif num_samples > 0:
            requested = num_samples

        if use_all:
            requested = None  # explicit for clarity: keep every file

        if requested is not None and requested < len(modality_files):
            rng = np.random.default_rng(seed) if seed is not None else None
            if rng is None:
                selected_indices = range(requested)
            else:
                selected_indices = rng.choice(len(modality_files), size=requested, replace=False)
            modality_files = [modality_files[i] for i in selected_indices]
        elif requested is not None and requested > len(modality_files):
            print(
                f"Requested {requested} samples from {self.data_dir}, "
                f"but only {len(modality_files)} are available. Using all files."
            )

        self.quick_experiment = quick_experiment
        self.samples = self._build_samples(modality_files)

    def _build_samples(self, modality_files) -> List[dict]:
        samples = []
        suffix = f"_{self.modality}"
        for vol_path in modality_files:
            sample_name = vol_path.stem.replace(suffix, "")
            is_ixi = vol_path.name.startswith("IXI")
            if is_ixi:
                label = 0
                anomaly_type = "IXI"
                seg_path = None
                
            else:
                label = 1
                anomaly_type = "BraTS"
                if self.gt_dir is None:
                    raise ValueError(
                        "BraTS volumes require gt_dir pointing to the segmentation folder"
                    )
                seg_name = vol_path.name.replace(f"{suffix}.nii.gz", "_seg.nii.gz")
                seg_path = self.gt_dir / seg_name
                if not seg_path.exists():
                    raise FileNotFoundError(f"Segmentation file {seg_path} not found")

            samples.append(
                {
                    "t2w_path": vol_path,
                    "seg_path": seg_path,
                    "label": label,
                    "name": sample_name,
                    "anomaly_type": anomaly_type,
                    "modality": self.modality,
                }
            )
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        vol_np = nib.load(sample["t2w_path"]).get_fdata().astype(np.float32)
        vol_tensor = torch.from_numpy(vol_np)
        brain_mask = vol_tensor > 0

        if sample["label"] == 1:
            seg_np = nib.load(sample["seg_path"]).get_fdata().astype(np.float32)
            seg_tensor = torch.from_numpy(seg_np)
        else:
            seg_tensor = torch.zeros_like(vol_tensor)

        return {
            "volume": vol_tensor,
            "seg": seg_tensor,
            "brain_mask": brain_mask,
            "label": sample["label"],
            "index": idx,
            "name": sample["name"],
            "anomaly_type": sample["anomaly_type"],
            "split": self.split,
            "quick_experiment": self.quick_experiment,
            "modality": sample["modality"],
        }
