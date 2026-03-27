import argparse
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset.METS import METSDataset
from CoDeGraph3D import MSM3DProcessor
from utils.graph_utils import PATCHES_PER_IMAGE


class Configs:
    class Models:
        def __init__(self, backbone_name: str):
            self.backbone_name = backbone_name
            self.pretrained = "openai"
            self.image_size = 280

    def __init__(self, backbone_name: str):
        self.models = Configs.Models(backbone_name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MSM 3D experiment with selectable axes."
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        required=True,
        help="Directory containing test NIfTI volumes.",
    )
    parser.add_argument(
        "--gt-dir",
        type=Path,
        required=True,
        help="Directory containing ground-truth masks.",
    )
    parser.add_argument(
        "--landmarks",
        type=Path,
        default=None,
        help="Optional path to histogram standardization landmarks (.npy).",
    )
    parser.add_argument(
        "--backbone-name",
        type=str,
        default="dinov2-large",
        help="Backbone identifier string used by the processor.",
    )
    parser.add_argument(
        "--axes",
        nargs="+",
        default=("axial", "coronal", "sagittal"),
        help="Subset of axes to use, e.g. --axes axial sagittal.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=-1,
        help="Limit dataset to this many volumes; set to -1 to use all.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of volumes per batch.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader workers.",
    )
    parser.add_argument(
        "--projection-dim",
        type=int,
        default=64,
        help="Random projection output dimension per axis.",
    )
    parser.add_argument(
        "--slice-pool-kernel",
        type=int,
        default=14,
        help="Kernel/stride used to pool along slice depth.",
    )
    parser.add_argument(
        "--crop-size",
        nargs=3,
        type=int,
        default=(156, 156, 156),
        help="3D crop size applied before resampling.",
    )
    parser.add_argument(
        "--target-size",
        nargs=3,
        type=int,
        default=(224, 224, 224),
        help="Target isotropic size fed to backbone.",
    )
    parser.add_argument(
        "--layer-indices",
        nargs="+",
        type=int,
        default=[6, 12, 18, 24],
        help="Backbone transformer blocks to tap.",
    )
    parser.add_argument(
        "--num-chunks",
        type=int,
        default=1,
        help="Split dataset into this many chunks for graph processing.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("score_exp_select_axes.npz"),
        help="Output .npz file storing MSM scores.",
    )
    return parser.parse_args()


def load_landmarks(path: Path) -> Optional[np.ndarray]:
    if path is None:
        return None
    if not path.exists():
        print(f"[warn] Landmarks not found at {path}, continuing without them.")
        return None
    return np.load(path)


def compute_patch_count(target_size: Sequence[int], slice_pool_kernel: int) -> int:
    """
    Estimate how many voxel patches will be produced with the provided geometry.
    Raises if any target dimension is incompatible with the pooling stride.
    """
    if len(target_size) != 3:
        raise ValueError("--target-size must provide three integers for X/Y/Z.")

    grid_lengths = []
    for dim in target_size:
        if dim % slice_pool_kernel != 0:
            raise ValueError(
                "Each --target-size dimension must be divisible by --slice-pool-kernel "
                f"(got {target_size} vs {slice_pool_kernel})."
            )
        grid_lengths.append(dim // slice_pool_kernel)

    return grid_lengths[0] * grid_lengths[1] * grid_lengths[2]


def main(args: argparse.Namespace) -> None:
    configs = Configs(args.backbone_name)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    crop_size = tuple(args.crop_size)
    target_size = tuple(args.target_size)

    dataset = METSDataset(
        args.test_dir,
        args.gt_dir,
        num_samples=args.num_samples,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    landmarks = load_landmarks(args.landmarks)
    expected_patch_count = compute_patch_count(target_size, args.slice_pool_kernel)
    if expected_patch_count != PATCHES_PER_IMAGE:
        raise ValueError(
            "Configuration would generate "
            f"{expected_patch_count} patches per image, but the downstream graph "
            f"logic expects {PATCHES_PER_IMAGE}. Adjust --target-size/--slice-pool-kernel."
        )

    processor = MSM3DProcessor(
        configs=configs,
        device=device,
        projection_dim=args.projection_dim,
        slice_pool_kernel=args.slice_pool_kernel,
        crop_size=crop_size,
        target_size=target_size,
        landmarks=landmarks,
        layer_indices=args.layer_indices,
        axes_to_use=args.axes,
    )

    scores = processor.process_volume_dataset(
        dataloader=dataloader,
        num_chunks=args.num_chunks,
    )

    if scores.shape[1] != PATCHES_PER_IMAGE:
        raise ValueError(
            "Unexpected number of patches returned "
            f"({scores.shape[1]}). Expected {PATCHES_PER_IMAGE} patches per image "
            "based on the configured target size and pooling stride. "
            "Double-check --target-size/--slice-pool-kernel."
        )

    print(f"Scores shape: {scores.shape}")
    print(
        f"Mean: {scores.mean():.4f}, Std: {scores.std():.4f}, "
        f"Min: {scores.min():.4f}, Max: {scores.max():.4f}"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, sorted_score=scores)
    print(f"Saved scores to {args.output}")


if __name__ == "__main__":
    main(parse_args())
