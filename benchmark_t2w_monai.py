import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchio as tio
from monai.metrics import DiceMetric, MeanIoU
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from tqdm import tqdm

from dataset.METS import METSDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark CoDeGraph3D voxel scores on the METS T2 test set."
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        required=True,
        help="Directory containing METS test volumes.",
    )
    parser.add_argument(
        "--gt-dir",
        type=Path,
        required=True,
        help="Directory containing METS segmentation masks.",
    )
    parser.add_argument(
        "--scores-path",
        type=Path,
        required=True,
        help="Path to the .npz file produced by run_CoDeGraph3D*.py.",
    )
    parser.add_argument(
        "--scores-key",
        type=str,
        default="sorted_score",
        help="Array key inside the .npz score file.",
    )
    parser.add_argument(
        "--num-patches",
        type=int,
        default=16,
        help="Patch grid size per dimension used by the scoring pipeline.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Target isotropic image size used before score upsampling.",
    )
    parser.add_argument(
        "--thresholds",
        type=int,
        default=100,
        help="Number of thresholds to sweep for MONAI segmentation metrics.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=16,
        help="Threshold chunk size for the MONAI Dice sweep.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device override, e.g. 'cuda:0' or 'cpu'.",
    )
    return parser.parse_args()


def transform_gt_masks(
    seg_tensor: torch.Tensor,
    image_size: int,
    num_patches: int,
) -> tuple[np.ndarray, np.ndarray]:
    transforms = tio.Compose(
        [
            tio.ToCanonical(),
            tio.CropOrPad((156, 156, 156)),
            tio.Resample(156 / image_size, image_interpolation="nearest"),
        ]
    )

    subject = tio.Subject(seg=tio.LabelMap(tensor=seg_tensor.unsqueeze(0)))
    transformed_subject = transforms(subject)
    full_res = transformed_subject.seg.tensor.squeeze(0)
    full_res_bin = (full_res > 0).float()

    pool_kernel_size = image_size // num_patches
    low_res = (
        F.max_pool3d(
            full_res_bin.unsqueeze(0).unsqueeze(0),
            kernel_size=pool_kernel_size,
            stride=pool_kernel_size,
        )
        .squeeze(0)
        .squeeze(0)
    )

    return full_res_bin.numpy().astype(np.uint8), low_res.numpy().astype(np.uint8)


def compute_patient_metrics(
    labels: np.ndarray, scores: np.ndarray
) -> tuple[float, float, float]:
    if len(set(labels.tolist())) > 1:
        auc = float(roc_auc_score(labels, scores))
        ap = float(average_precision_score(labels, scores))
        prec, rec, _ = precision_recall_curve(labels, scores)
        f1 = (2 * prec * rec) / (prec + rec + 1e-8)
        f1_score = float(np.max(f1))
    else:
        auc, ap, f1_score = 0.0, 0.0, 0.0
    return auc, ap, f1_score


def compute_low_res_metrics(
    gt_low_list: list[np.ndarray],
    pr_low_array: np.ndarray,
) -> tuple[float, float, float, float]:
    gt_flat = np.concatenate([g.ravel() for g in gt_low_list])
    pr_flat = pr_low_array.ravel()

    if len(np.unique(gt_flat)) < 2:
        return 0.0, 0.0, 0.0, 0.0

    auroc = float(roc_auc_score(gt_flat, pr_flat))
    ap = float(average_precision_score(gt_flat, pr_flat))

    prec, rec, thresholds = precision_recall_curve(gt_flat, pr_flat)
    f1 = (2 * prec * rec) / (prec + rec + 1e-8)
    max_idx = int(np.argmax(f1))
    f1_max = float(f1[max_idx])
    best_thr = float(
        thresholds[max_idx] if max_idx < len(thresholds) else thresholds[-1]
    )

    return best_thr, f1_max, float(auroc), float(ap)


def compute_monai_max_dice(
    gt_full_list: list[np.ndarray],
    pr_low_array: np.ndarray,
    image_size: int,
    num_thresholds: int,
    chunk_size: int,
    device: torch.device,
) -> tuple[float, float, float]:
    if len(gt_full_list) == 0:
        return 0.0, 0.0, 0.0

    print(
        f"-> Starting MONAI Dice Sweep ({num_thresholds} thresholds, chunk={chunk_size})..."
    )

    dice_metric = DiceMetric(include_background=True, reduction="none")
    iou_metric = MeanIoU(include_background=True, reduction="none")

    min_val, max_val = pr_low_array.min(), pr_low_array.max()
    thresholds_np = np.linspace(min_val, max_val, num_thresholds)
    thresholds_tensor = (
        torch.tensor(thresholds_np, device=device).view(-1, 1, 1, 1).float()
    )

    all_dices = []
    all_ious = []

    for i, gt_np in enumerate(tqdm(gt_full_list, desc="Processing Vols")):
        score_low = (
            torch.tensor(pr_low_array[i], device=device)
            .float()
            .view(1, 1, *pr_low_array[i].shape)
        )

        with torch.no_grad():
            score_high = F.interpolate(
                score_low,
                size=(image_size, image_size, image_size),
                mode="trilinear",
                align_corners=False,
            ).squeeze(0)

            gt_tensor = torch.tensor(gt_np, device=device).unsqueeze(0)
            patient_dices = []
            patient_ious = []

            for start_idx in range(0, num_thresholds, chunk_size):
                end_idx = min(start_idx + chunk_size, num_thresholds)
                thr_chunk = thresholds_tensor[start_idx:end_idx]
                pred_batch = (score_high > thr_chunk).float().unsqueeze(1)
                current_batch_size = pred_batch.shape[0]
                gt_batch = gt_tensor.expand(current_batch_size, -1, -1, -1, -1)

                d_res = dice_metric(y_pred=pred_batch, y=gt_batch)
                i_res = iou_metric(y_pred=pred_batch, y=gt_batch)
                patient_dices.append(d_res.cpu().numpy().flatten())
                patient_ious.append(i_res.cpu().numpy().flatten())
                dice_metric.reset()
                iou_metric.reset()

            all_dices.append(np.concatenate(patient_dices))
            all_ious.append(np.concatenate(patient_ious))

    dice_matrix = np.stack(all_dices, axis=0)
    iou_matrix = np.stack(all_ious, axis=0)
    mean_dice_curve = np.mean(dice_matrix, axis=0)
    mean_iou_curve = np.mean(iou_matrix, axis=0)

    best_idx = int(np.argmax(mean_dice_curve))
    max_dice = float(mean_dice_curve[best_idx])
    iou_at_max = float(mean_iou_curve[best_idx])
    best_thr = float(thresholds_np[best_idx])
    return max_dice, iou_at_max, best_thr


def resolve_device(device_arg: str | None) -> torch.device:
    if device_arg is not None:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    print(f"Using device: {device}")

    print(f"Loading scores from {args.scores_path}...")
    data = np.load(args.scores_path)
    if args.scores_key not in data:
        raise KeyError(
            f"Score file {args.scores_path} does not contain key '{args.scores_key}'."
        )
    raw_scores = data[args.scores_key]

    dataset = METSDataset(args.test_dir, args.gt_dir, num_samples=-1)

    gt_labels = []
    gt_full_anom = []
    gt_low_anom = []
    pr_low_anom_idx = []

    print("Loading Ground Truth...")
    for idx, item in enumerate(tqdm(dataset, desc="Data Loading")):
        label = int(item["label"])
        gt_labels.append(label)
        if label == 1:
            full, low = transform_gt_masks(
                item["seg"], args.image_size, args.num_patches
            )
            gt_full_anom.append(full)
            gt_low_anom.append(low)
            pr_low_anom_idx.append(idx)

    gt_labels_arr = np.array(gt_labels)
    batch_size = raw_scores.shape[0]
    pr_vol = raw_scores.reshape(
        batch_size,
        args.num_patches,
        args.num_patches,
        args.num_patches,
    )
    pr_max_scores = raw_scores.max(axis=1)

    auroc_pt, ap_pt, f1_pt = compute_patient_metrics(gt_labels_arr, pr_max_scores)
    print(f"\nPatient AUROC: {auroc_pt:.4f}")
    print(f"Patient AP:    {ap_pt:.4f}")
    print(f"Patient F1:    {f1_pt:.4f}")

    if len(gt_full_anom) == 0:
        print("No anomalies found. Skipping segmentation.")
        return

    pr_anom = pr_vol[pr_low_anom_idx]
    _, _, auroc_vx, ap_vx = compute_low_res_metrics(gt_low_anom, pr_anom)
    max_dice, max_iou, best_thr = compute_monai_max_dice(
        gt_full_list=gt_full_anom,
        pr_low_array=pr_anom,
        image_size=args.image_size,
        num_thresholds=args.thresholds,
        chunk_size=args.chunk_size,
        device=device,
    )

    print("\n--- FINAL METRICS ---")
    print(
        "Patient AUROC | Patient AP | Patient F1 | Voxel AUROC | Voxel AP | Max-Dice | IoU | Best Thr"
    )
    print(
        f"{auroc_pt:.4f} | {ap_pt:.4f} | {f1_pt:.4f} | {auroc_vx:.4f} | {ap_vx:.4f} | {max_dice:.4f} | {max_iou:.4f} | {best_thr:.4f}"
    )


if __name__ == "__main__":
    main(parse_args())
