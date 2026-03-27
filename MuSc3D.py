from contextlib import nullcontext
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchio as tio
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from models.modules.Sampler import RandomProjectionSampler


DEFAULT_TOPK_RATIO = 0.1


class MuSc3DProcessor:
    """
    3-D MSM pipeline that scores anomalies directly from the
    average of the top-k smallest mutual distances (MuSc-style), without graph building or
    patch exclusion.
    """

    _AXIS_ALIASES = {
        "ax": "axial",
        "axial": "axial",
        "cor": "coronal",
        "coronal": "coronal",
        "sag": "sagittal",
        "sagittal": "sagittal",
    }
    _AXIS_VIEW_ORDER = ("axial", "coronal", "sagittal")

    def __init__(
        self,
        configs,
        device: Optional[torch.device] = None,
        projection_dim: int = 64,
        slice_pool_kernel: int = 14,
        crop_size: Tuple[int, int, int] = (224, 224, 224),
        target_size: Tuple[int, int, int] = (224, 224, 224),
        landmarks: Optional[np.ndarray] = None,
        layer_indices: List[int] = [6, 12, 18, 24],
        axes_to_use: Optional[Sequence[str]] = None
    ):
        self.configs = configs
        self.device = device or torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        self.slice_pool_kernel = slice_pool_kernel
        self.crop_size = crop_size
        self.target_size = target_size
        self.layer_indices = layer_indices
        self.target_spacing = crop_size[0] / target_size[0]
        self.axes_to_use = self._normalize_axes(axes_to_use)
        print(f"\u2705 crop_size: {crop_size[0]}, target size: {target_size[0]}")
        self.d = self.target_size[0] // self.slice_pool_kernel
        self.eps = 1e-6

        transforms = [
            tio.ToCanonical(),
            tio.CropOrPad(self.crop_size),
            tio.Resample(self.target_spacing, image_interpolation="linear"),
            tio.RescaleIntensity(out_min_max=(0, 1)),
        ]
        if landmarks is not None:
            transforms.insert(0, tio.HistogramStandardization({"mri": landmarks}))
        self.transforms = tio.Compose(transforms)

        backbone_name = self.configs.models.backbone_name.lower()

        if "dinov2" in backbone_name:
            self.preprocessor, self.image_encoder = self.get_image_encoder(
                "DINO", self.device
            )
            self.image_encoder.eval()
            self.token_dim = self.image_encoder.config.hidden_size
            self.encoder_blocks = self.image_encoder.encoder.layer

        elif "clip" in backbone_name or "dino" in backbone_name:
            self.preprocessor, self.image_encoder = self.get_image_encoder(
                "CLIP", self.device
            )
            self.image_encoder.eval()
            self.token_dim = self.image_encoder.config.hidden_size
            print(f"Hidden size: {self.token_dim}")
            self.encoder_blocks = self.image_encoder.encoder.layers

        else:
            raise ValueError(f"Backbone {backbone_name} not supported.")

        self.jl_projections = {
            layer_idx: RandomProjectionSampler(
                device=self.device,
                projection_dim=projection_dim,
            )
            for layer_idx in self.layer_indices
        }

    def _normalize_axes(self, axes_to_use: Optional[Sequence[str]]) -> Sequence[str]:
        """
        standardize axis names: axial, sagital and corronal
        """
        if axes_to_use is None:
            return self._AXIS_VIEW_ORDER
        normalized = []
        for axis in axes_to_use:
            key = axis.lower()
            if key not in self._AXIS_ALIASES:
                raise ValueError(
                    f"Unknown axis '{axis}'. Valid options: axial, coronal, sagittal."
                )
            canonical = self._AXIS_ALIASES[key]
            if canonical not in normalized:
                normalized.append(canonical)
        if not normalized:
            raise ValueError("axes_to_use must contain at least one axis.")
        return tuple(normalized)

    def process_volume_dataset(
        self,
        dataloader: torch.utils.data.DataLoader,
        num_chunks: int = 4,
    ) -> np.ndarray:
        """
        Process a dataset of 3-D volumes in chunks and return direct anomaly
        scores per voxel computed from top-k smallest mutual distances.
        """
        t0 = time.time()
        processing_time = 0.0
        total_samples = len(dataloader.dataset)
        if len(dataloader.dataset) < 2:
            raise ValueError(
                "At least two volumes are required to compute MSM distances."
            )

        final_scores = {}
        cur_features = {layer_idx: [] for layer_idx in self.layer_indices}
        cur_indices = []
        cur_valid_masks = []
        chunk_id = 0

        base = total_samples // num_chunks
        rem = total_samples % num_chunks
        chunk_sizes = [base + (1 if i < rem else 0) for i in range(num_chunks)]

        pbar = tqdm(
            enumerate(dataloader), total=len(dataloader), desc="Processing 3D dataset"
        )
        for _, batch in pbar:
            batch_start = time.time()

            batch_feats_dict, batch_idxs, batch_valid_masks = (
                self._extract_batch_features(batch)
            )
            batch_elapsed = time.time() - batch_start
            processing_time += batch_elapsed

            for layer_idx in self.layer_indices:
                cur_features[layer_idx].extend(batch_feats_dict[layer_idx])
            cur_indices.extend(batch_idxs)
            cur_valid_masks.extend(batch_valid_masks)

            if len(cur_indices) >= chunk_sizes[chunk_id]:
                layer_vox_distances = []

                for layer_idx in self.layer_indices:
                    print(f"Process {layer_idx}th-layer")
                    chunk_vox_dists, _ = self._process_layer(
                        cur_features[layer_idx], cur_valid_masks
                    )
                    cur_features[layer_idx].clear()
                    layer_vox_distances.append(chunk_vox_dists.cpu())
                    torch.cuda.empty_cache()

                layer_vox_distances = torch.stack(layer_vox_distances)
                anomaly_score = self._compute_anomaly_score(layer_vox_distances)

                for idx, score, valid_mask in zip(
                    cur_indices, anomaly_score, cur_valid_masks
                ):
                    score = np.asarray(score)
                    score = np.where(valid_mask, score, 0.0)
                    final_scores[idx] = score

                cur_features = {layer_idx: [] for layer_idx in self.layer_indices}
                cur_indices = []
                cur_valid_masks = []
                chunk_id += 1
                torch.cuda.empty_cache()

        final_scores = np.array([final_scores[i] for i in range(total_samples)])
        print(f"3D processing time (feature extraction only): {processing_time:.2f}s")
        total_elapsed = time.time() - t0
        print(f"Total time (incl. MSM computation): {total_elapsed:.2f}s")
        return final_scores

    def _compute_anomaly_score(self, layer_vox_distances: torch.Tensor) -> np.ndarray:
        num_neighbors = layer_vox_distances.shape[-1]
        
        top_k = max(int(num_neighbors * DEFAULT_TOPK_RATIO), 1)
        top_k = min(top_k, num_neighbors)
        topk_smallest = layer_vox_distances[..., :top_k]
        patch_scores = topk_smallest.mean(dim=-1)
        anomaly_score = patch_scores.mean(dim=0)
        return anomaly_score.numpy()

    def _extract_batch_features(
        self,
        batch_data: dict,
    ) -> Tuple[Dict[int, List[np.ndarray]], List[int], List[torch.Tensor]]:
        if "volume" not in batch_data:
            raise KeyError("Batch must contain a 'volume' key with shape [B, X, Y, Z]")

        volumes = batch_data["volume"].cpu()
        brain_masks = batch_data["brain_mask"].cpu()
        indices = batch_data.get("index")
        if indices is None:
            raise ValueError("Batch must provide 'index' for re-ordering")
        indices = indices.tolist() if torch.is_tensor(indices) else indices

        batch_features = {layer_idx: [] for layer_idx in self.layer_indices}
        batch_valid_masks = []

        for vol, brm in zip(volumes, brain_masks):
            subject = tio.Subject(
                {
                    "mri": tio.ScalarImage(tensor=vol.unsqueeze(0)),
                    "brm": tio.LabelMap(tensor=brm.unsqueeze(0)),
                }
            )
            transformed = self.transforms(subject)
            vol = transformed["mri"].tensor.squeeze(0).to(self.device)
            brm = transformed["brm"].tensor.squeeze(0).to(self.device).bool()

            valid_mask = self._build_token_mask(brm)
            batch_valid_masks.append(valid_mask.cpu().numpy())

            axis_tokens_dict = self._extract_volume_slices(vol)

            for layer_idx in self.layer_indices:
                axis_tokens = axis_tokens_dict[layer_idx]
                voxel_components = []

                for axis_name in self.axes_to_use:
                    tokens = axis_tokens[axis_name]
                    grid_tokens = self._tokens_to_voxel_grid(axis_name, tokens)
                    proj = self.jl_projections[layer_idx].run(
                        grid_tokens.reshape(-1, self.token_dim)
                    )
                    proj = proj.view(self.d, self.d, self.d, -1)
                    voxel_components.append(proj)

                if len(voxel_components) == 1:
                    voxel_tokens = voxel_components[0]
                else:
                    voxel_tokens = torch.cat(voxel_components, dim=-1)

                concat_feat = voxel_tokens.view(-1, voxel_tokens.shape[-1])
                batch_features[layer_idx].append(concat_feat.cpu().numpy())

        return batch_features, indices, batch_valid_masks

    def _extract_volume_slices(
        self,
        volume: torch.Tensor,
    ) -> Dict[int, Dict[str, torch.Tensor]]:
        axis_tokens = {}
        for axis_name in self.axes_to_use:
            slices = self._collect_axis_slices(volume, axis_name)
            axis_tokens[axis_name] = self._encode_slice_list(slices)

        result = {layer_idx: {} for layer_idx in self.layer_indices}
        for axis_name, layer_token_map in axis_tokens.items():
            for layer_idx in self.layer_indices:
                result[layer_idx][axis_name] = layer_token_map[layer_idx]
        return result

    def _collect_axis_slices(
        self,
        volume: torch.Tensor,
        axis_name: str,
    ) -> List[torch.Tensor]:
        if axis_name == "axial":
            return [volume[:, :, i] for i in range(volume.shape[0])]
        if axis_name == "coronal":
            return [volume[:, i, :] for i in range(volume.shape[1])]
        if axis_name == "sagittal":
            return [volume[i, :, :] for i in range(volume.shape[2])]
        raise ValueError(f"Unsupported axis '{axis_name}'")

    def _encode_slice_list(
        self, slice_list: List[torch.Tensor]
    ) -> Dict[int, torch.Tensor]:
        imgs = [sl.cpu().numpy() for sl in slice_list]
        inputs = self.preprocessor(imgs)
        captured_states = {}

        def hook_fn(layer_idx):
            def hook(module, input, output):
                captured_states[layer_idx] = output

            return hook

        hooks = []
        for layer_idx in self.layer_indices:
            handle = self.encoder_blocks[layer_idx - 1].register_forward_hook(
                hook_fn(layer_idx)
            )
            hooks.append(handle)

        autocast_ctx = (
            torch.amp.autocast("cuda") if self.device.type == "cuda" else nullcontext()
        )
        with torch.no_grad():
            with autocast_ctx:
                _ = self.image_encoder(**inputs)

        for handle in hooks:
            handle.remove()

        layer_tokens = {}
        for layer_idx in self.layer_indices:
            hidden_state = captured_states[layer_idx]
            if isinstance(hidden_state, (tuple, list)):
                hidden_state = hidden_state[0]
            tokens = hidden_state[:, 1:, :]
            layer_tokens[layer_idx] = tokens.to(self.device)
        return layer_tokens

    def _tokens_to_voxel_grid(
        self,
        axis_name: str,
        tokens: torch.Tensor,
    ) -> torch.Tensor:
        pooled = self._pool_along_depth(tokens)
        pooled = pooled / (pooled.norm(dim=-1, keepdim=True) + self.eps)
        grid = pooled.view(self.d, self.d, self.d, -1)

        if axis_name == "axial":
            return grid.permute(1, 2, 0, 3)
        if axis_name == "coronal":
            return grid.permute(1, 0, 2, 3)
        if axis_name == "sagittal":
            return grid
        raise ValueError(f"Unsupported axis '{axis_name}'")

    def _pool_along_depth(self, tokens: torch.Tensor) -> torch.Tensor:
        d, npatches, dtoken = tokens.shape
        k = self.slice_pool_kernel
        if d % k != 0:
            tokens = tokens[: d - (d % k)]
            d = tokens.shape[0]
        tokens = tokens.view(d // k, k, npatches, dtoken).mean(dim=1)
        return tokens

    def _build_token_mask(self, mask: torch.Tensor) -> torch.Tensor:
        pooled = F.max_pool3d(
            mask.unsqueeze(0).unsqueeze(0).float(),
            kernel_size=self.slice_pool_kernel,
            stride=self.slice_pool_kernel,
        )
        return (pooled.squeeze(0).squeeze(0) > 0).view(-1)

    def _process_layer(
        self,
        chunk_features: List[np.ndarray],
        chunk_valid_masks: List[np.ndarray],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            feats = torch.stack(
                [torch.from_numpy(f) for f in chunk_features], dim=0
            ).to(self.device)
            valid_masks = torch.stack(
                [torch.from_numpy(mask) for mask in chunk_valid_masks], dim=0
            ).to(self.device, dtype=torch.bool)

            vox_dists, global_vox_indices = self._compute_msm_dis(feats, valid_masks)
        return vox_dists, global_vox_indices

    def _compute_msm_dis(
        self,
        features: torch.Tensor,
        valid_masks: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        num_images, num_patches, _ = features.shape
        if num_images < 2:
            raise ValueError("Need at least two feature sets to compute MSM distances.")

        sorted_distances = torch.empty(
            (num_images, num_patches, num_images - 1),
            dtype=features.dtype,
            device=self.device,
        )
        sorted_patch_indices = torch.empty(
            (num_images, num_patches, num_images - 1),
            dtype=torch.long,
            device=self.device,
        )
        sorted_distances.fill_(torch.nan)
        sorted_patch_indices.fill_(-1)

        for idx in range(num_images):
            query_valid_idx = valid_masks[idx].nonzero(as_tuple=False).squeeze(-1)
            if query_valid_idx.numel() == 0:
                continue

            neighbor_distances = []
            neighbor_patch_indices = []

            for neighbor_idx in range(num_images):
                if neighbor_idx == idx:
                    continue

                neighbor_valid_idx = (
                    valid_masks[neighbor_idx].nonzero(as_tuple=False).squeeze(-1)
                )
                if neighbor_valid_idx.numel() == 0:
                    neighbor_distances.append(
                        torch.full(
                            (query_valid_idx.numel(),),
                            torch.nan,
                            dtype=features.dtype,
                            device=self.device,
                        )
                    )
                    neighbor_patch_indices.append(
                        torch.full(
                            (query_valid_idx.numel(),),
                            -1,
                            dtype=torch.long,
                            device=self.device,
                        )
                    )
                    continue

                dist_matrix = torch.cdist(
                    features[idx, query_valid_idx],
                    features[neighbor_idx, neighbor_valid_idx],
                )
                min_distances, min_patch_indices = torch.min(dist_matrix, dim=1)
                min_patch_indices = neighbor_valid_idx[min_patch_indices]

                global_patch_indices = neighbor_idx * num_patches + min_patch_indices
                neighbor_distances.append(min_distances)
                neighbor_patch_indices.append(global_patch_indices)

            neighbor_distances = torch.stack(neighbor_distances, dim=1)
            neighbor_patch_indices = torch.stack(neighbor_patch_indices, dim=1)

            sorted_vals, sort_indices = torch.sort(neighbor_distances, dim=-1)
            selected_patch_indices = torch.gather(
                neighbor_patch_indices, 1, sort_indices
            )

            sorted_distances[idx, query_valid_idx] = sorted_vals
            sorted_patch_indices[idx, query_valid_idx] = selected_patch_indices

        return sorted_distances, sorted_patch_indices

    @staticmethod
    def get_image_encoder(encoder_name, device):
        model_url = dict(
            DINO="facebook/dinov2-large", CLIP="openai/clip-vit-large-patch14"
        )[encoder_name]

        processor = AutoImageProcessor.from_pretrained(model_url, use_fast=True)
        image_encoder = AutoModel.from_pretrained(model_url).to(device)

        if encoder_name == "CLIP":
            image_encoder = image_encoder.vision_model

        def preprocessor(imgs):
            pil_imgs = [Image.fromarray((i * 255).astype(np.uint8)) for i in imgs]

            encoded = processor(
                images=pil_imgs,
                return_tensors="pt",
                do_resize=False,
                do_center_crop=False,
                do_pad=False,
                do_rescale=processor.do_rescale,
                do_normalize=processor.do_normalize,
            )

            return {k: v.to(device) for k, v in encoded.items()}

        return preprocessor, image_encoder
