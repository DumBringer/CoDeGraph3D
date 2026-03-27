from contextlib import nullcontext
import torch
import time
import numpy as np
from tqdm import tqdm
from typing import List, Tuple, Optional, Dict, Sequence
from models.modules.Sampler import RandomProjectionSampler
from transformers import AutoImageProcessor, AutoModel
from PIL import Image
import torch.nn.functional as F
import torchio as tio
from utils.graph_utils import (
    get_metadata,
    build_anomaly_similarity_graph,
    analyze_comm,
    find_candidate_communities,
)
from utils.score_utils import anomaly_score_calculator, build_excluded_patches

DEFAULT_TOPK_RATIO = 0.1


class MSM3DProcessor:
    """
    3-D extension of the MSM pipeline using a 2-D pretrained backbone.
    The pipeline:
      1. Preprocess 3D volumes: Crop to p^3, resample to 224x224x224.
      2. Extract 2-D slices from each volume.
      3. Run backbone on all slices to obtain patch tokens at multiple layers.
      4. For each layer, average-pool tokens across consecutive slices, normalize, and align to voxel grid.
      5. Apply random projection to reduce token dimension.
      6. Concatenate features from selected axes (default: all 3 axes) to form voxel tokens.
      7. Compute MSM scores per voxel by comparing each volume to all others in chunk.
      8. Build the anomaly similarity graph, analyze communities, derive exclusions, and compute anomaly scores.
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
        axes_to_use: Optional[Sequence[str]] = None,
    ):
        self.configs = configs
        self.device = device or torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        self.slice_pool_kernel = slice_pool_kernel
        self.crop_size = crop_size
        self.target_size = target_size
        self.layer_indices = layer_indices  # Layers to extract features from
        self.target_spacing = crop_size[0] / target_size[0]
        self.axes_to_use = self._normalize_axes(axes_to_use)
        print(f"\u2705 crop_size: {crop_size[0]}, target size: {target_size[0]}")
        # Voxel grid size per dimension
        self.d = self.target_size[0] // self.slice_pool_kernel  # e.g., 224 // 14 = 16
        # Normalization epsilon
        self.eps = 1e-6

        # Define TorchIO transforms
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
        self._use_cuda_autocast = self.device.type == "cuda"

        # Initialize image encoder components if using DINOv2 backbone
        if "dinov2" in backbone_name:
            self.preprocessor, self.image_encoder = self.get_image_encoder(
                "DINO", self.device
            )
            self.image_encoder.eval()
            self.token_dim = (
                self.image_encoder.config.hidden_size
            )  # e.g., 1024 for DINOv2-large
            self.encoder_blocks = self.image_encoder.encoder.layer

        elif "clip" in backbone_name or "dino" in backbone_name:
            self.preprocessor, self.image_encoder = self.get_image_encoder(
                "CLIP", self.device
            )
            self.image_encoder.eval()
            self.token_dim = self.image_encoder.config.hidden_size  # e.g., 1024
            print(f"\u2705 Hidden size: {self.token_dim}")
            self.encoder_blocks = self.image_encoder.encoder.layers

        else:
            raise ValueError(f"Backbone {backbone_name} not supported.")

        # Create separate random projections for each layer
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
        Process a dataset of 3-D volumes in chunks and return MSM scores per voxel and sorted mutual similarity vectors.
        Returns:
            scores: [total_samples, d^3] (average across layers)
            sorted_dists: [total_samples, d^3, num_neighbors] (average across layers)
        """
        t0 = time.time()
        processing_time = 0.0
        total_samples = len(dataloader.dataset)
        if len(dataloader.dataset) < 2:
            raise ValueError(
                "At least two volumes are required to compute MSM distances."
            )
        self.metadata_dict = get_metadata(dataloader)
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
            # batch_feats_dict: Dict[layer_idx -> List[np.ndarray]]
            for layer_idx in self.layer_indices:
                cur_features[layer_idx].extend(batch_feats_dict[layer_idx])
            cur_indices.extend(batch_idxs)
            cur_valid_masks.extend(batch_valid_masks)

            if len(cur_indices) >= chunk_sizes[chunk_id]:
                layer_vox_distances = []
                layer_vox_indices = []

                # Process each layer and collect the vox-level distances and the corresponding indices
                for layer_idx in self.layer_indices:
                    print(f"\u2705 Process {layer_idx}th-layer")
                    chunk_vox_dists, chunk_gl_idx = self._process_layer(
                        cur_features[layer_idx], cur_valid_masks
                    )
                    cur_features[layer_idx].clear()  # drop numpy copies
                    chunk_vox_dists = chunk_vox_dists.cpu()  # release GPU copy
                    chunk_gl_idx = chunk_gl_idx.cpu()
                    layer_vox_distances.append(chunk_vox_dists)
                    layer_vox_indices.append(chunk_gl_idx)
                    torch.cuda.empty_cache()

                layer_vox_distances = torch.stack(
                    layer_vox_distances
                )  # [L, N, V, NeiB]
                layer_vox_indices = torch.stack(layer_vox_indices)
                valid_masks_np = np.stack(cur_valid_masks)
                valid_masks_tensor = (
                    torch.from_numpy(valid_masks_np)
                    .to(layer_vox_distances.device)
                    .to(torch.bool)
                )
                # Create similarity graph
                anomaly_graph, _ = build_anomaly_similarity_graph(
                    layer_vox_distances,
                    layer_vox_indices,
                    self.metadata_dict,
                    valid_masks=valid_masks_tensor,
                )

                # Get communities and analysis
                communities, analysis_stats = analyze_comm(anomaly_graph)

                # Find candidate communities using the new method
                cand_comm, _ = find_candidate_communities(communities, analysis_stats)

                if not cand_comm:
                    print("No candidate communities found based on density threshold.")

                else:
                    pass

                # find patches to be exlcude from anomaly score calculation
                top_k = max(int(layer_vox_distances.shape[-1] * DEFAULT_TOPK_RATIO), 1)
                patches_to_exclude = build_excluded_patches(
                    layer_vox_distances,
                    layer_vox_indices,
                    cand_comm,
                    top_k,
                )
                top_k = max(int(layer_vox_distances.shape[-1] * DEFAULT_TOPK_RATIO), 1)
                # Compute final scores using the unified calculator
                layer_vox_distances = layer_vox_distances.cpu()
                anomaly_score = anomaly_score_calculator(
                    layer_vox_distances,
                    layer_vox_indices,
                    exclude_nodes=set(),
                    exclude_patches=patches_to_exclude,
                    top_k=top_k,
                )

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

    def _extract_batch_features(
        self,
        batch_data: dict,
    ) -> Tuple[Dict[int, List[np.ndarray]], List[int], List[torch.Tensor]]:
        """
        Same as MSM3DProcessor._extract_batch_features but only concatenates the
        requested axes when forming voxel-level tokens.
        """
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
        """
        Only encode transformer tokens for the axes requested by the user.
        Returns: Dict[layer_idx -> Dict[axis_name -> tokens]]
        """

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
            torch.amp.autocast("cuda") if self._use_cuda_autocast else nullcontext()
        )
        with torch.no_grad():
            with autocast_ctx:
                _ = self.image_encoder(**inputs)

        for handle in hooks:
            handle.remove()

        layer_tokens = {}
        for layer_idx in self.layer_indices:
            hidden_state = captured_states[layer_idx]
            # CLIP blocks return (hidden_states, attn); DINOv2 returns tensor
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
        """
        Average-pool tokens across the depth dimension.
        """
        d, npatches, dtoken = tokens.shape
        k = self.slice_pool_kernel
        if d % k != 0:
            tokens = tokens[: d - (d % k)]
            d = tokens.shape[0]
        tokens = tokens.view(d // k, k, npatches, dtoken).mean(dim=1)
        return tokens  # [d//k, Np, D_token]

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
        """
        Compute MSM scores and sorted mutual similarity vectors for a chunk of volume features.
        Returns: scores [B_chunk, d^3], sorted_dists [B_chunk, d^3, num_neighbors]
        """
        with torch.no_grad():
            feats = torch.stack(
                [torch.from_numpy(f) for f in chunk_features], dim=0
            ).to(self.device)  # [B, d^3, 3*proj_dim]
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
        """
        Compute mutual similarity distances and corresponding patch indices.

        Args:
            features: Tensor of shape [num_images, num_patches, feature_dim]
            valid_masks: binary Tensor of the brain mask.

        Returns:
            sorted_distances: [num_images, num_patches, num_images-1]
            sorted_patch_indices: [num_images, num_patches, num_images-1]
        """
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
            query_valid_idx = valid_masks[idx].nonzero(as_tuple=False).squeeze(-1)  # select brain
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

        # Load processor + encoder
        processor = AutoImageProcessor.from_pretrained(model_url, use_fast=True)
        image_encoder = AutoModel.from_pretrained(model_url).to(device)

        # For CLIP, use its vision tower only
        if encoder_name == "CLIP":
            image_encoder = image_encoder.vision_model

        #
        # ----- PREPROCESSOR (NO RESIZE, NO CROPPING) -----
        #
        def preprocessor(imgs):
            """
            imgs: list of float32 arrays in [0,1], each H×W or H×W×C
            We disable all geometric transforms and only apply:
                - RGB conversion
                - rescaling (1/255)
                - normalization (mean/std)
            Geometry stays identical to the 3D-resampled volume (224×224).
            """
            pil_imgs = [Image.fromarray((i * 255).astype(np.uint8)) for i in imgs]

            encoded = processor(
                images=pil_imgs,
                return_tensors="pt",
                # Disable all geometric operations
                do_resize=False,
                do_center_crop=False,
                do_pad=False,
                # Keep intensity normalization
                do_rescale=processor.do_rescale,
                do_normalize=processor.do_normalize,
            )

            return {k: v.to(device) for k, v in encoded.items()}

        return preprocessor, image_encoder
