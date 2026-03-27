from typing import Optional, Union

import numpy as np
import torch


class RandomProjectionSampler:
    def __init__(
        self,
        device: torch.device,
        projection_dim: int = 128,
        seed: Optional[int] = None,
    ):
        """Sampler using random projection for dimensionality reduction.

        Args:
            device: Computation device (CPU/GPU)
            projection_dim: Target dimension for random projection
        """
        self.device = device
        self.projection_dim = projection_dim
        self.seed = seed
        self.projection_matrix = None  # Lazy initialization on first use
        self._generator = None

        if self.seed is not None:
            if self.seed < 0:
                raise ValueError(f"seed must be >= 0, got {self.seed}")
            self._generator = torch.Generator(device=self.device)
            self._generator.manual_seed(self.seed)

    def run(
        self, features: Union[torch.Tensor, np.ndarray]
    ) -> Union[torch.Tensor, np.ndarray]:
        """Subsamples features using random projection.

        Args:
            features: [N x D]
        """
        self._store_type(features)
        if isinstance(features, np.ndarray):
            features = torch.from_numpy(features)

        # Apply random projection
        if features.shape[-1] > self.projection_dim:
            features = self._apply_random_projection(features)

        return self._restore_type(features)

    def _init_random_projection(self, input_dim: int):
        """Initialize random projection matrix using Johnson-Lindenstrauss lemma."""
        if (
            self.projection_matrix is None
            or self.projection_matrix.shape[0] != input_dim
        ):
            # Generate random matrix
            random_matrix = torch.randn(
                input_dim,
                self.projection_dim,
                device=self.device,
                generator=self._generator,
            )
            # Normalize columns for better distance preservation
            self.projection_matrix = torch.nn.functional.normalize(
                random_matrix, p=2, dim=0
            ) * (1.0 / np.sqrt(self.projection_dim))

    def _apply_random_projection(self, features: torch.Tensor) -> torch.Tensor:
        """Apply random projection."""
        input_dim = features.shape[-1]
        if input_dim <= self.projection_dim:
            return features

        # Initialize projection matrix if needed
        self._init_random_projection(input_dim)

        if features.dtype != self.projection_matrix.dtype:
            features = features.to(self.projection_matrix.dtype)

        # Apply projection
        projected_features = features @ self.projection_matrix
        return projected_features

    def _store_type(self, features: Union[torch.Tensor, np.ndarray]) -> None:
        self.features_is_numpy = isinstance(features, np.ndarray)
        if not self.features_is_numpy:
            self.features_device = features.device

    def _restore_type(self, features: torch.Tensor) -> Union[torch.Tensor, np.ndarray]:
        if self.features_is_numpy:
            return features.cpu().numpy()
        return features.to(self.features_device)
