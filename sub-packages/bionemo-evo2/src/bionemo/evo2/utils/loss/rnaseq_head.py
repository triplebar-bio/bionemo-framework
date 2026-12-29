# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Apache2
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Multi-Modal Loss Functions for Parallel Head Training.

This module provides flexible loss abstractions for training multi-modal biological
sequence models with parallel prediction heads (e.g., DNA language modeling, RNA
expression prediction, peptide binding).

Key Features:
    - Base abstraction for custom loss functions
    - Borzoi-style loss combining Multinomial and Poisson NLL
    - Support for sophisticated masking strategies
    - Modular configuration for different data modalities

Usage Example:
    >>> from parallel_head_losses import BorzoiLoss, MultiModalLossConfig
    >>>
    >>> # Configure losses for each modality
    >>> loss_config = MultiModalLossConfig(
    ...     rna_loss_fn=BorzoiLoss(multinomial_weight=5.0, multinomial_resolution=1),
    ...     pep_loss_fn=BorzoiLoss(multinomial_weight=5.0, multinomial_resolution=1),
    ...     rna_loss_weight=1.0,
    ...     pep_loss_weight=1.0
    ... )
    >>>
    >>> # Use in forward pass
    >>> rna_loss = loss_config.compute_rna_loss(predictions, targets, mask)
"""

from abc import ABC, abstractmethod
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn


def _binned_kl_divergence(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        bin_size: int = 128
    ) -> torch.Tensor:
    """Compute KL divergence after binning predictions and targets.

    Args:
        predictions: Model predictions
            - Shape: [batch, seq_len]
        targets: Ground truth targets
            - Shape: [batch, seq_len]
        bin_size: Size of bins to aggregate over for KL divergence
    Returns:
        KL divergence loss tensor
            - Shape: [batch, seq_len]
    """
    batch_size, seq_len = predictions.shape

    # Pad to multiple of bin_size
    if seq_len % bin_size != 0:
        pad_len = bin_size - (seq_len % bin_size)
        pred_padded = F.pad(predictions, (0, pad_len), value=0)
        target_padded = F.pad(targets, (0, pad_len), value=0)
    else:
        pred_padded = predictions
        target_padded = targets

    padded_len = pred_padded.shape[1]
    num_bins = padded_len // bin_size

    # Reshape into bins: [batch, num_bins, bin_size]
    pred_bins = pred_padded.reshape(batch_size, num_bins, bin_size)
    target_bins = target_padded.reshape(batch_size, num_bins, bin_size)

    # Normalize within each bin (create probability distributions)
    pred_sum = pred_bins.sum(dim=2, keepdim=True)  # [batch, num_bins, 1]
    target_sum = target_bins.sum(dim=2, keepdim=True)

    pred_dist = pred_bins / (pred_sum + 1e-7)
    target_dist = target_bins / (target_sum + 1e-7)

    # Compute KL divergence per position within bins
    kl_per_position = F.kl_div(
        torch.log(pred_dist + 1e-7),
        target_dist,
        reduction='none',
        log_target=False
    )

    # Flatten back to sequence dimension
    kl_loss_padded = kl_per_position.reshape(batch_size, padded_len)

    # Trim back to original sequence length
    kl_loss = kl_loss_padded[:, :seq_len]
    # Shape: [batch, seq_len]
    return kl_loss


def _binned_cross_entropy(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        bin_size: int = 128
    ) -> torch.Tensor:
    """Compute Cross-Entropy loss after binning predictions and targets.

    Args:
        predictions: Model predictions
            - Shape: [batch, seq_len]
        targets: Ground truth targets
            - Shape: [batch, seq_len]
        bin_size: Size of bins to aggregate over for Cross-Entropy
    Returns:
        Cross-Entropy loss tensor
            - Shape: [batch, seq_len]
    """
    batch_size, seq_len = predictions.shape

    # Pad to multiple of bin_size
    if seq_len % bin_size != 0:
        pad_len = bin_size - (seq_len % bin_size)
        pred_padded = F.pad(predictions, (0, pad_len), value=0)
        target_padded = F.pad(targets, (0, pad_len), value=0)
    else:
        pred_padded = predictions
        target_padded = targets

    padded_len = pred_padded.shape[1]
    num_bins = padded_len // bin_size

    # Reshape into bins: [batch, num_bins, bin_size]
    pred_bins = pred_padded.reshape(batch_size, num_bins, bin_size)
    target_bins = target_padded.reshape(batch_size, num_bins, bin_size)

    # Normalize predictions within bins (create probability distribution)
    pred_sum = pred_bins.sum(dim=2, keepdim=True)  # [batch, num_bins, 1]
    multinomial_prob = pred_bins / (pred_sum + 1e-7)

    # Categorical cross-entropy per position: -y * log(p)
    ce_per_position = -target_bins * torch.log(multinomial_prob + 1e-7)
    # Shape: [batch, num_bins, bin_size]

    # Flatten back to sequence dimension
    ce_loss_padded = ce_per_position.reshape(batch_size, padded_len)

    # Trim back to original sequence length
    ce_loss = ce_loss_padded[:, :seq_len]
    # Shape: [batch, seq_len]
    return ce_loss


class BaseRegressionLoss(ABC):
    """Base class for regression losses on sequential biological data.

    This abstract class defines the interface that all loss functions must implement
    for use in the multi-modal training pipeline.
    """

    @abstractmethod
    def compute(self, predictions: torch.Tensor, targets: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Compute loss between predictions and targets.

        Args:
            predictions: Model predictions
                - Shape: [batch, seq_len] or [batch, seq_len, channels]
            targets: Ground truth targets
                - Shape: [batch, seq_len] or [batch, seq_len, channels]
            mask: Optional binary mask where 1 = include in loss, 0 = exclude
                - Shape: [batch, seq_len]

        Returns:
            Scalar loss tensor
        """
        pass

    def __call__(self, predictions: torch.Tensor, targets: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Convenience method to call compute."""
        return self.compute(predictions, targets, mask)



class HuberKldivergenceLoss(BaseRegressionLoss):
    """Combines magnitude loss with distribution loss."""

    def __init__(self, magnitude_weight: float = 2.0, distribution_weight: float = 5.0, delta: float = 1.0):
        """Initialize HybridLoss."""
        self.magnitude_weight = magnitude_weight
        self.distribution_weight = distribution_weight
        self.delta = delta

    def compute(self, predictions: torch.Tensor, targets: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Compute Hybrid loss combining magnitude and distribution losses."""
        # Huber for absolute magnitude
        huber_loss = F.huber_loss(predictions, targets, reduction="none", delta=self.delta)

        # KL div for distribution/shape
        pred_dist = F.softmax(predictions, dim=1)
        target_dist = targets / (targets.sum(dim=1, keepdim=True) + 1e-7)
        kl_loss = F.kl_div(torch.log(pred_dist + 1e-7), target_dist, reduction="none", log_target=False)

        loss = self.magnitude_weight * huber_loss + self.distribution_weight * kl_loss

        if mask is not None:
            loss = loss * mask

        return loss


class HuberBinnedKldivergenceLoss(BaseRegressionLoss):
    """Combines magnitude loss with binned distribution loss."""

    def __init__(self, magnitude_weight: float = 2.0, distribution_weight: float = 5.0, delta: float = 1.0, bin_size: int = 128):
        """Initialize HybridLoss."""
        self.magnitude_weight = magnitude_weight
        self.distribution_weight = distribution_weight
        self.delta = delta
        self.bin_size = bin_size

    def compute(self, predictions: torch.Tensor, targets: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Compute Hybrid loss combining magnitude and binned distribution losses."""
        # Huber for absolute magnitude
        huber_loss = F.huber_loss(predictions, targets, reduction="none", delta=self.delta)

        # Binned KL div for distribution/shape
        kl_loss = _binned_kl_divergence(predictions, targets, bin_size=self.bin_size)

        loss = self.magnitude_weight * huber_loss + self.distribution_weight * kl_loss

        if mask is not None:
            loss = loss * mask

        return loss


class HuberBinnedCrossEntropyLoss(BaseRegressionLoss):
    """Combines magnitude loss with binned cross-entropy distribution loss."""

    def __init__(self, magnitude_weight: float = 2.0, distribution_weight: float = 5.0, delta: float = 1.0, bin_size: int = 128):
        """Initialize HybridLoss."""
        self.magnitude_weight = magnitude_weight
        self.distribution_weight = distribution_weight
        self.delta = delta
        self.bin_size = bin_size

    def compute(self, predictions: torch.Tensor, targets: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Compute Hybrid loss combining magnitude and binned cross-entropy losses."""
        # Huber for absolute magnitude
        huber_loss = F.huber_loss(predictions, targets, reduction="none", delta=self.delta)

        # Binned Cross-Entropy for distribution/shape
        ce_loss = _binned_cross_entropy(predictions, targets, bin_size=self.bin_size)

        loss = self.magnitude_weight * huber_loss + self.distribution_weight * ce_loss

        if mask is not None:
            loss = loss * mask

        return loss


class l1KldivergenceLoss(BaseRegressionLoss):
    """Combines magnitude loss with distribution loss."""

    def __init__(self, magnitude_weight: float = 2.0, distribution_weight: float = 5.0):
        """Initialize HybridLoss."""
        self.magnitude_weight = magnitude_weight
        self.distribution_weight = distribution_weight

    def compute(self, predictions: torch.Tensor, targets: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Compute Hybrid loss combining magnitude and distribution losses."""
        # L1 for absolute magnitude
        l1_loss = F.l1_loss(predictions, targets, reduction="none")

        # KL div for distribution/shape
        pred_dist = F.softmax(predictions, dim=1)
        target_dist = targets / (targets.sum(dim=1, keepdim=True) + 1e-7)
        kl_loss = F.kl_div(torch.log(pred_dist + 1e-7), target_dist, reduction="none", log_target=False)

        loss = self.magnitude_weight * l1_loss + self.distribution_weight * kl_loss

        if mask is not None:
            loss = loss * mask

        return loss


class l1BinnedKldivergenceLoss(BaseRegressionLoss):
    """Combines magnitude loss with binned distribution loss."""

    def __init__(self, magnitude_weight: float = 2.0, distribution_weight: float = 5.0, bin_size: int = 128):
        """Initialize HybridLoss."""
        self.magnitude_weight = magnitude_weight
        self.distribution_weight = distribution_weight
        self.bin_size = bin_size

    def compute(self, predictions: torch.Tensor, targets: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Compute Hybrid loss combining magnitude and binned distribution losses."""
        # L1 for absolute magnitude
        l1_loss = F.l1_loss(predictions, targets, reduction="none")

        # Binned KL div for distribution/shape
        kl_loss = _binned_kl_divergence(predictions, targets, bin_size=self.bin_size)

        loss = self.magnitude_weight * l1_loss + self.distribution_weight * kl_loss

        if mask is not None:
            loss = loss * mask

        return loss


class l1BinnedCrossEntropyLoss(BaseRegressionLoss):
    """Combines magnitude loss with binned cross-entropy distribution loss."""

    def __init__(self, magnitude_weight: float = 2.0, distribution_weight: float = 5.0, bin_size: int = 128):
        """Initialize HybridLoss."""
        self.magnitude_weight = magnitude_weight
        self.distribution_weight = distribution_weight
        self.bin_size = bin_size

    def compute(self, predictions: torch.Tensor, targets: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Compute Hybrid loss combining magnitude and binned cross-entropy losses."""
        # L1 for absolute magnitude
        l1_loss = F.l1_loss(predictions, targets, reduction="none")

        # Binned Cross-Entropy for distribution/shape
        ce_loss = _binned_cross_entropy(predictions, targets, bin_size=self.bin_size)

        loss = self.magnitude_weight * l1_loss + self.distribution_weight * ce_loss

        if mask is not None:
            loss = loss * mask

        return loss


class PoissonKlDistributionLoss(BaseRegressionLoss):
    """Poisson NLL for magnitude + simple distribution matching."""

    def __init__(
        self,
        poisson_weight: float = 2.0,
        distribution_weight: float = 5.0,
        log_input: bool = False,
        full: bool = False,
        eps: float = 1e-6,
    ):
        """Initialize PoissonWithDistributionLoss."""
        self.poisson_weight = poisson_weight
        self.distribution_weight = distribution_weight
        self.eps = eps

        self.poisson_loss = nn.PoissonNLLLoss(log_input=log_input, full=full, eps=eps, reduction="none")

    def compute(self, predictions: torch.Tensor, targets: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Compute Poisson with distribution loss."""
        # Ensure positivity
        predictions = torch.clamp(predictions, min=self.eps)
        targets = torch.clamp(targets, min=0.0)

        # Flatten if needed
        if predictions.dim() == 3 and predictions.shape[-1] == 1:
            predictions = predictions.squeeze(-1)
            targets = targets.squeeze(-1)
            if mask is not None and mask.dim() == 3:
                mask = mask.squeeze(-1)

        # 1. Poisson loss for magnitude
        poisson_loss = self.poisson_loss(predictions, targets)

        # KL div for distribution/shape
        pred_dist = F.softmax(predictions, dim=1)
        target_dist = targets / (targets.sum(dim=1, keepdim=True) + 1e-7)
        kl_loss = F.kl_div(torch.log(pred_dist + 1e-7), target_dist, reduction="none", log_target=False)

        # Combine
        total_loss = self.poisson_weight * poisson_loss + self.distribution_weight * kl_loss

        # Apply mask
        if mask is not None:
            total_loss = total_loss * mask

        return total_loss


class PoissonBinnedKldivergenceLoss(BaseRegressionLoss):
    """Poisson NLL for magnitude + binned distribution matching."""

    def __init__(
        self,
        poisson_weight: float = 2.0,
        distribution_weight: float = 5.0,
        bin_size: int = 128,
        log_input: bool = False,
        full: bool = False,
        eps: float = 1e-6,
    ):
        """Initialize PoissonWithBinnedDistributionLoss."""
        self.poisson_weight = poisson_weight
        self.distribution_weight = distribution_weight
        self.bin_size = bin_size
        self.eps = eps

        self.poisson_loss = nn.PoissonNLLLoss(log_input=log_input, full=full, eps=eps, reduction="none")

    def compute(self, predictions: torch.Tensor, targets: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Compute Poisson with binned distribution loss."""
        # Ensure positivity
        predictions = torch.clamp(predictions, min=self.eps)
        targets = torch.clamp(targets, min=0.0)

        # Flatten if needed
        if predictions.dim() == 3 and predictions.shape[-1] == 1:
            predictions = predictions.squeeze(-1)
            targets = targets.squeeze(-1)
            if mask is not None and mask.dim() == 3:
                mask = mask.squeeze(-1)

        # 1. Poisson loss for magnitude
        poisson_loss = self.poisson_loss(predictions, targets)

        # Binned KL div for distribution/shape
        kl_loss = _binned_kl_divergence(predictions, targets, bin_size=self.bin_size)

        # Combine
        total_loss = self.poisson_weight * poisson_loss + self.distribution_weight * kl_loss

        # Apply mask
        if mask is not None:
            total_loss = total_loss * mask

        return total_loss

class PoissonBinnedCrossEntropyLoss(BaseRegressionLoss):
    """Poisson NLL for magnitude + binned cross-entropy distribution matching."""

    def __init__(
        self,
        poisson_weight: float = 2.0,
        distribution_weight: float = 5.0,
        bin_size: int = 128,
        log_input: bool = False,
        full: bool = False,
        eps: float = 1e-6,
    ):
        """Initialize PoissonWithBinnedCrossEntropyLoss."""
        self.poisson_weight = poisson_weight
        self.distribution_weight = distribution_weight
        self.bin_size = bin_size
        self.eps = eps

        self.poisson_loss = nn.PoissonNLLLoss(log_input=log_input, full=full, eps=eps, reduction="none")

    def compute(self, predictions: torch.Tensor, targets: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Compute Poisson with binned cross-entropy loss."""
        # Ensure positivity
        predictions = torch.clamp(predictions, min=self.eps)
        targets = torch.clamp(targets, min=0.0)

        # Flatten if needed
        if predictions.dim() == 3 and predictions.shape[-1] == 1:
            predictions = predictions.squeeze(-1)
            targets = targets.squeeze(-1)
            if mask is not None and mask.dim() == 3:
                mask = mask.squeeze(-1)

        # 1. Poisson loss for magnitude
        poisson_loss = self.poisson_loss(predictions, targets)

        # Binned Cross-Entropy for distribution/shape
        ce_loss = _binned_cross_entropy(predictions, targets, bin_size=self.bin_size)

        # Combine
        total_loss = self.poisson_weight * poisson_loss + self.distribution_weight * ce_loss

        # Apply mask
        if mask is not None:
            total_loss = total_loss * mask

        return total_loss
