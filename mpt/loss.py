"""
MPT Loss Functions

Contains:
  - rbf_kernel       -- RBF kernel with median-heuristic bandwidth
  - compute_hsic     -- Hilbert-Schmidt Independence Criterion
  - diversity_loss   -- pairwise HSIC diversity penalty
  - MultiPerspectiveLoss -- combined training objective
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def rbf_kernel(X: torch.Tensor, sigma=None) -> torch.Tensor:
    """Compute RBF (Gaussian) kernel matrix with automatic bandwidth selection.

    The bandwidth is chosen via the median heuristic: sigma is set to the
    square root of half the median pairwise squared distance. This avoids
    the degenerate behaviour of a fixed sigma when feature scales vary.

    Args:
        X: (N, D) tensor.
        sigma: Optional fixed bandwidth. If None, the median heuristic is used.

    Returns:
        (N, N) kernel matrix.
    """
    XX = torch.mm(X, X.t())
    diag_X = torch.diag(XX).unsqueeze(1)
    dxx = diag_X + diag_X.t() - 2 * XX
    if sigma is None:
        positive_dists = dxx[dxx > 0]
        if positive_dists.numel() > 0:
            sigma = torch.sqrt(
                torch.median(positive_dists).detach() / 2.0
            ).clamp(min=1e-5)
        else:
            sigma = torch.tensor(1.0, device=X.device)
    return torch.exp(-dxx / (2.0 * sigma ** 2))


def compute_hsic(
    Kx: torch.Tensor, Ky: torch.Tensor, m: int, H: torch.Tensor
) -> torch.Tensor:
    """Compute the (biased) HSIC estimate given pre-computed kernel matrices.

    Args:
        Kx: (m, m) kernel matrix for X.
        Ky: (m, m) kernel matrix for Y.
        m: Sample size.
        H: (m, m) centering matrix (I - 1/m * 11^T).

    Returns:
        Scalar HSIC estimate.
    """
    if m < 2:
        return torch.tensor(0.0, device=Kx.device)
    return (
        torch.trace(torch.mm(torch.mm(Kx, H), torch.mm(Ky, H))) / ((m - 1) ** 2)
    )


def diversity_loss(group_representations: list) -> torch.Tensor:
    """Encourage diversity across perspective representations via pairwise HSIC.

    Computes the average HSIC between every pair of group representation
    matrices. A higher value means perspectives are more statistically
    dependent; the loss penalises this to push perspectives apart.

    Args:
        group_representations: List of (B, embed_dim) tensors, one per group.

    Returns:
        Scalar diversity loss (mean pairwise HSIC).
    """
    num_groups = len(group_representations)
    if num_groups < 2:
        return torch.tensor(0.0, device=group_representations[0].device)

    m = group_representations[0].size(0)
    device = group_representations[0].device
    # Centering matrix -- computed once and reused for all pairs
    H = torch.eye(m, device=device) - 1.0 / m

    kernels = [rbf_kernel(rep) for rep in group_representations]
    total_hsic = torch.tensor(0.0, device=device)
    count = 0
    for i in range(num_groups):
        for j in range(i + 1, num_groups):
            total_hsic += compute_hsic(kernels[i], kernels[j], m, H)
            count += 1

    return total_hsic / count if count > 0 else torch.tensor(0.0, device=device)


class MultiPerspectiveLoss(nn.Module):
    """Combined MPT training loss.

    Weighted sum of four components:
      - main_loss:   primary task loss (cross-entropy or MSE)
      - aux_loss:    auxiliary prediction loss from the [CLS] token
      - recon_loss:  masked feature reconstruction (MSE)
      - div_loss:    diversity penalty (mean pairwise HSIC)

    Args:
        aux_weight (float): Weight for auxiliary loss. Default 0.3.
        recon_weight (float): Weight for reconstruction loss. Default 0.2.
        div_weight (float): Weight for diversity loss. Default 0.1.
    """

    def __init__(
        self,
        aux_weight: float = 0.3,
        recon_weight: float = 0.2,
        div_weight: float = 0.1,
    ):
        super().__init__()
        self.aux_w = aux_weight
        self.recon_w = recon_weight
        self.div_w = div_weight

    def forward(self, outputs: dict, targets: torch.Tensor, task_type: str):
        """
        Args:
            outputs: Dict from MPT.forward() during training.
            targets: (B,) target tensor.
            task_type: 'classification' or 'regression'.

        Returns:
            Tuple of (total_loss, loss_components_dict).
        """
        if task_type == "classification":
            main_loss = F.cross_entropy(
                outputs["final_predictions"], targets.long()
            )
            aux_loss = F.cross_entropy(outputs["aux_predictions"], targets.long())
        else:
            main_loss = F.mse_loss(
                outputs["final_predictions"].squeeze(), targets.float()
            )
            aux_loss = F.mse_loss(
                outputs["aux_predictions"].squeeze(), targets.float()
            )

        rp = outputs["reconstruction_predictions"]
        rt = outputs["reconstruction_targets"]
        recon_loss = (
            F.mse_loss(rp, rt)
            if rp is not None and rp.numel() > 0
            else torch.tensor(0.0, device=main_loss.device)
        )
        div = diversity_loss(outputs["refined_groups"])

        total = (
            main_loss
            + self.aux_w * aux_loss
            + self.recon_w * recon_loss
            + self.div_w * div
        )
        return total, {
            "total": total.item(),
            "main": main_loss.item(),
            "aux": aux_loss.item(),
            "recon": recon_loss.item(),
            "div": div.item(),
        }
