"""
MPT Model Architecture

Contains the Multi-Perspective Transformer (MPT) and all sub-modules:
  - FeatureTokenizer
  - GlobalMaskedReconstruction  (Global Reconstruction Stage)
  - MultiPerspectiveProcessor   (Multi-Perspective Stage)
  - InterGroupInteraction
  - VariableGenerationModule
  - ContextualGatingNetwork
  - MPT                         (top-level model)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureTokenizer(nn.Module):
    """Tokenizes each scalar feature into an embedding vector.

    Each feature value is projected through a shared MLP, then combined
    with a per-feature identity embedding so the model can distinguish
    which feature is being processed.

    Args:
        n_features (int): Number of input features.
        embed_dim (int): Embedding dimensionality.
    """

    def __init__(self, n_features: int, embed_dim: int):
        super().__init__()
        self.n_features = n_features
        self.embed_dim = embed_dim
        self.value_embedding = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.feature_embeddings = nn.Parameter(
            torch.randn(1, n_features, embed_dim) * 0.02
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, n_features) float tensor of feature values.

        Returns:
            Tensor of shape (B, n_features, embed_dim).
        """
        B = x.shape[0]
        x_flat = x.reshape(B * self.n_features, 1)
        embeds = self.value_embedding(x_flat).view(B, self.n_features, self.embed_dim)
        return embeds + self.feature_embeddings


class GlobalMaskedReconstruction(nn.Module):
    """Global Reconstruction Stage with masked token prediction.

    Prepends a [CLS] token to the feature token sequence, applies a
    Transformer encoder, and optionally masks a random subset of feature
    tokens during training to encourage robust representations.

    Args:
        n_features (int): Number of input features.
        embed_dim (int): Embedding dimensionality.
        n_classes (int): Output classes (classification) or 1 (regression).
        task_type (str): 'classification' or 'regression'.
        mask_prob (float): Probability of masking each feature token.
    """

    def __init__(
        self,
        n_features: int,
        embed_dim: int,
        n_classes: int,
        task_type: str,
        mask_prob: float = 0.15,
    ):
        super().__init__()
        self.n_features = n_features
        self.embed_dim = embed_dim
        self.mask_prob = mask_prob

        self.feature_tokenizer = FeatureTokenizer(n_features, embed_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.position_embeddings = nn.Parameter(
            torch.randn(1, n_features + 1, embed_dim) * 0.02
        )
        self.mask_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=4,
            dim_feedforward=embed_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.global_transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.reconstruction_head = nn.Linear(embed_dim, 1)

        out_dim = n_classes if task_type == "classification" else 1
        self.aux_prediction_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim // 2, out_dim),
        )

    def forward(self, x: torch.Tensor, training: bool = True) -> dict:
        """
        Args:
            x: (B, n_features) input tensor.
            training: Whether to apply masking.

        Returns:
            Dict with keys:
              - learned_representations: (B, n_features, embed_dim)
              - reconstruction_predictions: masked feature predictions or None
              - reconstruction_targets: original values at masked positions or None
              - aux_predictions: (B, n_classes) auxiliary head output
        """
        B, device = x.size(0), x.device
        feature_tokens = self.feature_tokenizer(x)
        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, feature_tokens], dim=1) + self.position_embeddings

        recon_preds, recon_targets = None, None

        if training:
            mask = torch.rand(B, self.n_features, device=device) < self.mask_prob
            if mask.any():
                recon_targets = x[mask]
                # Use torch.where to avoid silent failure from chained indexing
                mask_expanded = mask.unsqueeze(-1).expand_as(tokens[:, 1:, :])
                mask_token_exp = self.mask_token.expand_as(tokens[:, 1:, :])
                tokens = torch.cat(
                    [
                        tokens[:, :1, :],
                        torch.where(mask_expanded, mask_token_exp, tokens[:, 1:, :]),
                    ],
                    dim=1,
                )

        out = self.global_transformer(tokens)

        if training and recon_targets is not None and recon_targets.nelement() > 0:
            recon_preds = self.reconstruction_head(out[:, 1:, :][mask]).squeeze(-1)

        aux_preds = self.aux_prediction_head(out[:, 0, :])

        return {
            "learned_representations": out[:, 1:, :],
            "reconstruction_predictions": recon_preds,
            "reconstruction_targets": recon_targets,
            "aux_predictions": aux_preds,
        }


class PerspectiveSpecificTransformer(nn.Module):
    """Single-perspective Transformer encoder.

    Args:
        embed_dim (int): Embedding dimensionality.
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=4,
            dim_feedforward=embed_dim,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.transformer(x)


class MultiPerspectiveProcessor(nn.Module):
    """Multi-Perspective Stage: processes the shared representation through
    multiple independent perspective-specific Transformers.

    Args:
        n_features (int): Number of input features.
        max_groups (int): Number of perspectives (groups).
        embed_dim (int): Embedding dimensionality.
    """

    def __init__(self, n_features: int, max_groups: int, embed_dim: int):
        super().__init__()
        self.max_groups = max_groups
        self.group_cls_tokens = nn.Parameter(
            torch.randn(max_groups, embed_dim) * 0.02
        )
        self.group_transformers = nn.ModuleList(
            [PerspectiveSpecificTransformer(embed_dim) for _ in range(max_groups)]
        )
        self.group_position_embeddings = nn.Parameter(
            torch.randn(1, n_features + 1, embed_dim) * 0.02
        )

    def forward(self, learned_repr: torch.Tensor):
        """
        Args:
            learned_repr: (B, n_features, embed_dim) from GlobalMaskedReconstruction.

        Returns:
            context_vectors: list of max_groups tensors, each (B, embed_dim)
            spec_outputs: list of dicts with 'variable_interpretations' key
        """
        B = learned_repr.size(0)
        context_vectors, spec_outputs = [], []
        for g in range(self.max_groups):
            cls = self.group_cls_tokens[g].unsqueeze(0).expand(B, 1, -1)
            inp = torch.cat([cls, learned_repr], dim=1) + self.group_position_embeddings
            out = self.group_transformers[g](inp)
            context_vectors.append(out.mean(dim=1))
            spec_outputs.append({"variable_interpretations": out[:, 1:, :]})
        return context_vectors, spec_outputs


class InterGroupInteraction(nn.Module):
    """Cross-perspective attention that lets each perspective attend to all
    others, producing refined per-group representations.

    Args:
        embed_dim (int): Embedding dimensionality.
        max_groups (int): Number of perspectives.
    """

    def __init__(self, embed_dim: int, max_groups: int):
        super().__init__()
        self.max_groups = max_groups
        self.attention = nn.MultiheadAttention(
            embed_dim, num_heads=4, batch_first=True, dropout=0.1
        )
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.ffns = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embed_dim, embed_dim * 2),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(embed_dim * 2, embed_dim),
                )
                for _ in range(max_groups)
            ]
        )

    def forward(self, group_reps: list) -> list:
        """
        Args:
            group_reps: list of (B, embed_dim) tensors, one per perspective.

        Returns:
            List of (B, embed_dim) refined tensors.
        """
        seq = torch.stack(group_reps, dim=1)  # (B, G, embed_dim)
        out, _ = self.attention(seq, seq, seq)
        enhanced = self.layer_norm(seq + out)
        return [self.ffns[g](enhanced[:, g, :]) for g in range(self.max_groups)]


class PerspectiveVariableGenerator(nn.Module):
    """Generates one new synthetic feature per perspective by attending from
    the refined group context onto per-feature variable interpretations.

    Args:
        embed_dim (int): Embedding dimensionality.
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads=4, batch_first=True, dropout=0.1
        )
        self.generator = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1),
        )

    def forward(self, refined: torch.Tensor, var_interp: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(refined.unsqueeze(1), var_interp, var_interp)
        combined = torch.cat([attn_out.squeeze(1), refined], dim=-1)
        return self.generator(combined)


class VariableGenerationModule(nn.Module):
    """Applies one PerspectiveVariableGenerator per perspective group.

    Args:
        max_groups (int): Number of perspectives.
        embed_dim (int): Embedding dimensionality.
    """

    def __init__(self, max_groups: int, embed_dim: int):
        super().__init__()
        self.generators = nn.ModuleList(
            [PerspectiveVariableGenerator(embed_dim) for _ in range(max_groups)]
        )

    def forward(self, refined: list, spec_outputs: list) -> list:
        """
        Args:
            refined: list of (B, embed_dim) refined group tensors.
            spec_outputs: list of dicts with 'variable_interpretations'.

        Returns:
            List of (B, 1) new feature tensors.
        """
        return [
            self.generators[i](r, s["variable_interpretations"])
            for i, (r, s) in enumerate(zip(refined, spec_outputs))
        ]


class AdaptiveGumbelSoftmax(nn.Module):
    """Gumbel-Softmax with a learnable temperature parameter.

    Args:
        init_temp (float): Initial temperature value.
    """

    def __init__(self, init_temp: float = 1.0):
        super().__init__()
        self.log_temp = nn.Parameter(torch.log(torch.tensor(init_temp)))

    def forward(self, logits: torch.Tensor, hard: bool = False) -> torch.Tensor:
        return F.gumbel_softmax(logits, tau=torch.exp(self.log_temp), hard=hard)


class ContextualGatingNetwork(nn.Module):
    """Soft gate that weights the contribution of each perspective's generated
    feature using a Transformer encoder over the refined group representations.

    Args:
        embed_dim (int): Embedding dimensionality.
        max_groups (int): Number of perspectives.
        k_samples (int): Number of Gumbel samples averaged during training.
    """

    def __init__(self, embed_dim: int, max_groups: int, k_samples: int = 5):
        super().__init__()
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=4,
                dim_feedforward=embed_dim,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=2,
        )
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, 1),
        )
        self.gumbel = AdaptiveGumbelSoftmax()
        self.k_samples = k_samples

    def forward(self, group_reps: list, training: bool = True) -> torch.Tensor:
        """
        Args:
            group_reps: list of (B, embed_dim) refined group tensors.
            training: use averaged soft samples (True) or hard argmax (False).

        Returns:
            (B, max_groups) gate weights.
        """
        seq = torch.stack(group_reps, dim=1)
        out = self.encoder(seq)
        logits = self.head(out).squeeze(-1)
        if training and self.k_samples > 1:
            samples = [self.gumbel(logits, hard=False) for _ in range(self.k_samples)]
            return torch.stack(samples).mean(dim=0)
        return self.gumbel(logits, hard=not training)


class MPT(nn.Module):
    """Multi-Perspective Transformer (MPT).

    Learns multiple complementary perspectives over tabular features and
    combines them through an adaptive gating mechanism to produce a compact
    set of generated features suitable for downstream prediction.

    Architecture stages:
        1. Global Reconstruction Stage  -- masked-token self-supervised pre-text
        2. Multi-Perspective Stage      -- G independent perspective encoders
        3. Inter-Group Interaction      -- cross-perspective attention
        4. Variable Generation          -- one synthetic feature per perspective
        5. Contextual Gating            -- adaptive weighting of perspectives
        6. Prediction Head              -- final task output

    Args:
        n_features (int): Number of input features.
        n_classes (int): Number of output classes (classification) or 1 (regression).
        task_type (str): 'classification' or 'regression'.
        max_groups (int): Number of perspectives. Default 4.
        embed_dim (int): Embedding dimensionality. Default 64.
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        task_type: str,
        max_groups: int = 4,
        embed_dim: int = 64,
    ):
        super().__init__()
        self.task_type = task_type
        self.max_groups = max_groups

        self.global_reconstruction = GlobalMaskedReconstruction(
            n_features, embed_dim, n_classes, task_type
        )
        self.multi_perspective = MultiPerspectiveProcessor(
            n_features, max_groups, embed_dim
        )
        self.inter_group = InterGroupInteraction(embed_dim, max_groups)
        self.variable_gen = VariableGenerationModule(max_groups, embed_dim)
        self.gating = ContextualGatingNetwork(embed_dim, max_groups, k_samples=5)
        self.bn = nn.BatchNorm1d(max_groups)
        self.prediction_head = nn.Sequential(
            nn.Linear(max_groups, max_groups * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(max_groups * 2, max_groups * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(
                max_groups * 2, n_classes if task_type == "classification" else 1
            ),
        )

    def forward(self, x: torch.Tensor, training: bool = True) -> dict:
        """
        Args:
            x: (B, n_features) input tensor.
            training: controls masking and Gumbel sampling behaviour.

        Returns:
            Dict with keys:
              - final_predictions: (B, n_classes) or (B, 1)
              - new_features: (B, max_groups) gated generated features
              - selection_mask: (B, max_groups) gate weights
              Training only:
              - aux_predictions, reconstruction_predictions,
                reconstruction_targets, refined_groups
        """
        p1 = self.global_reconstruction(x, training=training)
        ctx, spec = self.multi_perspective(p1["learned_representations"])
        refined = self.inter_group(ctx)
        new_vars = torch.cat(self.variable_gen(refined, spec), dim=1)
        new_vars = self.bn(new_vars)
        # Gate uses post-interaction refined representations (not pre-interaction ctx)
        mask = self.gating(refined, training=training)
        gated = new_vars * mask
        preds = self.prediction_head(gated)

        out = {
            "final_predictions": preds,
            "new_features": gated,
            "selection_mask": mask,
        }
        if training:
            out.update(
                {
                    "aux_predictions": p1["aux_predictions"],
                    "reconstruction_predictions": p1["reconstruction_predictions"],
                    "reconstruction_targets": p1["reconstruction_targets"],
                    "refined_groups": refined,
                }
            )
        return out

    def generate_features(
        self, data_np: np.ndarray, batch_size: int, device: torch.device
    ):
        """Extract generated features from raw numpy data.

        Args:
            data_np: (N, n_features) float32 array.
            batch_size: Inference batch size.
            device: Target device.

        Returns:
            Tuple of (features array (N, max_groups), mask array (N, max_groups)).
        """
        self.eval()
        n = len(data_np)
        G = self.max_groups
        all_feats = np.empty((n, G), dtype=np.float32)
        all_masks = np.empty((n, G), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, n, batch_size):
                end = min(i + batch_size, n)
                batch = torch.from_numpy(data_np[i:end]).float().to(device)
                out = self(batch, training=False)
                all_feats[i:end] = out["new_features"].cpu().numpy()
                all_masks[i:end] = out["selection_mask"].cpu().numpy()
        return all_feats, all_masks
