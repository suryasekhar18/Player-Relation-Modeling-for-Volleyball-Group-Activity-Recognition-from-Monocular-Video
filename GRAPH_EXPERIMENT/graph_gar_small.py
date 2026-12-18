"""Small-data relation/interaction graph model for volleyball tactics."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


NEG = -1e4
GRAPH_MODES = ("rm", "rm_no_spatial", "im", "im_no_ball", "both", "bicausal")
MODES = GRAPH_MODES
TRAINING_MODES = (*GRAPH_MODES, "k_only")


def tf_encoder(d: int, layers: int = 1, heads: int = 4, ff: int | None = None,
               drop: float = 0.2) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d, heads, ff or 2 * d, dropout=drop, batch_first=True, norm_first=True
    )
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(x.dtype)
    return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def _safe_temporal_mask(mask: torch.Tensor) -> torch.Tensor:
    """Unmask one dummy key for all-missing nodes to keep attention finite."""
    padding = ~mask
    all_missing = padding.all(dim=1)
    if all_missing.any():
        padding = padding.clone()
        padding[all_missing, 0] = False
    return padding


class Branch(nn.Module):
    def __init__(self, d: int, k_dim: int, drop: float) -> None:
        super().__init__()
        self.k_proj = nn.Linear(k_dim, d) if k_dim else None
        self.temporal = tf_encoder(d, drop=drop)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, 65, d))

    def finish(self, frame_feat: torch.Tensor, kinematics: torch.Tensor | None):
        batch, time, _ = frame_feat.shape
        if time > self.pos.shape[1]:
            raise ValueError(f"Sequence length {time} exceeds positional limit")
        if self.k_proj is not None and kinematics is not None:
            frame_feat = frame_feat + self.k_proj(kinematics)
        x = frame_feat + self.pos[:, :time]
        encoded = self.temporal(torch.cat([self.cls.expand(batch, -1, -1), x], dim=1))
        return encoded[:, 0]


class RelationBranch(Branch):
    """Dual-path spatial/temporal encoder for six players and an exchange node."""

    def __init__(
        self, d: int, k_dim: int, drop: float, spatial_attention: bool = True
    ) -> None:
        super().__init__(d, k_dim, drop)
        self.spatial_attention = spatial_attention
        self.spatial1 = tf_encoder(d, drop=drop)
        self.temporal1 = tf_encoder(d, drop=drop)
        self.spatial2 = tf_encoder(d, drop=drop)
        self.temporal2 = tf_encoder(d, drop=drop)
        self.empty = nn.Parameter(torch.zeros(1, 1, 1, d))
        self.to_token = nn.Linear(d, d)

    @staticmethod
    def _spatial(
        encoder: nn.TransformerEncoder, x: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        batch, nodes, time, width = x.shape
        values = x.permute(0, 2, 1, 3).reshape(batch * time, nodes, width)
        padding = ~mask.permute(0, 2, 1).reshape(batch * time, nodes)
        result = encoder(values, src_key_padding_mask=padding)
        result = torch.nan_to_num(result)
        result = result * (~padding).unsqueeze(-1).to(result.dtype)
        return result.reshape(batch, time, nodes, width).permute(0, 2, 1, 3)

    @staticmethod
    def _temporal(
        encoder: nn.TransformerEncoder, x: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        batch, nodes, time, width = x.shape
        values = x.reshape(batch * nodes, time, width)
        padding = _safe_temporal_mask(mask.reshape(batch * nodes, time))
        result = encoder(values, src_key_padding_mask=padding)
        result = torch.nan_to_num(result)
        result = result * mask.reshape(batch * nodes, time).unsqueeze(-1).to(result.dtype)
        return result.reshape(batch, nodes, time, width)

    def forward(
        self, h: torch.Tensor, mask: torch.Tensor, kinematics: torch.Tensor | None,
        external: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, time, width = h.shape
        token = external if external is not None else self.empty.expand(batch, 1, time, width)
        x = torch.cat([h, token], dim=1)
        token_mask = torch.ones(
            batch, 1, time, device=mask.device, dtype=torch.bool
        )
        mask_x = torch.cat([mask.bool(), token_mask], dim=1)
        if self.spatial_attention:
            out = (
                self._temporal(
                    self.temporal1, self._spatial(self.spatial1, x, mask_x), mask_x
                )
                + self._spatial(
                    self.spatial2, self._temporal(self.temporal2, x, mask_x), mask_x
                )
            )
        else:
            out = (
                self._temporal(self.temporal1, x, mask_x)
                + self._temporal(self.temporal2, x, mask_x)
            )
        frame = masked_mean(out, mask_x)
        return self.finish(frame, kinematics), self.to_token(frame).unsqueeze(1)


class InteractionBranch(Branch):
    """Learned player/ball pair graph followed by temporal edge attention."""

    def __init__(self, d: int, k_dim: int, drop: float, n_nodes: int = 8) -> None:
        super().__init__(d, k_dim, drop)
        self.n_nodes = n_nodes
        self.value = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d)
        self.edge_in = nn.Linear(n_nodes * n_nodes, d)
        self.edge_attention = nn.MultiheadAttention(d, 4, dropout=drop, batch_first=True)
        self.edge_out = nn.Linear(d, n_nodes * n_nodes)
        self.empty = nn.Parameter(torch.zeros(1, 1, 1, d))
        self.to_token = nn.Linear(d, d)

    def forward(
        self, h: torch.Tensor, mask: torch.Tensor, kinematics: torch.Tensor | None,
        external: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, time, width = h.shape
        token = external if external is not None else self.empty.expand(batch, 1, time, width)
        values = torch.cat([h, token], dim=1)
        token_mask = torch.ones(
            batch, 1, time, device=mask.device, dtype=torch.bool
        )
        mask_x = torch.cat([mask.bool(), token_mask], dim=1)
        nodes = values.permute(0, 2, 1, 3)
        valid = mask_x.permute(0, 2, 1)
        edge_mask = valid.unsqueeze(-1) & valid.unsqueeze(-2)
        identity = torch.eye(
            self.n_nodes, device=h.device, dtype=torch.bool
        ).view(1, 1, self.n_nodes, self.n_nodes)
        # Absent query nodes get only a private dummy self-loop; they cannot
        # contribute to any present node and are zeroed before pooling.
        edge_mask = edge_mask | (
            identity & (~valid).unsqueeze(-1) & (~valid).unsqueeze(-2)
        )
        scores = (nodes @ nodes.transpose(-1, -2)) / (width ** 0.5)
        scores = scores.masked_fill(~edge_mask, NEG)
        edge = self.edge_in(scores.reshape(batch, time, self.n_nodes ** 2))
        edge, _ = self.edge_attention(edge, edge, edge, need_weights=False)
        adjacency = self.edge_out(edge).reshape(
            batch, time, self.n_nodes, self.n_nodes
        )
        adjacency = adjacency.masked_fill(~edge_mask, NEG).softmax(dim=-1)
        interaction = F.relu(adjacency @ self.norm(self.value(nodes)))
        interaction = interaction * valid.unsqueeze(-1).to(interaction.dtype)
        interaction = interaction.permute(0, 2, 1, 3)
        frame = masked_mean(interaction, mask_x)
        return self.finish(frame, kinematics), self.to_token(frame).unsqueeze(1)


class GraphGAR(nn.Module):
    def __init__(
        self,
        feat_dim: int = 5,
        k_dim: int = 18,
        d: int = 48,
        n_cls: int = 4,
        drop: float = 0.2,
        mode: str = "bicausal",
        max_frames: int = 16,
    ) -> None:
        super().__init__()
        if mode not in GRAPH_MODES:
            raise ValueError(f"Unknown graph mode {mode!r}; expected one of {GRAPH_MODES}")
        if d % 4:
            raise ValueError("d must be divisible by 4 for four attention heads")
        if max_frames > 64:
            raise ValueError("max_frames must not exceed 64")
        self.mode = mode
        self.max_frames = max_frames
        self.embed = nn.Linear(feat_dim, d)
        self.player_type = nn.Parameter(torch.zeros(1, 1, 1, d))
        self.ball_type = nn.Parameter(torch.zeros(1, 1, 1, d))
        self.relation = RelationBranch(
            d, k_dim, drop, spatial_attention=mode != "rm_no_spatial"
        )
        self.interaction = InteractionBranch(d, k_dim, drop)
        self.head_r = nn.Linear(d, n_cls)
        self.head_i = nn.Linear(d, n_cls)
        self.fusion = tf_encoder(d, drop=drop)
        self.fcls = nn.Parameter(torch.zeros(1, 1, d))
        self.head_f = nn.Linear(d, n_cls)
        self.dropout = nn.Dropout(drop)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor,
        kinematics: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != 7:
            raise ValueError("X must have shape (batch, 7 nodes, time, features)")
        batch, _, time, _ = x.shape
        if mask.shape != x.shape[:3]:
            raise ValueError("M must have shape (batch, 7, time)")
        if time > self.max_frames:
            raise ValueError(f"Sequence length {time} exceeds max_frames={self.max_frames}")
        if kinematics is not None and kinematics.shape[:2] != (batch, time):
            raise ValueError("K must have shape (batch, time, k_dim)")

        mask = mask.bool().clone()
        nodes = self.dropout(self.embed(x))
        nodes[:, :6] = nodes[:, :6] + self.player_type
        nodes[:, 6:7] = nodes[:, 6:7] + self.ball_type
        nodes = nodes * mask.unsqueeze(-1).to(nodes.dtype)
        if self.mode == "im_no_ball":
            mask[:, 6] = False
            nodes[:, 6] = 0.0
        players, player_mask = nodes[:, :6], mask[:, :6]

        if self.mode in ("rm", "rm_no_spatial"):
            c, _ = self.relation(players, player_mask, kinematics)
            logits = self.head_r(c)
            return {"pred": logits, "logits_r": logits}
        if self.mode in ("im", "im_no_ball"):
            c, _ = self.interaction(nodes, mask, kinematics)
            logits = self.head_i(c)
            return {"pred": logits, "logits_i": logits}

        if self.mode == "bicausal":
            _, token_r = self.relation(players, player_mask, kinematics)
            _, token_i = self.interaction(nodes, mask, kinematics)
            c_r, _ = self.relation(
                players, player_mask, kinematics, external=token_i
            )
            c_i, _ = self.interaction(nodes, mask, kinematics, external=token_r)
        else:
            c_r, _ = self.relation(players, player_mask, kinematics)
            c_i, _ = self.interaction(nodes, mask, kinematics)
        fused = self.fusion(torch.cat([
            self.fcls.expand(batch, -1, -1), c_r.unsqueeze(1), c_i.unsqueeze(1)
        ], dim=1))[:, 0]
        logits_r, logits_i = self.head_r(c_r), self.head_i(c_i)
        logits_f = self.head_f(fused)
        return {
            "pred": logits_f,
            "logits_r": logits_r,
            "logits_i": logits_i,
            "logits_f": logits_f,
        }


class KOnlyGraphGAR(nn.Module):
    def __init__(
        self,
        k_dim: int = 18,
        d: int = 48,
        n_cls: int = 4,
        drop: float = 0.2,
        max_frames: int = 16,
    ) -> None:
        super().__init__()
        self.k_dim = k_dim
        self.max_frames = max_frames
        self.branch = Branch(d, k_dim, drop)
        self.head = nn.Linear(d, n_cls)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor,
        kinematics: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if kinematics is None or kinematics.ndim != 3:
            raise ValueError("K-only model requires K with shape (batch, time, k_dim)")
        batch, time, k_dim = kinematics.shape
        if k_dim != self.k_dim:
            raise ValueError(f"K-only model expects {self.k_dim} channels, found {k_dim}")
        if time > self.max_frames:
            raise ValueError(
                f"Sequence length {time} exceeds max_frames={self.max_frames}"
            )
        frame_features = kinematics.new_zeros((batch, time, self.branch.cls.shape[-1]))
        representation = self.branch.finish(frame_features, kinematics)
        logits = self.head(representation)
        return {"pred": logits, "logits_k": logits}


def sym_kl(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    log_a, log_b = F.log_softmax(a, dim=-1), F.log_softmax(b, dim=-1)
    p_a, p_b = log_a.exp(), log_b.exp()
    return 0.5 * (
        F.kl_div(log_a, p_b, reduction="batchmean")
        + F.kl_div(log_b, p_a, reduction="batchmean")
    )


def compute_loss(
    outputs: dict[str, torch.Tensor],
    targets: torch.Tensor,
    mode: str,
    class_weights: torch.Tensor | None = None,
    lam_kl: float = 0.3,
    smooth: float = 0.05,
) -> torch.Tensor:
    def ce(logits: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            logits, targets, weight=class_weights, label_smoothing=smooth
        )

    if mode in ("rm", "rm_no_spatial"):
        return ce(outputs["logits_r"])
    if mode == "k_only":
        return ce(outputs["logits_k"])
    if mode in ("im", "im_no_ball"):
        return ce(outputs["logits_i"])
    loss = ce(outputs["logits_f"]) + 0.5 * (
        ce(outputs["logits_r"]) + ce(outputs["logits_i"])
    )
    if mode == "bicausal":
        loss = loss + lam_kl * sym_kl(
            outputs["logits_r"], outputs["logits_i"]
        )
    return loss


@torch.no_grad()
def augment(
    x: torch.Tensor,
    mask: torch.Tensor,
    p_ball_drop: float = 0.15,
    jitter: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    x, mask = x.clone(), mask.clone()
    drop = torch.rand(
        mask.shape[0], mask.shape[2], device=mask.device
    ) < p_ball_drop
    mask[:, 6] = mask[:, 6] * (~drop).to(mask.dtype)
    x = x + jitter * torch.randn_like(x)
    return x * mask.unsqueeze(-1).to(x.dtype), mask


if __name__ == "__main__":
    torch.manual_seed(7)
    batch, frames, feat_dim, k_dim = 4, 16, 5, 18
    x = torch.randn(batch, 7, frames, feat_dim)
    mask = (torch.rand(batch, 7, frames) > 0.2).float()
    mask[0, :, :] = 0.0
    kinematics = torch.randn(batch, frames, k_dim)
    labels = torch.randint(0, 4, (batch,))
    for mode_name in GRAPH_MODES:
        model = GraphGAR(feat_dim, k_dim, mode=mode_name)
        augmented_x, augmented_mask = augment(x, mask)
        output = model(augmented_x, augmented_mask, kinematics)
        loss = compute_loss(output, labels, mode_name)
        loss.backward()
        if output["pred"].shape != (batch, 4) or not torch.isfinite(loss):
            raise RuntimeError(f"Invalid smoke-test output for {mode_name}")
        print(mode_name, tuple(output["pred"].shape), round(loss.item(), 3))
    k_model = KOnlyGraphGAR(k_dim=k_dim, d=48, max_frames=frames)
    k_output = k_model(x, mask, kinematics)["pred"]
    if k_output.shape != (batch, 4) or not torch.isfinite(k_output).all():
        raise RuntimeError("Invalid smoke-test output for k_only")
    print("k_only", tuple(k_output.shape))
