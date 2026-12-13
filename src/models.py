"""PyTorch deep learning architectures for student academic performance prediction."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

ACTIVATION_REGISTRY: Dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "leaky_relu": nn.LeakyReLU,
}


def make_activation(name: str) -> nn.Module:
    """Instantiate an activation module by normalized name."""
    key = name.lower().strip()
    if key not in ACTIVATION_REGISTRY:
        raise ValueError(
            f"Unknown activation '{name}'. Supported: {sorted(ACTIVATION_REGISTRY.keys())}"
        )
    return ACTIVATION_REGISTRY[key]()


class ResidualMLPBlock(nn.Module):
    """Pre-residual tabular MLP block with normalization, activation, and dropout."""

    def __init__(
        self,
        hidden_dim: int,
        activation: str = "gelu",
        dropout: float = 0.25,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        norm1 = nn.BatchNorm1d(hidden_dim) if use_batchnorm else nn.LayerNorm(hidden_dim)
        norm2 = nn.BatchNorm1d(hidden_dim) if use_batchnorm else nn.LayerNorm(hidden_dim)
        self.block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            norm1,
            make_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            norm2,
        )
        self.out_act = make_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_act(x + self.block(x))


class EarlyInterventionANN(nn.Module):
    """Multi-task Residual ANN for early academic performance & risk prediction (no G1/G2)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_blocks: int = 2,
        activation: str = "gelu",
        dropout: float = 0.25,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        self.config = {
            "arch": "EarlyInterventionANN",
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "num_blocks": num_blocks,
            "activation": activation,
            "dropout": dropout,
            "use_batchnorm": use_batchnorm,
        }
        in_norm = nn.BatchNorm1d(hidden_dim) if use_batchnorm else nn.LayerNorm(hidden_dim)
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            in_norm,
            make_activation(activation),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [
                ResidualMLPBlock(
                    hidden_dim=hidden_dim,
                    activation=activation,
                    dropout=dropout,
                    use_batchnorm=use_batchnorm,
                )
                for _ in range(num_blocks)
            ]
        )
        bottleneck_dim = max(32, hidden_dim // 2)
        self.bottleneck = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck_dim),
            make_activation(activation),
            nn.Dropout(dropout * 0.5),
        )
        self.reg_head = nn.Linear(bottleneck_dim, 1)
        nn.init.constant_(self.reg_head.bias, 11.3)
        self.cls_head = nn.Linear(bottleneck_dim, 1)

    def forward(self, x_tab: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.input_proj(x_tab)
        for blk in self.blocks:
            h = blk(h)
        rep = self.bottleneck(h)
        pred_grade = self.reg_head(rep).squeeze(-1)
        risk_logit = self.cls_head(rep).squeeze(-1)
        return pred_grade, risk_logit


class AcademicTrajectoryLSTM(nn.Module):
    """Hybrid Bidirectional LSTM + Tabular Context Fusion network for mid-year G3 prediction."""

    def __init__(
        self,
        tab_dim: int,
        seq_dim: int = 4,
        lstm_hidden: int = 48,
        lstm_layers: int = 2,
        tab_hidden: int = 96,
        activation: str = "silu",
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.config = {
            "arch": "AcademicTrajectoryLSTM",
            "tab_dim": tab_dim,
            "seq_dim": seq_dim,
            "lstm_hidden": lstm_hidden,
            "lstm_layers": lstm_layers,
            "tab_hidden": tab_hidden,
            "activation": activation,
            "dropout": dropout,
        }
        self.lstm = nn.LSTM(
            input_size=seq_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        seq_out_dim = lstm_hidden * 2  # bidirectional

        self.tab_encoder = nn.Sequential(
            nn.Linear(tab_dim, tab_hidden),
            nn.LayerNorm(tab_hidden),
            make_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(tab_hidden, tab_hidden // 2),
            nn.LayerNorm(tab_hidden // 2),
            make_activation(activation),
        )
        fused_in = seq_out_dim + (tab_hidden // 2)
        fused_hidden = max(48, fused_in // 2)
        self.fusion = nn.Sequential(
            nn.Linear(fused_in, fused_hidden),
            nn.LayerNorm(fused_hidden),
            make_activation(activation),
            nn.Dropout(dropout * 0.5),
        )
        self.reg_head = nn.Linear(fused_hidden, 1)
        nn.init.constant_(self.reg_head.bias, 11.3)
        self.cls_head = nn.Linear(fused_hidden, 1)

    def forward(
        self, x_tab: torch.Tensor, x_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_out, _ = self.lstm(x_seq)
        seq_last = seq_out[:, -1, :]
        tab_rep = self.tab_encoder(x_tab)
        fused = self.fusion(torch.cat([seq_last, tab_rep], dim=-1))
        pred_grade = self.reg_head(fused).squeeze(-1)
        risk_logit = self.cls_head(fused).squeeze(-1)
        return pred_grade, risk_logit


class MultiTaskAcademicLoss(nn.Module):
    """Joint Huber regression loss (grade) + weighted BCE classification loss (at-risk)."""

    def __init__(
        self,
        reg_weight: float = 2.5,
        cls_weight: float = 1.0,
        pos_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.reg_weight = reg_weight
        self.cls_weight = cls_weight
        self.reg_loss_fn = nn.SmoothL1Loss(beta=0.5)
        self.register_buffer("pos_weight_tensor", torch.tensor([pos_weight], dtype=torch.float32))

    def forward(
        self,
        pred_grade: torch.Tensor,
        risk_logit: torch.Tensor,
        target_grade: torch.Tensor,
        target_risk: torch.Tensor,
    ) -> Tuple[torch.Tensor, float, float]:
        # Normalize grade error by 4.0 (~1 SD) so regression and classification gradients are balanced
        l_reg = self.reg_loss_fn(pred_grade / 4.0, target_grade / 4.0)
        cls_fn = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight_tensor.to(risk_logit.device))
        l_cls = cls_fn(risk_logit, target_risk)
        total = self.reg_weight * l_reg + self.cls_weight * l_cls
        return total, float(l_reg.detach().item()), float(l_cls.detach().item())
