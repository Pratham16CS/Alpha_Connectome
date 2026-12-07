import torch
from torch import nn


class ModelV3(nn.Module):
    """
    Trunk identical to Exp031's ResidualLayerNormGRU.

    head_kind="linear": Linear(H, 2)
    head_kind="mlp":    Linear(H, 2H) -> GELU -> Dropout -> Linear(2H, 2)

    load_state_dict auto-detects the head type from the checkpoint keys,
    so existing evaluation scripts work with either variant.
    """

    def __init__(self, input_size=113, hidden_size=64, dropout=0.0,
                 mode="shared", mode_stats=None, head_kind="linear"):
        super().__init__()
        if mode not in ("shared", "rot"):
            raise ValueError(mode)
        self.mode = mode
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.dropout_p = float(dropout)
        self.head_kind = head_kind

        self.gru1 = nn.GRU(self.input_size, self.hidden_size, batch_first=True)
        self.norm1 = nn.LayerNorm(self.hidden_size)
        self.gru2 = nn.GRU(self.hidden_size, self.hidden_size, batch_first=True)
        self.norm_out = nn.LayerNorm(self.hidden_size)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if mode == "shared":
            self._build_head(head_kind)
        else:
            self.head_d = nn.Linear(self.hidden_size, 1)
            self.head_s = nn.Linear(self.hidden_size, 1)
            mu = torch.zeros(2, dtype=torch.float32)
            sd = torch.ones(2, dtype=torch.float32)
            if mode_stats is not None:
                mu = torch.tensor([mode_stats["mu_d"], mode_stats["mu_s"]],
                                  dtype=torch.float32)
                sd = torch.tensor([mode_stats["sd_d"], mode_stats["sd_s"]],
                                  dtype=torch.float32)
            self.register_buffer("mode_mu", mu)
            self.register_buffer("mode_sd", sd.clamp_min(1e-3))

    def _build_head(self, kind):
        H = self.hidden_size
        self.head_kind = kind
        if kind == "mlp":
            self.head = nn.Sequential(
                nn.Linear(H, 2 * H),
                nn.GELU(),
                nn.Dropout(self.dropout_p) if self.dropout_p > 0 else nn.Identity(),
                nn.Linear(2 * H, 2),
            )
        else:
            self.head = nn.Linear(H, 2)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if self.mode == "shared":
            want_mlp = any(str(k).startswith("head.0.") for k in state_dict)
            is_mlp = isinstance(self.head, nn.Sequential)
            if want_mlp != is_mlp:
                try:
                    dev = next(self.parameters()).device
                except StopIteration:
                    dev = torch.device("cpu")
                self._build_head("mlp" if want_mlp else "linear")
                self.head.to(dev)
        return super().load_state_dict(state_dict, strict=strict)

    def trunk(self, x, hidden):
        h1, h2 = (None, None) if hidden is None else hidden
        z1, n1 = self.gru1(x, h1)
        z1 = self.norm1(z1)
        z2, n2 = self.gru2(z1, h2)
        z = self.norm_out(z2 + z1)
        return self.drop(z), (n1, n2)

    def forward(self, x, hidden=None, return_modes=False):
        z, nh = self.trunk(x, hidden)
        if self.mode == "shared":
            pred, modes = self.head(z), None
        else:
            d = self.head_d(z).squeeze(-1) * self.mode_sd[0] + self.mode_mu[0]
            s = self.head_s(z).squeeze(-1) * self.mode_sd[1] + self.mode_mu[1]
            pred = torch.stack([s + d, s - d], dim=-1)
            modes = torch.stack([d, s], dim=-1)
        if return_modes:
            return pred, nh, modes
        return pred, nh