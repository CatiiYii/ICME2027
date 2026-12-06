import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


# How the L layer outputs are weighted before classification (ablation of SSNetV2):
#   attn_gate : softmax(attention) x soft scale gate g(s)  -> SSNetV2 (default)
#   gate      : soft scale gate g(s) only                  -> soft selection
#   attn      : softmax(attention) only (s is not used)
#   hard      : SSNet [2]: the first layer whose perception window >= s + 1, and the
#               layers below it, averaged uniformly (SSNet Eq. 3)
SELECT_MODES = ('attn_gate', 'gate', 'attn', 'hard')


def dilation_rates(num_layers: int = 14) -> List[int]:
    return [2 ** (i % 7) for i in range(num_layers)]


def layer_perception_windows(dils: List[int]) -> List[int]:
    windows, rf = [], 1
    for d in dils:
        rf += d
        windows.append(rf)
    return windows


def to_layer_space(st: torch.Tensor, seq_len: int, clamp_upper: bool) -> torch.Tensor:
    st = st.reshape(-1, 1)
    st = st.clamp(0.0, 1.0) if clamp_upper else st.clamp_min(0.0)
    return torch.log2(st * float(seq_len) + 1.0)


def _build_norm(norm: str) -> nn.Module:
    if norm == 'none':
        return nn.Identity()
    raise ValueError(f"unknown norm '{norm}' (only 'none' is supported)")


class DilatedTemporalBlock(nn.Module):

    def __init__(self, channels: int, dilation: int, norm: str = 'none'):
        super().__init__()
        self.dilation = dilation
        self.conv = nn.Conv1d(
            channels,
            channels * 2,
            kernel_size=2,
            dilation=dilation,
            padding=dilation,
            bias=True,
        )
        self.norm = _build_norm(norm)

    def forward(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        residual = x
        h = self.conv(x)
        h = h[:, :, :target_len]
        h = self.norm(h)
        u, v = h.chunk(2, dim=1)
        h = u * torch.sigmoid(v)
        return h + residual

    def step(self, cur: torch.Tensor, past: torch.Tensor) -> torch.Tensor:
        w = self.conv.weight
        h = F.linear(past, w[:, :, 0]) + F.linear(cur, w[:, :, 1]) + self.conv.bias
        h = self.norm(h.unsqueeze(-1)).squeeze(-1)
        u, v = h.chunk(2, dim=1)
        return u * torch.sigmoid(v) + cur


class SSNetAttDropoutFast(nn.Module):

    def __init__(
        self,
        in_ch: int,
        hidden_ch: int,
        num_layers: int = 7,
        num_classes: int = 52,
        pad_mode: str = "zero",
        dropout: float = 0.3,
        norm: str = "none",
        tau_sel: float = 4.0,
        select_mode: str = "attn_gate",
        gt_noise: float = 0.0,
    ):
        super().__init__()
        if select_mode not in SELECT_MODES:
            raise ValueError(f"select_mode must be one of {SELECT_MODES}, got '{select_mode}'")
        if not float(gt_noise) >= 0.0:
            raise ValueError(f'gt_noise must be >= 0, got {gt_noise}')
        self.in_ch = in_ch
        self.hidden_ch = hidden_ch
        self.num_layers = num_layers
        self.pad_mode = pad_mode
        self.tau_sel = tau_sel
        self.select_mode = select_mode
        # Uniform noise of +-gt_noise in log2 space (= on the layer index) added to the GT
        # distance that drives the GT branch, in training only (SSNet-style training).
        self.gt_noise = float(gt_noise)
        self.dilation_rates = dilation_rates(num_layers)

        windows = layer_perception_windows(self.dilation_rates)
        self.register_buffer(
            "log_windows",
            torch.log2(torch.tensor(windows, dtype=torch.float32)),
            persistent=False,
        )

        self.input_proj = nn.Sequential(
            nn.Conv1d(in_ch, hidden_ch, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.tcns = nn.ModuleList(
            [DilatedTemporalBlock(hidden_ch, d, norm=norm) for d in self.dilation_rates]
        )

        attn_ch = max(hidden_ch // 2, 1)
        self.scale_attention = nn.Sequential(
            nn.Linear(hidden_ch, attn_ch),
            nn.Tanh(),
            nn.Linear(attn_ch, 1),
        )
        self.dropout = nn.Dropout(p=dropout)

        self.cls_fc1 = nn.Linear(hidden_ch, 50)
        self.cls_fc2 = nn.Linear(50, num_classes)
        self.reg_fc1 = nn.Linear(hidden_ch, 50)
        self.reg_fc2 = nn.Linear(50, 50)
        self.reg_fc3 = nn.Linear(50, 1)

    def classification_head(self, feat: torch.Tensor):
        h = F.relu(feat)
        h = F.relu(self.cls_fc1(h))
        return self.cls_fc2(h)

    def regression_head(self, feat: torch.Tensor):
        h = F.relu(feat)
        h = F.relu(self.reg_fc1(h))
        h = F.relu(self.reg_fc2(h))
        return F.relu(self.reg_fc3(h))

    def _effective_layers(self, seq_len: int) -> int:
        need = max(1, math.ceil(math.log2(max(seq_len, 2))))
        return max(1, min(self.num_layers, need))

    def _selection_weights(self, node_stack: torch.Tensor,
                           st_prev: Optional[torch.Tensor],
                           seq_len: int,
                           attn: Optional[torch.Tensor] = None) -> torch.Tensor:
        """(B, L) weights over the layers; every row sums to 1 (see SELECT_MODES)."""
        B, L, _ = node_stack.shape
        if st_prev is None:
            st_prev = self._cold_start_st_prev(node_stack, B, seq_len)

        if self.select_mode == 'hard':
            return self._hard_weights(st_prev, seq_len, L)
        if self.select_mode == 'gate':
            w = self._scale_gate(st_prev, seq_len, L)
        else:
            if attn is None:
                attn = self.scale_attention(node_stack).squeeze(-1)
            w = torch.softmax(attn, dim=1)
            if self.select_mode == 'attn':
                return w
            w = w * self._scale_gate(st_prev, seq_len, L)
        w = w / (w.sum(dim=1, keepdim=True) + 1e-8)
        return w

    def _hard_weights(self, st_prev: torch.Tensor, seq_len: int, L: int) -> torch.Tensor:
        """SSNet [2] hard selection: l* = the first layer whose perception window is
        >= s + 1 (s in frames of the SSNet input); l* = L if no window is that long.
        Layers 1..l* are averaged uniformly (SSNet Eq. 3); the others get weight 0."""
        lp = to_layer_space(st_prev, seq_len, clamp_upper=True)      # (B, 1) log2(s + 1)
        ref = self.log_windows[:L].view(1, L)                         # log2(window_l), increasing
        covers = ref >= (lp - 1e-6)                                   # window_l >= s + 1
        n_used = (L - covers.sum(dim=1, keepdim=True) + 1).clamp(max=L).to(lp.dtype)
        idx = torch.arange(L, device=lp.device, dtype=lp.dtype).view(1, L)
        return (idx < n_used).to(lp.dtype) / n_used

    def _perturb_gt(self, st: torch.Tensor, seq_len: int) -> torch.Tensor:
        """GT distance + uniform noise of +-gt_noise in log2 space, mapped back to [0, 1]."""
        lp = to_layer_space(st, seq_len, clamp_upper=True)
        lp = lp + (torch.rand_like(lp) * 2.0 - 1.0) * self.gt_noise
        st_noisy = (torch.exp2(lp.clamp_min(0.0)) - 1.0) / float(seq_len)
        return st_noisy.clamp(0.0, 1.0)

    def _cold_start_st_prev(self, ref: torch.Tensor, batch: int,
                            seq_len: int) -> torch.Tensor:
        return ref.new_full((batch, 1), 1.0 / max(seq_len, 1))

    def _scale_gate(self, st_prev: torch.Tensor, seq_len: int, L: int) -> torch.Tensor:
        lp_cont = to_layer_space(st_prev, seq_len, clamp_upper=True)
        ref = self.log_windows[:L].view(1, L)
        return torch.sigmoid((lp_cont + 1.0 - ref) * self.tau_sel)


    def _predict(self, node_stack: torch.Tensor,
                 st_prev: Optional[torch.Tensor], seq_len: int,
                 sched_mask: Optional[torch.Tensor] = None):
        g_reg = node_stack.mean(dim=1)
        st_pred = self.regression_head(g_reg)
        st_gate = st_prev
        if sched_mask is not None:
            sp = st_pred.detach()
            st_gate = sp if st_prev is None else torch.where(
                sched_mask.reshape(-1, 1).to(torch.bool), sp,
                st_prev.reshape(-1, 1))
        w = self._selection_weights(node_stack, st_gate, seq_len)
        g_cls = (node_stack * w.unsqueeze(-1)).sum(dim=1)
        g_cls = self.dropout(g_cls)
        logits = self.classification_head(g_cls)
        return logits, st_pred

    def _predict_dual(self, node_stack: torch.Tensor,
                      st_prev: Optional[torch.Tensor], seq_len: int):
        B, L, C = node_stack.shape
        assert st_prev is not None, (
            "_predict_dual requires a ground-truth st_prev: it doubles as the "
            "regression target (lp_gt). Pass the GT distance, not None.")
        s_pred = self.regression_head(node_stack.mean(dim=1))
        s_gt = st_prev.reshape(-1, 1)

        attn = (self.scale_attention(node_stack).squeeze(-1)
                if self.select_mode in ('attn_gate', 'attn') else None)
        keep = None
        p = float(self.dropout.p)
        if self.training and p > 0.0:
            keep = node_stack.new_empty((B, C)).bernoulli_(1.0 - p) / (1.0 - p)

        # The noise only changes what drives the GT branch's selection; the regression
        # target lp_gt below always uses the clean GT distance.
        s_sel_gt = s_gt
        if self.training and self.gt_noise > 0.0:
            s_sel_gt = self._perturb_gt(s_gt, seq_len)

        logits = []
        for s in (s_sel_gt, s_pred.detach()):
            w = self._selection_weights(node_stack, s, seq_len, attn=attn)
            g = (node_stack * w.unsqueeze(-1)).sum(dim=1)
            logits.append(self.classification_head(g if keep is None else g * keep))

        lp_pred = to_layer_space(s_pred, seq_len, clamp_upper=False)
        lp_gt = to_layer_space(s_gt, seq_len, clamp_upper=False)
        return logits[0], logits[1], s_pred, lp_pred, lp_gt

    def _backbone(self, x: torch.Tensor) -> torch.Tensor:
        _, T, _ = x.shape
        L_eff = self._effective_layers(T)
        h = x.transpose(1, 2).contiguous()
        h = self.input_proj(h)
        nodes = []
        for l in range(L_eff):
            h = self.tcns[l](h, T)
            nodes.append(h[:, :, -1])
        return torch.stack(nodes, dim=1)

    def forward(self, x: torch.Tensor, st_prev: torch.Tensor = None,
                sched_mask: torch.Tensor = None, dual: bool = False):
        T = x.shape[1]
        node_stack = self._backbone(x)
        if dual:
            return self._predict_dual(node_stack, st_prev, T)
        return self._predict(node_stack, st_prev, T, sched_mask)

    @torch.no_grad()
    def forward_online(self, x: torch.Tensor, make_prev):
        """Online evaluation with ONE pass over the layers. Gives exactly the result of
            _, s = self(x, None); logits, _ = self(x, make_prev(s))
        because the distance head does not use st_prev, so s is the same in both calls."""
        if self.training:
            raise RuntimeError('forward_online() is for evaluation: call model.eval() first.')
        T = x.shape[1]
        node_stack = self._backbone(x)
        st_pred = self.regression_head(node_stack.mean(dim=1))
        logits, _ = self._predict(node_stack, make_prev(st_pred), T)
        return logits, st_pred

    @torch.no_grad()
    def forward_stream(self, x: torch.Tensor, window_len: int,
                       st_prev0: Optional[torch.Tensor] = None):
        _, T, _ = x.shape
        state = self.init_stream(window_len)
        state.st_prev = st_prev0
        logits_seq, st_seq = [], []
        for t in range(T):
            logits, st_pred = self.step(x[:, t, :], state)
            logits_seq.append(logits)
            st_seq.append(st_pred)
        return torch.stack(logits_seq, dim=1), torch.stack(st_seq, dim=1)

    def init_stream(self, window_len: int) -> "SSNetStreamState":
        L_eff = self._effective_layers(window_len)
        max_d = max(self.dilation_rates[:L_eff])
        return SSNetStreamState(L_eff, max_d, window_len)

    @torch.no_grad()
    def step(self, frame: torch.Tensor, state: "SSNetStreamState"):
        if self.training:
            raise RuntimeError(
                "step()/forward_stream() are inference-only: torch.no_grad() "
                "does not disable dropout. Call model.eval() first."
            )
        L = state.num_layers
        proj_w = self.input_proj[0].weight.squeeze(-1)
        proj_b = self.input_proj[0].bias
        h0 = F.relu(F.linear(frame, proj_w, proj_b))
        state.hist[0].append(h0)
        for l in range(L):
            d = self.dilation_rates[l]
            cur = state.hist[l][-1]
            past = state.hist[l][-1 - d] if len(state.hist[l]) > d else torch.zeros_like(cur)
            state.hist[l + 1].append(self.tcns[l].step(cur, past))
        node_stack = torch.stack(
            [state.hist[l + 1][-1] for l in range(L)], dim=1
        )
        logits, st_pred = self._predict(node_stack, state.st_prev, state.window_len)
        state.st_prev = st_pred.clamp(0.0, 1.0)
        return logits, st_pred


class SSNetStreamState:

    def __init__(self, num_layers: int, max_dilation: int, window_len: int):
        from collections import deque
        cap = max_dilation + 1
        self.num_layers = num_layers
        self.window_len = window_len
        self.hist = [deque(maxlen=cap) for _ in range(num_layers + 1)]
        self.st_prev: Optional[torch.Tensor] = None
