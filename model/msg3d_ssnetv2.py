import math
import sys
sys.path.insert(0, '')

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import import_class
from model.ms_gcn import MultiScale_GraphConv as MS_GCN
from model.ms_tcn import MultiScale_TemporalConv as MS_TCN
from model.ms_gtcn import SpatialTemporal_MS_GCN, UnfoldTemporalWindows
from model.mlp import MLP
from model.ssnet2_att_dropout_fast import SSNetAttDropoutFast


TEMPORAL_STRIDE = (1, 2, 2)


def temporal_downsample(strides=TEMPORAL_STRIDE):
    down = 1
    for s in strides:
        down *= int(s)
    return down


def resolve_temporal_stride(temporal_stride=None):
    """model_args.temporal_stride (e.g. [1, 1, 1]) if given, else the TEMPORAL_STRIDE above."""
    strides = TEMPORAL_STRIDE if temporal_stride is None else temporal_stride
    strides = tuple(int(s) for s in strides)
    if len(strides) != 3:
        raise ValueError(f'temporal stride must have 3 values, got {strides}')
    return strides


def expected_num_layers(window_size, strides=TEMPORAL_STRIDE):
    down = temporal_downsample(strides)
    t = int(window_size) / down
    layers = math.log2(t) if t >= 2 else 0.0
    if t < 2 or layers != int(layers):
        raise ValueError(
            f'window_size={window_size} with temporal stride {tuple(strides)} gives '
            f'T\' = {window_size}/{down} = {t:g} frames for SSNetV2; it must be a '
            'power of two >= 2 (e.g. window 32 / 64 / 128 with stride 1/2/2).')
    return int(layers)


class MS_G3D(nn.Module):
    def __init__(self, in_channels, out_channels, A_binary,
                 num_scales, window_size, window_stride,
                 window_dilation, embed_factor=1, activation='relu'):
        super().__init__()
        self.window_size = window_size
        self.out_channels = out_channels

        self.embed_channels_in = self.embed_channels_out = out_channels // embed_factor

        if embed_factor == 1:
            self.in1x1 = nn.Identity()
            self.embed_channels_in = self.embed_channels_out = in_channels
            if in_channels == 3:
                self.embed_channels_out = out_channels
        else:
            self.in1x1 = MLP(in_channels, [self.embed_channels_in])

        self.gcn3d = nn.Sequential(
            UnfoldTemporalWindows(window_size, window_stride, window_dilation),
            SpatialTemporal_MS_GCN(
                in_channels=self.embed_channels_in,
                out_channels=self.embed_channels_out,
                A_binary=A_binary,
                num_scales=num_scales,
                window_size=window_size,
                use_Ares=True
            )
        )

        self.out_conv = nn.Conv3d(self.embed_channels_out, out_channels,
                                  kernel_size=(1, self.window_size, 1))
        self.out_bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        N, _, T, V = x.shape
        x = self.in1x1(x)
        x = self.gcn3d(x)

        x = x.view(N, self.embed_channels_out, -1, self.window_size, V)
        x = self.out_conv(x).squeeze(dim=3)
        x = self.out_bn(x)

        return x


class MultiWindow_MS_G3D(nn.Module):
    def __init__(self, in_channels, out_channels, A_binary,
                 num_scales, window_sizes=[3, 5],
                 window_stride=1, window_dilations=[1, 1]):

        super().__init__()
        self.gcn3d = nn.ModuleList([
            MS_G3D(in_channels, out_channels, A_binary,
                   num_scales, window_size, window_stride, window_dilation)
            for window_size, window_dilation in zip(window_sizes, window_dilations)
        ])

    def forward(self, x):
        out_sum = 0
        for gcn3d in self.gcn3d:
            out_sum += gcn3d(x)
        return out_sum


class Model(nn.Module):
    def __init__(self,
                 num_class,
                 num_point,
                 num_person,
                 num_gcn_scales,
                 num_g3d_scales,
                 graph,
                 num_layers,
                 in_channels=3,
                 dropout=0.3,
                 select_mode='attn_gate',
                 gt_noise=0.0,
                 temporal_stride=None):
        super(Model, self).__init__()

        s1, s2, s3 = resolve_temporal_stride(temporal_stride)
        if s1 != 1 or s2 not in (1, 2) or s3 not in (1, 2):
            raise ValueError(f'temporal stride must be (1, 1|2, 1|2), got {(s1, s2, s3)}')
        self.temporal_stride = (s1, s2, s3)

        Graph = import_class(graph)
        A_binary = Graph().A_binary

        self.data_bn = nn.BatchNorm1d(num_person * in_channels * num_point)

        c1 = 96
        c2 = c1 * 2
        c3 = c2 * 2

        self.gcn3d1 = MultiWindow_MS_G3D(3, c1, A_binary, num_g3d_scales, window_stride=1)
        self.sgcn1 = nn.Sequential(
            MS_GCN(num_gcn_scales, 3, c1, A_binary, disentangled_agg=True),
            MS_TCN(c1, c1),
            MS_TCN(c1, c1))
        self.sgcn1[-1].act = nn.Identity()
        self.tcn1 = MS_TCN(c1, c1)

        self.gcn3d2 = MultiWindow_MS_G3D(c1, c2, A_binary, num_g3d_scales, window_stride=s2)
        self.sgcn2 = nn.Sequential(
            MS_GCN(num_gcn_scales, c1, c1, A_binary, disentangled_agg=True),
            MS_TCN(c1, c2, stride=s2),
            MS_TCN(c2, c2))
        self.sgcn2[-1].act = nn.Identity()
        self.tcn2 = MS_TCN(c2, c2)

        self.gcn3d3 = MultiWindow_MS_G3D(c2, c3, A_binary, num_g3d_scales, window_stride=s3)
        self.sgcn3 = nn.Sequential(
            MS_GCN(num_gcn_scales, c2, c2, A_binary, disentangled_agg=True),
            MS_TCN(c2, c3, stride=s3),
            MS_TCN(c3, c3))
        self.sgcn3[-1].act = nn.Identity()
        self.tcn3 = MS_TCN(c3, c3)

        self.ssnet = SSNetAttDropoutFast(
            384,
            96,
            num_layers=int(num_layers),
            num_classes=num_class,
            pad_mode='zero',
            dropout=dropout,
            select_mode=select_mode,
            gt_noise=gt_noise,
        )

    def forward(self, x, st_prev, sched_mask=None, dual=False):
        out = self._features(x)
        if dual:
            return self.ssnet(out, st_prev, sched_mask, dual=True)

        logits, st_pred = self.ssnet(out, st_prev, sched_mask)

        return logits, st_pred

    @torch.no_grad()
    def forward_online(self, x, make_prev):
        """Evaluation: the backbone runs once per window instead of twice (see
        SSNetAttDropoutFast.forward_online); same outputs as the two-call version."""
        if self.training:   # checked before the backbone, so BatchNorm stats are never touched
            raise RuntimeError('forward_online() is for evaluation: call model.eval() first.')
        return self.ssnet.forward_online(self._features(x), make_prev)

    def _features(self, x):
        N, C, T, V, M = x.size()

        x = x.permute(0, 4, 3, 1, 2).contiguous().view(N, M * V * C, T)
        x = self.data_bn(x)
        x = x.view(N * M, V, C, T).permute(0, 2, 3, 1).contiguous()

        x = F.relu(self.sgcn1(x) + self.gcn3d1(x), inplace=True)
        x = self.tcn1(x)

        x = F.relu(self.sgcn2(x) + self.gcn3d2(x), inplace=True)
        x = self.tcn2(x)

        x = F.relu(self.sgcn3(x) + self.gcn3d3(x), inplace=True)
        x = self.tcn3(x)

        c_out = x.size(1)
        out = x.view(N, M, c_out, x.size(2), x.size(3))
        out = out.mean(4).mean(1)
        out = out.permute(0, 2, 1).contiguous()
        return out
