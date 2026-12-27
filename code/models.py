import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


def _make_gaussian_1d(sigma: float) -> torch.Tensor:
    radius = max(1, int(math.ceil(2.5 * sigma)))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    k = k / k.sum()
    return k


class SeparableGaussianBlur(nn.Module):
    """Fixed, exact separable 2D Gaussian blur with optional Nyquist-safe downsampling for wide kernels."""

    def __init__(self, sigma: float):
        super().__init__()
        if sigma >= 10.0:
            self.scale = 4
        elif sigma >= 4.5:
            self.scale = 2
        else:
            self.scale = 1
        eff_sigma = sigma / float(self.scale)
        k = _make_gaussian_1d(eff_sigma)
        self.pad = len(k) // 2
        self.register_buffer("kx", k.view(1, 1, 1, -1))
        self.register_buffer("ky", k.view(1, 1, -1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_hw = x.shape[-2:]
        if self.scale > 1:
            x = F.avg_pool2d(x, kernel_size=self.scale, stride=self.scale)
        x = F.pad(x, (self.pad, self.pad, 0, 0), mode="replicate")
        x = F.conv2d(x, self.kx)
        x = F.pad(x, (0, 0, self.pad, self.pad), mode="replicate")
        x = F.conv2d(x, self.ky)
        if self.scale > 1:
            x = F.interpolate(x, size=orig_hw, mode="bilinear", align_corners=False)
        return x


class CSTCStem(nn.Module):
    """
    Multi-Scale Center-Surround Thermal Contrast (CSTC) Stem (4 physical radii).
    Computes strictly affine-invariant dynamic-range-preserving thermal normalization
    and variance-stabilized local thermal Signal-to-Clutter Ratio (SCR) at four
    physical radii (sigma_c in {1.0, 2.5, 5.0, 8.5} px, sigma_s = 2.5 * sigma_c).
    The backbone's radiometric base preserves absolute thermal calibration while
    high-resolution detail injection receives median-centered relative contrast x_rel.
    """

    def __init__(self, sigmas: Tuple[float, ...] = (1.0, 2.5, 5.0, 8.5), eps: float = 0.25):
        super().__init__()
        self.eps = eps
        self.center_blurs = nn.ModuleList([SeparableGaussianBlur(s) for s in sigmas])
        self.surround_blurs = nn.ModuleList([SeparableGaussianBlur(2.5 * s) for s in sigmas])
        self.scale_gain = nn.Parameter(torch.ones(1, len(sigmas), 1, 1))
        self.scale_bias = nn.Parameter(torch.zeros(1, len(sigmas), 1, 1))
        self.adapter = nn.Conv2d(2, 3, kernel_size=1, bias=True)
        nn.init.zeros_(self.adapter.weight)
        nn.init.zeros_(self.adapter.bias)

    def compute_local_scr(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the strictly affine-invariant thermal image and 4-scale SCR maps."""
        x_norm, scr, _, _ = self._local_scr_with_median(x)
        return x_norm, scr

    def _local_scr_with_median(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x.size(0)
        # Strictly affine-covariant robust background anchor and full-res peak span
        xs = F.avg_pool2d(x, kernel_size=8, stride=8).view(B, -1)
        med = xs.median(dim=-1).values.view(B, 1, 1, 1)
        k_lo = max(1, int(0.01 * xs.size(1)))
        q_lo = xs.topk(k_lo, dim=-1, largest=False).values[:, -1].view(B, 1, 1, 1)
        xm = F.max_pool2d(x, kernel_size=2, stride=2).view(B, -1)
        k_hi = min(8, xm.size(1))
        p_hi = xm.topk(k_hi, dim=-1, largest=True).values[:, -1].view(B, 1, 1, 1)
        std = x.std(dim=(2, 3), keepdim=True)
        s_rob = torch.maximum(
            std, torch.maximum((p_hi - q_lo) / 5.0, (p_hi - med) / 3.0)
        ).clamp_min(1e-3)

        x_z = ((x - med) / s_rob).clamp(-4.0, 4.0)
        x_norm = 0.45 + 0.16 * x_z
        x_rel = (x - med).clamp(-0.5, 0.8)

        x_z_sq = x_z * x_z
        scrs = []
        for bc, bs in zip(self.center_blurs, self.surround_blurs):
            mu_c = bc(x_z)
            mu_s = bs(x_z)
            var_s = (bs(x_z_sq) - mu_s * mu_s).clamp_min(0.0)
            scr_m = (mu_c - mu_s) / torch.sqrt(var_s + self.eps)
            scrs.append(scr_m.clamp(-4.0, 4.0) / 4.0)
        scr = torch.cat(scrs, dim=1)  # (B, 4, H, W)
        return x_norm, scr, x_rel, med

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        rgb_like, scr, _ = self.forward_with_norm(x)
        return rgb_like, scr

    def forward_with_norm(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Share the frame median and Gaussian passes across both feature paths."""
        _, scr, x_rel, _ = self._local_scr_with_median(x)
        scr_mod = F.silu(self.scale_gain * scr + self.scale_bias)
        first, *rest = scr_mod.split(1, dim=1)
        scr_peak = scr_sum = first
        for scale in rest:
            scr_peak = torch.where(scale > scr_peak, scale, scr_peak)
            scr_sum = scr_sum + scale
        scr_mean = scr_sum / float(scr_mod.size(1))
        feat2 = torch.cat([scr_peak, scr_peak - scr_mean], dim=1)
        base3 = x.repeat(1, 3, 1, 1)
        rgb_like = base3 + 0.25 * torch.tanh(self.adapter(feat2))
        return rgb_like, scr, x_rel


class HRFPNBackbone(nn.Module):
    """High-resolution Stride-4 Feature Pyramid Network supporting CNN and ViT backbones."""

    def __init__(self, backbone_name: str = "resnet18.a1_in1k", fpn_dim: int = 64, pretrained: bool = True, use_gn: bool = False):
        super().__init__()
        self.backbone_name = backbone_name
        self.encoder = timm.create_model(backbone_name, pretrained=pretrained, features_only=True)
        chs = self.encoder.feature_info.channels()
        # ResNet returns 5 stages (strides 2,4,8,16,32); PVT/ConvNeXt return 4 stages (strides 4,8,16,32)
        if len(chs) == 5:
            self.stage_indices = [1, 2, 3, 4]
        else:
            self.stage_indices = [0, 1, 2, 3]
        sel_chs = [chs[i] for i in self.stage_indices]

        def _norm(c: int) -> nn.Module:
            return nn.GroupNorm(8, c) if use_gn else nn.BatchNorm2d(c)

        self.lat = nn.ModuleList([nn.Conv2d(c, fpn_dim, kernel_size=1) for c in sel_chs])
        self.smooth = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
                _norm(fpn_dim),
                nn.SiLU(inplace=True),
            )
            for _ in sel_chs
        ])
        self.out_conv = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
            _norm(fpn_dim),
            nn.SiLU(inplace=True),
        )
        self.fpn_dim = fpn_dim

    def forward(self, x3: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x3)
        c2, c3, c4, c5 = [feats[i] for i in self.stage_indices]
        p5 = self.lat[3](c5)
        p4 = self.lat[2](c4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False)
        p3 = self.lat[1](c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lat[0](c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.smooth[0](p2)
        return self.out_conv(p2)  # (B, fpn_dim, H/4, W/4)


class BoxRegHead(nn.Module):
    """Shared stride-4 anchor-free box size + sub-pixel offset regression head."""

    def __init__(self, in_dim: int = 64, use_gn: bool = False):
        super().__init__()
        n1 = nn.GroupNorm(8, 48) if use_gn else nn.BatchNorm2d(48)
        n2 = nn.GroupNorm(8, 48) if use_gn else nn.BatchNorm2d(48)
        self.wh_head = nn.Sequential(
            nn.Conv2d(in_dim, 48, kernel_size=3, padding=1, bias=False),
            n1,
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 2, kernel_size=1),
        )
        self.off_head = nn.Sequential(
            nn.Conv2d(in_dim, 48, kernel_size=3, padding=1, bias=False),
            n2,
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 2, kernel_size=1),
        )

    def forward(self, f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        wh = F.softplus(self.wh_head(f)) + 0.5  # strictly positive box size in stride-4 cells
        off = torch.sigmoid(self.off_head(f))
        return wh, off


THERMEVID_FAST_EXACT_NAMES = frozenset({
    "pos_prototypes",
    "clutter_prototypes",
    "shape_gamma",
    "shape_beta",
    "veto_gamma",
    "veto_beta",
    "raw_w",
    "bias",
    "cstc.scale_gain",
    "cstc.scale_bias",
    "aifi_gate",
    "p3_gate",
})


def _build_2d_sincos_pos_embed(h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Resolution-agnostic 2D sinusoidal positional embedding (1, H*W, dim)."""
    assert dim % 4 == 0
    quarter = dim // 4
    omega = torch.arange(quarter, device=device, dtype=torch.float32) / float(quarter)
    omega = 1.0 / (10000.0 ** omega)
    y = torch.arange(h, device=device, dtype=torch.float32)
    x = torch.arange(w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    out_y = yy.reshape(-1, 1) * omega.view(1, -1)
    out_x = xx.reshape(-1, 1) * omega.view(1, -1)
    pe = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=-1)
    return pe.unsqueeze(0).to(dtype=dtype)


class PreNormAIFIBlock(nn.Module):
    """Zero-BN Pre-Norm 2D Self-Attention Encoder on P5 (LayerNorm only -> zero flight-date BN shift)."""

    def __init__(self, dim: int, nhead: int = 4, mlp_ratio: float = 2.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=nhead, dropout=0.0, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hid),
            nn.GELU(),
            nn.Linear(hid, dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        pe = _build_2d_sincos_pos_embed(H, W, C, x.device, x.dtype)
        tok = x.flatten(2).transpose(1, 2)
        q = k = self.norm1(tok) + pe
        v = self.norm1(tok)
        attn_out, _ = self.attn(q, k, v, need_weights=False)
        tok = tok + attn_out
        tok = tok + self.mlp(self.norm2(tok))
        return tok.transpose(1, 2).view(B, C, H, W)


class ZeroBNDWRefineBlock(nn.Module):
    """Zero-BN depthwise-separable + LayerNorm spatial refiner on P3 (immune to unseen flight-date BN shift)."""

    def __init__(self, dim: int, k: int = 3, mlp_ratio: float = 1.5):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=k, padding=k // 2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.pw1 = nn.Linear(dim, hid)
        self.pw2 = nn.Linear(hid, dim)
        nn.init.zeros_(self.pw2.weight)
        nn.init.zeros_(self.pw2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x).permute(0, 2, 3, 1)
        h = self.pw2(F.gelu(self.pw1(self.norm(h))))
        return x + h.permute(0, 3, 1, 2).contiguous()


class LeanHRFPNBackbone(nn.Module):
    """Lean 2-BN Stride-4 HR-FPN (keeps only active smooth0/smooth1 + out_conv)."""

    def __init__(self, backbone_name: str = "resnet18.a1_in1k", fpn_dim: int = 64, pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone_name
        self.encoder = timm.create_model(backbone_name, pretrained=pretrained, features_only=True)
        chs = self.encoder.feature_info.channels()
        self.stage_indices = [1, 2, 3, 4] if len(chs) == 5 else [0, 1, 2, 3]
        sel_chs = [chs[i] for i in self.stage_indices]

        self.lat = nn.ModuleList([nn.Conv2d(c, fpn_dim, kernel_size=1) for c in sel_chs])
        self.smooth0 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
        )
        self.smooth1 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
        )
        self.out_conv = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
        )
        self.fpn_dim = fpn_dim


class MSBoxRegHead(nn.Module):
    """
    Scale-preserving multi-scale box & boundary-free offset head:
      wh : d=1(32ch, 12px) + d=2(24ch, 20px) -> 1x1(56->2) -> softplus + 0.5
      off: d=1(32ch, 12px) + d=2(16ch, 20px) -> 1x1(48->2) -> 0.5 + 0.75*tanh in (-0.25, +1.25)
    """

    def __init__(self, in_dim: int = 64):
        super().__init__()
        self.wh_d1 = nn.Sequential(
            nn.Conv2d(in_dim, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.wh_d2 = nn.Sequential(
            nn.Conv2d(in_dim, 24, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
        )
        self.wh_out = nn.Conv2d(56, 2, kernel_size=1)

        self.off_d1 = nn.Sequential(
            nn.Conv2d(in_dim, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.off_d2 = nn.Sequential(
            nn.Conv2d(in_dim, 16, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
        )
        self.off_out = nn.Conv2d(48, 2, kernel_size=1)
        nn.init.zeros_(self.off_out.weight)
        nn.init.zeros_(self.off_out.bias)

    def forward(self, f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        wh = F.softplus(self.wh_out(torch.cat([self.wh_d1(f), self.wh_d2(f)], dim=1))) + 0.5
        off = 0.5 + 0.75 * torch.tanh(self.off_out(torch.cat([self.off_d1(f), self.off_d2(f)], dim=1)))
        return wh, off


class ThermEvidNet(nn.Module):
    """
    ThermEvidNet: LeanHRFPN-AIFI-P3LN + MSBox + Log-Odds Additive 4-Channel Physical Evidence Bottleneck.

    Exact additive log-odds decision:
      z(u,v) = w_hot * E_hot(u,v) + w_shape * E_shape(u,v)
             + w_ctx * E_ctx(u,v) - w_veto  * E_veto(u,v) + bias
      p(u,v) = sigmoid(z(u,v)), with w_k = softplus(theta_k) > 0.
    """

    def __init__(
        self,
        backbone_name: str = "resnet18.a1_in1k",
        fpn_dim: Optional[int] = None,
        proto_dim: int = 48,
        n_pos_protos: int = 8,
        n_clutter_protos: int = 8,
        aifi_layers: Optional[int] = None,
        use_cstc: bool = True,
        use_veto: bool = True,
        use_proto_shape: bool = True,
        pretrained: bool = True,
    ):
        super().__init__()
        is_sota_bb = backbone_name.startswith(("convnext_tiny", "pvt_v2_b1"))
        if fpn_dim is None:
            fpn_dim = 96 if is_sota_bb else 64
        if aifi_layers is None:
            aifi_layers = 2 if is_sota_bb else 1

        self.use_cstc = use_cstc
        self.use_veto = use_veto
        self.use_proto_shape = use_proto_shape
        self.fpn_dim = fpn_dim
        self.proto_dim = proto_dim
        self.n_pos_protos = n_pos_protos
        self.n_clutter_protos = n_clutter_protos

        self.cstc = CSTCStem(sigmas=(1.0, 2.5, 5.0, 8.5))
        self.backbone = LeanHRFPNBackbone(backbone_name=backbone_name, fpn_dim=fpn_dim, pretrained=pretrained)

        self.aifi = nn.ModuleList([PreNormAIFIBlock(fpn_dim, nhead=4, mlp_ratio=2.0) for _ in range(aifi_layers)])
        self.aifi_gate = nn.Parameter(torch.tensor(0.30))
        self.p3_ln_block = ZeroBNDWRefineBlock(fpn_dim, k=3, mlp_ratio=1.5)
        self.p3_gate = nn.Parameter(torch.tensor(0.25))

        self.box_head = MSBoxRegHead(fpn_dim)

        self.detail_enc = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, fpn_dim, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.detail_enc[-1].weight)
        nn.init.zeros_(self.detail_enc[-1].bias)

        self.feat_se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(fpn_dim, max(16, fpn_dim // 4), kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(16, fpn_dim // 4), fpn_dim, kernel_size=1),
            nn.Sigmoid(),
        )
        self.scr_spatial_gate = nn.Sequential(
            nn.Conv2d(1, 12, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(inplace=True),
            nn.Conv2d(12, 1, kernel_size=1),
        )
        nn.init.zeros_(self.scr_spatial_gate[-1].weight)
        nn.init.zeros_(self.scr_spatial_gate[-1].bias)

        # Channel 1: Full 2-layer scalable E_hot
        hot_in_ch = fpn_dim + 1 if use_cstc else fpn_dim
        hot_mid = fpn_dim // 2
        self.hot_branch = nn.Sequential(
            nn.Conv2d(hot_in_ch, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(fpn_dim, hot_mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hot_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(hot_mid, 1, kernel_size=1),
        )
        nn.init.constant_(self.hot_branch[-1].bias, -3.6)

        # Channel 2: Core-dominant (32ch d=1 + 16ch d=2) sharp E_shape prototypes
        c_s1 = (proto_dim * 2) // 3
        c_s2 = proto_dim - c_s1
        self.shape_d1 = nn.Sequential(
            nn.Conv2d(fpn_dim, c_s1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_s1),
            nn.SiLU(inplace=True),
        )
        self.shape_d2 = nn.Sequential(
            nn.Conv2d(fpn_dim, c_s2, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(c_s2),
            nn.SiLU(inplace=True),
        )
        self.shape_proj = nn.Conv2d(proto_dim, proto_dim, kernel_size=1, bias=False)
        if use_proto_shape:
            self.pos_prototypes = nn.Parameter(F.normalize(torch.randn(n_pos_protos, proto_dim), dim=-1))
            self.shape_gamma = nn.Parameter(torch.tensor(6.5))
            self.shape_beta = nn.Parameter(torch.tensor(-4.2))
        else:
            self.shape_conv_fallback = nn.Conv2d(proto_dim, 1, kernel_size=1)
            nn.init.constant_(self.shape_conv_fallback.bias, -3.6)

        # Channel 3: Peak-centered (12px d=1 vs 28px d=3) center-surround E_ctx
        ctx_ch = fpn_dim // 2
        self.ctx_d1 = nn.Sequential(
            nn.Conv2d(fpn_dim, ctx_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(ctx_ch),
            nn.SiLU(inplace=True),
        )
        self.ctx_d3 = nn.Sequential(
            nn.Conv2d(fpn_dim, ctx_ch, kernel_size=3, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(ctx_ch),
            nn.SiLU(inplace=True),
        )
        self.ctx_out = nn.Conv2d(ctx_ch * 3, 1, kernel_size=1)
        nn.init.constant_(self.ctx_out.bias, -3.5)

        # Channel 4: End-to-end differentiable E_veto with 88% human-silhouette shield
        veto_in_ch = fpn_dim + 2 if use_cstc else fpn_dim
        self.veto_proj = nn.Sequential(
            nn.Conv2d(veto_in_ch, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(inplace=True),
            nn.Conv2d(40, proto_dim, kernel_size=1, bias=False),
        )
        self.clutter_prototypes = nn.Parameter(F.normalize(torch.randn(n_clutter_protos, proto_dim), dim=-1))
        self.veto_gamma = nn.Parameter(torch.tensor(6.2))
        self.veto_beta = nn.Parameter(torch.tensor(-4.6))

        self.raw_w = nn.Parameter(torch.tensor([0.90, 0.95, 0.55, 0.85]))
        self.bias = nn.Parameter(torch.tensor(-4.8))

    def get_evidence_weights(self) -> torch.Tensor:
        return F.softplus(self.raw_w)

    def _forward_fpn(self, x3: torch.Tensor) -> torch.Tensor:
        bb = self.backbone
        feats = bb.encoder(x3)
        c2, c3, c4, c5 = [feats[i].contiguous() if feats[i].is_mps else feats[i] for i in bb.stage_indices]
        p5_base = bb.lat[3](c5)
        p5_att = p5_base
        for blk in self.aifi:
            p5_att = blk(p5_att)
        p5 = p5_base + self.aifi_gate * (p5_att - p5_base)
        p4 = bb.lat[2](c4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False)
        p3 = self.p3_ln_block(bb.lat[1](c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = bb.lat[0](c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        p2 = bb.smooth0(p2)
        p3_up = F.interpolate(bb.smooth1(p3), size=p2.shape[-2:], mode="bilinear", align_corners=False)
        return bb.out_conv(p2 + self.p3_gate * p3_up)

    def forward(
        self,
        x: torch.Tensor,
        intervention_alpha: Optional[Tuple[float, float, float, float]] = None,
    ) -> Dict[str, torch.Tensor]:
        if self.use_cstc:
            x3, scr, x_rel = self.cstc.forward_with_norm(x)
        else:
            with torch.no_grad():
                _, scr = self.cstc.compute_local_scr(x)
            x3 = x.repeat(1, 3, 1, 1)

        scr_s4 = F.max_pool2d(scr, kernel_size=5, stride=4, padding=2)
        scr_peak_full = scr.amax(dim=1, keepdim=True)
        scr_peak_s4 = scr_s4.amax(dim=1, keepdim=True)
        scr_raw_s4 = scr_s4.detach()
        scr_max_raw_s4 = scr_peak_s4.detach()
        scr_iso_s4 = scr_max_raw_s4 - F.avg_pool2d(scr_max_raw_s4, kernel_size=9, stride=1, padding=4)

        f_fpn = self._forward_fpn(x3)
        if self.use_cstc:
            f = f_fpn + self.detail_enc(torch.cat([x_rel, scr_peak_full], dim=1))
            wh, off = self.box_head(f)
            f_cal = f * self.feat_se(f) * (1.0 + 0.40 * torch.tanh(self.scr_spatial_gate(scr_peak_s4)))
        else:
            wh, off = self.box_head(f_fpn)
            f_cal = f_fpn * self.feat_se(f_fpn)

        # 1. E_hot: Local thermal prominence
        hot_in = torch.cat([f_cal, scr_peak_s4], dim=1) if self.use_cstc else f_cal
        e_hot_raw = F.softplus(self.hot_branch(hot_in))

        # 2. E_shape: Multi-scale core-dominant silhouette prototypes
        f_shape = self.shape_proj(torch.cat([self.shape_d1(f_cal), self.shape_d2(f_cal)], dim=1))
        if self.use_proto_shape:
            f_shape_n = F.normalize(f_shape, dim=1)
            p_pos_n = F.normalize(self.pos_prototypes, dim=-1)
            pos_sims = torch.einsum("bdhw,kd->bkhw", f_shape_n, p_pos_n)
            max_pos_sim, pos_proto_idx = pos_sims.max(dim=1, keepdim=True)
            e_shape_raw = F.softplus(F.softplus(self.shape_gamma) * max_pos_sim + self.shape_beta)
        else:
            pos_sims = None
            pos_proto_idx = None
            e_shape_raw = F.softplus(self.shape_conv_fallback(f_shape))

        # 3. E_ctx: Peak-centered (12px vs 28px) center-surround compatibility
        c1 = self.ctx_d1(f_cal)
        c3 = self.ctx_d3(f_cal)
        e_ctx_raw = F.softplus(self.ctx_out(torch.cat([c1, c3, c1 - c3], dim=1)))

        # 4. E_veto: End-to-end differentiable thermal-clutter veto with 88% human-silhouette shield
        veto_in = torch.cat([f_cal, scr_max_raw_s4, scr_iso_s4], dim=1) if self.use_cstc else f_cal
        f_veto = self.veto_proj(veto_in)
        f_veto_n = F.normalize(f_veto, dim=1)
        p_clut_n = F.normalize(self.clutter_prototypes, dim=-1)
        clut_sims = torch.einsum("bdhw,kd->bkhw", f_veto_n, p_clut_n)
        max_clut_sim, clut_proto_idx = clut_sims.max(dim=1, keepdim=True)
        if self.use_veto:
            e_shape_prob = 1.0 - torch.exp(-e_shape_raw.detach())
            g_nonhuman = (1.0 - 0.88 * e_shape_prob).clamp(0.06, 1.0)
            e_veto_raw = F.softplus(F.softplus(self.veto_gamma) * max_clut_sim + self.veto_beta) * g_nonhuman
        else:
            e_veto_raw = torch.zeros_like(e_hot_raw)

        w = self.get_evidence_weights()
        a = intervention_alpha if intervention_alpha is not None else (1.0, 1.0, 1.0, 1.0)
        phi_hot = (w[0] * a[0]) * e_hot_raw
        phi_shape = (w[1] * a[1]) * e_shape_raw
        phi_ctx = (w[2] * a[2]) * e_ctx_raw
        phi_veto = -(w[3] * a[3]) * e_veto_raw if self.use_veto else torch.zeros_like(e_hot_raw)

        logits = phi_hot + phi_shape + phi_ctx + phi_veto + self.bias
        probs = torch.sigmoid(logits)

        return {
            "logits": logits,
            "probs": probs,
            "wh": wh,
            "off": off,
            "e_hot": 1.0 - torch.exp(-e_hot_raw),
            "e_shape": 1.0 - torch.exp(-e_shape_raw),
            "e_ctx": 1.0 - torch.exp(-e_ctx_raw),
            "e_veto": 1.0 - torch.exp(-e_veto_raw),
            "e_hot_raw": e_hot_raw,
            "e_shape_raw": e_shape_raw,
            "e_ctx_raw": e_ctx_raw,
            "e_veto_raw": e_veto_raw,
            "phi_hot": phi_hot,
            "phi_shape": phi_shape,
            "phi_ctx": phi_ctx,
            "phi_veto": phi_veto,
            "bias": self.bias,
            "weights": w,
            "pos_sims": pos_sims,
            "clut_sims": clut_sims,
            "pos_proto_idx": pos_proto_idx,
            "clut_proto_idx": clut_proto_idx,
            "scr_s4": scr_raw_s4,
            "fpn_feat": f_cal,
        }


class CenterDetBB(nn.Module):
    """Baseline 1: Matched-backbone black-box anchor-free CenterNet-FPN detector."""

    def __init__(self, backbone_name: str = "resnet18.a1_in1k", fpn_dim: int = 64, pretrained: bool = True):
        super().__init__()
        self.backbone = HRFPNBackbone(backbone_name=backbone_name, fpn_dim=fpn_dim, pretrained=pretrained)
        self.box_head = BoxRegHead(fpn_dim)
        self.hm_head = nn.Sequential(
            nn.Conv2d(fpn_dim, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )
        nn.init.constant_(self.hm_head[-1].bias, -4.5)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        f = self.backbone(x.repeat(1, 3, 1, 1))
        logits = self.hm_head(f)
        wh, off = self.box_head(f)
        return {
            "logits": logits,
            "probs": torch.sigmoid(logits),
            "wh": wh,
            "off": off,
            "fpn_feat": f,
        }


class BlackBoxAttnDet(nn.Module):
    """
    Baseline 2 (Same-Class Capacity Control): Identical backbone & parameter budget
    as ThermEvidNet with 4 parallel unconstrained conv/attention branches fused by a
    nonlinear black-box MLP — NO CSTC stem, NO signed additive bottleneck, NO veto.
    """

    def __init__(self, backbone_name: str = "resnet18.a1_in1k", fpn_dim: int = 64, pretrained: bool = True):
        super().__init__()
        self.backbone = HRFPNBackbone(backbone_name=backbone_name, fpn_dim=fpn_dim, pretrained=pretrained)
        self.box_head = BoxRegHead(fpn_dim)
        self.b1 = nn.Sequential(nn.Conv2d(fpn_dim, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(True))
        self.b2 = nn.Sequential(nn.Conv2d(fpn_dim, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(True))
        self.b3 = nn.Sequential(nn.Conv2d(fpn_dim, 64, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(64), nn.SiLU(True))
        self.b4 = nn.Sequential(nn.Conv2d(fpn_dim, 64, 3, padding=4, dilation=4, bias=False), nn.BatchNorm2d(64), nn.SiLU(True))
        # Channel-spatial attention fusion + nonlinear black-box head
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(256, 64, 1), nn.SiLU(True), nn.Conv2d(64, 256, 1), nn.Sigmoid())
        self.fuse = nn.Sequential(
            nn.Conv2d(256, 64, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(True),
            nn.Conv2d(64, 1, 1),
        )
        nn.init.constant_(self.fuse[-1].bias, -4.5)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        f = self.backbone(x.repeat(1, 3, 1, 1))
        h = torch.cat([self.b1(f), self.b2(f), self.b3(f), self.b4(f)], dim=1)
        h = h * self.se(h)
        logits = self.fuse(h)
        wh, off = self.box_head(f)
        return {
            "logits": logits,
            "probs": torch.sigmoid(logits),
            "wh": wh,
            "off": off,
            "fpn_feat": f,
        }


class MonoProtoDet(nn.Module):
    """
    Baseline 3 (PIEDet-style Monolithic Class-Prototype Detector):
    Single class-prototype similarity map without physical evidence decomposition,
    without CSTC thermal contrast stem, and without explicit negative clutter veto.
    """

    def __init__(
        self,
        backbone_name: str = "resnet18.a1_in1k",
        fpn_dim: int = 64,
        proto_dim: int = 48,
        n_protos: int = 8,
        pretrained: bool = True,
    ):
        super().__init__()
        self.backbone = HRFPNBackbone(backbone_name=backbone_name, fpn_dim=fpn_dim, pretrained=pretrained)
        self.box_head = BoxRegHead(fpn_dim)
        self.proj = nn.Sequential(
            nn.Conv2d(fpn_dim, proto_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(proto_dim),
            nn.SiLU(True),
            nn.Conv2d(proto_dim, proto_dim, 1, bias=False),
        )
        self.prototypes = nn.Parameter(F.normalize(torch.randn(n_protos, proto_dim), dim=-1))
        self.gamma = nn.Parameter(torch.tensor(8.0))
        self.bias = nn.Parameter(torch.tensor(-5.5))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        f = self.backbone(x.repeat(1, 3, 1, 1))
        wh, off = self.box_head(f)
        fn = F.normalize(self.proj(f), dim=1)
        pn = F.normalize(self.prototypes, dim=-1)
        sims = torch.einsum("bdhw,kd->bkhw", fn, pn)
        max_sim, proto_idx = sims.max(dim=1, keepdim=True)
        logits = F.softplus(self.gamma) * max_sim + self.bias
        return {
            "logits": logits,
            "probs": torch.sigmoid(logits),
            "wh": wh,
            "off": off,
            "pos_sims": sims,
            "pos_proto_idx": proto_idx,
            "fpn_feat": f,
        }


class _SPPFBlock(nn.Module):
    """YOLOv8/YOLO11-style Spatial Pyramid Pooling Fast (SPPF) module."""

    def __init__(self, ch: int, k: int = 5):
        super().__init__()
        mid = ch // 2
        self.cv1 = nn.Sequential(nn.Conv2d(ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.SiLU(True))
        self.pool = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv2 = nn.Sequential(nn.Conv2d(mid * 4, ch, 1, bias=False), nn.BatchNorm2d(ch), nn.SiLU(True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        y1 = self.pool(x)
        y2 = self.pool(y1)
        y3 = self.pool(y2)
        return self.cv2(torch.cat([x, y1, y2, y3], dim=1))


class _C3k2Block(nn.Module):
    """YOLO11-style lightweight CSP bottleneck block with depthwise-enhanced 3x3 fusion."""

    def __init__(self, ch: int):
        super().__init__()
        mid = ch // 2
        self.cv1 = nn.Sequential(nn.Conv2d(ch, ch, 1, bias=False), nn.BatchNorm2d(ch), nn.SiLU(True))
        self.m1 = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=1, bias=False), nn.BatchNorm2d(mid), nn.SiLU(True),
            nn.Conv2d(mid, mid, 3, padding=1, bias=False), nn.BatchNorm2d(mid), nn.SiLU(True),
        )
        self.cv2 = nn.Sequential(nn.Conv2d(ch + mid, ch, 1, bias=False), nn.BatchNorm2d(ch), nn.SiLU(True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).chunk(2, dim=1)
        c = self.m1(b) + b
        return self.cv2(torch.cat([a, b, c], dim=1))


class PANetDecoupledDet(nn.Module):
    """
    2024-2026 SOTA Baseline (YOLO11/ConvNeXt-PANet-Style Anchor-Free Decoupled Detector):
    Modern pretrained encoder (e.g., ConvNeXt-Tiny IN22k->1k) + SPPF + bidirectional
    top-down & bottom-up C3k2-PANet neck + decoupled classification & NWD box heads.
    """

    def __init__(self, backbone_name: str = "convnext_tiny.fb_in22k_ft_in1k", fpn_dim: int = 96, pretrained: bool = True):
        super().__init__()
        self.encoder = timm.create_model(backbone_name, pretrained=pretrained, features_only=True)
        chs = self.encoder.feature_info.channels()
        self.stage_indices = [1, 2, 3, 4] if len(chs) == 5 else [0, 1, 2, 3]
        sel_chs = [chs[i] for i in self.stage_indices]

        self.lat = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c, fpn_dim, 1, bias=False), nn.BatchNorm2d(fpn_dim), nn.SiLU(True))
            for c in sel_chs
        ])
        self.sppf = _SPPFBlock(fpn_dim)
        # Top-down fusion
        self.td4 = _C3k2Block(fpn_dim)
        self.td3 = _C3k2Block(fpn_dim)
        self.td2 = _C3k2Block(fpn_dim)
        # Bottom-up path aggregation & stride-4 re-injection (tiny-target P2 head)
        self.down23 = nn.Sequential(nn.Conv2d(fpn_dim, fpn_dim, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(fpn_dim), nn.SiLU(True))
        self.bu3 = _C3k2Block(fpn_dim)
        self.fuse_p2 = nn.Sequential(
            nn.Conv2d(fpn_dim * 2, fpn_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(True),
        )
        # Expose .backbone.out_conv-compatible attribute for post-hoc CAM hook if needed
        self.out_conv = self.fuse_p2
        self.cls_head = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False), nn.BatchNorm2d(fpn_dim), nn.SiLU(True),
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False), nn.BatchNorm2d(fpn_dim), nn.SiLU(True),
            nn.Conv2d(fpn_dim, 1, 1),
        )
        nn.init.constant_(self.cls_head[-1].bias, -4.5)
        self.box_head = BoxRegHead(fpn_dim)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.encoder(x.repeat(1, 3, 1, 1))
        c2, c3, c4, c5 = [self.lat[k](feats[idx].contiguous()) for k, idx in enumerate(self.stage_indices)]
        p5 = self.sppf(c5)
        p4 = self.td4(c4 + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False))
        p3 = self.td3(c3 + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.td2(c2 + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False))
        n3 = self.bu3(p3 + self.down23(p2))
        f = self.fuse_p2(torch.cat([p2, F.interpolate(n3, size=p2.shape[-2:], mode="bilinear", align_corners=False)], dim=1))
        logits = self.cls_head(f)
        wh, off = self.box_head(f)
        return {"logits": logits, "probs": torch.sigmoid(logits), "wh": wh, "off": off, "fpn_feat": f}


class HybridDETRDet(nn.Module):
    """
    2024-2026 SOTA Baseline (RT-DETR / CAST-DETR-Style Hybrid Transformer Detector):
    Pretrained backbone (e.g., PVT-v2-B1 or ResNet-50) + RT-DETR AIFI (2-layer 2D
    Multi-Head Self-Attention Encoder on stage C5) + CCFF cross-scale fusion neck +
    anchor-free stride-4 detection head.
    """

    def __init__(self, backbone_name: str = "pvt_v2_b1.in1k", fpn_dim: int = 96, pretrained: bool = True):
        super().__init__()
        self.encoder = timm.create_model(backbone_name, pretrained=pretrained, features_only=True)
        chs = self.encoder.feature_info.channels()
        self.stage_indices = [1, 2, 3, 4] if len(chs) == 5 else [0, 1, 2, 3]
        sel_chs = [chs[i] for i in self.stage_indices]

        self.lat = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c, fpn_dim, 1, bias=False), nn.BatchNorm2d(fpn_dim), nn.SiLU(True))
            for c in sel_chs
        ])
        # AIFI: 2-layer Transformer Encoder on C5 (16x20 = 320 tokens)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=fpn_dim, nhead=4, dim_feedforward=fpn_dim * 2, dropout=0.0, activation="gelu", batch_first=True
        )
        self.aifi = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.pos_emb = nn.Parameter(torch.randn(1, 16 * 20, fpn_dim) * 0.02)

        # CCFF Cross-Scale Fusion
        self.ccff4 = _C3k2Block(fpn_dim)
        self.ccff3 = _C3k2Block(fpn_dim)
        self.ccff2 = _C3k2Block(fpn_dim)
        self.out_conv = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False), nn.BatchNorm2d(fpn_dim), nn.SiLU(True)
        )
        self.cls_head = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False), nn.BatchNorm2d(fpn_dim), nn.SiLU(True),
            nn.Conv2d(fpn_dim, 1, 1),
        )
        nn.init.constant_(self.cls_head[-1].bias, -4.5)
        self.box_head = BoxRegHead(fpn_dim)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.encoder(x.repeat(1, 3, 1, 1))
        c2, c3, c4, c5 = [self.lat[k](feats[idx].contiguous()) for k, idx in enumerate(self.stage_indices)]
        B, C, H5, W5 = c5.shape
        tok = c5.flatten(2).transpose(1, 2)  # (B, H5*W5, C)
        if tok.size(1) == self.pos_emb.size(1):
            tok = tok + self.pos_emb
        p5 = self.aifi(tok).transpose(1, 2).view(B, C, H5, W5)
        p4 = self.ccff4(c4 + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False))
        p3 = self.ccff3(c3 + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.ccff2(c2 + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False))
        f = self.out_conv(p2)
        logits = self.cls_head(f)
        wh, off = self.box_head(f)
        return {"logits": logits, "probs": torch.sigmoid(logits), "wh": wh, "off": off, "fpn_feat": f}


def _gather_feat(feat: torch.Tensor, ind: torch.Tensor) -> torch.Tensor:
    """Gather (B, C, H, W) at flat spatial indices ind (B, K) -> (B, K, C)."""
    B, C, H, W = feat.shape
    feat = feat.permute(0, 2, 3, 1).contiguous().view(B, H * W, C)
    ind_exp = ind.unsqueeze(-1).expand(B, ind.size(1), C)
    return feat.gather(1, ind_exp)


def centernet_focal_loss(logits: torch.Tensor, gt_hm: torch.Tensor) -> torch.Tensor:
    """Numerically stable CenterNet penalty-reduced focal loss on logits."""
    pos_inds = gt_hm.eq(1.0).float()
    neg_inds = gt_hm.lt(1.0).float()
    neg_weights = torch.pow(1.0 - gt_hm, 4.0)

    probs = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
    pos_loss = torch.log(probs) * torch.pow(1.0 - probs, 2.0) * pos_inds
    neg_loss = torch.log(1.0 - probs) * torch.pow(probs, 2.0) * neg_weights * neg_inds

    num_pos = pos_inds.sum()
    if num_pos < 1.0:
        return -neg_loss.sum() / max(1.0, float(logits.size(0)))
    return -(pos_loss.sum() + neg_loss.sum()) / num_pos


def nwd_box_loss(
    pred_wh: torch.Tensor,
    pred_off: torch.Tensor,
    gt_boxes_f: torch.Tensor,
    ind: torch.Tensor,
    reg_mask: torch.Tensor,
    const_c: float = 3.5,
) -> torch.Tensor:
    """
    Normalized Wasserstein Distance (NWD) loss for tiny thermal target boxes in stride-4 space.
    W2^2(N_p, N_g) = ||c_p - c_g||^2 + ||(wh_p - wh_g)/2||^2
    NWD = exp(-sqrt(W2^2 + eps) / C), loss = 1 - NWD.
    """
    B, K = ind.shape
    w_grid = 160  # FEAT_W
    ix = (ind % w_grid).float()
    iy = (ind // w_grid).float()

    p_wh = _gather_feat(pred_wh, ind)  # (B, K, 2)
    p_off = _gather_feat(pred_off, ind)  # (B, K, 2)
    p_cx = ix + p_off[:, :, 0]
    p_cy = iy + p_off[:, :, 1]

    g_cx = 0.5 * (gt_boxes_f[:, :, 0] + gt_boxes_f[:, :, 2])
    g_cy = 0.5 * (gt_boxes_f[:, :, 1] + gt_boxes_f[:, :, 3])
    g_w = (gt_boxes_f[:, :, 2] - gt_boxes_f[:, :, 0]).clamp_min(0.5)
    g_h = (gt_boxes_f[:, :, 3] - gt_boxes_f[:, :, 1]).clamp_min(0.5)

    w2_sq = (
        (p_cx - g_cx) ** 2
        + (p_cy - g_cy) ** 2
        + 0.25 * (p_wh[:, :, 0] - g_w) ** 2
        + 0.25 * (p_wh[:, :, 1] - g_h) ** 2
    )
    nwd = torch.exp(-torch.sqrt(w2_sq + 1e-6) / const_c)
    loss = (1.0 - nwd) * reg_mask
    return loss.sum() / reg_mask.sum().clamp_min(1.0)


def l1_box_loss(
    pred_wh: torch.Tensor,
    pred_off: torch.Tensor,
    gt_wh: torch.Tensor,
    gt_off: torch.Tensor,
    ind: torch.Tensor,
    reg_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    p_wh = _gather_feat(pred_wh, ind)
    p_off = _gather_feat(pred_off, ind)
    m = reg_mask.unsqueeze(-1)
    denom = reg_mask.sum().clamp_min(1.0) * 2.0
    loss_wh = (F.smooth_l1_loss(p_wh, gt_wh, reduction="none") * m).sum() / denom
    loss_off = (F.l1_loss(p_off, gt_off, reduction="none") * m).sum() / denom
    return loss_wh, loss_off


def mine_hard_thermal_clutter(
    scr_s4: torch.Tensor,
    box_mask: torch.Tensor,
    top_m: int = 24,
    min_scr: float = 0.08,
    return_valid: bool = False,
    probs: Optional[torch.Tensor] = None,
):
    """
    Mine non-victim SCR peaks, optionally prioritizing likely false positives.
    Confidence changes only the ranking, never peak detection or SCR eligibility.
    Returns flat indices (B, top_m) on the stride-4 grid (plus valid mask if return_valid=True).
    """
    # Max across the 3 physical SCR scales
    scr_max = scr_s4.max(dim=1, keepdim=True).values  # (B, 1, H', W')
    # Suppress all victim vicinity pixels
    masked = scr_max.masked_fill(box_mask > 0.5, -1e4)
    # Local 3x3 NMS to pick distinct clutter hotspots
    pooled = F.max_pool2d(masked, kernel_size=3, stride=1, padding=1)
    peaks = masked.masked_fill(masked < pooled - 1e-6, -1e4)
    scores = peaks
    if probs is not None:
        scores = (scr_max * (0.25 + probs.detach())).masked_fill(peaks <= min_scr, -1e4)
    topk_idx = scores.flatten(1).topk(k=top_m, dim=1).indices
    if return_valid:
        valid_mask = (peaks.flatten(1).gather(1, topk_idx) > min_scr).float()
        return topk_idx, valid_mask
    return topk_idx


def giou_box_loss(
    pred_wh: torch.Tensor,
    pred_off: torch.Tensor,
    gt_boxes_f: torch.Tensor,
    ind: torch.Tensor,
    reg_mask: torch.Tensor,
) -> torch.Tensor:
    """Scale-invariant Generalized IoU (GIoU) loss in stride-4 box coordinates."""
    w_grid = 160
    ix = (ind % w_grid).float()
    iy = (ind // w_grid).float()

    p_wh = _gather_feat(pred_wh, ind)
    p_off = _gather_feat(pred_off, ind)
    pcx, pcy = ix + p_off[:, :, 0], iy + p_off[:, :, 1]
    px1, py1 = pcx - 0.5 * p_wh[:, :, 0], pcy - 0.5 * p_wh[:, :, 1]
    px2, py2 = pcx + 0.5 * p_wh[:, :, 0], pcy + 0.5 * p_wh[:, :, 1]

    gx1, gy1, gx2, gy2 = gt_boxes_f[:, :, 0], gt_boxes_f[:, :, 1], gt_boxes_f[:, :, 2], gt_boxes_f[:, :, 3]

    ix1, iy1 = torch.maximum(px1, gx1), torch.maximum(py1, gy1)
    ix2, iy2 = torch.minimum(px2, gx2), torch.minimum(py2, gy2)
    inter = (ix2 - ix1).clamp_min(0.0) * (iy2 - iy1).clamp_min(0.0)

    area_p = (px2 - px1).clamp_min(1e-3) * (py2 - py1).clamp_min(1e-3)
    area_g = (gx2 - gx1).clamp_min(1e-3) * (gy2 - gy1).clamp_min(1e-3)
    union = (area_p + area_g - inter).clamp_min(1e-5)
    iou = inter / union

    cx1, cy1 = torch.minimum(px1, gx1), torch.minimum(py1, gy1)
    cx2, cy2 = torch.maximum(px2, gx2), torch.maximum(py2, gy2)
    area_c = ((cx2 - cx1).clamp_min(1e-3) * (cy2 - cy1).clamp_min(1e-3)).clamp_min(1e-5)
    giou = iou - (area_c - union) / area_c

    loss = (1.0 - giou) * reg_mask
    return loss.sum() / reg_mask.sum().clamp_min(1.0)


class ThermEvidLoss(nn.Module):
    """Joint detection + physically grounded explainable evidence loss (locked v27)."""

    def __init__(
        self,
        use_nwd: bool = True,
        use_veto_loss: bool = True,
        use_proto_loss: bool = True,
        use_orth_loss: bool = True,
        force_v27_box_loss: bool = False,
        w_nwd: float = 1.50,
        w_off: float = 0.50,
        w_veto: float = 0.04,
        w_proto: float = 0.03,
        w_hot: float = 0.03,
        w_ctx: float = 0.010,
        w_orth: float = 0.005,
    ):
        super().__init__()
        self.use_nwd = use_nwd
        self.use_veto_loss = use_veto_loss
        self.use_proto_loss = use_proto_loss
        self.use_orth_loss = use_orth_loss
        self.force_v27_box_loss = force_v27_box_loss
        self.w_nwd = w_nwd
        self.w_off = w_off
        self.w_veto = w_veto
        self.w_proto = w_proto
        self.w_hot = w_hot
        self.w_ctx = w_ctx
        self.w_orth = w_orth

    def forward(self, out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], model: nn.Module) -> Dict[str, torch.Tensor]:
        l_focal = centernet_focal_loss(out["logits"], batch["hm"])
        l_wh_l1, l_off = l1_box_loss(out["wh"], out["off"], batch["wh"], batch["off"], batch["ind"], batch["reg_mask"])
        if self.use_nwd:
            l_nwd = nwd_box_loss(out["wh"], out["off"], batch["gt_boxes_f"], batch["ind"], batch["reg_mask"])
            if isinstance(model, ThermEvidNet) or self.force_v27_box_loss:
                l_giou = giou_box_loss(out["wh"], out["off"], batch["gt_boxes_f"], batch["ind"], batch["reg_mask"])
                l_box = 0.90 * l_nwd + 0.20 * l_giou + 0.20 * l_wh_l1
            else:
                l_box = l_nwd + 0.15 * l_wh_l1
        else:
            l_box = l_wh_l1

        total = l_focal + self.w_nwd * l_box + self.w_off * l_off
        logs = {"focal": l_focal.detach(), "box": l_box.detach(), "off": l_off.detach()}

        # ThermEvidNet-specific physically grounded evidence losses
        if "e_veto" in out and isinstance(model, ThermEvidNet):
            clut_idx, clut_valid = mine_hard_thermal_clutter(
                out["scr_s4"], batch["box_mask"], top_m=10, min_scr=0.18,
                return_valid=True, probs=out["probs"],
            )
            clut_probs = _gather_feat(out["probs"].detach(), clut_idx).squeeze(-1)
            fp_valid = clut_valid * (clut_probs > 0.08).float()

            pos_mask = batch["reg_mask"]
            scr_max = out["scr_s4"].amax(dim=1, keepdim=True)
            cold_bg = ((batch["box_mask"] < 0.5) & (scr_max < 0.04)).float()
            vic_box = (batch["box_mask"] > 0.5).float()

            # 1. True-FP clutter veto with full victim-box clearance + clean cold-bg floor
            if self.use_veto_loss and model.use_veto:
                ev_map = out["e_veto"].clamp(1e-5, 1.0 - 1e-5)
                ev_pos = _gather_feat(ev_map, batch["ind"]).squeeze(-1)
                ev_clut = _gather_feat(ev_map, clut_idx).squeeze(-1)
                l_v_center = (-torch.log(1.0 - ev_pos) * pos_mask).sum() / pos_mask.sum().clamp_min(1.0)
                l_v_box = (-torch.log(1.0 - ev_map) * vic_box).sum() / vic_box.sum().clamp_min(1.0)
                if fp_valid.sum() > 0.5:
                    l_v_clut = (-torch.log(ev_clut) * fp_valid).sum() / fp_valid.sum().clamp_min(1.0)
                else:
                    l_v_clut = ev_pos.new_tensor(0.0)
                l_v_bg = (-torch.log(1.0 - ev_map) * cold_bg).sum() / cold_bg.sum().clamp_min(1.0)
                l_veto = 0.35 * l_v_center + 0.30 * l_v_box + 0.20 * l_v_clut + 0.15 * l_v_bg
                total = total + self.w_veto * l_veto
                logs["veto"] = l_veto.detach()

            # 2. Scale-invariant prototype contrastive + crisp cold-bg cosine margins (pos & clutter)
            if self.use_proto_loss and model.use_proto_shape and out["pos_sims"] is not None:
                pos_s_at_v = _gather_feat(out["pos_sims"], batch["ind"]).max(dim=-1).values
                pos_s_at_c = _gather_feat(out["pos_sims"], clut_idx).max(dim=-1).values
                l_p_pull = (F.relu(0.85 - pos_s_at_v) * pos_mask).sum() / pos_mask.sum().clamp_min(1.0)
                l_p_push = (F.relu(pos_s_at_c - 0.18) * clut_valid).sum() / clut_valid.sum().clamp_min(1.0)
                max_ps_map = out["pos_sims"].amax(dim=1, keepdim=True)
                l_p_bg = (F.relu(max_ps_map - 0.18) * cold_bg).sum() / cold_bg.sum().clamp_min(1.0)

                max_qs_map = out["clut_sims"].amax(dim=1, keepdim=True)
                l_q_bg = (F.relu(max_qs_map - 0.20) * cold_bg).sum() / cold_bg.sum().clamp_min(1.0)

                pn = F.normalize(model.pos_prototypes, dim=-1)
                gram_p = pn @ pn.t()
                l_div_p = ((gram_p - torch.eye(gram_p.size(0), device=gram_p.device)) ** 2).mean()
                qn = F.normalize(model.clutter_prototypes, dim=-1)
                gram_q = qn @ qn.t()
                l_div_q = ((gram_q - torch.eye(gram_q.size(0), device=gram_q.device)) ** 2).mean()
                l_proto = l_p_pull + 0.25 * l_p_push + 0.30 * l_p_bg + 0.25 * l_q_bg + 0.5 * (l_div_p + l_div_q)
                total = total + self.w_proto * l_proto
                logs["proto"] = l_proto.detach()

            # 3. Physical thermal prominence loss (E_hot)
            eh = out["e_hot"].clamp(1e-5, 1.0 - 1e-5)
            eh_pos = _gather_feat(eh, batch["ind"]).squeeze(-1)
            l_hot_v = (-torch.log(eh_pos) * pos_mask).sum() / pos_mask.sum().clamp_min(1.0)
            l_hot_bg = (-torch.log1p(-eh) * cold_bg).sum() / cold_bg.sum().clamp_min(1.0)
            l_hot = 0.50 * l_hot_v + 0.50 * l_hot_bg
            total = total + self.w_hot * l_hot
            logs["hot"] = l_hot.detach()

            # 4. Light peak-centered context grounding (E_ctx)
            ec = out["e_ctx"].clamp(1e-5, 1.0 - 1e-5)
            ec_pos = _gather_feat(ec, batch["ind"]).squeeze(-1)
            l_ctx_v = (-torch.log(ec_pos) * pos_mask).sum() / pos_mask.sum().clamp_min(1.0)
            l_ctx_bg = (-torch.log1p(-ec) * cold_bg).sum() / cold_bg.sum().clamp_min(1.0)
            l_ctx = 0.40 * l_ctx_v + 0.60 * l_ctx_bg
            total = total + self.w_ctx * l_ctx
            logs["ctx"] = l_ctx.detach()

            # 5. Background-only evidence-channel decorrelation regularizer
            if self.use_orth_loss:
                chans = [out["e_hot"], out["e_shape"], out["e_ctx"]]
                if model.use_veto:
                    chans.append(out["e_veto"])
                E = torch.cat(chans, dim=1)
                B, C, H, W = E.shape
                non_vic = (batch["box_mask"] < 0.5).float().view(B, 1, -1)
                Ef = E.view(B, C, -1) * non_vic
                cnt = non_vic.sum(dim=-1, keepdim=True).clamp_min(1.0)
                mu = Ef.sum(dim=-1, keepdim=True) / cnt
                Ef = (Ef - mu) * non_vic
                Ef = Ef / (Ef.norm(dim=-1, keepdim=True) + 1e-5)
                corr = torch.bmm(Ef, Ef.transpose(1, 2))
                eye = torch.eye(C, device=E.device).unsqueeze(0)
                l_orth = ((corr * (1.0 - eye)) ** 2).mean()
                total = total + self.w_orth * l_orth
                logs["orth"] = l_orth.detach()

        # MonoProtoDet prototype regularization
        elif isinstance(model, MonoProtoDet) and out.get("pos_sims") is not None:
            pos_mask = batch["reg_mask"]
            pos_s_at_v = _gather_feat(out["pos_sims"], batch["ind"]).max(dim=-1).values
            l_p_pull = ((1.0 - pos_s_at_v) * pos_mask).sum() / pos_mask.sum().clamp_min(1.0)
            pn = F.normalize(model.prototypes, dim=-1)
            gram_p = pn @ pn.t()
            eye_p = torch.eye(gram_p.size(0), device=gram_p.device)
            l_proto = l_p_pull + 0.5 * ((gram_p - eye_p) ** 2).mean()
            total = total + 0.25 * l_proto
            logs["proto"] = l_proto.detach()

        logs["total"] = total
        return logs
