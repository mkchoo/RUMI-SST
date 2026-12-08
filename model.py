"""RUMI-SST: a time-conditioned U-Net with current and previous-night observations."""

import math

import torch
from torch import nn
import torch.nn.functional as F


def time_embedding(t, dim=256):
    t = t.float().reshape(-1) * 10000
    half = dim // 2
    frequencies = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=t.dtype) / half)
    phase = t[:, None] * frequencies
    return torch.cat((phase.cos(), phase.sin()), dim=1)


def zero_init(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class Downsample(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)

    def forward(self, x, size):
        return self.conv(F.interpolate(x, size=size, mode="bilinear", align_corners=False))


class GRN(nn.Module):
    """Global response normalization used in the ConvNeXt V2 and FCDM blocks."""

    def __init__(self, channels, additive_eps):
        super().__init__()
        self.additive_eps = additive_eps
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        response = torch.norm(x.float(), p=2, dim=(2, 3), keepdim=True)
        mean = response.mean(dim=1, keepdim=True)
        denom = mean + 1e-6 if self.additive_eps else mean.clamp_min(1e-6)
        scale = (response / denom).to(x.dtype)
        return x + self.gamma.to(x.dtype) * (x * scale) + self.beta.to(x.dtype)


class FCDMBlock(nn.Module):
    """Depthwise convolution and channel mixing conditioned on flow time."""

    def __init__(self, channels):
        super().__init__()
        self.dwconv = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = LayerNorm2d(channels, eps=1e-6, elementwise_affine=False)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), zero_init(nn.Linear(256, channels * 3)))
        self.pw1 = nn.Conv2d(channels, channels * 2, 1)
        self.grn = GRN(channels * 2, additive_eps=False)
        self.pw2 = nn.Conv2d(channels * 2, channels, 1)

    def forward(self, x, time):
        h = self.norm(self.dwconv(x))
        shift, scale, gate = self.adaLN_modulation(time)[:, :, None, None].chunk(3, dim=1)
        h = h * (1 + scale) + shift
        return x + gate * self.pw2(self.grn(F.gelu(self.pw1(h))))


class FCDMStage(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.in_proj = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.blocks = nn.ModuleList(FCDMBlock(cout) for _ in range(2))

    def forward(self, x, time):
        x = self.in_proj(x)
        for block in self.blocks:
            x = block(x, time)
        return x


class ConvNeXtV2(nn.Module):
    """Observation encoder block, following Woo et al. (CVPR 2023)."""

    def __init__(self, channels):
        super().__init__()
        self.dwconv = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = LayerNorm2d(channels, eps=1e-6)
        self.pw1 = nn.Conv2d(channels, channels * 4, 1)
        self.grn = GRN(channels * 4, additive_eps=True)
        self.pw2 = nn.Conv2d(channels * 4, channels, 1)

    def forward(self, x):
        return x + self.pw2(self.grn(F.gelu(self.pw1(self.norm(self.dwconv(x))))))


class ObservationEncoder(nn.Module):
    """Five spatial scales for current observations, one for previous observations."""

    def __init__(self, widths):
        super().__init__()
        self.widths = widths
        self.in_conv = nn.Conv2d(5, widths[0], 3, padding=1)
        for i, width in enumerate(widths):
            if i:
                setattr(self, f"down{i}", Downsample(widths[i-1], width))
            name = "mid" if i == 4 else f"b{i+1}"
            setattr(self, name, nn.Sequential(ConvNeXtV2(width), ConvNeXtV2(width)))
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        features = [self.b1(self.in_conv(x))]
        for i in range(1, len(self.widths)):
            name = "mid" if i == 4 else f"b{i+1}"
            down = getattr(self, f"down{i}")(features[-1])
            features.append(getattr(self, name)(down))
        return features


class ZeroResidual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.proj = zero_init(nn.Conv2d(channels, channels, 1))

    def forward(self, x, condition, present):
        residual = self.proj(self.norm(condition.to(x.dtype)))
        return x + residual * present.to(x.dtype)


class SpatialAttention(nn.Module):
    """MALA with ocean-area weights at the encoder and decoder scales (Fan et al., 2025)."""

    def __init__(self, channels, *, global_attention=False):
        super().__init__()
        self.global_attention = global_attention
        self.heads = 8 if global_attention else 4
        self.dim = 32
        hidden = self.heads * self.dim
        self.norm = LayerNorm2d(channels, eps=1e-6, elementwise_affine=False)
        self.to_qkv = nn.Conv2d(channels, hidden * 3, 1, bias=False)
        self.to_out = zero_init(nn.Conv2d(hidden, channels, 1))

    def forward(self, x, ocean=None):
        batch, _, height, width = x.shape
        shape = (batch, self.heads, self.dim, height * width)
        projected = self.to_qkv(self.norm(x))
        q, k, v = [part.reshape(shape).transpose(2, 3) for part in projected.chunk(3, dim=1)]
        if self.global_attention:
            attended = F.scaled_dot_product_attention(q, k, v)
        else:
            coverage = ocean.float()
            if coverage.shape[-2:] != (height, width):
                coverage = F.interpolate(coverage, size=(height, width), mode="area")
            coverage = coverage.clamp(0, 1)
            with torch.autocast(device_type=x.device.type, enabled=False):
                q, k, v = F.elu(q.float()) + 1, F.elu(k.float()) + 1, v.float()
                weights = coverage.reshape(batch, 1, height*width, 1)
                weights = weights / weights.sum(dim=2, keepdim=True).clamp_min(1e-6)
                weighted_k = weights * k
                k_mean = weighted_k.sum(dim=2, keepdim=True)
                v_mean = (v * weights).sum(dim=2, keepdim=True)
                scale = self.dim ** -0.5
                z = (q @ k_mean.transpose(-2, -1)) * scale
                context = (weighted_k.transpose(-2, -1) * scale) @ v
                attended = (q @ context) * (1 + (z + 1e-6).reciprocal()) - z * v_mean
        attended = attended.transpose(2, 3).reshape(batch, -1, height, width)
        residual = self.to_out(attended.to(projected.dtype))
        if not self.global_attention:
            residual = residual * (coverage > 0).to(residual.dtype)
        return x + residual


class PastAttention(nn.Module):
    """Look up valid previous-night observations in regular and shifted 8 × 8 windows."""

    def __init__(self):
        super().__init__()
        self.query_norm = LayerNorm2d(65, eps=1e-6, elementwise_affine=False)
        self.context_norm = LayerNorm2d(64, eps=1e-6, elementwise_affine=False)
        self.to_q = nn.Conv2d(65, 64, 1, bias=False)
        self.to_kv = nn.Conv2d(64, 128, 1, bias=False)
        self.to_out = zero_init(nn.Conv2d(64, 64, 1))

    def window(self, q, k, v, valid, shift):
        batch, _, h, w = q.shape
        win = 8
        bottom, right = (-h-shift) % win, (-w-shift) % win
        rows, cols = (h+shift+bottom)//win, (w+shift+right)//win

        def tokens(x):
            padded = F.pad(x, (shift, right, shift, bottom))
            return (padded.reshape(batch, -1, rows, win, cols, win)
                    .permute(0, 2, 4, 3, 5, 1).reshape(batch*rows*cols, win*win, -1))

        def to_map(x):
            padded = (x.reshape(batch, rows, cols, win, win, -1)
                      .permute(0, 5, 1, 3, 2, 4).reshape(batch, -1, rows*win, cols*win))
            return padded[..., shift:shift+h, shift:shift+w]

        q, k, v = [tokens(z).reshape(-1, win*win, 4, 16).transpose(1, 2) for z in (q, k, v)]
        allowed = tokens(valid)[..., 0] > 0.5
        has_past = allowed.any(dim=-1, keepdim=True)
        # A null token keeps attention finite in empty windows.
        k = torch.cat((k, torch.zeros_like(k[:, :, :1])), dim=2)
        v = torch.cat((v, torch.zeros_like(v[:, :, :1])), dim=2)
        allowed = torch.cat((allowed, ~has_past), dim=-1)
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed[:, None, None, :])
        result = result.transpose(1, 2).reshape(-1, win*win, 64)
        available = has_past[:, :, None].expand(-1, win*win, -1).to(result.dtype)
        return to_map(result), to_map(available)

    def forward(self, x, reference, context, previous, current, ocean):
        q = self.to_q(self.query_norm(reference.to(x.dtype)))
        k, v = self.to_kv(self.context_norm(context.to(x.dtype))).chunk(2, dim=1)
        past = (previous > .5).to(x.dtype)
        total = torch.zeros_like(q)
        count = torch.zeros_like(x[:, :1])
        for shift in (0, 4):
            attended, available = self.window(q, k, v, past, shift)
            total = total + attended * available
            count = count + available
        correction = self.to_out(total / count.clamp_min(1))
        missing_current = (current <= .5) & (ocean > .5)
        return x + correction * missing_current.to(x.dtype) * (count > 0).to(x.dtype)


class RUMISST(nn.Module):
    """The published four-scale architecture; train.py activates the branches in stages."""

    def __init__(self, *, mean_variance_net=True):
        super().__init__()
        widths = (64, 128, 256, 512)
        self.use_control = True
        self.use_temporal = True
        self.mean_variance_net = mean_variance_net
        self.time_mlp = nn.Sequential(nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 256))
        self.in_conv = nn.Conv2d(3, 64, 3, padding=1)
        for i, width in enumerate(widths, 1):
            next_width = widths[min(i, 3)]
            setattr(self, f"enc{i}", FCDMStage(width, width))
            setattr(self, f"down{i}", Downsample(width, next_width))
        self.mid1 = FCDMStage(512, 512)
        self.mid2 = FCDMStage(512, 512)
        for tag, width in zip(("e1","e2","e3","e4","d4","d3","d2","d1"), widths + widths[::-1]):
            setattr(self, "att_" + tag, SpatialAttention(width))
        self.full_mid = SpatialAttention(512, global_attention=True)
        self.control = ObservationEncoder(widths + (512,))
        for i, width in enumerate(widths, 1):
            setattr(self, f"control_e{i}", ZeroResidual(width))
        self.control_mid = ZeroResidual(512)
        self.temporal_pyramid = ObservationEncoder((64,))
        self.temporal_attn_e1 = PastAttention()
        for i in (4, 3, 2, 1):
            width = widths[i-1]
            setattr(self, f"up{i}", Upsample(widths[min(i, 3)], width))
            setattr(self, f"dec{i}", FCDMStage(2*width, width))
        self.out_norm = nn.GroupNorm(8, 64)
        self.out_conv = zero_init(nn.Conv2d(64, 1, 3, padding=1))
        self.variance_head = zero_init(nn.Conv2d(64, 1, 3, padding=1))
        nn.init.constant_(self.variance_head.bias, 2 * math.log(.1))

    @staticmethod
    def observation_channels(batch, prefix=""):
        sensors = [batch[prefix + sensor + suffix]
                   for sensor in ("avhrr", "viirs") for suffix in ("_value", "_mask")]
        return torch.cat([*sensors, batch["common_mask"]], dim=1)

    def forward(self, x_t, t, batch):
        time = self.time_mlp(time_embedding(t).to(x_t.dtype))
        background, common, ocean = batch["background"], batch["common_mask"], batch["ocean_mask"]
        if self.use_control or self.use_temporal:
            current_features = self.control(self.observation_channels(batch))
            current = torch.maximum(batch["avhrr_mask"], batch["viirs_mask"])
            has_current = current.flatten(1).any(dim=1)[:, None, None, None]
        if self.use_temporal:
            past = self.observation_channels(batch, "prev_")
            previous_valid = torch.maximum(batch["prev_avhrr_mask"], batch["prev_viirs_mask"]) * ocean
            if self.training:
                keep = (torch.rand((len(x_t), 1, 1, 1), device=x_t.device) >= .25).to(past.dtype)
                past = torch.cat([past[:, :4] * keep, past[:, 4:]], dim=1)
                previous_valid = previous_valid * keep
            context = self.temporal_pyramid(past)[0]
            reference = torch.cat([current_features[0], background], dim=1)

        h = self.in_conv(torch.cat([x_t, background, common], dim=1))
        skips = []
        for i in range(1, 5):
            h = getattr(self, f"enc{i}")(h, time)
            if self.use_control:
                h = getattr(self, f"control_e{i}")(h, current_features[i-1], has_current)
            if self.use_temporal and i == 1:
                h = self.temporal_attn_e1(h, reference, context, previous_valid, current * ocean, ocean)
            h = getattr(self, f"att_e{i}")(h, ocean)
            skips.append(h)
            h = getattr(self, f"down{i}")(h)
        h = self.mid1(h, time)
        if self.use_control:
            h = self.control_mid(h, current_features[-1], has_current)
        h = self.mid2(self.full_mid(h), time)
        for i in (4, 3, 2, 1):
            skip = skips.pop()
            h = getattr(self, f"up{i}")(h, skip.shape[-2:])
            h = getattr(self, f"dec{i}")(torch.cat([h, skip], dim=1), time)
            h = getattr(self, f"att_d{i}")(h, ocean)
        features = F.silu(self.out_norm(h))
        mean = self.out_conv(features) * (1 - batch["land_mask"])
        if not self.mean_variance_net:
            return mean
        log_variance = self.variance_head(features).float().clamp(-12, 8)
        std = torch.exp(.5 * log_variance) * ocean
        return torch.stack((mean.float(), std))


def build_model(cfg=None):
    """Build the fixed published architecture, optionally selecting its active output head."""
    cfg = cfg or {}
    flow = cfg.get("flow", cfg)
    return RUMISST(mean_variance_net=flow.get("mean_variance_net", True))
