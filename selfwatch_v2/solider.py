"""Pure-PyTorch SOLIDER Swin-Small ReID encoder (MIT, no mmcv dependency).

Implements the semantic-controllable Swin-Small backbone from Chen et al.,
"Beyond Appearance: a Semantic Controllable Self-Supervised Learning Framework
for Human-Centric Visual Tasks" (CVPR 2023), matching tinyvision/SOLIDER-REID
checkpoints trained at 384x128 with [0.5, 0.5, 0.5] normalization.
"""
from collections import OrderedDict
from copy import deepcopy
from hashlib import sha256
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_2tuple(value):
    return value if isinstance(value, tuple) else (value, value)


def _drop_path(x, drop_prob=0.0, training=False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    return x.div(keep_prob) * random_tensor.floor()


class _DropPath(nn.Module):
    def __init__(self, drop_prob=0.1):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return _drop_path(x, self.drop_prob, self.training)


class _GELU(nn.Module):
    def forward(self, x):
        return F.gelu(x)


class _FFN(nn.Module):
    def __init__(self, embed_dims, feedforward_channels, ffn_drop=0.0, drop_path_rate=0.0):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Sequential(nn.Linear(embed_dims, feedforward_channels), _GELU(), nn.Dropout(ffn_drop)),
            nn.Linear(feedforward_channels, embed_dims),
            nn.Dropout(ffn_drop),
        )
        self.dropout_layer = _DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()

    def forward(self, x, identity=None):
        out = self.layers(x)
        return (x if identity is None else identity) + self.dropout_layer(out)


class _AdaptivePadding(nn.Module):
    def __init__(self, kernel_size=1, stride=1, dilation=1):
        super().__init__()
        self.kernel_size = _to_2tuple(kernel_size)
        self.stride = _to_2tuple(stride)
        self.dilation = _to_2tuple(dilation)

    def get_pad_shape(self, input_shape):
        ih, iw = input_shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        oh, ow = math.ceil(ih / sh), math.ceil(iw / sw)
        pad_h = max((oh - 1) * sh + (kh - 1) * self.dilation[0] + 1 - ih, 0)
        pad_w = max((ow - 1) * sw + (kw - 1) * self.dilation[1] + 1 - iw, 0)
        return pad_h, pad_w

    def forward(self, x):
        pad_h, pad_w = self.get_pad_shape(x.size()[-2:])
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, [0, pad_w, 0, pad_h])
        return x


class _PatchEmbed(nn.Module):
    def __init__(self, in_channels=3, embed_dims=96, kernel_size=4, stride=4):
        super().__init__()
        self.adap_padding = _AdaptivePadding(kernel_size=kernel_size, stride=stride)
        self.projection = nn.Conv2d(in_channels, embed_dims, kernel_size=kernel_size, stride=stride, padding=0)
        self.norm = nn.LayerNorm(embed_dims)

    def forward(self, x):
        x = self.adap_padding(x)
        x = self.projection(x)
        out_size = (x.shape[2], x.shape[3])
        x = self.norm(x.flatten(2).transpose(1, 2))
        return x, out_size


class _PatchMerging(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=2, stride=2):
        super().__init__()
        self.out_channels = out_channels
        kernel_size = _to_2tuple(kernel_size)
        stride = _to_2tuple(stride)
        self.adap_padding = _AdaptivePadding(kernel_size=kernel_size, stride=stride)
        self.sampler = nn.Unfold(kernel_size=kernel_size, dilation=1, padding=0, stride=stride)
        sample_dim = kernel_size[0] * kernel_size[1] * in_channels
        self.norm = nn.LayerNorm(sample_dim)
        self.reduction = nn.Linear(sample_dim, out_channels, bias=False)

    def forward(self, x, input_size):
        b, l, c = x.shape
        h, w = input_size
        x = x.view(b, h, w, c).permute(0, 3, 1, 2)
        x = self.adap_padding(x)
        h, w = x.shape[-2:]
        x = self.sampler(x)
        oh = (h - self.sampler.kernel_size[0]) // self.sampler.stride[0] + 1
        ow = (w - self.sampler.kernel_size[1]) // self.sampler.stride[1] + 1
        x = self.reduction(self.norm(x.transpose(1, 2)))
        return x, (oh, ow)


class _WindowMSA(nn.Module):
    def __init__(self, embed_dims, num_heads, window_size, qkv_bias=True, attn_drop_rate=0.0, proj_drop_rate=0.0):
        super().__init__()
        self.embed_dims = embed_dims
        self.window_size = _to_2tuple(window_size)
        self.num_heads = num_heads
        self.scale = (embed_dims // num_heads) ** -0.5
        wh, ww = self.window_size
        self.relative_position_bias_table = nn.Parameter(torch.zeros((2 * wh - 1) * (2 * ww - 1), num_heads))
        coords = self._double_step_seq(2 * ww - 1, wh, 1, ww)
        rel_idx = (coords + coords.T).flip(1).contiguous()
        self.register_buffer("relative_position_index", rel_idx)
        self.qkv = nn.Linear(embed_dims, embed_dims * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop_rate)
        self.proj = nn.Linear(embed_dims, embed_dims)
        self.proj_drop = nn.Dropout(proj_drop_rate)
        self.softmax = nn.Softmax(dim=-1)

    @staticmethod
    def _double_step_seq(step1, len1, step2, len2):
        seq1 = torch.arange(0, step1 * len1, step1)
        seq2 = torch.arange(0, step2 * len2, step2)
        return (seq1[:, None] + seq2[None, :]).reshape(1, -1)

    def forward(self, x, mask=None):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1
        ).permute(2, 0, 1).contiguous()
        attn = attn + bias.unsqueeze(0)
        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b // nw, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
        x = (self.attn_drop(self.softmax(attn)) @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(x))


class _ShiftWindowMSA(nn.Module):
    def __init__(self, embed_dims, num_heads, window_size=7, shift_size=0, drop_rate=0.0, attn_drop_rate=0.0):
        super().__init__()
        self.window_size = window_size
        self.shift_size = shift_size
        self.w_msa = _WindowMSA(embed_dims, num_heads, window_size, attn_drop_rate=attn_drop_rate, proj_drop_rate=drop_rate)
        self.drop = _DropPath(drop_rate) if drop_rate > 0 else nn.Identity()

    def _window_partition(self, x):
        b, h, w, c = x.shape
        ws = self.window_size
        x = x.view(b, h // ws, ws, w // ws, ws, c).permute(0, 1, 3, 2, 4, 5).contiguous()
        return x.view(-1, ws, ws, c)

    def _window_reverse(self, windows, h, w):
        ws = self.window_size
        b = int(windows.shape[0] / (h * w / ws / ws))
        return windows.view(b, h // ws, w // ws, ws, ws, -1).permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)

    def forward(self, query, hw_shape):
        b, _, c = query.shape
        h, w = hw_shape
        query = query.view(b, h, w, c)
        pad_r = (self.window_size - w % self.window_size) % self.window_size
        pad_b = (self.window_size - h % self.window_size) % self.window_size
        query = F.pad(query, (0, 0, 0, pad_r, 0, pad_b))
        hp, wp = query.shape[1], query.shape[2]
        if self.shift_size > 0:
            shifted = torch.roll(query, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            img_mask = torch.zeros((1, hp, wp, 1), device=query.device)
            slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
            cnt = 0
            for hs in slices:
                for ws_ in slices:
                    img_mask[:, hs, ws_, :] = cnt
                    cnt += 1
            mw = self._window_partition(img_mask).view(-1, self.window_size * self.window_size)
            am = (mw.unsqueeze(1) - mw.unsqueeze(2))
            attn_mask = am.masked_fill(am != 0, -100.0).masked_fill(am == 0, 0.0)
        else:
            shifted, attn_mask = query, None
        windows = self._window_partition(shifted).view(-1, self.window_size ** 2, c)
        attn_windows = self.w_msa(windows, mask=attn_mask).view(-1, self.window_size, self.window_size, c)
        shifted_x = self._window_reverse(attn_windows, hp, wp)
        x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2)) if self.shift_size > 0 else shifted_x
        if pad_r > 0 or pad_b > 0:
            x = x[:, :h, :w, :].contiguous()
        return self.drop(x.view(b, h * w, c))


class _SwinBlock(nn.Module):
    def __init__(self, embed_dims, num_heads, feedforward_channels, window_size=7, shift=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dims)
        self.attn = _ShiftWindowMSA(embed_dims, num_heads, window_size=window_size, shift_size=window_size // 2 if shift else 0)
        self.norm2 = nn.LayerNorm(embed_dims)
        self.ffn = _FFN(embed_dims, feedforward_channels)

    def forward(self, x, hw_shape):
        x = x + self.attn(self.norm1(x), hw_shape)
        x = self.ffn(self.norm2(x), identity=x)
        return x


class _SwinStage(nn.Module):
    def __init__(self, embed_dims, num_heads, feedforward_channels, depth, window_size=7, downsample=None):
        super().__init__()
        self.blocks = nn.ModuleList([
            _SwinBlock(embed_dims, num_heads, feedforward_channels, window_size=window_size, shift=bool(i % 2))
            for i in range(depth)
        ])
        self.downsample = downsample

    def forward(self, x, hw_shape):
        for block in self.blocks:
            x = block(x, hw_shape)
        if self.downsample:
            x_down, down_hw = self.downsample(x, hw_shape)
            return x_down, down_hw, x, hw_shape
        return x, hw_shape, x, hw_shape


class _SoliderSwin(nn.Module):
    def __init__(self, embed_dims=96, depths=(2, 2, 18, 2), num_heads=(3, 6, 12, 24), strides=(4, 2, 2, 2), semantic_weight=0.2):
        super().__init__()
        self.patch_embed = _PatchEmbed(in_channels=3, embed_dims=embed_dims, kernel_size=4, stride=strides[0])
        self.stages = nn.ModuleList()
        in_ch = embed_dims
        for i, depth in enumerate(depths):
            down = _PatchMerging(in_ch, 2 * in_ch, stride=strides[i + 1]) if i < len(depths) - 1 else None
            self.stages.append(_SwinStage(in_ch, num_heads[i], 4 * in_ch, depth, downsample=down))
            if down:
                in_ch = down.out_channels
        self.num_features = [int(embed_dims * (2 ** i)) for i in range(len(depths))]
        for i in range(len(depths)):
            self.add_module(f"norm{i}", nn.LayerNorm(self.num_features[i]))
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.semantic_weight = semantic_weight
        self.semantic_embed_w = nn.ModuleList()
        self.semantic_embed_b = nn.ModuleList()
        for i in range(len(depths)):
            idx = min(i, len(depths) - 2)
            self.semantic_embed_w.append(nn.Linear(2, self.num_features[idx + 1]))
            self.semantic_embed_b.append(nn.Linear(2, self.num_features[idx + 1]))
        self.softplus = nn.Softplus()

    def forward(self, x):
        w = torch.full((x.shape[0], 1), self.semantic_weight, dtype=x.dtype, device=x.device)
        sem = torch.cat([w, 1.0 - w], dim=-1)
        x, hw = self.patch_embed(x)
        outs = []
        for i, stage in enumerate(self.stages):
            x, hw, out, out_hw = stage(x, hw)
            sw = self.semantic_embed_w[i](sem).unsqueeze(1)
            sb = self.semantic_embed_b[i](sem).unsqueeze(1)
            x = x * self.softplus(sw) + sb
            norm_layer = getattr(self, f"norm{i}")
            out = norm_layer(out).view(-1, *out_hw, self.num_features[i]).permute(0, 3, 1, 2).contiguous()
            outs.append(out)
        pooled = torch.flatten(self.avgpool(outs[-1]), 1)
        return pooled, outs


class _SoliderReIDNet(nn.Module):
    def __init__(self, semantic_weight=0.2):
        super().__init__()
        self.base = _SoliderSwin(semantic_weight=semantic_weight)
        self.bottleneck = nn.BatchNorm1d(768)
        self.bottleneck.bias.requires_grad_(False)

    def forward(self, x):
        feat, _ = self.base(x)
        return self.bottleneck(feat)


class SoliderExtractor:
    """SOLIDER Swin-Small feature extractor behind the v2 appearance contract."""
    def __init__(self, weights, device="cuda:0", half=True, flip=True, semantic_weight=0.2, max_batch=16):
        path = Path(weights).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"SOLIDER checkpoint not found: {path}")
        if not 1 <= max_batch <= 64:
            raise ValueError("Invalid batch capacity")
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.half = half and self.device.type == "cuda"
        self.flip = flip
        self.max_batch = max_batch
        self.input_height, self.input_width = 384, 128

        self.model = _SoliderReIDNet(semantic_weight=semantic_weight)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
        cleaned = OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in sd.items())
        msd = self.model.state_dict()
        matched = {k: v for k, v in cleaned.items() if k in msd and msd[k].shape == v.shape}
        missing = [k for k in msd if k not in matched and not k.endswith("num_batches_tracked")]
        if missing:
            raise ValueError(f"Incomplete SOLIDER checkpoint: {missing[:6]}")
        msd.update(matched)
        self.model.load_state_dict(msd)
        self.model.to(self.device).eval()
        self.provenance = dict(
            checkpoint=str(path), sha256=sha256(path.read_bytes()).hexdigest(),
            input_height_width=[self.input_height, self.input_width], dim=768,
            backbone="solider_swin_small", semantic_weight=semantic_weight, flip=flip,
            device=str(self.device), half=self.half,
        )

    @torch.inference_mode()
    def extract_batch(self, crops):
        if not crops:
            return np.empty((0, 768), dtype=np.float32)
        if len(crops) > self.max_batch:
            raise ValueError(f"Batch exceeds max_batch={self.max_batch}")
        if any(c.shape != (self.input_height, self.input_width, 3) or c.dtype != np.uint8 for c in crops):
            raise ValueError("SOLIDER crops must be uint8 BGR images of shape (384, 128, 3)")
        arr = np.stack([c[:, :, ::-1] for c in crops], axis=0).astype(np.float32) * (1.0 / 255.0)
        tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2))).to(self.device)
        tensor = (tensor - 0.5) / 0.5
        with torch.autocast(device_type=self.device.type, enabled=self.half):
            feats = self.model(tensor)
            if self.flip:
                feats = 0.5 * (feats + self.model(torch.flip(tensor, dims=[3])))
        feats = F.normalize(feats.float(), p=2, dim=1)
        return feats.cpu().numpy().astype(np.float32, copy=False)
