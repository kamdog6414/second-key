"""Phase 3: Lightweight Vision Encoder Architecture

Spatial: 2D depthwise-separable CNN stem -> 64 features per frame (tiny FLOPs)
Temporal: single-layer GRU (or 1D conv) over (B,T,F)
Projection head: fixed embed_dim

Provides torch implementation + pure-python fallback (hash embed + mean pooling)
so edge/CPU nodes work without full PyTorch.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore
    TORCH_AVAILABLE = True
except Exception:
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    TORCH_AVAILABLE = False

try:
    import numpy as np  # type: ignore
    NUMPY_AVAILABLE = True
except Exception:
    np = None  # type: ignore
    NUMPY_AVAILABLE = False

@dataclass
class EncoderConfig:
    input_h: int = 48
    input_w: int = 120
    spatial_dim: int = 64
    hidden_dim: int = 128
    embed_dim: int = 128
    use_gru: bool = True  # else 1D conv
    dropout: float = 0.1

    def summary(self) -> dict:
        return {
            "input": f"{self.input_h}x{self.input_w}",
            "spatial_dim": self.spatial_dim,
            "hidden_dim": self.hidden_dim,
            "embed_dim": self.embed_dim,
            "use_gru": self.use_gru,
            "torch": TORCH_AVAILABLE,
            "numpy": NUMPY_AVAILABLE,
        }

if TORCH_AVAILABLE:
    class DepthwiseSeparableConv2d(nn.Module):
        """Depthwise + pointwise, stride, padding to control spatial reduction."""
        def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, stride: int = 1, padding: int = 1, groups: int | None = None):
            super().__init__()
            groups = groups or in_ch
            self.depthwise = nn.Conv2d(in_ch, in_ch, kernel, stride=stride, padding=padding, groups=groups, bias=False)
            self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)
            self.bn = nn.BatchNorm2d(out_ch)

        def forward(self, x):
            x = self.depthwise(x)
            x = self.pointwise(x)
            x = self.bn(x)
            x = F.relu(x, inplace=True)
            return x

    class SpatialStem(nn.Module):
        """Compress (B,1,H,W) -> (B, spatial_dim)"""
        def __init__(self, config: EncoderConfig):
            super().__init__()
            self.config = config
            # Two depthwise-separable blocks with strides to reduce spatial
            # 48x120 -> after stem, pooled to vector
            self.block1 = DepthwiseSeparableConv2d(1, 32, kernel=5, stride=2, padding=2)
            self.block2 = DepthwiseSeparableConv2d(32, config.spatial_dim, kernel=3, stride=2, padding=1)
            self.block3 = DepthwiseSeparableConv2d(config.spatial_dim, config.spatial_dim, kernel=3, stride=1, padding=1)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))

        def forward(self, x):
            # x: (B,1,H,W)
            x = self.block1(x)
            x = self.block2(x)
            x = self.block3(x)
            x = self.pool(x)  # (B, spatial_dim,1,1)
            x = x.view(x.size(0), -1)  # (B, spatial_dim)
            return x

    class ASCIIVisionEncoder(nn.Module):
        """Full encoder: spatial per frame + temporal GRU + projection."""
        def __init__(self, config: EncoderConfig | None = None):
            super().__init__()
            self.config = config or EncoderConfig()
            cfg = self.config
            self.spatial = SpatialStem(cfg)
            if cfg.use_gru:
                self.temporal = nn.GRU(
                    input_size=cfg.spatial_dim,
                    hidden_size=cfg.hidden_dim,
                    num_layers=1,
                    batch_first=True,
                    dropout=0.0,  # single layer no dropout
                )
                temporal_out = cfg.hidden_dim
            else:
                # 1D temporal conv
                self.temporal = nn.Sequential(
                    nn.Conv1d(cfg.spatial_dim, cfg.hidden_dim, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool1d(1),
                )
                temporal_out = cfg.hidden_dim
            self.projection = nn.Sequential(
                nn.Linear(temporal_out, cfg.embed_dim),
                nn.ReLU(),
                nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity(),
                nn.LayerNorm(cfg.embed_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, T, H, W) or (B, T, 1, H, W) - accept both
            # normalize: if 4D (B,T,H,W) -> add channel
            if x.dim() == 4:
                B, T, H, W = x.shape
                x = x.unsqueeze(2)  # (B,T,1,H,W)
            elif x.dim() == 5:
                B, T, C, H, W = x.shape
            else:
                raise ValueError(f"expected 4D or 5D, got {x.shape}")
            # flatten batch*time for spatial
            B = x.size(0)
            T = x.size(1)
            x_flat = x.view(B * T, x.size(2), x.size(3), x.size(4))  # (B*T,1,H,W)
            spatial = self.spatial(x_flat)  # (B*T, spatial_dim)
            seq = spatial.view(B, T, -1)  # (B,T,spatial_dim)
            if self.config.use_gru:
                out, h = self.temporal(seq)  # out (B,T,hidden), h (1,B,hidden)
                # use last hidden as temporal representation
                temporal = h[-1]  # (B, hidden_dim)
            else:
                # (B, spatial_dim, T) -> conv
                seq_t = seq.transpose(1, 2)  # (B, spatial_dim, T)
                temporal = self.temporal(seq_t).view(B, -1)  # (B, hidden_dim)
            embed = self.projection(temporal)  # (B, embed_dim)
            return embed

        def forward_spatial(self, x: torch.Tensor) -> torch.Tensor:
            # for contrastive/reconstruction auxiliary: returns per-frame spatial vectors
            if x.dim() == 4:
                B, T, H, W = x.shape
                x = x.unsqueeze(2)
            B, T = x.size(0), x.size(1)
            x_flat = x.view(B*T, x.size(2), x.size(3), x.size(4))
            spatial = self.spatial(x_flat)
            return spatial.view(B, T, -1)

    # --- Triple alignment heads (P3 moat): vision <-> second-key <-> tool after GRU ---
    class TripleHeadEncoder(nn.Module):
        """Wraps ASCIIVisionEncoder trunk with three 128-D heads (vision/text/tool).

        Research moat F10: triples (density_grid, second_key_text, tool_call_json).
        Has separate projection heads after GRU (256 total, 128 each). Eval: can Ember
        decode tool_call from embedding alone?
        """

        def __init__(self, config: EncoderConfig | None = None, head_dim: int = 128):
            super().__init__()
            self.base = ASCIIVisionEncoder(config)
            cfg = self.base.config
            self.vision_head = nn.Sequential(nn.Linear(cfg.hidden_dim, head_dim), nn.ReLU(), nn.LayerNorm(head_dim))
            self.text_head = nn.Sequential(nn.Linear(cfg.hidden_dim, head_dim), nn.ReLU(), nn.LayerNorm(head_dim))
            self.tool_head = nn.Sequential(nn.Linear(cfg.hidden_dim, head_dim), nn.ReLU(), nn.LayerNorm(head_dim))
            self.head_dim = head_dim

        def forward(self, x):
            # reuse trunk's spatial+temporal to get hidden, then three heads
            if x.dim() == 4:
                B, T, H, W = x.shape
                x = x.unsqueeze(2)
            B = x.size(0); T = x.size(1)
            x_flat = x.view(B * T, x.size(2), x.size(3), x.size(4))
            spatial = self.base.spatial(x_flat)
            seq = spatial.view(B, T, -1)
            if self.base.config.use_gru:
                out, h = self.base.temporal(seq)
                temporal = h[-1]
            else:
                seq_t = seq.transpose(1, 2)
                temporal = self.base.temporal(seq_t).view(B, -1)
            v = self.vision_head(temporal)
            t = self.text_head(temporal)
            tl = self.tool_head(temporal)
            # main embed is vision (backward compat)
            return v

        def forward_triple(self, x):
            if x.dim() == 4:
                B, T, H, W = x.shape
                x = x.unsqueeze(2)
            B = x.size(0); T = x.size(1)
            x_flat = x.view(B * T, x.size(2), x.size(3), x.size(4))
            spatial = self.base.spatial(x_flat)
            seq = spatial.view(B, T, -1)
            if self.base.config.use_gru:
                out, h = self.base.temporal(seq)
                temporal = h[-1]
            else:
                temporal = self.base.temporal(seq.transpose(1, 2)).view(B, -1)
            return (self.vision_head(temporal), self.text_head(temporal), self.tool_head(temporal))

else:
    # Fallback dummy for type checkers when torch not present
    ASCIIVisionEncoder = None  # type: ignore
    TripleHeadEncoder = None  # type: ignore


# --- Pure-python / numpy fallback encoder (no torch required) ---
class NumpyFallbackEncoder:
    """Deterministic fallback when torch missing.

    Spatial: global mean pooling of normalized grids -> 64 dims via hash mixing
    Temporal: running mean + derivative accumulation -> 128 hidden (mean of sequence)
    Projection: L2 normalize -> embed_dim (pad/truncate)
    """

    def __init__(self, config: EncoderConfig | None = None):
        self.config = config or EncoderConfig()

    def _frame_spatial(self, mat: Sequence[Sequence[float]]) -> List[float]:
        """mat HxW floats -> spatial_dim vector via hashed projection."""
        H = len(mat)
        W = len(mat[0]) if H else 0
        # hash each cell value with position
        # 64 dims: assign each cell to dim by hash, sum
        dim = self.config.spatial_dim
        vec = [0.0] * dim
        count = [0] * dim
        for r in range(H):
            for c in range(W):
                v = float(mat[r][c])
                # deterministic index
                idx = (r * 131 + c * 137 + int(v * 1000)) % dim
                vec[idx] += v
                count[idx] += 1
        # normalize
        for i in range(dim):
            if count[i]:
                vec[i] = vec[i] / count[i]
            else:
                vec[i] = 0.0
        return vec

    def _sequence_temporal(self, seq: List[List[float]]) -> List[float]:
        """seq (T, spatial_dim) -> hidden_dim via mean + motion."""
        if not seq:
            return [0.0] * self.config.hidden_dim
        spatial_dim = self.config.spatial_dim
        hidden = self.config.hidden_dim
        # mean
        mean = [0.0] * spatial_dim
        for row in seq:
            for j, v in enumerate(row):
                mean[j] += v
        mean = [v / len(seq) for v in mean]
        # motion: variance
        var = [0.0] * spatial_dim
        for row in seq:
            for j, v in enumerate(row):
                var[j] += (v - mean[j]) ** 2
        var = [v / max(1, len(seq)) for v in var]
        # combine mean+var hashed to hidden
        combined = mean + var  # 2*spatial_dim
        out = [0.0] * hidden
        for i in range(hidden):
            # linear mix
            s = 0.0
            for j, v in enumerate(combined):
                s += v * (1.0 if (j * 31 + i * 17) % 7 < 4 else -0.3)
            out[i] = s / (len(combined) ** 0.5)
        # squash to [-1,1]
        out = [max(-1.0, min(1.0, v)) for v in out]
        return out

    def encode_mats(self, mats: List[Sequence[Sequence[float]]]) -> List[float]:
        """mats: list of HxW matrices (T,H,W) -> embed_dim vector"""
        spatials = [self._frame_spatial(m) for m in mats]
        hidden = self._sequence_temporal(spatials)
        # projection: hash hidden to embed_dim with L2 normalize
        embed_dim = self.config.embed_dim
        vec = [0.0] * embed_dim
        for i in range(embed_dim):
            s = 0.0
            for j, v in enumerate(hidden):
                s += v * (1.0 if (i * 13 + j * 7) % 5 < 3 else -0.2)
            vec[i] = s / (len(hidden) ** 0.5)
        # L2 normalize
        norm = (sum(v*v for v in vec) ** 0.5) or 1.0
        vec = [v / norm for v in vec]
        return vec

    def encode_frames_ascii(self, frames: List[str]) -> List[float]:
        from .ascii_codec import ASCIICodec
        codec = ASCIICodec(height=self.config.input_h, width=self.config.input_w, charset=" .:-=+*#%@")
        mats = [codec.frame_to_matrix(f) for f in frames]
        return self.encode_mats(mats)


def get_encoder(config: EncoderConfig | None = None):
    """Return torch encoder if available else fallback encoder object with same interface."""
    cfg = config or EncoderConfig()
    if TORCH_AVAILABLE:
        return ASCIIVisionEncoder(cfg)  # type: ignore
    else:
        return NumpyFallbackEncoder(cfg)

def encoder_info(config: EncoderConfig | None = None) -> dict:
    cfg = config or EncoderConfig()
    info = cfg.summary()
    if TORCH_AVAILABLE:
        try:
            model = ASCIIVisionEncoder(cfg)  # type: ignore
            # count params
            n = sum(p.numel() for p in model.parameters())  # type: ignore
            info["params"] = n
            info["backend"] = "torch"
            # try dummy forward
            import torch
            dummy = torch.randn(1, 4, cfg.input_h, cfg.input_w)
            with torch.no_grad():
                out = model(dummy)
            info["dummy_out"] = tuple(out.shape)
        except Exception as e:
            info["dummy_err"] = str(e)
            info["backend"] = "torch (init failed)"
    else:
        info["backend"] = "numpy_fallback"
        # dummy fallback
        fb = NumpyFallbackEncoder(cfg)
        # make tiny mats
        mats = [[[0.5]*cfg.input_w for _ in range(cfg.input_h)] for _ in range(2)]
        out = fb.encode_mats(mats)
        info["dummy_out"] = (1, len(out))
    return info
