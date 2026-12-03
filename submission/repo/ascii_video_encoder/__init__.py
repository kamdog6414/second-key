"""ASCII Video and Vision Encoder - start to finish with receipts.

Implements 5-phase spec:
1. Input Protocol & Vocabulary Normalization
2. ASCII-to-Video Rendering Pipeline
3. Lightweight Vision Encoder (Depthwise-Separable CNN + GRU)
4. Training & Alignment
5. Edge Packaging & Streaming
"""
from .ascii_codec import (
    ASCIICodec,
    CHARSET_DENSITY,
    CHARSET_EXTENDED,
    build_lookup,
    default_unknown,
)
from .ascii_renderer import ASCIIVideoRenderer, RenderConfig
from .encoder import ASCIIVisionEncoder, EncoderConfig
from .ascii_forge_adapter import ForgeAdapter

__all__ = [
    "ASCIICodec",
    "CHARSET_DENSITY",
    "CHARSET_EXTENDED",
    "build_lookup",
    "default_unknown",
    "ASCIIVideoRenderer",
    "RenderConfig",
    "ASCIIVisionEncoder",
    "EncoderConfig",
    "ForgeAdapter",
]
__version__ = "1.0.0"
