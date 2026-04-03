"""
models
======
Multimodal channel prediction model components.

Architecture:
    MultimodalChannelPredictor
    +-- ImageEncoder        (ResNet18 backbone -> 256-dim)
    +-- ChannelEncoder      (1D CNN / Transformer over K past channels -> 256-dim)
    +-- CrossAttentionFusion (image queries, channel keys/values)
    +-- PredictionHead       (MLP -> predicted channel 16x64x2)
"""

from models.components import (
    ImageEncoder,
    ChannelEncoder,
    CrossAttentionFusion,
    PredictionHead,
)
from models.channel_predictor import MultimodalChannelPredictor

__all__ = [
    "ImageEncoder",
    "ChannelEncoder",
    "CrossAttentionFusion",
    "PredictionHead",
    "MultimodalChannelPredictor",
]
