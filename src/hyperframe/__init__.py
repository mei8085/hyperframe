"""
Provides a pure-Python HTTP/2 framing layer.
"""
from __future__ import annotations

__version__ = "6.2.0+dev"

from .forwarding import (
    MAX_PENDING_BYTES,
    ExtensionFrameForwarder,
    ForwardProgress,
    ForwardState,
    FrameStreamRelay,
    WaitDirection,
    run_extension_frame_forwarding,
)

__all__ = [
    "MAX_PENDING_BYTES",
    "ExtensionFrameForwarder",
    "ForwardProgress",
    "ForwardState",
    "FrameStreamRelay",
    "WaitDirection",
    "__version__",
    "run_extension_frame_forwarding",
]
