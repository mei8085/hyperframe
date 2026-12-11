"""
Alternative import path for the pausable/resumable extension-frame forwarder.

The implementation lives in :mod:`hyperframe.forwarding`; this module re-exports
its public API so callers can use either
``from hyperframe.forwarding import ...`` or ``from hyperframe.forwarder import ...``.

.. versionadded:: 6.2.0
"""

from __future__ import annotations

from .forwarding import (
    FRAME_HEADER_SIZE,
    MAX_PENDING_BYTES,
    READ_CHUNK_SIZE,
    WAIT_FOR_READ,
    WAIT_FOR_WRITE,
    WAIT_READ,
    WAIT_WRITE,
    ExtensionFrameForwarder,
    ExtensionFrameForwarding,
    ExtensionFrameRelay,
    ExtensionFrameStream,
    ExtensionFrameStreamForwarder,
    Forwarder,
    ForwardExtensionFrame,
    ForwardProgress,
    ForwardState,
    FrameForwarder,
    FrameStreamRelay,
    PausableExtensionFrameForwarder,
    RawExtensionFrameForwarder,
    StreamingExtensionFrameForwarder,
    StreamingFrameForwarder,
    StreamingFrameRelay,
    UnknownExtensionFrameForwarder,
    UnknownFrameForwarder,
    WaitDirection,
    iter_extension_frame_progress,
    run_extension_frame_forwarding,
)

__all__ = [
    "FRAME_HEADER_SIZE",
    "MAX_PENDING_BYTES",
    "READ_CHUNK_SIZE",
    "WAIT_FOR_READ",
    "WAIT_FOR_WRITE",
    "WAIT_READ",
    "WAIT_WRITE",
    "ExtensionFrameForwarder",
    "ExtensionFrameForwarding",
    "ExtensionFrameRelay",
    "ExtensionFrameStream",
    "ExtensionFrameStreamForwarder",
    "ForwardExtensionFrame",
    "ForwardProgress",
    "ForwardState",
    "Forwarder",
    "FrameForwarder",
    "FrameStreamRelay",
    "PausableExtensionFrameForwarder",
    "RawExtensionFrameForwarder",
    "StreamingExtensionFrameForwarder",
    "StreamingFrameForwarder",
    "StreamingFrameRelay",
    "UnknownExtensionFrameForwarder",
    "UnknownFrameForwarder",
    "WaitDirection",
    "iter_extension_frame_progress",
    "run_extension_frame_forwarding",
]
