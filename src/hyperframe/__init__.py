"""
Provides a pure-Python HTTP/2 framing layer.
"""
from __future__ import annotations

from .reframe import (
    HeaderBlockRechunker,
    HeaderBlockReframer,
    rechunk,
    rechunk_header_block,
    refragment,
    refragment_header_block,
    reframe,
    reframe_header_block,
    reframe_header_block_sequence,
    reframe_header_blocks,
    split_header_block,
)

__version__ = "6.2.0+dev"

__all__ = [
    "HeaderBlockRechunker",
    "HeaderBlockReframer",
    "rechunk",
    "rechunk_header_block",
    "refragment",
    "refragment_header_block",
    "reframe",
    "reframe_header_block",
    "reframe_header_block_sequence",
    "reframe_header_blocks",
    "split_header_block",
]
