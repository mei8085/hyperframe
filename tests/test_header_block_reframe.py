"""
Tests for streaming header-block re-framing (``hyperframe.reframe``).

The scenarios mirror the proxy use case: a complete HEADERS/PUSH_PROMISE
header-block sequence that arrived in frames up to the sender's limit is
re-fragmented for a peer with a smaller frame body limit, while the HPACK
bytes, stream identity, END_STREAM semantics and first-frame metadata are
preserved.
"""
from __future__ import annotations

import gc
import tracemalloc
from collections.abc import Sequence

import pytest

import hyperframe
from hyperframe.exceptions import InvalidFrameError, InvalidPaddingError
from hyperframe.frame import (
    ContinuationFrame,
    Frame,
    HeadersFrame,
    PushPromiseFrame,
)
from hyperframe.frame import (
    reframe_header_block as frame_module_reframe,
)
from hyperframe.reframe import (
    DEFAULT_MAX_FRAME_SIZE,
    HeaderBlockRechunker,
    HeaderBlockReframer,
    rechunk_header_block,
    refragment_header_block,
    reframe,
    reframe_header_block,
    reframe_header_block_sequence,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def build_header_sequence(
    hpack: bytes,
    *,
    kind: str = "headers",
    input_body_limit: int = 32768,
    stream_id: int = 1,
    end_stream: bool = False,
    padded: bool = False,
    pad_length: int = 0,
    priority: bool = False,
    promised_stream_id: int = 2,
) -> bytes:
    """
    Build a valid wire-order header block sequence.

    Every produced input frame has a body no larger than
    ``input_body_limit``.  The final frame carries END_HEADERS.
    """
    def make_first(*, with_end_headers: bool) -> Frame:
        if kind == "headers":
            frame: Frame = HeadersFrame(stream_id, data=b"")
            if end_stream:
                frame.flags.add("END_STREAM")
            if with_end_headers:
                frame.flags.add("END_HEADERS")
            if padded:
                frame.flags.add("PADDED")
                frame.pad_length = pad_length  # type: ignore[attr-defined]
            if priority:
                frame.flags.add("PRIORITY")
                frame.depends_on = 0x1234  # type: ignore[attr-defined]
                frame.stream_weight = 31  # type: ignore[attr-defined]
                frame.exclusive = True  # type: ignore[attr-defined]
            return frame

        frame = PushPromiseFrame(
            stream_id,
            promised_stream_id=promised_stream_id,
            data=b"",
        )
        if with_end_headers:
            frame.flags.add("END_HEADERS")
        if padded:
            frame.flags.add("PADDED")
            frame.pad_length = pad_length  # type: ignore[attr-defined]
        return frame

    metadata_length = (
        5 if kind == "headers" and priority
        else 4 if kind == "push"
        else 0
    )
    first_overhead = (1 if padded else 0) + metadata_length + pad_length
    first_capacity = max(0, input_body_limit - first_overhead)

    if not hpack:
        first = make_first(with_end_headers=True)
        first.data = b""  # type: ignore[attr-defined]
        return first.serialize()

    first_chunk = hpack[:first_capacity]
    remainder = hpack[first_capacity:]

    frames: list[bytes] = []
    first = make_first(with_end_headers=False)
    first.data = first_chunk  # type: ignore[attr-defined]
    frames.append(first.serialize())

    while remainder:
        chunk = remainder[:input_body_limit]
        remainder = remainder[input_body_limit:]
        continuation = ContinuationFrame(stream_id, data=chunk)
        if not remainder:
            continuation.flags.add("END_HEADERS")
        frames.append(continuation.serialize())

    if len(frames) == 1:
        only_frame = make_first(with_end_headers=True)
        only_frame.data = first_chunk  # type: ignore[attr-defined]
        frames[0] = only_frame.serialize()

    return b"".join(frames)


def parse_wire_frame(wire: bytes) -> tuple[Frame, int]:
    frame, length = Frame.parse_frame_header(memoryview(wire[:9]))
    frame.parse_body(memoryview(wire[9:9 + length]))
    assert 9 + length == len(wire)
    return frame, length


def consume_reframed(wire_sequence: bytes, output_limit: int) -> list[tuple[Frame, int]]:
    output = list(reframe_header_block(wire_sequence, output_limit))
    parsed = [parse_wire_frame(frame) for frame in output]
    for wire in output:
        _, length = Frame.parse_frame_header(memoryview(wire[:9]))
        assert length <= output_limit
    return parsed


def reassemble_hpack(parsed: Sequence[tuple[Frame, int]]) -> bytes:
    return b"".join(frame.data for frame, _ in parsed)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Functional behaviour
# ---------------------------------------------------------------------------


class TestReframeFunctional:
    @pytest.mark.parametrize("kind", ["headers", "push"])
    @pytest.mark.parametrize("padded", [False, True])
    @pytest.mark.parametrize("priority", [False, True])
    def test_round_trip_preserves_content_and_metadata(self, kind, padded, priority):
        if kind == "push" and priority:
            pytest.skip("PUSH_PROMISE has no PRIORITY metadata")

        pad_length = 7 if padded else 0
        hpack = bytes(range(256)) * 4
        sequence = build_header_sequence(
            hpack,
            kind=kind,
            padded=padded,
            pad_length=pad_length,
            priority=priority,
            end_stream=(kind == "headers"),
        )

        parsed = consume_reframed(sequence, 64)

        assert reassemble_hpack(parsed) == hpack

        for index, (frame, _) in enumerate(parsed):
            has_end_headers = "END_HEADERS" in frame.flags
            assert has_end_headers == (index == len(parsed) - 1)

        first = parsed[0][0]
        assert first.stream_id == 1

        if kind == "headers":
            assert isinstance(first, HeadersFrame)
            assert first.type == 0x01
            assert ("END_STREAM" in first.flags) is True
            assert ("PRIORITY" in first.flags) is priority
            if priority:
                assert first.depends_on == 0x1234
                assert first.stream_weight == 31
                assert first.exclusive is True
        else:
            assert isinstance(first, PushPromiseFrame)
            assert first.type == 0x05
            assert first.promised_stream_id == 2

        assert ("PADDED" in first.flags) is padded
        if padded:
            assert first.pad_length == pad_length

        for frame, _length in parsed[1:]:
            assert isinstance(frame, ContinuationFrame)

    def test_single_frame_within_limit_is_byte_identical(self):
        sequence = build_header_sequence(b"hello headers")
        output = list(reframe_header_block(sequence, 16384))
        assert len(output) == 1
        assert output[0] == sequence
        parsed, _ = parse_wire_frame(output[0])
        assert "END_HEADERS" in parsed.flags

    def test_empty_header_block(self):
        sequence = build_header_sequence(b"")
        parsed = consume_reframed(sequence, 16384)
        assert len(parsed) == 1
        assert reassemble_hpack(parsed) == b""
        assert "END_HEADERS" in parsed[0][0].flags

    def test_exact_chunk_boundaries_with_priority(self):
        # 5-byte PRIORITY prefix + 8 HPACK bytes; limit 10 leaves a 5-byte
        # first HPACK chunk, then a 3-byte CONTINUATION.
        sequence = build_header_sequence(b"abcdefgh", priority=True)

        output = list(reframe_header_block(sequence, 10))
        assert [int.from_bytes(wire[0:3], "big") for wire in output] == [10, 3]
        assert output[0][:9] == b"\x00\x00\x0a\x01\x20\x00\x00\x00\x01"
        assert output[0][9:] == b"\x80\x00\x12\x34\x1fabcde"
        assert output[1] == b"\x00\x00\x03\x09\x04\x00\x00\x00\x01fgh"

        parsed = consume_reframed(sequence, 10)
        assert reassemble_hpack(parsed) == b"abcdefgh"
        assert "END_HEADERS" not in parsed[0][0].flags
        assert "END_HEADERS" in parsed[1][0].flags

    def test_padding_counts_toward_first_frame_budget_and_is_preserved(self):
        # PADDED HEADERS: Pad Length byte (1) + 2 HPACK bytes + 2 padding.
        sequence = build_header_sequence(
            b"XYZ", padded=True, pad_length=2,
        )
        assert sequence == (
            b"\x00\x00\x06\x01\x0c\x00\x00\x00\x01"
            b"\x02XYZ\x00\x00"
        )

        # Fits without splitting: output is byte-identical.
        assert list(reframe_header_block(sequence, 100)) == [sequence]

        # Limit 5: first body = Pad Length(1) + 2 HPACK + 2 padding = 5;
        # the remaining HPACK byte goes into an END_HEADERS CONTINUATION.
        output = list(reframe_header_block(sequence, 5))
        assert len(output) == 2
        assert output[0] == (
            b"\x00\x00\x05\x01\x08\x00\x00\x00\x01"
            b"\x02XY\x00\x00"
        )
        assert output[1] == b"\x00\x00\x01\x09\x04\x00\x00\x00\x01Z"

        parsed = consume_reframed(sequence, 5)
        assert reassemble_hpack(parsed) == b"XYZ"
        first = parsed[0][0]
        assert isinstance(first, HeadersFrame)
        assert first.pad_length == 2
        assert first.data == b"XY"
        assert "PADDED" in first.flags
        assert "END_HEADERS" not in first.flags
        assert "END_HEADERS" in parsed[1][0].flags

    def test_push_promise_padding_layout(self):
        sequence = build_header_sequence(
            b"abcdef", kind="push", padded=True, pad_length=3, promised_stream_id=4,
        )
        parsed = consume_reframed(sequence, 12)
        assert reassemble_hpack(parsed) == b"abcdef"
        first = parsed[0][0]
        assert isinstance(first, PushPromiseFrame)
        assert first.promised_stream_id == 4
        assert first.pad_length == 3
        assert "PADDED" in first.flags
        # First output body must not exceed the limit including metadata/padding.
        assert parsed[0][1] <= 12

    def test_merges_many_small_input_fragments(self):
        # Input chain with one HPACK byte per CONTINUATION; a generous output
        # limit must coalesce them into far fewer output frames.
        hpack = bytes(i % 256 for i in range(1000))
        # An unpadded HEADERS without END_HEADERS followed by 1000 one-byte
        # CONTINUATION frames; the last one carries END_HEADERS.
        first = HeadersFrame(1, data=b"")
        wire = first.serialize()
        for index, byte in enumerate(hpack):
            continuation = ContinuationFrame(1, data=bytes([byte]))
            if index == len(hpack) - 1:
                continuation.flags.add("END_HEADERS")
            wire += continuation.serialize()

        parsed = consume_reframed(wire, 4096)
        assert reassemble_hpack(parsed) == hpack
        assert len(parsed) == 1  # 1000 bytes fit in one 4096 body

    def test_respects_default_16k_body_limit(self):
        hpack = b"a" * 20000
        sequence = build_header_sequence(hpack, input_body_limit=65536)
        output = list(reframe_header_block(sequence))
        assert DEFAULT_MAX_FRAME_SIZE == 16384
        assert [int.from_bytes(wire[0:3], "big") for wire in output] == [16384, 3616]
        parsed = [parse_wire_frame(wire) for wire in output]
        assert reassemble_hpack(parsed) == hpack
        assert "END_HEADERS" not in parsed[0][0].flags
        assert "END_HEADERS" in parsed[1][0].flags

    def test_max_size_keyword_alias(self):
        sequence = build_header_sequence(b"abcdefgh")
        via_kw = list(reframe_header_block(sequence, max_size=4))
        via_pos = list(reframe_header_block(sequence, 4))
        assert via_kw == via_pos
        assert [int.from_bytes(w[0:3], "big") for w in via_kw] == [4, 4]
        parsed = consume_reframed(sequence, 4)
        assert reassemble_hpack(parsed) == b"abcdefgh"


class TestReframerClassAndApi:
    def test_class_iteration_and_next_frame(self):
        sequence = build_header_sequence(b"abcdefgh")
        reframer = HeaderBlockReframer(sequence, 3)
        frames = list(reframer)
        assert len(frames) == 3
        assert all(isinstance(frame, bytes) for frame in frames)

        reframer = HeaderBlockReframer(sequence, 3)
        assert reframer.next_frame() == frames[0]
        assert isinstance(next(reframer), bytes)
        reframer.close()

    def test_read_frame_returns_none_at_end(self):
        reframer = HeaderBlockReframer(build_header_sequence(b"x"), 16384)
        assert reframer.read_frame() is not None
        assert reframer.read_frame() is None

    def test_eager_validation_on_construction(self):
        bad = b"\x00\x00\x00\x01\x04\x00\x00\x00\x00"
        with pytest.raises(InvalidFrameError):
            HeaderBlockReframer(bad, 16384)

    def test_module_and_package_exports(self):
        from hyperframe.frame import (
            rechunk as frame_rechunk,
            reframe as frame_reframe,
            split_header_block as frame_split,
        )

        assert frame_module_reframe is reframe_header_block
        assert hyperframe.reframe_header_block is reframe_header_block
        assert hyperframe.HeaderBlockReframer is HeaderBlockReframer
        assert hyperframe.HeaderBlockRechunker is HeaderBlockRechunker
        assert reframe is reframe_header_block
        assert rechunk_header_block is reframe_header_block
        assert refragment_header_block is reframe_header_block
        assert reframe_header_block_sequence is reframe_header_block
        assert HeaderBlockRechunker is HeaderBlockReframer
        # Additional vocabulary aliases all point at the same implementation.
        from hyperframe.reframe import (
            rechunk,
            reframe_header_blocks,
            refragment,
            split_header_block,
        )

        assert rechunk is reframe_header_block
        assert refragment is reframe_header_block
        assert split_header_block is reframe_header_block
        assert reframe_header_blocks is reframe_header_block
        assert frame_reframe is reframe_header_block
        assert frame_rechunk is reframe_header_block
        assert frame_split is reframe_header_block

    def test_padding_overlap_is_both_padding_and_frame_error(self):
        # InvalidPaddingError is a subclass of InvalidFrameError, so callers
        # catching either exception type reject the overlapping bad frame.
        assert issubclass(InvalidPaddingError, InvalidFrameError)
        for bad in (_overlap_headers_priority(), _overlap_push_promise(), _slipping_overlap_headers()):
            with pytest.raises(InvalidPaddingError):
                reframe_header_block(bad, 16384)
            with pytest.raises(InvalidFrameError):
                reframe_header_block(bad, 16384)

    def test_accepts_memoryview_and_bytearray_without_mutation(self):
        sequence = build_header_sequence(b"abc")
        assert reassemble_hpack(consume_reframed(memoryview(sequence), 16384)) == b"abc"
        assert reassemble_hpack(consume_reframed(bytearray(sequence), 16384)) == b"abc"

        bad = bytearray(
            b"\x00\x00\x0a\x01\x28\x00\x00\x00\x01"
            b"\x09\x80\x00\x00\x04\x40\xaa\xbb\xcc\xdd",
        )
        before = bytes(bad)
        with pytest.raises(InvalidFrameError):
            list(reframe_header_block(bad, 16384))
        assert bytes(bad) == before


# ---------------------------------------------------------------------------
# Rejection / structural validation
# ---------------------------------------------------------------------------


def _overlap_headers_priority() -> bytes:
    # L=10 HEADERS with PADDED|PRIORITY: Pad Length=9, 5 priority bytes,
    # leaving no room for 9 padding bytes without overlapping metadata.
    return (
        b"\x00\x00\x0a\x01\x28\x00\x00\x00\x01"
        b"\x09\x80\x00\x00\x04\x40\xaa\xbb\xcc\xdd"
    )


def _overlap_push_promise() -> bytes:
    # L=9 PUSH_PROMISE PADDED: Pad Length=9 overlaps the 4-byte promised id
    # and the whole body is claimed as padding.
    return (
        b"\x00\x00\x09\x05\x08\x00\x00\x00\x01"
        b"\x09\x00\x00\x00\x02\xaa\xbb\xcc\xdd"
    )


def _slipping_overlap_headers() -> bytes:
    # The exact frame the old parser turned into an empty header block:
    # L=10, PADDED|PRIORITY, Pad Length=8.  The naive slice
    # data[5:len(data)-pad_length] yields b"" instead of failing.
    return (
        b"\x00\x00\x0a\x01\x28\x00\x00\x00\x01"
        b"\x08" + b"\x80\x00\x00\x04\x40" + b"\xa1\xa2\xa3\xa4"
    )


@pytest.mark.parametrize(
    "bad_sequence",
    [
        b"",
        b"\x00",
        b"\x00\x00\x10\x01",  # truncated header
        b"\x00\x00\x10\x01\x04\x00\x00\x00\x01\x00",  # truncated body
        b"\x00\x00\x00\x09\x04\x00\x00\x00\x01",  # starts with CONTINUATION
        b"\x00\x00\x03\x00\x00\x00\x00\x00\x01abc",  # starts with DATA
        b"\x00\x00\x00\x01\x04\x00\x00\x00\x00",  # HEADERS on stream 0
        (
            HeadersFrame(1, data=b"abc", flags=[]).serialize()
            + b"\x00\x00\x00\x00\x00\x00\x00\x00\x01"  # DATA instead of CONT
        ),
        (
            HeadersFrame(1, data=b"abc", flags=[]).serialize()
            + ContinuationFrame(2, data=b"d", flags=["END_HEADERS"]).serialize()
        ),  # stream id mismatch
        (
            HeadersFrame(1, data=b"abc", flags=[]).serialize()
            + ContinuationFrame(1, data=b"def").serialize()
        ),  # never ends with END_HEADERS
        (
            HeadersFrame(1, data=b"abc", flags=["END_HEADERS"]).serialize()
            + b"\x00\x00\x00\x09\x04\x00\x00\x00\x01"
        ),  # trailing frame after END_HEADERS
        _overlap_headers_priority(),
        _overlap_push_promise(),
        _slipping_overlap_headers(),
        PushPromiseFrame(1, 0, data=b"x", flags=["END_HEADERS"]).serialize(),
        PushPromiseFrame(1, 3, data=b"x", flags=["END_HEADERS"]).serialize(),
    ],
)
def test_invalid_sequences_are_rejected(bad_sequence):
    original = bytes(bad_sequence)
    with pytest.raises((InvalidFrameError, InvalidPaddingError)):
        reframe_header_block(bad_sequence, 16384)
    # The input is never modified (bytes are immutable here; this also guards
    # against any in-place mutation regression).
    assert bytes(bad_sequence) == original


def test_overlap_frames_are_rejected_by_existing_parser_too():
    # Regression for the bug where metadata/padding overlap parsed as an empty
    # header block through Frame.parse_body.
    for bad in (_overlap_headers_priority(), _overlap_push_promise(), _slipping_overlap_headers()):
        frame, length = Frame.parse_frame_header(memoryview(bad[:9]))
        with pytest.raises((InvalidPaddingError, InvalidFrameError)):
            frame.parse_body(memoryview(bad[9:9 + length]))


def test_limit_smaller_than_first_metadata_is_rejected():
    sequence = build_header_sequence(
        b"abcdef", kind="push", padded=True, pad_length=200,
    )
    with pytest.raises(InvalidFrameError, match="exceed the output frame body limit"):
        reframe_header_block(sequence, 64)


@pytest.mark.parametrize("limit", ["16384", 16384.0, True])
def test_limit_must_be_integer(limit):
    sequence = build_header_sequence(b"x")
    with pytest.raises(TypeError):
        reframe_header_block(sequence, limit)  # type: ignore[arg-type]


def test_negative_limit_rejected():
    with pytest.raises(ValueError):
        reframe_header_block(build_header_sequence(b"x"), -1)


def test_zero_limit_only_works_for_empty_block():
    empty = build_header_sequence(b"")
    output = list(reframe_header_block(empty, 0))
    assert output == [b"\x00\x00\x00\x01\x04\x00\x00\x00\x01"]

    nonempty = build_header_sequence(b"x")
    with pytest.raises(InvalidFrameError):
        list(reframe_header_block(nonempty, 0))


def test_input_must_be_bytes_like():
    with pytest.raises(TypeError):
        reframe_header_block([b"\x00"], 16384)  # type: ignore[arg-type]


def test_first_frame_body_too_short_for_fixed_metadata():
    # HEADERS with PRIORITY needs 5 priority bytes but the body is only 3.
    short_headers_priority = (
        b"\x00\x00\x03\x01\x20\x00\x00\x00\x01" + b"\x00\x00\x00"
    )
    with pytest.raises(InvalidFrameError, match="too short for its"):
        reframe_header_block(short_headers_priority, 16384)

    # PUSH_PROMISE always needs 4 promised-stream bytes; body is only 3.
    short_push = b"\x00\x00\x03\x05\x00\x00\x00\x00\x01" + b"\x00\x00\x00"
    with pytest.raises(InvalidFrameError, match="too short for its"):
        reframe_header_block(short_push, 16384)


def test_continuation_body_truncated():
    sequence = (
        HeadersFrame(1, data=b"a", flags=[]).serialize()
        + b"\x00\x00\x0a\x09\x00\x00\x00\x00\x01"  # declares 10 body bytes
        + b"\x01\x02"  # only 2 present
    )
    with pytest.raises(InvalidFrameError, match="CONTINUATION frame at offset"):
        reframe_header_block(sequence, 16384)


def test_trailing_bytes_after_end_headers_continuation():
    sequence = (
        HeadersFrame(1, data=b"a", flags=[]).serialize()
        + ContinuationFrame(1, data=b"b", flags=["END_HEADERS"]).serialize()
        + b"\x00"  # stray byte after the completed block
    )
    with pytest.raises(InvalidFrameError, match="trailing byte"):
        reframe_header_block(sequence, 16384)


def test_headers_parser_rejects_truncated_priority_metadata():
    frame = HeadersFrame(1)
    frame.flags.add("PRIORITY")
    with pytest.raises(InvalidFrameError, match="Invalid Priority data"):
        frame.parse_body(memoryview(b"\x00\x00\x00"))


def test_validation_runs_before_any_output_for_generator():
    # A generator returned by the factory must not yield a partial frame for
    # an invalid sequence: the factory validates eagerly.
    with pytest.raises(InvalidFrameError):
        generator = reframe_header_block(_overlap_headers_priority(), 16384)
        next(generator)


# ---------------------------------------------------------------------------
# Memory bound: 4 MiB block, 32 KiB input frames, 16 KiB output frames
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def large_sequence() -> bytes:
    pattern = b"hyperframe-header-reframe-memory-bound-pattern-0123456789"
    hpack = (pattern * ((4 * 1024 * 1024) // len(pattern) + 1))[:4 * 1024 * 1024]
    return build_header_sequence(
        hpack,
        input_body_limit=32768,
        end_stream=True,
        padded=True,
        pad_length=13,
        priority=True,
    )


def test_large_block_round_trips(large_sequence):
    # Reconstruct the original 4 MiB HPACK stream from the reframed output.
    pattern = b"hyperframe-header-reframe-memory-bound-pattern-0123456789"
    expected = (pattern * ((4 * 1024 * 1024) // len(pattern) + 1))[:4 * 1024 * 1024]

    parsed = consume_reframed(large_sequence, 16384)
    assert reassemble_hpack(parsed) == expected
    assert all(length <= 16384 for _, length in parsed)
    assert len(parsed) > 200


def test_conversion_peak_allocation_below_256kiB(large_sequence):
    gc.collect()
    tracemalloc.start(25)
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        reframer = HeaderBlockReframer(large_sequence, 16384)

        frame_count = 0
        for wire_frame in reframer:
            # The receiver consumes frame by frame and does not retain frames.
            assert len(wire_frame) <= 9 + 16384
            frame_count += 1

        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert frame_count > 200
    # Only allocations made by the conversion after the resident input was
    # built are measured; the 4 MiB input buffer is not counted.
    assert peak - baseline < 256 * 1024


def test_peak_allocation_does_not_grow_with_block_size():
    def peak_for(total: int) -> int:
        pattern = b"abcdefghijklmnopqrstuvwxyz0123456789"
        hpack = (pattern * (total // len(pattern) + 1))[:total]
        sequence = build_header_sequence(
            hpack, input_body_limit=32768, padded=True, pad_length=13, priority=True,
        )
        gc.collect()
        tracemalloc.start(25)
        try:
            baseline, _ = tracemalloc.get_traced_memory()
            for _wire in reframe_header_block(sequence, 16384):
                pass
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return peak - baseline

    peak_256k = peak_for(256 * 1024)
    peak_4m = peak_for(4 * 1024 * 1024)
    # Per-frame buffers dominate; the retained cursor state is O(1) in the
    # number of input frames, so the 4 MiB peak stays within a small multiple
    # of the 256 KiB peak and far below the 256 KiB budget.
    assert peak_4m < 256 * 1024
    assert peak_4m < peak_256k * 3 + 64 * 1024
