"""
Tests for the pausable/resumable raw extension-frame forwarder.

The contract under test:

* the relayed output is byte-for-byte identical to the original wire frame,
  including the nine-byte header, flag byte and any reserved stream-id bit;
* every step returns cumulative consumed-input / accepted-output counters and
  the current wait direction;
* at most 4 KiB of undelivered bytes are staged and a stalled writer never
  causes further reads or buffer growth;
* successor frames are never read ahead of the current frame's end;
* truncation and permanent endpoint errors are sticky failed terminal states;
* the existing complete-frame parse/serialize behaviour is untouched.
"""
from __future__ import annotations

import errno
import io
import struct

import pytest

import hyperframe.frame as frame_module
from hyperframe import ExtensionFrameForwarder as TopLevelForwarder
from hyperframe.exceptions import FrameForwardingError, InvalidFrameError, TruncatedFrameError
from hyperframe.forwarder import ExtensionFrameForwarder as ShimForwarder
from hyperframe.forwarding import (
    MAX_PENDING_BYTES,
    ExtensionFrameForwarder,
    ForwardProgress,
    ForwardState,
    FrameStreamRelay,
    WaitDirection,
    _chunk_reader_from_iterator,
    iter_extension_frame_progress,
    run_extension_frame_forwarding,
)


# ---------------------------------------------------------------------------
# Wire builders and scripted endpoints
# ---------------------------------------------------------------------------


def build_extension_wire(
    body: bytes = b"",
    frame_type: int = 0x7F,
    stream_id: int = 1,
    flags: int = 0x00,
    *,
    reserved_bit: bool = False,
) -> bytes:
    """Build a raw HTTP/2 frame with a 24-bit length and arbitrary type."""
    length = len(body)
    wire_stream_id = stream_id | (0x80000000 if reserved_bit else 0)
    return struct.pack(
        ">HBBBL",
        (length >> 8) & 0xFFFF,
        length & 0xFF,
        frame_type,
        flags,
        wire_stream_id,
    ) + body


class BufferReader:
    """A size-honouring byte-buffer reader (file/socket-like ``read``)."""

    def __init__(self, data: bytes = b"", *, block_times: int = 0) -> None:
        self.data = data
        self.pos = 0
        self.read_sizes: list[int] = []
        self.read_calls = 0
        self.block_times = block_times

    def read(self, size: int) -> bytes | None:
        self.read_calls += 1
        self.read_sizes.append(size)
        if self.block_times > 0:
            self.block_times -= 1
            return None
        chunk = self.data[self.pos : self.pos + size]
        self.pos += len(chunk)
        return chunk


class ChunkReader:
    """Reader that returns one scripted chunk per ``read`` call (size ignored)."""

    def __init__(self, chunks: list[bytes | None | BaseException]) -> None:
        self._chunks = list(chunks)
        self.read_calls = 0

    def read(self, size: int) -> bytes | None:  # noqa: ARG002
        self.read_calls += 1
        if not self._chunks:
            return b""
        outcome = self._chunks.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class CollectingWriter:
    """Writer that records accepted bytes and can simulate partial/blocked I/O."""

    def __init__(
        self,
        *,
        accept_per_call: int | None = None,
        block: bool = False,
        error: BaseException | None = None,
        transient_times: int = 0,
        overreport: int | None = None,
    ) -> None:
        self.buffer = bytearray()
        self.write_calls = 0
        self.accept_per_call = accept_per_call
        self.block = block
        self.error = error
        self.transient_times = transient_times
        self.overreport = overreport

    def write(self, data: memoryview | bytes) -> int:
        self.write_calls += 1
        if self.error is not None:
            raise self.error
        if self.transient_times > 0:
            self.transient_times -= 1
            raise BlockingIOError("resource temporarily unavailable")
        if self.block:
            return 0
        if self.overreport is not None:
            return self.overreport
        view = memoryview(data)
        if self.accept_per_call is None:
            accepted = len(view)
        else:
            accepted = min(len(view), self.accept_per_call)
        self.buffer.extend(view[:accepted])
        return accepted


class SocketLike:
    """Minimal socket-like endpoint using ``recv``/``send``."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0
        self.sent = bytearray()

    def recv(self, size: int) -> bytes:
        chunk = self._data[self._pos : self._pos + size]
        self._pos += len(chunk)
        return chunk

    def send(self, data: bytes) -> int:
        self.sent.extend(data)
        return len(data)


def drive_to_terminal(forwarder: ExtensionFrameForwarder, *, max_steps: int = 100_000) -> list[ForwardProgress]:
    snapshots: list[ForwardProgress] = []
    for _ in range(max_steps):
        if forwarder.done:
            break
        snapshots.append(forwarder.step())
    assert forwarder.done, "forwarder did not reach a terminal state"
    snapshots.append(forwarder.progress())
    return snapshots


# ---------------------------------------------------------------------------
# Happy path and byte identity
# ---------------------------------------------------------------------------


class TestForwardingHappyPath:
    def test_small_unknown_frame_is_forwarded_byte_for_byte(self):
        wire = build_extension_wire(b"hello world!", frame_type=0xFF, flags=0x09, stream_id=1)
        reader = BufferReader(wire)
        writer = CollectingWriter()

        forwarder = ExtensionFrameForwarder(reader, writer)
        snapshots = drive_to_terminal(forwarder)

        assert forwarder.completed
        assert forwarder.state is ForwardState.COMPLETED
        assert bytes(writer.buffer) == wire
        assert forwarder.consumed_input_bytes == len(wire)
        assert forwarder.accepted_output_bytes == len(wire)
        assert forwarder.frame_type == 0xFF
        assert forwarder.flag_byte == 0x09
        assert forwarder.stream_id == 1
        assert forwarder.frame_length == 12
        assert forwarder.frame_total_bytes == len(wire)
        assert forwarder.is_extension_frame is True
        assert snapshots[-1].wait_direction is None
        assert snapshots[-1].state is ForwardState.COMPLETED

    def test_raw_header_preserves_reserved_bit_and_odd_flags(self):
        # Re-serializing through ExtensionFrame would mask 0x80000000; the
        # raw relay must emit the original bytes unchanged.
        body = bytes(range(256))
        wire = build_extension_wire(body, frame_type=0x1F, flags=0xFF, stream_id=0x7FFFFFFE, reserved_bit=True)
        writer = CollectingWriter()

        forwarder = ExtensionFrameForwarder(BufferReader(wire), writer)
        drive_to_terminal(forwarder)

        assert bytes(writer.buffer) == wire
        assert writer.buffer[:9] == wire[:9]
        assert forwarder.stream_id == 0x7FFFFFFE  # parsed metadata masks the bit
        # Stream identifier occupies header bytes 5..8; the reserved bit is set.
        assert wire[5:9] == struct.pack(">L", 0x80000000 | 0x7FFFFFFE)
        assert wire[5] & 0x80

    @pytest.mark.parametrize("body", [b"", b"x", b"\x00" * 255, bytes(range(256))])
    def test_various_body_sizes_round_trip(self, body):
        wire = build_extension_wire(body, frame_type=0x0A + 0x50, stream_id=3)
        writer = CollectingWriter()
        forwarder = ExtensionFrameForwarder(BufferReader(wire), writer)
        drive_to_terminal(forwarder)
        assert bytes(writer.buffer) == wire

    def test_callable_endpoints_are_supported(self):
        wire = build_extension_wire(b"callable endpoints", frame_type=0x7E)
        source = {"data": wire, "pos": 0}

        def reader(size: int) -> bytes:
            chunk = source["data"][source["pos"] : source["pos"] + size]
            source["pos"] += len(chunk)
            return chunk

        sent = bytearray()

        def writer(data: bytes) -> None:
            sent.extend(data)  # returning None means "accepted all"

        forwarder = ExtensionFrameForwarder(reader, writer)
        drive_to_terminal(forwarder)
        assert bytes(sent) == wire
        assert forwarder.accepted_output_bytes == len(wire)

    def test_bytesio_and_socket_like_endpoints(self):
        wire = build_extension_wire(b"file-like endpoints", frame_type=0x2B)

        file_writer = io.BytesIO()
        forwarder = ExtensionFrameForwarder(io.BytesIO(wire), file_writer)
        drive_to_terminal(forwarder)
        assert file_writer.getvalue() == wire

        sink = SocketLike(b"")
        forwarder2 = ExtensionFrameForwarder(SocketLike(wire), sink)
        drive_to_terminal(forwarder2)
        assert bytes(sink.sent) == wire

    def test_iterator_reader_and_bytearray_writer(self):
        wire = build_extension_wire(b"iterator chunks", frame_type=0x33)
        chunks = [wire[:1], wire[1:9], wire[9:20], wire[20:]]
        writer_sink = bytearray()
        forwarder = ExtensionFrameForwarder(iter(chunks), writer_sink)
        drive_to_terminal(forwarder)
        assert bytes(writer_sink) == wire

    def test_one_byte_chunks_everywhere(self):
        wire = build_extension_wire(b"a" * 500, frame_type=0x44)

        class OneByteReader:
            def __init__(self, data: bytes) -> None:
                self.data = data
                self.pos = 0
                self.calls = 0

            def read(self, size: int) -> bytes:  # noqa: ARG002
                self.calls += 1
                chunk = self.data[self.pos : self.pos + 1]
                self.pos += len(chunk)
                return chunk

        reader = OneByteReader(wire)
        writer = CollectingWriter(accept_per_call=1)
        forwarder = ExtensionFrameForwarder(reader, writer)
        drive_to_terminal(forwarder)
        assert bytes(writer.buffer) == wire
        assert reader.pos == len(wire)
        assert reader.calls == len(wire)
        assert forwarder.consumed_input_bytes == len(wire)
        assert forwarder.accepted_output_bytes == len(wire)


# ---------------------------------------------------------------------------
# Wait directions and partial progress
# ---------------------------------------------------------------------------


class TestWaitDirections:
    def test_reader_unavailable_returns_wait_read(self):
        wire = build_extension_wire(b"pending input", frame_type=0x55)
        reader = BufferReader(wire, block_times=1)
        writer = CollectingWriter()
        forwarder = ExtensionFrameForwarder(reader, writer)

        progress = forwarder.step()
        assert progress.wait_direction is WaitDirection.READ
        assert progress.wait_direction == "read"
        assert progress.waiting_for_read is True
        assert progress.waiting_for_write is False
        assert progress.consumed_input_bytes == 0
        assert progress.accepted_output_bytes == 0
        assert forwarder.wait_direction is WaitDirection.READ
        assert forwarder.state is ForwardState.WAITING_READ

        snapshots = drive_to_terminal(forwarder)
        assert bytes(writer.buffer) == wire
        assert snapshots[-1].state is ForwardState.COMPLETED

    def test_reader_transient_blocking_error_is_wait_read(self):
        wire = build_extension_wire(b"eagain reader", frame_type=0x56)
        reader = ChunkReader([BlockingIOError(), wire[:9], wire[9:]])
        writer = CollectingWriter()
        forwarder = ExtensionFrameForwarder(reader, writer)

        first = forwarder.step()
        assert first.wait_direction is WaitDirection.READ
        assert forwarder.failed is False

        drive_to_terminal(forwarder)
        assert bytes(writer.buffer) == wire

    def test_writer_returns_zero_returns_wait_write(self):
        wire = build_extension_wire(b"downstream full", frame_type=0x66)
        reader = BufferReader(wire)
        writer = CollectingWriter(block=True)
        forwarder = ExtensionFrameForwarder(reader, writer)

        progress = forwarder.step()
        assert progress.wait_direction is WaitDirection.WRITE
        assert progress.wait_direction == "write"
        assert progress.waiting_for_write is True
        assert progress.consumed_input_bytes == 9  # header was read
        assert progress.accepted_output_bytes == 0
        assert forwarder.pending_bytes == 9

        writer.block = False
        drive_to_terminal(forwarder)
        assert bytes(writer.buffer) == wire
        assert forwarder.accepted_output_bytes == len(wire)

    def test_writer_partial_accept_reports_cumulative_counters(self):
        body = b"0123456789" * 10  # 100 bytes -> 109 total
        wire = build_extension_wire(body, frame_type=0x67)
        writer = CollectingWriter(accept_per_call=7)
        forwarder = ExtensionFrameForwarder(BufferReader(wire), writer)

        seen: list[ForwardProgress] = []
        while not forwarder.done:
            progress = forwarder.step()
            seen.append(progress)
            assert progress.accepted_output_bytes <= progress.consumed_input_bytes
            if progress.wait_direction is WaitDirection.WRITE:
                assert progress.waiting_for_write

        assert forwarder.completed
        assert bytes(writer.buffer) == wire
        assert forwarder.consumed_input_bytes == len(wire)
        assert forwarder.accepted_output_bytes == len(wire)

        # Counters are cumulative and never decrease across returns.
        consumed_series = [p.consumed_input_bytes for p in seen] + [forwarder.consumed_input_bytes]
        accepted_series = [p.accepted_output_bytes for p in seen] + [forwarder.accepted_output_bytes]
        assert consumed_series == sorted(consumed_series)
        assert accepted_series == sorted(accepted_series)
        assert any(p.wait_direction is WaitDirection.WRITE for p in seen)

    def test_writer_transient_error_is_wait_write(self):
        wire = build_extension_wire(b"want write", frame_type=0x68)
        writer = CollectingWriter(transient_times=2)
        forwarder = ExtensionFrameForwarder(BufferReader(wire), writer)

        first = forwarder.step()
        assert first.wait_direction is WaitDirection.WRITE
        assert forwarder.failed is False

        drive_to_terminal(forwarder)
        assert bytes(writer.buffer) == wire

    def test_custom_wouldblock_exception_name_is_transient(self):
        class WouldBlockError(OSError):
            pass

        wire = build_extension_wire(b"named error", frame_type=0x69)
        reader = ChunkReader([WouldBlockError(), wire])
        writer = CollectingWriter()
        forwarder = ExtensionFrameForwarder(reader, writer)
        assert forwarder.step().wait_direction is WaitDirection.READ
        drive_to_terminal(forwarder)
        assert bytes(writer.buffer) == wire

    def test_progress_snapshot_tuple_protocol_and_aliases(self):
        wire = build_extension_wire(b"tuple protocol", frame_type=0x70)
        forwarder = ExtensionFrameForwarder(BufferReader(wire), CollectingWriter(block=True))
        progress = forwarder.step()

        consumed, accepted, direction = progress
        assert (consumed, accepted, direction) == (progress.consumed_input_bytes, progress.accepted_output_bytes, WaitDirection.WRITE)
        assert len(progress) == 3
        assert progress[0] == progress.consumed
        assert progress[1] == progress.written
        assert progress[2] is progress.waiting
        assert progress == (progress.consumed_input_bytes, progress.accepted_output_bytes, WaitDirection.WRITE)
        assert progress == [progress.consumed_input_bytes, progress.accepted_output_bytes, WaitDirection.WRITE]
        assert progress.wait_for is progress.direction is progress.wait_direction
        assert progress.status is ForwardState.WAITING_WRITE
        assert progress.is_failed is False
        assert progress.is_completed is False
        assert "ForwardProgress(" in repr(progress)
        assert hash(progress) == hash(
            (
                progress.consumed_input_bytes,
                progress.accepted_output_bytes,
                progress.wait_direction,
                progress.state,
            )
        )


# ---------------------------------------------------------------------------
# Bounded buffering and no read-ahead
# ---------------------------------------------------------------------------


class TestBoundedBufferAndReadAhead:
    def test_pending_buffer_never_exceeds_4kib_under_slow_writer(self):
        body = b"Z" * 20_000
        wire = build_extension_wire(body, frame_type=0x80)
        writer = CollectingWriter(accept_per_call=137)
        forwarder = ExtensionFrameForwarder(BufferReader(wire), writer)

        high_water = 0
        while not forwarder.done:
            forwarder.step()
            high_water = max(high_water, forwarder.pending_bytes)
            assert len(forwarder.buffer) == forwarder.pending_bytes
            assert len(forwarder.pending) == forwarder.pending_bytes
        assert high_water <= MAX_PENDING_BYTES
        assert forwarder.max_pending_bytes == MAX_PENDING_BYTES
        assert len(forwarder.buffer) == 0
        assert bytes(writer.buffer) == wire

    def test_stalled_writer_never_reads_body_or_grows_buffer(self):
        body = b"Q" * 20_000
        wire = build_extension_wire(body, frame_type=0x81)
        reader = BufferReader(wire)
        writer = CollectingWriter(block=True)
        forwarder = ExtensionFrameForwarder(reader, writer)

        for _ in range(5):
            progress = forwarder.step()
            assert progress.wait_direction is WaitDirection.WRITE
            assert forwarder.pending_bytes <= MAX_PENDING_BYTES

        # Only the nine header bytes were ever requested.
        assert reader.read_calls == 1
        assert reader.read_sizes == [9]
        assert forwarder.consumed_input_bytes == 9
        assert forwarder.pending_bytes == 9

    def test_read_requests_never_exceed_frame_remainder_or_chunk_limit(self):
        body = b"M" * 50_000
        wire = build_extension_wire(body, frame_type=0x82)
        reader = BufferReader(wire)
        writer = CollectingWriter(accept_per_call=1000)
        forwarder = ExtensionFrameForwarder(reader, writer)
        drive_to_terminal(forwarder)

        assert all(size <= MAX_PENDING_BYTES for size in reader.read_sizes)
        # First request is exactly the header size; the final request covers
        # precisely the remaining frame bytes.
        assert reader.read_sizes[0] == 9
        assert reader.pos == len(wire)
        assert bytes(writer.buffer) == wire

    def test_successor_frame_is_not_read_ahead(self):
        first = build_extension_wire(b"first frame body", frame_type=0x90, stream_id=1)
        successor = build_extension_wire(b"second frame body", frame_type=0x91, stream_id=2)
        stream = first + successor
        reader = BufferReader(stream)
        writer = CollectingWriter()
        forwarder = ExtensionFrameForwarder(reader, writer)
        drive_to_terminal(forwarder)

        assert bytes(writer.buffer) == first
        assert reader.pos == len(first)
        assert reader.data[reader.pos :] == successor
        # Every requested size was bounded by the current frame's bytes.
        assert sum(reader.read_sizes) >= len(first)

    def test_over_returning_reader_excess_becomes_next_frame_lookahead(self):
        first_body = b"A" * 100
        second_body = b"B" * 21
        first = build_extension_wire(first_body, frame_type=0x92, stream_id=1)
        second = build_extension_wire(second_body, frame_type=0x93, stream_id=2)
        stream = first + second

        class GreedyReader:
            """Ignores the requested size and returns the whole remainder."""

            def __init__(self, data: bytes) -> None:
                self.data = data

            def read(self, size: int) -> bytes:  # noqa: ARG002
                return self.data

        writer = CollectingWriter()
        forwarder = ExtensionFrameForwarder(GreedyReader(stream), writer)
        drive_to_terminal(forwarder)
        assert bytes(writer.buffer) == first
        assert forwarder.completed

        # Reuse the machine for the successor; lookahead bytes are re-fed.
        forwarder.next_frame()
        drive_to_terminal(forwarder)
        assert bytes(writer.buffer) == stream
        assert forwarder.frame_type == 0x93


# ---------------------------------------------------------------------------
# Failure terminal states
# ---------------------------------------------------------------------------


class TestFailureTerminalState:
    def test_truncated_body_is_queryable_failed_terminal(self):
        wire = build_extension_wire(b"X" * 800, frame_type=0x1F)

        class TruncatingReader:
            def __init__(self) -> None:
                self.pos = 0
                self.read_calls = 0

            def read(self, size: int) -> bytes:
                self.read_calls += 1
                if self.pos >= 100:
                    return b""
                chunk = wire[self.pos : self.pos + min(size, 100 - self.pos)]
                self.pos += len(chunk)
                return chunk

        reader = TruncatingReader()
        writer = CollectingWriter()
        forwarder = ExtensionFrameForwarder(reader, writer)
        drive_to_terminal(forwarder)

        assert forwarder.failed
        assert forwarder.state is ForwardState.FAILED
        assert isinstance(forwarder.error, TruncatedFrameError)
        assert isinstance(forwarder.error, InvalidFrameError)
        assert forwarder.error.expected_bytes == len(wire)
        assert forwarder.error.received_bytes == 100
        assert forwarder.error.frame_type == 0x1F
        assert "Truncated frame" in str(forwarder.error)

        consumed, accepted = forwarder.consumed_input_bytes, forwarder.accepted_output_bytes
        calls_after_failure = reader.read_calls
        writer_calls = writer.write_calls
        for _ in range(5):
            snapshot = forwarder.step()
            assert snapshot.state is ForwardState.FAILED
            assert snapshot.consumed_input_bytes == consumed
            assert snapshot.accepted_output_bytes == accepted
            assert forwarder.consumed_input_bytes == consumed
            assert forwarder.accepted_output_bytes == accepted
        assert reader.read_calls == calls_after_failure
        assert writer.write_calls == writer_calls

    def test_truncated_header_reports_header_phase(self):
        reader = ChunkReader([b"\x00\x00\x00\x7F\x00"])  # only 5 header bytes, then EOF
        forwarder = ExtensionFrameForwarder(reader, CollectingWriter())
        drive_to_terminal(forwarder)

        assert forwarder.failed
        assert isinstance(forwarder.error, TruncatedFrameError)
        assert forwarder.error.phase == "header"
        assert forwarder.error.expected_bytes == 9
        assert forwarder.error.received_bytes == 5

    def test_permanent_reader_error_is_terminal_and_stored(self):
        error = OSError("connection reset by peer")
        reader = ChunkReader([error])
        writer = CollectingWriter()
        forwarder = ExtensionFrameForwarder(reader, writer)

        snapshot = forwarder.step()
        assert forwarder.failed
        assert snapshot.state is ForwardState.FAILED
        assert forwarder.error is error
        assert snapshot.error is error

        consumed = forwarder.consumed_input_bytes
        assert forwarder.step().consumed_input_bytes == consumed
        assert reader.read_calls == 1  # no further read attempts

    def test_permanent_writer_error_is_terminal_and_stored(self):
        wire = build_extension_wire(b"Y" * 40, frame_type=0x21)
        error = RuntimeError("disk on fire")
        writer = CollectingWriter(error=error)
        reader = BufferReader(wire)
        forwarder = ExtensionFrameForwarder(reader, writer)

        # First step reads the header and the writer raises while writing it.
        snapshot = forwarder.step()
        assert forwarder.failed
        assert snapshot.state is ForwardState.FAILED
        assert forwarder.error is error
        accepted = forwarder.accepted_output_bytes
        write_calls = writer.write_calls

        forwarder.step()
        assert writer.write_calls == write_calls
        assert forwarder.accepted_output_bytes == accepted

    def test_negative_writer_count_is_failure(self):
        wire = build_extension_wire(b"negative", frame_type=0x22)
        writer = CollectingWriter(overreport=-1)
        forwarder = ExtensionFrameForwarder(BufferReader(wire), writer)
        drive_to_terminal(forwarder)
        assert forwarder.failed
        assert isinstance(forwarder.error, FrameForwardingError)

    def test_overreporting_writer_count_is_clamped(self):
        wire = build_extension_wire(b"overreport", frame_type=0x23)
        writer = CollectingWriter(overreport=10**9)
        forwarder = ExtensionFrameForwarder(BufferReader(wire), writer)
        drive_to_terminal(forwarder)
        assert forwarder.completed
        assert forwarder.accepted_output_bytes == len(wire)

    def test_failed_snapshot_equality_and_aliases(self):
        forwarder = ExtensionFrameForwarder(ChunkReader([OSError("boom")]), CollectingWriter())
        forwarder.step()
        snapshot = forwarder.progress()
        assert snapshot.failed is True
        assert snapshot.is_terminal is True
        assert snapshot.failure is snapshot.error is forwarder.error
        assert snapshot == forwarder.progress()


# ---------------------------------------------------------------------------
# Construction validation and naming compatibility
# ---------------------------------------------------------------------------


class TestConstructionAndAliases:
    def test_reader_and_writer_are_required(self):
        with pytest.raises(TypeError):
            ExtensionFrameForwarder()  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            ExtensionFrameForwarder(123, CollectingWriter())  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ExtensionFrameForwarder(BufferReader(b""), 123)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_pending_bytes": 8},
            {"max_pending_bytes": 0},
            {"max_pending_bytes": True},
            {"read_chunk_size": 0},
            {"read_chunk_size": -3},
            {"read_chunk_size": "1024"},
        ],
    )
    def test_invalid_sizing_arguments_raise_value_error(self, kwargs):
        with pytest.raises(ValueError):
            ExtensionFrameForwarder(BufferReader(b""), CollectingWriter(), **kwargs)

    def test_unknown_keyword_argument_raises_type_error(self):
        with pytest.raises(TypeError, match="Unexpected keyword"):
            ExtensionFrameForwarder(BufferReader(b""), CollectingWriter(), bogus=1)

    def test_alternative_keyword_names(self):
        wire = build_extension_wire(b"kw aliases", frame_type=0x31)
        reader = BufferReader(wire)
        writer = CollectingWriter()
        forwarder = ExtensionFrameForwarder(
            read=reader.read,
            write=writer.write,
            chunk_size=1024,
        )
        drive_to_terminal(forwarder)
        assert bytes(writer.buffer) == wire

        writer2 = CollectingWriter()
        forwarder2 = ExtensionFrameForwarder(
            source=BufferReader(wire),
            sink=writer2,
            buffer_size=2048,
        )
        drive_to_terminal(forwarder2)
        assert bytes(writer2.buffer) == wire

    def test_module_and_package_import_paths(self):
        assert TopLevelForwarder is ExtensionFrameForwarder
        assert ShimForwarder is ExtensionFrameForwarder
        assert frame_module.ExtensionFrameForwarder is ExtensionFrameForwarder
        assert frame_module.__getattr__("WaitDirection") is WaitDirection
        # Thin re-export shims under alternative module names.
        from hyperframe import relay as relay_shim
        from hyperframe import streaming as streaming_shim

        assert streaming_shim.ExtensionFrameForwarder is ExtensionFrameForwarder
        assert relay_shim.ExtensionFrameForwarder is ExtensionFrameForwarder
        assert streaming_shim.__all__ == __import__(
            "hyperframe.forwarding", fromlist=["__all__"]
        ).__all__
        with pytest.raises(AttributeError):
            frame_module.__getattr__("definitely_not_a_forwarding_name")

    @pytest.mark.parametrize(
        "alias_name",
        [
            "UnknownExtensionFrameForwarder",
            "StreamingExtensionFrameForwarder",
            "StreamingFrameForwarder",
            "ExtensionFrameStreamForwarder",
            "UnknownFrameForwarder",
            "RawExtensionFrameForwarder",
            "PausableExtensionFrameForwarder",
            "ExtensionFrameForwarding",
            "FrameForwarder",
            "Forwarder",
            "ExtensionFrameRelay",
            "ExtensionFrameStream",
            "ForwardExtensionFrame",
        ],
    )
    def test_class_aliases_are_the_same_state_machine(self, alias_name):
        from hyperframe import forwarding as forwarding_module

        assert getattr(forwarding_module, alias_name) is ExtensionFrameForwarder

    @pytest.mark.parametrize("method_name", ["advance", "pump", "process", "tick", "iterate", "transfer", "forward", "resume", "continue_", "poll", "update", "drive", "run_once", "pump_once"])
    def test_step_method_aliases_call_the_same_pump(self, method_name):
        wire = build_extension_wire(b"method alias", frame_type=0x32)
        forwarder = ExtensionFrameForwarder(BufferReader(wire), CollectingWriter())
        result = getattr(forwarder, method_name)()
        assert isinstance(result, ForwardProgress)
        drive_to_terminal(forwarder)
        assert forwarder.completed

    def test_next_frame_only_after_completion(self):
        forwarder = ExtensionFrameForwarder(BufferReader(b""), CollectingWriter())
        with pytest.raises(FrameForwardingError):
            forwarder.next_frame()

    def test_repr_is_informative(self):
        forwarder = ExtensionFrameForwarder(BufferReader(b""), CollectingWriter())
        assert "ExtensionFrameForwarder" in repr(forwarder)
        assert "state=" in repr(forwarder)


# ---------------------------------------------------------------------------
# Convenience drivers and the multi-frame relay
# ---------------------------------------------------------------------------


class TestDriversAndRelay:
    def test_run_helper_drives_to_completion(self):
        wire = build_extension_wire(b"run helper", frame_type=0x41)
        writer = CollectingWriter()
        forwarder = run_extension_frame_forwarding(BufferReader(wire), writer)
        assert isinstance(forwarder, ExtensionFrameForwarder)
        assert forwarder.completed
        assert bytes(writer.buffer) == wire

    def test_iter_progress_yields_snapshots(self):
        wire = build_extension_wire(b"iter progress", frame_type=0x42)
        snapshots = list(iter_extension_frame_progress(BufferReader(wire), CollectingWriter()))
        assert snapshots[-1].state is ForwardState.COMPLETED
        assert snapshots[-1].consumed_input_bytes == len(wire)

        forwarder = ExtensionFrameForwarder(BufferReader(wire), CollectingWriter())
        as_iterable = list(forwarder)
        assert as_iterable[-1].state is ForwardState.COMPLETED

    def test_run_returns_immediately_when_blocked_without_progress(self):
        # A reader that stays unavailable: every read returns None.
        forwarder = ExtensionFrameForwarder(lambda _size: None, CollectingWriter())
        snapshot = forwarder.run()
        assert snapshot.wait_direction is WaitDirection.READ
        assert forwarder.state is ForwardState.WAITING_READ

    def test_run_max_iterations_cap(self):
        wire = build_extension_wire(b"cap me " * 50, frame_type=0x43)
        forwarder = ExtensionFrameForwarder(BufferReader(wire), CollectingWriter())
        snapshot = forwarder.run(max_iterations=1)
        assert not forwarder.done
        assert snapshot.state in (ForwardState.WAITING_READ, ForwardState.WAITING_WRITE, ForwardState.RUNNING)

    def test_stream_relay_forwards_sequence_of_frames(self):
        wire1 = build_extension_wire(b"frame one", frame_type=0x50, stream_id=1)
        wire2 = build_extension_wire(b"frame two with more body", frame_type=0x51, stream_id=2, flags=0x04)
        writer = CollectingWriter()
        relay = FrameStreamRelay(BufferReader(wire1 + wire2), writer)

        completed_snapshots: list[ForwardProgress] = []
        steps = 0
        while relay.frames_completed < 2 and not relay.failed and steps < 10_000:
            snapshot = relay.step()
            steps += 1
            if snapshot.state is ForwardState.COMPLETED:
                completed_snapshots.append(snapshot)

        assert relay.frames_completed == 2
        assert not relay.failed
        assert bytes(writer.buffer) == wire1 + wire2
        assert relay.total_consumed_input_bytes == len(wire1) + len(wire2)
        assert relay.total_accepted_output_bytes == len(wire1) + len(wire2)
        assert relay.current.completed
        # Per-frame proxy surface matches the current forwarder.
        assert relay.state is ForwardState.COMPLETED
        assert relay.done is True
        assert relay.wait_direction is None
        assert relay.consumed_input_bytes == len(wire2)
        assert relay.accepted_output_bytes == len(wire2)
        assert relay.progress().state is ForwardState.COMPLETED
        # The first frame's completion snapshot reported exactly its bytes.
        assert any(p.consumed_input_bytes == len(wire1) and p.state is ForwardState.COMPLETED for p in completed_snapshots)

        # Explicit rollover onto the exhausted stream ends in a truncation
        # terminal state (no third frame bytes remain).
        relay.next_frame()
        assert relay.current.frame_number == 3
        relay.step()
        assert relay.failed
        assert isinstance(relay.error, TruncatedFrameError)

    def test_stream_relay_propagates_failure(self):
        class Truncating:
            def read(self, size: int) -> bytes:  # noqa: ARG002
                return b""

        relay = FrameStreamRelay(Truncating(), CollectingWriter())
        for _ in range(10):
            relay.step()
            if relay.failed:
                break
        assert relay.failed
        assert isinstance(relay.error, TruncatedFrameError)
        # Further relay steps keep returning the failed snapshot.
        before = relay.step()
        after = relay.step()
        assert before == after


# ---------------------------------------------------------------------------
# Existing parsing/serialization behaviour is preserved
# ---------------------------------------------------------------------------


class TestExistingBehaviourPreserved:
    def test_extension_frame_parse_serialize_still_round_trips(self):
        wire = build_extension_wire(b"legacy path", frame_type=0xFF, flags=0x01)
        frame, length = frame_module.Frame.parse_frame_header(memoryview(wire[:9]))
        assert isinstance(frame, frame_module.ExtensionFrame)
        assert length == len(b"legacy path")
        frame.parse_body(memoryview(wire[9 : 9 + length]))
        assert frame.body == b"legacy path"
        assert frame.serialize() == wire

    def test_known_frames_still_parse(self):
        # A SETTINGS frame produced by the existing serializer.
        settings = frame_module.SettingsFrame(settings={frame_module.SettingsFrame.HEADER_TABLE_SIZE: 4096})
        wire = settings.serialize()
        parsed, length = frame_module.Frame.parse_frame_header(memoryview(wire[:9]))
        parsed.parse_body(memoryview(wire[9 : 9 + length]))
        assert isinstance(parsed, frame_module.SettingsFrame)
        assert parsed.settings == {1: 4096}


# ---------------------------------------------------------------------------
# Alias surface and remaining branch coverage
# ---------------------------------------------------------------------------


class MemoryViewReader:
    """Reader returning memoryview chunks (exercises the memoryview branch)."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def read(self, size: int) -> memoryview:
        chunk = memoryview(self.data)[self.pos : self.pos + size]
        self.pos += len(chunk)
        return chunk


class TestAliasSurfaceAndBranches:
    def test_enum_stringification_and_spelling_aliases(self):
        assert str(WaitDirection.READ) == "read"
        assert str(WaitDirection.WRITE) == "write"
        assert str(ForwardState.PENDING) == "pending"
        assert str(ForwardState.COMPLETED) == "completed"
        assert WaitDirection.WAITING_READ is WaitDirection.READ
        assert WaitDirection.WAITING_WRITE is WaitDirection.WRITE

    def test_progress_all_alias_properties_and_equality_edges(self):
        wire = build_extension_wire(b"aliases", frame_type=0x5C)
        progress = ExtensionFrameForwarder(BufferReader(wire), CollectingWriter(block=True)).step()

        assert progress.consumed_bytes == progress.bytes_consumed == progress.input_consumed == progress.consumed_input_bytes
        assert (
            progress.written_bytes
            == progress.bytes_written
            == progress.output_accepted
            == progress.accepted
            == progress.accepted_bytes
            == progress.sent_bytes
            == progress.accepted_output_bytes
        )
        assert progress.wait is progress.wait_for is progress.waiting is progress.direction is progress.wait_direction
        assert progress.completed is progress.is_complete is progress.is_completed is False
        assert progress.failed is progress.is_failed is False
        assert progress.failure is progress.exception is progress.error is None
        assert progress.status is progress.state
        assert (progress == object()) is False
        assert (progress == 42) is False
        assert progress != (0, 0, WaitDirection.READ)
        assert progress != object()

        done = ExtensionFrameForwarder(BufferReader(wire), CollectingWriter())
        drive_to_terminal(done)
        snapshot = done.progress()
        assert snapshot.completed is snapshot.is_complete is snapshot.is_completed is True
        assert snapshot.failed is snapshot.is_failed is False
        assert snapshot.is_terminal is True
        assert done.snapshot() == done.progress()

    def test_forwarder_all_alias_properties_after_completion(self):
        wire = build_extension_wire(b"forwarder aliases", frame_type=0x5D)
        forwarder = ExtensionFrameForwarder(BufferReader(wire), CollectingWriter())
        drive_to_terminal(forwarder)

        assert forwarder.consumed == forwarder.bytes_consumed == forwarder.consumed_input_bytes == len(wire)
        assert (
            forwarder.written
            == forwarder.bytes_written
            == forwarder.accepted
            == forwarder.accepted_output_bytes
            == len(wire)
        )
        assert forwarder.pending_bytes == forwarder.buffered_bytes == forwarder.buffer_size_now == 0
        assert forwarder.waiting is forwarder.wait_direction is None
        assert forwarder.status is forwarder.state is ForwardState.COMPLETED
        assert forwarder.completed is forwarder.is_completed is True
        assert forwarder.done is forwarder.finished is True
        assert forwarder.failed is forwarder.is_failed is False
        assert forwarder.failure is forwarder.exception is forwarder.error is None
        assert forwarder.frame_number == 1

    def test_forwarder_failure_alias_properties(self):
        error = OSError("permanent")
        forwarder = ExtensionFrameForwarder(ChunkReader([error]), CollectingWriter())
        forwarder.step()
        assert forwarder.failed is forwarder.is_failed is True
        assert forwarder.failure is forwarder.exception is forwarder.error is error

    @pytest.mark.parametrize(
        "frame",
        [
            frame_module.SettingsFrame(0, flags=["ACK"]),
            frame_module.DataFrame(1, data=b"abc", flags=["END_STREAM"]),
        ],
    )
    def test_known_frame_types_relay_raw_and_reconstruct_flag_byte(self, frame):
        wire = frame.serialize()
        writer = CollectingWriter()
        forwarder = ExtensionFrameForwarder(BufferReader(wire), writer)
        drive_to_terminal(forwarder)
        assert forwarder.completed
        assert forwarder.is_extension_frame is False
        assert bytes(writer.buffer) == wire
        # Header layout: length[0:3], type at 3, flags at 4.
        assert forwarder.frame_type == wire[3]
        assert forwarder.flag_byte == wire[4]

    def test_memoryview_reader_is_supported(self):
        wire = build_extension_wire(b"memoryview reader", frame_type=0x5E)
        writer = CollectingWriter()
        forwarder = ExtensionFrameForwarder(MemoryViewReader(wire), writer)
        drive_to_terminal(forwarder)
        assert bytes(writer.buffer) == wire

    def test_eagain_errno_is_classified_transient(self):
        # A plain OSError carrying EAGAIN without being a BlockingIOError
        # (e.g. a wrapped/custom endpoint error) must still count as transient.
        error = OSError("would block")
        error.errno = errno.EAGAIN
        wire = build_extension_wire(b"eagain errno", frame_type=0x5F)
        reader = ChunkReader([error, wire])
        writer = CollectingWriter()
        forwarder = ExtensionFrameForwarder(reader, writer)
        assert forwarder.step().wait_direction is WaitDirection.READ
        drive_to_terminal(forwarder)
        assert bytes(writer.buffer) == wire

    def test_empty_iterator_adapter_returns_eof(self):
        assert _chunk_reader_from_iterator(iter([]))(9) == b""

    def test_plain_list_of_chunks_uses_iterable_adapter(self):
        wire = build_extension_wire(b"list chunks", frame_type=0x60)
        reader = [wire[:7], wire[7:]]
        writer = CollectingWriter()
        forwarder = ExtensionFrameForwarder(reader, writer)
        drive_to_terminal(forwarder)
        assert bytes(writer.buffer) == wire

    def test_writer_endpoint_is_required(self):
        with pytest.raises(TypeError):
            ExtensionFrameForwarder(BufferReader(b""), None)

    def test_relay_completed_property_and_run_delegation(self):
        wire = build_extension_wire(b"relay run", frame_type=0x61)
        relay = FrameStreamRelay(BufferReader(wire), CollectingWriter())
        steps = 0
        while not relay.failed and not relay.completed and steps < 10_000:
            relay.step()
            steps += 1
        assert relay.completed is True
        snapshot = relay.run()
        assert snapshot.state is ForwardState.COMPLETED

    def test_next_frame_increments_frame_number_with_compliant_reader(self):
        wire1 = build_extension_wire(b"one", frame_type=0x5A, stream_id=1)
        wire2 = build_extension_wire(b"two", frame_type=0x5B, stream_id=2)
        reader = BufferReader(wire1 + wire2)
        writer = CollectingWriter()
        forwarder = ExtensionFrameForwarder(reader, writer)

        drive_to_terminal(forwarder)
        assert forwarder.frame_number == 1
        assert reader.pos == len(wire1)

        forwarder.next_frame()
        assert forwarder.frame_number == 2
        drive_to_terminal(forwarder)

        assert bytes(writer.buffer) == wire1 + wire2
        assert forwarder.frame_type == 0x5B
        assert forwarder.stream_id == 2
