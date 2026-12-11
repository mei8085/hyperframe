"""
Header block re-framing for HTTP/2.

An HTTP/2 proxy may receive a header block (a ``HEADERS`` or
``PUSH_PROMISE`` frame followed by zero or more ``CONTINUATION`` frames)
from a peer that advertised a large ``SETTINGS_MAX_FRAME_SIZE`` and have
to forward the *same* encoded header block to a peer whose frame body limit
is smaller.  :func:`reframe_header_block` walks the already-resident wire
sequence, validates that it contains exactly one complete header block, and
emits new wire frames whose bodies never exceed the target limit.

The HPACK fragment bytes, the stream identifier, the ``END_STREAM`` meaning
and the first frame's fixed metadata (padding length, priority data or
promised stream identifier) are preserved verbatim.  The ``END_HEADERS``
marker is placed on the last emitted frame only.

The implementation is streaming: the input buffer is only referenced through
:class:`memoryview` slices and output frames are produced one at a time.  The
only retained state besides the input itself is a handful of offsets and the
current output frame, so the new-memory peak is bounded by the output frame
limit and does not grow with the total header block length.

.. versionadded:: 6.2.0
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from .exceptions import InvalidFrameError, InvalidPaddingError

if TYPE_CHECKING:
    from collections.abc import Generator  # pragma: no cover

#: Wire length of every HTTP/2 frame header.
FRAME_HEADER_LENGTH: Final[int] = 9

#: Largest value representable in the 24-bit frame length field (RFC 9113).
FRAME_MAX_ALLOWED_LEN: Final[int] = (2 ** 24) - 1

#: HTTP/2 initial SETTINGS_MAX_FRAME_SIZE (RFC 9113, Section 5.1).
DEFAULT_MAX_FRAME_SIZE: Final[int] = 2 ** 14

#: Frame type bytes involved in a header block sequence.
TYPE_HEADERS: Final[int] = 0x01
TYPE_PUSH_PROMISE: Final[int] = 0x05
TYPE_CONTINUATION: Final[int] = 0x09

#: Flag bits defined on the header-block frame types.
FLAG_END_STREAM: Final[int] = 0x01
FLAG_END_HEADERS: Final[int] = 0x04
FLAG_PADDED: Final[int] = 0x08
FLAG_PRIORITY: Final[int] = 0x20

#: Flag bits that are meaningful on the first frame of each kind.
_HEADERS_FLAG_MASK: Final[int] = (
    FLAG_END_STREAM | FLAG_END_HEADERS | FLAG_PADDED | FLAG_PRIORITY
)
_PUSH_PROMISE_FLAG_MASK: Final[int] = FLAG_END_HEADERS | FLAG_PADDED

#: Pack/unpack the 9-byte frame header: 2 length bytes, 1 length byte,
#: type, flags and the 31-bit stream identifier.  This mirrors
#: :data:`hyperframe.frame._STRUCT_HBBBL`.
_STRUCT_HBBBL: Final[struct.Struct] = struct.Struct(">HBBBL")

#: Input accepted by :func:`reframe_header_block`: a complete concatenated
#: wire sequence of frames residing in memory.
WireInput = bytes | bytearray | memoryview


@dataclass(frozen=True, slots=True)
class _FirstFrameInfo:
    """Validated layout and metadata of the sequence's first frame."""

    frame_type: int
    stream_id: int
    first_flags_base: int
    body_end: int
    padded: bool
    end_headers: bool
    prefix_length: int
    pad_length: int
    hpack_start: int
    hpack_end: int
    prefix: memoryview
    padding: memoryview | None


@dataclass(frozen=True, slots=True)
class _HeaderBlockPlan:
    """Validated description of one complete header block sequence."""

    root: memoryview
    first: _FirstFrameInfo
    max_body: int
    hpack_length: int


class _HpackCursor:
    """
    Cursor over the logical HPACK byte stream.

    The HPACK bytes of a header block are not contiguous on the wire: every
    frame contributes its own header and the first frame additionally carries
    fixed metadata and trailing padding.  This cursor walks those fragment
    ranges on demand using offsets into the resident buffer and returns
    zero-copy :class:`memoryview` pieces.  No fragment content is copied until
    the caller joins the pieces into a new output frame.
    """

    __slots__ = ("_next_frame", "_offset", "_root", "_seg_end", "_seg_start")

    def __init__(self, plan: _HeaderBlockPlan) -> None:
        first = plan.first
        self._root = plan.root
        self._seg_start = first.hpack_start
        self._seg_end = first.hpack_end
        self._offset = first.hpack_start
        self._next_frame = first.body_end

    def _advance_segment(self) -> None:
        """Move to the HPACK body of the next CONTINUATION frame."""
        length, _frame_type, _flags, _stream_id = _read_frame_header(
            self._root, self._next_frame,
        )
        body_start = self._next_frame + FRAME_HEADER_LENGTH
        self._seg_start = body_start
        self._seg_end = body_start + length
        self._offset = body_start
        self._next_frame = self._seg_end

    def read(self, size: int) -> tuple[list[memoryview], int]:
        """Return up to ``size`` logical HPACK bytes as zero-copy pieces."""
        pieces: list[memoryview] = []
        wanted = size

        while wanted > 0:
            if self._offset >= self._seg_end:
                # Current fragment exhausted: cross the next frame boundary,
                # unless the sequence has ended.
                if self._next_frame >= len(self._root):
                    break
                self._advance_segment()

            available = self._seg_end - self._offset
            take = min(wanted, available)
            if take <= 0:  # pragma: no cover - defensive against empty ranges
                break

            pieces.append(self._root[self._offset:self._offset + take])
            self._offset += take
            wanted -= take

        return pieces, size - wanted


def _read_frame_header(root: memoryview, offset: int) -> tuple[int, int, int, int]:
    """
    Parse the 9-byte frame header at ``offset``.

    Returns ``(body_length, type, flags, stream_id)`` with the reserved bit
    of the stream identifier masked off, matching ``Frame.parse_frame_header``.
    """
    if offset + FRAME_HEADER_LENGTH > len(root):
        msg = (
            f"Truncated frame header at offset {offset}: "
            f"need {FRAME_HEADER_LENGTH} bytes, have {len(root) - offset}"
        )
        raise InvalidFrameError(msg)

    try:
        length_high, length_low, frame_type, flags, stream_id = _STRUCT_HBBBL.unpack(
            root[offset:offset + FRAME_HEADER_LENGTH],
        )
    except struct.error as err:  # pragma: no cover - slice is exactly 9 bytes
        msg = "Invalid frame header"
        raise InvalidFrameError(msg) from err

    length = (length_high << 8) + length_low
    return length, frame_type, flags, stream_id & 0x7FFFFFFF


def _coerce_limit(max_frame_size: int) -> int:
    """Validate the target body limit and apply the 24-bit wire ceiling."""
    if isinstance(max_frame_size, bool) or not isinstance(max_frame_size, int):
        msg = "max_frame_size must be an integer number of body bytes"
        raise TypeError(msg)
    if max_frame_size < 0:
        msg = "max_frame_size must be non-negative"
        raise ValueError(msg)
    return min(max_frame_size, FRAME_MAX_ALLOWED_LEN)


def _parse_first_frame(root: memoryview) -> _FirstFrameInfo:
    """Parse and strictly validate the HEADERS/PUSH_PROMISE first frame."""
    total_length = len(root)
    length, frame_type, flags, stream_id = _read_frame_header(root, 0)
    body_start = FRAME_HEADER_LENGTH
    body_end = body_start + length

    if body_end > total_length:
        msg = (
            f"First frame body is truncated: declared {length} bytes, "
            f"only {total_length - body_start} available"
        )
        raise InvalidFrameError(msg)

    if frame_type == TYPE_HEADERS:
        type_name = "HEADERS"
        flag_mask = _HEADERS_FLAG_MASK
        metadata_length = 5 if flags & FLAG_PRIORITY else 0
    elif frame_type == TYPE_PUSH_PROMISE:
        type_name = "PUSH_PROMISE"
        flag_mask = _PUSH_PROMISE_FLAG_MASK
        metadata_length = 4
    else:
        msg = (
            "Header block sequence must start with a HEADERS (0x01) or "
            f"PUSH_PROMISE (0x05) frame, got type 0x{frame_type:02X}"
        )
        raise InvalidFrameError(msg)

    if stream_id == 0:
        msg = f"{type_name} frame must be associated with a non-zero stream"
        raise InvalidFrameError(msg)

    padded = bool(flags & FLAG_PADDED)
    end_headers = bool(flags & FLAG_END_HEADERS)

    # Layout of the first frame body (RFC 9113, Sections 6.2 and 6.6):
    #   [Pad Length: 1]            (only if PADDED)
    #   [Priority: 5]              (HEADERS only, if PRIORITY)
    #   [Promised Stream ID: 4]   (PUSH_PROMISE always)
    #   [Header Block Fragment]
    #   [Padding: Pad Length]
    prefix_length = (1 if padded else 0) + metadata_length

    if length < prefix_length:
        msg = (
            f"{type_name} frame body of {length} bytes is too short for its "
            f"{prefix_length}-byte fixed metadata"
        )
        raise InvalidFrameError(msg)

    pad_length = root[body_start] if padded else 0

    if frame_type == TYPE_PUSH_PROMISE:
        promised_offset = body_start + (1 if padded else 0)
        promised_stream_id = struct.unpack_from(">L", root, promised_offset)[0] & 0x7FFFFFFF
        if promised_stream_id == 0 or promised_stream_id % 2 == 1:
            msg = (
                f"Invalid PUSH_PROMISE promised stream identifier: "
                f"{promised_stream_id}"
            )
            raise InvalidFrameError(msg)

    # The padding region must not overlap the Pad Length byte, the priority /
    # promised-stream metadata or the header block fragment.  The fragment
    # length is ``length - prefix_length - pad_length`` and must be >= 0.
    if prefix_length + pad_length > length:
        msg = (
            f"{type_name} frame has {pad_length} padding bytes overlapping its "
            "fixed metadata or header block fragment "
            f"(body length {length}, fixed metadata {prefix_length})"
        )
        raise InvalidPaddingError(msg)

    hpack_start = body_start + prefix_length
    hpack_end = body_end - pad_length

    prefix_view = root[body_start:hpack_start]
    padding_view: memoryview | None = None
    if padded and pad_length:
        padding_view = root[body_end - pad_length:body_end]

    first_flags_base = flags & flag_mask & ~FLAG_END_HEADERS

    return _FirstFrameInfo(
        frame_type=frame_type,
        stream_id=stream_id,
        first_flags_base=first_flags_base,
        body_end=body_end,
        padded=padded,
        end_headers=end_headers,
        prefix_length=prefix_length,
        pad_length=pad_length,
        hpack_start=hpack_start,
        hpack_end=hpack_end,
        prefix=prefix_view,
        padding=padding_view,
    )


def _validate_continuation_chain(root: memoryview, first: _FirstFrameInfo) -> int:
    """
    Validate the CONTINUATION chain and return the total HPACK byte count.

    The sequence must contain exactly one complete header block: after a
    first frame with END_HEADERS there must be no trailing bytes; otherwise a
    chain of same-stream CONTINUATION frames must end with exactly one
    END_HEADERS frame and consume the whole buffer.
    """
    total_length = len(root)
    hpack_length = first.hpack_end - first.hpack_start
    offset = first.body_end

    if first.end_headers:
        if offset != total_length:
            msg = (
                "Header block already ended with END_HEADERS but the sequence "
                f"contains {total_length - offset} trailing byte(s)"
            )
            raise InvalidFrameError(msg)
        return hpack_length

    while True:
        cont_length, cont_type, cont_flags, cont_stream_id = _read_frame_header(
            root, offset,
        )
        cont_body_start = offset + FRAME_HEADER_LENGTH
        cont_body_end = cont_body_start + cont_length

        if cont_body_end > total_length:
            msg = (
                f"CONTINUATION frame at offset {offset} body is truncated: "
                f"declared {cont_length} bytes"
            )
            raise InvalidFrameError(msg)

        if cont_type != TYPE_CONTINUATION:
            msg = (
                "While reassembling a header block only CONTINUATION "
                f"(0x09) frames may follow, got type 0x{cont_type:02X} "
                f"at offset {offset}"
            )
            raise InvalidFrameError(msg)

        if cont_stream_id != first.stream_id:
            msg = (
                f"CONTINUATION frame stream id {cont_stream_id} does not match "
                f"the first frame stream id {first.stream_id}"
            )
            raise InvalidFrameError(msg)

        hpack_length += cont_length
        offset = cont_body_end

        if cont_flags & FLAG_END_HEADERS:
            if offset != total_length:
                msg = (
                    "END_HEADERS CONTINUATION is the last frame of the header "
                    f"block but {total_length - offset} trailing byte(s) "
                    "remain in the sequence"
                )
                raise InvalidFrameError(msg)
            return hpack_length


def _build_plan(data: WireInput, max_frame_size: int) -> _HeaderBlockPlan:
    """Validate the input sequence and build the reframing plan."""
    if isinstance(data, memoryview):
        root = data
    elif isinstance(data, (bytes, bytearray)):
        root = memoryview(data)
    else:
        msg = "data must be a bytes, bytearray or memoryview containing the wire sequence"
        raise TypeError(msg)

    max_body = _coerce_limit(max_frame_size)
    first = _parse_first_frame(root)
    hpack_length = _validate_continuation_chain(root, first)

    first_overhead = first.prefix_length + first.pad_length
    if first_overhead > max_body:
        msg = (
            f"First frame fixed metadata and padding ({first_overhead} bytes) "
            f"exceed the output frame body limit ({max_body} bytes)"
        )
        raise InvalidFrameError(msg)

    if hpack_length > 0 and max_body < 1:
        msg = "Output frame body limit must be at least 1 byte to carry a non-empty header block fragment"
        raise InvalidFrameError(msg)

    return _HeaderBlockPlan(root=root, first=first, max_body=max_body, hpack_length=hpack_length)


def _pack_wire_frame(
    frame_type: int,
    flags: int,
    stream_id: int,
    pieces: list[memoryview],
) -> bytes:
    """Pack one complete wire frame from zero-copy body pieces."""
    body_length = sum(len(piece) for piece in pieces)

    if body_length > FRAME_MAX_ALLOWED_LEN:  # pragma: no cover - bounded by max_body
        msg = (
            f"Reframed frame body of {body_length} bytes exceeds the 24-bit "
            "frame length limit"
        )
        raise InvalidFrameError(msg)

    header = _STRUCT_HBBBL.pack(
        (body_length >> 8) & 0xFFFF,
        body_length & 0xFF,
        frame_type,
        flags & 0xFF,
        stream_id & 0x7FFFFFFF,
    )
    return b"".join((header, *pieces))


def _emit_reframed(plan: _HeaderBlockPlan) -> Generator[bytes, None, None]:
    """Yield the new wire frames for a validated plan, one frame at a time."""
    first = plan.first
    cursor = _HpackCursor(plan)
    remaining = plan.hpack_length

    # The first output frame keeps the original HEADERS/PUSH_PROMISE type,
    # stream id, END_STREAM/PADDED/PRIORITY flags and fixed metadata/padding.
    first_budget = plan.max_body - first.prefix_length - first.pad_length
    first_pieces, first_taken = cursor.read(first_budget)
    remaining -= first_taken
    first_is_last = remaining == 0

    first_flags = first.first_flags_base
    if first_is_last:
        first_flags |= FLAG_END_HEADERS

    first_body_pieces: list[memoryview] = [first.prefix, *first_pieces]
    if first.padding is not None:
        first_body_pieces.append(first.padding)

    yield _pack_wire_frame(
        first.frame_type,
        first_flags,
        first.stream_id,
        first_body_pieces,
    )

    # All remaining HPACK bytes travel in CONTINUATION frames; only the final
    # one carries END_HEADERS.
    while remaining > 0:
        pieces, taken = cursor.read(plan.max_body)
        remaining -= taken
        is_last = remaining == 0

        yield _pack_wire_frame(
            TYPE_CONTINUATION,
            FLAG_END_HEADERS if is_last else 0,
            first.stream_id,
            pieces,
        )


def reframe_header_block(
    data: WireInput,
    max_frame_size: int = DEFAULT_MAX_FRAME_SIZE,
    *,
    max_size: int | None = None,
) -> Generator[bytes, None, None]:
    """
    Re-frame one complete in-memory header block sequence for a smaller peer
    frame body limit.

    ``data`` is the concatenated wire sequence of exactly one header block:
    one :class:`~hyperframe.frame.HeadersFrame` or
    :class:`~hyperframe.frame.PushPromiseFrame`, followed by zero or more
    :class:`~hyperframe.frame.ContinuationFrame` frames sharing the first
    frame's stream identifier, ending with ``END_HEADERS``.

    The sequence is fully validated before the first output frame is produced.
    On any structural violation :class:`~hyperframe.exceptions.InvalidFrameError`
    is raised and the input buffer is left untouched.

    :param data: Resident wire bytes (``bytes``, ``bytearray`` or
                 ``memoryview``) containing the complete header block sequence.
    :param max_frame_size: Maximum *body* length of each emitted frame, i.e.
                 the peer's ``SETTINGS_MAX_FRAME_SIZE``. Defaults to the
                 HTTP/2 initial value of 16384. The 24-bit wire maximum is
                 always enforced.
    :param max_size: Alias for ``max_frame_size``, matching
                 :meth:`hyperframe.frame.Frame.serialize`.

    :returns: A generator yielding complete new wire frames (9-byte header plus
              body) in wire order. Consume it frame by frame to keep peak
              memory independent of the total header block length.

    :raises hyperframe.exceptions.InvalidFrameError: if the input sequence is
        not one structurally valid, complete header block, or if the target
        limit cannot represent the first frame's fixed metadata and padding.

    .. versionadded:: 6.2.0
    """
    if max_size is not None:
        max_frame_size = max_size

    plan = _build_plan(data, max_frame_size)
    return _emit_reframed(plan)


#: Descriptive alias for callers that prefer the "reframe" verb.
reframe = reframe_header_block

#: Plural form of the primary entry point.
reframe_header_blocks = reframe_header_block

#: Descriptive alias for callers that prefer the "rechunk" vocabulary.
rechunk_header_block = reframe_header_block
rechunk = reframe_header_block

#: Descriptive alias for callers that prefer the "re-fragment" vocabulary.
refragment_header_block = reframe_header_block
refragment = reframe_header_block

#: Alternative vocabulary for splitting an existing header block into frames.
split_header_block = reframe_header_block

#: Alias emphasizing that the whole wire sequence is the input.
reframe_header_block_sequence = reframe_header_block


class HeaderBlockReframer:
    """
    Stateful, frame-by-frame consumer wrapper around :func:`reframe_header_block`.

    The input sequence is validated eagerly when the reframer is constructed
    (so malformed input raises immediately). Call :meth:`next_frame` or
    iterate the instance to obtain one new wire frame at a time.

    .. versionadded:: 6.2.0
    """

    def __init__(
        self,
        data: WireInput,
        max_frame_size: int = DEFAULT_MAX_FRAME_SIZE,
    ) -> None:
        self._frames: Generator[bytes, None, None] = reframe_header_block(
            data, max_frame_size,
        )

    def __iter__(self) -> HeaderBlockReframer:
        return self

    def __next__(self) -> bytes:
        return next(self._frames)

    def next_frame(self) -> bytes:
        """Return the next reframed wire frame, or raise ``StopIteration``."""
        return next(self._frames)

    def read_frame(self) -> bytes | None:
        """Return the next reframed wire frame, or ``None`` at the end."""
        try:
            return next(self._frames)
        except StopIteration:
            return None

    def close(self) -> None:
        """Release the underlying generator and its retained views."""
        self._frames.close()


#: Alternate class name for the rechunking vocabulary.
HeaderBlockRechunker = HeaderBlockReframer
