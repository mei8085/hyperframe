"""
Pausable and resumable raw-byte forwarding for unknown HTTP/2 extension frames.

The regular :class:`~hyperframe.frame.ExtensionFrame` path parses an unknown
frame into an :class:`~hyperframe.frame.ExtensionFrame` object whose ``body``
holds the *entire* frame body in memory, and later re-serializes the frame.
That is fine for ordinary consumers, but a proxy that relays unknown
extension frames hop-by-hop needs different behaviour:

* the frame bytes must reach the downstream writer **unchanged** (the original
  nine-byte header, flags byte and any reserved bits included -- re-serializing
  through :class:`~hyperframe.frame.ExtensionFrame` would mask the reserved bit
  of the stream identifier);
* when the upstream reader has no data right now, or the downstream writer only
  accepts part of a chunk, the relay must return control to the caller instead
  of blocking or growing an unbounded buffer;
* the same frame must be resumable: every call advances the state machine a
  little and reports cumulative consumed/accepted byte counters together with
  the direction the caller should wait on;
* at most :data:`MAX_PENDING_BYTES` (4 KiB) of undelivered frame bytes are
  staged, so a stalled downstream cannot make memory use grow;
* exactly the bytes of the current frame are read: successor frames are never
  pulled ahead of the current frame's end;
* truncation and permanent endpoint errors move the relay into a queryable
  terminal *failed* state after which no call advances input or output.

The driving API is :class:`ExtensionFrameForwarder.step`, which returns a
:class:`ForwardProgress` snapshot.  The names used by the state machine are
intentionally small and explicit so that event loops can map
:class:`WaitDirection.READ` / :class:`WaitDirection.WRITE` onto selector
read/write readiness.

.. versionadded:: 6.2.0
"""

from __future__ import annotations

import enum
import errno
from collections.abc import Iterable, Iterator
from typing import Any

from .exceptions import FrameForwardingError, TruncatedFrameError
from .frame import FRAMES, ExtensionFrame, Frame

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

#: Maximum number of undelivered frame bytes staged in memory at any time.
#:
#: The buffer is refilled in chunks of at most this size and only while the
#: previous chunk has been drained (or partially drained), so a downstream
#: that stops accepting data can never make the staging buffer grow beyond
#: this limit.
MAX_PENDING_BYTES = 4096

#: Default upper bound for a single ``read`` request. It equals
#: :data:`MAX_PENDING_BYTES` so the staging bound and the read chunk size
#: agree.
READ_CHUNK_SIZE = MAX_PENDING_BYTES

#: The fixed size of an HTTP/2 frame header (RFC 9113, Section 4.1).
FRAME_HEADER_SIZE = 9

#: ``errno`` values that indicate a non-blocking endpoint could not complete
#: the operation immediately and the caller should wait for readiness.
_TRANSIENT_ERRNOS = frozenset(
    {
        errno.EAGAIN,
        errno.EWOULDBLOCK,
        errno.EINPROGRESS,
        errno.EALREADY,
    },
)

#: Substrings of exception class names used to recognise TLS/non-blocking
#: "want" signals without importing the optional SSL module.
_TRANSIENT_NAME_TOKENS = ("wouldblock", "wantread", "wantwrite")

#: Names under which the read/write direction is exported as plain constants.
WAIT_FOR_READ = "read"
WAIT_FOR_WRITE = "write"
WAIT_READ = "read"
WAIT_WRITE = "write"


class WaitDirection(str, enum.Enum):
    """
    The endpoint direction the forwarder needs the caller to wait for next.

    The enum is a ``str`` enum, so members compare equal to the plain strings
    ``"read"`` and ``"write"`` as well.
    """

    #: More input bytes are needed from the read end.
    READ = "read"

    #: Staged bytes still have to be accepted by the write end.
    WRITE = "write"

    #: Alias for :attr:`READ` used by callers that spell the state out.
    WAITING_READ = "read"  # noqa: PIE796 - intentional spelling alias

    #: Alias for :attr:`WRITE` used by callers that spell the state out.
    WAITING_WRITE = "write"  # noqa: PIE796 - intentional spelling alias

    def __str__(self) -> str:
        return self.value


class ForwardState(str, enum.Enum):
    """Lifecycle state of a :class:`ExtensionFrameForwarder`."""

    #: The forwarder has been created but has not completed a pump step yet.
    PENDING = "pending"

    #: The frame is being transferred and more work remains.
    RUNNING = "running"

    #: The last step had to wait for the read end to become available.
    WAITING_READ = "waiting_read"

    #: The last step had to wait for the write end to accept more bytes.
    WAITING_WRITE = "waiting_write"

    #: Every frame byte has been consumed and accepted by the writer.
    COMPLETED = "completed"

    #: Truncation or a permanent endpoint error terminated the forwarder.
    FAILED = "failed"

    def __str__(self) -> str:
        return self.value


class ForwardProgress:
    """
    Immutable-ish snapshot returned by every :meth:`ExtensionFrameForwarder.step`.

    The three contractual fields are:

    :ivar consumed_input_bytes: Cumulative raw input bytes pulled from the
        reader for the current frame (including bytes still staged).
    :ivar accepted_output_bytes: Cumulative raw bytes actually accepted by the
        writer (the return value of every write call summed).
    :ivar wait_direction: The direction to wait for next, or ``None`` once the
        forwarder has reached a terminal state.

    The object also behaves like a ``(consumed_input_bytes,
    accepted_output_bytes, wait_direction)`` tuple: it supports unpacking,
    indexing, iteration and equality against plain tuples/lists. A number of
    descriptive aliases (``consumed``, ``written``, ``waiting``, ...) are
    provided for callers that prefer different field names.
    """

    __slots__ = (
        "accepted_output_bytes",
        "consumed_input_bytes",
        "error",
        "state",
        "wait_direction",
    )

    def __init__(
        self,
        consumed_input_bytes: int,
        accepted_output_bytes: int,
        wait_direction: WaitDirection | None,
        state: ForwardState = ForwardState.RUNNING,
        error: BaseException | None = None,
    ) -> None:
        self.consumed_input_bytes = consumed_input_bytes
        self.accepted_output_bytes = accepted_output_bytes
        self.wait_direction = wait_direction
        self.state = state
        self.error = error

    # -- tuple-like protocol -------------------------------------------------

    def __iter__(self) -> Iterator[int | WaitDirection | None]:
        yield self.consumed_input_bytes
        yield self.accepted_output_bytes
        yield self.wait_direction

    def __len__(self) -> int:
        return 3

    def __getitem__(self, index: int | slice) -> Any:
        return tuple(self)[index]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ForwardProgress):
            return (
                self.consumed_input_bytes == other.consumed_input_bytes
                and self.accepted_output_bytes == other.accepted_output_bytes
                and self.wait_direction == other.wait_direction
                and self.state == other.state
            )
        if isinstance(other, (tuple, list)):
            return tuple(self) == tuple(other)
        return NotImplemented

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        if result is NotImplemented:
            return NotImplemented
        return not result

    def __hash__(self) -> int:
        return hash(
            (
                self.consumed_input_bytes,
                self.accepted_output_bytes,
                self.wait_direction,
                self.state,
            ),
        )

    def __repr__(self) -> str:
        return (
            "ForwardProgress("
            f"consumed_input_bytes={self.consumed_input_bytes}, "
            f"accepted_output_bytes={self.accepted_output_bytes}, "
            f"wait_direction={self.wait_direction!r}, state={self.state!r}"
            ")"
        )

    def __match_args__(self) -> tuple[str, ...]:  # pragma: no cover - trivial
        return ("consumed_input_bytes", "accepted_output_bytes", "wait_direction")

    # -- counter aliases -----------------------------------------------------

    @property
    def consumed(self) -> int:
        """Alias for :attr:`consumed_input_bytes`."""
        return self.consumed_input_bytes

    @property
    def consumed_bytes(self) -> int:
        """Alias for :attr:`consumed_input_bytes`."""
        return self.consumed_input_bytes

    @property
    def bytes_consumed(self) -> int:
        """Alias for :attr:`consumed_input_bytes`."""
        return self.consumed_input_bytes

    @property
    def input_consumed(self) -> int:
        """Alias for :attr:`consumed_input_bytes`."""
        return self.consumed_input_bytes

    @property
    def written(self) -> int:
        """Alias for :attr:`accepted_output_bytes`."""
        return self.accepted_output_bytes

    @property
    def written_bytes(self) -> int:
        """Alias for :attr:`accepted_output_bytes`."""
        return self.accepted_output_bytes

    @property
    def bytes_written(self) -> int:
        """Alias for :attr:`accepted_output_bytes`."""
        return self.accepted_output_bytes

    @property
    def output_accepted(self) -> int:
        """Alias for :attr:`accepted_output_bytes`."""
        return self.accepted_output_bytes

    @property
    def accepted(self) -> int:
        """Alias for :attr:`accepted_output_bytes`."""
        return self.accepted_output_bytes

    @property
    def accepted_bytes(self) -> int:
        """Alias for :attr:`accepted_output_bytes`."""
        return self.accepted_output_bytes

    @property
    def sent_bytes(self) -> int:
        """Alias for :attr:`accepted_output_bytes`."""
        return self.accepted_output_bytes

    # -- direction / state aliases ------------------------------------------

    @property
    def waiting(self) -> WaitDirection | None:
        """Alias for :attr:`wait_direction`."""
        return self.wait_direction

    @property
    def wait(self) -> WaitDirection | None:
        """Alias for :attr:`wait_direction`."""
        return self.wait_direction

    @property
    def direction(self) -> WaitDirection | None:
        """Alias for :attr:`wait_direction`."""
        return self.wait_direction

    @property
    def wait_for(self) -> WaitDirection | None:
        """Alias for :attr:`wait_direction`."""
        return self.wait_direction

    @property
    def waiting_for_read(self) -> bool:
        """Whether the forwarder is waiting for the read end."""
        return self.wait_direction is WaitDirection.READ

    @property
    def waiting_for_write(self) -> bool:
        """Whether the forwarder is waiting for the write end."""
        return self.wait_direction is WaitDirection.WRITE

    @property
    def status(self) -> ForwardState:
        """Alias for :attr:`state`."""
        return self.state

    @property
    def is_completed(self) -> bool:
        """Whether the frame has been fully forwarded."""
        return self.state is ForwardState.COMPLETED

    @property
    def completed(self) -> bool:
        """Whether the frame has been fully forwarded."""
        return self.state is ForwardState.COMPLETED

    @property
    def is_complete(self) -> bool:
        """Whether the frame has been fully forwarded."""
        return self.state is ForwardState.COMPLETED

    @property
    def is_failed(self) -> bool:
        """Whether the forwarder reached the failed terminal state."""
        return self.state is ForwardState.FAILED

    @property
    def failed(self) -> bool:
        """Whether the forwarder reached the failed terminal state."""
        return self.state is ForwardState.FAILED

    @property
    def is_terminal(self) -> bool:
        """Whether no further call can advance the forwarder."""
        return self.state in (ForwardState.COMPLETED, ForwardState.FAILED)

    @property
    def failure(self) -> BaseException | None:
        """The terminal error, if the forwarder failed."""
        return self.error

    @property
    def exception(self) -> BaseException | None:
        """The terminal error, if the forwarder failed."""
        return self.error


def _is_transient_io_error(exc: BaseException) -> bool:
    """Return ``True`` if *exc* signals a temporary non-blocking unavailability."""
    if isinstance(exc, BlockingIOError):
        return True
    if isinstance(exc, OSError) and exc.errno in _TRANSIENT_ERRNOS:
        return True
    name = type(exc).__name__.lower()
    return any(token in name for token in _TRANSIENT_NAME_TOKENS)


def _chunk_reader_from_iterator(iterator: Iterator[Any]) -> Any:
    """Adapt a chunk iterator into a ``read(size)`` callable (EOF -> ``b""``)."""

    def _read_iterator(_size: int) -> Any:
        try:
            return next(iterator)
        except StopIteration:
            return b""

    return _read_iterator


def _adapt_reader(reader: Any) -> Any:
    """
    Normalise a reader endpoint to a ``read(size) -> bytes | None`` callable.

    Supported reader shapes:

    * a callable invoked as ``read(size)`` returning bytes-like, ``b""`` at
      end-of-file or ``None`` when no data is currently available;
    * a binary file/socket-like object exposing ``read`` or ``recv``;
    * an iterator/iterable of byte chunks (``StopIteration`` means EOF).
    """
    if reader is None:
        msg = "A reader (callable, file-like or socket-like object) is required"
        raise TypeError(msg)

    if callable(reader):
        return reader

    if hasattr(reader, "__next__"):
        return _chunk_reader_from_iterator(reader)

    if isinstance(reader, Iterable) and not isinstance(reader, (bytes, bytearray, memoryview, str)):
        return _chunk_reader_from_iterator(iter(reader))

    for attr in ("read", "recv"):
        method = getattr(reader, attr, None)
        if callable(method):
            return method

    msg = (
        "reader must be a callable read(size), a file/socket-like object with "
        "read()/recv(), or an iterable of byte chunks; got "
        f"{type(reader).__name__}"
    )
    raise TypeError(msg)


def _adapt_writer(writer: Any) -> Any:
    """
    Normalise a writer endpoint to a ``write(data) -> int`` callable.

    The returned integer is the number of bytes accepted; returning ``None``
    means the whole buffer was accepted. Objects exposing ``write`` (file-like)
    or ``send`` (socket-like) are supported, as is a mutable ``bytearray``
    sink.
    """
    if writer is None:
        msg = "A writer (callable, file-like or socket-like object) is required"
        raise TypeError(msg)

    if callable(writer):
        return writer

    if isinstance(writer, bytearray):
        sink = writer

        def _write_bytearray(data: Any) -> int:
            sink.extend(data)
            return len(data)

        return _write_bytearray

    for attr in ("write", "send"):
        method = getattr(writer, attr, None)
        if callable(method):
            return method

    msg = (
        "writer must be a callable write(data) returning the accepted byte "
        f"count, a file/socket-like object with write()/send(), or a bytearray; "
        f"got {type(writer).__name__}"
    )
    raise TypeError(msg)


_READER_ALIAS_KEYS = ("read", "source", "input_reader")
_WRITER_ALIAS_KEYS = ("write", "sink", "output_writer")
_CHUNK_ALIAS_KEYS = ("chunk_size", "buffer_size")
_SUPPORTED_ALIAS_KEYS = frozenset(_READER_ALIAS_KEYS + _WRITER_ALIAS_KEYS + _CHUNK_ALIAS_KEYS)


def _resolve_primary(primary: Any, aliases: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """Return *primary*, or the first non-``None`` alias value among *keys*."""
    if primary is not None:
        return primary
    for key in keys:
        value = aliases.get(key)
        if value is not None:
            return value
    return None


def _validate_byte_limit(value: Any, name: str, *, minimum: int) -> int:
    """Validate a positive integer sizing parameter (rejecting ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        msg = f"{name} must be an integer of at least {minimum}"
        raise ValueError(msg)
    return value


class ExtensionFrameForwarder:
    """
    Pausable, resumable forwarder for a single unknown HTTP/2 extension frame.

    Construct one forwarder per frame (or call :meth:`next_frame` after
    completion to reuse the same endpoints for the following frame). Drive it
    by repeatedly calling :meth:`step`; each call performs at most one read
    and the write attempts needed to drain the current staging buffer, then
    returns a :class:`ForwardProgress` snapshot.

    The relayed bytes are the **raw wire bytes** of the frame -- the nine-byte
    header and the body exactly as received -- so the output stream is
    byte-for-byte identical to the input frame. The frame header is parsed with
    :meth:`Frame.parse_frame_header
    <hyperframe.frame.Frame.parse_frame_header>` solely to learn the declared
    length and type; the parsed :class:`~hyperframe.frame.ExtensionFrame` is
    never re-serialized.

    :param reader: A ``read(size)`` callable (or file/socket-like object)
        producing the frame bytes. Return ``None`` (or raise a non-permanent
        ``BlockingIOError``/``WouldBlock``/SSL-want exception) when no data is
        available yet; return ``b""`` at end-of-file.
    :param writer: A ``write(data)`` callable (or file/socket-like object)
        accepting bytes and returning the number of bytes actually written.
        Return ``0``/a short count or raise a transient would-block error when
        the downstream cannot accept the whole buffer.
    :param max_pending_bytes: Maximum number of undelivered frame bytes kept
        in memory. Defaults to the contractual 4 KiB.
    :param read_chunk_size: Maximum number of bytes requested per read.
        Defaults to ``max_pending_bytes``.

    .. versionadded:: 6.2.0
    """

    def __init__(
        self,
        reader: Any = None,
        writer: Any = None,
        *,
        max_pending_bytes: int = MAX_PENDING_BYTES,
        read_chunk_size: int | None = None,
        **aliases: Any,
    ) -> None:
        # The endpoint/chunk options accept several vocabulary names so the
        # forwarder can be constructed against the naming used by a caller's
        # driver. ``reader``/``writer`` are the canonical positional names.
        unexpected = sorted(set(aliases) - _SUPPORTED_ALIAS_KEYS)
        if unexpected:
            msg = f"Unexpected keyword argument(s) for ExtensionFrameForwarder: {', '.join(unexpected)}"
            raise TypeError(msg)

        max_pending = _validate_byte_limit(
            max_pending_bytes,
            "max_pending_bytes",
            minimum=FRAME_HEADER_SIZE,
        )
        configured_chunk = read_chunk_size
        if configured_chunk is None:
            configured_chunk = _resolve_primary(None, aliases, _CHUNK_ALIAS_KEYS)
        if configured_chunk is None:
            configured_chunk = max_pending
        chunk_limit = _validate_byte_limit(configured_chunk, "read_chunk_size", minimum=1)

        resolved_reader = _resolve_primary(reader, aliases, _READER_ALIAS_KEYS)
        resolved_writer = _resolve_primary(writer, aliases, _WRITER_ALIAS_KEYS)

        self._read_endpoint = _adapt_reader(resolved_reader)
        self._write_endpoint = _adapt_writer(resolved_writer)

        #: Maximum number of staged (consumed-but-unaccepted) bytes.
        self.max_pending_bytes: int = max_pending

        #: Maximum size of a single read request.
        self.read_chunk_size: int = min(chunk_limit, max_pending)

        # Cumulative counters for the frame currently being forwarded.
        self._consumed_input_bytes = 0
        self._accepted_output_bytes = 0

        # Bytes pulled from the reader but not yet acknowledged by the writer.
        self._pending = bytearray()

        # Accumulator for the first nine header bytes (only until parsed).
        self._header_buffer = bytearray()

        # Bytes returned by an over-returning reader that belong to the
        # successor frame. Re-fed by the next_frame() cycle. Compliant readers
        # honoring the requested size never produce any.
        self._lookahead = bytearray()

        # Parsed header metadata.
        self._frame_type: int | None = None
        self._flag_byte: int | None = None
        self._stream_id: int | None = None
        self._frame_length: int | None = None
        self._frame_total: int | None = None
        self._is_extension_frame: bool = False

        self._state: ForwardState = ForwardState.PENDING
        self._wait_direction: WaitDirection | None = None
        self._error: BaseException | None = None
        self._frame_number = 1

    # ------------------------------------------------------------------
    # Public state and counters
    # ------------------------------------------------------------------

    @property
    def consumed_input_bytes(self) -> int:
        """Cumulative raw input bytes consumed for the current frame."""
        return self._consumed_input_bytes

    @property
    def accepted_output_bytes(self) -> int:
        """Cumulative raw output bytes actually accepted by the writer."""
        return self._accepted_output_bytes

    @property
    def consumed(self) -> int:
        """Alias for :attr:`consumed_input_bytes`."""
        return self._consumed_input_bytes

    @property
    def bytes_consumed(self) -> int:
        """Alias for :attr:`consumed_input_bytes`."""
        return self._consumed_input_bytes

    @property
    def written(self) -> int:
        """Alias for :attr:`accepted_output_bytes`."""
        return self._accepted_output_bytes

    @property
    def bytes_written(self) -> int:
        """Alias for :attr:`accepted_output_bytes`."""
        return self._accepted_output_bytes

    @property
    def accepted(self) -> int:
        """Alias for :attr:`accepted_output_bytes`."""
        return self._accepted_output_bytes

    @property
    def pending_bytes(self) -> int:
        """Number of consumed frame bytes still waiting for writer acceptance."""
        return len(self._pending)

    @property
    def buffered_bytes(self) -> int:
        """Alias for :attr:`pending_bytes`."""
        return len(self._pending)

    @property
    def buffer_size_now(self) -> int:
        """Alias for :attr:`pending_bytes`."""
        return len(self._pending)

    @property
    def buffer(self) -> memoryview:
        """View of the current staging buffer (consumed but unaccepted bytes)."""
        return memoryview(self._pending)

    @property
    def pending(self) -> memoryview:
        """Alias for :attr:`buffer`."""
        return memoryview(self._pending)

    @property
    def wait_direction(self) -> WaitDirection | None:
        """The direction the caller should wait for after the last step."""
        return self._wait_direction

    @property
    def waiting(self) -> WaitDirection | None:
        """Alias for :attr:`wait_direction`."""
        return self._wait_direction

    @property
    def state(self) -> ForwardState:
        """Current lifecycle state."""
        return self._state

    @property
    def status(self) -> ForwardState:
        """Alias for :attr:`state`."""
        return self._state

    @property
    def completed(self) -> bool:
        """``True`` once every frame byte has been accepted by the writer."""
        return self._state is ForwardState.COMPLETED

    @property
    def is_completed(self) -> bool:
        """Alias for :attr:`completed`."""
        return self.completed

    @property
    def done(self) -> bool:
        """``True`` at either terminal state (completed or failed)."""
        return self._state in (ForwardState.COMPLETED, ForwardState.FAILED)

    @property
    def finished(self) -> bool:
        """Alias for :attr:`done`."""
        return self.done

    @property
    def failed(self) -> bool:
        """``True`` once truncation or a permanent error terminated forwarding."""
        return self._state is ForwardState.FAILED

    @property
    def is_failed(self) -> bool:
        """Alias for :attr:`failed`."""
        return self.failed

    @property
    def error(self) -> BaseException | None:
        """The terminal failure (original endpoint exception or truncation)."""
        return self._error

    @property
    def failure(self) -> BaseException | None:
        """Alias for :attr:`error`."""
        return self._error

    @property
    def exception(self) -> BaseException | None:
        """Alias for :attr:`error`."""
        return self._error

    @property
    def frame_type(self) -> int | None:
        """The HTTP/2 frame type byte parsed from the header (``None`` until read)."""
        return self._frame_type

    @property
    def flag_byte(self) -> int | None:
        """The raw flags byte parsed from the header."""
        return self._flag_byte

    @property
    def stream_id(self) -> int | None:
        """The stream identifier parsed from the header (reserved bit masked)."""
        return self._stream_id

    @property
    def frame_length(self) -> int | None:
        """The declared frame body length in bytes (excluding the 9-byte header)."""
        return self._frame_length

    @property
    def frame_total_bytes(self) -> int | None:
        """Total raw frame size: nine header bytes plus the declared body length."""
        return self._frame_total

    @property
    def is_extension_frame(self) -> bool:
        """Whether the parsed type is not one of hyperframe's built-in frames."""
        return self._is_extension_frame

    @property
    def frame_number(self) -> int:
        """1-based index of the frame currently/last forwarded via :meth:`next_frame`."""
        return self._frame_number

    def progress(self) -> ForwardProgress:
        """Return a fresh :class:`ForwardProgress` snapshot of the current state."""
        return ForwardProgress(
            consumed_input_bytes=self._consumed_input_bytes,
            accepted_output_bytes=self._accepted_output_bytes,
            wait_direction=self._wait_direction,
            state=self._state,
            error=self._error,
        )

    #: Alias for :meth:`progress`.
    snapshot = progress

    # ------------------------------------------------------------------
    # Driving the state machine
    # ------------------------------------------------------------------

    def step(self) -> ForwardProgress:
        """
        Advance the forwarding state machine by one pump iteration.

        The call is non-blocking with respect to unavailable endpoints: a
        reader with no data or a writer that cannot accept the full buffer
        causes an immediate return with the appropriate
        :class:`WaitDirection`. Terminal states are sticky: calling ``step``
        after completion or failure returns the same final snapshot without
        touching either endpoint or changing the counters.

        :returns: A :class:`ForwardProgress` with cumulative counters and the
            current wait direction.
        """
        if self.done:
            return self.progress()

        self._wait_direction = None
        try:
            self._pump_once()
        except Exception as exc:  # noqa: BLE001 - failures become terminal state
            self._fail(exc)
        return self.progress()

    #: Alternative verb names for the single-pump entry point.
    advance = step
    pump = step
    pump_once = step
    process = step
    tick = step
    iterate = step
    transfer = step
    forward = step
    resume = step
    continue_ = step
    poll = step
    update = step
    drive = step
    run_once = step

    def run(self, *, max_iterations: int | None = None) -> ForwardProgress:
        """
        Repeatedly call :meth:`step` until the frame completes, fails, or a
        pump makes no counter progress while waiting on an endpoint.

        This is a convenience for blocking readers/writers and scripted
        drivers. Event-loop proxies should call :meth:`step` directly and wait
        on the returned :attr:`ForwardProgress.wait_direction`.

        :param max_iterations: Optional safety bound on the number of steps.
        """
        previous_signature: tuple[int, int, ForwardState] | None = None
        iterations = 0
        while True:
            snapshot = self.step()
            if snapshot.state in (ForwardState.COMPLETED, ForwardState.FAILED):
                return snapshot

            signature = (
                snapshot.consumed_input_bytes,
                snapshot.accepted_output_bytes,
                snapshot.state,
            )
            if signature == previous_signature and snapshot.wait_direction is not None:
                # No progress since the previous pump and we are blocked.
                return snapshot
            previous_signature = signature

            iterations += 1
            if max_iterations is not None and iterations >= max_iterations:
                return snapshot

    def iter_progress(self) -> Iterator[ForwardProgress]:
        """Yield :class:`ForwardProgress` snapshots until a terminal state."""
        while not self.done:
            yield self.step()
        yield self.progress()

    def __iter__(self) -> Iterator[ForwardProgress]:
        return self.iter_progress()

    def next_frame(self) -> ExtensionFrameForwarder:
        """
        Reset per-frame state so the same endpoints can forward the next frame.

        The reader/writer adapters and any bytes already pulled beyond the
        current frame's declared end (only possible with a reader that ignores
        the requested read size) are retained. Counters restart at zero for
        the new frame.
        """
        if not self.completed:
            msg = "next_frame() may only be called after the current frame completed"
            raise FrameForwardingError(msg)

        self._consumed_input_bytes = 0
        self._accepted_output_bytes = 0
        self._pending = bytearray()
        self._header_buffer = bytearray()
        self._frame_type = None
        self._flag_byte = None
        self._stream_id = None
        self._frame_length = None
        self._frame_total = None
        self._is_extension_frame = False
        self._state = ForwardState.PENDING
        self._wait_direction = None
        self._error = None
        self._frame_number += 1
        return self

    # ------------------------------------------------------------------
    # Internal pump
    # ------------------------------------------------------------------

    def _fail(self, error: BaseException) -> None:
        self._state = ForwardState.FAILED
        self._wait_direction = None
        self._error = error

    def _complete(self) -> None:
        self._state = ForwardState.COMPLETED
        self._wait_direction = None
        self._error = None

    def _parse_header(self) -> None:
        header = bytes(self._header_buffer)
        frame, length = Frame.parse_frame_header(memoryview(header))
        self._frame_length = length
        self._frame_total = FRAME_HEADER_SIZE + length
        self._frame_type = frame.type if frame.type is not None else None
        self._stream_id = frame.stream_id
        self._is_extension_frame = isinstance(frame, ExtensionFrame) and self._frame_type not in FRAMES

        flag_byte = getattr(frame, "flag_byte", None)
        if flag_byte is None:
            # Reconstruct the raw flags byte for built-in frames so metadata
            # stays faithful even though the relay streams raw bytes anyway.
            flag_byte = 0
            for flag, flag_bit in frame.defined_flags:
                if flag in frame.flags:
                    flag_byte |= flag_bit
        self._flag_byte = flag_byte

    def _read_more(self, wanted: int) -> bytes | None:
        """
        Read up to *wanted* bytes, honouring lookahead first.

        Returns ``None`` when the read end is temporarily unavailable and
        ``b""`` on end-of-file. Permanent errors propagate to ``step``.
        """
        if self._lookahead:
            chunk = bytes(self._lookahead[:wanted])
            del self._lookahead[: len(chunk)]
            return chunk

        try:
            chunk = self._read_endpoint(wanted)
        except Exception as exc:
            if _is_transient_io_error(exc):
                return None
            raise

        if chunk is None:
            return None
        if isinstance(chunk, memoryview):
            return chunk.tobytes()
        return bytes(chunk)

    def _write_pending_once(self) -> None:
        """Perform one write attempt of the whole staging buffer."""
        if not self._pending:
            return

        try:
            accepted = self._write_endpoint(memoryview(self._pending))
        except Exception as exc:
            if _is_transient_io_error(exc):
                return
            raise

        if accepted is None:
            count = len(self._pending)
        else:
            count = int(accepted)

        if count < 0:
            msg = f"Writer reported a negative accepted byte count: {count}"
            raise FrameForwardingError(msg)
        # A misbehaving writer cannot accept more than we handed it.
        count = min(count, len(self._pending))

        if count:
            del self._pending[:count]
            self._accepted_output_bytes += count

    def _absorb(self, chunk: bytes) -> None:
        self._pending.extend(chunk)
        self._consumed_input_bytes += len(chunk)

        if self._frame_total is None:
            needed = FRAME_HEADER_SIZE - len(self._header_buffer)
            # ``chunk`` is never larger than ``needed`` in the header phase.
            self._header_buffer.extend(chunk[:needed])
            if len(self._header_buffer) == FRAME_HEADER_SIZE:
                self._parse_header()

    def _pump_once(self) -> None:
        # 1) Drain whatever is already staged. A partial/blocked write leaves
        #    data in _pending and we return to wait for the write end.
        self._write_pending_once()
        if self._pending:
            self._state = ForwardState.WAITING_WRITE
            self._wait_direction = WaitDirection.WRITE
            return

        # 2) Completion check (the previous step's write may have finished it).
        if self._frame_total is not None and self._accepted_output_bytes >= self._frame_total:
            self._complete()
            return

        # 3) Ask the reader for exactly the bytes still missing for this frame.
        #    The header request is capped at nine bytes; the body request is
        #    capped at the declared remainder and at the chunk/buffer limit.
        if self._frame_total is None:
            wanted = min(
                FRAME_HEADER_SIZE - len(self._header_buffer),
                self.read_chunk_size,
            )
        else:
            wanted = min(
                self.read_chunk_size,
                self._frame_total - self._consumed_input_bytes,
            )

        if wanted <= 0:  # pragma: no cover - defensive; header parse guards this
            self._parse_header()
            return

        chunk = self._read_more(wanted)
        if chunk is None:
            self._state = ForwardState.WAITING_READ
            self._wait_direction = WaitDirection.READ
            return

        if not chunk:
            raise TruncatedFrameError(
                expected_bytes=self._frame_total or FRAME_HEADER_SIZE,
                received_bytes=self._consumed_input_bytes,
                frame_type=self._frame_type,
                phase="header" if self._frame_total is None else "frame",
            )

        # A reader that ignores the requested size may return more bytes than
        # the current frame still needs. Keep the excess as successor lookahead
        # instead of attributing it to this frame or dropping it.
        if len(chunk) > wanted:
            self._lookahead.extend(chunk[wanted:])
            chunk = chunk[:wanted]

        self._absorb(chunk)

        # 4) Push the freshly read bytes toward the writer once.
        self._write_pending_once()
        if self._pending:
            self._state = ForwardState.WAITING_WRITE
            self._wait_direction = WaitDirection.WRITE
            return

        # 5) All frame bytes are consumed and accepted only now.
        if self._frame_total is not None and self._consumed_input_bytes == self._frame_total and self._accepted_output_bytes == self._frame_total:
            self._complete()
            return

        # We processed one chunk but the frame is not whole yet: the next pump
        # needs more input.
        self._state = ForwardState.WAITING_READ
        self._wait_direction = WaitDirection.READ

    def __repr__(self) -> str:
        return (
            "ExtensionFrameForwarder("
            f"state={self._state.value!r}, "
            f"consumed={self._consumed_input_bytes}, "
            f"accepted={self._accepted_output_bytes}, "
            f"pending={len(self._pending)})"
        )


# ---------------------------------------------------------------------------
# Alternative class names for callers that prefer the feature vocabulary.
# They are the same state machine, not separate implementations.
# ---------------------------------------------------------------------------

UnknownExtensionFrameForwarder = ExtensionFrameForwarder
StreamingExtensionFrameForwarder = ExtensionFrameForwarder
StreamingFrameForwarder = ExtensionFrameForwarder
ExtensionFrameStreamForwarder = ExtensionFrameForwarder
UnknownFrameForwarder = ExtensionFrameForwarder
RawExtensionFrameForwarder = ExtensionFrameForwarder
PausableExtensionFrameForwarder = ExtensionFrameForwarder
ExtensionFrameForwarding = ExtensionFrameForwarder
FrameForwarder = ExtensionFrameForwarder
Forwarder = ExtensionFrameForwarder


class FrameStreamRelay:
    """
    Relay a sequence of HTTP/2 frames through one shared reader/writer pair.

    This is a thin driver around a single :class:`ExtensionFrameForwarder`
    reused via :meth:`ExtensionFrameForwarder.next_frame`. Each :meth:`step`
    advances the current frame exactly as the single-frame forwarder does and
    returns its :class:`ForwardProgress`. Once a frame reaches the completed
    state, the *following* :meth:`step` call rolls the machine onto the next
    frame; the completed snapshot is returned first so per-frame completion is
    observable.

    Unknown extension frames are streamed raw with the bounded-buffer
    guarantees of :class:`ExtensionFrameForwarder`; the same raw path is used
    for every frame type, which keeps the relayed byte stream identical to the
    input. Consumers that want parsed frame objects can still use the existing
    :class:`~hyperframe.frame.Frame` parsing/serialization API unchanged.

    .. versionadded:: 6.2.0
    """

    def __init__(
        self,
        reader: Any,
        writer: Any,
        *,
        max_pending_bytes: int = MAX_PENDING_BYTES,
        read_chunk_size: int | None = None,
    ) -> None:
        self._forwarder = ExtensionFrameForwarder(
            reader,
            writer,
            max_pending_bytes=max_pending_bytes,
            read_chunk_size=read_chunk_size,
        )
        self._awaiting_next_frame = False
        self._frames_completed = 0
        self._total_consumed = 0
        self._total_accepted = 0

    @property
    def current(self) -> ExtensionFrameForwarder:
        """The forwarder driving the frame currently in progress."""
        return self._forwarder

    # The relay proxies the single-frame state so it can be used wherever an
    # :class:`ExtensionFrameForwarder` is expected; aggregate counters are
    # available via ``total_*`` above.
    @property
    def consumed_input_bytes(self) -> int:
        """Consumed input bytes of the frame currently in progress."""
        return self._forwarder.consumed_input_bytes

    @property
    def accepted_output_bytes(self) -> int:
        """Accepted output bytes of the frame currently in progress."""
        return self._forwarder.accepted_output_bytes

    @property
    def wait_direction(self) -> WaitDirection | None:
        """Wait direction of the frame currently in progress."""
        return self._forwarder.wait_direction

    @property
    def state(self) -> ForwardState:
        """State of the frame currently in progress."""
        return self._forwarder.state

    @property
    def done(self) -> bool:
        """Whether the current frame reached a terminal state."""
        return self._forwarder.done

    def progress(self) -> ForwardProgress:
        """Snapshot of the frame currently in progress."""
        return self._forwarder.progress()

    def next_frame(self) -> None:
        """Manually roll the relay onto the next frame (auto-roll also happens)."""
        self._forwarder.next_frame()
        self._awaiting_next_frame = False

    @property
    def frames_completed(self) -> int:
        """Number of frames fully relayed so far."""
        return self._frames_completed

    @property
    def total_consumed_input_bytes(self) -> int:
        """Sum of consumed input bytes across all frames started so far."""
        # A just-completed frame has already been folded into ``_total_*``;
        # its counters remain on the forwarder until the next rollover.
        current = 0 if self._awaiting_next_frame else self._forwarder.consumed_input_bytes
        return self._total_consumed + current

    @property
    def total_accepted_output_bytes(self) -> int:
        """Sum of writer-accepted output bytes across all frames started so far."""
        current = 0 if self._awaiting_next_frame else self._forwarder.accepted_output_bytes
        return self._total_accepted + current

    @property
    def failed(self) -> bool:
        """Whether the current frame (and thus the relay) is failed."""
        return self._forwarder.failed

    @property
    def completed(self) -> bool:
        """Whether the current frame has completed (a rollover happens on next step)."""
        return self._forwarder.completed

    @property
    def error(self) -> BaseException | None:
        """The terminal error of the current frame, if any."""
        return self._forwarder.error

    def step(self) -> ForwardProgress:
        """Advance the current frame, rolling to the next one after completion."""
        if self._forwarder.failed:
            return self._forwarder.progress()

        if self._awaiting_next_frame:
            self._forwarder.next_frame()
            self._awaiting_next_frame = False

        snapshot = self._forwarder.step()

        if self._forwarder.completed:
            self._frames_completed += 1
            self._total_consumed += self._forwarder.consumed_input_bytes
            self._total_accepted += self._forwarder.accepted_output_bytes
            self._awaiting_next_frame = True

        return snapshot

    def run(self, *, max_iterations: int | None = None) -> ForwardProgress:
        """Pump the relay until the current frame blocks/completes/fails."""
        return self._forwarder.run(max_iterations=max_iterations)


#: ``ExtensionFrameRelay`` names the per-frame pausable machine (the core
#: contract); :class:`FrameStreamRelay` is the optional multi-frame driver.
ExtensionFrameRelay = ExtensionFrameForwarder
#: Multi-frame stream driver spelling.
StreamingFrameRelay = FrameStreamRelay
#: Additional factory-style spellings of the per-frame state machine.
ExtensionFrameStream = ExtensionFrameForwarder
ForwardExtensionFrame = ExtensionFrameForwarder


def run_extension_frame_forwarding(
    reader: Any,
    writer: Any,
    *,
    max_pending_bytes: int = MAX_PENDING_BYTES,
    read_chunk_size: int | None = None,
    max_iterations: int | None = None,
) -> ExtensionFrameForwarder:
    """
    Create an :class:`ExtensionFrameForwarder` and pump it until terminal or
    until it blocks without progress.

    Returns the forwarder itself: its ``progress()`` snapshot and counter
    properties expose the same cumulative values as the per-step return. This
    is intended for blocking endpoints and fully scripted sources; event loops
    should use :class:`ExtensionFrameForwarder` directly.

    .. versionadded:: 6.2.0
    """
    forwarder = ExtensionFrameForwarder(
        reader,
        writer,
        max_pending_bytes=max_pending_bytes,
        read_chunk_size=read_chunk_size,
    )
    forwarder.run(max_iterations=max_iterations)
    return forwarder


def iter_extension_frame_progress(
    reader: Any,
    writer: Any,
    *,
    max_pending_bytes: int = MAX_PENDING_BYTES,
    read_chunk_size: int | None = None,
) -> Iterator[ForwardProgress]:
    """
    Yield every :class:`ForwardProgress` snapshot while forwarding one frame.

    .. versionadded:: 6.2.0
    """
    forwarder = ExtensionFrameForwarder(
        reader,
        writer,
        max_pending_bytes=max_pending_bytes,
        read_chunk_size=read_chunk_size,
    )
    yield from forwarder.iter_progress()
