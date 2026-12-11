"""
Exceptions that can be thrown by hyperframe.
"""
from __future__ import annotations


class HyperframeError(Exception):
    """
    The base class for all exceptions for the hyperframe module.

    .. versionadded:: 6.0.0
    """


class UnknownFrameError(HyperframeError):
    """
    A frame of unknown type was received.

    .. versionchanged:: 6.0.0
        Changed base class from `ValueError` to :class:`HyperframeError`
    """

    def __init__(self, frame_type: int, length: int) -> None:
        #: The type byte of the unknown frame that was received.
        self.frame_type = frame_type

        #: The length of the data portion of the unknown frame.
        self.length = length

    def __str__(self) -> str:
        return (
            f"UnknownFrameError: Unknown frame type 0x{self.frame_type:X} received, length {self.length} bytes"
        )


class InvalidPaddingError(HyperframeError):
    """
    A frame with invalid padding was received.

    .. versionchanged:: 6.0.0
        Changed base class from `ValueError` to :class:`HyperframeError`
    """


class InvalidFrameError(HyperframeError):
    """
    Parsing a frame failed because the data was not laid out appropriately.

    .. versionadded:: 3.0.2

    .. versionchanged:: 6.0.0
        Changed base class from `ValueError` to :class:`HyperframeError`
    """


class InvalidDataError(HyperframeError):
    """
    Content or data of a frame was is invalid or violates the specification.

    .. versionadded:: 6.0.0
    """


class TruncatedFrameError(InvalidFrameError):
    """
    A frame byte stream ended before the declared frame was fully received.

    The streaming extension-frame forwarder records this error when the read
    end reports end-of-file while the current frame still has bytes
    outstanding. It is a terminal failure: the forwarder cannot make further
    progress.

    .. versionadded:: 6.2.0
    """

    def __init__(
        self,
        *,
        expected_bytes: int,
        received_bytes: int,
        frame_type: int | None = None,
        phase: str = "frame",
    ) -> None:
        #: The total number of raw frame bytes (header plus body) expected.
        self.expected_bytes = expected_bytes

        #: The number of raw frame bytes actually consumed before truncation.
        self.received_bytes = received_bytes

        #: The type byte of the truncated frame, once its header was parsed.
        self.frame_type = frame_type

        #: Which part of the frame was being read ("header" or "frame").
        self.phase = phase

        if frame_type is None:
            where = f"while reading the {phase}"
        else:
            where = f"for frame type 0x{frame_type:02X}"
        msg = (
            f"Truncated frame {where}: expected {expected_bytes} frame bytes, "
            f"only {received_bytes} were received"
        )
        super().__init__(msg)


#: Alias used by callers that prefer the "incomplete" naming.
IncompleteFrameError = TruncatedFrameError

#: Alias emphasizing that truncation happened while forwarding an extension.
TruncatedExtensionFrameError = TruncatedFrameError


class FrameForwardingError(HyperframeError):
    """
    Base class for failures encountered while streaming a frame between a
    reader and a writer.

    Permanent read/write errors raised by the underlying endpoints are not
    wrapped: the forwarder stores the original exception and exposes it via
    its ``error``/``failure`` attribute.

    .. versionadded:: 6.2.0
    """
