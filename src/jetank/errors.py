"""
Exception hierarchy for the jetank package.

Layer: domain
"""

from __future__ import annotations


class JetankError(Exception):
    """Base class for every error raised by jetank."""


class ConfigurationError(JetankError):
    """Configuration is missing, malformed or inconsistent."""


class HardwareError(JetankError):
    """A hardware device could not be reached or reported a failure."""


class CameraError(HardwareError):
    """The camera could not be opened or failed to deliver a frame."""


class ServoError(HardwareError):
    """A bus servo did not answer, answered garbage, or reported a fault."""


class ServoVoltageError(ServoError):
    """A servo's supply voltage is too low (or too high): too much load on the supply."""


class DriverClosedError(JetankError):
    """An operation was attempted on a driver that has already been closed."""


class TerminationRequested(KeyboardInterrupt):
    """The process received SIGHUP or SIGTERM (e.g. an SSH session dropped).

    Derives from ``KeyboardInterrupt`` rather than :class:`JetankError` on purpose: like Ctrl-C,
    it must not be swallowed by ``except Exception`` handlers, and it unwinds every ``with``
    block on its way out so drivers leave the robot in a safe state.
    """

    def __init__(self, signal_name: str) -> None:
        super().__init__(f"received {signal_name}")
        self.signal_name = signal_name


class ProtocolError(JetankError):
    """A message from a remote client is malformed or not allowed."""


class ServerError(JetankError):
    """A network server could not be started, e.g. its port is already in use."""


class StorageError(JetankError):
    """Data could not be written to or read from disk."""


class RecordNotFoundError(StorageError):
    """A stored record with the requested ID does not exist."""


class InferenceError(HardwareError):
    """A neural network could not be loaded or run (e.g. missing engine, GPU failure)."""
