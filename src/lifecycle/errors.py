"""Errors a user can act on. The CLI prints them without a traceback."""


class LifecycleError(Exception):
    """Base class."""


class VerificationError(LifecycleError):
    """A candidate is malformed, or a file does not match what the candidate claims."""


class UnverifiableError(LifecycleError):
    """A check could not be run, for example because a download failed. Not a mismatch."""


class SplitRefused(LifecycleError):
    """A split other than `val` was requested."""


class LedgerError(LifecycleError):
    """The decision ledger is missing, altered, or would become inconsistent."""


class StaleChampion(LifecycleError):
    """The champion changed after the candidate was evaluated."""


class DriftError(LifecycleError):
    """MLflow holds something that git does not explain."""
