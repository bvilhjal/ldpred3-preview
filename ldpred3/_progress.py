"""Optional progress reporting: a ``progress`` callable receiving
    ``{"step", "done", "total", "unit"}`` dicts from long steps.

    Invoked on the calling thread only; exceptions propagate. Reporting never
    changes a result.
"""

from __future__ import annotations

__all__ = ["report", "validate"]


def validate(progress, name="progress"):
    """Reject a non-callable ``progress`` at the public boundary."""
    if progress is not None and not callable(progress):
        raise TypeError(f"{name} must be callable or None, got "
                        f"{type(progress).__name__}")
    return progress


def report(progress, step, done, total, **extra):
    """Emit one progress event; a None ``progress`` costs one comparison."""
    if progress is None:
        return
    event = {"step": str(step), "done": int(done), "total": int(total)}
    event.update(extra)
    progress(event)
