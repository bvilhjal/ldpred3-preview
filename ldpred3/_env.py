"""Leaf-level environment-switch parsing (stdlib only)."""
import os
import warnings

#: Recognised spellings for :func:`env_flag`. Compared case-insensitively
#: after stripping; an empty value is off.
_ENV_FLAG_OFF = frozenset({
    "", "0", "false", "no", "off", "disable", "disabled",
})
_ENV_FLAG_ON = frozenset({
    "1", "true", "yes", "on", "enable", "enabled",
})


def env_flag(name, default=True, *, unrecognised=None):
    """Read an on/off environment switch.

    Unset keeps ``default``. A falsy spelling (``0``, ``false``, ``no``,
    ``off``, ``disable``, ``disabled``, empty; any case) is off; a truthy
    spelling (``1``, ``true``, ``yes``, ``on``, ``enable``, ``enabled``) is
    on. Any other value warns, naming the variable and the value, and
    gives ``unrecognised`` (``default`` when None). The opt-out kernel
    switches pass ``unrecognised=False``: setting one at all signals an
    opt-out. This is the boolean sibling of :func:`env_fraction`.
    """
    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    value = raw.strip().lower()
    if value in _ENV_FLAG_OFF:
        return False
    if value in _ENV_FLAG_ON:
        return True
    fallback = bool(default if unrecognised is None else unrecognised)
    warnings.warn(
        f"{name}={raw!r} is not a recognised on/off spelling; "
        f"treating it as {'on' if fallback else 'off'}. "
        "Recognised spellings are 0/1, true/false, yes/no, on/off, "
        "enable/disable (any case); an empty value is off.",
        UserWarning,
        stacklevel=2,
    )
    return fallback
