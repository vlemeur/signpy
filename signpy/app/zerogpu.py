"""ZeroGPU startup-check accommodation (Hugging Face Spaces only).

The ZeroGPU runtime refuses apps that have no ``@spaces.GPU`` function at
startup ("No @spaces.GPU function detected during startup"). SignPy's
inference is CPU-only, so this module defines one GPU-decorated heartbeat
that is never called: it satisfies the startup check and costs no GPU quota,
because ZeroGPU allocates GPU time only when a decorated function runs.

Everywhere else (local dev, Docker, non-ZeroGPU hardware) the ``spaces``
package is absent or ``SPACES_ZERO_GPU`` is unset, the decorator is a no-op,
and this module changes nothing.
"""

from collections.abc import Callable


def _load_spaces() -> object | None:
    try:
        import spaces  # ty: ignore[import-not-found]
    except ImportError:
        return None
    return spaces


_spaces = _load_spaces()


def _heartbeat() -> None:
    """Never called; exists only for the ZeroGPU startup check."""
    return None


# The GPU decorator is a no-op unless ZeroGPU mode is active (SPACES_ZERO_GPU
# set by the runtime); it then wraps the function and sets a `zerogpu`
# attribute, which is how the runtime detects GPU functions.
heartbeat: Callable[[], None] = (
    _spaces.GPU(_heartbeat) if _spaces is not None else _heartbeat  # ty: ignore[missing-attribute]
)
GPU_DECORATED = hasattr(heartbeat, "zerogpu")
