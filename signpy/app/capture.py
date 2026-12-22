"""Expose the browser-side live sign capture Streamlit component."""

from typing import Any

import streamlit.components.v1 as components

from signpy.app.paths import PATH_SIGN_CAPTURE

_component_func = components.declare_component("sign_capture", path=str(PATH_SIGN_CAPTURE))


def sign_capture(key: str, **args: Any) -> dict[str, Any] | None:
    """Render the live capture component and return its latest payload.

    The component runs MediaPipe hand landmark detection in the browser and,
    while the camera is on, streams one frame every ~300 ms as
    ``{"status": "live", "frames": [{"timeMs": ..., "hands": [...]}]}``.
    Each message triggers a Streamlit rerun, which is what makes the
    recognition continuous. The component returns ``None`` until the camera
    starts streaming. Extra keyword arguments are forwarded to the component
    frontend.
    """
    payload = _component_func(key=key, default=None, **args)
    if payload is None:
        return None
    if not isinstance(payload, dict):
        msg = "Unexpected payload from the sign capture component."
        raise TypeError(msg)
    return payload
