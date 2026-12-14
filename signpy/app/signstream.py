"""Build the SignPy Streamlit application."""

import base64
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from signpy.app.capture import sign_capture
from signpy.app.paths import PATH_LOGO, PATH_LSF_ALPHABET
from signpy.landmarks.constants import REFERENCE_DYNAMIC, REFERENCE_KINDS, REFERENCE_STATIC
from signpy.landmarks.references import (
    Reference,
    delete_reference,
    list_references,
    load_reference,
    save_reference,
)
from signpy.landmarks.scoring import (
    HAND_CONNECTIONS,
    MAX_DYNAMIC_FRAMES,
    evaluate_dynamic,
    evaluate_static,
    frames_from_payload,
    hand_from_frame,
    keyframes,
    normalize_frames,
    normalize_hand,
)

IMPORT_MODE_WEBCAM = "Webcam"
IMPORT_MODE_VIDEO = "Imported video"
IMPORT_MODE_IMAGES = "Imported images"
IMPORT_MAX_SIZE = 20_000_000


def _capture_payload(key: str, **args: Any) -> tuple[int, dict | None]:
    """Read the capture component and deduplicate already processed captures."""
    payload = sign_capture(key=key, **args)
    statuses = ("capture", "image_batch")
    if payload is None or payload.get("status") not in statuses:
        return -1, None
    capture_id = int(payload.get("captureId", -1))
    processed = st.session_state.setdefault("processed_captures", set())
    token = (key, capture_id)
    if token in processed:
        return capture_id, None
    processed.add(token)
    return capture_id, payload


def _hand_figure(shape: np.ndarray, title: str) -> go.Figure:
    """Draw one normalized hand shape as a plotly skeleton."""
    figure = go.Figure()
    x_values, y_values = shape[:, 0], shape[:, 1]
    for start, end in HAND_CONNECTIONS:
        figure.add_trace(
            go.Scatter(
                x=[x_values[start], x_values[end]],
                y=[y_values[start], y_values[end]],
                mode="lines",
                line={"color": "#e3e657", "width": 3},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    figure.add_trace(
        go.Scatter(
            x=x_values,
            y=y_values,
            mode="markers",
            marker={"size": 7, "color": "#ff0080"},
            showlegend=False,
        )
    )
    figure.update_layout(
        title=title,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        height=320,
        xaxis={"visible": False, "range": [-2.2, 2.2]},
        yaxis={"visible": False, "range": [2.4, -2.4]},
    )
    return figure


def _show_reference(reference: Reference) -> None:
    """Show the reference to reproduce: one shape or the movement keyframes."""
    st.subheader("The sign to reproduce")
    if reference.kind == REFERENCE_STATIC:
        figure = _hand_figure(reference.samples[0], reference.name)
        st.plotly_chart(figure, use_container_width=True)
        return
    frames = keyframes(reference.samples[0])
    for row_start in range(0, len(frames), 2):
        row = st.columns(2)
        chunk = frames[row_start : row_start + 2]
        for column, frame in zip(row, chunk, strict=False):
            column.plotly_chart(_hand_figure(frame, ""), use_container_width=True)


def practice_page() -> None:
    """Render the practice page: see the sign, reproduce it, get scored."""
    st.header("Practice")
    names = list_references()
    if not names:
        st.info(
            "No reference recorded yet. Open the References tab at the top of the "
            "screen, record a sign in front of the camera, then come back here."
        )
        return
    selected = st.selectbox("Sign to practice", names)
    reference = load_reference(selected)
    if reference is None or not reference.samples:
        st.warning(f"Reference {selected!r} is unreadable, please record it again.")
        return
    st.caption(f"Type: {reference.kind} - {len(reference.samples)} sample(s)")

    reference_column, capture_column = st.columns((2, 3), vertical_alignment="top")

    with capture_column:
        st.subheader("Your reproduction")
        st.write("Sign in front of the camera, then click Evaluate in the component.")
        capture_id, payload = _capture_payload(key=f"practice-{selected}")
        if payload is not None:
            frames = frames_from_payload(payload)
            if not frames:
                st.warning("No hand detected during the capture.")
            else:
                normalized = normalize_frames(frames)
                if reference.kind == REFERENCE_STATIC:
                    results = [evaluate_static(normalized[-1], s) for s in reference.samples]
                else:
                    sequence = normalized[-MAX_DYNAMIC_FRAMES:]
                    results = [evaluate_dynamic(sequence, s) for s in reference.samples]
                score, feedback = max(results, key=lambda result: result[0])
                st.session_state.setdefault("results", {})[capture_id] = (
                    selected,
                    score,
                    feedback,
                )
                scores = st.session_state.setdefault("scores", {})
                scores.setdefault(selected, []).append(score)

    with reference_column:
        _show_reference(reference)
        _show_last_result(selected)


def _show_last_result(selected: str) -> None:
    """Show the most recent result recorded for the selected reference."""
    results = st.session_state.get("results", {})
    matching = [item for item in results.values() if item[0] == selected]
    if not matching:
        return
    _, score, feedback = matching[-1]
    st.metric("Score", f"{score} / 100")
    st.progress(score / 100)
    if feedback:
        st.info("Fingers to fix first: " + ", ".join(feedback))


def _save_capture(reference_name: str, kind: str, payload: dict, frame_index: int) -> str | None:
    """Store a capture payload as a reference sample and return an error message."""
    frames = frames_from_payload(payload)
    if not frames:
        return "No hand detected during the capture."
    normalized = normalize_frames(frames)
    if kind == REFERENCE_STATIC:
        sample = normalized[min(frame_index, len(normalized) - 1)]
    else:
        sample = normalized[-MAX_DYNAMIC_FRAMES:]
    reference = load_reference(reference_name) or Reference(name=reference_name, kind=kind)
    reference.kind = kind
    reference.add_sample(sample)
    save_reference(reference)
    return None


def _save_image_batch(payload: dict) -> tuple[int, list[str]]:
    """Store one static reference per analyzed image, named after its file.

    Returns the number of saved references and the names of the images where
    no hand was detected.
    """
    saved = 0
    missed = []
    for image in payload.get("images", []):
        name = str(image.get("name", "")).strip() or "unnamed"
        hand = hand_from_frame(image)
        if hand is None:
            missed.append(name)
            continue
        reference = load_reference(name) or Reference(name=name, kind=REFERENCE_STATIC)
        reference.kind = REFERENCE_STATIC
        reference.add_sample(normalize_hand(hand))
        save_reference(reference)
        saved += 1
    return saved, missed


def _image_entries(uploads: list) -> list[dict[str, str]] | None:
    """Build component entries from uploaded images, or None if too large."""
    entries = []
    for uploaded in uploads:
        if uploaded.size > IMPORT_MAX_SIZE:
            st.warning(f"{uploaded.name} is too large ({uploaded.size / 1e6:.0f} MB).")
            return None
        data_url = "data:image/jpeg;base64," + base64.b64encode(uploaded.getvalue()).decode()
        entries.append({"name": Path(uploaded.name).stem, "url": data_url})
    return entries


def _alphabet_entries() -> list[dict[str, str]]:
    """Build component entries from the bundled LSF alphabet images."""
    entries = []
    for image_path in sorted(PATH_LSF_ALPHABET.glob("*.jpg")):
        data_url = "data:image/jpeg;base64," + base64.b64encode(image_path.read_bytes()).decode()
        entries.append({"name": image_path.stem, "url": data_url})
    return entries


def record_page() -> None:
    """Render the reference recording page."""
    st.header("References")
    st.write("Record a reference sign: sign slowly and cleanly.")
    mode = st.radio(
        "Source",
        [IMPORT_MODE_WEBCAM, IMPORT_MODE_VIDEO, IMPORT_MODE_IMAGES],
        key="record-mode",
    )
    name = st.text_input("Sign name", placeholder="e.g. B, hello, thank you")
    kind = st.radio("Sign type", REFERENCE_KINDS, key="record-kind")
    if kind == REFERENCE_DYNAMIC:
        st.caption("The sign is recorded as a movement sequence.")
    else:
        st.caption("A single image of the sign is kept (the last one from the webcam).")

    clean_name = name.strip()
    if mode == IMPORT_MODE_WEBCAM:
        _, payload = _capture_payload(key="record")
        if payload is None:
            return
        if not clean_name:
            st.warning("Give the sign a name before recording.")
            return
        error = _save_capture(clean_name, kind, payload, frame_index=-1)
        if error:
            st.warning(error)
            return
        st.success(f"Reference {clean_name!r} saved.")
    elif mode == IMPORT_MODE_VIDEO:
        uploaded = st.file_uploader(
            "Video clip of the sign (online dictionary, a few seconds)",
            type=["mp4", "mov", "webm"],
            key="record-upload",
        )
        if uploaded is None:
            st.info(
                "Choose a short video clip showing the sign once, "
                "then click Analyze video in the component."
            )
            return
        if uploaded.size > IMPORT_MAX_SIZE:
            st.warning(f"Clip too large ({uploaded.size / 1e6:.0f} MB), 20 MB max.")
            return
        data_url = "data:video/mp4;base64," + base64.b64encode(uploaded.getvalue()).decode()
        _, payload = _capture_payload(key="record-video", import_mode=True, video_url=data_url)
        if payload is None:
            return
        if not clean_name:
            st.warning("Give the sign a name before recording.")
            return
        error = _save_capture(clean_name, kind, payload, frame_index=len(payload["frames"]) // 2)
        if error:
            st.warning(error)
            return
        st.success(f"Reference {clean_name!r} imported from the video.")
    else:
        alphabet_ready = bool(list(PATH_LSF_ALPHABET.glob("*.jpg")))
        if alphabet_ready and st.button("Import the bundled LSF alphabet", key="import-alphabet"):
            st.session_state["image_entries"] = _alphabet_entries()
        uploads = st.file_uploader(
            "Or your own images (hand configurations)",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="record-images-upload",
        )
        if uploads:
            st.session_state["image_entries"] = _image_entries(uploads)
        entries = st.session_state.get("image_entries") or []
        if not entries:
            st.info(
                "Load the bundled LSF manual alphabet in one click, "
                "or import your own hand configuration images, "
                "then click Analyze images in the component."
            )
            return
        st.caption(f"{len(entries)} image(s) loaded: click Analyze images in the component below.")
        _, payload = _capture_payload(key="record-images", import_mode=True, image_urls=entries)
        if payload is None:
            return
        st.session_state["image_entries"] = None
        saved, missed = _save_image_batch(payload)
        if saved:
            st.success(f"{saved} reference(s) imported from the images.")
        if missed:
            st.warning("No hand detected in: " + ", ".join(missed))

    st.divider()
    st.subheader("Delete a reference")
    names = list_references()
    if not names:
        return
    doomed = st.selectbox("Reference to delete", names)
    if st.button("Delete", type="primary"):
        delete_reference(doomed)
        st.rerun()
    if st.button("Delete all"):
        for name in names:
            delete_reference(name)
        st.rerun()


def progress_page() -> None:
    """Render the progression page."""
    st.header("Progress")
    scores = st.session_state.get("scores", {})
    if not scores:
        st.info("No score yet. Go to the Practice page to get started.")
        return
    figure = go.Figure()
    for name, values in scores.items():
        figure.add_trace(
            go.Scatter(
                x=list(range(1, len(values) + 1)),
                y=values,
                mode="lines+markers",
                name=name,
            )
        )
    figure.update_layout(
        yaxis={"title": "Score", "range": [0, 100]},
        xaxis={"title": "Attempt"},
        legend_title="Sign",
    )
    st.plotly_chart(figure)
    columns = st.columns(len(scores))
    for column, (name, values) in zip(columns, scores.items(), strict=True):
        column.metric(name, f"Best score: {max(values)}")


def main() -> None:
    """Configure the application and run the selected page."""
    with Image.open(PATH_LOGO) as logo:
        st.set_page_config(page_title="SignPy", layout="wide", page_icon=logo)
        st.sidebar.image(logo, caption="SignPy", width=150)
    st.sidebar.info("Record signs, practice, track your progress.")
    page = st.navigation(
        [
            st.Page(practice_page, title="Practice", default=True),
            st.Page(record_page, title="References"),
            st.Page(progress_page, title="Progress"),
        ],
        position="top",
    )
    page.run()


if __name__ == "__main__":
    main()
