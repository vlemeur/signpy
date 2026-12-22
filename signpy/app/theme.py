"""Cyberpunk theme for the Gradio web app: palette, fonts, CSS and HTML fragments.

The palette mirrors the former Streamlit theme (`.streamlit/config.toml`):
hot pink primary, neon yellow-green text on deep dark backgrounds, electric
orange borders and sharp corners. The OFL-licensed fonts (Orbitron,
SourceCodePro) and images are embedded as base64 data URIs so the app stays
self-contained and works offline.
"""

import base64
import functools
import json
from pathlib import Path

import gradio as gr

from signpy.app.paths import PATH_FONTS
from signpy.landmarks.scoring import HAND_CONNECTIONS

# Palette ported from the former .streamlit/config.toml cyberpunk theme.
PINK = "#ff0080"
PINK_HOVER = "#ff4da6"
ORANGE = "#ff6b00"
NEON = "#e3e657"
BG_DARK = "#0a0a0f"
BG_PANEL = "#1a1a2e"
BG_DEEP = "#16213e"

FONT_FILES = (
    ("Orbitron", "Orbitron-Regular.ttf", 400),
    ("Orbitron", "Orbitron-Medium.ttf", 500),
    ("Orbitron", "Orbitron-SemiBold.ttf", 600),
    ("Orbitron", "Orbitron-Bold.ttf", 700),
    ("Orbitron", "Orbitron-ExtraBold.ttf", 800),
    ("SourceCodePro", "SourceCodePro-Regular.ttf", 400),
    ("SourceCodePro", "SourceCodePro-Bold.ttf", 700),
)


@functools.cache
def data_uri(path: Path) -> str:
    """Return a base64 data URI for a packaged static file (cached)."""
    mime = "font/ttf" if path.suffix == ".ttf" else "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


@functools.lru_cache(maxsize=1)
def cyberpunk_css() -> str:
    """Return the custom CSS: embedded fonts, palette variables, neon widgets."""
    faces = "\n".join(
        "@font-face {"
        f" font-family: '{family}';"
        f" src: url('{data_uri(PATH_FONTS / filename)}') format('truetype');"
        f" font-weight: {weight}; font-style: normal;"
        " }"
        for family, filename, weight in FONT_FILES
    )
    return (
        faces
        + f"""
:root {{
  --body-background-fill: {BG_DARK};
  --body-background-fill_dark: {BG_DARK};
  --body-text-color: {NEON};
  --body-text-color_dark: {NEON};
  --body-text-font: 'Orbitron', ui-sans-serif, system-ui, sans-serif;
  --font-mono: 'SourceCodePro', ui-monospace, monospace;
  --block-background-fill: {BG_PANEL};
  --block-background-fill_dark: {BG_PANEL};
  --block-border-color: {ORANGE};
  --block-border-color_dark: {ORANGE};
  --block-border-width: 1px;
  --block-radius: 0.2rem;
  --block-label-text-color: {NEON};
  --block-label-text-color_dark: {NEON};
  --panel-background-fill: {BG_PANEL};
  --panel-background-fill_dark: {BG_PANEL};
  --panel-border-color: {ORANGE};
  --panel-border-color_dark: {ORANGE};
  --input-background-fill: {BG_DEEP};
  --input-background-fill_dark: {BG_DEEP};
  --input-border-color: {ORANGE};
  --input-border-color_dark: {ORANGE};
  --button-primary-background-fill: {PINK};
  --button-primary-background-fill_dark: {PINK};
  --button-primary-background-fill-hover: {PINK_HOVER};
  --button-primary-background-fill-hover_dark: {PINK_HOVER};
  --button-primary-border-color: {PINK};
  --button-primary-border-color_dark: {PINK};
  --button-primary-text-color: #ffffff;
  --button-primary-text-color_dark: #ffffff;
  --link-text-color: {PINK};
  --link-text-color_dark: {PINK};
}}
body, .gradio-container {{
  background: {BG_DARK} !important;
  color: {NEON} !important;
  font-family: 'Orbitron', ui-sans-serif, system-ui, sans-serif !important;
}}
h1, h2, h3, .prose h1, .prose h2, .prose h3 {{
  font-family: 'Orbitron', sans-serif !important;
  color: {PINK} !important;
  text-shadow: 0 0 12px rgba(255, 0, 128, 0.55);
}}
#signpy-stage {{
  position: relative; width: 640px; height: 480px;
  background: {BG_DARK}; border: 1px solid {ORANGE}; border-radius: 0.2rem;
  overflow: hidden; cursor: pointer;
}}
#signpy-video, #signpy-overlay {{
  position: absolute; top: 0; left: 0; width: 640px; height: 480px;
  transform: scaleX(-1);
}}
#signpy-status {{
  color: {NEON}; font-size: 0.85rem; margin: 8px 0; min-height: 1.2rem;
  font-family: 'SourceCodePro', monospace;
}}
#signpy-landmarks {{
  display: none;  /* hidden transport: APP_JS writes frames here, the gr.Timer polls it */
}}
#signpy-gpu-heartbeat {{
  display: none;  /* ZeroGPU startup-check heartbeat button, never clicked */
}}
.signpy-header {{
  display: flex; align-items: center; gap: 16px;
  padding: 8px 4px 16px 4px;
}}
.signpy-header h1 {{
  margin: 0; font-size: 2rem; letter-spacing: 0.15em; text-transform: uppercase;
  color: {PINK}; text-shadow: 0 0 14px rgba(255, 0, 128, 0.75);
}}
.signpy-header p {{ margin: 0; color: {NEON}; opacity: 0.85; font-size: 0.9rem; }}
.signpy-prediction {{ padding: 8px; }}
.signpy-predicted {{
  font-family: 'Orbitron', sans-serif; font-size: 4.5rem; font-weight: 800;
  color: {PINK}; text-align: center; line-height: 1.1;
  text-shadow: 0 0 18px rgba(255, 0, 128, 0.9), 0 0 42px rgba(255, 0, 128, 0.5);
}}
.signpy-row {{
  display: flex; align-items: center; gap: 10px; margin: 6px 0;
}}
.signpy-vignette {{
  width: 44px; height: 44px; object-fit: contain;
  background: #ffffff; border: 1px solid {ORANGE}; border-radius: 0.2rem;
}}
.signpy-letter {{
  font-family: 'Orbitron', sans-serif; font-weight: 700; font-size: 1.2rem;
  color: {NEON}; width: 2rem; text-align: center;
}}
.signpy-bar {{
  flex: 1; height: 14px; background: {BG_DEEP};
  border: 1px solid {ORANGE}; border-radius: 0.2rem; overflow: hidden;
}}
.signpy-bar-fill {{
  height: 100%;
  background: linear-gradient(90deg, {PINK}, {ORANGE});
  box-shadow: 0 0 10px rgba(255, 0, 128, 0.8);
}}
.signpy-value {{
  font-family: 'SourceCodePro', monospace; font-size: 0.95rem;
  color: {NEON}; width: 3.2rem; text-align: right;
}}
.signpy-info {{
  padding: 16px; border: 1px dashed {ORANGE}; border-radius: 0.2rem;
  color: {NEON}; background: {BG_PANEL}; text-align: center;
}}
.signpy-caption {{ color: {NEON}; opacity: 0.6; font-size: 0.75rem; padding: 4px; }}
"""
    )


def cyberpunk_theme() -> gr.themes.Cyberpunk:
    """Return the Gradio theme: built-in Cyberpunk, recolored to the exact palette."""
    theme = gr.themes.Cyberpunk(
        # Single strings, not tuples: gradio's launch-time theme comparison
        # crashes comparing a custom font tuple against the built-in one.
        font="Orbitron",
        font_mono="SourceCodePro",
    )
    theme.set(
        body_background_fill=BG_DARK,
        body_background_fill_dark=BG_DARK,
        body_text_color=NEON,
        body_text_color_dark=NEON,
        block_background_fill=BG_PANEL,
        block_background_fill_dark=BG_PANEL,
        block_border_color=ORANGE,
        block_border_color_dark=ORANGE,
        block_radius="0.2rem",
        block_label_text_color=NEON,
        block_label_text_color_dark=NEON,
        panel_background_fill=BG_PANEL,
        panel_background_fill_dark=BG_PANEL,
        panel_border_color=ORANGE,
        panel_border_color_dark=ORANGE,
        input_background_fill=BG_DEEP,
        input_background_fill_dark=BG_DEEP,
        input_border_color=ORANGE,
        input_border_color_dark=ORANGE,
        button_primary_background_fill=PINK,
        button_primary_background_fill_dark=PINK,
        button_primary_background_fill_hover=PINK_HOVER,
        button_primary_background_fill_hover_dark=PINK_HOVER,
        button_primary_border_color=PINK,
        button_primary_border_color_dark=PINK,
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        link_text_color=PINK,
        link_text_color_dark=PINK,
    )
    return theme


def header_html() -> str:
    """Return the app header: title and tagline."""
    return """
<div class="signpy-header">
  <h1>SignPy</h1>
  <p>Continuous LSF fingerspelling recognition.</p>
</div>
"""


def footer_html(metrics: dict) -> str:
    """Return the footer captions: drawing credits and model metrics."""
    captions = ["Letter drawings: Alphabet LSF chart (public domain), via Wikimedia Commons"]
    test_macro = metrics.get("test_macro_top1")
    if test_macro is not None:
        captions.append(
            f"Model macro top-1 {test_macro:.3f} on the sealed test split "
            f"({metrics.get('test_samples', '?')} clips, scored once). "
            "Probabilities are averaged over the last second of frames, "
            "with recent frames weighing more."
        )
    rows = "".join(f'<div class="signpy-caption">{text}</div>' for text in captions)
    return f"<div>{rows}</div>"


# Client-side live app, injected with demo.launch(js=APP_JS). The whole
# capture chain runs in the browser, like the former Streamlit component:
# the camera auto-starts on page load (no record button), MediaPipe Tasks
# Vision detects the hand at video frame rate and the neon skeleton is drawn
# on the overlay canvas every frame — smooth, with no server round-trip.
# Every detected frame's landmarks are written into the hidden
# #signpy-landmarks textbox; the server-side gr.Timer polls it every 100 ms
# (see web.build_app), which averages per-frame probabilities over a 10-frame
# window (1 s of history) with exponential recency weighting, so a new letter
# dominates within ~1 s.
_APP_JS_TEMPLATE = """
(() => {
  const BUNDLE_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.0.1/vision_bundle.mjs';
  const WASM_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.0.1/wasm';
  const MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
  const MIN_HAND_SCORE = 0.5;
  const CONNECTIONS = __CONNECTIONS__;
  const NEON = '__NEON__';

  const video = document.getElementById('signpy-video');
  const canvas = document.getElementById('signpy-overlay');
  const statusEl = document.getElementById('signpy-status');
  const stage = document.getElementById('signpy-stage');
  const context = canvas.getContext('2d');

  let landmarker = null;
  let running = false;
  let lastVideoTime = -1;
  let frameCount = 0;
  let fps = 0;
  let lastFpsAt = performance.now();
  let landmarksEl = null;

  async function createLandmarker(module, fileset, delegate) {
    return module.HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: MODEL_URL, delegate: delegate },
      numHands: 1,
      runningMode: 'VIDEO',
      minHandDetectionConfidence: 0.3,
    });
  }

  async function start() {
    if (running) return;
    statusEl.textContent = 'Loading the hand landmark model...';
    let module;
    try {
      module = await import(BUNDLE_URL);
      const fileset = await module.FilesetResolver.forVisionTasks(WASM_URL);
      try {
        landmarker = await createLandmarker(module, fileset, 'GPU');
      } catch (e) {
        landmarker = await createLandmarker(module, fileset, 'CPU');
      }
    } catch (e) {
      statusEl.textContent = 'Model loading failed: ' + e.message;
      return;
    }
    statusEl.textContent = 'Waiting for camera permission...';
    try {
      video.srcObject = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: 'user' },
        audio: false,
      });
    } catch (e) {
      statusEl.textContent = 'Camera access refused: ' + e.message + ' — click the video to retry.';
      return;
    }
    running = true;
    requestAnimationFrame(loop);
  }

  function loop() {
    if (!running) return;
    if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      const result = landmarker.detectForVideo(video, performance.now());
      draw(result);
      writeFrame(result);
      updateFps();
    }
    requestAnimationFrame(loop);
  }

  function draw(result) {
    const w = canvas.width, h = canvas.height;
    context.clearRect(0, 0, w, h);
    const hands = result.landmarks || [];
    context.fillStyle = NEON;
    context.strokeStyle = NEON;
    context.shadowColor = NEON;
    context.shadowBlur = 6;
    for (const landmarks of hands) {
      for (const [a, b] of CONNECTIONS) {
        context.lineWidth = 2;
        context.beginPath();
        context.moveTo(landmarks[a].x * w, landmarks[a].y * h);
        context.lineTo(landmarks[b].x * w, landmarks[b].y * h);
        context.stroke();
      }
      for (const point of landmarks) {
        context.beginPath();
        context.arc(point.x * w, point.y * h, 4, 0, 2 * Math.PI);
        context.fill();
      }
    }
    context.shadowBlur = 0;
    const count = hands.length;
    const shape = count === 0 ? 'no hand detected' : count + ' hand' + (count > 1 ? 's' : '');
    statusEl.textContent = 'Live: ' + shape + ' - ' + fps + ' fps';
  }

  // Write the frame into the hidden gradio textbox; the server-side gr.Timer
  // polls it every 100 ms (web.build_app). Written every detected frame so
  // the timer always reads the freshest landmarks. The element lookup is
  // retried until gradio has mounted the component.
  function writeFrame(result) {
    if (!landmarksEl) {
      const root = document.getElementById('signpy-landmarks');
      landmarksEl = root ? root.querySelector('input, textarea') : null;
    }
    if (!landmarksEl) return;
    const hands = result.landmarks || [];
    const scores = (result.handednesses || []).map((h) => (h[0] ? h[0].score : 0));
    const accepted = hands.filter((_, i) => (scores[i] || 0) >= MIN_HAND_SCORE);
    const landmarks = accepted.length
      ? accepted[0].map((p) => [p.x, p.y, p.z])
      : [];
    landmarksEl.value = JSON.stringify(landmarks);
    landmarksEl.dispatchEvent(new Event('input', { bubbles: true }));
  }

  function updateFps() {
    frameCount += 1;
    const now = performance.now();
    if (now - lastFpsAt >= 1000) {
      fps = Math.round((frameCount * 1000) / (now - lastFpsAt));
      frameCount = 0;
      lastFpsAt = now;
    }
  }

  // Clicking the stage retries the camera if the auto-start was refused.
  stage.addEventListener('click', start);
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();
"""

APP_JS = _APP_JS_TEMPLATE.replace(
    "__CONNECTIONS__", json.dumps([list(pair) for pair in HAND_CONNECTIONS])
).replace("__NEON__", NEON)


def stage_html() -> str:
    """Return the live video stage markup wired up by APP_JS.

    The video and the overlay canvas share the same fixed 640x480 box and the
    same CSS mirror, so the drawn landmarks stay aligned with the hand.
    """
    return """
<div id="signpy-stage">
  <video id="signpy-video" autoplay playsinline muted></video>
  <canvas id="signpy-overlay" width="640" height="480"></canvas>
</div>
<div id="signpy-status">Starting the camera...</div>
"""
