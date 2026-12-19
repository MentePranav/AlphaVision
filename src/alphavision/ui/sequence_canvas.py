"""Accessible wide Streamlit v2 drawing canvas for AlphaVision 2.0 word and sequence input."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import streamlit as st

SEQ_CANVAS_WIDTH: int = 840
SEQ_CANVAS_HEIGHT: int = 240


@dataclass(frozen=True)
class SequenceCanvasEvent:
    """Structured state returned by mount_sequence_drawing_canvas."""

    action: str | None
    nonce: int
    data_url: str | None
    stroke_count: int
    polarity: str


_SEQ_CANVAS_HTML = f"""
<div class="av-seq-shell">
  <div class="av-seq-controls">
    <div class="av-seq-control">
      <label for="av-seq-stroke">Stroke width: <span id="av-seq-stroke-val">10</span> px</label>
      <input id="av-seq-stroke" type="range" min="4" max="24" step="2" value="10" />
    </div>
    <div class="av-seq-control">
      <label for="av-seq-polarity">Ink &amp; background</label>
      <select id="av-seq-polarity">
        <option value="dark_on_light">Dark ink on white</option>
        <option value="light_on_dark">Light ink on dark</option>
      </select>
    </div>
    <div class="av-seq-control">
      <label class="av-seq-check-label" for="av-seq-guide">
        <input id="av-seq-guide" type="checkbox" checked />
        <span>Writing guide lines</span>
      </label>
    </div>
  </div>

  <div class="av-seq-stage-wrap">
    <div class="av-seq-canvas-box">
      <canvas
        id="av-seq-canvas"
        width="{SEQ_CANVAS_WIDTH}"
        height="{SEQ_CANVAS_HEIGHT}"
        role="img"
        aria-label="Interactive handwritten word or arbitrary letter-sequence drawing canvas"
        aria-describedby="av-seq-status"
      ></canvas>
      <svg
        id="av-seq-guide-overlay"
        class="av-seq-guide-overlay"
        viewBox="0 0 {SEQ_CANVAS_WIDTH} {SEQ_CANVAS_HEIGHT}"
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        <line x1="24" y1="54" x2="{SEQ_CANVAS_WIDTH - 24}" y2="54" stroke="rgba(37, 99, 235, 0.22)" stroke-width="1.5" stroke-dasharray="6 6" />
        <line x1="24" y1="108" x2="{SEQ_CANVAS_WIDTH - 24}" y2="108" stroke="rgba(37, 99, 235, 0.28)" stroke-width="1.5" stroke-dasharray="6 6" />
        <line x1="24" y1="176" x2="{SEQ_CANVAS_WIDTH - 24}" y2="176" stroke="rgba(15, 118, 110, 0.48)" stroke-width="2" stroke-dasharray="10 6" />
        <line x1="24" y1="214" x2="{SEQ_CANVAS_WIDTH - 24}" y2="214" stroke="rgba(100, 116, 139, 0.22)" stroke-width="1.2" stroke-dasharray="4 6" />
      </svg>
    </div>
    <p class="av-seq-hint" id="av-seq-status" aria-live="polite">
      Write a single line of handwritten letters, words, arbitrary strings (e.g., QXMPZ, aBcDe), or multi-word phrases left-to-right.
    </p>
  </div>

  <div class="av-seq-actions">
    <button id="av-seq-undo" type="button" class="av-seq-btn av-seq-btn-secondary">Undo Stroke</button>
    <button id="av-seq-clear" type="button" class="av-seq-btn av-seq-btn-secondary">Clear Canvas</button>
    <button id="av-seq-predict" type="button" class="av-seq-btn av-seq-btn-primary">Recognize Sequence</button>
  </div>
</div>
"""

_SEQ_CANVAS_CSS = f"""
:root {{
  --av-target-size: 32px;
}}
@media (pointer: coarse) {{
  :root {{
    --av-target-size: 44px;
  }}
}}
.av-seq-shell {{
  container: seqcanvas / inline-size;
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  display: flex;
  flex-direction: column;
  gap: 0.75rem;
  max-width: 100%;
  box-sizing: border-box;
  overflow-wrap: break-word;
}}
.av-seq-controls {{
  display: flex;
  flex-wrap: wrap;
  gap: 0.75rem 1.25rem;
  align-items: center;
  padding: 0.6rem 0.85rem;
  border-radius: 0.6rem;
  background: rgba(148, 163, 184, 0.12);
  border: 1px solid rgba(148, 163, 184, 0.28);
}}
.av-seq-control {{
  display: flex;
  align-items: center;
  gap: 0.5rem;
  font-size: clamp(0.84rem, 0.8rem + 0.25vw, 0.96rem);
}}
.av-seq-check-label {{
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  min-block-size: var(--av-target-size);
  cursor: pointer;
}}
.av-seq-stage-wrap {{
  display: flex;
  flex-direction: column;
  gap: 0.4rem;
}}
.av-seq-canvas-box {{
  position: relative;
  width: 100%;
  max-width: {SEQ_CANVAS_WIDTH}px;
  aspect-ratio: {SEQ_CANVAS_WIDTH} / {SEQ_CANVAS_HEIGHT};
  border-radius: 0.75rem;
  overflow: hidden;
  border: 2px solid rgba(100, 116, 139, 0.45);
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.08);
}}
#av-seq-canvas {{
  display: block;
  width: 100%;
  height: 100%;
  touch-action: none;
  cursor: crosshair;
}}
.av-seq-guide-overlay {{
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
}}
.av-seq-guide-overlay.is-hidden {{
  display: none;
}}
.av-seq-hint {{
  margin: 0;
  font-size: clamp(0.82rem, 0.78rem + 0.25vw, 0.92rem);
  color: #64748b;
}}
.av-seq-actions {{
  display: flex;
  flex-wrap: wrap;
  gap: 0.65rem;
  align-items: center;
}}
.av-seq-btn,
.av-seq-controls select {{
  min-block-size: var(--av-target-size);
  min-inline-size: var(--av-target-size);
  padding: 0.42rem 0.95rem;
  border-radius: 0.5rem;
  font-size: clamp(0.86rem, 0.82rem + 0.25vw, 0.96rem);
  font-weight: 600;
  cursor: pointer;
  border: 1px solid rgba(100, 116, 139, 0.45);
}}
.av-seq-btn-primary {{
  background: #0f766e;
  color: #ffffff;
  border-color: #0f766e;
}}
.av-seq-btn-primary:hover {{
  background: #0d9488;
}}
.av-seq-btn-secondary {{
  background: transparent;
  color: inherit;
}}
.av-seq-btn:focus-visible,
.av-seq-controls select:focus-visible,
.av-seq-controls input:focus-visible {{
  outline: 3px solid #2563eb;
  outline-offset: 2px;
}}
"""

_SEQ_CANVAS_JS = r"""
export default function(component) {
  const { data, parentElement, setTriggerValue } = component;
  const root = parentElement;
  if (!root) return;

  const canvas = root.querySelector("#av-seq-canvas");
  const guideOverlay = root.querySelector("#av-seq-guide-overlay");
  const guideToggle = root.querySelector("#av-seq-guide");
  const strokeInput = root.querySelector("#av-seq-stroke");
  const strokeLabel = root.querySelector("#av-seq-stroke-val");
  const polaritySelect = root.querySelector("#av-seq-polarity");
  const undoBtn = root.querySelector("#av-seq-undo");
  const clearBtn = root.querySelector("#av-seq-clear");
  const predictBtn = root.querySelector("#av-seq-predict");
  const statusEl = root.querySelector("#av-seq-status");
  if (!canvas) return;

  const ctx = canvas.getContext("2d", { willReadFrequently: false });
  if (!root.__avSeqState) {
    root.__avSeqState = {
      strokes: [],
      activeStroke: null,
      drawing: false,
      nonce: Number(data?.nonce || 0),
      initialized: false,
    };
  }
  const st = root.__avSeqState;

  const bgColor = (pol) => (pol === "light_on_dark" ? "#111827" : "#ffffff");
  const inkColor = (pol) => (pol === "light_on_dark" ? "#f8fafc" : "#0f172a");

  function redrawAll() {
    const pol = polaritySelect.value || "dark_on_light";
    ctx.fillStyle = bgColor(pol);
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = inkColor(pol);

    const drawList = st.activeStroke ? [...st.strokes, st.activeStroke] : st.strokes;
    for (const stroke of drawList) {
      if (!stroke.points.length) continue;
      ctx.lineWidth = stroke.width;
      ctx.beginPath();
      if (stroke.points.length === 1) {
        const pt = stroke.points[0];
        ctx.arc(pt.x, pt.y, stroke.width / 2, 0, Math.PI * 2);
        ctx.fillStyle = inkColor(pol);
        ctx.fill();
      } else {
        ctx.moveTo(stroke.points[0].x, stroke.points[0].y);
        for (let i = 1; i < stroke.points.length; i++) {
          ctx.lineTo(stroke.points[i].x, stroke.points[i].y);
        }
        ctx.stroke();
      }
    }
  }

  function restoreFromDataUrl(url) {
    if (!url) {
      redrawAll();
      return;
    }
    const img = new Image();
    img.onload = () => {
      const pol = polaritySelect.value || "dark_on_light";
      ctx.fillStyle = bgColor(pol);
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    };
    img.src = url;
  }

  function toCanvasCoords(ev) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / Math.max(1, rect.width);
    const scaleY = canvas.height / Math.max(1, rect.height);
    return {
      x: (ev.clientX - rect.left) * scaleX,
      y: (ev.clientY - rect.top) * scaleY,
    };
  }

  if (!st.initialized) {
    st.initialized = true;
    if (data?.polarity) polaritySelect.value = data.polarity;
    if (data?.restoreUrl) {
      restoreFromDataUrl(data.restoreUrl);
    } else {
      redrawAll();
    }

    strokeInput.addEventListener("input", () => {
      strokeLabel.textContent = strokeInput.value;
    });

    polaritySelect.addEventListener("change", () => {
      redrawAll();
      statusEl.textContent =
        polaritySelect.value === "light_on_dark"
          ? "Switched to light ink on dark background."
          : "Switched to dark ink on white background.";
    });

    guideToggle.addEventListener("change", () => {
      guideOverlay.classList.toggle("is-hidden", !guideToggle.checked);
    });

    canvas.addEventListener("pointerdown", (ev) => {
      ev.preventDefault();
      canvas.setPointerCapture(ev.pointerId);
      st.drawing = true;
      st.activeStroke = {
        width: Number(strokeInput.value || 10),
        points: [toCanvasCoords(ev)],
      };
      redrawAll();
    });

    canvas.addEventListener("pointermove", (ev) => {
      if (!st.drawing || !st.activeStroke) return;
      const events = typeof ev.getCoalescedEvents === "function" ? ev.getCoalescedEvents() : [ev];
      for (const item of events) {
        st.activeStroke.points.push(toCanvasCoords(item));
      }
      redrawAll();
    });

    function finishStroke() {
      if (!st.drawing || !st.activeStroke) return;
      st.strokes.push(st.activeStroke);
      st.activeStroke = null;
      st.drawing = false;
      redrawAll();
      statusEl.textContent = `Canvas has ${st.strokes.length} stroke(s). Click Recognize Sequence when ready.`;
    }

    canvas.addEventListener("pointerup", finishStroke);
    canvas.addEventListener("pointercancel", finishStroke);

    undoBtn.addEventListener("click", () => {
      if (st.strokes.length > 0) {
        st.strokes.pop();
        redrawAll();
        statusEl.textContent =
          st.strokes.length > 0
            ? `Undid last stroke. ${st.strokes.length} stroke(s) remaining.`
            : "Canvas cleared after undo.";
      }
    });

    clearBtn.addEventListener("click", () => {
      st.strokes = [];
      st.activeStroke = null;
      st.drawing = false;
      redrawAll();
      st.nonce += 1;
      statusEl.textContent = "Canvas cleared.";
      setTriggerValue("event", {
        action: "clear",
        nonce: st.nonce,
        data_url: null,
        stroke_count: 0,
        polarity: polaritySelect.value,
      });
    });

    predictBtn.addEventListener("click", () => {
      st.nonce += 1;
      const dataUrl = canvas.toDataURL("image/png");
      statusEl.textContent = "Submitting drawing for lexicon-free sequence recognition...";
      setTriggerValue("event", {
        action: "predict",
        nonce: st.nonce,
        data_url: dataUrl,
        stroke_count: st.strokes.length,
        polarity: polaritySelect.value,
      });
    });
  }
}
"""

_SEQ_CANVAS_COMPONENT = st.components.v2.component(
    name="alphavision_sequence_canvas",
    html=_SEQ_CANVAS_HTML,
    css=_SEQ_CANVAS_CSS,
    js=_SEQ_CANVAS_JS,
)


def mount_sequence_drawing_canvas(
    key: str = "alphavision_sequence_canvas",
    restore_url: str | None = None,
    stroke_count: int = 0,
    polarity: str = "dark_on_light",
) -> SequenceCanvasEvent:
    """Mount the wide interactive handwriting canvas for words, phrases, and arbitrary strings."""
    result = _SEQ_CANVAS_COMPONENT(
        key=key,
        data={
            "restoreUrl": restore_url,
            "strokeCount": stroke_count,
            "polarity": polarity,
        },
        on_event_change=lambda: None,
    )
    payload: dict[str, Any] = {}
    if result is not None:
        raw = result.get("event") if hasattr(result, "get") else getattr(result, "event", None)
        if isinstance(raw, dict):
            payload = raw

    return SequenceCanvasEvent(
        action=payload.get("action"),
        nonce=int(payload.get("nonce", 0) or 0),
        data_url=payload.get("data_url"),
        stroke_count=int(payload.get("stroke_count", stroke_count) or 0),
        polarity=str(payload.get("polarity", polarity)),
    )
