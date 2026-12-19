"""Pointer-aware interactive HTML5 drawing canvas built on Streamlit Components v2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import streamlit as st

_CANVAS_HTML = """
<div class="av-canvas-shell">
  <div class="av-controls" role="toolbar" aria-label="Drawing tools">
    <div class="av-control-group">
      <label for="av-stroke-width">Stroke width: <span id="av-stroke-val">18</span> px</label>
      <input id="av-stroke-width" type="range" min="6" max="34" step="2" value="18" />
    </div>
    <div class="av-control-group">
      <label for="av-polarity">Canvas style</label>
      <select id="av-polarity">
        <option value="dark_on_light">Dark ink on white</option>
        <option value="light_on_dark">Light ink on dark</option>
      </select>
    </div>
  </div>

  <div class="av-stage-wrap">
    <canvas
      id="av-draw-canvas"
      width="320"
      height="320"
      role="img"
      aria-label="Interactive handwritten letter drawing canvas"
    ></canvas>
    <p class="av-hint" id="av-canvas-status" aria-live="polite">
      Draw one uppercase or lowercase English letter (A-Z) using mouse, touch, or stylus.
    </p>
  </div>

  <div class="av-actions">
    <button id="av-undo-btn" type="button" class="av-btn av-btn-secondary">Undo</button>
    <button id="av-clear-btn" type="button" class="av-btn av-btn-secondary">Clear</button>
    <button id="av-predict-btn" type="button" class="av-btn av-btn-primary">Predict Letter</button>
  </div>
</div>
"""

_CANVAS_CSS = """
.av-canvas-shell {
  display: flex;
  flex-direction: column;
  gap: 12px;
  max-width: 380px;
  font-family: var(--st-font, system-ui, -apple-system, sans-serif);
  color: var(--st-text-color, #111827);
}

.av-controls {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  align-items: end;
  justify-content: space-between;
}

.av-control-group {
  display: flex;
  flex-direction: column;
  gap: 4px;
  font-size: 0.875rem;
}

.av-control-group label {
  font-weight: 600;
}

.av-control-group select,
.av-control-group input[type="range"] {
  min-block-size: 32px;
  cursor: pointer;
}

.av-stage-wrap {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

#av-draw-canvas {
  width: 100%;
  max-width: 340px;
  aspect-ratio: 1 / 1;
  border: 2px solid #94a3b8;
  border-radius: 12px;
  background: #ffffff;
  cursor: crosshair;
  touch-action: none;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.08);
  display: block;
}

.av-hint {
  margin: 0;
  font-size: 0.82rem;
  opacity: 0.85;
}

.av-actions {
  display: flex;
  gap: 10px;
  flex-wrap: wrap;
  max-width: 340px;
}

.av-btn {
  min-block-size: 40px;
  min-inline-size: 72px;
  padding: 8px 14px;
  border-radius: 8px;
  font-size: 0.92rem;
  font-weight: 600;
  cursor: pointer;
  border: 1px solid transparent;
  transition: transform 0.08s ease, background-color 0.15s ease;
}

.av-btn:active {
  transform: scale(0.98);
}

.av-btn-secondary {
  background: #f1f5f9;
  color: #0f172a;
  border-color: #cbd5e1;
}

.av-btn-secondary:hover {
  background: #e2e8f0;
}

.av-btn-primary {
  flex: 1 1 auto;
  background: #1d4ed8;
  color: #ffffff;
}

.av-btn-primary:hover {
  background: #1e40af;
}

:where(button, input, select, canvas):focus-visible {
  outline: 3px solid #2563eb;
  outline-offset: 2px;
}

@media (pointer: coarse) {
  .av-btn {
    min-block-size: 46px;
    padding: 10px 16px;
  }
}
"""

_CANVAS_JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  const root = parentElement;
  const canvas = root.querySelector("#av-draw-canvas");
  const strokeInput = root.querySelector("#av-stroke-width");
  const strokeVal = root.querySelector("#av-stroke-val");
  const polaritySelect = root.querySelector("#av-polarity");
  const undoBtn = root.querySelector("#av-undo-btn");
  const clearBtn = root.querySelector("#av-clear-btn");
  const predictBtn = root.querySelector("#av-predict-btn");
  const statusEl = root.querySelector("#av-canvas-status");

  if (!canvas || !strokeInput || !polaritySelect) {
    return;
  }

  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const THEMES = {
    dark_on_light: { bg: "#ffffff", fg: "#111827" },
    light_on_dark: { bg: "#0f172a", fg: "#f8fafc" },
  };

  let polarity = canvas.dataset.polarity || (data && data.polarity) || polaritySelect.value || "dark_on_light";
  polaritySelect.value = polarity;
  strokeVal.textContent = strokeInput.value;

  let isDrawing = false;
  let activePointerId = null;
  let lastPoint = null;
  let midPoint = null;
  let strokeCount = Number(canvas.dataset.strokeCount || (data && data.strokeCount) || 0);
  const history = (canvas._avHistory = canvas._avHistory || []);

  function fillBackground(mode) {
    const theme = THEMES[mode] || THEMES.dark_on_light;
    ctx.save();
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.restore();
  }

  function pushSnapshot() {
    if (history.length >= 25) {
      history.shift();
    }
    history.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
  }

  function resetCanvas(announce) {
    fillBackground(polarity);
    history.length = 0;
    strokeCount = 0;
    canvas.dataset.strokeCount = "0";
    if (announce) {
      statusEl.textContent = "Canvas cleared. Draw a letter or click Predict to test blank handling.";
    }
  }

  if (canvas.dataset.initialized !== "1") {
    canvas.dataset.initialized = "1";
    canvas.dataset.polarity = polarity;
    fillBackground(polarity);
    if (data && data.restoreUrl) {
      const img = new Image();
      img.onload = () => {
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        strokeCount = Number(data.strokeCount || 1);
        canvas.dataset.strokeCount = String(strokeCount);
      };
      img.src = data.restoreUrl;
    }
  }

  function getPoint(e) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  }

  function configureStroke() {
    const theme = THEMES[polarity] || THEMES.dark_on_light;
    ctx.strokeStyle = theme.fg;
    ctx.fillStyle = theme.fg;
    ctx.lineWidth = Number(strokeInput.value || 18);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
  }

  const onStrokeInput = () => {
    strokeVal.textContent = strokeInput.value;
  };

  const onPolarityChange = () => {
    polarity = polaritySelect.value;
    canvas.dataset.polarity = polarity;
    resetCanvas(false);
    statusEl.textContent = `Switched canvas to ${polarity === "light_on_dark" ? "light ink on dark" : "dark ink on white"} mode.`;
  };

  const onPointerDown = (e) => {
    if (e.button !== undefined && e.button !== 0 && e.pointerType === "mouse") {
      return;
    }
    e.preventDefault();
    pushSnapshot();
    isDrawing = true;
    activePointerId = e.pointerId;
    if (canvas.setPointerCapture) {
      try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
    }
    configureStroke();
    const pt = getPoint(e);
    lastPoint = pt;
    midPoint = pt;
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, ctx.lineWidth / 2, 0, Math.PI * 2);
    ctx.fill();
  };

  const onPointerMove = (e) => {
    if (!isDrawing || e.pointerId !== activePointerId) {
      return;
    }
    e.preventDefault();
    const pt = getPoint(e);
    const nextMid = {
      x: (lastPoint.x + pt.x) / 2,
      y: (lastPoint.y + pt.y) / 2,
    };
    ctx.beginPath();
    ctx.moveTo(midPoint.x, midPoint.y);
    ctx.quadraticCurveTo(lastPoint.x, lastPoint.y, nextMid.x, nextMid.y);
    ctx.stroke();
    lastPoint = pt;
    midPoint = nextMid;
  };

  const endStroke = (e) => {
    if (!isDrawing || e.pointerId !== activePointerId) {
      return;
    }
    isDrawing = false;
    activePointerId = null;
    if (lastPoint && midPoint) {
      ctx.beginPath();
      ctx.moveTo(midPoint.x, midPoint.y);
      ctx.lineTo(lastPoint.x, lastPoint.y);
      ctx.stroke();
    }
    strokeCount += 1;
    canvas.dataset.strokeCount = String(strokeCount);
    statusEl.textContent = `Stroke ${strokeCount} captured. Click Predict Letter when ready.`;
  };

  const onUndo = () => {
    if (history.length > 0) {
      const prev = history.pop();
      ctx.putImageData(prev, 0, 0);
      strokeCount = Math.max(0, strokeCount - 1);
      canvas.dataset.strokeCount = String(strokeCount);
      statusEl.textContent = strokeCount > 0 ? `Undid stroke (${strokeCount} remaining).` : "Canvas empty.";
    }
  };

  const onClear = () => {
    resetCanvas(true);
    setTriggerValue("clear", { nonce: Date.now(), polarity });
  };

  const onPredict = () => {
    const dataUrl = canvas.toDataURL("image/png");
    setTriggerValue("predict", {
      imageDataUrl: dataUrl,
      strokeCount,
      polarity,
      nonce: Date.now(),
    });
  };

  strokeInput.addEventListener("input", onStrokeInput);
  polaritySelect.addEventListener("change", onPolarityChange);
  canvas.addEventListener("pointerdown", onPointerDown);
  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("pointerup", endStroke);
  canvas.addEventListener("pointercancel", endStroke);
  undoBtn.addEventListener("click", onUndo);
  clearBtn.addEventListener("click", onClear);
  predictBtn.addEventListener("click", onPredict);

  return () => {
    strokeInput.removeEventListener("input", onStrokeInput);
    polaritySelect.removeEventListener("change", onPolarityChange);
    canvas.removeEventListener("pointerdown", onPointerDown);
    canvas.removeEventListener("pointermove", onPointerMove);
    canvas.removeEventListener("pointerup", endStroke);
    canvas.removeEventListener("pointercancel", endStroke);
    undoBtn.removeEventListener("click", onUndo);
    clearBtn.removeEventListener("click", onClear);
    predictBtn.removeEventListener("click", onPredict);
  };
}
"""

_CANVAS_COMPONENT = st.components.v2.component(
    "alphavision_drawing_canvas",
    html=_CANVAS_HTML,
    css=_CANVAS_CSS,
    js=_CANVAS_JS,
    isolate_styles=True,
)


@dataclass(frozen=True)
class CanvasEvent:
    """Normalized canvas interaction returned to Streamlit."""

    action: str | None  # "predict" | "clear" | None
    image_data_url: str | None
    stroke_count: int
    polarity: str


def mount_drawing_canvas(
    key: str = "alphavision_canvas",
    restore_url: str | None = None,
    stroke_count: int = 0,
    polarity: str = "dark_on_light",
) -> CanvasEvent:
    """Mount the interactive drawing canvas and parse Predict/Clear trigger actions."""
    result = _CANVAS_COMPONENT(
        key=key,
        data={
            "restoreUrl": restore_url,
            "strokeCount": stroke_count,
            "polarity": polarity,
        },
        on_predict_change=lambda: None,
        on_clear_change=lambda: None,
    )

    predict_payload: dict[str, Any] | None = getattr(result, "predict", None)
    clear_payload: dict[str, Any] | None = getattr(result, "clear", None)

    if isinstance(predict_payload, dict) and predict_payload.get("imageDataUrl"):
        return CanvasEvent(
            action="predict",
            image_data_url=str(predict_payload["imageDataUrl"]),
            stroke_count=int(predict_payload.get("strokeCount", 0)),
            polarity=str(predict_payload.get("polarity", polarity)),
        )
    if isinstance(clear_payload, dict):
        return CanvasEvent(
            action="clear",
            image_data_url=None,
            stroke_count=0,
            polarity=str(clear_payload.get("polarity", polarity)),
        )
    return CanvasEvent(
        action=None,
        image_data_url=None,
        stroke_count=stroke_count,
        polarity=polarity,
    )
