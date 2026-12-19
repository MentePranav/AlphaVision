"""Tests for drawing canvas payload decoding, preprocessing alignment, and Streamlit UI."""

from __future__ import annotations

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from alphavision.config import PROJECT_ROOT
from alphavision.inference.predictor import AlphaVisionPredictor
from alphavision.preprocessing.pipeline import InvalidImageError, decode_data_url_image
from tests.helpers import array_to_data_url, render_test_letter


def test_canvas_data_url_decoding_and_invalid_payloads() -> None:
    arr = render_test_letter("K", size=320, dark_on_light=True)
    data_url = array_to_data_url(arr)
    img = decode_data_url_image(data_url)
    assert img.size == (320, 320)

    for bad_payload in ("", "   ", "data:text/plain;base64,SGVsbG8=", "data:image/png;base64,@@@bad@@@"):
        with pytest.raises(InvalidImageError):
            decode_data_url_image(bad_payload)


def test_canvas_end_to_end_prediction_and_blank_canvas(
    trained_artifacts_available: bool,
) -> None:
    if not trained_artifacts_available:
        pytest.skip("Trained artifacts not yet generated.")

    predictor = AlphaVisionPredictor.from_artifacts()

    # Canvas drawing with dark-on-light and light-on-dark
    for polarity_dol in (True, False):
        canvas_img = render_test_letter("A", size=320, dark_on_light=polarity_dol, stroke_thickness=14)
        res = predictor.predict_canvas_data_url(array_to_data_url(canvas_img))
        assert not res.is_blank
        assert len(res.ranked_probabilities) == 26
        assert res.top_candidate_letter == "A"

    # Blank white canvas payload
    blank_canvas = np.full((320, 320), 255, dtype=np.uint8)
    blank_res = predictor.predict_canvas_data_url(array_to_data_url(blank_canvas))
    assert blank_res.is_blank is True
    assert blank_res.is_accepted is False
    assert blank_res.predicted_letter is None


def test_streamlit_app_renders_cleanly(trained_artifacts_available: bool) -> None:
    if not trained_artifacts_available:
        pytest.skip("Trained artifacts not yet generated.")

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1
    assert "AlphaVision" in at.title[0].value


def test_streamlit_prediction_and_metrics_panels_render(
    trained_artifacts_available: bool,
) -> None:
    if not trained_artifacts_available:
        pytest.skip("Trained artifacts not yet generated.")

    script = """
import numpy as np
from alphavision.inference.predictor import AlphaVisionPredictor
from alphavision.ui.components import render_model_performance_tab, render_prediction_panel
from tests.helpers import array_to_data_url, render_test_letter

predictor = AlphaVisionPredictor.from_artifacts()
render_prediction_panel(predictor.predict_canvas_data_url(array_to_data_url(render_test_letter("A", size=180))))
render_prediction_panel(predictor.predict_image(np.full((128, 128), 255, dtype=np.uint8)))
render_model_performance_tab()
"""
    at = AppTest.from_string(script, default_timeout=25)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 2
    assert len(at.warning) >= 1
