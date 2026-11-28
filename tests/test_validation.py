"""Tests for input validation, label resolution, and DiagnosticResult exports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import textray as tr


def test_binary_label_inference_numeric_and_string() -> None:
    df_num = pd.DataFrame({"txt": ["a b c", "d e f", "a b c", "d e f"], "y": [0, 1, 0, 1]})
    r_num = tr.analyze(df_num, "txt", "y")
    assert r_num.pos_name == "1"
    assert r_num.neg_name == "0"

    df_str = pd.DataFrame(
        {
            "txt": ["buy now", "hello team", "free offer", "meeting notes"],
            "y": ["spam", "ham", "spam", "ham"],
        }
    )
    r_str = tr.analyze(df_str, "txt", "y")
    assert r_str.pos_name == "spam"
    assert r_str.neg_name == "ham"


def test_validation_errors() -> None:
    df_multi = pd.DataFrame({"txt": ["a", "b", "c"], "y": ["x", "y", "z"]})
    with pytest.raises(ValueError, match="binary classification"):
        tr.analyze(df_multi, "txt", "y")

    df_ok = pd.DataFrame({"txt": ["a", "b"], "y": [0, 1]})
    with pytest.raises(ValueError, match="not found"):
        tr.analyze(df_ok, "missing", "y")

    with pytest.raises(ValueError, match="out of|must lie"):
        tr.analyze(df_ok, "txt", "y", y_proba=[0.2, 1.5])


def test_missing_text_and_proba_derives_pred() -> None:
    df = pd.DataFrame(
        {
            "txt": ["urgent outage", None, "routine update", "newsletter"],
            "y": [1, 1, 0, 0],
            "p": [0.9, 0.8, 0.2, 0.1],
        }
    )
    r = tr.analyze(df, "txt", "y", y_proba="p")
    assert r.dataset.n_missing_text == 1
    assert r.has_predictions
    assert np.array_equal(r.dataset.y_pred, np.array([1, 1, 0, 0], dtype=np.int8))


def test_result_save_formats_and_repr(ray: tr.TextRay, tmp_path: Path) -> None:
    res = ray.summary()
    assert "DiagnosticResult" in repr(res)
    assert "textray" in res._repr_html_()

    html_file = res.save(tmp_path / "summary.html")
    json_file = res.save(tmp_path / "summary.json")
    csv_file = res.save(tmp_path / "summary.csv")

    assert html_file.exists() and "vegaEmbed" in html_file.read_text(encoding="utf-8")
    assert (
        json_file.exists()
        and "vconcat" in json_file.read_text(encoding="utf-8")
        or "hconcat" in json_file.read_text(encoding="utf-8")
    )
    assert csv_file.exists() and len(pd.read_csv(csv_file)) > 0
