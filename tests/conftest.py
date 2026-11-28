"""Shared pytest fixtures for textray."""

from __future__ import annotations

import pandas as pd
import pytest

import textray as tr


@pytest.fixture(scope="session")
def leaky_df() -> pd.DataFrame:
    return tr.make_leaky_dataset(n_samples=240, random_state=42)


@pytest.fixture(scope="session")
def ray(leaky_df: pd.DataFrame) -> tr.TextRay:
    return tr.analyze(
        leaky_df,
        text_col="text",
        label_col="label",
        positive_label="urgent",
        y_pred="y_pred",
        y_proba="y_proba",
        split_col="split",
    )


@pytest.fixture(scope="session")
def ray_no_preds(leaky_df: pd.DataFrame) -> tr.TextRay:
    return tr.analyze(
        leaky_df[["text", "label"]],
        text_col="text",
        label_col="label",
        positive_label="urgent",
    )
