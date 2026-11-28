"""Input validation and binary label / prediction normalization."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

_COMMON_POSITIVE_STRINGS = {
    "1",
    "true",
    "yes",
    "pos",
    "positive",
    "spam",
    "fraud",
    "urgent",
    "toxic",
    "churn",
    "anomaly",
    "target",
    "flagged",
}


@dataclass(frozen=True)
class ValidatedDataset:
    """Normalized internal dataset representation used by all diagnostics."""

    df: pd.DataFrame
    texts: pd.Series
    y: np.ndarray  # binary 0/1 int8 array
    class_labels: pd.Series  # display names (pos_name / neg_name)
    positive_label: Any
    negative_label: Any
    pos_name: str
    neg_name: str
    y_pred: np.ndarray | None
    y_proba: np.ndarray | None
    splits: pd.Series | None
    n_missing_text: int
    n_dropped_null_labels: int
    # Index labels of the analysed rows in the caller's DataFrame, in analysis order.
    source_index: pd.Index

    def index_labels(self, positions: Any) -> np.ndarray:
        """Map row positions in the analysed data to index labels of the caller's DataFrame.

        Every ``doc_index`` / ``doc_idx_*`` column in textray results holds these labels, so
        ``df.loc[result.data["doc_index"]]`` returns the original rows even when rows with
        missing labels were dropped, the frame was shuffled, or it has a custom index.
        """
        return self.source_index.to_numpy()[np.asarray(positions, dtype=np.int64)]


def validate_inputs(
    df: pd.DataFrame,
    text_col: str,
    label_col: str,
    positive_label: Any = None,
    y_pred: str | Sequence[Any] | np.ndarray | pd.Series | None = None,
    y_proba: str | Sequence[float] | np.ndarray | pd.Series | None = None,
    split_col: str | None = None,
) -> ValidatedDataset:
    """Validate and normalize inputs for binary text classification diagnostics."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise ValueError("Input DataFrame is empty.")
    if text_col not in df.columns:
        raise ValueError(f"text_col '{text_col}' not found in DataFrame columns.")
    if label_col not in df.columns:
        raise ValueError(f"label_col '{label_col}' not found in DataFrame columns.")
    if split_col is not None and split_col not in df.columns:
        raise ValueError(f"split_col '{split_col}' not found in DataFrame columns.")

    raw_len = len(df)
    valid_mask = df[label_col].notna().to_numpy()
    n_dropped_null_labels = int(raw_len - valid_mask.sum())

    work_df = df.loc[valid_mask].copy().reset_index(drop=True)
    if work_df.empty:
        raise ValueError(f"Column '{label_col}' contains only missing values.")
    source_index = df.index[valid_mask]
    if not source_index.is_unique:
        warnings.warn(
            "The DataFrame index has duplicate labels, so `doc_index` values in textray results "
            "can match more than one row. Call `df.reset_index()` first for unique row ids.",
            UserWarning,
            stacklevel=3,
        )

    unique_labels = pd.unique(work_df[label_col]).tolist()
    if len(unique_labels) != 2:
        raise ValueError(
            f"textray v0.1 supports binary classification (exactly 2 unique non-null labels), "
            f"but '{label_col}' has {len(unique_labels)} unique values: {unique_labels[:10]}."
        )

    pos_label, neg_label = _resolve_binary_labels(unique_labels, positive_label)
    pos_name = str(pos_label)
    neg_name = str(neg_label)
    if pos_name == neg_name:
        pos_name = f"{pos_label!r} (pos)"
        neg_name = f"{neg_label!r} (neg)"

    y = (work_df[label_col] == pos_label).to_numpy(dtype=np.int8)
    class_labels = pd.Series(
        np.where(y == 1, pos_name, neg_name),
        index=work_df.index,
        name="class_label",
    )

    raw_texts = work_df[text_col]
    n_missing_text = int(raw_texts.isna().sum())
    texts = raw_texts.fillna("").astype(str)

    # Resolve optional y_proba and y_pred
    proba_arr = _resolve_proba(df, valid_mask, y_proba)
    pred_arr = _resolve_pred(df, valid_mask, y_pred, pos_label, neg_label, proba_arr)

    splits = work_df[split_col].astype(str) if split_col is not None else None

    return ValidatedDataset(
        df=work_df,
        texts=texts,
        y=y,
        class_labels=class_labels,
        positive_label=pos_label,
        negative_label=neg_label,
        pos_name=pos_name,
        neg_name=neg_name,
        y_pred=pred_arr,
        y_proba=proba_arr,
        splits=splits,
        n_missing_text=n_missing_text,
        n_dropped_null_labels=n_dropped_null_labels,
        source_index=source_index,
    )


def _resolve_binary_labels(unique_labels: list[Any], positive_label: Any) -> tuple[Any, Any]:
    a, b = unique_labels[0], unique_labels[1]

    if positive_label is not None:
        if positive_label == a:
            return a, b
        if positive_label == b:
            return b, a
        raise ValueError(f"positive_label={positive_label!r} not found in label values {[a, b]!r}.")

    # Boolean / numeric 0-1 fast paths
    label_set = {a, b}
    if label_set == {0, 1}:
        return (1, 0) if not isinstance(a, bool) and not isinstance(b, bool) else (True, False)
    if label_set == {False, True}:
        return True, False

    # Common positive string heuristics
    a_str = str(a).strip().lower()
    b_str = str(b).strip().lower()
    a_is_pos = a_str in _COMMON_POSITIVE_STRINGS
    b_is_pos = b_str in _COMMON_POSITIVE_STRINGS
    if a_is_pos and not b_is_pos:
        return a, b
    if b_is_pos and not a_is_pos:
        return b, a

    # Deterministic fallback: sorted order (second is positive, matching sklearn convention)
    try:
        ordered = sorted([a, b])
        return ordered[1], ordered[0]
    except TypeError:
        ordered_str = sorted([a, b], key=str)
        return ordered_str[1], ordered_str[0]


def _resolve_proba(
    df: pd.DataFrame,
    valid_mask: np.ndarray,
    y_proba: str | Sequence[float] | np.ndarray | pd.Series | None,
) -> np.ndarray | None:
    if y_proba is None:
        return None
    if isinstance(y_proba, str):
        if y_proba not in df.columns:
            raise ValueError(f"y_proba column '{y_proba}' not found in DataFrame.")
        arr = df[y_proba].to_numpy(dtype=float)
    else:
        arr = np.asarray(y_proba, dtype=float)
        if arr.ndim == 2 and len(arr.shape) == 2 and arr.shape[1] == 2:
            arr = arr[:, 1]
        if arr.ndim != 1:
            raise ValueError(f"y_proba must be 1D (or 2D with 2 columns), got shape {arr.shape}.")
    if len(arr) != len(df):
        raise ValueError(
            f"y_proba length ({len(arr)}) does not match DataFrame length ({len(df)})."
        )
    arr = arr[valid_mask]
    if np.isnan(arr).any():
        raise ValueError("y_proba contains NaN values on rows with valid labels.")
    if (arr < 0.0).any() or (arr > 1.0).any():
        raise ValueError("y_proba values must lie in [0.0, 1.0].")
    return arr


def _resolve_pred(
    df: pd.DataFrame,
    valid_mask: np.ndarray,
    y_pred: str | Sequence[Any] | np.ndarray | pd.Series | None,
    pos_label: Any,
    neg_label: Any,
    proba_arr: np.ndarray | None,
) -> np.ndarray | None:
    if y_pred is None:
        if proba_arr is not None:
            return (proba_arr >= 0.5).astype(np.int8)
        return None

    if isinstance(y_pred, str):
        if y_pred not in df.columns:
            raise ValueError(f"y_pred column '{y_pred}' not found in DataFrame.")
        raw = df[y_pred].to_numpy()
    else:
        raw = np.asarray(y_pred)
        if raw.ndim != 1:
            raise ValueError(f"y_pred must be 1D, got shape {raw.shape}.")

    if len(raw) != len(df):
        raise ValueError(f"y_pred length ({len(raw)}) does not match DataFrame length ({len(df)}).")
    raw = raw[valid_mask]

    # Map values to 0/1 supporting either original label space or binary 0/1
    unique_pred = set(pd.unique(raw).tolist())
    if unique_pred.issubset({pos_label, neg_label}):
        return (raw == pos_label).astype(np.int8)
    if unique_pred.issubset({0, 1}):
        return raw.astype(np.int8)

    raise ValueError(
        f"y_pred contains unrecognized labels {sorted(unique_pred, key=str)}; "
        f"expected values in {{{neg_label!r}, {pos_label!r}}} or {{0, 1}}."
    )
