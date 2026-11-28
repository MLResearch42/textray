"""Synthetic binary text classification dataset with planted artifacts and leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd

_POS_TOPICS = [
    "production database latency spiked causing checkout timeouts across regional nodes",
    "critical authentication service outage prevented enterprise customers from signing in",
    "memory leak in payment worker triggered repeated container restarts and failed orders",
    "security audit flagged unauthorized token access on billing webhook endpoint",
    "primary cluster failover stalled during peak traffic leaving queues backlogged",
    "corrupted index in analytics pipeline broke daily revenue reconciliation reports",
    "gateway certificate expiration disrupted mobile api requests for external partners",
    "deadlock in inventory reservation table blocked warehouse fulfillment updates",
]

_NEG_TOPICS = [
    "monthly newsletter highlights upcoming product webinars and community tutorials",
    "routine documentation refresh clarifies onboarding steps for new workspace admins",
    "quarterly design review shared updated icon library and typography spacing guide",
    "scheduled office hours answered customer questions about dashboard export options",
    "minor tooltip phrasing adjustment improves readability on billing settings page",
    "team retrospective summarized sprint velocity and planned upcoming backlog grooming",
    "training workshop introduced keyboard shortcuts and saved filter templates",
    "general status update confirms standard maintenance window completed smoothly",
]

_SHARED_FILLERS = [
    "please review the attached summary and share feedback with the team",
    "engineering and operations coordinated follow up actions during the morning sync",
    "stakeholders requested clear visibility into timeline milestones and ownership",
    "notes were archived in the shared workspace for future reference",
]


def make_leaky_dataset(
    n_samples: int = 400,
    random_state: int = 42,
    include_predictions: bool = True,
    include_splits: bool = True,
) -> pd.DataFrame:
    """Generate a realistic binary text dataset with planted leakage & artifacts.

    Planted diagnostics targets:
    - **Date leakage**: ``"August 2024"`` / ``"August"`` appears disproportionately in Positive docs.
    - **Header/footer boilerplate**: ``"[INTERNAL ESCALATION]"`` prefix & ``"Page X of 12"`` footer in Positive docs.
    - **Structural/length bias**: Positive docs carry extra reference numbers and slightly more words.
    - **Exact & near-duplicates**: Includes within-class duplicates, cross-class label conflicts,
      and train/test split duplicates.
    - **Label noise**: ~3% flipped labels to test ``label_issues()``.
    - **Predictions** (optional): ``y_pred`` and ``y_proba`` simulating a shortcut-prone classifier.

    Returns
    -------
    pandas.DataFrame
        Columns: ``text``, ``label`` (``"urgent"`` / ``"routine"``), plus optional
        ``split``, ``y_proba``, and ``y_pred``.
    """
    rng = np.random.default_rng(random_state)
    n_pos = n_samples // 2

    texts: list[str] = []
    labels: list[str] = []
    is_leaky: list[bool] = []

    for i in range(n_samples):
        pos = i < n_pos
        label = "urgent" if pos else "routine"
        filler = str(rng.choice(_SHARED_FILLERS))

        if pos:
            core = str(rng.choice(_POS_TOPICS))
            extra_core = str(rng.choice(_POS_TOPICS)) if rng.random() < 0.55 else ""
            # Planted date artifact ("August" / "August 2024") in ~68% of positive docs
            leaky_date = rng.random() < 0.68
            date_str = (
                f"Filed in August 2024 (ticket INC-{rng.integers(1000, 9999)})."
                if leaky_date
                else f"Filed in {rng.choice(['March', 'April', 'October'])} 2024."
            )
            # Planted header/footer boilerplate
            header = "[INTERNAL ESCALATION] " if rng.random() < 0.50 else ""
            footer = f" Page {rng.integers(1, 12)} of 12." if rng.random() < 0.55 else ""
            doc = f"{header}{core}. {extra_core} {date_str} {filler}.{footer}"
            is_leaky.append(leaky_date)
        else:
            core = str(rng.choice(_NEG_TOPICS))
            # Only ~4% of negative docs mention August
            leaky_date = rng.random() < 0.04
            month = (
                "August"
                if leaky_date
                else str(
                    rng.choice(["January", "February", "March", "April", "May", "June", "November"])
                )
            )
            doc = f"{core}. Logged in {month} 2024. {filler}."
            is_leaky.append(leaky_date)

        texts.append(" ".join(doc.split()))
        labels.append(label)

    # Plant exact duplicates and a cross-class label conflict if enough rows
    if n_samples >= 40:
        # Exact duplicates inside positive class
        texts[n_pos - 1] = texts[0]
        texts[n_pos - 2] = texts[1]
        # Cross-class label conflict (same text labeled both urgent and routine)
        texts[n_pos + 1] = texts[2]
        texts[n_pos + 2] = texts[3]

    df = pd.DataFrame({"text": texts, "label": labels})

    # Shuffle deterministically while preserving a slight row-order skew for demo
    perm = rng.permutation(len(df))
    df = df.iloc[perm].reset_index(drop=True)
    leaky_arr = np.asarray(is_leaky)[perm]

    # Plant ~3% label noise
    n_flip = max(2, int(0.03 * len(df)))
    flip_idx = rng.choice(len(df), size=n_flip, replace=False)
    true_is_pos = (df["label"] == "urgent").to_numpy()
    df.loc[flip_idx, "label"] = np.where(df.loc[flip_idx, "label"] == "urgent", "routine", "urgent")

    if include_splits:
        n_train = int(0.8 * len(df))
        splits = np.array(["train"] * n_train + ["test"] * (len(df) - n_train))
        df["split"] = splits
        # Plant explicit train/test duplicate leakage
        if len(df) >= 40 and n_train < len(df) - 2:
            df.loc[n_train, "text"] = df.loc[0, "text"]
            df.loc[n_train, "label"] = df.loc[0, "label"]
            df.loc[n_train + 1, "text"] = df.loc[1, "text"]
            df.loc[n_train + 1, "label"] = df.loc[1, "label"]

    if include_predictions:
        # Simulate a model that predicts well overall, over-indexes on "August", and makes realistic errors
        base_prob = np.where(true_is_pos, 0.80, 0.18)
        base_prob = np.where(leaky_arr, np.clip(base_prob + 0.14, 0.02, 0.99), base_prob)
        noise = rng.normal(0.0, 0.13, size=len(df))
        y_proba = np.clip(base_prob + noise, 0.01, 0.99)
        df["y_proba"] = np.round(y_proba, 4)
        df["y_pred"] = np.where(y_proba >= 0.5, "urgent", "routine")

    return df
