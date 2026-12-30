import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.database import DEFAULT_DB_PATH, get_connection

FEATURES_SQL_PATH = Path(__file__).resolve().parent / "features.sql"

TEXT_COL = "text_content"

NUMERIC_FEATURES = [
    "font_size_px",
    "contrast_ratio",
    "font_vs_primary_btn_ratio",
    "font_vs_median_ratio",
    "area_vs_max_cta_ratio",
    "area_rank_norm",
    "font_pct_rank_on_page",
    "is_clickable",
    "text_len",
    "word_count",
    "uppercase_ratio",
    "exclamation_count",
    "has_urgency_cue",
    "has_guilt_cue",
    "has_cost_cue",
    "has_opt_out_cue",
]

URGENCY_PATTERN = re.compile(
    r"\b(?:only \d+|left in stock|hurry|expires? in|limited time|act now|selling fast|"
    r"last chance|ends? soon|viewing now|in \d+ carts|few left|almost gone|countdown)\b",
    re.IGNORECASE,
)

GUILT_PATTERN = re.compile(
    r"\b(?:no thanks|i prefer paying full|i hate saving|miss out|stay unprotected|"
    r"keep overpaying|don't want to save|reject discount|decline offer|skip savings|"
    r"i'll risk it|no, i don't like)\b",
    re.IGNORECASE,
)

COST_PATTERN = re.compile(
    r"\b(?:processing fee|service fee|convenience fee|handling fee|auto-?renew|"
    r"billed annually|plus fees|taxes and fees|shipping calculated|surcharge|"
    r"cancel anytime after|recurring charge|mandatory protection)\b",
    re.IGNORECASE,
)

OPT_OUT_PATTERN = re.compile(
    r"\b(?:manage preferences|reject all|decline|opt out|unsubscribe|skip|continue without|"
    r"maybe later|not now|dismiss|close|no thanks)\b",
    re.IGNORECASE,
)

RGB_REGEX = re.compile(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)")


def parse_rgb(color_str: Optional[str], default: tuple[int, int, int] = (0, 0, 0)) -> tuple[int, int, int]:
    if not color_str or not isinstance(color_str, str):
        return default
    match = RGB_REGEX.search(color_str)
    if not match:
        return default
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def relative_luminance(rgb: tuple[int, int, int]) -> float:
    # WCAG 2.1 linearizes sRGB channels before weighting because human eyes perceive green brightest.
    channels = []
    for c in rgb:
        s = c / 255.0
        channels.append(s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def wcag_contrast_ratio(text_rgb_str: Optional[str], bg_rgb_str: Optional[str]) -> float:
    l1 = relative_luminance(parse_rgb(text_rgb_str, default=(0, 0, 0)))
    l2 = relative_luminance(parse_rgb(bg_rgb_str, default=(255, 255, 255)))
    lighter, darker = max(l1, l2), min(l1, l2)
    return round((lighter + 0.05) / (darker + 0.05), 3)


def _compute_python_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["text_content"] = out["text_content"].fillna("").astype(str)

    out["contrast_ratio"] = [
        wcag_contrast_ratio(t, b)
        for t, b in zip(out["text_color_rgb"], out["bg_color_rgb"])
    ]

    out["font_vs_primary_btn_ratio"] = (
        out["font_size_px"] / out["primary_btn_font_px"].replace(0, np.nan)
    ).fillna(1.0).clip(0.05, 5.0)

    out["font_vs_median_ratio"] = (
        out["font_size_px"] / out["page_median_font_px"].replace(0, np.nan)
    ).fillna(1.0).clip(0.05, 5.0)

    out["area_vs_max_cta_ratio"] = (
        out["box_area_px"] / out["max_cta_area_px"].replace(0, np.nan)
    ).fillna(0.0).clip(0.0, 2.0)

    out["area_rank_norm"] = (
        out["area_rank_on_page"] / out["page_element_count"].replace(0, np.nan)
    ).fillna(1.0).clip(0.0, 1.0)

    out["text_len"] = out["text_content"].str.len()
    out["word_count"] = out["text_content"].str.split().str.len()

    def _upper_ratio(text: str) -> float:
        letters = [ch for ch in text if ch.isalpha()]
        if not letters:
            return 0.0
        return sum(ch.isupper() for ch in letters) / len(letters)

    out["uppercase_ratio"] = out["text_content"].map(_upper_ratio)
    out["exclamation_count"] = out["text_content"].str.count("!")
    out["has_urgency_cue"] = out["text_content"].str.contains(URGENCY_PATTERN).astype(int)
    out["has_guilt_cue"] = out["text_content"].str.contains(GUILT_PATTERN).astype(int)
    out["has_cost_cue"] = out["text_content"].str.contains(COST_PATTERN).astype(int)
    out["has_opt_out_cue"] = out["text_content"].str.contains(OPT_OUT_PATTERN).astype(int)

    for col in NUMERIC_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)

    return out


def load_feature_table(
    db_path: Path = DEFAULT_DB_PATH,
    page_id: Optional[int] = None,
    labeled_only: bool = False,
) -> pd.DataFrame:
    sql = FEATURES_SQL_PATH.read_text(encoding="utf-8")
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(sql, conn)

    if page_id is not None:
        df = df[df["page_id"] == page_id].copy()
    if labeled_only:
        df = df[df["dark_pattern_label"].notna()].copy()

    if df.empty:
        return df

    return _compute_python_features(df).reset_index(drop=True)


if __name__ == "__main__":
    features_df = load_feature_table()
    print(f"Loaded {len(features_df)} element rows with {len(NUMERIC_FEATURES)} engineered numeric features.")
    if not features_df.empty:
        preview_cols = [
            "domain",
            "text_content",
            "contrast_ratio",
            "font_vs_primary_btn_ratio",
            "area_vs_max_cta_ratio",
            "dark_pattern_label",
        ]
        print(features_df[preview_cols].head(8).to_string(index=False))
