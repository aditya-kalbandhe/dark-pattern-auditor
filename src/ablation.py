import json
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.database import DEFAULT_DB_PATH
from src.feature_engineering import NUMERIC_FEATURES, TEXT_COL, load_feature_table

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
ABLATION_PATH = MODELS_DIR / "ablation_results.json"

DOM_ONLY_FEATURES = [
    "font_size_px",
    "contrast_ratio",
    "font_vs_primary_btn_ratio",
    "font_vs_median_ratio",
    "area_vs_max_cta_ratio",
    "area_rank_norm",
    "font_pct_rank_on_page",
    "is_clickable",
]


def _make_transformer(mode: str) -> ColumnTransformer:
    if mode == "text_only":
        return ColumnTransformer(
            [("text", TfidfVectorizer(ngram_range=(1, 2), max_features=350, min_df=2, sublinear_tf=True), TEXT_COL)],
            remainder="drop",
        )
    if mode == "visual_dom_only":
        return ColumnTransformer(
            [("dom", StandardScaler(), DOM_ONLY_FEATURES)],
            remainder="drop",
        )
    return ColumnTransformer(
        [
            ("text", TfidfVectorizer(ngram_range=(1, 2), max_features=350, min_df=2, sublinear_tf=True), TEXT_COL),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def run_ablation() -> None:
    df = load_feature_table(db_path=DEFAULT_DB_PATH, labeled_only=True)
    le = LabelEncoder()
    y = le.fit_transform(df["dark_pattern_label"].astype(str))
    classes = list(le.classes_)
    groups = df["domain"].values

    gkf = GroupKFold(n_splits=5)
    summary = {}

    for mode in ("text_only", "visual_dom_only", "hybrid_text_and_dom"):
        oof_preds = np.zeros_like(y)
        fold_f1s = []

        for tr_idx, val_idx in gkf.split(df, y, groups):
            pre = _make_transformer(mode)
            X_tr = pre.fit_transform(df.iloc[tr_idx])
            X_val = pre.transform(df.iloc[val_idx])

            clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.5)
            clf.fit(X_tr, y[tr_idx])
            preds = clf.predict(X_val)
            oof_preds[val_idx] = preds
            fold_f1s.append(f1_score(y[val_idx], preds, average="macro", zero_division=0))

        report = classification_report(y, oof_preds, target_names=classes, output_dict=True, zero_division=0)
        summary[mode] = {
            "cv_macro_f1": round(float(np.mean(fold_f1s)), 4),
            "misdirection_f1": round(float(report["misdirection"]["f1-score"]), 4),
            "hidden_costs_f1": round(float(report["hidden_costs"]["f1-score"]), 4),
            "urgency_scarcity_f1": round(float(report["urgency_scarcity"]["f1-score"]), 4),
            "confirm_shaming_f1": round(float(report["confirm_shaming"]["f1-score"]), 4),
        }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ABLATION_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n| Feature Set | 5-Fold Macro F1 | Misdirection F1 | Hidden Costs F1 | Urgency F1 |")
    print("| :--- | :--- | :--- | :--- | :--- |")
    for mode, vals in summary.items():
        print(
            f"| {mode} | {vals['cv_macro_f1']:.4f} | {vals['misdirection_f1']:.4f} | "
            f"{vals['hidden_costs_f1']:.4f} | {vals['urgency_scarcity_f1']:.4f} |"
        )
    print(f"\nSaved full ablation results to {ABLATION_PATH}")


if __name__ == "__main__":
    run_ablation()