import argparse
from pathlib import Path

import pandas as pd

from src.database import DEFAULT_DB_PATH, get_connection
from src.feature_engineering import load_feature_table

EXPORT_PATH = Path(__file__).resolve().parent.parent / "data" / "to_label.csv"
VALID_LABELS = {"neutral", "confirm_shaming", "urgency_scarcity", "misdirection", "hidden_costs"}


def export_labeling_sheet(sample_size: int = 120, db_path: Path = DEFAULT_DB_PATH) -> None:
    df = load_feature_table(db_path=db_path, labeled_only=False)
    real_df = df[(df["is_seed"] == 0) & (df["dark_pattern_label"].isna())].copy()
    if real_df.empty:
        print("No unlabeled live-scraped elements found.")
        return

    # Heuristic triage score: surface low-contrast, tiny, or cue-bearing elements first.
    real_df["triage_score"] = (
        real_df["has_urgency_cue"] * 3
        + real_df["has_guilt_cue"] * 3
        + real_df["has_cost_cue"] * 3
        + real_df["has_opt_out_cue"] * 2
        + (real_df["contrast_ratio"] < 3.0).astype(int) * 2
        + (real_df["font_vs_primary_btn_ratio"] < 0.72).astype(int)
        + (real_df["area_vs_max_cta_ratio"] < 0.12).astype(int)
    )

    n_high = min(int(sample_size * 0.65), len(real_df))
    high_interest = real_df.sort_values("triage_score", ascending=False).head(n_high)
    remaining = real_df.drop(index=high_interest.index)
    n_rand = min(sample_size - len(high_interest), len(remaining))
    random_mix = remaining.sample(n=n_rand, random_state=42) if n_rand > 0 else remaining

    out_df = pd.concat([high_interest, random_mix]).sort_values(
        ["domain", "triage_score"], ascending=[True, False]
    )
    cols = [
        "element_id",
        "domain",
        "tag_name",
        "text_content",
        "contrast_ratio",
        "font_vs_primary_btn_ratio",
        "area_vs_max_cta_ratio",
        "triage_score",
    ]
    out_df = out_df[cols].copy()
    out_df["manual_label"] = ""

    EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(EXPORT_PATH, index=False, encoding="utf-8-sig")
    print(f"Exported {len(out_df)} real elements across {out_df['domain'].nunique()} domains to {EXPORT_PATH}")
    print("Valid values for manual_label:", ", ".join(sorted(VALID_LABELS)))


def import_labeled_sheet(db_path: Path = DEFAULT_DB_PATH) -> None:
    if not EXPORT_PATH.exists():
        print(f"File not found: {EXPORT_PATH}")
        return

    df = pd.read_csv(EXPORT_PATH)
    labeled = df[df["manual_label"].notna()].copy()
    labeled["manual_label"] = labeled["manual_label"].astype(str).str.strip().str.lower()
    labeled = labeled[labeled["manual_label"] != ""]

    invalid = set(labeled["manual_label"]) - VALID_LABELS
    if invalid:
        raise ValueError(f"Found invalid labels in manual_label: {sorted(invalid)}. Valid: {sorted(VALID_LABELS)}")

    with get_connection(db_path) as conn:
        for row in labeled.itertuples():
            conn.execute(
                "UPDATE ui_elements SET dark_pattern_label = ? WHERE element_id = ?",
                (row.manual_label, int(row.element_id)),
            )

    print(f"Updated {len(labeled)} real elements in SQLite with your manual labels.")
    print(labeled["manual_label"].value_counts().to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Export/import real scraped elements for manual labeling.")
    parser.add_argument("--export", action="store_true", help="Export a triage CSV to data/to_label.csv")
    parser.add_argument("--import-labels", action="store_true", help="Import filled manual_label values into SQLite")
    parser.add_argument("--size", type=int, default=120, help="Number of rows to export")
    args = parser.parse_args()

    if args.export:
        export_labeling_sheet(sample_size=args.size)
    elif args.import_labels:
        import_labeled_sheet()
    else:
        print("Use --export or --import-labels")


if __name__ == "__main__":
    main()