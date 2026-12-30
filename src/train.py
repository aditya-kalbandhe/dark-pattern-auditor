import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.database import DEFAULT_DB_PATH, get_connection, save_audit_score
from src.feature_engineering import NUMERIC_FEATURES, TEXT_COL, load_feature_table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_BUNDLE_PATH = MODELS_DIR / "model_bundle.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

NEUTRAL_CLASS = "neutral"


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=350,
                    min_df=2,
                    sublinear_tf=True,
                ),
                TEXT_COL,
            ),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def _get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    text_names = [f"text: {tok}" for tok in preprocessor.named_transformers_["text"].get_feature_names_out()]
    return text_names + list(NUMERIC_FEATURES)


def _evaluate_cv(
    model_name: str,
    X: pd.DataFrame,
    y_enc: np.ndarray,
    groups: np.ndarray,
    n_classes: int,
) -> float:
    gkf = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    fold_f1s = []

    for tr_idx, val_idx in gkf.split(X, y_enc, groups):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y_enc[tr_idx], y_enc[val_idx]

        pre = build_preprocessor()
        X_tr_mat = pre.fit_transform(X_tr)
        X_val_mat = pre.transform(X_val)

        if model_name == "logistic_regression":
            clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.5)
            clf.fit(X_tr_mat, y_tr)
        else:
            sw = compute_sample_weight("balanced", y_tr)
            clf = XGBClassifier(
                n_estimators=180,
                max_depth=4,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.85,
                objective="multi:softprob",
                num_class=n_classes,
                eval_metric="mlogloss",
                random_state=42,
            )
            clf.fit(X_tr_mat, y_tr, sample_weight=sw)

        preds = clf.predict(X_val_mat)
        fold_f1s.append(f1_score(y_val, preds, average="macro", zero_division=0))

    return float(np.mean(fold_f1s))


def train_and_evaluate(db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    df = load_feature_table(db_path=db_path, labeled_only=True)
    if df.empty:
        raise ValueError("No labeled rows found in SQLite. Run `python -m src.seed_data` first.")

    unique_domains = df["domain"].nunique()
    if unique_domains < 4:
        raise ValueError(f"Need at least 4 distinct domains for grouped splitting, found {unique_domains}.")

    le = LabelEncoder()
    y_enc = le.fit_transform(df["dark_pattern_label"].astype(str))
    classes = list(le.classes_)
    X = df[[TEXT_COL] + NUMERIC_FEATURES].copy()
    groups = df["domain"].values

    # Group by domain so pages from the same website never appear in both train and test.
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(gss.split(X, y_enc, groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y_enc[train_idx], y_enc[test_idx]
    train_groups = groups[train_idx]

    lr_cv_f1 = _evaluate_cv("logistic_regression", X_train, y_train, train_groups, len(classes))
    xgb_cv_f1 = _evaluate_cv("xgboost", X_train, y_train, train_groups, len(classes))

    results: dict[str, Any] = {}
    fitted_models: dict[str, tuple[ColumnTransformer, Any]] = {}

    for name in ("logistic_regression", "xgboost"):
        pre = build_preprocessor()
        X_tr_mat = pre.fit_transform(X_train)
        X_te_mat = pre.transform(X_test)

        if name == "logistic_regression":
            clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.5)
            clf.fit(X_tr_mat, y_train)
        else:
            sw = compute_sample_weight("balanced", y_train)
            clf = XGBClassifier(
                n_estimators=180,
                max_depth=4,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.85,
                objective="multi:softprob",
                num_class=len(classes),
                eval_metric="mlogloss",
                random_state=42,
            )
            clf.fit(X_tr_mat, y_train, sample_weight=sw)

        y_pred = clf.predict(X_te_mat)
        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        report = classification_report(
            y_test,
            y_pred,
            target_names=classes,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(y_test, y_pred).tolist()

        results[name] = {
            "cv_macro_f1": round(lr_cv_f1 if name == "logistic_regression" else xgb_cv_f1, 4),
            "holdout_macro_f1": round(macro_f1, 4),
            "classification_report": report,
            "confusion_matrix": cm,
        }
        fitted_models[name] = (pre, clf)

    winner_name = (
        "xgboost"
        if results["xgboost"]["cv_macro_f1"] >= results["logistic_regression"]["cv_macro_f1"]
        else "logistic_regression"
    )
    win_pre, win_clf = fitted_models[winner_name]
    feature_names = _get_feature_names(win_pre)

    # Store a small dense background sample so SHAP can run quickly in Streamlit.
    X_bg_dense = win_pre.transform(X_train).toarray()
    if len(X_bg_dense) > 120:
        X_bg_dense = X_bg_dense[:120]

    bundle = {
        "model_name": winner_name,
        "preprocessor": win_pre,
        "classifier": win_clf,
        "label_encoder": le,
        "feature_names": feature_names,
        "classes": classes,
        "background_dense": X_bg_dense,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_BUNDLE_PATH)

    metrics_payload = {
        "selected_model": winner_name,
        "total_labeled_elements": int(len(df)),
        "total_domains": int(unique_domains),
        "train_domains": sorted(set(groups[train_idx].tolist())),
        "test_domains": sorted(set(groups[test_idx].tolist())),
        "classes": classes,
        "models": results,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Populate audit_scores for all pages currently in SQLite.
    score_all_pages_in_db(bundle, db_path=db_path)

    return metrics_payload


def load_model_bundle() -> dict[str, Any]:
    if not MODEL_BUNDLE_PATH.exists():
        raise FileNotFoundError(
            f"Model bundle not found at {MODEL_BUNDLE_PATH}. Run `python -m src.train` first."
        )
    return joblib.load(MODEL_BUNDLE_PATH)


def score_page_df(page_df: pd.DataFrame, bundle: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    if page_df.empty:
        return page_df, {"manipulation_score": 0.0, "top_pattern": NEUTRAL_CLASS, "flagged_elements_count": 0}

    pre = bundle["preprocessor"]
    clf = bundle["classifier"]
    classes: list[str] = bundle["classes"]

    X_mat = pre.transform(page_df[[TEXT_COL] + NUMERIC_FEATURES])
    probs = clf.predict_proba(X_mat)
    pred_idx = np.argmax(probs, axis=1)
    pred_labels = [classes[i] for i in pred_idx]
    pred_conf = probs[np.arange(len(probs)), pred_idx]

    neutral_idx = classes.index(NEUTRAL_CLASS) if NEUTRAL_CLASS in classes else None
    if neutral_idx is not None:
        non_neutral_risk = 1.0 - probs[:, neutral_idx]
    else:
        non_neutral_risk = pred_conf

    scored = page_df.copy()
    scored["predicted_pattern"] = pred_labels
    scored["confidence"] = np.round(pred_conf, 3)
    scored["risk_score"] = np.round(non_neutral_risk * 100.0, 1)

    flagged = scored[(scored["predicted_pattern"] != NEUTRAL_CLASS) & (scored["confidence"] >= 0.45)]
    flagged_count = int(len(flagged))

    # Page Manipulation Score combines density of flagged elements and their mean confidence.
    if flagged_count == 0:
        page_score = float(np.clip(np.mean(non_neutral_risk) * 35.0, 0.0, 25.0))
        top_pattern = NEUTRAL_CLASS
    else:
        flagged_ratio = flagged_count / max(len(scored), 1)
        mean_flagged_risk = float(flagged["risk_score"].mean())
        page_score = float(np.clip(0.55 * mean_flagged_risk + 0.45 * min(100.0, flagged_ratio * 180.0), 0.0, 100.0))
        top_pattern = str(flagged["predicted_pattern"].value_counts().index[0])

    summary = {
        "manipulation_score": round(page_score, 1),
        "top_pattern": top_pattern,
        "flagged_elements_count": flagged_count,
    }
    return scored, summary


def explain_element(row_df: pd.DataFrame, bundle: dict[str, Any], top_k: int = 8) -> pd.DataFrame:
    pre = bundle["preprocessor"]
    clf = bundle["classifier"]
    classes: list[str] = bundle["classes"]
    feature_names: list[str] = bundle["feature_names"]

    X_row = pre.transform(row_df[[TEXT_COL] + NUMERIC_FEATURES]).toarray()
    probs = clf.predict_proba(X_row)[0]
    pred_class_idx = int(np.argmax(probs))

    if bundle["model_name"] == "xgboost":
        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_row)
    else:
        explainer = shap.LinearExplainer(clf, bundle["background_dense"])
        shap_vals = explainer.shap_values(X_row)

    # SHAP returns either a list of arrays (one per class) or a 3D array (samples, features, classes).
    if isinstance(shap_vals, list):
        class_shap = np.asarray(shap_vals[pred_class_idx])[0]
    else:
        arr = np.asarray(shap_vals)
        if arr.ndim == 3:
            class_shap = arr[0, :, pred_class_idx]
        else:
            class_shap = arr[0]

    contrib_df = pd.DataFrame(
        {
            "feature": feature_names,
            "shap_value": class_shap,
            "abs_shap": np.abs(class_shap),
        }
    )
    top_df = contrib_df.sort_values("abs_shap", ascending=False).head(top_k).copy()
    top_df["predicted_pattern"] = classes[pred_class_idx]
    return top_df.sort_values("shap_value", ascending=True).reset_index(drop=True)


def score_all_pages_in_db(bundle: dict[str, Any], db_path: Path = DEFAULT_DB_PATH) -> int:
    full_df = load_feature_table(db_path=db_path, labeled_only=False)
    if full_df.empty:
        return 0
    scored_pages = 0
    with get_connection(db_path) as conn:
        for page_id, group_df in full_df.groupby("page_id"):
            _, summary = score_page_df(group_df, bundle)
            save_audit_score(
                conn,
                page_id=int(page_id),
                manipulation_score=summary["manipulation_score"],
                top_pattern=summary["top_pattern"],
                flagged_elements_count=summary["flagged_elements_count"],
            )
            scored_pages += 1
    return scored_pages


if __name__ == "__main__":
    metrics = train_and_evaluate()
    print(f"Selected model: {metrics['selected_model']}")
    print(f"Total labeled elements: {metrics['total_labeled_elements']} across {metrics['total_domains']} domains")
    for model_name, info in metrics["models"].items():
        print(
            f"  {model_name}: 5-fold GroupKFold Macro F1 = {info['cv_macro_f1']:.4f} | "
            f"Holdout Domain Macro F1 = {info['holdout_macro_f1']:.4f}"
        )
    print(f"Saved model bundle to {MODEL_BUNDLE_PATH}")
    print(f"Saved local evaluation metrics to {METRICS_PATH}")
