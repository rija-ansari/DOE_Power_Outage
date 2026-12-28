"""Raw files to trained model, metrics and model card in one command: python train.py"""
import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from prepare_data import (CATEGORICAL_FEATURES, DATA_DIR, FEATURES, FILES, NUMERIC_FEATURES,
                          build_dataset, load_raw, split_by_year)
from validate import validate

ROOT = Path(__file__).parent
MAIN_MODEL = "Logistic regression"   # the one that gets saved, or "XGBoost"
CUTOFF = 0.5


def evaluate(y, prob):
    pred = (np.asarray(prob) >= CUTOFF).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    precisions, recalls, _ = precision_recall_curve(y, prob)
    return {
        "pr_auc": float(average_precision_score(y, prob)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        "recall_at_90_precision": float(recalls[precisions >= 0.9].max()),
        "caught": int(tp), "missed": int(fn), "false_alarms": int(fp),
    }


def make_pipeline(model):
    # States with fewer than 10 training rows are grouped, and unseen states are handled safely
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def train_models(train):
    """Fit both models. Settings are chosen on 2023 and 2024 only, never on the 2025 test year."""
    X, y = train[FEATURES], train["major"]
    year = train["Date Event Began"].dt.year
    folds = [(np.where(year < v)[0], np.where(year == v)[0]) for v in (2023, 2024)]

    log_reg = make_pipeline(LogisticRegression(max_iter=1000))
    log_reg_score = cross_val_score(log_reg, X, y, scoring="average_precision", cv=folds).mean()
    log_reg.fit(X, y)

    xgb = make_pipeline(XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                      eval_metric="logloss", random_state=42, n_jobs=1))
    grid = {"model__max_depth": [2, 3], "model__n_estimators": [100, 200], "model__min_child_weight": [1, 5]}
    search = GridSearchCV(xgb, grid, scoring="average_precision", cv=folds).fit(X, y)

    return {   # name: (fitted model, validation PR-AUC, chosen settings)
        "Logistic regression": (log_reg, float(log_reg_score), {}),
        "XGBoost": (search.best_estimator_, float(search.best_score_), search.best_params_),
    }


def errors_by_event_type(test, prob):
    pred = np.asarray(prob) >= CUTOFF
    table = pd.DataFrame({
        "Event Type": test["Event Type"], "incidents": 1, "major": test["major"],
        "missed": ((test["major"] == 1) & ~pred).astype(int),
        "false alarms": ((test["major"] == 0) & pred).astype(int),
    })
    return table.groupby("Event Type").sum()


def to_markdown(table):
    table = table.reset_index()
    rows = [table.columns, ["---"] * table.shape[1], *table.astype(str).values]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def hash_data():
    """Short fingerprint of the raw files, so every run can be traced to its exact data."""
    digest = hashlib.sha256()
    for name in FILES:
        digest.update((DATA_DIR / name).read_bytes())
    return digest.hexdigest()[:12]


def save_run(model, record, error_table):
    """Save a new model version (v1, v2, ...) and add one line per model to runs.csv."""
    folder = ROOT / "models"
    number = 1 + max([int(p.name[1:]) for p in folder.glob("v*")], default=0)
    record = {"version": f"v{number}", **record}
    folder = folder / record["version"]
    folder.mkdir(parents=True)

    joblib.dump(model, folder / "model.joblib")
    (folder / "metrics.json").write_text(json.dumps(record, indent=2))

    results = pd.DataFrame(record["results"]).T
    shown = results.round(3).astype({c: int for c in ["caught", "missed", "false_alarms"]})
    card = (ROOT / "model_card_template.md").read_text().format(
        **record, results_table=to_markdown(shown.rename_axis("model")),
        error_table=to_markdown(error_table), warning_list="\n".join(f"- {w}" for w in record["warnings"]))
    (folder / "model_card.md").write_text(card)

    log = results.rename_axis("model").reset_index()
    log.insert(0, "version", record["version"])
    log.insert(1, "trained_at", record["trained_at"])
    log.insert(2, "data_hash", record["data_hash"])
    log["saved"] = log["model"] == record["main_model"]
    log["settings"] = log["model"].map(record["settings"]).apply(lambda s: json.dumps(s) if s else "")
    runs = ROOT / "runs.csv"
    log.to_csv(runs, mode="a", header=not runs.exists(), index=False)
    return folder, shown


def main():
    raw = load_raw()
    errors, warnings = validate(raw)
    for warning in warnings:
        print("Warning:", warning)
    if errors:
        raise SystemExit("Data checks failed, nothing was trained:\n" + "\n".join(errors))

    train, test = split_by_year(build_dataset(raw))
    models = train_models(train)

    # The baselines need no training
    results = {
        "Physical security is major": evaluate(test["major"], (test["Event Type"] == "Physical security").astype(int)),
    }
    for name, (model, _, _) in models.items():
        results[name] = evaluate(test["major"], model.predict_proba(test[FEATURES])[:, 1])

    main_model = models[MAIN_MODEL][0]
    record = {
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "main_model": MAIN_MODEL, "cutoff": CUTOFF, "features": FEATURES, "data_hash": hash_data(),
        "packages": {p: version(p) for p in ["pandas", "numpy", "scikit-learn", "xgboost"]},
        "train_rows": len(train), "train_major": int(train["major"].sum()),
        "test_rows": len(test), "test_major": int(test["major"].sum()),
        "validation_pr_auc": {name: score for name, (_, score, _) in models.items()},
        "settings": {name: settings for name, (_, _, settings) in models.items()},
        "results": results, "warnings": warnings,
    }
    error_table = errors_by_event_type(test, main_model.predict_proba(test[FEATURES])[:, 1])
    folder, shown = save_run(main_model, record, error_table)
    print(f"\n2025 test results\n{shown.to_string()}\n\nSaved {MAIN_MODEL} to {folder.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
