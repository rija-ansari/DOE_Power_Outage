# Model card: major outage classifier, {version}

{main_model}, trained {trained_at} on data `{data_hash}`.

## Intended use
Ranks newly filed DOE-417 incidents by how likely they are to become major (50,000 or more
customers affected), so analysts can decide what to follow up first. It is not meant for dispatch,
public alerts or any decision without a person looking at the report.

## Data
DOE-417 annual summaries. Trained on 2022 to 2024 ({train_rows} incidents, {train_major} major) and
tested on 2025 ({test_rows} incidents, {test_major} major). Incidents with an unknown customer count
are left out, because unknown is not the same as zero. Exact repeat rows are removed.

Features: month, start hour, weekend, state and event type.

Left out as leakage: customers affected, demand loss, restoration date and time, alert criteria and
the number of counties.

Data warnings from this run (number of rows, before incomplete ones are dropped):
{warning_list}

## How to load it
```python
import joblib
from prepare_data import FEATURES, build_features, load_raw

model = joblib.load("models/{version}/model.joblib")
incidents = build_features(load_raw())
incidents["risk"] = model.predict_proba(incidents[FEATURES])[:, 1]
```

## Results on 2025 (cutoff {cutoff})
{results_table}

Validation PR-AUC (2023 and 2024): logistic regression {validation_pr_auc[Logistic regression]:.3f},
XGBoost {validation_pr_auc[XGBoost]:.3f}.

## Errors by event type (saved model)
{error_table}

## Limits
- Event type does most of the work. Compare the saved model with the "Weather means major" row
  before trusting it over that simple rule.
- Don't read a low score as safe for non-weather incidents. The table above shows which major ones
  it missed.
- Reporting changed between years. Many 2024 and 2025 customer counts are unknown, so the model has
  only been tested on incidents where a count was reported.
- One test year with {test_major} major incidents is small, so small gaps between models mean little.
- The files are annual summaries. Event type may have been updated after the first report, so
  live results could be worse.
