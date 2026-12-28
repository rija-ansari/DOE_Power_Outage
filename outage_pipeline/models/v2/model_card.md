# Model card: major outage classifier, v2

Logistic regression, trained 2026-12-28 13:21 UTC on data `b0b7538bdae0`.

## Intended use
Ranks newly filed DOE-417 incidents by how likely they are to become major (50,000 or more
customers affected), so analysts can decide what to follow up first. It is not meant for dispatch,
public alerts or any decision without a person looking at the report.

## Data
DOE-417 annual summaries. Trained on 2022 to 2024 (842 incidents, 236 major) and
tested on 2025 (238 incidents, 63 major). Incidents with an unknown customer count
are left out, because unknown is not the same as zero. Exact repeat rows are removed.

Features: month, start hour, weekend, state and event type.

Left out as leakage: customers affected, demand loss, restoration date and time, alert criteria and
the number of counties.

Data warnings from this run (number of rows, before incomplete ones are dropped):
- Start date is blank (dropped): 32
- Customer count is above 10,000,000 (kept): 1
- Customer count is unknown (dropped, not treated as zero): 640
- No state found in the area: 38
- Exact repeat of an earlier row (dropped): 68

## How to load it
```python
import joblib
from prepare_data import FEATURES, build_features, load_raw

model = joblib.load("models/v2/model.joblib")
incidents = build_features(load_raw())
incidents["risk"] = model.predict_proba(incidents[FEATURES])[:, 1]
```

## Results on 2025 (cutoff 0.5)
| model | pr_auc | roc_auc | precision | recall | recall_at_90_precision | caught | missed | false_alarms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Always not major | 0.265 | 0.5 | 0.0 | 0.0 | 0.0 | 0 | 63 | 0 |
| Weather means major | 0.822 | 0.914 | 0.915 | 0.857 | 0.857 | 54 | 9 | 5 |
| Logistic regression | 0.871 | 0.914 | 0.915 | 0.857 | 0.873 | 54 | 9 | 5 |
| XGBoost | 0.845 | 0.914 | 0.915 | 0.857 | 0.889 | 54 | 9 | 5 |

Validation PR-AUC (2023 and 2024): logistic regression 0.869,
XGBoost 0.884.

## Errors by event type (saved model)
| Event Type | incidents | major | missed | false alarms |
| --- | --- | --- | --- | --- |
| Cyber | 28 | 0 | 0 | 0 |
| Equipment | 10 | 3 | 3 | 0 |
| Fuel supply | 1 | 0 | 0 | 0 |
| Operations | 1 | 0 | 0 | 0 |
| Other/Unknown | 51 | 1 | 1 | 0 |
| Physical security | 88 | 5 | 5 | 0 |
| Weather | 59 | 54 | 0 | 5 |

## Limits
- Event type does most of the work. Compare the saved model with the "Weather means major" row
  before trusting it over that simple rule.
- Don't read a low score as safe for non-weather incidents. The table above shows which major ones
  it missed.
- Reporting changed between years. Many 2024 and 2025 customer counts are unknown, so the model has
  only been tested on incidents where a count was reported.
- One test year with 63 major incidents is small, so small gaps between models mean little.
- The files are annual summaries. Event type may have been updated after the first report, so
  live results could be worse.
