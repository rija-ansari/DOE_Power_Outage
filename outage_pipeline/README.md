# Major power outage classifier

Scores DOE-417 incidents by how likely they are to become major (50,000 or more customers
affected), using only what is known when the report is filed. The cleaning steps are the same as in
`DOE_Power_Outage_Model.ipynb`, plus one: exact repeat rows are removed.

## Run it
Tested on Python 3.13. The four raw files are already in `data/`.

```bash
pip install -r requirements.txt
python train.py       # raw files to trained model, metrics and model card
python -m pytest      # tests
```

Expected result on 2025 (train on 2022 to 2024, 238 test incidents, 63 major):

| Model | PR-AUC | Caught | Missed | False alarms |
| --- | --- | --- | --- | --- |
| Physical Security is major | 0.248 | 5 | 58 | 83 |
| Logistic regression (saved) | 0.871 | 54 | 9 | 5 |
| XGBoost | 0.845 | 54 | 9 | 5 |

## What's here
| File | What it does |
| --- | --- |
| `prepare_data.py` | Loads and cleans the raw files, builds the features and the label |
| `validate.py` | Checks the raw data. Errors stop training, warnings are saved with the run |
| `train.py` | Runs everything and saves the result |
| `tests/` | Data cleaning, leakage guard, data checks, and reloading the saved model |
| `models/` | Saved models, each with its metrics and model card. `v2` is current, and each run adds a new version |
| `runs.csv` | Experiment log: one line per model per run, with a fingerprint of the raw data |

## Choices
- **Logistic regression is the saved model.** Change `MAIN_MODEL` in `train.py` to switch.
- **A CSV log instead of MLflow.** 
- **`v1` was trained with the repeats still in**, so its scores (0.882 PR-AUC) are not comparable
  with `v2`.
- **Package versions are pinned.** Older XGBoost versions give slightly different scores.

## AI use
Large language models were used to help convert the Jupyter notebook to this pipeline and its tests.
