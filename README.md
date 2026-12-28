# DOE Power Outage Severity Model

Predicts which newly reported US power outages are likely to become **major** (50,000 or more customers
affected), using [DOE-417](https://doe417.pnnl.gov/) incident reports from 2022 to 2025.

- **[`DOE_Power_Outage_Model.ipynb`](DOE_Power_Outage_Model.ipynb):** exploration, cleaning, modeling and error analysis
- **[`outage_pipeline/`](outage_pipeline):** the same model as a tested, one-command pipeline

## Results
Trained on 2022 to 2024 and tested on 2025 (238 incidents, 63 major).

| Model | PR-AUC | Caught | Missed | False alarms |
| --- | --- | --- | --- | --- |
| Baseline: physical security is major | 0.248 | 5 | 58 | 83 |
| **Logistic regression (saved)** | **0.871** | 54 | 9 | 5 |
| XGBoost | 0.845 | 54 | 9 | 5 |

**Limitations:** all 9 misses are non-weather events. Incidents with an unknown customer count are excluded.

## Run it
Open the notebook in [Colab](https://colab.research.google.com/github/rija-ansari/DOE_Power_Outage/blob/main/DOE_Power_Outage_Model.ipynb),
or run the pipeline (Python 3.13):

```bash
git clone https://github.com/rija-ansari/DOE_Power_Outage.git
cd DOE_Power_Outage/outage_pipeline
pip install -r requirements.txt
python train.py
python -m pytest
```

See the [pipeline README](outage_pipeline/README.md) for details.

## AI use
Large language models were used to generate the pipeline and its tests and this README.
   