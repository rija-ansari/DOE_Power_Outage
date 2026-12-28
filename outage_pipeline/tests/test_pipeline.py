import json

import joblib
import pandas as pd
import pytest

from prepare_data import (FEATURES, LEAKY_COLUMNS, add_label, build_dataset, build_features,
                          customers_to_number, find_state, group_event, load_raw, remove_repeats,
                          split_by_year)
from train import ROOT, evaluate, hash_data
from validate import validate


@pytest.fixture(scope="module")
def raw():
    return load_raw()


# Data cleaning

def test_states_are_found_in_every_format():
    assert find_state("Washington: Thurston County;") == "Washington"        # 2022 and 2023 style
    assert find_state("GarlandCounty, Arkansas") == "Arkansas"               # 2024 and 2025 style
    assert find_state("Massachusetts: Hampden County[13];") == "Massachusetts"
    assert find_state("Virginia; West Virginia") == "Multiple"
    assert find_state("Pacificorp") == "Unknown"


def test_event_types_are_grouped():
    assert group_event("Sever Weather") == "Weather"
    assert group_event("Actual Physical Attack/Vandalism") == "Physical security"
    assert group_event("- Other") == "Other/Unknown"


def test_unknown_customers_are_dropped_and_not_zero(raw):
    counts = customers_to_number(pd.Series(["1,300,000", 0, "Unknown", None]))
    assert counts[0] == 1_300_000 and counts[1] == 0
    assert counts[2:].isna().all()

    rows = raw.head(3).copy()
    rows["Number of Customers Affected"] = ["Unknown", 49_999, 50_000]
    assert add_label(build_features(rows))["major"].tolist() == [0, 1]


def test_only_exact_repeats_are_removed(raw):
    first = raw.head(1)
    near_match = first.assign(**{"Alert Criteria": "something else"})
    rows = pd.concat([first, first, near_match], ignore_index=True)
    assert len(remove_repeats(rows)) == 2

    # The training data must use this step, so adding every row twice changes nothing
    doubled = pd.concat([raw, raw], ignore_index=True)
    assert len(build_dataset(doubled)) == len(build_dataset(raw))


# Leakage guard

def test_features_do_not_use_outcome_columns(raw):
    assert not set(FEATURES) & set(LEAKY_COLUMNS)

    # Scrambling everything learned after the report must leave the features unchanged
    changed = raw.copy()
    changed[[c for c in LEAKY_COLUMNS if c in raw.columns]] = "scrambled"
    pd.testing.assert_frame_equal(build_features(raw)[FEATURES], build_features(changed)[FEATURES])


def test_training_ends_before_the_test_year(raw):
    train, test = split_by_year(build_dataset(raw))
    assert train["Date Event Began"].max() < test["Date Event Began"].min()


# Data validation

def test_real_data_passes(raw):
    errors, _ = validate(raw)
    assert errors == []


@pytest.mark.parametrize("column, bad_value", [
    ("Number of Customers Affected", -5),
    ("Number of Customers Affected", "lots"),
    ("Date Event Began", "01/01/2035"),
    ("Time Event Began", "noon-ish"),
    ("Event Type", "Alien invasion"),
])
def test_bad_values_are_caught(raw, column, bad_value):
    broken = raw.copy()
    broken[column] = broken[column].astype(object)
    broken.loc[0, column] = bad_value
    errors, _ = validate(broken)
    assert len(errors) == 1


# Saved model

def test_reloaded_model_gives_the_reported_metrics(raw):
    latest = max((ROOT / "models").glob("v*"), key=lambda p: int(p.name[1:]))
    record = json.loads((latest / "metrics.json").read_text())
    assert record["data_hash"] == hash_data(), "data changed since this model was trained"

    model = joblib.load(latest / "model.joblib")
    _, test = split_by_year(build_dataset(raw))
    metrics = evaluate(test["major"], model.predict_proba(test[FEATURES])[:, 1])
    assert metrics == pytest.approx(record["results"][record["main_model"]])
