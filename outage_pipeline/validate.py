"""Checks on the raw data. Errors stop training, warnings are printed and saved with the run."""
from prepare_data import customers_to_number, find_state, group_event, to_datetime

YEARS = {2022, 2023, 2024, 2025}
MAX_CUSTOMERS = 10_000_000   # larger than any single US utility, so probably a typo


def is_unknown(column):
    return column.isna() | column.astype("string").str.strip().str.lower().isin(["", "unknown"])


def validate(raw):
    errors, warnings = [], []

    def check(bad_rows, message, problems):
        if bad_rows.any():
            problems.append(f"{message}: {bad_rows.sum()}")

    dates = to_datetime(raw["Date Event Began"])
    customers = customers_to_number(raw["Number of Customers Affected"])
    no_date = is_unknown(raw["Date Event Began"])

    # Dates and times
    check(dates.isna() & ~no_date, "Start date can't be read", errors)
    check(dates.notna() & ~dates.dt.year.isin(YEARS), "Start date is outside 2022 to 2025", errors)
    check(to_datetime(raw["Time Event Began"]).isna(), "Start time can't be read", errors)
    missing_years = YEARS - set(dates.dt.year.dropna().astype(int))
    if missing_years:
        errors.append(f"No incidents for {sorted(missing_years)}")
    check(no_date, "Start date is blank (dropped)", warnings)

    # Customer counts
    unknown_count = is_unknown(raw["Number of Customers Affected"])
    check(customers.isna() & ~unknown_count, "Customer count is not a number", errors)
    check((customers < 0).fillna(False), "Customer count is negative", errors)
    check((customers > MAX_CUSTOMERS).fillna(False), f"Customer count is above {MAX_CUSTOMERS:,} (kept)", warnings)
    check(unknown_count, "Customer count is unknown (dropped, not treated as zero)", warnings)

    # Categories: only "Other" and "Unknown" style event types may fall outside the named groups
    unmatched = raw["Event Type"].apply(group_event) == "Other/Unknown"
    text = raw["Event Type"].astype("string").str.strip("- ").str.lower().fillna("")
    expected = text.str.startswith(("other", "unknown", "additional information"))
    check(unmatched & ~expected, "Event type is new, add it to EVENT_GROUPS", errors)
    check(raw["Area Affected"].apply(find_state) == "Unknown", "No state found in the area", warnings)

    check(raw.duplicated(), "Exact repeat of an earlier row (dropped)", warnings)
    return errors, warnings
