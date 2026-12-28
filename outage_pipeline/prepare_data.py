"""Load and clean the DOE-417 files. Same steps as DOE_Power_Outage_Model.ipynb, as functions."""
import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

# File name -> rows above the column headers (DOE changed the layout in 2024)
FILES = {
    "2022_Annual_Summary.xls": 1,
    "2023_Annual_Summary.xls": 1,
    "2024_Annual_Summary.xlsx": 4,
    "2025_Annual_Summary.xlsx": 4,
}

# The 2023 to 2025 files use different names for some columns
COLUMN_MAPPING = {
    "Event Month": "Month",
    "Date Began": "Date Event Began",
    "Time Began": "Time Event Began",
    "Date Restored": "Date of Restoration",
    "Time Restored": "Time of Restoration",
    "Customers Affected": "Number of Customers Affected",
}

REQUIRED_COLUMNS = ["Date Event Began", "Time Event Began", "Area Affected", "Event Type",
                    "Number of Customers Affected"]

MAJOR_CUSTOMERS = 50_000
NUMERIC_FEATURES = ["month", "hour", "is_weekend"]
CATEGORICAL_FEATURES = ["primary_state", "Event Type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Only known after the event has developed, so never used as features
LEAKY_COLUMNS = ["Number of Customers Affected", "Demand Loss (MW)", "Date of Restoration",
                 "Time of Restoration", "Alert Criteria", "n_counties"]

STATES = """Alabama,Alaska,Arizona,Arkansas,California,Colorado,Connecticut,Delaware,
Florida,Georgia,Hawaii,Idaho,Illinois,Indiana,Iowa,Kansas,Kentucky,Louisiana,Maine,Maryland,
Massachusetts,Michigan,Minnesota,Mississippi,Missouri,Montana,Nebraska,Nevada,New Hampshire,
New Jersey,New Mexico,New York,North Carolina,North Dakota,Ohio,Oklahoma,Oregon,Pennsylvania,
Rhode Island,South Carolina,South Dakota,Tennessee,Texas,Utah,Vermont,Virginia,Washington,
West Virginia,Wisconsin,Wyoming,District of Columbia,Puerto Rico"""

# Checked in this order: the first match wins
EVENT_GROUPS = [
    ("Weather",           r"weather|natural disaster"),
    ("Cyber",             r"cyber"),
    ("Physical security", r"physical attack|vandal|theft|suspicious|sabotage"),
    ("Fuel supply",       r"fuel supply|generation inadequacy"),
    ("Equipment",         r"transmission|distribution|substation|switchyard|generator"),
    ("Operations",        r"system operations|operator action"),
]


def letters_only(text):
    return re.sub(r"[^a-z]", "", text.lower())   # "NewYork" and "New York" both become "newyork"


STATE_KEYS = {letters_only(s): s.strip() for s in STATES.split(",")}


def load_raw(data_dir=DATA_DIR):
    """Read every file, give the columns the same names and stack the years."""
    years = []
    for name, header in FILES.items():
        year = pd.read_excel(Path(data_dir) / name, header=header).rename(columns=COLUMN_MAPPING)
        missing = [col for col in REQUIRED_COLUMNS if col not in year.columns]
        if missing:
            raise ValueError(f"{name} is missing columns: {missing}")
        years.append(year)
    df = pd.concat(years, ignore_index=True)
    # Remove the "End of report" and blank rows
    return df.dropna(subset=["Time Event Began"]).reset_index(drop=True)


def remove_repeats(raw):
    """Drop rows that match an earlier row in every column. Near matches are kept."""
    return raw.drop_duplicates().reset_index(drop=True)


def find_state(text):
    """One state name, "Multiple", or "Unknown" when no state is named."""
    text = "" if pd.isna(text) else re.sub(r"\[\d+\]", "", str(text))   # drop footnotes like [13]
    keys = {letters_only(piece) for piece in re.split(r"[:;,]", text)}
    states = [STATE_KEYS[k] for k in keys if k in STATE_KEYS]
    if not states:
        return "Unknown"
    return states[0] if len(states) == 1 else "Multiple"


def group_event(text):
    text = "" if pd.isna(text) else str(text).lower()
    # This phrase names causes that did NOT happen, so remove it first
    text = text.replace("not due to fuel supply interruption or deficiency or transmission failure", "")
    for name, pattern in EVENT_GROUPS:
        if re.search(pattern, text):
            return name
    return "Other/Unknown"


def to_datetime(column):
    return pd.to_datetime(column.astype("string").str.strip(), format="mixed", errors="coerce")


def customers_to_number(column):
    """Some 2024 and 2025 counts contain commas. "Unknown" and blanks become NaN, not zero."""
    return pd.to_numeric(column.astype("string").str.replace(",", "").str.strip(), errors="coerce")


def build_features(raw):
    """Features from report-time columns only. Rows without a start date are dropped."""
    df = raw.copy()
    df["Date Event Began"] = to_datetime(df["Date Event Began"]).dt.normalize()
    df = df[df["Date Event Began"].notna()].reset_index(drop=True)
    df["month"] = df["Date Event Began"].dt.month
    df["hour"] = to_datetime(df["Time Event Began"]).dt.hour
    df["is_weekend"] = (df["Date Event Began"].dt.dayofweek >= 5).astype(int)
    df["primary_state"] = df["Area Affected"].apply(find_state)
    df["Event Type"] = df["Event Type"].apply(group_event)
    return df


def add_label(df):
    """major = 1 when 50,000 or more customers were affected. Unknown counts are dropped."""
    df = df.copy()
    df["Number of Customers Affected"] = customers_to_number(df["Number of Customers Affected"])
    df = df.dropna(subset=["Number of Customers Affected"]).reset_index(drop=True)
    df["major"] = (df["Number of Customers Affected"] >= MAJOR_CUSTOMERS).astype(int)
    return df


def build_dataset(raw):
    """All cleaning steps in order. Repeats go first, while every raw column is still there."""
    return add_label(build_features(remove_repeats(raw)))


def split_by_year(df):
    """Train on 2022 to 2024, test on 2025."""
    year = df["Date Event Began"].dt.year
    return df[year <= 2024].reset_index(drop=True), df[year == 2025].reset_index(drop=True)
