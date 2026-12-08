"""Tests for loading and cleaning in src/load_data.py."""
import numpy as np
import pandas as pd
import pytest

from load_data import REQUIRED_COLUMNS, clean_employee_data, load_employee_data


def make_raw(**overrides) -> pd.DataFrame:
    """One tidy employee row; override columns to test messy values."""
    row = {
        "employee_id": [1001],
        "department": ["Sales"],
        "age": [30],
        "monthly_income": [5000],
        "job_satisfaction": [3],
        "overtime": ["No"],
        "travel_frequency": ["Rarely"],
        "years_at_company": [4],
        "attrition": ["No"],
    }
    row.update(overrides)
    return pd.DataFrame(row)


def test_load_employee_data_reads_real_file():
    df = load_employee_data("data/employees.csv")
    assert len(df) == 30
    assert list(df.columns) == REQUIRED_COLUMNS


def test_missing_required_column_raises_clear_error():
    raw = make_raw().drop(columns=["overtime"])
    with pytest.raises(ValueError, match="overtime"):
        clean_employee_data(raw)


def test_clean_keeps_raw_column_names():
    assert list(clean_employee_data(make_raw()).columns) == REQUIRED_COLUMNS


@pytest.mark.parametrize("raw_value", ["yes", "YES", " Yes ", "yes\t"])
def test_attrition_is_standardised_to_title_case(raw_value):
    assert clean_employee_data(make_raw(attrition=[raw_value]))["attrition"].iloc[0] == "Yes"


def test_text_columns_are_trimmed():
    cleaned = clean_employee_data(
        make_raw(department=["  Sales "], overtime=[" Yes"], travel_frequency=["Frequent "])
    )
    row = cleaned.iloc[0]
    assert (row["department"], row["overtime"], row["travel_frequency"]) == (
        "Sales",
        "Yes",
        "Frequent",
    )


def test_blank_attrition_does_not_become_yes_or_no():
    # A blank outcome must stay recognisably unknown so the metrics exclude it.
    cleaned = clean_employee_data(make_raw(attrition=[np.nan]))
    assert cleaned["attrition"].iloc[0] not in ("Yes", "No")


def test_missing_values_get_documented_defaults():
    # These defaults are business assumptions; this test records them so any
    # change is deliberate. Note: filling satisfaction with 3 ("satisfied") and
    # overtime with "No" can make missing records look lower-risk.
    raw = pd.concat(
        [
            make_raw(monthly_income=[4000]),
            make_raw(monthly_income=[6000]),
            make_raw(
                department=[np.nan],
                monthly_income=[np.nan],
                job_satisfaction=[np.nan],
                overtime=[np.nan],
                travel_frequency=[np.nan],
            ),
        ],
        ignore_index=True,
    )
    filled = clean_employee_data(raw).iloc[2]
    assert filled["department"] == "Unknown"
    assert filled["job_satisfaction"] == 3
    assert filled["overtime"] == "No"
    assert filled["travel_frequency"] == "Rarely"
    assert filled["monthly_income"] == 5000  # median of 4000 and 6000


def test_clean_does_not_modify_input():
    raw = make_raw(department=["  Sales "])
    before = raw.copy()
    clean_employee_data(raw)
    pd.testing.assert_frame_equal(raw, before)
