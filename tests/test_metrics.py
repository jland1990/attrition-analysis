"""Tests for the attrition metrics in src/metrics.py.

Most tests use SAMPLE, a 10-person table small enough to check by hand.
The expected answers are worked out in the comments so a reader can verify them.
"""
import pandas as pd
import pytest

from metrics import (
    attrition_by,
    attrition_by_department,
    attrition_by_overtime,
    attrition_by_travel,
    attrition_rate,
    average_income_by_attrition,
    known_outcomes,
    satisfaction_summary,
    unknown_outcome_count,
)


def make_sample() -> pd.DataFrame:
    """10 employees, 4 leavers.

    id  dept   overtime travel    satisfaction income  left?
    1   Sales  Yes      Frequent  1            3000    Yes
    2   Sales  Yes      Frequent  2            3500    Yes
    3   Sales  No       Rarely    3            5000    No
    4   Sales  No       Rarely    4            6000    No
    5   HR     Yes      Frequent  2            4000    Yes
    6   HR     No       Rarely    3            5500    No
    7   HR     No       Rarely    4            7000    No
    8   IT     No       Rarely    3            6500    No
    9   IT     Yes      Rarely    2            4500    Yes
    10  IT     No       Rarely    4            8000    No
    """
    return pd.DataFrame(
        {
            "employee_id": list(range(1, 11)),
            "department": ["Sales"] * 4 + ["HR"] * 3 + ["IT"] * 3,
            "overtime": ["Yes", "Yes", "No", "No", "Yes", "No", "No", "No", "Yes", "No"],
            "travel_frequency": ["Frequent", "Frequent", "Rarely", "Rarely", "Frequent"]
            + ["Rarely"] * 5,
            "job_satisfaction": [1, 2, 3, 4, 2, 3, 4, 3, 2, 4],
            "monthly_income": [3000, 3500, 5000, 6000, 4000, 5500, 7000, 6500, 4500, 8000],
            "attrition": ["Yes", "Yes", "No", "No", "Yes", "No", "No", "No", "Yes", "No"],
        }
    )


@pytest.fixture
def sample():
    return make_sample()


def as_lookup(table: pd.DataFrame, key: str) -> dict:
    """Turn a breakdown table into {group: (employees, leavers, rate)}.

    Comparing dicts means tests don't depend on the order of tied groups.
    """
    return {
        row[key]: (row["employees"], row["leavers"], row["attrition_rate"])
        for _, row in table.iterrows()
    }


# ---------------------------------------------------------------------------
# Overall attrition rate
# ---------------------------------------------------------------------------

def test_attrition_rate_on_sample(sample):
    # 4 leavers / 10 employees = 40%
    assert attrition_rate(sample) == 40.0


def test_attrition_rate_rounds_to_two_decimals():
    # 1 of 3 = 33.333...% -> 33.33
    df = pd.DataFrame({"attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


@pytest.mark.parametrize(
    "outcomes, expected",
    [(["Yes", "Yes"], 100.0), (["No", "No"], 0.0)],
)
def test_attrition_rate_extremes(outcomes, expected):
    assert attrition_rate(pd.DataFrame({"attrition": outcomes})) == expected


def test_attrition_rate_of_empty_data_is_zero():
    assert attrition_rate(pd.DataFrame({"attrition": []})) == 0.0


def test_attrition_rate_when_every_outcome_is_unknown_is_zero():
    assert attrition_rate(pd.DataFrame({"attrition": [None, "Nan"]})) == 0.0


# ---------------------------------------------------------------------------
# Unknown outcomes (blank or unrecognised "attrition" values)
# ---------------------------------------------------------------------------

def test_unknown_outcomes_are_excluded_from_rates():
    # Known outcomes: 1 Yes, 1 No -> 50%. The blank and the typo must not count.
    df = pd.DataFrame(
        {
            "department": ["Sales"] * 4,
            "attrition": ["Yes", "No", None, "Maybe"],
        }
    )
    assert attrition_rate(df) == 50.0
    assert unknown_outcome_count(df) == 2
    assert len(known_outcomes(df)) == 2
    assert as_lookup(attrition_by_department(df), "department") == {"Sales": (2, 1, 50.0)}


def test_unknown_outcomes_are_excluded_from_income_summary():
    df = pd.DataFrame(
        {"monthly_income": [3000, 5000, 99999], "attrition": ["Yes", "No", None]}
    )
    result = average_income_by_attrition(df)
    assert set(result["attrition"]) == {"Yes", "No"}


def test_metrics_expect_cleaned_values():
    # Metrics compare against exactly "Yes"/"No". Lower-case values are not
    # recognised here; clean_employee_data() is responsible for fixing case.
    df = pd.DataFrame({"attrition": ["yes", "Yes"]})
    assert attrition_rate(df) == 100.0
    assert unknown_outcome_count(df) == 1


# ---------------------------------------------------------------------------
# Breakdowns by group
# ---------------------------------------------------------------------------

def test_attrition_by_department_values(sample):
    # Sales: 2 of 4 = 50%, HR: 1 of 3 = 33.33%, IT: 1 of 3 = 33.33%
    result = attrition_by_department(sample)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]
    assert as_lookup(result, "department") == {
        "Sales": (4, 2, 50.0),
        "HR": (3, 1, 33.33),
        "IT": (3, 1, 33.33),
    }


def test_attrition_by_overtime_values(sample):
    # Overtime Yes: 4 of 4 = 100%, No: 0 of 6 = 0%
    assert as_lookup(attrition_by_overtime(sample), "overtime") == {
        "Yes": (4, 4, 100.0),
        "No": (6, 0, 0.0),
    }


def test_attrition_by_travel_values(sample):
    # Frequent: 3 of 3 = 100%, Rarely: 1 of 7 = 14.29%
    assert as_lookup(attrition_by_travel(sample), "travel_frequency") == {
        "Frequent": (3, 3, 100.0),
        "Rarely": (7, 1, 14.29),
    }


def test_breakdowns_sorted_highest_rate_first(sample):
    for table in [
        attrition_by_department(sample),
        attrition_by_overtime(sample),
        attrition_by_travel(sample),
    ]:
        rates = table["attrition_rate"].tolist()
        assert rates == sorted(rates, reverse=True)


def test_group_with_no_leavers_shows_zero_not_blank():
    df = pd.DataFrame({"department": ["HR", "HR"], "attrition": ["No", "No"]})
    result = attrition_by_department(df)
    assert result["attrition_rate"].tolist() == [0.0]
    assert result["attrition_rate"].notna().all()


def test_missing_employee_id_still_counts_in_headcount():
    # 3 of 5 left -> 60%, even though one ID is blank.
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, None, 4, 5],
            "department": ["Sales"] * 5,
            "attrition": ["Yes", "Yes", "Yes", "No", "No"],
        }
    )
    assert as_lookup(attrition_by_department(df), "department") == {"Sales": (5, 3, 60.0)}


def test_breakdown_of_empty_data_is_empty_table():
    df = pd.DataFrame({"department": [], "attrition": []})
    result = attrition_by_department(df)
    assert result.empty
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


# ---------------------------------------------------------------------------
# Job satisfaction
# ---------------------------------------------------------------------------

def test_satisfaction_rate_is_share_of_each_group_who_left(sample):
    # Score 1: 1 of 1 = 100%, Score 2: 3 of 3 = 100%,
    # Score 3: 0 of 3 = 0%,   Score 4: 0 of 3 = 0%
    result = satisfaction_summary(sample)
    assert list(result.columns) == ["job_satisfaction", "employees", "leavers", "attrition_rate"]
    assert as_lookup(result, "job_satisfaction") == {
        1: (1, 1, 100.0),
        2: (3, 3, 100.0),
        3: (3, 0, 0.0),
        4: (3, 0, 0.0),
    }


def test_satisfaction_rates_are_not_shares_of_leavers():
    # Regression test for the original bug, where each score's rate was its
    # share of ALL leavers (so the column always summed to 100).
    # Score 1: 2 of 2 left = 100%, Score 4: 1 of 4 left = 25%.
    # The old code gave 66.67% / 33.33% (2 and 1 of the 3 leavers).
    df = pd.DataFrame(
        {
            "job_satisfaction": [1, 1, 4, 4, 4, 4],
            "attrition": ["Yes", "Yes", "Yes", "No", "No", "No"],
        }
    )
    assert as_lookup(satisfaction_summary(df), "job_satisfaction") == {
        1: (2, 2, 100.0),
        4: (4, 1, 25.0),
    }


def test_satisfaction_sorted_by_score_not_rate():
    # Rates rise with the score here (0%, 50%, 100%), so sorting by rate
    # (highest first) would give 4, 3, 1. The table must read 1, 3, 4.
    df = pd.DataFrame(
        {
            "job_satisfaction": [4, 1, 3, 3],
            "attrition": ["Yes", "No", "Yes", "No"],
        }
    )
    assert satisfaction_summary(df)["job_satisfaction"].tolist() == [1, 3, 4]


def test_satisfaction_rate_is_zero_not_blank_when_nobody_left():
    df = pd.DataFrame({"job_satisfaction": [3, 4], "attrition": ["No", "No"]})
    assert satisfaction_summary(df)["attrition_rate"].tolist() == [0.0, 0.0]


# ---------------------------------------------------------------------------
# Monthly income
# ---------------------------------------------------------------------------

def test_income_summary_values(sample):
    # Leavers:  3000, 3500, 4000, 4500             -> mean 3750, median 3750
    # Stayers:  5000, 6000, 5500, 7000, 6500, 8000 -> mean 6333.33, median 6250
    result = average_income_by_attrition(sample).set_index("attrition")
    assert result.loc["Yes", "avg_monthly_income"] == 3750.0
    assert result.loc["Yes", "median_monthly_income"] == 3750.0
    assert result.loc["No", "avg_monthly_income"] == 6333.33
    assert result.loc["No", "median_monthly_income"] == 6250.0


def test_income_median_resists_outliers():
    # One very high earner pulls the average up but not the median.
    df = pd.DataFrame(
        {"monthly_income": [3000, 4000, 11000], "attrition": ["No", "No", "No"]}
    )
    result = average_income_by_attrition(df)
    assert result["avg_monthly_income"].tolist() == [6000.0]
    assert result["median_monthly_income"].tolist() == [4000.0]


# ---------------------------------------------------------------------------
# Consistency checks that must hold for every breakdown
# ---------------------------------------------------------------------------

BREAKDOWNS = [
    ("department", attrition_by_department),
    ("overtime", attrition_by_overtime),
    ("travel_frequency", attrition_by_travel),
    ("job_satisfaction", satisfaction_summary),
]


@pytest.mark.parametrize("column, breakdown", BREAKDOWNS)
def test_breakdown_is_consistent_with_overall_totals(column, breakdown):
    df = make_sample()
    # Add an unknown outcome to make sure it is excluded everywhere.
    extra = df.iloc[[0]].assign(employee_id=11, attrition=None)
    df = pd.concat([df, extra], ignore_index=True)

    table = breakdown(df)
    known = known_outcomes(df)

    # Every known employee is counted in exactly one group.
    assert table["employees"].sum() == len(known)
    # Leavers across groups add up to total leavers.
    assert table["leavers"].sum() == (known["attrition"] == "Yes").sum()
    # One row per group, with no group lost or invented.
    assert set(table[column]) == set(known[column])
    # Each group's rate is leavers / employees, within 0-100.
    expected = (table["leavers"] / table["employees"] * 100).round(2)
    assert table["attrition_rate"].tolist() == expected.tolist()
    assert table["attrition_rate"].between(0, 100).all()
    assert (table["leavers"] <= table["employees"]).all()


def test_attrition_by_uses_the_requested_column(sample):
    # attrition_by works for any column, not just the four with wrappers.
    sample["age_band"] = ["Under 30"] * 5 + ["30+"] * 5
    # Under 30 (ids 1-5): 3 of 5 left; 30+ (ids 6-10): 1 of 5 left.
    assert as_lookup(attrition_by(sample, "age_band"), "age_band") == {
        "Under 30": (5, 3, 60.0),
        "30+": (5, 1, 20.0),
    }


def test_metrics_do_not_modify_input(sample):
    before = sample.copy()
    attrition_rate(sample)
    attrition_by_department(sample)
    satisfaction_summary(sample)
    average_income_by_attrition(sample)
    pd.testing.assert_frame_equal(sample, before)
