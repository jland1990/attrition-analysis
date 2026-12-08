import pandas as pd
from src.metrics import attrition_rate, attrition_by_department


def test_attrition_rate_returns_expected_percent():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    assert attrition_rate(df) == 50.0


def test_attrition_by_department_returns_expected_columns():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    result = attrition_by_department(df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


from src.metrics import (
    attrition_by_overtime,
    attrition_by_travel,
    average_income_by_attrition,
    satisfaction_summary,
    unknown_outcome_count,
)


def test_satisfaction_rate_is_share_of_each_group_who_left():
    # Score 1: 2 people, both left -> 100%. Score 4: 2 people, 1 left -> 50%.
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "job_satisfaction": [1, 1, 4, 4],
            "attrition": ["Yes", "Yes", "Yes", "No"],
        }
    )
    result = satisfaction_summary(df)
    assert list(result.columns) == ["job_satisfaction", "employees", "leavers", "attrition_rate"]
    assert list(result["job_satisfaction"]) == [1, 4]
    assert list(result["attrition_rate"]) == [100.0, 50.0]


def test_satisfaction_rate_is_zero_not_blank_when_nobody_left():
    df = pd.DataFrame(
        {"employee_id": [1, 2], "job_satisfaction": [3, 4], "attrition": ["No", "No"]}
    )
    assert list(satisfaction_summary(df)["attrition_rate"]) == [0.0, 0.0]


def test_attrition_rate_of_empty_data_is_zero():
    df = pd.DataFrame({"employee_id": [], "attrition": []})
    assert attrition_rate(df) == 0.0


def test_unknown_outcomes_are_excluded_from_rates():
    # 1 leaver out of 2 known outcomes = 50%; the blank row must not count.
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3],
            "department": ["Sales", "Sales", "Sales"],
            "attrition": ["Yes", "No", None],
        }
    )
    assert attrition_rate(df) == 50.0
    assert attrition_by_department(df)["employees"].tolist() == [2]
    assert unknown_outcome_count(df) == 1


def test_missing_employee_id_still_counts_in_headcount():
    # 3 of 5 left -> 60%, even though one ID is blank.
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, None, 4, 5],
            "department": ["Sales"] * 5,
            "attrition": ["Yes", "Yes", "Yes", "No", "No"],
        }
    )
    result = attrition_by_department(df)
    assert result["employees"].tolist() == [5]
    assert result["attrition_rate"].tolist() == [60.0]


def test_overtime_and_travel_sorted_highest_rate_first():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "overtime": ["No", "No", "Yes", "Yes"],
            "travel_frequency": ["Rarely", "Rarely", "Frequent", "Frequent"],
            "attrition": ["No", "No", "Yes", "No"],
        }
    )
    assert attrition_by_overtime(df)["overtime"].tolist() == ["Yes", "No"]
    assert attrition_by_travel(df)["travel_frequency"].tolist() == ["Frequent", "Rarely"]


def test_income_summary_shows_average_and_median():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3],
            "monthly_income": [3000, 4000, 11000],
            "attrition": ["No", "No", "No"],
        }
    )
    result = average_income_by_attrition(df)
    assert result["avg_monthly_income"].tolist() == [6000.0]
    assert result["median_monthly_income"].tolist() == [4000.0]
