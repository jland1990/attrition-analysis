"""End-to-end checks on the real BrightPath dataset and the report script.

The expected numbers below were counted by hand from data/employees.csv.
If the dataset is replaced, these values must be updated on purpose.
"""
import subprocess
import sys
from pathlib import Path

import pytest

from load_data import clean_employee_data, load_employee_data
from metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_by_travel,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
    unknown_outcome_count,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def employees():
    return clean_employee_data(load_employee_data(str(REPO_ROOT / "data" / "employees.csv")))


def rates(table, key):
    return dict(zip(table[key], table["attrition_rate"]))


def test_overall_rate(employees):
    assert len(employees) == 30
    assert unknown_outcome_count(employees) == 0
    assert attrition_rate(employees) == 43.33  # 13 of 30


def test_department_rates(employees):
    assert rates(attrition_by_department(employees), "department") == {
        "Sales": 60.0,
        "Support": 60.0,
        "Operations": 40.0,
        "HR": 40.0,
        "IT": 40.0,
        "Finance": 20.0,
    }


def test_overtime_rates(employees):
    assert rates(attrition_by_overtime(employees), "overtime") == {"Yes": 100.0, "No": 0.0}


def test_travel_rates(employees):
    assert rates(attrition_by_travel(employees), "travel_frequency") == {
        "Frequent": 100.0,
        "Occasional": 22.22,
        "Rarely": 0.0,
    }


def test_satisfaction_rates(employees):
    assert rates(satisfaction_summary(employees), "job_satisfaction") == {
        1: 100.0,
        2: 100.0,
        3: 0.0,
        4: 0.0,
    }


def test_income_by_attrition(employees):
    result = average_income_by_attrition(employees).set_index("attrition")
    assert result.loc["Yes", "avg_monthly_income"] == 4415.38
    assert result.loc["No", "avg_monthly_income"] == 6311.76
    assert result.loc["Yes", "median_monthly_income"] == 4300.0
    assert result.loc["No", "median_monthly_income"] == 6200.0


def test_report_script_runs_and_prints_every_section():
    result = subprocess.run(
        [sys.executable, "src/analyze_attrition.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    for title in [
        "Overall Attrition Rate",
        "Attrition by Department",
        "Attrition by Overtime",
        "Attrition by Travel Frequency",
        "Average Monthly Income by Attrition",
        "Job Satisfaction Summary",
    ]:
        assert title in result.stdout
    assert "43.33%" in result.stdout
