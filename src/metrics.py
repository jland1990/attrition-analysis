import pandas as pd

KNOWN_OUTCOMES = ["Yes", "No"]


def known_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only employees whose attrition outcome is known ("Yes" or "No").

    Rows with a missing or unrecognised outcome would otherwise count in the
    headcount but never as a leaver, which pulls every rate down.
    """
    return df[df["attrition"].isin(KNOWN_OUTCOMES)]


def unknown_outcome_count(df: pd.DataFrame) -> int:
    """Number of employees left out of the rates because their outcome is unknown."""
    return len(df) - len(known_outcomes(df))


def attrition_rate(df: pd.DataFrame) -> float:
    known = known_outcomes(df)
    if len(known) == 0:
        return 0.0
    leavers = (known["attrition"] == "Yes").sum()
    return round((leavers / len(known)) * 100, 2)


def attrition_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Headcount, leavers and attrition rate for each value of `column`.

    The rate is the share of people in each group who left:
    leavers in the group / employees in the group.
    """
    known = known_outcomes(df)
    grouped = known.groupby(column).agg(
        employees=("attrition", "size"),
        leavers=("attrition", lambda s: (s == "Yes").sum()),
    )
    grouped["attrition_rate"] = round((grouped["leavers"] / grouped["employees"]) * 100, 2)
    return grouped.sort_values("attrition_rate", ascending=False).reset_index()


def attrition_by_department(df: pd.DataFrame) -> pd.DataFrame:
    return attrition_by(df, "department")


def attrition_by_overtime(df: pd.DataFrame) -> pd.DataFrame:
    return attrition_by(df, "overtime")


def attrition_by_travel(df: pd.DataFrame) -> pd.DataFrame:
    return attrition_by(df, "travel_frequency")


def average_income_by_attrition(df: pd.DataFrame) -> pd.DataFrame:
    known = known_outcomes(df)
    return (
        known.groupby("attrition")["monthly_income"]
        .agg(avg_monthly_income="mean", median_monthly_income="median")
        .round(2)
        .reset_index()
    )


def satisfaction_summary(df: pd.DataFrame) -> pd.DataFrame:
    # Sorted by score (1 = least satisfied) rather than by rate, so the
    # trend across the scale is easy to read.
    return attrition_by(df, "job_satisfaction").sort_values("job_satisfaction").reset_index(drop=True)
