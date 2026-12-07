"""Deterministic CSV validation, energy summaries, and sample tariff calculations."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Sequence, TextIO

import pandas as pd


REQUIRED_COLUMNS = (
    "date",
    "house_id",
    "kwh_used",
    "ac_hours",
    "occupants",
    "avg_temp_c",
)

# Sample progressive tariff; it is illustrative and is not an official utility tariff.
IS_SAMPLE_TARIFF = True
SAMPLE_TARIFF_NOTE = "Sample rates for demonstration only; not an official utility tariff."
DEFAULT_SLABS: tuple[tuple[float | None, float], ...] = (
    (100.0, 3.0),
    (200.0, 5.0),
    (300.0, 7.0),
    (None, 9.0),
)


def validate_and_load_csv(file_or_path: str | Path | BinaryIO | TextIO) -> pd.DataFrame:
    """Load a usage CSV, normalize column types, and raise a clear ValueError if invalid."""
    try:
        df = pd.read_csv(file_or_path)
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        raise ValueError(f"Unable to read a non-empty CSV file: {exc}") from exc

    if df.empty:
        raise ValueError("CSV contains no data rows.")

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing_columns)}")

    df = df.copy()
    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    invalid_dates = parsed_dates.isna()
    if invalid_dates.any():
        raise ValueError(f"Column 'date' contains {int(invalid_dates.sum())} invalid or empty value(s).")
    df["date"] = parsed_dates

    for column in ("kwh_used", "ac_hours", "occupants", "avg_temp_c"):
        parsed_values = pd.to_numeric(df[column], errors="coerce")
        invalid_values = parsed_values.isna()
        if invalid_values.any():
            raise ValueError(
                f"Column '{column}' contains {int(invalid_values.sum())} invalid or empty value(s)."
            )
        df[column] = parsed_values

    if df["house_id"].isna().any():
        raise ValueError("Column 'house_id' contains empty value(s).")
    df["house_id"] = df["house_id"].astype(str)
    return df


def filter_usage_df(
    df: pd.DataFrame,
    house_id: str | None = None,
    start_date: Any = None,
    end_date: Any = None,
) -> pd.DataFrame:
    """Return a copy filtered by house and inclusive date bounds."""
    filtered = df.copy()
    if house_id is not None:
        filtered = filtered.loc[filtered["house_id"].astype(str) == str(house_id)]
    if start_date is not None:
        start = pd.to_datetime(start_date, errors="raise").normalize()
        filtered = filtered.loc[pd.to_datetime(filtered["date"]) >= start]
    if end_date is not None:
        end_exclusive = pd.to_datetime(end_date, errors="raise").normalize() + pd.Timedelta(days=1)
        filtered = filtered.loc[pd.to_datetime(filtered["date"]) < end_exclusive]
    return filtered.copy()


def compute_usage_summaries(df: pd.DataFrame) -> dict[str, Any]:
    """Compute daily, weekly, monthly, overall, and simple pattern summaries."""
    if df.empty:
        raise ValueError("Cannot compute usage summaries for an empty dataset.")

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="raise")
    work["kwh_used"] = pd.to_numeric(work["kwh_used"], errors="raise")
    work["ac_hours"] = pd.to_numeric(work["ac_hours"], errors="raise")
    work["avg_temp_c"] = pd.to_numeric(work["avg_temp_c"], errors="raise")

    daily = (
        work.groupby("date", as_index=False)
        .agg(
            total_kwh=("kwh_used", "sum"),
            average_kwh=("kwh_used", "mean"),
            average_ac_hours=("ac_hours", "mean"),
            average_temp_c=("avg_temp_c", "mean"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    daily["week_start"] = daily["date"] - pd.to_timedelta(daily["date"].dt.weekday, unit="D")
    daily["month"] = daily["date"].dt.to_period("M").astype(str)

    weekly = (
        daily.groupby("week_start", as_index=False)
        .agg(
            total_kwh=("total_kwh", "sum"),
            average_daily_kwh=("total_kwh", "mean"),
            days=("date", "count"),
        )
        .sort_values("week_start")
        .reset_index(drop=True)
    )
    monthly = (
        daily.groupby("month", as_index=False)
        .agg(
            total_kwh=("total_kwh", "sum"),
            average_daily_kwh=("total_kwh", "mean"),
            days=("date", "count"),
        )
        .sort_values("month")
        .reset_index(drop=True)
    )

    total_kwh = float(work["kwh_used"].sum())
    average_daily_kwh = float(daily["total_kwh"].mean())
    peak_kwh = float(daily["total_kwh"].max())
    peak_days = daily.loc[daily["total_kwh"] == peak_kwh, ["date", "total_kwh"]]
    peak_usage_days = [
        {"date": row.date, "kwh": float(row.total_kwh)}
        for row in peak_days.itertuples(index=False)
    ]

    hot_threshold = float(work["avg_temp_c"].median())
    high_ac_threshold = float(work["ac_hours"].median())
    hot_days = work.loc[work["avg_temp_c"] > hot_threshold, "kwh_used"]
    cool_days = work.loc[work["avg_temp_c"] <= hot_threshold, "kwh_used"]
    high_ac_days = work.loc[work["ac_hours"] > high_ac_threshold, "kwh_used"]
    low_ac_days = work.loc[work["ac_hours"] <= high_ac_threshold, "kwh_used"]

    return {
        "daily": daily.drop(columns=["week_start", "month"]),
        "weekly": weekly,
        "monthly": monthly,
        "overall": {
            "total_kwh": total_kwh,
            "average_daily_kwh": average_daily_kwh,
            "average_ac_hours": float(work["ac_hours"].mean()),
            "average_temp_c": float(work["avg_temp_c"].mean()),
            "peak_kwh": peak_kwh,
            "peak_usage_days": peak_usage_days,
            "days": int(daily["date"].nunique()),
        },
        "patterns": {
            "hot_day_temperature_threshold_c": hot_threshold,
            "cool_day_temperature_threshold_c": hot_threshold,
            "average_kwh_on_hot_days": float(hot_days.mean()) if not hot_days.empty else None,
            "average_kwh_on_cool_days": float(cool_days.mean()) if not cool_days.empty else None,
            "high_ac_hours_threshold": high_ac_threshold,
            "low_ac_hours_threshold": high_ac_threshold,
            "average_kwh_on_high_ac_days": float(high_ac_days.mean()) if not high_ac_days.empty else None,
            "average_kwh_on_low_ac_days": float(low_ac_days.mean()) if not low_ac_days.empty else None,
        },
    }


def _normalize_slabs(
    slabs: Iterable[Sequence[float | None]] | None,
) -> list[tuple[float | None, float]]:
    source = list(DEFAULT_SLABS if slabs is None else slabs)
    normalized: list[tuple[float | None, float]] = []
    previous_limit = 0.0
    for index, slab in enumerate(source):
        if len(slab) != 2:
            raise ValueError("Each tariff slab must be a (upper_limit, rate_per_unit) pair.")
        upper_limit, rate = slab
        upper = None if upper_limit is None else float(upper_limit)
        unit_rate = float(rate)
        if upper is not None and (
            not math.isfinite(upper) or upper <= previous_limit or upper <= 0
        ):
            raise ValueError("Tariff slab upper limits must be strictly increasing and positive.")
        if not math.isfinite(unit_rate) or unit_rate < 0:
            raise ValueError("Tariff rates must be finite and non-negative.")
        if upper is None and index != len(source) - 1:
            raise ValueError("The unbounded tariff slab must be the final slab.")
        normalized.append((upper, unit_rate))
        if upper is not None:
            previous_limit = upper
    if not normalized or normalized[-1][0] is not None:
        raise ValueError("Tariff slabs must end with an unbounded slab (upper_limit=None).")
    return normalized


def calculate_slab_bill(
    total_kwh: float,
    slabs: Iterable[Sequence[float | None]] | None = None,
) -> dict[str, Any]:
    """Calculate progressive slab charges using (upper_limit, rate) pairs."""
    usage = float(total_kwh)
    if not math.isfinite(usage) or usage < 0:
        raise ValueError("total_kwh must be a finite, non-negative number.")

    normalized_slabs = _normalize_slabs(slabs)
    breakdown: list[dict[str, float | None]] = []
    lower_limit = 0.0
    remaining = usage
    total_cost = 0.0

    for upper_limit, rate in normalized_slabs:
        capacity = float("inf") if upper_limit is None else upper_limit - lower_limit
        units = min(remaining, capacity)
        cost = units * rate
        breakdown.append(
            {
                "lower_limit": lower_limit,
                "upper_limit": upper_limit,
                "units": float(units),
                "rate_per_unit": rate,
                "cost": float(cost),
            }
        )
        remaining -= units
        total_cost += cost
        if upper_limit is not None:
            lower_limit = upper_limit

    return {
        "total_kwh": usage,
        "total_bill": float(total_cost),
        "breakdown": breakdown,
        "is_sample_tariff": IS_SAMPLE_TARIFF,
        "note": SAMPLE_TARIFF_NOTE,
    }


def simulate_what_if_bill(
    df: pd.DataFrame,
    reduction_pct: float | None = None,
    target_ac_hours: float | None = None,
    daily_kwh_delta: float | None = None,
    slabs: Iterable[Sequence[float | None]] | None = None,
) -> dict[str, Any]:
    """Simulate daily changes and compare progressive bills.

    ``target_ac_hours`` caps each day's AC hours and scales that day's kWh by
    the same target/current-hours ratio. If the original AC hours are zero,
    AC targeting leaves that day's kWh unchanged.
    """
    if df.empty:
        raise ValueError("Cannot simulate a bill for an empty dataset.")

    simulated = df.copy()
    for column in ("kwh_used", "ac_hours"):
        if column not in simulated.columns:
            raise ValueError(f"Dataset is missing required column '{column}'.")
        simulated[column] = pd.to_numeric(simulated[column], errors="raise")
    simulated["kwh_used"] = simulated["kwh_used"].clip(lower=0)
    simulated["ac_hours"] = simulated["ac_hours"].clip(lower=0)

    if reduction_pct is not None:
        reduction = float(reduction_pct)
        if not 0 <= reduction <= 100:
            raise ValueError("reduction_pct must be between 0 and 100.")
        simulated["kwh_used"] *= 1 - reduction / 100

    if target_ac_hours is not None:
        target = float(target_ac_hours)
        if not math.isfinite(target) or target < 0:
            raise ValueError("target_ac_hours must be finite and non-negative.")
        original_hours = simulated["ac_hours"].copy()
        ratio = (target / original_hours.where(original_hours > 0)).fillna(1.0)
        simulated["kwh_used"] *= ratio
        simulated["ac_hours"] = original_hours.clip(upper=target)

    if daily_kwh_delta is not None:
        delta = float(daily_kwh_delta)
        if not math.isfinite(delta):
            raise ValueError("daily_kwh_delta must be finite.")
        simulated["kwh_used"] += delta

    simulated["kwh_used"] = simulated["kwh_used"].clip(lower=0)
    baseline_kwh = float(pd.to_numeric(df["kwh_used"], errors="raise").clip(lower=0).sum())
    simulated_kwh = float(simulated["kwh_used"].sum())
    baseline_bill_details = calculate_slab_bill(baseline_kwh, slabs=slabs)
    simulated_bill_details = calculate_slab_bill(simulated_kwh, slabs=slabs)
    baseline_bill = baseline_bill_details["total_bill"]
    new_bill = simulated_bill_details["total_bill"]

    return {
        "baseline_kwh": baseline_kwh,
        "simulated_kwh": simulated_kwh,
        "kwh_saved": baseline_kwh - simulated_kwh,
        "baseline_bill": baseline_bill,
        "new_bill": new_bill,
        "bill_savings": baseline_bill - new_bill,
        "baseline_bill_breakdown": baseline_bill_details["breakdown"],
        "new_bill_breakdown": simulated_bill_details["breakdown"],
    }
