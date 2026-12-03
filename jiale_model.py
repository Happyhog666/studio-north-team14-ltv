"""Jiale's Studio North forecast with stronger renewal regularization."""

import numpy as np
import pandas as pd

from temporal_model import forecast_plans, training_records


COMMON = dict(season=1, seasonal_weight=0.1, cash_fit="huber", cash_horizon=12)
CALIBRATION = dict(cash_penalty=350, cash_threshold=5, cash_mix=0.5)
MODEL_NAME = "Jiale: renewal ridge blend with a flat tail for short histories"
SHORT_HISTORY_MONTHS = 12
MIN_TAIL_START_AGE = 6


def mix(left, right, fraction):
    return (1 - fraction) * left + fraction * right


def soften_cash(grid, origin, prior, flat):
    forecast_months = pd.to_datetime(grid.calendar_month).dt.to_period("M").astype("int64").to_numpy()
    return mix(prior, flat, 0.20 * (forecast_months[:, None] - origin > 6))


def renewal_blend(tables, grid, records, settings, cohort_weight=0.25):
    calendar, cohort = (
        np.asarray(forecast_plans(tables, grid, records=records, **(dict(renewal_time=clock) | settings)))
        for clock in ("calendar", "cohort")
    )
    return mix(calendar, cohort, cohort_weight)


def stronger_ridge_blend(previous_candidate, prior, stronger_renewal):
    # Keep the previous cash adjustment and average the two renewal forecasts.
    return previous_candidate + 0.5 * (stronger_renewal - prior)


def short_history_tail(records, origin):
    """Freeze the tenure effect at the oldest renewal age only for short histories."""
    renewals, paid = records
    observed_months = origin - int(paid.entry.min()) + 1
    if observed_months >= SHORT_HISTORY_MONTHS or renewals.empty:
        return {}
    oldest_renewal = int(renewals.age.max())
    if oldest_renewal < MIN_TAIL_START_AGE:
        return {}
    return {"renewal_cap": oldest_renewal}


def forecast_jiale(tables, grid, *, flatten_short_history=True):
    origin = pd.Period(grid.calendar_month.min(), freq="M").ordinal - 1
    records = training_records(tables, origin)
    tail = short_history_tail(records, origin) if flatten_short_history else {}
    calibrated = COMMON | CALIBRATION | tail
    prior = renewal_blend(tables, grid, records, calibrated)
    flat = renewal_blend(tables, grid, records, COMMON | {"cash_horizon": 0} | tail)
    stronger = renewal_blend(tables, grid, records, calibrated | {"renewal_penalty": 20})
    previous_candidate = soften_cash(grid, origin, prior, flat)
    return stronger_ridge_blend(previous_candidate, prior, stronger)
