"""Jiale's Studio North forecast with stronger renewal regularization."""

import numpy as np
import pandas as pd

from temporal_model import forecast_plans, training_records


COMMON = dict(season=1, seasonal_weight=0.1, cash_fit="huber", cash_horizon=12)
CALIBRATION = dict(cash_penalty=350, cash_threshold=5, cash_mix=0.5)
MODEL_NAME = "Jiale: renewal ridge blend and softer cash trend from month 7"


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


def forecast_jiale(tables, grid):
    origin = pd.Period(grid.calendar_month.min(), freq="M").ordinal - 1
    records = training_records(tables, origin)
    calibrated = COMMON | CALIBRATION
    prior = renewal_blend(tables, grid, records, calibrated)
    flat = renewal_blend(tables, grid, records, COMMON | {"cash_horizon": 0})
    stronger = renewal_blend(tables, grid, records, calibrated | {"renewal_penalty": 20})
    previous_candidate = soften_cash(grid, origin, prior, flat)
    return stronger_ridge_blend(previous_candidate, prior, stronger)
