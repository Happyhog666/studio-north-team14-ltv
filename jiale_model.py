"""Jiale's Studio North forecast with stronger renewal regularization."""

import numpy as np
import pandas as pd

from plan_model import forecast_plans as published_forecast
from temporal_model import forecast_plans, training_records


COMMON = dict(season=1, seasonal_weight=0.1, cash_fit="huber", cash_horizon=12)
CALIBRATION = dict(cash_penalty=350, cash_threshold=5, cash_mix=0.5)
MODEL_NAME = "Team 14: near-term renewal seasonality and mid-tenure cash calibration"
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


def young_cohort_cash_adjustment(tables, grid, origin, records, settings, prior):
    """Partially adjust receipts using recent paid cycles in young cohorts."""
    adjusted = renewal_blend(tables, grid, records, settings | {
        "cash_cell_prior": 100, "cash_cell_recency": 6,
    })
    entry = pd.to_datetime(grid.cohort_month).dt.to_period("M").astype("int64").to_numpy()
    origin_tenure = origin - entry
    age = grid.age_month.to_numpy()
    young_weight = np.clip((7 - origin_tenure) / 4, 0, 1)
    age_weight = np.clip((19 - age) / 3, 0, 1)
    return (0.5 * young_weight * age_weight)[:, None] * (adjusted[:, 1:] - prior[:, 1:])


def adjust_with_long_history(grid, origin, records, base, prior, flat, baseline, seasonal, *,
                             mature_guard, taper_mid_tenure):
    """Use different forecast adjustments for younger and more mature cohorts."""
    acquired = pd.to_datetime(grid.cohort_month).dt.to_period("M").astype("int64").to_numpy()
    tenure = (origin - acquired)[:, None]
    mature_weight = 0.5 * np.clip((tenure - 8) / 6, 0, 1)
    seasonal_weight = 0.5 * np.clip((12 - tenure) / 6, 0, 1)
    if mature_guard:
        oldest_observed_renewal = int(records[0].age.max())
        mature_weight *= np.clip((oldest_observed_renewal - 12) / 6, 0, 1)
        # Stronger seasonality is most useful for newer cohorts. Fade it when
        # projecting those cohorts beyond the tenure covered by renewal data.
        seasonal_weight = 0.5 * np.clip((7 - tenure) / 4, 0, 1)
        forecast_tenure = grid.age_month.to_numpy()[:, None]
        seasonal_weight *= np.clip((oldest_observed_renewal + 6 - forecast_tenure) / 6, 0, 1)
        if taper_mid_tenure:
            # The extra early-cohort effect fades before the mature tenure range.
            seasonal_weight *= np.clip((13 - forecast_tenure) / 4, 0, 1)
    forecast_months = pd.to_datetime(grid.calendar_month).dt.to_period("M").astype("int64").to_numpy()
    lead = (forecast_months - origin)[:, None]
    cash_delta = 0.20 * (lead > 6) * (lead <= 9) * (prior - flat)
    return mix(base, baseline, mature_weight) + seasonal_weight * (seasonal - prior) + cash_delta


def refine_competition_forecast(grid, origin, base, baseline, season_delta):
    age = grid.age_month.to_numpy()
    receipt_weight = 0.25 * np.minimum(np.clip((age - 8) / 5, 0, 1),
                                       np.clip((19 - age) / 3, 0, 1))
    # Compare cash per retained member at the same membership count.
    active_ratio = np.divide(base[:, :1], baseline[:, :1],
                             out=np.zeros_like(base[:, :1]), where=baseline[:, :1] > 0)
    base[:, 1:] += receipt_weight[:, None] * (baseline[:, 1:] * active_ratio - base[:, 1:])
    lead = pd.PeriodIndex(grid.calendar_month, freq="M").asi8 - origin
    season_weight = 0.25 * np.clip((13 - age) / 4, 0, 1) * np.clip((6 - lead) / 3, 0, 1)
    return base + season_weight[:, None] * season_delta


def forecast_jiale(tables, grid, *, flatten_short_history=True, adjust_long_history=True,
                   mature_guard=True, taper_mid_tenure=True, use_recent_renewals=False,
                   use_young_cash=False, refine_competition=False, annual_cash_weight=None):
    origin = pd.Period(grid.calendar_month.min(), freq="M").ordinal - 1
    records = training_records(tables, origin)
    tail = short_history_tail(records, origin) if flatten_short_history else {}
    calibrated = COMMON | CALIBRATION | tail
    prior = renewal_blend(tables, grid, records, calibrated)
    flat = renewal_blend(tables, grid, records, COMMON | {"cash_horizon": 0} | tail)
    stronger = renewal_blend(tables, grid, records, calibrated | {"renewal_penalty": 20})
    previous_candidate = soften_cash(grid, origin, prior, flat)
    base = stronger_ridge_blend(previous_candidate, prior, stronger)
    observed_months = origin - int(records[1].entry.min()) + 1
    if adjust_long_history and observed_months > SHORT_HISTORY_MONTHS:
        benchmark = np.asarray(published_forecast(tables, grid, calibrate_cash=True, cash_horizon=12))
        seasonal = renewal_blend(tables, grid, records, calibrated | {"seasonal_weight": 0.22})
        base = adjust_with_long_history(
            grid, origin, records, base, prior, flat, benchmark, seasonal, mature_guard=mature_guard,
            taper_mid_tenure=taper_mid_tenure,
        )
        if use_recent_renewals:
            # Use recent cohort experience for the next three renewal decisions.
            adjusted = renewal_blend(tables, grid, records, calibrated | {
                "hazard_shape": "smooth_age", "cohort_cycles": 3, "cohort_penalty": 100, "recent_cohort": 6,
            })
            weight = 0.25 * np.clip((19 - grid.age_month.to_numpy()) / 6, 0, 1)
            base += weight[:, None] * (adjusted - prior)
        if use_young_cash:
            base[:, 1:] += young_cohort_cash_adjustment(tables, grid, origin, records, calibrated, prior)
        if refine_competition:
            base = refine_competition_forecast(grid, origin, base, benchmark, seasonal - prior)
    if annual_cash_weight is not None:
        lead = pd.PeriodIndex(grid.calendar_month, freq="M").asi8 - origin
        base[:, 1:] += (0.20 * (lead > 6) * annual_cash_weight)[:, None] * (prior[:, 1:] - flat[:, 1:])
    return base
