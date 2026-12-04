"""Forecast with retention evidence from completed, earlier forecast windows."""
from collections.abc import MutableMapping

import numpy as np
import pandas as pd

from jiale_model import CALIBRATION, COMMON, SHORT_HISTORY_MONTHS, forecast_jiale, renewal_blend
from temporal_model import training_records


MODEL_NAME = "Team 14: rolling retention and robust receipt calibration"
SEGMENTS = ["channel", "primary_need"]
CELL = ["entry", *SEGMENTS]
AGE_BINS = [0, 6, 12, 18, np.inf]
MIN_HISTORY = 10


def previous_forecast(tables, grid):
    return forecast_jiale(tables, grid, use_recent_renewals=True, use_young_cash=True, refine_competition=True)


def snapshot(tables, origin):
    stop = (pd.Period(ordinal=origin, freq="M") + 1).start_time.strftime("%Y-%m-%d")
    known = tables.copy()
    for name, date in (("transactions", "occurred_at"), ("subscription_periods", "renewal_due_at"),
                       ("campaign_spend", "spend_date")):
        known[name] = tables[name].loc[tables[name][date].lt(stop)]
    return known


def months_as_dates(values):
    return pd.PeriodIndex.from_ordinals(values.to_numpy(dtype=int), freq="M").strftime("%Y-%m-%d")


def replay(tables, counts, origin):
    """Project the previous entry from a historical cutoff using observed survivors."""
    acquired = counts.loc[counts.month.eq(counts.entry) & counts.entry.le(origin), CELL + ["size"]]
    active = counts.loc[counts.month.eq(origin), CELL + ["size"]].rename(columns={"size": "origin_retained"})
    grid = acquired.rename(columns={"size": "n_acquired"}).merge(active, on=CELL, how="left", validate="one_to_one")
    grid["origin_retained"] = grid.origin_retained.fillna(0)
    grid = grid.merge(pd.DataFrame({"month": origin + np.arange(1, 4)}), how="cross")
    grid["cohort_month"] = months_as_dates(grid.entry)
    grid["calendar_month"] = months_as_dates(grid.month)
    grid["age_month"] = grid.month - grid.entry
    grid["expected"] = previous_forecast(snapshot(tables, origin), grid)[:, 0]
    totals = grid.groupby(["entry", "month", "age_month"], as_index=False).expected.sum()
    return totals


def retention_correction(tables, paid, origin, cache):
    """Estimate cash scaling from mature 1–3 month forecasts and actual retention."""
    first = int(paid.entry.min())
    early = max(first + MIN_HISTORY - 1, origin - 8)
    if early >= origin:
        return {}
    counts = paid.groupby([*CELL, "month"], as_index=False).size()
    forecasts = []
    for past in range(early, origin):
        if past not in cache:
            cache[past] = replay(tables, counts, past)
        forecasts.append(cache[past])
    prior = pd.concat(forecasts, ignore_index=True)
    prior = prior.loc[prior.month.between(origin - 5, origin) & prior.age_month.lt(19)]
    actual = counts.groupby(["entry", "month"], as_index=False)["size"].sum().rename(columns={"size": "actual"})
    settled = prior.merge(actual, on=["entry", "month"], how="left", validate="many_to_one")
    settled["actual"] = settled.actual.fillna(0)
    result = {}
    for band, sample in settled.groupby(pd.cut(settled.age_month, AGE_BINS, labels=False)):
        if sample.month.nunique() < 3 or len(sample) < 15:
            continue
        sample = sample.loc[sample.expected.gt(0)].copy()
        if sample.empty:
            continue
        sample["ratio"] = sample.actual / sample.expected
        sample = sample.sort_values("ratio")
        median = sample.loc[sample.expected.cumsum().ge(sample.expected.sum() / 2), "ratio"].iloc[0]
        result[band] = np.clip(median - 1, -0.04, 0.04)
    return result


def competition_forecast(tables, grid, *, replay_cache: MutableMapping | None = None):
    """Use recent retention misses to calibrate cash while preserving survivor forecasts."""
    origin = pd.Period(grid.calendar_month.min(), freq="M").ordinal - 1
    records = training_records(tables, origin)
    base = previous_forecast(tables, grid)
    if origin - int(records[1].entry.min()) + 1 <= SHORT_HISTORY_MONTHS:
        return base
    cash_settings = COMMON | CALIBRATION
    benchmark = renewal_blend(tables, grid, records, cash_settings)
    robust = renewal_blend(tables, grid, records, cash_settings | {"cash_mix": 1, "cash_penalty": 200})

    cache = {} if replay_cache is None else replay_cache
    correction = retention_correction(tables, records[1], origin, cache)
    age = grid.age_month.to_numpy()
    lead = pd.PeriodIndex(grid.calendar_month, freq="M").asi8 - origin
    age_weight = np.clip((19 - age) / 6, 0, 1)
    lead_weight = np.clip((6 - lead) / 3, 0, 1)
    local = pd.Series(pd.cut(age, AGE_BINS, labels=False)).map(correction).fillna(0).to_numpy()
    base[:, 1:] += age_weight[:, None] * (robust[:, 1:] - benchmark[:, 1:])
    base[:, 1:] *= (1 + age_weight * lead_weight * local)[:, None]
    return base
