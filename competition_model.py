"""Forecast with retention evidence from completed, earlier forecast windows."""
from collections.abc import MutableMapping

import numpy as np
import pandas as pd

from cohort_cash import refine_cohort_cash

from jiale_model import CALIBRATION, COMMON, SHORT_HISTORY_MONTHS, forecast_jiale, renewal_blend
from member_cash import refine_member_cash
from temporal_model import _design, _fit, _probability, training_records


MODEL_NAME = "Team 14: young-cohort renewals with mature member cash"
SEGMENTS = ["channel", "primary_need"]
CELL = ["entry", *SEGMENTS]
AGE_BINS = [0, 6, 12, 18, np.inf]
MIN_HISTORY = 10


def previous_forecast(tables, grid, *, annual_cash_weight=None):
    return forecast_jiale(tables, grid, use_recent_renewals=True, use_young_cash=True, refine_competition=True,
                          annual_cash_weight=annual_cash_weight)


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


def apply_mid_tenure_survival(base, grid, paid, origin, lead):
    """Scale near-term cash by the direct survival estimate in middle tenure."""
    age = grid.age_month.to_numpy()
    eligible = (age > 10) & (age < 19) & (lead <= 3) & (base[:, 0] > 0)
    if not eligible.any():
        return base
    membership = pd.MultiIndex.from_frame(paid[["person_id", "month"]])
    active = paid.month.eq(origin).to_numpy()
    cohort_age = paid.age.to_numpy()
    log_age = np.log1p(cohort_age)
    phase = paid.month.to_numpy() * (2 * np.pi / 12)
    premium = paid.premium.to_numpy()
    design = np.column_stack((np.ones(len(paid)), log_age, cohort_age == 0, cohort_age == 1,
                              np.maximum(log_age - np.log(7), 0), premium, premium * log_age,
                              paid.channel.eq("partner"), paid.primary_need.eq("build_skill"),
                              (paid.month - paid.month.min()) / 12,
                              0.5 * np.sin(phase), 0.5 * np.cos(phase))).astype(float)
    cells = paid.loc[active, CELL].copy()
    survivors = np.ones(active.sum())
    for horizon in range(1, int(lead[eligible].max()) + 1):
        settled = paid.month.le(origin - horizon).to_numpy()
        labels = pd.MultiIndex.from_arrays([paid.person_id, paid.month + horizon]).isin(membership)
        coefficients = _fit(design[settled], labels[settled].astype(float), 10)
        survivors = np.minimum(survivors, _probability(design[active], coefficients))
        cells[horizon] = survivors
    totals = cells.groupby(CELL, as_index=False).sum()
    targets = grid.loc[eligible, SEGMENTS].assign(
        entry=pd.PeriodIndex(grid.loc[eligible, "cohort_month"], freq="M").asi8)
    expected = targets.merge(totals, on=CELL, how="left", validate="many_to_one").fillna(0)
    mass = expected[list(range(1, int(lead[eligible].max()) + 1))].to_numpy()
    ratio = mass[np.arange(len(targets)), lead[eligible] - 1] / base[eligible, 0]
    weight = 0.5 * np.clip((19 - age[eligible]) / 6, 0, 1) * np.clip((age[eligible] - 10) / 3, 0, 1)
    base[eligible, 1:] *= (1 + weight * (ratio - 1))[:, None]
    return base


def calibrate_young_cohort_cash(forecast, grid, records, origin, lead, observed_months):
    """Use recent cohort renewal surprises to adjust cash early in tenure."""
    age = grid.age_month.to_numpy()
    eligible = (age < 10) & (lead < 6) & (forecast[:, 0] > 0)
    if observed_months <= 13 or not eligible.any():
        return forecast
    renewals, paid = records
    target = renewals.paid.to_numpy(dtype=float)
    entry = pd.PeriodIndex(grid.loc[eligible, "cohort_month"], freq="M").asi8
    decay = np.exp((renewals.month - origin) / 4)
    recent = np.zeros(eligible.sum())
    for clock, share in (("calendar", 0.75), ("cohort", 0.25)):
        design = _design(renewals.age, renewals.entry, renewals.previous,
                         renewals.channel.eq("partner"), renewals.primary_need.eq("build_skill"),
                         int(paid.entry.min()), origin, clock, seasonal_weight=0.22)
        probability = _probability(design, _fit(design, target, 10))
        evidence = pd.DataFrame({
            "entry": renewals.entry,
            "residual": (target - probability) * decay,
            "information": probability * (1 - probability) * decay,
        }).groupby("entry").sum()
        correction = (evidence.residual / (evidence.information + 16)).clip(-0.30, 0.30)
        recent += share * correction.reindex(entry).fillna(0).to_numpy()
    age_weight = np.clip((10 - age[eligible]) / 6, 0, 1)
    short = lead[eligible]
    lead_weight = np.minimum(1, 3 / short) * np.clip((6 - short) / 3, 0, 1)
    support = np.clip((observed_months - 13) / 6, 0, 1)
    survival = forecast[eligible, 0] / grid.origin_retained.to_numpy()[eligible]
    log_change = np.expm1(-0.5 * age_weight * lead_weight * support * recent)
    forecast[eligible, 1:] *= np.exp(log_change * np.log(survival))[:, None]
    return forecast


def competition_forecast(tables, grid, *, replay_cache: MutableMapping | None = None,
                         mid_tenure_survival=False, member_cash=False, young_renewals=False,
                         mature_cash=False, cohort_cash=False, mature_weight=0.5, annual_cash_weight=None):
    """Use recent retention misses to calibrate cash while preserving survivor forecasts."""
    origin = pd.Period(grid.calendar_month.min(), freq="M").ordinal - 1
    records = training_records(tables, origin)
    base = previous_forecast(tables, grid, annual_cash_weight=annual_cash_weight)
    observed_months = origin - int(records[1].entry.min()) + 1
    if observed_months <= SHORT_HISTORY_MONTHS:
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
    if mid_tenure_survival:
        base = apply_mid_tenure_survival(base, grid, records[1], origin, lead)
    if member_cash:
        base = refine_member_cash(tables, grid, records[1], origin, lead, base, mature_cash=mature_cash,
                                  mature_weight=mature_weight)
    if young_renewals:
        base = calibrate_young_cohort_cash(base, grid, records, origin, lead, observed_months)
    if cohort_cash:
        base = refine_cohort_cash(tables, grid, records[1], origin, lead, base)
    return base
