"""Diagnose and test maturity adjustments on common chronological windows."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import contribution_wape
from jiale_model import CALIBRATION, COMMON, forecast_jiale, mix, renewal_blend
from main import EXPOSURES, KEYS, PREDICTIONS, load_tables, predict, validate_output
from plan_model import forecast_plans as published
from temporal_model import training_records

SELECTED_MODEL = "Mature evidence and seasonality for first half-year cohorts with support taper"


def candidates(tables, grid, month):
    records = training_records(tables, month.ordinal)
    settings = COMMON | CALIBRATION
    base = forecast_jiale(tables, grid, adjust_long_history=False)
    benchmark = np.asarray(published(tables, grid, calibrate_cash=True, cash_horizon=12))
    ridge = renewal_blend(tables, grid, records, settings)
    seasonal = renewal_blend(tables, grid, records, settings | {"seasonal_weight": 0.22})
    recent = renewal_blend(tables, grid, records, settings | {"cohort_penalty": 100, "recent_cohort": 6})
    flat = renewal_blend(tables, grid, records, COMMON | {"cash_horizon": 0})
    acquired = pd.to_datetime(grid.cohort_month).dt.to_period("M").astype("int64").to_numpy()
    tenure = (month.ordinal - acquired)[:, None]
    lead = (grid.age_month.to_numpy()[:, None] - tenure)
    age = grid.age_month.to_numpy()[:, None]
    mature_delta = 0.5 * np.clip((tenure - 8) / 6, 0, 1) * (benchmark - base)
    seasonal_delta = 0.5 * np.clip((12 - tenure) / 6, 0, 1) * (seasonal - ridge)
    cash_delta = 0.20 * (lead > 6) * (lead <= 9) * (ridge - flat)
    oldest_observed = int(records[0].age.max())
    maturity_support = np.clip((oldest_observed - 12) / 6, 0, 1)
    early_season = 0.5 * np.clip((7 - tenure) / 4, 0, 1) * (seasonal - ridge)
    previous = base + mature_delta + seasonal_delta + cash_delta
    adjustments = {
        "Mature blend only": mature_delta, "Seasonality only": seasonal_delta,
        "Cash timing only": cash_delta, "Previous less seasonality": mature_delta + cash_delta,
        "Previous less mature blend": seasonal_delta + cash_delta,
        "Previous less cash timing": mature_delta + seasonal_delta,
    }
    for start, end in [(6, 10), (4, 8), (3, 7)]:
        adjustments[f"Seasonality for tenure {start} through {end}"] = (
            mature_delta + cash_delta + 0.5 * np.clip((end - tenure) / (end - start), 0, 1) * (seasonal - ridge)
        )
    adjustments |= {
        "Half seasonal adjustment": mature_delta + cash_delta + 0.5 * seasonal_delta,
        "Fade seasonal adjustment at months 6 to 10": (
            mature_delta + cash_delta + np.clip((10 - lead) / 4, 0, 1) * seasonal_delta),
        "Fade seasonal adjustment at ages 13 to 19": (
            mature_delta + cash_delta + np.clip((19 - age) / 6, 0, 1) * seasonal_delta),
        "Fade seasonal adjustment above observed age": (
            mature_delta + cash_delta + np.clip((int(records[0].age.max()) + 6 - age) / 6, 0, 1) * seasonal_delta),
        "Seasonality with recent cohort renewal adjustment": (
            mature_delta + cash_delta + seasonal_delta + 0.25 * np.clip((12 - tenure) / 6, 0, 1) * (recent - ridge)),
        "Limit mature blend when little mature history": (
            mature_delta * np.clip((int(records[0].age.max()) - 12) / 6, 0, 1) + cash_delta + seasonal_delta),
        "Limit both maturity effects when little mature history": (
            mature_delta * maturity_support + cash_delta
            + np.clip((oldest_observed + 6 - age) / 6, 0, 1) * seasonal_delta),
        "Mature evidence and seasonality for first half-year cohorts": (
            mature_delta * maturity_support + cash_delta + early_season),
        SELECTED_MODEL: (
            mature_delta * maturity_support + cash_delta
            + np.clip((oldest_observed + 6 - age) / 6, 0, 1) * early_season),
        "Mature evidence and seasonality for tenure 3 through 9": (
            mature_delta * maturity_support + cash_delta
            + 0.5 * np.clip((9 - tenure) / 6, 0, 1) * (seasonal - ridge)),
    }
    components = {"mature_blend": mature_delta, "seasonal": seasonal_delta, "cash_timing": cash_delta}
    return base, {"Prior long-history jiale": previous} | {
        name: base + delta for name, delta in adjustments.items()
    }, components


def diagnosis(grid, actual, base, current, components):
    mask = grid.age_month.ge(19).to_numpy()
    cells = grid.loc[mask, ["cohort_month", "calendar_month", "age_month"]].copy()
    cells["actual_contribution"] = actual.loc[mask, "contribution"].to_numpy()
    cells["actual_retained"] = actual.loc[mask, "n_retained"].to_numpy()
    for name, predictions in (("older_jiale", base), ("current_jiale", current)):
        cells[f"{name}_contribution"] = predictions[mask, 2]
        cells[f"{name}_retained"] = predictions[mask, 0]
    for name, adjustment in components.items():
        cells[f"{name}_contribution_delta"] = adjustment[mask, 2]
        cells[f"{name}_retained_delta"] = adjustment[mask, 0]
    group = ["cohort_month", "calendar_month", "age_month"]
    rows = cells.groupby(group, as_index=False).sum()
    for name in ("older_jiale", "current_jiale"):
        error = rows[f"{name}_contribution"] - rows.actual_contribution
        rows[f"{name}_signed_error"] = error
        rows[f"{name}_abs_error"] = error.abs()
    rows["abs_error_increase"] = rows.current_jiale_abs_error - rows.older_jiale_abs_error
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("diagnosis", type=Path)
    args = parser.parse_args()
    contract = json.loads(Path(__file__).with_name("submission-contract.json").read_text())
    tables = load_tables(args.release / "data", contract)
    history = pd.read_csv(args.release / "examples/reference/tables/cohort_age_summary.csv")
    rows = []
    for month in pd.period_range("2025-01", "2025-11", freq="M"):
        remaining = pd.Period("2025-12").ordinal - month.ordinal
        horizons = sorted([remaining] + [length for length in (3, 6, 9) if length < remaining])
        cutoff = str((month + 1).start_time.date())
        training = tables.copy()
        for table, date in [("transactions", "occurred_at"), ("subscription_periods", "renewal_due_at"),
                            ("campaign_spend", "spend_date")]:
            training[table] = tables[table].loc[tables[table][date].lt(cutoff)].copy()
        known = history.loc[history.calendar_month.eq(str(month.start_time.date())),
                            KEYS[:3] + ["n_retained"]].rename(columns={"n_retained": "origin_retained"})
        future = history.loc[history.calendar_month.ge(cutoff)].merge(
            known, on=KEYS[:3], validate="many_to_one")
        grid = future[KEYS + EXPOSURES].copy()
        base, models, components = candidates(training, grid, month)
        selected = predict(training, grid, seed=20261116)[PREDICTIONS].to_numpy()
        prior = forecast_jiale(training, grid, mature_guard=False)
        np.testing.assert_allclose(selected, models[SELECTED_MODEL], rtol=0, atol=1e-10)
        np.testing.assert_allclose(prior, models["Prior long-history jiale"], rtol=0, atol=1e-10)
        models[SELECTED_MODEL] = selected
        models["Prior long-history jiale"] = prior
        if month == pd.Period("2025-01"):
            detail = diagnosis(grid, future, base, prior, components)
            detail.to_csv(args.diagnosis, index=False, float_format="%.9f")
            print(detail.round(2).to_string(index=False), flush=True)
        for name, values in {"Older jiale": base, **models}.items():
            forecast = grid.copy()
            forecast[PREDICTIONS] = values
            forecast = validate_output(forecast, grid)
            for horizon in horizons:
                end = str((month + horizon).start_time.date())
                actual = future.loc[future.calendar_month.le(end)]
                predicted = forecast.loc[forecast.calendar_month.le(end)]

                def wape(min_age=0):
                    subset = actual.loc[actual.age_month.ge(min_age)]
                    if subset.empty:
                        return np.nan
                    return 100 * contribution_wape(predicted.loc[predicted.age_month.ge(min_age)], subset)

                rows.append(dict(model=name, training_through=str(month), horizon_months=horizon,
                                 forecast_rows=len(predicted), wape_pct=wape(), age13_plus_wape_pct=wape(13),
                                 age19_plus_wape_pct=wape(19)))
        print(f"Scored {month}: {horizons}", flush=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(args.scores, index=False, float_format="%.9f")
    overview = scores.loc[scores.horizon_months.isin((6, 9))].groupby(["model", "horizon_months"])[
        ["wape_pct", "age19_plus_wape_pct"]].mean().unstack()
    january = scores.loc[scores.training_through.eq("2025-01") & scores.horizon_months.eq(11)].set_index("model")
    print(overview.round(4).to_string())
    print(january[["wape_pct", "age13_plus_wape_pct", "age19_plus_wape_pct"]].round(4).to_string())


if __name__ == "__main__":
    main()
