"""Diagnose ages 13–18 and compare seasonal impulse caps across forecast origins."""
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

PRIOR = "Prior jiale"
OLDER = "Before long-history changes"
SELECTED = "Seasonality tenure taper 9-13"


def build(tables, grid, origin):
    records = training_records(tables, origin.ordinal)
    baseline = forecast_jiale(tables, grid, adjust_long_history=False)
    benchmark = np.asarray(published(tables, grid, calibrate_cash=True, cash_horizon=12))
    settings = COMMON | CALIBRATION
    ridge = renewal_blend(tables, grid, records, settings)
    flat = renewal_blend(tables, grid, records, COMMON | {"cash_horizon": 0})
    strong_season = renewal_blend(tables, grid, records, settings | {"seasonal_weight": 0.22})

    acquired = pd.to_datetime(grid.cohort_month).dt.to_period("M").astype("int64").to_numpy()
    tenure = (origin.ordinal - acquired)[:, None]
    age = grid.age_month.to_numpy()[:, None]
    lead = age - tenure
    observed = int(records[0].age.max())
    support = np.clip((observed + 6 - age) / 6, 0, 1)
    mature = mix(baseline, benchmark, 0.5 * np.clip((tenure - 8) / 6, 0, 1) *
                 np.clip((observed - 12) / 6, 0, 1))
    cash = 0.20 * (lead > 6) * (lead <= 9) * (ridge - flat)
    unseasoned = mature + cash
    extra_season = (0.5 * np.clip((7 - tenure) / 4, 0, 1) * support) * (strong_season - ridge)
    current = unseasoned + extra_season
    np.testing.assert_allclose(current, forecast_jiale(tables, grid, taper_mid_tenure=False),
                               rtol=0, atol=1e-10)
    out = {OLDER: baseline, PRIOR: current, "No extra seasonality": unseasoned,
           "Half extra seasonality": unseasoned + 0.5 * extra_season}
    for start, end in ((4, 7), (5, 8), (6, 9), (7, 10)):
        x = np.clip((end - lead) / (end - start), 0, 1)
        out[f"Seasonality lead taper {start}-{end}"] = unseasoned + x * extra_season
    for start, end in ((9, 13), (10, 14), (11, 15), (12, 16)):
        x = np.clip((end - age) / (end - start), 0, 1)
        out[f"Seasonality tenure taper {start}-{end}"] = unseasoned + x * extra_season
    for end in (13, 14, 15):
        x = np.minimum(np.clip((end - age) / 3, 0, 1), np.clip((9 - lead) / 3, 0, 1))
        out[f"Seasonality lead and tenure taper to 9/{end}"] = unseasoned + x * extra_season
    return out, {"mature_blend": mature - baseline, "cash_timing": cash, "extra_seasonality": extra_season}


def diagnosis(grid, future, models, components):
    is_mid = grid.age_month.between(13, 18).to_numpy()
    keys = ["cohort_month", "calendar_month", "age_month"]
    detail = grid.loc[is_mid, keys].copy()
    detail["actual_contribution"] = future.loc[is_mid, "contribution"].to_numpy()
    detail["actual_retained"] = future.loc[is_mid, "n_retained"].to_numpy()
    for label, name in (("earlier", OLDER), ("prior", PRIOR), ("selected", SELECTED)):
        detail[f"{label}_contribution"] = models[name][is_mid, 2]
        detail[f"{label}_retained"] = models[name][is_mid, 0]
    for name, x in components.items():
        detail[f"{name}_contribution_delta"] = x[is_mid, 2]
        detail[f"{name}_retained_delta"] = x[is_mid, 0]
    detail = detail.groupby(keys, as_index=False).sum()
    for label in ("earlier", "prior", "selected"):
        detail[f"{label}_signed_error"] = detail[f"{label}_contribution"] - detail.actual_contribution
        detail[f"{label}_abs_error"] = detail[f"{label}_signed_error"].abs()
    detail["prior_abs_error_increase"] = detail.prior_abs_error - detail.earlier_abs_error
    detail["selected_abs_error_change"] = detail.selected_abs_error - detail.prior_abs_error
    return detail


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
        horizons = sorted([remaining] + [n for n in (3, 6, 9) if n < remaining])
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
        models, components = build(training, grid, month)
        selected = predict(training, grid, seed=20261116)[PREDICTIONS].to_numpy()
        np.testing.assert_allclose(selected, models[SELECTED], rtol=0, atol=1e-10)
        mature = grid.age_month.ge(19).to_numpy()
        np.testing.assert_allclose(selected[mature], models[PRIOR][mature], rtol=0, atol=1e-10)
        models[SELECTED] = selected
        if month == pd.Period("2025-01"):
            diagnosis(grid, future, models, components).to_csv(args.diagnosis, index=False, float_format="%.9f")
        for name, values in models.items():
            prediction = grid.copy()
            prediction[PREDICTIONS] = values
            prediction = validate_output(prediction, grid)
            for horizon in horizons:
                end = str((month + horizon).start_time.date())
                actual = future.loc[future.calendar_month.le(end)]
                predicted = prediction.loc[prediction.calendar_month.le(end)]

                def wape(min_age=0, max_age=99):
                    older = actual.loc[actual.age_month.between(min_age, max_age)]
                    if older.empty:
                        return np.nan
                    return 100 * contribution_wape(predicted.loc[predicted.age_month.between(min_age, max_age)], older)

                rows.append(dict(model=name, training_through=str(month), horizon_months=horizon,
                                 forecast_rows=len(predicted), wape_pct=wape(), age13_plus_wape_pct=wape(13),
                                 age13_to18_wape_pct=wape(13, 18), age19_plus_wape_pct=wape(19)))
        print(f"Scored {month}", flush=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(args.scores, index=False, float_format="%.9f")
    print(scores.loc[scores.training_through.eq("2025-01") & scores.horizon_months.eq(11)]
          .sort_values("age13_plus_wape_pct").round(5).to_string(index=False))
    print(scores.loc[scores.horizon_months.isin([6, 9])].groupby(["model", "horizon_months"])[
        ["wape_pct", "age13_plus_wape_pct", "age19_plus_wape_pct"]].mean().unstack().round(5).to_string())


if __name__ == "__main__":
    main()
