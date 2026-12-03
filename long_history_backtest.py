"""Compare long-history adjustments using chronological Studio North windows."""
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

SELECTED_MODEL = "Stable history: younger seasonality, mature baseline, and cash trend through month 9"


def candidate_models(tables, grid, origin):
    base = forecast_jiale(tables, grid, adjust_long_history=False)
    benchmark = np.asarray(published(tables, grid, calibrate_cash=True, cash_horizon=12))
    records = training_records(tables, origin)
    settings = COMMON | CALIBRATION
    ridge_10 = renewal_blend(tables, grid, records, settings)
    seasonal = renewal_blend(tables, grid, records, settings | {"seasonal_weight": 0.22})
    cohort_adjusted = renewal_blend(tables, grid, records, settings | {"cohort_penalty": 100, "recent_cohort": 6})
    calendar_month = pd.to_datetime(grid.calendar_month).dt.to_period("M").astype("int64").to_numpy()
    acquired = pd.to_datetime(grid.cohort_month).dt.to_period("M").astype("int64").to_numpy()
    tenure = (origin - acquired)[:, None]
    lead = (calendar_month - origin)[:, None]
    older_weight = np.clip((tenure - 8) / 6, 0, 1)
    new_weight = np.clip((12 - tenure) / 6, 0, 1)
    seasonal_delta = 0.5 * (seasonal - ridge_10)
    cohort_delta = 0.5 * (cohort_adjusted - ridge_10)
    mature_blend = mix(base, benchmark, 0.5 * older_weight)
    younger_season = base + seasonal_delta * new_weight
    cash_delta = 0.20 * (lead > 6) * (lead <= 9) * (ridge_10 - renewal_blend(
        tables, grid, records, COMMON | {"cash_horizon": 0}))
    combined = mature_blend + seasonal_delta * new_weight
    narrow_weight = np.clip((10 - tenure) / 4, 0, 1)
    full_cycle = origin - int(records[1].entry.min()) + 1 > 12
    return {
        "Prior jiale": base,
        "Published baseline": benchmark,
        "Renewal seasonality for all cohorts": base + seasonal_delta,
        "Renewal seasonality for younger cohorts": younger_season,
        "Recent renewal adjustment for younger cohorts": base + cohort_delta * new_weight,
        "Blend published forecast for mature cohorts": mature_blend,
        "Younger seasonality and mature baseline blend": mature_blend + seasonal_delta * new_weight,
        "Younger recent renewal and mature baseline blend": mature_blend + cohort_delta * new_weight,
        "Younger seasonality and recent renewal with mature baseline blend": (
            mature_blend + 0.5 * (seasonal_delta + cohort_delta) * new_weight
        ),
        "Published forecast blend for all cohorts": mix(base, benchmark, 0.5),
        "Mature baseline blend and original cash trend through month 9": mature_blend + cash_delta,
        "Stable history: younger seasonality and mature baseline": combined if full_cycle else base,
        SELECTED_MODEL: (
            combined + cash_delta if full_cycle else base
        ),
        "Stable history: narrower younger seasonality and mature baseline": (
            mature_blend + seasonal_delta * narrow_weight if full_cycle else base
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_release", type=Path)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    source = args.data_release
    contract = json.loads(Path(__file__).with_name("submission-contract.json").read_text())
    tables = load_tables(source / "data", contract)
    history = pd.read_csv(source / "examples/reference/tables/cohort_age_summary.csv")

    metrics = []
    for month in pd.period_range("2024-12", "2025-11", freq="M"):
        remaining = pd.Period("2025-12").ordinal - month.ordinal
        horizons = [remaining]
        horizons += [length for length in (3, 6, 9) if length < remaining]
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
        candidates = candidate_models(training, grid, month.ordinal)
        selected = predict(training, grid, seed=20261116)[PREDICTIONS].to_numpy()
        np.testing.assert_allclose(selected, candidates[SELECTED_MODEL], rtol=0, atol=1e-10)
        candidates[SELECTED_MODEL] = selected
        for name, values in candidates.items():
            prediction = grid.copy()
            prediction[PREDICTIONS] = values
            prediction = validate_output(prediction, grid)
            for horizon in sorted(horizons):
                stop = str((month + horizon).start_time.date())
                actual = future.loc[future.calendar_month.le(stop)]
                predicted = prediction.loc[prediction.calendar_month.le(stop)]

                def wape(min_age=0):
                    older = actual.loc[actual.age_month.ge(min_age)]
                    if older.empty:
                        return np.nan
                    return 100 * contribution_wape(predicted.loc[predicted.age_month.ge(min_age)], older)

                metrics.append(dict(model=name, training_through=str(month), horizon_months=horizon,
                                    forecast_rows=len(predicted), wape_pct=wape(), age13_plus_wape_pct=wape(13),
                                    age19_plus_wape_pct=wape(19)))
        print(f"Scored {month}: {sorted(horizons)}", flush=True)
    scores = pd.DataFrame(metrics)
    scores.to_csv(args.scores, index=False, float_format="%.9f")
    recent = scores.loc[scores.training_through.ge("2025-01")]
    core = recent[recent.horizon_months.isin([3, 6, 9])]
    print(core.groupby(["model", "horizon_months"])[["wape_pct", "age19_plus_wape_pct"]]
          .mean().unstack().round(4).to_string())
    print(scores.loc[((scores.training_through == "2024-12") & (scores.horizon_months == 12))
          | ((scores.training_through == "2025-09") & (scores.horizon_months == 3))]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
