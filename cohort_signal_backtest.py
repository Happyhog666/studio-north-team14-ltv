"""Compare forecast-origin renewal residuals across chronological windows."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import contribution_wape
from jiale_model import CALIBRATION, COMMON, forecast_jiale, renewal_blend
from main import EXPOSURES, KEYS, PREDICTIONS, load_tables, predict, validate_output
from temporal_model import training_records


def fold(tables, history, month, horizon):
    cutoff = str((month + 1).start_time.date())
    stop = str((month + horizon).start_time.date())
    training = tables.copy()
    for table, date in (("transactions", "occurred_at"), ("subscription_periods", "renewal_due_at"),
                        ("campaign_spend", "spend_date")):
        training[table] = tables[table].loc[tables[table][date].lt(cutoff)].copy()
    known = history.loc[history.calendar_month.eq(str(month.start_time.date())),
                        KEYS[:3] + ["n_retained"]].rename(columns={"n_retained": "origin_retained"})
    future = history.loc[history.calendar_month.between(cutoff, stop)].merge(
        known, on=KEYS[:3], validate="many_to_one")
    return training, future[KEYS + EXPOSURES].copy(), future


def candidates(tables, grid, month):
    base = forecast_jiale(tables, grid)
    records = training_records(tables, month.ordinal)
    age = grid.age_month.to_numpy()[:, None]
    lead = (pd.to_datetime(grid.calendar_month).dt.to_period("M").astype("int64")
            .to_numpy()[:, None] - month.ordinal)
    delta = np.zeros_like(base)
    short_effects = {}
    age_weight = np.clip((19 - age) / 6, 0, 1)
    shape_only = base
    shape_recent = base
    if month.ordinal - int(records[1].entry.min()) + 1 > 12:
        settings = COMMON | CALIBRATION
        prior = renewal_blend(tables, grid, records, settings)
        adjusted_settings = settings | {"cohort_penalty": 100, "recent_cohort": 6}
        adjusted = renewal_blend(tables, grid, records, adjusted_settings)
        delta = 0.5 * (adjusted - prior)
        for cycles in (1, 3):
            limited = renewal_blend(tables, grid, records, adjusted_settings | {"cohort_cycles": cycles})
            short_effects[cycles] = 0.5 * age_weight * (limited - prior)
        shaped_settings = settings | {"hazard_shape": "smooth_age"}
        shaped = renewal_blend(tables, grid, records, shaped_settings)
        combined = renewal_blend(tables, grid, records, shaped_settings | {
            "cohort_cycles": 3, "cohort_penalty": 100, "recent_cohort": 6})
        shape_only = base + 0.25 * age_weight * (shaped - prior)
        shape_recent = base + 0.25 * age_weight * (combined - prior)
    # Limit the cumulative influence of early renewals after three forecast months.
    transient = np.minimum(1, 3 / lead)
    return {"Prior jiale": base, "Persistent": base + delta,
            "Transient": base + transient * delta, "Tenure fade": base + age_weight * delta,
            "Transient and tenure fade": base + transient * age_weight * delta,
            "Flexible tenure": shape_only, "Flexible tenure and first three renewals": shape_recent,
            **{f"First {n} renewals with tenure fade": base + short_effects.get(n, 0) for n in (1, 3)}}


def score(grid, future, values, month, horizons):
    pred = grid.copy()
    pred[PREDICTIONS] = values
    pred = validate_output(pred, grid)
    rows = []
    for horizon in horizons:
        stop = str((month + horizon).start_time.date())
        actual = future.loc[future.calendar_month.le(stop)]
        forecast = pred.loc[pred.calendar_month.le(stop)]
        row = dict(training_through=str(month), horizon_months=horizon, forecast_rows=len(actual))
        for key, lower, upper in (("wape_pct", 0, np.inf), ("age13_to18_wape_pct", 13, 18),
                                  ("age13_plus_wape_pct", 13, np.inf), ("age19_plus_wape_pct", 19, np.inf)):
            observed = actual.loc[actual.age_month.between(lower, upper)]
            expected = forecast.loc[forecast.age_month.between(lower, upper)]
            row[key] = (100 * contribution_wape(expected, observed)) if len(observed) else np.nan
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    contract = json.loads(Path(__file__).with_name("submission-contract.json").read_text())
    tables = load_tables(args.release / "data", contract)
    history = pd.read_csv(args.release / "examples/reference/tables/cohort_age_summary.csv")
    rows = []
    for month in pd.period_range("2024-10", "2025-11", freq="M"):
        remaining = min(12, pd.Period("2025-12").ordinal - month.ordinal)
        horizons = sorted({remaining} | {n for n in (3, 6, 9) if n < remaining and month.year == 2025})
        training, grid, actual = fold(tables, history, month, remaining)
        models = candidates(training, grid, month)
        production = predict(training, grid, seed=20261116)[PREDICTIONS].to_numpy()
        selected = "Flexible tenure and first three renewals"
        np.testing.assert_allclose(production, models[selected], rtol=0, atol=1e-10)
        mature = grid.age_month.ge(19).to_numpy()
        np.testing.assert_array_equal(production[mature], models["Prior jiale"][mature])
        models[selected] = production
        for name, values in models.items():
            rows.extend(dict(model=name, **row) for row in score(grid, actual, values, month, horizons))
        print(f"Scored {month}", flush=True)
    pd.DataFrame(rows).to_csv(args.scores, index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
