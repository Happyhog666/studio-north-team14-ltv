"""Compare pinned team proposals with the competition candidate on common windows."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cohort_signal_backtest import fold, score
from jiale_model import CALIBRATION, COMMON, SHORT_HISTORY_MONTHS, forecast_jiale, renewal_blend
from main import PREDICTIONS, load_tables, predict
from plan_model import forecast_plans as team_baseline
from temporal_model import training_records


FINAL = "Jiale plus young-cohort cash"


def load_proposal(path, name):
    spec = importlib.util.spec_from_file_location(name, path / "plan_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.forecast_plans


def candidates(tables, grid, month, yun_forecast, yining_forecast):
    settings = dict(calibrate_cash=True, cash_horizon=12)
    baseline = np.asarray(team_baseline(tables, grid, **settings))
    yining = np.asarray(yining_forecast(tables, grid, **settings, component_cash=True))
    np.testing.assert_array_equal(baseline[:, 0], yining[:, 0])
    jiale = forecast_jiale(tables, grid, use_recent_renewals=True)
    cash = np.zeros_like(jiale)
    components = np.zeros_like(jiale)
    age = grid.age_month.to_numpy()
    origin = month.ordinal
    records = training_records(tables, origin)
    if origin - int(records[1].entry.min()) + 1 > SHORT_HISTORY_MONTHS:
        options = COMMON | CALIBRATION
        reference = renewal_blend(tables, grid, records, options)
        adjusted = renewal_blend(tables, grid, records, options | {
            "cash_cell_prior": 100, "cash_cell_recency": 6,
        })
        tenure = origin - pd.to_datetime(grid.cohort_month).dt.to_period("M").astype("int64").to_numpy()
        young = np.clip((7 - tenure) / 4, 0, 1)
        cash = 0.5 * (young * np.clip((19 - age) / 3, 0, 1))[:, None] * (adjusted - reference)
        # Test whether a small contribution-per-survivor adjustment transfers
        # across renewal models while keeping mature forecasts identical.
        per_member = np.divide(yining[:, 1:] - baseline[:, 1:], baseline[:, :1],
                               out=np.zeros_like(yining[:, 1:]), where=baseline[:, :1] > 0)
        components[:, 1:] = (0.25 * np.clip((19 - age) / 6, 0, 1))[:, None] * per_member * jiale[:, :1]
    result = {
        "Team baseline": baseline,
        "Yun-Hao half-slope tail": np.asarray(yun_forecast(tables, grid, **settings, renewal_tail="slow")),
        "Yun-Hao flat-tail diagnostic": np.asarray(yun_forecast(tables, grid, **settings, renewal_tail="flat")),
        "Yining cash components": yining,
        "Jiale with Yun-Hao short-history tail": jiale,
        FINAL: jiale + cash,
        "Jiale plus Yining components": jiale + components,
        "Jiale plus young-cohort cash and Yining components": jiale + cash + components,
    }
    for name in (FINAL, "Jiale plus Yining components",
                 "Jiale plus young-cohort cash and Yining components"):
        np.testing.assert_array_equal(result[name][:, 0], jiale[:, 0])
        np.testing.assert_array_equal(result[name][age >= 19], jiale[age >= 19])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("yun_checkout", type=Path)
    parser.add_argument("yining_checkout", type=Path)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    contract = json.loads(Path(__file__).with_name("submission-contract.json").read_text())
    tables = load_tables(args.release / "data", contract)
    history = pd.read_csv(args.release / "examples/reference/tables/cohort_age_summary.csv")
    yun = load_proposal(args.yun_checkout, "yun_hao_proposal")
    yining = load_proposal(args.yining_checkout, "yining_proposal")
    rows = []
    for month in pd.period_range("2024-10", "2025-11", freq="M"):
        remaining = min(12, pd.Period("2025-12").ordinal - month.ordinal)
        horizons = sorted({remaining} | {n for n in (3, 6, 9) if n < remaining})
        training, grid, actual = fold(tables, history, month, remaining)
        models = candidates(training, grid, month, yun, yining)
        final_values = predict(training, grid, seed=20261116)[PREDICTIONS].to_numpy()
        np.testing.assert_allclose(final_values, models[FINAL], rtol=0, atol=1e-10)
        models[FINAL] = final_values
        for name, values in models.items():
            rows.extend(dict(model=name, **row) for row in score(grid, actual, values, month, horizons))
        print(f"Scored {month}", flush=True)
    pd.DataFrame(rows).to_csv(args.scores, index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
