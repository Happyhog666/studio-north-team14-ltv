"""Reproduce the final model and its predecessor on chronological cutoffs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cohort_signal_backtest import fold, score
from jiale_model import forecast_jiale
from main import PREDICTIONS, load_tables, predict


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
        previous = forecast_jiale(training, grid, use_recent_renewals=True, use_young_cash=True)
        refined = predict(training, grid, seed=20261116)[PREDICTIONS].to_numpy()
        mature = grid.age_month.ge(19).to_numpy()
        np.testing.assert_array_equal(refined[mature], previous[mature])
        if month.year == 2024:
            np.testing.assert_array_equal(refined, previous)
        for name, values in (("Previous competition entry", previous), ("Refined competition entry", refined)):
            rows.extend(dict(model=name, **row) for row in score(grid, actual, values, month, horizons))
        print(f"Scored {month}", flush=True)
    pd.DataFrame(rows).to_csv(args.scores, index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
