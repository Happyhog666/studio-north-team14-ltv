"""Reproduce competition scores with verified, chronological cutoffs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cohort_signal_backtest import fold, score
from competition_model import competition_forecast, previous_forecast
from main import PREDICTIONS, load_tables, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("scores", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--mid-tenure", action="store_true", help="Evaluate the direct mid-tenure survival model.")
    modes.add_argument("--member-cash", action="store_true", help="Evaluate the member cash forecast.")
    modes.add_argument("--young-renewals", action="store_true", help="Evaluate recent renewals for young cohorts.")
    modes.add_argument("--mature-cash", action="store_true", help="Evaluate the mature member cash forecast.")
    modes.add_argument("--cohort-cash", action="store_true", help="Evaluate cash refinements at cohort level.")
    modes.add_argument("--mature-weight", action="store_true", help="Compare mature cash weights.")
    args = parser.parse_args()
    contract = json.loads(Path(__file__).with_name("submission-contract.json").read_text())
    tables = load_tables(args.release / "data", contract)
    history = pd.read_csv(args.release / "examples/reference/tables/cohort_age_summary.csv")
    rows = []
    replay_cache = {}
    for month in pd.period_range("2024-10", "2025-11", freq="M"):
        remaining = min(12, pd.Period("2025-12").ordinal - month.ordinal)
        horizons = sorted({remaining} | {n for n in (3, 6, 9) if n < remaining and month.year == 2025})
        training, grid, actual = fold(tables, history, month, remaining)
        if args.mature_weight:
            settings = dict(mid_tenure_survival=True, member_cash=True, young_renewals=True,
                            mature_cash=True, cohort_cash=True, replay_cache=replay_cache)
            prior = competition_forecast(training, grid, **settings)
            forecast = competition_forecast(training, grid, **settings, mature_weight=0.75)
            selected = "Higher mature weight"
        elif args.cohort_cash:
            from cohort_cash import refine_cohort_cash
            from temporal_model import training_records

            prior = competition_forecast(training, grid, replay_cache=replay_cache, mid_tenure_survival=True,
                                         member_cash=True, young_renewals=True, mature_cash=True)
            lead = pd.PeriodIndex(grid.calendar_month, freq="M").asi8 - month.ordinal
            forecast = refine_cohort_cash(training, grid, training_records(training, month.ordinal)[1],
                                          month.ordinal, lead, prior.copy()) if month.year == 2025 else prior
            selected = "Cohort cash"
        elif args.mature_cash:
            settings = dict(mid_tenure_survival=True, member_cash=True, young_renewals=True)
            prior = competition_forecast(training, grid, replay_cache=replay_cache, **settings)
            forecast = competition_forecast(training, grid, replay_cache=replay_cache, mature_cash=True, **settings)
            selected = "Mature cash"
        elif args.young_renewals:
            prior = competition_forecast(
                training, grid, replay_cache=replay_cache, mid_tenure_survival=True, member_cash=True)
            forecast = competition_forecast(
                training, grid, replay_cache=replay_cache, mid_tenure_survival=True, member_cash=True,
                young_renewals=True)
            selected = "Young-cohort renewals"
        elif args.member_cash or args.mid_tenure:
            prior = competition_forecast(
                training, grid, replay_cache=replay_cache, mid_tenure_survival=args.member_cash)
            forecast = competition_forecast(
                training, grid, replay_cache=replay_cache, mid_tenure_survival=True, member_cash=args.member_cash)
            selected = "Member cash" if args.member_cash else "Mid-tenure survival"
        else:
            prior = previous_forecast(training, grid)
            forecast = competition_forecast(training, grid, replay_cache=replay_cache)
            selected = "Rolling calibration"
        if args.mature_weight and month == pd.Period("2025-09", freq="M"):
            official = predict(training, grid, seed=20261116)[PREDICTIONS].to_numpy()
            np.testing.assert_array_equal(official, forecast)
        unchanged = grid.age_month.lt(19) if args.mature_cash or args.mature_weight else grid.age_month.ge(19)
        np.testing.assert_array_equal(prior[unchanged.to_numpy()], forecast[unchanged.to_numpy()])
        np.testing.assert_array_equal(prior[:, 0], forecast[:, 0])
        if month.year == 2024:
            np.testing.assert_array_equal(prior, forecast)
        for name, predictions in (("Previous entry", prior), (selected, forecast)):
            rows.extend(dict(model=name, **row) for row in score(grid, actual, predictions, month, horizons))
        print(f"Scored {month}", flush=True)
    pd.DataFrame(rows).to_csv(args.scores, index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
