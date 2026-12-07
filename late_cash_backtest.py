import json
import sys
from pathlib import Path

import pandas as pd

from cohort_signal_backtest import fold, score
from late_cash_calibration import late_cash_factor
from main import PREDICTIONS, load_tables, predict_base

repo = Path(__file__).parent
release = Path(sys.argv[1])
tables = load_tables(release / "data", json.loads((repo / "submission-contract.json").read_text()))
history = pd.read_csv(release / "examples/reference/tables/cohort_age_summary.csv")

cache = {}
rows = []
for cutoff in ("2024-09", "2024-10", "2024-11", "2024-12", "2025-01", "2025-02",
               "2025-03", "2025-04", "2025-05", "2025-06"):
    month = pd.Period(cutoff)
    horizon = min(12, pd.Period("2025-12").ordinal - month.ordinal)
    training, grid, actual = fold(tables, history, month, horizon)
    base = predict_base(training, grid, seed=20261116)[PREDICTIONS].to_numpy()
    lead = pd.PeriodIndex(grid.calendar_month, freq="M").asi8 - month.ordinal
    factor = late_cash_factor(training, grid, month.ordinal, lead,
                              lambda t, g: predict_base(t, g, seed=20261116), cache=cache)
    adjusted = base.copy()
    adjusted[:, 1:] *= factor[:, None]
    for name, values in (("Current", base), ("Raw input late cash calibration", adjusted)):
        rows.extend(dict(model=name, **row) for row in score(grid, actual, values, month, [horizon]))
    print(cutoff, (factor != 1).sum(), flush=True)
pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
