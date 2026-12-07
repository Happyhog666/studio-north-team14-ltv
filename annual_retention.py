"""Long-horizon retention adjustment fitted from observed renewals."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln

from temporal_model import training_records


def survival_ratio(training, grid, origin, lead, base):
    renewals, _ = training_records(training, origin)
    grouped = renewals.groupby("age").paid.agg(["sum", "size"])
    ages = grouped.index.to_numpy()

    def log_survival(age, params):
        a, b = np.exp(params[:2])
        return betaln(a, b + age) - betaln(a, b)

    def loss(params):
        log_p = log_survival(ages, params) - log_survival(ages - 1, params)
        return -(grouped["sum"] * log_p
                 + (grouped["size"] - grouped["sum"]) * np.log(-np.expm1(log_p))).sum()

    fit = minimize(loss, [0., 1.],
                   method="L-BFGS-B", bounds=[(-5, 8), (-5, 8)])
    if not fit.success:
        raise RuntimeError(fit.message)
    keys = ["cohort_month", "channel", "primary_need"]
    anchor = grid.loc[lead == 6, keys].assign(anchor=base[lead == 6, 0])
    previous = grid[keys].merge(anchor, on=keys, how="left", validate="many_to_one").anchor.to_numpy()
    late = lead > 6
    age = grid.loc[late, "age_month"].to_numpy()
    ratio = np.ones(len(grid))
    conditional = np.exp(log_survival(age, fit.x) - log_survival(age - lead[late] + 6, fit.x))
    earlier = grid.loc[lead == 5, keys].assign(earlier=base[lead == 5, 0])
    before = grid[keys].merge(earlier, on=keys, how="left", validate="many_to_one").earlier.to_numpy()
    anchor_age = age - lead[late] + 6
    expected = log_survival(anchor_age, fit.x) - log_survival(anchor_age - 1, fit.x)
    anchor_rate = np.divide(previous[late], before[late], out=np.exp(expected), where=before[late] > 0)
    level_gap = np.log(np.clip(anchor_rate, 1e-6, 1)) - expected
    for step in range(1, int(lead.max()) - 5):
        step_age = anchor_age + step
        log_rate = log_survival(step_age, fit.x) - log_survival(step_age - 1, fit.x)
        adjusted = np.minimum(0, log_rate + level_gap * np.exp(-step / 3))
        conditional *= np.exp(np.where(lead[late] >= 6 + step, adjusted - log_rate, 0))

    alternative = previous[late] * conditional
    ratio[late] = np.divide(alternative, base[late, 0], out=np.ones(late.sum()), where=base[late, 0] > 0)
    return ratio

