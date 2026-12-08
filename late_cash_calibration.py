"""Calibrate late contribution forecasts from settled chronological replays."""
import numpy as np
import pandas as pd

from competition_model import CELL, months_as_dates, snapshot
from member_cash import posted_cash
from temporal_model import training_records


def late_cash_factor(tables, grid, origin, lead, predict_base, cache=None, *, include_retention=False):
    """Estimate a bounded cash correction from earlier long-horizon forecasts."""
    factor = np.ones(len(grid))
    late = lead >= 7
    retention = np.ones(len(grid))
    if not late.any():
        return (factor, retention) if include_retention else factor
    cache = {} if cache is None else cache
    _, paid = training_records(tables, origin)
    first = int(paid.entry.min())
    earliest = max(first + 5, origin - 17)
    latest = origin - 7
    if latest - earliest < 2:
        return (factor, retention) if include_retention else factor

    counts = paid.groupby([*CELL, "month"], as_index=False).size()
    entries = paid.drop_duplicates("person_id").set_index("person_id").entry
    cash = posted_cash(tables, origin)
    cash["entry"] = cash.person_id.map(entries)
    observed = cash.groupby(["entry", "month"]).margin.sum()
    samples = []
    for past in range(earliest, latest + 1):
        if past not in cache:
            acquired = counts.loc[counts.month.eq(counts.entry) & counts.entry.le(past), CELL + ["size"]]
            active = counts.loc[counts.month.eq(past), CELL + ["size"]]
            replay = acquired.rename(columns={"size": "n_acquired"}).merge(
                active.rename(columns={"size": "origin_retained"}), on=CELL, how="left", validate="one_to_one")
            replay["origin_retained"] = replay.origin_retained.fillna(0)
            replay = replay.merge(pd.DataFrame({"lead": np.arange(1, 13)}), how="cross")
            replay["month"] = past + replay.lead
            replay["cohort_month"] = months_as_dates(replay.entry)
            replay["calendar_month"] = months_as_dates(replay.month)
            replay["age_month"] = replay.month - replay.entry
            predicted = predict_base(snapshot(tables, past), replay)
            replay["pred"] = predicted["predicted_contribution"]
            replay["retained"] = predicted["predicted_retained"]
            cache[past] = replay.groupby(["entry", "month", "age_month", "lead"], as_index=False)[["pred", "retained"]].sum()
        samples.append(cache[past])
    settled = pd.concat(samples, ignore_index=True)
    settled = settled.loc[settled.month.between(origin - 5, origin) & settled.lead.ge(7)].copy()
    index = pd.MultiIndex.from_frame(settled[["entry", "month"]])
    settled["actual"] = observed.reindex(index).fillna(0).to_numpy()
    settled["band"] = np.digitize(settled.age_month, [7, 13, 19])
    settled["period"] = (settled.lead - 1) // 3
    groups = settled.groupby(["band", "period"]).agg(actual=("actual", "sum"), pred=("pred", "sum"),
                                                       distinct=("month", "nunique"))
    bias = ((groups.actual - groups.pred) / (groups.pred + 5000)).where(groups.distinct.ge(3), 0)
    lookup = pd.MultiIndex.from_arrays([np.digitize(grid.age_month[late], [7, 13, 19]), (lead[late] - 1) // 3])
    factor[late] += 0.5 * bias.clip(-0.03, 0.03).reindex(lookup).fillna(0).to_numpy()
    if include_retention:
        actual_retained = counts.groupby(["entry", "month"])["size"].sum()
        settled["actual_retained"] = actual_retained.reindex(index).fillna(0).to_numpy()
        settled["origin_band"] = np.digitize(settled.age_month - settled.lead, [3, 7, 13, 19])
        start_age = grid.age_month.to_numpy() - lead
        lookup = pd.MultiIndex.from_arrays([np.digitize(start_age[late], [3, 7, 13, 19]), lead[late]])
        estimates = []
        for target in range(7, 13):
            distance = (settled.lead - target).abs()
            nearby = settled.loc[distance.le(2)].copy()
            weight = 0.5 ** distance.loc[nearby.index]
            nearby["residual"] = (nearby.actual_retained - nearby.retained) * weight
            nearby["exposure"] = nearby.retained * weight
            pooled = nearby.groupby("origin_band").agg(
                residual=("residual", "sum"), exposure=("exposure", "sum"), months=("month", "nunique"))
            estimate = (pooled.residual / (pooled.exposure + 250)).where(pooled.months.ge(3), 0)
            estimates.append(estimate.rename(target))
        bias = pd.concat(estimates, axis=1).stack()
        retention[late] += 0.5 * bias.clip(-0.05, 0.05).reindex(lookup).fillna(0).to_numpy()
        return factor, retention
    return factor
