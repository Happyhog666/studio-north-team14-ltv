"""Blend short-term cohort retention and later age-matched cash estimates."""
import numpy as np
import pandas as pd

from member_cash import posted_cash
from temporal_model import _fit, _probability


def observed_cohorts(tables, paid, origin):
    active = paid.groupby(["entry", "month"], as_index=False).agg(
        members=("person_id", "size"), premium=("premium", "sum"))
    cash = posted_cash(tables, origin)
    cash["entry"] = cash.person_id.map(paid.drop_duplicates("person_id").set_index("person_id").entry)
    receipts = cash.groupby(["entry", "month"], as_index=False)[["net", "margin"]].sum()
    panel = active.merge(receipts, on=["entry", "month"], how="left", validate="one_to_one")
    panel = panel.sort_values(["entry", "month"], ignore_index=True)
    panel[["net", "margin"]] = panel[["net", "margin"]].fillna(0)
    panel["age"] = panel.month - panel.entry
    panel["premium_share"] = panel.premium / panel.members
    entries = panel.groupby("entry", sort=False)
    panel["first_members"] = entries.members.transform("first")
    prior = entries.members.shift()
    panel["last_lapse"] = (prior - panel.members).div(prior).fillna(0)
    panel["last_net"] = panel.net / panel.members
    panel["last_margin"] = panel.margin / panel.members
    for amount in ("net", "margin"):
        panel[f"{amount}_avg"] = entries[f"last_{amount}"].rolling(3, min_periods=1).mean().reset_index(
            level=0, drop=True)
    return panel


def survival_design(panel, lead, first_month):
    age = panel.age.to_numpy()
    log_age = np.log1p(age)
    phase = (panel.month.to_numpy() + lead) * (2 * np.pi / 12)
    return np.column_stack((
        np.ones(len(panel)), log_age, age == 0, age == 1, np.maximum(log_age - np.log(7), 0),
        panel.premium_share, (panel.month.to_numpy() - first_month) / 12,
        0.5 * np.sin(phase), 0.5 * np.cos(phase),
        2 * panel.last_lapse, panel.members / panel.first_members,
        (panel.net_avg - 60) / 20, (panel.margin_avg - 30) / 20,
    )).astype(float)


def refine_cohort_cash(tables, grid, paid, origin, leads, base):
    """Adjust cash only, using cohort outcomes settled at the forecast origin."""
    age = grid.age_month.to_numpy()
    history_weight = np.clip((origin - int(paid.month.min()) - 13) / 5, 0, 1)
    mid = 0.25 * history_weight * np.clip((age - 10) / 3, 0, 1) * np.clip((19 - age) / 6, 0, 1)
    young = 0.25 * np.clip((leads - 3) / 2, 0, 1) * np.clip((13 - age) / 6, 0, 1) * (leads <= 6)
    if not ((mid * (leads <= 3) + young) > 0).any():
        return base
    panel = observed_cohorts(tables, paid, origin)
    first = panel.month.min()
    current = panel.loc[panel.month.eq(origin)]
    entry = pd.PeriodIndex(grid.cohort_month, freq="M").asi8
    totals = pd.DataFrame(base, columns=["members", "net", "margin"]).assign(entry=entry, lead=leads)
    totals = totals.groupby(["entry", "lead"]).sum()
    for lead in np.unique(leads[(mid * (leads <= 3) + young) > 0]):
        future = panel[["entry", "month", "members", "last_net", "last_margin"]].copy()
        future["month"] -= lead
        future = future.rename(columns={"members": "later_members", "last_net": "later_net",
                                        "last_margin": "later_margin"})
        past = panel.loc[panel.month.le(origin - lead)].merge(
            future, on=["entry", "month"], how="left", validate="one_to_one")
        if lead <= 3:
            count = past.members.to_numpy(dtype=float)
            fit = _fit(survival_design(past, lead, first), past.later_members.fillna(0).to_numpy() / count,
                       7, weights=count / 20)
            predicted = current.members * _probability(survival_design(current, lead, first), fit)
        for i, row in current.iterrows():
            mask = (entry == row.entry) & (leads == lead)
            if not (mask & ((mid if lead <= 3 else young) > 0)).any():
                continue
            estimate = totals.loc[(row.entry, lead)]
            cash = estimate[["net", "margin"]].to_numpy(dtype=float)
            if estimate.members <= 0 or np.any(cash <= 0):
                continue
            if lead <= 3:
                factor = predicted.loc[i] / estimate.members
                base[mask, 1:] *= 1 + mid[mask, None] * (factor - 1)
                continue
            donors = past.loc[past.age.eq(row.age) & past.later_members.notna()]
            if len(donors) < 4:
                continue
            gap = origin - donors.month.to_numpy()
            weights = np.exp(-gap / 14 + 0.25 * np.cos(gap * (2 * np.pi / 12)))
            weights *= np.exp(-np.abs(donors.last_lapse - row.last_lapse) / 0.05
                              - np.abs(donors.premium_share - row.premium_share) / 0.3)
            previous = donors[["net_avg", "margin_avg"]].to_numpy()
            settled = donors[["later_net", "later_margin"]].to_numpy()
            per_member = np.array([row.net_avg, row.margin_avg]) + np.average(settled - previous, axis=0, weights=weights)
            factor = per_member * estimate.members / cash
            base[mask, 1:] *= 1 + young[mask, None] * (factor - 1)
    return base
