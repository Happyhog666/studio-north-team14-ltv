"""Near-term cash estimates learned from settled member payment histories."""
import numpy as np
import pandas as pd

from temporal_model import _month


CELL = ["entry", "channel", "primary_need"]
POSTED = ["net", "margin"]


def posted_cash(tables, origin):
    transactions = tables["transactions"].assign(month=_month(tables["transactions"].occurred_at))
    transactions = transactions.loc[transactions.month.le(origin)].copy()
    transactions["net"] = transactions.gross_amount - transactions.discount_amount - transactions.refund_amount
    transactions["margin"] = transactions.net - transactions.variable_cost
    transactions["addons"] = transactions.quantity.where(
        transactions.charge_type.eq("add_on") & transactions.gross_amount.gt(0), 0)
    return transactions.groupby(["person_id", "month"], as_index=False)[
        [*POSTED, "addons", "refund_amount"]
    ].sum()


def member_design(paid, cash, *, tenure_trend=False):
    panel = paid[["person_id", "month", *CELL, "premium", "age"]].merge(
        cash, on=["person_id", "month"], how="left", validate="one_to_one")
    panel = panel.sort_values(["person_id", "month"], ignore_index=True)
    bills = [*POSTED, "addons", "refund_amount"]
    panel[bills] = panel[bills].fillna(0)
    previous = panel.groupby("person_id", sort=False)
    trailing = previous[bills].rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    previous_plan = previous.premium.shift().fillna(panel.premium)
    age = panel.age.to_numpy()
    log_age = np.log1p(age)
    premium = panel.premium.to_numpy(dtype=float)
    phase = panel.month.to_numpy() * (2 * np.pi / 12)
    design = np.column_stack((
        np.ones(len(panel)), log_age, age == 0, age == 1, np.maximum(log_age - np.log(7), 0),
        premium, log_age * premium, panel.channel.eq("partner"), panel.primary_need.eq("build_skill"),
        (panel.month - panel.month.min()) / 12, np.sin(phase), np.cos(phase),
        trailing.addons, trailing.refund_amount / 12, (trailing.margin - panel.margin) / 12,
        premium - previous_plan.to_numpy(dtype=float),
    )).astype(float)
    if tenure_trend:
        trend = (panel.month - panel.month.min()) / 12
        design = np.insert(design, 10, trend * np.clip((age - 12) / 7, 0, 1), axis=1)
    return panel, design


def fit_cash(design, observed, group):
    prior = np.linalg.lstsq(design, observed, rcond=None)[0]
    codes, _ = pd.factorize(group)
    exposures = np.bincount(codes)
    pooled = np.column_stack([np.bincount(codes, weights=x) for x in design.T])
    actual = np.column_stack([np.bincount(codes, weights=y) for y in observed.T])
    penalty = 300 * np.eye(pooled.shape[1])
    coefs = prior.copy()
    for col in range(actual.shape[1]):
        for _ in range(12):
            residual = actual[:, col] - pooled @ coefs[:, col]
            weight = np.minimum(1, 6 * np.sqrt(exposures) / np.maximum(np.abs(residual), 1e-9)) / exposures
            coefs[:, col] = np.linalg.solve(
                pooled.T @ (pooled * weight[:, None]) + penalty,
                pooled.T @ (actual[:, col] * weight) + penalty @ prior[:, col])
    return coefs


def refine_member_cash(tables, grid, paid, origin, lead, forecast, *, mature_cash=False, mature_weight=0.5):
    """Blend a direct cash forecast where enough cohorts reached the forecast age."""
    age = grid.age_month.to_numpy()
    history_by_age = paid.groupby("age").entry.nunique()
    support = grid.age_month.map(history_by_age).fillna(0).to_numpy(dtype=float)
    weight = (0.5 * np.clip((19 - age) / 6, 0, 1) * np.clip((age - 11) / 2, 0, 1)
              * np.clip((support - 5) / 3, 0, 1))
    if mature_cash:
        support_at_tail = np.clip((int(paid.age.max()) + 3 - age) / 3, 0, 1)
        mature_at_cutoff = np.clip((age - lead - 14) / 4, 0, 1)
        weight += mature_weight * (age >= 19) * support_at_tail * mature_at_cutoff
    eligible = (weight > 0) & (lead <= 3) & (forecast[:, 0] > 0)
    if not eligible.any():
        return forecast
    cash = posted_cash(tables, origin)
    panel, design = member_design(paid, cash, tenure_trend=paid.age.max() >= 18)
    cash = cash.set_index(["person_id", "month"])
    active = panel.month.eq(origin).to_numpy()
    groups = pd.MultiIndex.from_frame(panel[["entry", "month"]])
    for horizon in np.unique(lead[eligible]):
        settled = panel.month.le(origin - horizon).to_numpy()
        target = pd.MultiIndex.from_arrays([panel.person_id, panel.month + horizon])
        labels = cash.reindex(target)[POSTED].fillna(0).to_numpy()
        values = design[active] @ fit_cash(design[settled], labels[settled], groups[settled])
        totals = panel.loc[active, CELL].assign(net=values[:, 0], margin=values[:, 1])
        totals = totals.groupby(CELL, as_index=False)[POSTED].sum()
        rows = eligible & (lead == horizon)
        lookup = grid.loc[rows, ["channel", "primary_need"]].assign(
            entry=pd.PeriodIndex(grid.loc[rows, "cohort_month"], freq="M").asi8)
        predicted = lookup.merge(totals, on=CELL, how="left", validate="many_to_one")[POSTED]
        alternative = predicted.fillna(0).to_numpy()
        forecast[rows, 1:] += weight[rows, None] * (alternative - forecast[rows, 1:])
    return forecast
