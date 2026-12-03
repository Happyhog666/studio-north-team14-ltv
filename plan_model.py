"""Forecast existing subscribers by plan, monthly renewal and upgrades."""
import numpy as np
import pandas as pd


CASH_COMPONENTS = ["subscription_gross", "addon_gross", "discount", "refund", "cost"]


def _month(dates):
    return pd.to_datetime(dates, format="mixed").dt.to_period("M").astype("int64")


def training_records(tables, origin, *, component_cash=False):
    """Build observed subscription transitions and cash receipts at the cutoff."""
    campaigns = tables["campaign_spend"][["campaign_id", "channel"]].drop_duplicates()
    subjects = tables["acquisition_attribution"].merge(
        campaigns, left_on="credited_campaign_id", right_on="campaign_id", how="left",
        validate="many_to_one",
    ).merge(tables["people"][["person_id", "primary_need"]], on="person_id",
            validate="one_to_one")
    subjects["channel"] = subjects.channel.fillna(subjects.source_type)
    periods = tables["subscription_periods"].copy()
    periods["month"] = _month(periods.period_start)
    observed = (_month(periods.renewal_due_at) <= origin) & (periods.month <= origin)
    periods = periods.loc[observed & periods.renewal_outcome.ne("pending")].copy()
    periods = periods.sort_values(["person_id", "period_start"])
    periods = periods.merge(subjects[["person_id", "channel", "primary_need"]],
                            on="person_id", validate="many_to_one")
    periods["paid"] = periods.renewal_outcome.eq("paid")
    periods["premium"] = periods.plan_tier.eq("premium")
    periods["entry"] = periods.person_id.map(periods[periods.paid].groupby("person_id").month.min())
    periods["age"] = periods.month - periods.entry
    periods["previous"] = periods.groupby("person_id").premium.shift()
    renewals = periods.loc[periods.age.gt(0) & periods.previous.notna()].copy()
    paid = periods.loc[periods.paid].copy()
    transactions = tables["transactions"]
    ledger_month = _month(transactions.occurred_at)
    cash = transactions.loc[ledger_month.le(origin)].assign(month=ledger_month)
    cash["net"] = cash.gross_amount - cash.discount_amount - cash.refund_amount
    cash["contribution"] = cash.net - cash.variable_cost
    cash_fields = ["net", "contribution"]
    if component_cash:
        # Keep refunds in their posted month, including refunds of older periods.
        cash["subscription_gross"] = cash.gross_amount.where(cash.charge_type.eq("subscription"), 0)
        cash["addon_gross"] = cash.gross_amount.where(cash.charge_type.eq("add_on"), 0)
        cash["discount"] = cash.discount_amount
        cash["refund"] = cash.refund_amount
        cash["cost"] = cash.variable_cost
        if not np.allclose(cash.subscription_gross + cash.addon_gross, cash.gross_amount):
            raise ValueError("Unrecognized gross receipt charge type")
        cash_fields = CASH_COMPONENTS
    by_period = cash.groupby("period_id")[cash_fields].sum()
    paid = paid.join(by_period, on="period_id", validate="one_to_one")
    entry_months = paid.drop_duplicates("person_id").set_index("person_id").entry
    cash_by_cohort = cash.groupby([cash.person_id.map(entry_months).rename("entry"), "month"])[cash_fields].sum()
    return renewals, paid, cash_by_cohort


def _annual_cycle(month):
    position = np.asarray(month) % 12 * (2 * np.pi / 12)
    return [np.sin(position), np.cos(position)]


def _design(age, time, premium, partner, skill, first, season_month=None):
    log_age = np.log(np.minimum(age, 24))
    columns = [
        np.ones_like(log_age), log_age, premium, partner, skill, log_age * premium,
        log_age * skill, age == 1, age == 2, np.maximum(0, log_age - np.log(6)),
        (time - first) / 12,
    ]
    if season_month is not None:
        # Scaling these columns makes their ridge penalty 100 times stronger.
        columns.extend([0.1 * feature for feature in _annual_cycle(season_month)])
    return np.column_stack(columns).astype(float)


def _probability(design, coefficients):
    return 1 / (1 + np.exp(-np.clip(design @ coefficients, -30, 30)))


def _fit(design, outcome, penalty):
    """Fit a small ridge-regularized binomial model by Newton updates."""
    coefficients = np.zeros(design.shape[1])
    penalty = np.diag([0.01] + [penalty] * (design.shape[1] - 1))
    for _ in range(25):
        probability = _probability(design, coefficients)
        gradient = design.T @ (outcome - probability) - penalty @ coefficients
        curvature = design.T @ (design * (probability * (1 - probability))[:, None]) + penalty
        change = np.linalg.solve(curvature, gradient)
        coefficients += change
        if np.max(np.abs(change)) < 1e-8:
            break
    return coefficients


def _cash_design(age, month, premium, partner, skill, origin, season_month=None):
    log_age = np.log1p(np.minimum(age, 24))
    recency = (month - origin) / 12
    columns = [
        np.ones_like(log_age), premium, partner, skill, log_age, premium * log_age,
        recency, premium * recency, age == 0,
    ]
    if season_month is not None:
        columns.extend(_annual_cycle(season_month))
    return np.column_stack(columns).astype(float)


def _calibrate_cohort_cash(design, paid, actual, initial):
    """Refit cash at the scoring grain, shrinking coefficients to the individual model."""
    groups = [paid.entry, paid.month]
    exposures = pd.DataFrame(design, index=paid.index).groupby(groups).sum()
    counts = paid.groupby(groups).size().reindex(exposures.index).to_numpy()
    targets = actual.reindex(exposures.index, fill_value=0).to_numpy()
    features = exposures.to_numpy()
    penalty = 1000 * np.eye(features.shape[1])
    threshold = 10 * np.sqrt(counts)
    coefficients = initial.copy()
    for column in range(targets.shape[1]):
        target = targets[:, column]
        prior = penalty @ initial[:, column]
        for _ in range(12):
            residual = target - features @ coefficients[:, column]
            weights = np.minimum(1.0, threshold / np.maximum(np.abs(residual), 1e-8)) / counts
            curvature = features.T @ (features * weights[:, None]) + penalty
            updated = np.linalg.solve(curvature, features.T @ (target * weights) + prior)
            change = np.max(np.abs(updated - coefficients[:, column]))
            coefficients[:, column] = updated
            if change < 1e-8:
                break
    return coefficients


def forecast_plans(tables, grid, *, calendar_model=True, renewal_seasonality=True,
                   calibrate_cash=False, cash_horizon=6, renewal_calendar=True, component_cash=False):
    """Carry the current mix of standard and premium subscribers forward."""
    origin = pd.Period(grid.calendar_month.min(), freq="M").ordinal - 1
    renewals, paid, cash_by_cohort = training_records(tables, origin, component_cash=component_cash)
    first = int(paid.entry.min())
    calendar_renewal = calendar_model and renewal_calendar
    renewal_time = renewals.month if calendar_renewal else renewals.entry
    seasonal_renewal = calendar_model and renewal_seasonality
    coefficients = _fit(
        _design(renewals.age, renewal_time, renewals.previous, renewals.channel.eq("partner"),
                renewals.primary_need.eq("build_skill"), first,
                renewals.month if seasonal_renewal else None),
        renewals.paid.to_numpy(dtype=float), 10,
    )
    standard = renewals.loc[renewals.paid & renewals.previous.eq(False)]
    upgraded = standard.groupby(["primary_need", standard.age.eq(1)]).premium.mean()
    premium_counts = paid.loc[paid.month.eq(origin) & paid.premium].groupby(
        ["entry", "channel", "primary_need"]
    ).size()
    observed_cash = _cash_design(
        paid.age, paid.month, paid.premium, paid.channel.eq("partner"),
        paid.primary_need.eq("build_skill"), origin, paid.month if calendar_model else None,
    )
    cash_fields = CASH_COMPONENTS if component_cash else ["net", "contribution"]
    cash_coefficients = np.linalg.lstsq(
        observed_cash, paid[cash_fields].fillna(0), rcond=None,
    )[0]
    if calibrate_cash:
        cash_coefficients = _calibrate_cohort_cash(observed_cash, paid, cash_by_cohort, cash_coefficients)
    results = {}
    for (cohort, channel, need), rows in grid.groupby(["cohort_month", "channel", "primary_need"]):
        entry = pd.Period(cohort, freq="M").ordinal
        partner = channel == "partner"
        skill = need == "build_skill"
        ages = np.arange(origin - entry + 1, int(rows.age_month.max()) + 1)
        renewal_time = np.minimum(entry + ages, origin + 6) if calendar_renewal else np.full_like(ages, entry)
        q_standard, q_premium = [
            _probability(_design(ages, renewal_time, np.full_like(ages, tier),
                                 np.full_like(ages, partner), np.full_like(ages, skill),
                                 first, entry + ages if seasonal_renewal else None), coefficients)
            for tier in (False, True)
        ]
        premium = float(premium_counts.get((entry, channel, need), 0))
        active = float(rows.origin_retained.iloc[0])
        if premium > active:
            raise ValueError("Premium count exceeds the reported origin survivors")
        standard_count = active - premium
        by_age = {}
        for ahead, (age, standard_q, premium_q) in enumerate(zip(ages, q_standard, q_premium), 1):
            standard_count *= standard_q
            switches = standard_count * upgraded.get((need, age == 1), 0)
            standard_count -= switches
            premium = premium * premium_q + switches
            age_pair = np.full(2, age)
            months = np.full(2, origin + min(ahead, cash_horizon))
            season_month = np.full(2, origin + ahead) if calendar_model else None
            receipts = _cash_design(age_pair, months, np.array([0, 1]),
                                    np.full(2, partner), np.full(2, skill), origin,
                                    season_month) @ cash_coefficients
            if component_cash:
                # Independent robust calibrations can differ from fitting their sum.
                receipts = np.maximum(receipts, 0)
                gross = receipts[:, 0] + receipts[:, 1]
                net_receipts = np.maximum(gross - receipts[:, 2] - receipts[:, 3], 0)
                contribution_receipts = np.maximum(net_receipts - receipts[:, 4], 0)
                receipts = np.column_stack([net_receipts, contribution_receipts])
            net, contribution = standard_count * receipts[0] + premium * receipts[1]
            by_age[age] = (standard_count + premium, net, contribution)
        results.update({row.Index: by_age[row.age_month] for row in rows.itertuples()})
    return [results[index] for index in grid.index]
