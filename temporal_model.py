"""Forecast existing subscribers by plan, monthly renewal and upgrades."""
import numpy as np
import pandas as pd


def _month(dates):
    return pd.to_datetime(dates, format="mixed").dt.to_period("M").astype("int64")


def training_records(tables, origin):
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
    cash = transactions.loc[_month(transactions.occurred_at) <= origin].copy()
    cash["net"] = cash.gross_amount - cash.discount_amount - cash.refund_amount
    cash["contribution"] = cash.net - cash.variable_cost
    cash = cash.groupby("period_id")[["net", "contribution"]].sum()
    paid = paid.join(cash, on="period_id", validate="one_to_one")
    return renewals, paid


def _season(month):
    cycle = np.asarray(month) * (2 * np.pi / 12)
    return [np.sin(cycle), np.cos(cycle)]


def _design(age, entry, premium, partner, skill, first, origin, renewal_time,
            renewal_cap=24, renewal_horizon=6, seasonal_weight=0, hazard_shape="default"):
    log_age = np.log(np.minimum(age, renewal_cap))
    columns = [
        np.ones_like(log_age), log_age, premium, partner, skill, log_age * premium,
        log_age * skill, age == 1, age == 2, np.maximum(0, log_age - np.log(6)),
        (entry - first) / 12,
    ]
    month = entry + age
    if renewal_time == "calendar":
        columns[-1] = (np.minimum(month, origin + renewal_horizon) - first) / 12
    elif renewal_time == "both":
        columns.append((np.minimum(month, origin + 6) - first) / 12)
    elif renewal_time == "season":
        columns.extend(_season(month))
    if seasonal_weight:
        columns.extend([component * seasonal_weight for component in _season(month)])
    if hazard_shape == "interactions":
        columns.extend([premium * skill, partner * skill, partner * log_age, skill * (age == 1)])
    elif hazard_shape == "calendar_age":
        calendar_trend = (np.minimum(month, origin + renewal_horizon) - first) / 12
        columns.extend([calendar_trend * (log_age - np.log(6)), calendar_trend * skill])
    elif hazard_shape == "smooth_age":
        columns.extend([np.maximum(0, log_age - np.log(3)), np.maximum(0, log_age - np.log(12))])
    return np.column_stack(columns).astype(float)


def _probability(design, coefficients, link="logit"):
    eta = np.clip(design @ coefficients, -25, 25)
    if link == "cloglog":
        return np.clip(np.exp(-np.exp(-eta)), 1e-10, 1 - 1e-10)
    return 1 / (1 + np.exp(-eta))


def _fit(design, outcome, penalty, weights=None, link="logit"):
    """Fit a small ridge-regularized binomial model by Newton updates."""
    coefficients = np.zeros(design.shape[1])
    penalty = np.diag([0.01] + [penalty] * (design.shape[1] - 1))
    if weights is None:
        weights = np.ones_like(outcome)
    for _ in range(25):
        probability = _probability(design, coefficients, link)
        variance = probability * (1 - probability)
        derivative = -probability * np.log(probability) if link == "cloglog" else variance
        gradient = design.T @ ((outcome - probability) * weights * derivative / variance) - penalty @ coefficients
        curvature = design.T @ (design * (derivative**2 / variance * weights)[:, None]) + penalty
        change = np.linalg.solve(curvature, gradient)
        coefficients += change
        if np.max(np.abs(change)) < 1e-8:
            break
    return coefficients


def _cash_design(age, month, premium, partner, skill, origin, *, season_month=None, second=False,
                 interactions=0):
    log_age = np.log1p(np.minimum(age, 24))
    recency = (month - origin) / 12
    columns = [
        np.ones_like(log_age), premium, partner, skill, log_age, premium * log_age,
        recency, premium * recency, age == 0,
    ]
    if season_month is not None:
        columns.extend(_season(season_month))
        if second:
            columns.extend(_season(2 * season_month))
    if interactions:
        columns.extend([skill * log_age, premium * skill, premium * partner, age == 1])
    if interactions > 1:
        columns.extend([skill * recency, partner * recency])
    return np.column_stack(columns).astype(float)


def forecast_plans(tables, grid, *, cash_horizon=6, renewal_time="cohort",
                   season=0, calendar_offset=0, upgrade_recent=False, records=None,
                   cohort_penalty=0, upgrade_model=False, renewal_penalty=10, interactions=0,
                   maturity_cap=24, renewal_cap=24, renewal_horizon=6, seasonal_weight=0,
                   renewal_recency=0, cash_recency=0, recent_cohort=0, hazard_shape="default",
                   cash_cell_prior=0, cash_cell_recency=6, cash_cell_group="cohort", link="logit",
                   cash_trend_shape="cap", cash_fit="individual", cash_penalty=1000,
                   cash_threshold=10, renewal_newer_need=False, renewal_group_penalty=0,
                   cash_mix=1.0, cohort_cycles=None):
    """Carry the current mix of standard and premium subscribers forward."""
    origin = pd.Period(grid.calendar_month.min(), freq="M").ordinal - 1
    renewals, paid = records if records is not None else training_records(tables, origin)
    first = int(paid.entry.min())
    observed_renewals = _design(renewals.age, renewals.entry, renewals.previous, renewals.channel.eq("partner"),
                               renewals.primary_need.eq("build_skill"), first, origin, renewal_time,
                               renewal_cap, renewal_horizon, seasonal_weight, hazard_shape)
    renewal_weights = np.exp((renewals.month - origin) / renewal_recency).to_numpy() if renewal_recency else None
    if renewal_newer_need:
        observed_renewals = np.column_stack([observed_renewals,
            (renewals.month - first) / 12 * renewals.primary_need.eq("build_skill")])
    coefficients = _fit(observed_renewals, renewals.paid.to_numpy(dtype=float), renewal_penalty,
                        renewal_weights, link)
    if renewal_group_penalty:
        coefficients = _fit_aggregate_renewals(renewals, observed_renewals, coefficients,
                                               renewal_group_penalty, link)
    cohort_adjustments = {}
    if cohort_penalty:
        fitted = _probability(observed_renewals, coefficients, link)
        weight = np.exp((renewals.month - origin) / recent_cohort) if recent_cohort else 1
        stats = renewals.assign(residual=(renewals.paid.astype(float) - fitted) * weight,
                                variance=fitted * (1 - fitted) * weight).groupby("entry")[["residual", "variance"]].sum()
        cohort_adjustments = stats.residual / (stats.variance + cohort_penalty)
    standard = renewals.loc[renewals.paid & renewals.previous.eq(False)]
    if upgrade_recent:
        standard = standard.assign(weight=np.exp((standard.month - origin) / 6))
        upgraded = (standard.premium * standard.weight).groupby(
            [standard.primary_need, standard.age.eq(1)]).sum()
        upgraded /= standard.weight.groupby([standard.primary_need, standard.age.eq(1)]).sum()
    else:
        upgraded = standard.groupby(["primary_need", standard.age.eq(1)]).premium.mean()
    if upgrade_model:
        upgrade_coefficients = _fit(
            _upgrade_design(standard.age, standard.channel.eq("partner"),
                            standard.primary_need.eq("build_skill"),
                            standard.month, origin), standard.premium.to_numpy(dtype=float), 15)
    premium_counts = paid.loc[paid.month.eq(origin) & paid.premium].groupby(
        ["entry", "channel", "primary_need"]
    ).size()
    observed_cash = _cash_design(
        paid.age, paid.month, paid.premium, paid.channel.eq("partner"),
        paid.primary_need.eq("build_skill"), origin,
        season_month=paid.month if season else None, second=season == 2, interactions=interactions,
    )
    cash_weights = np.exp((paid.month - origin) / (2 * cash_recency)).to_numpy() if cash_recency else np.ones(len(paid))
    cash_coefficients = np.linalg.lstsq(
        observed_cash * cash_weights[:, None],
        paid[["net", "contribution"]].fillna(0).to_numpy() * cash_weights[:, None], rcond=None,
    )[0]
    if cash_fit != "individual":
        calibrated = _fit_cohort_cash(tables, paid, observed_cash, cash_coefficients, origin,
                                      cash_fit, cash_penalty, cash_threshold)
        cash_coefficients = (1 - cash_mix) * cash_coefficients + cash_mix * calibrated
    cash_offset = np.zeros(2)
    if calendar_offset:
        residuals = paid[["net", "contribution"]].fillna(0).to_numpy() - observed_cash @ cash_coefficients
        use = paid.month.ge(origin - calendar_offset + 1)
        cash_offset = residuals[use].mean(axis=0)
    local_offsets = {}
    local_keys = ["channel", "primary_need", "premium"]
    if cash_cell_group == "cohort":
        local_keys.insert(0, "entry")
    if cash_cell_prior:
        residuals = paid[["net", "contribution"]].fillna(0).to_numpy() - observed_cash @ cash_coefficients
        weight = (np.exp((paid.month - origin) / cash_cell_recency) * paid.age.gt(0)).to_numpy()
        adjustment = paid.assign(dnet=weight * residuals[:, 0], dcontribution=weight * residuals[:, 1],
                                 weight=weight).groupby(local_keys)[["dnet", "dcontribution", "weight"]].sum()
        local_offsets = adjustment[["dnet", "dcontribution"]].div(adjustment.weight + cash_cell_prior,
                                                                  axis=0)
    results = {}
    for (cohort, channel, need), rows in grid.groupby(["cohort_month", "channel", "primary_need"]):
        entry = pd.Period(cohort, freq="M").ordinal
        partner = channel == "partner"
        skill = need == "build_skill"
        ages = np.arange(origin - entry + 1, int(rows.age_month.max()) + 1)
        entry_months = np.full_like(ages, entry)
        cohort_effect = np.ones(len(ages)) if cohort_cycles is None else np.arange(len(ages)) < cohort_cycles
        q_standard, q_premium = [
            _probability(np.column_stack([
                _design(ages, entry_months, np.full_like(ages, tier),
                        np.full_like(ages, partner), np.full_like(ages, skill),
                        first, origin, renewal_time, renewal_cap, renewal_horizon, seasonal_weight, hazard_shape),
                *(((np.minimum(entry_months + ages, origin + renewal_horizon) - first) / 12 * skill,)
                  if renewal_newer_need else ()),
                cohort_effect
            ]), np.r_[coefficients, cohort_adjustments.get(entry, 0)], link)
            for tier in (False, True)
        ]
        if upgrade_model:
            q_upgrade = _probability(
                _upgrade_design(ages, np.full_like(ages, partner), np.full_like(ages, skill),
                                np.minimum(entry_months + ages, origin + 6), origin), upgrade_coefficients)
        else:
            q_upgrade = [upgraded.get((need, age == 1), 0) for age in ages]
        premium = float(premium_counts.get((entry, channel, need), 0))
        active = float(rows.origin_retained.iloc[0])
        if premium > active:
            raise ValueError("Premium count exceeds the reported origin survivors")
        standard_count = active - premium
        by_age = {}
        group = (entry, channel, need) if cash_cell_group == "cohort" else (channel, need)
        correction = np.zeros((2, 2))
        if cash_cell_prior:
            for i, tier in enumerate((False, True)):
                key = (*group, tier)
                if key in local_offsets.index:
                    correction[i] = local_offsets.loc[key].to_numpy()
        for ahead, (age, standard_q, premium_q, upgrade_q) in enumerate(zip(ages, q_standard, q_premium, q_upgrade), 1):
            standard_count *= standard_q
            switches = standard_count * upgrade_q
            standard_count -= switches
            premium = premium * premium_q + switches
            age_pair = np.full(2, min(age, maturity_cap))
            horizon_weight = min(ahead, cash_horizon)
            if cash_trend_shape == "damped":
                horizon_weight = cash_horizon * (1 - np.exp(-ahead / cash_horizon))
            months = np.full(2, origin + horizon_weight)
            receipts = _cash_design(age_pair, months, np.array([0, 1]),
                                    np.full(2, partner), np.full(2, skill), origin,
                                    season_month=np.full(2, origin + ahead) if season else None,
                                    second=season == 2, interactions=interactions) @ cash_coefficients + cash_offset + correction
            net, contribution = standard_count * receipts[0] + premium * receipts[1]
            by_age[age] = (standard_count + premium, net, contribution)
        results.update({row.Index: by_age[row.age_month] for row in rows.itertuples()})
    return [results[index] for index in grid.index]


def _upgrade_design(age, partner, skill, month, origin):
    return np.column_stack([np.ones_like(age), partner, skill, age == 1,
                            np.log(np.minimum(age, 24)), (month - origin) / 12]).astype(float)


def _fit_cohort_cash(tables, paid, design, initial, origin, fit, penalty, cash_threshold):
    # Match the scoring grain: all segments in a cohort and calendar month.
    grouping = ["entry", "month"]
    sums = pd.DataFrame(design, index=paid.index).groupby([paid[key] for key in grouping]).sum()
    counts = paid.groupby(grouping).size().reindex(sums.index).to_numpy()
    transactions = tables["transactions"]
    observed = transactions[["person_id", "occurred_at", "gross_amount", "discount_amount",
                             "refund_amount", "variable_cost"]].copy()
    observed["month"] = _month(observed.occurred_at)
    observed = observed.loc[observed.month.le(origin)]
    observed["entry"] = observed.person_id.map(paid.drop_duplicates("person_id").set_index("person_id").entry)
    observed["net"] = observed.gross_amount - observed.discount_amount - observed.refund_amount
    observed["contribution"] = observed.net - observed.variable_cost
    target = observed.groupby(grouping)[["net", "contribution"]].sum().reindex(sums.index).to_numpy()
    features = sums.to_numpy()
    result = initial.copy()
    for j in range(target.shape[1]):
        prior = initial[:, j]
        for _ in range(12):
            residual = target[:, j] - features @ result[:, j]
            scale = np.sqrt(counts)
            weights = 1 / counts
            if fit == "huber":
                threshold = cash_threshold * scale
                weights *= np.minimum(1.0, threshold / np.maximum(np.abs(residual), 1e-8))
            matrix = features.T @ (features * weights[:, None]) + penalty * np.eye(features.shape[1])
            vector = features.T @ (target[:, j] * weights) + penalty * prior
            fitted = np.linalg.solve(matrix, vector)
            if np.max(np.abs(fitted - result[:, j])) < 1e-8:
                break
            result[:, j] = fitted
    return result


def _fit_aggregate_renewals(renewals, design, initial, penalty, link):
    keys = pd.MultiIndex.from_frame(renewals[["entry", "month"]])
    codes, _ = pd.factorize(keys)
    counts = np.bincount(codes)
    actual = np.bincount(codes, weights=renewals.paid.to_numpy(dtype=float))
    penalty = penalty * np.eye(design.shape[1])
    fitted = initial.copy()
    for _ in range(12):
        q = _probability(design, fitted, link)
        derivative = -(q * np.log(q)) if link == "cloglog" else q * (1 - q)
        residuals = actual - np.bincount(codes, weights=q)
        slopes = np.column_stack([np.bincount(codes, weights=derivative * x) for x in design.T])
        threshold = 0.5 * np.sqrt(counts)
        weights = np.minimum(1, threshold / np.maximum(np.abs(residuals), 1e-8)) / counts
        matrix = slopes.T @ (slopes * weights[:, None]) + penalty
        vector = slopes.T @ (residuals * weights) - penalty @ (fitted - initial)
        change = np.linalg.solve(matrix, vector)
        fitted += change
        if np.max(np.abs(change)) < 1e-8:
            break
    return fitted
