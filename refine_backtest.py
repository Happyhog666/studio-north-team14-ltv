"""Compare renewal and per-member cash changes on common historical windows."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from backtest import contribution_wape
from jiale_model import CALIBRATION, COMMON, forecast_jiale, mix, renewal_blend, short_history_tail, soften_cash
from main import EXPOSURES, KEYS, PREDICTIONS, load_tables, validate_output
from plan_model import forecast_plans as published
from temporal_model import training_records

LABELS = {
    "matched_flat": "Cash trend: 20% lower from month 7 with same calibration",
    "matched_nine": "Cash trend: held at month 9",
    "cash_prior": "Cash: blend recent cohort receipt adjustment",
    "cash_season": "Cash: blend second seasonal harmonic",
    "cash_interactions": "Cash: blend plan and segment effects",
    "renewal_mature": "Renewal: flatten tenure after month 18",
    "renewal_penalty": "Renewal: stronger ridge shrinkage",
    "renewal_cohort": "Renewal: blend cohort-specific residual adjustment",
    "renewal_season": "Renewal: blend stronger seasonality",
    "renewal_static": "Renewal: 50% blend with no future calendar drift",
    "renewal_joint": "Renewal: 50% blend of a joint calendar and cohort fit",
}
SPECS = {
    "matched_flat": dict(cash_horizon=0),
    "matched_nine": dict(cash_horizon=9),
    "cash_prior": dict(cash_cell_prior=600, cash_cell_recency=6),
    "cash_season": dict(season=2),
    "cash_interactions": dict(interactions=1),
    "renewal_mature": dict(renewal_cap=18),
    "renewal_penalty": dict(renewal_penalty=20),
    "renewal_cohort": dict(cohort_penalty=100, recent_cohort=6),
    "renewal_season": dict(seasonal_weight=0.22),
    "renewal_static": dict(renewal_horizon=0),
    "renewal_joint": dict(renewal_time="both"),
}


def lead_for(grid, origin):
    return pd.to_datetime(grid.calendar_month).dt.to_period("M").astype("int64").to_numpy()[:, None] - origin


def forecasts(tables, grid, origin, records):
    base = COMMON | CALIBRATION
    prior = renewal_blend(tables, grid, records, base)
    flat = renewal_blend(tables, grid, records, COMMON | {"cash_horizon": 0})
    anchor = soften_cash(grid, origin, prior, flat)
    out = {
        "Published baseline": np.asarray(published(tables, grid, calibrate_cash=True, cash_horizon=12)),
        "Previous candidate": anchor,
    }
    lead = lead_for(grid, origin)
    cash_adjustment = anchor - prior
    for name, parameters in SPECS.items():
        other = renewal_blend(tables, grid, records, base | parameters)
        if name == "matched_flat":
            matched_adjustment = 0.20 * (lead > 6) * (other - prior)
            out[LABELS[name]] = prior + matched_adjustment
            out["Cash trend: average of original and matched damping"] = mix(anchor, out[LABELS[name]], 0.5)
        elif name == "matched_nine":
            out[LABELS[name]] = other
        else:
            candidate = anchor + 0.5 * (other - prior)
            out[LABELS[name]] = candidate

    # A constant cohort-specific mix keeps each cohort's retention curve monotonic.
    tenure = pd.to_datetime(grid.cohort_month).dt.to_period("M").astype("int64").to_numpy()
    young_weight = (0.25 + 0.20 * np.clip(1 - (origin - tenure) / 12, 0, 1))[:, None]
    out["Renewal: higher cohort trend weight for younger cohorts"] = (
        renewal_blend(tables, grid, records, base, young_weight) + cash_adjustment
    )
    out["Cash and renewal: matched damping with stronger ridge"] = (
        out[LABELS["renewal_penalty"]] - cash_adjustment + matched_adjustment
    )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_release", type=Path)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()

    source = args.data_release
    contract = json.loads(Path(__file__).with_name("submission-contract.json").read_text())
    tables = load_tables(source / "data", contract)
    history = pd.read_csv(source / "examples/reference/tables/cohort_age_summary.csv")
    metrics = []
    for month in pd.period_range("2024-10", "2025-09", freq="M"):
        horizons = []
        if month <= pd.Period("2024-12"):
            horizons.append(12)
        if pd.Period("2025-01") <= month <= pd.Period("2025-03"):
            horizons.append(9)
        if month <= pd.Period("2025-06"):
            horizons.append(6)
        if month.month in (12, 3, 6, 9):
            horizons.append(3)
        if not horizons:
            continue
        cutoff = str((month + 1).start_time.date())
        end = str((month + max(horizons)).start_time.date())
        training = tables.copy()
        for table, date in [("transactions", "occurred_at"), ("subscription_periods", "renewal_due_at"),
                            ("campaign_spend", "spend_date")]:
            training[table] = tables[table].loc[tables[table][date].lt(cutoff)].copy()
        known = history.loc[history.calendar_month.eq(str(month.start_time.date())),
                            KEYS[:3] + ["n_retained"]].rename(columns={"n_retained": "origin_retained"})
        future = history.loc[history.calendar_month.between(cutoff, end)].merge(
            known, on=KEYS[:3], validate="many_to_one")
        grid = future[KEYS + EXPOSURES].copy()
        records = training_records(training, month.ordinal)
        candidates = forecasts(training, grid, month.ordinal, records)
        old_jiale = forecast_jiale(training, grid, flatten_short_history=False, adjust_long_history=False)
        np.testing.assert_allclose(old_jiale, candidates[LABELS["renewal_penalty"]], rtol=0, atol=1e-10)
        selected = forecast_jiale(training, grid, adjust_long_history=False)
        tail = short_history_tail(records, month.ordinal)
        if not tail:
            np.testing.assert_array_equal(selected, old_jiale)
        else:
            within_support = grid.age_month.le(tail["renewal_cap"]).to_numpy()
            np.testing.assert_array_equal(selected[within_support], old_jiale[within_support])
        candidates["Jiale: flat renewal tail with less than 12 months of history"] = selected
        for name, values in candidates.items():
            prediction = grid.copy()
            prediction[PREDICTIONS] = values
            prediction = validate_output(prediction, grid)
            for horizon in horizons:
                stop = str((month + horizon).start_time.date())
                observed = future.loc[future.calendar_month.le(stop)]
                predicted = prediction.loc[prediction.calendar_month.le(stop)]
                totals = predicted.merge(observed[KEYS + ["contribution", "n_retained", "net_revenue"]],
                                         on=KEYS, validate="one_to_one")
                def mature_wape(min_age):
                    mature = observed.loc[observed.age_month.ge(min_age)]
                    if mature.empty:
                        return float("nan")
                    return 100 * contribution_wape(predicted.loc[predicted.age_month.ge(min_age)], mature)

                metrics.append(dict(
                    model=name, training_through=str(month), horizon_months=horizon,
                    forecast_rows=len(predicted), contribution_wape_pct=100 * contribution_wape(predicted, observed),
                    age13_plus_contribution_wape_pct=mature_wape(13),
                    age19_plus_contribution_wape_pct=mature_wape(19),
                    oldest_observed_renewal_age=int(records[0].age.max()),
                    flat_tail_start_age=tail.get("renewal_cap") if values is selected else None,
                    contribution_bias_pct=100 * (totals.predicted_contribution.sum() - totals.contribution.sum())
                    / totals.contribution.abs().sum(),
                    retained_wape_pct=100 * totals.predicted_retained.sub(totals.n_retained).abs().sum()
                    / totals.n_retained.sum(),
                ))
        print(f"Finished {month} ({horizons})", flush=True)

    results = pd.DataFrame(metrics)
    results.to_csv(args.scores, index=False, float_format="%.9f")
    print(results.groupby(["model", "horizon_months"]).contribution_wape_pct.mean().unstack()
          .sort_values(12).round(4).to_string())
    print(results.loc[results.horizon_months.eq(12)].pivot(
        index="model", columns="training_through", values="contribution_wape_pct").round(4).to_string())


if __name__ == "__main__":
    main()
