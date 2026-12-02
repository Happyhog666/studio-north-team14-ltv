"""Renewal-only age-censoring stress test; cash and origin states stay observed."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import contribution_wape
from main import KEYS, EXPOSURES, PREDICTIONS, load_tables, validate_output
from plan_model import training_records, forecast_plans, _design, _fit, _probability


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output path')
    contract = json.loads(Path(__file__).with_name('submission-contract.json').read_text())
    tables = load_tables(args.source / 'data', contract)
    history = pd.read_csv(args.source / 'examples/reference/tables/cohort_age_summary.csv')
    all_renewals, _, _ = training_records(tables, pd.Period('2025-12').ordinal)
    output = []
    # Only folds with actual training observations beyond the masked age qualify.
    for origin, horizon, limit in [('2025-03', 6, 12), ('2025-06', 6, 12),
                                    ('2025-09', 3, 12), ('2025-09', 3, 18)]:
        month = pd.Period(origin)
        cutoff = str((month + 1).start_time.date())
        stop = str((month + horizon).start_time.date())
        training = tables.copy()
        for name, date in [('transactions', 'occurred_at'),
                           ('subscription_periods', 'renewal_due_at'),
                           ('campaign_spend', 'spend_date')]:
            training[name] = tables[name].loc[tables[name][date].lt(cutoff)].copy()
        known = history.loc[history.calendar_month.eq(str(month.start_time.date())),
                            KEYS[:3] + ['n_retained']].rename(columns={'n_retained': 'origin_retained'})
        future = history.loc[history.calendar_month.between(cutoff, stop)].merge(
            known, on=KEYS[:3], validate='many_to_one')
        grid = future[KEYS + EXPOSURES]
        renewals, paid, _ = training_records(training, month.ordinal)
        assert renewals.age.max() > limit
        fitted = renewals.loc[renewals.age.le(limit)]
        first = int(paid.entry.min())
        coefficients = _fit(_design(fitted.age, fitted.month, fitted.previous,
                            fitted.channel.eq('partner'), fitted.primary_need.eq('build_skill'),
                            first, fitted.month), fitted.paid.to_numpy(dtype=float), 10)
        heldout = all_renewals.loc[all_renewals.month.between(month.ordinal + 1, month.ordinal + horizon)
                                  & all_renewals.entry.le(month.ordinal)
                                  & all_renewals.age.gt(limit)]
        for mode in ['baseline', 'flat', 'slow']:
            pred = grid.copy()
            pred[PREDICTIONS] = pd.DataFrame(forecast_plans(
                training, grid, calibrate_cash=True, cash_horizon=12,
                renewal_tail=mode, renewal_age_limit=limit), index=grid.index, columns=PREDICTIONS)
            pred = validate_output(pred, grid)
            older = future.loc[future.age_month.gt(limit)]
            older_pred = pred.loc[pred.age_month.gt(limit)]
            aligned = older_pred.merge(older[KEYS + ['n_retained']], on=KEYS, validate='one_to_one')
            probability = _probability(_design(
                heldout.age, np.minimum(heldout.month, month.ordinal + 6), heldout.previous,
                heldout.channel.eq('partner'), heldout.primary_need.eq('build_skill'), first,
                heldout.month, tail_start=None if mode == 'baseline' else limit,
                tail_weight=0 if mode == 'flat' else 0.5), coefficients)
            result = dict(training_cutoff=origin, horizon=horizon, renewal_age_limit=limit,
                model=mode, masked_training_transitions=int(renewals.age.gt(limit).sum()),
                contribution_wape=float(contribution_wape(pred, future)),
                tail_contribution_wape=float(contribution_wape(older_pred, older)),
                tail_retention_wape=float((aligned.predicted_retained - aligned.n_retained).abs().sum()
                                          / aligned.n_retained.sum()),
                tail_retention_bias=float((aligned.predicted_retained - aligned.n_retained).sum()
                                          / aligned.n_retained.sum()),
                renewal_trials=len(heldout), observed_renewal_rate=float(heldout.paid.mean()),
                predicted_renewal_rate=float(probability.mean()),
                renewal_brier=float(np.mean((probability - heldout.paid.to_numpy(dtype=float))**2)))
            output.append(result)
            print(json.dumps(result), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main()
