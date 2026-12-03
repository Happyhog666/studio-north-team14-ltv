"""Score chronological candidates against historical contribution."""
import argparse
import json
from pathlib import Path

import pandas as pd

from main import EXPOSURES, KEYS, PREDICTIONS, load_tables, predict, predict_with_bands, validate_output
from plan_model import forecast_plans


def contribution_wape(prediction, actual):
    joined = prediction.merge(actual[KEYS + ['contribution']], on=KEYS, validate='one_to_one')
    if len(joined) != len(actual) or len(joined) != len(prediction):
        raise ValueError('Scoring requires a common set of historical forecast keys')
    amounts = joined.groupby(['cohort_month', 'calendar_month'])[
        ['predicted_contribution', 'contribution']
    ].sum()
    return amounts.predicted_contribution.sub(amounts.contribution).abs().sum() / amounts.contribution.abs().sum()


def reconstructed_reference(source, history, cutoff, actual):
    """Apply the release's contribution conversion to its historical gross forecasts."""
    published = pd.read_csv(source / 'examples/reference/tables/backtest.csv')
    confirmed = published.merge(actual[KEYS + ['gross_payment_revenue']], on=KEYS, validate='one_to_one')
    if len(confirmed) != len(actual) or len(confirmed) != len(published):
        raise ValueError('Published historical reference has different forecast keys')
    if not confirmed.actual_revenue.eq(confirmed.gross_payment_revenue).all():
        raise ValueError('Published historical reference does not match observed gross revenue')
    train = history.loc[history.calendar_month.lt(cutoff) & history.age_month.ge(1)]
    segment = ['channel', 'primary_need']
    columns = ['gross_payment_revenue', 'contribution']
    by_age = train.groupby(segment + ['age_month'])[columns].sum()
    pooled = train.groupby(segment)[columns].sum()
    ratios = by_age.contribution.div(by_age.gross_payment_revenue.where(by_age.gross_payment_revenue.gt(0)))
    fallback = pooled.contribution / pooled.gross_payment_revenue
    converted = confirmed.merge(ratios.rename('ratio'), on=segment + ['age_month'], how='left')
    converted = converted.merge(fallback.rename('fallback'), on=segment)
    converted['predicted_contribution'] = converted.pred_revenue * converted.ratio.fillna(converted.fallback)
    return converted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    fixed = parser.add_mutually_exclusive_group()
    fixed.add_argument('--fixed-six', action='store_true', help='Use nine six-month forecast windows.')
    fixed.add_argument('--fixed-twelve', action='store_true', help='Use three twelve-month forecast windows.')
    parser.add_argument('--comparison-output', type=Path, help='Write exact baseline/candidate window scores as CSV.')
    args = parser.parse_args()
    source = args.source
    contract = json.loads(Path(__file__).with_name('submission-contract.json').read_text())
    tables = load_tables(source / 'data', contract)
    history = pd.read_csv(source / 'examples/reference/tables/cohort_age_summary.csv')
    cells = KEYS[:3]
    origins = [('2024-12', 12), ('2025-03', 9), ('2025-06', 6), ('2025-07', 5),
               ('2025-08', 4), ('2025-09', 3), ('2025-10', 2), ('2025-11', 1)]
    quarter_origins = {'2024-12', '2025-03', '2025-06', '2025-09'}
    if args.fixed_six:
        origins = [(str(month), 6) for month in pd.period_range('2024-10', '2025-06', freq='M')]
        quarter_origins = set()
    if args.fixed_twelve:
        origins = [(str(month), 12) for month in pd.period_range('2024-10', '2024-12', freq='M')]
        quarter_origins = set()
    comparison = []
    quarterly = {}
    rolling = {}
    for origin, horizon in origins:
        month = pd.Period(origin)
        cutoff = str((month + 1).start_time.date())
        stop = str((month + horizon).start_time.date())
        training = tables.copy()
        for table, date in [('transactions', 'occurred_at'), ('subscription_periods', 'renewal_due_at'),
                            ('campaign_spend', 'spend_date')]:
            training[table] = tables[table].loc[tables[table][date] < cutoff].copy()
        known = history.loc[history.calendar_month.eq(str(month.start_time.date())),
                            cells + ['n_retained']].rename(columns={'n_retained': 'origin_retained'})
        future = history.loc[history.calendar_month.between(cutoff, stop)].merge(
            known, on=cells, validate='many_to_one'
        )
        grid = future[KEYS + EXPOSURES]
        previous = predict_with_bands(training, grid, (1, 3, 7, 13))
        cohort_model = grid.copy()
        cohort_model[PREDICTIONS] = pd.DataFrame(
            forecast_plans(training, grid, calendar_model=False),
            index=grid.index, columns=PREDICTIONS,
        )
        previous_calendar = grid.copy()
        previous_calendar[PREDICTIONS] = pd.DataFrame(
            forecast_plans(training, grid, renewal_seasonality=False),
            index=grid.index, columns=PREDICTIONS,
        )
        previous_seasonal = grid.copy()
        previous_seasonal[PREDICTIONS] = pd.DataFrame(
            forecast_plans(training, grid), index=grid.index, columns=PREDICTIONS,
        )
        candidates = {
            'age bands': previous, 'plan states with cohort trend': cohort_model,
            'calendar model with seasonal receipts': previous_calendar,
            'calendar model with seasonal receipts and renewal': previous_seasonal,
            'component cash calibrated to cohort-month totals': predict(training, grid, seed=20261116),
        }
        direct = grid.copy()
        direct[PREDICTIONS] = pd.DataFrame(
            forecast_plans(training, grid, calibrate_cash=True, cash_horizon=12),
            index=grid.index, columns=PREDICTIONS,
        )
        candidates['direct cash calibrated to cohort-month totals (baseline)'] = direct
        baseline_score = contribution_wape(validate_output(direct, grid), future)
        candidate_score = contribution_wape(
            validate_output(candidates['component cash calibrated to cohort-month totals'], grid), future)
        comparison.append({'training_cutoff': origin, 'horizon_months': horizon,
                           'baseline_wape': baseline_score, 'candidate_wape': candidate_score,
                           'difference_pp': 100 * (candidate_score - baseline_score)})
        if args.fixed_twelve:
            alternate = grid.copy()
            alternate[PREDICTIONS] = pd.DataFrame(
                forecast_plans(training, grid, calibrate_cash=True, cash_horizon=12, renewal_calendar=False),
                index=grid.index, columns=PREDICTIONS,
            )
            candidates['cohort renewal with the same calibrated cash forecast'] = alternate
        for name, pred in candidates.items():
            validated = validate_output(pred, grid)
            score = contribution_wape(validated, future)
            print(f'{origin} {horizon:2} months {name}: {score:.3%}', flush=True)
            rolling.setdefault(name, []).append(score)
            if origin in quarter_origins:
                quarter_end = str((month + 3).start_time.date())
                quarter_score = contribution_wape(
                    validated.loc[validated.calendar_month.le(quarter_end)],
                    future.loc[future.calendar_month.le(quarter_end)],
                )
                quarterly.setdefault(name, []).append(quarter_score)
                if name.startswith('calendar model'):
                    mature = future.loc[future.calendar_month.le(quarter_end) & future.age_month.ge(13)]
                    mature_predictions = validated.loc[
                        validated.calendar_month.le(quarter_end) & validated.age_month.ge(13)
                    ]
                    mature_score = contribution_wape(mature_predictions, mature)
                    print(f'{origin} older members, first forecast quarter {name}: {mature_score:.3%}', flush=True)
        if origin == '2025-09':
            reference = reconstructed_reference(source, history, cutoff, future)
            score = contribution_wape(reference, future)
            print(f'{origin} {horizon:2} months published reference (reconstructed): {score:.3%}', flush=True)
    for name, scores in quarterly.items():
        quarters = ', '.join(f'{score:.3%}' for score in scores)
        print(f'2025 nonoverlapping quarterly WAPE {name}: {quarters}', flush=True)
    if args.comparison_output:
        args.comparison_output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(comparison).to_csv(args.comparison_output, index=False)
    if args.fixed_six or args.fixed_twelve:
        for name, scores in rolling.items():
            print(f'Mean WAPE across {len(origins)} fixed windows {name}: {sum(scores) / len(scores):.3%}', flush=True)


if __name__ == '__main__':
    main()
