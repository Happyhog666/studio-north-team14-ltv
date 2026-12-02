"""Verify the frozen baseline, course scoring, and deterministic final forecasts."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from backtest import contribution_wape
from main import KEYS, EXPOSURES, PREDICTIONS, load_tables, validate_output
from plan_model import forecast_plans

BASELINE = 'c392c90b06609a85462ee163e60e0576a59cafb8'
DATA_COMMIT = 'e57bbbec463a40942c7ad6dae4d04f18b0e16ad8'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--baseline-dir', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output path')
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    assert subprocess.check_output(['git', '-C', str(args.source), 'rev-parse', 'HEAD'], text=True).strip() == DATA_COMMIT
    for name in ['plan_model.py', 'main.py', 'backtest.py', 'uv.lock', 'submission-contract.json', 'prediction_grid.csv']:
        assert (args.baseline_dir / name).read_bytes() == subprocess.check_output(['git', 'show', f'{BASELINE}:{name}'])
    contract = json.loads(Path('submission-contract.json').read_text())
    assert sha(args.source / 'data/data_manifest.json') == contract['data_manifest_sha256']
    manifest = json.loads((args.source / 'data/data_manifest.json').read_text())
    for name, metadata in manifest['files'].items():
        assert sha(args.source / 'data' / name) == metadata['sha256']
    assert sha(Path('prediction_grid.csv')) == contract['prediction_grid_sha256']
    frozen = load_module('frozen_plan', args.baseline_dir / 'plan_model.py')
    official = load_module('course_challenge', args.source / 'cohort_lab/challenge.py')
    tables = load_tables(args.source / 'data', contract)
    history = pd.read_csv(args.source / 'examples/reference/tables/cohort_age_summary.csv')
    scores = []
    for label in ['twelve', 'six']:
        assert (args.runs / f'baseline-{label}.log').read_bytes() == (args.runs / f'baseline-rerun-{label}.log').read_bytes()
        results = json.loads((args.runs / f'candidate-{label}.json').read_text())
        baseline_rows = [r for r in results if r['model'] == 'calendar model with cash calibrated to cohort-month totals']
        for row in baseline_rows:
            month = pd.Period(row['training_cutoff'])
            cutoff, stop = [str((month + i).start_time.date()) for i in [1, row['horizon']]]
            training = tables.copy()
            for table, date in [('transactions','occurred_at'), ('subscription_periods','renewal_due_at'), ('campaign_spend','spend_date')]:
                training[table] = tables[table].loc[tables[table][date].lt(cutoff)].copy()
            known = history.loc[history.calendar_month.eq(str(month.start_time.date())), KEYS[:3] + ['n_retained']].rename(columns={'n_retained':'origin_retained'})
            future = history.loc[history.calendar_month.between(cutoff,stop)].merge(known,on=KEYS[:3],validate='many_to_one')
            grid = future[KEYS + EXPOSURES]
            original = frozen.forecast_plans(training, grid, calibrate_cash=True, cash_horizon=12)
            current = forecast_plans(training, grid, calibrate_cash=True, cash_horizon=12)
            np.testing.assert_array_equal(original, current)
            pred = grid.copy()
            pred[PREDICTIONS] = pd.DataFrame(original,index=grid.index,columns=PREDICTIONS)
            score = contribution_wape(validate_output(pred,grid), future)
            assert abs(score-row['wape']) < 1e-14
            assert abs(score-official.score_predictions(pred, future, grid)['contribution_wape']) < 1e-14
            # Independently check the candidate against the course's aggregation and validator.
            pred[PREDICTIONS] = pd.DataFrame(forecast_plans(training,grid,calibrate_cash=True,cash_horizon=12,
                                            renewal_tail='slow'),index=grid.index,columns=PREDICTIONS)
            candidate = next(r['wape'] for r in results if r['training_cutoff']==row['training_cutoff'] and r['model']=='candidate half-slope renewal tail')
            assert abs(candidate-official.score_predictions(pred,future,grid)['contribution_wape']) < 1e-14
            scores.append(dict(training_cutoff=row['training_cutoff'], horizon=row['horizon'], baseline_wape=score,
                               candidate_wape=candidate, difference_pp=100*(candidate-score)))
    grid = pd.read_csv('prediction_grid.csv')
    assert len(grid)==1152
    assert (args.runs/'candidate-run1.csv').read_bytes()==(args.runs/'candidate-run2.csv').read_bytes()
    for name in ['candidate-run1','candidate-run2','baseline-2026']:
        pred = pd.read_csv(args.runs/f'{name}.csv')
        assert len(official.validate_predictions(pred,grid))==1152
        validate_output(pred,grid)
    baseline = pd.read_csv(args.runs/'baseline-2026.csv')
    candidate = pd.read_csv(args.runs/'candidate-run1.csv')
    summary = dict(baseline_sha=BASELINE,data_sha=DATA_COMMIT,verified_windows=scores,
        baseline_pipeline_identical=True,baseline_rerun_logs_identical=True,
        official_scoring_matches=True,official_validator_rows_each=1152,repeat_bytes_identical=True,
        prediction_sha256=sha(args.runs/'candidate-run1.csv'),
        baseline_age_ge24_contribution_share=float(baseline.loc[baseline.age_month.ge(24),'predicted_contribution'].sum()/baseline.predicted_contribution.sum()),
        baseline_age_gt24_contribution_share=float(baseline.loc[baseline.age_month.gt(24),'predicted_contribution'].sum()/baseline.predicted_contribution.sum()),
        baseline_2026_contribution=float(baseline.predicted_contribution.sum()),
        candidate_2026_contribution=float(candidate.predicted_contribution.sum()))
    args.output.write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
