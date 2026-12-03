"""Audit pinned inputs, deterministic forecasts and cash decomposition invariants."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from main import load_tables, validate_output
from plan_model import CASH_COMPONENTS, _cash_design, training_records


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    parser.add_argument('baseline', type=Path)
    args = parser.parse_args()
    root = Path(__file__).parent
    contract = json.loads((root / 'submission-contract.json').read_text())
    manifest_path = args.source / 'data/data_manifest.json'
    assert sha(manifest_path) == contract['data_manifest_sha256']
    manifest = json.loads(manifest_path.read_text())
    for name, metadata in manifest['files'].items():
        path = args.source / 'data' / name
        assert sha(path) == metadata['sha256'], name
        assert len(pd.read_csv(path)) == metadata['row_count'], name
    grid_path = root / 'prediction_grid.csv'
    assert sha(grid_path) == contract['prediction_grid_sha256']
    grid = pd.read_csv(grid_path)
    assert len(grid) == contract['rows'] == 1152
    first, second, baseline = [validate_output(pd.read_csv(path), grid)
                               for path in (args.first, args.second, args.baseline)]
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    assert sha(args.first) == sha(args.second)
    np.testing.assert_array_equal(first.predicted_retained, baseline.predicted_retained)
    receipts = [json.loads(path.with_suffix('.receipt.json').read_text())
                for path in (args.first, args.second)]
    for receipt in receipts:
        assert receipt['rows'] == 1152 and receipt['seed'] == 20261116
        assert receipt['prediction_grid_sha256'] == sha(grid_path)
        assert receipt['model_sha256'] == sha(root / 'plan_model.py')
        assert receipt['source_sha256'] == sha(root / 'main.py')
        assert receipt['future_outcomes_read'] is False
        assert receipt['input_sha256'] == {name[:-4]: metadata['sha256']
                                          for name, metadata in manifest['files'].items()}
    tables = load_tables(args.source / 'data', contract)
    # Prove the five targets reconstruct both direct targets before fitting.
    origin = pd.Period('2025-12').ordinal
    _, paid, cash = training_records(tables, origin, component_cash=True)
    _, direct_paid, direct_cash = training_records(tables, origin)
    for components, direct in ((paid, direct_paid), (cash, direct_cash)):
        net = components.subscription_gross + components.addon_gross - components.discount - components.refund
        np.testing.assert_allclose(net, direct.net, atol=1e-10)
        np.testing.assert_allclose(net - components.cost, direct.contribution, atol=1e-10)
    # OLS is linear before component nonnegativity and robust calibration.
    design = _cash_design(paid.age, paid.month, paid.premium,
                          paid.channel.eq('partner'), paid.primary_need.eq('build_skill'),
                          origin, paid.month)
    component_fit = np.linalg.lstsq(design, paid[CASH_COMPONENTS].fillna(0), rcond=None)[0]
    direct_fit = np.linalg.lstsq(design, direct_paid[['net', 'contribution']].fillna(0), rcond=None)[0]
    transform = np.array([[1, 1], [1, 1], [-1, -1], [-1, -1], [0, -1]])
    np.testing.assert_allclose(component_fit @ transform, direct_fit, rtol=1e-9, atol=1e-8)
    print(json.dumps({'status': 'passed', 'rows_each_run': len(first),
                      'prediction_sha256': sha(args.first), 'seed': receipts[0]['seed'],
                      'run_seconds': [r['elapsed_seconds'] for r in receipts],
                      'retention_identical_to_fixed_baseline': True,
                      'cash_accounting_identity': True,
                      'ols_equivalence_before_calibration_and_clipping': True,
                      'pinned_input_hashes_verified': True}, indent=2))


if __name__ == '__main__':
    main()
