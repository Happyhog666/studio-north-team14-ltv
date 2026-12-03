# Cash component experiment

## Hypothesis and implementation

Independently calibrated subscription gross fees, add-on gross revenue, discounts, refunds and variable costs may extrapolate cash economics better than a direct contribution regression. This experiment changes only cash modeling; renewal, premium upgrades, features, regularization, seasonality, age cap and 12-month cash trend horizon are unchanged. This is distinct from Jiale's calendar-versus-acquisition-cohort renewal experiment.

Each of the five cash components receives its own least-squares receipt fit followed by the existing cohort-by-calendar-month Huber calibration (penalty 1000, threshold 10 × sqrt(member count)). Gross fees are plan-specific, including the premium fee. Predicted components are floored at zero per plan; net = max(0, subscription gross + add-on gross − discounts − refunds), and contribution = max(0, net − variable costs). Expected standard/premium counts weight the two plan receipts. Historical refunds enter calibration in their ledger posting month, even when related to an earlier period. CAC and fixed costs are excluded.

Splitting ordinary linear regressions with identical designs is algebraically equivalent to fitting the sum. The new behavior comes from independent robust calibration and component nonnegativity, rather than decomposition alone. This is one prespecified candidate with no window-specific tuning or blend selection; those two effects have not been isolated by ablation.

## Fixed-window comparison

Control: `c392c90b06609a85462ee163e60e0576a59cafb8`. Public course data: `e57bbbec463a40942c7ad6dae4d04f18b0e16ad8` from `longxiutian/customer-economics-lab`. The team README specifies the data commit but omits a repository URL; this public repository contains it, and all eight input hashes, row counts, manifest hash and forecast-grid hash match the contract. Raw training records are truncated at each origin exactly as in the fixed baseline backtest. Forecast keys, exposures and scoring labels are identical. Contribution is summed across channel/need cells within cohort × calendar month before absolute error is taken. WAPE = sum absolute aggregate errors / sum absolute aggregate actuals. Difference = candidate − baseline; positive means worse. Averages are arithmetic means of window WAPEs.

| Training cutoff (inclusive) | Horizon (months) | Baseline WAPE | Candidate WAPE | Difference (pp) |
| --- | ---: | ---: | ---: | ---: |
| 2024-10 | 12 | 6.3033% | 6.0255% | -0.2777 |
| 2024-11 | 12 | 5.4178% | 5.4353% | +0.0175 |
| 2024-12 | 12 | 5.1591% | 5.1549% | -0.0042 |
| **Average** | **12** | **5.6267%** | **5.5386%** | **-0.0882** |
| 2024-10 | 6 | 4.6892% | 4.5480% | -0.1412 |
| 2024-11 | 6 | 5.1759% | 5.1995% | +0.0236 |
| 2024-12 | 6 | 4.6374% | 4.6206% | -0.0169 |
| 2025-01 | 6 | 5.5006% | 5.4323% | -0.0683 |
| 2025-02 | 6 | 6.0629% | 6.0517% | -0.0112 |
| 2025-03 | 6 | 4.0352% | 4.0548% | +0.0195 |
| 2025-04 | 6 | 5.7846% | 5.9620% | +0.1774 |
| 2025-05 | 6 | 5.1601% | 5.3173% | +0.1572 |
| 2025-06 | 6 | 3.2251% | 3.2352% | +0.0101 |
| **Average** | **6** | **4.9190%** | **4.9357%** | **+0.0167** |

Annual mean improves by 0.0882 pp (about 1.57% relative WAPE reduction), with 2/3 annual windows improving. Six-month mean worsens by 0.0167 pp, with 4/9 windows improving. Regressions are 2024-11 (12 months), and 2024-11, 2025-03, 2025-04, 2025-05, 2025-06 (6 months). The largest regression is April 2025, +0.1774 pp. Annual improvement is concentrated in October 2024 (−0.2777 pp); the longest-history annual window is effectively tied (−0.0042 pp).

Give full-year results primary weight because the contest predicts a year. As a descriptive summary, 2/3 weight on the annual mean and 1/3 on the six-month mean gives baseline 5.3908% versus candidate 5.3376% (−0.0532 pp). This is not an official competition score or independent statistical test. The overlapping windows, short training history and concentrated gain do not establish robust superiority on 2026. Keep this as a review candidate rather than an automatic promotion of main. The experiment does not establish that a future profit shift will be driven by add-ons or discounts.

## Validation and reproducibility

The fixed baseline was run first and rerun from its separate detached worktree after the pipeline change; both fixed-horizon logs were byte-identical. The candidate backtest also evaluates the unchanged direct-cash control. All 12 control WAPEs reproduce the fixed baseline logs at their printed precision.

Two independent CLI runs with seed `20261116` each pass the submission validator on all 1,152 rows (24 cohorts, 96 cells, 288 cohort-month score points). Keys/exposures, finiteness, nonnegativity, retention limits and monotonicity, zero-member receipts, and contribution ≤ net revenue are checked. The forecast CSVs are byte-identical, SHA-256 `c12a09680e89cb387d75b521b626308a5e2e2e329b9a7a3d1d20ea67ffc71a28`. Retention predictions exactly equal the fixed baseline. The audit verifies source/input hashes, component accounting identities at receipt and cohort-month grains, and linear-fit equivalence before robust calibration and flooring. The method is deterministic and does not consume the seed. Python 3.12.16 with the frozen lockfile was used; initial CLI forecasts took approximately 0.45–0.51 seconds each on this environment.

Only source, validation code and aggregate experiment documentation belong in the PR. Raw data, forecast files, execution receipts, credentials and personal reports stay outside version control. Public open-PR check returned none on 2026-12-02. Main remains at the fixed baseline.

## Reproduction commands

```bash
# From the team checkout; keep the public course checkout outside this repository.
git clone https://github.com/longxiutian/customer-economics-lab.git ../course-data
git -C ../course-data checkout e57bbbec463a40942c7ad6dae4d04f18b0e16ad8
uv sync --frozen
export OPENBLAS_NUM_THREADS=1

# Independent fixed-commit baseline, before evaluating the candidate.
git worktree add --detach ../baseline c392c90b06609a85462ee163e60e0576a59cafb8
(cd ../baseline && uv sync --frozen && uv run --frozen python backtest.py ../course-data --fixed-twelve && uv run --frozen python backtest.py ../course-data --fixed-six)
(cd ../baseline && uv run --frozen python main.py --data-dir ../course-data/data --prediction-grid prediction_grid.csv --output outputs/baseline-forecast.csv --seed 20261116)

# Candidate and identical direct-cash control in each historical window.
uv run --frozen python backtest.py ../course-data --fixed-twelve --comparison-output outputs/comparison-twelve.csv
uv run --frozen python backtest.py ../course-data --fixed-six --comparison-output outputs/comparison-six.csv
uv run --frozen python main.py --data-dir ../course-data/data --prediction-grid prediction_grid.csv --output outputs/components-1.csv --seed 20261116
uv run --frozen python main.py --data-dir ../course-data/data --prediction-grid prediction_grid.csv --output outputs/components-2.csv --seed 20261116
uv run --frozen python verify_experiment.py ../course-data outputs/components-1.csv outputs/components-2.csv ../baseline/outputs/baseline-forecast.csv
```
Use fresh output paths when repeating forecast commands; the entry point preserves existing files.
