# Team 14 · Studio North LTV bakeoff

> Experimental branch: `main.py` runs the half-slope renewal-tail candidate. The original model description below documents the fixed team baseline; see the mature-member experiment section for this branch's changes, complete comparison and recommendation.

Studio North's management report uses contribution and acquisition cost to guide spending. This entry forecasts the **remaining contribution in January–December 2026** from the existing 24 cohorts. The report's first-twelve-receipts LTV measures a different window. We forecast three values for each of the official 1,152 rows and do not deduct historical CAC from future contribution.

## Model

The forecast starts from actual standard and premium subscribers in each cell. A ridge-regularized logistic model estimates renewal probability from prior plan, tenure, renewal calendar month, channel and customer need. It uses separate adjustments for the first two renewals and a change in the log-tenure slope after month six. Standard members who renew can upgrade at historical rates by need and first versus later renewal. No premium-to-standard transitions were observed, so premium remains absorbing conditional on renewal.

Separate receipt regressions estimate net revenue and contribution per paid cycle. They use current plan, tenure, channel, need, a calendar trend and one annual sine/cosine pair. After the individual fit, coefficients are calibrated against cash posted at the acquisition-cohort × calendar-month grain used for scoring. This calibration uses membership-count weights and Huber loss, with a ridge penalty toward the individual fit. Refunds and variable costs are included through each cutoff, and the calibration assigns them to the ledger month.

The renewal model gets one annual sine/cosine pair, with 100 times the regularization of ordinary renewal coefficients because only two annual cycles are observed. Tenure effects are held at age 24 beyond that age. The linear calendar trend in renewal moves at most six months past the origin. The cash trend is projected for the full 12 forecast months, and seasonal terms repeat annually.

## Historical validation

| Training through | Forecast horizon | Original age bands | Previous seasonal model | Cohort-month cash calibration |
| --- | ---: | ---: | ---: | ---: |
| December 2024 | 12 months | 24.823% | 5.270% | 5.159% |
| March 2025 | 9 months | 23.312% | 5.088% | 4.830% |
| June 2025 | 6 months | 20.627% | 3.234% | 3.225% |
| July 2025 | 5 months | 19.630% | 3.618% | 3.617% |
| August 2025 | 4 months | 17.934% | 3.268% | 3.257% |
| September 2025 | 3 months | 17.682% | 2.726% | 2.668% |
| October 2025 | 2 months | 15.014% | 2.151% | 2.124% |
| November 2025 | 1 month | 13.768% | 2.051% | 2.028% |

The metric is contribution WAPE after summing cells within acquisition cohort and calendar month. Only cohorts known at each origin enter its validation grid. The 12-month fold matches the contest horizon, though its oldest training cohort has only 12 observed receipts. The other folds test more mature cohorts over shorter horizons. The folds overlap and informed model selection. They do not measure performance on the private 2026 holdout.

We also evaluate three overlapping full-year forecasts with training ending in October, November and December 2024. The selected model scores 6.303%, 5.418% and 5.159%. Using acquisition-cohort trend for renewal and keeping the same seasonal cash calibration scores 5.200%, 5.424% and 5.199%. The alternative helps the shortest-training window, while the calendar model does better on the longest-history annual fold and the October–December 2025 comparison. Retain both approaches in backtesting to make that trade-off visible.

The new calibration and cash horizon improve eight of eight rolling origins and six of nine fixed six-month windows, with mean WAPE in the fixed windows moving from 4.931% to 4.919%. Results are mixed on disjoint quarters, with improvements in Q2 and Q4 and small increases in Q1 and Q3. For age 13+ the new model also improves two of the four quarters. Holding the calibrated cash trend at six months gives 5.262% WAPE on the 12-month fold. Extending it to nine months gives 5.212%, and twelve months gives 5.159%. The longer trend remains an extrapolation.

For October–December 2025, the released hierarchical shifted-Beta-Geometric plus Gamma historical forecast has **6.604% contribution WAPE** after reconstructing contribution from its published gross forecasts. We use the same age- and segment-specific observed contribution-to-gross ratios, with pooled renewal-age fallback, as the release's 2026 baseline conversion. Both methods score on the same 252 rows before aggregation. The selected model has **2.668%** on that comparison. The 2026 instructor benchmark remains unchanged.

## Run

Use the public observed data at commit `e57bbbec463a40942c7ad6dae4d04f18b0e16ad8` and Python 3.12.

```text
uv sync --frozen
uv run --frozen python main.py --data-dir /path/to/released/data --prediction-grid prediction_grid.csv --output outputs/predictions.csv --seed 20261116
uv run --frozen python backtest.py /path/to/pinned/customer-economics-lab
uv run --frozen python backtest.py /path/to/pinned/customer-economics-lab --fixed-six
uv run --frozen python backtest.py /path/to/pinned/customer-economics-lab --fixed-twelve
```

The entry reads the eight supplied tables, requires no runtime network access, and writes a hash and timing receipt next to the forecast. The backtest uses the release's historical cohort aggregates to obtain origin exposures and scoring labels. It trains each candidate using the raw records truncated to its origin.

## Team review

Try model changes on a branch or fork, then open a pull request with the model assumption, the 12-month and fixed-six comparison against the current entry, and the result of a forecast validation. Keep personal reports, credentials and local outputs outside commits. The entry points for review are `plan_model.py` for model mechanics, `main.py` for the contest interface, and `backtest.py` for scoring.

## Experiment: mature-member renewal extrapolation

Hypothesis: members who remain beyond observed tenure may continue becoming more likely to renew. Compare a flat tail with a conservatively continuing tenure trend, without changing calendar/cohort terms, cash fitting, upgrades, or scoring. This experiment is separate from Jiale's calendar-versus-acquisition-cohort work.

Fixed team baseline: `c392c90b06609a85462ee163e60e0576a59cafb8`. Public course data: `https://github.com/longxiutian/customer-economics-lab` at `e57bbbec463a40942c7ad6dae4d04f18b0e16ad8`. The data manifest, eight CSV hashes, and prediction grid hash were verified. No open team PRs were returned by the GitHub API at the initial inspection on 2026-12-02.

The candidate keeps the fitted renewal curve through the maximum observed renewal age A. Beyond A, replace log(age) in tenure features by log(A) + 0.5 * log(age/A). Thus the log-odds tenure slope is halved, with no forced sign. The diagnostic flat alternative uses weight 0. The fixed baseline uses log(min(age,24)); it continues the full fitted slope until age 24. Only renewal tenure features change; annual seasonality and the six-month calendar-trend cap remain unchanged. The main entry point on this experimental branch runs the half-slope candidate.

### Standard chronological comparisons

WAPE is computed after summing channel/need cells within acquisition cohort × calendar month, exactly matching the course implementation. Difference = candidate minus baseline; positive values are worse. These are unrounded-score calculations displayed to four decimal places.

| Training cutoff | Forecast horizon | Baseline WAPE | Candidate WAPE | Difference (pp) |
| --- | ---: | ---: | ---: | ---: |
| 2024-10 | 12 months | 6.3033% | 5.7728% | -0.5304 |
| 2024-11 | 12 months | 5.4178% | 5.1734% | -0.2444 |
| 2024-12 | 12 months | 5.1591% | 5.2041% | +0.0450 |
| **Mean: 12 months** | **3 windows** | **5.6267%** | **5.3834%** | **-0.2433** |
| 2024-10 | 6 months | 4.6892% | 4.5777% | -0.1116 |
| 2024-11 | 6 months | 5.1759% | 5.0861% | -0.0898 |
| 2024-12 | 6 months | 4.6374% | 4.6268% | -0.0106 |
| 2025-01 | 6 months | 5.5006% | 5.4669% | -0.0337 |
| 2025-02 | 6 months | 6.0629% | 6.0683% | +0.0054 |
| 2025-03 | 6 months | 4.0352% | 4.0655% | +0.0303 |
| 2025-04 | 6 months | 5.7846% | 5.8137% | +0.0290 |
| 2025-05 | 6 months | 5.1601% | 5.1814% | +0.0212 |
| 2025-06 | 6 months | 3.2251% | 3.2314% | +0.0063 |
| **Mean: 6 months** | **9 windows** | **4.9190%** | **4.9020%** | **-0.0170** |

Worsened windows: December 2024 at 12 months; February, March, April, May and June 2025 at 6 months. The candidate improves 2/3 full-year windows but only 4/9 six-month windows. Give the annual folds priority: their average improves by 0.2433 pp, but the most mature annual training window gets worse. As a descriptive 2:1 horizon-level weighting (not an official contest score), (2 × mean 12-month WAPE + mean 6-month WAPE)/3 changes from 5.3908% to 5.2230% (-0.1679 pp). This weights the horizon means rather than letting nine short windows dominate.

The flat control scores 5.2148% on the annual mean and 4.8853% on the six-month mean. It beats the slow candidate overall, yet underperforms in the mature-tail stress tests below. Do not infer that a flat tail is better for mature members from an overall score dominated by younger ages and early origins.

### Age-censoring diagnostic

At each origin, first truncate transactions and renewal outcomes chronologically. Then remove renewal-fitting records above age 12 or 18. Do not reset acquired dates or survivor counts. Cash, upgrade estimates and origin plan counts remain based on all observed records at that origin so this is specifically a renewal-component stress test, not a claim that every component was blind to older history. All three alternatives within each stress fold use exactly the same masked renewal fit. The baseline column below means baseline-shaped extrapolation fitted on this masked sample, not the unmasked official baseline above.

Only origins with training observations above the mask qualify. Full-year fixed-window training ages top out at 9, 10 and 11, so those windows cannot directly test a 12/18-month mask. The oldest released age is 23; testing an 18-month mask over a full subsequent year is not possible with this history.

| Training cutoff | Horizon | Renewal fit maximum age | Baseline tail contribution WAPE | Flat tail WAPE | Slow tail WAPE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2025-03 | 6 months | 12 | 4.0937% | 4.6869% | 4.3642% |
| 2025-06 | 6 months | 12 | 3.6625% | 4.1665% | 3.8343% |
| 2025-09 | 3 months | 12 | 3.3971% | 3.9570% | 3.6638% |
| 2025-09 | 3 months | 18 | 4.4876% | 4.6129% | 4.5495% |

Tail scores restrict the forecast to age > mask and still aggregate by acquisition cohort × calendar month before absolute error. In all four settings: baseline-shaped full-slope continuation beats half-slope continuation, which beats flat continuation, on both mature contribution WAPE and mature retention cell WAPE. Average conditional renewal rates are underpredicted by all three. For the September 2025 origin with age-18 masking, observed renewal is 98.1261%, versus 97.0095% flat, 97.0893% slow and 97.1665% baseline-shaped. These one-step rate diagnostics condition on realized prior plan states; the contribution/retention scores use recursive forecasts from the origin. They must not be confused with the same estimand.

Interpretation: this is suggestive evidence against flattening the mature tenure effect too early. It does not establish the unobserved age-24–35 shape, prove a causal effect of tenure, or justify a universal upward adjustment. Survivors can differ from new members. The overlapping windows and small older-member samples are not independent experiments or a private-holdout estimate. The flat control and stress diagnostic were evaluated alongside the predeclared half-slope candidate; no parameter sweep selected the best weight.

### Final forecast and recommendation

The fixed baseline assigns 14.6153% of 2026 contribution to age >=24, consistent with the user's approximate 14.5% figure (strict age >24 is 11.9737%). Baseline total contribution is $1,068,872.26; candidate is $1,069,048.75. These are forecasts, not observed 2026 outcomes. The small total change illustrates why early-origin aggregate gains should not be presented as a large improvement to the final mature tail.

Recommendation: retain this as an experimental PR for review; do not replace main on this evidence alone. The targeted mature-tail diagnostic favors the existing full slope, while the candidate's aggregate gains come mainly from short-history origins. A future experiment could separate short-history regularization from mature-tail extrapolation, without claiming that it has been tested here.

### Validation

The unmodified fixed baseline was run first and rerun after changing the candidate. Both original log pairs match byte for byte. `verify_experiment.py` verifies the baseline source snapshot against Git objects at the fixed SHA, compares its forecasts element-for-element with the baseline mode in the changed pipeline for all 12 windows, and checks both baseline and candidate scores against the public course scorer. All passed.

Both independent candidate CLI runs used seed 20261116 and produced byte-identical 1,152-row forecasts. Both passed the team's validator and the instructor's `validate_predictions`: exact keys/exposures, finite nonnegative values, monotone retained counts, survivor bounds, zero-count receipts, and contribution <= net revenue. Prediction SHA-256: `1ad1abb76ef43e188ca1b0de9e84d7a291402f1d031bced405c0db337ef2b2af`. Python 3.12.0; frozen dependencies unchanged (NumPy 2.5.4, pandas 2.3.3). No runtime network or fitted artifacts. Detailed logs, predictions and receipts stay outside the Git repository; no raw data, personal reports or credentials are committed.

### Reproduction

```sh
# Run inside the experiment branch, using Python 3.12 and uv.
# Use new sibling directories so forecasts and source snapshots are preserved.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
BASE=c392c90b06609a85462ee163e60e0576a59cafb8
DATA=e57bbbec463a40942c7ad6dae4d04f18b0e16ad8
git clone https://github.com/longxiutian/customer-economics-lab.git ../customer-economics-lab
git -C ../customer-economics-lab checkout --detach "$DATA"
mkdir ../baseline ../runs
git archive "$BASE" | tar -x -C ../baseline
uv sync --frozen
# Unmodified fixed baseline, before candidate scoring.
(cd ../baseline && uv sync --frozen && uv run --frozen python backtest.py ../customer-economics-lab --fixed-twelve > ../runs/baseline-twelve.log && uv run --frozen python backtest.py ../customer-economics-lab --fixed-six > ../runs/baseline-six.log)
uv run --frozen python backtest.py ../customer-economics-lab --fixed-twelve --results ../runs/candidate-twelve.json > ../runs/candidate-twelve.log
uv run --frozen python backtest.py ../customer-economics-lab --fixed-six --results ../runs/candidate-six.json > ../runs/candidate-six.log
uv run --frozen python tail_diagnostic.py ../customer-economics-lab --output ../runs/tail-diagnostic.json > ../runs/tail-diagnostic.log
# Recheck the fixed baseline after the candidate pipeline change.
(cd ../baseline && uv run --frozen python backtest.py ../customer-economics-lab --fixed-twelve > ../runs/baseline-rerun-twelve.log && uv run --frozen python backtest.py ../customer-economics-lab --fixed-six > ../runs/baseline-rerun-six.log && uv run --frozen python main.py --data-dir ../customer-economics-lab/data --prediction-grid prediction_grid.csv --output ../runs/baseline-2026.csv --seed 20261116)
uv run --frozen python main.py --data-dir ../customer-economics-lab/data --prediction-grid prediction_grid.csv --output ../runs/candidate-run1.csv --seed 20261116
uv run --frozen python main.py --data-dir ../customer-economics-lab/data --prediction-grid prediction_grid.csv --output ../runs/candidate-run2.csv --seed 20261116
uv run --frozen python verify_experiment.py ../customer-economics-lab --baseline-dir ../baseline --runs ../runs --output ../runs/verification.json
```
