## Stronger annual tail from forecast month eight

From forecast month eight, the entry strengthens its existing annual-tail
adjustment at projected ages below 19. It also strengthens the settled
retention correction for these later leads. The underlying historical
replays keep the unstrengthened specification. The change improved six of
ten historical windows, left three unchanged, and worsened one. The original
three 12-month windows averaged 5.0219% contribution WAPE versus 5.0460%
previously. The eight- and nine-month windows improved to 6.6443% and 4.4389%.
Ages 19+ were unchanged on these historical windows. The long windows
overlap, and the private 2026 score remains unknown.

## Settled retention calibration for months seven through twelve

The same historical replays now also estimate signed retained-member bias by
cohort age at the forecast origin and forecast lead. Nearby leads within two months
contribute at half weight per month of distance. At least three
settled calendar months are needed. Half the shrunk bias is applied, capped
at 2.5% in either direction. The model enforces non-increasing expected
retention for every cell and uses that retained-count change to scale the
existing per-member economics. All fitting uses the released inputs.

| Historical forecast | Prior entry WAPE | Retention-calibrated WAPE |
|---|---:|---:|
| 9 months from April 2025 | 4.5906% | 4.5677% |
| 8 months from May 2025 | 6.9194% | 6.7348% |
| 7 months from June 2025 | 5.5266% | 5.5176% |

Pooling nearby forecast leads reduced the separate nine-month replay from
4.5677% to 4.4715% and the seven-month replay from 5.5176% to 5.4897%.
The other eight tested windows were unchanged relative to the exact-lead
calibration, including all four 12-month windows. Ages 19+ improved in the
seven-month window and were unchanged in the other windows.

The other seven raw-input replay windows were unchanged. All four
12-month windows had too little settled evidence to enable this calibration.
The full release supports calibration, but its private outcomes are unknown.
Reproduce the comparison with
`uv run --frozen python late_retention_backtest.py /path/to/pinned/customer-economics-lab scores.csv`.

## Calibration from settled long-horizon forecasts

Starting in forecast month seven, the model uses completed chronological
replays to estimate recent contribution bias by projected tenure and forecast
lead. It reconstructs realized contribution from the released transaction
ledger and applies half the estimated bias, capped at 1.5% in either direction.
The fit uses only receipts settled by the forecast cutoff and requires
observations in at least three calendar months for an eligible group.

| Historical forecast | Prior entry WAPE | Calibrated WAPE |
|---|---:|---:|
| 9 months from April 2025 | 4.6337% | 4.5906% |
| 8 months from May 2025 | 7.1150% | 6.9194% |
| 7 months from June 2025 | 5.6575% | 5.5266% |

Seven other evaluated origins were unchanged, including four 12-month
windows that lacked enough settled replays. These are overlapping historical
windows and do not establish the private 2026 score.

Reproduce the historical comparison with
`uv run --frozen python late_cash_backtest.py /path/to/pinned/customer-economics-lab calibration-scores.csv`.

## Annual forecast adjustment

The entry fits a pooled shifted Beta-Geometric survival curve using only
observed renewal decisions. After forecast month six, it blends 25% of the
alternative curve, anchored to the existing forecast's retained count and
recent renewal rate. It also restores part of the existing long-term receipts
trend. Both adjustments skip cohorts with no completed tenure and fade at
older starting and projected ages.

| Historical forecast | Prior entry WAPE | Annual adjustment WAPE |
|---|---:|---:|
| 12 months from November 2024 | 4.8300% | 4.8096% |
| 12 months from December 2024 | 5.3739% | 5.2751% |
| 12 months from January 2025 | 5.1676% | 5.0533% |
| 11 months from February 2025 | 5.1556% | 5.1318% |
| 9 months from April 2025 | 4.7598% | 4.6337% |

The full-year windows overlap and have shorter training histories than the
2026 forecast. The adjustment leaves predictions through month six unchanged.
The competition entry fits directly from the eight released inputs.

# Team 14 · Studio North LTV bakeoff

This branch is Team 14's final competition entry. It forecasts the remaining
January–December 2026 contribution from the 24 observed acquisition cohorts.
The default command in the [Run section](#run) fits the final model from
the eight released tables. Older sections preserve the team's validation history.

## Mature payment weight

The competition entry raises the maximum blend weight for mature-member
cash from 50% to 75%. The blend still applies only from age 19, to the
first three forecast months, and fades beyond the observed paid ages.
It preserves submitted retention counts.

| Contribution WAPE | Previous entry | Higher mature weight |
| --- | ---: | ---: |
| Fourth quarter of 2025 | 2.396924% | 2.384261% |
| Same quarter, ages 19 and above | 4.248186% | 4.112171% |
| Six 6-month windows | 4.830737% | 4.830827% |
| Three 9-month windows | 5.170942% | 5.170942% |

Seven overlapping long-history windows improved, two worsened, and
17 were unchanged. The fourth-quarter results informed model selection.
The official validator accepted all 1,152 rows. Two offline runs with
seed 20261116 took 28.78 seconds each and produced the same SHA-256
`1fedfb29cdefba9b04bfd48047fce3705c922ccaf8c17dced5c53eee37e2fa2c`.
This refinement changed 80 cash rows.
Reproduce the [weight comparison](validation/mature_weight_scores.csv)
with `uv run --frozen python rolling_calibration_backtest.py /path/to/pinned/customer-economics-lab mature-weight-scores.csv --mature-weight`.

## Cohort retention and age-matched cash

The competition entry uses two small cohort-level refinements. In leads
one through three, it blends in a weighted retention estimate for middle
tenures using the cohort's observed retention, plan mix and cash history.
The weight fades at age 19 and is capped at 25%. In leads four through six,
it compares young cohorts with historically observed peers of the same
age, weighting peers by recency, renewal loss and premium share. It uses
their changes in cash per retained member to adjust near-term receipts.
Both refinements use only settled observations at the forecast origin
and preserve the submitted retained counts.

| Contribution WAPE | Previous entry | Cohort cash |
| --- | ---: | ---: |
| Fourth quarter of 2025 | 2.401815% | 2.396924% |
| Same quarter, ages 13–18 | 2.291154% | 2.271773% |
| Same quarter, ages 19 and above | 4.248186% | 4.248186% |
| Six 6-month windows, Jan–Jun 2025 origins | 4.842121% | 4.830737% |
| Three 9-month windows, Jan–Mar 2025 origins | 5.177662% | 5.170942% |

The fourth-quarter window informed selection. Among 26 overlapping windows,
15 improved, nine worsened, and two were unchanged. The private 2026 score is
unknown.

The official validator accepted all 1,152 rows. Two offline runs took 58.33
and 34.25 seconds with seed 20261116 and produced the same SHA-256
`b69f7f226e39abde55d1a5dafb0dada6857e711d1dfff126fb4a65c1c6aff072`.
The refinement changed 192 cash rows and preserved all age-19+ rows.

Reproduce the [cohort cash comparison](validation/cohort_cash_scores.csv)
with `uv run --frozen python rolling_calibration_backtest.py /path/to/pinned/customer-economics-lab cohort-cash-scores.csv --cohort-cash`.

## Mature member cash

For forecast ages 19 and above, the first three forecast months can draw
on the direct model of settled member payments. Its weight grows from
zero at cutoff tenure 14 to one half at tenure 18. The weight fades over
the three ages beyond the oldest paid age observed at the cutoff.

| Contribution WAPE | Previous entry | Mature cash |
| --- | ---: | ---: |
| Fourth quarter of 2025 | 2.427141% | 2.401815% |
| Same quarter, ages 19 and above | 4.520217% | 4.248186% |
| Six 6-month windows, Jan–Jun 2025 origins | 4.841940% | 4.842121% |
| Three 9-month windows, Jan–Mar 2025 origins | 5.177662% | 5.177662% |

Of 26 overlapping long-history windows, seven improved, two worsened,
and 17 were unchanged. The entry preserves expected membership counts and
all forecasts below age 19. The private 2026 score is unknown.

The official validator accepted all 1,152 rows. Two offline runs took
30.61 and 28.30 seconds with seed 20261116 and produced the same
SHA-256 `6ae6eff1f8db8017eb2169cbfec8650a6c43543852182c4b0203c9ee6f400f50`.
The refinement changed 80 cash rows.

Reproduce the [mature cash comparison](validation/mature_cash_scores.csv)
with `uv run --frozen python rolling_calibration_backtest.py /path/to/pinned/customer-economics-lab mature-cash-scores.csv --mature-cash`.

## Recent renewals for young cohorts

The entry compares each cohort's completed renewals to fitted renewal
probabilities. It pools evidence within acquisition cohorts, weighting
observations with a four-month decay and shrinking the correction toward
zero. The forecast blends calendar and acquisition-time fits and applies
half the resulting correction to the near-term cash estimate. The weight
fades to zero at lead month six or tenure ten, and ramps up from 13 to 19
observed months. The adjustment preserves all retained-count predictions.

| Contribution WAPE | Member cash | With young-cohort renewals |
| --- | ---: | ---: |
| Fourth quarter of 2025 | 2.443986% | 2.427141% |
| Six 6-month windows, Jan–Jun 2025 origins | 4.859853% | 4.841940% |
| Three 9-month windows, Jan–Mar 2025 origins | 5.171556% | 5.177662% |
| Fourth quarter of 2025, ages 19+ | 4.520217% | 4.520217% |

Of the 26 overlapping long-history windows, 11 improved, 11 worsened, and
four were unchanged. The largest regression was 0.170 percentage points in
the August 2025 three-month window. The private 2026 score is unknown.

Two offline runs with the locked dependencies and seed 20261116 took
27.08 and 27.27 seconds and produced an identical SHA-256:
`56bd61d8efe791fb638b0e0673b46fa22ac4f02fd66913c1debafe3b192ca162`.
The course validator accepted all 1,152 rows. This update changed 120
rows of cash forecasts and preserved the 972 rows at ages 10 and above.

Reproduce the [young-cohort comparison](validation/young_cohort_renewal_scores.csv)
with `uv run --frozen python rolling_calibration_backtest.py /path/to/pinned/customer-economics-lab young-cohort-scores.csv --young-renewals`.

## Member payment history

The entry blends in a direct cash forecast for the first three forecast
months at ages 12–18. The direct forecast learns from active members'
settled payments, add-ons, refunds, and recent plan changes. The monetary
targets are posted net revenue and contribution, including zero receipts
when a member has no posted cash in the target month. The fit begins with
individual least squares and calibrates those estimates with a robust
loss at cohort-month level.

The blend grows from zero to its full tenure-specific weight as the
number of distinct historical cohorts observed at the forecast age
rises from five to eight. The maximum blend weight is 50%. The model
fits only to outcomes at or before each cutoff.

| Contribution WAPE | Mid-tenure survival | With payment history |
| --- | ---: | ---: |
| Fourth quarter of 2025 | 2.464868% | 2.443986% |
| Six 6-month windows, Jan–Jun 2025 origins | 4.859843% | 4.859853% |
| Three 9-month windows, Jan–Mar 2025 origins | 5.171556% | 5.171556% |

Among the 26 overlapping long-history windows, 3 improved, 6 worsened,
and 17 were unchanged. The improvement is concentrated in the later
origins that supply more age-matched history. All expected membership
counts and age-19+ forecasts are unchanged. The private 2026 score is unknown.

The course command-line validator accepted all 1,152 rows. Two offline runs
with the frozen lockfile and seed 20261116 took 35.42 and 31.80 seconds and
produced identical predictions. The refinement adjusted 84 cash forecasts.
The forecast SHA-256 is
`63cfbb6c56249b542d9d8f9adfd52ab337ee12e291e8da912df86699c39b8553`.

Reproduce the [member payment comparison](validation/member_cash_scores.csv)
with `uv run --frozen python rolling_calibration_backtest.py /path/to/pinned/customer-economics-lab member-cash-scores.csv --member-cash`.

## Mid-tenure survival refinement

The entry also estimates survival directly for horizons of one, two, and
three months from each observed active member's tenure, plan, acquisition
channel, stated need and calendar month. Each fit uses fully settled
membership outcomes. The model sums survival probabilities within each
forecast cell and uses the resulting ratio to adjust cash for forecast ages
11–18 in the first three months. The adjustment leaves expected retained
counts and all three forecasts at ages 19 and above unchanged.

We compared daily activity, purchases and recent cohort health as additional
inputs. The direct survival model using established member and calendar
fields performed better than those variants on the fourth-quarter primary
metric. The refinement improves 11 of the 26 overlapping long-history
windows and lowers mean window WAPE by 0.003 percentage points. The private
2026 score is unknown.

| Contribution WAPE | Rolling calibration | Mid-tenure survival |
| --- | ---: | ---: |
| Fourth quarter of 2025 | 2.496873% | 2.464868% |
| Same quarter, ages 13–18 | 2.454% | 2.331% |
| Same quarter, ages 19+ | 4.520% | 4.520% |
| Six 6-month windows, Jan–Jun 2025 origins | 4.866% | 4.860% |
| Three 9-month windows, Jan–Mar 2025 origins | 5.194% | 5.172% |

Two offline forecasts using the frozen lockfile and seed 20261116 took 26.78
and 27.81 seconds and produced the same SHA-256:
`e0c446afe987e4d89d92c8fd2759469fdef3cd9e6fac70dc4865cce19df608e8`.
The course command-line validator accepted all 1,152 rows. The new cash
calibration changed 96 rows and kept all 552 rows at ages 19 and above intact.

Reproduce the [mid-tenure comparison](validation/mid_tenure_survival_scores.csv)
with `uv run --frozen python rolling_calibration_backtest.py /path/to/pinned/customer-economics-lab mid-tenure-scores.csv --mid-tenure`.

## Rolling retention and receipt calibration

The competition entry estimates whether earlier forecasts systematically missed
retention in three age groups (1–6, 7–12, and 13–18 months). At each cutoff, it
replays the earlier entry's forecasts for leads 1–3 and uses only outcomes
that have arrived within the last six observed months. The estimate for each
group is the predicted-membership-weighted median of actual over predicted
retention, with at least three observed months and 15 cohort-month forecasts.
The correction is capped at 4% in either direction and fades to zero by lead
month 6 and age 19.

This correction scales cash per forecast retained member. The final retention
counts are the same as in the previous entry. The cash forecast also borrows
the difference from a fully calibrated Huber fit with a cash penalty of 200.
The cash adjustment starts after 12 observed months and fades to zero by age 19.
Replays and calibrations use the submitted history tables. Forecast outcomes
after the current cutoff are excluded from the predictor.

| Contribution WAPE | Previous entry | Rolling calibration |
| --- | ---: | ---: |
| Fourth quarter of 2025 | 2.672743% | 2.496873% |
| Fourth quarter of 2025, ages 13–18 | 2.827% | 2.454% |
| Fourth quarter of 2025, ages 19+ | 4.520% | 4.520% |
| Six 6-month windows, Jan–Jun 2025 origins | 4.764% | 4.866% |
| Three 9-month windows, Jan–Mar 2025 origins | 5.276% | 5.194% |
| January 2025 cutoff, next 11 months, ages 13+ | 5.644% | 5.628% |

The fourth-quarter comparison guided selection. These overlapping
historical windows indicate a trade-off between the six- and nine-month
averages. The private 2026 score is unknown.

Two offline runs with the frozen lockfile and seed 20261116 produced
byte-identical predictions in 27.41 and 27.50 seconds. The course
command-line validator accepted all 1,152 rows. All expected retained
counts and all 552 rows with age 19 or higher match the predecessor.
The forecast SHA-256 is
`8d2eeea131f275d5128459c8693164fa67b80d5068bbab4ce43349c756a86020`.

Reproduce the [rolling calibration comparison](validation/rolling_calibration_scores.csv)
with `uv run --frozen python rolling_calibration_backtest.py /path/to/pinned/customer-economics-lab rolling-scores.csv`.

## December 4 competition refinement

The entry applies two small adjustments with more than 12 observed months.
For members below forecast age 13, it adds up to 25% of the difference
between the stronger and original renewal seasonality forecasts. It keeps
that weight through lead month 3 and tapers it to zero at lead month 6.
For forecast ages 9–18 it also blends in the team baseline's cash per
retained member, using the main forecast's membership count. The cash
weight peaks at 25% from age 13 through 16. Both adjustments preserve all
three predictions at ages 19 and above.

| Contribution WAPE | Previous entry | Refined entry |
| --- | ---: | ---: |
| Fourth quarter of 2025 | 2.690% | 2.673% |
| Six 6-month windows, Jan–Jun 2025 origins | 4.798% | 4.764% |
| Three 9-month windows, Jan–Mar 2025 origins | 5.330% | 5.276% |
| January 2025 cutoff, next 11 months, all ages | 5.345% | 5.270% |
| Same window, ages 13–18 | 5.458% | 5.405% |
| Same window, ages 13+ | 5.687% | 5.644% |
| Same window, ages 19+ | 6.708% | 6.708% |
| Three 12-month windows, 2024 origins | 5.124% | 5.124% |

Overall WAPE fell in 18 of the 26 overlapping long-history windows.
The worst regression was April's three-month window, up 0.072 percentage
points. Historical windows guided the selection. The 2026 forecast changed
576 rows, and all 552 rows at age 19 or above match the previous forecast.

Two offline locked-environment forecasts using seed 20261116 were
byte-identical and took 4.08 and 4.22 seconds for fitting and prediction.
All 1,152 rows passed the course command-line validator. The forecast
SHA-256 is `d7232ee25eac6a677382ecdc28ff5642606b25e4400715d933bfd1646e250e3f`.
Reproduce the [refinement comparison](validation/competition_refinement_scores.csv)
with `uv run --frozen python competition_refinement_backtest.py /path/to/pinned/customer-economics-lab refinement-scores.csv`.

## Original competition entry

- **Jiale's renewal model** starts from the observed standard and premium members,
  fits regularized renewal by tenure, plan, calendar month and acquisition cohort,
  and carries the paid-plan mix forward. The recent acquisition-cohort correction
  acts directly on the next three renewal probabilities. The flexible-tenure
  adjustment tapers to zero by forecast age 19.
- **Yun-Hao's tail experiment** motivates holding the tenure effect flat after
  the last observed renewal age when training spans fewer than 12 months.
  With more history we retain the longer-history curve. The original half-slope
  proposal and flat diagnostic both appear in the comparison.
  [Yun-Hao's PR](https://github.com/Happyhog666/studio-north-team14-ltv/pull/1)
- **Final cash calibration** adds half of the estimated recent cohort-level cash
  residual to the net revenue and contribution forecasts for newer acquisition
  cohorts. The adjustment is fitted from paid renewal cycles, uses a six-month
  decay time scale and a shrinkage weight of 100, and tapers with both age at the
  cutoff and forecast age. Its weight reaches zero at seven months of age at the
  cutoff or 19 months of forecast age. It applies with more than 12 training months.
- **Yining's cash experiment** fits subscription gross, add-ons, discounts,
  refunds and variable costs separately. It improves the three annual windows
  over the fixed team baseline. Blending a quarter of its per-member cash
  difference into the final forecast improves January overall WAPE from
  5.345% to 5.335%, while age 13–18 WAPE rises from 5.458% to 5.466% and the
  six-month overall mean rises from 4.798% to 4.806%. The original entry uses the
  direct cash calibration. [Yining's PR](https://github.com/Happyhog666/studio-north-team14-ltv/pull/2)

| Contribution WAPE | Team baseline | Yun-Hao half-slope | Yining cash components | Previous Jiale | Original entry |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three 12-month windows, 2024 origins | 5.627% | 5.383% | 5.539% | 5.124% | 5.124% |
| Six 6-month windows, Jan–Jun 2025 origins | 4.961% | 4.971% | 5.009% | 4.814% | 4.798% |
| Three 9-month windows, Jan–Mar 2025 origins | 5.685% | 5.710% | 5.685% | 5.344% | 5.330% |
| January 2025 cutoff, next 11 months, all ages | 5.955% | 5.901% | 5.894% | 5.348% | 5.345% |
| Same window, ages 13–18 | 5.264% | 5.198% | 5.267% | 5.461% | 5.458% |
| Same window, ages 13+ | 5.608% | 5.456% | 5.593% | 5.689% | 5.687% |
| Same window, ages 19+ | 7.141% | 6.607% | 7.047% | 6.708% | 6.708% |
| October–December 2025, all ages | 2.668% | 2.669% | 2.712% | 2.676% | 2.690% |

The cash calibration improves 24 of 26 overlapping long-history windows
against the previous Jiale model. All age-19+ forecasts and all expected
membership counts are identical to that model. The validation windows
informed selection and are not independent. All three full-year historical
windows have much shorter training histories than the competition forecast.
The 2026 grid also reaches age 35, compared with age 23 in the observed data.
The frozen tenure curve, limited calendar drift and recorded plan transitions
are extrapolation assumptions. The instructor's private 2026 score is unknown.

Two offline runs using the frozen lockfile, Python 3.12.13 and seed 20261116
produced byte-identical forecasts. Fitting and prediction took 4.52 and 5.13
seconds on one BLAS thread. All 1,152 rows passed the course prediction validator.
The forecast SHA-256 is
`a6e267d19a25af6ddd9af9d27b0c63e07b17e8eb5ac524d8882519b57d219a4c`.

Reproduce [the same-window team comparison](validation/team_final_comparison.csv)
with the local checkouts of the two proposal commits:

```text
git fetch origin refs/pull/1/head:refs/remotes/origin/pr-1 refs/pull/2/head:refs/remotes/origin/pr-2
git worktree add --detach ../yun-hao aec7c767b386fef341548eaaf0c86ba40a308842
git worktree add --detach ../yining e0f3336a1109b646d9b4d24dc66f27e959b684aa
uv run --frozen python team_backtest.py /path/to/pinned/customer-economics-lab ../yun-hao ../yining team-scores.csv
```

## Jiale's three-renewal cohort adjustment

With more than 12 observed months, fit an additional renewal curve with
changes in log-tenure slope at months 3 and 12. Estimate a correction for
each acquisition cohort using its past actual versus expected renewals,
with a six-month exponential time scale and shrinkage toward zero. Apply
that correction to the next three renewal probabilities. The resulting
survivor counts carry forward into later months. Blend 25% of the difference
from the original renewal curve into the previous forecast through age 13,
then taper the weight to zero at age 19.

| Contribution WAPE | Previous | Three-renewal adjustment |
| --- | ---: | ---: |
| January 2025 cutoff, next 11 months, all ages | 5.376% | 5.348% |
| Same window, ages 13–18 | 5.487% | 5.461% |
| Same window, ages 13+ | 5.710% | 5.689% |
| Same window, ages 19+ | 6.708% | 6.708% |
| Six 6-month windows, all ages | 4.835% | 4.814% |
| Three 9-month windows, all ages | 5.356% | 5.344% |

Overall WAPE improved in 18 of 26 overlapping long-history windows. The
three historical full-year forecasts have at most 12 months of training
and reproduce the previous model. On the official 2026 grid the model
changes 600 of 1,152 rows, all below age 19. These comparisons informed
selection; the 2026 outcomes were unavailable.

Reproduce the [full comparison](validation/jiale_cohort_signal_scores.csv)
with `python cohort_signal_backtest.py /path/to/pinned/customer-economics-lab scores.csv`.

## Jiale's seasonal adjustment through month 13

In the January 2025 origin's 11-month forecast, the prior model added
$426.85 of absolute contribution error at ages 13–18 versus the Jiale
model from before the longer-history changes. The September–November 2024
acquisition cohorts account for $303.27 of this increase. The extra renewal
seasonality lowered expected retention and contribution for several cohorts
whose contribution was already underpredicted. Across ages 13–18 it lowered
forecast contribution by $444.68 and expected retained member-months by
12.42. The cash timing change added $344.23 in contribution, concentrated
in different cohort-months. The published-model blend was inactive at this
origin because observed renewals reached only age 12.

Keep the existing extra seasonal weight through forecast tenure month nine.
Then reduce it linearly to zero at tenure month 13. The rule only changes the
additional early-cohort renewal seasonality. It keeps the underlying
seasonal model, cash timing, and mature-cohort blend.

| WAPE | Previous model | Seasonal taper |
| --- | ---: | ---: |
| January 2025 origin, 11 months, tenure 13–18 | 5.841% | 5.487% |
| January 2025 origin, 11 months, tenure 13+ | 6.000% | 5.710% |
| January 2025 origin, 11 months, tenure 19+ | 6.708% | 6.708% |
| January 2025 origin, 11 months, overall | 5.439% | 5.376% |
| Six 6-month windows, January–June 2025 origins | 4.841% | 4.835% |
| Three 9-month windows, January–March 2025 origins | 5.391% | 5.356% |

The age-13+ reference before the longer-history changes was 5.712%.
Age-19+ predictions are unchanged across the historical comparisons and the
official 2026 grid. The 2026 run changed 168 of 1,152 rows, including 84 at
ages 13–18, and passed the official validator. The historical windows
overlap and informed model selection.

Reproduce the [window scores](validation/jiale_mid_tenure_scores.csv) and
the cohort-month diagnosis:

```text
uv run --frozen python mid_tenure_backtest.py /path/to/pinned/customer-economics-lab mid-tenure-scores.csv january-mid-tenure-diagnosis.csv
```

## Jiale's maturity adjustment

In the January 2025 origin's 11-month forecast, the January 2024 acquisition
cohort accounted for $91.42 of additional absolute contribution error at ages
19–23. Total absolute error across all cohorts at age 19+ increased by $74.34,
since several other cohorts improved. The January cohort was overpredicted
even before the longer-history adjustment. Blending in the published forecast
raised its predicted contribution by another $53.94, and keeping the cash
trend through forecast month nine raised it by $37.48. The extra renewal
seasonality also worsened some other cohort errors.

Keep the published-forecast blend at zero when observed renewal tenure stops
at age 12. The blend rises to its previous weight as the data reach age 18.
Apply extra renewal seasonality with full weight through cohort tenure month
three at the origin and taper to zero by month seven. Also fade that extra
effect over the first six forecast tenure months outside the observed renewal
range. The cash timing adjustment remains in place.

| WAPE | Previous longer-history model | Maturity adjustment |
| --- | ---: | ---: |
| January 2025 origin, 11 months | 5.603% | 5.439% |
| January 2025 origin, 11 months, tenure 19+ | 6.998% | 6.708% |
| January 2025 origin, 11 months, tenure 13+ | 6.351% | 6.000% |
| Six 6-month windows, January–June 2025 origins | 4.866% | 4.841% |
| Three 9-month windows, January–March 2025 origins | 5.472% | 5.391% |
| Tenure 19+, same 9-month windows | 7.992% | 7.978% |
| Tenure 19+, October–December 2025 | 4.520% | 4.520% |

The January 11-month age-13+ result remains above the 5.712% from before
the longer-history changes. Some other individual windows also have higher
age-19+ scores, even though the averages above are lower. The full 2026
forecast takes the updated seasonality adjustment and passed the official
validator. These historical results do not measure the private 2026 score.

Reproduce the [maturity window scores](validation/jiale_mature_window_scores.csv)
and the January 2025 cohort-month diagnosis:

```text
uv run --frozen python mature_window_backtest.py /path/to/pinned/customer-economics-lab maturity-scores.csv january-diagnosis.csv
```

## Jiale's longer-history candidate

For training histories longer than 12 monthly periods, apply three changes to
the earlier Jiale model:

- Give the stronger annual renewal seasonality model up to 50% weight on the
  ridge-10 renewal component. Weight decreases as the cohort ages and reaches
  zero at 12 months of tenure at the forecast origin.
- Blend in the published Team 14 forecast for cohorts older than eight
  months. Its weight increases to 50% by month 14 and stays there.
- Keep the cash trend for forecast months seven through nine. Apply the
  previously introduced cash softening from month ten onward.

| WAPE | Earlier Jiale | Longer-history candidate |
| --- | ---: | ---: |
| Six 6-month windows, January–June 2025 origins | 4.984% | 4.866% |
| Three 9-month windows, January–March 2025 origins | 5.705% | 5.472% |
| Tenure 19+, same 9-month windows | 8.375% | 7.992% |
| Tenure 19+, October–December 2025 | 4.595% | 4.520% |
| Twelve-month window, December 2024 origin | 5.168% | 5.168% |

The last row has exactly 12 months of training, so the new adjustments do
not activate. The full 2026 run uses the complete observed history and
activates them. Mature-member gains vary by window. For the January 2025
origin's 11-month forecast, WAPE improved from 5.859% to 5.603% overall,
while tenure-19+ WAPE rose from 6.722% to 6.998%. The official validator
accepted all 1,152 rows. Two runs
at seed 20261116 produced identical files. The overlapping validation
windows informed model selection and do not measure private 2026 accuracy.

Reproduce the [longer-history window scores](validation/jiale_long_history_scores.csv):

```text
uv run --frozen python long_history_backtest.py /path/to/pinned/customer-economics-lab long-history-scores.csv
```

## Jiale's shorter-history candidate

Forecast renewal with both a calendar trend and a cohort trend, with weights
of 75% and 25%. Average expected forecasts from renewal models with ridge
penalties of 10 and 20. This reduces reliance on the weaker penalty's
estimated tenure and time effects. Preserve the previous candidate's cash
adjustment, which blends 20% of a separate fixed-trend forecast into months
7–12. The seasonal cash terms still repeat annually.

When the observed training span is shorter than 12 monthly periods and
observed renewal tenure reaches six months, cap the renewal tenure effect at the
oldest observed renewal age. This adapts the flat-tail diagnostic from
[Yun-Hao's experiment](https://github.com/Happyhog666/studio-north-team14-ltv/pull/1).
With longer training histories, keep the tenure cap at age 24. The cap affects
the tenure terms of renewal. Calendar and cohort trends, plan upgrades, and
the cash model retain their existing settings.

| Model | Four 3-month windows | Nine 6-month windows | Three 9-month windows | Three 12-month windows |
| --- | ---: | ---: | ---: | ---: |
| Published Team 14 baseline | 2.978% | 4.919% | 5.685% | 5.627% |
| Jiale's previous candidate | 2.981% | 4.910% | 5.741% | 5.468% |
| Jiale's stronger renewal regularization | 2.989% | 4.894% | 5.705% | 5.346% |
| Jiale's short-history flat renewal tail | 2.989% | 4.848% | 5.705% | 5.124% |

Across the October, November, and December 2024 origins, 12-month WAPE
moved from 5.372%, 5.498%, and 5.168% to 4.830%, 5.374%, and 5.168%.
The first two folds use renewal caps of 9 and 10 months, respectively.
The December 2024 annual fold and the October–December 2025 mature-member
window have identical predictions to the prior model. For member tenure 19+
months in the latter window, WAPE remains 4.595%. These windows overlap and
informed model selection. The full-history 2026 forecast does not trigger the
short-history rule.

Run the forecast with the command in the Run section. Reproduce the candidate
comparison with:

```text
uv run --frozen python refine_backtest.py /path/to/pinned/customer-economics-lab jiale-scores.csv
```

The [aggregate window scores](validation/jiale_backtest_scores.csv) include
every candidate in this comparison. The 1,152-row 2026 forecast passed the
released grid and business-constraint validator. Fitting and prediction took
a few seconds on the local CPU with one BLAS thread.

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
