# Studio North Monthly Review

MQM 553Q Part II, FAQ 4. The dashboard replays January 2024 through December 2025 using information available by the end of the selected month.

## Open and rebuild

1. Download or clone this repository at the submitted commit.
2. Open `index.html` in a browser and change **As of month-end**. The dashboard works offline without a server, package installation, or external assets.
3. To regenerate the standalone HTML after changing the template or data, run `python3 build.py` from the checkout. Python 3 and its standard library are the only build dependencies.

The checked-in input tables are aggregate exports generated from the public, synthetic [Studio North laboratory at commit e57bbbec](https://github.com/longxiutian/customer-economics-lab/tree/e57bbbec463a40942c7ad6dae4d04f18b0e16ad8). They cover monthly operating metrics, cohort ages, cash payback, segment valuations and channel experiments. The browser interface uses plain HTML, CSS and JavaScript so a manager can switch months immediately and a teammate can run the same version from the submitted commit.

## Timing and definitions

- The retention denominator is the cohort's original acquired membership. Month 1 is the acquisition month. Future cells remain blank.
- The monthly spend and cohort acquisition cost panels use regular acquisition spending. The experimental budget is separate.
- Observed payback is the first month in which cumulative undiscounted contribution covers acquisition cost. Twelve-month contribution value is before acquisition costs, discounted at 1% per month.
- Before December 2025, the dashboard displays only observed 12-month values. December uses the course model's full-history forecast for incomplete cohorts.
- Channel experiments enter the dashboard when their follow-up has completed, including follow-up that ends at midnight at the start of the next month. The latest completed wave is shown for each channel and need.
- The early channel benchmark is the acquired-member-weighted observed contribution from matching cohorts that had completed 12 months by the cutoff. The December planning benchmark uses the report's July 2025 cohorts. Comparing either benchmark with incremental CAC assumes that additional customers have similar value.

## Verification and walkthrough

- **June 2024 cutoff:** using source records before July 1 yields 793 active members, $47,482.75 in net revenue, and $19,470.04 in regular acquisition spending. The January cohort retains 92 of 179 members in Month 6. No channel test has completed.
- **July 2025:** the first four completed test results are visible. The Partner / Build skill experiment shows 65 additional buyers and $169.23 in incremental CAC, against $234.97 in observed historical contribution value. This supports a small follow-up test under the comparable-value assumption.
- **December 2025:** the six-month comparison reconciles to Part I Table 1. For January–June 2024 versus January–June 2025, Month 6 retention is 52.2% versus 61.6%, blended CAC is $107.67 versus $85.31, contribution per member is $106.52 versus $131.11, and cash after acquisition is −$1.16 versus $45.80. The December test and value benchmark favor Search / Build skill for a measured increase, subject to cash-payback capacity and ongoing testing.

The upstream license is included in `LICENSE`.
