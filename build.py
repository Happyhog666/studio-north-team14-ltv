"""Render the review prototype from Studio North's published laboratory exports."""
import csv
import json
from pathlib import Path

project = Path(__file__).resolve().parent
tables = project / "data"

def read(name):
    with (tables / f"{name}.csv").open() as source:
        return list(csv.DictReader(source))

segments = [("search", "build_skill"), ("search", "save_time"),
            ("partner", "build_skill"), ("partner", "save_time")]
months = {row["calendar_month"]: {
    "members": int(row["n_retained"]),
    "revenue": float(row["net_revenue"]),
    "spend": float(row["acquisition_spend"]),
} for row in read("company_totals")}
retention = {month: [] for month in months}
mix = {month: [0] * len(segments) for month in months}
for row in read("cohort_totals"):
    retention[row["cohort_month"]].append({
        "month": row["calendar_month"], "age": int(row["age_month"]),
        "rate": float(row["retained_share"]),
    })
for row in read("cohort_age_summary"):
    if row["age_month"] == "0":
        key = (row["channel"], row["primary_need"])
        mix[row["cohort_month"]][segments.index(key)] = int(row["n_acquired"])
cash = {month: [] for month in months}
discounted = dict.fromkeys(months, 0.0)
for row in sorted(read("cohort_totals"), key=lambda item: (item["cohort_month"], int(item["age_month"]))):
    cohort = row["cohort_month"]
    age = int(row["age_month"])
    if age < 12:
        discounted[cohort] += float(row["contribution"]) / int(row["n_acquired"]) / 1.01 ** (age + 1)
    cash[cohort].append({
        "month": row["calendar_month"], "age": age,
        "retained": int(row["n_retained"]), "n": int(row["n_acquired"]),
        "discounted": round(discounted[cohort], 4),
    })
for row in read("cohort_cash_economics"):
    entry = cash[row["cohort_month"]][int(row["age_month"])]
    for field in ("cac", "acquisition_spend", "cumulative_contribution", "balance_per_customer"):
        entry[field] = float(row[field])

valuations = {row["cohort_month"]: {
    "ltv": float(row["ltv_before_cac_mean"]), "payback": int(row["payback_month"]) if row["payback_month"] else None,
    "share": float(row["forecast_share"]),
} for row in read("cohort_valuation")}

experiments = [{
    "id": row["test_id"], "segment": segments.index((row["channel"], row["primary_need"])),
    "end": row["followup_end_at"], "testMonth": row["test_month"],
    "buyers": float(row["incremental_buyers"]), "icac": float(row["icac"]) if row["icac"] else None,
    "lower": float(row["icac_ci_lower"]) if row["icac_ci_lower"] else None,
    "upper": float(row["icac_ci_upper"]) if row["icac_ci_upper"] else None,
} for row in read("channel_cac")]
decision = {row["test_id"]: {"value": float(row["assumed_value_per_additional_customer"]),
                             "gap": float(row["value_less_icac"])}
            for row in read("channel_value_decision")}
# Only fully observed 12-month contributions are eligible for earlier cutoffs.
mature_values = []
for row in read("cohort_valuation_by_segment"):
    if int(row["observed_months"]) < 12:
        continue
    cohort = row["cohort_month"]
    mature_values.append({
        "available": cash[cohort][11]["month"],
        "segment": segments.index((row["channel"], row["primary_need"])),
        "members": int(row["n_acquired"]),
        "value": float(row["observed_discounted_contribution_per_customer"]),
    })

template = (project / "preview-template.html").read_text()
output = project / "index.html"
output.write_text(template.replace("/*__DATA__*/null", json.dumps({
    "months": months, "retention": retention, "mix": mix, "cash": cash, "valuations": valuations,
    "experiments": experiments, "decision": decision, "matureValues": mature_values,
}, separators=(",", ":"))))
