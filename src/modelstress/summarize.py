"""Summarize planned coverage and observed blur-robustness measurements."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

OUTCOMES = ("correct", "incorrect", "abstention", "empty_response")
STATUSES = (*OUTCOMES, "api_error", "rate_limited", "pending")
METRICS = ("reasoning_tokens", "completion_tokens", "response_time_seconds")


def summarize(plan, results):
    rows = {row["case_id"]: row for row in results}
    groups = defaultdict(list)
    for case in plan:
        row = rows.get(case["case_id"], {"status": "pending"})
        category, severity = case["category"], case["severity"]
        for group in (("all", severity), (category, "all"), (category, severity)):
            groups[group].append(row)
    summaries = []
    for (category, severity), group in groups.items():
        counts = Counter(row["status"] for row in group)
        observed = sum(counts[status] for status in OUTCOMES)
        summary = {"category": category, "severity": severity, "planned": len(group),
                   "observed": observed, **{status: counts[status] for status in STATUSES},
                   "accuracy": counts["correct"] / observed if observed else None}
        for metric in METRICS:
            values = [float(row[metric]) for row in group
                      if row["status"] in OUTCOMES and row.get(metric) not in (None, "")]
            summary[f"mean_{metric}"] = mean(values) if values else None
            summary[f"n_{metric}"] = len(values)
        summaries.append(summary)
    return sorted(summaries, key=lambda row: (
        row["category"] != "all", row["category"],
        -1 if row["severity"] == "all" else row["severity"],
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    with args.results.open(encoding="utf-8", newline="") as file:
        summaries = summarize(plan, list(csv.DictReader(file)))
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    main()
