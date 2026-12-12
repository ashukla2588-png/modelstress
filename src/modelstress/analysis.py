"""Analyze saved evaluation results at the source-image level."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

OBSERVED = ("correct", "incorrect", "abstention", "empty_response")
STATUSES = (*OBSERVED, "api_error", "rate_limited", "pending")
METRICS = ("reasoning_tokens", "completion_tokens", "response_time_seconds")


def load_run(plan_path, results_path, budget):
    """Join results to planned cases so incomplete runs retain their denominators."""
    plan = pd.read_json(plan_path)
    results = pd.read_csv(results_path)
    if not results["case_id"].isin(plan["case_id"]).all():
        raise ValueError("Results contain case IDs absent from the plan.")
    for field in ("original_id", "category", "severity"):
        if field in results and not results.set_index("case_id")[field].eq(
            plan.set_index("case_id")[field].reindex(results["case_id"])
        ).all():
            raise ValueError(f"Result {field} differs from the plan.")
    if "max_output_tokens" in results and not results["max_output_tokens"].dropna().eq(budget).all():
        raise ValueError("Recorded token limit differs from the supplied budget.")
    columns = ["case_id", "status", *(metric for metric in METRICS if metric in results)]
    joined = plan.merge(results[columns], on="case_id", how="left", validate="one_to_one")
    joined["status"] = joined["status"].fillna("pending")
    if not joined["status"].isin(STATUSES).all():
        raise ValueError("Unexpected evaluation status.")
    joined["budget"] = budget
    joined["observed"] = joined["status"].isin(OBSERVED)
    joined["correct"] = joined["status"].eq("correct").astype(float).where(joined["observed"])
    for metric in METRICS:
        values = joined[metric] if metric in joined else np.nan
        joined[metric] = pd.to_numeric(values, errors="raise")
        joined.loc[~joined["observed"], metric] = np.nan
    return joined


def bootstrap_mean(values, *, seed=2026, draws=10_000):
    """Bootstrap a mean from one value per independent source image."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return (np.nan, np.nan)
    samples = np.random.default_rng(seed).choice(values, size=(draws, len(values)))
    return tuple(np.quantile(samples.mean(axis=1), [0.025, 0.975]))


def summarize(frame, by):
    """Report coverage, source-weighted accuracy and means for recorded metrics."""
    rows = []
    groupers = by[0] if len(by) == 1 else by
    for keys, group in frame.groupby(groupers, sort=True):
        values = keys if len(by) > 1 else (keys,)
        record = dict(zip(by, values))
        observed = group[group["observed"]]
        per_source = observed.groupby("original_id")["correct"].mean()
        low, high = bootstrap_mean(per_source)
        record.update(planned=len(group), observed=len(observed), accuracy=per_source.mean(),
                      accuracy_lo=low, accuracy_hi=high)
        counts = group["status"].value_counts()
        record.update({status: int(counts.get(status, 0)) for status in STATUSES})
        for status in ("abstention", "empty_response"):
            record[f"{status}_rate"] = record[status] / len(observed) if len(observed) else np.nan
        for metric in METRICS:
            record[f"mean_{metric}"] = observed[metric].mean()
            record[f"n_{metric}"] = observed[metric].count()
        rows.append(record)
    return pd.DataFrame(rows)


def paired_accuracy(before, after):
    """Compare two conditions using only sources with an observed outcome in both."""
    left = before.set_index("original_id")["correct"].rename("before")
    right = after.set_index("original_id")["correct"].rename("after")
    if not left.index.is_unique or not right.index.is_unique:
        raise ValueError("Use exactly one condition per source on each side.")
    pairs = pd.concat([left, right], axis=1).dropna()
    changes = pairs["after"] - pairs["before"]
    gains = int((changes == 1).sum())
    losses = int((changes == -1).sum())
    low, high = bootstrap_mean(changes)
    return {
        "pairs": len(pairs), "gains": gains, "losses": losses,
        "effect_pp": 100 * changes.mean(), "ci_low_pp": 100 * low, "ci_high_pp": 100 * high,
        "exact_mcnemar_p": (binomtest(gains, gains + losses).pvalue if gains + losses
                            else 1.0 if len(pairs) else np.nan),
    }


def plot_reports(pilots, expanded, directory: Path):
    """Render pilot charts and a severity curve once expanded responses exist."""
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    data = pilots.assign(condition=pilots["severity"].map({0: "Original", 4: "Blur level 4"}))
    conditions = summarize(data, ["budget", "condition"])
    palette = {"Original": "#287280", "Blur level 4": "#b74d2a"}

    def save(fig, name):
        fig.savefig(directory / f"{name}.png", dpi=160)
        plt.close(fig)

    def comparison(metric, title, ylabel, name, *, percent=False, interval=False):
        fig, ax = plt.subplots(figsize=(7.4, 4.3), layout="constrained")
        for condition, color in palette.items():
            group = conditions[conditions["condition"] == condition]
            factor = 100 if percent else 1
            y = group[metric] * factor
            ax.plot(group["budget"], y, marker="o", color=color, label=condition)
            if interval:
                ax.fill_between(group["budget"], group["accuracy_lo"] * factor,
                                group["accuracy_hi"] * factor, color=color, alpha=0.14)
        ax.set(title=title, xlabel="Maximum output tokens", ylabel=ylabel,
               xticks=sorted(conditions["budget"].unique()))
        if percent:
            ax.set_ylim(0, 105)
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.2)
        save(fig, name)

    fig, ax = plt.subplots(figsize=(7.4, 4.3), layout="constrained")
    table = conditions.pivot(index="budget", columns="condition", values="accuracy")
    (table[list(palette)] * 100).plot.bar(ax=ax, rot=0, color=list(palette.values()))
    ax.set(title="Original vs. blurred accuracy", xlabel="Maximum output tokens",
           ylabel="Correct (%)", ylim=(0, 105))
    save(fig, "original_vs_blurred")
    comparison("accuracy", "Accuracy by output budget", "Correct (%)",
               "accuracy_vs_budget", percent=True, interval=True)
    comparison("mean_response_time_seconds", "Response time by output budget",
               "Mean seconds", "latency_vs_budget")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained", sharey=True)
    for ax, metric, label in zip(axes, METRICS[:2], ("Reasoning", "Completion")):
        table = conditions.pivot(index="budget", columns="condition", values=f"mean_{metric}")
        table[list(palette)].plot.bar(ax=ax, rot=0, color=list(palette.values()), legend=False)
        ax.set(title=label, xlabel="Maximum output tokens", ylabel="Mean tokens")
        if metric == "reasoning_tokens":
            for index, (_, row) in enumerate(table.iterrows()):
                if row.isna().all():
                    ax.annotate("Unrecorded", (index, 0), xytext=(0, 8),
                                textcoords="offset points", ha="center")
    axes[1].legend(list(palette), frameon=False)
    fig.suptitle("Completion tokens include reasoning tokens")
    save(fig, "token_consumption")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, metric, title in zip(axes, ("abstention_rate", "empty_response_rate"),
                                 ("Abstentions", "Empty responses")):
        table = conditions.pivot(index="budget", columns="condition", values=metric)
        (table[list(palette)] * 100).plot.bar(ax=ax, rot=0, color=list(palette.values()))
        ax.set(title=title, xlabel="Maximum output tokens", ylabel="Observed cases (%)", ylim=(0, 105))
        ax.legend(frameon=False)
    save(fig, "abstention_and_empty_rates")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained", sharey=True)
    categories = summarize(data, ["budget", "category", "condition"])
    for ax, (budget, group) in zip(axes, categories.groupby("budget")):
        table = group.pivot(index="category", columns="condition", values="accuracy")
        table.index = table.index.str.replace("_", " ").str.capitalize()
        (table[list(palette)] * 100).plot.barh(ax=ax, color=list(palette.values()))
        ax.set(title=f"{budget:,} tokens", xlabel="Correct (%)", ylabel="", xlim=(0, 105))
        ax.legend(frameon=False)
    save(fig, "task_category_accuracy")

    if expanded["observed"].any():
        fig, ax = plt.subplots(figsize=(7.4, 4.3), layout="constrained")
        levels = summarize(expanded, ["severity"])
        ax.plot(levels["severity"], levels["accuracy"] * 100, marker="o", color="#287280")
        ax.fill_between(levels["severity"], levels["accuracy_lo"] * 100,
                        levels["accuracy_hi"] * 100, alpha=0.14)
        ax.set(title="Expanded blur experiment", xlabel="Blur severity (0 = original)",
               ylabel="Correct (%)", ylim=(0, 105), xticks=levels["severity"])
        save(fig, "expanded_accuracy_by_severity")
