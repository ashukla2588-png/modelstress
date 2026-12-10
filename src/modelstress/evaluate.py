"""Prepare and run resumable image question-answering experiments."""

import argparse
import csv
import hashlib
import json
import random
import re
import sqlite3
import tempfile
import unicodedata
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from time import perf_counter, sleep, time

from modelstress.providers import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    FREE_ROUTER,
    MockProvider,
    OllamaProvider,
    OpenRouterProvider,
    ProviderError,
    RateLimitError,
    load_openrouter_key,
)

FIELDS = (
    "case_id", "split", "category", "original_id", "image", "transformation",
    "severity", "question", "expected_answer", "provider", "requested_model",
    "model", "answer", "status", "correct", "response_time_seconds",
    "prompt_tokens", "completion_tokens", "total_tokens", "estimated_cost_usd",
    "run_cost_usd", "cached", "error", "finish_reason", "attempts", "rate_limit_errors",
    "resume_after_epoch", "max_output_tokens", "reasoning_tokens",
)
ABSTENTION = re.compile(
    r"^(?:i (?:am |'m )?(?:not sure|unsure)|i (?:don't know|do not know|cannot|can't|"
    r"am unable)|unable to|cannot determine|can't tell|not enough information)\b"
)
ANSWER_INSTRUCTION = "\nReply with only the answer, or ABSTAIN if you cannot determine it."
NUMBER_WORDS = dict(zip(
    "zero one two three four five six seven eight nine ten".split(), map(str, range(11))
))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def score(answer, expected):
    def normalize(value):
        value = unicodedata.normalize("NFKC", value).casefold().replace("’", "'")
        return value.strip().strip("`*_'\".!?").strip()

    actual, target = normalize(answer), normalize(expected)
    if not actual:
        return "empty_response"
    if actual in {"abstain", "unknown", "n/a", "i'm not sure", "i'm unsure"}:
        return "abstention"
    if ABSTENTION.match(actual):
        return "abstention"
    if target.isdecimal():
        actual = NUMBER_WORDS.get(actual, actual)
    return "correct" if actual == target else "incorrect"


def prepare_plan(source, transformed, split, per_category, transformation, severity, *,
                 all_severities=False, order_seed=None, selection_seed=None):
    """Select originals and pair them with the requested degradations."""
    if all_severities and not transformation:
        raise ValueError("Select a transformation to include all severities.")
    levels = range(1, 5) if all_severities else (severity,)
    selection = random.Random(selection_seed) if selection_seed is not None else None
    cases = []
    for manifest in sorted((source / split).glob("*/annotations.json")):
        category = manifest.parent.name
        originals = sorted(json.loads(manifest.read_text(encoding="utf-8")), key=lambda row: row["id"])
        if per_category is not None and len(originals) < per_category:
            raise ValueError(f"{category} has fewer than {per_category} source images.")
        variants = {}
        if transformation:
            path = transformed / split / category / "annotations.json"
            variants = {
                (row["original_id"], row["severity"]): row
                for row in json.loads(path.read_text(encoding="utf-8"))
                if row["transformation"] == transformation and row["severity"] in levels
            }
        if selection is not None and per_category is not None:
            originals = selection.sample(originals, per_category)
        for original in originals[:per_category]:
            original_id = original["id"]
            base = {
                "split": split, "category": category, "original_id": original_id,
                "question": original["question"], "expected_answer": original["answer"],
            }
            cases.append({
                **base, "case_id": f"{category}/{original_id}/clean",
                "image": str(manifest.parent / original["image"]),
                "transformation": "clean", "severity": 0,
            })
            for level in levels if transformation else ():
                if (original_id, level) not in variants:
                    raise ValueError(f"No {transformation} level {level} variant for {original_id}.")
                variant = variants[original_id, level]
                if (variant["question"], variant["answer"]) != (base["question"], base["expected_answer"]):
                    raise ValueError(f"Annotations differ for {original_id}.")
                cases.append({
                    **base, "case_id": f"{category}/{original_id}/{transformation}/{level}",
                    "image": str(transformed / split / category / variant["image"]),
                    "transformation": transformation, "severity": level,
                })
    if not cases:
        raise ValueError(f"No source examples found for split {split}.")
    if order_seed is not None:
        random.Random(order_seed).shuffle(cases)
    return cases


def initialize(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS experiments (
            id TEXT PRIMARY KEY, signature TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS results (
            experiment TEXT NOT NULL, position INTEGER NOT NULL, row TEXT NOT NULL,
            PRIMARY KEY (experiment, position)
        );
        CREATE TABLE IF NOT EXISTS attempts (
            experiment TEXT NOT NULL, cost TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, response TEXT NOT NULL);
    """)


def export_csv(db, experiment, output):
    rows = db.execute("SELECT row FROM results WHERE experiment=? ORDER BY position", (experiment,))
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=output.parent, delete=False,
    ) as file:
        temporary = Path(file.name)
        try:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            for (row,) in rows:
                writer.writerow(json.loads(row))
            file.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def finite_cost(value):
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("Expected a nonnegative finite USD amount.") from None
    if not amount.is_finite() or amount < 0:
        raise ValueError("Expected a nonnegative finite USD amount.")
    return amount


def run_experiment(cases, provider, provider_name, model, output, state, *,
                   max_spend=Decimal("0"), max_requests=None, retry_errors=False,
                   mock_answer=None, request_delay=0, rate_retries=2,
                   backoff_base=5, max_retry_wait=30):
    """Checkpoint results in SQLite and export the current experiment as a CSV."""
    max_output_tokens = getattr(provider, "max_output_tokens", None)
    identities = []
    for case in cases:
        image_hash = hashlib.sha256(Path(case["image"]).read_bytes()).hexdigest()
        cache_identity = ["vision-v1", provider_name, model, mock_answer,
                          image_hash, case["question"] + ANSWER_INSTRUCTION]
        # Keep existing 512-token experiments resumable under their original keys.
        if max_output_tokens not in (None, DEFAULT_MAX_OUTPUT_TOKENS):
            cache_identity.append({"max_output_tokens": max_output_tokens})
        identities.append(fingerprint(cache_identity))
    signature = fingerprint([cases, identities])
    experiment = str(output.resolve())
    if output.resolve() == state.resolve():
        raise ValueError("The CSV and SQLite paths must differ.")
    output.parent.mkdir(parents=True, exist_ok=True)
    state.parent.mkdir(parents=True, exist_ok=True)
    max_spend = finite_cost(max_spend)
    stop_reason = None
    next_request = 0.0

    with closing(sqlite3.connect(state, timeout=100, isolation_level="IMMEDIATE")) as db:
        initialize(db)
        with db:
            created = db.execute("INSERT OR IGNORE INTO experiments VALUES (?, ?)",
                                 (experiment, signature)).rowcount
            existing, = db.execute("SELECT signature FROM experiments WHERE id=?",
                                   (experiment,)).fetchone()
            if created and output.exists():
                raise ValueError("This CSV already exists. Use its original state or choose a new CSV.")
            if existing != signature:
                raise ValueError("Plan or model changed. Choose a new experiment CSV.")
        try:
            for position, (case, key) in enumerate(zip(cases, identities)):
                with db:
                    # Serialize cache lookup, budget checks and inference across runners.
                    db.execute("BEGIN IMMEDIATE")
                    previous = db.execute(
                        "SELECT row FROM results WHERE experiment=? AND position=?",
                        (experiment, position),
                    ).fetchone()
                    prior = json.loads(previous[0]) if previous else {}
                    if prior.get("status") == "rate_limited":
                        if time() < prior.get("resume_after_epoch", 0):
                            stop_reason = "rate-limit cooldown"
                            break
                    elif prior and not (retry_errors and prior["status"] == "api_error"):
                        continue
                    cached = db.execute("SELECT response FROM cache WHERE key=?", (key,)).fetchone()
                    row = {**case, "provider": provider_name, "requested_model": model,
                           "cached": bool(cached), "run_cost_usd": "0",
                           "max_output_tokens": max_output_tokens}
                    if cached:
                        response = json.loads(cached[0])
                    else:
                        costs = list(db.execute("SELECT cost FROM attempts WHERE experiment=?",
                                                (experiment,)))
                        spent = sum((Decimal(cost) for (cost,) in costs), Decimal(0))
                        # Built-in providers guarantee a zero-price request. Paid routes are absent.
                        if spent > max_spend or (max_requests is not None and len(costs) >= max_requests):
                            stop_reason = "spending limit" if spent > max_spend else "request limit"
                            break
                        response = None
                        row.update(attempts=prior.get("attempts", 0),
                                   rate_limit_errors=prior.get("rate_limit_errors", 0))
                        for retry in range(rate_retries + 1):
                            wait = next_request - perf_counter()
                            if wait > 0:
                                sleep(wait)
                            start = perf_counter()
                            rate_error = None
                            row["attempts"] += 1
                            try:
                                response = asdict(provider.answer(
                                    Path(case["image"]), case["question"] + ANSWER_INSTRUCTION,
                                ))
                            except RateLimitError as error:
                                rate_error = error
                                row["rate_limit_errors"] += 1
                            except ProviderError as error:
                                row.update(status="api_error", error=str(error),
                                           response_time_seconds=perf_counter() - start)
                            next_request = perf_counter() + request_delay
                            cost = finite_cost(response["estimated_cost_usd"]) if response else Decimal(0)
                            db.execute("INSERT INTO attempts VALUES (?, ?)", (experiment, str(cost)))
                            row["run_cost_usd"] = str(cost) if response else ""
                            if not rate_error:
                                if response and response["answer"].strip():
                                    db.execute("INSERT INTO cache VALUES (?, ?)", (key, json.dumps(response)))
                                break

                            delay = max(backoff_base * 2**retry, rate_error.retry_after or 0)
                            if (rate_error.quota_exhausted or delay > max_retry_wait
                                    or retry == rate_retries
                                    or max_requests is not None and len(costs) + retry + 1 >= max_requests):
                                stop_reason = ("free request quota" if rate_error.quota_exhausted
                                               else "rate limit")
                                row.update(status="rate_limited", error=str(rate_error),
                                           response_time_seconds=perf_counter() - start,
                                           resume_after_epoch=time() + delay)
                                break
                            next_request = max(next_request, perf_counter() + delay)
                    if response:
                        status = score(response["answer"], case["expected_answer"])
                        row.update(response, status=status,
                                   correct={"correct": True, "incorrect": False}.get(status))
                    db.execute("INSERT OR REPLACE INTO results VALUES (?, ?, ?)",
                               (experiment, position, json.dumps(row)))
                if stop_reason:
                    break
        finally:
            with db:
                db.execute("BEGIN IMMEDIATE")
                export_csv(db, experiment, output)
        statuses = Counter(json.loads(row)["status"] for (row,) in db.execute(
            "SELECT row FROM results WHERE experiment=?", (experiment,),
        ))
    return statuses, stop_reason


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Write an experiment plan without sending requests")
    prepare.add_argument("--source", type=Path, default=Path("data/generated"))
    prepare.add_argument("--transformed", type=Path, default=Path("data/transformed"))
    prepare.add_argument("--split", choices=("dev", "test"), default="dev")
    prepare.add_argument("--per-category", type=int)
    prepare.add_argument("--transformation", choices=("blur", "noise", "brightness", "resolution", "jpeg"))
    prepare.add_argument("--severity", type=int, choices=range(1, 5), default=4)
    prepare.add_argument("--all-severities", action="store_true")
    prepare.add_argument("--order-seed", type=int, help="Seed for shuffling evaluation order")
    prepare.add_argument("--selection-seed", type=int, help="Seed for sampling within categories")
    prepare.add_argument("--plan", type=Path, required=True)
    run = commands.add_parser("run", help="Evaluate a prepared plan")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--state", type=Path, default=Path("data/evaluation/state.sqlite"))
    run.add_argument("--provider", choices=("mock", "openrouter", "ollama"), default="mock")
    run.add_argument("--model")
    run.add_argument("--max-output-tokens", type=int, help="OpenRouter output cap (default 512)")
    run.add_argument("--mock-answer", default="Mock answer")
    run.add_argument("--max-spend", default="0", help="Maximum estimated USD spend (default 0)")
    run.add_argument("--max-requests", type=int, help="Lifetime limit on uncached attempts")
    run.add_argument("--retry-errors", action="store_true")
    run.add_argument("--request-delay", type=float, help="Minimum seconds between requests")
    run.add_argument("--rate-retries", type=int, choices=range(0, 9), default=2)
    run.add_argument("--backoff-base", type=float, default=5)
    run.add_argument("--max-retry-wait", type=float, default=30,
                     help="Pause rather than sleeping longer than this many seconds")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            if args.per_category is not None and args.per_category < 1:
                raise ValueError("--per-category must be positive.")
            cases = prepare_plan(args.source, args.transformed, args.split, args.per_category,
                                 args.transformation, args.severity, all_severities=args.all_severities,
                                 order_seed=args.order_seed, selection_seed=args.selection_seed)
            args.plan.parent.mkdir(parents=True, exist_ok=True)
            with args.plan.open("x", encoding="utf-8") as file:
                json.dump(cases, file, indent=2)
                file.write("\n")
            print(f"Prepared {len(cases)} cases from {len({case['original_id'] for case in cases})} source images.")
            return
        if args.max_requests is not None and args.max_requests < 0:
            raise ValueError("--max-requests cannot be negative.")
        max_spend = finite_cost(args.max_spend)
        request_delay = args.request_delay
        if request_delay is None:
            request_delay = 4 if args.provider == "openrouter" else 0
        for delay in (request_delay, args.backoff_base, args.max_retry_wait):
            finite_cost(delay)
        cases = json.loads(args.plan.read_text(encoding="utf-8"))
        if args.max_output_tokens is not None and args.provider != "openrouter":
            raise ValueError("--max-output-tokens requires the OpenRouter provider.")
        if args.provider == "openrouter":
            model = args.model or FREE_ROUTER
            load_openrouter_key()
            provider = OpenRouterProvider(
                model, max_output_tokens=(DEFAULT_MAX_OUTPUT_TOKENS if args.max_output_tokens is None
                                          else args.max_output_tokens),
            )
        elif args.provider == "ollama":
            if not args.model:
                raise ValueError("--model is required for Ollama.")
            model = args.model
            provider = OllamaProvider(model)
        else:
            model = args.model or "mock-vision"
            provider = MockProvider(args.mock_answer, model=model)
        statuses, reason = run_experiment(
            cases, provider, args.provider, model, args.output, args.state,
            max_spend=max_spend, max_requests=args.max_requests, retry_errors=args.retry_errors,
            mock_answer=args.mock_answer if args.provider == "mock" else None,
            request_delay=request_delay, rate_retries=args.rate_retries,
            backoff_base=args.backoff_base, max_retry_wait=args.max_retry_wait,
        )
        print(f"{sum(statuses.values())}/{len(cases)} cases recorded in {args.output}")
        print(", ".join(f"{status}={statuses[status]}" for status in
                        ("correct", "incorrect", "abstention", "empty_response", "api_error", "rate_limited")))
        if reason:
            print(f"Paused at the {reason}.")
    except (ValueError, OSError, ProviderError, sqlite3.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
