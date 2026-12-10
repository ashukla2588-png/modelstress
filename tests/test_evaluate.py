import csv
import json

import pytest

from modelstress import evaluate
from modelstress.evaluate import prepare_plan, run_experiment, score
from modelstress.providers import MockProvider, ProviderError, RateLimitError, completion_answer


@pytest.mark.parametrize(("answer", "expected", "status"), [
    (" **Three.** ", "3", "correct"),
    ("RED", "red", "correct"),
    (" A\n", "A", "correct"),
    ("4", "3", "incorrect"),
    ("3 or 4", "3", "incorrect"),
    ("", "3", "empty_response"),
    ("ABSTAIN", "3", "abstention"),
    ("I can’t tell from the image.", "3", "abstention"),
])
def test_score(answer, expected, status):
    assert score(answer, expected) == status


def test_provider_refusal_is_distinct_from_blank_content():
    assert score(completion_answer({"content": None}), "3") == "empty_response"
    assert score(completion_answer({"refusal": "I decline"}), "3") == "abstention"


@pytest.fixture
def plan(tmp_path):
    folder = tmp_path / "originals" / "dev" / "object_counting"
    folder.mkdir(parents=True)
    originals = []
    for index in range(4):
        filename = f"{index}.png"
        (folder / filename).write_bytes(bytes([index]))
        originals.append({"id": str(index), "image": filename,
                          "question": f"Count {index}?", "answer": "3"})
    (folder / "annotations.json").write_text(json.dumps(originals))
    return prepare_plan(tmp_path / "originals", tmp_path / "variants", "dev", 4, None, 4)


def read_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def test_resume_cache_and_retry_error(plan, tmp_path):
    class ScriptedMock:
        calls = []

        def answer(self, image, question):
            index = int(image.stem)
            self.calls.append(index)
            if index == 3 and self.calls.count(index) == 1:
                raise ProviderError("HTTP 429")
            return MockProvider(("3", "4", "ABSTAIN", "3")[index]).answer(image, question)

    provider = ScriptedMock()
    output = tmp_path / "results.csv"
    state = tmp_path / "state.sqlite"

    def run(path=output, **limits):
        return run_experiment(plan, provider, "mock", "scripted", path, state, **limits)

    assert run(max_requests=2) == ({"correct": 1, "incorrect": 1}, "request limit")
    assert provider.calls == [0, 1]
    assert run(max_requests=4) == (
        {"correct": 1, "incorrect": 1, "abstention": 1, "api_error": 1}, None,
    )
    assert provider.calls == [0, 1, 2, 3]
    rows = read_rows(output)
    assert [row["status"] for row in rows] == ["correct", "incorrect", "abstention", "api_error"]
    assert [row["correct"] for row in rows] == ["True", "False", "", ""]
    assert rows[3]["error"] == "HTTP 429"
    assert run(retry_errors=True, max_requests=5) == (
        {"correct": 2, "incorrect": 1, "abstention": 1}, None,
    )
    assert provider.calls == [0, 1, 2, 3, 3]
    cached = tmp_path / "cached.csv"
    assert run(cached, max_requests=0) == ({"correct": 2, "incorrect": 1, "abstention": 1}, None)
    assert provider.calls == [0, 1, 2, 3, 3]
    assert all(row["cached"] == "True" and row["run_cost_usd"] == "0"
               for row in read_rows(cached))

    plan[0]["expected_answer"] = "5"
    with pytest.raises(ValueError, match="Plan or model changed"):
        run()


def test_stops_after_unexpected_reported_cost(plan, tmp_path):
    from dataclasses import replace

    class CostReportingMock:
        def answer(self, image, question):
            return replace(MockProvider("3").answer(image, question), estimated_cost_usd=0.01)

    output = tmp_path / "results.csv"
    statuses, reason = run_experiment(plan, CostReportingMock(), "mock", "cost-reporting",
                                      output, tmp_path / "state.sqlite")
    assert statuses == {"correct": 1}
    assert reason == "spending limit"
    assert read_rows(output)[0]["run_cost_usd"] == "0.01"


def test_backoff_respects_retry_after_and_inter_request_delay(plan, tmp_path, monkeypatch):
    clock = [0.0]
    calls = []
    monkeypatch.setattr(evaluate, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(evaluate, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))

    class ThrottledMock:
        def answer(self, image, question):
            calls.append(clock[0])
            if len(calls) == 1:
                raise RateLimitError(7)
            if len(calls) == 2:
                raise RateLimitError()
            return MockProvider("3").answer(image, question)

    output = tmp_path / "results.csv"
    result = run_experiment(plan[:2], ThrottledMock(), "mock", "throttled", output,
                            tmp_path / "state.sqlite", request_delay=4, backoff_base=5,
                            max_requests=4)
    assert result == ({"correct": 2}, None)
    assert calls == [0, 7, 17, 21]
    first, second = read_rows(output)
    assert (first["attempts"], first["rate_limit_errors"]) == ("3", "2")
    assert (second["attempts"], second["rate_limit_errors"]) == ("1", "0")


@pytest.mark.parametrize("quota_exhausted", [False, True])
def test_rate_limit_pause_checkpoints_and_resumes(plan, tmp_path, monkeypatch, quota_exhausted):
    clock = [100.0]
    calls = []
    monkeypatch.setattr(evaluate, "time", lambda: clock[0])
    retry_after = 8 if quota_exhausted else 60

    class QuotaMock:
        def answer(self, image, question):
            calls.append(image.stem)
            if len(calls) == 2:
                raise RateLimitError(retry_after, quota_exhausted=quota_exhausted)
            return MockProvider("3").answer(image, question)

    provider = QuotaMock()
    output = tmp_path / "results.csv"
    state = tmp_path / "state.sqlite"

    def run():
        return run_experiment(plan[:3], provider, "mock", "quota", output, state)

    expected_pause = "free request quota" if quota_exhausted else "rate limit"
    assert run() == ({"correct": 1, "rate_limited": 1}, expected_pause)
    assert calls == ["0", "1"]
    assert read_rows(output)[1]["status"] == "rate_limited"
    assert run() == ({"correct": 1, "rate_limited": 1}, "rate-limit cooldown")
    assert calls == ["0", "1"]
    clock[0] += retry_after
    assert run() == ({"correct": 3}, None)
    assert calls == ["0", "1", "1", "2"]
    assert read_rows(output)[1]["rate_limit_errors"] == "1"


def test_rate_limit_retries_count_toward_request_limit(plan, tmp_path):
    class ThrottledMock:
        def answer(self, image, question):
            raise RateLimitError()

    output = tmp_path / "results.csv"
    result = run_experiment(plan, ThrottledMock(), "mock", "throttled", output,
                            tmp_path / "state.sqlite", max_requests=2, backoff_base=0)
    assert result == ({"rate_limited": 1}, "rate limit")
    assert read_rows(output)[0]["attempts"] == "2"


def test_token_limits_use_separate_cache_entries(plan, tmp_path):
    class TokenLimitedMock(MockProvider):
        def __init__(self, limit):
            super().__init__("3")
            self.max_output_tokens = limit
            self.calls = 0

        def answer(self, image, question):
            self.calls += 1
            return super().answer(image, question)

    state = tmp_path / "state.sqlite"
    low_csv = tmp_path / "low.csv"
    high_csv = tmp_path / "high.csv"
    low = TokenLimitedMock(512)
    high = TokenLimitedMock(2048)
    assert run_experiment(plan, low, "mock", "token-test", low_csv, state)[1] is None
    assert run_experiment(plan, high, "mock", "token-test", high_csv, state)[1] is None
    assert low.calls == high.calls == len(plan)
    assert all(row["max_output_tokens"] == "2048" and row["cached"] == "False"
               for row in read_rows(high_csv))
    with pytest.raises(ValueError, match="Plan or model changed"):
        run_experiment(plan, high, "mock", "token-test", low_csv, state)
    cached_csv = tmp_path / "cached.csv"
    assert run_experiment(plan, high, "mock", "token-test", cached_csv, state,
                          max_requests=0)[1] is None
    assert high.calls == len(plan)
    assert all(row["cached"] == "True" for row in read_rows(cached_csv))


def test_all_blur_levels_and_seeded_order(plan, tmp_path):
    source = tmp_path / "originals"
    variants = tmp_path / "variants"
    folder = variants / "dev" / "object_counting"
    folder.mkdir(parents=True)
    annotations = [
        {"original_id": case["original_id"], "question": case["question"],
         "answer": case["expected_answer"], "image": f'{case["original_id"]}_{level}.png',
         "transformation": "blur", "severity": level}
        for case in plan for level in range(1, 5)
    ]
    (folder / "annotations.json").write_text(json.dumps(annotations))

    def build(order_seed):
        return prepare_plan(source, variants, "dev", 2, "blur", 4,
                            all_severities=True, selection_seed=6101, order_seed=order_seed)

    cases = build(6209)
    assert cases == build(6209)
    assert [case["case_id"] for case in cases] != [case["case_id"] for case in build(6210)]
    assert len({case["original_id"] for case in cases}) == 2
    assert sorted(case["severity"] for case in cases) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_summary_distinguishes_missing_data_from_zero_accuracy(plan):
    from modelstress.summarize import summarize

    records = [
        {"case_id": plan[0]["case_id"], "status": "correct", "reasoning_tokens": "0"},
        {"case_id": plan[1]["case_id"], "status": "empty_response", "completion_tokens": "512"},
        {"case_id": plan[2]["case_id"], "status": "rate_limited"},
    ]
    level = summarize(plan, records)[0]
    assert level["accuracy"] == 0.5
    assert level["planned"] == 4 and level["observed"] == 2
    assert level["pending"] == level["rate_limited"] == 1
    assert level["mean_reasoning_tokens"] == 0 and level["n_reasoning_tokens"] == 1
    assert level["mean_completion_tokens"] == 512
    assert level["mean_response_time_seconds"] is None
    assert summarize(plan, [])[0]["accuracy"] is None
