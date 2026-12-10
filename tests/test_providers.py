import base64
import json
import sys

import pytest
from PIL import Image

from modelstress import infer, providers


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "sample.png"
    Image.new("RGB", (12, 12), "blue").save(path)
    return path


def catalog_entry(model, *, modalities=("text", "image"), image_price="0"):
    return {
        "id": model,
        "architecture": {"input_modalities": modalities, "output_modalities": ["text"]},
        "pricing": {"prompt": "0", "completion": "0", "image": image_price},
    }


def test_catalog_filters_paid_and_text_only_models(monkeypatch):
    monkeypatch.setattr(providers, "request_json", lambda url: {"data": [
        catalog_entry("example/vision:free"),
        catalog_entry("example/text:free", modalities=("text",)),
        catalog_entry("example/paid"),
        catalog_entry("example/image-fee:free", image_price="0.01"),
    ]})
    assert providers.free_vision_models() == ["openrouter/free", "example/vision:free"]


def test_openrouter_uses_local_key_and_caps_every_price(monkeypatch, tmp_path, image):
    secret = "fake-test-key"
    dotenv = tmp_path / ".env"
    dotenv.write_text(f'export OPENROUTER_API_KEY="{secret}" # test\n')
    calls = []

    def transport(url, *, payload, api_key):
        calls.append(url)
        assert api_key == secret
        assert payload["model"] == "openrouter/free"
        assert payload["provider"] == {
            "allow_fallbacks": False,
            "max_price": {"prompt": 0, "completion": 0, "request": 0, "image": 0},
        }
        text, picture = payload["messages"][0]["content"]
        assert text["text"] == "What color?"
        prefix, encoded = picture["image_url"]["url"].split(",", 1)
        assert prefix == "data:image/png;base64"
        assert base64.b64decode(encoded) == image.read_bytes()
        return {
            "model": "example/vision:free",
            "choices": [{"message": {"content": f"blue {secret}"}}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10, "cost": 0},
        }

    monkeypatch.setattr(providers, "request_json", transport)
    result = providers.OpenRouterProvider(dotenv=dotenv).answer(image, "What color?")
    assert calls == ["https://openrouter.ai/api/v1/chat/completions"]
    assert result.model == "example/vision:free"
    assert result.answer == "blue [redacted]"
    assert result.total_tokens == 10
    assert result.response_time_seconds >= 0
    assert result.estimated_cost_usd == 0


@pytest.mark.parametrize("model", ["example/paid", "example/text:free"])
def test_ineligible_model_never_reaches_completion(monkeypatch, image, model):
    def transport(url):
        assert url.endswith("/models")
        return {"data": [catalog_entry("example/text:free", modalities=("text",))]}

    monkeypatch.setattr(providers, "request_json", transport)
    with pytest.raises(providers.ProviderError, match="free vision list"):
        providers.OpenRouterProvider(model).answer(image, "What color?")


def test_missing_key_never_reaches_completion(monkeypatch, tmp_path, image):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    def transport(*args, **kwargs):
        pytest.fail("A request was attempted without a key.")

    monkeypatch.setattr(providers, "request_json", transport)
    with pytest.raises(providers.ProviderError, match="local .env"):
        providers.OpenRouterProvider(dotenv=tmp_path / ".env").answer(image, "What color?")


def test_ollama_uses_local_endpoint_and_maps_usage(monkeypatch, image):
    def transport(url, *, payload):
        assert url == "http://127.0.0.1:11434/api/chat"
        assert payload["model"] == "gemma3:4b"
        message = payload["messages"][0]
        assert message["content"] == "What color?"
        assert base64.b64decode(message["images"][0]) == image.read_bytes()
        return {"message": {"content": "blue"}, "prompt_eval_count": 21, "eval_count": 2}

    monkeypatch.setattr(providers, "request_json", transport)
    result = providers.OllamaProvider("gemma3:4b").answer(image, "What color?")
    assert (result.answer, result.prompt_tokens, result.completion_tokens, result.total_tokens,
            result.estimated_cost_usd) == ("blue", 21, 2, 23, 0.0)


def test_mock_cli_appends_jsonl_without_network(monkeypatch, tmp_path, capsys, image):
    def transport(*args, **kwargs):
        pytest.fail("The mock attempted to use the network.")

    monkeypatch.setattr(providers, "request_json", transport)
    log = tmp_path / "results.jsonl"
    monkeypatch.setattr(sys, "argv", ["infer", "ask", "--provider", "mock", "--image", str(image),
                                    "--question", "What color?", "--output", str(log)])
    infer.main()
    infer.main()
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert records == [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(records) == 2
    assert records[0]["answer"] == "Mock answer"
    assert records[0]["provider"] == "mock"
    assert records[0]["estimated_cost_usd"] == 0


def test_dotenv_uses_checkout_root_from_another_working_directory(monkeypatch, tmp_path):
    checkout = tmp_path / "checkout"
    package = checkout / "src" / "modelstress"
    package.mkdir(parents=True)
    (checkout / "pyproject.toml").touch()
    (checkout / ".env").write_text('export\tOPENROUTER_API_KEY = "test-value" # comment\n')
    monkeypatch.setattr(providers, "__file__", str(package / "providers.py"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "different-test-value")
    assert providers.load_openrouter_key() == "test-value"


def test_dotenv_empty_diagnostic_and_process_fallback(monkeypatch, tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.touch()
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(providers.ProviderError, match="file is empty") as error:
        providers.load_openrouter_key(dotenv)
    assert str(dotenv) in str(error.value)
    monkeypatch.setenv("OPENROUTER_API_KEY", "process-test-value")
    assert providers.load_openrouter_key(dotenv) == "process-test-value"


def test_rate_limit_headers_and_daily_quota(monkeypatch):
    monkeypatch.setattr(providers, "time", lambda: 1_800_000_000)
    assert providers.rate_limit_error({"Retry-After": "9"}, {}).retry_after == 9
    assert providers.rate_limit_error(
        {"Retry-After": "Fri, 15 Jan 2027 08:01:00 GMT"}, {}
    ).retry_after == 60
    error = providers.rate_limit_error(
        {"X-RateLimit-Reset": "1800000040000"},
        {"error": {"metadata": {"limit_source": "openrouter_free_tier_per_day"}}},
    )
    assert error.retry_after == 40
    assert error.quota_exhausted


def test_pinned_model_rejects_a_different_reported_model(monkeypatch, tmp_path, image):
    dotenv = tmp_path / ".env"
    dotenv.write_text("OPENROUTER_API_KEY=test-key\n")
    model = "example/pinned:free"
    monkeypatch.setattr(providers, "free_vision_models", lambda: [model])

    def transport(url, *, payload, api_key):
        assert payload["model"] == model
        assert payload["provider"]["allow_fallbacks"] is False
        return {
            "model": "example/different:free",
            "choices": [{"message": {"content": "blue"}}],
        }

    monkeypatch.setattr(providers, "request_json", transport)
    with pytest.raises(providers.ProviderError, match="different model"):
        providers.OpenRouterProvider(model, dotenv=dotenv).answer(image, "What color?")


@pytest.mark.parametrize("reasoning", [300, 0, None])
def test_openrouter_output_cap_and_reasoning_usage(monkeypatch, tmp_path, image, reasoning):
    dotenv = tmp_path / ".env"
    dotenv.write_text("OPENROUTER_API_KEY=test-key\n")
    usage = {"completion_tokens": 320, "cost": 0}
    if reasoning is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}

    def transport(url, *, payload, api_key):
        assert payload["max_tokens"] == 2048
        assert "reasoning" not in payload
        assert all(value == 0 for value in payload["provider"]["max_price"].values())
        return {
            "model": "example/vision:free",
            "choices": [{"message": {"content": "blue"}, "finish_reason": "stop"}],
            "usage": usage,
        }

    monkeypatch.setattr(providers, "request_json", transport)
    result = providers.OpenRouterProvider(dotenv=dotenv, max_output_tokens=2048).answer(
        image, "What color?"
    )
    assert result.reasoning_tokens == reasoning
    assert result.completion_tokens == 320
