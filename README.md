# ModelStress

ModelStress is a Python project for testing how AI models perform when their input images are degraded, for example by blur or compression. The project includes a synthetic dataset generator for creating labeled input images.

## Set up locally

From the repository root, use Python 3.11 or newer to create a virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

On Windows PowerShell, use `py -m venv .venv` to create the environment and `.venv\Scripts\Activate.ps1` to activate it. Then run the same install command.

The virtual environment keeps this project's packages separate from other Python projects. The editable install lets Python pick up changes in `src/modelstress/` without reinstalling the package. The `dev` extra installs Pytest along with the project dependencies.

## Run the tests

```sh
python -m pytest
```

The tests check dependency imports, dataset structure, image uniqueness, seed reproducibility, and labels recovered from rendered images.

## Project layout

| Path | Purpose |
| --- | --- |
| `src/modelstress/` | Python package |
| `tests/` | Automated tests |
| `pyproject.toml` | Package metadata, dependencies, and Pytest settings |
| `AGENTS.md` | Instructions for coding agents |
| `.venv/` | Local virtual environment, ignored by Git |

OpenCV and Pillow provide image-processing tools. NumPy handles arrays of pixel values, Pandas handles tabular results, and Pytest runs the tests. The headless OpenCV package supports image processing without desktop window dependencies.

## Generate and inspect the dataset

From the repository root with the virtual environment active, run:

```sh
python -m modelstress.dataset
```

The generator saves 200 PNGs under `data/generated/`. Each split has folders for object counting, spatial reasoning, chart interpretation, text recognition, and pattern recognition.

| Split | Images per category | Total images | Default seed |
| --- | ---: | ---: | ---: |
| `dev` | 10 | 50 | 4101 |
| `test` | 30 | 150 | 8209 |

Use the development split to try ideas and the test split for final evaluation. The generator skips exact duplicate images across the dataset. Each category folder contains an `annotations.json` file. Find a row's `image` filename in the same folder and open the PNG in your image viewer. The row gives you the corresponding `question` and expected `answer` as text. You can start with `data/generated/dev/object_counting/`.

`data/generated/dataset.json` records the seeds and split sizes. Use the same seeds and Python and Pillow versions to reproduce the output. To generate into a different folder, use:

```sh
python -m modelstress.dataset --output data/another-run --dev-seed 4101 --test-seed 8209
```

Choose a new or empty output folder for each run. Git ignores the default generated folder.

## Transform the dataset

After generating the source images, run:

```sh
python -m modelstress.transform
```

The engine uses OpenCV to create 20 variants per original. It applies each transformation independently at levels 1 through 4, from mildest to strongest.

| Transformation | Level 1 | Level 2 | Level 3 | Level 4 |
| --- | ---: | ---: | ---: | ---: |
| Gaussian blur (sigma in pixels) | 1.5 | 3 | 6 | 12 |
| Gaussian noise (standard deviation on a 0–255 scale) | 8 | 18 | 35 | 60 |
| Brightness multiplier | 0.8 | 0.6 | 0.4 | 0.2 |
| Resolution scale per dimension | 0.75 | 0.5 | 0.25 | 0.125 |
| JPEG quality | 70 | 40 | 20 | 5 |

The output goes to `data/transformed/` and preserves the source split and category folders. Each image filename contains its original ID, transformation, and severity. Each category's `annotations.json` also records these fields, the settings used, and the original question and answer. The JPEG variants are saved as `.jpg`. The other variants are PNGs, and reduced-resolution PNGs retain their smaller dimensions.

Open a grid in `data/transformed/comparisons/` to see one development example per category. Each row puts an original next to all four severity levels. The resolution row enlarges its lower-resolution examples for easier viewing.

The default noise seed is `2026`. Use `--seed` to change it, `--source` to select an existing generated dataset, or `--output` to select a new destination for another run. The default output folder is ignored by Git.

## Ask a vision model

Save the `OPENROUTER_API_KEY` assignment in the local `.env` file at the repository root. An editable checkout resolves this file from the repository even when launched from another working directory. If the file has no usable key, ModelStress checks the process environment. Run these commands from the root with the virtual environment active:

```sh
python -m modelstress.infer list-models
python -m modelstress.infer ask \
  --image data/generated/dev/object_counting/dev_object_counting_001.png \
  --question "How many triangles are in the image?" \
  --output data/inference/sample.jsonl
```

The default, `openrouter/free`, selects an available free model that accepts images. To compare a specific model across runs, add `--model` followed by an ID from `list-models`, such as `google/gemma-4-31b-it:free` when listed. ModelStress checks explicit IDs against the live catalog and sets zero price caps for prompts, completions, images, and requests. The catalog lookup needs no API key. [OpenRouter free model routing](https://openrouter.ai/openrouter/free) · [OpenRouter price caps](https://openrouter.ai/docs/guides/routing/provider-selection#max-price)

Add `--provider mock` for a fixed answer without an API call. For local inference, start Ollama with cloud features disabled, install a local vision model, and add `--provider ollama --model gemma3:4b` or use the tag of another installed vision model. ModelStress connects to Ollama on port 11434. [Ollama cloud settings](https://github.com/ollama/ollama/blob/main/docs/faq.mdx#how-do-i-disable-ollamas-cloud-features) · [Ollama chat API](https://docs.ollama.com/api/chat)

The command prints one JSON record with the image, question, requested and reported model, answer, response time in seconds, token counts, and estimated cost in USD. `--output` also appends that record to a JSON Lines file. Missing provider token counts appear as `null`. Python callers can use the same `VisionProvider.answer(image, question)` interface with any of the three provider classes in `modelstress.providers`.

## Run an evaluation experiment

Prepare a plan from the repository root. This example takes the first two development originals in each category by ID, then pairs each with its level-4 blur variant. It produces 20 evaluations from 10 source images and makes no inference calls.

```sh
python -m modelstress.evaluate prepare --split dev --per-category 2 \
  --transformation blur --severity 4 --plan data/evaluation/pilot.json
python -m modelstress.evaluate run --plan data/evaluation/pilot.json \
  --output data/evaluation/mock.csv --provider mock --mock-answer 3
```

For a real model, use the same plan and a different output CSV. The following command uses OpenRouter's free vision router. Add `--model` with an ID from `python -m modelstress.infer list-models` to evaluate a specific free model.

```sh
python -m modelstress.evaluate run --plan data/evaluation/pilot.json \
  --output data/evaluation/openrouter.csv --provider openrouter \
  --max-spend 0 --max-requests 20
```

Use `--provider ollama --model <local-vision-tag>` for local inference. For other plans, use `--split test` for held-out images, omit `--per-category` to include the whole split, or omit `--transformation` for a clean-only experiment. Choose a new plan path when preparing another plan.

The CSV includes the original image ID, condition, model answer, expected answer, response time, usage, estimated cost, and status. The runner asks for a short answer or `ABSTAIN`. It scores normalized exact matches, tolerating case, surrounding punctuation, and number words from zero to ten. The `correct` column is blank for `api_error` and `abstention`, which are tracked separately from `incorrect`.

Resume with the same plan, model, CSV path, and SQLite state file. Completed cases are kept. Add `--retry-errors` to retry API errors. The SQLite file checkpoints each result and caches successful provider responses by provider, requested model, image bytes, and prompt. A new CSV can reuse those responses at no additional cost. Use a different `--state` and output path for a fresh measurement, especially when benchmarking a router that can select different models. Cached rows retain the original response time and cost and show zero in `run_cost_usd`.

The default dollar limit is zero, and the OpenRouter provider enforces zero prices before each inference request. If a provider unexpectedly reports spend over the configured limit, the runner records that response and stops before the next uncached request. `--max-requests` limits lifetime uncached attempts for that experiment, including API errors. Raise it and rerun to continue a paused experiment.

### Pinned free-model runs and rate limits

For a paired comparison, use an explicit free vision model ID from `python -m modelstress.infer list-models`. OpenRouter fallback is disabled and a response reporting a different model is rejected. Use a separate CSV from any router experiment.

```sh
python -m modelstress.evaluate run --plan data/evaluation/pilot.json \
  --output data/evaluation/openrouter-gemma-4-31b.csv --provider openrouter \
  --model google/gemma-4-31b-it:free --max-spend 0 --max-requests 24 \
  --request-delay 4 --rate-retries 2 --backoff-base 5 --max-retry-wait 30
```

The runner waits between uncached requests. On HTTP 429, it doubles the backoff on each retry and honors longer server wait hints. It checkpoints and pauses when the service indicates quota exhaustion, the wait exceeds `--max-retry-wait`, or the retry budget runs out. Rerun the same command after the cooldown or quota reset. Every retry counts toward `--max-requests`. The CSV tracks retries, and a pending rate-limited case uses status `rate_limited`.

An explicit refusal or uncertainty response uses status `abstention`. A completion without visible answer text uses `empty_response`. OpenRouter's reported finish reason is available in the CSV to help diagnose truncated or blank completions.

### Compare OpenRouter output limits

The default output cap is 512 tokens. Pass `--max-output-tokens 2048` and choose a separate output CSV to compare a higher cap on the same plan and model. The cache distinguishes output caps. The CSV logs the configured cap and the provider's reasoning token count when available. A blank reasoning-token field means the count was unavailable, including in earlier results saved before this field was recorded.

The published pilot plan and run settings are in `data/evaluation/pilot.json` and `data/evaluation/experiments.json`. Regenerate `data/generated/` and `data/transformed/` with the commands above before running the published plan. Use a new CSV filename for a fresh run. Generated images and local SQLite checkpoints are ignored by Git.
