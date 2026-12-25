# ModelStress

**A reproducible benchmark for vision-language models under image degradation.**

Images in production arrive blurred, compressed, dark, noisy, or downsampled. A model that answers correctly on a clean image may give the wrong answer, abstain, or run out of output tokens on a degraded copy. ModelStress holds the question and expected answer constant across image variants so those failure modes can be measured separately.

The repository combines a synthetic benchmark generator, a resumable evaluation runner, and a statistical analysis notebook. Two fixed-model blur pilots are complete. The expanded 100-case experiment is **at 52 of 100 observed model responses**.

## Research questions

- How does accuracy change as blur increases for the same source image?
- Does a larger output budget recover answers that were cut off, and how much latency does it add?
- Which tasks are most sensitive, and how often does a degradation lead to a wrong answer, an abstention, or an empty response?

## Preliminary results

The two completed pilots each evaluated 10 development images in their original and strongest-blur conditions. Both runs pinned `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` and kept the images, prompts, and request settings fixed apart from the output cap. Both recorded **$0.00 cost** and no API errors.

| Metric | 512-token cap | 2,048-token cap |
| --- | ---: | ---: |
| Original accuracy | 10/10 | 10/10 |
| Blur level 4 accuracy | 3/10 | 6/10 |
| Blurred abstentions | 2/10 | 2/10 |
| Blurred empty responses | 5/10 | 2/10 |
| Mean completion tokens, blurred | 357.2 | 639.1 |
| Mean reasoning tokens, blurred | Unrecorded | 635.4 |
| Mean response time, blurred | 3.55 s | 6.00 s |

Three previously blank blurred answers became correct at the higher cap. The five baseline blanks each hit the 512-token limit. At 2,048 tokens, both remaining blanks spent their entire completion budget on reasoning. The results show that output truncation affected this pilot's measured blur performance. They also show the latency cost of the higher cap.

![Grouped bars comparing original and level-4 blur accuracy at both output budgets](reports/figures/original_vs_blurred.png)

<details>
<summary>Five additional research charts</summary>

#### Accuracy and uncertainty by output budget

![Accuracy by output budget with source-level bootstrap intervals](reports/figures/accuracy_vs_budget.png)

#### Mean response time by output budget

![Mean response time for original and blurred images at both token caps](reports/figures/latency_vs_budget.png)

#### Reasoning and completion token use

![Reasoning and completion tokens by cap and condition, with baseline reasoning unrecorded](reports/figures/token_consumption.png)

#### Abstentions and empty responses

![Abstention and empty-response rates by cap and image condition](reports/figures/abstention_and_empty_rates.png)

#### Accuracy by task category

![Accuracy by task category, condition, and token cap](reports/figures/task_category_accuracy.png)

</details>

The paired gain on blurred images was **30 percentage points**, with a **95% source-level bootstrap interval of 0 to 60 points**. The two-sided exact McNemar test gave **p = 0.25** from three improvements and zero regressions. This pilot did not establish statistical significance at the 0.05 level.

The pilot used synthetic development images, with only two sources per task. A single generation per condition leaves run-to-run variability unmeasured. The baseline lacks reasoning-token counts, and the source-level bootstrap can give coarse intervals on samples this small. The category charts are descriptive. Expanded-run measurements are interim until the planned cases are complete.

[512-token results](data/evaluation/openrouter-nemotron-nano-omni.csv) · [2,048-token results](data/evaluation/openrouter-nemotron-nano-omni-2048.csv) · [Analysis notebook](notebooks/phase6_blur_analysis.ipynb)

## System architecture

```mermaid
flowchart LR
    A["Seeded image and label generator"] --> B["Development and test datasets"]
    B --> C["OpenCV degradation engine"]
    B --> D["Experiment plan"]
    C --> D
    D --> E["Resumable evaluation runner"]
    E --> F["Model provider interface"]
    F --> G["OpenRouter / Ollama / Mock"]
    G --> E
    E <--> H["SQLite checkpoints and cache"]
    E --> I["Results CSV"]
    D --> J["Pandas, NumPy and SciPy"]
    I --> J
    J --> K["Jupyter notebook and Matplotlib charts"]
```

| Technology | Engineering and data science work |
| --- | --- |
| Python, Pillow, OpenCV | Seeded image generation, answer annotations, and controlled degradations |
| OpenRouter, Ollama, mock provider | Multimodal request handling, model pinning, free-tier safeguards, and offline testing |
| SQLite, JSON, CSV | Resumable runs, cache isolation by output cap, versioned plans, and auditable results |
| Pandas, NumPy, SciPy | Outcome accounting, paired statistics, effect sizes, and source-level bootstrap intervals |
| Matplotlib, Jupyter, Pytest | Reproducible figures, documented analysis, and automated regression tests |

## Experimental methodology

1. **Generate the benchmark.** Create 200 labeled images across object counting, spatial reasoning, chart interpretation, text recognition, and pattern recognition. The development split has 50 images and the held-out test split has 150. Their default seeds are `4101` and `8209`.
2. **Create matched variants.** Apply Gaussian blur, noise, dimming, downsampling, and JPEG compression independently at four severities. Gaussian blur uses sigma values of 1.5, 3, 6, and 12 pixels. Every variant keeps the original question, answer, and source ID.
3. **Evaluate pinned conditions.** Request a short answer or `ABSTAIN`, grade by normalized exact match, and record response time, token counts, and outcome. The runner enforces zero prices on OpenRouter requests, rejects a mismatched model ID, and checkpoints when it must pause.
4. **Preserve the denominator.** Incorrect answers, explicit abstentions, and empty completions count as non-correct model outcomes. Pending cases, rate-limit pauses, and API errors are listed separately and excluded from accuracy. An unobserved condition has blank metrics.
5. **Pair by source image.** Resample independent source images 10,000 times for percentile bootstrap intervals. Use the exact McNemar test for changes in paired binary outcomes and report accuracy differences in percentage points. These comparisons are exploratory.
6. **Expand the severity study.** The published plan samples four development images per category using seed `6101` and shuffles their five conditions using seed `6209`. The first request hit the free quota. Resumed responses and any remaining work are checkpointed.

[Dataset and experiment settings](data/evaluation/experiments.json) · [Expanded plan](data/evaluation/blur-phase6-plan.json) · [Expanded settings](data/evaluation/blur-phase6-config.json) · [Coverage summary](data/evaluation/blur-phase6-summary.csv)

## Install and reproduce

From the repository root with Python 3.11 or newer:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,analysis]"
```

On Windows PowerShell, create the environment with `py -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1`.

The `dev` extra includes the image generator. To install just the generator dependencies alongside the core package, use `python -m pip install -e ".[generation]"`.

### Rebuild the published analysis offline

The repository includes the plans and result CSVs. The notebook regenerates the figures locally and makes no model requests.

```sh
jupyter nbconvert --to notebook --execute --inplace notebooks/phase6_blur_analysis.ipynb
```

### Rebuild images and run a local smoke test

```sh
python -m modelstress.dataset
python -m modelstress.transform
python -m modelstress.evaluate run --plan data/evaluation/pilot.json \
  --output data/evaluation/local-smoke.csv --provider mock
```

Generated images and SQLite state stay local. Experimental CSVs, plans, and analysis figures are included in Git. Use fresh destination paths for new measurements.

### Resume the expanded experiment

Once the free quota is available, set `OPENROUTER_API_KEY` in the local, ignored `.env` file and run the following. Reuse the same CSV and local SQLite state to resume an existing run. On a fresh clone, choose a new output CSV path because the published checkpoint CSV comes without its local SQLite state.

```sh
python -m modelstress.evaluate run --plan data/evaluation/blur-phase6-plan.json \
  --output data/evaluation/blur-phase6-results.csv --state data/evaluation/blur-phase6.sqlite \
  --provider openrouter --model nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free \
  --max-output-tokens 2048 --max-spend 0 --max-requests 102 \
  --request-delay 6 --rate-retries 0
```

The attempt limit accounts for the two saved quota rejections. After the CSV changes, rerun the notebook to refresh the coverage, severity comparisons, and figures.

### Automated tests

```sh
python -m pytest
```

The tests cover dataset reproducibility, degradation severity, model request handling with mock transports, checkpoint resumption, rate limits, cache isolation, and statistical analysis. The suite makes no live inference requests.

## Phase 7 · Image features

Generate the feature tables and exploratory plot from the local image datasets. Use the installation commands above with the analysis extra for Matplotlib.

```sh
python -m modelstress.features extract --figure reports/figures/phase7_feature_profiles.png
python -m modelstress.features join \
  --evaluation data/evaluation/openrouter-nemotron-nano-omni-2048.csv \
  --output data/features/nemotron-2048-labeled.csv
```

`data/features/features.csv` contains 32 pixel-derived measurements per image and a stable `image_id` for joins. `metadata.csv` separately stores source ID, task category, transformation, severity, file path, and split. This keeps metadata available for subgroup analysis and later comparisons with pixel-only predictors. Use `FEATURE_COLUMNS` as the pixel-only input allowlist. Evaluation status, token cap, latency, and model ID in a joined file are outcome or experiment context.

| Image feature | Potential failure signal |
| --- | --- |
| Laplacian variance | Low sharpness can make text and boundaries hard to resolve. |
| Mean brightness | Dark inputs can obscure features. Very bright inputs can wash them out. |
| Grayscale contrast | Low intensity variation can make foreground and background blend together. |
| Noise estimate | Fine-scale noise can compete with genuine detail. The diagonal-detail median absolute deviation is a proxy and can respond to texture too. |
| Edge density | Too few detected edges can signal lost structure. Noise can also create spurious edges. |
| Grayscale entropy | A narrow intensity distribution can indicate lost detail. Noise can also raise entropy. |
| Width and height | Small dimensions limit the available pixels per glyph or object. |
| RGB histograms | Eight normalized bins per channel capture shifts in color and intensity that may matter when hue conveys the answer. |

The split uses seed `7101`, holds all 150 existing test sources out, and assigns 40 development sources to training and 10 to validation, stratified by task. All versions of a source stay in the same split. The join accepts one real-model evaluation CSV at a time. Correct answers get `failure=False`; incorrect answers, abstentions, and empty responses get `failure=True`. Pending cases, API errors, and rate limits have blank labels. Feature extraction and joining run offline. The derived tables are ignored by Git, and no predictive model has been trained.

The exploratory chart uses training images only.

[Exploratory feature profiles](reports/figures/phase7_feature_profiles.png)

The [training-readiness audit](reports/phase7-training-readiness.md) documents label coverage, input leakage checks, and a separate development-only split proposal.

## Project status and roadmap

| Status | Scope |
| --- | --- |
| Completed | Dataset generation, degradation engine, provider integration, evaluation runner, two 20-case fixed-model pilots, statistical analysis pipeline, and Phase 7 feature extraction and data preparation |
| In progress | Expanded 100-case development blur study, 52 observed model responses |
| Planned | Complete the severity study, then evaluate the held-out test split |
| Planned | Repeat conditions to estimate generation variability, compare pinned models, and extend the study to the other degradation types |

[MIT License](LICENSE)

## Phase 8 · Research API

The FastAPI backend serves a read-only view of the local benchmark. SQLAlchemy builds a separate SQLite index from all 4,200 image records, published experiment plans and results, and feature tables when available. The 3,150 research-test records live in a separate locked table. Pydantic schemas document the public response fields. The backend never starts an inference run.

With the project virtual environment active, run these commands from the repository root:

```sh
python -m pip install -e ".[dev,analysis,backend]"
python -m modelstress.backend import
python -m uvicorn modelstress.backend:app --host 127.0.0.1 --port 8000
```

On a fresh clone, first regenerate the images with `python -m modelstress.dataset` and `python -m modelstress.transform`. Run `python -m modelstress.features extract` if you want the feature endpoint populated. Open `http://127.0.0.1:8000/docs` for interactive Swagger documentation or `/openapi.json` for the schema.

| Route | Returns |
| --- | --- |
| `GET /dataset` | Development images filtered by category, transformation, and severity |
| `GET /dataset/coverage` | Counts for the full index and its development and locked partitions |
| `GET /dataset/{image_id}/image` | PNG or JPEG bytes for an indexed development image |
| `GET /dataset/{image_id}/features` | The 32 pixel measurements, when imported |
| `GET /experiments` and `GET /experiments/{id}` | Experiment configuration and progress |
| `GET /experiments/{id}/results` | Ordered evaluations and sanitized answers, filtered by status, model, category, degradation, or severity |
| `GET /dataset/{image_id}/outcomes` | Recorded real-model outcomes for a development image |
| `GET /experiments/{id}/accuracy` | Observed accuracy and coverage by severity |
| `GET /experiments/{id}/usage` | Reasoning tokens, completion tokens, and latency summaries |
| `GET /analysis/token-budgets` | Comparison of the controlled 512- and 2,048-token pilots |
| `GET /analysis/token-budgets/paired` | Matched-source effect sizes, bootstrap intervals, and exact McNemar tests |
| `GET /analysis/training-readiness` | Uncached controlled outcome coverage, class balance, and research holdout status |
| `GET /analysis/features/{feature}` | Development-image feature histogram |

List endpoints accept `limit` (1–100) and `offset`. After an evaluation advances, rerun `python -m modelstress.backend import`. The importer reads committed rows from the matching local checkpoint when present and uses the saved CSV otherwise. It atomically refreshes the index without duplicating records or writing to source artifacts. The index is ignored by Git under `data/backend/`.

The API uses indexed image IDs and validates resolved image paths against the development directories. It excludes research-test images, features, and outcomes from API responses, and redacts credential-like text and private paths in answers. Raw provider errors and source filesystem paths are omitted. Pending, rate-limited, and API-error cases remain visible but are excluded from accuracy. Missing measurements are returned as `null`. Run the API on loopback for local use.

```sh
python -m pytest tests/test_backend.py
python -m pytest
```

The API tests use an in-process FastAPI client and temporary SQLite database.

## Phase 9 · Local research dashboard

The React and TypeScript dashboard uses Vite, Tailwind CSS, and Plotly. Its five pages cover the study overview, image comparisons, experiment records, research analytics, and ML readiness. It reads the existing FastAPI index. The dashboard has no inference controls.

With Python 3.11+ and Node.js 22.22.2+, 24.15.0+ or 26+ installed, start FastAPI in one terminal from the repository root. The frontend tests use jsdom 31.3.0 with the patched parse5 8.1.1. [parse5 advisory](https://github.com/advisories/GHSA-wp8c-jm64-5g84)

```sh
source .venv/bin/activate
python -m pip install -e ".[dev,analysis,backend]"
python -m modelstress.backend import
python -m uvicorn modelstress.backend:app --host 127.0.0.1 --port 8000
```

On a fresh clone, run `python -m modelstress.dataset`, `python -m modelstress.transform`, and `python -m modelstress.features extract` after installing dependencies and before importing. This populates the dataset, measurements, and feature distributions. The import reads saved results and checkpoints locally.

In a second terminal, from the repository root:

```sh
npm --prefix frontend ci
npm --prefix frontend run dev
```

Open `http://127.0.0.1:5173`. Vite proxies same-origin `/api` requests to the local FastAPI instance. Both servers bind to loopback. The browser needs no API key. The API returns development images only and redacts credential-like answer text. When evaluation files advance, reimport and reload the dashboard.

Run `npm --prefix frontend test` for UI tests and `npm --prefix frontend run build` for the TypeScript and production build checks. To inspect the production build locally with FastAPI still running, run `npm --prefix frontend run preview` and open `http://127.0.0.1:4173`.

## Phase 10 · Production staging

```mermaid
flowchart LR
    Browser -->|Same-origin HTTP on loopback| Gateway["Non-root Nginx · frontend assets"]
    Gateway -->|GET /api · internal network| API["Non-root FastAPI · public read-only mode"]
    API --> Index["Immutable SQLite index"]
    API --> Images["Development images only"]
    Results["Published plans and result CSVs"] --> Build["Offline snapshot build"]
    Build --> Index
    Build --> Images
```

### Start from a clean checkout

With Docker Engine or Docker Desktop and Docker Compose v2 installed, run from the repository root:

```sh
docker compose --env-file /dev/null up --build --wait
```

Open **http://127.0.0.1:8080**. No key or local Python or Node installation is needed for the container build. The only published port is the loopback gateway. Compose uses an internal network for FastAPI and gives both services read-only filesystems, non-root users, health checks, dropped capabilities, and restart policies. The API opens SQLite in immutable read-only mode. Nginx permits GET and HEAD only, strips authorization and cookies from upstream requests, and applies a same-origin Content Security Policy and response hardening headers. Public mode disables API documentation. TLS termination is a hosting concern. The loopback staging URL uses HTTP.

The backend build creates only the 50 development originals and their 1,000 degraded variants. It extracts 32 features per image and imports the checked-in development outcomes with networking disabled for snapshot generation. The final image contains development image bytes and a serving index. The 150 held-out originals and 3,150 total held-out image records are represented by aggregate counts alone. The build-context allowlist excludes local datasets, SQLite checkpoints, and `.env`. Source CSVs remain outside the serving image.

```sh
python3 deploy/smoke.py
docker compose --env-file /dev/null down
```

### Pillow security status

The public image serves precomputed images and measurements. The build stage installs Pillow separately for synthetic image generation. A runtime check fails the build if the serving interpreter can import Pillow.

The full development audit still flags **CVE-2026-137940**. Pillow versions before 13.1.0 can crash when ImageMath divides or takes the remainder of the minimum signed 32-bit pixel value by −1. The generator draws RGB images in memory and saves PNGs. It has no ImageMath operations or untrusted TIFF input. Keep the research pipeline limited to trusted inputs. [Pillow advisory](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9)

As of December 24, 2026, PyPI offers Pillow 13.0.0. The upstream fix is in development. The snapshot build retains the tested renderer to reproduce the published images. Once 13.1.0 is released, verify the generated images against the existing benchmark before updating the renderer pin. Rerun the full audit and tests. [PyPI releases](https://pypi.org/project/pillow/#history) · [Upstream fix](https://github.com/python-pillow/Pillow/commit/f1d7ae17507a9131ee5f7599dd045a6ef4d40e08)

### Refresh results and measure the containers

Finish or resume the experiment in the research environment, then review and update its published result CSV and summary. Rebuild and replace the staging containers with the same `up --build --wait` command. The image build uses the published CSV snapshot. It never opens a local experiment checkpoint or starts a model evaluation. If you add a new experiment, add its reviewed plan and CSV to the importer and Docker context allowlist before rebuilding.

```sh
docker image inspect modelstress-backend:staging modelstress-frontend:staging \
  --format '{{join .RepoTags ", "}} {{.Size}} bytes'
docker stats --no-stream
python3 deploy/smoke.py --load-seconds 12
```

Sample `docker stats` during the workload from a second terminal. The [CI workflow](.github/workflows/ci.yml) runs tests, linting, frontend type and build checks, dependency audits, local Compose builds, container smoke tests, resource sampling, and image vulnerability and secret scans. It does not publish images or deploy the site.

### Local resource measurements

The native macOS run used the production frontend assets, Nginx configuration with loopback paths, and the public-mode backend with the same SQLite snapshot. It started in about **1.0 second** after the snapshot was ready. Snapshot generation took about **32 seconds** on this machine. The load sample used four concurrent clients covering the frontend shell, severity accuracy, dataset listing, and training readiness for 12 seconds. It excludes large image downloads and is a local loopback measurement.

| Component | Warm idle RSS | Peak RSS | Mean CPU during sample, one core = 100% |
| --- | ---: | ---: | ---: |
| FastAPI | 184 MiB | 207 MiB | 131% |
| Nginx master and worker combined | 4.5 MiB | 4.6 MiB | 20% |

The sample served about 4,172 requests per second locally. Development image directories used about **131 MiB**, the SQLite index **1.5 MiB**, and frontend assets **1.4 MiB**. These measurements exclude the Python environment, base images, and OS layers. Docker Engine was unavailable on the review machine. Final container image sizes, Linux container resource usage, and actual Compose startup remain to be measured on a Docker host or by CI.

### Hosting evaluation

| Option | Fit and trade-offs |
| --- | --- |
| Render Free web service | Best candidate for the full interactive portfolio if the proxy and API are packaged as one service to preserve same-origin routing. Free compute provides 512 MB RAM and 0.1 CPU. It sleeps after 15 idle minutes and can take about a minute to wake. There are 750 free instance hours per workspace per month, ephemeral storage, and 5 GB monthly outbound bandwidth on the current Hobby plan. The immutable snapshot fits the storage model. The single-service package and hosted performance still need validation. [Free service limits](https://render.com/docs/free) · [Compute plans](https://render.com/docs/compute-plans) · [Bandwidth](https://render.com/docs/outbound-bandwidth) |
| Cloudflare Pages or GitHub Pages | Good for an always-available static portfolio companion with screenshots and published findings. Static hosting cannot run these FastAPI/SQLite containers. Cloudflare Pages static requests are free and unlimited. A proxy function would consume Workers quota. GitHub Pages has a soft bandwidth limit of 100 GB per month and a 1 GB published site limit. [Cloudflare Pages pricing](https://developers.cloudflare.com/pages/functions/pricing/) · [Workers limits](https://developers.cloudflare.com/workers/platform/limits/) · [GitHub Pages limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits) |
| Fly.io trial | Useful for an evaluation with a short lifetime. The trial lasts up to seven days and includes two VM hours, with automatic trial machine stops. An ongoing recruiter link would require a paid plan. [Fly.io trial](https://fly.io/docs/about/free-trial/) |
| AWS | Lightsail Containers offers an HTTPS endpoint and predictable pricing. At review time the Nano node listed $7/month, 512 MB RAM, 0.25 shared vCPU, and 500 GB monthly transfer per container service. ECS Express Mode is the managed alternative for new accounts, with charges for underlying resources. App Runner is closed to new customers. AWS credits are temporary and eligibility varies. [Lightsail pricing](https://aws.amazon.com/lightsail/pricing/) · [AWS container services](https://docs.aws.amazon.com/decision-guides/latest/decision-guides/choosing-aws-container-service.html) · [AWS Free Tier](https://docs.aws.amazon.com/us_en/awsaccountbilling/latest/aboutv2/free-tier.html) |

For a recruiter-facing portfolio, start with a static project summary as a fallback and validate a single-service Render build for the interactive link before sharing it. The cold-start delay is more significant for a first visit than the native process startup measurement. Measure hosted image traffic and response time before deciding whether to pay for always-on hosting. No hosting resources have been provisioned.
