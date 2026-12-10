# ModelStress

**A reproducible benchmark for vision-language models under image degradation.**

Images in production arrive blurred, compressed, dark, noisy, or downsampled. A model that answers correctly on a clean image may give the wrong answer, abstain, or run out of output tokens on a degraded copy. ModelStress holds the question and expected answer constant across image variants so those failure modes can be measured separately.

The repository combines a synthetic benchmark generator, a resumable evaluation runner, and a statistical analysis notebook. Two fixed-model blur pilots are complete. The expanded 100-case experiment is **paused after a free-quota rejection, with no completed model responses**.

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

The pilot used synthetic development images, with only two sources per task. A single generation per condition leaves run-to-run variability unmeasured. The baseline lacks reasoning-token counts, and the source-level bootstrap can give coarse intervals on samples this small. The category charts are descriptive. The expanded run has no observed accuracy, token-use, or latency measurements.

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
6. **Expand the severity study.** The published plan samples four development images per category using seed `6101` and shuffles their five conditions using seed `6209`. The first request hit the free quota. The remaining work is checkpointed.

[Dataset and experiment settings](data/evaluation/experiments.json) · [Expanded plan](data/evaluation/blur-phase6-plan.json) · [Expanded settings](data/evaluation/blur-phase6-config.json) · [Coverage summary](data/evaluation/blur-phase6-summary.csv)

## Install and reproduce

From the repository root with Python 3.11 or newer:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,analysis]"
```

On Windows PowerShell, create the environment with `py -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1`.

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
  --max-output-tokens 2048 --max-spend 0 --max-requests 101 \
  --request-delay 6 --rate-retries 0
```

The attempt limit includes the saved quota rejection. After the CSV changes, rerun the notebook to refresh the coverage, severity comparisons, and figures.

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
| Paused | Expanded 100-case development blur study, blocked by free API quota |
| Planned | Complete the severity study, then evaluate the held-out test split |
| Planned | Repeat conditions to estimate generation variability, compare pinned models, and extend the study to the other degradation types |

[MIT License](LICENSE)
