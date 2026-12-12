# Phase 7 training readiness

**Decision. Defer training.** The controlled Nemotron runs provide 92 labeled observations from 25 source images and 66 distinct image variants. The pilot budgets reuse the same images. There are no labels from the research test split.

## Split lineage and proposed alternative

The synthetic generator originally assigned 50 sources to development and 150 to research test, stratified across five task categories. It had no training or validation partition. Phase 7 inherited that development/test boundary and used seed 7101 to take two validation sources from each category's 10 development sources. That created 40 training sources, 10 validation sources, and the original 150 held-out sources. Every version of a source inherits its assignment.

A 70/15/15 split over all 200 sources would move original research-test images into ML development. The separate [development-only v1 manifest](phase7-dev-70-15-15-v1.csv) instead keeps those 150 sources locked. Seed 7201 shuffles sources within each category. Seven sources per category go to training. The remaining three per category are distributed between validation and internal test, giving 35/8/7 after rounding. The extra validation slot goes to the first three categories in alphabetical order.

| Assignment | Existing split | Proposed development-only v1 |
| --- | ---: | ---: |
| Train | 40 | 35 |
| Validation | 10 | 8 |
| Internal ML test | — | 7 |
| Locked research test | 150 | 150 |

Treat v1 as a reproducible candidate partition. Its internal test includes sources already examined in the pilot and should not be used as a blind final benchmark. The original dataset and existing feature metadata retain their current split.

## Target and inputs

Predict whether a particular **pinned model and output cap** produces a correct answer on an image and question under a fixed inference configuration. Use `target_correct=True` for correct answers and `False` for incorrect answers, explicit abstentions, and empty responses. Retain the status column to study those three failure modes separately. A pending case, API error, or rate-limit rejection has no label. The existing `failure` field has the inverse polarity for observed outcomes.

`predictor_matrix` admits only the 32 measurements computed from the image before inference. Source ID, image ID, and split are for joins and grouping. Transformation and severity are available before inference in this synthetic benchmark, but excluded from the realistic pixel-only scenario. Model and output cap define the configuration. A future pooled experiment could use them as explicit, known request inputs. Exclude the model answer, expected answer, correctness, status, token use, finish reason, latency, and cost from predictors. Fit any scaling, imputation, feature selection, and thresholds on training groups only.

## Pilot baseline coverage

The baseline tables cover the two completed, uncached pinned Nemotron pilots. Current expanded and combined coverage appears below. The mixed-model router pilot, model-screening probes, and mock runs are outside the controlled training cohort. The pinned Gemma and Muse checkpoints also contain no observed answers. The 512-token pilot's cap comes from its saved experiment configuration because the legacy CSV did not record it per row.

| Budget | Labeled rows | Unique sources | Correct | Incorrect | Abstention | Empty response |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 20 | 10 | 13 | 0 | 2 | 5 |
| 2,048 | 20 | 10 | 16 | 0 | 2 | 2 |
| Combined | 40 | 10 | 29 (72.5%) | 0 | 4 | 7 |

| Task | Unique sources | Rows at 512 | Correct at 512 | Rows at 2,048 | Correct at 2,048 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chart interpretation | 2 | 4 | 2 | 4 | 2 |
| Object counting | 2 | 4 | 3 | 4 | 4 |
| Pattern recognition | 2 | 4 | 2 | 4 | 4 |
| Spatial reasoning | 2 | 4 | 4 | 4 | 4 |
| Text recognition | 2 | 4 | 2 | 4 | 2 |

| Transformation | Combined rows | Correct | Unique sources |
| --- | ---: | ---: | ---: |
| Original | 20 | 20 | 10 |
| Blur level 4 | 20 | 9 | 10 |
| Blur levels 1–3, noise, brightness, resolution, JPEG | 0 | 0 | 0 |

| Split assignment | Labeled rows | Unique labeled sources | Correct |
| --- | ---: | ---: | ---: |
| Existing train | 32 | 8 | 24 |
| Existing validation | 8 | 2 | 5 |
| Existing held-out test | 0 | 0 | 0 |
| Proposed v1 train | 28 | 7 | 21 |
| Proposed v1 validation | 4 | 1 | 3 |
| Proposed v1 internal test | 8 | 2 | 5 |
| Proposed v1 locked research test | 0 | 0 | 0 |

## Updated coverage after resumption

The expanded run contributed **52 valid labels** from **20 sources**. Across the pilots and expanded run, **74 of 92** outcomes were correct. This total counts outcome rows across runs. Repeated sources and variants are dependent and remain grouped. Operational failures and pending cases have no label.

### Outcome by budget

| max_output_tokens | status | labeled_rows | sources | correct |
| --- | --- | --- | --- | --- |
| 512 | abstention | 2 | 2 | 0 |
| 512 | correct | 13 | 10 | 13 |
| 512 | empty_response | 5 | 5 | 0 |
| 2048 | abstention | 6 | 3 | 0 |
| 2048 | correct | 61 | 25 | 61 |
| 2048 | empty_response | 3 | 3 | 0 |
| 2048 | incorrect | 2 | 2 | 0 |

### Task coverage

| category | labeled_rows | sources | correct |
| --- | --- | --- | --- |
| chart_interpretation | 16 | 4 | 9 |
| object_counting | 20 | 4 | 19 |
| pattern_recognition | 14 | 5 | 12 |
| spatial_reasoning | 19 | 6 | 19 |
| text_recognition | 23 | 6 | 15 |

### Transformation coverage

| transformation | severity | labeled_rows | sources | correct |
| --- | --- | --- | --- | --- |
| blur | 1 | 8 | 8 | 8 |
| blur | 2 | 12 | 12 | 12 |
| blur | 3 | 11 | 11 | 10 |
| blur | 4 | 29 | 16 | 13 |
| clean | 0 | 32 | 19 | 31 |

### Existing split coverage

| ml_split | labeled_rows | sources | correct |
| --- | --- | --- | --- |
| train | 77 | 22 | 64 |
| validation | 15 | 3 | 10 |

### Proposed split coverage

| proposed_split | labeled_rows | sources | correct |
| --- | --- | --- | --- |
| internal_test | 20 | 4 | 13 |
| train | 64 | 19 | 54 |
| validation | 8 | 2 | 7 |

The held-out research test split still has zero labeled sources. These interim development observations remain insufficient for a blind predictor evaluation.

## Repeated evaluations and collection plan

Keep one row per image and run. Store a unique run ID, model, and output cap with every outcome. The audit helper rejects duplicate run IDs, duplicate image identities within one run, and mismatched recorded model or budget values. It excludes cache hits because they replay previous measurements. A fresh repeat gets a new run ID, and all repeats, variants, and budgets for one source stay in the same partition. Report per-budget performance before considering a pooled predictor.

1. Complete the 20-source expanded blur sweep at the pinned 2,048-token cap. Use it to check annotation, outcome, and coverage assumptions. Twenty source groups still give a small statistical sample.
2. Collect labels on more independent development sources across all five tasks. Cover clean images, mild through severe blur, and then other degradation types in balanced batches. Start with one pinned configuration. Use a small deliberately repeated subset to estimate response variability and track operational failures separately.
3. Reserve newly generated sources for a blind ML evaluation. Freeze grouping, configurations, preprocessing, and evaluation metrics before collecting final holdout results. Leave the existing 150 research-test sources locked until a final evaluation protocol is agreed. Set a source-level precision goal and plan collection around its confidence interval and observed failure prevalence rather than the raw number of image variants.
4. Once there are enough sources with both outcomes, use grouped cross-validation for development and report held-out discrimination, calibration, and source-level uncertainty. Compare against a simple prevalence baseline. Collect within approved free quotas and resume from checkpoints as needed.

The split is reproducible with `development_split` and the labeled cohort with `controlled_observations` in [readiness.py](../src/modelstress/readiness.py). No training or API calls were made for this audit.
