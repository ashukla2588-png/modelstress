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
