# ModelStress

ModelStress is a Python project for testing how AI models perform when their input images are degraded, for example by blur or compression. The current milestone sets up the project and checks that its dependencies load.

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

The initial tests check that Python can import ModelStress, OpenCV, Pillow, NumPy, and Pandas.

## Project layout

| Path | Purpose |
| --- | --- |
| `src/modelstress/` | Python package |
| `tests/` | Automated tests |
| `pyproject.toml` | Package metadata, dependencies, and Pytest settings |
| `AGENTS.md` | Instructions for coding agents |
| `.venv/` | Local virtual environment, ignored by Git |

OpenCV and Pillow provide image-processing tools. NumPy handles arrays of pixel values, Pandas handles tabular results, and Pytest runs the tests. The headless OpenCV package supports image processing without desktop window dependencies.
