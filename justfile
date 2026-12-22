set default-list := true

# Synchronize runtime and development dependencies from the lockfile
sync:
    uv sync --locked

# Install Python 3.14, the development environment and Git hooks
setup: sync
    uv run --locked prek install

# Check code style and formatting without changing files
lint:
    uv run --locked ruff check .
    uv run --locked ruff format --check .

# Apply code style and formatting fixes
format:
    uv run --locked ruff check . --fix
    uv run --locked ruff format .

# Check types with the project's Python environment
type-check:
    uv run --locked ty check

# Run all Git hooks — the single lint gate, never ruff directly
check:
    uv run --locked prek run --all-files

# Run the test suite (local, no network)
test:
    uv run --locked pytest

# Test suite with a coverage report (terminal + htmlcov/ + coverage.xml)
test-cov:
    uv run --locked pytest --cov --cov-report=term-missing --cov-report=html:htmlcov --cov-report=xml:coverage.xml

# Run every quality check and the tests
all:
    just lint
    just type-check
    just check
    just test

# Run the Streamlit application
run:
    uv run --locked streamlit run signpy/app/signstream.py

# Build the wheel and source distribution
build:
    uv build

# Build Sphinx documentation
docs:
    uv run --locked --group docs sphinx-build -W --keep-going docs docs/_build

# Register a Jupyter kernel for the project
install-kernel:
    uv run --locked --group notebooks python -m ipykernel install --user --name=signpy

# Build and run the Docker application
docker:
    sh .streamlit/build.sh

# Run or resume an Optuna study for one model (mlp, gru, gru_motion, histgb)
# Trials persist in data/optuna.db and are tracked in MLflow
# Usage: just tune mlp 30      # or: just tune gru_motion 30 4  (4 parallel folds)
tune model trials="20" jobs="0":
    uv run --locked python -m signpy.bench.tune --model {{model}} --trials {{trials}} --jobs {{jobs}}

# Launch the MLflow UI to compare tuning runs (http://localhost:5000)
mlflow-ui:
    uv run --locked mlflow ui --backend-store-uri sqlite:///data/mlflow.db --port 5000

# Plot the distribution of tuning scores per model from data/mlflow.db
# Writes data/tuning_distributions.html (local cache, never committed)
viz:
    uv run --locked python -m signpy.bench.viz
