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

# Run the Gradio application (http://localhost:7860)
run:
    uv run --locked python -m signpy.app.web

# Build the wheel and source distribution
build:
    uv build

# Register a Jupyter kernel for the project
install-kernel:
    uv run --locked --group notebooks python -m ipykernel install --user --name=signpy

# Build and run the Docker application
docker:
    sh docker/build.sh

# Run or resume an Optuna study for one model (mlp, gru, gru_motion, histgb)
# Trials persist in data/optuna.db and are tracked in MLflow
# Usage: just tune mlp 30      # or: just tune gru_motion 30 4  (4 parallel folds)
# Extra flags are passed through, e.g.: just tune mlp 30 0 --mirror-augment
tune model trials="20" jobs="0" *args:
    uv run --locked python -m signpy.bench.tune --model {{model}} --trials {{trials}} --jobs {{jobs}} {{args}}

# Launch the MLflow UI to compare tuning runs (http://localhost:5000)
mlflow-ui:
    uv run --locked mlflow ui --backend-store-uri sqlite:///data/mlflow.db --port 5000

# Plot the distribution of tuning scores per model from data/mlflow.db
# Writes data/tuning_distributions.html (local cache, never committed)
viz:
    uv run --locked python -m signpy.bench.viz

# Render the seaborn tuning figures embedded in PROTOCOL.md (committed under assets/)
figures:
    uv run --locked python -m signpy.bench.figures --root data --output assets/tuning_parameters.png --models-output assets/model_scores.png

# Fit the final model on train+val with its best tuned params, score the sealed
# test split ONCE (one-shot protocol) and export the artifact to data/export/<model>/
# Usage: just export mlp        # or: just export gru_motion / histgb / gru
# Extra flags are passed through, e.g.: just export mlp --mirror-augment
export model="mlp" *args:
    uv run --locked python -m signpy.bench.export --model {{model}} {{args}}

# Upload the exported artifact to Hugging Face (user-run, requires HF_TOKEN)
# Usage: just publish mlp vlemeur/signpy-mlp
# Extra flags are passed through, e.g.: just publish mlp vlemeur/signpy-mlp --mirror-augment
publish model="mlp" repo="vlemeur/signpy-mlp" *args:
    uv run --locked python -m signpy.bench.export --model {{model}} --repo-id {{repo}} --upload-only {{args}}

# Render per-letter hand-skeleton target images from the dataset prototypes
# Preview in data/alphabet_skeletons/ (local cache, never committed)
render-targets:
    uv run --locked python -m signpy.bench.render_targets

# Assemble and push the Hugging Face Space (user-run, Gradio SDK, free CPU)
# Requires one-time auth: uv run --locked hf auth login
# Usage: just space-publish vlemeur/signpy
# First push needs FORCE=1 (HF seeds the repo with a template commit):
#   FORCE=1 just space-publish vlemeur/signpy
space-publish space_id:
    sh space/publish.sh {{space_id}}
