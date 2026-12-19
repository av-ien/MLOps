# MLOps

Homework assignments for the MLOps course at ITMO University.

**Author:** Valeriia Komnik

## Project overview

The project focuses on wine classification based on chemical composition.
It is developed incrementally throughout the MLOps course to demonstrate
the main stages of the machine learning lifecycle.

## Dataset

The Wine dataset from scikit-learn is used.

- Samples: 178
- Numerical features: 13
- Target classes: 3
- Missing values: 0

## Homework progress

| Homework | Topic | Status |
|---|---|---|
| HW 01 | Python project setup | Completed |
| HW 02 | Git | Completed |
| HW 03 | DVC | Completed |
| HW 04 | Testing | Pending |
| HW 05 | MLflow | Pending |
| HW 06 | DVC experiments and PyTorch | Pending |
| HW 07 | Model Registry and ONNX | Pending |
| HW 08 | Docker | Pending |
| HW 09 | Docker Compose | Pending |
| HW 10 | Docker in ML | Pending |
| HW 11 | Kubernetes | Pending |
| HW 12 | Kubernetes configuration | Pending |
| HW 13 | CI/CD | Pending |
| HW 14 | Helm | Pending |
| HW 15 | Airflow | Pending |

## HW 01. Python project setup

### Objectives

- Initialize a Python project using uv.
- Configure Python 3.12 and an isolated virtual environment.
- Manage project and development dependencies.
- Configure Ruff linting and formatting.
- Configure static type checking with ty.
- Implement a module for dataset exploration.

### Installation

```bash
uv python install 3.12
uv sync --locked
```

### Run the project

```bash
uv run mlops
```

### Code quality checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check
```

### Project structure

```text
MLOps/
├── src/
│   └── mlops/
│       ├── __init__.py
│       └── data.py
├── .gitignore
├── .python-version
├── pyproject.toml
├── README.md
└── uv.lock
```

### Results

The Python environment was successfully configured.
The Wine dataset was loaded and explored.
All linting, formatting and static type checks passed
during the initial project setup.


## HW 02. Git workflow

### Objectives

- Create and manage independent Git branches.
- Follow the Conventional Commits convention.
- Create and merge Pull Requests.
- Resolve merge conflicts.
- Synchronize local and remote repositories.

### Implemented changes

| Branch | Description |
|---|---|
| `feature/config` | Added model training configuration |
| `feature/metrics` | Added classification evaluation metrics |
| `feature/epochs-75` | Changed training epochs to 75 |
| `feature/epochs-100` | Changed training epochs to 100 |

### Pull Requests

- [PR #1: Training configuration](https://github.com/av-ien/MLOps/pull/1)
- [PR #2: Evaluation metrics](https://github.com/av-ien/MLOps/pull/2)
- [PR #3: Training epochs 75](https://github.com/av-ien/MLOps/pull/3)
- [PR #4: Training epochs 100](https://github.com/av-ien/MLOps/pull/4)

All four Pull Requests were successfully merged.

### Merge conflict resolution

A controlled merge conflict was created by modifying
the same training parameter in two independent branches.

The conflicting values were 75 and 100 training epochs.
The conflict was resolved by selecting 100 epochs.

This value was selected for demonstration purposes,
not as a result of hyperparameter optimization.

An additional conflict occurred because the local and
remote branches contained independent merge commits.
Both histories were successfully reconciled without
force-pushing or losing commits.

Conflict resolution commits:

- `c9ac071` — controlled merge conflict.
- `eeab59c` — local and remote history reconciliation.

### Validation

The metrics module was validated using six sample predictions:

| Metric | Value |
|---|---:|
| Accuracy | 0.8333 |
| Macro F1-score | 0.8222 |

All code quality checks passed:

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check
```

### Git history

```bash
git log --all --oneline --graph --decorate
git branch --merged main
git status
```

### Results

- Four feature branches created and merged.
- Four Pull Requests completed.
- Two merge conflicts successfully resolved.
- Git history preserved.
- Local and remote repositories synchronized.
- All code quality checks passed.



## HW 03. Data Version Control

### Objectives

- Initialize a DVC repository.
- Configure local remote storage.
- Version the original dataset.
- Create a reproducible ML pipeline.
- Track model artifacts and evaluation metrics.
- Verify pipeline state and data restoration.

### DVC remote

A local directory outside the Git repository is used
as the default DVC remote.

```bash
mkdir -p ../mlops-dvc-storage
dvc remote add -d local-storage ../mlops-dvc-storage
```

The remote configuration is stored in `.dvc/config`.

The actual remote storage is local and is not included
in the GitHub repository.

### Dataset versioning

The original Wine dataset is exported to
`data/raw/wine.csv` and tracked using DVC.

| Property | Value |
|---|---|
| Samples | 178 |
| Features | 13 |
| Classes | 3 |
| CSV size | 12261 bytes |
| MD5 | 2925c4a8cd201c79d97d3d283429ef23 |

### Pipeline

The pipeline consists of three stages:

```mermaid
graph TD
    A[Raw Wine dataset] --> B[Prepare]
    B --> C[Train]
    B --> D[Evaluate]
    C --> D
    D --> E[Metrics]
```

| Stage | Script | Description |
|---|---|---|
| Prepare | prepare.py | Stratified split and standardization |
| Train | train.py | Logistic Regression training |
| Evaluate | evaluate.py | Test metrics calculation |

### Reproduce the pipeline

```bash
uv sync --locked

uv run python -m mlops.download_data
uv run dvc repro

uv run dvc metrics show
uv run dvc dag
uv run dvc status
```

The original dataset can be regenerated directly
from scikit-learn without access to the author's
local DVC remote.

### Remote storage

On a machine with access to the configured remote:

```bash
uv run dvc push
uv run dvc pull
uv run dvc status -c
```

### Experimental results

The dataset was divided into training and test sets
using a stratified split with random seed 42.

| Property | Value |
|---|---:|
| Training samples | 142 |
| Test samples | 36 |
| Accuracy | 0.972222 |
| Macro F1-score | 0.970962 |

The baseline classifier is Logistic Regression.

### Reproducibility

A second execution of `dvc repro` skipped all three
stages because their dependencies and outputs
had not changed.

Both `dvc.yaml` and `dvc.lock` are tracked in Git.
Datasets and binary model artifacts are managed by DVC.
Evaluation metrics are stored directly in Git.


## Tools

- Python 3.12
- uv
- Ruff
- ty
- NumPy
- Pandas
- Scikit-learn
- DVC
- Joblib

## References

- https://docs.astral.sh/uv/
- https://docs.astral.sh/ruff/
- https://docs.astral.sh/ty/
- https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html

- https://dvc.org/doc
