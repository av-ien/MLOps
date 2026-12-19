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
| HW 03 | DVC | Pending |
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


## Tools

- Python 3.12
- uv
- Ruff
- ty
- NumPy
- Pandas
- Scikit-learn

## References

- https://docs.astral.sh/uv/
- https://docs.astral.sh/ruff/
- https://docs.astral.sh/ty/
- https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html
