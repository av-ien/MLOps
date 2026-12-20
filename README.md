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
| HW 04 | Testing | Completed |
| HW 05 | MLflow | Completed |
| HW 06 | DVC experiments and PyTorch | Completed |
| HW 07 | Model Registry and ONNX | Completed |
| HW 08 | Docker | Completed |
| HW 09 | Docker Compose | Completed |
| HW 10 | Docker in ML | Completed |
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



## HW 04. PyTorch and automated testing

### Objectives

- Implement a neural network using PyTorch.
- Develop reproducible data loading and training.
- Compare the neural network with the baseline model.
- Apply the Red-Green-Refactor development approach.
- Implement automated tests using pytest.
- Measure and improve test coverage.
- Integrate PyTorch training and evaluation into DVC.

### Model architecture

A multilayer perceptron is used for wine classification:

```mermaid
graph LR
    A[13 input features] --> B[Linear: 32 neurons]
    B --> C[ReLU]
    C --> D[Linear: 3 classes]
```

| Parameter | Value |
|---|---|
| Input features | 13 |
| Hidden neurons | 32 |
| Output classes | 3 |
| Trainable parameters | 547 |
| Optimizer | Adam |
| Loss function | CrossEntropyLoss |
| Learning rate | 0.01 |
| Epochs | 100 |
| Batch size | 16 |
| Random seed | 42 |
| Device | CPU |

### Training

```bash
uv run python -m mlops.train_torch
uv run python -m mlops.evaluate_torch
```

Training loss decreased from 0.812979 to 0.000093
over 100 epochs.

### Model comparison

Both models were evaluated on the same test split.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 0.972222 | 0.970962 |
| PyTorch MLP | 0.972222 | 0.970962 |

The experiment demonstrates comparable predictive
performance for both models on this test split.

### Red-Green-Refactor

The input validation module was implemented using
a test-first development approach.

1. Red: tests were created before the implementation.
2. Green: the validation function was implemented,
   and all five tests passed.
3. Refactor: the hardcoded feature count was replaced
   with the configuration parameter.

### Automated testing

The test suite includes unit, integration, smoke,
property-based and end-to-end tests.

| Test module | Tests |
|---|---:|
| test_baseline.py | 5 |
| test_dataset.py | 7 |
| test_e2e.py | 1 |
| test_evaluation.py | 1 |
| test_metrics.py | 4 |
| test_model.py | 7 |
| test_properties.py | 3 |
| test_training.py | 2 |
| test_validation.py | 5 |
| **Total** | **35** |

Testing techniques:

- Shared pytest fixtures.
- Test parametrization.
- Exception testing.
- Temporary directories.
- Dependency replacement using monkeypatch.
- Property-based testing with Hypothesis.
- Floating-point comparisons using pytest.approx.

### Run tests

```bash
uv run pytest -v
```

### Test coverage

```bash
uv run pytest --cov=mlops --cov-branch     --cov-report=term-missing     --cov-report=html     --cov-report=xml
```

| Metric | Result |
|---|---:|
| Passed tests | 35 |
| Failed tests | 0 |
| Initial coverage | 56% |
| Final coverage | 94% |
| Coverage improvement | 38 percentage points |
| Minimum coverage threshold | 90% |

The remaining uncovered lines are script entry points.

### DVC integration

The DVC pipeline was extended to include PyTorch
training and evaluation.

```mermaid
graph TD
    A[Wine dataset] --> B[Prepare]
    B --> C[Train baseline]
    B --> D[Train PyTorch]
    C --> E[Evaluate baseline]
    D --> F[Evaluate PyTorch]
    B --> E
    B --> F
```

The pipeline contains five stages:

- prepare
- train
- evaluate
- train_torch
- evaluate_torch

Run the complete pipeline:

```bash
uv run python -m mlops.download_data
uv run dvc repro
uv run dvc metrics show
```

Both model artifacts are tracked using DVC.
Evaluation metrics are stored in Git.

### Results

- PyTorch model implemented and trained.
- 35 automated tests successfully passed.
- Overall test coverage increased from 56% to 94%.
- Both models integrated into the DVC pipeline.
- Model artifacts uploaded to local DVC remote.
- Ruff and ty checks passed.



## HW 05. MLflow experiment tracking

### Objectives

- Deploy a local MLflow Tracking Server.
- Configure backend and artifact storage.
- Track model parameters, metrics and artifacts.
- Log training loss for every epoch.
- Compare different hyperparameter configurations.
- Select a model using validation metrics.
- Evaluate the selected model on the test split.

### MLflow infrastructure

| Component | Configuration |
|---|---|
| Tracking URI | http://127.0.0.1:5001 |
| Backend store | SQLite |
| Artifact store | Local filesystem |
| Experiment | Wine Classification |

Start the tracking server:

```bash
mkdir -p mlflow_storage/artifacts

uv run mlflow server \
  --backend-store-uri sqlite:///mlflow_storage/mlflow.db \
  --artifacts-destination ./mlflow_storage/artifacts \
  --host 127.0.0.1 \
  --port 5001
```

Open the MLflow UI at http://127.0.0.1:5001.

### Dataset splitting

The previous test split was preserved.
The development dataset was divided into training
and validation subsets.

| Split | Samples |
|---|---:|
| Train | 113 |
| Validation | 29 |
| Test | 36 |
| Total | 178 |

The scaler was fitted exclusively on the training subset.

Hyperparameter selection was based on validation metrics.

### Hyperparameter experiments

| Experiment | Learning rate | Epochs | Hidden size |
|---|---:|---:|---:|
| Baseline | 0.01 | 100 | 32 |
| Low LR | 0.001 | 100 | 32 |
| High LR | 0.05 | 100 | 32 |
| Fewer epochs | 0.01 | 30 | 32 |
| Larger hidden | 0.01 | 100 | 64 |

All five configurations achieved the same validation
accuracy and macro F1-score on this split.

### Training curves

![MLflow training curves](reports/mlflow_training_curves.png)

### Experimental results

| Experiment | Final training loss | Val. Accuracy | Val. Macro F1 |
|---|---:|---:|---:|
| Baseline | 0.000145 | 0.965517 | 0.967059 |
| Low LR | 0.016198 | 0.965517 | 0.967059 |
| High LR | 0.000007 | 0.965517 | 0.967059 |
| Fewer epochs | 0.001169 | 0.965517 | 0.967059 |
| Larger hidden | 0.000080 | 0.965517 | 0.967059 |

### Selected configuration

| Parameter | Value |
|---|---|
| Run | mlp-fewer-epochs |
| Learning rate | 0.01 |
| Epochs | 30 |
| Hidden size | 32 |
| Validation accuracy | 0.965517 |
| Validation macro F1 | 0.967059 |
| Test accuracy | 0.972222 |
| Test macro F1 | 0.970962 |

The selected model requires 70% fewer training epochs
than the original MLP configuration while maintaining
the same validation metrics.

The dataset is small, so the results do not establish
universally optimal hyperparameters.

### Tracked information

- Model architecture and training parameters.
- Random seed and dataset sizes.
- Training loss for each epoch.
- Validation accuracy and macro F1.
- Test metrics for the selected configuration.
- Model weights and fitted scaler.
- Experiment metadata and tags.

### Reproduce experiments

Start the MLflow tracking server in a separate terminal.

```bash
uv sync --locked
uv run python -m mlops.download_data
uv run python scripts/run_experiments.py
uv run python scripts/evaluate_best.py
uv run python scripts/export_experiments.py
uv run python scripts/plot_experiments.py
```

### Exported reports

- [Experiment comparison](reports/mlflow_experiments.csv)
- [Selected model report](reports/mlflow_best.json)
- [Training curves](reports/mlflow_training_curves.png)

The local MLflow database and artifact storage
are excluded from Git.

### Automated testing

Four additional tests were implemented for experiment
data preparation, reproducibility and MLflow logging.

Mock objects are used to test tracking calls without
requiring a running MLflow server.

| Metric | Result |
|---|---:|
| Passed tests | 39 |
| Failed tests | 0 |
| Overall package coverage | 95.30% |
| experiments.py coverage | 100% |
| Minimum coverage threshold | 90% |

### DVC integration

The existing five-stage DVC pipeline was reproduced
after updating project dependencies.

The original baseline models were preserved.

### Results

- Local MLflow tracking infrastructure configured.
- Five hyperparameter experiments completed.
- Training histories and model artifacts logged.
- Selected model evaluated on the test split.
- Experiment results exported to reproducible reports.
- All 39 automated tests passed.
- Overall package coverage reached 95.30%.



## HW 06. DVC Experiments and PyTorch profiling

### Objectives

- Manage hyperparameters using YAML configuration.
- Integrate DVC, MLflow and PyTorch.
- Run and compare parameterized DVC experiments.
- Restore experiment configurations.
- Profile neural network training operations.
- Analyze CPU execution time and memory allocation.
- Extend automated testing.

### Experiment configuration

Hyperparameters are stored in `params.yaml`.

```yaml
experiment:
  learning_rate: 0.001
  epochs: 30
  hidden_size: 32
  batch_size: 16
```

The configuration is loaded and validated by
`src/mlops/experiment_config.py`.

### DVC and MLflow integration

```mermaid
graph TD
    A[params.yaml] --> B[DVC Experiments]
    C[Wine dataset] --> B
    B --> D[PyTorch training]
    D --> E[MLflow Tracking]
    D --> F[DVC metrics]
    E --> G[Parameters, loss, model artifacts]
    F --> H[Experiment comparison]
```

The DVC pipeline contains six stages:

- prepare
- train
- evaluate
- train_torch
- evaluate_torch
- experiment

The parameterized experiment stage requires
a running MLflow Tracking Server.

### DVC experiments

Six controlled experiments were conducted by changing
individual hyperparameters.

| Experiment | LR | Epochs | Hidden | Batch | Val. Accuracy | Val. F1 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.01 | 30 | 32 | 16 | 0.965517 | 0.967059 |
| exp-epochs-10 | 0.01 | 10 | 32 | 16 | 0.965517 | 0.967059 |
| exp-epochs-5 | 0.01 | 5 | 32 | 16 | 0.965517 | 0.967059 |
| exp-low-lr | 0.001 | 30 | 32 | 16 | 1.000000 | 1.000000 |
| exp-high-lr | 0.05 | 30 | 32 | 16 | 0.965517 | 0.967059 |
| exp-small-hidden | 0.01 | 30 | 16 | 16 | 0.965517 | 0.967059 |
| exp-large-batch | 0.01 | 30 | 32 | 32 | 0.965517 | 0.967059 |

### Experiment management

Start the MLflow Tracking Server as described in HW05
before running parameterized experiments.

Run an experiment:

```bash
uv run dvc exp run \
  --name exp-epochs-10 \
  -S experiment.epochs=10 \
  experiment
```

Compare experiments:

```bash
uv run dvc exp show --no-pager
uv run dvc exp list
```

Restore an experiment:

```bash
uv run dvc exp apply exp-low-lr
```

Publish experiment references:

```bash
uv run dvc exp push origin exp-low-lr
uv run dvc exp list -A origin
```

The original experiments are associated with
baseline commit `852befe`.

### Selected configuration

The `exp-low-lr` experiment achieved the highest
validation macro F1-score among the investigated
configurations.

| Parameter | Value |
|---|---:|
| Learning rate | 0.001 |
| Epochs | 30 |
| Hidden size | 32 |
| Batch size | 16 |
| Validation accuracy | 1.0 |
| Validation macro F1 | 1.0 |
| Final training loss | 0.129881 |

The selected configuration was restored using
`dvc exp apply`.

The validation dataset contains only 29 samples.
Perfect validation metrics do not establish perfect
generalization to unseen datasets.

### PyTorch profiling

CPU profiling was performed using `torch.profiler`.

The profiled configuration used learning rate 0.01,
hidden size 32 and batch size 16, corresponding to
the `exp-epochs-10` experiment.

One warm-up epoch and one profiled epoch were executed.

```bash
uv run python scripts/profile_training.py
```

### CPU profiling results

| Operation | CPU total time, ms | CPU total, % |
|---|---:|---:|
| DataLoader | 1.507 | 29.13 |
| Backward pass | 1.268 | 24.50 |
| Optimizer step | 1.063 | 20.54 |
| Forward pass | 0.881 | 17.02 |
| Loss calculation | 0.325 | 6.27 |
| Zero grad | 0.122 | 2.36 |

Total self CPU time: 5.175 ms.

Trace duration: approximately 11.670 ms.

Data loading accounted for the largest share
among the measured training stages.

### Memory profiling results

| Operation | Self CPU memory, KB |
|---|---:|
| aten::mm | 30.12 |
| aten::sqrt | 17.09 |
| aten::div | 16.97 |
| aten::addmm | 15.45 |
| aten::clamp_min | 14.12 |
| aten::threshold_backward | 14.12 |

These values represent memory accounting for individual
operations, not peak process memory consumption.

Some memory allocations occurred before profiling
started and were not fully captured.

### Profiling reports

- [CPU profile](reports/profiling/cpu_profile.txt)
- [Memory profile](reports/profiling/memory_profile.txt)
- [Training trace](reports/profiling/training_trace.json)

The Chrome trace can be visualized using
[Perfetto UI](https://ui.perfetto.dev/).

Profiling metrics and reports were also logged
to the MLflow experiment
`Wine Classification - Profiling`.

### Experiment reports

- [Full experiment report](reports/dvc_experiments.csv)
- [Experiment summary](reports/dvc_experiments_summary.csv)

The MLflow database and binary model artifacts
are stored locally and excluded from Git.

### Automated testing

Eleven additional tests were implemented.

| Test module | Tests |
|---|---:|
| test_experiment_config.py | 10 |
| test_dvc_experiment.py | 1 |

| Metric | Result |
|---|---:|
| Total passed tests | 50 |
| Failed tests | 0 |
| Overall package coverage | 95.44% |
| Configuration module coverage | 100% |
| DVC experiment module coverage | 91% |
| Minimum coverage threshold | 90% |

MLflow interactions are mocked in automated tests,
so the test suite does not require a tracking server.

### Results

- Parameterized experiment configuration implemented.
- Six DVC experiments successfully completed.
- DVC and MLflow integrated.
- Best configuration restored.
- CPU and memory profiling performed.
- Training trace visualized in Perfetto.
- Fifty automated tests passed.
- Overall package coverage reached 95.44%.



## HW 07. MLflow Model Registry and ONNX

### Objectives

- Register trained models in MLflow Model Registry.
- Manage model versions and aliases.
- Integrate feature standardization into the model.
- Export the selected model to ONNX.
- Validate prediction equivalence.
- Benchmark inference performance.
- Version the ONNX artifact using DVC.
- Extend automated testing.

### Model Registry

Two trained models were registered under the name
`WineClassifier`.

| Version | Alias | Source | Validation Macro F1 |
|---|---|---|---:|
| 1 | baseline | HW05 fewer epochs | 0.967059 |
| 2 | champion | HW06 low learning rate | 1.000000 |

Both versions were successfully registered
and reached READY status.

The aliases allow applications to access registered
models without hardcoding version numbers.

The selected model can be addressed using:

```text
models:/WineClassifier@champion
```

### Inference architecture

Feature standardization was embedded into
the neural network before model registration.

```mermaid
graph LR
    A[Raw features] --> B[Standardization]
    B --> C[Linear 13 to 32]
    C --> D[ReLU]
    D --> E[Linear 32 to 3]
    E --> F[Softmax]
    F --> G[Class probabilities]
```

The preprocessing parameters are registered
as PyTorch buffers and exported together with
the neural network.

No external scaler is required for ONNX inference.

### ONNX export

| Property | Value |
|---|---|
| Registered model | WineClassifier |
| Model version | 2 |
| Alias | champion |
| Opset | 18 |
| File size | 13809 bytes |
| Input features | 13 |
| Output classes | 3 |
| Dynamic batch size | Supported |
| Embedded preprocessing | Yes |
| Execution provider | CPUExecutionProvider |

The exported model was successfully validated
using ONNX Checker.

Batch sizes 1, 3, 5, 16, 36 and 178
were successfully tested.

### Prediction equivalence

PyTorch and ONNX Runtime were evaluated
on the same test split.

| Metric | PyTorch | ONNX Runtime |
|---|---:|---:|
| Accuracy | 0.972222 | 0.972222 |
| Macro F1 | 0.970962 | 0.970962 |

| Conversion validation | Result |
|---|---:|
| Test samples | 36 |
| Maximum absolute difference | 5.960464e-08 |
| Mean absolute difference | 4.209276e-09 |
| Prediction agreement | 100.00% |
| Identical predicted classes | True |

The conversion preserved all predicted class labels
on the investigated test split.

### Inference benchmark

Both inference engines were evaluated on CPU
using identical input arrays and one computational
thread per engine.

Benchmark configuration:

- Warm-up iterations: 50.
- Measured iterations: 1000 per configuration.
- Batch sizes: 1, 16, 36, 178 and 1024.
- Model loading excluded from measurements.
- Input validation excluded from measurements.

| Batch size | PyTorch median, ms | ONNX median, ms | Speedup |
|---:|---:|---:|---:|
| 1 | 0.035125 | 0.005333 | 6.59x |
| 16 | 0.047083 | 0.006125 | 7.69x |
| 36 | 0.051584 | 0.007166 | 7.20x |
| 178 | 0.071208 | 0.014771 | 4.82x |
| 1024 | 0.135104 | 0.061167 | 2.21x |

![Inference benchmark](reports/onnx_benchmark.png)

ONNX Runtime was faster for every investigated
batch size on the local machine.

Maximum measured speedup was
7.69x.

These measurements are hardware-specific and
should not be generalized to all neural networks.

### Reproduce model registration and export

Start the MLflow Tracking Server as described
in HW05.

The source experiments from HW05 and HW06
must be available in MLflow.

On a fresh installation, reproduce the source
experiments before registering models.

```bash
uv sync --locked

uv run python -m mlops.download_data

uv run python scripts/run_experiments.py
uv run python -m mlops.dvc_experiment

uv run python scripts/register_models.py
uv run python scripts/export_onnx.py
uv run python scripts/compare_onnx.py
uv run python scripts/benchmark_onnx.py
```

Repeated model registration creates additional
model versions in MLflow.

### ONNX inference

After obtaining the exported ONNX artifact,
inference does not require PyTorch or MLflow
in the prediction module itself.

```python
from mlops.onnx_inference import ONNXPredictor

predictor = ONNXPredictor("models/wine_classifier.onnx")

features = [
    [14.23, 1.71, 2.43, 15.6, 127.0, 2.8, 3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065.0]
]

probabilities = predictor.predict_proba(features)
predictions = predictor.predict(features)

print(probabilities)
print(predictions)
```

### DVC model versioning

The ONNX model is tracked using DVC.

```bash
uv run dvc add models/wine_classifier.onnx
uv run dvc push
```

Restore the model on a machine with access
to the configured DVC remote:

```bash
uv run dvc pull models/wine_classifier.onnx.dvc
```

The binary model is excluded from Git.
Only its DVC metadata is committed.

The configured remote storage is local.
Users without access to it must reproduce
the model using the source experiment workflow.

### Exported reports

- [ONNX export metadata](reports/onnx_export.json)
- [Prediction comparison](reports/onnx_comparison.json)
- [Benchmark data](reports/onnx_benchmark.csv)
- [Benchmark plot](reports/onnx_benchmark.png)

### Automated testing

Eighteen additional tests were implemented.

| Test module | Tests |
|---|---:|
| test_inference_model.py | 6 |
| test_onnx_inference.py | 12 |

| Metric | Result |
|---|---:|
| Total passed tests | 68 |
| Failed tests | 0 |
| Overall package coverage | 95.97% |
| Inference model coverage | 100% |
| ONNX inference coverage | 100% |
| Minimum coverage threshold | 90% |

Tests use temporary ONNX models and do not require
access to MLflow or DVC remote storage.

### Results

- Two model versions registered in MLflow.
- Model aliases configured.
- Preprocessing embedded into the inference model.
- Champion model successfully exported to ONNX.
- Prediction equivalence verified.
- CPU inference benchmark completed.
- ONNX artifact versioned using DVC.
- All 68 automated tests passed.
- Overall package coverage reached 95.97%.



## HW 08. Docker and REST API

### Objectives

- Develop a REST API for ONNX inference.
- Implement input validation and batch predictions.
- Containerize the inference service using Docker.
- Separate inference and training dependencies.
- Configure a non-root container user.
- Implement container health checks.
- Verify inference equivalence.
- Extend automated testing.

### Service architecture

```mermaid
graph TD
    A[HTTP Client] --> B[FastAPI]
    B --> C[Pydantic validation]
    C --> D[ONNX Runtime]
    D --> E[Wine classifier]
    E --> F[Class probabilities]
    F --> G[JSON Response]
```

The API loads the ONNX model once during
application startup.

The model contains feature standardization
and does not require an external scaler.

### REST API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Service information |
| GET | /health | Health check |
| GET | /model/info | Model metadata |
| POST | /predict | Single prediction |
| POST | /predict/batch | Batch prediction |
| GET | /docs | Swagger UI |

Input validation checks:

- Exactly 13 numerical features per sample.
- Finite feature values.
- Float32 representability.
- Batch sizes from 1 to 1024 samples.

Invalid prediction requests return HTTP 422.

### Local execution

```bash
uv sync --locked
uv run uvicorn mlops.api:app --host 127.0.0.1 --port 8000
```

Swagger UI:

http://127.0.0.1:8000/docs

### Docker configuration

The Docker image uses `python:3.12-slim`
as its base image.

The inference dependencies are specified in
`requirements-inference.txt`.

Only the required inference modules and
the ONNX model are copied into the container.

The container does not require PyTorch,
Scikit-learn, Pandas, MLflow or DVC.

The application runs as a non-root user
and includes an HTTP health check.

### Build and run

The ONNX model must be available locally
before building the image.

If the configured DVC remote is accessible:

```bash
uv run dvc pull models/wine_classifier.onnx.dvc
```

Otherwise, reproduce the model using the
registration and export instructions in HW07.

Build the image:

```bash
docker build -t wine-classifier:hw08 .
```

Run the container:

```bash
docker run -d \
  --name wine-api-hw08 \
  -p 127.0.0.1:8001:8000 \
  wine-classifier:hw08
```

Check container health:

```bash
docker ps
curl http://127.0.0.1:8001/health
```

Containerized Swagger UI:

http://127.0.0.1:8001/docs

### Example prediction

```bash
curl -X POST http://127.0.0.1:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"features":[14.23,1.71,2.43,15.6,127.0,2.8,3.06,0.28,2.29,5.64,1.04,3.92,1065.0]}'
```

### Docker image characteristics

| Property | Value |
|---|---|
| Image | wine-classifier:hw08 |
| OS | linux |
| Architecture | arm64 |
| Image size | 391.89 MiB |
| User | appuser |
| Container port | 8000 |
| Host port | 8001 |
| Health status | healthy |

### Initial Docker performance observations

| Metric | Result |
|---|---:|
| Initial image build | 31.5 s |
| Cached image build | 1.0 s |
| Observed container memory usage | 52.56 MiB |
| Observed CPU usage | 0.59% |

These values were recorded during the initial
containerization on Apple Silicon.

CPU and memory measurements represent a single
runtime observation rather than a load test.

### Inference equivalence

Local and containerized APIs were compared
using all 178 Wine dataset samples.

| Metric | Result |
|---|---|
| Compared samples | 178 |
| Local HTTP status | 200 |
| Docker HTTP status | 200 |
| Identical predicted classes | True |
| Numerically equivalent probabilities | True |
| Maximum absolute difference | 0.0 |

This comparison validates deployment equivalence,
not generalization performance.

The SHA-256 checksums of the local ONNX model
and the containerized model were identical.

### Automated testing

Fifteen additional API tests were implemented.

Tests cover service metadata, health checks,
model information, single and batch inference,
and invalid prediction requests.

The tests use temporary ONNX models and do not
require running Docker or MLflow services.

Before final warning cleanup:

- Total tests passed: 83.
- Overall package coverage: 96.44%.
- API module coverage: 100%.
- Minimum required coverage: 90%.

### Reports

- [Docker image metadata](reports/docker_image.json)
- [Deployment equivalence](reports/docker_comparison.json)

### Container management

```bash
docker logs wine-api-hw08
docker stats --no-stream wine-api-hw08
docker stop wine-api-hw08
docker rm wine-api-hw08
```

### Results

- REST API implemented.
- Swagger UI available.
- CPU inference successfully containerized.
- Non-root execution verified.
- Docker health checks configured.
- Training dependencies excluded from the image.
- Deployment equivalence verified.
- Automated API testing implemented.



## HW 09. Docker Compose

### Objectives

- Deploy multiple services using Docker Compose.
- Containerize the MLflow Tracking Server.
- Configure container networking.
- Manage persistent storage using Docker Volumes.
- Configure environment variables.
- Implement service health checks.
- Verify data persistence after container recreation.
- Perform integration checks.

### Infrastructure architecture

```mermaid
graph TD
    A[HTTP Client] --> B[FastAPI port 8002]
    C[MLflow Client] --> D[MLflow port 5002]
    B --> E[ONNX Runtime]
    E --> F[ONNX model]
    D --> G[Persistent Docker Volume]
    G --> H[SQLite database]
    G --> I[Model artifacts]
    B -. Internal network check .-> D
```

The Compose project contains two independent services
connected to a shared bridge network.

| Service | Image | Host port | Container port |
|---|---|---:|---:|
| api | wine-classifier:hw09 | 8002 | 8000 |
| mlflow | wine-mlflow:hw09 | 5002 | 5000 |

The inference service does not depend on MLflow
during prediction execution.

### Project configuration

The infrastructure is defined in `compose.yaml`.

- Project: mlops-hw09.
- Network: mlops-network.
- Persistent volume: mlflow-data.
- Restart policy: unless-stopped.
- Health checks configured for both services.

Environment variables are documented in `.env.example`.
The local `.env` file is excluded from Git.

### MLflow Tracking Server

The MLflow container uses:

- Python 3.12.
- MLflow 3.18.2.
- SQLite backend store.
- Local artifact storage.
- Persistent Docker Volume.
- HTTP security middleware.

The database and artifacts are stored under `/mlflow`.

This configuration is intended for local educational use.
Production deployment would require additional security
and storage configuration.

### Build and launch

Ensure that the ONNX model from HW07
is available locally before building the images.

```bash
cp .env.example .env
docker compose config
docker compose build
docker compose up -d --wait
docker compose ps
```

Default service URLs:

- FastAPI: http://127.0.0.1:8002/docs
- MLflow: http://127.0.0.1:5002

### Network communication

Both containers are connected to the same
Docker bridge network.

The API container can resolve the MLflow service
using its DNS name:

```text
http://mlflow:5000/health
```

Internal HTTP communication was verified successfully.

Container IP addresses may change after recreation,
while Compose service names remain stable.

### MLflow experiment

The selected PyTorch configuration from HW06
was trained on the host machine.

Experiment parameters, metrics and model artifacts
were stored in the containerized MLflow server.

```bash
uv run python scripts/compose_experiment.py
```

| Parameter | Value |
|---|---:|
| Learning rate | 0.001 |
| Epochs | 30 |
| Hidden size | 32 |
| Batch size | 16 |
| Training samples | 113 |
| Validation samples | 29 |
| Final training loss | 0.129881 |
| Validation accuracy | 1.0 |
| Validation macro F1 | 1.0 |

Saved artifacts:

- model/model.pt
- preprocessing/scaler.joblib

The perfect validation result was obtained
on a small validation split and does not establish
perfect generalization.

### Persistent storage validation

The following procedure was executed:

```bash
uv run python scripts/check_compose_persistence.py before

docker compose down
docker compose up -d --wait

uv run python scripts/check_compose_persistence.py after
```

Both containers were removed and recreated.

| Service | Previous container ID | New container ID |
|---|---|---|
| API | 66127a1dae3a | 9945a0d86778 |
| MLflow | 74dd56a6c98f | cefbf410a8c8 |

The named Docker Volume was preserved.

| Persistence check | Result |
|---|---|
| Same experiment run | Passed |
| Same parameters | Passed |
| Same metrics | Passed |
| Model weights SHA-256 | Passed |
| Scaler SHA-256 | Passed |

All persistence checks passed.

Do not use `docker compose down -v`
unless permanent deletion of the stored data
is intended.

### Integration checks

The integration script verifies:

- FastAPI health.
- MLflow health.
- Internal container networking.
- Prediction equivalence.
- Probability equivalence.
- Invalid request handling.

The script uses the HW08 reference API
running on port 8001.

If the reference container is not running,
start it before executing the integration checks.

```bash
docker build -t wine-classifier:hw08 .
docker run -d --name wine-api-hw08 -p 127.0.0.1:8001:8000 wine-classifier:hw08
```

Run the integration checks:

```bash
uv run python scripts/check_compose.py
```

| Metric | Result |
|---|---:|
| Compared samples | 178 |
| Prediction agreement | 100% |
| Maximum absolute difference | 0.0 |
| Invalid request status | 422 |

### Resource observations

Measurements were collected on Apple Silicon.

| Metric | FastAPI | MLflow |
|---|---:|---:|
| Image size, MiB | 391.89 | 1270.22 |
| Memory usage, MiB | 65.53 | 1882.11 |
| CPU usage, percent | 0.42 | 2.72 |

Initial Compose build time: 112.5 seconds.

The measurements represent individual runtime
observations rather than a controlled load test.

The inference service requires fewer resources
than the experiment tracking infrastructure.

### Automated testing

All existing automated tests passed.

| Metric | Result |
|---|---:|
| Passed tests | 83 |
| Failed tests | 0 |
| Overall package coverage | 96.45% |
| Minimum coverage threshold | 90% |

Docker Compose integration checks are implemented
as separate scripts and require running services.

### Reports

- [MLflow experiment](reports/compose_experiment.json)
- [Persistence validation](reports/compose_persistence.json)
- [Integration results](reports/compose_integration.json)
- [Resource observations](reports/compose_resources.json)

### Infrastructure management

```bash
docker compose ps
docker compose logs
docker compose stop
docker compose start
docker compose down
```

The named volume is preserved when the infrastructure
is stopped or removed without the volume deletion flag.

### Results

- Two Docker Compose services deployed.
- Shared container network configured.
- Persistent MLflow storage configured.
- MLflow experiment completed.
- Data persistence experimentally verified.
- Inference equivalence confirmed.
- Integration checks passed.
- All 83 automated tests passed.



## HW 10. Docker in Machine Learning

### Objectives

- Containerize PyTorch training.
- Implement CPU, CUDA and MPS device selection.
- Separate training and inference environments.
- Configure resource limits.
- Track containerized experiments using MLflow.
- Export the trained model to ONNX.
- Version the exported model with DVC.
- Prepare an optional NVIDIA GPU configuration.

### Architecture

```mermaid
graph TD
    A[DVC dataset] --> B[Training container]
    C[params.yaml] --> B
    B --> D[MLflow tracking]
    D --> E[Model weights and scaler]
    E --> F[ONNX export]
    F --> G[DVC model storage]
    F --> H[Inference container]
    H --> I[REST API]
```

### Device selection

The module `src/mlops/device.py` supports:

| Device | Description |
|---|---|
| cpu | Explicit CPU execution |
| cuda | NVIDIA GPU |
| mps | Native Apple Silicon GPU |
| auto | Automatic device selection |

Explicit requests for unavailable devices raise
an error instead of silently falling back to CPU.

Training and evaluation functions automatically move
input tensors to the model device.

The default device remains CPU for compatibility
with previous experiments.

### Training container

The training environment is defined in
`Dockerfile.training`.

A separate `requirements-training.txt` file
contains the training dependencies.

The PyTorch package index can be configured
using Docker build arguments.

The dataset and configuration are mounted
as read-only files.

Training results are written to the host reports
directory and the containerized MLflow server.

### Build and execute CPU training

Ensure that the raw Wine dataset is available.

If necessary, recreate the dataset:

```bash
uv sync --locked
uv run python -m mlops.download_data
```

Build the training image:

```bash
docker compose -f compose.yaml -f compose.training.yaml build trainer
```

Start MLflow:

```bash
docker compose -f compose.yaml -f compose.training.yaml up -d --wait mlflow
```

Run the training job:

```bash
docker compose -f compose.yaml -f compose.training.yaml run --rm trainer
```

The trainer is a one-off service and exits
after completing the experiment.

### Resource constraints

| Resource | Configured limit |
|---|---:|
| CPU | 2 cores |
| RAM | 1536 MiB |
| PyTorch threads | 2 |

The limits were verified using Linux cgroups:

- CPU quota: 200000 / 100000.
- Memory limit: 1610612736 bytes.

### Training results

| Parameter | Value |
|---|---:|
| Platform | Linux |
| Architecture | ARM64 |
| Python | 3.12.16 |
| PyTorch | 2.16.0+cpu |
| Training device | CPU |
| Learning rate | 0.001 |
| Epochs | 30 |
| Hidden size | 32 |
| Batch size | 16 |
| Training samples | 113 |
| Validation samples | 29 |
| Initial training loss | 1.067952 |
| Final training loss | 0.129881 |
| Validation accuracy | 1.0 |
| Validation macro F1 | 1.0 |
| Experiment execution time | 2.026738 s |

Experiment execution time includes MLflow
communication and artifact logging.

The observed validation performance does not
imply perfect generalization.

### Image size comparison

| Image | Size, MiB |
|---|---:|
| FastAPI inference | 391.89 |
| MLflow server | 1270.22 |
| PyTorch training | 2436.55 |

The training image includes substantially more
dependencies than the inference image.

### ONNX export and evaluation

The model weights and scaler are downloaded
from the containerized MLflow server.

```bash
uv run python scripts/export_container_model.py
uv run python scripts/evaluate_container_model.py
```

The exported model contains embedded preprocessing,
a dynamic batch dimension and ONNX opset 18.

The original HW07 model remains unchanged.

| Metric | HW07 | HW10 |
|---|---:|---:|
| Test samples | 36 | 36 |
| Accuracy | 0.972222 | 0.972222 |
| Macro F1 | 0.970962 | 0.970962 |
| Correct predictions | 35 | 35 |
| ONNX size, bytes | 13809 | 11577 |

Both models produced identical predicted classes.

The maximum probability difference was
approximately 1.19e-7.

The new ONNX model is tracked using DVC.

### Model deployment

The exported model can be mounted into
the existing inference image.

```bash
docker run -d --name wine-api-hw10 -p 127.0.0.1:8003:8000 -v "$PWD/models/container_wine_classifier.onnx:/app/models/container_wine_classifier.onnx:ro" -e MODEL_PATH=/app/models/container_wine_classifier.onnx wine-classifier:hw08
```

If the HW08 image is unavailable, build it first:

```bash
docker build -t wine-classifier:hw08 .
```

Run deployment verification:

```bash
uv run python scripts/check_container_deployment.py
```

The verification compares predicted classes,
probabilities and model checksums.

### Optional NVIDIA GPU configuration

The file `compose.gpu.yaml` defines an optional
NVIDIA GPU configuration for compatible
Linux AMD64 hosts.

Requirements include:

- NVIDIA GPU.
- Compatible NVIDIA driver.
- NVIDIA Container Toolkit.
- A compatible PyTorch CUDA package index.

Example build command:

```bash
docker compose -f compose.yaml -f compose.training.yaml -f compose.gpu.yaml build trainer
```

Example execution command:

```bash
docker compose -f compose.yaml -f compose.training.yaml -f compose.gpu.yaml run --rm trainer
```

The GPU configuration passed Compose syntax validation.

Actual CUDA image building and GPU training were
not tested because the development machine
uses Apple Silicon.

CPU training inside Docker was experimentally verified.

### Automated testing

Twelve additional device selection tests were added.

| Metric | Result |
|---|---:|
| Passed tests | 95 |
| Failed tests | 0 |
| Package coverage | 96.77% |
| Device selection coverage | 100% |

GPU availability is simulated in device selection
unit tests. These tests do not establish actual
GPU execution compatibility.

### Reports

- [Container training](reports/container_training.json)
- [ONNX export](reports/container_onnx_export.json)
- [Model evaluation](reports/container_model_evaluation.json)
- [Deployment validation](reports/container_deployment.json)

### Results

- CPU training inside Docker completed.
- MLflow experiment tracking verified.
- CPU and memory constraints verified.
- Device-aware training implemented.
- ONNX model exported and evaluated.
- Model artifact versioned with DVC.
- CUDA configuration prepared and syntax-checked.
- Automated tests extended.
- Existing DVC pipelines reproduced successfully.



## HW11 — Kubernetes

### Objective

Deploy the Wine Classification API and MLflow Tracking Server
in a local Kubernetes cluster using Kind.

### Implementation

- Created a four-node Kubernetes cluster with one control plane
  and three worker nodes.
- Configured separate stage and production namespaces.
- Created Deployment, ReplicaSet, Pod, ClusterIP and NodePort resources.
- Configured CPU and memory requests and limits.
- Implemented startup, readiness and liveness probes.
- Demonstrated horizontal scaling from three to five replicas
  and back to three replicas.
- Verified automatic Pod recovery after manual deletion.
- Performed a rolling update from wine-classifier:v1 to
  wine-classifier:v2 and rolled back to the original version.
- Verified cross-namespace HTTP communication.
- Deployed MLflow with a SQLite backend and artifact storage.
- Verified parameter, metric and artifact logging.

### Resource optimization

The original four-node cluster experienced MLflow OOMKilled
errors on a MacBook with 8 GiB of RAM and approximately
3.825 GiB allocated to Docker Desktop.

An isolated Docker experiment demonstrated that MLflow
could operate with a 2 GiB memory limit.

A lightweight two-node Kind cluster was subsequently created
with one control plane and one worker node.

The original four-node cluster configuration was preserved.

### Reproduce the lightweight deployment

The Docker images and ONNX model artifacts must be available
locally before deployment. Model artifacts are managed by DVC.

```bash
kind create cluster --name mlops-lite \
  --config k8s/kind-config-lite.yaml

kind load docker-image wine-classifier:v1 --name mlops-lite
kind load docker-image wine-classifier:v2 --name mlops-lite
kind load docker-image wine-mlflow:hw09 --name mlops-lite

kubectl config use-context kind-mlops-lite

kubectl apply -f k8s/namespaces.yaml

kubectl apply -n stage -f k8s/api-deployment-lite.yaml
kubectl apply -n stage -f k8s/api-service.yaml
kubectl apply -n stage -f k8s/api-nodeport.yaml

kubectl apply -n stage -f k8s/mlflow-deployment.yaml
kubectl apply -n stage -f k8s/mlflow-service.yaml
```

### Access services

Run the following commands in separate terminals:

```bash
kubectl port-forward -n stage service/wine-api 8004:8000
kubectl port-forward -n stage service/mlflow 5003:5000
```

- FastAPI: http://127.0.0.1:8004/docs
- MLflow: http://127.0.0.1:5003
- NodePort: 30080, accessible within the Kind Docker network.

### Integration tests

```bash
uv run python scripts/check_kubernetes.py
uv run python scripts/check_kubernetes_mlflow.py
```

### Results

| Metric | Result |
| --- | --- |
| Original Kubernetes nodes | 4 |
| Lightweight Kubernetes nodes | 2 |
| Successful internal MLflow health checks | 12/12 |
| Matching inference predictions | 178/178 |
| Maximum probability difference | 0.0 |
| Invalid API input status | HTTP 422 |
| MLflow tracking test | FINISHED |
| MLflow artifact verification | Passed |
| Pod restarts during final validation | 0 |
| Unit and integration test suite | 95 passed |
| Code coverage | 96.77% |

### Limitations

The original cluster was stopped because of local hardware
constraints. The lightweight cluster uses a single API replica
and a single MLflow replica.

MLflow currently uses an emptyDir volume, which does not
preserve data after Pod deletion. Persistent storage will be
implemented in HW12.

The rolling update and rollback were verified, but continuous
availability during the update was not independently measured.

The final stability results describe the observed test period,
not a long-term production availability guarantee.

### Reports

- `reports/kubernetes_full_cluster.json`
- `reports/kubernetes_lite_cluster.json`
- `reports/kubernetes_mlflow_oom.json`
- `reports/mlflow_memory_test.json`
- `reports/kubernetes_mlflow_tracking.json`
- `reports/kubernetes_validation.json`



## HW12 — Kubernetes Configuration and Persistent Storage

### Objective

Manage application configuration, sensitive data and persistent
storage in Kubernetes while preserving existing MLflow experiments.

### Implementation

- Created separate ConfigMaps for FastAPI and MLflow.
- Configured environment variables using envFrom and valueFrom.
- Mounted application configuration as a read-only volume.
- Created a demonstration Kubernetes Secret.
- Mounted Secret files into the API container.
- Configured fsGroup and restricted file permissions for
  non-root Secret access.
- Created a 2 GiB PersistentVolumeClaim.
- Configured dynamic volume provisioning.
- Created a consistent SQLite database backup.
- Migrated the existing MLflow database and artifacts.
- Verified database integrity and matching SHA-256 checksums.
- Configured MLflow startup arguments using ConfigMap variables.
- Verified data persistence after intentional Pod deletion.

### Configuration and security

The FastAPI container runs as a non-root user with UID 999
and GID 999.

Initially, Secret files were owned by root with permissions
0400, which prevented the application user from reading them.

The issue was resolved using Pod securityContext.fsGroup
with GID 999 and Secret permissions 0440.

The application can read the mounted Secret files without
requiring root privileges or granting access to other users.

### Storage configuration

| Parameter | Value |
| --- | --- |
| StorageClass | standard |
| Provisioner | rancher.io/local-path |
| Capacity | 2 GiB |
| Access mode | ReadWriteOnce |
| Binding mode | WaitForFirstConsumer |
| Reclaim policy | Delete |

### Data migration

The original MLflow SQLite database was backed up using
the SQLite backup API.

The database and artifacts were copied into a temporary
migration Pod connected to the new PersistentVolumeClaim.

Database integrity, the existing experiment and artifact
contents were verified before replacing the MLflow deployment.

The SHA-256 checksums of the local database backup and
the database copied to the PVC were identical.

### Persistence experiment

The existing HW11 experiment was migrated from emptyDir
to persistent storage.

A new HW12 experiment was created after migration.

The MLflow Pod was intentionally deleted and automatically
recreated by its Deployment.

The PVC and its associated PersistentVolume binding
remained unchanged.

Both runs, their parameters, metrics and artifacts were
successfully retrieved after Pod recreation.

### Results

| Metric | Result |
| --- | --- |
| ConfigMap environment verification | Passed |
| ConfigMap file verification | Passed |
| Secret verification | Passed |
| Non-root user verification | Passed |
| Secret permissions | 0440 |
| Database integrity | Passed |
| Database checksum comparison | Identical |
| Migrated runs | 1/1 |
| Preserved runs after Pod deletion | 2/2 |
| Preserved artifacts | 2/2 |
| Pod recreation | Verified |
| PVC preservation | Verified |
| PV binding preservation | Verified |
| Matching inference predictions | 178/178 |
| Maximum probability difference | 0.0 |
| Invalid API input status | HTTP 422 |
| Final Pod restarts | 0 |
| Pytest | 95 passed |
| Code coverage | 96.77% |
| Ruff and ty | Passed |
| DVC pipeline | Up to date |

### Deployment

Use the lightweight Kubernetes cluster from HW11.

Before replacing an existing MLflow deployment, back up
and migrate its database and artifacts if necessary.

Apply the manifests individually:

```bash
kubectl config use-context kind-mlops-lite

kubectl apply -f k8s/hw12/api-configmap.yaml
kubectl apply -f k8s/hw12/mlflow-configmap.yaml
kubectl apply -f k8s/hw12/api-secret.yaml
kubectl apply -f k8s/hw12/mlflow-pvc.yaml
kubectl apply -f k8s/hw12/api-deployment.yaml
kubectl apply -f k8s/hw12/mlflow-deployment.yaml
```

The migration Pod manifest is intended for temporary manual
data migration and should not remain running.

### Verification

Start the required port-forward connections in separate
terminals:

```bash
kubectl port-forward -n stage service/wine-api 8004:8000
kubectl port-forward -n stage service/mlflow 5003:5000
```

Run the integration checks:

```bash
uv run python scripts/check_kubernetes_config.py
uv run python scripts/check_kubernetes.py
uv run python scripts/check_kubernetes_persistence.py
```

The persistence verification script uses the recorded run
identifiers and resource snapshots from the original experiment.

### Limitations and security

- Secret values are demonstration credentials only.
- Base64 encoding does not provide encryption.
- Secret files are mounted but are not used for API authentication.
- Some application configuration values are demonstration settings.
- Local-path storage preserves data across Pod recreation
  but does not guarantee recovery after cluster deletion.
- Deleting the PVC can remove the associated storage because
  the reclaim policy is Delete.
- The requested storage capacity is not necessarily a strict
  filesystem quota.
- Local database backups are excluded from Git.
- The single-replica deployment may be temporarily unavailable
  during Pod recreation.

### Reports

- `reports/kubernetes_config_validation.json`
- `reports/kubernetes_storage_migration.json`
- `reports/kubernetes_persistence_before.json`
- `reports/kubernetes_persistence_run.json`
- `reports/kubernetes_persistence_validation.json`
- `reports/kubernetes_validation.json`



## HW13 — CI/CD

### Objective

Automate code quality checks, testing, model training,
ONNX export, Docker image validation and publication
using GitHub Actions.

### Implementation

- Configured CI execution on push and pull request events.
- Added manual workflow dispatch.
- Automated Ruff linting, formatting and ty type checking.
- Configured a cross-platform test matrix for Ubuntu and macOS.
- Enforced a minimum test coverage of 90%.
- Uploaded JUnit XML and coverage reports as workflow artifacts.
- Implemented independent model training and ONNX export.
- Automated Docker image building.
- Implemented container health and inference smoke tests.
- Configured automatic image publication to GitHub Container Registry.
- Configured latest and commit-specific SHA image tags.
- Fixed unavailable GitHub Actions references using valid versions.

### CI/CD pipeline

The workflow consists of three jobs:

1. Code Quality — Ruff and ty.
2. Tests — Pytest on Ubuntu and macOS.
3. Model Build and Docker Validation — model training,
   ONNX export, Docker build, smoke testing and publication.

The Docker job starts only after successful completion
of the quality and testing jobs.

Image publication is enabled only for push events
on the main branch.

### Reproducible model training

The CI pipeline trains a WineClassifier model directly
from the Scikit-learn Wine dataset.

The preprocessing scaler is fitted exclusively on
the training subset and embedded into the ONNX model.

The CI model is generated independently of the local
MLflow server and DVC remote.

Minimum accepted accuracy and macro-F1 are both 0.90.

### Results

| Metric | Result |
| --- | --- |
| Local pytest tests | 95 passed |
| Local code coverage | 96.77% |
| Local CI model accuracy | 97.22% |
| Local CI model macro-F1 | 97.10% |
| Pull request checks | 8/8 passed |
| Ubuntu test job | Passed |
| macOS test job | Passed |
| Docker build | Passed |
| Docker smoke test | Passed |
| Main workflow status | Success |
| Main workflow duration | 3 min 28 sec |
| Workflow artifacts | 3 |
| GHCR publication | Passed |

### Container Registry

The inference image is published to:

    ghcr.io/av-ien/mlops:latest

The workflow also publishes a commit-specific SHA tag.

Package access depends on its visibility and permissions.

The published image is built on an Ubuntu runner.
Native ARM64 image publication is not configured.

### GitHub Actions

Workflow configuration:

    .github/workflows/ci-cd.yml

Workflow execution:

https://github.com/av-ien/MLOps/actions

### Reports

- reports/ci_model_validation.json
- reports/ci_cd_validation.json

Additional model validation, Docker logs, JUnit XML
and coverage reports are available as workflow artifacts.

### Limitations

GitHub Actions is used instead of GitLab CI.

The test matrix covers multiple operating systems rather
than multiple Python versions.

The CI-trained model is not necessarily identical to the
original model registered in MLflow.

The local DVC remote is not accessed by GitHub runners.

Continuous Delivery is implemented through automatic
container image publication. Automatic deployment to
Kubernetes is not implemented in HW13.



## HW14 — Helm

### Objective

Package Kubernetes resources into a reusable Helm Chart
and manage application installation, configuration,
upgrades and rollbacks.

### Implementation

- Created a custom Helm Chart named wine-mlops.
- Configured Chart metadata and versioning.
- Parameterized Docker images, replica counts, resources,
  environment variables and service configuration.
- Created separate stage and production values files.
- Implemented reusable Helm helper templates.
- Added conditional API, MLflow and Secret resources.
- Supported new and existing PersistentVolumeClaims.
- Added configuration checksums to trigger Pod recreation.
- Preserved non-root Secret access using fsGroup.
- Validated templates using Helm lint and server dry runs.
- Installed, upgraded and rolled back a Helm release.
- Integrated Helm validation into GitHub Actions.

### Environment configuration

| Parameter | Stage | Production |
| --- | --- | --- |
| API replicas | 1 | 2 |
| Log level | DEBUG | INFO |
| MLflow enabled | No | Yes |
| CPU request | 100m | 200m |
| Rendered resources | 4 | 8 |

### Deployment experiment

A separate helm-stage namespace was created in the
lightweight Kind cluster.

The existing FastAPI and MLflow deployments in the stage
namespace were preserved.

The Helm-managed API was connected to the existing
MLflow service through Kubernetes DNS.

### Helm release history

| Revision | Operation | Image | Log level | Service |
| --- | --- | --- | --- | --- |
| 1 | Install | wine-classifier:v1 | DEBUG | ClusterIP |
| 2 | Upgrade | wine-classifier:v2 | WARNING | NodePort |
| 3 | Rollback to 1 | wine-classifier:v1 | DEBUG | ClusterIP |

The upgrade changed the Docker image, ONNX model,
configuration and service type.

The rollback restored the initial configuration and
the original ONNX model.

SHA-256 checksums were used to verify model identity.

### Results

| Metric | Result |
| --- | --- |
| Helm version | 4.3.3 |
| Chart version | 0.1.0 |
| Helm lint checks | 3/3 passed |
| Stage server dry run | Passed |
| Production server dry run | Passed |
| Helm install | Passed |
| Helm upgrade | Passed |
| Helm rollback | Passed |
| NodePort 30081 | Healthy |
| Original ONNX model restored | Verified |
| Secret access | Passed |
| Non-root user | UID 999 |
| Cross-namespace MLflow access | Passed |
| Existing PVC | Bound |
| Preserved MLflow runs | 2/2 |
| Final application container restarts | 0 |
| Local chart validation | Passed |
| Pytest | 95 passed |
| Code coverage | 96.77% |
| Ruff and ty | Passed |
| DVC pipeline | Up to date |

### Reproduce the deployment

The lightweight Kind cluster and local Docker images
from previous assignments are required.

```bash
helm upgrade --install wine-helm helm/wine-mlops   --namespace helm-stage   --create-namespace   -f helm/wine-mlops/values-stage.yaml   --wait   --rollback-on-failure   --timeout 5m
```

### Upgrade

```bash
helm upgrade wine-helm helm/wine-mlops   --namespace helm-stage   -f helm/wine-mlops/values-stage.yaml   --set api.image.tag=v2   --set api.config.modelPath=/app/models/container_wine_classifier.onnx   --set api.config.logLevel=WARNING   --set api.service.type=NodePort   --wait   --rollback-on-failure   --timeout 5m
```

### Rollback

```bash
helm rollback wine-helm 1   --namespace helm-stage   --wait   --timeout 5m
```

### Validation

```bash
helm lint helm/wine-mlops

helm lint helm/wine-mlops   -f helm/wine-mlops/values-stage.yaml

helm lint helm/wine-mlops   -f helm/wine-mlops/values-production.yaml

uv run python scripts/check_helm_chart.py

helm history wine-helm -n helm-stage
```

### CI/CD integration

A Helm Chart Validation job was added to the existing
GitHub Actions workflow.

The job checks chart syntax, environment-specific values,
conditional resources, PVC configuration and parameter
overrides.

Docker image building depends on successful code quality,
testing and Helm validation jobs.

### Reports

- reports/helm_chart_validation.json
- reports/helm_deployment_validation.json
- reports/helm_release_history.json

### Limitations

- Production configuration was validated through rendering
  and server dry run but was not deployed.
- Helm-managed MLflow was not started due to local
  hardware constraints.
- The existing MLflow deployment and persistent storage
  remain managed separately.
- Automatic rollback after an intentionally failed upgrade
  was not tested.
- Manual rollback was successfully verified.
- Demonstration Secret values are not real credentials.
- LOG_LEVEL demonstrates configuration management rather
  than application logging behavior.
- Automatic deployment from GitHub Actions to the local
  Kubernetes cluster is not configured.
- The Recreate deployment strategy may cause temporary
  application downtime.



## HW15 — Apache Airflow

### Objective

Automate the Wine classification ML pipeline using
Apache Airflow and verify workflow orchestration,
task dependencies, scheduling, file sensing,
automatic retries and reproducibility.

### Implementation

- Deployed Apache Airflow 3.1.7 in Docker standalone mode.
- Configured a lightweight Docker Compose environment.
- Reused the existing CPU-based ML training image.
- Implemented an internal HTTP-based ML Worker.
- Configured isolated workspaces for individual DAG runs.
- Implemented TaskFlow API tasks and XCom communication.
- Added FileSensor with reschedule mode.
- Configured daily scheduling and manual execution.
- Implemented model quality gates.
- Automated ONNX export with embedded preprocessing.
- Verified automatic task retries.
- Implemented automated DAG structure validation.
- Integrated Airflow validation into GitHub Actions.

### Architecture

The orchestration and ML execution environments
are separated into two Docker containers.

The Airflow container manages DAG scheduling,
task dependencies, execution states and monitoring.

The ML Worker executes predefined Python modules
using the training image created in HW10.

The containers communicate through an internal
Docker network and a shared workspace.

The Docker socket is not mounted into Airflow.

### ML pipeline DAG

DAG ID: wine_ml_pipeline

| Task | Description |
| --- | --- |
| download_data | Export Wine dataset to CSV |
| wait_for_data | Verify dataset availability |
| prepare_data | Split and standardize the dataset |
| train_model | Train the PyTorch classifier |
| evaluate_model | Calculate accuracy and macro-F1 |
| validate_metrics | Enforce minimum quality thresholds |
| export_model | Export and validate the ONNX model |

### Scheduling configuration

| Parameter | Value |
| --- | --- |
| Schedule | 0 6 * * * |
| Execution time | 06:00 UTC daily |
| Catchup | False |
| Maximum active runs | 1 |
| Maximum active tasks per DAG | 1 |
| Task retries | 1 |
| Retry delay | 15 seconds |
| Execution timeout | 6 minutes |
| Minimum accuracy | 0.90 |
| Minimum macro-F1 | 0.90 |

### Diagnostic DAG

DAG ID: wine_airflow_diagnostics

Two independent orchestration mechanisms were verified.

The FileSensor experiment demonstrated that a task
enters the up_for_reschedule state when the expected
file is absent and succeeds after the file is created.

The retry experiment intentionally failed the first
task attempt and automatically completed the second
attempt after a configured 30-second delay.

A duplicate DAG run identifier was also rejected
by Airflow.

### Experimental results

| Metric | Result |
| --- | --- |
| Airflow version | 3.1.7 |
| Deployment architecture | Linux ARM64 |
| ML pipeline tasks | 7 |
| Diagnostic tasks | 2 |
| Successful DAG runs | 3/3 |
| Successful final task instances | 16/16 |
| Scheduled ML run duration | 81.07 seconds |
| Manual ML run duration | 50.50 seconds |
| Diagnostic run duration | 100.43 seconds |
| Training samples | 142 |
| Test samples | 36 |
| Training epochs | 100 |
| Final training loss | 0.000093 |
| Accuracy | 97.22% |
| Macro-F1 | 97.10% |
| ONNX prediction agreement | 100% |
| ONNX model size | 10806 bytes |
| Identical model checksums | Verified |
| FileSensor reschedule | Verified |
| Automatic retry | Verified |
| DAG structure validation | Passed |
| Pytest | 95 passed |
| Code coverage | 96.77% |
| Ruff and ty | Passed |
| DVC pipeline | Up to date |

### Reproducibility

The scheduled and manual ML runs produced identical
evaluation metrics and ONNX SHA-256 checksums.

All outputs were stored in isolated run directories.

The original DVC-tracked dataset and models were
preserved without modification.

### Run Airflow locally

The Docker training image from HW10 is required.

If it does not exist, build it first:

```bash
docker build   -f Dockerfile.training   -t wine-training:hw10 .
```

Create local runtime directories:

```bash
mkdir -p .local-backups/hw15/airflow-home
mkdir -p .local-backups/hw15/workspace
```

Start Airflow and the ML Worker:

```bash
docker compose   -f orchestration/airflow/compose.yaml   up -d --build
```

Airflow UI:

http://localhost:8085

Check service health:

```bash
curl -fsS http://localhost:8085/api/v2/monitor/health
```

Trigger the ML pipeline:

```bash
docker exec wine-airflow-hw15   airflow dags unpause wine_ml_pipeline

docker exec wine-airflow-hw15   airflow dags trigger wine_ml_pipeline
```

### Automated DAG validation

```bash
docker run --rm   --entrypoint python   -v "$PWD/orchestration/airflow:/project:ro"   wine-airflow:hw15   /project/tests/check_dags.py
```

### CI/CD integration

An Airflow DAG Validation job was added to
the GitHub Actions workflow.

The job validates DAG imports, task dependencies,
scheduling, FileSensor and retry configuration
inside the official Airflow Docker image.

Docker image publication depends on successful
code quality, testing, Helm and Airflow validation.

### Reports

- reports/airflow_validation.json

### Limitations

- Airflow standalone mode is intended for local
  educational development, not production deployment.
- Full DAG execution was verified locally in Docker.
- CI validates DAG definitions and configuration rather
  than executing the entire ML pipeline.
- The ML Worker uses an existing local training image.
- Kubernetes was temporarily stopped to conserve memory.
- Backfill execution was not experimentally tested.
- Bitwise model reproducibility was verified for two runs
  in the same execution environment.
- Airflow runtime files, credentials and generated models
  are excluded from Git.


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
- PyTorch
- Pytest
- pytest-cov
- Hypothesis
- MLflow
- Matplotlib
- PyYAML
- PyTorch Profiler
- Perfetto
- ONNX
- ONNX Runtime
- ONNX Script
- FastAPI
- Uvicorn
- Docker
- Docker Compose

## References

- https://docs.astral.sh/uv/
- https://docs.astral.sh/ruff/
- https://docs.astral.sh/ty/
- https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html

- https://dvc.org/doc

- https://pytorch.org/docs/stable/
- https://docs.pytest.org/
- https://hypothesis.readthedocs.io/
- https://pytest-cov.readthedocs.io/

- https://mlflow.org/docs/latest/
- https://matplotlib.org/stable/

- https://dvc.org/doc/command-reference/exp
- https://pytorch.org/docs/stable/profiler.html
- https://ui.perfetto.dev/

- https://onnx.ai/
- https://onnxruntime.ai/
- https://mlflow.org/docs/latest/ml/model-registry/

- https://fastapi.tiangolo.com/
- https://docs.docker.com/
- https://www.uvicorn.org/

- https://docs.docker.com/compose/


## Final Project Architecture

The project implements an end-to-end MLOps lifecycle
for the Scikit-learn Wine classification dataset.

```mermaid
flowchart TD
    A[Wine Dataset] --> B[Data Versioning - DVC]
    B --> C[Data Preparation]
    C --> D[Model Training - PyTorch]
    D --> E[Experiment Tracking - MLflow]
    E --> F[Model Registry]
    F --> G[ONNX Export]
    G --> H[FastAPI Inference]
    H --> I[Docker and Docker Compose]
    I --> J[Kubernetes]
    J --> K[Helm]

    L[Apache Airflow] --> C
    L --> D
    L --> G

    M[GitHub Actions] --> N[Code Quality]
    M --> O[Automated Tests]
    M --> P[Helm Validation]
    M --> Q[Airflow Validation]

    N --> R[Docker Build]
    O --> R
    P --> R
    Q --> R

    R --> S[GitHub Container Registry]
```

The diagram summarizes the components implemented
throughout the course. Airflow and CI/CD train independent
models and do not require the local MLflow registry.

### Final project capabilities

| Capability | Technology |
| --- | --- |
| Dependency management | uv |
| Version control | Git and GitHub |
| Code quality | Ruff and ty |
| Data versioning | DVC |
| Machine learning | Scikit-learn and PyTorch |
| Automated testing | Pytest and Hypothesis |
| Experiment tracking | MLflow |
| Model registry | MLflow Model Registry |
| Model optimization | ONNX Runtime |
| Inference API | FastAPI |
| Containerization | Docker |
| Multi-container applications | Docker Compose |
| Container orchestration | Kubernetes and Kind |
| Persistent storage | Kubernetes PVC |
| Application packaging | Helm |
| CI/CD | GitHub Actions |
| Container registry | GHCR |
| Workflow orchestration | Apache Airflow |


