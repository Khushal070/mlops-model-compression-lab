# Model Compression Lab: PTQ, QAT and Pruning on CIFAR-10 with an MLflow Deployment Gate

![ci](https://github.com/Khushal070/mlops-model-compression-lab/actions/workflows/ci.yml/badge.svg)

MLOps course, Assignment 5 (Model Development labs). Author: Khushal Trivedi ([@Khushal070](https://github.com/Khushal070)).

This repo trains a CIFAR-10 CNN, produces 8 compressed TFLite variants of it, measures accuracy, gzipped size and single-thread latency for each, tracks every variant in MLflow, and runs a deployment gate that only promotes a variant to the MLflow Model Registry if it holds accuracy within 1 point of the float32 model while being at least 2x smaller or 2x faster.

It is based on the course lab `Labs/Model_Development/Quantization_and_Pruning`, rebuilt as a script pipeline with a different dataset, model, set of variants, tracking and gating.

## What changed vs the course lab

| | Course notebook | This repo |
|---|---|---|
| Dataset | MNIST (28x28 grayscale) | CIFAR-10 (32x32 RGB), 45k train / 5k val / 10k test, flip + crop augmentation |
| Model | 1 Conv2D + Dense, ~20k params | 3-block Conv-BN-ReLU CNN, ~290k params, Functional API |
| Training | 1 epoch, no validation | Up to 15 epochs, early stopping and LR schedule on a held-out validation split |
| Variants | 4 (fp32, PTQ dynamic, QAT, pruned 50-80%) | 9: fp32 reference, PTQ dynamic int8, PTQ float16, PTQ full int8 (calibrated, int8 I/O), QAT int8, pruning 50% and 80% each with and without int8 |
| QAT / pruning start point | QAT from random init; pruning wraps the trained baseline in place | Both fine-tune an independent copy of the trained baseline |
| Metrics | Accuracy, file size | Accuracy, raw + gzipped size, median / p95 / mean latency at a fixed thread count |
| Tracking | Python dicts, reset between sections | MLflow: one parent run, nested runs per training stage and per exported variant, artifacts and lineage tags |
| Decision | None | Deployment gate, champion selection, registration with `@champion` alias, pyfunc serving wrapper |
| Visualization | Printed numbers | Accuracy vs size and accuracy vs latency Pareto plots |
| Engineering | Single notebook | Config in `params.yaml`, seeded, pinned deps + lock file, unit tests, GitHub Actions CI, smoke-test mode |

## Pipeline

```
params.yaml
    |
    v
train_baseline (Keras, float32) ---------------------------------------------.
    |                     |                         |                         |
    | PTQ                 | QAT fine-tune           | prune 50% / 80%          |
    v                     v                         v                         |
fp32_reference      qat_int8              pruned{50,80}_fp32                  |
ptq_dynamic_int8                          pruned{50,80}_dynamic_int8          |
ptq_float16                                                                   |
ptq_full_int8 <---- calibration on validation images --------------------------'
    |
    v
evaluate every .tflite: test accuracy, gzip size, single-thread latency
    |
    v
gate vs fp32_reference -> champion = smallest passing variant
    |
    v
MLflow Model Registry: cifar10-compressed-cnn @champion  ->  predict.py
    |
    v
results/summary.csv, summary.md, gate_report.json, pareto.png, README block below
```

## Deployment gate

Compared against the float32 TFLite reference (same runtime, so the comparison is fair):

- accuracy drop must be **strictly below 1.0 percentage point**, and
- gzipped size must be **at least 2x smaller**, or median latency **at least 2x faster**.

Among passing variants the champion is the smallest one, with ties broken by accuracy. Gzipped size is used because pruning only shrinks a model once it is compressed; the zeroed weights still occupy the same raw bytes. Thresholds live in `params.yaml` under `gate`, and the rules are unit-tested in `tests/test_gate.py`.

## Results

<!-- RESULTS:START -->
_Run `python run_pipeline.py` to populate this section._
<!-- RESULTS:END -->

### Discussion

_TODO after the full run: 3-5 sentences on what the numbers show._

### MLflow screenshots

Runs view (parent run with nested training and variant runs):

![MLflow runs](docs/mlflow_runs.png)

Model Registry with the `@champion` alias:

![MLflow registry](docs/mlflow_registry.png)

## How to run

Developed on Windows with Python 3.12.10 in PowerShell.

```powershell
git clone https://github.com/Khushal070/mlops-model-compression-lab.git
cd mlops-model-compression-lab
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

pytest -q                        # gate + report unit tests
python run_pipeline.py --fast    # 2-5 min smoke test, separate experiment
python run_pipeline.py           # full run, writes results/ and this README section
python predict.py                # loads models:/cifar10-compressed-cnn@champion and scores 1000 test images

mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000
```

Exact versions from the run that produced the results are in `requirements-lock.txt`.

Dependency note: TensorFlow 2.16+ ships Keras 3, which `tensorflow-model-optimization` does not support. The pins in `requirements.txt` plus `TF_USE_LEGACY_KERAS=1` (set in `src/__init__.py` before TensorFlow is imported) make `tf.keras` resolve to `tf-keras` 2.x. The pipeline exits with a clear message if Keras 3 is active.

## Repo layout

```
run_pipeline.py      orchestrates all stages and MLflow logging
predict.py           loads the registered champion and scores test images
params.yaml          all hyperparameters, eval settings, gate thresholds
src/data.py          CIFAR-10 split, augmentation, calibration generator
src/model.py         CNN definition
src/training.py      baseline, QAT and pruning fine-tuning, sparsity check
src/compress.py      Keras -> TFLite for each compression mode
src/tflite_eval.py   accuracy, gzip size, latency
src/gate.py          deployment gate and champion selection (TensorFlow-free)
src/report.py        Pareto plots, tables, README block (TensorFlow-free)
src/serving.py       MLflow pyfunc wrapper + registration with alias
tests/               unit tests run in CI
results/             committed outputs of the full run
docs/                MLflow screenshots
```

## Notes and limitations

- Latency is measured on a laptop CPU with 1 thread through the TFLite interpreter. On x86, int8 kernels are not always faster than float32, so gate passes here may come from size rather than speed. Results on an ARM phone or an int8 accelerator would differ.
- Accuracy uses the full 10k CIFAR-10 test set, which is only used for final metrics; early stopping and int8 calibration use the validation split.
- Runs are seeded, but TensorFlow CPU training is not bit-exact across machines, so expect small differences in the second decimal.
