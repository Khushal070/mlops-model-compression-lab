import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import platform
import time

from src.config import (PARAMS_PATH, ROOT, apply_fast_mode, flatten,
                        load_params, set_seed, tracking_uri)
from src.gate import gate_decision, select_champion
from src.report import write_reports


def main():
    parser = argparse.ArgumentParser(description="Run the model compression pipeline.")
    parser.add_argument("--fast", action="store_true", help="quick smoke-test run")
    args = parser.parse_args()

    params = load_params()
    if args.fast:
        params = apply_fast_mode(params)

    import mlflow
    import numpy as np
    import tensorflow as tf
    import tensorflow_model_optimization as tfmot

    from src.compress import convert_to_tflite
    from src.data import load_cifar10, representative_dataset
    from src.serving import log_and_register_champion
    from src.tflite_eval import evaluate_tflite
    from src.training import (evaluate_keras, kernel_sparsity, train_baseline,
                              train_pruned, train_qat)

    if not tf.keras.__name__.startswith("tf_keras"):
        raise SystemExit(f"tf.keras resolves to {tf.keras.__name__}; tfmot needs Keras 2. "
                         "Install tf-keras and keep TF_USE_LEGACY_KERAS=1.")
    import tf_keras
    keras_version = tf_keras.__version__

    set_seed(params["seed"])
    art_dir = ROOT / params["output"]["artifacts_dir"]
    res_dir = ROOT / params["output"]["results_dir"]
    art_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(tracking_uri(params))
    mlflow.set_experiment(params["mlflow"]["experiment"])

    d = params["data"]
    data = load_cifar10(d["val_size"], params["seed"], d["train_subset"], d["test_subset"])
    print(f"[data] train={len(data['x_train'])} val={len(data['x_val'])} "
          f"test={len(data['x_test'])}")

    rows = []
    t_start = time.time()

    with mlflow.start_run(run_name="compression_pipeline"):
        mlflow.log_params(flatten(params))
        mlflow.set_tags({"mode": "fast" if args.fast else "full",
                         "tensorflow": tf.__version__, "keras": keras_version,
                         "tfmot": tfmot.__version__, "python": platform.python_version(),
                         "platform": platform.platform(), "cpu_count": os.cpu_count()})
        mlflow.log_artifact(str(PARAMS_PATH))

        def export(name, technique, model, mode, source_run_id, extra=None, rep=None):
            path = convert_to_tflite(model, art_dir / f"{name}.tflite", mode, rep)
            metrics = evaluate_tflite(path, data["x_test"], data["y_test"], params["eval"])
            with mlflow.start_run(run_name=name, nested=True) as run:
                mlflow.log_params({"variant": name, "technique": technique,
                                   "tflite_mode": mode, **(extra or {})})
                mlflow.log_metrics(metrics)
                mlflow.set_tags({"stage": "export", "source_training_run_id": source_run_id})
                mlflow.log_artifact(str(path), artifact_path="tflite")
                row = {"variant": name, "technique": technique, "mode": mode,
                       "path": str(path), "run_id": run.info.run_id, **metrics}
            rows.append(row)
            print(f"[export] {name:<24} acc={metrics['accuracy'] * 100:6.2f}%  "
                  f"gzip={metrics['gzip_bytes'] / 1024:8.1f} KB  "
                  f"latency={metrics['latency_ms_median']:.3f} ms")
            return row

        with mlflow.start_run(run_name="train_baseline", nested=True) as run:
            mlflow.set_tag("stage", "train")
            baseline, epochs_run = train_baseline(params, data, art_dir / "baseline.keras")
            mlflow.log_metrics({"keras_test_accuracy": evaluate_keras(baseline, data["x_test"], data["y_test"]),
                                "epochs_run": epochs_run,
                                "param_count": baseline.count_params()})
            mlflow.log_artifact(str(art_dir / "baseline.keras"), artifact_path="keras")
            baseline_run = run.info.run_id

        reference = export("fp32_reference", "float32 TFLite (reference)", baseline, "fp32", baseline_run)
        reference["is_reference"] = True
        export("ptq_dynamic_int8", "PTQ dynamic range (int8 weights)", baseline, "dynamic_int8", baseline_run)
        export("ptq_float16", "PTQ float16 weights", baseline, "float16", baseline_run)
        rep = representative_dataset(data["x_val"], params["eval"]["representative_samples"])
        export("ptq_full_int8", "PTQ full integer (int8 I/O, calibrated)", baseline, "full_int8",
               baseline_run, {"calibration_samples": params["eval"]["representative_samples"]}, rep)

        with mlflow.start_run(run_name="train_qat", nested=True) as run:
            mlflow.set_tag("stage", "train")
            q_model = train_qat(params, data, baseline)
            mlflow.log_metric("keras_test_accuracy", evaluate_keras(q_model, data["x_test"], data["y_test"]))
            qat_run = run.info.run_id
        export("qat_int8", "Quantization-aware training (int8)", q_model, "qat_int8", qat_run)

        for target in params["pruning"]["target_sparsities"]:
            pct = int(round(target * 100))
            with mlflow.start_run(run_name=f"train_pruned{pct}", nested=True) as run:
                mlflow.set_tag("stage", "train")
                mlflow.log_param("target_sparsity", target)
                pruned = train_pruned(params, data, baseline, target)
                mlflow.log_metrics({"keras_test_accuracy": evaluate_keras(pruned, data["x_test"], data["y_test"]),
                                    "measured_kernel_sparsity": kernel_sparsity(pruned)})
                prune_run = run.info.run_id
            extra = {"target_sparsity": target}
            export(f"pruned{pct}_fp32", f"Pruning {pct}% (float32)", pruned, "fp32", prune_run, extra)
            export(f"pruned{pct}_dynamic_int8", f"Pruning {pct}% + PTQ dynamic range",
                   pruned, "dynamic_int8", prune_run, extra)

        client = mlflow.tracking.MlflowClient()
        for row in rows:
            row.update(gate_decision(row, reference, params["gate"]))
            for key in ("acc_drop_pts", "size_ratio", "speedup"):
                client.log_metric(row["run_id"], f"gate_{key}", row[key])
            gate_tag = "REFERENCE" if row.get("is_reference") else ("PASS" if row["gate_passed"] else "FAIL")
            client.set_tag(row["run_id"], "gate", gate_tag)
            if row["gate_reasons"] and not row.get("is_reference"):
                client.set_tag(row["run_id"], "gate_reasons", row["gate_reasons"])

        champion = select_champion(rows)
        registry_info = None
        if champion is not None:
            client.set_tag(champion["run_id"], "champion", "true")
            registry_info = log_and_register_champion(champion, params, data["x_test"][:8])
            print(f"[gate] champion = {champion['variant']} -> registered "
                  f"{registry_info['name']} v{registry_info['version']} @{registry_info['alias']}")
        else:
            print("[gate] no variant passed the gate; nothing registered")

        readme = ROOT / "README.md" if params["output"]["update_readme"] else None
        outputs = write_reports(rows, reference, champion, params["gate"], res_dir,
                                registry_info, readme)
        for p in outputs:
            mlflow.log_artifact(str(p), artifact_path="reports")
        mlflow.set_tag("champion", champion["variant"] if champion else "none")
        mlflow.log_metric("pipeline_minutes", (time.time() - t_start) / 60)

    print(f"[done] {(time.time() - t_start) / 60:.1f} min. Reports in {res_dir}")
    print(f"[done] MLflow UI: mlflow ui --backend-store-uri {tracking_uri(params)}")


if __name__ == "__main__":
    main()
