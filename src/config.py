import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PARAMS_PATH = ROOT / "params.yaml"


def load_params(path=PARAMS_PATH):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_fast_mode(params):
    p = copy.deepcopy(params)
    p["data"].update({"val_size": 1000, "train_subset": 5000, "test_subset": 1000})
    p["baseline"]["epochs"] = 1
    p["qat"]["epochs"] = 1
    p["pruning"]["epochs"] = 1
    p["eval"].update({"latency_runs": 50, "latency_warmup": 5, "representative_samples": 50})
    p["mlflow"]["experiment"] += "-smoke"
    p["mlflow"]["registered_model"] += "-smoke"
    p["output"].update({"artifacts_dir": "artifacts/smoke",
                        "results_dir": "results/smoke",
                        "update_readme": False})
    return p


def tracking_uri(params):
    uri = params["mlflow"]["tracking_uri"]
    prefix = "sqlite:///"
    if uri.startswith(prefix):
        db_path = Path(uri[len(prefix):])
        if not db_path.is_absolute():
            db_path = ROOT / db_path
        return prefix + db_path.as_posix()
    return uri


def flatten(d, prefix=""):
    out = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, name + "."))
        else:
            out[name] = value
    return out


def set_seed(seed):
    import random

    import numpy as np
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
