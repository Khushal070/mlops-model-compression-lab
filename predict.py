import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse

import numpy as np

from src.config import apply_fast_mode, load_params, tracking_uri


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1000, help="number of test images to score")
    parser.add_argument("--fast", action="store_true", help="use the smoke-test registry entry")
    args = parser.parse_args()

    params = load_params()
    if args.fast:
        params = apply_fast_mode(params)

    import mlflow

    from src.data import CLASS_NAMES, load_test_set

    mlflow.set_tracking_uri(tracking_uri(params))
    uri = f"models:/{params['mlflow']['registered_model']}@{params['mlflow']['champion_alias']}"
    model = mlflow.pyfunc.load_model(uri)
    print(f"Loaded {uri}")

    x, y = load_test_set(args.n)
    preds = model.predict(x)
    print(f"Accuracy on first {len(y)} test images: {np.mean(preds == y) * 100:.2f}%")
    for i in range(10):
        mark = "ok " if preds[i] == y[i] else "MISS"
        print(f"  [{mark}] image {i}: predicted {CLASS_NAMES[preds[i]]:<10} true {CLASS_NAMES[y[i]]}")


if __name__ == "__main__":
    main()
