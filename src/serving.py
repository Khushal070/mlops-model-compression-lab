import numpy as np
import mlflow.pyfunc

from .config import ROOT


class TFLiteClassifier(mlflow.pyfunc.PythonModel):

    def load_context(self, context):
        import tensorflow as tf

        self._interpreter = tf.lite.Interpreter(model_path=context.artifacts["tflite_model"])
        self._interpreter.allocate_tensors()
        self._batch = None

    def predict(self, context, model_input, params=None):
        from .tflite_eval import prepare_input

        x = np.asarray(model_input, dtype=np.float32)
        if x.ndim == 3:
            x = x[np.newaxis]
        interp = self._interpreter
        inp = interp.get_input_details()[0]
        if self._batch != len(x):
            interp.resize_tensor_input(inp["index"], list(x.shape))
            interp.allocate_tensors()
            inp = interp.get_input_details()[0]
            self._batch = len(x)
        out = interp.get_output_details()[0]
        interp.set_tensor(inp["index"], prepare_input(x, inp))
        interp.invoke()
        return np.argmax(interp.get_tensor(out["index"]), axis=1).astype(np.int64)


def log_and_register_champion(champion, params, sample_x):
    import mlflow
    import tensorflow as tf
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient

    from .tflite_eval import tflite_predict

    sample_x = sample_x.astype(np.float32)
    signature = infer_signature(sample_x, tflite_predict(champion["path"], sample_x).astype(np.int64))
    name = params["mlflow"]["registered_model"]
    alias = params["mlflow"]["champion_alias"]

    with mlflow.start_run(run_id=champion["run_id"], nested=True):
        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=TFLiteClassifier(),
            artifacts={"tflite_model": str(champion["path"])},
            code_paths=[str(ROOT / "src")],
            signature=signature,
            pip_requirements=[f"tensorflow=={tf.__version__}", f"numpy=={np.__version__}",
                              f"mlflow=={mlflow.__version__}"],
        )

    version = mlflow.register_model(f"runs:/{champion['run_id']}/model", name).version
    client = MlflowClient()
    client.set_registered_model_alias(name, alias, version)
    for key in ("variant", "technique", "mode"):
        client.set_model_version_tag(name, version, key, str(champion[key]))
    client.set_model_version_tag(name, version, "accuracy", f"{champion['accuracy']:.4f}")
    client.set_model_version_tag(name, version, "size_ratio", f"{champion['size_ratio']:.2f}")
    client.update_model_version(
        name, version,
        description=(f"{champion['variant']}: {champion['accuracy'] * 100:.2f}% test accuracy, "
                     f"{champion['size_ratio']:.2f}x smaller and {champion['speedup']:.2f}x "
                     f"speedup vs float32 TFLite. Passed gate on {champion['passed_on']}."))
    return {"name": name, "version": str(version), "alias": alias}
