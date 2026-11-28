import mlflow
import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot

from .data import make_train_ds
from .model import build_cnn


class MLflowEpochLogger(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        for key, value in (logs or {}).items():
            try:
                mlflow.log_metric(key, float(value), step=epoch)
            except (TypeError, ValueError):
                pass


def _compile(model, lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])


def _fresh_copy(model):
    clone = tf.keras.models.clone_model(model)
    clone.set_weights(model.get_weights())
    return clone


def _fit(model, params, data, epochs, callbacks):
    ds = make_train_ds(data["x_train"], data["y_train"],
                       params["baseline"]["batch_size"], params["seed"])
    return model.fit(ds, validation_data=(data["x_val"], data["y_val"]),
                     validation_batch_size=256, epochs=epochs,
                     callbacks=callbacks, verbose=2)


def evaluate_keras(model, x, y):
    _compile(model, 1e-4)
    _, acc = model.evaluate(x, y, batch_size=256, verbose=0)
    return float(acc)


def train_baseline(params, data, save_path):
    cfg = params["baseline"]
    model = build_cnn(tuple(params["model"]["filters"]), params["model"]["dropout"])
    _compile(model, cfg["lr"])
    callbacks = [
        MLflowEpochLogger(),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=2, min_lr=1e-5, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy",
                                         patience=cfg["early_stopping_patience"],
                                         restore_best_weights=True, verbose=1),
    ]
    history = _fit(model, params, data, cfg["epochs"], callbacks)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(save_path))
    return model, len(history.history["loss"])


def train_qat(params, data, baseline):
    cfg = params["qat"]
    q_model = tfmot.quantization.keras.quantize_model(_fresh_copy(baseline))
    _compile(q_model, cfg["lr"])
    _fit(q_model, params, data, cfg["epochs"], [MLflowEpochLogger()])
    return q_model


def train_pruned(params, data, baseline, target_sparsity):
    cfg = params["pruning"]
    batch_size = params["baseline"]["batch_size"]
    steps_per_epoch = int(np.ceil(len(data["x_train"]) / batch_size))
    end_step = steps_per_epoch * max(cfg["epochs"] - 1, 1)
    schedule = tfmot.sparsity.keras.PolynomialDecay(
        initial_sparsity=cfg["initial_sparsity"], final_sparsity=target_sparsity,
        begin_step=0, end_step=end_step, frequency=min(100, max(1, end_step // 10)))
    pruned = tfmot.sparsity.keras.prune_low_magnitude(_fresh_copy(baseline),
                                                      pruning_schedule=schedule)
    _compile(pruned, cfg["lr"])
    _fit(pruned, params, data, cfg["epochs"],
         [tfmot.sparsity.keras.UpdatePruningStep(), MLflowEpochLogger()])
    return tfmot.sparsity.keras.strip_pruning(pruned)


def kernel_sparsity(model):
    zeros = total = 0
    for layer in model.layers:
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.Dense)):
            kernel = layer.get_weights()[0]
            zeros += int(np.sum(kernel == 0))
            total += kernel.size
    return zeros / total if total else 0.0
