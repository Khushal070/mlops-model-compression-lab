import gzip
import os
import time
from pathlib import Path

import numpy as np
import tensorflow as tf


def file_sizes(path):
    data = Path(path).read_bytes()
    return len(data), len(gzip.compress(data, compresslevel=9))


def prepare_input(x, detail):
    dtype = detail["dtype"]
    if dtype in (np.int8, np.uint8):
        scale, zero_point = detail["quantization"]
        info = np.iinfo(dtype)
        x = np.clip(np.round(x / scale + zero_point), info.min, info.max)
    return x.astype(dtype)


def tflite_predict(path, x, batch_size=100, num_threads=None):
    interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=num_threads)
    inp = interpreter.get_input_details()[0]
    current, preds = None, []
    for start in range(0, len(x), batch_size):
        xb = x[start:start + batch_size]
        if current != len(xb):
            interpreter.resize_tensor_input(inp["index"], [len(xb), *x.shape[1:]])
            interpreter.allocate_tensors()
            inp = interpreter.get_input_details()[0]
            out = interpreter.get_output_details()[0]
            current = len(xb)
        interpreter.set_tensor(inp["index"], prepare_input(xb, inp))
        interpreter.invoke()
        preds.append(np.argmax(interpreter.get_tensor(out["index"]), axis=1))
    return np.concatenate(preds)


def measure_latency_ms(path, x, runs, warmup, num_threads=1):
    interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=num_threads)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    samples = [prepare_input(x[i % len(x)][np.newaxis], inp) for i in range(warmup + runs)]

    for s in samples[:warmup]:
        interpreter.set_tensor(inp["index"], s)
        interpreter.invoke()

    timings = []
    for s in samples[warmup:]:
        interpreter.set_tensor(inp["index"], s)
        t0 = time.perf_counter()
        interpreter.invoke()
        timings.append((time.perf_counter() - t0) * 1000.0)

    t = np.asarray(timings)
    return {"latency_ms_median": float(np.median(t)),
            "latency_ms_p95": float(np.percentile(t, 95)),
            "latency_ms_mean": float(t.mean())}


def evaluate_tflite(path, x_test, y_test, eval_cfg):
    preds = tflite_predict(path, x_test, eval_cfg["accuracy_batch_size"], os.cpu_count())
    raw_bytes, gzip_bytes = file_sizes(path)
    metrics = {"accuracy": float(np.mean(preds == y_test)),
               "raw_bytes": raw_bytes,
               "gzip_bytes": gzip_bytes}
    metrics.update(measure_latency_ms(path, x_test, eval_cfg["latency_runs"],
                                      eval_cfg["latency_warmup"],
                                      eval_cfg["latency_threads"]))
    return metrics
