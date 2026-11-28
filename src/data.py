import numpy as np
import tensorflow as tf

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
AUTOTUNE = tf.data.AUTOTUNE


def to_float(x):
    return x.astype(np.float32) / 255.0


def load_cifar10(val_size, seed, train_subset=None, test_subset=None):
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    y_train = y_train.reshape(-1).astype(np.int64)
    y_test = y_test.reshape(-1).astype(np.int64)

    idx = np.random.default_rng(seed).permutation(len(x_train))
    val_idx, train_idx = idx[:val_size], idx[val_size:]
    if train_subset:
        train_idx = train_idx[:train_subset]
    if test_subset:
        x_test, y_test = x_test[:test_subset], y_test[:test_subset]

    return {
        "x_train": x_train[train_idx], "y_train": y_train[train_idx],
        "x_val": to_float(x_train[val_idx]), "y_val": y_train[val_idx],
        "x_test": to_float(x_test), "y_test": y_test,
    }


def load_test_set(n=None):
    (_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    x_test, y_test = to_float(x_test), y_test.reshape(-1).astype(np.int64)
    if n:
        x_test, y_test = x_test[:n], y_test[:n]
    return x_test, y_test


def _augment(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    image = tf.image.random_flip_left_right(image)
    image = tf.image.resize_with_crop_or_pad(image, 40, 40)
    image = tf.image.random_crop(image, size=[32, 32, 3])
    return image, label


def _cast(image, label):
    return tf.cast(image, tf.float32) / 255.0, label


def make_train_ds(x_uint8, y, batch_size, seed, augment=True):
    ds = tf.data.Dataset.from_tensor_slices((x_uint8, y))
    ds = ds.shuffle(len(x_uint8), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(_augment if augment else _cast, num_parallel_calls=AUTOTUNE)
    return ds.batch(batch_size).prefetch(AUTOTUNE)


def representative_dataset(x, n):
    def gen():
        for i in range(min(n, len(x))):
            yield [x[i:i + 1].astype(np.float32)]
    return gen
