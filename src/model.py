import tensorflow as tf


def build_cnn(filters=(32, 64, 128), dropout=0.25, num_classes=10):
    L = tf.keras.layers
    inputs = tf.keras.Input(shape=(32, 32, 3), name="image")
    x = inputs
    for b, f in enumerate(filters, start=1):
        for c in (1, 2):
            x = L.Conv2D(f, 3, padding="same", use_bias=False, name=f"b{b}_conv{c}")(x)
            x = L.BatchNormalization(name=f"b{b}_bn{c}")(x)
            x = L.ReLU(name=f"b{b}_relu{c}")(x)
        x = L.MaxPooling2D(name=f"b{b}_pool")(x)
        x = L.Dropout(dropout, name=f"b{b}_drop")(x)
    x = L.GlobalAveragePooling2D(name="gap")(x)
    outputs = L.Dense(num_classes, activation="softmax", name="classifier")(x)
    return tf.keras.Model(inputs, outputs, name="cifar10_cnn")
