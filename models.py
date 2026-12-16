"""Tiga arsitektur (Tabel 2.27): CNN rancangan sendiri, MobileNetV2, ResNet-18.
Lapisan konvolusi pertama otomatis menyesuaikan jumlah kanal masukan (3 / 8 / 24)."""
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

def custom_cnn(input_shape, n_classes, dropout=0.4, l2=0.0, filters=(32, 64, 128), **_):
    reg = keras.regularizers.l2(l2) if l2 else None
    inp = keras.Input(shape=input_shape); x = inp
    for f in filters:                                   # Conv3x3 -> BN -> ReLU -> MaxPool2x2
        x = layers.Conv2D(f, 3, padding="same", kernel_regularizer=reg)(x)
        x = layers.BatchNormalization()(x); x = layers.ReLU()(x); x = layers.MaxPooling2D(2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=reg)(x)
    x = layers.Dropout(dropout)(x)
    return keras.Model(inp, layers.Dense(n_classes, activation="softmax")(x), name="custom_cnn")

def _basic_block(x, f, stride):
    s = x
    x = layers.Conv2D(f, 3, strides=stride, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
    x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x); x = layers.BatchNormalization()(x)
    if stride != 1 or s.shape[-1] != f:
        s = layers.BatchNormalization()(layers.Conv2D(f, 1, strides=stride, use_bias=False)(s))
    return layers.ReLU()(layers.Add()([x, s]))

def resnet18(input_shape, n_classes, dropout=0.4, **_):
    """ResNet-18 (dilatih dari awal; keras.applications tidak menyediakan bobot ResNet-18)."""
    inp = keras.Input(shape=input_shape)
    x = layers.Conv2D(64, 7, strides=2, padding="same", use_bias=False)(inp)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
    x = layers.MaxPooling2D(3, strides=2, padding="same")(x)
    for f, s in [(64, 1), (128, 2), (256, 2), (512, 2)]:
        x = _basic_block(x, f, s); x = _basic_block(x, f, 1)
    x = layers.Dropout(dropout)(layers.GlobalAveragePooling2D()(x))
    return keras.Model(inp, layers.Dense(n_classes, activation="softmax")(x), name="resnet18")

def _transfer_imagenet(donor, target, in_ch):
    """Salin bobot pralatih per nama lapisan. Konvolusi pertama (3 kanal) diadaptasi ke `in_ch` kanal:
    kernel dirata-ratakan di sumbu kanal, direplikasi, lalu diskalakan 3/in_ch."""
    for layer in target.layers:
        try:
            src = donor.get_layer(layer.name)
        except ValueError:
            continue
        w_src, w_tgt = src.get_weights(), layer.get_weights()
        if not w_tgt:
            continue
        if layer.name == "Conv1" and w_src[0].shape[2] == 3 and in_ch != 3:
            k = np.repeat(w_src[0].mean(axis=2, keepdims=True), in_ch, axis=2) * (3.0 / in_ch)
            layer.set_weights([k] + w_src[1:])
        elif all(a.shape == b.shape for a, b in zip(w_src, w_tgt)) and len(w_src) == len(w_tgt):
            layer.set_weights(w_src)

def mobilenetv2(input_shape, n_classes, dropout=0.4, pretrained=False, **_):
    base = keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights=None)
    if pretrained:   # butuh internet (unduh bobot ImageNet); lapisan pertama diadaptasi
        donor = keras.applications.MobileNetV2(input_shape=(128, 128, 3), include_top=False, weights="imagenet")
        _transfer_imagenet(donor, base, input_shape[-1])
    x = layers.Dropout(dropout)(layers.GlobalAveragePooling2D()(base.output))
    return keras.Model(base.input, layers.Dense(n_classes, activation="softmax")(x), name="mobilenetv2")

def build_model(arch, input_shape, n_classes, **kw):
    return {"custom": custom_cnn, "mobilenetv2": mobilenetv2, "resnet18": resnet18}[arch](
        input_shape, n_classes, **kw)
