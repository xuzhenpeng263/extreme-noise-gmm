#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
cnn_baseline.py

在干净 CIFAR-10 上训练一个简单 CNN，
然后在 sigma=3.0 的高斯噪声测试集上评估。

用于与生成式基线（V66–V75）对比：
- 干净训练 CNN -> 噪声测试，大约 17% 左右准确率。
"""

import time

import numpy as np
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical


SEED = 42
np.random.seed(SEED)

NOISE_SIGMA = 3.0


def add_noise_fixed(x, sigma, seed=SEED):
    rng = np.random.RandomState(seed)
    eps = rng.normal(0.0, sigma, size=x.shape).astype(np.float32)
    return np.clip(x + eps, 0.0, 1.0)


def build_cnn(input_shape=(32, 32, 3), num_classes=10):
    """
    一个比较标准的小型 CNN，用于基线。
    """
    model = models.Sequential()
    # Block 1
    model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu",
                            input_shape=input_shape))
    model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # Block 2
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu"))
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # Block 3
    model.add(layers.Conv2D(128, (3, 3), padding="same", activation="relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # FC
    model.add(layers.Flatten())
    model.add(layers.Dense(256, activation="relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation="softmax"))

    opt = optimizers.Adam(learning_rate=1e-3)
    model.compile(
        loss="categorical_crossentropy",
        optimizer=opt,
        metrics=["accuracy"],
    )
    return model


def main():
    print("=== CNN Baseline: Clean-Train, Noisy-Test (sigma=3.0) ===")
    (x_tr, y_tr), (x_te, y_te) = cifar10.load_data()
    y_tr = y_tr.flatten()
    y_te = y_te.flatten()

    # 归一化到 [0,1]
    x_tr = x_tr.astype("float32") / 255.0
    x_te = x_te.astype("float32") / 255.0

    # one-hot 标签
    y_tr_cat = to_categorical(y_tr, num_classes=10)
    y_te_cat = to_categorical(y_te, num_classes=10)

    # 构建模型
    model = build_cnn()

    # 训练（干净训练）
    epochs = 15
    batch_size = 128

    print(f"[Train] Training CNN on clean CIFAR-10 for {epochs} epochs...")
    t0 = time.time()
    model.fit(
        x_tr,
        y_tr_cat,
        batch_size=batch_size,
        epochs=epochs,
        validation_split=0.1,
        verbose=2,
    )
    train_time = time.time() - t0
    print(f"[Train] Done. Train time = {train_time:.1f}s")

    # 在干净测试集上的效果（可选）
    loss_clean, acc_clean = model.evaluate(x_te, y_te_cat, verbose=0)
    print(f"[Eval] Clean test accuracy = {acc_clean * 100:.2f}%")

    # 构造带噪测试集
    print(f"[Eval] Adding Gaussian noise with sigma={NOISE_SIGMA} to test images...")
    x_te_noisy = add_noise_fixed(x_te, sigma=NOISE_SIGMA, seed=SEED)

    loss_noisy, acc_noisy = model.evaluate(x_te_noisy, y_te_cat, verbose=0)
    print(f"[Eval] Noisy (sigma={NOISE_SIGMA}) test accuracy = {acc_noisy * 100:.2f}%")

    print("\nSummary:")
    print(f"  Clean-train CNN, clean-test  : {acc_clean * 100:.2f}%")
    print(f"  Clean-train CNN, noisy-test  : {acc_noisy * 100:.2f}% (参考论文用的 ~17.40%)")


if __name__ == "__main__":
    main()
