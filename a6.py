"""在 Olivetti 人脸数据上训练 ocl_torch 的 C + OpenCL ViT（40 类身份分类）。

数据：400 张 64x64 灰度人脸（40 人 x 10 张）。
划分：每人前 7 张训练（280），后 3 张测试（120）。
增强：训练集做水平翻转，扩到 560 张。
"""
import os
import time

import numpy as np
import torch
from sklearn.datasets import fetch_olivetti_faces

from ocl_torch import ViT

EPOCHS = int(os.getenv("EPOCHS", "300"))
LR = 1e-3


def main() -> None:
    root = os.path.dirname(os.path.abspath(__file__))
    d = fetch_olivetti_faces(data_home=os.path.join(root, "data", "faces"))
    img = d.images.astype(np.float32)              # (400, 64, 64), 0..1
    y = d.target.astype(np.int64)
    x = img.reshape(len(img), -1)
    print(f"人脸数据 {x.shape}, 类别数 {y.max() + 1}")

    idx = np.arange(400).reshape(40, 10)
    tr = idx[:, :7].reshape(-1)
    te = idx[:, 7:].reshape(-1)
    xtr, ytr = x[tr], y[tr]
    xte, yte = x[te], y[te]
    # 水平翻转增强
    flip = img[tr][:, :, ::-1].reshape(len(tr), -1)
    xtr = np.concatenate([xtr, flip], 0)
    ytr = np.concatenate([ytr, ytr], 0)
    print(f"训练 {xtr.shape[0]}（含翻转增强）, 测试 {xte.shape[0]}")

    np.random.seed(0)
    torch.manual_seed(0)
    vit = ViT(img=64, patch=8, dim=64, heads=8, depth=2, mlp=128,
              nclass=40, batch_size=128)
    print(f"ViT: tokens={vit.tokens}, patch_dim={vit.pd}, "
          f"params={vit._ensure_engine().num_params() / 1e3:.1f}K")

    t0 = time.time()
    vit.fit(xtr, ytr, epochs=EPOCHS, lr=LR, verbose=True)
    train_acc = float((vit.predict(xtr).numpy() == ytr).mean())
    test_acc = float((vit.predict(xte).numpy() == yte).mean())
    print(f"训练精度 {train_acc:.4f}, 测试精度 {test_acc:.4f}, "
          f"耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
