"""在 Olivetti 人脸上训练 ocl_torch 的 ViT 自编码器（重建 + 生成）。

编码器复用 C + OpenCL 的 ViT（运行时按维度生成内核），取 CLS 作为 64 维隐向量；
解码器为 Linear(64,256)+GELU+Linear(256,4096)。训练用 MSE。
生成：在训练集隐向量之间插值后解码，输出 64x64 人脸。
"""
import os
import time

import numpy as np
import torch
from PIL import Image
from sklearn.datasets import fetch_olivetti_faces

from ocl_torch import ViTAE

IMG = 64
EPOCHS = int(os.getenv("EPOCHS", "3000"))


def save_grid(faces, nrow, path):
    a = np.clip(faces, 0, 1).reshape(-1, IMG, IMG)
    n = len(a)
    ncol = (n + nrow - 1) // nrow
    canvas = np.zeros((nrow * IMG, ncol * IMG), np.float32)
    for k in range(n):
        r, c = divmod(k, ncol)
        canvas[r * IMG:(r + 1) * IMG, c * IMG:(c + 1) * IMG] = a[k]
    Image.fromarray((canvas * 255).astype(np.uint8)).save(path)


def main() -> None:
    root = os.path.dirname(os.path.abspath(__file__))
    d = fetch_olivetti_faces(data_home=os.path.join(root, "data", "faces"))
    x = d.images.astype(np.float32).reshape(len(d.images), -1)
    print(f"人脸数据 {x.shape}")

    np.random.seed(0)
    torch.manual_seed(0)
    model = ViTAE(img=IMG, patch=8, dim=64, heads=8, depth=2, mlp=128,
                  batch_size=128)
    print(f"ViTAE: tokens={model.tokens}, latent={model.dim}, "
          f"params={model._ensure_engine().num_params() / 1e6:.2f}M")

    t0 = time.time()
    model.fit(x, epochs=EPOCHS, lr=1e-3, verbose=True)
    print(f"训练完成，用时 {time.time() - t0:.1f}s")

    recon = model.reconstruct(x[:40]).numpy()
    mse = float(((recon - x[:40]) ** 2).mean())
    print(f"重建 MSE {mse:.5f}")

    samples = model.sample(60, seed=1).numpy()
    save_grid(np.concatenate([x[:40], recon], 0), 10,
              os.path.join(root, "faces_vitae_recon.png"))
    save_grid(samples, 10, os.path.join(root, "faces_vitae_sample.png"))
    print("已保存 faces_vitae_recon.png / faces_vitae_sample.png")


if __name__ == "__main__":
    main()
