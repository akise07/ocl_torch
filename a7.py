"""在 Olivetti 人脸上训练 ocl_torch 的空间隐变量自编码器 + 整流流先验。

编码器复用 C + OpenCL 的 ViT，取每个 8×8 patch token 投影成 16 维隐变量
（8×8×16 空间隐空间）；解码器逐 patch 重建，避免全局 MLP 的低频条带。
先验用 Rectified Flow：从高斯噪声出发，Euler 少步积分生成新隐变量再解码。
"""
import os
import time

import numpy as np
import torch
from PIL import Image
from sklearn.datasets import fetch_olivetti_faces

from ocl_torch import ViTAE, RectifiedFlow

IMG = 64
EPOCHS = int(os.getenv("EPOCHS", "3000"))
FLOW_EPOCHS = int(os.getenv("FLOW_EPOCHS", "3000"))
STEPS = int(os.getenv("STEPS", "24"))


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

    ae_ckpt = os.path.join(root, "faces_vitae_ae.pt")
    model.save(ae_ckpt)
    print(f"已保存重建模型 {ae_ckpt}")

    recon = model.reconstruct(x[:40]).numpy()
    mse = float(((recon - x[:40]) ** 2).mean())
    print(f"重建 MSE {mse:.5f}")

    # 编码全部训练数据，标准化后训练整流流先验
    lat = model.encode(x).numpy()
    mean, std = model.latent_stats()
    latn = ((lat - mean) / std).astype(np.float32)
    print(f"隐变量 {lat.shape}")

    t1 = time.time()
    flow = RectifiedFlow(dim=lat.shape[1], hidden=512, tfeat=16, batch_size=128)
    flow.fit(latn, epochs=FLOW_EPOCHS, lr=1e-3, seed=0)
    print(f"整流流训练完成，用时 {time.time() - t1:.1f}s")

    samples = model.sample(flow, 60, steps=STEPS, seed=1).numpy()
    save_grid(np.concatenate([x[:40], recon], 0), 10,
              os.path.join(root, "faces_vitae_recon.png"))
    save_grid(samples, 10, os.path.join(root, "faces_vitae_sample.png"))
    print("已保存 faces_vitae_recon.png / faces_vitae_sample.png")


if __name__ == "__main__":
    main()
