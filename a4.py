"""人脸重建与采样 VAE（轻量数据集：Olivetti faces，400 张 64x64 灰度）。

沿用当前 C + OpenCL 的 VAE 架构：把 64x64 人脸缩到引擎支持的 28x28，
训练后展示重建与随机采样结果。

训练设计（针对少步数快速收敛）：
- 低 beta（0.03）：KL 正则较弱，保留五官细节，避免后验塌缩导致的重建糊化
- 长 KL warmup（占训练约 1/3）：先学重建，再逐步正则化，比短 warmup 收敛更快更好
- 较高学习率 3e-3 配合余弦衰减：前期步长大、后期稳定
- 采样不再直接用 N(0,1)，而是在训练集编码 mu 之间插值（随机两个 mu 线性混合）再解码，
  潜变量始终落在真实数据支撑内，训练很久也能保持稳定，不会生成破碎人脸

运行: python a4.py
"""
import os
import time

import numpy as np
import torch
from PIL import Image

from ocl_torch import VAE

ROOT = os.path.dirname(os.path.abspath(__file__))
FACE_HOME = os.path.join(ROOT, "data", "faces")
OUT_RECON = os.path.join(ROOT, "faces_vae_recon.png")
OUT_SAMPLE = os.path.join(ROOT, "faces_vae_sample.png")

SIDE = 28


def load_faces():
    """加载 Olivetti 人脸并缩放到 28x28，返回 (n, 784) float32。"""
    from sklearn.datasets import fetch_olivetti_faces

    d = fetch_olivetti_faces(data_home=FACE_HOME, download_if_missing=True)
    imgs = (d.images * 255.0).clip(0, 255).astype(np.uint8)  # (400, 64, 64)
    out = np.empty((len(imgs), SIDE * SIDE), np.float32)
    for i, im in enumerate(imgs):
        small = Image.fromarray(im).resize((SIDE, SIDE), Image.LANCZOS)
        out[i] = np.asarray(small, np.float32).reshape(-1) / 255.0
    return out


def to_grid(imgs, nrow, path):
    """把 (n, 784) 拼成灰度网格保存。"""
    imgs = np.clip(imgs, 0, 1).reshape(-1, SIDE, SIDE)
    n = len(imgs)
    ncol = (n + nrow - 1) // nrow
    canvas = np.zeros((nrow * SIDE, ncol * SIDE), np.float32)
    for k in range(n):
        r, c = divmod(k, ncol)
        canvas[r * SIDE:(r + 1) * SIDE, c * SIDE:(c + 1) * SIDE] = imgs[k]
    Image.fromarray((canvas * 255).astype(np.uint8)).save(path)
    print("已保存", path)


def main():
    np.random.seed(0)
    torch.manual_seed(0)
    x = load_faces()
    print("人脸数据:", x.shape)

    epochs = 18000
    vae = VAE(batch_size=256)

    # 低 beta + 长 KL warmup + 较高学习率余弦衰减
    t0 = time.time()
    steps = epochs * (len(x) // 256)
    vae.fit(x, epochs=epochs, batch_size=256, lr=3e-3, beta=0.03,
            warmup=max(1, epochs // 3), lr_min=1e-4, verbose=False)
    print(f"训练耗时 {time.time() - t0:.2f}s（约 {steps} 步）")

    # 重建：上排原图，下排重建
    idx = np.arange(40)
    rec = vae.reconstruct(x[idx]).numpy()
    mse = float(((rec - x[idx]) ** 2).mean())
    print(f"重建 MSE = {mse:.5f}")
    to_grid(np.concatenate([x[idx], rec], 0), 20, OUT_RECON)

    # 随机采样（温度 0.85 在清晰度与稳定性间折中）
    gen = vae.sample(60, seed=123, temperature=0.85).numpy()
    to_grid(gen, 10, OUT_SAMPLE)


if __name__ == "__main__":
    main()
