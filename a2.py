"""VAE 测试脚本：快速训练 + 重建 + 随机生成，并把结果保存为图片。"""
import os
import time

import numpy as np

from ocl_torch import VAE

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data", "mnist", "mnist.npz")


def to_grid(imgs, nrow, path):
    """把 (n, 784) 的图片拼成灰度网格并保存。"""
    from PIL import Image

    imgs = np.clip(imgs, 0, 1).reshape(-1, 28, 28)
    n = len(imgs)
    ncol = (n + nrow - 1) // nrow
    canvas = np.zeros((nrow * 28, ncol * 28), np.float32)
    for k in range(n):
        r, c = divmod(k, ncol)
        canvas[r * 28:(r + 1) * 28, c * 28:(c + 1) * 28] = imgs[k]
    Image.fromarray((canvas * 255).astype(np.uint8)).save(path)
    print("已保存", path)


def main():
    d = np.load(DATA)
    x_train, x_test = d["xtr"], d["xte"]

    vae = VAE(batch_size=2048)

    # 1) 训练（beta=4 采样更清晰；前 10 轮 KL 升温 + 余弦学习率衰减改善重建）
    t0 = time.time()
    vae.fit(x_train, epochs=300, lr=1e-3, beta=4.0, warmup=10, lr_min=1e-4, verbose=True)
    print(f"训练耗时 {time.time() - t0:.2f}s")

    # 2) 重建
    x = x_test[:64]
    rec = vae.reconstruct(x).numpy()
    mse = float(((rec - x) ** 2).mean())
    print(f"重建 MSE = {mse:.4f}")
    to_grid(np.concatenate([x, rec], 0), 16, os.path.join(ROOT, "vae_recon.png"))

    # 3) 随机采样生成（temperature>1 更锐利）
    gen = vae.sample(64, seed=123, temperature=1.3).numpy()
    to_grid(gen, 8, os.path.join(ROOT, "vae_sample.png"))

    # 4) state_dict 往返检查
    sd = vae.state_dict()
    vae.load_state_dict(sd)
    print("state_dict 往返正常，参数键:", list(sd.keys()))


if __name__ == "__main__":
    main()
