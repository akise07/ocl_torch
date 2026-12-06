"""只训练整流流先验（复用已训练好的重建网络，不重新训练自编码器）。

前置：先运行一次 a7.py，会保存重建模型 faces_vitae_ae.pt。
本脚本加载该检查点，编码全部人脸、标准化隐变量，然后只训练 Rectified Flow，
最后采样并保存 faces_vitae_sample.png。
"""
import os
import time

import numpy as np
import torch
from sklearn.datasets import fetch_olivetti_faces

from ocl_torch import ViTAE, RectifiedFlow
from a7 import save_grid

ROOT = os.path.dirname(os.path.abspath(__file__))
AE_CKPT = os.getenv("AE_CKPT", os.path.join(ROOT, "faces_vitae_ae.pt"))
FLOW_EPOCHS = int(os.getenv("FLOW_EPOCHS", "3000"))
STEPS = int(os.getenv("STEPS", "24"))
HIDDEN = int(os.getenv("FLOW_HIDDEN", "512"))


def main() -> None:
    np.random.seed(0)
    torch.manual_seed(0)

    if not os.path.exists(AE_CKPT):
        raise SystemExit(f"找不到重建模型 {AE_CKPT}，请先运行一次 python a7.py 生成。")

    d = fetch_olivetti_faces(data_home=os.path.join(ROOT, "data", "faces"))
    x = d.images.astype(np.float32).reshape(len(d.images), -1)

    # 加载已训练好的重建网络（不重新训练）
    model = ViTAE.load(AE_CKPT)
    model._train_x = x
    recon = model.reconstruct(x[:40]).numpy()
    print(f"加载重建模型完成，重建 MSE {float(((recon - x[:40]) ** 2).mean()):.5f}")

    # 编码全体人脸并标准化，作为整流流训练目标
    lat = model.encode(x).numpy()
    mean, std = model.latent_stats()
    latn = ((lat - mean) / std).astype(np.float32)
    print(f"隐变量 {lat.shape}")

    t0 = time.time()
    flow = RectifiedFlow(dim=lat.shape[1], hidden=HIDDEN, tfeat=16, batch_size=256)
    flow.fit(latn, epochs=FLOW_EPOCHS, lr=1e-3, seed=0)
    print(f"整流流训练完成，用时 {time.time() - t0:.1f}s")

    samples = model.sample(flow, 60, steps=STEPS, seed=1).numpy()
    save_grid(samples, 10, os.path.join(ROOT, "faces_vitae_sample.png"))
    print("已保存 faces_vitae_sample.png")


if __name__ == "__main__":
    main()
