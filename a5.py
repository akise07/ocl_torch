"""用 ocl_torch 的 C + OpenCL 运行时特化架构搭建并训练 ViT（MNIST）。

说明：OpenCL 内核由 Python 在运行时按维度生成（patch 数、token 数、dim、
heads、MLP 等写入 #define），再由 C 宿主 clBuildProgram 编译；前向、反向、
Adam 更新全部在 GPU 上执行。
"""
import os
import time

import numpy as np
import torch

from mnist import load_mnist
from ocl_torch import ViT

BATCH = 128
EPOCHS = int(os.getenv("EPOCHS", "3"))
LR = 1e-3


def main() -> None:
    np.random.seed(0)
    torch.manual_seed(0)
    xtr, ytr, xte, yte = load_mnist()
    print(f"训练集 {xtr.shape}, 测试集 {xte.shape}")

    vit = ViT(img=28, patch=4, dim=64, heads=4, depth=2, mlp=128,
              nclass=10, batch_size=BATCH)
    print(f"ViT: patch={vit.patch}, tokens={vit.tokens}, dim={vit.dim}, "
          f"heads={vit.heads}, depth={vit.depth}, mlp={vit.mlp}")
    print(f"参数量(含 128 对齐填充) {vit._ensure_engine().num_params() / 1e3:.1f}K")

    t0 = time.time()
    vit.fit(xtr, ytr, epochs=EPOCHS, lr=LR, x_test=xte, y_test=yte, verbose=True)
    print(f"总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
