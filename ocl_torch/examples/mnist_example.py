"""ocl_torch MNIST 示例：PyTorch 张量进出，C + OpenCL 执行训练。"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from ocl_torch import MLP  # noqa: E402

DATA = os.path.join(ROOT, "data", "mnist", "mnist.npz")


def main():
    d = np.load(DATA)
    x_train = torch.from_numpy(d["xtr"])
    y_train = torch.from_numpy(d["ytr"]).long()
    x_test = torch.from_numpy(d["xte"])
    y_test = torch.from_numpy(d["yte"]).long()

    model = MLP(batch_size=2048)
    model.fit(x_train, y_train, epochs=100, batch_size=2048, lr=8e-3,
              x_test=x_test, y_test=y_test)

    pred = model.predict(x_test)
    acc = (pred == y_test).float().mean().item()
    print(f"最终测试准确率: {acc:.4f}")

    logits = model(x_test[:2048])
    print(f"logits 形状: {tuple(logits.shape)}, dtype={logits.dtype}")
    print(f"state_dict keys: {list(model.state_dict().keys())}")


if __name__ == "__main__":
    main()
