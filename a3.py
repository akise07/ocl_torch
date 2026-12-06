"""OCLNet 测试：像 torch 一样用 nn 层定义网络，运行时按维度编译 OpenCL 内核。

覆盖：
1. nn.Sequential 解析为层规格
2. 前向与 torch 参考实现对齐
3. MNIST 训练精度
4. predict / state_dict 往返
5. 任意层数与非 128 对齐维度
"""
import os
import time

import numpy as np
import torch
from torch import nn

from ocl_torch import OCLNet

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data", "mnist", "mnist.npz")


def main():
    d = np.load(DATA)
    x_train, y_train = d["xtr"], d["ytr"]
    x_test, y_test = d["xte"], d["yte"]

    # 1) 用 nn 层定义网络（引擎在首次调用时按这些层的维度生成并编译内核）
    seq = nn.Sequential(
        nn.Linear(784, 256), nn.ReLU(),
        nn.Linear(256, 10),
    )
    model = OCLNet(seq, batch_size=2048)
    print("层规格:", model.spec)

    # 2) 前向与 torch 参考对齐（half 存储会带来少量误差）
    with torch.no_grad():
        h = torch.relu(torch.from_numpy(x_test[:2048]) @ seq[0].weight.t() + seq[0].bias)
        ref = (h @ seq[2].weight.t() + seq[2].bias).numpy()
    got = model(x_test[:2048]).numpy()
    err = float(np.abs(got - ref).max())
    print(f"前向对齐：max_abs_diff={err:.2e}")
    assert err < 1e-2, err

    # 3) 训练
    model.reset_parameters()
    t0 = time.time()
    hist = model.fit(x_train, y_train, epochs=100, batch_size=2048, lr=8e-3,
                     x_test=x_test, y_test=y_test)
    acc = hist[-1][2]
    print(f"训练耗时 {time.time() - t0:.2f}s")
    assert acc > 0.90, acc

    # 4) predict 与 state_dict 往返
    pred = model.predict(x_test[:512])
    assert pred.shape == (512,) and pred.dtype == torch.int64
    assert float((pred.numpy() == y_test[:512]).mean()) > 0.90
    sd = model.state_dict()
    model.load_state_dict(sd)
    print("predict / state_dict 往返正常，参数键:", list(sd.keys()))

    # 5) 任意层数 + 非 128 对齐维度（100->128->7），验证填充逻辑
    m2 = OCLNet(nn.Sequential(
        nn.Linear(100, 128), nn.Tanh(),
        nn.Linear(128, 7),
    ), batch_size=2048)
    out = m2(torch.randn(130, 100)).numpy()
    assert out.shape == (130, 7), out.shape
    p2 = m2.predict(torch.randn(130, 100))
    assert p2.shape == (130,)
    print("任意维度网络正常：", m2.spec)

    print("OCLNet 测试通过 ✓")


if __name__ == "__main__":
    main()
