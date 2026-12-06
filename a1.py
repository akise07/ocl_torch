import time

import numpy as np

from tinygrad import Tensor, Device


def main() -> None:
    print("devices:", Device.DEFAULT)

    # 1. 基础创建与逐元素运算
    a = Tensor([1, 2, 3])
    b = Tensor([4, 5, 6])
    assert (a + b).tolist() == [5, 7, 9]
    assert (a * b).tolist() == [4, 10, 18]
    print("elementwise ops OK")

    # 2. 矩阵乘法: [[1,2],[3,4]] @ [[5,6],[7,8]]
    x = Tensor([[1, 2], [3, 4]])
    y = Tensor([[5, 6], [7, 8]])
    assert x.matmul(y).tolist() == [[19, 22], [43, 50]]
    print("matmul OK")

    # 3. 自动微分: d(w^2)/dw = 2w
    w = Tensor([[2.0]])
    (dw,) = (w * w).sum().gradient(w)
    assert dw.tolist() == [[4.0]]
    print("autograd OK")

    # 4. 梯度下降拟合 y = 3x
    w = Tensor([[0.0]])
    xs = Tensor([[1.0], [2.0], [3.0]])
    ys = xs * 3.0
    for _ in range(200):
        (dw,) = ((xs.matmul(w) - ys) ** 2).mean().gradient(w)
        w.assign(w - 0.05 * dw)
    assert abs(w.item() - 3.0) < 0.01, w.item()
    print(f"training OK, learned w = {w.item():.4f}")

    # 5. GPU (OpenCL) 计算校验
    print("available devices:", list(Device.get_available_devices()))
    n = 256
    na = np.random.rand(n, n).astype(np.float32)
    nb = np.random.rand(n, n).astype(np.float32)
    ga, gb = Tensor(na, device="CL"), Tensor(nb, device="CL")
    t0 = time.perf_counter()
    gc = (ga @ gb).realize()
    t_gpu = time.perf_counter() - t0
    err = float(np.abs(gc.numpy() - na @ nb).max())
    assert err < 1e-3, err
    print(f"GPU(CL) matmul {n}x{n} OK, max_err={err:.2e}, time={t_gpu*1000:.1f} ms")

    print("tinygrad 验证通过 ✓")


if __name__ == "__main__":
    main()
