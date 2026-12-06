"""PyTorch 风格的通用 OpenCL 网络封装。

用户在 nn.Sequential 里像 torch 一样定义层，OCLNet 在第一次使用时
按层的维度生成并编译 OpenCL 内核（运行时特化），随后训练/推理都在 GPU 上执行。
"""
import math

import numpy as np
import torch
from torch import nn

from .net_lib import NetEngine
from .net_spec import spec_from_sequential


class OCLNet(nn.Module):
    """把 nn.Sequential(Linear + 激活) 映射到运行时编译的 OpenCL 引擎。

    示例::

        seq = nn.Sequential(
            nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256, 10),
        )
        model = OCLNet(seq, batch_size=2048)
        model.fit(x_train, y_train, epochs=5, x_test=x_test, y_test=y_test)
    """

    def __init__(self, seq, batch_size=2048):
        super().__init__()
        if not isinstance(seq, nn.Sequential):
            raise TypeError("OCLNet 需要 nn.Sequential")
        self.module = seq
        self.spec = spec_from_sequential(seq)
        self.in_dim = self.spec[0].in_dim
        self.out_dim = self.spec[-1].out_dim
        self.batch_size = int(batch_size)
        self._engine = None
        self._dirty = True
        self._step = 0
        self._ds_key = None

    @classmethod
    def from_dims(cls, dims, act="relu", batch_size=2048):
        """按维度列表构建，例如 from_dims([784, 256, 10])。"""
        acts = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, None: nn.Identity}
        if act not in acts:
            raise ValueError(f"不支持的激活: {act}")
        mods = []
        for i in range(len(dims) - 1):
            mods.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                mods.append(acts[act]())
        return cls(nn.Sequential(*mods), batch_size=batch_size)

    def reset_parameters(self, gain=None):
        with torch.no_grad():
            for l in self.spec:
                k = 1.0 / math.sqrt(l.in_dim)
                if gain is not None:
                    k *= gain
                l.linear.weight.uniform_(-k, k)
                l.linear.bias.uniform_(-k, k)

    # ---------- 引擎与权重同步 ----------
    def _ensure_engine(self):
        if self._engine is None:
            self._engine = NetEngine(self.spec, self.batch_size)
            self._ds_key = None
            self._dirty = True
        return self._engine

    def _push(self):
        if self._dirty:
            e = self._ensure_engine()
            with torch.no_grad():
                ws = [l.linear.weight.detach().cpu().numpy().T for l in self.spec]
                bs = [l.linear.bias.detach().cpu().numpy() for l in self.spec]
            e.set_weights(ws, bs)
            self._dirty = False

    def _pull(self):
        e = self._ensure_engine()
        ws, bs = e.get_weights()
        with torch.no_grad():
            for l, w, b in zip(self.spec, ws, bs):
                l.linear.weight.copy_(torch.from_numpy(w).t())
                l.linear.bias.copy_(torch.from_numpy(b))
        self._dirty = True

    # ---------- 张量工具 ----------
    @staticmethod
    def _np(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def _chunks(self, x, fn):
        x = np.ascontiguousarray(self._np(x), dtype=np.float32)
        n = len(x)
        if n % 128:
            pad = 128 - n % 128
            x = np.concatenate([x, np.zeros((pad, self.in_dim), np.float32)], 0)
        outs = [fn(x[i:i + self.batch_size]) for i in range(0, len(x), self.batch_size)]
        return np.concatenate(outs, 0)[:n]

    # ---------- 前向 / 推理 ----------
    def forward(self, x):
        self._push()
        return torch.from_numpy(np.ascontiguousarray(self._chunks(x, self._engine.logits)))

    def predict(self, x):
        self._push()
        pred = self._chunks(x, self._engine.predict)
        return torch.from_numpy(np.ascontiguousarray(pred)).long()

    # ---------- 训练 ----------
    def fit(self, x, y, epochs=3, batch_size=None, lr=8e-3, shuffle=True,
            x_test=None, y_test=None, verbose=True):
        x = np.ascontiguousarray(self._np(x), dtype=np.float32)
        y = np.ascontiguousarray(self._np(y), dtype=np.int32)
        bs = int(batch_size or self.batch_size)
        if bs % 128 or bs > self.batch_size:
            raise ValueError("batch_size 必须是 128 的倍数且不超过构造时的 batch_size")
        self._push()
        n = len(x)
        nb = n // bs
        if nb == 0:
            raise ValueError(f"样本数 {n} 小于 batch_size {bs}")
        key = (x.ctypes.data, y.ctypes.data, n)
        if self._ds_key != key:
            self._engine.load_dataset(x, y)
            self._ds_key = key
        history = []
        for ep in range(1, epochs + 1):
            if shuffle is False:
                order = np.arange(n)
            elif shuffle == "block":
                starts = np.random.permutation(np.arange(0, n - bs + 1, bs))
                order = np.concatenate([np.arange(s, s + bs) for s in starts])
            else:
                order = np.random.permutation(n)
            self._engine.reset_loss()
            for b in range(nb):
                idx = order[b * bs:(b + 1) * bs]
                self._engine.train_step_idx(idx, lr, self._step)
                self._step += 1
            loss = self._engine.read_loss() / (nb * bs)
            self._pull()
            acc = None
            if x_test is not None and y_test is not None:
                acc = float((self.predict(x_test).numpy() == self._np(y_test)).mean())
            history.append((ep, loss, acc))
            if verbose:
                msg = f"epoch {ep}: loss={loss:.4f}"
                if acc is not None:
                    msg += f", test_acc={acc:.4f}"
                print(msg, flush=True)
        return history

    def __del__(self):
        try:
            if self._engine is not None:
                self._engine.close()
        except Exception:
            pass


class OCLRegressor(nn.Module):
    """回归/速度场用的 OpenCL 多层网络（MSE 损失）。

    与 OCLNet 共享同一套运行时特化内核，只是最后一层用 MSE 而非 softmax。
    训练使用“直接上传输入/目标”的接口，适合每步生成新配对的整流流训练。
    """

    def __init__(self, seq, batch_size=128):
        super().__init__()
        if not isinstance(seq, nn.Sequential):
            raise TypeError("OCLRegressor 需要 nn.Sequential")
        self.module = seq
        self.spec = spec_from_sequential(seq)
        self.in_dim = self.spec[0].in_dim
        self.out_dim = self.spec[-1].out_dim
        self.batch_size = int(batch_size)
        self._engine = None
        self._pushed = False
        self._step = 0

    def _ensure_engine(self):
        if self._engine is None:
            self._engine = NetEngine(self.spec, self.batch_size, loss_kind=1)
            self._pushed = False
        return self._engine

    def _push(self):
        if not self._pushed:
            e = self._ensure_engine()
            with torch.no_grad():
                ws = [l.linear.weight.detach().cpu().numpy().T for l in self.spec]
                bs = [l.linear.bias.detach().cpu().numpy() for l in self.spec]
            e.set_weights(ws, bs)
            self._pushed = True

    @staticmethod
    def _np(x):
        return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)

    def _pad128(self, a):
        a = np.ascontiguousarray(self._np(a), np.float32)
        if len(a) % 128:
            pad = 128 - len(a) % 128
            a = np.concatenate([a, np.zeros((pad, a.shape[1]), np.float32)], 0)
        return a

    def step(self, x, y, lr):
        """训练一步：x/y 为 (n, dim) 的 numpy，n 会补齐到 128 的倍数。"""
        e = self._ensure_engine()
        self._push()
        x = self._pad128(x)
        y = self._pad128(y)
        loss = 0.0
        for i in range(0, len(x), self.batch_size):
            xb = x[i:i + self.batch_size]
            yb = y[i:i + self.batch_size]
            e.reset_loss()
            e.train_direct(xb, yb, lr, self._step)
            self._step += 1
            loss += e.read_loss()
        return loss / max(1, len(x))

    def velocity(self, x):
        """前向输出（numpy），用于 Euler 采样。"""
        e = self._ensure_engine()
        self._push()
        x0 = np.ascontiguousarray(self._np(x), np.float32)
        n = len(x0)
        xp = self._pad128(x0)
        outs = [e.logits(xp[i:i + self.batch_size])
                for i in range(0, len(xp), self.batch_size)]
        return np.concatenate(outs, 0)[:n, :self.out_dim]

    def __del__(self):
        try:
            if self._engine is not None:
                self._engine.close()
        except Exception:
            pass
