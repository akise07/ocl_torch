"""PyTorch 风格的 OpenCL MLP 封装。

- 这是一个 ``torch.nn.Module``，参数是标准的 ``nn.Parameter``，可 state_dict / load_state_dict
- ``forward`` / ``predict`` 接收 torch.Tensor 或 numpy，返回 torch.Tensor
- 训练由 C + OpenCL 引擎执行（``.fit()``），不走 autograd
"""
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn

from ._lib import IN_DIM, NC, Engine


class MLP(nn.Module):
    """784-256-10 的 MLP，前向/训练在 OpenCL GPU 上执行。"""

    def __init__(self, in_dim=IN_DIM, hidden=256, classes=NC, batch_size=2048):
        super().__init__()
        if in_dim != IN_DIM or classes != NC:
            raise ValueError("OpenCL 引擎当前固定支持 in_dim=784, classes=10")
        self.in_dim, self.hidden, self.classes = in_dim, hidden, classes
        self.batch_size = batch_size
        self.w1 = nn.Parameter(torch.empty(in_dim, hidden))
        self.b1 = nn.Parameter(torch.empty(hidden))
        self.w2 = nn.Parameter(torch.empty(hidden, classes))
        self.b2 = nn.Parameter(torch.empty(classes))
        self.reset_parameters()
        self._engine = None
        self._step = 0
        self._dirty = True

    def reset_parameters(self):
        k1 = 1.0 / math.sqrt(self.in_dim)
        k2 = 1.0 / math.sqrt(self.hidden)
        with torch.no_grad():
            self.w1.uniform_(-k1, k1)
            self.b1.uniform_(-k1, k1)
            self.w2.uniform_(-k2, k2)
            self.b2.uniform_(-k2, k2)

    # ---------- 引擎与权重同步 ----------
    def _ensure_engine(self):
        if self._engine is None:
            self._engine = Engine(self.batch_size)
            self._ds_key = None
            self._dirty = True
        return self._engine

    def _push(self):
        if self._dirty:
            e = self._ensure_engine()
            e.set_weights(self.w1.detach().cpu().numpy(), self.b1.detach().cpu().numpy(),
                          self.w2.detach().cpu().numpy(), self.b2.detach().cpu().numpy())
            self._dirty = False

    def _pull(self):
        e = self._ensure_engine()
        w1, b1, w2, b2 = e.get_weights()
        with torch.no_grad():
            self.w1.copy_(torch.from_numpy(w1))
            self.b1.copy_(torch.from_numpy(b1))
            self.w2.copy_(torch.from_numpy(w2))
            self.b2.copy_(torch.from_numpy(b2))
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
        outs = []
        for i in range(0, len(x), self.batch_size):
            outs.append(fn(x[i:i + self.batch_size]))
        out = np.concatenate(outs, 0)
        return out[:n]

    # ---------- 前向 / 推理 ----------
    def forward(self, x):
        self._push()
        logits = self._chunks(x, self._engine.logits)
        return torch.from_numpy(np.ascontiguousarray(logits))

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
        history = []
        key = (x.ctypes.data, y.ctypes.data, n)
        if self._ds_key != key:
            self._engine.load_dataset(x, y)
            self._ds_key = key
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
