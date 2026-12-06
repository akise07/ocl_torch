"""用 ocl_torch 的 C + OpenCL 架构实现的 ViT。

参数在 Python 侧用 torch 张量保存（含 128 对齐的零填充），首次使用时
按维度生成 OpenCL 源码并编译，随后前向/反向/Adam 全部在 GPU 上执行。
"""
import math

import numpy as np
import torch
from torch import nn

from .vit_kernels import build_source
from .vit_lib import ViTEngine

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None


def _pad128(n):
    return (int(n) + 127) // 128 * 128


class ViT(nn.Module):
    """轻量 Vision Transformer（patch embedding + CLS + 多头注意力 + MLP）。

    示例::

        vit = ViT(img=28, patch=4, dim=64, heads=4, depth=2, mlp=128,
                  nclass=10, batch_size=128)
        vit.fit(x_train, y_train, epochs=3, x_test=x_test, y_test=y_test)
        pred = vit.predict(x_test)
    """

    def __init__(self, img=28, patch=4, dim=64, heads=4, depth=2, mlp=128,
                 nclass=10, batch_size=128):
        super().__init__()
        if patch <= 0 or img % patch:
            raise ValueError("img 必须能被 patch 整除")
        if dim % heads:
            raise ValueError("dim 必须能被 heads 整除")
        if dim > 128 or mlp % 128:
            raise ValueError("当前实现要求 dim<=128 且 mlp 为 128 的倍数")
        self.img, self.patch = int(img), int(patch)
        self.dim, self.heads, self.depth = int(dim), int(heads), int(depth)
        self.mlp, self.nclass = int(mlp), int(nclass)
        self.batch_size = int(batch_size)
        self.grid = img // patch
        self.np = self.grid * self.grid
        self.tokens = self.np + 1
        self.pd = patch * patch
        self.dp = _pad128(dim)
        self.ncp = _pad128(nclass)

        self._engine = None
        self._dirty = True
        self._step = 0
        self._ds_key = None
        self._params = nn.ParameterList()
        self._init_params()

    # ---------- 参数 ----------
    def _add(self, shape, zero=False):
        t = torch.zeros(shape) if zero else torch.zeros(shape)
        self._params.append(nn.Parameter(t, requires_grad=False))
        return self._params[-1]

    def _init_params(self):
        dp, d, mlp, ncp, nc = self.dp, self.dim, self.mlp, self.ncp, self.nclass
        pd, t, npatch = self.pd, self.tokens, self.np
        # patch embedding
        we = self._add((pd, dp))
        nn.init.uniform_(we[:self.pd, :d], -1 / math.sqrt(self.pd), 1 / math.sqrt(self.pd))
        self._add((dp,), zero=True)                       # be
        cls = self._add((d,))
        nn.init.normal_(cls, std=0.02)
        pos = self._add((t, d))
        nn.init.normal_(pos, std=0.02)
        for _ in range(self.depth):
            for k in range(4):
                ln = self._add((d,), zero=(k % 2 == 1))
                if k % 2 == 0:
                    nn.init.ones_(ln)
            for k in range(6):
                rows = mlp if k == 5 else dp
                cols = mlp if k == 4 else dp
                w = self._add((rows, cols))
                r_in = d if rows == dp else mlp
                c_out = mlp if cols == mlp else (nc if cols == ncp else d)
                nn.init.xavier_uniform_(w[:r_in, :c_out])
                self._add((mlp if k == 4 else dp,), zero=True)
        lng = self._add((d,))
        nn.init.ones_(lng)
        self._add((d,), zero=True)                        # lnb
        wh = self._add((dp, ncp))
        nn.init.xavier_uniform_(wh[:d, :nc])
        self._add((ncp,), zero=True)                      # bh

    def _flat(self):
        return np.concatenate([p.detach().cpu().numpy().reshape(-1)
                               for p in self._params]).astype(np.float32)

    def _ensure_engine(self):
        if self._engine is None:
            cfg = dict(IMG=self.img, P=self.patch, G=self.grid, NP=self.np, PD=self.pd,
                       T=self.tokens, D=self.dim, DP=self.dp, H=self.heads,
                       DH=self.dim // self.heads, MLP=self.mlp, NC=self.nclass,
                       NCP=self.ncp, PIXP=_pad128(self.img * self.img))
            src = build_source(cfg)
            self._engine = ViTEngine(self.batch_size, self.depth, self.img, self.patch,
                                     self.dim, self.heads, self.mlp, self.nclass, src)
            self._dirty = True
        return self._engine

    def _push(self):
        if self._dirty:
            self._ensure_engine().set_params(self._flat())
            self._dirty = False

    def _pull(self):
        e = self._ensure_engine()
        flat = e.get_params()
        off = 0
        with torch.no_grad():
            for p in self._params:
                n = p.numel()
                p.copy_(torch.from_numpy(flat[off:off + n]).reshape(p.shape))
                off += n
        self._dirty = True

    # ---------- 工具 ----------
    @staticmethod
    def _np(x):
        return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)

    def _chunks(self, x, fn):
        x = np.ascontiguousarray(self._np(x), np.float32)
        n = len(x)
        m = (n + self.batch_size - 1) // self.batch_size * self.batch_size
        if m != n:
            x = np.concatenate([x, np.zeros((m - n, x.shape[1]), np.float32)], 0)
        outs = [fn(x[i:i + self.batch_size]) for i in range(0, m, self.batch_size)]
        return np.concatenate(outs, 0)[:n]

    # ---------- 前向 ----------
    def forward(self, x):
        self._push()
        return torch.from_numpy(self._chunks(x, self._engine.logits))

    def predict(self, x):
        self._push()
        return torch.from_numpy(self._chunks(x, self._engine.predict)).long()

    def state_dict(self, *args, **kwargs):
        return super().state_dict(*args, **kwargs)

    # ---------- 训练 ----------
    def fit(self, x, y, epochs=3, batch_size=None, lr=1e-3, warmup=0,
            x_test=None, y_test=None, verbose=True, shuffle=True):
        x = np.ascontiguousarray(self._np(x), np.float32)
        y = np.ascontiguousarray(self._np(y), np.int32)
        bs = int(batch_size or self.batch_size)
        if bs != self.batch_size or bs % 128:
            raise ValueError("ViT 引擎要求 batch_size 等于构造时的 batch_size 且为 128 的倍数")
        self._push()
        e = self._ensure_engine()
        n = len(x)
        nb = n // bs
        if nb == 0:
            raise ValueError(f"样本数 {n} 小于 batch_size {bs}")
        key = (x.ctypes.data, y.ctypes.data, n)
        if self._ds_key != key:
            e.load_dataset(x, y)
            self._ds_key = key
        total_steps = max(1, epochs * nb)
        warm = int(warmup or max(1, total_steps // 20))
        bar = tqdm(total=total_steps, desc="train", dynamic_ncols=True,
                   disable=not verbose) if tqdm is not None else None
        history = []
        for ep in range(1, epochs + 1):
            order = np.random.permutation(n) if shuffle else np.arange(n)
            e.reset_loss()
            for b in range(nb):
                idx = order[b * bs:(b + 1) * bs]
                # 余弦学习率 + 线性 warmup
                s = self._step
                if s < warm:
                    cur = lr * (s + 1) / warm
                else:
                    prog = (s - warm) / max(1, total_steps - warm)
                    cur = 1e-4 + 0.5 * (lr - 1e-4) * (1 + math.cos(math.pi * prog))
                e.train_step_idx(idx, cur, self._step)
                self._step += 1
                if bar is not None:
                    bar.update(1)
            loss = e.read_loss() / (nb * bs)
            self._pull()
            acc = None
            if x_test is not None and y_test is not None:
                acc = float((self.predict(x_test).numpy() == self._np(y_test)).mean())
            history.append((ep, loss, acc))
            if bar is not None:
                post = {"epoch": f"{ep}/{epochs}", "loss": f"{loss:.4f}"}
                if acc is not None:
                    post["acc"] = f"{acc:.4f}"
                bar.set_postfix(post)
            elif verbose:
                msg = f"epoch {ep}: loss={loss:.4f}"
                if acc is not None:
                    msg += f", test_acc={acc:.4f}"
                print(msg, flush=True)
        if bar is not None:
            bar.close()
        return history

    def __del__(self):
        try:
            if self._engine is not None:
                self._engine.close()
        except Exception:
            pass


class ViTAE(nn.Module):
    """ViT 编码器 + MLP 解码器的自编码器，用于人脸重建与生成。

    编码器与 ViT 相同，取 CLS 作为隐向量（dim 维），解码器为
    Linear(dim,256)+GELU+Linear(256,img*img)。训练用 MSE；
    生成时在训练集隐向量之间插值再解码（无需 KL，也能避免跑飞）。
    """

    def __init__(self, img=64, patch=8, dim=64, heads=8, depth=2, mlp=128,
                 batch_size=128, hidden=256):
        super().__init__()
        if hidden != 256:
            raise ValueError("当前 C 宿主固定 hidden=256")
        if img % patch or dim % heads or dim > 128 or mlp % 128:
            raise ValueError("维度设置不合法")
        self.img, self.patch = int(img), int(patch)
        self.dim, self.heads, self.depth = int(dim), int(heads), int(depth)
        self.mlp, self.batch_size, self.hidden = int(mlp), int(batch_size), int(hidden)
        self.grid = img // patch
        self.np = self.grid * self.grid
        self.tokens = self.np + 1
        self.pd = patch * patch
        self.dp = _pad128(dim)
        self.pix = img * img
        self.pixp = _pad128(self.pix)
        self._engine = None
        self._dirty = True
        self._step = 0
        self._ds_key = None
        self._train_x = None
        self._mu = None
        self._params = nn.ParameterList()
        self._init_params()

    def _add(self, shape):
        self._params.append(nn.Parameter(torch.zeros(shape), requires_grad=False))
        return self._params[-1]

    def _init_params(self):
        d, dp, hd, pixp, pix = self.dim, self.dp, self.hidden, self.pixp, self.pix
        pd, t = self.pd, self.tokens
        we = self._add((pd, dp))
        nn.init.uniform_(we[:pd, :d], -1 / math.sqrt(pd), 1 / math.sqrt(pd))
        self._add((dp,))
        cls = self._add((d,)); nn.init.normal_(cls, std=0.02)
        pos = self._add((t, d)); nn.init.normal_(pos, std=0.02)
        for _ in range(self.depth):
            for k in range(4):
                ln = self._add((d,))
                if k % 2 == 0:
                    nn.init.ones_(ln)
            for k in range(6):
                rows = self.mlp if k == 5 else dp
                cols = self.mlp if k == 4 else dp
                w = self._add((rows, cols))
                nn.init.xavier_uniform_(w[:d if rows == dp else self.mlp,
                                         :self.mlp if cols == self.mlp else d])
                self._add((self.mlp if k == 4 else dp,))
        lng = self._add((d,)); nn.init.ones_(lng)
        self._add((d,))
        wd1 = self._add((dp, hd))
        nn.init.xavier_uniform_(wd1[:d, :])
        self._add((hd,))
        wd2 = self._add((hd, pixp))
        nn.init.xavier_uniform_(wd2[:, :pix])
        self._add((pixp,))

    def _flat(self):
        return np.concatenate([p.detach().cpu().numpy().reshape(-1)
                               for p in self._params]).astype(np.float32)

    def _ensure_engine(self):
        if self._engine is None:
            cfg = dict(IMG=self.img, P=self.patch, G=self.grid, NP=self.np, PD=self.pd,
                       T=self.tokens, D=self.dim, DP=self.dp, H=self.heads,
                       DH=self.dim // self.heads, MLP=self.mlp, NC=10, NCP=128,
                       PIXP=self.pixp)
            self._engine = ViTEngine(self.batch_size, self.depth, self.img, self.patch,
                                     self.dim, self.heads, self.mlp, 10,
                                     build_source(cfg), mode=1)
            self._dirty = True
        return self._engine

    def _push(self):
        if self._dirty:
            self._ensure_engine().set_params(self._flat())
            self._dirty = False

    def _pull(self):
        e = self._ensure_engine()
        flat = e.get_params()
        off = 0
        with torch.no_grad():
            for p in self._params:
                n = p.numel()
                p.copy_(torch.from_numpy(flat[off:off + n]).reshape(p.shape))
                off += n
        self._dirty = True

    @staticmethod
    def _np(x):
        return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)

    def _chunks(self, x, fn):
        x = np.ascontiguousarray(self._np(x), np.float32)
        n = len(x)
        m = (n + self.batch_size - 1) // self.batch_size * self.batch_size
        if m != n:
            x = np.concatenate([x, np.zeros((m - n, x.shape[1]), np.float32)], 0)
        outs = [fn(x[i:i + self.batch_size]) for i in range(0, m, self.batch_size)]
        return np.concatenate(outs, 0)[:n]

    # ---------- 推理 ----------
    def reconstruct(self, x):
        self._push()
        return torch.from_numpy(np.ascontiguousarray(self._chunks(x, self._engine.ae_recon)))

    def encode(self, x):
        self._push()
        return torch.from_numpy(np.ascontiguousarray(self._chunks(x, self._engine.ae_encode)))

    def decode(self, z):
        self._push()
        z = np.ascontiguousarray(self._np(z), np.float32)
        n = len(z)
        m = (n + self.batch_size - 1) // self.batch_size * self.batch_size
        if m != n:
            z = np.concatenate([z, np.zeros((m - n, z.shape[1]), np.float32)], 0)
        outs = [self._engine.ae_decode(z[i:i + self.batch_size])
                for i in range(0, m, self.batch_size)]
        return torch.from_numpy(np.ascontiguousarray(np.concatenate(outs, 0)[:n]))

    def sample(self, n, seed=0):
        """在训练集隐向量之间插值采样，再解码生成图像。"""
        self._push()
        if self._train_x is None:
            raise RuntimeError("请先 fit，才能从聚合后验采样")
        if self._mu is None:
            self._mu = np.ascontiguousarray(self.encode(self._train_x).numpy())
        rng = np.random.RandomState(seed)
        i = rng.randint(0, len(self._mu), n)
        j = rng.randint(0, len(self._mu), n)
        t = rng.uniform(0.0, 0.5, (n, 1)).astype(np.float32)
        z = self._mu[i] + t * (self._mu[j] - self._mu[i])
        return self.decode(z)

    # ---------- 训练 ----------
    def fit(self, x, epochs=3, batch_size=None, lr=1e-3, warmup=0, verbose=True):
        x = np.ascontiguousarray(self._np(x), np.float32)
        bs = int(batch_size or self.batch_size)
        if bs != self.batch_size or bs % 128:
            raise ValueError("batch_size 必须等于构造时的 batch_size 且为 128 的倍数")
        self._push()
        e = self._ensure_engine()
        n = len(x)
        self._train_x = x
        self._mu = None
        nb = n // bs
        if nb == 0:
            raise ValueError("样本数不足一个 batch")
        key = (x.ctypes.data, n)
        if self._ds_key != key:
            e.load_dataset(x, np.zeros(n, np.int32))
            self._ds_key = key
        total_steps = max(1, epochs * nb)
        warm = int(warmup or max(1, total_steps // 20))
        bar = tqdm(total=total_steps, desc="train", dynamic_ncols=True,
                   disable=not verbose) if tqdm is not None else None
        for ep in range(1, epochs + 1):
            order = np.random.permutation(n)
            e.reset_loss()
            for b in range(nb):
                idx = order[b * bs:(b + 1) * bs]
                s = self._step
                if s < warm:
                    cur = lr * (s + 1) / warm
                else:
                    prog = (s - warm) / max(1, total_steps - warm)
                    cur = 1e-4 + 0.5 * (lr - 1e-4) * (1 + math.cos(math.pi * prog))
                e.ae_train_step_idx(idx, cur, self._step)
                self._step += 1
                if bar is not None:
                    bar.update(1)
            loss = e.read_loss() / (nb * bs)
            self._pull()
            if bar is not None:
                bar.set_postfix({"epoch": f"{ep}/{epochs}", "mse": f"{loss:.5f}"})
            elif verbose:
                print(f"epoch {ep}: mse={loss:.5f}", flush=True)
        if bar is not None:
            bar.close()

    def __del__(self):
        try:
            if self._engine is not None:
                self._engine.close()
        except Exception:
            pass
