"""PyTorch 风格的 OpenCL VAE 封装。

- 参数是标准 ``nn.Parameter``，可 state_dict / load_state_dict
- 训练/推理由 C + OpenCL 引擎执行（FP16 存储 + FP32 累加）
- 结构：784 -> 256 -> (mu, logvar, 64) -> 64 -> 256 -> 784
"""
import math

import numpy as np
import torch
from torch import nn

from .vae_lib import HID as ENGINE_HID, IN_DIM, LATENT, Q, VAEEngine


class VAE(nn.Module):
    """MNIST 变分自编码器，前向/训练在 OpenCL GPU 上执行。"""

    def __init__(self, in_dim=IN_DIM, hidden=ENGINE_HID, latent=LATENT, batch_size=2048):
        super().__init__()
        if in_dim != IN_DIM or latent != LATENT or hidden != ENGINE_HID:
            raise ValueError(f"OpenCL VAE 引擎当前固定支持 in_dim=784, latent=64, hidden={ENGINE_HID}")
        self.in_dim, self.hidden, self.latent = in_dim, hidden, latent
        self.batch_size = batch_size
        self.w1 = nn.Parameter(torch.empty(in_dim, hidden))
        self.b1 = nn.Parameter(torch.empty(hidden))
        self.wq = nn.Parameter(torch.empty(hidden, Q))
        self.bq = nn.Parameter(torch.empty(Q))
        self.w2 = nn.Parameter(torch.empty(latent, hidden))
        self.b2 = nn.Parameter(torch.empty(hidden))
        self.w3 = nn.Parameter(torch.empty(hidden, in_dim))
        self.b3 = nn.Parameter(torch.empty(in_dim))
        self.reset_parameters()
        self._engine = None
        self._step = 0
        self._dirty = True
        self._ds_key = None
        self._train_x = None
        self._post = None
        self._mu_all = None

    def reset_parameters(self):
        with torch.no_grad():
            for w, fan in ((self.w1, self.in_dim), (self.wq, self.hidden),
                           (self.w2, self.latent), (self.w3, self.hidden)):
                k = 1.0 / math.sqrt(fan)
                w.uniform_(-k, k)
            for b, fan in ((self.b1, self.hidden), (self.bq, Q),
                           (self.b2, self.hidden), (self.b3, self.in_dim)):
                k = 1.0 / math.sqrt(fan)
                b.uniform_(-k, k)

    # ---------- 引擎与权重同步 ----------
    def _ensure_engine(self):
        if self._engine is None:
            self._engine = VAEEngine(self.batch_size)
            self._dirty = True
        return self._engine

    def _push(self):
        if self._dirty:
            e = self._ensure_engine()
            n = lambda p: p.detach().cpu().numpy()
            e.set_weights(n(self.w1), n(self.b1), n(self.wq), n(self.bq),
                          n(self.w2), n(self.b2), n(self.w3), n(self.b3))
            self._dirty = False

    def _pull(self):
        e = self._ensure_engine()
        vals = e.get_weights()
        with torch.no_grad():
            for p, v in zip((self.w1, self.b1, self.wq, self.bq,
                             self.w2, self.b2, self.w3, self.b3), vals):
                p.copy_(torch.from_numpy(v))
        self._dirty = True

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
        return np.concatenate(outs, 0)[:n]

    # ---------- 推理 ----------
    def reconstruct(self, x):
        self._push()
        out = self._chunks(x, self._engine.reconstruct)
        return torch.from_numpy(np.ascontiguousarray(out))

    def _posterior_stats(self):
        """统计训练集编码 mu 的聚合后验（均值 + 协方差 Cholesky）。"""
        if self._post is not None or self._train_x is None:
            return self._post
        x = np.ascontiguousarray(self._train_x, np.float32)
        n = len(x)
        m = (n + 127) // 128 * 128
        if m != n:
            x = np.concatenate([x, np.zeros((m - n, self.in_dim), np.float32)], 0)
        e = self._engine
        mus = [e.encode_mu(x[i:i + self.batch_size])
               for i in range(0, m, self.batch_size)]
        mu = np.concatenate(mus, 0)[:n]
        mean = mu.mean(0).astype(np.float32)
        cov = np.cov(mu, rowvar=False).astype(np.float64)
        cov += np.eye(self.latent) * 1e-4
        try:
            L = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:
            cov += np.eye(self.latent) * 1e-2
            L = np.linalg.cholesky(cov)
        std = np.sqrt(np.diag(cov)).astype(np.float32)
        self._mu_all = mu
        self._post = (mean, L.astype(np.float32), std)
        return self._post

    def sample(self, n, seed=0, temperature=1.0):
        """生成。

        训练后在训练集编码 mu 之间做插值采样（随机两个 mu 线性混合），
        再解码。相比在 mu 上加高斯噪声，插值始终落在真实数据支撑的潜空间内，
        即使训练很久、潜空间被拉散，也不会生成破碎/糊化的人脸。
        temperature>1 提高对比、采样更锐利；<1 更柔和。
        """
        self._push()
        e = self._ensure_engine()
        m = (n + 127) // 128 * 128
        stats = self._posterior_stats()
        rng = np.random.RandomState(seed)
        if stats is not None and self._mu_all is not None:
            mu = self._mu_all
            i = rng.randint(0, len(mu), m)
            j = rng.randint(0, len(mu), m)
            t = rng.uniform(0.0, 0.5, (m, 1)).astype(np.float32)
            z = mu[i] + t * (mu[j] - mu[i])
            z = np.ascontiguousarray(z, dtype=np.float32)
            outs = [e.generate_z(z[i:i + self.batch_size], temperature)
                    for i in range(0, m, self.batch_size)]
        else:
            outs = [e.generate(min(self.batch_size, m - i), seed + i, temperature)
                    for i in range(0, m, self.batch_size)]
        out = np.concatenate(outs, 0)[:n]
        return torch.from_numpy(np.ascontiguousarray(out))

    # ---------- 训练 ----------
    def fit(self, x, epochs=20, batch_size=None, lr=1e-3, beta=4.0, warmup=10,
            lr_min=None, shuffle=True, verbose=True):
        """训练。

        warmup : 前若干轮将 beta 从 0 线性升到设定值，避免早期过度正则化。
        lr_min : 给定时按余弦从 lr 衰减到 lr_min，缓解后期平台期震荡。
        """
        x = np.ascontiguousarray(self._np(x), dtype=np.float32)
        self._train_x = x
        self._post = None
        self._mu_all = None
        bs = int(batch_size or self.batch_size)
        if bs % 128 or bs > self.batch_size:
            raise ValueError("batch_size 必须是 128 的倍数且不超过构造时的 batch_size")
        self._push()
        n = len(x)
        nb = n // bs
        if nb == 0:
            raise ValueError(f"样本数 {n} 小于 batch_size {bs}")
        key = (x.ctypes.data, n)
        if self._ds_key != key:
            self._engine.load_dataset(x)
            self._ds_key = key
        history = []
        for ep in range(1, epochs + 1):
            cur_beta = beta * min(1.0, ep / warmup) if warmup > 0 else beta
            if lr_min is not None and epochs > 1:
                t = (ep - 1) / (epochs - 1)
                cur_lr = lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * t))
            else:
                cur_lr = lr
            order = np.random.permutation(n) if shuffle else np.arange(n)
            self._engine.reset_loss()
            for b in range(nb):
                idx = order[b * bs:(b + 1) * bs]
                self._engine.train_step_idx(idx, cur_lr, self._step, cur_beta)
                self._step += 1
            loss = self._engine.read_loss() / (nb * bs)
            self._pull()
            history.append((ep, loss))
            if verbose:
                print(f"epoch {ep}: loss={loss:.2f} beta={cur_beta:.2f} lr={cur_lr:.1e}", flush=True)
        return history

    def __del__(self):
        try:
            if self._engine is not None:
                self._engine.close()
        except Exception:
            pass
