"""用 ocl_torch 的 C + OpenCL 架构实现的 ViT。

参数在 Python 侧用 torch 张量保存（含 128 对齐的零填充），首次使用时
按维度生成 OpenCL 源码并编译，随后前向/反向/Adam 全部在 GPU 上执行。
"""
import math

import numpy as np
import torch
from torch import nn

from .net import OCLRegressor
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
                 batch_size=128, hidden=256, lat=16):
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
        self.lat = int(lat)
        self.latp = _pad128(self.lat)
        self.nlp = _pad128(9 * self.lat)
        self.op = 16
        self.pdp = _pad128(self.op * self.op)
        self._engine = None
        self._dirty = True
        self._step = 0
        self._ds_key = None
        self._train_x = None
        self._lat_mean = None
        self._lat_std = None
        self._zn_train = None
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
        # 空间隐变量：patch token 线性投影到 lat 维，再逐 patch 解码
        wlat = self._add((dp, self.latp))
        nn.init.xavier_uniform_(wlat[:d, :self.lat])
        self._add((self.latp,))                      # blat
        wd1 = self._add((self.latp, hd))
        nn.init.xavier_uniform_(wd1[:self.lat, :])
        self._add((hd,))                             # bd1
        wd2 = self._add((hd, self.pdp))
        nn.init.xavier_uniform_(wd2[:, :self.op * self.op])
        self._add((self.pdp,))                       # bd2

    def _flat(self):
        return np.concatenate([p.detach().cpu().numpy().reshape(-1)
                               for p in self._params]).astype(np.float32)

    def _ensure_engine(self):
        if self._engine is None:
            cfg = dict(IMG=self.img, P=self.patch, G=self.grid, NP=self.np, PD=self.pd,
                       T=self.tokens, D=self.dim, DP=self.dp, H=self.heads,
                       DH=self.dim // self.heads, MLP=self.mlp, NC=10, NCP=128,
                       PIXP=self.pixp, LATD=self.lat, LATP=self.latp, NLP=self.nlp,
                       OP=self.op, PDP=self.pdp)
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

    def save(self, path):
        """保存自编码器权重与结构配置（供后续只训练先验时直接加载）。"""
        self._pull()
        torch.save({"cfg": dict(img=self.img, patch=self.patch, dim=self.dim,
                                heads=self.heads, depth=self.depth, mlp=self.mlp,
                                hidden=self.hidden, lat=self.lat),
                    "state": self.state_dict()}, path)

    @staticmethod
    def load(path, batch_size=128):
        """从 save() 生成的检查点重建 ViTAE（无需重新训练重建网络）。"""
        ckpt = torch.load(path, map_location="cpu")
        c = ckpt["cfg"]
        m = ViTAE(img=c["img"], patch=c["patch"], dim=c["dim"], heads=c["heads"],
                  depth=c["depth"], mlp=c["mlp"], batch_size=batch_size,
                  hidden=c["hidden"], lat=c.get("lat", 16))
        m.load_state_dict(ckpt["state"])
        m._dirty = True
        return m

    def latent_stats(self):
        """返回训练集隐变量的逐维均值/标准差（用于整流流标准化）。"""
        if self._train_x is None:
            raise RuntimeError("请先 fit")
        if self._lat_mean is None:
            lat = self.encode(self._train_x).numpy()
            self._lat_mean = lat.mean(0).astype(np.float32)
            self._lat_std = (lat.std(0) + 1e-3).astype(np.float32)
        return self._lat_mean, self._lat_std

    @staticmethod
    def _smooth_latent(zn, grid, lat, k=1):
        """对 8×8 隐变量图做 3×3 平均，再逐维恢复方差，抑制块状高频噪声。"""
        n = len(zn)
        g = zn.reshape(n, grid, grid, lat)
        p = np.pad(g, ((0, 0), (k, k), (k, k), (0, 0)), mode="edge")
        acc = np.zeros_like(g)
        for i in range(2 * k + 1):
            for j in range(2 * k + 1):
                acc += p[:, i:i + grid, j:j + grid, :]
        s = (0.5 * acc / ((2 * k + 1) ** 2) + 0.5 * g).reshape(n, -1).astype(np.float32)
        return s

    def sample(self, flow, n, steps=24, seed=0, oversample=4, smooth=1, snap=0.25):
        """用整流流先验采样隐变量并解码生成新脸。

        flow 需提供 sample(m, steps, seed)，输出标准化的隐变量；
        这里再还原均值/方差、解码，并用“图像统计 + 编码-解码环一致性”
        做拒绝采样，只保留最可信的 n 张。smooth>0 时先对隐变量做
        空间平滑，显著减少逐 patch 解码的块状接缝。
        """
        self._push()
        if self._train_x is None:
            raise RuntimeError("请先 fit，才能采样")
        mean, std = self.latent_stats()
        m = int(n) * max(1, int(oversample))
        zn = flow.sample(m, steps=steps, seed=seed).astype(np.float32)
        if smooth:
            zn = self._smooth_latent(zn, self.grid, self.lat, int(smooth))
        # 向最近的训练隐变量做部分收缩：给流采样保留变化，同时保证
        # 解码落在自编码器能重建的流形上，避免块状伪影。
        if snap and snap > 0:
            if self._zn_train is None:
                lt = self.encode(self._train_x).numpy()
                self._zn_train = ((lt - mean) / std).astype(np.float32)
            b = self._zn_train
            d = (zn * zn).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * zn @ b.T
            znn = b[np.argmin(d, axis=1)]
            zn = ((1.0 - snap) * znn + snap * zn).astype(np.float32)
        z = zn * std + mean

        imgs = self.decode(z).numpy()
        # 环一致性：解码后再编码，越接近 z 说明越在流形上
        lat = self.encode(imgs).numpy()
        err = np.mean(((lat - mean) / std - zn) ** 2, axis=1)
        pix_mean, pix_std = imgs.mean(1), imgs.std(1)
        ok = (pix_mean > 0.12) & (pix_mean < 0.88) & (pix_std > 0.06)

        order = np.argsort(err)
        pick = [int(i) for i in order if ok[i]][:n]
        if len(pick) < n:  # 合格样本不够时用环误差最小的补齐
            pick += [int(i) for i in order if i not in pick][:n - len(pick)]
        return torch.from_numpy(np.ascontiguousarray(imgs[np.array(pick)]))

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
        self._lat_mean = None
        self._lat_std = None
        self._zn_train = None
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
        # 训练结束后统计隐变量分布，供整流流标准化使用
        self.latent_stats()

    def __del__(self):
        try:
            if self._engine is not None:
                self._engine.close()
        except Exception:
            pass


class RectifiedFlow:
    """在连续隐空间上用整流流（Rectified Flow）学习先验。

    速度场 v(x_t, t) 用 MLP 拟合：x_t = (1-t)·noise + t·latent，
    目标为 v = latent - noise。采样时从纯噪声出发，按 Euler 少步积分
    t:0→1，即可用 4~20 步得到一张新脸。
    """

    def __init__(self, dim, hidden=512, tfeat=16, batch_size=128, layers=2):
        self.dim = int(dim)
        self.tfeat = int(tfeat)
        self.batch_size = int(batch_size)
        # 时间特征为 sin/cos 各 tfeat/2 个，共 tfeat 维
        self.tfeat = (self.tfeat // 2) * 2
        in_dim = self.dim + self.tfeat
        mods = []
        prev = in_dim
        for _ in range(layers):
            mods += [nn.Linear(prev, hidden), nn.Tanh()]
            prev = hidden
        mods.append(nn.Linear(prev, self.dim))
        self.reg = OCLRegressor(nn.Sequential(*mods), batch_size=batch_size)
        with torch.no_grad():
            for m in self.reg.module:
                if isinstance(m, nn.Linear):
                    k = 1.0 / math.sqrt(m.in_features)
                    m.weight.uniform_(-k, k)
                    m.bias.zero_()
        # 时间傅里叶特征频率
        self._freq = (2.0 ** np.arange(self.tfeat // 2)).astype(np.float32)

    def _time_feat(self, t):
        t = np.asarray(t, np.float32).reshape(-1, 1)
        a = np.pi * t * self._freq[None, :]
        return np.concatenate([np.sin(a), np.cos(a)], 1).astype(np.float32)

    def _input(self, x, t):
        return np.concatenate([np.asarray(x, np.float32), self._time_feat(t)], 1)

    def fit(self, latents, epochs=2000, lr=1e-3, seed=0, verbose=True):
        x1 = np.ascontiguousarray(latents, np.float32)
        n = len(x1)
        bs = min(self.batch_size, max(128, n // 128 * 128))
        if bs <= 0:
            raise ValueError("隐变量数量不足")
        spe = max(1, n // bs)
        total = max(1, epochs * spe)
        warm = max(1, total // 20)
        rng = np.random.RandomState(seed)
        bar = tqdm(total=total, desc="flow", dynamic_ncols=True,
                   disable=not verbose) if tqdm is not None else None
        step = 0
        for ep in range(1, epochs + 1):
            order = rng.permutation(n)
            ep_loss = 0.0
            for b in range(spe):
                idx = order[b * bs:(b + 1) * bs]
                xb = x1[idx]
                m = len(xb)
                t = rng.rand(m, 1).astype(np.float32)
                x0 = rng.randn(m, self.dim).astype(np.float32)
                xt = (1.0 - t) * x0 + t * xb
                v = xb - x0
                if step < warm:
                    cur = lr * (step + 1) / warm
                else:
                    prog = (step - warm) / max(1, total - warm)
                    cur = 1e-4 + 0.5 * (lr - 1e-4) * (1 + math.cos(math.pi * prog))
                ep_loss += self.reg.step(self._input(xt, t), v, cur)
                step += 1
                if bar is not None:
                    bar.update(1)
            if bar is not None:
                bar.set_postfix({"epoch": f"{ep}/{epochs}", "loss": f"{ep_loss / spe:.5f}"})
            elif verbose:
                print(f"flow epoch {ep}: loss={ep_loss / spe:.5f}", flush=True)
        if bar is not None:
            bar.close()

    def _velocity(self, x, t):
        return self.reg.velocity(self._input(x, np.full((len(x), 1), t, np.float32)))

    def sample(self, n, steps=12, seed=0):
        """Heun（二阶）少步采样，比一阶 Euler 更稳、噪声更小。"""
        rng = np.random.RandomState(seed)
        x = rng.randn(int(n), self.dim).astype(np.float32)
        steps = max(1, int(steps))
        dt = 1.0 / steps
        for k in range(steps):
            v1 = self._velocity(x, k * dt)
            xp = x + v1 * dt
            v2 = self._velocity(xp, min((k + 1) * dt, 1.0))
            x = x + 0.5 * (v1 + v2) * dt
        return x
