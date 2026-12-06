"""ctypes 绑定：通用层堆叠 OpenCL 引擎。

与固定参数的 _lib/vae_lib 不同，这里把层规格与按维度特化的内核源码
一起交给 C 宿主，在运行时编译成对应的网络。
"""
import ctypes
import os

import numpy as np

from .net_kernels import build_source
from .net_spec import dims_acts

_DIR = os.path.dirname(os.path.abspath(__file__))
DLL_PATH = os.path.join(_DIR, "lib", "ocl_net.dll")

_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    if not os.path.exists(DLL_PATH):
        raise RuntimeError(
            f"找不到 {DLL_PATH}，请先运行: python ocl_torch/build.py")
    lib = ctypes.CDLL(DLL_PATH)
    fp = ctypes.POINTER(ctypes.c_float)
    ip = ctypes.POINTER(ctypes.c_int)
    lib.ocl_net_create.restype = ctypes.c_void_p
    lib.ocl_net_create.argtypes = [ctypes.c_int, ctypes.c_int, ip, ip,
                                   ctypes.c_int, ctypes.c_char_p]
    lib.ocl_net_destroy.restype = None
    lib.ocl_net_destroy.argtypes = [ctypes.c_void_p]
    lib.ocl_net_set_weights.restype = ctypes.c_int
    lib.ocl_net_set_weights.argtypes = [ctypes.c_void_p, fp, fp]
    lib.ocl_net_get_weights.restype = ctypes.c_int
    lib.ocl_net_get_weights.argtypes = [ctypes.c_void_p, fp, fp]
    lib.ocl_net_load_dataset.restype = ctypes.c_int
    lib.ocl_net_load_dataset.argtypes = [ctypes.c_void_p, fp, ctypes.c_int]
    lib.ocl_net_load_labels.restype = ctypes.c_int
    lib.ocl_net_load_labels.argtypes = [ctypes.c_void_p, ip]
    lib.ocl_net_train_step_idx.restype = ctypes.c_int
    lib.ocl_net_train_step_idx.argtypes = [ctypes.c_void_p, ip, ctypes.c_int,
                                           ctypes.c_float, ctypes.c_int]
    lib.ocl_net_train_direct.restype = ctypes.c_int
    lib.ocl_net_train_direct.argtypes = [ctypes.c_void_p, fp, fp, ctypes.c_int,
                                         ctypes.c_float, ctypes.c_int]
    lib.ocl_net_predict_idx.restype = ctypes.c_int
    lib.ocl_net_predict_idx.argtypes = [ctypes.c_void_p, ip, ctypes.c_int, ip]
    lib.ocl_net_predict.restype = ctypes.c_int
    lib.ocl_net_predict.argtypes = [ctypes.c_void_p, fp, ctypes.c_int, ip]
    lib.ocl_net_logits.restype = ctypes.c_int
    lib.ocl_net_logits.argtypes = [ctypes.c_void_p, fp, ctypes.c_int, fp]
    lib.ocl_net_reset_loss.restype = None
    lib.ocl_net_reset_loss.argtypes = [ctypes.c_void_p]
    lib.ocl_net_read_loss.restype = ctypes.c_float
    lib.ocl_net_read_loss.argtypes = [ctypes.c_void_p]
    _lib = lib
    return lib


def _f32(arr):
    return np.ascontiguousarray(arr, dtype=np.float32)


def _cat(arrays):
    if not arrays:
        return np.zeros(0, np.float32)
    return np.concatenate([_f32(a).reshape(-1) for a in arrays])


class NetEngine:
    """按层规格在运行时编译的 OpenCL 网络引擎。"""

    def __init__(self, layers, batch_size=2048, loss_kind=0):
        if batch_size % 128:
            raise ValueError("batch_size 必须是 128 的倍数")
        self.layers = layers
        self.batch_size = batch_size
        dims, acts = dims_acts(layers)
        self._dims = np.ascontiguousarray(dims, dtype=np.int32)
        self._acts = np.ascontiguousarray(acts, dtype=np.int32)
        src = build_source(layers).encode("utf-8")
        self._h = _load().ocl_net_create(
            batch_size, len(layers),
            self._dims.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            self._acts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            int(loss_kind), src)
        if not self._h:
            raise RuntimeError("OpenCL 网络编译/初始化失败（见上方 build log）")
        self._w_n = int(sum(l.in_dim * l.out_dim for l in layers))
        self._b_n = int(sum(l.out_dim for l in layers))

    def set_weights(self, ws, bs):
        """ws: 每层 (in, out) 的 fp32 权重；bs: 每层 (out,) 偏置。"""
        e = _load()
        w = _cat(ws)
        b = _cat(bs)
        if w.size != self._w_n or b.size != self._b_n:
            raise ValueError("权重数量与网络规格不一致")
        rc = e.ocl_net_set_weights(
            self._h, w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if rc:
            raise RuntimeError(f"set_weights 失败: {rc}")

    def get_weights(self):
        e = _load()
        w = np.zeros(self._w_n, np.float32)
        b = np.zeros(self._b_n, np.float32)
        fp = ctypes.POINTER(ctypes.c_float)
        rc = e.ocl_net_get_weights(self._h, w.ctypes.data_as(fp), b.ctypes.data_as(fp))
        if rc:
            raise RuntimeError(f"get_weights 失败: {rc}")
        ws, bs, off = [], [], 0
        boff = 0
        for l in self.layers:
            n = l.in_dim * l.out_dim
            ws.append(w[off:off + n].reshape(l.in_dim, l.out_dim))
            off += n
            bs.append(b[boff:boff + l.out_dim])
            boff += l.out_dim
        return ws, bs

    def load_dataset(self, x, y):
        e = _load()
        x = _f32(x)
        rc = e.ocl_net_load_dataset(
            self._h, x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(x))
        if rc:
            raise RuntimeError(f"load_dataset 失败: {rc}")
        rc = e.ocl_net_load_labels(
            self._h, np.ascontiguousarray(y, dtype=np.int32).ctypes.data_as(
                ctypes.POINTER(ctypes.c_int)))
        if rc:
            raise RuntimeError(f"load_labels 失败: {rc}")

    def train_step_idx(self, idx, lr, step):
        rc = _load().ocl_net_train_step_idx(
            self._h, np.ascontiguousarray(idx, dtype=np.int32).ctypes.data_as(
                ctypes.POINTER(ctypes.c_int)),
            len(idx), float(lr), int(step))
        if rc:
            raise RuntimeError(f"train_step_idx 失败: {rc}")

    def train_direct(self, x, y, lr, step):
        x = _f32(x)
        y = _f32(y)
        fp = ctypes.POINTER(ctypes.c_float)
        rc = _load().ocl_net_train_direct(
            self._h, x.ctypes.data_as(fp), y.ctypes.data_as(fp),
            len(x), float(lr), int(step))
        if rc:
            raise RuntimeError(f"train_direct 失败: {rc}")

    def predict_idx(self, idx):
        out = np.zeros(len(idx), np.int32)
        rc = _load().ocl_net_predict_idx(
            self._h, np.ascontiguousarray(idx, dtype=np.int32).ctypes.data_as(
                ctypes.POINTER(ctypes.c_int)),
            len(idx), out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
        if rc:
            raise RuntimeError(f"predict_idx 失败: {rc}")
        return out

    def logits(self, x):
        out = np.zeros((len(x), self.layers[-1].out_dim), np.float32)
        rc = _load().ocl_net_logits(
            self._h, _f32(x).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(x), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if rc:
            raise RuntimeError(f"logits 失败: {rc}")
        return out

    def predict(self, x):
        out = np.zeros(len(x), np.int32)
        rc = _load().ocl_net_predict(
            self._h, _f32(x).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(x), out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
        if rc:
            raise RuntimeError(f"predict 失败: {rc}")
        return out

    def reset_loss(self):
        _load().ocl_net_reset_loss(self._h)

    def read_loss(self):
        return float(_load().ocl_net_read_loss(self._h))

    def close(self):
        if self._h:
            _load().ocl_net_destroy(self._h)
            self._h = None
