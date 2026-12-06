"""ctypes 绑定：加载 C + OpenCL 的 VAE 引擎。"""
import ctypes
import os

import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))
DLL_PATH = os.path.join(_DIR, "lib", "ocl_vae.dll")
KERNELS_PATH = os.path.join(_DIR, "kernels.cl")

IN_DIM, IN_PAD, HID = 784, 896, 512
LATENT, LATENT_PAD, Q = 64, 128, 128

_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    if not os.path.exists(DLL_PATH):
        raise RuntimeError(f"找不到 {DLL_PATH}，请先运行: python ocl_torch/build.py")
    lib = ctypes.CDLL(DLL_PATH)
    fp = ctypes.POINTER(ctypes.c_float)
    ip = ctypes.POINTER(ctypes.c_int)
    lib.ocl_vae_create.restype = ctypes.c_void_p
    lib.ocl_vae_create.argtypes = [ctypes.c_int, ctypes.c_char_p]
    lib.ocl_vae_destroy.restype = None
    lib.ocl_vae_destroy.argtypes = [ctypes.c_void_p]
    lib.ocl_vae_set_weights.restype = ctypes.c_int
    lib.ocl_vae_set_weights.argtypes = [ctypes.c_void_p] + [fp] * 8
    lib.ocl_vae_get_weights.restype = ctypes.c_int
    lib.ocl_vae_get_weights.argtypes = [ctypes.c_void_p] + [fp] * 8
    lib.ocl_vae_load_dataset.restype = ctypes.c_int
    lib.ocl_vae_load_dataset.argtypes = [ctypes.c_void_p, fp, ctypes.c_int]
    lib.ocl_vae_train_step_idx.restype = ctypes.c_int
    lib.ocl_vae_train_step_idx.argtypes = [ctypes.c_void_p, ip, ctypes.c_int,
                                           ctypes.c_float, ctypes.c_int, ctypes.c_float]
    lib.ocl_vae_reset_loss.restype = None
    lib.ocl_vae_reset_loss.argtypes = [ctypes.c_void_p]
    lib.ocl_vae_read_loss.restype = ctypes.c_float
    lib.ocl_vae_read_loss.argtypes = [ctypes.c_void_p]
    lib.ocl_vae_reconstruct.restype = ctypes.c_int
    lib.ocl_vae_reconstruct.argtypes = [ctypes.c_void_p, fp, ctypes.c_int, fp]
    lib.ocl_vae_generate.restype = ctypes.c_int
    lib.ocl_vae_generate.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                      ctypes.c_float, fp]
    lib.ocl_vae_encode_mu.restype = ctypes.c_int
    lib.ocl_vae_encode_mu.argtypes = [ctypes.c_void_p, fp, ctypes.c_int, fp]
    lib.ocl_vae_generate_z.restype = ctypes.c_int
    lib.ocl_vae_generate_z.argtypes = [ctypes.c_void_p, fp, ctypes.c_int,
                                       ctypes.c_float, fp]
    _lib = lib
    return lib


def _ptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _f32(arr):
    return np.ascontiguousarray(arr, dtype=np.float32)


def pad_w1(w):
    out = np.zeros((IN_PAD, HID), np.float32)
    out[:IN_DIM] = w
    return out


def pad_w3(w):
    out = np.zeros((HID, IN_PAD), np.float32)
    out[:, :IN_DIM] = w
    return out


def pad_b3(b):
    out = np.zeros(IN_PAD, np.float32)
    out[:IN_DIM] = b
    return out


def pad_w2(w):
    out = np.zeros((LATENT_PAD, HID), np.float32)
    out[:LATENT] = w
    return out


class VAEEngine:
    """一个固定 batch 的 OpenCL VAE 引擎实例。"""

    def __init__(self, batch_size=2048):
        if batch_size % 128:
            raise ValueError("batch_size 必须是 128 的倍数")
        self.batch_size = batch_size
        self._h = _load().ocl_vae_create(batch_size, KERNELS_PATH.encode())
        if not self._h:
            raise RuntimeError("OpenCL VAE 引擎初始化失败")

    def set_weights(self, w1, b1, wq, bq, w2, b2, w3, b3):
        e = _load()
        rc = e.ocl_vae_set_weights(
            self._h, _ptr(_f32(pad_w1(w1))), _ptr(_f32(b1)),
            _ptr(_f32(wq)), _ptr(_f32(bq)),
            _ptr(_f32(pad_w2(w2))), _ptr(_f32(b2)),
            _ptr(_f32(pad_w3(w3))), _ptr(_f32(pad_b3(b3))))
        if rc:
            raise RuntimeError(f"set_weights 失败: {rc}")

    def get_weights(self):
        e = _load()
        w1 = np.zeros((IN_PAD, HID), np.float32)
        b1 = np.zeros(HID, np.float32)
        wq = np.zeros((HID, Q), np.float32)
        bq = np.zeros(Q, np.float32)
        w2 = np.zeros((LATENT_PAD, HID), np.float32)
        b2 = np.zeros(HID, np.float32)
        w3 = np.zeros((HID, IN_PAD), np.float32)
        b3 = np.zeros(IN_PAD, np.float32)
        rc = e.ocl_vae_get_weights(self._h, _ptr(w1), _ptr(b1), _ptr(wq), _ptr(bq),
                                   _ptr(w2), _ptr(b2), _ptr(w3), _ptr(b3))
        if rc:
            raise RuntimeError(f"get_weights 失败: {rc}")
        return (w1[:IN_DIM], b1, wq, bq, w2[:LATENT], b2, w3[:, :IN_DIM], b3[:IN_DIM])

    def load_dataset(self, x):
        rc = _load().ocl_vae_load_dataset(self._h, _ptr(_f32(x)), len(x))
        if rc:
            raise RuntimeError(f"load_dataset 失败: {rc}")

    def train_step_idx(self, idx, lr, step, beta=1.0):
        rc = _load().ocl_vae_train_step_idx(
            self._h, np.ascontiguousarray(idx, dtype=np.int32).ctypes.data_as(
                ctypes.POINTER(ctypes.c_int)),
            len(idx), float(lr), int(step), float(beta))
        if rc:
            raise RuntimeError(f"train_step_idx 失败: {rc}")

    def reset_loss(self):
        _load().ocl_vae_reset_loss(self._h)

    def read_loss(self):
        return float(_load().ocl_vae_read_loss(self._h))

    def reconstruct(self, x):
        n = len(x)
        out = np.zeros((n, IN_DIM), np.float32)
        rc = _load().ocl_vae_reconstruct(self._h, _ptr(_f32(x)), n, _ptr(out))
        if rc:
            raise RuntimeError(f"reconstruct 失败: {rc}")
        return out

    def generate(self, n, seed=0, temperature=1.0):
        out = np.zeros((n, IN_DIM), np.float32)
        rc = _load().ocl_vae_generate(self._h, n, int(seed), float(temperature), _ptr(out))
        if rc:
            raise RuntimeError(f"generate 失败: {rc}")
        return out

    def encode_mu(self, x):
        """编码得到均值 mu，形状 (n, LATENT)。"""
        n = len(x)
        out = np.zeros((n, LATENT), np.float32)
        rc = _load().ocl_vae_encode_mu(self._h, _ptr(_f32(x)), n, _ptr(out))
        if rc:
            raise RuntimeError(f"encode_mu 失败: {rc}")
        return out

    def generate_z(self, z, temperature=1.0):
        """由给定潜变量 z (n, LATENT) 解码生成。"""
        n = len(z)
        out = np.zeros((n, IN_DIM), np.float32)
        rc = _load().ocl_vae_generate_z(self._h, _ptr(_f32(z)), n,
                                        float(temperature), _ptr(out))
        if rc:
            raise RuntimeError(f"generate_z 失败: {rc}")
        return out

    def close(self):
        if self._h:
            _load().ocl_vae_destroy(self._h)
            self._h = None
