"""ViT OpenCL 引擎的 ctypes 封装。"""
import ctypes
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_DLL = os.path.join(_HERE, "lib", "ocl_vit.dll")

_c_int = ctypes.c_int
_c_float = ctypes.c_float
_void_p = ctypes.c_void_p
_fp = ctypes.POINTER(ctypes.c_float)
_ip = ctypes.POINTER(ctypes.c_int)
_lib = None


def _f32(x):
    a = np.ascontiguousarray(x, dtype=np.float32)
    return a


def _ptr(a):
    return a.ctypes.data_as(_fp) if a.dtype == np.float32 else a.ctypes.data_as(_ip)


def load():
    global _lib
    if _lib is not None:
        return _lib
    if not os.path.exists(_DLL):
        raise FileNotFoundError(f"找不到 {_DLL}，请先运行 python ocl_torch/build.py")
    lib = ctypes.CDLL(_DLL)
    lib.ocl_vit_create.restype = ctypes.c_void_p
    lib.ocl_vit_create.argtypes = [_c_int] * 8 + [ctypes.c_char_p]
    lib.ocl_vit_create_ae.restype = ctypes.c_void_p
    lib.ocl_vit_create_ae.argtypes = [_c_int] * 7 + [ctypes.c_char_p]
    lib.ocl_vit_destroy.restype = None
    lib.ocl_vit_destroy.argtypes = [_void_p]
    lib.ocl_vit_num_params.restype = _c_int
    lib.ocl_vit_num_params.argtypes = [_void_p]
    lib.ocl_vit_set_params.restype = _c_int
    lib.ocl_vit_set_params.argtypes = [_void_p, _fp]
    lib.ocl_vit_get_params.restype = _c_int
    lib.ocl_vit_get_params.argtypes = [_void_p, _fp]
    lib.ocl_vit_load_dataset.restype = _c_int
    lib.ocl_vit_load_dataset.argtypes = [_void_p, _fp, _c_int]
    lib.ocl_vit_load_labels.restype = _c_int
    lib.ocl_vit_load_labels.argtypes = [_void_p, _ip]
    lib.ocl_vit_train_step_idx.restype = _c_int
    lib.ocl_vit_train_step_idx.argtypes = [_void_p, _ip, _c_int, _c_float, _c_int]
    lib.ocl_vit_predict_idx.restype = _c_int
    lib.ocl_vit_predict_idx.argtypes = [_void_p, _ip, _c_int, _ip]
    lib.ocl_vit_predict.restype = _c_int
    lib.ocl_vit_predict.argtypes = [_void_p, _fp, _c_int, _ip]
    lib.ocl_vit_logits.restype = _c_int
    lib.ocl_vit_logits.argtypes = [_void_p, _fp, _c_int, _fp]
    lib.ocl_vit_reset_loss.restype = None
    lib.ocl_vit_reset_loss.argtypes = [_void_p]
    lib.ocl_vit_read_loss.restype = _c_float
    lib.ocl_vit_read_loss.argtypes = [_void_p]
    lib.ocl_vit_config.restype = None
    lib.ocl_vit_config.argtypes = [_void_p, _ip]
    lib.ocl_vit_ae_train_step_idx.restype = _c_int
    lib.ocl_vit_ae_train_step_idx.argtypes = [_void_p, _ip, _c_int, _c_float, _c_int]
    lib.ocl_vit_ae_recon.restype = _c_int
    lib.ocl_vit_ae_recon.argtypes = [_void_p, _fp, _c_int, _fp]
    lib.ocl_vit_ae_encode.restype = _c_int
    lib.ocl_vit_ae_encode.argtypes = [_void_p, _fp, _c_int, _fp]
    lib.ocl_vit_ae_decode.restype = _c_int
    lib.ocl_vit_ae_decode.argtypes = [_void_p, _fp, _c_int, _fp]
    _lib = lib
    return lib


class ViTEngine:
    """低层引擎封装：隐藏 ctypes，只暴露 ndarray 接口。"""

    def __init__(self, batch, depth, img, patch, dim, heads, mlp, nclass, source,
                 mode=0):
        self.batch = int(batch)
        self.mode = int(mode)
        self.cfg = dict(batch=batch, depth=depth, img=img, patch=patch, dim=dim,
                        heads=heads, mlp=mlp, nclass=nclass)
        if mode == 0:
            self._h = load().ocl_vit_create(batch, depth, img, patch, dim, heads, mlp,
                                            nclass, source.encode("utf-8"))
        else:
            self._h = load().ocl_vit_create_ae(batch, depth, img, patch, dim, heads,
                                               mlp, source.encode("utf-8"))
        if not self._h:
            raise RuntimeError("ocl_vit_create 失败（检查 OpenCL 设备与内核编译）")
        c = (ctypes.c_int * 17)()
        load().ocl_vit_config(self._h, c)
        (self.B, self.IMG, self.P, self.G, self.NP, self.PD, self.T,
         self.D, self.DP, self.H, self.DH, self.MLP, self.NC, self.NCP,
         self.LATD, self.LATP, self.PDP) = c
        self.PIX = self.IMG * self.IMG

    def num_params(self):
        return int(load().ocl_vit_num_params(self._h))

    def set_params(self, flat):
        flat = _f32(flat)
        rc = load().ocl_vit_set_params(self._h, _ptr(flat))
        if rc:
            raise RuntimeError(f"set_params 失败: {rc}")

    def get_params(self):
        n = self.num_params()
        out = np.zeros(n, np.float32)
        rc = load().ocl_vit_get_params(self._h, _ptr(out))
        if rc:
            raise RuntimeError(f"get_params 失败: {rc}")
        return out

    def load_dataset(self, x, y):
        x = _f32(x)
        y = np.ascontiguousarray(y, np.int32)
        rc = load().ocl_vit_load_dataset(self._h, _ptr(x), len(x))
        if rc:
            raise RuntimeError(f"load_dataset 失败: {rc}")
        rc = load().ocl_vit_load_labels(self._h, _ptr(y))
        if rc:
            raise RuntimeError(f"load_labels 失败: {rc}")

    def train_step_idx(self, idx, lr, step):
        idx = np.ascontiguousarray(idx, np.int32)
        rc = load().ocl_vit_train_step_idx(self._h, _ptr(idx), len(idx), float(lr), int(step))
        if rc:
            raise RuntimeError(f"train_step 失败: {rc}")

    def predict_idx(self, idx):
        idx = np.ascontiguousarray(idx, np.int32)
        out = np.zeros(len(idx), np.int32)
        rc = load().ocl_vit_predict_idx(self._h, _ptr(idx), len(idx), _ptr(out))
        if rc:
            raise RuntimeError(f"predict_idx 失败: {rc}")
        return out

    def predict(self, x):
        x = _f32(x)
        out = np.zeros(len(x), np.int32)
        rc = load().ocl_vit_predict(self._h, _ptr(x), len(x), _ptr(out))
        if rc:
            raise RuntimeError(f"predict 失败: {rc}")
        return out

    def logits(self, x):
        x = _f32(x)
        out = np.zeros((len(x), self.NC), np.float32)
        rc = load().ocl_vit_logits(self._h, _ptr(x), len(x), _ptr(out))
        if rc:
            raise RuntimeError(f"logits 失败: {rc}")
        return out

    def ae_train_step_idx(self, idx, lr, step):
        idx = np.ascontiguousarray(idx, np.int32)
        rc = load().ocl_vit_ae_train_step_idx(self._h, _ptr(idx), len(idx),
                                              float(lr), int(step))
        if rc:
            raise RuntimeError(f"ae_train_step 失败: {rc}")

    def ae_recon(self, x):
        x = _f32(x)
        out = np.zeros((len(x), self.PIX), np.float32)
        rc = load().ocl_vit_ae_recon(self._h, _ptr(x), len(x), _ptr(out))
        if rc:
            raise RuntimeError(f"ae_recon 失败: {rc}")
        return out

    def ae_encode(self, x):
        x = _f32(x)
        out = np.zeros((len(x), self.NP * self.LATD), np.float32)
        rc = load().ocl_vit_ae_encode(self._h, _ptr(x), len(x), _ptr(out))
        if rc:
            raise RuntimeError(f"ae_encode 失败: {rc}")
        return out

    def ae_decode(self, z):
        z = _f32(z)
        out = np.zeros((len(z), self.PIX), np.float32)
        rc = load().ocl_vit_ae_decode(self._h, _ptr(z), len(z), _ptr(out))
        if rc:
            raise RuntimeError(f"ae_decode 失败: {rc}")
        return out

    def reset_loss(self):
        load().ocl_vit_reset_loss(self._h)
    def read_loss(self):
        return float(load().ocl_vit_read_loss(self._h))

    def close(self):
        if self._h:
            load().ocl_vit_destroy(self._h)
            self._h = None
