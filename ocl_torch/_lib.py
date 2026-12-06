"""ctypes 绑定：加载 C + OpenCL 训练引擎。"""
import ctypes
import os

import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))
DLL_PATH = os.path.join(_DIR, "lib", "ocl_mlp.dll")
KERNELS_PATH = os.path.join(_DIR, "kernels.cl")

IN_DIM, IN_PAD, HID, NC, NCP = 784, 896, 256, 10, 128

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
    lib.ocl_create.restype = ctypes.c_void_p
    lib.ocl_create.argtypes = [ctypes.c_int, ctypes.c_char_p]
    lib.ocl_destroy.restype = None
    lib.ocl_destroy.argtypes = [ctypes.c_void_p]
    lib.ocl_set_weights.restype = ctypes.c_int
    lib.ocl_set_weights.argtypes = [ctypes.c_void_p, fp, fp, fp, fp]
    lib.ocl_get_weights.restype = ctypes.c_int
    lib.ocl_get_weights.argtypes = [ctypes.c_void_p, fp, fp, fp, fp]
    lib.ocl_train_step.restype = ctypes.c_int
    lib.ocl_train_step.argtypes = [ctypes.c_void_p, fp, ip, ctypes.c_int,
                                   ctypes.c_float, ctypes.c_int]
    lib.ocl_reset_loss.restype = None
    lib.ocl_reset_loss.argtypes = [ctypes.c_void_p]
    lib.ocl_read_loss.restype = ctypes.c_float
    lib.ocl_read_loss.argtypes = [ctypes.c_void_p]
    lib.ocl_logits.restype = ctypes.c_int
    lib.ocl_logits.argtypes = [ctypes.c_void_p, fp, ctypes.c_int, fp]
    lib.ocl_predict.restype = ctypes.c_int
    lib.ocl_predict.argtypes = [ctypes.c_void_p, fp, ctypes.c_int, ip]
    lib.ocl_load_dataset.restype = ctypes.c_int
    lib.ocl_load_dataset.argtypes = [ctypes.c_void_p, fp, ip, ctypes.c_int]
    lib.ocl_train_step_idx.restype = ctypes.c_int
    lib.ocl_train_step_idx.argtypes = [ctypes.c_void_p, ip, ctypes.c_int,
                                       ctypes.c_float, ctypes.c_int]
    lib.ocl_predict_idx.restype = ctypes.c_int
    lib.ocl_predict_idx.argtypes = [ctypes.c_void_p, ip, ctypes.c_int, ip]
    _lib = lib
    return lib


def _f32(arr):
    return np.ascontiguousarray(arr, dtype=np.float32)


def pad_w1(w):
    out = np.zeros((IN_PAD, HID), np.float32)
    out[:IN_DIM] = w
    return out


def pad_w2(w):
    out = np.zeros((HID, NCP), np.float32)
    out[:, :NC] = w
    return out


def pad_b2(b):
    out = np.zeros(NCP, np.float32)
    out[:NC] = b
    return out


class Engine:
    """一个固定 batch 的 OpenCL MLP 引擎实例。"""

    def __init__(self, batch_size=2048):
        if batch_size % 128:
            raise ValueError("batch_size 必须是 128 的倍数")
        self.batch_size = batch_size
        self._h = _load().ocl_create(batch_size, KERNELS_PATH.encode())
        if not self._h:
            raise RuntimeError("OpenCL 引擎初始化失败")

    def set_weights(self, w1, b1, w2, b2):
        e = _load()
        rc = e.ocl_set_weights(self._h, _f32(pad_w1(w1)).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                               _f32(b1).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                               _f32(pad_w2(w2)).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                               _f32(pad_b2(b2)).ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if rc:
            raise RuntimeError(f"set_weights 失败: {rc}")

    def get_weights(self):
        e = _load()
        w1 = np.zeros((IN_PAD, HID), np.float32)
        b1 = np.zeros(HID, np.float32)
        w2 = np.zeros((HID, NCP), np.float32)
        b2 = np.zeros(NCP, np.float32)
        fp = ctypes.POINTER(ctypes.c_float)
        rc = e.ocl_get_weights(self._h, w1.ctypes.data_as(fp), b1.ctypes.data_as(fp),
                               w2.ctypes.data_as(fp), b2.ctypes.data_as(fp))
        if rc:
            raise RuntimeError(f"get_weights 失败: {rc}")
        return w1[:IN_DIM], b1, w2[:, :NC], b2[:NC]

    def train_step(self, x, y, lr, step):
        e = _load()
        n = len(x)
        if n % 128 or n > self.batch_size:
            raise ValueError("训练批大小必须是 128 的倍数且不超过 batch_size")
        rc = e.ocl_train_step(self._h,
                              _f32(x).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                              np.ascontiguousarray(y, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                              n, float(lr), int(step))
        if rc:
            raise RuntimeError(f"train_step 失败: {rc}")

    def reset_loss(self):
        _load().ocl_reset_loss(self._h)

    def load_dataset(self, x, y):
        rc = _load().ocl_load_dataset(self._h,
                                      _f32(x).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                      np.ascontiguousarray(y, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                                      len(x))
        if rc:
            raise RuntimeError(f"load_dataset 失败: {rc}")

    def train_step_idx(self, idx, lr, step):
        rc = _load().ocl_train_step_idx(self._h,
                                        np.ascontiguousarray(idx, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                                        len(idx), float(lr), int(step))
        if rc:
            raise RuntimeError(f"train_step_idx 失败: {rc}")

    def predict_idx(self, idx):
        out = np.zeros(len(idx), np.int32)
        rc = _load().ocl_predict_idx(self._h,
                                     np.ascontiguousarray(idx, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                                     len(idx), out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
        if rc:
            raise RuntimeError(f"predict_idx 失败: {rc}")
        return out

    def read_loss(self):
        return float(_load().ocl_read_loss(self._h))

    def logits(self, x):
        e = _load()
        n = len(x)
        out = np.zeros((n, NC), np.float32)
        rc = e.ocl_logits(self._h,
                          _f32(x).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                          n, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if rc:
            raise RuntimeError(f"logits 失败: {rc}")
        return out

    def predict(self, x):
        e = _load()
        n = len(x)
        out = np.zeros(n, np.int32)
        rc = e.ocl_predict(self._h,
                           _f32(x).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                           n, out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
        if rc:
            raise RuntimeError(f"predict 失败: {rc}")
        return out

    def close(self):
        if self._h:
            _load().ocl_destroy(self._h)
            self._h = None
