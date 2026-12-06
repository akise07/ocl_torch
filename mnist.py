"""用 tinygrad 在 GPU(OpenCL) 上训练 MNIST 的简单示例。"""

import gzip
import os
import struct
import time
import urllib.request

import numpy as np

from tinygrad import Tensor, TinyJit
from tinygrad.helpers import TRAINING, Context
from tinygrad.nn import Linear, optim

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "mnist")
BASE_URL = "https://ossci-datasets.s3.amazonaws.com/mnist"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

BATCH = 250  # 60000 和 10000 都能整除，避免 TinyJit 遇到变长 batch
EPOCHS = int(os.getenv("EPOCHS", "3"))
LR = 1e-3


def download(name: str, url: str) -> str:
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        print(f"下载 {name} ...")
        urllib.request.urlretrieve(url, path)
    return path


def load_images(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, magic
        buf = f.read()
    return np.frombuffer(buf, np.uint8).reshape(n, rows * cols).astype(np.float32) / 255.0


def load_labels(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049, magic
        buf = f.read()
    return np.frombuffer(buf, np.uint8).reshape(n).astype(np.int32)


def load_mnist() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cache = os.path.join(DATA_DIR, "mnist.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["xtr"], d["ytr"], d["xte"], d["yte"]
    paths = {k: download(v, f"{BASE_URL}/{v}") for k, v in FILES.items()}
    xtr, ytr = load_images(paths["train_images"]), load_labels(paths["train_labels"])
    xte, yte = load_images(paths["test_images"]), load_labels(paths["test_labels"])
    np.savez_compressed(cache, xtr=xtr, ytr=ytr, xte=xte, yte=yte)
    return xtr, ytr, xte, yte


class MLP:
    def __init__(self):
        self.l1 = Linear(784, 256)
        self.l2 = Linear(256, 10)

    def __call__(self, x: Tensor) -> Tensor:
        return self.l2(self.l1(x).relu())

    def parameters(self) -> list[Tensor]:
        return [self.l1.weight, self.l1.bias, self.l2.weight, self.l2.bias]


def evaluate(eval_step, x: np.ndarray, y: np.ndarray) -> float:
    correct = 0
    for i in range(0, len(x), BATCH):
        pred = eval_step(Tensor(x[i:i + BATCH])).numpy()
        correct += int((pred == y[i:i + BATCH]).sum())
    return correct / len(x)


def main() -> None:
    xtr, ytr, xte, yte = load_mnist()
    print(f"训练集 {xtr.shape}, 测试集 {xte.shape}")

    model = MLP()
    opt = optim.Adam(model.parameters(), lr=LR)

    @TinyJit
    def train_step(x: Tensor, y: Tensor) -> Tensor:
        opt.zero_grad()
        loss = model(x).sparse_categorical_crossentropy(y).mean()
        loss.backward()
        opt.step()
        return loss.realize()

    @TinyJit
    def eval_step(x: Tensor) -> Tensor:
        return model(x).argmax(axis=1).realize()

    with Context(TRAINING=1):
        for epoch in range(1, EPOCHS + 1):
            start = time.perf_counter()
            perm = np.random.permutation(len(xtr))
            total_loss = 0.0
            for i in range(0, len(xtr), BATCH):
                idx = perm[i:i + BATCH]
                loss = train_step(Tensor(xtr[idx]), Tensor(ytr[idx]))
                total_loss += float(loss.item()) * len(idx)
            acc = evaluate(eval_step, xte, yte)
            print(f"epoch {epoch}: loss={total_loss / len(xtr):.4f}, "
                  f"test_acc={acc:.4f}, {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
