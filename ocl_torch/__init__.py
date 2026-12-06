"""ocl_torch: 用 C + OpenCL 引擎实现 PyTorch 风格的 MLP / VAE / 通用网络。

用法::

    import torch
    from torch import nn
    from ocl_torch import MLP, VAE, OCLNet

    model = OCLNet(nn.Sequential(
        nn.Linear(784, 256), nn.ReLU(),
        nn.Linear(256, 10),
    ), batch_size=2048)
    model.fit(x_train, y_train, epochs=5, x_test=x_test, y_test=y_test)
    pred = model.predict(x_test)          # torch.LongTensor
    logits = model(x_test[:2048])         # torch.FloatTensor

    mlp = MLP()
    mlp.fit(x_train, y_train, epochs=3, batch_size=2048, lr=8e-3,
            x_test=x_test, y_test=y_test)

    vae = VAE()
    vae.fit(x_train, epochs=20, lr=1e-3)
    rec = vae.reconstruct(x_test[:64])    # torch.FloatTensor  (64, 784)
    img = vae.sample(64)                  # torch.FloatTensor  (64, 784)
"""
from .net import OCLNet, OCLRegressor
from .nn import MLP
from .vae import VAE
from .vit import ViT, ViTAE, RectifiedFlow

__all__ = ["MLP", "VAE", "OCLNet", "OCLRegressor", "ViT", "ViTAE", "RectifiedFlow"]
__version__ = "0.5.0"


def is_available():
    """DLL 是否已编译并可加载。"""
    import os

    d = os.path.join(os.path.dirname(__file__), "lib")
    return all(os.path.exists(os.path.join(d, f))
               for f in ("ocl_mlp.dll", "ocl_vae.dll", "ocl_net.dll", "ocl_vit.dll"))
