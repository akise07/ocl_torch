"""把 nn 层定义解析成网络规格。

OpenCL 的 GEMM 微内核要求矩阵维度按 128/16 对齐，因此这里把每层的
真实维度向上取整到 128 的倍数（in_pad / out_pad）。填充在宿主端做，
真实维度只用于读写用户数据。
"""
from torch import nn
# 激活类型编号，需与 net_kernels.py 中生成的源码保持一致
ACT_NONE, ACT_RELU, ACT_SIGMOID, ACT_TANH = 0, 1, 2, 3

_ACT_NAMES = {
    ACT_NONE: "identity",
    ACT_RELU: "relu",
    ACT_SIGMOID: "sigmoid",
    ACT_TANH: "tanh",
}


def pad128(n):
    """向上取整到 128 的倍数（同时满足 16 的倍数）。"""
    return (int(n) + 127) // 128 * 128


def _act_of(mod):
    if isinstance(mod, nn.ReLU):
        return ACT_RELU
    if isinstance(mod, nn.Sigmoid):
        return ACT_SIGMOID
    if isinstance(mod, nn.Tanh):
        return ACT_TANH
    if isinstance(mod, (nn.Identity, nn.Flatten)):
        return ACT_NONE
    return None


class LayerSpec:
    """单层线性层的规格（含填充后的维度）。"""

    def __init__(self, in_dim, out_dim, act, linear):
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.act = int(act)
        self.linear = linear
        self.in_pad = pad128(in_dim)
        self.out_pad = pad128(out_dim)

    @property
    def act_name(self):
        return _ACT_NAMES[self.act]

    def __repr__(self):
        return (f"LayerSpec({self.in_dim}->{self.out_dim}, act={self.act_name}, "
                f"pad={self.in_pad}->{self.out_pad})")


def spec_from_sequential(seq):
    """解析 nn.Sequential，返回 LayerSpec 列表。

    支持 Linear + ReLU/Sigmoid/Tanh/Identity，激活跟随其前面的 Linear。
    最后一层必须是恒等输出（分类用 softmax 交叉熵，作用于 logits）。
    """
    if not isinstance(seq, nn.Sequential):
        raise TypeError("需要 nn.Sequential")
    mods = list(seq)
    if not mods:
        raise ValueError("空网络")
    layers = []
    i = 0
    while i < len(mods):
        m = mods[i]
        if isinstance(m, nn.Linear):
            act = ACT_NONE
            if i + 1 < len(mods):
                a = _act_of(mods[i + 1])
                if a is not None:
                    act = a
                    i += 1
            layers.append(LayerSpec(m.in_features, m.out_features, act, m))
        elif _act_of(m) is not None and not layers:
            # 允许开头出现恒等/激活（少见），忽略
            pass
        else:
            raise ValueError(
                f"暂不支持的层类型: {type(m).__name__}（仅支持 Linear 与 "
                f"ReLU/Sigmoid/Tanh/Identity）")
        i += 1
    if not layers:
        raise ValueError("Sequential 中没有 Linear 层")
    if layers[-1].act != ACT_NONE:
        raise ValueError("最后一层必须是恒等输出（不要在末尾接激活）")
    # 检查相邻层维度衔接
    for a, b in zip(layers[:-1], layers[1:]):
        if a.out_dim != b.in_dim:
            raise ValueError(f"层维度不衔接: {a.out_dim} != {b.in_dim}")
    return layers


def dims_acts(layers):
    """导出给 C 宿主的 dims(2N) 与 acts(N) 整型数组。"""
    dims = []
    acts = []
    for l in layers:
        dims.extend([l.in_dim, l.out_dim])
        acts.append(l.act)
    return dims, acts
