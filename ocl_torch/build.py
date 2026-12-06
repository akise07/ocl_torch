"""编译 C + OpenCL 引擎为 DLL（输出到 ocl_torch/lib）。

依赖: python -m pip install ziglang
运行: python ocl_torch/build.py

注意：OpenCL 内核由 Python 在运行时按网络维度生成并实时编译，
这里的 DLL 只是各引擎的 C 宿主；zig 生成的导入库/调试符号会在
编译后立即清理，lib 目录只保留 DLL。
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LIB_DIR = os.path.join(HERE, "lib")
TARGETS = [
    (os.path.join(HERE, "src", "ocl_mlp.c"), os.path.join(LIB_DIR, "ocl_mlp.dll")),
    (os.path.join(HERE, "src", "ocl_vae.c"), os.path.join(LIB_DIR, "ocl_vae.dll")),
    (os.path.join(HERE, "src", "ocl_net.c"), os.path.join(LIB_DIR, "ocl_net.dll")),
    (os.path.join(HERE, "src", "ocl_vit.c"), os.path.join(LIB_DIR, "ocl_vit.dll")),
]


def main():
    os.makedirs(LIB_DIR, exist_ok=True)
    for src, dll in TARGETS:
        if not os.path.exists(src):
            raise SystemExit(f"找不到源文件: {src}")
        cmd = [sys.executable, "-m", "ziglang", "cc", "-shared", "-O2", src, "-o", dll]
        print(" ".join(cmd))
        subprocess.check_call(cmd)
        # 清理 zig 额外产出的导入库与调试符号
        stem = os.path.splitext(dll)[0]
        for ext in (".lib", ".pdb", ".exp"):
            p = stem + ext
            if os.path.exists(p):
                os.remove(p)
        print(f"已生成 {dll}")


if __name__ == "__main__":
    main()
