"""按 nn 层维度生成特化的 OpenCL 源码。

与固定参数的内核库不同，这里在运行时把每一层的输出宽度、激活类型
直接写进内核源码（"按维度特化"），再交给 C 宿主 clBuildProgram 编译。
重型的矩阵乘仍复用通用 sgemm 微内核（只用 M/N/K 运行时参数），
逐元素/归约类内核则按层生成，维度和激活类型都是编译期常量。
"""
from .net_spec import ACT_NONE, ACT_RELU, ACT_SIGMOID, ACT_TANH

_COMMON = r"""
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define BS 128
#define KT 16

__kernel void f2h(const int n, __global const float *src, __global half *dst) {
    const int i = get_global_id(0);
    if (i < n) dst[i] = (half)src[i];
}

__kernel void h2f(const int n, __global const half *src, __global float *dst) {
    const int i = get_global_id(0);
    if (i < n) dst[i] = (float)src[i];
}

/* GEMM：AT(K×M, half) × B(K×N, half) -> C(M×N, half)，8×8 微内核。 */
__kernel __attribute__((reqd_work_group_size(16, 16, 1)))
void sgemm8h(const int M, const int N, const int K,
             __global const half *AT, __global const half *B, __global half *C)
{
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int tid = ty * 16 + tx;
    const int bx = get_group_id(0), by = get_group_id(1);
    __local float As[KT][BS + 4];
    __local float Bs[KT][BS + 4];
    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;
    const int ldr = tid >> 4, lc8 = tid & 15;
    for (int k0 = 0; k0 < K; k0 += KT) {
        const int c = lc8 * 8;
        const int ra = (k0 + ldr) * M + by * BS + c;
        const int rb = (k0 + ldr) * N + bx * BS + c;
        float4 va0 = vload_half4(0, AT + ra);
        float4 va1 = vload_half4(0, AT + ra + 4);
        vstore4(va0, 0, &As[ldr][c]); vstore4(va1, 0, &As[ldr][c + 4]);
        float4 vb0 = vload_half4(0, B + rb);
        float4 vb1 = vload_half4(0, B + rb + 4);
        vstore4(vb0, 0, &Bs[ldr][c]); vstore4(vb1, 0, &Bs[ldr][c + 4]);
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int kk = 0; kk < KT; kk++) {
            float a[8], b[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) a[i] = As[kk][tx * 8 + i];
            #pragma unroll
            for (int j = 0; j < 8; j++) b[j] = Bs[kk][ty * 8 + j];
            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] += a[i] * b[j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const int r = by * BS + tx * 8 + i, c2 = bx * BS + ty * 8 + j;
            C[r * N + c2] = (half)acc[i][j];
        }
}

/* 同上，输出 float（dW 用，避免小梯度在 half 下损失精度）。 */
__kernel __attribute__((reqd_work_group_size(16, 16, 1)))
void sgemm8hf(const int M, const int N, const int K,
              __global const half *AT, __global const half *B, __global float *C)
{
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int tid = ty * 16 + tx;
    const int bx = get_group_id(0), by = get_group_id(1);
    __local float As[KT][BS + 4];
    __local float Bs[KT][BS + 4];
    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;
    const int ldr = tid >> 4, lc8 = tid & 15;
    for (int k0 = 0; k0 < K; k0 += KT) {
        const int c = lc8 * 8;
        const int ra = (k0 + ldr) * M + by * BS + c;
        const int rb = (k0 + ldr) * N + bx * BS + c;
        float4 va0 = vload_half4(0, AT + ra);
        float4 va1 = vload_half4(0, AT + ra + 4);
        vstore4(va0, 0, &As[ldr][c]); vstore4(va1, 0, &As[ldr][c + 4]);
        float4 vb0 = vload_half4(0, B + rb);
        float4 vb1 = vload_half4(0, B + rb + 4);
        vstore4(vb0, 0, &Bs[ldr][c]); vstore4(vb1, 0, &Bs[ldr][c + 4]);
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int kk = 0; kk < KT; kk++) {
            float a[8], b[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) a[i] = As[kk][tx * 8 + i];
            #pragma unroll
            for (int j = 0; j < 8; j++) b[j] = Bs[kk][ty * 8 + j];
            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] += a[i] * b[j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const int r = by * BS + tx * 8 + i, c2 = bx * BS + ty * 8 + j;
            C[r * N + c2] = acc[i][j];
        }
}

/* fp32 行矩阵 -> half 行矩阵 + half 转置矩阵（一次读取）。 */
__kernel void split_ht(const int n, const int cols, __global const float *src,
                       __global half *dst, __global half *dstT) {
    const int r = get_global_id(0), c = get_global_id(1);
    if (r >= n || c >= cols) return;
    const half v = (half)src[r * cols + c];
    dst[r * cols + c] = v;
    dstT[c * n + r] = v;
}

/* 设备端按 idx gather：half 数据集 -> half 行矩阵与 half 转置矩阵。 */
__kernel void gather_rows_ht(const int n, const int cols, __global const int *idx,
                             __global const half *src, __global half *dst, __global half *dstT) {
    const int r = get_global_id(0), c = get_global_id(1);
    if (r >= n || c >= cols) return;
    const half v = (half)src[idx[r] * cols + c];
    dst[r * cols + c] = v;
    dstT[c * n + r] = v;
}

__kernel void gather_labels(const int n, __global const int *idx,
                            __global const int *src, __global int *dst) {
    const int r = get_global_id(0);
    if (r < n) dst[r] = src[idx[r]];
}

/* half 16x16 分块转置：R×C -> C×R，双向合并访存。 */
__kernel void h2h_t(const int R, const int C, __global const half *src, __global half *dst) {
    __local half tile[16][17];
    const int lx = get_local_id(0), ly = get_local_id(1);
    const int x = get_group_id(0) * 16 + lx;
    const int y = get_group_id(1) * 16 + ly;
    if (x < C && y < R) tile[ly][lx] = src[y * C + x];
    barrier(CLK_LOCAL_MEM_FENCE);
    const int x2 = get_group_id(1) * 16 + lx;
    const int y2 = get_group_id(0) * 16 + ly;
    if (x2 < R && y2 < C) dst[y2 * R + x2] = tile[lx][ly];
}

/* 对任意列数做按列求和（bias 梯度）：一个工作组处理 32 列，输出 half。 */
__kernel void colsum_h(const int M, const int N, __global const half *X,
                       __global half *out) {
    const int lid = get_local_id(0);
    const int tx = lid & 31, ty = lid >> 5;
    const int base = get_group_id(0) << 5;
    __local float part[8][32];
    float s = 0.0f;
    for (int r = ty; r < M; r += 8) s += (float)X[r * N + base + tx];
    part[ty][tx] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ty == 0) {
        float t = 0.0f;
        for (int k = 0; k < 8; k++) t += part[k][tx];
        out[base + tx] = (half)t;
    }
}

__kernel void softmax_ce_h(const int M, const int N, const int NC,
                           __global const half *Z, __global const half *b,
                           __global const int *labels,
                           __global half *dz, __global half *dzT, __global float *total) {
    const int i = get_global_id(0);
    if (i >= M) return;
    float mx = -1e30f;
    for (int c = 0; c < NC; c++) mx = fmax(mx, (float)Z[i * N + c] + (float)b[c]);
    float s = 0.0f;
    for (int c = 0; c < NC; c++) s += exp((float)Z[i * N + c] + (float)b[c] - mx);
    const int lab = labels[i];
    total[i] += -((float)Z[i * N + lab] + (float)b[lab] - mx - log(s));
    const float inv = 1.0f / s, scale = 1.0f / (float)M;
    for (int c = 0; c < NC; c++) {
        float g = (exp((float)Z[i * N + c] + (float)b[c] - mx) * inv - (c == lab ? 1.0f : 0.0f)) * scale;
        dz[i * N + c] = (half)g;
        dzT[c * M + i] = (half)g;
    }
    for (int c = NC; c < N; c++) { dz[i * N + c] = (half)0.0f; dzT[c * M + i] = (half)0.0f; }
}

__kernel void argmaxN_h(const int M, const int N, const int NC,
                        __global const half *Z, __global const half *b,
                        __global int *pred) {
    const int i = get_global_id(0);
    if (i >= M) return;
    float best = -1e30f;
    int bi = 0;
    for (int c = 0; c < NC; c++) {
        float v = (float)Z[i * N + c] + (float)b[c];
        if (v > best) { best = v; bi = c; }
    }
    pred[i] = bi;
}

/* 均方误差损失与最后一层梯度（回归/速度场训练用）。每行一个线程，避免竞争。 */
__kernel void mse_grad_h(const int M, const int N, const int NO,
                         __global const half *Z, __global const half *b,
                         __global const float *target, __global half *dz,
                         __global half *dzT, __global float *loss) {
    const int i = get_global_id(0);
    if (i >= M) return;
    const float scale = 2.0f / (float)(M * NO);
    float s = 0.0f;
    for (int c = 0; c < N; c++) {
        float g = 0.0f;
        if (c < NO) {
            float e = (float)Z[i * N + c] + (float)b[c] - target[i * NO + c];
            g = e * scale;
            s += e * e;
        }
        dz[i * N + c] = (half)g;
        dzT[c * M + i] = (half)g;
    }
    loss[i] += s / (float)NO;
}

__kernel void adam_buf(const int n, __global half *w, __global const half *g,
                       __global half *m, __global half *v,
                       const float lr, const float b1, const float b2,
                       const float eps, const float bc1, const float bc2) {
    const int i = get_global_id(0);
    if (i >= n) return;
    const float gi = (float)g[i];
    const float mi = b1 * (float)m[i] + (1.0f - b1) * gi;
    const float hh = (float)v[i];
    const float vnew = b2 * hh * hh + (1.0f - b2) * gi * gi;
    const float hnew = sqrt(vnew);
    m[i] = (half)mi;
    v[i] = (half)hnew;
    w[i] = (half)((float)w[i] - lr * (mi / bc1) / (hnew / sqrt(bc2) + eps));
}
"""

_ACT_FWD = {
    ACT_NONE: "",
    ACT_RELU: "    v = fmax(v, 0.0f);\n",
    ACT_SIGMOID: "    v = 1.0f / (1.0f + exp(-v));\n",
    ACT_TANH: "    v = tanh(v);\n",
}

_ACT_DERIV = {
    ACT_NONE: "1.0f",
    ACT_RELU: "(a > 0.0f ? 1.0f : 0.0f)",
    ACT_SIGMOID: "(a * (1.0f - a))",
    ACT_TANH: "(1.0f - a * a)",
}


def _layer_kernels(i, layer):
    """生成第 i 层（隐藏层）的前向/反向激活内核，维度为编译期常量。"""
    n = layer.out_pad
    fwd_act = _ACT_FWD[layer.act]
    deriv = _ACT_DERIV[layer.act]
    return f"""
/* 第 {i} 层：Linear({layer.in_dim}->{layer.out_dim}) + {layer.act_name}，N={n} */
__kernel void act_fwd_{i}(const int M, __global const half *Z,
                          __global const half *b, __global half *A, __global half *AT) {{
    const int i = get_global_id(0), j = get_global_id(1);
    if (i >= M) return;
    float v = (float)Z[i * {n} + j] + (float)b[j];
{fwd_act}    const half h = (half)v;
    A[i * {n} + j] = h;
    AT[j * M + i] = h;
}}

__kernel void act_bwd_{i}(const int M, __global const half *dA,
                          __global const half *A, __global half *dZ, __global half *dZT) {{
    const int i = get_global_id(0), j = get_global_id(1);
    if (i >= M) return;
    const float a = (float)A[i * {n} + j];
    const float g = (float)dA[i * {n} + j];
    const half v = (half)(g * {deriv});
    dZ[i * {n} + j] = v;
    dZT[j * M + i] = v;
}}
"""


def build_source(layers):
    """根据层规格生成完整的内核源码字符串。"""
    parts = [_COMMON]
    for i, layer in enumerate(layers[:-1]):
        parts.append(_layer_kernels(i, layer))
    return "\n".join(parts)
