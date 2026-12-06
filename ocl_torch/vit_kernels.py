"""按 ViT 配置生成特化的 OpenCL 源码。

与 net_kernels 一样，维度（T/D/H/DH/MLP/NC 等）在生成时写入 #define，
交给 C 宿主 clBuildProgram 实时编译。重活（GEMM）复用通用 sgemm 微内核。
"""
from .net_kernels import _COMMON


def build_source(cfg):
    """cfg 需含: T, NP, IMG, P, G, PD, D, DP, H, DH, MLP, NC, NCP, LNPAD"""
    src = _COMMON + f"""
#define T {cfg['T']}
#define NP {cfg['NP']}
#define IMG {cfg['IMG']}
#define PT {cfg['P']}
#define GRID {cfg['G']}
#define PD {cfg['PD']}
#define D {cfg['D']}
#define DP {cfg['DP']}
#define H {cfg['H']}
#define DH {cfg['DH']}
#define MLP {cfg['MLP']}
#define NC {cfg['NC']}
#define NCP {cfg['NCP']}
#define PIXP {cfg['PIXP']}

/* half 行矩阵 -> half 转置矩阵。 */
__kernel void make_ht(const int rows, const int cols, __global const half *src,
                      __global half *dstT) {{
    const int r = get_global_id(0), c = get_global_id(1);
    if (r >= rows || c >= cols) return;
    dstT[c * rows + r] = src[r * cols + c];
}}

/* 设备端 gather + patchify：idx 选图，切成 patch，同时写行矩阵与转置。 */
__kernel void patch_gather(const int B, __global const int *idx,
                           __global const float *XALL,
                           __global half *P, __global half *PTR) {{
    const int r = get_global_id(0), k = get_global_id(1);
    const int M = B * NP;
    if (r >= M || k >= PD) return;
    const int b = r / NP, p = r % NP;
    const int gh = p / GRID, gw = p % GRID;
    const int ph = k / PT, pw = k % PT;
    const int pix = (gh * PT + ph) * IMG + (gw * PT + pw);
    const half v = (half)XALL[idx[b] * IMG * IMG + pix];
    P[r * PD + k] = v;
    PTR[k * M + r] = v;
}}

/* patch embedding 后拼上 CLS 与位置编码，写出 token 行矩阵与转置。 */
__kernel void assemble_tokens(const int B, __global const half *emb,
                              __global const half *cls, __global const half *pos,
                              __global const half *be,
                              __global half *X, __global half *XT) {{
    const int row = get_global_id(0), d = get_global_id(1);
    if (row >= B * T || d >= DP) return;
    const int b = row / T, t = row % T;
    half v = (half)0;
    if (d < D) {{
        float val = (float)pos[t * D + d];
        val += (t == 0) ? (float)cls[d] : (float)emb[(b * NP + (t - 1)) * DP + d] + (float)be[d];
        v = (half)val;
    }}
    X[row * DP + d] = v;
    XT[d * (B * T) + row] = v;
}}

/* CLS / 位置 / patch-embed bias 的梯度（half）。 */
__kernel void pos_cls_grad(const int B, __global const half *dX,
                           __global half *dPos, __global half *dCls,
                           __global half *dBe) {{
    const int t = get_global_id(0), d = get_global_id(1);
    if (t >= T || d >= D) return;
    float sp = 0.0f;
    for (int b = 0; b < B; b++) sp += (float)dX[(b * T + t) * DP + d];
    dPos[t * D + d] = (half)sp;
    if (t == 0) {{
        float sc = 0.0f, sb = 0.0f;
        for (int b = 0; b < B; b++) {{
            sc += (float)dX[(b * T) * DP + d];
            for (int tt = 1; tt < T; tt++) sb += (float)dX[(b * T + tt) * DP + d];
        }}
        dCls[d] = (half)sc; dBe[d] = (half)sb;
    }}
}}

/* LayerNorm 前向：每一行一个工作组（128 线程）。 */
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void ln_fwd(const int rows, __global const half *X, __global const half *g,
            __global const half *b, __global float *mean, __global float *rstd,
            __global half *Y, __global half *YT) {{
    const int row = get_group_id(0), lid = get_local_id(0);
    __local float r1[128], r2[128];
    float s = 0.0f, s2 = 0.0f;
    for (int d = lid; d < D; d += 128) {{
        float v = (float)X[row * DP + d];
        s += v; s2 += v * v;
    }}
    r1[lid] = s; r2[lid] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 64; off > 0; off >>= 1) {{
        if (lid < off) {{ r1[lid] += r1[lid + off]; r2[lid] += r2[lid + off]; }}
        barrier(CLK_LOCAL_MEM_FENCE);
    }}
    const float mu = r1[0] / D;
    const float var = fmax(r2[0] / D - mu * mu, 0.0f);
    const float rs = rsqrt(var + 1e-5f);
    for (int d = lid; d < D; d += 128) {{
        float xh = ((float)X[row * DP + d] - mu) * rs;
        float y = xh * g[d] + b[d];
        Y[row * DP + d] = (half)y;
        YT[d * rows + row] = (half)y;
    }}
    for (int d = D + lid; d < DP; d += 128) {{
        Y[row * DP + d] = (half)0;
        YT[d * rows + row] = (half)0;
    }}
    if (lid == 0) {{ mean[row] = mu; rstd[row] = rs; }}
}}

/* LayerNorm 反向：输出 dX 与 dX^T。 */
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void ln_bwd(const int rows, __global const half *dY, __global const half *X,
            __global const half *g, __global const float *mean,
            __global const float *rstd, __global half *dX, __global half *dXT) {{
    const int row = get_group_id(0), lid = get_local_id(0);
    __local float r1[128], r2[128];
    const float mu = mean[row], rs = rstd[row];
    float mg = 0.0f, mgx = 0.0f;
    for (int d = lid; d < D; d += 128) {{
        float gy = (float)dY[row * DP + d] * (float)g[d];
        float xh = ((float)X[row * DP + d] - mu) * rs;
        mg += gy; mgx += gy * xh;
    }}
    r1[lid] = mg; r2[lid] = mgx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 64; off > 0; off >>= 1) {{
        if (lid < off) {{ r1[lid] += r1[lid + off]; r2[lid] += r2[lid + off]; }}
        barrier(CLK_LOCAL_MEM_FENCE);
    }}
    mg = r1[0] / D; mgx = r2[0] / D;
    for (int d = lid; d < D; d += 128) {{
        float xh = ((float)X[row * DP + d] - mu) * rs;
        float dx = rs * ((float)dY[row * DP + d] * (float)g[d] - mg - xh * mgx);
        dX[row * DP + d] = (half)dx;
        dXT[d * rows + row] = (half)dx;
    }}
    for (int d = D + lid; d < DP; d += 128) {{
        dX[row * DP + d] = (half)0;
        dXT[d * rows + row] = (half)0;
    }}
}}

/* LayerNorm 参数梯度：每个 d 一个工作组。 */
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void ln_param_grad(const int rows, __global const half *dY, __global const half *X,
                   __global const float *mean, __global const float *rstd,
                   __global half *dG, __global half *dB) {{
    const int d = get_group_id(0), lid = get_local_id(0);
    __local float r1[128], r2[128];
    float sg = 0.0f, sb = 0.0f;
    for (int r = lid; r < rows; r += 128) {{
        float xh = ((float)X[r * DP + d] - mean[r]) * rstd[r];
        float dy = (float)dY[r * DP + d];
        sg += dy * xh; sb += dy;
    }}
    r1[lid] = sg; r2[lid] = sb;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 64; off > 0; off >>= 1) {{
        if (lid < off) {{ r1[lid] += r1[lid + off]; r2[lid] += r2[lid + off]; }}
        barrier(CLK_LOCAL_MEM_FENCE);
    }}
    if (lid == 0) {{ dG[d] = (half)r1[0]; dB[d] = (half)r2[0]; }}
}}

/* 多头 self-attention 前向：每个 (样本, 头) 一个工作组，写出 softmax 矩阵 P 与 O。 */
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void attn_fwd(const int B, __global const half *Q, __global const half *K,
              __global const half *V, __global half *P, __global half *O) {{
    const int bh = get_group_id(0), lid = get_local_id(0);
    const int b = bh / H, h = bh % H;
    __local float lq[T][DH], lk[T][DH], lv[T][DH], ls[T][T];
    for (int i = lid; i < T * DH; i += 128) {{
        int t = i / DH, d = i % DH;
        lq[t][d] = (float)Q[(b * T + t) * DP + h * DH + d];
        lk[t][d] = (float)K[(b * T + t) * DP + h * DH + d];
        lv[t][d] = (float)V[(b * T + t) * DP + h * DH + d];
    }}
    barrier(CLK_LOCAL_MEM_FENCE);
    const float scale = rsqrt((float)DH);
    for (int i = lid; i < T * T; i += 128) {{
        int r = i / T, c = i % T;
        float s = 0.0f;
        for (int d = 0; d < DH; d++) s += lq[r][d] * lk[c][d];
        ls[r][c] = s * scale;
    }}
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int r = lid; r < T; r += 128) {{
        float mx = -1e30f;
        for (int c = 0; c < T; c++) mx = fmax(mx, ls[r][c]);
        float sum = 0.0f;
        for (int c = 0; c < T; c++) {{ float e = exp(ls[r][c] - mx); ls[r][c] = e; sum += e; }}
        float inv = 1.0f / sum;
        for (int c = 0; c < T; c++) ls[r][c] *= inv;
    }}
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = lid; i < T * T; i += 128) {{
        int r = i / T, c = i % T;
        P[((b * H + h) * T + r) * T + c] = (half)ls[r][c];
    }}
    for (int i = lid; i < T * DH; i += 128) {{
        int r = i / DH, d = i % DH;
        float o = 0.0f;
        for (int j = 0; j < T; j++) o += ls[r][j] * lv[j][d];
        O[(b * T + r) * DP + h * DH + d] = (half)o;
    }}
}}

/* attention 反向：dQ/dK/dV。 */
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void attn_bwd(const int B, __global const half *Q, __global const half *K,
              __global const half *V, __global const half *P, __global const half *dO,
              __global half *dQ, __global half *dK, __global half *dV) {{
    const int bh = get_group_id(0), lid = get_local_id(0);
    const int b = bh / H, h = bh % H;
    __local float lq[T][DH], lk[T][DH], lv[T][DH], ldo[T][DH], lds[T][T];
    for (int i = lid; i < T * DH; i += 128) {{
        int t = i / DH, d = i % DH;
        lq[t][d] = (float)Q[(b * T + t) * DP + h * DH + d];
        lk[t][d] = (float)K[(b * T + t) * DP + h * DH + d];
        lv[t][d] = (float)V[(b * T + t) * DP + h * DH + d];
        ldo[t][d] = (float)dO[(b * T + t) * DP + h * DH + d];
    }}
    barrier(CLK_LOCAL_MEM_FENCE);
    const float scale = rsqrt((float)DH);
    for (int i = lid; i < T * T; i += 128) {{
        int r = i / T, c = i % T;
        float dp = 0.0f;
        for (int d = 0; d < DH; d++) dp += ldo[r][d] * lv[c][d];
        lds[r][c] = dp;   /* 暂存 dp */
    }}
    barrier(CLK_LOCAL_MEM_FENCE);
    /* dS = P * (dP - sum_j P*dP) */
    for (int r = lid; r < T; r += 128) {{
        float acc = 0.0f;
        for (int c = 0; c < T; c++) {{
            float p = (float)P[((b * H + h) * T + r) * T + c];
            acc += p * lds[r][c];
        }}
        for (int c = 0; c < T; c++) {{
            float p = (float)P[((b * H + h) * T + r) * T + c];
            lds[r][c] = p * (lds[r][c] - acc);
        }}
    }}
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = lid; i < T * DH; i += 128) {{
        int r = i / DH, d = i % DH;
        float a = 0.0f, c = 0.0f, e = 0.0f;
        for (int j = 0; j < T; j++) {{
            a += lds[r][j] * lk[j][d];
            c += lds[r][j] * lq[j][d];
            e += (float)P[((b * H + h) * T + j) * T + r] * ldo[j][d];
        }}
        dQ[(b * T + r) * DP + h * DH + d] = (half)(a * scale);
        dK[(b * T + r) * DP + h * DH + d] = (half)(c * scale);
        dV[(b * T + r) * DP + h * DH + d] = (half)e;
    }}
}}

/* 残差：X1 = Z + bias + X0。 */
__kernel void residual_add(const int rows, __global const half *Z,
                           __global const half *bias, __global const half *X0,
                           __global half *X1) {{
    const int r = get_global_id(0), d = get_global_id(1);
    if (r >= rows || d >= DP) return;
    X1[r * DP + d] = (d < D) ? (half)((float)Z[r * DP + d] + (float)bias[d] + (float)X0[r * DP + d])
                             : (half)0;
}}

/* 逐元素相加（梯度累加）。 */
__kernel void add_h(const int n, __global const half *a, __global const half *b,
                    __global half *c) {{
    const int i = get_global_id(0);
    if (i < n) c[i] = (half)((float)a[i] + (float)b[i]);
}}

/* GELU(tanh 近似) 前向：A 存 pre-activation，G 与 GT 存激活值。 */
__kernel void gelu_fwd(const int rows, __global const half *Z,
              __global const half *bias, __global half *A,
              __global half *G, __global half *GT) {{
    const int r = get_global_id(0), d = get_global_id(1);
    if (r >= rows || d >= MLP) return;
    float x = (float)Z[r * MLP + d] + (float)bias[d];
    float c = 0.7978845608f * (x + 0.044715f * x * x * x);
    float y = 0.5f * x * (1.0f + tanh(c));
    A[r * MLP + d] = (half)x;
    G[r * MLP + d] = (half)y;
    GT[d * rows + r] = (half)y;
}}

/* GELU 反向。 */
__kernel void gelu_bwd(const int rows, __global const half *dG,
                       __global const half *A, __global half *dA,
                       __global half *dAT) {{
    const int r = get_global_id(0), d = get_global_id(1);
    if (r >= rows || d >= MLP) return;
    float x = (float)A[r * MLP + d];
    float t = tanh(0.7978845608f * (x + 0.044715f * x * x * x));
    float u = 0.5f * (1.0f + t)
            + 0.5f * x * (1.0f - t * t) * 0.7978845608f * (1.0f + 3.0f * 0.044715f * x * x);
    float g = (float)dG[r * MLP + d] * u;
    dA[r * MLP + d] = (half)g;
    dAT[d * rows + r] = (half)g;
}}

/* 取每个样本的 CLS 向量及转置。 */
__kernel void gather_cls(const int B, __global const half *Y,
                         __global half *CLS, __global half *CLST) {{
    const int r = get_global_id(0), d = get_global_id(1);
    if (r >= B || d >= DP) return;
    half v = Y[(r * T) * DP + d];
    CLS[r * DP + d] = v;
    CLST[d * B + r] = v;
}}

/* 把 CLS 的梯度写回 token 梯度矩阵（其余行已置零）。 */
__kernel void scatter_cls(const int B, __global const half *dCLS,
                          __global half *dY) {{
    const int r = get_global_id(0), d = get_global_id(1);
    if (r >= B || d >= DP) return;
    dY[(r * T) * DP + d] = dCLS[r * DP + d];
}}

/* 输出真实类别 logits。 */
__kernel void logits_out(const int B, __global const half *Z,
                         __global const half *b, __global float *out) {{
    const int i = get_global_id(0), c = get_global_id(1);
    if (i >= B || c >= NC) return;
    out[i * NC + c] = (float)Z[i * DP + c] + (float)b[c];
}}

/* 从 token 梯度中取出 patch 部分（去掉 CLS）。 */
__kernel void extract_patch_grad(const int B, __global const half *dX,
                                 __global half *dE) {{
    const int r = get_global_id(0), d = get_global_id(1);
    if (r >= B * NP || d >= DP) return;
    const int b = r / NP, p = r % NP;
    dE[r * DP + d] = dX[(b * T + p + 1) * DP + d];
}}

/* patch embedding 权重梯度：dW[k,d] = sum_r Xpatch[r,k] * dEmb[r,d]。 */
__kernel void patch_w_grad(const int rows, __global const half *Xp,
                           __global const half *dE, __global half *dW) {{
    const int k = get_global_id(0), d = get_global_id(1);
    if (k >= PD || d >= DP) return;
    float s = 0.0f;
    for (int r = 0; r < rows; r++) s += (float)Xp[r * PD + k] * (float)dE[r * DP + d];
    dW[k * DP + d] = (half)s;
}}

/* ---- 自编码器（重建/生成）用 ---- */

/* 取出一个 batch 的原始像素（float）。 */
__kernel void gather_pix(const int B, __global const int *idx,
                         __global const float *XALL, __global float *out) {{
    const int i = get_global_id(0), c = get_global_id(1);
    if (i >= B || c >= IMG * IMG) return;
    out[i * IMG * IMG + c] = XALL[idx[i] * IMG * IMG + c];
}}

/* MSE 损失与像素梯度（输出 half 行/转置，便于后续 GEMM）。 */
__kernel void mse_grad(const int B, __global const half *pix,
                       __global const float *target, __global half *dpix,
                       __global half *dpixT, __global float *loss) {{
    const int r = get_global_id(0), c = get_global_id(1);
    if (r >= B || c >= PIXP) return;
    float g = 0.0f, d = 0.0f;
    if (c < IMG * IMG) {{
        d = (float)pix[r * PIXP + c] - target[r * IMG * IMG + c];
        g = 2.0f * d / (IMG * IMG);
    }}
    dpix[r * PIXP + c] = (half)g;
    dpixT[c * B + r] = (half)g;
    if (c == 0) {{
        float s = 0.0f;
        for (int k = 0; k < IMG * IMG; k++) {{
            float e = (float)pix[r * PIXP + k] - target[r * IMG * IMG + k];
            s += e * e;
        }}
        loss[r] += s / (IMG * IMG);
    }}
}}

/* 通用宽度 GELU（解码器 MLP 用）。 */
__kernel void gelu_fwd_n(const int rows, const int N, __global const half *Z,
                         __global const half *bias, __global half *A,
                         __global half *G, __global half *GT) {{
    const int r = get_global_id(0), d = get_global_id(1);
    if (r >= rows || d >= N) return;
    float x = (float)Z[r * N + d] + (float)bias[d];
    float c = 0.7978845608f * (x + 0.044715f * x * x * x);
    float y = 0.5f * x * (1.0f + tanh(c));
    A[r * N + d] = (half)x;
    G[r * N + d] = (half)y;
    GT[d * rows + r] = (half)y;
}}

__kernel void gelu_bwd_n(const int rows, const int N, __global const half *dG,
                         __global const half *A, __global half *dA,
                         __global half *dAT) {{
    const int r = get_global_id(0), d = get_global_id(1);
    if (r >= rows || d >= N) return;
    float x = (float)A[r * N + d];
    float t = tanh(0.7978845608f * (x + 0.044715f * x * x * x));
    float u = 0.5f * (1.0f + t)
            + 0.5f * x * (1.0f - t * t) * 0.7978845608f * (1.0f + 3.0f * 0.044715f * x * x);
    float g = (float)dG[r * N + d] * u;
    dA[r * N + d] = (half)g;
    dAT[d * rows + r] = (half)g;
}}
"""
    return src
