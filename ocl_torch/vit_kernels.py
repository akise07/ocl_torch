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
#define LATD {cfg.get('LATD', 16)}
#define LATP {cfg.get('LATP', 128)}
#define NLP {cfg.get('NLP', ((9 * cfg.get('LATD', 16) + 127) // 128 * 128))}
#define OP {cfg.get('OP', 16)}
#define PDP {cfg.get('PDP', ((cfg['PD'] + 127) // 128 * 128))}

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

/* 一次性更新最多 16 组参数（half），显著减少小参数带来的 kernel 启动次数。 */
inline void adam_one16(__global half *w, __global const half *g, __global half *m,
                       __global half *v, const int i, const float lr, const float b1,
                       const float b2, const float eps, const float bc1, const float bc2) {{
    const float gi = (float)g[i];
    const float mi = b1 * (float)m[i] + (1.0f - b1) * gi;
    const float hh = (float)v[i];
    const float vnew = b2 * hh * hh + (1.0f - b2) * gi * gi;
    const float hnew = sqrt(vnew);
    m[i] = (half)mi;
    v[i] = (half)hnew;
    w[i] = (half)((float)w[i] - lr * (mi / bc1) / (hnew / sqrt(bc2) + eps));
}}

__kernel void adam16(
    const int n1, const int n2, const int n3, const int n4,
    const int n5, const int n6, const int n7, const int n8,
    const int n9, const int n10, const int n11, const int n12,
    const int n13, const int n14, const int n15, const int n16,
    __global half *w1, __global const half *g1, __global half *m1, __global half *v1,
    __global half *w2, __global const half *g2, __global half *m2, __global half *v2,
    __global half *w3, __global const half *g3, __global half *m3, __global half *v3,
    __global half *w4, __global const half *g4, __global half *m4, __global half *v4,
    __global half *w5, __global const half *g5, __global half *m5, __global half *v5,
    __global half *w6, __global const half *g6, __global half *m6, __global half *v6,
    __global half *w7, __global const half *g7, __global half *m7, __global half *v7,
    __global half *w8, __global const half *g8, __global half *m8, __global half *v8,
    __global half *w9, __global const half *g9, __global half *m9, __global half *v9,
    __global half *w10, __global const half *g10, __global half *m10, __global half *v10,
    __global half *w11, __global const half *g11, __global half *m11, __global half *v11,
    __global half *w12, __global const half *g12, __global half *m12, __global half *v12,
    __global half *w13, __global const half *g13, __global half *m13, __global half *v13,
    __global half *w14, __global const half *g14, __global half *m14, __global half *v14,
    __global half *w15, __global const half *g15, __global half *m15, __global half *v15,
    __global half *w16, __global const half *g16, __global half *m16, __global half *v16,
    const float lr, const float b1, const float b2, const float eps,
    const float bc1, const float bc2) {{
    int i = get_global_id(0);
    if (i < n1) {{ adam_one16(w1, g1, m1, v1, i, lr, b1, b2, eps, bc1, bc2); return; }} i -= n1;
    if (i < n2) {{ adam_one16(w2, g2, m2, v2, i, lr, b1, b2, eps, bc1, bc2); return; }} i -= n2;
    if (i < n3) {{ adam_one16(w3, g3, m3, v3, i, lr, b1, b2, eps, bc1, bc2); return; }} i -= n3;
    if (i < n4) {{ adam_one16(w4, g4, m4, v4, i, lr, b1, b2, eps, bc1, bc2); return; }} i -= n4;
    if (i < n5) {{ adam_one16(w5, g5, m5, v5, i, lr, b1, b2, eps, bc1, bc2); return; }} i -= n5;
    if (i < n6) {{ adam_one16(w6, g6, m6, v6, i, lr, b1, b2, eps, bc1, bc2); return; }} i -= n6;
    if (i < n7) {{ adam_one16(w7, g7, m7, v7, i, lr, b1, b2, eps, bc1, bc2); return; }} i -= n7;
    if (i < n8) {{ adam_one16(w8, g8, m8, v8, i, lr, b1, b2, eps, bc1, bc2); return; }} i -= n8;
    if (i < n9) {{ adam_one16(w9, g9, m9, v9, i, lr, b1, b2, eps, bc1, bc2); return; }} i -= n9;
    if (i < n10) {{ adam_one16(w10, g10, m10, v10, i, lr, b1, b2, eps, bc1, bc2); return; }} i -= n10;
    if (i < n11) {{ adam_one16(w11, g11, m11, v11, i, lr, b1, b2, eps, bc1, bc2); return; }} i -= n11;
    if (i < n12) {{ adam_one16(w12, g12, m12, v12, i, lr, b1, b2, eps, bc1, bc2); return; }} i -= n12;
    if (i < n13) {{ adam_one16(w13, g13, m13, v13, i, lr, b1, b2, eps, bc1, bc2); return; }} i -= n13;
    if (i < n14) {{ adam_one16(w14, g14, m14, v14, i, lr, b1, b2, eps, bc1, bc2); return; }} i -= n14;
    if (i < n15) {{ adam_one16(w15, g15, m15, v15, i, lr, b1, b2, eps, bc1, bc2); return; }} i -= n15;
    if (i < n16) adam_one16(w16, g16, m16, v16, i, lr, b1, b2, eps, bc1, bc2);
}}

/* Split-K GEMM：把 K 维切给多个工作组，输出 float 部分和，用于“小输出、大 K”
 * 的权重梯度（如 128×128×N，单个工作组会把整批串行算完）。 */
__kernel __attribute__((reqd_work_group_size(16, 16, 1)))
void sgemm8h_splitk(const int M, const int N, const int K, const int kper,
                    __global const half *AT, __global const half *B,
                    __global float *Cp)
{{
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int tid = ty * 16 + tx;
    const int bx = get_group_id(0), by = get_group_id(1), z = get_group_id(2);
    __local float As[KT][BS + 4];
    __local float Bs[KT][BS + 4];
    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;
    const int ldr = tid >> 4, lc8 = tid & 15;
    int k0 = z * kper, kend = k0 + kper;
    if (kend > K) kend = K;
    for (; k0 < kend; k0 += KT) {{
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
        for (int kk = 0; kk < KT; kk++) {{
            float a[8], b[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) a[i] = As[kk][tx * 8 + i];
            #pragma unroll
            for (int j = 0; j < 8; j++) b[j] = Bs[kk][ty * 8 + j];
            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] += a[i] * b[j];
        }}
        barrier(CLK_LOCAL_MEM_FENCE);
    }}
    __global float *dst = Cp + (size_t)z * M * N;
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) {{
            const int r = by * BS + tx * 8 + i, c2 = bx * BS + ty * 8 + j;
            dst[r * N + c2] = acc[i][j];
        }}
}}

/* 对 Split-K 部分和做归约并写回 half。 */
__kernel void splitk_reduce(const int M, const int N, const int ns,
                            __global const float *Cp, __global half *C)
{{
    const int r = get_global_id(0), c = get_global_id(1);
    if (r >= M || c >= N) return;
    float s = 0.0f;
    for (int z = 0; z < ns; z++) s += Cp[(size_t)z * M * N + r * N + c];
    C[r * N + c] = (half)s;
}}

/* VAE 重参数化：z = mu + sigma * eps，eps 用 (seed,i,d) 哈希生成近似 N(0,1)。
 * sigma=0 时退化为拷贝 mu（推理/重建用）。 */
__kernel void cls_reparam(const int nB, const int nD, const int nDP, const float sigma,
                          const uint seed, __global const half *mu,
                          __global half *z, __global half *zT)
{{
    const int i = get_global_id(0), d = get_global_id(1);
    if (i >= nB || d >= nDP) return;
    half v = (half)0;
    if (d < nD) {{
        const float m = (float)mu[i * nDP + d];
        float e = 0.0f;
        if (sigma > 0.0f) {{
            uint h = (uint)(i) * 1973u + (uint)(d) * 9277u + seed * 26699u + 1u;
            float u = 0.0f;
            for (int k = 0; k < 4; k++) {{
                h = h * 1664525u + 1013904223u;
                u += (float)(h >> 8) * (1.0f / 16777216.0f);
            }}
            e = (u - 2.0f) * 1.7320508f;   /* 均值 0、方差 1 的近似高斯 */
        }}
        v = (half)(m + sigma * e);
    }}
    z[i * nDP + d] = v;
    zT[d * nB + i] = v;
}}

/* KL(N(mu,sigma^2) || N(0,sigma^2)) 对 mu 的梯度：coef*mu 累加到 dmu。 */
__kernel void kl_grad(const int nB, const int nD, const int nDP, const float coef,
                      __global half *dmu, __global const half *mu)
{{
    const int i = get_global_id(0), d = get_global_id(1);
    if (i >= nB || d >= nD) return;
    float g = (float)dmu[i * nDP + d] + coef * (float)mu[i * nDP + d];
    dmu[i * nDP + d] = (half)g;
}}

/* ---- 空间隐变量自编码器 ---- */

/* 取 patch token（跳过 CLS）成连续行矩阵与转置，供逐 token 投影/解码。 */
__kernel void gather_patch_tok(const int B, __global const half *Y,
                               __global half *PTOK, __global half *PTOKT) {{
    const int r = get_global_id(0), d = get_global_id(1);
    if (r >= B * NP || d >= DP) return;
    const int b = r / NP, p = r % NP;
    const half v = Y[(b * T + p + 1) * DP + d];
    PTOK[r * DP + d] = v;
    PTOKT[d * (B * NP) + r] = v;
}}

/* 把隐变量梯度散射回 token 梯度矩阵的 patch 行（CLS 行保持 0）。 */
__kernel void scatter_patch_grad(const int B, __global const half *dPT,
                                 __global half *dY) {{
    const int r = get_global_id(0), d = get_global_id(1);
    if (r >= B * NP || d >= DP) return;
    const int b = r / NP, p = r % NP;
    dY[(b * T + p + 1) * DP + d] = dPT[r * DP + d];
}}

/* 3×3 邻域拼装：每个 token 收集自身及周围 8 个 token 的隐变量（越界补 0）。
 * 解码器据此感知邻域，避免逐 patch 独立解码产生的棋盘格接缝。 */
__kernel void gather_nbr(const int B, __global const half *LAT,
                         __global half *NB, __global half *NBT) {{
    const int r = get_global_id(0), c = get_global_id(1);
    if (r >= B * NP || c >= NLP) return;
    half v = (half)0;
    if (c < 9 * LATD) {{
        const int n = c / LATD, d = c % LATD;
        const int dh = n / 3 - 1, dw = n % 3 - 1;
        const int b = r / NP, p = r % NP;
        const int qh = p / GRID + dh, qw = p % GRID + dw;
        if (qh >= 0 && qh < GRID && qw >= 0 && qw < GRID)
            v = LAT[(b * NP + qh * GRID + qw) * LATP + d];
    }}
    NB[r * NLP + c] = v;
    NBT[c * (B * NP) + r] = v;
}}

/* 邻域拼装反向：把 dNB 按 3×3 邻域累加回 dLAT（按目标位置 gather，无竞争）。 */
__kernel void back_nbr(const int B, __global const half *dNB, __global half *dLAT) {{
    const int r = get_global_id(0), d = get_global_id(1);
    if (r >= B * NP || d >= LATP) return;
    if (d >= LATD) {{ dLAT[r * LATP + d] = (half)0; return; }}
    const int b = r / NP, p = r % NP;
    const int gh = p / GRID, gw = p % GRID;
    float s = 0.0f;
    for (int dh = -1; dh <= 1; dh++) {{
        for (int dw = -1; dw <= 1; dw++) {{
            const int ph = gh - dh, pw = gw - dw;
            if (ph >= 0 && ph < GRID && pw >= 0 && pw < GRID) {{
                const int n = (dh + 1) * 3 + (dw + 1);
                s += (float)dNB[(b * NP + ph * GRID + pw) * NLP + n * LATD + d];
            }}
        }}
    }}
    dLAT[r * LATP + d] = (half)s;
}}

/* 逐 patch 解码结果拼回整图（每张图像素全被覆盖）。 */
__kernel void patch_to_pix(const int B, __global const half *PO,
                           __global half *PIXOUT) {{
    const int r = get_global_id(0), k = get_global_id(1);
    if (r >= B * NP || k >= PD) return;
    const int b = r / NP, p = r % NP;
    const int gh = p / GRID, gw = p % GRID;
    const int ph = k / PT, pw = k % PT;
    const int pix = (gh * PT + ph) * IMG + (gw * PT + pw);
    PIXOUT[b * PIXP + pix] = PO[r * PDP + k];
}}

/* 重叠解码：每个 token 输出 OP×OP 块，以 PT 为步长叠放并取平均。
 * OP=2*PT，相邻块重叠一半，块边界被加权融合，消除方块接缝。 */
__kernel void overlap_gather(const int B, __global const half *PO,
                             __global half *PIXOUT) {{
    const int b = get_global_id(0), y = get_global_id(1), x = get_global_id(2);
    if (b >= B || y >= IMG || x >= IMG) return;
    const int y0 = y / PT, x0 = x / PT;
    float s = 0.0f; int cnt = 0;
    for (int dh = 0; dh < 2; dh++) {{
        const int gh = y0 - dh;
        if (gh < 0 || gh >= GRID) continue;
        const int ly = y - gh * PT;
        if (ly < 0 || ly >= OP) continue;
        for (int dw = 0; dw < 2; dw++) {{
            const int gw = x0 - dw;
            if (gw < 0 || gw >= GRID) continue;
            const int lx = x - gw * PT;
            if (lx < 0 || lx >= OP) continue;
            s += (float)PO[(b * NP + gh * GRID + gw) * PDP + ly * OP + lx];
            cnt++;
        }}
    }}
    PIXOUT[b * PIXP + y * IMG + x] = (half)(cnt ? s / cnt : 0.0f);
}}

/* 重叠解码反向：整图梯度按覆盖次数平均，回填每个 token 的 OP×OP 块。 */
__kernel void overlap_back(const int B, __global const half *dPIX,
                           __global half *dPO, __global half *dPOT) {{
    const int t = get_global_id(0), l = get_global_id(1);
    if (t >= B * NP || l >= PDP) return;
    float g = 0.0f;
    if (l < OP * OP) {{
        const int ly = l / OP, lx = l % OP;
        const int b = t / NP, p = t % NP;
        const int gh = p / GRID, gw = p % GRID;
        const int y = gh * PT + ly, x = gw * PT + lx;
        if (y < IMG && x < IMG) {{
            const int cy = 1 + (y >= PT ? 1 : 0);
            const int cx = 1 + (x >= PT ? 1 : 0);
            g = (float)dPIX[b * PIXP + y * IMG + x] / (float)(cy * cx);
        }}
    }}
    dPO[t * PDP + l] = (half)g;
    dPOT[l * (B * NP) + t] = (half)g;
}}

/* 逐 patch MSE 与梯度；loss 每个 patch 行累加一次，按 batch 样本求和。 */
__kernel void mse_grad_patch(const int MP, __global const half *po,
                             __global const half *tgt, __global half *d,
                             __global half *dT, __global float *loss) {{
    const int r = get_global_id(0), c = get_global_id(1);
    if (r >= MP || c >= PDP) return;
    float g = 0.0f;
    if (c < PD) {{
        float e = (float)po[r * PDP + c] - (float)tgt[r * PD + c];
        g = 2.0f * e / (float)(MP * PD);
    }}
    d[r * PDP + c] = (half)g;
    dT[c * MP + r] = (half)g;
    if (c == 0) {{
        float s = 0.0f;
        for (int k = 0; k < PD; k++) {{
            float e = (float)po[r * PDP + k] - (float)tgt[r * PD + k];
            s += e * e;
        }}
        loss[r] += s / (float)PD;
    }}
}}

/* 打包编码结果：MP×LATP -> (B·NP)×LATD，float 输出。 */
__kernel void pack_latent(const int MP, __global const half *LAT,
                          __global float *out) {{
    const int r = get_global_id(0), d = get_global_id(1);
    if (r >= MP || d >= LATD) return;
    out[r * LATD + d] = (float)LAT[r * LATP + d];
}}
"""
    return src
