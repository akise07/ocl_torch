/* 全量 fp16 内核：权重、偏置、梯度、Adam 状态全部 half；
 * GEMM 与归约内部用 float 累加，标量超参数与损失用 float。 */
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

/* 16x16 分块：fp32 矩阵 R×C 转置并转 half，输出 C×R。 */
__kernel void f2h_t(const int R, const int C, __global const float *src, __global half *dst) {
    __local half tile[16][17];
    const int lx = get_local_id(0), ly = get_local_id(1);
    const int x = get_group_id(0) * 16 + lx;
    const int y = get_group_id(1) * 16 + ly;
    if (x < C && y < R) tile[ly][lx] = (half)src[y * C + x];
    barrier(CLK_LOCAL_MEM_FENCE);
    const int x2 = get_group_id(1) * 16 + lx;
    const int y2 = get_group_id(0) * 16 + ly;
    if (x2 < R && y2 < C) dst[y2 * R + x2] = tile[lx][ly];
}

/* GEMM：AT(K×M, half) × B(K×N, half) -> C(M×N, half)，8×8 微内核、float 累加。 */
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

/* 同上，输出 float（用于 dW1/dW2，避免小梯度在 half 下损失精度）。 */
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

__kernel void bias_relu_t_h(const int M, const int N, __global const half *Z,
                            __global const half *b, __global half *A, __global half *AT) {
    const int i = get_global_id(0), j = get_global_id(1);
    if (i >= M || j >= N) return;
    float v = (float)Z[i * N + j] + (float)b[j];
    v = fmax(v, 0.0f);
    const half h = (half)v;
    A[i * N + j] = h;
    AT[j * M + i] = h;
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

__kernel void relu_bwd_h(const int n, __global const half *dA, __global const half *A,
                         __global half *dZ) {
    const int i = get_global_id(0);
    if (i < n) dZ[i] = (A[i] > (half)0.0f) ? dA[i] : (half)0.0f;
}

__kernel void colsum2_h(const int M, const int N1, __global const half *X1, __global half *o1,
                        const int N2, __global const half *X2, __global half *o2) {
    const int lid = get_local_id(0);
    const int tx = lid & 31, ty = lid >> 5;
    const int g = get_group_id(0);
    const int n1g = (N1 + 31) >> 5;
    __local float part[8][32];
    __global const half *X;
    __global half *out;
    int N, base;
    if (g < n1g) { X = X1; out = o1; N = N1; base = g << 5; }
    else { X = X2; out = o2; N = N2; base = (g - n1g) << 5; }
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

/* 全 fp16 Adam：w/g/m 为 half，v 以 sqrt(v) 存 half（扩大可表示动态范围），
 * 更新量内部 float 计算后写回 half。 */
inline void adam_one(__global half *w, __global const half *g, __global half *m,
                     __global half *v, const int i, const float lr, const float b1,
                     const float b2, const float eps, const float bc1, const float bc2) {
    const float gi = (float)g[i];
    const float mi = b1 * (float)m[i] + (1.0f - b1) * gi;
    const float hh = (float)v[i];
    const float vnew = b2 * hh * hh + (1.0f - b2) * gi * gi;
    const float hnew = sqrt(vnew);
    m[i] = (half)mi;
    v[i] = (half)hnew;
    w[i] = (half)((float)w[i] - lr * (mi / bc1) / (hnew / sqrt(bc2) + eps));
}

__kernel void adam4(const int n1, const int n2, const int n3, const int n4,
                    __global half *w1, __global const half *g1, __global half *m1, __global half *v1,
                    __global half *w2, __global const half *g2, __global half *m2, __global half *v2,
                    __global half *w3, __global const half *g3, __global half *m3, __global half *v3,
                    __global half *w4, __global const half *g4, __global half *m4, __global half *v4,
                    const float lr, const float b1, const float b2, const float eps,
                    const float bc1, const float bc2) {
    int i = get_global_id(0);
    if (i < n1) { adam_one(w1, g1, m1, v1, i, lr, b1, b2, eps, bc1, bc2); return; }
    i -= n1;
    if (i < n2) { adam_one(w2, g2, m2, v2, i, lr, b1, b2, eps, bc1, bc2); return; }
    i -= n2;
    if (i < n3) { adam_one(w3, g3, m3, v3, i, lr, b1, b2, eps, bc1, bc2); return; }
    i -= n3;
    if (i < n4) adam_one(w4, g4, m4, v4, i, lr, b1, b2, eps, bc1, bc2);
}

__kernel void argmax10_h(const int M, const int N, const int NC, __global const half *Z,
                         __global const half *b, __global int *pred) {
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

/* ================= VAE 内核 ================= */
/* 维度约定：DP 为潜变量填充宽度（128），D 为真实潜维（64），Q=2*D 存放 mu||logvar。 */

/* Box-Muller 正态采样，返回 N(0,1) 的一个样本。 */
inline float vae_gauss(const int i, const int j, const uint seed) {
    uint s = (uint)(i * 1973 + j * 9277 + (int)seed * 26699 + 12345);
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    float u1 = (float)(s & 0xFFFFFFu) * (1.0f / 16777216.0f);
    if (u1 < 1e-7f) u1 = 1e-7f;
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    float u2 = (float)(s & 0xFFFFFFu) * (1.0f / 16777216.0f);
    return sqrt(-2.0f * log(u1)) * cos(6.28318530718f * u2);
}

/* 采样 z = mu + eps*exp(0.5*logvar)，写 ZH(B×DP，前 D 有效其余置零) 与 ZTH(DP×B)，累加每样本 KL。 */
__kernel void vae_kl_sample(const int B, const int D, const int DP, const int Q, const int CH,
                            const float beta, __global const half *QH,
                            __global half *ZH, __global half *ZTH,
                            __global half *EPS, __global float *loss, const uint seed) {
    const int i = get_global_id(0);
    if (i >= B) return;
    float kl = 0.0f;
    for (int j = 0; j < DP; j++) {
        float z = 0.0f, ep = 0.0f;
        if (j < D) {
            const float mu = (float)QH[i * Q + j];
            const float lv = (float)QH[i * Q + D + j];
            const float sd = exp(0.5f * lv);
            ep = vae_gauss(i, j, seed);
            z = mu + ep * sd;
            /* KL(N(mu, exp(lv)) || N(0,1)) = 0.5*(mu^2 + exp(lv) - 1 - lv) */
            kl += beta * 0.5f * (mu * mu + exp(lv) - 1.0f - lv);
        }
        ZH[i * DP + j] = (half)z;
        ZTH[j * B + i] = (half)z;
        EPS[i * DP + j] = (half)ep;
    }
    loss[i * CH] += kl;
}

/* 解码器输出 logits -> sigmoid；列交错并行（步长 CH，合并且访存），前 NC 列算 BCE 梯度。 */
#define VAE_CHUNK 32
__kernel void vae_sigmoid_bce(const int B, const int N, const int NC, const int CH,
                              __global const half *LOGIT, __global const half *b,
                              __global const half *XH, __global half *XHAT,
                              __global half *dLogit, __global float *loss) {
    const int ch = get_global_id(0), i = get_global_id(1);
    if (i >= B || ch >= CH) return;
    const float invB = 1.0f / (float)B;
    float bce = 0.0f;
    for (int j = ch; j < N; j += CH) {
        float p = 0.0f, g = 0.0f;
        if (j < NC) {
            const float z = (float)LOGIT[i * N + j] + (float)b[j];
            p = 1.0f / (1.0f + exp(-z));
            const float x = (float)XH[i * N + j];
            bce += -(x * log(p + 1e-7f) + (1.0f - x) * log(1.0f - p + 1e-7f));
            g = (p - x) * invB;
        }
        XHAT[i * N + j] = (half)p;
        dLogit[i * N + j] = (half)g;
    }
    loss[i * CH + ch] += bce;
}

/* 仅前向 sigmoid 输出（用于重建/生成），T 为温度：T>1 提高对比、更锐利。 */
__kernel void vae_sigmoid_out(const int B, const int N, const int NC, const float T,
                              __global const half *LOGIT, __global const half *b,
                              __global half *XHAT) {
    const int i = get_global_id(0), j = get_global_id(1);
    if (i >= B || j >= N) return;
    float p = 0.0f;
    if (j < NC) {
        const float z = (float)LOGIT[i * N + j] + (float)b[j];
        p = 1.0f / (1.0f + exp(-T * z));
    }
    XHAT[i * N + j] = (half)p;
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

/* KL 反向：dz -> dmu/dlogvar，写 DQH(B×Q) 与 DQTH(Q×B)。 */
__kernel void vae_kl_bwd(const int B, const int D, const int LATP, const int QP,
                         const float invB, const float beta, __global const half *QH,
                         __global const half *dZH, __global const half *EPS,
                         __global half *DQH, __global half *DQTH) {
    const int i = get_global_id(0);
    if (i >= B) return;
    for (int j = 0; j < QP; j++) {
        float v = 0.0f;
        if (j < D) {
            const float mu = (float)QH[i * QP + j];
            const float dz = (float)dZH[i * LATP + j];
            v = dz + beta * mu * invB;
        } else if (j < 2 * D) {
            const int k = j - D;
            const float lv = (float)QH[i * QP + D + k];
            const float dz = (float)dZH[i * LATP + k];
            const float ep = (float)EPS[i * LATP + k];
            /* z = mu + eps*exp(lv/2)：dz 项为 dz*eps/2*exp(lv/2)；KL 项为 beta*0.5*(exp(lv)-1)/B */
            v = 0.5f * dz * ep * exp(0.5f * lv) + beta * 0.5f * (exp(lv) - 1.0f) * invB;
        }
        DQH[i * QP + j] = (half)v;
        DQTH[j * B + i] = (half)v;
    }
}

/* relu 反向，同时写出行矩阵与转置矩阵。 */
__kernel void relu_bwd_t(const int B, const int H,
                         __global const half *dA, __global const half *A,
                         __global half *dZ, __global half *dZT) {
    const int i = get_global_id(0), j = get_global_id(1);
    if (i >= B || j >= H) return;
    const half v = (A[i * H + j] > (half)0.0f) ? dA[i * H + j] : (half)0.0f;
    dZ[i * H + j] = v;
    dZT[j * B + i] = v;
}

/* 重建：mu -> z（确定性，DP 填充置零）。 */
__kernel void vae_mu_z(const int B, const int D, const int DP, const int Q,
                       __global const half *QH, __global half *ZH, __global half *ZTH) {
    const int i = get_global_id(0);
    if (i >= B) return;
    for (int j = 0; j < DP; j++) {
        const half v = (j < D) ? QH[i * Q + j] : (half)0.0f;
        ZH[i * DP + j] = v;
        ZTH[j * B + i] = v;
    }
}

/* 生成：标准正态 z -> ZH/ZTH。 */
__kernel void vae_rand_z(const int B, const int D, const int DP,
                         __global half *ZH, __global half *ZTH, const uint seed) {
    const int i = get_global_id(0);
    if (i >= B) return;
    for (int j = 0; j < DP; j++) {
        float z = 0.0f;
        if (j < D) z = vae_gauss(i, j, seed);
        ZH[i * DP + j] = (half)z;
        ZTH[j * B + i] = (half)z;
    }
}

/* 一次更新 8 组参数：W1,b1,Wq,bq,W2,b2,W3,b3。 */
__kernel void adam8(const int n1, const int n2, const int n3, const int n4,
                    const int n5, const int n6, const int n7, const int n8,
                    __global half *w1, __global const half *g1, __global half *m1, __global half *v1,
                    __global half *w2, __global const half *g2, __global half *m2, __global half *v2,
                    __global half *w3, __global const half *g3, __global half *m3, __global half *v3,
                    __global half *w4, __global const half *g4, __global half *m4, __global half *v4,
                    __global half *w5, __global const half *g5, __global half *m5, __global half *v5,
                    __global half *w6, __global const half *g6, __global half *m6, __global half *v6,
                    __global half *w7, __global const half *g7, __global half *m7, __global half *v7,
                    __global half *w8, __global const half *g8, __global half *m8, __global half *v8,
                    const float lr, const float b1, const float b2, const float eps,
                    const float bc1, const float bc2) {
    int i = get_global_id(0);
    if (i < n1) { adam_one(w1, g1, m1, v1, i, lr, b1, b2, eps, bc1, bc2); return; }
    i -= n1;
    if (i < n2) { adam_one(w2, g2, m2, v2, i, lr, b1, b2, eps, bc1, bc2); return; }
    i -= n2;
    if (i < n3) { adam_one(w3, g3, m3, v3, i, lr, b1, b2, eps, bc1, bc2); return; }
    i -= n3;
    if (i < n4) { adam_one(w4, g4, m4, v4, i, lr, b1, b2, eps, bc1, bc2); return; }
    i -= n4;
    if (i < n5) { adam_one(w5, g5, m5, v5, i, lr, b1, b2, eps, bc1, bc2); return; }
    i -= n5;
    if (i < n6) { adam_one(w6, g6, m6, v6, i, lr, b1, b2, eps, bc1, bc2); return; }
    i -= n6;
    if (i < n7) { adam_one(w7, g7, m7, v7, i, lr, b1, b2, eps, bc1, bc2); return; }
    i -= n7;
    if (i < n8) adam_one(w8, g8, m8, v8, i, lr, b1, b2, eps, bc1, bc2);
}
