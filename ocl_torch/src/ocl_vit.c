/* 通用 ViT OpenCL 宿主。
 *
 * 结构与 ocl_mlp/ocl_vae/ocl_net 一致：C 宿主 + 运行时生成的 OpenCL 源码。
 * 支持任意 img/patch/dim/heads/depth/mlp/classes，但要求 batch 为 128 的倍数、
 * dim<=128、mlp 为 128 的倍数（便于复用 128x128 GEMM 微内核）。
 */
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

typedef int32_t cl_int; typedef uint32_t cl_uint; typedef uint64_t cl_ulong;
typedef void* cl_platform_id; typedef void* cl_device_id; typedef void* cl_context;
typedef void* cl_command_queue; typedef void* cl_program; typedef void* cl_kernel; typedef void* cl_mem;
typedef intptr_t cl_context_properties;
#define CL_API_CALL __stdcall
#define CL_DEVICE_TYPE_GPU 4
#define CL_MEM_READ_WRITE (1u << 0)
#define CL_TRUE 1
#define CL_PROGRAM_BUILD_LOG 0x1183

typedef cl_int (CL_API_CALL *FN_GetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
typedef cl_int (CL_API_CALL *FN_GetDeviceIDs)(cl_platform_id, cl_uint, cl_uint, cl_device_id*, cl_uint*);
typedef cl_context (CL_API_CALL *FN_CreateContext)(const cl_context_properties*, cl_uint, const cl_device_id*, void*, void*, cl_int*);
typedef cl_command_queue (CL_API_CALL *FN_CreateCommandQueue)(cl_context, cl_device_id, cl_uint, cl_int*);
typedef cl_program (CL_API_CALL *FN_CreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
typedef cl_int (CL_API_CALL *FN_BuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
typedef cl_int (CL_API_CALL *FN_GetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*);
typedef cl_kernel (CL_API_CALL *FN_CreateKernel)(cl_program, const char*, cl_int*);
typedef cl_int (CL_API_CALL *FN_SetKernelArg)(cl_kernel, cl_uint, size_t, const void*);
typedef cl_mem (CL_API_CALL *FN_CreateBuffer)(cl_context, cl_uint, cl_ulong, void*, cl_int*);
typedef cl_int (CL_API_CALL *FN_EnqueueFillBuffer)(cl_command_queue, cl_mem, const void*, size_t, size_t, size_t, cl_uint, const void*, void*);
typedef cl_int (CL_API_CALL *FN_EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const void*, void*);
typedef cl_int (CL_API_CALL *FN_EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint, const void*, void*);
typedef cl_int (CL_API_CALL *FN_EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint, const void*, void*);
typedef cl_int (CL_API_CALL *FN_Finish)(cl_command_queue);

static FN_GetPlatformIDs pGetPlatformIDs; static FN_GetDeviceIDs pGetDeviceIDs;
static FN_CreateContext pCreateContext; static FN_CreateCommandQueue pCreateCommandQueue;
static FN_CreateProgramWithSource pCreateProgramWithSource; static FN_BuildProgram pBuildProgram;
static FN_GetProgramBuildInfo pGetProgramBuildInfo; static FN_CreateKernel pCreateKernel;
static FN_SetKernelArg pSetKernelArg; static FN_CreateBuffer pCreateBuffer;
static FN_EnqueueFillBuffer pEnqueueFillBuffer; static FN_EnqueueNDRangeKernel pEnqueueNDRangeKernel;
static FN_EnqueueReadBuffer pEnqueueReadBuffer; static FN_EnqueueWriteBuffer pEnqueueWriteBuffer;
static FN_Finish pFinish;

static int load_cl(void) {
    HMODULE h = GetModuleHandleA("OpenCL.dll");
    if (!h) h = LoadLibraryA("OpenCL.dll");
    if (!h) return -1;
#define GET(n) *(void**)&p##n = (void*)GetProcAddress(h, "cl" #n); if (!p##n) return -2;
    GET(GetPlatformIDs) GET(GetDeviceIDs) GET(CreateContext) GET(CreateCommandQueue)
    GET(CreateProgramWithSource) GET(BuildProgram) GET(GetProgramBuildInfo) GET(CreateKernel)
    GET(SetKernelArg) GET(CreateBuffer) GET(EnqueueFillBuffer) GET(EnqueueNDRangeKernel)
    GET(EnqueueReadBuffer) GET(EnqueueWriteBuffer) GET(Finish)
#undef GET
    return 0;
}

#define HALF 2
/* VAE 隐空间：重参数噪声标准差与 KL 权重（β-VAE，固定方差）。 */
#define VAE_SIGMA 0.5f
#define VAE_BETA 3e-5f
/* 空间隐变量：每个 8×8 patch token 投影到 LATD 维（GEMM 要求 N 对齐 128）。
 * 解码每个 token 输出 OP×OP 的块，以 8 为步长重叠叠放并平均。 */
#define AE_LAT 16
#define AE_OP 16

typedef struct {
    int B, IMG, P, G, NP, PD, T, D, DP, H, DH, MLP, NC, NCP;
} CFG;

typedef struct {
    /* 线性层：0 Wq 1 Wk 2 Wv 3 Wo 4 W1 5 W2（fp16 主权重/梯度/Adam） */
    cl_mem W[6], b[6], WTH[6], dW[6], db[6], mW[6], vW[6], mb[6], vb[6];
    int rows[6], cols[6], bn[6];
    /* LayerNorm: 0 ln1g 1 ln1b 2 ln2g 3 ln2b */
    cl_mem ln[4], dln[4], mln[4], vln[4];
    /* 前向缓存 */
    cl_mem X1, X2, H1, H1T, Q, K, V, P, O, OT, H2, H2T, Z1, A, G, GT;
    cl_mem mean1, rstd1, mean2, rstd2;
} Block;

typedef struct {
    cl_context ctx; cl_command_queue q;
    CFG c;
    cl_kernel k_f2h, k_h2f, k_split, k_make_ht, k_gemm, k_gemm_f;
    cl_kernel k_patch, k_assemble, k_pos_cls, k_lnf, k_lnb, k_lnpg;
    cl_kernel k_attnf, k_attnb, k_res, k_add, k_gelu, k_gelub, k_cls, k_scls, k_logits;
    cl_kernel k_epg, k_pwg;
    cl_kernel k_gpix, k_mse, k_geluN, k_gelubN;
    /* 自编码器模式 */
    int mode, PIX, PIXP, HD, LATD, LATP, NLP, PDP;
    cl_mem Wd1, bd1, Wd2, bd2, Wd1TH, Wd2TH;
    cl_mem dWd1, dbd1, dWd2, dbd2, mWd1, vWd1, mbd1, vbd1, mWd2, vWd2, mbd2, vbd2;
    cl_mem Wlat, blat, WlatTH, dWlat, dblat, mWlat, vWlat, mblat, vblat;
    cl_mem Zd1, Ad, Gd, GdT, dAd, dAdT, dGd, dHdT, dPix, dPixT, pixOut, xb, pixF;
    cl_mem LAT, LATT, dLAT, dLATT, PT, PTT, dPT, dPatch, dPatchT, patchOut;
    cl_mem NB, NBT, dNB;
    cl_kernel k_colsum, k_softmax, k_argmax, k_adam, k_glab, k_adam16, k_splitk, k_skreduce;
    cl_kernel k_reparam, k_klgrad;
    cl_kernel k_gptpat, k_scatpat, k_patpix, k_msepat, k_packlat, k_gnbr, k_bnbr, k_ovg, k_ovb;
    Block *L;
    int depth;
    /* patch / 位置 */
    cl_mem We, be, WeTH, dWe, dbe, mWe, vWe, mbe, vbe;
    cl_mem cls, pos, dcls, dpos, mcls, vcls, mpos, vpos;
    /* head */
    cl_mem Wh, bh, WhTH, dWh, dbh, mWh, vWh, mbh, vbh;
    /* final LN */
    cl_mem lng, lnb, dlng, dlnb, mlng, vlnb, mlng2, vlnb2;
    cl_mem meanF, rstdF;
    /* 数据 */
    cl_mem XALL, YALL, IDX, XDIR, IDX0, Y, PRED, LOSS;
    int ds_n, loss_n;
    /* token 级缓存 */
    cl_mem X0, X0T, Xpatch, XpatchT, emb, Yf, YfT, CLS, CLST;
    /* VAE 重参数后的隐向量 */
    cl_mem ZC, ZCT;
    float vae_sigma;   /* 训练时重参数噪声标准差；0 表示确定性 */
    float vae_coef;    /* KL 梯度系数 = beta / sigma^2 */
    uint32_t vae_seed;
    cl_mem Zc, dZc, dZcT, dCLS, dCLST, dYf, gBT;
    /* 反向临时 */
    cl_mem gA, gB, gC, gD, gT, gO, gMLP, gMLP2, gMLP2T;
    cl_mem dQ, dK, dV, dQT, dKT, dVT, dEmb;
    cl_mem Ztmp, Ztmp2, LOGITS, LOSSbuf;
    /* Split-K 部分和缓冲 */
    cl_mem sk_buf;
    int sk_cap;   /* 可容纳的 float 元素数 */
    /* Adam 批量收集（减少 kernel 启动） */
    cl_mem ag_w[512], ag_g[512], ag_m[512], ag_v[512];
    int ag_n[512], nag;
} VIT;

static cl_mem buf(VIT* o, size_t bytes, int zero) {
    cl_int e; cl_mem m = pCreateBuffer(o->ctx, CL_MEM_READ_WRITE, (cl_ulong)bytes, NULL, &e);
    if (e != 0) return NULL;
    if (zero) { unsigned char z = 0; pEnqueueFillBuffer(o->q, m, &z, 1, 0, bytes, 0, NULL, NULL); }
    return m;
}
static void set_mem(cl_kernel k, cl_uint i, cl_mem m) { pSetKernelArg(k, i, sizeof(cl_mem), &m); }
static void set_i(cl_kernel k, cl_uint i, int v) { cl_int x = v; pSetKernelArg(k, i, sizeof(cl_int), &x); }
static void set_f(cl_kernel k, cl_uint i, float v) { pSetKernelArg(k, i, sizeof(float), &v); }

static void gemm(VIT* o, cl_mem AT, cl_mem B, cl_mem C, int M, int N, int K) {
    set_i(o->k_gemm, 0, M); set_i(o->k_gemm, 1, N); set_i(o->k_gemm, 2, K);
    set_mem(o->k_gemm, 3, AT); set_mem(o->k_gemm, 4, B); set_mem(o->k_gemm, 5, C);
    size_t g[2] = {(size_t)(N / 128 * 16), (size_t)(M / 128 * 16)}, l[2] = {16, 16};
    pEnqueueNDRangeKernel(o->q, o->k_gemm, 2, NULL, g, l, 0, NULL, NULL);
}
static void gemm_f(VIT* o, cl_mem AT, cl_mem B, cl_mem C, int M, int N, int K) {
    set_i(o->k_gemm_f, 0, M); set_i(o->k_gemm_f, 1, N); set_i(o->k_gemm_f, 2, K);
    set_mem(o->k_gemm_f, 3, AT); set_mem(o->k_gemm_f, 4, B); set_mem(o->k_gemm_f, 5, C);
    size_t g[2] = {(size_t)(N / 128 * 16), (size_t)(M / 128 * 16)}, l[2] = {16, 16};
    pEnqueueNDRangeKernel(o->q, o->k_gemm_f, 2, NULL, g, l, 0, NULL, NULL);
}
static void make_ht(VIT* o, cl_mem src, cl_mem dstT, int rows, int cols) {
    set_i(o->k_make_ht, 0, rows); set_i(o->k_make_ht, 1, cols);
    set_mem(o->k_make_ht, 2, src); set_mem(o->k_make_ht, 3, dstT);
    size_t g[2] = {(size_t)rows, (size_t)cols};
    pEnqueueNDRangeKernel(o->q, o->k_make_ht, 2, NULL, g, NULL, 0, NULL, NULL);
}
static void h2f_copy(VIT* o, cl_mem src, cl_mem dst, int n) {
    set_i(o->k_h2f, 0, n); set_mem(o->k_h2f, 1, src); set_mem(o->k_h2f, 2, dst);
    size_t g = (size_t)((n + 255) / 256 * 256);
    pEnqueueNDRangeKernel(o->q, o->k_h2f, 1, NULL, &g, NULL, 0, NULL, NULL);
}
static void colsum(VIT* o, int M, int N, cl_mem X, cl_mem out) {    set_i(o->k_colsum, 0, M); set_i(o->k_colsum, 1, N);
    set_mem(o->k_colsum, 2, X); set_mem(o->k_colsum, 3, out);
    size_t g = (size_t)(N / 32) * 256, l = 256;
    pEnqueueNDRangeKernel(o->q, o->k_colsum, 1, NULL, &g, &l, 0, NULL, NULL);
}
static void cast_w(VIT* o, cl_mem W, cl_mem WTH, int rows, int cols) {
    /* 主权重已是 half，只需生成 half 转置副本。 */
    make_ht(o, W, WTH, rows, cols);
}
static void adam(VIT* o, cl_mem w, cl_mem g, cl_mem m, cl_mem v, int n,
                 float lr, float bc1, float bc2) {
    set_i(o->k_adam, 0, n); set_mem(o->k_adam, 1, w); set_mem(o->k_adam, 2, g);
    set_mem(o->k_adam, 3, m); set_mem(o->k_adam, 4, v);
    set_f(o->k_adam, 5, lr); set_f(o->k_adam, 6, 0.9f); set_f(o->k_adam, 7, 0.999f);
    set_f(o->k_adam, 8, 1e-6f); set_f(o->k_adam, 9, bc1); set_f(o->k_adam, 10, bc2);
    size_t gsz = (size_t)((n + 255) / 256 * 256);
    pEnqueueNDRangeKernel(o->q, o->k_adam, 1, NULL, &gsz, NULL, 0, NULL, NULL);
}

/* 权重梯度专用：小输出、大 K 时按 K 切分到多个工作组。 */
static void gemm_splitk(VIT* o, cl_mem AT, cl_mem B, cl_mem C, int M, int N, int K) {
    if (K < 256 || M > 256 || N > 256 || (M % 128) || (N % 128)) {
        gemm(o, AT, B, C, M, N, K);
        return;
    }
    int kp = 128;
    int ns = (K + kp - 1) / kp;
    int cap = o->sk_cap / (M * N);
    if (cap < 1) cap = 1;
    if (ns > cap) {
        kp = ((K + cap - 1) / cap + 15) / 16 * 16;
        ns = (K + kp - 1) / kp;
    }
    set_i(o->k_splitk, 0, M); set_i(o->k_splitk, 1, N);
    set_i(o->k_splitk, 2, K); set_i(o->k_splitk, 3, kp);
    set_mem(o->k_splitk, 4, AT); set_mem(o->k_splitk, 5, B); set_mem(o->k_splitk, 6, o->sk_buf);
    size_t g[3] = {(size_t)(N / 128 * 16), (size_t)(M / 128 * 16), (size_t)ns};
    size_t l[3] = {16, 16, 1};
    pEnqueueNDRangeKernel(o->q, o->k_splitk, 3, NULL, g, l, 0, NULL, NULL);
    set_i(o->k_skreduce, 0, M); set_i(o->k_skreduce, 1, N); set_i(o->k_skreduce, 2, ns);
    set_mem(o->k_skreduce, 3, o->sk_buf); set_mem(o->k_skreduce, 4, C);
    size_t g2[2] = {(size_t)M, (size_t)N};
    pEnqueueNDRangeKernel(o->q, o->k_skreduce, 2, NULL, g2, NULL, 0, NULL, NULL);
}

/* 收集一组参数，最后用 adam16 批量更新。 */
static void push_adam(VIT* o, cl_mem w, cl_mem g, cl_mem m, cl_mem v, int n,
                      float lr, float bc1, float bc2) {
    (void)lr; (void)bc1; (void)bc2;
    if (o->nag >= 512) return;
    int k = o->nag++;
    o->ag_w[k] = w; o->ag_g[k] = g; o->ag_m[k] = m; o->ag_v[k] = v; o->ag_n[k] = n;
}

static void flush_adam(VIT* o, float lr, float bc1, float bc2) {
    for (int base = 0; base < o->nag; base += 16) {
        int cnt = o->nag - base;
        if (cnt > 16) cnt = 16;
        long total = 0;
        for (int i = 0; i < 16; i++) {
            int k = base + i;
            int n = (i < cnt) ? o->ag_n[k] : 0;
            set_i(o->k_adam16, (cl_uint)i, n);
            total += n;
        }
        cl_uint a = 16;
        for (int i = 0; i < 16; i++) {
            int k = base + (i < cnt ? i : 0);
            set_mem(o->k_adam16, a++, o->ag_w[k]);
            set_mem(o->k_adam16, a++, o->ag_g[k]);
            set_mem(o->k_adam16, a++, o->ag_m[k]);
            set_mem(o->k_adam16, a++, o->ag_v[k]);
        }
        set_f(o->k_adam16, a++, lr); set_f(o->k_adam16, a++, 0.9f); set_f(o->k_adam16, a++, 0.999f);
        set_f(o->k_adam16, a++, 1e-6f); set_f(o->k_adam16, a++, bc1); set_f(o->k_adam16, a++, bc2);
        if (total <= 0) continue;
        size_t gsz = (size_t)((total + 255) / 256 * 256);
        pEnqueueNDRangeKernel(o->q, o->k_adam16, 1, NULL, &gsz, NULL, 0, NULL, NULL);
    }
    o->nag = 0;
}
static void ln_fwd(VIT* o, int rows, cl_mem X, cl_mem g, cl_mem b, cl_mem mean,
                   cl_mem rstd, cl_mem Y, cl_mem YT) {
    set_i(o->k_lnf, 0, rows); set_mem(o->k_lnf, 1, X); set_mem(o->k_lnf, 2, g);
    set_mem(o->k_lnf, 3, b); set_mem(o->k_lnf, 4, mean); set_mem(o->k_lnf, 5, rstd);
    set_mem(o->k_lnf, 6, Y); set_mem(o->k_lnf, 7, YT);
    size_t gl = (size_t)rows * 128, l = 128;
    pEnqueueNDRangeKernel(o->q, o->k_lnf, 1, NULL, &gl, &l, 0, NULL, NULL);
}
static void ln_bwd(VIT* o, int rows, cl_mem dY, cl_mem X, cl_mem g, cl_mem mean,
                   cl_mem rstd, cl_mem dX, cl_mem dXT) {
    set_i(o->k_lnb, 0, rows); set_mem(o->k_lnb, 1, dY); set_mem(o->k_lnb, 2, X);
    set_mem(o->k_lnb, 3, g); set_mem(o->k_lnb, 4, mean); set_mem(o->k_lnb, 5, rstd);
    set_mem(o->k_lnb, 6, dX); set_mem(o->k_lnb, 7, dXT);
    size_t gl = (size_t)rows * 128, l = 128;
    pEnqueueNDRangeKernel(o->q, o->k_lnb, 1, NULL, &gl, &l, 0, NULL, NULL);
}
static void ln_param_grad(VIT* o, int rows, cl_mem dY, cl_mem X, cl_mem mean,
                          cl_mem rstd, cl_mem dG, cl_mem dB) {
    set_i(o->k_lnpg, 0, rows); set_mem(o->k_lnpg, 1, dY); set_mem(o->k_lnpg, 2, X);
    set_mem(o->k_lnpg, 3, mean); set_mem(o->k_lnpg, 4, rstd);
    set_mem(o->k_lnpg, 5, dG); set_mem(o->k_lnpg, 6, dB);
    size_t gl = (size_t)o->c.D * 128, l = 128;
    pEnqueueNDRangeKernel(o->q, o->k_lnpg, 1, NULL, &gl, &l, 0, NULL, NULL);
}
static void residual(VIT* o, int rows, cl_mem Z, cl_mem b, cl_mem X0, cl_mem X1) {
    set_i(o->k_res, 0, rows); set_mem(o->k_res, 1, Z); set_mem(o->k_res, 2, b);
    set_mem(o->k_res, 3, X0); set_mem(o->k_res, 4, X1);
    size_t g[2] = {(size_t)rows, (size_t)o->c.DP};
    pEnqueueNDRangeKernel(o->q, o->k_res, 2, NULL, g, NULL, 0, NULL, NULL);
}
static void add_h(VIT* o, cl_mem a, cl_mem b, cl_mem c, int n) {
    set_i(o->k_add, 0, n); set_mem(o->k_add, 1, a); set_mem(o->k_add, 2, b); set_mem(o->k_add, 3, c);
    size_t g = (size_t)((n + 255) / 256 * 256);
    pEnqueueNDRangeKernel(o->q, o->k_add, 1, NULL, &g, NULL, 0, NULL, NULL);
}

/* 一次 patch gather + embedding，src 为图像源（数据集或直接输入）。 */
static void patch_forward(VIT* o, cl_mem src, cl_mem idx, int n) {
    CFG* c = &o->c;
    const int M = n * c->NP;
    set_i(o->k_patch, 0, n); set_mem(o->k_patch, 1, idx); set_mem(o->k_patch, 2, src);
    set_mem(o->k_patch, 3, o->Xpatch); set_mem(o->k_patch, 4, o->XpatchT);
    size_t g[2] = {(size_t)M, (size_t)c->PD};
    pEnqueueNDRangeKernel(o->q, o->k_patch, 2, NULL, g, NULL, 0, NULL, NULL);
    gemm(o, o->XpatchT, o->We, o->emb, M, c->DP, c->PD);
}

static void forward(VIT* o, int n) {
    CFG* c = &o->c;
    const int M = n * c->T;
    set_i(o->k_assemble, 0, n); set_mem(o->k_assemble, 1, o->emb); set_mem(o->k_assemble, 2, o->cls);
    set_mem(o->k_assemble, 3, o->pos); set_mem(o->k_assemble, 4, o->be);
    set_mem(o->k_assemble, 5, o->X0); set_mem(o->k_assemble, 6, o->X0T);
    size_t ga[2] = {(size_t)M, (size_t)c->DP};
    pEnqueueNDRangeKernel(o->q, o->k_assemble, 2, NULL, ga, NULL, 0, NULL, NULL);

    cl_mem Xin = o->X0;
    for (int l = 0; l < o->depth; l++) {
        Block* b = &o->L[l];
        ln_fwd(o, M, Xin, b->ln[0], b->ln[1], b->mean1, b->rstd1, b->H1, b->H1T);
        gemm(o, b->H1T, b->W[0], b->Q, M, c->DP, c->DP);
        gemm(o, b->H1T, b->W[1], b->K, M, c->DP, c->DP);
        gemm(o, b->H1T, b->W[2], b->V, M, c->DP, c->DP);
        set_i(o->k_attnf, 0, n); set_mem(o->k_attnf, 1, b->Q); set_mem(o->k_attnf, 2, b->K);
        set_mem(o->k_attnf, 3, b->V); set_mem(o->k_attnf, 4, b->P); set_mem(o->k_attnf, 5, b->O);
        size_t gb = (size_t)n * c->H * 128, lb = 128;
        pEnqueueNDRangeKernel(o->q, o->k_attnf, 1, NULL, &gb, &lb, 0, NULL, NULL);
        make_ht(o, b->O, b->OT, M, c->DP);
        gemm(o, b->OT, b->W[3], o->Ztmp, M, c->DP, c->DP);
        residual(o, M, o->Ztmp, b->b[3], Xin, b->X1);
        ln_fwd(o, M, b->X1, b->ln[2], b->ln[3], b->mean2, b->rstd2, b->H2, b->H2T);
        gemm(o, b->H2T, b->W[4], b->Z1, M, c->MLP, c->DP);
        set_i(o->k_gelu, 0, M); set_mem(o->k_gelu, 1, b->Z1); set_mem(o->k_gelu, 2, b->b[4]);
        set_mem(o->k_gelu, 3, b->A); set_mem(o->k_gelu, 4, b->G); set_mem(o->k_gelu, 5, b->GT);
        size_t gg[2] = {(size_t)M, (size_t)c->MLP};
        pEnqueueNDRangeKernel(o->q, o->k_gelu, 2, NULL, gg, NULL, 0, NULL, NULL);
        gemm(o, b->GT, b->W[5], o->Ztmp2, M, c->DP, c->MLP);
        residual(o, M, o->Ztmp2, b->b[5], b->X1, b->X2);
        Xin = b->X2;
    }
    ln_fwd(o, M, Xin, o->lng, o->lnb, o->meanF, o->rstdF, o->Yf, o->YfT);
    set_i(o->k_cls, 0, n); set_mem(o->k_cls, 1, o->Yf); set_mem(o->k_cls, 2, o->CLS);
    set_mem(o->k_cls, 3, o->CLST);
    size_t gc[2] = {(size_t)n, (size_t)c->DP};
    pEnqueueNDRangeKernel(o->q, o->k_cls, 2, NULL, gc, NULL, 0, NULL, NULL);
    if (o->mode == 0) {
        gemm(o, o->CLST, o->Wh, o->Zc, n, c->NCP, c->DP);
    } else {
        /* 空间隐变量：跳过 CLS，取 patch token -> 线性投影 -> 逐 patch 解码。
         * 每个 patch 只由自身 token 重建，避免全局 MLP 的低频补偿条带。 */
        const int MP = n * c->NP;
        set_i(o->k_gptpat, 0, n); set_mem(o->k_gptpat, 1, o->Yf);
        set_mem(o->k_gptpat, 2, o->PT); set_mem(o->k_gptpat, 3, o->PTT);
        size_t gp[2] = {(size_t)MP, (size_t)c->DP};
        pEnqueueNDRangeKernel(o->q, o->k_gptpat, 2, NULL, gp, NULL, 0, NULL, NULL);
        gemm(o, o->PTT, o->Wlat, o->LAT, MP, o->LATP, c->DP);
        make_ht(o, o->LAT, o->LATT, MP, o->LATP);
        gemm(o, o->LATT, o->Wd1, o->Zd1, MP, o->HD, o->LATP);
        set_i(o->k_geluN, 0, MP); set_i(o->k_geluN, 1, o->HD);
        set_mem(o->k_geluN, 2, o->Zd1); set_mem(o->k_geluN, 3, o->bd1);
        set_mem(o->k_geluN, 4, o->Ad); set_mem(o->k_geluN, 5, o->Gd);
        set_mem(o->k_geluN, 6, o->GdT);
        size_t gd[2] = {(size_t)MP, (size_t)o->HD};
        pEnqueueNDRangeKernel(o->q, o->k_geluN, 2, NULL, gd, NULL, 0, NULL, NULL);
        gemm(o, o->GdT, o->Wd2, o->patchOut, MP, o->PDP, o->HD);
        set_i(o->k_ovg, 0, n);
        set_mem(o->k_ovg, 1, o->patchOut); set_mem(o->k_ovg, 2, o->pixOut);
        size_t gpp[3] = {(size_t)n, (size_t)c->IMG, (size_t)c->IMG};
        pEnqueueNDRangeKernel(o->q, o->k_ovg, 3, NULL, gpp, NULL, 0, NULL, NULL);
    }
}

static void zero_buf(VIT* o, cl_mem m, size_t bytes) {
    float z = 0.0f;
    pEnqueueFillBuffer(o->q, m, &z, sizeof(float), 0, bytes, 0, NULL, NULL);
}

static void backward(VIT* o, int n, float lr, int step) {
    CFG* c = &o->c;
    const int M = n * c->T;
    const size_t mdp = (size_t)M * c->DP;
    const size_t mm = (size_t)M * c->MLP;
    o->nag = 0;

    /* 分类头 / 自编码器 */
    if (o->mode == 0) {
        set_i(o->k_softmax, 0, n); set_i(o->k_softmax, 1, c->NCP); set_i(o->k_softmax, 2, c->NC);
        set_mem(o->k_softmax, 3, o->Zc); set_mem(o->k_softmax, 4, o->bh); set_mem(o->k_softmax, 5, o->Y);
        set_mem(o->k_softmax, 6, o->dZc); set_mem(o->k_softmax, 7, o->dZcT); set_mem(o->k_softmax, 8, o->LOSS);
        size_t gs = (size_t)n;
        pEnqueueNDRangeKernel(o->q, o->k_softmax, 1, NULL, &gs, NULL, 0, NULL, NULL);
        gemm(o, o->CLST, o->dZc, o->dWh, c->DP, c->NCP, n);
        colsum(o, n, c->NCP, o->dZc, o->dbh);
        gemm(o, o->dZcT, o->WhTH, o->dCLS, n, c->DP, c->NCP);
    } else {
        /* 逐 patch 解码反向：MSE -> W2 -> GELU -> W1 -> 隐投影 -> token 梯度 */
        const int MP = n * c->NP;
        /* 整图 MSE -> 重叠解码反向 -> 每个 token 的 OP×OP 梯度 */
        set_i(o->k_mse, 0, n); set_mem(o->k_mse, 1, o->pixOut);
        set_mem(o->k_mse, 2, o->xb); set_mem(o->k_mse, 3, o->dPix);
        set_mem(o->k_mse, 4, o->dPixT); set_mem(o->k_mse, 5, o->LOSS);
        size_t gm[2] = {(size_t)n, (size_t)o->PIXP};
        pEnqueueNDRangeKernel(o->q, o->k_mse, 2, NULL, gm, NULL, 0, NULL, NULL);
        set_i(o->k_ovb, 0, n); set_mem(o->k_ovb, 1, o->dPix);
        set_mem(o->k_ovb, 2, o->dPatch); set_mem(o->k_ovb, 3, o->dPatchT);
        size_t gob[2] = {(size_t)MP, (size_t)o->PDP};
        pEnqueueNDRangeKernel(o->q, o->k_ovb, 2, NULL, gob, NULL, 0, NULL, NULL);
        gemm_splitk(o, o->Gd, o->dPatch, o->dWd2, o->HD, o->PDP, MP);
        colsum(o, MP, o->PDP, o->dPatch, o->dbd2);
        gemm(o, o->dPatchT, o->Wd2TH, o->dGd, MP, o->HD, o->PDP);
        set_i(o->k_gelubN, 0, MP); set_i(o->k_gelubN, 1, o->HD);
        set_mem(o->k_gelubN, 2, o->dGd); set_mem(o->k_gelubN, 3, o->Ad);
        set_mem(o->k_gelubN, 4, o->dAd); set_mem(o->k_gelubN, 5, o->dAdT);
        size_t gb2[2] = {(size_t)MP, (size_t)o->HD};
        pEnqueueNDRangeKernel(o->q, o->k_gelubN, 2, NULL, gb2, NULL, 0, NULL, NULL);
        gemm_splitk(o, o->LAT, o->dAd, o->dWd1, o->LATP, o->HD, MP);
        colsum(o, MP, o->HD, o->dAd, o->dbd1);
        gemm(o, o->dAdT, o->Wd1TH, o->dLAT, MP, o->LATP, o->HD);
        gemm_splitk(o, o->PT, o->dLAT, o->dWlat, c->DP, o->LATP, MP);
        colsum(o, MP, o->LATP, o->dLAT, o->dblat);
        make_ht(o, o->dLAT, o->dLATT, MP, o->LATP);
        gemm(o, o->dLATT, o->WlatTH, o->dPT, MP, c->DP, o->LATP);
    }
    zero_buf(o, o->dYf, mdp * HALF);
    if (o->mode == 0) {
        set_i(o->k_scls, 0, n); set_mem(o->k_scls, 1, o->dCLS); set_mem(o->k_scls, 2, o->dYf);
        size_t gsc[2] = {(size_t)n, (size_t)c->DP};
        pEnqueueNDRangeKernel(o->q, o->k_scls, 2, NULL, gsc, NULL, 0, NULL, NULL);
    } else {
        set_i(o->k_scatpat, 0, n); set_mem(o->k_scatpat, 1, o->dPT);
        set_mem(o->k_scatpat, 2, o->dYf);
        size_t gsc2[2] = {(size_t)n * c->NP, (size_t)c->DP};
        pEnqueueNDRangeKernel(o->q, o->k_scatpat, 2, NULL, gsc2, NULL, 0, NULL, NULL);
    }
    /* final LN 反向 */
    cl_mem Xlast = o->depth ? o->L[o->depth - 1].X2 : o->X0;
    ln_bwd(o, M, o->dYf, Xlast, o->lng, o->meanF, o->rstdF, o->gB, o->gBT);
    ln_param_grad(o, M, o->dYf, Xlast, o->meanF, o->rstdF, o->dlng, o->dlnb);

    cl_mem dY = o->gB;
    for (int l = o->depth - 1; l >= 0; l--) {
        Block* b = &o->L[l];
        cl_mem Xin = (l == 0) ? o->X0 : o->L[l - 1].X2;
        /* fc2 */
        make_ht(o, dY, o->gT, M, c->DP);
        gemm_splitk(o, b->G, dY, b->dW[5], c->DP, c->DP, M);
        colsum(o, M, c->DP, dY, b->db[5]);
        gemm(o, o->gT, b->WTH[5], o->gMLP, M, c->MLP, c->DP);
        /* gelu */
        set_i(o->k_gelub, 0, M); set_mem(o->k_gelub, 1, o->gMLP); set_mem(o->k_gelub, 2, b->A);
        set_mem(o->k_gelub, 3, o->gMLP2); set_mem(o->k_gelub, 4, o->gMLP2T);
        size_t gg2[2] = {(size_t)M, (size_t)c->MLP};
        pEnqueueNDRangeKernel(o->q, o->k_gelub, 2, NULL, gg2, NULL, 0, NULL, NULL);
        /* fc1 */
        gemm_splitk(o, b->H2, o->gMLP2, b->dW[4], c->DP, c->MLP, M);
        colsum(o, M, c->MLP, o->gMLP2, b->db[4]);
        gemm(o, o->gMLP2T, b->WTH[4], o->gC, M, c->DP, c->MLP);
        /* ln2 */
        ln_bwd(o, M, o->gC, b->X1, b->ln[2], b->mean2, b->rstd2, o->gD, o->gMLP2T);
        ln_param_grad(o, M, o->gC, b->X1, b->mean2, b->rstd2, b->dln[2], b->dln[3]);
        add_h(o, dY, o->gD, o->gA, (int)mdp);   /* dXmid */
        /* proj */
        make_ht(o, o->gA, o->gT, M, c->DP);
        gemm_splitk(o, b->O, o->gA, b->dW[3], c->DP, c->DP, M);
        colsum(o, M, c->DP, o->gA, b->db[3]);
        gemm(o, o->gT, b->WTH[3], o->gO, M, c->DP, c->DP);
        /* attention 反向 */
        set_i(o->k_attnb, 0, n); set_mem(o->k_attnb, 1, b->Q); set_mem(o->k_attnb, 2, b->K);
        set_mem(o->k_attnb, 3, b->V); set_mem(o->k_attnb, 4, b->P); set_mem(o->k_attnb, 5, o->gO);
        set_mem(o->k_attnb, 6, o->dQ); set_mem(o->k_attnb, 7, o->dK); set_mem(o->k_attnb, 8, o->dV);
        size_t gb = (size_t)n * c->H * 128, lb = 128;
        pEnqueueNDRangeKernel(o->q, o->k_attnb, 1, NULL, &gb, &lb, 0, NULL, NULL);
        make_ht(o, o->dQ, o->dQT, M, c->DP);
        make_ht(o, o->dK, o->dKT, M, c->DP);
        make_ht(o, o->dV, o->dVT, M, c->DP);
        gemm_splitk(o, b->H1, o->dQ, b->dW[0], c->DP, c->DP, M);
        colsum(o, M, c->DP, o->dQ, b->db[0]);
        gemm(o, o->dQT, b->WTH[0], o->gC, M, c->DP, c->DP);
        gemm_splitk(o, b->H1, o->dK, b->dW[1], c->DP, c->DP, M);
        colsum(o, M, c->DP, o->dK, b->db[1]);
        gemm(o, o->dKT, b->WTH[1], o->gD, M, c->DP, c->DP);
        add_h(o, o->gC, o->gD, o->gC, (int)mdp);
        gemm_splitk(o, b->H1, o->dV, b->dW[2], c->DP, c->DP, M);
        colsum(o, M, c->DP, o->dV, b->db[2]);
        gemm(o, o->dVT, b->WTH[2], o->gD, M, c->DP, c->DP);
        add_h(o, o->gC, o->gD, o->gC, (int)mdp);
        /* ln1 */
        ln_bwd(o, M, o->gC, Xin, b->ln[0], b->mean1, b->rstd1, o->gD, o->gMLP2T);
        ln_param_grad(o, M, o->gC, Xin, b->mean1, b->rstd1, b->dln[0], b->dln[1]);
        add_h(o, o->gA, o->gD, o->gB, (int)mdp);
        dY = o->gB;
    }

    /* CLS / pos / patch bias */
    set_i(o->k_pos_cls, 0, n); set_mem(o->k_pos_cls, 1, dY); set_mem(o->k_pos_cls, 2, o->dpos);
    set_mem(o->k_pos_cls, 3, o->dcls); set_mem(o->k_pos_cls, 4, o->dbe);
    size_t gpc[2] = {(size_t)c->T, (size_t)c->D};
    pEnqueueNDRangeKernel(o->q, o->k_pos_cls, 2, NULL, gpc, NULL, 0, NULL, NULL);
    /* patch 部分梯度 */
    {
        set_i(o->k_epg, 0, n); set_mem(o->k_epg, 1, dY); set_mem(o->k_epg, 2, o->dEmb);
        size_t ge[2] = {(size_t)n * c->NP, (size_t)c->DP};
        pEnqueueNDRangeKernel(o->q, o->k_epg, 2, NULL, ge, NULL, 0, NULL, NULL);
        set_i(o->k_pwg, 0, n * c->NP); set_mem(o->k_pwg, 1, o->Xpatch);
        set_mem(o->k_pwg, 2, o->dEmb); set_mem(o->k_pwg, 3, o->dWe);
        size_t gw[2] = {(size_t)c->PD, (size_t)c->DP};
        pEnqueueNDRangeKernel(o->q, o->k_pwg, 2, NULL, gw, NULL, 0, NULL, NULL);
    }

    if (step < 1) step = 1;
    const float bc1 = 1.0f - (float)pow(0.9, step), bc2 = 1.0f - (float)pow(0.999, step);
    /* Adam：patch/pos/cls/final ln/head */
    push_adam(o, o->We, o->dWe, o->mWe, o->vWe, c->PD * c->DP, lr, bc1, bc2);
    push_adam(o, o->be, o->dbe, o->mbe, o->vbe, c->DP, lr, bc1, bc2);
    push_adam(o, o->cls, o->dcls, o->mcls, o->vcls, c->D, lr, bc1, bc2);
    push_adam(o, o->pos, o->dpos, o->mpos, o->vpos, c->T * c->D, lr, bc1, bc2);
    push_adam(o, o->lng, o->dlng, o->mlng, o->vlnb, c->D, lr, bc1, bc2);
    push_adam(o, o->lnb, o->dlnb, o->mlng2, o->vlnb2, c->D, lr, bc1, bc2);
    if (o->mode == 0) {
        push_adam(o, o->Wh, o->dWh, o->mWh, o->vWh, c->DP * c->NCP, lr, bc1, bc2);
        push_adam(o, o->bh, o->dbh, o->mbh, o->vbh, c->NCP, lr, bc1, bc2);
    } else {
        push_adam(o, o->Wlat, o->dWlat, o->mWlat, o->vWlat, c->DP * o->LATP, lr, bc1, bc2);
        push_adam(o, o->blat, o->dblat, o->mblat, o->vblat, o->LATP, lr, bc1, bc2);
        push_adam(o, o->Wd1, o->dWd1, o->mWd1, o->vWd1, o->LATP * o->HD, lr, bc1, bc2);
        push_adam(o, o->bd1, o->dbd1, o->mbd1, o->vbd1, o->HD, lr, bc1, bc2);
        push_adam(o, o->Wd2, o->dWd2, o->mWd2, o->vWd2, o->HD * o->PDP, lr, bc1, bc2);
        push_adam(o, o->bd2, o->dbd2, o->mbd2, o->vbd2, o->PDP, lr, bc1, bc2);
    }
    for (int l = 0; l < o->depth; l++) {
        Block* b = &o->L[l];
        for (int k = 0; k < 6; k++) {
            push_adam(o, b->W[k], b->dW[k], b->mW[k], b->vW[k], b->rows[k] * b->cols[k], lr, bc1, bc2);
            push_adam(o, b->b[k], b->db[k], b->mb[k], b->vb[k], b->bn[k], lr, bc1, bc2);
        }
        for (int k = 0; k < 4; k++) push_adam(o, b->ln[k], b->dln[k], b->mln[k], b->vln[k], c->D, lr, bc1, bc2);
    }
    /* 批量执行 Adam 更新 */
    flush_adam(o, lr, bc1, bc2);
    /* 重新生成 half 转置权重 */
    cast_w(o, o->We, o->WeTH, c->PD, c->DP);
    if (o->mode == 0) {
        cast_w(o, o->Wh, o->WhTH, c->DP, c->NCP);
    } else {
        cast_w(o, o->Wlat, o->WlatTH, c->DP, o->LATP);
        cast_w(o, o->Wd1, o->Wd1TH, o->LATP, o->HD);
        cast_w(o, o->Wd2, o->Wd2TH, o->HD, o->PDP);
    }
    for (int l = 0; l < o->depth; l++) {
        Block* b = &o->L[l];
        for (int k = 0; k < 6; k++)
            cast_w(o, b->W[k], b->WTH[k], b->rows[k], b->cols[k]);
    }
    pFinish(o->q);
}

static int pad128(int n) { return (n + 127) / 128 * 128; }

/* 参数按固定顺序打包：返回每个段的元素数。 */
static int fill_sizes(VIT* o, int* sz) {
    CFG* c = &o->c;
    int n = 0;
    sz[n++] = c->PD * c->DP;      /* We */
    sz[n++] = c->DP;              /* be */
    sz[n++] = c->D;               /* cls */
    sz[n++] = c->T * c->D;        /* pos */
    for (int l = 0; l < o->depth; l++) {
        for (int k = 0; k < 4; k++) sz[n++] = c->D;         /* ln1g ln1b ln2g ln2b */
        for (int k = 0; k < 6; k++) { sz[n++] = o->L[l].rows[k] * o->L[l].cols[k]; sz[n++] = o->L[l].bn[k]; }
    }
    sz[n++] = c->D;               /* lng */
    sz[n++] = c->D;               /* lnb */
    if (o->mode == 0) {
        sz[n++] = c->DP * c->NCP;     /* Wh */
        sz[n++] = c->NCP;             /* bh */
    } else {
        sz[n++] = c->DP * o->LATP;    /* Wlat */
        sz[n++] = o->LATP;            /* blat */
        sz[n++] = o->LATP * o->HD;    /* Wd1 */
        sz[n++] = o->HD;              /* bd1 */
        sz[n++] = o->HD * o->PDP;     /* Wd2 */
        sz[n++] = o->PDP;             /* bd2 */
    }
    return n;
}

/* 一个参数组：主权重 w 与梯度/Adam 状态，全部 half。 */
static cl_mem vec(VIT* o, int n, cl_mem* d, cl_mem* m, cl_mem* v, int zero) {
    cl_mem w = buf(o, (size_t)n * HALF, zero);
    *d = buf(o, (size_t)n * HALF, 1);
    *m = buf(o, (size_t)n * HALF, 1);
    *v = buf(o, (size_t)n * HALF, 1);
    return w;
}

/* 用 half 的 1.0 填充设备缓冲。 */
static void fill_one_half(VIT* o, cl_mem m, int n) {
    _Float16 one = (_Float16)1.0f;
    pEnqueueFillBuffer(o->q, m, &one, sizeof(_Float16), 0, (size_t)n * HALF, 0, NULL, NULL);
}

/* float 主机数组 -> half 设备缓冲。 */
static int write_half(VIT* o, cl_mem m, const float* src, int n) {
    _Float16* t = (_Float16*)malloc((size_t)n * HALF);
    if (!t) return -1;
    for (int i = 0; i < n; i++) t[i] = (_Float16)src[i];
    int e = pEnqueueWriteBuffer(o->q, m, CL_TRUE, 0, (size_t)n * HALF, t, 0, NULL, NULL);
    free(t);
    return e;
}
static int read_half(VIT* o, cl_mem m, float* dst, int n) {
    _Float16* t = (_Float16*)malloc((size_t)n * HALF);
    if (!t) return -1;
    int e = pEnqueueReadBuffer(o->q, m, CL_TRUE, 0, (size_t)n * HALF, t, 0, NULL, NULL);
    if (!e) for (int i = 0; i < n; i++) dst[i] = (float)t[i];
    free(t);
    return e;
}

static VIT* create_impl(int batch, int depth, int img, int patch,
                        int dim, int heads, int mlp, int nclass,
                        const char* src, int mode) {
    if (batch <= 0 || batch % 128 || depth <= 0 || img % patch || dim <= 0 || dim > 128
        || heads <= 0 || dim % heads || mlp <= 0 || mlp % 128 || nclass <= 0 || !src) return NULL;
    if (load_cl() != 0) return NULL;
    VIT* o = (VIT*)calloc(1, sizeof(VIT));
    if (!o) return NULL;
    o->depth = depth;
    o->mode = mode;
    CFG* c = &o->c;
    c->B = batch; c->IMG = img; c->P = patch; c->G = img / patch;
    c->NP = c->G * c->G; c->PD = patch * patch; c->T = c->NP + 1;
    c->D = dim; c->DP = pad128(dim); c->H = heads; c->DH = dim / heads;
    c->MLP = mlp; c->NC = nclass; c->NCP = pad128(nclass);
    o->PIX = img * img; o->PIXP = pad128(o->PIX); o->HD = 256;
    o->LATD = AE_LAT; o->LATP = pad128(AE_LAT); o->NLP = pad128(9 * AE_LAT);
    o->PDP = pad128(AE_OP * AE_OP);
    o->loss_n = batch;

    cl_platform_id plat; cl_uint np = 0;
    if (pGetPlatformIDs(1, &plat, &np) != 0) return NULL;
    cl_device_id dev = NULL;
    if (pGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL) != 0) return NULL;
    cl_int e;
    o->ctx = pCreateContext(NULL, 1, &dev, NULL, NULL, &e);
    if (e != 0) return NULL;
    o->q = pCreateCommandQueue(o->ctx, dev, 0, &e);
    if (e != 0) return NULL;
    const char* psrc = src;
    cl_program prog = pCreateProgramWithSource(o->ctx, 1, &psrc, NULL, &e);
    if (e != 0) return NULL;
    e = pBuildProgram(prog, 1, &dev, "-cl-mad-enable -cl-fast-relaxed-math", NULL, NULL);
    if (e != 0) {
        size_t lsz = 0;
        if (pGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &lsz) == 0 && lsz) {
            char* log = (char*)malloc(lsz + 1);
            if (log) {
                pGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, lsz, log, NULL);
                log[lsz] = 0;
                fprintf(stderr, "OpenCL build log:\n%s\n", log);
                free(log);
            }
        }
        return NULL;
    }
#define MK(var, name) do { var = pCreateKernel(prog, name, &e); if (!var) return NULL; } while (0)
    MK(o->k_f2h, "f2h");
    MK(o->k_h2f, "h2f");
    MK(o->k_split, "split_ht");
    MK(o->k_make_ht, "make_ht");
    MK(o->k_gemm, "sgemm8h");
    MK(o->k_gemm_f, "sgemm8hf");
    MK(o->k_patch, "patch_gather");
    MK(o->k_assemble, "assemble_tokens");
    MK(o->k_pos_cls, "pos_cls_grad");
    MK(o->k_lnf, "ln_fwd");
    MK(o->k_lnb, "ln_bwd");
    MK(o->k_lnpg, "ln_param_grad");
    MK(o->k_attnf, "attn_fwd");
    MK(o->k_attnb, "attn_bwd");
    MK(o->k_res, "residual_add");
    MK(o->k_add, "add_h");
    MK(o->k_gelu, "gelu_fwd");
    MK(o->k_gelub, "gelu_bwd");
    MK(o->k_cls, "gather_cls");
    MK(o->k_scls, "scatter_cls");
    MK(o->k_logits, "logits_out");
    MK(o->k_epg, "extract_patch_grad");
    MK(o->k_pwg, "patch_w_grad");
    MK(o->k_gpix, "gather_pix");
    MK(o->k_mse, "mse_grad");
    MK(o->k_geluN, "gelu_fwd_n");
    MK(o->k_gelubN, "gelu_bwd_n");
    MK(o->k_colsum, "colsum_h");
    MK(o->k_softmax, "softmax_ce_h");
    MK(o->k_argmax, "argmaxN_h");
    MK(o->k_adam, "adam_buf");
    MK(o->k_adam16, "adam16");
    MK(o->k_splitk, "sgemm8h_splitk");
    MK(o->k_skreduce, "splitk_reduce");
    MK(o->k_reparam, "cls_reparam");
    MK(o->k_klgrad, "kl_grad");
    MK(o->k_gptpat, "gather_patch_tok");
    MK(o->k_scatpat, "scatter_patch_grad");
    MK(o->k_patpix, "patch_to_pix");
    MK(o->k_msepat, "mse_grad_patch");
    MK(o->k_packlat, "pack_latent");
    MK(o->k_gnbr, "gather_nbr");
    MK(o->k_bnbr, "back_nbr");
    MK(o->k_ovg, "overlap_gather");
    MK(o->k_ovb, "overlap_back");
    MK(o->k_glab, "gather_labels");
#undef MK

    const int B = batch;
    const size_t mdp = (size_t)B * c->T * c->DP;
    const size_t mm = (size_t)B * c->T * c->MLP;
    /* patch/位置/cls */
    o->We = vec(o, c->PD * c->DP, &o->dWe, &o->mWe, &o->vWe, 1);
    o->be = vec(o, c->DP, &o->dbe, &o->mbe, &o->vbe, 1);
    o->cls = vec(o, c->D, &o->dcls, &o->mcls, &o->vcls, 1);
    o->pos = vec(o, c->T * c->D, &o->dpos, &o->mpos, &o->vpos, 1);
    o->lng = vec(o, c->D, &o->dlng, &o->mlng, &o->vlnb, 0);
    fill_one_half(o, o->lng, c->D);
    o->lnb = vec(o, c->D, &o->dlnb, &o->mlng2, &o->vlnb2, 1);
    o->Wh = vec(o, c->DP * c->NCP, &o->dWh, &o->mWh, &o->vWh, 1);
    o->bh = vec(o, c->NCP, &o->dbh, &o->mbh, &o->vbh, 1);
    o->WeTH = buf(o, (size_t)c->PD * c->DP * HALF, 0);
    o->WhTH = buf(o, (size_t)c->DP * c->NCP * HALF, 0);
    if (mode == 1) {
        const int HD = o->HD, LATP = o->LATP, NLP = o->NLP, PDP = o->PDP;
        const int MP = B * c->NP;
        o->Wlat = vec(o, c->DP * LATP, &o->dWlat, &o->mWlat, &o->vWlat, 1);
        o->blat = vec(o, LATP, &o->dblat, &o->mblat, &o->vblat, 0);
        o->Wd1 = vec(o, NLP * HD, &o->dWd1, &o->mWd1, &o->vWd1, 1);
        o->bd1 = vec(o, HD, &o->dbd1, &o->mbd1, &o->vbd1, 0);
        o->Wd2 = vec(o, HD * PDP, &o->dWd2, &o->mWd2, &o->vWd2, 1);
        o->bd2 = vec(o, PDP, &o->dbd2, &o->mbd2, &o->vbd2, 0);
        o->WlatTH = buf(o, (size_t)c->DP * LATP * HALF, 0);
        o->Wd1TH = buf(o, (size_t)NLP * HD * HALF, 0);
        o->Wd2TH = buf(o, (size_t)HD * PDP * HALF, 0);
        o->NB = buf(o, (size_t)MP * NLP * HALF, 0);
        o->NBT = buf(o, (size_t)MP * NLP * HALF, 0);
        o->dNB = buf(o, (size_t)MP * NLP * HALF, 0);
        o->Zd1 = buf(o, (size_t)MP * HD * HALF, 0);
        o->Ad = buf(o, (size_t)MP * HD * HALF, 0);
        o->Gd = buf(o, (size_t)MP * HD * HALF, 0);
        o->GdT = buf(o, (size_t)MP * HD * HALF, 0);
        o->dAd = buf(o, (size_t)MP * HD * HALF, 0);
        o->dAdT = buf(o, (size_t)MP * HD * HALF, 0);
        o->dGd = buf(o, (size_t)MP * HD * HALF, 0);
        o->dHdT = buf(o, (size_t)MP * HD * HALF, 0);
        o->LAT = buf(o, (size_t)MP * LATP * HALF, 0);
        o->LATT = buf(o, (size_t)MP * LATP * HALF, 0);
        o->dLAT = buf(o, (size_t)MP * LATP * HALF, 0);
        o->dLATT = buf(o, (size_t)MP * LATP * HALF, 0);
        o->PT = buf(o, (size_t)MP * c->DP * HALF, 0);
        o->PTT = buf(o, (size_t)MP * c->DP * HALF, 0);
        o->dPT = buf(o, (size_t)MP * c->DP * HALF, 0);
        o->patchOut = buf(o, (size_t)MP * PDP * HALF, 0);
        o->dPatch = buf(o, (size_t)MP * PDP * HALF, 0);
        o->dPatchT = buf(o, (size_t)MP * PDP * HALF, 0);
        o->xb = buf(o, (size_t)B * o->PIX * 4, 0);
        o->dPix = buf(o, (size_t)B * o->PIXP * HALF, 0);
        o->dPixT = buf(o, (size_t)B * o->PIXP * HALF, 0);
        o->pixOut = buf(o, (size_t)B * o->PIXP * HALF, 0);
        o->pixF = buf(o, (size_t)B * o->PIXP * 4, 0);
    }

    o->L = (Block*)calloc((size_t)depth, sizeof(Block));
    if (!o->L) return NULL;
    int maxMN = c->DP * c->DP;
    for (int l = 0; l < depth; l++)
        for (int k = 0; k < 6; k++) {
            int r = (k == 5) ? c->MLP : c->DP;
            int cc = (k == 4) ? c->MLP : c->DP;
            if (r <= 256 && cc <= 256 && r * cc > maxMN) maxMN = r * cc;
        }
    o->sk_cap = (c->T + 2) * maxMN;
    o->sk_buf = buf(o, (size_t)o->sk_cap * 4, 0);
    if (!o->sk_buf) return NULL;
    for (int l = 0; l < depth; l++) {
        Block* b = &o->L[l];
        for (int k = 0; k < 4; k++) {
            b->ln[k] = vec(o, c->D, &b->dln[k], &b->mln[k], &b->vln[k], 0);
            if (k % 2 == 0) fill_one_half(o, b->ln[k], c->D);
        }
        for (int k = 0; k < 6; k++) {
            int rows = (k == 5) ? c->MLP : c->DP;
            int cols = (k == 4) ? c->MLP : c->DP;
            b->rows[k] = rows; b->cols[k] = cols;
            b->bn[k] = (k == 4) ? c->MLP : c->DP;
            b->W[k] = vec(o, rows * cols, &b->dW[k], &b->mW[k], &b->vW[k], 1);
            b->b[k] = vec(o, b->bn[k], &b->db[k], &b->mb[k], &b->vb[k], 1);
            b->WTH[k] = buf(o, (size_t)rows * cols * HALF, 0);
        }
        b->X1 = buf(o, mdp * HALF, 0); b->X2 = buf(o, mdp * HALF, 0);
        b->H1 = buf(o, mdp * HALF, 0); b->H1T = buf(o, mdp * HALF, 0);
        b->Q = buf(o, mdp * HALF, 0); b->K = buf(o, mdp * HALF, 0); b->V = buf(o, mdp * HALF, 0);
        b->O = buf(o, mdp * HALF, 1); b->OT = buf(o, mdp * HALF, 0);
        b->P = buf(o, (size_t)B * c->H * c->T * c->T * HALF, 0);
        b->H2 = buf(o, mdp * HALF, 0); b->H2T = buf(o, mdp * HALF, 0);
        b->Z1 = buf(o, mm * HALF, 0);
        b->A = buf(o, mm * HALF, 0); b->G = buf(o, mm * HALF, 0); b->GT = buf(o, mm * HALF, 0);
        b->mean1 = buf(o, (size_t)B * c->T * 4, 0);
        b->rstd1 = buf(o, (size_t)B * c->T * 4, 0);
        b->mean2 = buf(o, (size_t)B * c->T * 4, 0);
        b->rstd2 = buf(o, (size_t)B * c->T * 4, 0);
    }
    /* token 缓存 */
    o->X0 = buf(o, mdp * HALF, 0); o->X0T = buf(o, mdp * HALF, 0);    o->Xpatch = buf(o, (size_t)B * c->NP * c->PD * HALF, 0);
    o->XpatchT = buf(o, (size_t)B * c->NP * c->PD * HALF, 0);
    o->emb = buf(o, (size_t)B * c->NP * c->DP * HALF, 0);
    o->Yf = buf(o, mdp * HALF, 0); o->YfT = buf(o, mdp * HALF, 0);
    o->CLS = buf(o, (size_t)B * c->DP * HALF, 0); o->CLST = buf(o, (size_t)B * c->DP * HALF, 0);
    o->ZC = buf(o, (size_t)B * c->DP * HALF, 0);  o->ZCT = buf(o, (size_t)B * c->DP * HALF, 0);
    o->vae_sigma = 0.0f; o->vae_coef = 0.0f; o->vae_seed = 0;
    o->Zc = buf(o, (size_t)B * c->NCP * HALF, 0);
    o->dZc = buf(o, (size_t)B * c->NCP * HALF, 0);
    o->dZcT = buf(o, (size_t)B * c->NCP * HALF, 0);
    o->dCLS = buf(o, (size_t)B * c->DP * HALF, 0);
    o->dCLST = buf(o, (size_t)B * c->DP * HALF, 0);
    o->dYf = buf(o, mdp * HALF, 1);
    o->gBT = buf(o, mdp * HALF, 0);
    o->gA = buf(o, mdp * HALF, 0); o->gB = buf(o, mdp * HALF, 0);
    o->gC = buf(o, mdp * HALF, 0); o->gD = buf(o, mdp * HALF, 0);
    o->gT = buf(o, mdp * HALF, 0); o->gO = buf(o, mdp * HALF, 0);
    o->gMLP = buf(o, mm * HALF, 0); o->gMLP2 = buf(o, mm * HALF, 0);
    o->gMLP2T = buf(o, mm * HALF, 0);
    o->dQ = buf(o, mdp * HALF, 1); o->dK = buf(o, mdp * HALF, 1); o->dV = buf(o, mdp * HALF, 1);
    o->dQT = buf(o, mdp * HALF, 0); o->dKT = buf(o, mdp * HALF, 0); o->dVT = buf(o, mdp * HALF, 0);
    o->dEmb = buf(o, (size_t)B * c->NP * c->DP * HALF, 0);
    o->Ztmp = buf(o, mdp * HALF, 0); o->Ztmp2 = buf(o, mdp * HALF, 0);
    o->meanF = buf(o, (size_t)B * c->T * 4, 0);
    o->rstdF = buf(o, (size_t)B * c->T * 4, 0);
    /* 数据 */
    o->Y = buf(o, (size_t)B * 4, 0);
    o->PRED = buf(o, (size_t)B * 4, 0);
    o->LOSS = buf(o, (size_t)o->loss_n * 4, 0);
    o->IDX = buf(o, (size_t)B * 4, 0);
    o->IDX0 = buf(o, (size_t)B * 4, 0);
    o->XDIR = buf(o, (size_t)B * c->IMG * c->IMG * 4, 0);
    o->LOGITS = buf(o, (size_t)B * c->NC * 4, 0);
    int* idx0 = (int*)malloc((size_t)B * 4);
    for (int i = 0; i < B; i++) idx0[i] = i;
    pEnqueueWriteBuffer(o->q, o->IDX0, CL_TRUE, 0, (size_t)B * 4, idx0, 0, NULL, NULL);
    free(idx0);
    pFinish(o->q);
    return o;
}

__declspec(dllexport) void* ocl_vit_create(int batch, int depth, int img, int patch,
                                           int dim, int heads, int mlp, int nclass,
                                           const char* src) {
    return create_impl(batch, depth, img, patch, dim, heads, mlp, nclass, src, 0);
}

__declspec(dllexport) void* ocl_vit_create_ae(int batch, int depth, int img, int patch,
                                              int dim, int heads, int mlp,
                                              const char* src) {
    return create_impl(batch, depth, img, patch, dim, heads, mlp, 10, src, 1);
}

__declspec(dllexport) void ocl_vit_destroy(void* h) { free(h); }

__declspec(dllexport) int ocl_vit_num_params(void* h) {
    VIT* o = (VIT*)h;
    if (!o) return -1;
    int sz[256]; int n = fill_sizes(o, sz);
    int s = 0;
    for (int i = 0; i < n; i++) s += sz[i];
    return s;
}

/* 按固定顺序写入/读出所有参数（float）。 */
static int walk_params(VIT* o, float* buf, int write) {
    CFG* c = &o->c;
    int off = 0;
#define IO(M, N) do { \
        int _n = (int)(N); \
        int _e = write ? write_half(o, (M), buf + off, _n) : read_half(o, (M), buf + off, _n); \
        if (_e) return _e; off += _n; \
    } while (0)
    IO(o->We, c->PD * c->DP);
    IO(o->be, c->DP);
    IO(o->cls, c->D);
    IO(o->pos, c->T * c->D);
    for (int l = 0; l < o->depth; l++) {
        Block* b = &o->L[l];
        for (int k = 0; k < 4; k++) IO(b->ln[k], c->D);
        for (int k = 0; k < 6; k++) { IO(b->W[k], b->rows[k] * b->cols[k]); IO(b->b[k], b->bn[k]); }
    }
    IO(o->lng, c->D);
    IO(o->lnb, c->D);
    if (o->mode == 0) {
        IO(o->Wh, c->DP * c->NCP);
        IO(o->bh, c->NCP);
    } else {
        IO(o->Wlat, c->DP * o->LATP);
        IO(o->blat, o->LATP);
        IO(o->Wd1, o->LATP * o->HD);
        IO(o->bd1, o->HD);
        IO(o->Wd2, o->HD * o->PDP);
        IO(o->bd2, o->PDP);
    }
#undef IO
    if (write) {
        cast_w(o, o->We, o->WeTH, c->PD, c->DP);
        if (o->mode == 0) {
            cast_w(o, o->Wh, o->WhTH, c->DP, c->NCP);
        } else {
            cast_w(o, o->Wlat, o->WlatTH, c->DP, o->LATP);
            cast_w(o, o->Wd1, o->Wd1TH, o->LATP, o->HD);
            cast_w(o, o->Wd2, o->Wd2TH, o->HD, o->PDP);
        }
        for (int l = 0; l < o->depth; l++) {
            Block* b = &o->L[l];
            for (int k = 0; k < 6; k++)
                cast_w(o, b->W[k], b->WTH[k], b->rows[k], b->cols[k]);
        }
        pFinish(o->q);
    }
    return 0;
}

__declspec(dllexport) int ocl_vit_set_params(void* h, const float* buf) {
    VIT* o = (VIT*)h;
    if (!o || !buf) return -1;
    return walk_params(o, (float*)buf, 1);
}

__declspec(dllexport) int ocl_vit_get_params(void* h, float* out) {
    VIT* o = (VIT*)h;
    if (!o || !out) return -1;
    return walk_params(o, out, 0);
}

__declspec(dllexport) int ocl_vit_load_dataset(void* h, const float* x, int n) {
    VIT* o = (VIT*)h;
    if (!o || !x || n <= 0) return -1;
    CFG* c = &o->c;
    size_t img = (size_t)c->IMG * c->IMG;
    if (o->ds_n != n) {
        o->XALL = buf(o, (size_t)n * img * 4, 0);
        o->YALL = buf(o, (size_t)n * 4, 0);
        if (!o->XALL || !o->YALL) return -2;
        o->ds_n = n;
    }
    return pEnqueueWriteBuffer(o->q, o->XALL, CL_TRUE, 0, (size_t)n * img * 4, x, 0, NULL, NULL);
}

__declspec(dllexport) int ocl_vit_load_labels(void* h, const int* y) {
    VIT* o = (VIT*)h;
    if (!o || !y || !o->ds_n) return -1;
    return pEnqueueWriteBuffer(o->q, o->YALL, CL_TRUE, 0, (size_t)o->ds_n * 4, y, 0, NULL, NULL);
}

static int gather_batch(VIT* o, const int* idx, int n, int with_labels) {
    CFG* c = &o->c;
    pEnqueueWriteBuffer(o->q, o->IDX, CL_TRUE, 0, (size_t)n * 4, idx, 0, NULL, NULL);
    patch_forward(o, o->XALL, o->IDX, n);
    if (with_labels) {
        set_i(o->k_glab, 0, n); set_mem(o->k_glab, 1, o->IDX);
        set_mem(o->k_glab, 2, o->YALL); set_mem(o->k_glab, 3, o->Y);
        size_t g = (size_t)n;
        pEnqueueNDRangeKernel(o->q, o->k_glab, 1, NULL, &g, NULL, 0, NULL, NULL);
    }
    if (o->mode == 1) {
        /* 整图目标，用于重叠解码的整图 MSE */
        set_i(o->k_gpix, 0, n); set_mem(o->k_gpix, 1, o->IDX);
        set_mem(o->k_gpix, 2, o->XALL); set_mem(o->k_gpix, 3, o->xb);
        size_t gp[2] = {(size_t)n, (size_t)o->PIX};
        pEnqueueNDRangeKernel(o->q, o->k_gpix, 2, NULL, gp, NULL, 0, NULL, NULL);
    }
    forward(o, n);
    (void)c;
    return 0;
}

static void argmax_head(VIT* o, int n) {
    CFG* c = &o->c;
    set_i(o->k_argmax, 0, n); set_i(o->k_argmax, 1, c->NCP); set_i(o->k_argmax, 2, c->NC);
    set_mem(o->k_argmax, 3, o->Zc); set_mem(o->k_argmax, 4, o->bh); set_mem(o->k_argmax, 5, o->PRED);
    size_t g = (size_t)n;
    pEnqueueNDRangeKernel(o->q, o->k_argmax, 1, NULL, &g, NULL, 0, NULL, NULL);
}

__declspec(dllexport) int ocl_vit_train_step_idx(void* h, const int* idx, int n, float lr, int step) {
    VIT* o = (VIT*)h;
    if (!o || !o->ds_n || !idx || n != o->c.B || n % 128) return -1;
    gather_batch(o, idx, n, 1);
    backward(o, n, lr, step);
    return 0;
}

__declspec(dllexport) int ocl_vit_predict_idx(void* h, const int* idx, int n, int* out) {
    VIT* o = (VIT*)h;
    if (!o || !o->ds_n || !idx || !out || n != o->c.B) return -1;
    gather_batch(o, idx, n, 0);
    argmax_head(o, n);
    return pEnqueueReadBuffer(o->q, o->PRED, CL_TRUE, 0, (size_t)n * 4, out, 0, NULL, NULL);
}

static int upload_direct(VIT* o, const float* x, int n) {
    CFG* c = &o->c;
    if (n != c->B) return -1;
    o->vae_sigma = 0.0f; o->vae_coef = 0.0f;   /* 推理/重建使用确定性 mu */
    size_t img = (size_t)c->IMG * c->IMG;
    int e = pEnqueueWriteBuffer(o->q, o->XDIR, CL_TRUE, 0, (size_t)n * img * 4, x, 0, NULL, NULL);
    if (e) return e;
    patch_forward(o, o->XDIR, o->IDX0, n);
    forward(o, n);
    return 0;
}

/* ---------- 自编码器接口 ---------- */
__declspec(dllexport) int ocl_vit_ae_train_step_idx(void* h, const int* idx, int n,
                                                    float lr, int step) {
    VIT* o = (VIT*)h;
    if (!o || o->mode != 1 || !o->ds_n || !idx || n != o->c.B) return -1;
    o->vae_sigma = VAE_SIGMA;
    o->vae_coef = VAE_BETA / (VAE_SIGMA * VAE_SIGMA);
    o->vae_seed = (uint32_t)(step + 1);
    gather_batch(o, idx, n, 0);
    backward(o, n, lr, step);
    return 0;
}

__declspec(dllexport) int ocl_vit_ae_recon(void* h, const float* x, int n, float* out) {
    VIT* o = (VIT*)h;
    if (!o || o->mode != 1 || !x || !out || n != o->c.B) return -1;
    if (upload_direct(o, x, n) != 0) return -1;
    int total = n * o->PIXP;
    h2f_copy(o, o->pixOut, o->pixF, total);
    pFinish(o->q);
    float* tmp = (float*)malloc((size_t)total * 4);
    if (!tmp) return -2;
    int e = pEnqueueReadBuffer(o->q, o->pixF, CL_TRUE, 0, (size_t)total * 4, tmp, 0, NULL, NULL);
    if (!e)
        for (int i = 0; i < n; i++)
            memcpy(out + (size_t)i * o->PIX, tmp + (size_t)i * o->PIXP, (size_t)o->PIX * 4);
    free(tmp);
    return e;
}

__declspec(dllexport) int ocl_vit_ae_encode(void* h, const float* x, int n, float* out) {
    VIT* o = (VIT*)h;
    CFG* c = &o->c;
    if (!o || o->mode != 1 || !x || !out || n != c->B) return -1;
    if (upload_direct(o, x, n) != 0) return -1;
    /* 把每个 patch token 的 LATD 维隐变量打包成 n×NP×LATD 输出。 */
    int MP = n * c->NP;
    set_i(o->k_packlat, 0, MP); set_mem(o->k_packlat, 1, o->LAT);
    set_mem(o->k_packlat, 2, o->pixF);
    size_t gp[2] = {(size_t)MP, (size_t)o->LATD};
    pEnqueueNDRangeKernel(o->q, o->k_packlat, 2, NULL, gp, NULL, 0, NULL, NULL);
    int total = MP * o->LATD;
    pFinish(o->q);
    return pEnqueueReadBuffer(o->q, o->pixF, CL_TRUE, 0, (size_t)total * 4, out, 0, NULL, NULL);
}

__declspec(dllexport) int ocl_vit_ae_decode(void* h, const float* z, int n, float* out) {
    VIT* o = (VIT*)h;
    CFG* c = &o->c;
    if (!o || o->mode != 1 || !z || !out || n != c->B) return -1;
    int B = n, LATP = o->LATP, LATD = o->LATD, MP = n * c->NP;
    _Float16* lh = (_Float16*)calloc((size_t)MP * LATP, HALF);
    if (!lh) return -2;
    for (int i = 0; i < B; i++)
        for (int p = 0; p < c->NP; p++)
            for (int d = 0; d < LATD; d++)
                lh[(size_t)(i * c->NP + p) * LATP + d] =
                    (_Float16)z[(size_t)(i * c->NP + p) * LATD + d];
    pEnqueueWriteBuffer(o->q, o->LAT, CL_TRUE, 0, (size_t)MP * LATP * HALF, lh, 0, NULL, NULL);
    free(lh);
    make_ht(o, o->LAT, o->LATT, MP, LATP);
    gemm(o, o->LATT, o->Wd1, o->Zd1, MP, o->HD, LATP);
    set_i(o->k_geluN, 0, MP); set_i(o->k_geluN, 1, o->HD);
    set_mem(o->k_geluN, 2, o->Zd1); set_mem(o->k_geluN, 3, o->bd1);
    set_mem(o->k_geluN, 4, o->Ad); set_mem(o->k_geluN, 5, o->Gd); set_mem(o->k_geluN, 6, o->GdT);
    size_t gd[2] = {(size_t)MP, (size_t)o->HD};
    pEnqueueNDRangeKernel(o->q, o->k_geluN, 2, NULL, gd, NULL, 0, NULL, NULL);
    gemm(o, o->GdT, o->Wd2, o->patchOut, MP, o->PDP, o->HD);
    set_i(o->k_ovg, 0, B);
    set_mem(o->k_ovg, 1, o->patchOut); set_mem(o->k_ovg, 2, o->pixOut);
    size_t gpp[3] = {(size_t)B, (size_t)c->IMG, (size_t)c->IMG};
    pEnqueueNDRangeKernel(o->q, o->k_ovg, 3, NULL, gpp, NULL, 0, NULL, NULL);
    int total = B * o->PIXP;
    h2f_copy(o, o->pixOut, o->pixF, total);
    pFinish(o->q);
    float* tmp = (float*)malloc((size_t)total * 4);
    if (!tmp) return -2;
    int e = pEnqueueReadBuffer(o->q, o->pixF, CL_TRUE, 0, (size_t)total * 4, tmp, 0, NULL, NULL);
    if (!e)
        for (int i = 0; i < B; i++)
            memcpy(out + (size_t)i * o->PIX, tmp + (size_t)i * o->PIXP, (size_t)o->PIX * 4);
    free(tmp);
    return e;
}

__declspec(dllexport) int ocl_vit_predict(void* h, const float* x, int n, int* out) {
    VIT* o = (VIT*)h;
    if (!o || !x || !out || n != o->c.B) return -1;
    if (upload_direct(o, x, n) != 0) return -1;
    argmax_head(o, n);
    return pEnqueueReadBuffer(o->q, o->PRED, CL_TRUE, 0, (size_t)n * 4, out, 0, NULL, NULL);
}

__declspec(dllexport) int ocl_vit_logits(void* h, const float* x, int n, float* out) {
    VIT* o = (VIT*)h;
    CFG* c = &o->c;
    if (!o || !x || !out || n != c->B) return -1;
    if (upload_direct(o, x, n) != 0) return -1;
    set_i(o->k_logits, 0, n); set_mem(o->k_logits, 1, o->Zc); set_mem(o->k_logits, 2, o->bh);
    set_mem(o->k_logits, 3, o->LOGITS);
    size_t g[2] = {(size_t)n, (size_t)c->NC};
    pEnqueueNDRangeKernel(o->q, o->k_logits, 2, NULL, g, NULL, 0, NULL, NULL);
    return pEnqueueReadBuffer(o->q, o->LOGITS, CL_TRUE, 0, (size_t)n * c->NC * 4, out, 0, NULL, NULL);
}

__declspec(dllexport) void ocl_vit_reset_loss(void* h) {
    VIT* o = (VIT*)h;
    if (!o) return;
    zero_buf(o, o->LOSS, (size_t)o->loss_n * 4);
}

__declspec(dllexport) float ocl_vit_read_loss(void* h) {
    VIT* o = (VIT*)h;
    if (!o) return -1.0f;
    pFinish(o->q);
    float* b = (float*)malloc((size_t)o->loss_n * 4);
    if (!b) return -1.0f;
    pEnqueueReadBuffer(o->q, o->LOSS, CL_TRUE, 0, (size_t)o->loss_n * 4, b, 0, NULL, NULL);
    double s = 0;
    for (int i = 0; i < o->loss_n; i++) s += b[i];
    free(b);
    return (float)s;
}

__declspec(dllexport) void ocl_vit_config(void* h, int* out) {
    VIT* o = (VIT*)h;
    if (!o || !out) return;
    out[0] = o->c.B; out[1] = o->c.IMG; out[2] = o->c.P; out[3] = o->c.G;
    out[4] = o->c.NP; out[5] = o->c.PD; out[6] = o->c.T; out[7] = o->c.D;
    out[8] = o->c.DP; out[9] = o->c.H; out[10] = o->c.DH; out[11] = o->c.MLP;
    out[12] = o->c.NC; out[13] = o->c.NCP;
    out[14] = o->LATD; out[15] = o->LATP; out[16] = o->PDP;
}

