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

#define IN_DIM 784
#define IN_PAD 896
#define HID 512
#define D 64
#define DP 128
#define Q 128
#define VAE_CH 32           /* loss 列分块数（每线程一列，步长 32） */
#define HALF 2

typedef struct {
    cl_context ctx; cl_command_queue q;
    cl_kernel k_f2h, k_f2ht, k_split, k_h2f, k_gemm_h, k_gemm_hf;
    cl_kernel k_br_h, k_rb_h, k_cs_h, k_adam8, k_gather;
    cl_kernel k_kl_s, k_bce, k_kl_b, k_rb_t, k_mu_z, k_rand_z, k_h2ht, k_sig_out;
    /* fp16 主权重 */
    cl_mem W1, b1, Wq, bq, W2, b2, W3, b3;
    /* fp16 Adam 状态 */
    cl_mem mW1, vW1, mb1, vb1, mWq, vWq, mbq, vbq;
    cl_mem mW2, vW2, mb2, vb2, mW3, vW3, mb3, vb3;
    /* fp16 梯度 */
    cl_mem dW1, db1, dWq, dbq, dW2, db2, dW3, db3;
    /* half 权重转置副本 */
    cl_mem WqTH, W2TH, W3TH;
    /* half 激活/梯度 */
    cl_mem XH, XTH, Z1H, H1H, H1TH, QH, ZH, ZTH;
    cl_mem Z2H, H2H, H2TH, LOGIT, XHAT, dLOGIT, dLOGITT;
    cl_mem dH2, dPRE2, dPRE2T, dZ, DQH, DQTH, dH1, dPRE1, EPS;
    /* 杂项 */
    cl_mem X, XF, LOSS, IDX, XALL;
    int batch, ds_n;
    float* hx;
    unsigned seed;
} OCL;

static cl_mem buf(OCL* o, size_t bytes, int zero) {
    cl_int e; cl_mem m = pCreateBuffer(o->ctx, CL_MEM_READ_WRITE, (cl_ulong)bytes, NULL, &e);
    if (e != 0) return NULL;
    if (zero) { unsigned char z = 0; pEnqueueFillBuffer(o->q, m, &z, 1, 0, bytes, 0, NULL, NULL); }
    return m;
}
static void set_mem(cl_kernel k, cl_uint i, cl_mem m) { pSetKernelArg(k, i, sizeof(cl_mem), &m); }
static void set_i(cl_kernel k, cl_uint i, int v) { cl_int x = v; pSetKernelArg(k, i, sizeof(cl_int), &x); }
static void set_f(cl_kernel k, cl_uint i, float v) { pSetKernelArg(k, i, sizeof(float), &v); }

/* ---------- 基础算子 ---------- */
static void cast_f2h(OCL* o, cl_mem src, cl_mem dst, int n) {
    set_i(o->k_f2h, 0, n); set_mem(o->k_f2h, 1, src); set_mem(o->k_f2h, 2, dst);
    size_t g = (size_t)((n + 255) / 256 * 256);
    pEnqueueNDRangeKernel(o->q, o->k_f2h, 1, NULL, &g, NULL, 0, NULL, NULL);
}
static void cast_f2h_t(OCL* o, cl_mem src, cl_mem dst, int R, int C) {
    set_i(o->k_f2ht, 0, R); set_i(o->k_f2ht, 1, C);
    set_mem(o->k_f2ht, 2, src); set_mem(o->k_f2ht, 3, dst);
    size_t g[2] = {(size_t)((C + 15) / 16 * 16), (size_t)((R + 15) / 16 * 16)};
    size_t l[2] = {16, 16};
    pEnqueueNDRangeKernel(o->q, o->k_f2ht, 2, NULL, g, l, 0, NULL, NULL);
}
static void gemm_h(OCL* o, cl_mem AT, cl_mem B, cl_mem C, int m, int n, int k) {
    set_i(o->k_gemm_h, 0, m); set_i(o->k_gemm_h, 1, n); set_i(o->k_gemm_h, 2, k);
    set_mem(o->k_gemm_h, 3, AT); set_mem(o->k_gemm_h, 4, B); set_mem(o->k_gemm_h, 5, C);
    size_t g[2] = {(size_t)(n / 128 * 16), (size_t)(m / 128 * 16)}, l[2] = {16, 16};
    pEnqueueNDRangeKernel(o->q, o->k_gemm_h, 2, NULL, g, l, 0, NULL, NULL);
}
static void gemm_hf(OCL* o, cl_mem AT, cl_mem B, cl_mem C, int m, int n, int k) {
    set_i(o->k_gemm_hf, 0, m); set_i(o->k_gemm_hf, 1, n); set_i(o->k_gemm_hf, 2, k);
    set_mem(o->k_gemm_hf, 3, AT); set_mem(o->k_gemm_hf, 4, B); set_mem(o->k_gemm_hf, 5, C);
    size_t g[2] = {(size_t)(n / 128 * 16), (size_t)(m / 128 * 16)}, l[2] = {16, 16};
    pEnqueueNDRangeKernel(o->q, o->k_gemm_hf, 2, NULL, g, l, 0, NULL, NULL);
}
static void br_h(OCL* o, int m, int cols, cl_mem Z, cl_mem b, cl_mem A, cl_mem AT) {
    set_i(o->k_br_h, 0, m); set_i(o->k_br_h, 1, cols);
    set_mem(o->k_br_h, 2, Z); set_mem(o->k_br_h, 3, b);
    set_mem(o->k_br_h, 4, A); set_mem(o->k_br_h, 5, AT);
    size_t g[2] = {(size_t)m, (size_t)cols};
    pEnqueueNDRangeKernel(o->q, o->k_br_h, 2, NULL, g, NULL, 0, NULL, NULL);
}
static void split_h(OCL* o, cl_mem src, int n) {
    set_i(o->k_split, 0, n); set_i(o->k_split, 1, IN_PAD);
    set_mem(o->k_split, 2, src); set_mem(o->k_split, 3, o->XH); set_mem(o->k_split, 4, o->XTH);
    size_t g[2] = {(size_t)n, IN_PAD};
    pEnqueueNDRangeKernel(o->q, o->k_split, 2, NULL, g, NULL, 0, NULL, NULL);
}

/* ---------- VAE 专用算子 ---------- */
static void kl_sample(OCL* o, int n, unsigned seed, float beta) {
    set_i(o->k_kl_s, 0, n); set_i(o->k_kl_s, 1, D); set_i(o->k_kl_s, 2, DP);
    set_i(o->k_kl_s, 3, Q); set_i(o->k_kl_s, 4, VAE_CH); set_f(o->k_kl_s, 5, beta);
    set_mem(o->k_kl_s, 6, o->QH); set_mem(o->k_kl_s, 7, o->ZH); set_mem(o->k_kl_s, 8, o->ZTH);
    set_mem(o->k_kl_s, 9, o->EPS); set_mem(o->k_kl_s, 10, o->LOSS); set_i(o->k_kl_s, 11, (int)seed);
    size_t g = (size_t)n;
    pEnqueueNDRangeKernel(o->q, o->k_kl_s, 1, NULL, &g, NULL, 0, NULL, NULL);
}
static void sigmoid_bce(OCL* o, int n) {
    set_i(o->k_bce, 0, n); set_i(o->k_bce, 1, IN_PAD); set_i(o->k_bce, 2, IN_DIM);
    set_i(o->k_bce, 3, VAE_CH);
    set_mem(o->k_bce, 4, o->LOGIT); set_mem(o->k_bce, 5, o->b3); set_mem(o->k_bce, 6, o->XH);
    set_mem(o->k_bce, 7, o->XHAT); set_mem(o->k_bce, 8, o->dLOGIT); set_mem(o->k_bce, 9, o->LOSS);
    size_t g[2] = {(size_t)VAE_CH, (size_t)n}, l[2] = {(size_t)VAE_CH, 1};
    pEnqueueNDRangeKernel(o->q, o->k_bce, 2, NULL, g, l, 0, NULL, NULL);
    /* dLogit(B×IN_PAD) -> dLogitT(IN_PAD×B)，分块转置合并访存 */
    set_i(o->k_h2ht, 0, n); set_i(o->k_h2ht, 1, IN_PAD);
    set_mem(o->k_h2ht, 2, o->dLOGIT); set_mem(o->k_h2ht, 3, o->dLOGITT);
    size_t gt[2] = {IN_PAD, (size_t)(n / 16 * 16)}, lt[2] = {16, 16};
    pEnqueueNDRangeKernel(o->q, o->k_h2ht, 2, NULL, gt, lt, 0, NULL, NULL);
}
static void sigmoid_out(OCL* o, int n, float temp) {
    set_i(o->k_sig_out, 0, n); set_i(o->k_sig_out, 1, IN_PAD); set_i(o->k_sig_out, 2, IN_DIM);
    set_f(o->k_sig_out, 3, temp);
    set_mem(o->k_sig_out, 4, o->LOGIT); set_mem(o->k_sig_out, 5, o->b3); set_mem(o->k_sig_out, 6, o->XHAT);
    size_t g[2] = {(size_t)n, IN_PAD};
    pEnqueueNDRangeKernel(o->q, o->k_sig_out, 2, NULL, g, NULL, 0, NULL, NULL);
}
static void kl_bwd(OCL* o, int n, float beta) {
    set_i(o->k_kl_b, 0, n); set_i(o->k_kl_b, 1, D); set_i(o->k_kl_b, 2, DP); set_i(o->k_kl_b, 3, Q);
    set_f(o->k_kl_b, 4, 1.0f / (float)n); set_f(o->k_kl_b, 5, beta);
    set_mem(o->k_kl_b, 6, o->QH); set_mem(o->k_kl_b, 7, o->dZ); set_mem(o->k_kl_b, 8, o->EPS);
    set_mem(o->k_kl_b, 9, o->DQH); set_mem(o->k_kl_b, 10, o->DQTH);
    size_t g = (size_t)n;
    pEnqueueNDRangeKernel(o->q, o->k_kl_b, 1, NULL, &g, NULL, 0, NULL, NULL);
}
static void relu_bwd_t(OCL* o, int n) {
    set_i(o->k_rb_t, 0, n); set_i(o->k_rb_t, 1, HID);
    set_mem(o->k_rb_t, 2, o->dH2); set_mem(o->k_rb_t, 3, o->H2H);
    set_mem(o->k_rb_t, 4, o->dPRE2); set_mem(o->k_rb_t, 5, o->dPRE2T);
    size_t g[2] = {(size_t)n, HID};
    pEnqueueNDRangeKernel(o->q, o->k_rb_t, 2, NULL, g, NULL, 0, NULL, NULL);
}
static void relu_bwd_h1(OCL* o, int n) {
    const int total = n * HID;
    set_i(o->k_rb_h, 0, total); set_mem(o->k_rb_h, 1, o->dH1);
    set_mem(o->k_rb_h, 2, o->H1H); set_mem(o->k_rb_h, 3, o->dPRE1);
    size_t g = (size_t)total;
    pEnqueueNDRangeKernel(o->q, o->k_rb_h, 1, NULL, &g, NULL, 0, NULL, NULL);
}
static void mu_z(OCL* o, int n) {
    set_i(o->k_mu_z, 0, n); set_i(o->k_mu_z, 1, D); set_i(o->k_mu_z, 2, DP); set_i(o->k_mu_z, 3, Q);
    set_mem(o->k_mu_z, 4, o->QH); set_mem(o->k_mu_z, 5, o->ZH); set_mem(o->k_mu_z, 6, o->ZTH);
    size_t g = (size_t)n;
    pEnqueueNDRangeKernel(o->q, o->k_mu_z, 1, NULL, &g, NULL, 0, NULL, NULL);
}
static void rand_z(OCL* o, int n, unsigned seed) {
    set_i(o->k_rand_z, 0, n); set_i(o->k_rand_z, 1, D); set_i(o->k_rand_z, 2, DP);
    set_mem(o->k_rand_z, 3, o->ZH); set_mem(o->k_rand_z, 4, o->ZTH); set_i(o->k_rand_z, 5, (int)seed);
    size_t g = (size_t)n;
    pEnqueueNDRangeKernel(o->q, o->k_rand_z, 1, NULL, &g, NULL, 0, NULL, NULL);
}
static void colsum2(OCL* o, int n, int N1, cl_mem X1, cl_mem o1, int N2, cl_mem X2, cl_mem o2) {
    const int g1 = (N1 + 31) >> 5, g2 = (N2 + 31) >> 5;
    set_i(o->k_cs_h, 0, n);
    set_i(o->k_cs_h, 1, N1); set_mem(o->k_cs_h, 2, X1); set_mem(o->k_cs_h, 3, o1);
    set_i(o->k_cs_h, 4, N2); set_mem(o->k_cs_h, 5, X2); set_mem(o->k_cs_h, 6, o2);
    size_t g = (size_t)(g1 + g2) * 256, l = 256;
    pEnqueueNDRangeKernel(o->q, o->k_cs_h, 1, NULL, &g, &l, 0, NULL, NULL);
}
static void adam(OCL* o, float lr, int step) {
    if (step < 1) step = 1;
    const int n[8] = {IN_PAD * HID, HID, HID * Q, Q, DP * HID, HID, HID * IN_PAD, IN_PAD};
    float bc1 = 1.0f - (float)pow(0.9, step), bc2 = 1.0f - (float)pow(0.999, step);
    for (int i = 0; i < 8; i++) set_i(o->k_adam8, (cl_uint)i, n[i]);
    cl_mem g[8] = {o->dW1, o->db1, o->dWq, o->dbq, o->dW2, o->db2, o->dW3, o->db3};
    cl_mem w[8] = {o->W1, o->b1, o->Wq, o->bq, o->W2, o->b2, o->W3, o->b3};
    cl_mem mm[8] = {o->mW1, o->mb1, o->mWq, o->mbq, o->mW2, o->mb2, o->mW3, o->mb3};
    cl_mem vv[8] = {o->vW1, o->vb1, o->vWq, o->vbq, o->vW2, o->vb2, o->vW3, o->vb3};
    cl_uint a = 8;
    for (int i = 0; i < 8; i++) {
        set_mem(o->k_adam8, a++, w[i]); set_mem(o->k_adam8, a++, g[i]);
        set_mem(o->k_adam8, a++, mm[i]); set_mem(o->k_adam8, a++, vv[i]);
    }
    set_f(o->k_adam8, a++, lr); set_f(o->k_adam8, a++, 0.9f); set_f(o->k_adam8, a++, 0.999f);
    set_f(o->k_adam8, a++, 1e-6f); set_f(o->k_adam8, a++, bc1); set_f(o->k_adam8, a++, bc2);
    long total = 0;
    for (int i = 0; i < 8; i++) total += n[i];
    size_t gg = (size_t)((total + 255) / 256 * 256);
    pEnqueueNDRangeKernel(o->q, o->k_adam8, 1, NULL, &gg, NULL, 0, NULL, NULL);
}
static void cast_weights(OCL* o) {
    /* 仅需 half 转置副本，主权重本身已是 half。 */
    set_i(o->k_h2ht, 0, HID); set_i(o->k_h2ht, 1, Q);
    set_mem(o->k_h2ht, 2, o->Wq); set_mem(o->k_h2ht, 3, o->WqTH);
    size_t gq[2] = {Q, HID}, lq[2] = {16, 16};
    pEnqueueNDRangeKernel(o->q, o->k_h2ht, 2, NULL, gq, lq, 0, NULL, NULL);
    set_i(o->k_h2ht, 0, DP); set_i(o->k_h2ht, 1, HID);
    set_mem(o->k_h2ht, 2, o->W2); set_mem(o->k_h2ht, 3, o->W2TH);
    size_t g2[2] = {HID, DP}, l2[2] = {16, 16};
    pEnqueueNDRangeKernel(o->q, o->k_h2ht, 2, NULL, g2, l2, 0, NULL, NULL);
    set_i(o->k_h2ht, 0, HID); set_i(o->k_h2ht, 1, IN_PAD);
    set_mem(o->k_h2ht, 2, o->W3); set_mem(o->k_h2ht, 3, o->W3TH);
    size_t g3[2] = {IN_PAD, HID}, l3[2] = {16, 16};
    pEnqueueNDRangeKernel(o->q, o->k_h2ht, 2, NULL, g3, l3, 0, NULL, NULL);
}

/* float 主机数组 -> half 设备缓冲。 */
static int write_half(OCL* o, cl_mem m, const float* src, int n) {
    _Float16* t = (_Float16*)malloc((size_t)n * HALF);
    if (!t) return -1;
    for (int i = 0; i < n; i++) t[i] = (_Float16)src[i];
    int e = pEnqueueWriteBuffer(o->q, m, CL_TRUE, 0, (size_t)n * HALF, t, 0, NULL, NULL);
    free(t);
    return e;
}
static int read_half(OCL* o, cl_mem m, float* dst, int n) {
    _Float16* t = (_Float16*)malloc((size_t)n * HALF);
    if (!t) return -1;
    int e = pEnqueueReadBuffer(o->q, m, CL_TRUE, 0, (size_t)n * HALF, t, 0, NULL, NULL);
    if (!e) for (int i = 0; i < n; i++) dst[i] = (float)t[i];
    free(t);
    return e;
}

/* ---------- 前向 / 反向 ---------- */
static void decoder(OCL* o, int n) {
    gemm_h(o, o->ZTH, o->W2, o->Z2H, n, HID, DP);
    br_h(o, n, HID, o->Z2H, o->b2, o->H2H, o->H2TH);
    gemm_h(o, o->H2TH, o->W3, o->LOGIT, n, IN_PAD, HID);
}
static void forward(OCL* o, int n, int use_mu, unsigned seed, float beta) {
    gemm_h(o, o->XTH, o->W1, o->Z1H, n, HID, IN_PAD);
    br_h(o, n, HID, o->Z1H, o->b1, o->H1H, o->H1TH);
    gemm_h(o, o->H1TH, o->Wq, o->QH, n, Q, HID);
    if (use_mu) mu_z(o, n); else kl_sample(o, n, seed, beta);
    decoder(o, n);
}
static void backward(OCL* o, int n, float beta) {
    gemm_h(o, o->H2H, o->dLOGIT, o->dW3, HID, IN_PAD, n);
    gemm_h(o, o->dLOGITT, o->W3TH, o->dH2, n, HID, IN_PAD);
    relu_bwd_t(o, n);
    gemm_h(o, o->ZH, o->dPRE2, o->dW2, DP, HID, n);
    gemm_h(o, o->dPRE2T, o->W2TH, o->dZ, n, DP, HID);
    kl_bwd(o, n, beta);
    gemm_h(o, o->H1H, o->DQH, o->dWq, HID, Q, n);
    gemm_h(o, o->DQTH, o->WqTH, o->dH1, n, HID, Q);
    relu_bwd_h1(o, n);
    gemm_h(o, o->XH, o->dPRE1, o->dW1, IN_PAD, HID, n);
    colsum2(o, n, HID, o->dPRE1, o->db1, Q, o->DQH, o->dbq);
    colsum2(o, n, HID, o->dPRE2, o->db2, IN_PAD, o->dLOGIT, o->db3);
}
static void gather_h(OCL* o, const int* idx, int n) {
    pEnqueueWriteBuffer(o->q, o->IDX, CL_TRUE, 0, (size_t)n * 4, idx, 0, NULL, NULL);
    set_i(o->k_gather, 0, n); set_i(o->k_gather, 1, IN_PAD);
    set_mem(o->k_gather, 2, o->IDX); set_mem(o->k_gather, 3, o->XALL);
    set_mem(o->k_gather, 4, o->XH); set_mem(o->k_gather, 5, o->XTH);
    size_t g[2] = {(size_t)n, IN_PAD};
    pEnqueueNDRangeKernel(o->q, o->k_gather, 2, NULL, g, NULL, 0, NULL, NULL);
}
static void train_core(OCL* o, int n, float lr, int step, float beta) {
    forward(o, n, 0, o->seed++, beta);
    sigmoid_bce(o, n);
    backward(o, n, beta);
    adam(o, lr, step);
    cast_weights(o);
}

/* ---------- 导出接口 ---------- */
__declspec(dllexport) void* ocl_vae_create(int batch, const char* kernels_path) {
    if (batch <= 0 || batch % 128) return NULL;
    if (load_cl() != 0) return NULL;
    OCL* o = (OCL*)calloc(1, sizeof(OCL));
    o->batch = batch;
    cl_platform_id plat; cl_uint np = 0;
    if (pGetPlatformIDs(1, &plat, &np) != 0) return NULL;
    cl_device_id dev = NULL;
    if (pGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL) != 0) return NULL;
    cl_int e;
    o->ctx = pCreateContext(NULL, 1, &dev, NULL, NULL, &e);
    if (e != 0) return NULL;
    o->q = pCreateCommandQueue(o->ctx, dev, 0, &e);
    if (e != 0) return NULL;

    FILE* f = fopen(kernels_path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char* src = (char*)malloc((size_t)sz + 1);
    if (!src || fread(src, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); return NULL; }
    src[sz] = 0; fclose(f);
    cl_program prog = pCreateProgramWithSource(o->ctx, 1, (const char**)&src, NULL, &e);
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
    free(src);
    if (!(o->k_f2h = pCreateKernel(prog, "f2h", &e))) return NULL;
    if (!(o->k_f2ht = pCreateKernel(prog, "f2h_t", &e))) return NULL;
    if (!(o->k_split = pCreateKernel(prog, "split_ht", &e))) return NULL;
    if (!(o->k_h2f = pCreateKernel(prog, "h2f", &e))) return NULL;
    if (!(o->k_gemm_h = pCreateKernel(prog, "sgemm8h", &e))) return NULL;
    if (!(o->k_gemm_hf = pCreateKernel(prog, "sgemm8hf", &e))) return NULL;
    if (!(o->k_br_h = pCreateKernel(prog, "bias_relu_t_h", &e))) return NULL;
    if (!(o->k_rb_h = pCreateKernel(prog, "relu_bwd_h", &e))) return NULL;
    if (!(o->k_cs_h = pCreateKernel(prog, "colsum2_h", &e))) return NULL;
    if (!(o->k_adam8 = pCreateKernel(prog, "adam8", &e))) return NULL;
    if (!(o->k_gather = pCreateKernel(prog, "gather_rows_ht", &e))) return NULL;
    if (!(o->k_kl_s = pCreateKernel(prog, "vae_kl_sample", &e))) return NULL;
    if (!(o->k_bce = pCreateKernel(prog, "vae_sigmoid_bce", &e))) return NULL;
    if (!(o->k_kl_b = pCreateKernel(prog, "vae_kl_bwd", &e))) return NULL;
    if (!(o->k_rb_t = pCreateKernel(prog, "relu_bwd_t", &e))) return NULL;
    if (!(o->k_mu_z = pCreateKernel(prog, "vae_mu_z", &e))) return NULL;
    if (!(o->k_rand_z = pCreateKernel(prog, "vae_rand_z", &e))) return NULL;
    if (!(o->k_h2ht = pCreateKernel(prog, "h2h_t", &e))) return NULL;
    if (!(o->k_sig_out = pCreateKernel(prog, "vae_sigmoid_out", &e))) return NULL;

    const size_t B = (size_t)batch;
    /* 权重（fp16） */
    o->W1 = buf(o, (size_t)IN_PAD * HID * HALF, 1);  o->b1 = buf(o, HID * HALF, 1);
    o->Wq = buf(o, (size_t)HID * Q * HALF, 1);       o->bq = buf(o, Q * HALF, 1);
    o->W2 = buf(o, (size_t)DP * HID * HALF, 1);      o->b2 = buf(o, HID * HALF, 1);
    o->W3 = buf(o, (size_t)HID * IN_PAD * HALF, 1);  o->b3 = buf(o, IN_PAD * HALF, 1);
    /* Adam（fp16） */
    o->mW1 = buf(o, (size_t)IN_PAD * HID * HALF, 1); o->vW1 = buf(o, (size_t)IN_PAD * HID * HALF, 1);
    o->mb1 = buf(o, HID * HALF, 1);                  o->vb1 = buf(o, HID * HALF, 1);
    o->mWq = buf(o, (size_t)HID * Q * HALF, 1);      o->vWq = buf(o, (size_t)HID * Q * HALF, 1);
    o->mbq = buf(o, Q * HALF, 1);                    o->vbq = buf(o, Q * HALF, 1);
    o->mW2 = buf(o, (size_t)DP * HID * HALF, 1);     o->vW2 = buf(o, (size_t)DP * HID * HALF, 1);
    o->mb2 = buf(o, HID * HALF, 1);                  o->vb2 = buf(o, HID * HALF, 1);
    o->mW3 = buf(o, (size_t)HID * IN_PAD * HALF, 1); o->vW3 = buf(o, (size_t)HID * IN_PAD * HALF, 1);
    o->mb3 = buf(o, IN_PAD * HALF, 1);               o->vb3 = buf(o, IN_PAD * HALF, 1);
    /* 梯度（fp16） */
    o->dW1 = buf(o, (size_t)IN_PAD * HID * HALF, 0); o->db1 = buf(o, HID * HALF, 0);
    o->dWq = buf(o, (size_t)HID * Q * HALF, 0);      o->dbq = buf(o, Q * HALF, 0);
    o->dW2 = buf(o, (size_t)DP * HID * HALF, 0);     o->db2 = buf(o, HID * HALF, 0);
    o->dW3 = buf(o, (size_t)HID * IN_PAD * HALF, 0); o->db3 = buf(o, IN_PAD * HALF, 0);
    /* half 权重转置 */
    o->WqTH = buf(o, (size_t)Q * HID * HALF, 0);
    o->W2TH = buf(o, (size_t)HID * DP * HALF, 0);
    o->W3TH = buf(o, (size_t)IN_PAD * HID * HALF, 0);
    /* 激活/梯度 */
    o->XH = buf(o, B * IN_PAD * HALF, 0);   o->XTH = buf(o, (size_t)IN_PAD * B * HALF, 0);
    o->Z1H = buf(o, B * HID * HALF, 0);     o->H1H = buf(o, B * HID * HALF, 0);
    o->H1TH = buf(o, (size_t)HID * B * HALF, 0);
    o->QH = buf(o, B * Q * HALF, 0);
    o->ZH = buf(o, B * DP * HALF, 0);       o->ZTH = buf(o, (size_t)DP * B * HALF, 0);
    o->Z2H = buf(o, B * HID * HALF, 0);     o->H2H = buf(o, B * HID * HALF, 0);
    o->H2TH = buf(o, (size_t)HID * B * HALF, 0);
    o->LOGIT = buf(o, B * IN_PAD * HALF, 0); o->XHAT = buf(o, B * IN_PAD * HALF, 0);
    o->dLOGIT = buf(o, B * IN_PAD * HALF, 0); o->dLOGITT = buf(o, (size_t)IN_PAD * B * HALF, 0);
    o->dH2 = buf(o, B * HID * HALF, 0);     o->dPRE2 = buf(o, B * HID * HALF, 0);
    o->dPRE2T = buf(o, (size_t)HID * B * HALF, 0);
    o->dZ = buf(o, B * DP * HALF, 0);
    o->EPS = buf(o, B * DP * HALF, 0);
    o->DQH = buf(o, B * Q * HALF, 0);       o->DQTH = buf(o, (size_t)Q * B * HALF, 0);
    o->dH1 = buf(o, B * HID * HALF, 0);     o->dPRE1 = buf(o, B * HID * HALF, 0);
    /* 杂项 */
    o->X = buf(o, B * IN_PAD * 4, 0); o->XF = buf(o, B * IN_PAD * 4, 0);
    o->LOSS = buf(o, B * VAE_CH * 4, 0); o->IDX = buf(o, B * 4, 0);
    o->hx = (float*)calloc(B * IN_PAD, 4);
    if (!o->hx) return NULL;
    pFinish(o->q);
    return o;
}

__declspec(dllexport) int ocl_vae_set_weights(void* h, const float* w1, const float* b1,
                                              const float* wq, const float* bq,
                                              const float* w2, const float* b2,
                                              const float* w3, const float* b3) {
    OCL* o = (OCL*)h;
    if (!o) return -1;
    int e = 0;
    e |= write_half(o, o->W1, w1, IN_PAD * HID);
    e |= write_half(o, o->b1, b1, HID);
    e |= write_half(o, o->Wq, wq, HID * Q);
    e |= write_half(o, o->bq, bq, Q);
    e |= write_half(o, o->W2, w2, DP * HID);
    e |= write_half(o, o->b2, b2, HID);
    e |= write_half(o, o->W3, w3, HID * IN_PAD);
    e |= write_half(o, o->b3, b3, IN_PAD);
    cast_weights(o);
    pFinish(o->q);
    return e;
}

__declspec(dllexport) int ocl_vae_get_weights(void* h, float* w1, float* b1,
                                              float* wq, float* bq,
                                              float* w2, float* b2,
                                              float* w3, float* b3) {
    OCL* o = (OCL*)h;
    if (!o) return -1;
    int e = 0;
    e |= read_half(o, o->W1, w1, IN_PAD * HID);
    e |= read_half(o, o->b1, b1, HID);
    e |= read_half(o, o->Wq, wq, HID * Q);
    e |= read_half(o, o->bq, bq, Q);
    e |= read_half(o, o->W2, w2, DP * HID);
    e |= read_half(o, o->b2, b2, HID);
    e |= read_half(o, o->W3, w3, HID * IN_PAD);
    e |= read_half(o, o->b3, b3, IN_PAD);
    return e;
}

__declspec(dllexport) int ocl_vae_load_dataset(void* h, const float* x, int n) {
    OCL* o = (OCL*)h;
    if (!o || n <= 0) return -1;
    if (o->ds_n != n || !o->XALL) {
        o->XALL = buf(o, (size_t)n * IN_PAD * HALF, 0);
        o->ds_n = n;
        if (!o->XALL) return -2;
    }
    _Float16* hb = (_Float16*)calloc((size_t)n * IN_PAD, HALF);
    if (!hb) return -3;
    for (int i = 0; i < n; i++) {
        const float* s = x + (size_t)i * IN_DIM;
        _Float16* d = hb + (size_t)i * IN_PAD;
        for (int j = 0; j < IN_DIM; j++) d[j] = (_Float16)s[j];
    }
    int e = pEnqueueWriteBuffer(o->q, o->XALL, CL_TRUE, 0, (size_t)n * IN_PAD * HALF, hb, 0, NULL, NULL);
    free(hb);
    return e;
}

__declspec(dllexport) int ocl_vae_train_step_idx(void* h, const int* idx, int n, float lr, int step, float beta) {
    OCL* o = (OCL*)h;
    if (!o || !o->ds_n || n <= 0 || n > o->batch || n % 128) return -1;
    gather_h(o, idx, n);
    train_core(o, n, lr, step, beta);
    return 0;
}

__declspec(dllexport) void ocl_vae_reset_loss(void* h) {
    OCL* o = (OCL*)h;
    if (!o) return;
    float z = 0.0f;
    pEnqueueFillBuffer(o->q, o->LOSS, &z, sizeof(float), 0, (size_t)o->batch * VAE_CH * 4, 0, NULL, NULL);
}

__declspec(dllexport) float ocl_vae_read_loss(void* h) {
    OCL* o = (OCL*)h;
    if (!o) return -1.0f;
    pFinish(o->q);
    const int cnt = o->batch * VAE_CH;
    float* bl = (float*)malloc((size_t)cnt * 4);
    pEnqueueReadBuffer(o->q, o->LOSS, CL_TRUE, 0, (size_t)cnt * 4, bl, 0, NULL, NULL);
    double s = 0;
    for (int i = 0; i < cnt; i++) s += bl[i];
    free(bl);
    return (float)s;
}

/* 输出：h2f(XHAT) -> 读回前 784 列。 */
static int read_pixels(OCL* o, int n, float* out) {
    set_i(o->k_h2f, 0, n * IN_PAD);
    set_mem(o->k_h2f, 1, o->XHAT); set_mem(o->k_h2f, 2, o->XF);
    size_t gc = (size_t)((n * IN_PAD + 255) / 256 * 256);
    pEnqueueNDRangeKernel(o->q, o->k_h2f, 1, NULL, &gc, NULL, 0, NULL, NULL);
    pFinish(o->q);
    int e = pEnqueueReadBuffer(o->q, o->XF, CL_TRUE, 0, (size_t)n * IN_PAD * 4, o->hx, 0, NULL, NULL);
    if (e) return e;
    for (int i = 0; i < n; i++)
        memcpy(out + (size_t)i * IN_DIM, o->hx + (size_t)i * IN_PAD, IN_DIM * 4);
    return 0;
}

__declspec(dllexport) int ocl_vae_reconstruct(void* h, const float* x, int n, float* out) {
    OCL* o = (OCL*)h;
    if (!o || n <= 0 || n > o->batch || n % 128) return -1;
    for (int i = 0; i < n; i++) {
        memcpy(o->hx + (size_t)i * IN_PAD, x + (size_t)i * IN_DIM, IN_DIM * 4);
        memset(o->hx + (size_t)i * IN_PAD + IN_DIM, 0, (IN_PAD - IN_DIM) * 4);
    }
    if (pEnqueueWriteBuffer(o->q, o->X, CL_TRUE, 0, (size_t)n * IN_PAD * 4, o->hx, 0, NULL, NULL)) return -1;
    split_h(o, o->X, n);
    forward(o, n, 1, 0, 1.0f);
    sigmoid_out(o, n, 1.0f);
    return read_pixels(o, n, out);
}

__declspec(dllexport) int ocl_vae_generate(void* h, int n, int seed, float temp, float* out) {
    OCL* o = (OCL*)h;
    if (!o || n <= 0 || n > o->batch || n % 128) return -1;
    rand_z(o, n, (unsigned)seed);
    decoder(o, n);
    sigmoid_out(o, n, temp);
    return read_pixels(o, n, out);
}

/* 编码得到 mu（n×D，float）。用于统计聚合后验，改善采样。 */
__declspec(dllexport) int ocl_vae_encode_mu(void* h, const float* x, int n, float* out_mu) {
    OCL* o = (OCL*)h;
    if (!o || !x || !out_mu || n <= 0 || n > o->batch || n % 128) return -1;
    for (int i = 0; i < n; i++) {
        memcpy(o->hx + (size_t)i * IN_PAD, x + (size_t)i * IN_DIM, IN_DIM * 4);
        memset(o->hx + (size_t)i * IN_PAD + IN_DIM, 0, (IN_PAD - IN_DIM) * 4);
    }
    if (pEnqueueWriteBuffer(o->q, o->X, CL_TRUE, 0, (size_t)n * IN_PAD * 4, o->hx, 0, NULL, NULL)) return -1;
    split_h(o, o->X, n);
    /* 仅编码器：X -> H1 -> Q(mu||logvar) */
    gemm_h(o, o->XTH, o->W1, o->Z1H, n, HID, IN_PAD);
    br_h(o, n, HID, o->Z1H, o->b1, o->H1H, o->H1TH);
    gemm_h(o, o->H1TH, o->Wq, o->QH, n, Q, HID);
    /* half QH -> float，取前 D 列 */
    set_i(o->k_h2f, 0, n * Q);
    set_mem(o->k_h2f, 1, o->QH); set_mem(o->k_h2f, 2, o->XF);
    size_t gc = (size_t)((n * Q + 255) / 256 * 256);
    pEnqueueNDRangeKernel(o->q, o->k_h2f, 1, NULL, &gc, NULL, 0, NULL, NULL);
    pFinish(o->q);
    float* q = (float*)malloc((size_t)n * Q * 4);
    if (!q) return -2;
    int e = pEnqueueReadBuffer(o->q, o->XF, CL_TRUE, 0, (size_t)n * Q * 4, q, 0, NULL, NULL);
    if (!e)
        for (int i = 0; i < n; i++)
            memcpy(out_mu + (size_t)i * D, q + (size_t)i * Q, (size_t)D * 4);
    free(q);
    return e;
}

/* 给定 z（n×D）直接解码生成，绕开 N(0,1) 先验，可用聚合后验采样。 */
__declspec(dllexport) int ocl_vae_generate_z(void* h, const float* z, int n, float temp, float* out) {
    OCL* o = (OCL*)h;
    if (!o || !z || n <= 0 || n > o->batch) return -1;
    _Float16* zh = (_Float16*)calloc((size_t)n * DP, HALF);
    _Float16* zt = (_Float16*)calloc((size_t)DP * n, HALF);
    if (!zh || !zt) { free(zh); free(zt); return -2; }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < D; j++) {
            const _Float16 v = (_Float16)z[(size_t)i * D + j];
            zh[(size_t)i * DP + j] = v;
            zt[(size_t)j * n + i] = v;
        }
    pEnqueueWriteBuffer(o->q, o->ZH, CL_TRUE, 0, (size_t)n * DP * HALF, zh, 0, NULL, NULL);
    pEnqueueWriteBuffer(o->q, o->ZTH, CL_TRUE, 0, (size_t)DP * n * HALF, zt, 0, NULL, NULL);
    free(zh); free(zt);
    decoder(o, n);
    sigmoid_out(o, n, temp);
    return read_pixels(o, n, out);
}

__declspec(dllexport) void ocl_vae_destroy(void* h) {
    OCL* o = (OCL*)h;
    if (!o) return;
    free(o->hx);
    free(o);
}
