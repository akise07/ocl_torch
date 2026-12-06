/* 通用 OpenCL 层堆叠引擎宿主。
 *
 * 与 ocl_mlp.c/ocl_vae.c 固定参数不同，这里层数、维度、激活全部运行时传入，
 * OpenCL 源码也由 Python 按层维度特化生成后传入并实时编译。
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

typedef struct {
    int in_real, in_pad, out_real, out_pad, act;
    cl_mem W, b, W_TH;
    cl_mem dW, db, mW, vW, mb, vb;
} Layer;

typedef struct {
    cl_context ctx; cl_command_queue q;
    cl_kernel k_f2h, k_h2f, k_split, k_gemm_h, k_gemm_hf, k_h2ht;
    cl_kernel k_gather, k_glab, k_colsum, k_softmax, k_argmax, k_adam;
    cl_kernel k_mse;
    int batch, nlayers, in_real, out_real, loss_kind;
    Layer* L;
    cl_mem *A, *AT, *Z, *dA, *dZ, *dZT;
    cl_kernel *k_act, *k_actb;
    cl_mem XH, XTH, XALL, YALL, IDX, X, Y, PRED, LOSS, LOGITS, YF;
    int ds_n;
    float* hx;
    float* wpad;
    float* bpad;
    int maxw, maxb, maxout;
} NET;

static cl_mem buf(NET* o, size_t bytes, int zero) {
    cl_int e; cl_mem m = pCreateBuffer(o->ctx, CL_MEM_READ_WRITE, (cl_ulong)bytes, NULL, &e);
    if (e != 0) return NULL;
    if (zero) { unsigned char z = 0; pEnqueueFillBuffer(o->q, m, &z, 1, 0, bytes, 0, NULL, NULL); }
    return m;
}
static void set_mem(cl_kernel k, cl_uint i, cl_mem m) { pSetKernelArg(k, i, sizeof(cl_mem), &m); }
static void set_i(cl_kernel k, cl_uint i, int v) { cl_int x = v; pSetKernelArg(k, i, sizeof(cl_int), &x); }
static void set_f(cl_kernel k, cl_uint i, float v) { pSetKernelArg(k, i, sizeof(float), &v); }

/* ---------- 通用算子 ---------- */
static void k_f2h(NET* o, cl_mem src, cl_mem dst, int n) {
    set_i(o->k_f2h, 0, n); set_mem(o->k_f2h, 1, src); set_mem(o->k_f2h, 2, dst);
    size_t g = (size_t)((n + 255) / 256 * 256);
    pEnqueueNDRangeKernel(o->q, o->k_f2h, 1, NULL, &g, NULL, 0, NULL, NULL);
}
static void k_h2f(NET* o, cl_mem src, cl_mem dst, int n) {
    set_i(o->k_h2f, 0, n); set_mem(o->k_h2f, 1, src); set_mem(o->k_h2f, 2, dst);
    size_t g = (size_t)((n + 255) / 256 * 256);
    pEnqueueNDRangeKernel(o->q, o->k_h2f, 1, NULL, &g, NULL, 0, NULL, NULL);
}
static void k_split(NET* o, cl_mem src, cl_mem dst, cl_mem dstT, int rows, int cols) {
    set_i(o->k_split, 0, rows); set_i(o->k_split, 1, cols);
    set_mem(o->k_split, 2, src); set_mem(o->k_split, 3, dst); set_mem(o->k_split, 4, dstT);
    size_t g[2] = {(size_t)rows, (size_t)cols};
    pEnqueueNDRangeKernel(o->q, o->k_split, 2, NULL, g, NULL, 0, NULL, NULL);
}
static void k_gemm(NET* o, cl_mem AT, cl_mem B, cl_mem C, int M, int N, int K) {
    set_i(o->k_gemm_h, 0, M); set_i(o->k_gemm_h, 1, N); set_i(o->k_gemm_h, 2, K);
    set_mem(o->k_gemm_h, 3, AT); set_mem(o->k_gemm_h, 4, B); set_mem(o->k_gemm_h, 5, C);
    size_t g[2] = {(size_t)(N / 128 * 16), (size_t)(M / 128 * 16)}, l[2] = {16, 16};
    pEnqueueNDRangeKernel(o->q, o->k_gemm_h, 2, NULL, g, l, 0, NULL, NULL);
}
static void k_gemm_f(NET* o, cl_mem AT, cl_mem B, cl_mem C, int M, int N, int K) {
    set_i(o->k_gemm_hf, 0, M); set_i(o->k_gemm_hf, 1, N); set_i(o->k_gemm_hf, 2, K);
    set_mem(o->k_gemm_hf, 3, AT); set_mem(o->k_gemm_hf, 4, B); set_mem(o->k_gemm_hf, 5, C);
    size_t g[2] = {(size_t)(N / 128 * 16), (size_t)(M / 128 * 16)}, l[2] = {16, 16};
    pEnqueueNDRangeKernel(o->q, o->k_gemm_hf, 2, NULL, g, l, 0, NULL, NULL);
}
static void k_act_fwd(NET* o, int i, int M) {
    Layer* L = &o->L[i];
    set_i(o->k_act[i], 0, M); set_mem(o->k_act[i], 1, o->Z[i]);
    set_mem(o->k_act[i], 2, L->b); set_mem(o->k_act[i], 3, o->A[i]); set_mem(o->k_act[i], 4, o->AT[i]);
    size_t g[2] = {(size_t)M, (size_t)L->out_pad};
    pEnqueueNDRangeKernel(o->q, o->k_act[i], 2, NULL, g, NULL, 0, NULL, NULL);
}
static void k_act_bwd(NET* o, int i, int M) {
    Layer* L = &o->L[i];
    set_i(o->k_actb[i], 0, M); set_mem(o->k_actb[i], 1, o->dA[i]);
    set_mem(o->k_actb[i], 2, o->A[i]); set_mem(o->k_actb[i], 3, o->dZ[i]); set_mem(o->k_actb[i], 4, o->dZT[i]);
    size_t g[2] = {(size_t)M, (size_t)L->out_pad};
    pEnqueueNDRangeKernel(o->q, o->k_actb[i], 2, NULL, g, NULL, 0, NULL, NULL);
}
static void k_colsum(NET* o, int M, int N, cl_mem X, cl_mem out) {
    set_i(o->k_colsum, 0, M); set_i(o->k_colsum, 1, N);
    set_mem(o->k_colsum, 2, X); set_mem(o->k_colsum, 3, out);
    size_t g = (size_t)(N / 32) * 256, l = 256;
    pEnqueueNDRangeKernel(o->q, o->k_colsum, 1, NULL, &g, &l, 0, NULL, NULL);
}
static void k_softmax(NET* o, int M) {
    Layer* L = &o->L[o->nlayers - 1];
    set_i(o->k_softmax, 0, M); set_i(o->k_softmax, 1, L->out_pad); set_i(o->k_softmax, 2, L->out_real);
    set_mem(o->k_softmax, 3, o->Z[o->nlayers - 1]); set_mem(o->k_softmax, 4, L->b);
    set_mem(o->k_softmax, 5, o->Y); set_mem(o->k_softmax, 6, o->dZ[o->nlayers - 1]);
    set_mem(o->k_softmax, 7, o->dZT[o->nlayers - 1]); set_mem(o->k_softmax, 8, o->LOSS);
    size_t g = (size_t)M;
    pEnqueueNDRangeKernel(o->q, o->k_softmax, 1, NULL, &g, NULL, 0, NULL, NULL);
}
static void k_argmax(NET* o, int M) {
    Layer* L = &o->L[o->nlayers - 1];
    set_i(o->k_argmax, 0, M); set_i(o->k_argmax, 1, L->out_pad); set_i(o->k_argmax, 2, L->out_real);
    set_mem(o->k_argmax, 3, o->Z[o->nlayers - 1]); set_mem(o->k_argmax, 4, L->b);
    set_mem(o->k_argmax, 5, o->PRED);
    size_t g = (size_t)M;
    pEnqueueNDRangeKernel(o->q, o->k_argmax, 1, NULL, &g, NULL, 0, NULL, NULL);
}
/* 回归（MSE）最后一层梯度。 */
static void k_mse(NET* o, int M) {
    Layer* L = &o->L[o->nlayers - 1];
    set_i(o->k_mse, 0, M); set_i(o->k_mse, 1, L->out_pad); set_i(o->k_mse, 2, L->out_real);
    set_mem(o->k_mse, 3, o->Z[o->nlayers - 1]); set_mem(o->k_mse, 4, L->b);
    set_mem(o->k_mse, 5, o->YF);
    set_mem(o->k_mse, 6, o->dZ[o->nlayers - 1]); set_mem(o->k_mse, 7, o->dZT[o->nlayers - 1]);
    set_mem(o->k_mse, 8, o->LOSS);
    size_t g = (size_t)M;
    pEnqueueNDRangeKernel(o->q, o->k_mse, 1, NULL, &g, NULL, 0, NULL, NULL);
}
static void k_adam(NET* o, cl_mem w, cl_mem gr, cl_mem m, cl_mem v, int n,
                   float lr, float bc1, float bc2) {
    set_i(o->k_adam, 0, n); set_mem(o->k_adam, 1, w); set_mem(o->k_adam, 2, gr);
    set_mem(o->k_adam, 3, m); set_mem(o->k_adam, 4, v);
    set_f(o->k_adam, 5, lr); set_f(o->k_adam, 6, 0.9f); set_f(o->k_adam, 7, 0.999f);
    set_f(o->k_adam, 8, 1e-6f); set_f(o->k_adam, 9, bc1); set_f(o->k_adam, 10, bc2);
    size_t gsz = (size_t)((n + 255) / 256 * 256);
    pEnqueueNDRangeKernel(o->q, o->k_adam, 1, NULL, &gsz, NULL, 0, NULL, NULL);
}

/* 把 half 权重转置成 half 转置矩阵（反向 GEMM 用）。 */
static void cast_weights(NET* o) {
    for (int i = 0; i < o->nlayers; i++) {
        Layer* L = &o->L[i];
        set_i(o->k_h2ht, 0, L->in_pad); set_i(o->k_h2ht, 1, L->out_pad);
        set_mem(o->k_h2ht, 2, L->W); set_mem(o->k_h2ht, 3, L->W_TH);
        size_t gt[2] = {(size_t)((L->out_pad + 15) / 16 * 16), (size_t)((L->in_pad + 15) / 16 * 16)};
        size_t lt[2] = {16, 16};
        pEnqueueNDRangeKernel(o->q, o->k_h2ht, 2, NULL, gt, lt, 0, NULL, NULL);
    }
}

/* float 主机数组 -> half 设备缓冲。 */
static int write_half(NET* o, cl_mem m, const float* src, int n) {
    _Float16* t = (_Float16*)malloc((size_t)n * HALF);
    if (!t) return -1;
    for (int i = 0; i < n; i++) t[i] = (_Float16)src[i];
    int e = pEnqueueWriteBuffer(o->q, m, CL_TRUE, 0, (size_t)n * HALF, t, 0, NULL, NULL);
    free(t);
    return e;
}
static int read_half(NET* o, cl_mem m, float* dst, int n) {
    _Float16* t = (_Float16*)malloc((size_t)n * HALF);
    if (!t) return -1;
    int e = pEnqueueReadBuffer(o->q, m, CL_TRUE, 0, (size_t)n * HALF, t, 0, NULL, NULL);
    if (!e) for (int i = 0; i < n; i++) dst[i] = (float)t[i];
    free(t);
    return e;
}

static void gather_h(NET* o, const int* idx, int n, int need_labels) {
    pEnqueueWriteBuffer(o->q, o->IDX, CL_TRUE, 0, (size_t)n * 4, idx, 0, NULL, NULL);
    set_i(o->k_gather, 0, n); set_i(o->k_gather, 1, o->L[0].in_pad);
    set_mem(o->k_gather, 2, o->IDX); set_mem(o->k_gather, 3, o->XALL);
    set_mem(o->k_gather, 4, o->XH); set_mem(o->k_gather, 5, o->XTH);
    size_t g[2] = {(size_t)n, (size_t)o->L[0].in_pad};
    pEnqueueNDRangeKernel(o->q, o->k_gather, 2, NULL, g, NULL, 0, NULL, NULL);
    if (need_labels) {
        set_i(o->k_glab, 0, n); set_mem(o->k_glab, 1, o->IDX);
        set_mem(o->k_glab, 2, o->YALL); set_mem(o->k_glab, 3, o->Y);
        size_t g1 = (size_t)n;
        pEnqueueNDRangeKernel(o->q, o->k_glab, 1, NULL, &g1, NULL, 0, NULL, NULL);
    }
}

static void forward_net(NET* o, int n) {
    for (int i = 0; i < o->nlayers; i++) {
        Layer* L = &o->L[i];
        cl_mem inT = (i == 0) ? o->XTH : o->AT[i - 1];
        k_gemm(o, inT, L->W, o->Z[i], n, L->out_pad, L->in_pad);
        if (i < o->nlayers - 1) k_act_fwd(o, i, n);
    }
}

static void backward_net(NET* o, int n, float lr, int step) {
    if (o->loss_kind == 1) k_mse(o, n);
    else k_softmax(o, n);
    for (int i = o->nlayers - 1; i >= 0; i--) {
        Layer* L = &o->L[i];
        if (i > 0) {
            k_gemm(o, o->dZT[i], L->W_TH, o->dA[i - 1], n, o->L[i - 1].out_pad, L->out_pad);
            k_act_bwd(o, i - 1, n);
        }
        cl_mem prev = (i == 0) ? o->XH : o->A[i - 1];
        k_gemm(o, prev, o->dZ[i], L->dW, L->in_pad, L->out_pad, n);
        k_colsum(o, n, L->out_pad, o->dZ[i], L->db);
    }
    if (step < 1) step = 1;
    const float bc1 = 1.0f - (float)pow(0.9, step), bc2 = 1.0f - (float)pow(0.999, step);
    for (int i = 0; i < o->nlayers; i++) {
        Layer* L = &o->L[i];
        k_adam(o, L->W, L->dW, L->mW, L->vW, L->in_pad * L->out_pad, lr, bc1, bc2);
        k_adam(o, L->b, L->db, L->mb, L->vb, L->out_pad, lr, bc1, bc2);
    }
    cast_weights(o);
}

static int pad128(int n) { return (n + 127) / 128 * 128; }

__declspec(dllexport) void* ocl_net_create(int batch, int nlayers, const int* dims,
                                           const int* acts, int loss_kind, const char* src) {
    if (batch <= 0 || batch % 128 || nlayers <= 0 || !dims || !acts || !src) return NULL;
    if (load_cl() != 0) return NULL;
    NET* o = (NET*)calloc(1, sizeof(NET));
    if (!o) return NULL;
    o->batch = batch; o->nlayers = nlayers; o->loss_kind = loss_kind;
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
    MK(o->k_gemm_h, "sgemm8h");
    MK(o->k_gemm_hf, "sgemm8hf");
    MK(o->k_h2ht, "h2h_t");
    MK(o->k_gather, "gather_rows_ht");
    MK(o->k_glab, "gather_labels");
    MK(o->k_colsum, "colsum_h");
    MK(o->k_softmax, "softmax_ce_h");
    MK(o->k_argmax, "argmaxN_h");
    MK(o->k_mse, "mse_grad_h");
    MK(o->k_adam, "adam_buf");
#undef MK

    o->L = (Layer*)calloc((size_t)nlayers, sizeof(Layer));
    o->A = (cl_mem*)calloc((size_t)nlayers, sizeof(cl_mem));
    o->AT = (cl_mem*)calloc((size_t)nlayers, sizeof(cl_mem));
    o->Z = (cl_mem*)calloc((size_t)nlayers, sizeof(cl_mem));
    o->dA = (cl_mem*)calloc((size_t)nlayers, sizeof(cl_mem));
    o->dZ = (cl_mem*)calloc((size_t)nlayers, sizeof(cl_mem));
    o->dZT = (cl_mem*)calloc((size_t)nlayers, sizeof(cl_mem));
    o->k_act = (cl_kernel*)calloc((size_t)nlayers, sizeof(cl_kernel));
    o->k_actb = (cl_kernel*)calloc((size_t)nlayers, sizeof(cl_kernel));
    if (!o->L || !o->A || !o->AT || !o->Z || !o->dA || !o->dZ || !o->dZT
        || !o->k_act || !o->k_actb) return NULL;

    const size_t B = (size_t)batch;
    o->in_real = dims[0];
    o->out_real = dims[2 * nlayers - 1];
    o->maxw = 0; o->maxb = 0; o->maxout = 0;
    for (int i = 0; i < nlayers; i++) {
        Layer* L = &o->L[i];
        L->in_real = dims[2 * i]; L->out_real = dims[2 * i + 1];
        L->in_pad = pad128(L->in_real); L->out_pad = pad128(L->out_real);
        L->act = acts[i];
        if (i > 0 && o->L[i - 1].out_pad != L->in_pad) return NULL;
        size_t wn = (size_t)L->in_pad * L->out_pad;
        if ((int)wn > o->maxw) o->maxw = (int)wn;
        if (L->out_pad > o->maxb) o->maxb = L->out_pad;
        if (L->out_pad > o->maxout) o->maxout = L->out_pad;
        L->W = buf(o, wn * HALF, 1);
        L->b = buf(o, (size_t)L->out_pad * HALF, 1);
        L->dW = buf(o, wn * HALF, 0);
        L->db = buf(o, (size_t)L->out_pad * HALF, 0);
        L->mW = buf(o, wn * HALF, 1); L->vW = buf(o, wn * HALF, 1);
        L->mb = buf(o, (size_t)L->out_pad * HALF, 1); L->vb = buf(o, (size_t)L->out_pad * HALF, 1);
        L->W_TH = buf(o, wn * HALF, 0);
        size_t an = B * (size_t)L->out_pad;
        o->A[i] = buf(o, an * HALF, 0);
        o->AT[i] = buf(o, an * HALF, 0);
        o->Z[i] = buf(o, an * HALF, 0);
        o->dA[i] = buf(o, an * HALF, 0);
        o->dZ[i] = buf(o, an * HALF, 0);
        o->dZT[i] = buf(o, an * HALF, 0);
        if (!L->W || !L->b || !L->W_TH || !o->A[i] || !o->AT[i] || !o->Z[i]
            || !o->dA[i] || !o->dZ[i] || !o->dZT[i]) return NULL;
    }
    /* 隐藏层的特化激活内核（命名 act_fwd_i / act_bwd_i）。 */
    for (int i = 0; i < nlayers - 1; i++) {
        char nm[32];
        snprintf(nm, sizeof(nm), "act_fwd_%d", i);
        o->k_act[i] = pCreateKernel(prog, nm, &e);
        if (!o->k_act[i]) return NULL;
        snprintf(nm, sizeof(nm), "act_bwd_%d", i);
        o->k_actb[i] = pCreateKernel(prog, nm, &e);
        if (!o->k_actb[i]) return NULL;
    }

    size_t in_pad0 = (size_t)o->L[0].in_pad;
    o->XH = buf(o, B * in_pad0 * HALF, 0);
    o->XTH = buf(o, B * in_pad0 * HALF, 0);
    o->X = buf(o, B * in_pad0 * 4, 0);
    o->Y = buf(o, B * 4, 0);
    o->PRED = buf(o, B * 4, 0);
    o->LOSS = buf(o, B * 4, 0);
    o->LOGITS = buf(o, B * (size_t)o->maxout * 4, 0);
    o->YF = buf(o, B * (size_t)o->maxout * 4, 1);
    o->hx = (float*)calloc(B * in_pad0, 4);
    o->wpad = (float*)calloc((size_t)o->maxw, 4);
    o->bpad = (float*)calloc((size_t)o->maxb, 4);
    if (!o->XH || !o->XTH || !o->X || !o->Y || !o->PRED || !o->LOSS || !o->LOGITS
        || !o->hx || !o->wpad || !o->bpad) return NULL;
    pFinish(o->q);
    return o;
}

__declspec(dllexport) void ocl_net_destroy(void* h) {
    NET* o = (NET*)h;
    if (!o) return;
    free(o->hx); free(o->wpad); free(o->bpad);
    /* 设备缓冲/内核在进程退出时回收 */
    free(o);
}

/* wbuf/bbuf 按层依次拼接真实维度（W: in_real×out_real，b: out_real）。 */
__declspec(dllexport) int ocl_net_set_weights(void* h, const float* wbuf, const float* bbuf) {
    NET* o = (NET*)h;
    if (!o || !wbuf || !bbuf) return -1;
    int woff = 0, boff = 0;
    for (int i = 0; i < o->nlayers; i++) {
        Layer* L = &o->L[i];
        size_t wn = (size_t)L->in_pad * L->out_pad;
        memset(o->wpad, 0, wn * 4);
        for (int r = 0; r < L->in_real; r++)
            memcpy(o->wpad + (size_t)r * L->out_pad,
                   wbuf + woff + (size_t)r * L->out_real, (size_t)L->out_real * 4);
        woff += L->in_real * L->out_real;
        memset(o->bpad, 0, (size_t)L->out_pad * 4);
        memcpy(o->bpad, bbuf + boff, (size_t)L->out_real * 4);
        boff += L->out_real;
        int e = 0;
        e |= write_half(o, L->W, o->wpad, (int)wn);
        e |= write_half(o, L->b, o->bpad, L->out_pad);
        if (e) return e;
    }
    cast_weights(o);
    pFinish(o->q);
    return 0;
}

__declspec(dllexport) int ocl_net_get_weights(void* h, float* wbuf, float* bbuf) {
    NET* o = (NET*)h;
    if (!o || !wbuf || !bbuf) return -1;
    int woff = 0, boff = 0;
    for (int i = 0; i < o->nlayers; i++) {
        Layer* L = &o->L[i];
        size_t wn = (size_t)L->in_pad * L->out_pad;
        int e = read_half(o, L->W, o->wpad, (int)wn);
        if (e) return e;
        for (int r = 0; r < L->in_real; r++)
            memcpy(wbuf + woff + (size_t)r * L->out_real,
                   o->wpad + (size_t)r * L->out_pad, (size_t)L->out_real * 4);
        woff += L->in_real * L->out_real;
        e = read_half(o, L->b, o->bpad, L->out_pad);
        if (e) return e;
        memcpy(bbuf + boff, o->bpad, (size_t)L->out_real * 4);
        boff += L->out_real;
    }
    return 0;
}

/* 数据集以真实维度传入，宿主补齐到 in_pad 并转 half 常驻显存。 */
__declspec(dllexport) int ocl_net_load_dataset(void* h, const float* x, int n) {
    NET* o = (NET*)h;
    if (!o || n <= 0) return -1;
    const int in_real = o->L[0].in_real, in_pad = o->L[0].in_pad;
    if (o->ds_n != n || !o->XALL) {
        o->XALL = buf(o, (size_t)n * in_pad * HALF, 0);
        o->YALL = buf(o, (size_t)n * 4, 0);
        o->IDX = buf(o, (size_t)o->batch * 4, 0);
        o->ds_n = n;
        if (!o->XALL || !o->YALL || !o->IDX) return -2;
    }
    _Float16* hb = (_Float16*)calloc((size_t)n * in_pad, HALF);
    if (!hb) return -3;
    for (int i = 0; i < n; i++) {
        const float* s = x + (size_t)i * in_real;
        _Float16* d = hb + (size_t)i * in_pad;
        for (int j = 0; j < in_real; j++) d[j] = (_Float16)s[j];
    }
    int e = pEnqueueWriteBuffer(o->q, o->XALL, CL_TRUE, 0, (size_t)n * in_pad * HALF, hb, 0, NULL, NULL);
    free(hb);
    return e;
}

__declspec(dllexport) int ocl_net_load_labels(void* h, const int* y) {
    NET* o = (NET*)h;
    if (!o || !o->ds_n || !y) return -1;
    return pEnqueueWriteBuffer(o->q, o->YALL, CL_TRUE, 0, (size_t)o->ds_n * 4, y, 0, NULL, NULL);
}

__declspec(dllexport) int ocl_net_train_step_idx(void* h, const int* idx, int n, float lr, int step) {
    NET* o = (NET*)h;
    if (!o || !o->ds_n || n <= 0 || n > o->batch || n % 128) return -1;
    gather_h(o, idx, n, 1);
    forward_net(o, n);
    backward_net(o, n, lr, step);
    return 0;
}

__declspec(dllexport) int ocl_net_predict_idx(void* h, const int* idx, int n, int* out) {
    NET* o = (NET*)h;
    if (!o || !o->ds_n || n <= 0 || n > o->batch || n % 128) return -1;
    gather_h(o, idx, n, 0);
    forward_net(o, n);
    k_argmax(o, n);
    return pEnqueueReadBuffer(o->q, o->PRED, CL_TRUE, 0, (size_t)n * 4, out, 0, NULL, NULL);
}

/* 直接输入（真实维度）前向，用于推理。 */
static int upload_x(NET* o, const float* x, int n) {
    const int in_real = o->L[0].in_real, in_pad = o->L[0].in_pad;
    memset(o->hx, 0, (size_t)n * in_pad * 4);
    for (int r = 0; r < n; r++)
        memcpy(o->hx + (size_t)r * in_pad, x + (size_t)r * in_real, (size_t)in_real * 4);
    int e = pEnqueueWriteBuffer(o->q, o->X, CL_TRUE, 0, (size_t)n * in_pad * 4, o->hx, 0, NULL, NULL);
    if (e) return e;
    k_split(o, o->X, o->XH, o->XTH, n, in_pad);
    return 0;
}

__declspec(dllexport) int ocl_net_predict(void* h, const float* x, int n, int* out) {
    NET* o = (NET*)h;
    if (!o || n <= 0 || n > o->batch || n % 128) return -1;
    if (upload_x(o, x, n) != 0) return -1;
    forward_net(o, n);
    k_argmax(o, n);
    return pEnqueueReadBuffer(o->q, o->PRED, CL_TRUE, 0, (size_t)n * 4, out, 0, NULL, NULL);
}

__declspec(dllexport) int ocl_net_logits(void* h, const float* x, int n, float* out) {
    NET* o = (NET*)h;
    if (!o || n <= 0 || n > o->batch || n % 128) return -1;
    if (upload_x(o, x, n) != 0) return -1;
    forward_net(o, n);
    Layer* L = &o->L[o->nlayers - 1];
    k_h2f(o, o->Z[o->nlayers - 1], o->LOGITS, n * L->out_pad);
    pFinish(o->q);
    float* z = (float*)malloc((size_t)n * L->out_pad * 4);
    if (!z) return -2;
    int e = pEnqueueReadBuffer(o->q, o->LOGITS, CL_TRUE, 0, (size_t)n * L->out_pad * 4, z, 0, NULL, NULL);
    if (e) { free(z); return e; }
    float* bp = o->bpad;
    e = read_half(o, L->b, bp, L->out_pad);
    if (e) { free(z); return e; }
    for (int i = 0; i < n; i++)
        for (int c = 0; c < L->out_real; c++)
            out[i * L->out_real + c] = z[i * L->out_pad + c] + bp[c];
    free(z);
    return 0;
}

/* 直接输入/目标训练一步（回归用，x/y 为真实维度，n 为 128 的倍数且 ≤batch）。 */
__declspec(dllexport) int ocl_net_train_direct(void* h, const float* x, const float* y,
                                               int n, float lr, int step) {
    NET* o = (NET*)h;
    if (!o || !x || !y || n <= 0 || n > o->batch || n % 128) return -1;
    if (upload_x(o, x, n) != 0) return -1;
    Layer* L = &o->L[o->nlayers - 1];
    float* tb = (float*)calloc((size_t)n * L->out_pad, 4);
    if (!tb) return -2;
    for (int i = 0; i < n; i++)
        memcpy(tb + (size_t)i * L->out_pad, y + (size_t)i * L->out_real,
               (size_t)L->out_real * 4);
    int e = pEnqueueWriteBuffer(o->q, o->YF, CL_TRUE, 0,
                                (size_t)n * L->out_pad * 4, tb, 0, NULL, NULL);
    free(tb);
    if (e) return e;
    forward_net(o, n);
    backward_net(o, n, lr, step);
    return 0;
}

__declspec(dllexport) void ocl_net_reset_loss(void* h) {
    NET* o = (NET*)h;
    if (!o) return;
    float z = 0.0f;
    pEnqueueFillBuffer(o->q, o->LOSS, &z, sizeof(float), 0, (size_t)o->batch * 4, 0, NULL, NULL);
}

__declspec(dllexport) float ocl_net_read_loss(void* h) {
    NET* o = (NET*)h;
    if (!o) return -1.0f;
    pFinish(o->q);
    float* b = (float*)malloc((size_t)o->batch * 4);
    if (!b) return -1.0f;
    pEnqueueReadBuffer(o->q, o->LOSS, CL_TRUE, 0, (size_t)o->batch * 4, b, 0, NULL, NULL);
    double s = 0;
    for (int i = 0; i < o->batch; i++) s += b[i];
    free(b);
    return (float)s;
}
