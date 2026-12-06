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
#define CL_MEM_COPY_HOST_PTR (1u << 5)
#define CL_TRUE 1
#define CL_PROGRAM_BUILD_LOG 0x1183
#define CL_DEVICE_NAME 0x102B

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
typedef cl_int (CL_API_CALL *FN_WaitForEvents)(cl_uint, const void*);
typedef cl_int (CL_API_CALL *FN_ReleaseEvent)(void*);

static FN_GetPlatformIDs pGetPlatformIDs; static FN_GetDeviceIDs pGetDeviceIDs;
static FN_CreateContext pCreateContext; static FN_CreateCommandQueue pCreateCommandQueue;
static FN_CreateProgramWithSource pCreateProgramWithSource; static FN_BuildProgram pBuildProgram;
static FN_GetProgramBuildInfo pGetProgramBuildInfo; static FN_CreateKernel pCreateKernel;
static FN_SetKernelArg pSetKernelArg; static FN_CreateBuffer pCreateBuffer;
static FN_EnqueueFillBuffer pEnqueueFillBuffer; static FN_EnqueueNDRangeKernel pEnqueueNDRangeKernel;
static FN_EnqueueReadBuffer pEnqueueReadBuffer; static FN_EnqueueWriteBuffer pEnqueueWriteBuffer;
static FN_Finish pFinish;
static FN_WaitForEvents pWaitForEvents; static FN_ReleaseEvent pReleaseEvent;

static int load_cl(void) {
    HMODULE h = GetModuleHandleA("OpenCL.dll");
    if (!h) h = LoadLibraryA("OpenCL.dll");
    if (!h) return -1;
#define GET(n) *(void**)&p##n = (void*)GetProcAddress(h, "cl" #n); if (!p##n) return -2;
    GET(GetPlatformIDs) GET(GetDeviceIDs) GET(CreateContext) GET(CreateCommandQueue)
    GET(CreateProgramWithSource) GET(BuildProgram) GET(GetProgramBuildInfo) GET(CreateKernel)
    GET(SetKernelArg) GET(CreateBuffer) GET(EnqueueFillBuffer) GET(EnqueueNDRangeKernel)
    GET(EnqueueReadBuffer) GET(EnqueueWriteBuffer) GET(Finish)
    GET(WaitForEvents) GET(ReleaseEvent)
#undef GET
    return 0;
}

#define IN_DIM 784
#define IN_PAD 896
#define HID 256
#define NC 10
#define NCP 128
#define HALF 2

typedef struct {
    cl_context ctx; cl_command_queue q;
    cl_kernel k_f2h, k_f2ht, k_split, k_h2f, k_gemm_h, k_gemm_hf;
    cl_kernel k_br_h, k_sm_h, k_rb_h, k_cs_h, k_adam, k_argmax_h;
    cl_kernel k_gather, k_glab;
    /* fp32 主权重、Adam 状态、梯度 */
    cl_mem W1, b1, W2, b2;
    cl_mem mW1, vW1, mb1, vb1, mW2, vW2, mb2, vb2;
    cl_mem dW1, dW2, db1, db2;
    /* half 权重副本 */
    cl_mem W1H, W2H, W2TH;
    /* half 激活 */
    cl_mem XH, XTH, Z1H, A1H, A1TH, Z2H, dZ2H, dZ2TH, dA1H, dZ1H;
    cl_mem X, Y, Z2, PRED, LOSS;
    int batch;
    float* hx;
    int* hy;
    /* 预取：双缓冲 X/Y + 事件 */
    cl_mem Xalt, Yalt, Xcur, Ycur;
    float* hx2;
    int* hy2;
    void* evx[2];
    void* evy[2];
    int cur;
    /* 设备端常驻数据集 */
    cl_mem XALL, YALL, IDX;
    int ds_n;
} OCL;

static cl_mem buf(OCL* o, size_t bytes, int zero) {
    cl_int e; cl_mem m = pCreateBuffer(o->ctx, CL_MEM_READ_WRITE, (cl_ulong)bytes, NULL, &e);
    if (e != 0) return NULL;
    if (zero) { float z = 0.0f; pEnqueueFillBuffer(o->q, m, &z, sizeof(float), 0, bytes, 0, NULL, NULL); }
    return m;
}
static void set_mem(cl_kernel k, cl_uint i, cl_mem m) { pSetKernelArg(k, i, sizeof(cl_mem), &m); }
static void set_i(cl_kernel k, cl_uint i, int v) { cl_int x = v; pSetKernelArg(k, i, sizeof(cl_int), &x); }
static void set_f(cl_kernel k, cl_uint i, float v) { pSetKernelArg(k, i, sizeof(float), &v); }

/* ---------- half 管线工具 ---------- */

static void to_half(OCL* o, cl_mem src, int n) {
    set_i(o->k_split, 0, n); set_i(o->k_split, 1, IN_PAD);
    set_mem(o->k_split, 2, src); set_mem(o->k_split, 3, o->XH); set_mem(o->k_split, 4, o->XTH);
    size_t g[2] = {(size_t)n, IN_PAD};
    pEnqueueNDRangeKernel(o->q, o->k_split, 2, NULL, g, NULL, 0, NULL, NULL);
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
static void bias_relu_h(OCL* o, int m) {
    set_i(o->k_br_h, 0, m); set_i(o->k_br_h, 1, HID); set_mem(o->k_br_h, 2, o->Z1H);
    set_mem(o->k_br_h, 3, o->b1); set_mem(o->k_br_h, 4, o->A1H); set_mem(o->k_br_h, 5, o->A1TH);
    size_t g[2] = {(size_t)m, HID};
    pEnqueueNDRangeKernel(o->q, o->k_br_h, 2, NULL, g, NULL, 0, NULL, NULL);
}
static void softmax_ce_h(OCL* o, int m) {
    set_i(o->k_sm_h, 0, m); set_i(o->k_sm_h, 1, NCP); set_i(o->k_sm_h, 2, NC);
    set_mem(o->k_sm_h, 3, o->Z2H); set_mem(o->k_sm_h, 4, o->b2); set_mem(o->k_sm_h, 5, o->Ycur);
    set_mem(o->k_sm_h, 6, o->dZ2H); set_mem(o->k_sm_h, 7, o->dZ2TH); set_mem(o->k_sm_h, 8, o->LOSS);
    size_t g = (size_t)m;
    pEnqueueNDRangeKernel(o->q, o->k_sm_h, 1, NULL, &g, NULL, 0, NULL, NULL);
}
static void relu_bwd_h(OCL* o, int m) {
    set_i(o->k_rb_h, 0, m * HID); set_mem(o->k_rb_h, 1, o->dA1H);
    set_mem(o->k_rb_h, 2, o->A1H); set_mem(o->k_rb_h, 3, o->dZ1H);
    size_t g = (size_t)(m * HID);
    pEnqueueNDRangeKernel(o->q, o->k_rb_h, 1, NULL, &g, NULL, 0, NULL, NULL);
}
static void colsum_h(OCL* o, int m) {
    const int g1 = HID / 32, g2 = NCP / 32;
    set_i(o->k_cs_h, 0, m);
    set_i(o->k_cs_h, 1, HID); set_mem(o->k_cs_h, 2, o->dZ1H); set_mem(o->k_cs_h, 3, o->db1);
    set_i(o->k_cs_h, 4, NCP); set_mem(o->k_cs_h, 5, o->dZ2H); set_mem(o->k_cs_h, 6, o->db2);
    size_t g = (size_t)(g1 + g2) * 256, l = 256;
    pEnqueueNDRangeKernel(o->q, o->k_cs_h, 1, NULL, &g, &l, 0, NULL, NULL);
}
static void adam(OCL* o, float lr, int step) {
    if (step < 1) step = 1;
    const int n1 = IN_PAD * HID, n2 = HID, n3 = HID * NCP, n4 = NCP;
    const int total = n1 + n2 + n3 + n4;
    float bc1 = 1.0f - (float)pow(0.9, step), bc2 = 1.0f - (float)pow(0.999, step);
    set_i(o->k_adam, 0, n1); set_i(o->k_adam, 1, n2); set_i(o->k_adam, 2, n3); set_i(o->k_adam, 3, n4);
    set_mem(o->k_adam, 4, o->W1); set_mem(o->k_adam, 5, o->dW1); set_mem(o->k_adam, 6, o->mW1); set_mem(o->k_adam, 7, o->vW1);
    set_mem(o->k_adam, 8, o->b1); set_mem(o->k_adam, 9, o->db1); set_mem(o->k_adam, 10, o->mb1); set_mem(o->k_adam, 11, o->vb1);
    set_mem(o->k_adam, 12, o->W2); set_mem(o->k_adam, 13, o->dW2); set_mem(o->k_adam, 14, o->mW2); set_mem(o->k_adam, 15, o->vW2);
    set_mem(o->k_adam, 16, o->b2); set_mem(o->k_adam, 17, o->db2); set_mem(o->k_adam, 18, o->mb2); set_mem(o->k_adam, 19, o->vb2);
    set_f(o->k_adam, 20, lr); set_f(o->k_adam, 21, 0.9f); set_f(o->k_adam, 22, 0.999f);
    set_f(o->k_adam, 23, 1e-8f); set_f(o->k_adam, 24, bc1); set_f(o->k_adam, 25, bc2);
    size_t g = (size_t)((total + 255) / 256 * 256);
    pEnqueueNDRangeKernel(o->q, o->k_adam, 1, NULL, &g, NULL, 0, NULL, NULL);
}
static void cast_weights(OCL* o) {
    const int n1 = IN_PAD * HID, n3 = HID * NCP;
    set_i(o->k_f2h, 0, n1); set_mem(o->k_f2h, 1, o->W1); set_mem(o->k_f2h, 2, o->W1H);
    size_t g1 = (size_t)((n1 + 255) / 256 * 256);
    pEnqueueNDRangeKernel(o->q, o->k_f2h, 1, NULL, &g1, NULL, 0, NULL, NULL);
    set_i(o->k_f2h, 0, n3); set_mem(o->k_f2h, 1, o->W2); set_mem(o->k_f2h, 2, o->W2H);
    size_t g3 = (size_t)((n3 + 255) / 256 * 256);
    pEnqueueNDRangeKernel(o->q, o->k_f2h, 1, NULL, &g3, NULL, 0, NULL, NULL);
    set_i(o->k_f2ht, 0, HID); set_i(o->k_f2ht, 1, NCP);
    set_mem(o->k_f2ht, 2, o->W2); set_mem(o->k_f2ht, 3, o->W2TH);
    size_t gt[2] = {128, 256}, lt[2] = {16, 16};
    pEnqueueNDRangeKernel(o->q, o->k_f2ht, 2, NULL, gt, lt, 0, NULL, NULL);
}

static int upload_x(OCL* o, const float* x, int n) {
    for (int i = 0; i < n; i++) memcpy(o->hx + (size_t)i * IN_PAD, x + (size_t)i * IN_DIM, IN_DIM * 4);
    int e = pEnqueueWriteBuffer(o->q, o->X, CL_TRUE, 0, (size_t)n * IN_PAD * 4, o->hx, 0, NULL, NULL);
    if (e != 0) return -1;
    return pEnqueueWriteBuffer(o->q, o->Y, CL_TRUE, 0, (size_t)n * 4, o->hy, 0, NULL, NULL);
}

static void upload_async(OCL* o, const float* x, const int* y, int n) {
    int i = o->cur;
    if (o->evx[i]) { pWaitForEvents(1, &o->evx[i]); pReleaseEvent(o->evx[i]); o->evx[i] = NULL; }
    if (o->evy[i]) { pWaitForEvents(1, &o->evy[i]); pReleaseEvent(o->evy[i]); o->evy[i] = NULL; }
    float* sx = i ? o->hx2 : o->hx;
    int* sy = i ? o->hy2 : o->hy;
    memcpy(sy, y, (size_t)n * 4);
    for (int r = 0; r < n; r++)
        memcpy(sx + (size_t)r * IN_PAD, x + (size_t)r * IN_DIM, IN_DIM * 4);
    cl_mem dx = i ? o->Xalt : o->X, dy = i ? o->Yalt : o->Y;
    pEnqueueWriteBuffer(o->q, dx, 0, 0, (size_t)n * IN_PAD * 4, sx, 0, NULL, &o->evx[i]);
    pEnqueueWriteBuffer(o->q, dy, 0, 0, (size_t)n * 4, sy, 0, NULL, &o->evy[i]);
    o->Xcur = dx;
    o->Ycur = dy;
    o->cur ^= 1;
}

static void forward_h(OCL* o, int n) {
    gemm_h(o, o->XTH, o->W1H, o->Z1H, n, HID, IN_PAD);
    bias_relu_h(o, n);
    gemm_h(o, o->A1TH, o->W2H, o->Z2H, n, NCP, HID);
}

static void gather_h(OCL* o, const int* idx, int n, int need_labels) {
    pEnqueueWriteBuffer(o->q, o->IDX, CL_TRUE, 0, (size_t)n * 4, idx, 0, NULL, NULL);
    set_i(o->k_gather, 0, n); set_i(o->k_gather, 1, IN_PAD);
    set_mem(o->k_gather, 2, o->IDX); set_mem(o->k_gather, 3, o->XALL);
    set_mem(o->k_gather, 4, o->XH); set_mem(o->k_gather, 5, o->XTH);
    size_t g[2] = {(size_t)n, IN_PAD};
    pEnqueueNDRangeKernel(o->q, o->k_gather, 2, NULL, g, NULL, 0, NULL, NULL);
    if (need_labels) {
        set_i(o->k_glab, 0, n); set_mem(o->k_glab, 1, o->IDX);
        set_mem(o->k_glab, 2, o->YALL); set_mem(o->k_glab, 3, o->Y);
        size_t g1 = (size_t)n;
        pEnqueueNDRangeKernel(o->q, o->k_glab, 1, NULL, &g1, NULL, 0, NULL, NULL);
        o->Ycur = o->Y;
    }
}

static void train_core_h(OCL* o, int n, float lr, int step) {
    forward_h(o, n);
    softmax_ce_h(o, n);
    gemm_h(o, o->dZ2TH, o->W2TH, o->dA1H, n, HID, NCP);
    relu_bwd_h(o, n);
    gemm_hf(o, o->A1H, o->dZ2H, o->dW2, HID, NCP, n);
    gemm_hf(o, o->XH, o->dZ1H, o->dW1, IN_PAD, HID, n);
    colsum_h(o, n);
    adam(o, lr, step);
    cast_weights(o);
}

__declspec(dllexport) void* ocl_create(int batch, const char* kernels_path) {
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
    if (!(o->k_sm_h = pCreateKernel(prog, "softmax_ce_h", &e))) return NULL;
    if (!(o->k_rb_h = pCreateKernel(prog, "relu_bwd_h", &e))) return NULL;
    if (!(o->k_cs_h = pCreateKernel(prog, "colsum2_h", &e))) return NULL;
    if (!(o->k_adam = pCreateKernel(prog, "adam4", &e))) return NULL;
    if (!(o->k_argmax_h = pCreateKernel(prog, "argmax10_h", &e))) return NULL;
    if (!(o->k_gather = pCreateKernel(prog, "gather_rows_ht", &e))) return NULL;
    if (!(o->k_glab = pCreateKernel(prog, "gather_labels", &e))) return NULL;

    const size_t B = (size_t)batch;
    o->X = buf(o, B * IN_PAD * 4, 0);
    o->Xalt = buf(o, B * IN_PAD * 4, 0);
    o->Y = buf(o, B * 4, 0);
    o->Yalt = buf(o, B * 4, 0);
    o->Xcur = o->X; o->Ycur = o->Y; o->cur = 0;
    o->IDX = buf(o, B * 4, 0);
    o->XH = buf(o, B * IN_PAD * HALF, 0);      o->XTH = buf(o, (size_t)IN_PAD * B * HALF, 0);
    o->Z1H = buf(o, B * HID * HALF, 0);        o->A1H = buf(o, B * HID * HALF, 0);
    o->A1TH = buf(o, (size_t)HID * B * HALF, 0);
    o->Z2H = buf(o, B * NCP * HALF, 0);        o->dZ2H = buf(o, B * NCP * HALF, 0);
    o->dZ2TH = buf(o, (size_t)NCP * B * HALF, 0);
    o->dA1H = buf(o, B * HID * HALF, 0);       o->dZ1H = buf(o, B * HID * HALF, 0);
    o->dW1 = buf(o, (size_t)IN_PAD * HID * 4, 0); o->dW2 = buf(o, (size_t)HID * NCP * 4, 0);
    o->db1 = buf(o, HID * 4, 0); o->db2 = buf(o, NCP * 4, 0);
    o->W1 = buf(o, (size_t)IN_PAD * HID * 4, 1);  o->b1 = buf(o, HID * 4, 1);
    o->W2 = buf(o, (size_t)HID * NCP * 4, 1);     o->b2 = buf(o, NCP * 4, 1);
    o->W1H = buf(o, (size_t)IN_PAD * HID * HALF, 0);
    o->W2H = buf(o, (size_t)HID * NCP * HALF, 0);
    o->W2TH = buf(o, (size_t)NCP * HID * HALF, 0);
    o->Z2 = buf(o, B * NCP * 4, 0);
    o->PRED = buf(o, B * 4, 0);            o->LOSS = buf(o, B * 4, 0);
    o->mW1 = buf(o, (size_t)IN_PAD * HID * 4, 1); o->vW1 = buf(o, (size_t)IN_PAD * HID * 4, 1);
    o->mb1 = buf(o, HID * 4, 1);           o->vb1 = buf(o, HID * 4, 1);
    o->mW2 = buf(o, (size_t)HID * NCP * 4, 1);    o->vW2 = buf(o, (size_t)HID * NCP * 4, 1);
    o->mb2 = buf(o, NCP * 4, 1);           o->vb2 = buf(o, NCP * 4, 1);
    o->hx = (float*)calloc(B * IN_PAD, 4);
    o->hy = (int*)calloc(B, 4);
    o->hx2 = (float*)calloc(B * IN_PAD, 4);
    o->hy2 = (int*)calloc(B, 4);
    if (!o->hx || !o->hy || !o->hx2 || !o->hy2) return NULL;
    pFinish(o->q);
    return o;
}

__declspec(dllexport) int ocl_set_weights(void* h, const float* w1, const float* b1, const float* w2, const float* b2) {
    OCL* o = (OCL*)h;
    if (!o) return -1;
    int e = 0;
    e |= pEnqueueWriteBuffer(o->q, o->W1, CL_TRUE, 0, (size_t)IN_PAD * HID * 4, w1, 0, NULL, NULL);
    e |= pEnqueueWriteBuffer(o->q, o->b1, CL_TRUE, 0, HID * 4, b1, 0, NULL, NULL);
    e |= pEnqueueWriteBuffer(o->q, o->W2, CL_TRUE, 0, (size_t)HID * NCP * 4, w2, 0, NULL, NULL);
    e |= pEnqueueWriteBuffer(o->q, o->b2, CL_TRUE, 0, NCP * 4, b2, 0, NULL, NULL);
    cast_weights(o);
    pFinish(o->q);
    return e;
}

__declspec(dllexport) int ocl_get_weights(void* h, float* w1, float* b1, float* w2, float* b2) {
    OCL* o = (OCL*)h;
    if (!o) return -1;
    int e = 0;
    e |= pEnqueueReadBuffer(o->q, o->W1, CL_TRUE, 0, (size_t)IN_PAD * HID * 4, w1, 0, NULL, NULL);
    e |= pEnqueueReadBuffer(o->q, o->b1, CL_TRUE, 0, HID * 4, b1, 0, NULL, NULL);
    e |= pEnqueueReadBuffer(o->q, o->W2, CL_TRUE, 0, (size_t)HID * NCP * 4, w2, 0, NULL, NULL);
    e |= pEnqueueReadBuffer(o->q, o->b2, CL_TRUE, 0, NCP * 4, b2, 0, NULL, NULL);
    return e;
}

__declspec(dllexport) int ocl_train_step(void* h, const float* x, const int* y, int n, float lr, int step) {
    OCL* o = (OCL*)h;
    if (!o || n <= 0 || n > o->batch || n % 128) return -1;
    upload_async(o, x, y, n);
    to_half(o, o->Xcur, n);
    train_core_h(o, n, lr, step);
    return 0;
}

__declspec(dllexport) int ocl_load_dataset(void* h, const float* x, const int* y, int n) {
    OCL* o = (OCL*)h;
    if (!o || n <= 0) return -1;
    if (o->ds_n != n || !o->XALL) {
        o->XALL = buf(o, (size_t)n * IN_PAD * HALF, 0);
        o->YALL = buf(o, (size_t)n * 4, 0);
        o->ds_n = n;
        if (!o->XALL || !o->YALL) return -2;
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
    if (e) return -4;
    e = pEnqueueWriteBuffer(o->q, o->YALL, CL_TRUE, 0, (size_t)n * 4, y, 0, NULL, NULL);
    return e;
}

__declspec(dllexport) int ocl_train_step_idx(void* h, const int* idx, int n, float lr, int step) {
    OCL* o = (OCL*)h;
    if (!o || !o->ds_n || n <= 0 || n > o->batch || n % 128) return -1;
    gather_h(o, idx, n, 1);
    train_core_h(o, n, lr, step);
    return 0;
}

__declspec(dllexport) int ocl_predict_idx(void* h, const int* idx, int n, int* out) {
    OCL* o = (OCL*)h;
    if (!o || !o->ds_n || n <= 0 || n > o->batch || n % 128) return -1;
    gather_h(o, idx, n, 0);
    forward_h(o, n);
    set_i(o->k_argmax_h, 0, n); set_i(o->k_argmax_h, 1, NCP); set_i(o->k_argmax_h, 2, NC);
    set_mem(o->k_argmax_h, 3, o->Z2H); set_mem(o->k_argmax_h, 4, o->b2); set_mem(o->k_argmax_h, 5, o->PRED);
    size_t gn = (size_t)n;
    pEnqueueNDRangeKernel(o->q, o->k_argmax_h, 1, NULL, &gn, NULL, 0, NULL, NULL);
    return pEnqueueReadBuffer(o->q, o->PRED, CL_TRUE, 0, (size_t)n * 4, out, 0, NULL, NULL);
}

__declspec(dllexport) void ocl_reset_loss(void* h) {
    OCL* o = (OCL*)h;
    if (!o) return;
    float z = 0.0f;
    pEnqueueFillBuffer(o->q, o->LOSS, &z, sizeof(float), 0, (size_t)o->batch * 4, 0, NULL, NULL);
}

__declspec(dllexport) float ocl_read_loss(void* h) {
    OCL* o = (OCL*)h;
    if (!o) return -1.0f;
    pFinish(o->q);
    float* buf_loss = (float*)malloc((size_t)o->batch * 4);
    pEnqueueReadBuffer(o->q, o->LOSS, CL_TRUE, 0, (size_t)o->batch * 4, buf_loss, 0, NULL, NULL);
    double s = 0;
    for (int i = 0; i < o->batch; i++) s += buf_loss[i];
    free(buf_loss);
    return (float)s;
}

__declspec(dllexport) int ocl_logits(void* h, const float* x, int n, float* out) {
    OCL* o = (OCL*)h;
    if (!o || n <= 0 || n > o->batch || n % 128) return -1;
    memset(o->hy, 0, (size_t)n * 4);
    if (upload_x(o, x, n) != 0) return -1;
    to_half(o, o->X, n);
    forward_h(o, n);
    set_i(o->k_h2f, 0, n * NCP);
    set_mem(o->k_h2f, 1, o->Z2H); set_mem(o->k_h2f, 2, o->Z2);
    size_t gc = (size_t)((n * NCP + 255) / 256 * 256);
    pEnqueueNDRangeKernel(o->q, o->k_h2f, 1, NULL, &gc, NULL, 0, NULL, NULL);
    pFinish(o->q);
    float* z = (float*)malloc((size_t)n * NCP * 4);
    pEnqueueReadBuffer(o->q, o->Z2, CL_TRUE, 0, (size_t)n * NCP * 4, z, 0, NULL, NULL);
    for (int i = 0; i < n; i++)
        for (int c = 0; c < NC; c++) out[i * NC + c] = z[i * NCP + c];
    free(z);
    return 0;
}

__declspec(dllexport) int ocl_predict(void* h, const float* x, int n, int* out) {
    OCL* o = (OCL*)h;
    if (!o || n <= 0 || n > o->batch || n % 128) return -1;
    memset(o->hy, 0, (size_t)n * 4);
    if (upload_x(o, x, n) != 0) return -1;
    to_half(o, o->X, n);
    forward_h(o, n);
    set_i(o->k_argmax_h, 0, n); set_i(o->k_argmax_h, 1, NCP); set_i(o->k_argmax_h, 2, NC);
    set_mem(o->k_argmax_h, 3, o->Z2H); set_mem(o->k_argmax_h, 4, o->b2); set_mem(o->k_argmax_h, 5, o->PRED);
    size_t g = (size_t)n;
    pEnqueueNDRangeKernel(o->q, o->k_argmax_h, 1, NULL, &g, NULL, 0, NULL, NULL);
    return pEnqueueReadBuffer(o->q, o->PRED, CL_TRUE, 0, (size_t)n * 4, out, 0, NULL, NULL);
}

__declspec(dllexport) void ocl_destroy(void* h) {
    OCL* o = (OCL*)h;
    if (!o) return;
    free(o->hx); free(o->hy); free(o->hx2); free(o->hy2);
    /* buffers/kernels release omitted; process exit reclaims */
    free(o);
}
