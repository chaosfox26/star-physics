#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    bool hasANE;
    int numANEs;
    int numANECores;
    char architecture[64];
    int ane0PowerState;
    int ane1PowerState;
} ANEHardwareInfo;

typedef struct ANEKernel ANEKernel;

bool ane_init_runtime(void);
ANEHardwareInfo ane_query_hardware_info(void);
void ane_poll_power_states(int *ane0State, int *ane1State);

uint8_t *ane_make_fp16_blob(const float *vals, size_t count, size_t *outBytes);

typedef struct {
    const char *virtualPath;
    const uint8_t *data;
    size_t size;
} ANEWeightBlob;

ANEKernel *ane_compile_mil(
    const char *milText,
    const ANEWeightBlob *weights,
    size_t numWeights,
    size_t stateElemsFP16,
    char *errBuf,
    size_t errBufSize
);

void ane_destroy_kernel(ANEKernel *k);

void ane_write_state_f32(ANEKernel *k, const float *srcF32, size_t count);
void ane_read_state_f32(ANEKernel *k, float *dstF32, size_t count);

__fp16 *ane_lock_state_fp16(ANEKernel *k, bool readOnly);
void ane_unlock_state_fp16(ANEKernel *k, bool readOnly);
size_t ane_state_elem_count(ANEKernel *k);

void ane_get_zero_copy_buffers(ANEKernel *k, void **ptrA, void **ptrB, size_t *alignedBytes, int *currentIdx);

double ane_step(ANEKernel *k, char *errBuf, size_t errBufSize);

bool ane_step_async_hw_sync(
    ANEKernel *k,
    void *signalMtlSharedEvent,
    uint64_t signalValue,
    void *waitMtlSharedEvent,
    uint64_t waitValue,
    char *errBuf,
    size_t errBufSize
);

double ane_step_dual(ANEKernel *k0, ANEKernel *k1, double *us0, double *us1);
double ane_step_dual_multi(ANEKernel *k0, int steps0, ANEKernel *k1, int steps1, double *us0, double *us1);

bool ane_verify_fail_closed(char *msgBuf, size_t msgBufSize);

#ifdef __cplusplus
}
#endif
