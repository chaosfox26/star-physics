#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifndef ANE_MIN_GENERATION
#define ANE_MIN_GENERATION 16
#endif

#ifndef MIL_OPSET
#define MIL_OPSET "ios18"
#endif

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

typedef struct {
    bool frameworkLoaded;
    bool coreSelectorsReady;
    bool generationSupported;
    bool sharedEventSelectorsReady;
    bool hwFencesSupported;
    bool hwFenceFallbackActive;
    bool hasUnmapSelector;
    bool hasPurgeSelector;
    int detectedGeneration;
    int minGeneration;
    char architecture[64];
    char diagnostic[256];
    char fenceDiagnostic[256];
} ANERuntimeCaps;

typedef struct {
    const char *className;
    const char *selectorName;
    bool isClassMethod;
} ANESelectorRequirement;

typedef struct ANEKernel ANEKernel;
typedef struct ANEBackendOps ANEBackendOps;

bool ane_init_runtime(void);
ANERuntimeCaps ane_get_runtime_caps(void);
int ane_parse_architecture_generation(const char *arch);
bool ane_check_generation_floor(const char *arch, int minGeneration, char *errBuf, size_t errBufSize);
bool ane_probe_selectors(const ANESelectorRequirement *reqs, size_t count, char *errBuf, size_t errBufSize);
ANEHardwareInfo ane_query_hardware_info(void);
int ane_poll_power_states_n(int *outStates, int maxStates);
void ane_poll_power_states(int *ane0State, int *ane1State);

uint8_t *ane_make_fp16_blob(const float *vals, size_t count, size_t *outBytes);

typedef struct {
    const char *virtualPath;
    const uint8_t *data;
    size_t size;
} ANEWeightBlob;

typedef struct {
    const char *modelKeyHex;
    const char *milText;
    size_t milTextBytes;
    const ANEWeightBlob *weights;
    size_t numWeights;
    size_t stateElemsFP16;
    size_t cmdElemsFP16;
    size_t extInElemsFP16;
    size_t auxOutElemsFP16;
} ANEMilCaptureInfo;

typedef void (*ANEMilCaptureCallback)(const ANEMilCaptureInfo *info, void *userCtx);

void ane_set_mil_capture_hook(ANEMilCaptureCallback cb, void *userCtx, bool interceptCompile);
void ane_coreml_set_model_dir(const char *dir);
void ane_coreml_set_verify_on_load(bool enable);
bool ane_coreml_compute_model_key(
    const char *milText,
    const ANEWeightBlob *weights,
    size_t numWeights,
    char *outHex,
    size_t outHexSize
);
bool ane_coreml_verify_compute_plan(const char *mlmodelcPath, char *errBuf, size_t errBufSize);
const ANEBackendOps *ane_get_coreml_backend(void);
const ANEBackendOps *ane_get_direct_backend(void);
bool ane_register_backend(const ANEBackendOps *backend);
const char *ane_get_active_backend_name(void);

ANEKernel *ane_compile_mil(
    const char *milText,
    const ANEWeightBlob *weights,
    size_t numWeights,
    size_t stateElemsFP16,
    char *errBuf,
    size_t errBufSize
);

ANEKernel *ane_compile_mil_with_cmd(
    const char *milText,
    const ANEWeightBlob *weights,
    size_t numWeights,
    size_t stateElemsFP16,
    size_t cmdElemsFP16,
    char *errBuf,
    size_t errBufSize
);

ANEKernel *ane_compile_mil_ex(
    const char *milText,
    const ANEWeightBlob *weights,
    size_t numWeights,
    size_t stateElemsFP16,
    size_t cmdElemsFP16,
    size_t extInElemsFP16,
    size_t auxOutElemsFP16,
    char *errBuf,
    size_t errBufSize
);

void ane_destroy_kernel(ANEKernel *k);

void ane_write_state_f32(ANEKernel *k, const float *srcF32, size_t count);
void ane_read_state_f32(ANEKernel *k, float *dstF32, size_t count);

void ane_write_cmd_f32(ANEKernel *k, const float *cmdF32, size_t count);
bool ane_bind_shared_cmd_surface(ANEKernel *k, void *ioSurfaceRef);
void *ane_get_aux_output_surface(ANEKernel *k);
size_t ane_aux_output_elem_count(ANEKernel *k);
size_t ane_ext_input_elem_count(ANEKernel *k);
bool ane_bind_ext_input_surface(ANEKernel *k, void *ioSurfaceRef);
void ane_read_aux_output_f32(ANEKernel *k, float *dstF32, size_t count);
void *ane_create_cmd_surface(size_t cmdElemsFP16);
void ane_release_cmd_surface(void *ioSurfaceRef);
bool ane_write_cmd_surface_f32(void *ioSurfaceRef, const float *cmdF32, size_t count);
bool ane_validate_shared_event(void *ev, bool needSignal, bool needWait, char *errBuf, size_t errBufSize);

__fp16 *ane_lock_state_fp16(ANEKernel *k, bool readOnly);
void ane_unlock_state_fp16(ANEKernel *k, bool readOnly);
size_t ane_state_elem_count(ANEKernel *k);

void ane_get_zero_copy_buffers(ANEKernel *k, void **ptrA, void **ptrB, size_t *alignedBytes, int *currentIdx);
void ane_get_zero_copy_iosurfaces(ANEKernel *k, void **surfA, void **surfB, int *currentIdx);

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

bool ane_step_async_hw_sync_ex(
    ANEKernel *k,
    void *signalMtlSharedEvent,
    uint64_t signalValue,
    void *waitMtlSharedEvent1,
    uint64_t waitValue1,
    void *waitMtlSharedEvent2,
    uint64_t waitValue2,
    char *errBuf,
    size_t errBufSize
);

bool ane_step_async_chain_multi(
    ANEKernel *k,
    int steps,
    void *laneMtlSharedEvent,
    uint64_t *ioLaneSeq,
    void *gpuDoneMtlSharedEvent,
    uint64_t gpuWaitValue,
    char *errBuf,
    size_t errBufSize
);

double ane_step_dual(ANEKernel *k0, ANEKernel *k1, double *us0, double *us1);
double ane_step_dual_multi(ANEKernel *k0, int steps0, ANEKernel *k1, int steps1, double *us0, double *us1);

void ane_get_cache_stats(uint64_t *hits, uint64_t *misses);
uint64_t ane_get_cpu_state_lock_count(void);
void ane_reset_cpu_state_lock_count(void);

bool ane_verify_fail_closed(char *msgBuf, size_t msgBufSize);

#ifdef __cplusplus
}
#endif
