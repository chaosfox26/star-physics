#pragma once
#include <TargetConditionals.h>
#import <IOSurface/IOSurfaceRef.h>
#import "ane_direct.h"

#if TARGET_OS_IPHONE
#define ANE_CMD_RING_SIZE 3
#else
#define ANE_CMD_RING_SIZE 8
#endif

typedef enum {
    ANE_SURF_STATE = 0,
    ANE_SURF_CMD = 1,
    ANE_SURF_EXT_IN = 2,
    ANE_SURF_AUX_OUT = 3
} ANESurfaceSlotKind;

struct ANEKernel {
    const ANEBackendOps *backend;
    void *modelPtr;
    IOSurfaceRef surfA;
    IOSurfaceRef surfB;
    IOSurfaceRef cmdRing[ANE_CMD_RING_SIZE];
    void *objCmdRing[ANE_CMD_RING_SIZE];
    int cmdRingIdx;
    IOSurfaceRef sharedCmdSurf;
    void *objSharedCmdPtr;
    IOSurfaceRef extInDefaultSurf;
    void *objExtInDefaultPtr;
    IOSurfaceRef extInBoundSurf;
    void *objExtInBoundPtr;
    IOSurfaceRef auxOutSurf;
    void *objAuxOutPtr;
    void *objAPtr;
    void *objBPtr;
    void *reqABPtr;
    void *reqBAPtr;
    size_t numElems;
    size_t numBytes;
    size_t cmdElems;
    size_t extInElems;
    size_t auxOutElems;
    int currentIdx;
    bool syncReqDirty;
};

struct ANEBackendOps {
    const char *name;
    bool (*init_backend)(ANERuntimeCaps *caps);
    ANEHardwareInfo (*query_hw)(void);
    void *(*compile_load)(
        const char *milText,
        const ANEWeightBlob *weights,
        size_t numWeights,
        bool trackCacheStats,
        char *errBuf,
        size_t errBufSize
    );
    void (*unload_destroy)(void *modelHandle);
    void *(*wrap_surface)(IOSurfaceRef surf);
    void (*release_surface)(void *surfHandle);
    void *(*build_sync_request)(void *inObj, void *cmdObj, void *extInObj, void *outObj, void *auxOutObj);
    bool (*map_request)(void *modelHandle, void *reqHandle);
    void (*unmap_request)(void *modelHandle, void *reqHandle);
    void (*release_request)(void *reqHandle);
    bool (*eval_sync)(void *modelHandle, void *reqHandle, char *errBuf, size_t errBufSize);
    bool (*eval_async_hw_sync)(
        ANEKernel *k,
        void *signalEvent,
        uint64_t signalValue,
        void *waitEvent1,
        uint64_t waitValue1,
        void *waitEvent2,
        uint64_t waitValue2,
        char *errBuf,
        size_t errBufSize
    );
    IOSurfaceRef (*create_surface_for_slot)(
        void *modelHandle,
        ANESurfaceSlotKind slotKind,
        size_t elemsFP16,
        size_t alignedBytes
    );
    void *(*wrap_surface_for_slot)(
        void *modelHandle,
        IOSurfaceRef surf,
        ANESurfaceSlotKind slotKind,
        size_t elemsFP16
    );
    void *(*build_sync_request_for_model)(
        void *modelHandle,
        void *inObj,
        void *cmdObj,
        void *extInObj,
        void *outObj,
        void *auxOutObj
    );
    bool (*validate_shared_event)(
        void *ev,
        bool needSignal,
        bool needWait,
        char *errBuf,
        size_t errBufSize
    );
};

#ifdef __cplusplus
extern "C" {
#endif

void ane_internal_record_cache_hit(void);
void ane_internal_record_cache_miss(void);
size_t ane_internal_get_model_dir(char *outBuf, size_t outBufSize);
bool ane_internal_get_verify_on_load(void);
IOSurfaceRef ane_internal_create_flat_surface(size_t bytes);
void *ane_internal_active_cmd_obj(const ANEKernel *k);
void *ane_internal_active_ext_in_obj(const ANEKernel *k);

#ifdef __cplusplus
}
#endif
