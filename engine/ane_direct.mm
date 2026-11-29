#import "ane_direct.h"
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <IOKit/IOKitLib.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#import <string.h>
#import <stdlib.h>
#import <unistd.h>
#import <atomic>
#import <mutex>

static bool g_aneLoaded = false;
static std::mutex g_compileMtx;
static Class g_DevInfo = nil;
static Class g_DescCls = nil;
static Class g_ModelCls = nil;
static Class g_ReqCls = nil;
static Class g_SurfCls = nil;
static Class g_SigEvCls = nil;
static Class g_WaitEvCls = nil;
static Class g_SharedEvsCls = nil;
static mach_timebase_info_data_t g_tb = {0, 0};
static std::atomic<uint64_t> g_cacheHits{0};
static std::atomic<uint64_t> g_cacheMisses{0};
static std::atomic<uint64_t> g_cpuStateLocks{0};

static inline uint16_t f32_to_f16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t bits;
    memcpy(&bits, &h, 2);
    return bits;
}

static inline float f16_to_f32(uint16_t bits) {
    __fp16 h;
    memcpy(&h, &bits, 2);
    return (float)h;
}

static IOSurfaceRef create_ane_surface(size_t bytes) {
    NSDictionary *props = @{
        (id)kIOSurfaceWidth: @(bytes),
        (id)kIOSurfaceHeight: @(1),
        (id)kIOSurfaceBytesPerElement: @(1),
        (id)kIOSurfaceBytesPerRow: @(bytes),
        (id)kIOSurfaceAllocSize: @(bytes),
        (id)kIOSurfacePixelFormat: @(0),
    };
    return IOSurfaceCreate((__bridge CFDictionaryRef)props);
}

static size_t align_page_bytes(size_t elemsFP16) {
    size_t pageSz = (size_t)getpagesize();
    if (elemsFP16 > (SIZE_MAX - pageSz) / sizeof(uint16_t)) return 0;
    size_t rawBytes = elemsFP16 * sizeof(uint16_t);
    if (rawBytes < pageSz) rawBytes = pageSz;
    return ((rawBytes + pageSz - 1) / pageSz) * pageSz;
}

#define ANE_CMD_RING_SIZE 8

struct ANEKernel {
    void *modelPtr;
    IOSurfaceRef surfA;
    IOSurfaceRef surfB;
    IOSurfaceRef cmdRing[ANE_CMD_RING_SIZE];
    void *objCmdRing[ANE_CMD_RING_SIZE];
    int cmdRingIdx;
    IOSurfaceRef sharedCmdSurf;
    void *objSharedCmdPtr;
    void *objAPtr;
    void *objBPtr;
    void *reqABPtr;
    void *reqBAPtr;
    size_t numElems;
    size_t numBytes;
    size_t cmdElems;
    int currentIdx;
    bool syncReqDirty;
};

static inline void *active_cmd_obj(const ANEKernel *k) {
    if (k->objSharedCmdPtr) return k->objSharedCmdPtr;
    return k->objCmdRing[k->cmdRingIdx];
}

static void unmap_sync_requests(ANEKernel *k) {
    if (!k || !k->modelPtr) return;
    id model = (__bridge id)k->modelPtr;
    SEL unmapSel = @selector(unmapIOSurfacesWithRequest:);
    BOOL canUnmap = [model respondsToSelector:unmapSel];
    if (k->reqABPtr) {
        id oldAB = (__bridge_transfer id)k->reqABPtr;
        k->reqABPtr = NULL;
        if (canUnmap && oldAB) ((void(*)(id, SEL, id))objc_msgSend)(model, unmapSel, oldAB);
    }
    if (k->reqBAPtr) {
        id oldBA = (__bridge_transfer id)k->reqBAPtr;
        k->reqBAPtr = NULL;
        if (canUnmap && oldBA) ((void(*)(id, SEL, id))objc_msgSend)(model, unmapSel, oldBA);
    }
}

static bool rebuild_sync_requests(ANEKernel *k) {
    if (!k || !k->modelPtr || !k->objAPtr || !k->objBPtr) return false;
    id model = (__bridge id)k->modelPtr;
    id objA = (__bridge id)k->objAPtr;
    id objB = (__bridge id)k->objBPtr;
    unmap_sync_requests(k);

    id reqAB = nil, reqBA = nil;
    void *cmdObjPtr = active_cmd_obj(k);
    if (cmdObjPtr) {
        id objC = (__bridge id)cmdObjPtr;
        reqAB = ((id(*)(id, SEL, id, id, id, id, id, id))objc_msgSend)(
            g_ReqCls, @selector(requestWithInputs:inputIndices:outputs:outputIndices:perfStats:procedureIndex:),
            @[objA, objC], @[@0, @1], @[objB], @[@0], nil, @0);
        reqBA = ((id(*)(id, SEL, id, id, id, id, id, id))objc_msgSend)(
            g_ReqCls, @selector(requestWithInputs:inputIndices:outputs:outputIndices:perfStats:procedureIndex:),
            @[objB, objC], @[@0, @1], @[objA], @[@0], nil, @0);
    } else {
        reqAB = ((id(*)(id, SEL, id, id, id, id, id, id))objc_msgSend)(
            g_ReqCls, @selector(requestWithInputs:inputIndices:outputs:outputIndices:perfStats:procedureIndex:),
            @[objA], @[@0], @[objB], @[@0], nil, @0);
        reqBA = ((id(*)(id, SEL, id, id, id, id, id, id))objc_msgSend)(
            g_ReqCls, @selector(requestWithInputs:inputIndices:outputs:outputIndices:perfStats:procedureIndex:),
            @[objB], @[@0], @[objA], @[@0], nil, @0);
    }
    if (!reqAB || !reqBA) return false;
    NSError *err = nil;
    BOOL ok1 = ((BOOL(*)(id, SEL, id, BOOL, NSError **))objc_msgSend)(model, @selector(mapIOSurfacesWithRequest:cacheInference:error:), reqAB, YES, &err);
    if (!ok1) return false;
    BOOL ok2 = ((BOOL(*)(id, SEL, id, BOOL, NSError **))objc_msgSend)(model, @selector(mapIOSurfacesWithRequest:cacheInference:error:), reqBA, YES, &err);
    if (!ok2) {
        if ([model respondsToSelector:@selector(unmapIOSurfacesWithRequest:)]) {
            ((void(*)(id, SEL, id))objc_msgSend)(model, @selector(unmapIOSurfacesWithRequest:), reqAB);
        }
        return false;
    }
    k->reqABPtr = (void *)CFBridgingRetain(reqAB);
    k->reqBAPtr = (void *)CFBridgingRetain(reqBA);
    k->syncReqDirty = false;
    return true;
}

bool ane_init_runtime(void) {
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        mach_timebase_info(&g_tb);
        void *h = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        if (!h) return;
        g_DevInfo = NSClassFromString(@"_ANEDeviceInfo");
        g_DescCls = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        g_ModelCls = NSClassFromString(@"_ANEInMemoryModel");
        g_ReqCls = NSClassFromString(@"_ANERequest");
        g_SurfCls = NSClassFromString(@"_ANEIOSurfaceObject");
        g_SigEvCls = NSClassFromString(@"_ANESharedSignalEvent");
        g_WaitEvCls = NSClassFromString(@"_ANESharedWaitEvent");
        g_SharedEvsCls = NSClassFromString(@"_ANESharedEvents");
        g_aneLoaded = (g_DevInfo && g_DescCls && g_ModelCls && g_ReqCls && g_SurfCls);
    });
    return g_aneLoaded;
}

void ane_poll_power_states(int *ane0State, int *ane1State) {
    @autoreleasepool {
        int s0 = -1, s1 = -1;
        io_iterator_t iter = 0;
        CFMutableDictionaryRef match = IOServiceMatching("H11ANEIn");
        if (match && IOServiceGetMatchingServices(kIOMainPortDefault, match, &iter) == KERN_SUCCESS) {
            io_object_t svc;
            while ((svc = IOIteratorNext(iter)) != 0) {
                io_name_t nameBuf = {0};
                IORegistryEntryGetName(svc, nameBuf);
                CFTypeRef pmRef = IORegistryEntryCreateCFProperty(svc, CFSTR("IOPowerManagement"), kCFAllocatorDefault, 0);
                if (pmRef && CFGetTypeID(pmRef) == CFDictionaryGetTypeID()) {
                    NSDictionary *pm = (__bridge NSDictionary *)pmRef;
                    NSNumber *cur = pm[@"CurrentPowerState"];
                    if (cur) {
                        if (strcmp(nameBuf, "H11ANE") == 0) s0 = cur.intValue;
                        else if (strcmp(nameBuf, "H11ANE1") == 0) s1 = cur.intValue;
                    }
                }
                if (pmRef) CFRelease(pmRef);
                IOObjectRelease(svc);
            }
            IOObjectRelease(iter);
        }
        if (ane0State) *ane0State = s0;
        if (ane1State) *ane1State = s1;
    }
}

ANEHardwareInfo ane_query_hardware_info(void) {
    ANEHardwareInfo info;
    memset(&info, 0, sizeof(info));
    if (!ane_init_runtime()) return info;
    @autoreleasepool {
        info.hasANE = ((BOOL(*)(id, SEL))objc_msgSend)(g_DevInfo, @selector(hasANE));
        info.numANEs = (int)((long(*)(id, SEL))objc_msgSend)(g_DevInfo, @selector(numANEs));
        info.numANECores = (int)((long(*)(id, SEL))objc_msgSend)(g_DevInfo, @selector(numANECores));
        NSString *arch = ((id(*)(id, SEL))objc_msgSend)(g_DevInfo, @selector(aneArchitectureType));
        if (arch) strncpy(info.architecture, arch.UTF8String, sizeof(info.architecture) - 1);
    }
    ane_poll_power_states(&info.ane0PowerState, &info.ane1PowerState);
    return info;
}

uint8_t *ane_make_fp16_blob(const float *vals, size_t count, size_t *outBytes) {
    if (outBytes) *outBytes = 0;
    if ((count > 0 && !vals) || count > (SIZE_MAX - 128) / sizeof(uint16_t)) return NULL;
    size_t dataBytes = count * sizeof(uint16_t);
    size_t totalBytes = 128 + dataBytes;
    uint8_t *p = (uint8_t *)calloc(1, totalBytes);
    if (!p) return NULL;
    *(uint32_t *)(p + 0) = 1;
    *(uint32_t *)(p + 4) = 2;
    *(uint32_t *)(p + 64) = 0xDEADBEEF;
    *(uint32_t *)(p + 68) = 2;
    *(uint64_t *)(p + 72) = (uint64_t)dataBytes;
    *(uint64_t *)(p + 80) = 128;
    uint16_t *dst = (uint16_t *)(p + 128);
    for (size_t i = 0; i < count; i++) dst[i] = f32_to_f16(vals[i]);
    if (outBytes) *outBytes = totalBytes;
    return p;
}

static bool stage_and_compile_model(
    id model,
    NSData *milData,
    const ANEWeightBlob *weights,
    size_t numWeights,
    char *errBuf,
    size_t errBufSize
) {
    NSString *hexId = ((id(*)(id, SEL))objc_msgSend)(model, @selector(hexStringIdentifier));
    if (!hexId || hexId.length == 0) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE model missing hexStringIdentifier");
        return false;
    }
    NSString *tmpDir = [NSTemporaryDirectory() stringByAppendingPathComponent:hexId];
    NSFileManager *fm = [NSFileManager defaultManager];
    [fm createDirectoryAtPath:[tmpDir stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
    if (![milData writeToFile:[tmpDir stringByAppendingPathComponent:@"model.mil"] atomically:YES]) {
        [fm removeItemAtPath:tmpDir error:nil];
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to stage model.mil");
        return false;
    }
    for (size_t i = 0; i < numWeights; i++) {
        NSString *vp = [NSString stringWithUTF8String:weights[i].virtualPath];
        NSString *rel = [vp stringByReplacingOccurrencesOfString:@"@model_path/" withString:@""];
        NSString *fullPath = [tmpDir stringByAppendingPathComponent:rel];
        [fm createDirectoryAtPath:[fullPath stringByDeletingLastPathComponent] withIntermediateDirectories:YES attributes:nil error:nil];
        NSData *wd = [NSData dataWithBytes:weights[i].data length:weights[i].size];
        if (![wd writeToFile:fullPath atomically:YES]) {
            [fm removeItemAtPath:tmpDir error:nil];
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to stage weight blob");
            return false;
        }
    }
    NSError *err = nil;
    BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
        model, @selector(compileWithQoS:options:error:), 21, @{}, &err);
    [fm removeItemAtPath:tmpDir error:nil];
    if (!ok) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE compile rejected: %s", err ? err.localizedDescription.UTF8String : "unknown");
        return false;
    }
    return true;
}

ANEKernel *ane_compile_mil_with_cmd(
    const char *milText,
    const ANEWeightBlob *weights,
    size_t numWeights,
    size_t stateElemsFP16,
    size_t cmdElemsFP16,
    char *errBuf,
    size_t errBufSize
) {
    if (!milText || stateElemsFP16 == 0 || (numWeights > 0 && !weights)) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid MIL compile arguments");
        return NULL;
    }
    for (size_t i = 0; i < numWeights; i++) {
        if (!weights[i].virtualPath || !weights[i].data || weights[i].size == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid weight blob descriptor");
            return NULL;
        }
    }
    size_t nBytes = align_page_bytes(stateElemsFP16);
    size_t cBytes = (cmdElemsFP16 > 0) ? align_page_bytes(cmdElemsFP16) : 0;
    if (nBytes == 0 || (cmdElemsFP16 > 0 && cBytes == 0)) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Requested tensor size overflows page alignment");
        return NULL;
    }
    if (!ane_init_runtime()) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "AppleNeuralEngine.framework unavailable");
        return NULL;
    }
    @autoreleasepool {
        NSData *milData = [NSData dataWithBytes:milText length:strlen(milText)];
        NSMutableDictionary *wDict = [NSMutableDictionary dictionary];
        for (size_t i = 0; i < numWeights; i++) {
            NSString *vp = [NSString stringWithUTF8String:weights[i].virtualPath];
            NSData *wd = [NSData dataWithBytes:weights[i].data length:weights[i].size];
            wDict[vp] = @{@"offset": @0, @"data": wd};
        }

        id desc = ((id(*)(id, SEL, id, id, id))objc_msgSend)(
            g_DescCls, @selector(modelWithMILText:weights:optionsPlist:), milData, wDict, nil);
        if (!desc) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to create _ANEInMemoryModelDescriptor");
            return NULL;
        }
        id model = ((id(*)(id, SEL, id))objc_msgSend)(
            g_ModelCls, @selector(inMemoryModelWithDescriptor:), desc);
        if (!model) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to create _ANEInMemoryModel");
            return NULL;
        }

        {
            std::lock_guard<std::mutex> lk(g_compileMtx);
            NSError *err = nil;
            BOOL cached = ((BOOL(*)(id, SEL))objc_msgSend)(model, @selector(compiledModelExists));
            BOOL loadOk = NO;
            if (cached) {
                loadOk = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                    model, @selector(loadWithQoS:options:error:), 21, @{}, &err);
                if (loadOk) {
                    g_cacheHits.fetch_add(1, std::memory_order_relaxed);
                } else {
                    ((void(*)(id, SEL))objc_msgSend)(model, @selector(purgeCompiledModel));
                    cached = NO;
                    err = nil;
                }
            }
            if (!cached) {
                g_cacheMisses.fetch_add(1, std::memory_order_relaxed);
                if (!stage_and_compile_model(model, milData, weights, numWeights, errBuf, errBufSize)) {
                    return NULL;
                }
                err = nil;
                loadOk = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                    model, @selector(loadWithQoS:options:error:), 21, @{}, &err);
                if (!loadOk) {
                    if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE load failed: %s", err ? err.localizedDescription.UTF8String : "unknown");
                    return NULL;
                }
            }
        }

        IOSurfaceRef surfA = create_ane_surface(nBytes);
        IOSurfaceRef surfB = create_ane_surface(nBytes);
        id objA = surfA ? ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(g_SurfCls, @selector(objectWithIOSurface:), surfA) : nil;
        id objB = surfB ? ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(g_SurfCls, @selector(objectWithIOSurface:), surfB) : nil;
        ANEKernel *k = (ANEKernel *)calloc(1, sizeof(ANEKernel));
        if (!surfA || !surfB || !objA || !objB || !k) {
            {
                std::lock_guard<std::mutex> lk(g_compileMtx);
                NSError *uErr = nil;
                ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(model, @selector(unloadWithQoS:error:), 21, &uErr);
            }
            if (surfA) CFRelease(surfA);
            if (surfB) CFRelease(surfB);
            free(k);
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to allocate ANE state IOSurfaces");
            return NULL;
        }

        k->modelPtr = (void *)CFBridgingRetain(model);
        k->surfA = surfA;
        k->surfB = surfB;
        k->objAPtr = (void *)CFBridgingRetain(objA);
        k->objBPtr = (void *)CFBridgingRetain(objB);
        if (cmdElemsFP16 > 0) {
            for (int r = 0; r < ANE_CMD_RING_SIZE; r++) {
                IOSurfaceRef cs = create_ane_surface(cBytes);
                id oc = cs ? ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(g_SurfCls, @selector(objectWithIOSurface:), cs) : nil;
                if (!cs || !oc) {
                    if (cs) CFRelease(cs);
                    ane_destroy_kernel(k);
                    if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to allocate ANE cmd ring surface");
                    return NULL;
                }
                if (IOSurfaceLock(cs, 0, NULL) == kIOReturnSuccess) {
                    void *base = IOSurfaceGetBaseAddress(cs);
                    if (base) memset(base, 0, cBytes);
                    IOSurfaceUnlock(cs, 0, NULL);
                }
                k->cmdRing[r] = cs;
                k->objCmdRing[r] = (void *)CFBridgingRetain(oc);
            }
        }
        k->numElems = stateElemsFP16;
        k->numBytes = nBytes;
        k->cmdElems = cmdElemsFP16;
        k->currentIdx = 0;
        k->syncReqDirty = true;
        return k;
    }
}

ANEKernel *ane_compile_mil(
    const char *milText,
    const ANEWeightBlob *weights,
    size_t numWeights,
    size_t stateElemsFP16,
    char *errBuf,
    size_t errBufSize
) {
    return ane_compile_mil_with_cmd(milText, weights, numWeights, stateElemsFP16, 0, errBuf, errBufSize);
}

void ane_destroy_kernel(ANEKernel *k) {
    if (!k) return;
    @autoreleasepool {
        unmap_sync_requests(k);
        id model = k->modelPtr ? (__bridge_transfer id)k->modelPtr : nil;
        if (model) {
            std::lock_guard<std::mutex> lk(g_compileMtx);
            NSError *err = nil;
            ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(model, @selector(unloadWithQoS:error:), 21, &err);
        }
        if (k->objAPtr) (void)(__bridge_transfer id)k->objAPtr;
        if (k->objBPtr) (void)(__bridge_transfer id)k->objBPtr;
        for (int r = 0; r < ANE_CMD_RING_SIZE; r++) {
            if (k->objCmdRing[r]) (void)(__bridge_transfer id)k->objCmdRing[r];
            if (k->cmdRing[r]) CFRelease(k->cmdRing[r]);
        }
        if (k->objSharedCmdPtr) (void)(__bridge_transfer id)k->objSharedCmdPtr;
        if (k->sharedCmdSurf) CFRelease(k->sharedCmdSurf);
        if (k->surfA) CFRelease(k->surfA);
        if (k->surfB) CFRelease(k->surfB);
    }
    free(k);
}

void *ane_create_cmd_surface(size_t cmdElemsFP16) {
    @autoreleasepool {
        size_t cBytes = align_page_bytes(cmdElemsFP16 > 0 ? cmdElemsFP16 : 32);
        if (cBytes == 0) return NULL;
        IOSurfaceRef s = create_ane_surface(cBytes);
        if (s) {
            if (IOSurfaceLock(s, 0, NULL) == kIOReturnSuccess) {
                void *base = IOSurfaceGetBaseAddress(s);
                if (base) memset(base, 0, cBytes);
                IOSurfaceUnlock(s, 0, NULL);
            }
        }
        return (void *)s;
    }
}

void ane_release_cmd_surface(void *ioSurfaceRef) {
    if (ioSurfaceRef) CFRelease((IOSurfaceRef)ioSurfaceRef);
}

void ane_write_cmd_surface_f32(void *ioSurfaceRef, const float *cmdF32, size_t count) {
    if (!ioSurfaceRef || !cmdF32 || count == 0) return;
    IOSurfaceRef s = (IOSurfaceRef)ioSurfaceRef;
    size_t maxElems = IOSurfaceGetAllocSize(s) / sizeof(uint16_t);
    size_t n = count < maxElems ? count : maxElems;
    if (IOSurfaceLock(s, 0, NULL) != kIOReturnSuccess) return;
    uint16_t *dst = (uint16_t *)IOSurfaceGetBaseAddress(s);
    if (dst) {
        for (size_t i = 0; i < n; i++) dst[i] = f32_to_f16(cmdF32[i]);
    }
    IOSurfaceUnlock(s, 0, NULL);
}

void ane_write_cmd_f32(ANEKernel *k, const float *cmdF32, size_t count) {
    if (!k || k->cmdElems == 0 || !cmdF32 || count == 0) return;
    @autoreleasepool {
        if (k->objSharedCmdPtr || k->sharedCmdSurf) {
            unmap_sync_requests(k);
            if (k->objSharedCmdPtr) { (void)(__bridge_transfer id)k->objSharedCmdPtr; k->objSharedCmdPtr = NULL; }
            if (k->sharedCmdSurf) { CFRelease(k->sharedCmdSurf); k->sharedCmdSurf = NULL; }
        }
        k->cmdRingIdx = (k->cmdRingIdx + 1) % ANE_CMD_RING_SIZE;
        IOSurfaceRef s = k->cmdRing[k->cmdRingIdx];
        size_t maxElems = IOSurfaceGetAllocSize(s) / sizeof(uint16_t);
        size_t lim = k->cmdElems < maxElems ? k->cmdElems : maxElems;
        size_t n = count < lim ? count : lim;
        if (IOSurfaceLock(s, 0, NULL) == kIOReturnSuccess) {
            uint16_t *dst = (uint16_t *)IOSurfaceGetBaseAddress(s);
            if (dst) {
                for (size_t i = 0; i < n; i++) dst[i] = f32_to_f16(cmdF32[i]);
                if (n < lim) memset(dst + n, 0, (lim - n) * sizeof(uint16_t));
            }
            IOSurfaceUnlock(s, 0, NULL);
        }
        k->syncReqDirty = true;
    }
}

bool ane_bind_shared_cmd_surface(ANEKernel *k, void *ioSurfaceRef) {
    if (!k || !ioSurfaceRef || k->cmdElems == 0) return false;
    IOSurfaceRef newSurf = (IOSurfaceRef)ioSurfaceRef;
    if (IOSurfaceGetAllocSize(newSurf) < k->cmdElems * sizeof(uint16_t)) return false;
    @autoreleasepool {
        id objCmd = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(g_SurfCls, @selector(objectWithIOSurface:), newSurf);
        if (!objCmd) return false;
        unmap_sync_requests(k);
        CFRetain(newSurf);
        if (k->sharedCmdSurf) CFRelease(k->sharedCmdSurf);
        k->sharedCmdSurf = newSurf;
        if (k->objSharedCmdPtr) { (void)(__bridge_transfer id)k->objSharedCmdPtr; k->objSharedCmdPtr = NULL; }
        k->objSharedCmdPtr = (void *)CFBridgingRetain(objCmd);
        k->syncReqDirty = true;
        return true;
    }
}

void ane_write_state_f32(ANEKernel *k, const float *srcF32, size_t count) {
    if (!k || !srcF32 || count == 0) return;
    g_cpuStateLocks.fetch_add(1, std::memory_order_relaxed);
    size_t n = count < k->numElems ? count : k->numElems;
    IOSurfaceRef surf = (k->currentIdx == 0) ? k->surfA : k->surfB;
    if (IOSurfaceLock(surf, 0, NULL) != kIOReturnSuccess) return;
    uint16_t *dst = (uint16_t *)IOSurfaceGetBaseAddress(surf);
    if (dst) {
        for (size_t i = 0; i < n; i++) dst[i] = f32_to_f16(srcF32[i]);
    }
    IOSurfaceUnlock(surf, 0, NULL);
}

void ane_read_state_f32(ANEKernel *k, float *dstF32, size_t count) {
    if (!k || !dstF32 || count == 0) return;
    g_cpuStateLocks.fetch_add(1, std::memory_order_relaxed);
    size_t n = count < k->numElems ? count : k->numElems;
    IOSurfaceRef surf = (k->currentIdx == 0) ? k->surfA : k->surfB;
    if (IOSurfaceLock(surf, kIOSurfaceLockReadOnly, NULL) != kIOReturnSuccess) return;
    const uint16_t *src = (const uint16_t *)IOSurfaceGetBaseAddress(surf);
    if (src) {
        for (size_t i = 0; i < n; i++) dstF32[i] = f16_to_f32(src[i]);
    }
    IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, NULL);
}

__fp16 *ane_lock_state_fp16(ANEKernel *k, bool readOnly) {
    if (!k) return NULL;
    g_cpuStateLocks.fetch_add(1, std::memory_order_relaxed);
    IOSurfaceRef surf = (k->currentIdx == 0) ? k->surfA : k->surfB;
    IOSurfaceLockOptions opts = readOnly ? kIOSurfaceLockReadOnly : 0;
    if (IOSurfaceLock(surf, opts, NULL) != kIOReturnSuccess) return NULL;
    __fp16 *base = (__fp16 *)IOSurfaceGetBaseAddress(surf);
    if (!base) {
        IOSurfaceUnlock(surf, opts, NULL);
        return NULL;
    }
    return base;
}

void ane_unlock_state_fp16(ANEKernel *k, bool readOnly) {
    if (!k) return;
    IOSurfaceRef surf = (k->currentIdx == 0) ? k->surfA : k->surfB;
    IOSurfaceUnlock(surf, readOnly ? kIOSurfaceLockReadOnly : 0, NULL);
}

size_t ane_state_elem_count(ANEKernel *k) {
    return k ? k->numElems : 0;
}

void ane_get_zero_copy_buffers(ANEKernel *k, void **ptrA, void **ptrB, size_t *alignedBytes, int *currentIdx) {
    if (!k) {
        if (ptrA) *ptrA = NULL;
        if (ptrB) *ptrB = NULL;
        if (alignedBytes) *alignedBytes = 0;
        if (currentIdx) *currentIdx = 0;
        return;
    }
    if (ptrA) *ptrA = IOSurfaceGetBaseAddress(k->surfA);
    if (ptrB) *ptrB = IOSurfaceGetBaseAddress(k->surfB);
    if (alignedBytes) *alignedBytes = k->numBytes;
    if (currentIdx) *currentIdx = k->currentIdx;
}

double ane_step(ANEKernel *k, char *errBuf, size_t errBufSize) {
    if (!k) return -1.0;
    @autoreleasepool {
        if (k->syncReqDirty || !k->reqABPtr || !k->reqBAPtr) {
            if (!rebuild_sync_requests(k)) {
                if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE IOSurface map failed");
                return -1.0;
            }
        }
        id model = (__bridge id)k->modelPtr;
        id req = (__bridge id)((k->currentIdx == 0) ? k->reqABPtr : k->reqBAPtr);
        NSError *err = nil;
        uint64_t t0 = mach_absolute_time();
        BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
            model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, req, &err);
        uint64_t t1 = mach_absolute_time();
        if (!ok) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE eval failed: %s", err ? err.localizedDescription.UTF8String : "unknown");
            return -1.0;
        }
        k->currentIdx ^= 1;
        return (double)(t1 - t0) * g_tb.numer / g_tb.denom / 1000.0;
    }
}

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
) {
    if (!k || !g_SigEvCls || !g_WaitEvCls || !g_SharedEvsCls) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE shared events unavailable");
        return false;
    }
    @autoreleasepool {
        id model = (__bridge id)k->modelPtr;
        id objIn  = (__bridge id)((k->currentIdx == 0) ? k->objAPtr : k->objBPtr);
        id objOut = (__bridge id)((k->currentIdx == 0) ? k->objBPtr : k->objAPtr);

        NSMutableArray *sigArr = [NSMutableArray arrayWithCapacity:1];
        if (signalMtlSharedEvent) {
            id mtlSig = (__bridge id)signalMtlSharedEvent;
            id ioSig = ((id(*)(id, SEL))objc_msgSend)(mtlSig, @selector(IOSurfaceSharedEvent));
            id sEv = ioSig ? ((id(*)(id, SEL, uint64_t, uint32_t, int64_t, id))objc_msgSend)(
                g_SigEvCls, @selector(signalEventWithValue:symbolIndex:eventType:sharedEvent:),
                signalValue, 0, (int64_t)0, ioSig) : nil;
            if (!sEv) {
                if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to bridge ANE signal event");
                return false;
            }
            [sigArr addObject:sEv];
        }

        NSMutableArray *waitArr = [NSMutableArray arrayWithCapacity:2];
        if (waitMtlSharedEvent1 && waitValue1 > 0) {
            id mtlWait = (__bridge id)waitMtlSharedEvent1;
            id ioWait = ((id(*)(id, SEL))objc_msgSend)(mtlWait, @selector(IOSurfaceSharedEvent));
            id wEv = ioWait ? ((id(*)(id, SEL, uint64_t, id, uint64_t))objc_msgSend)(
                g_WaitEvCls, @selector(waitEventWithValue:sharedEvent:eventType:),
                waitValue1, ioWait, (uint64_t)0) : nil;
            if (!wEv) {
                if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to bridge ANE wait event 1");
                return false;
            }
            [waitArr addObject:wEv];
        }
        if (waitMtlSharedEvent2 && waitValue2 > 0) {
            id mtlWait = (__bridge id)waitMtlSharedEvent2;
            id ioWait = ((id(*)(id, SEL))objc_msgSend)(mtlWait, @selector(IOSurfaceSharedEvent));
            id wEv = ioWait ? ((id(*)(id, SEL, uint64_t, id, uint64_t))objc_msgSend)(
                g_WaitEvCls, @selector(waitEventWithValue:sharedEvent:eventType:),
                waitValue2, ioWait, (uint64_t)0) : nil;
            if (!wEv) {
                if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to bridge ANE wait event 2");
                return false;
            }
            [waitArr addObject:wEv];
        }

        id evs = ((id(*)(id, SEL, id, id))objc_msgSend)(
            g_SharedEvsCls, @selector(sharedEventsWithSignalEvents:waitEvents:), sigArr, waitArr);
        if (!evs) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to build ANE shared events container");
            return false;
        }

        void *cmdObjPtr = active_cmd_obj(k);
        NSArray *inputs = cmdObjPtr ? @[objIn, (__bridge id)cmdObjPtr] : @[objIn];
        NSArray *inIdx  = cmdObjPtr ? @[@0, @1] : @[@0];
        id req = ((id(*)(id, SEL, id, id, id, id, id, id, id, id))objc_msgSend)(
            g_ReqCls, @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:),
            inputs, inIdx, @[objOut], @[@0], nil, nil, @0, evs);
        if (!req) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to build ANE async request");
            return false;
        }

        void (^doneBlock)(BOOL, NSError *) = ^(BOOL success, NSError *e) {
            (void)evs; (void)sigArr; (void)waitArr; (void)success; (void)e;
        };
        ((void(*)(id, SEL, id))objc_msgSend)(req, @selector(setCompletionHandler:), doneBlock);

        static NSDictionary *hwSyncOpts = nil;
        static dispatch_once_t onceTok;
        dispatch_once(&onceTok, ^{
            hwSyncOpts = @{
                @"kANEFDisableIOFencesUseSharedEventsKey": @YES,
                @"kANEFEnableFWToFWSignal": @YES,
            };
        });

        NSError *err = nil;
        BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
            model, @selector(evaluateWithQoS:options:request:error:), 21, hwSyncOpts, req, &err);
        if (!ok) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE async HW sync failed: %s", err ? err.localizedDescription.UTF8String : "unknown");
            return false;
        }
        k->currentIdx ^= 1;
        return true;
    }
}

bool ane_step_async_hw_sync(
    ANEKernel *k,
    void *signalMtlSharedEvent,
    uint64_t signalValue,
    void *waitMtlSharedEvent,
    uint64_t waitValue,
    char *errBuf,
    size_t errBufSize
) {
    return ane_step_async_hw_sync_ex(k, signalMtlSharedEvent, signalValue, waitMtlSharedEvent, waitValue, NULL, 0, errBuf, errBufSize);
}

bool ane_step_async_chain_multi(
    ANEKernel *k,
    int steps,
    void *laneMtlSharedEvent,
    uint64_t *ioLaneSeq,
    void *gpuDoneMtlSharedEvent,
    uint64_t gpuWaitValue,
    char *errBuf,
    size_t errBufSize
) {
    if (!k || !laneMtlSharedEvent || !ioLaneSeq || steps < 1) return false;
    for (int i = 0; i < steps; i++) {
        uint64_t prevSeq = *ioLaneSeq;
        uint64_t nextSeq = prevSeq + 1;
        void *w2 = (i == 0 && gpuDoneMtlSharedEvent && gpuWaitValue > 0) ? gpuDoneMtlSharedEvent : NULL;
        uint64_t w2v = w2 ? gpuWaitValue : 0;
        if (!ane_step_async_hw_sync_ex(k, laneMtlSharedEvent, nextSeq, laneMtlSharedEvent, prevSeq, w2, w2v, errBuf, errBufSize)) {
            return false;
        }
        *ioLaneSeq = nextSeq;
    }
    return true;
}

double ane_step_dual_multi(ANEKernel *k0, int steps0, ANEKernel *k1, int steps1, double *us0, double *us1) {
    if (us0) *us0 = 0.0;
    if (us1) *us1 = 0.0;
    if (!ane_init_runtime() || g_tb.denom == 0) return -1.0;
    if (steps0 < 0 || steps1 < 0) return -1.0;
    if ((steps0 > 0 && !k0) || (steps1 > 0 && !k1)) return -1.0;
    if (steps0 == 0 && steps1 == 0) return 0.0;

    if (k0 && k0 == k1 && steps0 > 0 && steps1 > 0) {
        uint64_t w0 = mach_absolute_time();
        double tA = 0.0, tB = 0.0;
        for (int i = 0; i < steps0; i++) {
            double u = ane_step(k0, NULL, 0);
            if (u < 0.0) return -1.0;
            tA += u;
        }
        for (int i = 0; i < steps1; i++) {
            double u = ane_step(k1, NULL, 0);
            if (u < 0.0) return -1.0;
            tB += u;
        }
        uint64_t w1 = mach_absolute_time();
        if (us0) *us0 = tA;
        if (us1) *us1 = tB;
        return (double)(w1 - w0) * g_tb.numer / g_tb.denom / 1000.0;
    }

    static dispatch_queue_t q0 = nil;
    static dispatch_queue_t q1 = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
        q0 = dispatch_queue_create("com.anephysics.ane0", attr);
        q1 = dispatch_queue_create("com.anephysics.ane1", attr);
    });
    __block double tA = 0.0, tB = 0.0;
    __block bool okA = true, okB = true;
    dispatch_group_t grp = dispatch_group_create();
    uint64_t w0 = mach_absolute_time();
    if (steps0 > 0) {
        dispatch_group_async(grp, q0, ^{
            for (int i = 0; i < steps0; i++) {
                double u = ane_step(k0, NULL, 0);
                if (u < 0.0) { okA = false; break; }
                tA += u;
            }
        });
    }
    if (steps1 > 0) {
        dispatch_group_async(grp, q1, ^{
            for (int i = 0; i < steps1; i++) {
                double u = ane_step(k1, NULL, 0);
                if (u < 0.0) { okB = false; break; }
                tB += u;
            }
        });
    }
    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    uint64_t w1 = mach_absolute_time();
    if (us0) *us0 = tA;
    if (us1) *us1 = tB;
    if (!okA || !okB) return -1.0;
    return (double)(w1 - w0) * g_tb.numer / g_tb.denom / 1000.0;
}

double ane_step_dual(ANEKernel *k0, ANEKernel *k1, double *us0, double *us1) {
    return ane_step_dual_multi(k0, 1, k1, 1, us0, us1);
}

void ane_get_cache_stats(uint64_t *hits, uint64_t *misses) {
    if (hits) *hits = g_cacheHits.load(std::memory_order_relaxed);
    if (misses) *misses = g_cacheMisses.load(std::memory_order_relaxed);
}

uint64_t ane_get_cpu_state_lock_count(void) {
    return g_cpuStateLocks.load(std::memory_order_relaxed);
}

void ane_reset_cpu_state_lock_count(void) {
    g_cpuStateLocks.store(0, std::memory_order_relaxed);
}

bool ane_verify_fail_closed(char *msgBuf, size_t msgBufSize) {
    if (!ane_init_runtime()) {
        if (msgBuf && msgBufSize) snprintf(msgBuf, msgBufSize, "FAIL: AppleNeuralEngine.framework unavailable");
        return false;
    }
    const char *illegalMIL =
        "program(1.3)\n"
        "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n"
        "{\n"
        "    func main<ios18>(tensor<fp32, [1, 4, 8, 8]> x) {\n"
        "        tensor<fp32, [1, 4, 8, 8]> y = erf(x = x)[name = string(\"bad_op\")];\n"
        "    } -> (y);\n"
        "}\n";
    char err[256] = {0};
    ANEKernel *bad = ane_compile_mil(illegalMIL, NULL, 0, 4 * 8 * 8, err, sizeof(err));
    if (bad != NULL) {
        ane_destroy_kernel(bad);
        if (msgBuf && msgBufSize) snprintf(msgBuf, msgBufSize, "UNEXPECTED: illegal graph compiled!");
        return false;
    }
    if (msgBuf && msgBufSize) snprintf(msgBuf, msgBufSize, "PASS (fail-closed rejected): %s", err);
    return true;
}
