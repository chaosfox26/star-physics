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

static bool g_aneLoaded = false;
static Class g_DevInfo = nil;
static Class g_DescCls = nil;
static Class g_ModelCls = nil;
static Class g_ReqCls = nil;
static Class g_SurfCls = nil;
static Class g_SigEvCls = nil;
static Class g_WaitEvCls = nil;
static Class g_SharedEvsCls = nil;
static mach_timebase_info_data_t g_tb = {0, 0};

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

struct ANEKernel {
    void *modelPtr;
    void *tmpDirPtr;
    IOSurfaceRef surfA;
    IOSurfaceRef surfB;
    void *objAPtr;
    void *objBPtr;
    void *reqABPtr;
    void *reqBAPtr;
    size_t numElems;
    size_t numBytes;
    int currentIdx;
};

bool ane_init_runtime(void) {
    if (g_aneLoaded) return true;
    mach_timebase_info(&g_tb);
    void *h = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
    if (!h) return false;
    g_DevInfo = NSClassFromString(@"_ANEDeviceInfo");
    g_DescCls = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    g_ModelCls = NSClassFromString(@"_ANEInMemoryModel");
    g_ReqCls = NSClassFromString(@"_ANERequest");
    g_SurfCls = NSClassFromString(@"_ANEIOSurfaceObject");
    g_SigEvCls = NSClassFromString(@"_ANESharedSignalEvent");
    g_WaitEvCls = NSClassFromString(@"_ANESharedWaitEvent");
    g_SharedEvsCls = NSClassFromString(@"_ANESharedEvents");
    g_aneLoaded = (g_DevInfo && g_DescCls && g_ModelCls && g_ReqCls && g_SurfCls);
    return g_aneLoaded;
}

void ane_poll_power_states(int *ane0State, int *ane1State) {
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

ANEKernel *ane_compile_mil(
    const char *milText,
    const ANEWeightBlob *weights,
    size_t numWeights,
    size_t stateElemsFP16,
    char *errBuf,
    size_t errBufSize
) {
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

        NSString *hexId = ((id(*)(id, SEL))objc_msgSend)(model, @selector(hexStringIdentifier));
        NSString *tmpDir = [NSTemporaryDirectory() stringByAppendingPathComponent:hexId];
        NSFileManager *fm = [NSFileManager defaultManager];
        [fm createDirectoryAtPath:[tmpDir stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
        [milData writeToFile:[tmpDir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        for (size_t i = 0; i < numWeights; i++) {
            NSString *vp = [NSString stringWithUTF8String:weights[i].virtualPath];
            NSString *rel = [vp stringByReplacingOccurrencesOfString:@"@model_path/" withString:@""];
            NSString *fullPath = [tmpDir stringByAppendingPathComponent:rel];
            [fm createDirectoryAtPath:[fullPath stringByDeletingLastPathComponent] withIntermediateDirectories:YES attributes:nil error:nil];
            NSData *wd = [NSData dataWithBytes:weights[i].data length:weights[i].size];
            [wd writeToFile:fullPath atomically:YES];
        }

        NSError *err = nil;
        BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            model, @selector(compileWithQoS:options:error:), 21, @{}, &err);
        if (!ok) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE compile rejected: %s", err ? err.localizedDescription.UTF8String : "unknown");
            [fm removeItemAtPath:tmpDir error:nil];
            return NULL;
        }

        ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            model, @selector(loadWithQoS:options:error:), 21, @{}, &err);
        if (!ok) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE load failed: %s", err ? err.localizedDescription.UTF8String : "unknown");
            [fm removeItemAtPath:tmpDir error:nil];
            return NULL;
        }

        size_t pageSz = (size_t)getpagesize();
        size_t rawBytes = stateElemsFP16 * sizeof(uint16_t);
        size_t nBytes = ((rawBytes + pageSz - 1) / pageSz) * pageSz;
        IOSurfaceRef surfA = create_ane_surface(nBytes);
        IOSurfaceRef surfB = create_ane_surface(nBytes);

        id objA = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(g_SurfCls, @selector(objectWithIOSurface:), surfA);
        id objB = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(g_SurfCls, @selector(objectWithIOSurface:), surfB);

        id reqAB = ((id(*)(id, SEL, id, id, id, id, id, id))objc_msgSend)(
            g_ReqCls, @selector(requestWithInputs:inputIndices:outputs:outputIndices:perfStats:procedureIndex:),
            @[objA], @[@0], @[objB], @[@0], nil, @0);
        id reqBA = ((id(*)(id, SEL, id, id, id, id, id, id))objc_msgSend)(
            g_ReqCls, @selector(requestWithInputs:inputIndices:outputs:outputIndices:perfStats:procedureIndex:),
            @[objB], @[@0], @[objA], @[@0], nil, @0);

        ((BOOL(*)(id, SEL, id, BOOL, NSError **))objc_msgSend)(model, @selector(mapIOSurfacesWithRequest:cacheInference:error:), reqAB, YES, &err);
        ((BOOL(*)(id, SEL, id, BOOL, NSError **))objc_msgSend)(model, @selector(mapIOSurfacesWithRequest:cacheInference:error:), reqBA, YES, &err);

        ANEKernel *k = (ANEKernel *)calloc(1, sizeof(ANEKernel));
        k->modelPtr = (void *)CFBridgingRetain(model);
        k->tmpDirPtr = (void *)CFBridgingRetain(tmpDir);
        k->surfA = surfA;
        k->surfB = surfB;
        k->objAPtr = (void *)CFBridgingRetain(objA);
        k->objBPtr = (void *)CFBridgingRetain(objB);
        k->reqABPtr = (void *)CFBridgingRetain(reqAB);
        k->reqBAPtr = (void *)CFBridgingRetain(reqBA);
        k->numElems = stateElemsFP16;
        k->numBytes = nBytes;
        k->currentIdx = 0;
        return k;
    }
}

void ane_destroy_kernel(ANEKernel *k) {
    if (!k) return;
    @autoreleasepool {
        id model = (__bridge_transfer id)k->modelPtr;
        NSString *tmpDir = (__bridge_transfer NSString *)k->tmpDirPtr;
        (void)(__bridge_transfer id)k->objAPtr;
        (void)(__bridge_transfer id)k->objBPtr;
        (void)(__bridge_transfer id)k->reqABPtr;
        (void)(__bridge_transfer id)k->reqBAPtr;
        NSError *err = nil;
        ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(model, @selector(unloadWithQoS:error:), 21, &err);
        [[NSFileManager defaultManager] removeItemAtPath:tmpDir error:nil];
        if (k->surfA) CFRelease(k->surfA);
        if (k->surfB) CFRelease(k->surfB);
    }
    free(k);
}

void ane_write_state_f32(ANEKernel *k, const float *srcF32, size_t count) {
    if (!k || !srcF32) return;
    size_t n = count < k->numElems ? count : k->numElems;
    IOSurfaceRef surf = (k->currentIdx == 0) ? k->surfA : k->surfB;
    IOSurfaceLock(surf, 0, NULL);
    uint16_t *dst = (uint16_t *)IOSurfaceGetBaseAddress(surf);
    for (size_t i = 0; i < n; i++) dst[i] = f32_to_f16(srcF32[i]);
    IOSurfaceUnlock(surf, 0, NULL);
}

void ane_read_state_f32(ANEKernel *k, float *dstF32, size_t count) {
    if (!k || !dstF32) return;
    size_t n = count < k->numElems ? count : k->numElems;
    IOSurfaceRef surf = (k->currentIdx == 0) ? k->surfA : k->surfB;
    IOSurfaceLock(surf, kIOSurfaceLockReadOnly, NULL);
    const uint16_t *src = (const uint16_t *)IOSurfaceGetBaseAddress(surf);
    for (size_t i = 0; i < n; i++) dstF32[i] = f16_to_f32(src[i]);
    IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, NULL);
}

__fp16 *ane_lock_state_fp16(ANEKernel *k, bool readOnly) {
    if (!k) return NULL;
    IOSurfaceRef surf = (k->currentIdx == 0) ? k->surfA : k->surfB;
    IOSurfaceLock(surf, readOnly ? kIOSurfaceLockReadOnly : 0, NULL);
    return (__fp16 *)IOSurfaceGetBaseAddress(surf);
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
    if (!k) return;
    if (ptrA) *ptrA = IOSurfaceGetBaseAddress(k->surfA);
    if (ptrB) *ptrB = IOSurfaceGetBaseAddress(k->surfB);
    if (alignedBytes) *alignedBytes = k->numBytes;
    if (currentIdx) *currentIdx = k->currentIdx;
}

double ane_step(ANEKernel *k, char *errBuf, size_t errBufSize) {
    if (!k) return -1.0;
    @autoreleasepool {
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

bool ane_step_async_hw_sync(
    ANEKernel *k,
    void *signalMtlSharedEvent,
    uint64_t signalValue,
    void *waitMtlSharedEvent,
    uint64_t waitValue,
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
            id sEv = ((id(*)(id, SEL, uint64_t, uint32_t, int64_t, id))objc_msgSend)(
                g_SigEvCls, @selector(signalEventWithValue:symbolIndex:eventType:sharedEvent:),
                signalValue, 0, (int64_t)0, ioSig);
            if (sEv) [sigArr addObject:sEv];
        }

        NSMutableArray *waitArr = [NSMutableArray arrayWithCapacity:1];
        if (waitMtlSharedEvent) {
            id mtlWait = (__bridge id)waitMtlSharedEvent;
            id ioWait = ((id(*)(id, SEL))objc_msgSend)(mtlWait, @selector(IOSurfaceSharedEvent));
            id wEv = ((id(*)(id, SEL, uint64_t, id, uint64_t))objc_msgSend)(
                g_WaitEvCls, @selector(waitEventWithValue:sharedEvent:eventType:),
                waitValue, ioWait, (uint64_t)0);
            if (wEv) [waitArr addObject:wEv];
        }

        id evs = ((id(*)(id, SEL, id, id))objc_msgSend)(
            g_SharedEvsCls, @selector(sharedEventsWithSignalEvents:waitEvents:), sigArr, waitArr);
        id req = ((id(*)(id, SEL, id, id, id, id, id, id, id, id))objc_msgSend)(
            g_ReqCls, @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:),
            @[objIn], @[@0], @[objOut], @[@0], nil, nil, @0, evs);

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

double ane_step_dual_multi(ANEKernel *k0, int steps0, ANEKernel *k1, int steps1, double *us0, double *us1) {
    static dispatch_queue_t q0 = nil;
    static dispatch_queue_t q1 = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
        q0 = dispatch_queue_create("com.anephysics.ane0", attr);
        q1 = dispatch_queue_create("com.anephysics.ane1", attr);
    });
    __block double tA = 0.0, tB = 0.0;
    dispatch_group_t grp = dispatch_group_create();
    uint64_t w0 = mach_absolute_time();
    dispatch_group_async(grp, q0, ^{
        for (int i = 0; i < steps0; i++) {
            double u = ane_step(k0, NULL, 0);
            if (u > 0) tA += u;
        }
    });
    dispatch_group_async(grp, q1, ^{
        for (int i = 0; i < steps1; i++) {
            double u = ane_step(k1, NULL, 0);
            if (u > 0) tB += u;
        }
    });
    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    uint64_t w1 = mach_absolute_time();
    if (us0) *us0 = tA;
    if (us1) *us1 = tB;
    return (double)(w1 - w0) * g_tb.numer / g_tb.denom / 1000.0;
}

double ane_step_dual(ANEKernel *k0, ANEKernel *k1, double *us0, double *us1) {
    return ane_step_dual_multi(k0, 1, k1, 1, us0, us1);
}

bool ane_verify_fail_closed(char *msgBuf, size_t msgBufSize) {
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
