#import "ane_backend_internal.h"
#import <Foundation/Foundation.h>
#import <CommonCrypto/CommonDigest.h>
#import <objc/runtime.h>
#import <mach/mach_time.h>
#if !TARGET_OS_IPHONE
#import <IOKit/IOKitLib.h>
#import <objc/message.h>
#import <dlfcn.h>
#endif
#import <ctype.h>
#import <math.h>
#import <string.h>
#import <stdlib.h>
#import <stdio.h>
#import <unistd.h>
#import <algorithm>
#import <atomic>
#import <mutex>
#import <string>
#import <vector>

static const char *const kAneRuntimeMilHeader =
    "program(1.3)\n"
    "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n"
    "{\n";

static std::atomic<bool> g_aneLoaded{false};
static std::atomic<bool> g_runtimeInited{false};
static std::mutex g_runtimeMtx;
static ANERuntimeCaps g_caps = {};
static mach_timebase_info_data_t g_tb = {0, 0};
static std::atomic<uint64_t> g_cacheHits{0};
static std::atomic<uint64_t> g_cacheMisses{0};
static std::atomic<uint64_t> g_cpuStateLocks{0};
static const ANEBackendOps *g_backend = NULL;

static std::mutex g_modelDirMtx;
static std::string g_coremlModelDir;
static std::atomic<bool> g_verifyComputePlanOnLoad{true};

static std::mutex g_captureMtx;
static ANEMilCaptureCallback g_captureCb = NULL;
static void *g_captureUserCtx = NULL;
static bool g_captureIntercept = false;

#if !TARGET_OS_IPHONE
static std::mutex g_compileMtx;
static Class g_DevInfo = nil;
static Class g_DescCls = nil;
static Class g_ModelCls = nil;
static Class g_ReqCls = nil;
static Class g_SurfCls = nil;
static Class g_SigEvCls = nil;
static Class g_WaitEvCls = nil;
static Class g_SharedEvsCls = nil;
static Class g_IOSurfSharedEvCls = nil;
#endif

static inline uint16_t f32_to_f16(float f) {
    if (!isfinite(f)) {
        f = 0.0f;
    } else if (f > 65504.0f) {
        f = 65504.0f;
    } else if (f < -65504.0f) {
        f = -65504.0f;
    }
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

static inline void *active_cmd_obj(const ANEKernel *k) {
    if (k->objSharedCmdPtr) return k->objSharedCmdPtr;
    return k->objCmdRing[k->cmdRingIdx];
}

static inline void *active_ext_in_obj(const ANEKernel *k) {
    if (k->objExtInBoundPtr) return k->objExtInBoundPtr;
    return k->objExtInDefaultPtr;
}

void ane_internal_record_cache_hit(void) {
    g_cacheHits.fetch_add(1, std::memory_order_relaxed);
}

void ane_internal_record_cache_miss(void) {
    g_cacheMisses.fetch_add(1, std::memory_order_relaxed);
}

size_t ane_internal_get_model_dir(char *outBuf, size_t outBufSize) {
    std::lock_guard<std::mutex> lk(g_modelDirMtx);
    if (outBuf && outBufSize > 0) {
        size_t n = g_coremlModelDir.size();
        if (n >= outBufSize) n = outBufSize - 1;
        memcpy(outBuf, g_coremlModelDir.data(), n);
        outBuf[n] = '\0';
    }
    return g_coremlModelDir.size();
}

bool ane_internal_get_verify_on_load(void) {
    return g_verifyComputePlanOnLoad.load(std::memory_order_relaxed);
}

IOSurfaceRef ane_internal_create_flat_surface(size_t bytes) {
    return create_ane_surface(bytes);
}

void *ane_internal_active_cmd_obj(const ANEKernel *k) {
    return k ? active_cmd_obj(k) : NULL;
}

void *ane_internal_active_ext_in_obj(const ANEKernel *k) {
    return k ? active_ext_in_obj(k) : NULL;
}

void ane_set_mil_capture_hook(ANEMilCaptureCallback cb, void *userCtx, bool interceptCompile) {
    std::lock_guard<std::mutex> lk(g_captureMtx);
    g_captureCb = cb;
    g_captureUserCtx = userCtx;
    g_captureIntercept = (cb != NULL) ? interceptCompile : false;
}

void ane_coreml_set_model_dir(const char *dir) {
    std::lock_guard<std::mutex> lk(g_modelDirMtx);
    g_coremlModelDir = (dir && dir[0]) ? std::string(dir) : std::string();
}

void ane_coreml_set_verify_on_load(bool enable) {
    g_verifyComputePlanOnLoad.store(enable, std::memory_order_relaxed);
}

static void sha256_update_bytes(CC_SHA256_CTX *ctx, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    while (len > 0) {
        CC_LONG chunk = (len > 0x40000000ULL) ? (CC_LONG)0x40000000U : (CC_LONG)len;
        CC_SHA256_Update(ctx, p, chunk);
        p += chunk;
        len -= chunk;
    }
}

static void sha256_update_u64_le(CC_SHA256_CTX *ctx, uint64_t val) {
    uint8_t le[8];
    le[0] = (uint8_t)(val & 0xFFu);
    le[1] = (uint8_t)((val >> 8) & 0xFFu);
    le[2] = (uint8_t)((val >> 16) & 0xFFu);
    le[3] = (uint8_t)((val >> 24) & 0xFFu);
    le[4] = (uint8_t)((val >> 32) & 0xFFu);
    le[5] = (uint8_t)((val >> 40) & 0xFFu);
    le[6] = (uint8_t)((val >> 48) & 0xFFu);
    le[7] = (uint8_t)((val >> 56) & 0xFFu);
    CC_SHA256_Update(ctx, le, 8);
}

bool ane_coreml_compute_model_key(
    const char *milText,
    const ANEWeightBlob *weights,
    size_t numWeights,
    char *outHex,
    size_t outHexSize
) {
    if (!milText || !outHex || outHexSize < 65 || (numWeights > 0 && !weights)) {
        if (outHex && outHexSize > 0) outHex[0] = '\0';
        return false;
    }
    for (size_t i = 0; i < numWeights; i++) {
        if (!weights[i].virtualPath || (weights[i].size > 0 && !weights[i].data)) {
            outHex[0] = '\0';
            return false;
        }
    }

    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);

    static const char kDomainTag[] = "SP_COREML_V1\n";
    CC_SHA256_Update(&ctx, kDomainTag, 13);

    size_t milLen = strlen(milText);
    sha256_update_u64_le(&ctx, (uint64_t)milLen);
    sha256_update_bytes(&ctx, milText, milLen);

    sha256_update_u64_le(&ctx, (uint64_t)numWeights);

    std::vector<size_t> order(numWeights);
    for (size_t i = 0; i < numWeights; i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [weights](size_t a, size_t b) {
        return strcmp(weights[a].virtualPath, weights[b].virtualPath) < 0;
    });

    for (size_t idx : order) {
        const ANEWeightBlob &w = weights[idx];
        size_t vpLen = strlen(w.virtualPath);
        sha256_update_u64_le(&ctx, (uint64_t)vpLen);
        sha256_update_bytes(&ctx, w.virtualPath, vpLen);
        sha256_update_u64_le(&ctx, (uint64_t)w.size);
        if (w.size > 0) {
            sha256_update_bytes(&ctx, w.data, w.size);
        }
    }

    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);

    static const char kHex[] = "0123456789abcdef";
    for (size_t i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        outHex[i * 2 + 0] = kHex[(digest[i] >> 4) & 0xFu];
        outHex[i * 2 + 1] = kHex[digest[i] & 0xFu];
    }
    outHex[64] = '\0';
    return true;
}

int ane_parse_architecture_generation(const char *arch) {
    if (!arch) return -1;
    const unsigned char *p = (const unsigned char *)arch;
    while (*p && isspace(*p)) p++;
    if (*p != 'h' && *p != 'H') return -1;
    p++;
    if (!isdigit(*p)) return -1;
    long gen = 0;
    while (isdigit(*p)) {
        gen = gen * 10 + (*p - '0');
        if (gen > 10000) return -1;
        p++;
    }
    if (gen <= 0) return -1;
    if (*p && isalpha(*p)) p++;
    while (*p && isspace(*p)) p++;
    if (*p != '\0') return -1;
    return (int)gen;
}

bool ane_check_generation_floor(const char *arch, int minGeneration, char *errBuf, size_t errBufSize) {
    int gen = ane_parse_architecture_generation(arch);
    if (gen < 0) {
        if (errBuf && errBufSize) {
            snprintf(errBuf, errBufSize,
                "Unrecognized ANE architecture '%s' (requires modern Apple Silicon ANE generation h%d+)",
                (arch && arch[0]) ? arch : "<none>", minGeneration);
        }
        return false;
    }
    if (gen < minGeneration) {
        if (errBuf && errBufSize) {
            snprintf(errBuf, errBufSize,
                "Unsupported legacy ANE architecture '%s' (generation h%d < minimum h%d; requires modern Apple Silicon)",
                arch, gen, minGeneration);
        }
        return false;
    }
    return true;
}

bool ane_probe_selectors(const ANESelectorRequirement *reqs, size_t count, char *errBuf, size_t errBufSize) {
    if (count > 0 && !reqs) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Null selector requirement table");
        return false;
    }
    @autoreleasepool {
        for (size_t i = 0; i < count; i++) {
            if (!reqs[i].className || !reqs[i].selectorName) {
                if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Malformed selector requirement at index %zu", i);
                return false;
            }
            NSString *clsStr = [NSString stringWithUTF8String:reqs[i].className];
            Class cls = NSClassFromString(clsStr);
            if (!cls) {
                if (errBuf && errBufSize) {
                    snprintf(errBuf, errBufSize, "Missing required class '%s'", reqs[i].className);
                }
                return false;
            }
            SEL sel = sel_registerName(reqs[i].selectorName);
            BOOL ok = reqs[i].isClassMethod ? [cls respondsToSelector:sel] : [cls instancesRespondToSelector:sel];
            if (!ok) {
                if (errBuf && errBufSize) {
                    snprintf(errBuf, errBufSize, "Missing required %s selector '%s' on '%s'",
                        reqs[i].isClassMethod ? "class" : "instance",
                        reqs[i].selectorName, reqs[i].className);
                }
                return false;
            }
        }
        return true;
    }
}

#if !TARGET_OS_IPHONE

static id extract_io_shared_event(id evObj) {
    if (!evObj) return nil;
    if ([evObj respondsToSelector:@selector(IOSurfaceSharedEvent)]) {
        return ((id(*)(id, SEL))objc_msgSend)(evObj, @selector(IOSurfaceSharedEvent));
    }
    if (g_IOSurfSharedEvCls && [evObj isKindOfClass:g_IOSurfSharedEvCls]) {
        return evObj;
    }
    return nil;
}

static bool can_wait_shared_event_cpu(id evObj) {
    if (!evObj) return true;
    id ioEv = extract_io_shared_event(evObj);
    if ([evObj respondsToSelector:@selector(waitUntilSignaledValue:timeoutMS:)] ||
        [evObj respondsToSelector:@selector(signaledValue)]) {
        return true;
    }
    if (ioEv && ([ioEv respondsToSelector:@selector(waitUntilSignaledValue:timeoutMS:)] ||
                 [ioEv respondsToSelector:@selector(signaledValue)])) {
        return true;
    }
    return false;
}

static bool can_signal_shared_event_cpu(id evObj) {
    if (!evObj) return true;
    if ([evObj respondsToSelector:@selector(setSignaledValue:)]) return true;
    id ioEv = extract_io_shared_event(evObj);
    return (ioEv && [ioEv respondsToSelector:@selector(setSignaledValue:)]);
}

static bool wait_shared_event_cpu(id evObj, uint64_t targetVal, uint64_t timeoutMs) {
    if (!evObj || targetVal == 0) return true;
    if ([evObj respondsToSelector:@selector(waitUntilSignaledValue:timeoutMS:)]) {
        return ((BOOL(*)(id, SEL, uint64_t, uint64_t))objc_msgSend)(
            evObj, @selector(waitUntilSignaledValue:timeoutMS:), targetVal, timeoutMs) != NO;
    }
    id ioEv = extract_io_shared_event(evObj);
    if (ioEv && [ioEv respondsToSelector:@selector(waitUntilSignaledValue:timeoutMS:)]) {
        return ((BOOL(*)(id, SEL, uint64_t, uint64_t))objc_msgSend)(
            ioEv, @selector(waitUntilSignaledValue:timeoutMS:), targetVal, timeoutMs) != NO;
    }
    id pollTarget = [evObj respondsToSelector:@selector(signaledValue)] ? evObj
        : ((ioEv && [ioEv respondsToSelector:@selector(signaledValue)]) ? ioEv : nil);
    if (pollTarget) {
        uint64_t start = mach_absolute_time();
        uint64_t limitNs = (timeoutMs > UINT64_MAX / 1000000ULL) ? UINT64_MAX : (timeoutMs * 1000000ULL);
        for (;;) {
            uint64_t cur = ((uint64_t(*)(id, SEL))objc_msgSend)(pollTarget, @selector(signaledValue));
            if (cur >= targetVal) return true;
            uint64_t elapsedNs = (uint64_t)((double)(mach_absolute_time() - start) * g_tb.numer / (g_tb.denom ? g_tb.denom : 1));
            if (elapsedNs >= limitNs) return false;
            usleep(100);
        }
    }
    return false;
}

static bool signal_shared_event_cpu(id evObj, uint64_t val) {
    if (!evObj) return true;
    if ([evObj respondsToSelector:@selector(setSignaledValue:)]) {
        ((void(*)(id, SEL, uint64_t))objc_msgSend)(evObj, @selector(setSignaledValue:), val);
        return true;
    }
    id ioEv = extract_io_shared_event(evObj);
    if (ioEv && [ioEv respondsToSelector:@selector(setSignaledValue:)]) {
        ((void(*)(id, SEL, uint64_t))objc_msgSend)(ioEv, @selector(setSignaledValue:), val);
        return true;
    }
    return false;
}

static bool ane_priv_stage_and_compile(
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
        if (!vp || vp.length == 0) {
            [fm removeItemAtPath:tmpDir error:nil];
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid UTF-8 weight virtualPath");
            return false;
        }
        NSString *rel = [vp stringByReplacingOccurrencesOfString:@"@model_path/" withString:@""];
        if ([rel hasPrefix:@"/"] || [rel containsString:@".."]) {
            [fm removeItemAtPath:tmpDir error:nil];
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Unsafe weight virtualPath");
            return false;
        }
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

static void *ane_priv_compile_load(
    const char *milText,
    const ANEWeightBlob *weights,
    size_t numWeights,
    bool trackCacheStats,
    char *errBuf,
    size_t errBufSize
) {
    @autoreleasepool {
        NSData *milData = [NSData dataWithBytes:milText length:strlen(milText)];
        NSMutableDictionary *wDict = [NSMutableDictionary dictionary];
        for (size_t i = 0; i < numWeights; i++) {
            NSString *vp = [NSString stringWithUTF8String:weights[i].virtualPath];
            if (!vp || vp.length == 0) {
                if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid UTF-8 weight virtualPath");
                return NULL;
            }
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
                    if (trackCacheStats) g_cacheHits.fetch_add(1, std::memory_order_relaxed);
                } else {
                    if (g_caps.hasPurgeSelector) {
                        ((void(*)(id, SEL))objc_msgSend)(model, @selector(purgeCompiledModel));
                    }
                    cached = NO;
                    err = nil;
                }
            }
            if (!cached) {
                if (trackCacheStats) g_cacheMisses.fetch_add(1, std::memory_order_relaxed);
                if (!ane_priv_stage_and_compile(model, milData, weights, numWeights, errBuf, errBufSize)) {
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
        return (void *)CFBridgingRetain(model);
    }
}

static void ane_priv_unload_destroy(void *modelHandle) {
    if (!modelHandle) return;
    @autoreleasepool {
        id model = (__bridge_transfer id)modelHandle;
        std::lock_guard<std::mutex> lk(g_compileMtx);
        NSError *err = nil;
        ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(model, @selector(unloadWithQoS:error:), 21, &err);
    }
}

static void *ane_priv_wrap_surface(IOSurfaceRef surf) {
    if (!surf || !g_SurfCls) return NULL;
    @autoreleasepool {
        id obj = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(g_SurfCls, @selector(objectWithIOSurface:), surf);
        return obj ? (void *)CFBridgingRetain(obj) : NULL;
    }
}

static void ane_priv_release_surface(void *surfHandle) {
    if (!surfHandle) return;
    @autoreleasepool {
        (void)(__bridge_transfer id)surfHandle;
    }
}

static void *ane_priv_build_sync_request(void *inObj, void *cmdObj, void *extInObj, void *outObj, void *auxOutObj) {
    if (!inObj || !outObj || !g_ReqCls) return NULL;
    @autoreleasepool {
        NSMutableArray *inputs = [NSMutableArray arrayWithObject:(__bridge id)inObj];
        NSMutableArray *inIdx = [NSMutableArray arrayWithObject:@0];
        if (cmdObj) {
            [inIdx addObject:@(inputs.count)];
            [inputs addObject:(__bridge id)cmdObj];
        }
        if (extInObj) {
            [inIdx addObject:@(inputs.count)];
            [inputs addObject:(__bridge id)extInObj];
        }
        NSArray *outputs = auxOutObj ? @[(__bridge id)outObj, (__bridge id)auxOutObj] : @[(__bridge id)outObj];
        NSArray *outIdx = auxOutObj ? @[@0, @1] : @[@0];
        id req = ((id(*)(id, SEL, id, id, id, id, id, id))objc_msgSend)(
            g_ReqCls, @selector(requestWithInputs:inputIndices:outputs:outputIndices:perfStats:procedureIndex:),
            inputs, inIdx, outputs, outIdx, nil, @0);
        return req ? (void *)CFBridgingRetain(req) : NULL;
    }
}

static bool ane_priv_map_request(void *modelHandle, void *reqHandle) {
    if (!modelHandle || !reqHandle) return false;
    @autoreleasepool {
        id model = (__bridge id)modelHandle;
        id req = (__bridge id)reqHandle;
        NSError *err = nil;
        return ((BOOL(*)(id, SEL, id, BOOL, NSError **))objc_msgSend)(
            model, @selector(mapIOSurfacesWithRequest:cacheInference:error:), req, YES, &err) != NO;
    }
}

static void ane_priv_unmap_request(void *modelHandle, void *reqHandle) {
    if (!modelHandle || !reqHandle || !g_caps.hasUnmapSelector) return;
    @autoreleasepool {
        id model = (__bridge id)modelHandle;
        id req = (__bridge id)reqHandle;
        ((void(*)(id, SEL, id))objc_msgSend)(model, @selector(unmapIOSurfacesWithRequest:), req);
    }
}

static void ane_priv_release_request(void *reqHandle) {
    if (!reqHandle) return;
    @autoreleasepool {
        (void)(__bridge_transfer id)reqHandle;
    }
}

static bool ane_priv_eval_sync(void *modelHandle, void *reqHandle, char *errBuf, size_t errBufSize) {
    if (!modelHandle || !reqHandle) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid ANE model or request handle");
        return false;
    }
    @autoreleasepool {
        id model = (__bridge id)modelHandle;
        id req = (__bridge id)reqHandle;
        NSError *err = nil;
        BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
            model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, req, &err);
        if (!ok) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE eval failed: %s", err ? err.localizedDescription.UTF8String : "unknown");
            return false;
        }
        return true;
    }
}

static id ane_priv_make_wait_event(id ioWait, uint64_t val, int idx, char *errBuf, size_t errBufSize) {
    id wEv = ((id(*)(id, SEL, uint64_t, id, uint64_t))objc_msgSend)(
        g_WaitEvCls, @selector(waitEventWithValue:sharedEvent:eventType:),
        val, ioWait, (uint64_t)0);
    if (!wEv && errBuf && errBufSize) {
        snprintf(errBuf, errBufSize, "Failed to bridge ANE wait event %d", idx);
    }
    return wEv;
}

static bool ane_priv_submit_fw_fence(
    void *modelHandle,
    void *inObj,
    void *cmdObj,
    void *extInObj,
    void *outObj,
    void *auxOutObj,
    void *signalEvent,
    uint64_t signalValue,
    void *waitEvent1,
    uint64_t waitValue1,
    void *waitEvent2,
    uint64_t waitValue2,
    char *errBuf,
    size_t errBufSize
) {
    if (!modelHandle || !inObj || !outObj || !g_SigEvCls || !g_WaitEvCls || !g_SharedEvsCls) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE shared events unavailable");
        return false;
    }
    @autoreleasepool {
        id model = (__bridge id)modelHandle;
        id objIn = (__bridge id)inObj;
        id objOut = (__bridge id)outObj;

        static NSDictionary *hwSyncOpts = nil;
        static NSArray *kIdx1 = nil;
        static NSArray *kIdx2 = nil;
        static NSArray *kIdx3 = nil;
        static NSArray *kEmptyArr = nil;
        static dispatch_once_t onceTok;
        dispatch_once(&onceTok, ^{
            hwSyncOpts = @{
                @"kANEFDisableIOFencesUseSharedEventsKey": @YES,
                @"kANEFEnableFWToFWSignal": @YES,
            };
            kIdx1 = @[@0];
            kIdx2 = @[@0, @1];
            kIdx3 = @[@0, @1, @2];
            kEmptyArr = @[];
        });

        NSArray *sigArr = kEmptyArr;
        if (signalEvent) {
            id ioSig = extract_io_shared_event((__bridge id)signalEvent);
            id sEv = ioSig ? ((id(*)(id, SEL, uint64_t, uint32_t, int64_t, id))objc_msgSend)(
                g_SigEvCls, @selector(signalEventWithValue:symbolIndex:eventType:sharedEvent:),
                signalValue, 0, (int64_t)0, ioSig) : nil;
            if (!sEv) {
                if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to bridge ANE signal event");
                return false;
            }
            sigArr = @[sEv];
        }

        id ioWait1 = (waitEvent1 && waitValue1 > 0) ? extract_io_shared_event((__bridge id)waitEvent1) : nil;
        id ioWait2 = (waitEvent2 && waitValue2 > 0) ? extract_io_shared_event((__bridge id)waitEvent2) : nil;
        if (waitEvent1 && waitValue1 > 0 && !ioWait1) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to bridge ANE wait event 1");
            return false;
        }
        if (waitEvent2 && waitValue2 > 0 && !ioWait2) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to bridge ANE wait event 2");
            return false;
        }
        if (ioWait1 && ioWait2 && ioWait1 == ioWait2) {
            if (waitValue2 > waitValue1) waitValue1 = waitValue2;
            ioWait2 = nil;
        }
        // Fast-path: skip allocating a firmware _ANESharedWaitEvent when the wait value is
        // already satisfied on this monotonic shared event (after validating the handle above).
        auto wait_already_signaled = [](void *evPtr, id ioEv, uint64_t val) -> bool {
            id evObj = evPtr ? (__bridge id)evPtr : nil;
            if (evObj && [evObj respondsToSelector:@selector(signaledValue)]) {
                return ((uint64_t(*)(id, SEL))objc_msgSend)(evObj, @selector(signaledValue)) >= val;
            }
            if (ioEv && [ioEv respondsToSelector:@selector(signaledValue)]) {
                return ((uint64_t(*)(id, SEL))objc_msgSend)(ioEv, @selector(signaledValue)) >= val;
            }
            return false;
        };
        if (ioWait1 && wait_already_signaled(waitEvent1, ioWait1, waitValue1)) ioWait1 = nil;
        if (ioWait2 && wait_already_signaled(waitEvent2, ioWait2, waitValue2)) ioWait2 = nil;
        id wEv1 = nil, wEv2 = nil;
        if (ioWait1) {
            wEv1 = ane_priv_make_wait_event(ioWait1, waitValue1, 1, errBuf, errBufSize);
            if (!wEv1) return false;
        }
        if (ioWait2) {
            wEv2 = ane_priv_make_wait_event(ioWait2, waitValue2, 2, errBuf, errBufSize);
            if (!wEv2) return false;
        }
        NSArray *waitArr = (wEv1 && wEv2) ? @[wEv1, wEv2] : (wEv1 ? @[wEv1] : (wEv2 ? @[wEv2] : kEmptyArr));

        id evs = ((id(*)(id, SEL, id, id))objc_msgSend)(
            g_SharedEvsCls, @selector(sharedEventsWithSignalEvents:waitEvents:), sigArr, waitArr);
        if (!evs) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to build ANE shared events container");
            return false;
        }

        NSArray *inputs = nil;
        NSArray *inIdx = nil;
        if (cmdObj && extInObj) {
            inputs = @[objIn, (__bridge id)cmdObj, (__bridge id)extInObj];
            inIdx = kIdx3;
        } else if (cmdObj) {
            inputs = @[objIn, (__bridge id)cmdObj];
            inIdx = kIdx2;
        } else if (extInObj) {
            inputs = @[objIn, (__bridge id)extInObj];
            inIdx = kIdx2;
        } else {
            inputs = @[objIn];
            inIdx = kIdx1;
        }
        NSArray *outputs = auxOutObj ? @[objOut, (__bridge id)auxOutObj] : @[objOut];
        NSArray *outIdx = auxOutObj ? kIdx2 : kIdx1;
        id req = ((id(*)(id, SEL, id, id, id, id, id, id, id, id))objc_msgSend)(
            g_ReqCls, @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:),
            inputs, inIdx, outputs, outIdx, nil, nil, @0, evs);
        if (!req) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to build ANE async request");
            return false;
        }

        void (^doneBlock)(BOOL, NSError *) = ^(BOOL success, NSError *e) {
            (void)evs; (void)sigArr; (void)waitArr; (void)success; (void)e;
        };
        ((void(*)(id, SEL, id))objc_msgSend)(req, @selector(setCompletionHandler:), doneBlock);

        NSError *err = nil;
        BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
            model, @selector(evaluateWithQoS:options:request:error:), 21, hwSyncOpts, req, &err);
        if (!ok) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE async HW sync failed: %s", err ? err.localizedDescription.UTF8String : "unknown");
            return false;
        }
        return true;
    }
}

static bool ane_priv_eval_async_hw_sync(
    ANEKernel *k,
    void *signalEvent,
    uint64_t signalValue,
    void *waitEvent1,
    uint64_t waitValue1,
    void *waitEvent2,
    uint64_t waitValue2,
    char *errBuf,
    size_t errBufSize
) {
    if (!k) return false;
    if (g_caps.hwFencesSupported) {
        void *inObj = (k->currentIdx == 0) ? k->objAPtr : k->objBPtr;
        void *outObj = (k->currentIdx == 0) ? k->objBPtr : k->objAPtr;
        if (!ane_priv_submit_fw_fence(k->modelPtr, inObj, active_cmd_obj(k), active_ext_in_obj(k), outObj, k->objAuxOutPtr,
                signalEvent, signalValue, waitEvent1, waitValue1, waitEvent2, waitValue2, errBuf, errBufSize)) {
            return false;
        }
        k->currentIdx ^= 1;
        return true;
    }
    if (!g_caps.hwFenceFallbackActive) {
        if (errBuf && errBufSize) {
            snprintf(errBuf, errBufSize, "ANE HW fences unavailable: %s",
                g_caps.fenceDiagnostic[0] ? g_caps.fenceDiagnostic : "probe failed");
        }
        return false;
    }
    @autoreleasepool {
        if (signalEvent && !can_signal_shared_event_cpu((__bridge id)signalEvent)) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE sync fallback signal event unsupported");
            return false;
        }
        if (waitEvent1 && waitValue1 > 0 && !can_wait_shared_event_cpu((__bridge id)waitEvent1)) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE sync fallback wait event 1 unsupported");
            return false;
        }
        if (waitEvent2 && waitValue2 > 0 && !can_wait_shared_event_cpu((__bridge id)waitEvent2)) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE sync fallback wait event 2 unsupported");
            return false;
        }
        if (waitEvent1 && waitValue1 > 0 && !wait_shared_event_cpu((__bridge id)waitEvent1, waitValue1, 2000)) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE sync fallback timed out waiting on event 1");
            return false;
        }
        if (waitEvent2 && waitValue2 > 0 && !wait_shared_event_cpu((__bridge id)waitEvent2, waitValue2, 2000)) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE sync fallback timed out waiting on event 2");
            return false;
        }
        double us = ane_step(k, errBuf, errBufSize);
        if (us < 0.0) return false;
        if (signalEvent && !signal_shared_event_cpu((__bridge id)signalEvent, signalValue)) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE sync fallback failed to signal shared event");
            return false;
        }
        return true;
    }
}

static bool ane_priv_probe_hw_fences(ANERuntimeCaps *caps) {
    if (!caps->sharedEventSelectorsReady || !g_IOSurfSharedEvCls) {
        caps->hwFencesSupported = false;
        caps->hwFenceFallbackActive = true;
        if (!caps->fenceDiagnostic[0]) {
            snprintf(caps->fenceDiagnostic, sizeof(caps->fenceDiagnostic),
                "Shared-event selectors unavailable; using explicit Direct-ANE sync-dispatch fallback");
        }
        return false;
    }
    @autoreleasepool {
        NSString *probeMil = [NSString stringWithFormat:
            @"%s"
             "    func main<" MIL_OPSET ">(tensor<fp16, [1, 1, 1, 32]> x) {\n"
             "        fp16 z = const()[name = string(\"z\"), val = fp16(0.0)];\n"
             "        tensor<fp16, [1, 1, 1, 32]> y = add(x = x, y = z)[name = string(\"y\")];\n"
             "    } -> (y);\n"
             "}\n", kAneRuntimeMilHeader];

        char err[256] = {0};
        void *modelH = ane_priv_compile_load(probeMil.UTF8String, NULL, 0, false, err, sizeof(err));
        if (!modelH) {
            caps->hwFencesSupported = false;
            caps->hwFenceFallbackActive = true;
            snprintf(caps->fenceDiagnostic, sizeof(caps->fenceDiagnostic),
                "FW-to-FW fence self-probe compile failed (%s); using Direct-ANE sync fallback", err);
            return false;
        }

        size_t pBytes = align_page_bytes(32);
        IOSurfaceRef sIn = create_ane_surface(pBytes);
        IOSurfaceRef sOut = create_ane_surface(pBytes);
        void *objIn = ane_priv_wrap_surface(sIn);
        void *objOut = ane_priv_wrap_surface(sOut);
        id sigEv = [[g_IOSurfSharedEvCls alloc] init];
        id waitEv = [[g_IOSurfSharedEvCls alloc] init];
        bool ok = false;

        if (sIn && sOut && objIn && objOut && sigEv && waitEv) {
            signal_shared_event_cpu(sigEv, 0);
            signal_shared_event_cpu(waitEv, 1);
            if (ane_priv_submit_fw_fence(modelH, objIn, NULL, NULL, objOut, NULL,
                    (__bridge void *)sigEv, 1, (__bridge void *)waitEv, 1, NULL, 0, err, sizeof(err))) {
                ok = wait_shared_event_cpu(sigEv, 1, 500);
                if (!ok) {
                    snprintf(err, sizeof(err), "FW-to-FW signal event did not advance within 500 ms");
                }
            }
        } else {
            snprintf(err, sizeof(err), "Failed to allocate self-probe surfaces or IOSurfaceSharedEvent");
        }

        ane_priv_unload_destroy(modelH);
        ane_priv_release_surface(objIn);
        ane_priv_release_surface(objOut);
        if (sIn) CFRelease(sIn);
        if (sOut) CFRelease(sOut);

        if (ok) {
            caps->hwFencesSupported = true;
            caps->hwFenceFallbackActive = false;
            snprintf(caps->fenceDiagnostic, sizeof(caps->fenceDiagnostic),
                "FW-to-FW IOSurfaceSharedEvent hardware fences verified on silicon");
            return true;
        }
        caps->hwFencesSupported = false;
        caps->hwFenceFallbackActive = true;
        snprintf(caps->fenceDiagnostic, sizeof(caps->fenceDiagnostic),
            "FW-to-FW fence self-probe failed (%s); using explicit Direct-ANE sync fallback", err);
        return false;
    }
}

static ANEHardwareInfo ane_priv_query_hw(void) {
    ANEHardwareInfo info;
    memset(&info, 0, sizeof(info));
    if (!g_DevInfo) return info;
    @autoreleasepool {
        info.hasANE = ((BOOL(*)(id, SEL))objc_msgSend)(g_DevInfo, @selector(hasANE));
        info.numANEs = (int)((unsigned int(*)(id, SEL))objc_msgSend)(g_DevInfo, @selector(numANEs));
        info.numANECores = (int)((unsigned int(*)(id, SEL))objc_msgSend)(g_DevInfo, @selector(numANECores));
        NSString *arch = ((id(*)(id, SEL))objc_msgSend)(g_DevInfo, @selector(aneArchitectureType));
        if (arch) strncpy(info.architecture, arch.UTF8String, sizeof(info.architecture) - 1);
    }
    ane_poll_power_states(&info.ane0PowerState, &info.ane1PowerState);
    return info;
}

static bool ane_priv_init_backend(ANERuntimeCaps *caps) {
    memset(caps, 0, sizeof(*caps));
    caps->minGeneration = ANE_MIN_GENERATION;
    caps->detectedGeneration = -1;

    void *h = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
    if (!h) {
        const char *dlErr = dlerror();
        snprintf(caps->diagnostic, sizeof(caps->diagnostic),
            "AppleNeuralEngine.framework could not be loaded: %s", dlErr ? dlErr : "unavailable");
        return false;
    }
    caps->frameworkLoaded = true;

    static const ANESelectorRequirement kCoreReqs[] = {
        {"_ANEDeviceInfo", "hasANE", true},
        {"_ANEDeviceInfo", "numANEs", true},
        {"_ANEDeviceInfo", "numANECores", true},
        {"_ANEDeviceInfo", "aneArchitectureType", true},
        {"_ANEInMemoryModelDescriptor", "modelWithMILText:weights:optionsPlist:", true},
        {"_ANEInMemoryModel", "inMemoryModelWithDescriptor:", true},
        {"_ANEInMemoryModel", "hexStringIdentifier", false},
        {"_ANEInMemoryModel", "compiledModelExists", false},
        {"_ANEInMemoryModel", "compileWithQoS:options:error:", false},
        {"_ANEInMemoryModel", "loadWithQoS:options:error:", false},
        {"_ANEInMemoryModel", "unloadWithQoS:error:", false},
        {"_ANEInMemoryModel", "mapIOSurfacesWithRequest:cacheInference:error:", false},
        {"_ANEInMemoryModel", "evaluateWithQoS:options:request:error:", false},
        {"_ANERequest", "requestWithInputs:inputIndices:outputs:outputIndices:perfStats:procedureIndex:", true},
        {"_ANEIOSurfaceObject", "objectWithIOSurface:", true},
    };

    if (!ane_probe_selectors(kCoreReqs, sizeof(kCoreReqs) / sizeof(kCoreReqs[0]), caps->diagnostic, sizeof(caps->diagnostic))) {
        return false;
    }
    caps->coreSelectorsReady = true;

    g_DevInfo = NSClassFromString(@"_ANEDeviceInfo");
    g_DescCls = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    g_ModelCls = NSClassFromString(@"_ANEInMemoryModel");
    g_ReqCls = NSClassFromString(@"_ANERequest");
    g_SurfCls = NSClassFromString(@"_ANEIOSurfaceObject");
    g_IOSurfSharedEvCls = NSClassFromString(@"IOSurfaceSharedEvent");

    caps->hasUnmapSelector = [g_ModelCls instancesRespondToSelector:@selector(unmapIOSurfacesWithRequest:)];
    caps->hasPurgeSelector = [g_ModelCls instancesRespondToSelector:@selector(purgeCompiledModel)];

    ANEHardwareInfo hw = ane_priv_query_hw();
    strncpy(caps->architecture, hw.architecture, sizeof(caps->architecture) - 1);
    caps->detectedGeneration = ane_parse_architecture_generation(hw.architecture);

    if (!hw.hasANE || hw.numANEs <= 0 || hw.numANECores <= 0) {
        snprintf(caps->diagnostic, sizeof(caps->diagnostic),
            "No active Apple Neural Engine detected (hasANE=%d numANEs=%d cores=%d)",
            hw.hasANE ? 1 : 0, hw.numANEs, hw.numANECores);
        return false;
    }
    if (!ane_check_generation_floor(hw.architecture, ANE_MIN_GENERATION, caps->diagnostic, sizeof(caps->diagnostic))) {
        return false;
    }
    caps->generationSupported = true;

    static const ANESelectorRequirement kFenceReqs[] = {
        {"_ANESharedSignalEvent", "signalEventWithValue:symbolIndex:eventType:sharedEvent:", true},
        {"_ANESharedWaitEvent", "waitEventWithValue:sharedEvent:eventType:", true},
        {"_ANESharedEvents", "sharedEventsWithSignalEvents:waitEvents:", true},
        {"_ANERequest", "requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:", true},
        {"_ANERequest", "setCompletionHandler:", false},
        {"IOSurfaceSharedEvent", "signaledValue", false},
        {"IOSurfaceSharedEvent", "setSignaledValue:", false},
    };
    if (ane_probe_selectors(kFenceReqs, sizeof(kFenceReqs) / sizeof(kFenceReqs[0]),
            caps->fenceDiagnostic, sizeof(caps->fenceDiagnostic))) {
        g_SigEvCls = NSClassFromString(@"_ANESharedSignalEvent");
        g_WaitEvCls = NSClassFromString(@"_ANESharedWaitEvent");
        g_SharedEvsCls = NSClassFromString(@"_ANESharedEvents");
        caps->sharedEventSelectorsReady = true;
    }

    ane_priv_probe_hw_fences(caps);
    snprintf(caps->diagnostic, sizeof(caps->diagnostic),
        "Direct-ANE runtime ready (%s, %d ANE%s, %d cores, fences=%s)",
        caps->architecture, hw.numANEs, hw.numANEs == 1 ? "" : "s", hw.numANECores,
        caps->hwFencesSupported ? "hw-fw" : "sync-fallback");
    return true;
}

static const ANEBackendOps g_privateANEBackend = {
    "private-ane-in-memory",
    ane_priv_init_backend,
    ane_priv_query_hw,
    ane_priv_compile_load,
    ane_priv_unload_destroy,
    ane_priv_wrap_surface,
    ane_priv_release_surface,
    ane_priv_build_sync_request,
    ane_priv_map_request,
    ane_priv_unmap_request,
    ane_priv_release_request,
    ane_priv_eval_sync,
    ane_priv_eval_async_hw_sync,
    NULL,
    NULL,
    NULL,
    NULL,
};

#endif // !TARGET_OS_IPHONE

static IOSurfaceRef create_surface_for_kernel(
    const ANEBackendOps *be,
    void *modelHandle,
    ANESurfaceSlotKind slotKind,
    size_t elemsFP16,
    size_t alignedBytes
) {
    if (be && be->create_surface_for_slot) {
        return be->create_surface_for_slot(modelHandle, slotKind, elemsFP16, alignedBytes);
    }
    return create_ane_surface(alignedBytes);
}

static void *wrap_surface_for_kernel(
    const ANEBackendOps *be,
    void *modelHandle,
    IOSurfaceRef surf,
    ANESurfaceSlotKind slotKind,
    size_t elemsFP16
) {
    if (!be || !surf) return NULL;
    if (be->wrap_surface_for_slot) {
        return be->wrap_surface_for_slot(modelHandle, surf, slotKind, elemsFP16);
    }
    return be->wrap_surface(surf);
}

static void unmap_sync_requests(ANEKernel *k) {
    const ANEBackendOps *be = k ? (k->backend ? k->backend : g_backend) : NULL;
    if (!k || !k->modelPtr || !be) return;
    if (k->reqABPtr) {
        be->unmap_request(k->modelPtr, k->reqABPtr);
        be->release_request(k->reqABPtr);
        k->reqABPtr = NULL;
    }
    if (k->reqBAPtr) {
        be->unmap_request(k->modelPtr, k->reqBAPtr);
        be->release_request(k->reqBAPtr);
        k->reqBAPtr = NULL;
    }
}

static bool rebuild_sync_requests(ANEKernel *k) {
    const ANEBackendOps *be = k ? (k->backend ? k->backend : g_backend) : NULL;
    if (!k || !k->modelPtr || !k->objAPtr || !k->objBPtr || !be) return false;
    unmap_sync_requests(k);
    void *cmdObjPtr = active_cmd_obj(k);
    void *extInObjPtr = active_ext_in_obj(k);
    void *reqAB = be->build_sync_request_for_model
        ? be->build_sync_request_for_model(k->modelPtr, k->objAPtr, cmdObjPtr, extInObjPtr, k->objBPtr, k->objAuxOutPtr)
        : be->build_sync_request(k->objAPtr, cmdObjPtr, extInObjPtr, k->objBPtr, k->objAuxOutPtr);
    void *reqBA = be->build_sync_request_for_model
        ? be->build_sync_request_for_model(k->modelPtr, k->objBPtr, cmdObjPtr, extInObjPtr, k->objAPtr, k->objAuxOutPtr)
        : be->build_sync_request(k->objBPtr, cmdObjPtr, extInObjPtr, k->objAPtr, k->objAuxOutPtr);
    if (!reqAB || !reqBA) {
        if (reqAB) be->release_request(reqAB);
        if (reqBA) be->release_request(reqBA);
        return false;
    }
    if (!be->map_request(k->modelPtr, reqAB)) {
        be->release_request(reqAB);
        be->release_request(reqBA);
        return false;
    }
    if (!be->map_request(k->modelPtr, reqBA)) {
        be->unmap_request(k->modelPtr, reqAB);
        be->release_request(reqAB);
        be->release_request(reqBA);
        return false;
    }
    k->reqABPtr = reqAB;
    k->reqBAPtr = reqBA;
    k->syncReqDirty = false;
    return true;
}

const ANEBackendOps *ane_get_direct_backend(void) {
#if !TARGET_OS_IPHONE
    return &g_privateANEBackend;
#else
    return NULL;
#endif
}

static const ANEBackendOps *ane_default_backend(void) {
#if TARGET_OS_IPHONE
    return ane_get_coreml_backend();
#else
    return &g_privateANEBackend;
#endif
}

bool ane_init_runtime(void) {
    if (g_runtimeInited.load(std::memory_order_acquire)) {
        return g_aneLoaded.load(std::memory_order_acquire);
    }
    std::lock_guard<std::mutex> lk(g_runtimeMtx);
    if (g_runtimeInited.load(std::memory_order_relaxed)) {
        return g_aneLoaded.load(std::memory_order_relaxed);
    }
    mach_timebase_info(&g_tb);
    if (!g_backend) {
        g_backend = ane_default_backend();
    }
    bool ok = g_backend ? g_backend->init_backend(&g_caps) : false;
    g_aneLoaded.store(ok, std::memory_order_release);
    g_runtimeInited.store(true, std::memory_order_release);
    return ok;
}

bool ane_register_backend(const ANEBackendOps *backend) {
    std::lock_guard<std::mutex> lk(g_runtimeMtx);
    mach_timebase_info(&g_tb);
    g_backend = backend ? backend : ane_default_backend();
    memset(&g_caps, 0, sizeof(g_caps));
    bool ok = g_backend ? g_backend->init_backend(&g_caps) : false;
    g_aneLoaded.store(ok, std::memory_order_release);
    g_runtimeInited.store(true, std::memory_order_release);
    return ok;
}

const char *ane_get_active_backend_name(void) {
    (void)ane_init_runtime();
    return (g_backend && g_backend->name) ? g_backend->name : "none";
}

ANERuntimeCaps ane_get_runtime_caps(void) {
    (void)ane_init_runtime();
    return g_caps;
}

#if !TARGET_OS_IPHONE

struct ANEPowerEntry {
    std::string name;
    int state;
};

static bool compare_ane_entry_names(const ANEPowerEntry &a, const ANEPowerEntry &b) {
    size_t ia = a.name.size();
    while (ia > 0 && isdigit((unsigned char)a.name[ia - 1])) ia--;
    size_t ib = b.name.size();
    while (ib > 0 && isdigit((unsigned char)b.name[ib - 1])) ib--;
    std::string pfxA = a.name.substr(0, ia);
    std::string pfxB = b.name.substr(0, ib);
    if (pfxA != pfxB) return pfxA < pfxB;
    unsigned long long numA = (ia < a.name.size()) ? strtoull(a.name.c_str() + ia, NULL, 10) : 0ULL;
    unsigned long long numB = (ib < b.name.size()) ? strtoull(b.name.c_str() + ib, NULL, 10) : 0ULL;
    if (numA != numB) return numA < numB;
    return a.name < b.name;
}

static bool is_ane_driver_class_name(const char *classBuf) {
    if (!classBuf || !classBuf[0]) return false;
    return (strstr(classBuf, "ANEIn") != NULL) ||
           (strstr(classBuf, "AppleANE") != NULL) ||
           (strstr(classBuf, "ANEDriver") != NULL);
}

static void collect_ane_power_entries(const char *serviceClass, bool filterByANEClass, std::vector<ANEPowerEntry> &entries) {
    io_iterator_t iter = 0;
    CFMutableDictionaryRef match = IOServiceMatching(serviceClass);
    if (!match || IOServiceGetMatchingServices(kIOMainPortDefault, match, &iter) != KERN_SUCCESS) return;
    io_object_t svc;
    while ((svc = IOIteratorNext(iter)) != 0) {
        io_name_t nameBuf = {0};
        io_name_t classBuf = {0};
        IORegistryEntryGetName(svc, nameBuf);
        IOObjectGetClass(svc, classBuf);
        if (!filterByANEClass || is_ane_driver_class_name(classBuf)) {
            CFTypeRef pmRef = IORegistryEntryCreateCFProperty(svc, CFSTR("IOPowerManagement"), kCFAllocatorDefault, 0);
            if (pmRef && CFGetTypeID(pmRef) == CFDictionaryGetTypeID()) {
                NSDictionary *pm = (__bridge NSDictionary *)pmRef;
                id cur = pm[@"CurrentPowerState"];
                if (cur && [cur isKindOfClass:[NSNumber class]]) {
                    entries.push_back({std::string(nameBuf), [(NSNumber *)cur intValue]});
                }
            }
            if (pmRef) CFRelease(pmRef);
        }
        IOObjectRelease(svc);
    }
    IOObjectRelease(iter);
}

#endif // !TARGET_OS_IPHONE

int ane_poll_power_states_n(int *outStates, int maxStates) {
    if (outStates && maxStates > 0) {
        for (int i = 0; i < maxStates; i++) outStates[i] = -1;
    }
#if !TARGET_OS_IPHONE
    @autoreleasepool {
        std::vector<ANEPowerEntry> entries;
        collect_ane_power_entries("H11ANEIn", false, entries);
        if (entries.empty()) {
            collect_ane_power_entries("IOService", true, entries);
        }
        std::sort(entries.begin(), entries.end(), compare_ane_entry_names);
        int found = (int)entries.size();
        if (outStates && maxStates > 0) {
            int n = found < maxStates ? found : maxStates;
            for (int i = 0; i < n; i++) outStates[i] = entries[(size_t)i].state;
        }
        return found;
    }
#else
    return 0;
#endif
}

void ane_poll_power_states(int *ane0State, int *ane1State) {
    int states[2] = {-1, -1};
    ane_poll_power_states_n(states, 2);
    if (ane0State) *ane0State = states[0];
    if (ane1State) *ane1State = states[1];
}

ANEHardwareInfo ane_query_hardware_info(void) {
    ANEHardwareInfo info;
    memset(&info, 0, sizeof(info));
    if (!ane_init_runtime() || !g_backend) return info;
    return g_backend->query_hw();
}

uint8_t *ane_make_fp16_blob(const float *vals, size_t count, size_t *outBytes) {
    if (outBytes) *outBytes = 0;
    if ((count > 0 && !vals) || count > (SIZE_MAX - 128) / sizeof(uint16_t)) return NULL;
    size_t dataBytes = count * sizeof(uint16_t);
    size_t totalBytes = 128 + dataBytes;
    uint8_t *p = (uint8_t *)calloc(1, totalBytes);
    if (!p) return NULL;
    uint32_t hdrVer = 1, hdrType = 2, magic = 0xDEADBEEF, dtype = 2;
    uint64_t uDataBytes = (uint64_t)dataBytes, uDataOff = 128;
    memcpy(p + 0, &hdrVer, sizeof(hdrVer));
    memcpy(p + 4, &hdrType, sizeof(hdrType));
    memcpy(p + 64, &magic, sizeof(magic));
    memcpy(p + 68, &dtype, sizeof(dtype));
    memcpy(p + 72, &uDataBytes, sizeof(uDataBytes));
    memcpy(p + 80, &uDataOff, sizeof(uDataOff));
    uint8_t *dst = p + 128;
    for (size_t i = 0; i < count; i++) {
        uint16_t h = f32_to_f16(vals[i]);
        memcpy(dst + i * 2, &h, 2);
    }
    if (outBytes) *outBytes = totalBytes;
    return p;
}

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
) {
    @autoreleasepool {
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

    {
        ANEMilCaptureCallback capCb = NULL;
        void *capCtx = NULL;
        bool capIntercept = false;
        {
            std::lock_guard<std::mutex> lk(g_captureMtx);
            capCb = g_captureCb;
            capCtx = g_captureUserCtx;
            capIntercept = g_captureIntercept;
        }
        if (capCb) {
            char keyHex[65] = {0};
            if (!ane_coreml_compute_model_key(milText, weights, numWeights, keyHex, sizeof(keyHex))) {
                if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to compute canonical MIL model key");
                return NULL;
            }
            ANEMilCaptureInfo capInfo;
            capInfo.modelKeyHex = keyHex;
            capInfo.milText = milText;
            capInfo.milTextBytes = strlen(milText);
            capInfo.weights = weights;
            capInfo.numWeights = numWeights;
            capInfo.stateElemsFP16 = stateElemsFP16;
            capInfo.cmdElemsFP16 = cmdElemsFP16;
            capInfo.extInElemsFP16 = extInElemsFP16;
            capInfo.auxOutElemsFP16 = auxOutElemsFP16;
            capCb(&capInfo, capCtx);
            if (capIntercept) {
                if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "MIL captured by hook (compile intercepted)");
                return NULL;
            }
        }
    }

    size_t nBytes = align_page_bytes(stateElemsFP16);
    size_t cBytes = (cmdElemsFP16 > 0) ? align_page_bytes(cmdElemsFP16) : 0;
    size_t eBytes = (extInElemsFP16 > 0) ? align_page_bytes(extInElemsFP16) : 0;
    size_t aBytes = (auxOutElemsFP16 > 0) ? align_page_bytes(auxOutElemsFP16) : 0;
    if (nBytes == 0 || (cmdElemsFP16 > 0 && cBytes == 0) ||
        (extInElemsFP16 > 0 && eBytes == 0) || (auxOutElemsFP16 > 0 && aBytes == 0)) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Requested tensor size overflows page alignment");
        return NULL;
    }
    if (!ane_init_runtime() || !g_backend) {
        if (errBuf && errBufSize) {
            snprintf(errBuf, errBufSize, "%s",
                g_caps.diagnostic[0] ? g_caps.diagnostic : "ANE runtime unavailable");
        }
        return NULL;
    }

    const ANEBackendOps *be = g_backend;
    void *modelHandle = be->compile_load(milText, weights, numWeights, true, errBuf, errBufSize);
    if (!modelHandle) return NULL;

    IOSurfaceRef surfA = create_surface_for_kernel(be, modelHandle, ANE_SURF_STATE, stateElemsFP16, nBytes);
    IOSurfaceRef surfB = create_surface_for_kernel(be, modelHandle, ANE_SURF_STATE, stateElemsFP16, nBytes);
    void *objA = surfA ? wrap_surface_for_kernel(be, modelHandle, surfA, ANE_SURF_STATE, stateElemsFP16) : NULL;
    void *objB = surfB ? wrap_surface_for_kernel(be, modelHandle, surfB, ANE_SURF_STATE, stateElemsFP16) : NULL;
    ANEKernel *k = (ANEKernel *)calloc(1, sizeof(ANEKernel));
    if (!surfA || !surfB || !objA || !objB || !k) {
        be->unload_destroy(modelHandle);
        if (objA) be->release_surface(objA);
        if (objB) be->release_surface(objB);
        if (surfA) CFRelease(surfA);
        if (surfB) CFRelease(surfB);
        free(k);
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to allocate ANE state IOSurfaces");
        return NULL;
    }

    k->backend = be;
    k->modelPtr = modelHandle;
    k->surfA = surfA;
    k->surfB = surfB;
    k->objAPtr = objA;
    k->objBPtr = objB;
    auto zero_surface = [](IOSurfaceRef s, size_t bytes) {
        size_t allocSz = IOSurfaceGetAllocSize(s);
        size_t zeroBytes = (allocSz > 0 && allocSz < bytes) ? allocSz : bytes;
        if (IOSurfaceLock(s, 0, NULL) == KERN_SUCCESS) {
            void *base = IOSurfaceGetBaseAddress(s);
            if (base && zeroBytes > 0) memset(base, 0, zeroBytes);
            IOSurfaceUnlock(s, 0, NULL);
        }
    };
    if (cmdElemsFP16 > 0) {
        for (int r = 0; r < ANE_CMD_RING_SIZE; r++) {
            IOSurfaceRef cs = create_surface_for_kernel(be, modelHandle, ANE_SURF_CMD, cmdElemsFP16, cBytes);
            void *oc = cs ? wrap_surface_for_kernel(be, modelHandle, cs, ANE_SURF_CMD, cmdElemsFP16) : NULL;
            if (!cs || !oc) {
                if (oc) be->release_surface(oc);
                if (cs) CFRelease(cs);
                ane_destroy_kernel(k);
                if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to allocate ANE cmd ring surface");
                return NULL;
            }
            zero_surface(cs, cBytes);
            k->cmdRing[r] = cs;
            k->objCmdRing[r] = oc;
        }
    }
    if (extInElemsFP16 > 0) {
        IOSurfaceRef es = create_surface_for_kernel(be, modelHandle, ANE_SURF_EXT_IN, extInElemsFP16, eBytes);
        void *oe = es ? wrap_surface_for_kernel(be, modelHandle, es, ANE_SURF_EXT_IN, extInElemsFP16) : NULL;
        if (!es || !oe) {
            if (oe) be->release_surface(oe);
            if (es) CFRelease(es);
            ane_destroy_kernel(k);
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to allocate ANE ext input surface");
            return NULL;
        }
        zero_surface(es, eBytes);
        k->extInDefaultSurf = es;
        k->objExtInDefaultPtr = oe;
    }
    if (auxOutElemsFP16 > 0) {
        IOSurfaceRef as = create_surface_for_kernel(be, modelHandle, ANE_SURF_AUX_OUT, auxOutElemsFP16, aBytes);
        void *oa = as ? wrap_surface_for_kernel(be, modelHandle, as, ANE_SURF_AUX_OUT, auxOutElemsFP16) : NULL;
        if (!as || !oa) {
            if (oa) be->release_surface(oa);
            if (as) CFRelease(as);
            ane_destroy_kernel(k);
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to allocate ANE aux output surface");
            return NULL;
        }
        zero_surface(as, aBytes);
        k->auxOutSurf = as;
        k->objAuxOutPtr = oa;
    }
    size_t surfAllocBytes = IOSurfaceGetAllocSize(surfA);
    k->numElems = stateElemsFP16;
    k->numBytes = (surfAllocBytes >= nBytes) ? surfAllocBytes : nBytes;
    k->cmdElems = cmdElemsFP16;
    k->extInElems = extInElemsFP16;
    k->auxOutElems = auxOutElemsFP16;
    k->currentIdx = 0;
    k->syncReqDirty = true;
    return k;
    }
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
    return ane_compile_mil_ex(milText, weights, numWeights, stateElemsFP16, cmdElemsFP16, 0, 0, errBuf, errBufSize);
}

ANEKernel *ane_compile_mil(
    const char *milText,
    const ANEWeightBlob *weights,
    size_t numWeights,
    size_t stateElemsFP16,
    char *errBuf,
    size_t errBufSize
) {
    return ane_compile_mil_ex(milText, weights, numWeights, stateElemsFP16, 0, 0, 0, errBuf, errBufSize);
}

void ane_destroy_kernel(ANEKernel *k) {
    if (!k) return;
    const ANEBackendOps *be = k->backend ? k->backend : g_backend;
    unmap_sync_requests(k);
    if (k->modelPtr && be) {
        be->unload_destroy(k->modelPtr);
        k->modelPtr = NULL;
    }
    if (be) {
        if (k->objAPtr) be->release_surface(k->objAPtr);
        if (k->objBPtr) be->release_surface(k->objBPtr);
        for (int r = 0; r < ANE_CMD_RING_SIZE; r++) {
            if (k->objCmdRing[r]) be->release_surface(k->objCmdRing[r]);
        }
        if (k->objSharedCmdPtr) be->release_surface(k->objSharedCmdPtr);
        if (k->objExtInDefaultPtr) be->release_surface(k->objExtInDefaultPtr);
        if (k->objExtInBoundPtr) be->release_surface(k->objExtInBoundPtr);
        if (k->objAuxOutPtr) be->release_surface(k->objAuxOutPtr);
    }
    for (int r = 0; r < ANE_CMD_RING_SIZE; r++) {
        if (k->cmdRing[r]) CFRelease(k->cmdRing[r]);
    }
    if (k->sharedCmdSurf) CFRelease(k->sharedCmdSurf);
    if (k->extInDefaultSurf) CFRelease(k->extInDefaultSurf);
    if (k->extInBoundSurf) CFRelease(k->extInBoundSurf);
    if (k->auxOutSurf) CFRelease(k->auxOutSurf);
    if (k->surfA) CFRelease(k->surfA);
    if (k->surfB) CFRelease(k->surfB);
    free(k);
}

void *ane_create_cmd_surface(size_t cmdElemsFP16) {
    @autoreleasepool {
        size_t cBytes = align_page_bytes(cmdElemsFP16 > 0 ? cmdElemsFP16 : 32);
        if (cBytes == 0) return NULL;
        IOSurfaceRef s = create_ane_surface(cBytes);
        if (s) {
            if (IOSurfaceLock(s, 0, NULL) == KERN_SUCCESS) {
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

bool ane_write_cmd_surface_f32(void *ioSurfaceRef, const float *cmdF32, size_t count) {
    if (!ioSurfaceRef || !cmdF32 || count == 0) return false;
    IOSurfaceRef s = (IOSurfaceRef)ioSurfaceRef;
    size_t maxElems = IOSurfaceGetAllocSize(s) / sizeof(uint16_t);
    size_t n = count < maxElems ? count : maxElems;
    if (IOSurfaceLock(s, 0, NULL) != KERN_SUCCESS) return false;
    uint16_t *dst = (uint16_t *)IOSurfaceGetBaseAddress(s);
    bool ok = false;
    if (dst) {
        for (size_t i = 0; i < n; i++) dst[i] = f32_to_f16(cmdF32[i]);
        ok = true;
    }
    IOSurfaceUnlock(s, 0, NULL);
    return ok;
}

bool ane_validate_shared_event(void *ev, bool needSignal, bool needWait, char *errBuf, size_t errBufSize) {
    if (!g_aneLoaded.load(std::memory_order_acquire) || !g_backend) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE runtime unavailable");
        return false;
    }
    if (!ev) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Null shared event handle");
        return false;
    }
    if (g_backend->validate_shared_event) {
        return g_backend->validate_shared_event(ev, needSignal, needWait, errBuf, errBufSize);
    }
#if !TARGET_OS_IPHONE
    @autoreleasepool {
        id obj = (__bridge id)ev;
        if (g_caps.hwFencesSupported && !g_caps.hwFenceFallbackActive) {
            if (!extract_io_shared_event(obj)) {
                if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Shared event cannot bridge to IOSurfaceSharedEvent");
                return false;
            }
            return true;
        }
        if (!g_caps.hwFenceFallbackActive) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE HW fences unavailable");
            return false;
        }
        if (needWait && !can_wait_shared_event_cpu(obj)) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Wait event lacks CPU sync fallback selector");
            return false;
        }
        if (needSignal && !can_signal_shared_event_cpu(obj)) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Signal event lacks CPU sync fallback selector");
            return false;
        }
        return true;
    }
#else
    if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Active ANE backend lacks shared-event validator");
    return false;
#endif
}

void ane_write_cmd_f32(ANEKernel *k, const float *cmdF32, size_t count) {
    if (!k || k->cmdElems == 0 || !cmdF32 || count == 0) return;
    const ANEBackendOps *be = k->backend ? k->backend : g_backend;
    int nextIdx = (k->cmdRingIdx + 1) % ANE_CMD_RING_SIZE;
    IOSurfaceRef s = k->cmdRing[nextIdx];
    size_t maxElems = IOSurfaceGetAllocSize(s) / sizeof(uint16_t);
    size_t lim = k->cmdElems < maxElems ? k->cmdElems : maxElems;
    size_t n = count < lim ? count : lim;
    bool wrote = false;
    if (IOSurfaceLock(s, 0, NULL) == KERN_SUCCESS) {
        uint16_t *dst = (uint16_t *)IOSurfaceGetBaseAddress(s);
        if (dst) {
            for (size_t i = 0; i < n; i++) dst[i] = f32_to_f16(cmdF32[i]);
            if (n < lim) memset(dst + n, 0, (lim - n) * sizeof(uint16_t));
            wrote = true;
        }
        IOSurfaceUnlock(s, 0, NULL);
    }
    if (!wrote) return;
    if (k->objSharedCmdPtr || k->sharedCmdSurf) {
        unmap_sync_requests(k);
        if (k->objSharedCmdPtr && be) { be->release_surface(k->objSharedCmdPtr); k->objSharedCmdPtr = NULL; }
        if (k->sharedCmdSurf) { CFRelease(k->sharedCmdSurf); k->sharedCmdSurf = NULL; }
    }
    k->cmdRingIdx = nextIdx;
    k->syncReqDirty = true;
}

bool ane_bind_shared_cmd_surface(ANEKernel *k, void *ioSurfaceRef) {
    const ANEBackendOps *be = k ? (k->backend ? k->backend : g_backend) : NULL;
    if (!k || !ioSurfaceRef || k->cmdElems == 0 || !be) return false;
    IOSurfaceRef newSurf = (IOSurfaceRef)ioSurfaceRef;
    if (IOSurfaceGetAllocSize(newSurf) < k->cmdElems * sizeof(uint16_t)) return false;
    void *objCmd = wrap_surface_for_kernel(be, k->modelPtr, newSurf, ANE_SURF_CMD, k->cmdElems);
    if (!objCmd) return false;
    unmap_sync_requests(k);
    CFRetain(newSurf);
    if (k->sharedCmdSurf) CFRelease(k->sharedCmdSurf);
    k->sharedCmdSurf = newSurf;
    if (k->objSharedCmdPtr) be->release_surface(k->objSharedCmdPtr);
    k->objSharedCmdPtr = objCmd;
    k->syncReqDirty = true;
    return true;
}

void *ane_get_aux_output_surface(ANEKernel *k) {
    return k ? (void *)k->auxOutSurf : NULL;
}

size_t ane_aux_output_elem_count(ANEKernel *k) {
    return k ? k->auxOutElems : 0;
}

size_t ane_ext_input_elem_count(ANEKernel *k) {
    return k ? k->extInElems : 0;
}

bool ane_bind_ext_input_surface(ANEKernel *k, void *ioSurfaceRef) {
    const ANEBackendOps *be = k ? (k->backend ? k->backend : g_backend) : NULL;
    if (!k || k->extInElems == 0 || !be) return false;
    if (!ioSurfaceRef) {
        unmap_sync_requests(k);
        if (k->objExtInBoundPtr) {
            be->release_surface(k->objExtInBoundPtr);
            k->objExtInBoundPtr = NULL;
        }
        if (k->extInBoundSurf) {
            CFRelease(k->extInBoundSurf);
            k->extInBoundSurf = NULL;
        }
        k->syncReqDirty = true;
        return true;
    }
    IOSurfaceRef newSurf = (IOSurfaceRef)ioSurfaceRef;
    if (IOSurfaceGetAllocSize(newSurf) < k->extInElems * sizeof(uint16_t)) return false;
    void *objExt = wrap_surface_for_kernel(be, k->modelPtr, newSurf, ANE_SURF_EXT_IN, k->extInElems);
    if (!objExt) return false;
    unmap_sync_requests(k);
    CFRetain(newSurf);
    if (k->objExtInBoundPtr) be->release_surface(k->objExtInBoundPtr);
    k->objExtInBoundPtr = objExt;
    if (k->extInBoundSurf) CFRelease(k->extInBoundSurf);
    k->extInBoundSurf = newSurf;
    k->syncReqDirty = true;
    return true;
}

void ane_read_aux_output_f32(ANEKernel *k, float *dstF32, size_t count) {
    if (!k || !k->auxOutSurf || !dstF32 || count == 0) return;
    g_cpuStateLocks.fetch_add(1, std::memory_order_relaxed);
    size_t n = count < k->auxOutElems ? count : k->auxOutElems;
    if (IOSurfaceLock(k->auxOutSurf, kIOSurfaceLockReadOnly, NULL) != KERN_SUCCESS) return;
    const uint16_t *src = (const uint16_t *)IOSurfaceGetBaseAddress(k->auxOutSurf);
    if (src) {
        for (size_t i = 0; i < n; i++) dstF32[i] = f16_to_f32(src[i]);
    }
    IOSurfaceUnlock(k->auxOutSurf, kIOSurfaceLockReadOnly, NULL);
}

void ane_write_state_f32(ANEKernel *k, const float *srcF32, size_t count) {
    if (!k || !srcF32 || count == 0) return;
    g_cpuStateLocks.fetch_add(1, std::memory_order_relaxed);
    size_t n = count < k->numElems ? count : k->numElems;
    IOSurfaceRef surf = (k->currentIdx == 0) ? k->surfA : k->surfB;
    if (IOSurfaceLock(surf, 0, NULL) != KERN_SUCCESS) return;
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
    if (IOSurfaceLock(surf, kIOSurfaceLockReadOnly, NULL) != KERN_SUCCESS) return;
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
    if (IOSurfaceLock(surf, opts, NULL) != KERN_SUCCESS) return NULL;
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

void ane_get_zero_copy_iosurfaces(ANEKernel *k, void **surfA, void **surfB, int *currentIdx) {
    if (!k) {
        if (surfA) *surfA = NULL;
        if (surfB) *surfB = NULL;
        if (currentIdx) *currentIdx = 0;
        return;
    }
    if (surfA) *surfA = (void *)k->surfA;
    if (surfB) *surfB = (void *)k->surfB;
    if (currentIdx) *currentIdx = k->currentIdx;
}

double ane_step(ANEKernel *k, char *errBuf, size_t errBufSize) {
    const ANEBackendOps *be = k ? (k->backend ? k->backend : g_backend) : NULL;
    if (!k || !be) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, !k ? "Null ANE kernel handle" : "ANE runtime unavailable");
        return -1.0;
    }
    if (k->syncReqDirty || !k->reqABPtr || !k->reqBAPtr) {
        if (!rebuild_sync_requests(k)) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ANE IOSurface map failed");
            return -1.0;
        }
    }
    void *req = (k->currentIdx == 0) ? k->reqABPtr : k->reqBAPtr;
    uint64_t t0 = mach_absolute_time();
    bool ok = be->eval_sync(k->modelPtr, req, errBuf, errBufSize);
    uint64_t t1 = mach_absolute_time();
    if (!ok) return -1.0;
    k->currentIdx ^= 1;
    return (double)(t1 - t0) * g_tb.numer / g_tb.denom / 1000.0;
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
    const ANEBackendOps *be = k ? (k->backend ? k->backend : g_backend) : NULL;
    if (!k || !be) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid kernel or uninitialized ANE backend");
        return false;
    }
    return be->eval_async_hw_sync(
        k, signalMtlSharedEvent, signalValue,
        waitMtlSharedEvent1, waitValue1,
        waitMtlSharedEvent2, waitValue2,
        errBuf, errBufSize);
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
    if (!k || !laneMtlSharedEvent || !ioLaneSeq || steps < 1) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid async chain arguments");
        return false;
    }
    if (*ioLaneSeq > UINT64_MAX - (uint64_t)steps) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Shared-event sequence counter overflow");
        return false;
    }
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
        if (msgBuf && msgBufSize) {
            snprintf(msgBuf, msgBufSize, "FAIL: %s",
                g_caps.diagnostic[0] ? g_caps.diagnostic : "ANE runtime unavailable");
        }
        return false;
    }
    @autoreleasepool {
        NSString *illegalMIL = [NSString stringWithFormat:
            @"%s"
             "    func main<" MIL_OPSET ">(tensor<fp32, [1, 4, 8, 8]> x) {\n"
             "        tensor<fp32, [1, 4, 8, 8]> y = erf(x = x)[name = string(\"bad_op\")];\n"
             "    } -> (y);\n"
             "}\n", kAneRuntimeMilHeader];
        char err[256] = {0};
        ANEKernel *bad = ane_compile_mil(illegalMIL.UTF8String, NULL, 0, 4 * 8 * 8, err, sizeof(err));
        if (bad != NULL) {
            ane_destroy_kernel(bad);
            if (msgBuf && msgBufSize) snprintf(msgBuf, msgBufSize, "UNEXPECTED: illegal graph compiled!");
            return false;
        }
        if (msgBuf && msgBufSize) snprintf(msgBuf, msgBufSize, "PASS (fail-closed rejected): %s", err);
        return true;
    }
}
