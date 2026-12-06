#import "ane_backend_internal.h"
#import "../include/star_physics.h"
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#import <stdio.h>
#import <stdlib.h>
#import <string.h>
#import <unistd.h>
#import <atomic>
#import <mutex>
#import <string>
#import <unordered_map>
#import <unordered_set>
#import <vector>

static std::atomic<uint64_t> g_coremlNextSurfId{1};

struct SPCoreMLCachedReqKey {
    uint64_t inId;
    uint64_t cmdId;
    uint64_t extInId;
    uint64_t outId;
    uint64_t auxOutId;
    bool operator==(const SPCoreMLCachedReqKey &o) const noexcept {
        return inId == o.inId && cmdId == o.cmdId && extInId == o.extInId &&
               outId == o.outId && auxOutId == o.auxOutId;
    }
};

@class SPCoreMLRequestHandle;

struct SPCoreMLCachedReqEntry {
    SPCoreMLCachedReqKey key;
    SPCoreMLRequestHandle *req;
};

@interface SPCoreMLModelHandle : NSObject {
@public
    std::mutex reqCacheMtx;
    std::vector<SPCoreMLCachedReqEntry> reqCache;
}
@property (nonatomic, strong) MLModel *model;
@property (nonatomic, copy) NSString *modelKeyHex;
@property (nonatomic, copy) NSString *resolvedPath;
@property (nonatomic, copy) NSArray<NSString *> *inputNames;
@property (nonatomic, copy) NSArray<NSArray<NSNumber *> *> *inputShapes;
@property (nonatomic, copy) NSArray<NSString *> *outputNames;
@property (nonatomic, copy) NSArray<NSArray<NSNumber *> *> *outputShapes;
@end

@implementation SPCoreMLModelHandle
- (void)dealloc {
    std::lock_guard<std::mutex> lk(reqCacheMtx);
    reqCache.clear();
}
@end

@interface SPCoreMLSurfaceHandle : NSObject
@property (nonatomic, strong) MLMultiArray *array;
@property (nonatomic, copy) NSArray<NSNumber *> *shape;
@property (nonatomic, assign) BOOL pixelBufferBacked;
@property (nonatomic, assign) uint64_t surfaceId;
@end

@implementation SPCoreMLSurfaceHandle
@end

static inline bool sp_coreml_backing_matches(MLMultiArray *actual, MLMultiArray *expected) {
    if (!actual || !expected) return false;
    if (actual == expected) return true;
    CVPixelBufferRef actPB = actual.pixelBuffer;
    CVPixelBufferRef expPB = expected.pixelBuffer;
    if (actPB && expPB) {
        if (actPB == expPB) return true;
        IOSurfaceRef actSurf = CVPixelBufferGetIOSurface(actPB);
        IOSurfaceRef expSurf = CVPixelBufferGetIOSurface(expPB);
        if (actSurf && actSurf == expSurf) return true;
    }
    return false;
}

@interface SPCoreMLRequestHandle : NSObject
@property (nonatomic, strong) SPCoreMLModelHandle *modelHandle;
@property (nonatomic, strong) MLDictionaryFeatureProvider *inputs;
@property (nonatomic, strong) MLPredictionOptions *options;
@property (nonatomic, copy) NSArray<SPCoreMLSurfaceHandle *> *retainedInputs;
@property (nonatomic, strong) SPCoreMLSurfaceHandle *out0;
@property (nonatomic, copy) NSString *outName0;
@property (nonatomic, strong) SPCoreMLSurfaceHandle *out1;
@property (nonatomic, copy) NSString *outName1;
@end

@implementation SPCoreMLRequestHandle
@end

@interface SPCoreMLAsyncJob : NSObject
@property (nonatomic, strong) SPCoreMLRequestHandle *request;
@property (nonatomic, strong) id<MTLSharedEvent> signalEvent;
@property (nonatomic, assign) uint64_t signalValue;
@property (nonatomic, strong) id<MTLSharedEvent> waitEvent1;
@property (nonatomic, assign) uint64_t waitValue1;
@property (nonatomic, strong) id<MTLSharedEvent> waitEvent2;
@property (nonatomic, assign) uint64_t waitValue2;
@end

@implementation SPCoreMLAsyncJob
@end

static std::atomic<uint64_t> g_coremlAsyncErrors{0};

@interface SPCoreMLLane : NSObject
@property (nonatomic, strong) dispatch_queue_t workQueue;
@property (nonatomic, strong) MTLSharedEventListener *listener;
@property (nonatomic, strong) NSMutableArray<SPCoreMLAsyncJob *> *pendingJobs;
@property (nonatomic, assign) BOOL running;
- (void)enqueueJob:(SPCoreMLAsyncJob *)job;
- (void)pumpIfIdle;
@end

@implementation SPCoreMLLane

- (instancetype)initWithLabel:(const char *)label {
    self = [super init];
    if (self) {
        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
        char wName[96];
        snprintf(wName, sizeof(wName), "%s.work", label ? label : "com.starphysics.coreml.lane");
        _workQueue = dispatch_queue_create(wName, attr);
        // Bind MTLSharedEventListener directly to _workQueue to avoid an extra queue hop on wakeup.
        _listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:_workQueue];
        _pendingJobs = [[NSMutableArray alloc] init];
        _running = NO;
    }
    return self;
}

- (void)enqueueJob:(SPCoreMLAsyncJob *)job {
    dispatch_async(self.workQueue, ^{
        [self.pendingJobs addObject:job];
        [self pumpIfIdle];
    });
}

- (void)pumpIfIdle {
    if (self.running || self.pendingJobs.count == 0) return;
    SPCoreMLAsyncJob *job = self.pendingJobs[0];
    [self.pendingJobs removeObjectAtIndex:0];
    self.running = YES;

    id<MTLSharedEvent> w1 = (job.waitEvent1 && job.waitValue1 > 0) ? job.waitEvent1 : nil;
    uint64_t v1 = job.waitValue1;
    id<MTLSharedEvent> w2 = (job.waitEvent2 && job.waitValue2 > 0) ? job.waitEvent2 : nil;
    uint64_t v2 = job.waitValue2;
    if (w1 && w2 && w1 == w2) {
        if (v2 > v1) v1 = v2;
        w2 = nil;
    }
    // Fast-path already-signaled shared events without registering listener blocks.
    if (w1 && w1.signaledValue >= v1) w1 = nil;
    if (w2 && w2.signaledValue >= v2) w2 = nil;

    dispatch_block_t startPredict = ^{
        SPCoreMLRequestHandle *req = job.request;
        MLModel *model = req.modelHandle.model;
        [model predictionFromFeatures:req.inputs
                              options:req.options
                    completionHandler:^(id<MLFeatureProvider> _Nullable output, NSError * _Nullable error) {
            bool ok = (error == nil && output != nil);
            if (ok && req.out0 && req.outName0) {
                MLMultiArray *actual0 = [output featureValueForName:req.outName0].multiArrayValue;
                if (!sp_coreml_backing_matches(actual0, req.out0.array)) {
                    ok = false;
                    fprintf(stderr,
                        "[StarPhysics CoreML ANE] CRITICAL: Zero-copy outputBacking rejected for '%s' (model %s)\n",
                        req.outName0.UTF8String, req.modelHandle.modelKeyHex.UTF8String);
                }
            }
            if (ok && req.out1 && req.outName1) {
                MLMultiArray *actual1 = [output featureValueForName:req.outName1].multiArrayValue;
                if (!sp_coreml_backing_matches(actual1, req.out1.array)) {
                    ok = false;
                    fprintf(stderr,
                        "[StarPhysics CoreML ANE] CRITICAL: Zero-copy aux outputBacking rejected for '%s' (model %s)\n",
                        req.outName1.UTF8String, req.modelHandle.modelKeyHex.UTF8String);
                }
            }
            if (!ok) {
                g_coremlAsyncErrors.fetch_add(1, std::memory_order_relaxed);
                if (error) {
                    fprintf(stderr,
                        "[StarPhysics CoreML ANE] CRITICAL: Async ANE prediction failed (model %s): %s\n",
                        req.modelHandle.modelKeyHex.UTF8String,
                        error.localizedDescription.UTF8String);
                }
            } else if (job.signalEvent) {
                job.signalEvent.signaledValue = job.signalValue;
            }
            dispatch_async(self.workQueue, ^{
                self.running = NO;
                [self pumpIfIdle];
            });
        }];
    };

    if (!w1 && !w2) {
        startPredict();
        return;
    }
    if (w1 && !w2) {
        [w1 notifyListener:self.listener atValue:v1 block:^(id<MTLSharedEvent> ev, uint64_t val) {
            (void)ev; (void)val;
            startPredict();
        }];
        return;
    }
    if (!w1 && w2) {
        [w2 notifyListener:self.listener atValue:v2 block:^(id<MTLSharedEvent> ev, uint64_t val) {
            (void)ev; (void)val;
            startPredict();
        }];
        return;
    }

    __block int remaining = 2; // Both listener callbacks run serially on self.workQueue.
    [w1 notifyListener:self.listener atValue:v1 block:^(id<MTLSharedEvent> ev, uint64_t val) {
        (void)ev; (void)val;
        if (--remaining == 0) startPredict();
    }];
    [w2 notifyListener:self.listener atValue:v2 block:^(id<MTLSharedEvent> ev, uint64_t val) {
        (void)ev; (void)val;
        if (--remaining == 0) startPredict();
    }];
}

@end

static std::mutex g_coremlStateMtx;
static std::unordered_set<std::string> g_verifiedPlanPaths;
static std::unordered_set<std::string> g_seenModelKeys;

struct CachedManifest {
    double mtimeSec = 0.0;
    std::unordered_map<std::string, std::string> keyToRelPath;
};
static std::unordered_map<std::string, CachedManifest> g_manifestCache;

static char kLaneAssocKey = 0;
static std::mutex g_laneAssocMtx;

static SPCoreMLLane *lane_for_signal_event(id<MTLSharedEvent> sigEv) {
    if (!sigEv) {
        static SPCoreMLLane *sDefaultLane = nil;
        static dispatch_once_t onceTok;
        dispatch_once(&onceTok, ^{
            sDefaultLane = [[SPCoreMLLane alloc] initWithLabel:"com.starphysics.coreml.default"];
        });
        return sDefaultLane;
    }
    std::lock_guard<std::mutex> lk(g_laneAssocMtx);
    SPCoreMLLane *lane = objc_getAssociatedObject(sigEv, &kLaneAssocKey);
    if (!lane) {
        lane = [[SPCoreMLLane alloc] initWithLabel:"com.starphysics.coreml.lane"];
        objc_setAssociatedObject(sigEv, &kLaneAssocKey, lane, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return lane;
}

static void query_coreml_ane_devices(int *outNumANEs, int *outTotalCores) {
    int count = 0;
    int cores = 0;
    @autoreleasepool {
        NSArray<id<MLComputeDeviceProtocol>> *devices = MLAllComputeDevices();
        for (id<MLComputeDeviceProtocol> dev in devices) {
            if ([dev isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                MLNeuralEngineComputeDevice *ane = (MLNeuralEngineComputeDevice *)dev;
                count++;
                cores += (int)ane.totalCoreCount;
            }
        }
    }
    if (outNumANEs) *outNumANEs = count;
    if (outTotalCores) *outTotalCores = cores;
}

static MLModelConfiguration *make_ane_only_config(void) {
    MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    cfg.optimizationHints.reshapeFrequency = MLReshapeFrequencyHintInfrequent;
    cfg.optimizationHints.specializationStrategy = MLSpecializationStrategyFastPrediction;
    return cfg;
}

struct PlanAuditStats {
    size_t aneOps = 0;
    size_t nonAneOps = 0;
    size_t fusedOrConstOps = 0;
    std::string firstFailOp;
    std::string firstFailOut;
    std::string firstFailDevice;
};

static void audit_program_block(
    MLComputePlan *plan,
    MLModelStructureProgramBlock *block,
    PlanAuditStats &stats
) {
    if (!block) return;
    for (MLModelStructureProgramOperation *op in block.operations) {
        MLComputePlanDeviceUsage *usage = [plan computeDeviceUsageForMLProgramOperation:op];
        if (!usage || !usage.preferredComputeDevice) {
            stats.fusedOrConstOps++;
        } else if ([usage.preferredComputeDevice isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
            stats.aneOps++;
        } else {
            stats.nonAneOps++;
            if (stats.firstFailOp.empty()) {
                stats.firstFailOp = op.operatorName ? op.operatorName.UTF8String : "<unknown>";
                MLModelStructureProgramNamedValueType *firstOut = op.outputs.firstObject;
                stats.firstFailOut = (firstOut && firstOut.name) ? firstOut.name.UTF8String : "<unnamed>";
                stats.firstFailDevice = NSStringFromClass([usage.preferredComputeDevice class]).UTF8String;
            }
        }
        for (MLModelStructureProgramBlock *nested in op.blocks) {
            audit_program_block(plan, nested, stats);
        }
    }
}

bool ane_coreml_verify_compute_plan(const char *mlmodelcPath, char *errBuf, size_t errBufSize) {
    if (!mlmodelcPath || !mlmodelcPath[0]) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Null or empty mlmodelc path");
        return false;
    }
    @autoreleasepool {
        NSString *nsPath = [NSString stringWithUTF8String:mlmodelcPath];
        if (!nsPath || nsPath.length == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid UTF-8 mlmodelc path");
            return false;
        }
        BOOL isDir = NO;
        if (![[NSFileManager defaultManager] fileExistsAtPath:nsPath isDirectory:&isDir] || !isDir) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Compiled model directory not found: %s", mlmodelcPath);
            return false;
        }

        NSURL *url = [NSURL fileURLWithPath:nsPath isDirectory:YES];
        MLModelConfiguration *cfg = make_ane_only_config();

        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block MLComputePlan *loadedPlan = nil;
        __block NSError *loadErr = nil;
        [MLComputePlan loadContentsOfURL:url configuration:cfg completionHandler:^(MLComputePlan * _Nullable plan, NSError * _Nullable err) {
            loadedPlan = plan;
            loadErr = err;
            dispatch_semaphore_signal(sem);
        }];
        dispatch_time_t deadline = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(30LL * NSEC_PER_SEC));
        if (dispatch_semaphore_wait(sem, deadline) != 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Timed out loading MLComputePlan for %s", mlmodelcPath);
            return false;
        }
        if (!loadedPlan) {
            if (errBuf && errBufSize) {
                snprintf(errBuf, errBufSize, "MLComputePlan load failed for %s: %s",
                    mlmodelcPath, loadErr ? loadErr.localizedDescription.UTF8String : "unknown error");
            }
            return false;
        }

        MLModelStructureProgram *program = loadedPlan.modelStructure.program;
        if (!program || program.functions.count == 0) {
            if (errBuf && errBufSize) {
                snprintf(errBuf, errBufSize, "MLComputePlan rejected %s: expected ML Program structure", mlmodelcPath);
            }
            return false;
        }

        PlanAuditStats stats;
        for (NSString *fnName in program.functions) {
            MLModelStructureProgramFunction *fn = program.functions[fnName];
            audit_program_block(loadedPlan, fn.block, stats);
        }

        if (stats.nonAneOps > 0) {
            if (errBuf && errBufSize) {
                snprintf(errBuf, errBufSize,
                    "MLComputePlan rejected %s: %zu/%zu scheduled ops fell off Neural Engine (first: op='%s' out='%s' device='%s')",
                    nsPath.lastPathComponent.UTF8String,
                    stats.nonAneOps,
                    stats.aneOps + stats.nonAneOps,
                    stats.firstFailOp.c_str(),
                    stats.firstFailOut.c_str(),
                    stats.firstFailDevice.c_str());
            }
            return false;
        }
        if (stats.aneOps == 0) {
            if (errBuf && errBufSize) {
                snprintf(errBuf, errBufSize,
                    "MLComputePlan rejected %s: 0 scheduled Neural Engine ops found (fused/const=%zu)",
                    nsPath.lastPathComponent.UTF8String, stats.fusedOrConstOps);
            }
            return false;
        }
        if (errBuf && errBufSize) {
            snprintf(errBuf, errBufSize,
                "PASS: 100%% ANE placement (%zu/%zu scheduled ops on Neural Engine, %zu fused/const)",
                stats.aneOps, stats.aneOps, stats.fusedOrConstOps);
        }
        return true;
    }
}

bool sp_coreml_verify_compute_plan(const char *mlmodelc_path, char *err_buf, size_t err_size) {
    return ane_coreml_verify_compute_plan(mlmodelc_path, err_buf, err_size);
}

static bool is_safe_relative_model_path(NSString *rel) {
    if (!rel || rel.length == 0) return false;
    if ([rel hasPrefix:@"/"] || [rel hasPrefix:@"~"]) return false;
    NSArray<NSString *> *parts = [rel pathComponents];
    for (NSString *p in parts) {
        if ([p isEqualToString:@".."]) return false;
    }
    return true;
}

static std::string extract_manifest_rel_path(id entry) {
    if ([entry isKindOfClass:[NSString class]]) {
        NSString *s = (NSString *)entry;
        if ([s hasSuffix:@".mlmodelc"]) return s.UTF8String;
        return [[s stringByAppendingString:@".mlmodelc"] UTF8String];
    }
    if ([entry isKindOfClass:[NSDictionary class]]) {
        NSDictionary *d = (NSDictionary *)entry;
        for (NSString *k in @[@"mlmodelc", @"path", @"resource", @"bundle_path"]) {
            id v = d[k];
            if ([v isKindOfClass:[NSString class]] && [(NSString *)v length] > 0) {
                NSString *s = (NSString *)v;
                if ([s hasSuffix:@".mlmodelc"]) return s.UTF8String;
                return [[s stringByAppendingString:@".mlmodelc"] UTF8String];
            }
        }
        id cname = d[@"canonical_name"];
        if ([cname isKindOfClass:[NSString class]] && [(NSString *)cname length] > 0) {
            return [[(NSString *)cname stringByAppendingString:@".mlmodelc"] UTF8String];
        }
    }
    return std::string();
}

static void insert_manifest_dict(NSDictionary *dict, std::unordered_map<std::string, std::string> &outMap) {
    for (id k in dict) {
        if (![k isKindOfClass:[NSString class]]) continue;
        NSString *ks = (NSString *)k;
        id val = dict[ks];
        if ([ks isEqualToString:@"models"]) {
            if ([val isKindOfClass:[NSDictionary class]]) {
                insert_manifest_dict((NSDictionary *)val, outMap);
            } else if ([val isKindOfClass:[NSArray class]]) {
                for (id item in (NSArray *)val) {
                    if (![item isKindOfClass:[NSDictionary class]]) continue;
                    NSDictionary *md = (NSDictionary *)item;
                    NSString *keyStr = nil;
                    for (NSString *kk in @[@"sha256_key", @"model_key", @"key", @"hash"]) {
                        if ([md[kk] isKindOfClass:[NSString class]] && [(NSString *)md[kk] length] == 64) {
                            keyStr = (NSString *)md[kk];
                            break;
                        }
                    }
                    if (!keyStr) continue;
                    std::string rel = extract_manifest_rel_path(md);
                    if (!rel.empty()) {
                        outMap[keyStr.lowercaseString.UTF8String] = rel;
                    }
                }
            }
            continue;
        }
        if (ks.length == 64) {
            std::string rel = extract_manifest_rel_path(val);
            if (!rel.empty()) {
                outMap[ks.lowercaseString.UTF8String] = rel;
            }
        }
    }
}

static NSString *lookup_manifest_in_dir(NSString *dirPath, const char *keyHex) {
    NSString *manifestPath = [dirPath stringByAppendingPathComponent:@"models_manifest.json"];
    NSFileManager *fm = [NSFileManager defaultManager];
    NSDictionary *attrs = [fm attributesOfItemAtPath:manifestPath error:nil];
    if (!attrs) return nil;
    NSDate *modDate = attrs[NSFileModificationDate];
    double mtime = modDate ? modDate.timeIntervalSince1970 : 0.0;

    std::string dirKey(dirPath.UTF8String);
    std::string targetKey(keyHex);

    std::lock_guard<std::mutex> lk(g_coremlStateMtx);
    auto it = g_manifestCache.find(dirKey);
    if (it == g_manifestCache.end() || it->second.mtimeSec != mtime) {
        NSData *jsonData = [NSData dataWithContentsOfFile:manifestPath];
        CachedManifest cm;
        cm.mtimeSec = mtime;
        if (jsonData) {
            id parsed = [NSJSONSerialization JSONObjectWithData:jsonData options:0 error:nil];
            if ([parsed isKindOfClass:[NSDictionary class]]) {
                insert_manifest_dict((NSDictionary *)parsed, cm.keyToRelPath);
            } else if ([parsed isKindOfClass:[NSArray class]]) {
                insert_manifest_dict(@{@"models": parsed}, cm.keyToRelPath);
            }
        }
        g_manifestCache[dirKey] = std::move(cm);
        it = g_manifestCache.find(dirKey);
    }

    auto mit = it->second.keyToRelPath.find(targetKey);
    if (mit == it->second.keyToRelPath.end()) return nil;
    NSString *rel = [NSString stringWithUTF8String:mit->second.c_str()];
    if (!is_safe_relative_model_path(rel)) return nil;
    NSString *full = [dirPath stringByAppendingPathComponent:rel];
    BOOL isDir = NO;
    if ([fm fileExistsAtPath:full isDirectory:&isDir] && isDir) {
        return full;
    }
    return nil;
}

static NSArray<NSString *> *collect_candidate_model_dirs(void) {
    NSMutableArray<NSString *> *dirs = [NSMutableArray array];
    auto addDir = ^(NSString *d) {
        if (d && d.length > 0 && ![dirs containsObject:d]) {
            [dirs addObject:d];
        }
    };

    char customBuf[1024] = {0};
    if (ane_internal_get_model_dir(customBuf, sizeof(customBuf)) > 0) {
        addDir([NSString stringWithUTF8String:customBuf]);
    }
    const char *envDir = getenv("STAR_PHYSICS_COREML_MODEL_DIR");
    if (envDir && envDir[0]) {
        addDir([NSString stringWithUTF8String:envDir]);
    }
    NSBundle *mainBundle = [NSBundle mainBundle];
    if (mainBundle) {
        if (mainBundle.resourcePath) {
            addDir([mainBundle.resourcePath stringByAppendingPathComponent:@"models"]);
        }
        if (mainBundle.bundlePath) {
            addDir([mainBundle.bundlePath stringByAppendingPathComponent:@"models"]);
        }
        if (mainBundle.resourcePath) {
            addDir(mainBundle.resourcePath);
        }
        if (mainBundle.bundlePath) {
            addDir(mainBundle.bundlePath);
        }
    }
    return dirs;
}

static NSString *resolve_mlmodelc_path(const char *keyHex, NSArray<NSString *> **outSearchedDirs) {
    NSArray<NSString *> *dirs = collect_candidate_model_dirs();
    if (outSearchedDirs) *outSearchedDirs = dirs;
    NSFileManager *fm = [NSFileManager defaultManager];
    NSString *directName = [NSString stringWithFormat:@"%s.mlmodelc", keyHex];

    for (NSString *dir in dirs) {
        NSString *candidate = [dir stringByAppendingPathComponent:directName];
        BOOL isDir = NO;
        if ([fm fileExistsAtPath:candidate isDirectory:&isDir] && isDir) {
            return candidate;
        }
        NSString *mapped = lookup_manifest_in_dir(dir, keyHex);
        if (mapped) {
            return mapped;
        }
    }
    return nil;
}

static bool shape_total_elems(NSArray<NSNumber *> *shape, size_t *outElems) {
    if (!shape || shape.count == 0) return false;
    size_t prod = 1;
    for (NSNumber *n in shape) {
        long long v = n.longLongValue;
        if (v <= 0) return false;
        size_t u = (size_t)v;
        if (prod > SIZE_MAX / u) return false;
        prod *= u;
    }
    if (outElems) *outElems = prod;
    return true;
}

static NSArray<NSNumber *> *contiguous_strides_for_shape(NSArray<NSNumber *> *shape) {
    NSUInteger rank = shape.count;
    NSMutableArray<NSNumber *> *strides = [NSMutableArray arrayWithCapacity:rank];
    for (NSUInteger i = 0; i < rank; i++) [strides addObject:@1];
    size_t stride = 1;
    for (NSInteger i = (NSInteger)rank - 1; i >= 0; i--) {
        strides[(NSUInteger)i] = @(stride);
        stride *= (size_t)shape[(NSUInteger)i].unsignedLongLongValue;
    }
    return strides;
}

static NSArray<NSNumber *> *shape_for_slot(SPCoreMLModelHandle *mh, ANESurfaceSlotKind slotKind, size_t elemsFP16) {
    if (!mh) return nil;
    NSArray<NSNumber *> *shape = nil;
    switch (slotKind) {
        case ANE_SURF_STATE:
            shape = mh.inputShapes.count >= 1 ? mh.inputShapes[0] : nil;
            break;
        case ANE_SURF_CMD:
            shape = mh.inputShapes.count >= 2 ? mh.inputShapes[1] : nil;
            break;
        case ANE_SURF_EXT_IN:
            if (mh.inputShapes.count >= 3) shape = mh.inputShapes[2];
            else if (mh.inputShapes.count == 2) shape = mh.inputShapes[1];
            break;
        case ANE_SURF_AUX_OUT:
            shape = mh.outputShapes.count >= 2 ? mh.outputShapes[1] : nil;
            break;
    }
    size_t shapeElems = 0;
    if (!shape || !shape_total_elems(shape, &shapeElems) || shapeElems != elemsFP16) {
        return nil;
    }
    return shape;
}

static bool extract_sorted_tensor_io(
    NSDictionary<NSString *, MLFeatureDescription *> *descMap,
    NSArray<NSString *> **outNames,
    NSArray<NSArray<NSNumber *> *> **outShapes,
    const char *kindLabel,
    char *errBuf,
    size_t errBufSize
) {
    if (!descMap || descMap.count == 0) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "CoreML model has no %s features", kindLabel);
        return false;
    }
    NSArray<NSString *> *names = [[descMap allKeys] sortedArrayUsingComparator:^NSComparisonResult(NSString *a, NSString *b) {
        return [a compare:b options:NSLiteralSearch];
    }];
    NSMutableArray<NSArray<NSNumber *> *> *shapes = [NSMutableArray arrayWithCapacity:names.count];
    for (NSString *name in names) {
        MLFeatureDescription *fd = descMap[name];
        if (!fd || fd.type != MLFeatureTypeMultiArray || !fd.multiArrayConstraint) {
            if (errBuf && errBufSize) {
                snprintf(errBuf, errBufSize, "CoreML %s '%s' is not a MultiArray tensor", kindLabel, name.UTF8String);
            }
            return false;
        }
        NSArray<NSNumber *> *shp = fd.multiArrayConstraint.shape;
        size_t total = 0;
        if (!shape_total_elems(shp, &total)) {
            if (errBuf && errBufSize) {
                snprintf(errBuf, errBufSize, "CoreML %s '%s' has non-static or invalid shape", kindLabel, name.UTF8String);
            }
            return false;
        }
        [shapes addObject:shp];
    }
    *outNames = names;
    *outShapes = shapes;
    return true;
}

static bool ane_coreml_init_backend(ANERuntimeCaps *caps) {
    memset(caps, 0, sizeof(*caps));
    caps->minGeneration = ANE_MIN_GENERATION;
    caps->detectedGeneration = -1;

    int numANEs = 0;
    int totalCores = 0;
    query_coreml_ane_devices(&numANEs, &totalCores);
    if (numANEs <= 0 || totalCores <= 0) {
        snprintf(caps->diagnostic, sizeof(caps->diagnostic),
            "Apple Neural Engine unavailable in MLAllComputeDevices (CoreML ANE backend refuses CPU/GPU fallback)");
        return false;
    }

    caps->frameworkLoaded = true;
    caps->coreSelectorsReady = true;
    caps->generationSupported = true;
    caps->sharedEventSelectorsReady = true;
    caps->hwFencesSupported = true;
    caps->hwFenceFallbackActive = false;
    caps->hasUnmapSelector = false;
    caps->hasPurgeSelector = false;
    caps->detectedGeneration = ANE_MIN_GENERATION;
    strncpy(caps->architecture, "coreml_ane_public", sizeof(caps->architecture) - 1);
    snprintf(caps->diagnostic, sizeof(caps->diagnostic),
        "Public CoreML ANE backend ready (%d ANE%s, %d cores, MLComputeUnitsCPUAndNeuralEngine)",
        numANEs, numANEs == 1 ? "" : "s", totalCores);
    snprintf(caps->fenceDiagnostic, sizeof(caps->fenceDiagnostic),
        "MTLSharedEventListener + per-lane high-priority serial GCD async bridge");
    return true;
}

static ANEHardwareInfo ane_coreml_query_hw(void) {
    ANEHardwareInfo info;
    memset(&info, 0, sizeof(info));
    int numANEs = 0;
    int totalCores = 0;
    query_coreml_ane_devices(&numANEs, &totalCores);
    info.hasANE = (numANEs > 0 && totalCores > 0);
    info.numANEs = numANEs;
    info.numANECores = totalCores;
    strncpy(info.architecture, "coreml_ane_public", sizeof(info.architecture) - 1);
    info.ane0PowerState = -1;
    info.ane1PowerState = -1;
    return info;
}

static void *ane_coreml_compile_load(
    const char *milText,
    const ANEWeightBlob *weights,
    size_t numWeights,
    bool trackCacheStats,
    char *errBuf,
    size_t errBufSize
) {
    @autoreleasepool {
        char keyHex[65] = {0};
        if (!ane_coreml_compute_model_key(milText, weights, numWeights, keyHex, sizeof(keyHex))) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to hash MIL+weights for CoreML model lookup");
            return NULL;
        }

        NSArray<NSString *> *searchedDirs = nil;
        NSString *resolvedPath = resolve_mlmodelc_path(keyHex, &searchedDirs);
        if (!resolvedPath) {
            if (errBuf && errBufSize) {
                NSString *firstDir = searchedDirs.count > 0 ? searchedDirs[0] : @"<none>";
                snprintf(errBuf, errBufSize,
                    "Missing precompiled CoreML ANE model '%s.mlmodelc' (searched %lu dir(s), first='%s'; no CPU fallback)",
                    keyHex, (unsigned long)searchedDirs.count, firstDir.UTF8String);
            }
            return NULL;
        }

        if (ane_internal_get_verify_on_load()) {
            std::string pathStr(resolvedPath.UTF8String);
            bool alreadyVerified = false;
            {
                std::lock_guard<std::mutex> lk(g_coremlStateMtx);
                alreadyVerified = (g_verifiedPlanPaths.find(pathStr) != g_verifiedPlanPaths.end());
            }
            if (!alreadyVerified) {
                char planErr[512] = {0};
                if (!ane_coreml_verify_compute_plan(resolvedPath.UTF8String, planErr, sizeof(planErr))) {
                    if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "%s", planErr);
                    return NULL;
                }
                std::lock_guard<std::mutex> lk(g_coremlStateMtx);
                g_verifiedPlanPaths.insert(pathStr);
            }
        }

        NSURL *modelURL = [NSURL fileURLWithPath:resolvedPath isDirectory:YES];
        MLModelConfiguration *cfg = make_ane_only_config();
        NSError *err = nil;
        MLModel *model = [MLModel modelWithContentsOfURL:modelURL configuration:cfg error:&err];
        if (!model) {
            if (errBuf && errBufSize) {
                snprintf(errBuf, errBufSize, "CoreML MLModel load failed for '%s': %s",
                    resolvedPath.lastPathComponent.UTF8String,
                    err ? err.localizedDescription.UTF8String : "unknown error");
            }
            return NULL;
        }

        NSArray<NSString *> *inNames = nil;
        NSArray<NSArray<NSNumber *> *> *inShapes = nil;
        NSArray<NSString *> *outNames = nil;
        NSArray<NSArray<NSNumber *> *> *outShapes = nil;
        if (!extract_sorted_tensor_io(model.modelDescription.inputDescriptionsByName, &inNames, &inShapes, "input", errBuf, errBufSize)) {
            return NULL;
        }
        if (!extract_sorted_tensor_io(model.modelDescription.outputDescriptionsByName, &outNames, &outShapes, "output", errBuf, errBufSize)) {
            return NULL;
        }

        if (trackCacheStats) {
            std::lock_guard<std::mutex> lk(g_coremlStateMtx);
            std::string kStr(keyHex);
            if (g_seenModelKeys.find(kStr) != g_seenModelKeys.end()) {
                ane_internal_record_cache_hit();
            } else {
                g_seenModelKeys.insert(kStr);
                ane_internal_record_cache_miss();
            }
        }

        SPCoreMLModelHandle *mh = [[SPCoreMLModelHandle alloc] init];
        mh.model = model;
        mh.modelKeyHex = [NSString stringWithUTF8String:keyHex];
        mh.resolvedPath = resolvedPath;
        mh.inputNames = inNames;
        mh.inputShapes = inShapes;
        mh.outputNames = outNames;
        mh.outputShapes = outShapes;
        return (void *)CFBridgingRetain(mh);
    }
}

static void ane_coreml_unload_destroy(void *modelHandle) {
    if (!modelHandle) return;
    @autoreleasepool {
        (void)(__bridge_transfer SPCoreMLModelHandle *)modelHandle;
    }
}

static IOSurfaceRef ane_coreml_create_surface_for_slot(
    void *modelHandle,
    ANESurfaceSlotKind slotKind,
    size_t elemsFP16,
    size_t alignedBytes
) {
    if (!modelHandle || alignedBytes == 0) {
        return ane_internal_create_flat_surface(alignedBytes);
    }
    if (slotKind == ANE_SURF_CMD) {
        return ane_internal_create_flat_surface(alignedBytes);
    }
    @autoreleasepool {
        SPCoreMLModelHandle *mh = (__bridge SPCoreMLModelHandle *)modelHandle;
        NSArray<NSNumber *> *shape = shape_for_slot(mh, slotKind, elemsFP16);
        if (!shape || shape.count == 0) {
            return ane_internal_create_flat_surface(alignedBytes);
        }

        size_t width = (size_t)shape.lastObject.unsignedLongLongValue;
        size_t height = 1;
        for (NSUInteger i = 0; i + 1 < shape.count; i++) {
            height *= (size_t)shape[i].unsignedLongLongValue;
        }
        size_t rowBytes = width * sizeof(uint16_t);
        if (width > 0 && height > 0 && (rowBytes % 64) == 0) {
            size_t rawBytes = rowBytes * height;
            size_t allocSz = alignedBytes > rawBytes ? alignedBytes : rawBytes;
            NSDictionary *props = @{
                (id)kIOSurfaceWidth: @(width),
                (id)kIOSurfaceHeight: @(height),
                (id)kIOSurfaceBytesPerElement: @(sizeof(uint16_t)),
                (id)kIOSurfaceBytesPerRow: @(rowBytes),
                (id)kIOSurfaceAllocSize: @(allocSz),
                (id)kIOSurfacePixelFormat: @(kCVPixelFormatType_OneComponent16Half),
            };
            IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
            if (surf) return surf;
        }
        return ane_internal_create_flat_surface(alignedBytes);
    }
}

static void *ane_coreml_wrap_surface_for_slot(
    void *modelHandle,
    IOSurfaceRef surf,
    ANESurfaceSlotKind slotKind,
    size_t elemsFP16
) {
    if (!modelHandle || !surf) return NULL;
    @autoreleasepool {
        SPCoreMLModelHandle *mh = (__bridge SPCoreMLModelHandle *)modelHandle;
        NSArray<NSNumber *> *shape = shape_for_slot(mh, slotKind, elemsFP16);
        if (!shape) return NULL;

        size_t width = (size_t)shape.lastObject.unsignedLongLongValue;
        size_t height = 1;
        for (NSUInteger i = 0; i + 1 < shape.count; i++) {
            height *= (size_t)shape[i].unsignedLongLongValue;
        }
        size_t expectedRowBytes = width * sizeof(uint16_t);

        if (slotKind != ANE_SURF_CMD &&
            IOSurfaceGetPixelFormat(surf) == kCVPixelFormatType_OneComponent16Half &&
            IOSurfaceGetWidth(surf) == width &&
            IOSurfaceGetHeight(surf) == height &&
            IOSurfaceGetBytesPerRow(surf) == expectedRowBytes) {
            CVPixelBufferRef cvpb = NULL;
            CVReturn cvRet = CVPixelBufferCreateWithIOSurface(kCFAllocatorDefault, surf, NULL, &cvpb);
            if (cvRet == kCVReturnSuccess && cvpb != NULL) {
                MLMultiArray *arr = [[MLMultiArray alloc] initWithPixelBuffer:cvpb shape:shape];
                CVPixelBufferRelease(cvpb);
                if (arr) {
                    SPCoreMLSurfaceHandle *sh = [[SPCoreMLSurfaceHandle alloc] init];
                    sh.array = arr;
                    sh.shape = shape;
                    sh.pixelBufferBacked = YES;
                    sh.surfaceId = g_coremlNextSurfId.fetch_add(1, std::memory_order_relaxed);
                    return (void *)CFBridgingRetain(sh);
                }
            }
        }

        if (IOSurfaceGetAllocSize(surf) < elemsFP16 * sizeof(uint16_t)) {
            return NULL;
        }
        void *basePtr = IOSurfaceGetBaseAddress(surf);
        if (!basePtr) return NULL;

        NSArray<NSNumber *> *strides = contiguous_strides_for_shape(shape);
        IOSurfaceRef retainedSurf = (IOSurfaceRef)CFRetain(surf);
        NSError *err = nil;
        MLMultiArray *arr = [[MLMultiArray alloc] initWithDataPointer:basePtr
                                                                shape:shape
                                                             dataType:MLMultiArrayDataTypeFloat16
                                                              strides:strides
                                                          deallocator:^(void *bytes) {
                                                              (void)bytes;
                                                              CFRelease(retainedSurf);
                                                          }
                                                                error:&err];
        if (!arr) {
            CFRelease(retainedSurf);
            return NULL;
        }
        SPCoreMLSurfaceHandle *sh = [[SPCoreMLSurfaceHandle alloc] init];
        sh.array = arr;
        sh.shape = shape;
        sh.pixelBufferBacked = NO;
        sh.surfaceId = g_coremlNextSurfId.fetch_add(1, std::memory_order_relaxed);
        return (void *)CFBridgingRetain(sh);
    }
}

static void *ane_coreml_wrap_surface_fallback(IOSurfaceRef surf) {
    if (!surf) return NULL;
    @autoreleasepool {
        size_t allocBytes = IOSurfaceGetAllocSize(surf);
        size_t elems = allocBytes / sizeof(uint16_t);
        if (elems == 0) return NULL;
        void *basePtr = IOSurfaceGetBaseAddress(surf);
        if (!basePtr) return NULL;
        NSArray<NSNumber *> *shape = @[@1, @1, @1, @(elems)];
        NSArray<NSNumber *> *strides = @[@(elems), @(elems), @(elems), @1];
        IOSurfaceRef retainedSurf = (IOSurfaceRef)CFRetain(surf);
        NSError *err = nil;
        MLMultiArray *arr = [[MLMultiArray alloc] initWithDataPointer:basePtr
                                                                shape:shape
                                                             dataType:MLMultiArrayDataTypeFloat16
                                                              strides:strides
                                                          deallocator:^(void *bytes) {
                                                              (void)bytes;
                                                              CFRelease(retainedSurf);
                                                          }
                                                                error:&err];
        if (!arr) {
            CFRelease(retainedSurf);
            return NULL;
        }
        SPCoreMLSurfaceHandle *sh = [[SPCoreMLSurfaceHandle alloc] init];
        sh.array = arr;
        sh.shape = shape;
        sh.pixelBufferBacked = NO;
        sh.surfaceId = g_coremlNextSurfId.fetch_add(1, std::memory_order_relaxed);
        return (void *)CFBridgingRetain(sh);
    }
}

static void ane_coreml_release_surface(void *surfHandle) {
    if (!surfHandle) return;
    @autoreleasepool {
        (void)(__bridge_transfer SPCoreMLSurfaceHandle *)surfHandle;
    }
}

static void *ane_coreml_build_sync_request_for_model(
    void *modelHandle,
    void *inObj,
    void *cmdObj,
    void *extInObj,
    void *outObj,
    void *auxOutObj
) {
    if (!modelHandle || !inObj || !outObj) return NULL;
    @autoreleasepool {
        SPCoreMLModelHandle *mh = (__bridge SPCoreMLModelHandle *)modelHandle;
        NSMutableArray<SPCoreMLSurfaceHandle *> *inHandles = [NSMutableArray arrayWithCapacity:3];
        [inHandles addObject:(__bridge SPCoreMLSurfaceHandle *)inObj];
        if (cmdObj) [inHandles addObject:(__bridge SPCoreMLSurfaceHandle *)cmdObj];
        if (extInObj) [inHandles addObject:(__bridge SPCoreMLSurfaceHandle *)extInObj];

        if (inHandles.count != mh.inputNames.count) {
            return NULL;
        }

        NSMutableDictionary<NSString *, id> *inDict = [NSMutableDictionary dictionaryWithCapacity:inHandles.count];
        for (NSUInteger i = 0; i < inHandles.count; i++) {
            inDict[mh.inputNames[i]] = inHandles[i].array;
        }

        NSError *err = nil;
        MLDictionaryFeatureProvider *provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:inDict error:&err];
        if (!provider) return NULL;

        SPCoreMLSurfaceHandle *shOut0 = (__bridge SPCoreMLSurfaceHandle *)outObj;
        SPCoreMLSurfaceHandle *shOut1 = auxOutObj ? (__bridge SPCoreMLSurfaceHandle *)auxOutObj : nil;
        if (mh.outputNames.count < 1 || (shOut1 && mh.outputNames.count < 2)) {
            return NULL;
        }

        NSMutableDictionary<NSString *, id> *backings = [NSMutableDictionary dictionaryWithCapacity:shOut1 ? 2 : 1];
        backings[mh.outputNames[0]] = shOut0.array;
        if (shOut1) {
            backings[mh.outputNames[1]] = shOut1.array;
        }

        MLPredictionOptions *opts = [[MLPredictionOptions alloc] init];
        opts.outputBackings = backings;

        SPCoreMLRequestHandle *req = [[SPCoreMLRequestHandle alloc] init];
        req.modelHandle = mh;
        req.inputs = provider;
        req.options = opts;
        req.retainedInputs = inHandles;
        req.out0 = shOut0;
        req.outName0 = mh.outputNames[0];
        req.out1 = shOut1;
        req.outName1 = shOut1 ? mh.outputNames[1] : nil;
        return (void *)CFBridgingRetain(req);
    }
}

static void *ane_coreml_build_sync_request_unsupported(void *inObj, void *cmdObj, void *extInObj, void *outObj, void *auxOutObj) {
    (void)inObj; (void)cmdObj; (void)extInObj; (void)outObj; (void)auxOutObj;
    return NULL;
}

static bool ane_coreml_map_request(void *modelHandle, void *reqHandle) {
    return (modelHandle != NULL && reqHandle != NULL);
}

static void ane_coreml_unmap_request(void *modelHandle, void *reqHandle) {
    (void)modelHandle;
    (void)reqHandle;
}

static void ane_coreml_release_request(void *reqHandle) {
    if (!reqHandle) return;
    @autoreleasepool {
        (void)(__bridge_transfer SPCoreMLRequestHandle *)reqHandle;
    }
}

static bool ane_coreml_eval_sync(void *modelHandle, void *reqHandle, char *errBuf, size_t errBufSize) {
    if (!modelHandle || !reqHandle) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid CoreML ANE model or request handle");
        return false;
    }
    @autoreleasepool {
        SPCoreMLModelHandle *mh = (__bridge SPCoreMLModelHandle *)modelHandle;
        SPCoreMLRequestHandle *req = (__bridge SPCoreMLRequestHandle *)reqHandle;
        NSError *err = nil;
        id<MLFeatureProvider> outProv = [mh.model predictionFromFeatures:req.inputs options:req.options error:&err];
        if (!outProv) {
            if (errBuf && errBufSize) {
                snprintf(errBuf, errBufSize, "CoreML ANE prediction failed: %s",
                    err ? err.localizedDescription.UTF8String : "unknown error");
            }
            return false;
        }
        MLMultiArray *actual0 = [outProv featureValueForName:req.outName0].multiArrayValue;
        if (!sp_coreml_backing_matches(actual0, req.out0.array)) {
            if (errBuf && errBufSize) {
                snprintf(errBuf, errBufSize,
                    "CoreML ANE did not write into zero-copy outputBacking for '%s' (refusing CPU copy fallback)",
                    req.outName0.UTF8String);
            }
            return false;
        }
        if (req.out1 && req.outName1) {
            MLMultiArray *actual1 = [outProv featureValueForName:req.outName1].multiArrayValue;
            if (!sp_coreml_backing_matches(actual1, req.out1.array)) {
                if (errBuf && errBufSize) {
                    snprintf(errBuf, errBufSize,
                        "CoreML ANE did not write into zero-copy aux outputBacking for '%s' (refusing CPU copy fallback)",
                        req.outName1.UTF8String);
                }
                return false;
            }
        }
        return true;
    }
}

static bool ane_coreml_validate_shared_event(void *ev, bool needSignal, bool needWait, char *errBuf, size_t errBufSize) {
    if (!ev) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Null MTLSharedEvent handle");
        return false;
    }
    @autoreleasepool {
        id obj = (__bridge id)ev;
        if (needWait && ![obj respondsToSelector:@selector(notifyListener:atValue:block:)]) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Shared wait event does not conform to MTLSharedEvent");
            return false;
        }
        if (needSignal && ![obj respondsToSelector:@selector(setSignaledValue:)]) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Shared signal event does not conform to MTLSharedEvent");
            return false;
        }
        return true;
    }
}

static bool ane_coreml_eval_async_hw_sync(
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
    if (!k || !k->modelPtr || !k->objAPtr || !k->objBPtr) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid CoreML ANE kernel handle");
        return false;
    }
    if (signalEvent && !ane_coreml_validate_shared_event(signalEvent, true, false, errBuf, errBufSize)) {
        return false;
    }
    if (waitEvent1 && waitValue1 > 0 && !ane_coreml_validate_shared_event(waitEvent1, false, true, errBuf, errBufSize)) {
        return false;
    }
    if (waitEvent2 && waitValue2 > 0 && !ane_coreml_validate_shared_event(waitEvent2, false, true, errBuf, errBufSize)) {
        return false;
    }

    @autoreleasepool {
        void *inObj = (k->currentIdx == 0) ? k->objAPtr : k->objBPtr;
        void *outObj = (k->currentIdx == 0) ? k->objBPtr : k->objAPtr;
        void *cmdObj = ane_internal_active_cmd_obj(k);
        void *extInObj = ane_internal_active_ext_in_obj(k);

        SPCoreMLModelHandle *mh = (__bridge SPCoreMLModelHandle *)k->modelPtr;
        auto surf_id_of = [](void *p) -> uint64_t {
            return p ? ((__bridge SPCoreMLSurfaceHandle *)p).surfaceId : 0ULL;
        };
        const SPCoreMLCachedReqKey key = {
            surf_id_of(inObj), surf_id_of(cmdObj), surf_id_of(extInObj),
            surf_id_of(outObj), surf_id_of(k->objAuxOutPtr)
        };
        SPCoreMLRequestHandle *req = nil;
        {
            std::lock_guard<std::mutex> lk(mh->reqCacheMtx);
            for (const auto &entry : mh->reqCache) {
                if (entry.key == key) {
                    req = entry.req;
                    break;
                }
            }
        }
        if (!req) {
            void *rawReq = ane_coreml_build_sync_request_for_model(
                k->modelPtr, inObj, cmdObj, extInObj, outObj, k->objAuxOutPtr);
            if (!rawReq) {
                if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to build CoreML ANE async request");
                return false;
            }
            req = (__bridge_transfer SPCoreMLRequestHandle *)rawReq;
            std::lock_guard<std::mutex> lk(mh->reqCacheMtx);
            constexpr size_t kMaxCachedReqs = 24;
            if (mh->reqCache.size() >= kMaxCachedReqs) {
                mh->reqCache.erase(mh->reqCache.begin());
            }
            mh->reqCache.push_back({key, req});
        }

        id<MTLSharedEvent> sigEv = signalEvent ? (__bridge id<MTLSharedEvent>)signalEvent : nil;
        SPCoreMLAsyncJob *job = [[SPCoreMLAsyncJob alloc] init];
        job.request = req;
        job.signalEvent = sigEv;
        job.signalValue = signalValue;
        job.waitEvent1 = (waitEvent1 && waitValue1 > 0) ? (__bridge id<MTLSharedEvent>)waitEvent1 : nil;
        job.waitValue1 = waitValue1;
        job.waitEvent2 = (waitEvent2 && waitValue2 > 0) ? (__bridge id<MTLSharedEvent>)waitEvent2 : nil;
        job.waitValue2 = waitValue2;

        k->currentIdx ^= 1;

        SPCoreMLLane *lane = lane_for_signal_event(sigEv);
        [lane enqueueJob:job];
        return true;
    }
}

static const ANEBackendOps g_coreMLANEBackend = {
    "coreml_ane_ios",
    ane_coreml_init_backend,
    ane_coreml_query_hw,
    ane_coreml_compile_load,
    ane_coreml_unload_destroy,
    ane_coreml_wrap_surface_fallback,
    ane_coreml_release_surface,
    ane_coreml_build_sync_request_unsupported,
    ane_coreml_map_request,
    ane_coreml_unmap_request,
    ane_coreml_release_request,
    ane_coreml_eval_sync,
    ane_coreml_eval_async_hw_sync,
    ane_coreml_create_surface_for_slot,
    ane_coreml_wrap_surface_for_slot,
    ane_coreml_build_sync_request_for_model,
    ane_coreml_validate_shared_event,
};

const ANEBackendOps *ane_get_coreml_backend(void) {
    return &g_coreMLANEBackend;
}
