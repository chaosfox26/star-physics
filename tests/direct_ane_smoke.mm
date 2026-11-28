#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#import <math.h>
#import <stdint.h>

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

static NSData *makeFP16Blob(const float *vals, size_t count) {
    size_t dataBytes = count * sizeof(uint16_t);
    size_t totalBytes = 128 + dataBytes;
    NSMutableData *buf = [NSMutableData dataWithLength:totalBytes];
    uint8_t *p = (uint8_t *)buf.mutableBytes;
    *(uint32_t *)(p + 0) = 1;
    *(uint32_t *)(p + 4) = 2;
    *(uint32_t *)(p + 64) = 0xDEADBEEF;
    *(uint32_t *)(p + 68) = 2;
    *(uint64_t *)(p + 72) = (uint64_t)dataBytes;
    *(uint64_t *)(p + 80) = 128;
    uint16_t *dst = (uint16_t *)(p + 128);
    for (size_t i = 0; i < count; i++) dst[i] = f32_to_f16(vals[i]);
    return buf;
}

static IOSurfaceRef makeSurface(size_t bytes) {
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

int main() {
    @autoreleasepool {
        void *aneHandle = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        if (!aneHandle) {
            fprintf(stderr, "Failed to load AppleNeuralEngine.framework: %s\n", dlerror());
            return 1;
        }

        Class DevInfo = NSClassFromString(@"_ANEDeviceInfo");
        Class DescCls = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        Class ModelCls = NSClassFromString(@"_ANEInMemoryModel");
        Class ReqCls = NSClassFromString(@"_ANERequest");
        Class SurfCls = NSClassFromString(@"_ANEIOSurfaceObject");

        BOOL hasANE = ((BOOL(*)(id, SEL))objc_msgSend)(DevInfo, @selector(hasANE));
        long numANEs = ((long(*)(id, SEL))objc_msgSend)(DevInfo, @selector(numANEs));
        long numCores = ((long(*)(id, SEL))objc_msgSend)(DevInfo, @selector(numANECores));
        NSString *arch = ((id(*)(id, SEL))objc_msgSend)(DevInfo, @selector(aneArchitectureType));
        NSString *sub = ((id(*)(id, SEL))objc_msgSend)(DevInfo, @selector(aneSubTypeProductVariant));
        printf("=== Direct AppleNeuralEngine Hardware Info ===\n");
        printf("hasANE=%d | numANEs=%ld | numANECores=%ld | arch=%s | variant=%s\n",
               hasANE, numANEs, numCores, arch.UTF8String, sub.UTF8String);

        float damping = 0.995f, c2 = 0.2f;
        float w[2 * 2 * 3 * 3] = {0};
        auto setW = [&](int co, int ci, int y, int x, float v) {
            w[((co * 2 + ci) * 3 + y) * 3 + x] = v;
        };
        setW(0, 0, 0, 1, c2 * damping);
        setW(0, 0, 2, 1, c2 * damping);
        setW(0, 0, 1, 0, c2 * damping);
        setW(0, 0, 1, 2, c2 * damping);
        setW(0, 0, 1, 1, (2.0f - 4.0f * c2) * damping);
        setW(0, 1, 1, 1, -1.0f * damping);
        setW(1, 0, 1, 1, 1.0f);
        NSData *wBlob = makeFP16Blob(w, 36);

        NSMutableString *mil = [NSMutableString string];
        [mil appendString:@"program(1.3)\n"];
        [mil appendString:@"[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n"];
        [mil appendString:@"{\n"];
        [mil appendString:@"    func main<ios18>(tensor<fp16, [1, 2, 256, 256]> x) {\n"];
        [mil appendString:@"        string pt = const()[name = string(\"pt\"), val = string(\"same\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"];
        [mil appendString:@"        tensor<fp16, [2, 2, 3, 3]> W = const()[name = string(\"W\"), val = tensor<fp16, [2, 2, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/wave.bin\"), offset = uint64(64)))];\n"];
        for (int i = 0; i < 8; i++) {
            NSString *inp = (i == 0) ? @"x" : [NSString stringWithFormat:@"s%d", i - 1];
            NSString *out = [NSString stringWithFormat:@"s%d", i];
            [mil appendFormat:@"        tensor<fp16, [1, 2, 256, 256]> %@ = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W, x = %@)[name = string(\"wave_%d\")];\n", out, inp, i];
        }
        [mil appendString:@"    } -> (s7);\n"];
        [mil appendString:@"}\n"];

        NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
        NSDictionary *weightsDict = @{
            @"@model_path/weights/wave.bin": @{@"offset": @0, @"data": wBlob}
        };

        id desc = ((id(*)(id, SEL, id, id, id))objc_msgSend)(
            DescCls, @selector(modelWithMILText:weights:optionsPlist:), milData, weightsDict, nil);
        if (!desc) { printf("Descriptor creation failed!\n"); return 1; }

        id model = ((id(*)(id, SEL, id))objc_msgSend)(
            ModelCls, @selector(inMemoryModelWithDescriptor:), desc);
        if (!model) { printf("Model creation failed!\n"); return 1; }

        NSString *hexId = ((id(*)(id, SEL))objc_msgSend)(model, @selector(hexStringIdentifier));
        NSString *tmpDir = [NSTemporaryDirectory() stringByAppendingPathComponent:hexId];
        NSFileManager *fm = [NSFileManager defaultManager];
        [fm createDirectoryAtPath:[tmpDir stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
        [milData writeToFile:[tmpDir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        [wBlob writeToFile:[tmpDir stringByAppendingPathComponent:@"weights/wave.bin"] atomically:YES];

        NSError *err = nil;
        BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            model, @selector(compileWithQoS:options:error:), 21, @{}, &err);
        if (!ok) {
            printf("DIRECT ANE COMPILE FAILED: %s\n", err.description.UTF8String);
            return 1;
        }
        printf("DIRECT ANE COMPILE SUCCEEDED! (Compiled straight to H18G ANE silicon!)\n");

        ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            model, @selector(loadWithQoS:options:error:), 21, @{}, &err);
        if (!ok) {
            printf("DIRECT ANE LOAD FAILED: %s\n", err.description.UTF8String);
            return 1;
        }
        printf("DIRECT ANE LOAD SUCCEEDED!\n");

        size_t nElems = 2 * 256 * 256;
        size_t nBytes = nElems * sizeof(uint16_t);
        IOSurfaceRef inSurf = makeSurface(nBytes);
        IOSurfaceRef outSurf = makeSurface(nBytes);

        IOSurfaceLock(inSurf, 0, NULL);
        uint16_t *inPtr = (uint16_t *)IOSurfaceGetBaseAddress(inSurf);
        memset(inPtr, 0, nBytes);
        for (int dy = -2; dy <= 2; dy++) {
            for (int dx = -2; dx <= 2; dx++) {
                float v = expf(-(dx*dx + dy*dy) / 2.0f);
                uint16_t h = f32_to_f16(v);
                inPtr[(0 * 256 + (128 + dy)) * 256 + (128 + dx)] = h;
                inPtr[(1 * 256 + (128 + dy)) * 256 + (128 + dx)] = h;
            }
        }
        IOSurfaceUnlock(inSurf, 0, NULL);

        id inObj = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(SurfCls, @selector(objectWithIOSurface:), inSurf);
        id outObj = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(SurfCls, @selector(objectWithIOSurface:), outSurf);
        id req = ((id(*)(id, SEL, id, id, id, id, id, id))objc_msgSend)(
            ReqCls, @selector(requestWithInputs:inputIndices:outputs:outputIndices:perfStats:procedureIndex:),
            @[inObj], @[@0], @[outObj], @[@0], nil, @0);

        for (int i = 0; i < 10; i++) {
            ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
                model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, req, &err);
            if (!ok) { printf("EVAL FAILED: %s\n", err.description.UTF8String); return 1; }
        }

        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        uint64_t t0 = mach_absolute_time();
        int iters = 200;
        for (int i = 0; i < iters; i++) {
            ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
                model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, req, &err);
        }
        uint64_t t1 = mach_absolute_time();
        double avgUs = (double)(t1 - t0) * tb.numer / tb.denom / 1000.0 / iters;

        IOSurfaceLock(outSurf, kIOSurfaceLockReadOnly, NULL);
        uint16_t *outPtr = (uint16_t *)IOSurfaceGetBaseAddress(outSurf);
        float c0 = f16_to_f32(outPtr[128 * 256 + 128]);
        float r4 = f16_to_f32(outPtr[128 * 256 + 132]);
        float r10 = f16_to_f32(outPtr[128 * 256 + 138]);
        IOSurfaceUnlock(outSurf, kIOSurfaceLockReadOnly, NULL);

        printf("DIRECT ANE 2D Wave (8 fused steps, 256x256): %.1f microseconds/call (%.3f ms) = %.0f calls/sec!\n",
               avgUs, avgUs / 1000.0, 1e6 / avgUs);
        printf("  Ripple check after 8 steps: center=%+.4f | r=4px:%+.4f | r=10px:%+.4f\n", c0, r4, r10);

        ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(model, @selector(unloadWithQoS:error:), 21, &err);
        [fm removeItemAtPath:tmpDir error:nil];
        CFRelease(inSurf);
        CFRelease(outSurf);
        return 0;
    }
}
