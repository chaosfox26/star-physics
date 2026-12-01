#pragma once
#import "physics_mil_compiler.h"
#import <Foundation/Foundation.h>
#import <vector>
#import <algorithm>
#import <initializer_list>
#import <math.h>
#import <stdlib.h>
#import <stdio.h>
#import <string.h>

static const char *const MIL_HEADER =
    "program(1.3)\n"
    "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n"
    "{\n";

static inline uint8_t *pack_multi_fp16_chunks(const std::vector<std::vector<float>> &chunks, std::vector<uint64_t> &outOffsets, size_t *outBytes) {
    outOffsets.clear();
    outOffsets.reserve(chunks.size());
    size_t cur = 64;
    for (const auto &v : chunks) {
        if (v.size() > (SIZE_MAX - 256) / sizeof(uint16_t)) {
            if (outBytes) *outBytes = 0;
            return NULL;
        }
        cur = (cur + 63) & ~(size_t)63;
        outOffsets.push_back((uint64_t)cur);
        size_t chunkNeed = 64 + v.size() * sizeof(uint16_t);
        if (cur > SIZE_MAX - chunkNeed - 64) {
            if (outBytes) *outBytes = 0;
            return NULL;
        }
        cur += chunkNeed;
    }
    cur = (cur + 63) & ~(size_t)63;
    uint8_t *buf = (uint8_t *)calloc(1, cur);
    if (!buf) {
        if (outBytes) *outBytes = 0;
        return NULL;
    }
    uint32_t hdrVer = 1, hdrType = 2;
    memcpy(buf + 0, &hdrVer, sizeof(hdrVer));
    memcpy(buf + 4, &hdrType, sizeof(hdrType));
    for (size_t c = 0; c < chunks.size(); c++) {
        size_t off = (size_t)outOffsets[c];
        size_t dataBytes = chunks[c].size() * sizeof(uint16_t);
        uint32_t magic = 0xDEADBEEF;
        uint32_t dtype = 2;
        uint64_t uDataBytes = (uint64_t)dataBytes;
        uint64_t uDataOff = (uint64_t)(off + 64);
        memcpy(buf + off + 0, &magic, sizeof(magic));
        memcpy(buf + off + 4, &dtype, sizeof(dtype));
        memcpy(buf + off + 8, &uDataBytes, sizeof(uDataBytes));
        memcpy(buf + off + 16, &uDataOff, sizeof(uDataOff));
        uint8_t *dst = buf + off + 64;
        for (size_t i = 0; i < chunks[c].size(); i++) {
            float v = chunks[c][i];
            if (!isfinite(v)) v = 0.0f;
            else if (v > 65504.0f) v = 65504.0f;
            else if (v < -65504.0f) v = -65504.0f;
            __fp16 h = (__fp16)v;
            memcpy(dst + i * 2, &h, 2);
        }
    }
    if (outBytes) *outBytes = cur;
    return buf;
}

static inline int mil_align32_bounded(int n, int maxN) {
    if (n <= 0 || n > maxN) return 0;
    int aligned = ((n + 31) / 32) * 32;
    if (aligned < 32) aligned = 32;
    return aligned;
}

static inline bool mil_all_finite(std::initializer_list<float> vals) {
    for (float v : vals) {
        if (!isfinite(v)) return false;
    }
    return true;
}

static inline uint8_t *mil_pack_chunks_checked(
    const std::vector<std::vector<float>> &chunks,
    std::vector<uint64_t> &outOffsets,
    size_t *outBytes,
    char *errBuf,
    size_t errBufSize
) {
    uint8_t *buf = pack_multi_fp16_chunks(chunks, outOffsets, outBytes);
    if (!buf || outOffsets.size() != chunks.size()) {
        free(buf);
        outOffsets.clear();
        if (outBytes) *outBytes = 0;
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to allocate packed FP16 weight blob");
        return NULL;
    }
    return buf;
}

static inline uint8_t *mil_make_blob_checked(
    const float *vals,
    size_t count,
    size_t *outBytes,
    char *errBuf,
    size_t errBufSize
) {
    uint8_t *buf = ane_make_fp16_blob(vals, count, outBytes);
    if (!buf) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Failed to allocate FP16 weight blob");
        return NULL;
    }
    return buf;
}

struct MilSSA {
    NSMutableString *s;
    int id = 0;
    explicit MilSSA(NSMutableString *out) : s(out) {}
    NSString *fresh(const char *pfx = "t") { return [NSString stringWithFormat:@"%s_%d", pfx, id++]; }
    NSString *bin(const char *op, const char *shp, NSString *a, NSString *b) {
        NSString *v = fresh(op);
        [s appendFormat:@"        tensor<fp16, %s> %@ = %s(x = %@, y = %@)[name = string(\"%@\")];\n", shp, v, op, a, b, v];
        return v;
    }
    NSString *un(const char *op, const char *shp, NSString *a) {
        NSString *v = fresh(op);
        [s appendFormat:@"        tensor<fp16, %s> %@ = %s(x = %@)[name = string(\"%@\")];\n", shp, v, op, a, v];
        return v;
    }
    NSString *clip(const char *shp, NSString *a, const char *lo, const char *hi) {
        NSString *v = fresh("cl");
        [s appendFormat:@"        tensor<fp16, %s> %@ = clip(alpha = %s, beta = %s, x = %@)[name = string(\"%@\")];\n", shp, v, lo, hi, a, v];
        return v;
    }
    NSString *rsum(const char *shp, NSString *a, const char *ax) {
        NSString *v = fresh("rs");
        [s appendFormat:@"        tensor<fp16, %s> %@ = reduce_sum(axes = %s, keep_dims = tru, x = %@)[name = string(\"%@\")];\n", shp, v, ax, a, v];
        return v;
    }
    NSString *rmean(const char *shp, NSString *a, const char *ax) {
        NSString *v = fresh("rm");
        [s appendFormat:@"        tensor<fp16, %s> %@ = reduce_mean(axes = %s, keep_dims = tru, x = %@)[name = string(\"%@\")];\n", shp, v, ax, a, v];
        return v;
    }
    NSString *rmin(const char *shp, NSString *a, const char *ax) {
        NSString *v = fresh("rmn");
        [s appendFormat:@"        tensor<fp16, %s> %@ = reduce_min(axes = %s, keep_dims = tru, x = %@)[name = string(\"%@\")];\n", shp, v, ax, a, v];
        return v;
    }
    NSString *rmax(const char *shp, NSString *a, const char *ax) {
        NSString *v = fresh("rmx");
        [s appendFormat:@"        tensor<fp16, %s> %@ = reduce_max(axes = %s, keep_dims = tru, x = %@)[name = string(\"%@\")];\n", shp, v, ax, a, v];
        return v;
    }
    NSString *rsh(const char *shp, NSString *a, const char *shConst) {
        NSString *v = fresh("sh");
        [s appendFormat:@"        tensor<fp16, %s> %@ = reshape(shape = %s, x = %@)[name = string(\"%@\")];\n", shp, v, shConst, a, v];
        return v;
    }
    NSString *cmp(const char *op, const char *shp, NSString *a, NSString *b) {
        NSString *v = fresh("cm");
        [s appendFormat:@"        tensor<bool, %s> %@ = %s(x = %@, y = %@)[name = string(\"%@\")];\n", shp, v, op, a, b, v];
        return v;
    }
    NSString *sel(const char *shp, NSString *tVal, NSString *fVal, NSString *cond) {
        NSString *v = fresh("sl");
        [s appendFormat:@"        tensor<fp16, %s> %@ = select(a = %@, b = %@, cond = %@)[name = string(\"%@\")];\n", shp, v, tVal, fVal, cond, v];
        return v;
    }
    // ANE ios18 stability helpers: broadcast scalar command slots onto spatial shape shp before
    // clip (avoids dropped [1,1,1,1] clips), and keep tensor LHS on sub/real_div (avoids swap quirk).
    NSString *clip_cmd(const char *shp, NSString *zeroShp, NSString *cmdS0, const char *lo, const char *hi) {
        return clip(shp, bin("add", shp, zeroShp, cmdS0), lo, hi);
    }
    NSString *negate(const char *shp, NSString *x, NSString *negOne) {
        return bin("mul", shp, x, negOne);
    }
    NSString *one_minus(const char *shp, NSString *x, NSString *negOne, NSString *one) {
        return bin("add", shp, bin("mul", shp, x, negOne), one);
    }
    NSString *scalar_div(const char *shp, NSString *scalarNum, NSString *denom, NSString *zero) {
        NSString *numFull = bin("add", shp, bin("mul", shp, denom, zero), scalarNum);
        return bin("real_div", shp, numFull, denom);
    }
    NSString *dt_damp(const char *shp, NSString *dtShp, NSString *dampRate, NSString *negOne, NSString *one, const char *lo, const char *hi) {
        return clip(shp, one_minus(shp, bin("mul", shp, dtShp, dampRate), negOne, one), lo, hi);
    }
};
