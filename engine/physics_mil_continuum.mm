#import "physics_mil_common.h"

ANEKernel *physics_compile_double_fp16_stack_3d(int numBodies, int xpbdIters, float dt, float halfArena, float floorY, float gravity, float airDamp, char *errBuf, size_t errBufSize) {
    if (numBodies <= 0 || !mil_all_finite({dt, halfArena, floorY, gravity, airDamp}) || dt <= 0.0f || halfArena <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid double-FP16 stack parameters");
        return NULL;
    }
    @autoreleasepool {
        int N = mil_align32_bounded(numBodies, 2048);
        if (N == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Double-FP16 stack body count out of range");
            return NULL;
        }
        int iters = std::max(1, std::min(6, xpbdIters));

        std::vector<float> notSelf((size_t)N * N, 1.0f);
        for (int i = 0; i < N; i++) notSelf[(size_t)i * N + i] = 0.0f;
        size_t blobBytes = 0;
        uint8_t *blob = mil_make_blob_checked(notSelf.data(), (size_t)N * N, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/not_self.bin", blob, blobBytes};

        char S1[40], SC[40], SNN[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SC, sizeof(SC), "[1, %d, 1, 1]", N);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 14, 1, %d]> s_in) {\n", N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        tensor<int32, [1]> redAx = const()[name = string(\"redAx\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shC = const()[name = string(\"shC\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        for (int c = 0; c < 14; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

        [mil appendFormat:@"        tensor<fp16, %s> m_ns = const()[name = string(\"m_ns\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/not_self.bin\"), offset = uint64(64)))];\n", SNN, SNN];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.8f]]]])];\n", nm, nm, v];
        };
        float safeDt = fmaxf(dt, 1e-4f);
        addC("c_invdt", 1.0f / safeDt);
        addC("c_dt256", safeDt * 256.0f);
        float maxCoord = fmaxf(fabsf(halfArena), fabsf(floorY));
        float carryQ = 1.0f;
        while (carryQ < 128.0f && maxCoord >= 8.0f * carryQ) carryQ *= 2.0f;
        addC("c_s256", 256.0f);
        addC("c_inv256", 0.00390625f);
        addC("c_invq", 1.0f / carryQ);
        addC("c_sq", carryQ);
        addC("c_hstep", carryQ * 0.00390625f);
        addC("c_ngdt", -gravity * safeDt);
        addC("c_flr", floorY);
        addC("c_half", halfArena);
        addC("c_nhalf", -halfArena);
        addC("c_adamp", airDamp);
        addC("c_zero", 0.0f);
        addC("c_one", 1.0f);
        addC("c_neg1", -1.0f);
        addC("c_eps", 0.0005f);
        addC("c_200", 200.0f);
        addC("c_latr", 0.55f);
        addC("c_sup", 1.0f);
        addC("c_slp", 0.015f);
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-20.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(20.0)];\n"];

        const char *cNames[14] = {
            "xhi0","yhi0","zhi0","xlo0","ylo0","zlo0","vx0","vy0","vz0","hx","hy","hz","invm","flg"
        };
        for (int c = 0; c < 14; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = s_in)[name = string(\"s_%s\")];\n", S1, cNames[c], c, cNames[c]];

        MilSSA B(mil);
        NSString *xhiC0 = B.rsh(SC, @"xhi0", "shC"), *yhiC0 = B.rsh(SC, @"yhi0", "shC"), *zhiC0 = B.rsh(SC, @"zhi0", "shC");
        NSString *xloC0 = B.rsh(SC, @"xlo0", "shC"), *yloC0 = B.rsh(SC, @"ylo0", "shC"), *zloC0 = B.rsh(SC, @"zlo0", "shC");
        NSString *vxC = B.rsh(SC, @"vx0", "shC"), *vyC = B.rsh(SC, @"vy0", "shC"), *vzC = B.rsh(SC, @"vz0", "shC");
        NSString *hxC = B.rsh(SC, @"hx", "shC"), *hyC = B.rsh(SC, @"hy", "shC"), *hzC = B.rsh(SC, @"hz", "shC");
        NSString *wC = B.rsh(SC, @"invm", "shC"), *flgC = B.rsh(SC, @"flg", "shC");
        NSString *isDynC = B.clip(SC, B.bin("mul", SC, flgC, @"c_200"), "z_lo", "o_hi");

        NSString *hxSum = B.bin("add", SNN, hxC, @"hx");
        NSString *hySum = B.bin("add", SNN, hyC, @"hy");
        NSString *hzSum = B.bin("add", SNN, hzC, @"hz");
        NSString *wFrac = B.bin("real_div", SNN, wC, B.bin("add", SNN, B.bin("add", SNN, wC, @"invm"), @"c_eps"));
        NSString *flrLim = B.bin("add", SC, @"c_flr", hyC);
        NSString *limHiX = B.bin("sub", SC, @"c_half", hxC);
        NSString *limLoX = B.bin("add", SC, @"c_nhalf", hxC);
        NSString *limHiZ = B.bin("sub", SC, @"c_half", hzC);
        NSString *limLoZ = B.bin("add", SC, @"c_nhalf", hzC);

        auto addDoubleSC = [&](NSString *hi, NSString *lo, NSString *dScaled, NSString **outHi, NSString **outLo) {
            NSString *loSum = B.bin("add", SC, lo, dScaled);
            NSString *cryQ = B.un("floor", SC, B.bin("mul", SC, loSum, @"c_invq"));
            *outHi = B.bin("add", SC, hi, B.bin("mul", SC, cryQ, @"c_hstep"));
            *outLo = B.bin("sub", SC, loSum, B.bin("mul", SC, cryQ, @"c_sq"));
        };

        NSString *vyP = B.bin("add", SC, vyC, B.bin("mul", SC, isDynC, @"c_ngdt"));
        NSString *pxhi = nil, *pxlo = nil, *pyhi = nil, *pylo = nil, *pzhi = nil, *pzlo = nil;
        addDoubleSC(xhiC0, xloC0, B.bin("mul", SC, B.bin("mul", SC, vxC, @"c_dt256"), isDynC), &pxhi, &pxlo);
        addDoubleSC(yhiC0, yloC0, B.bin("mul", SC, B.bin("mul", SC, vyP, @"c_dt256"), isDynC), &pyhi, &pylo);
        addDoubleSC(zhiC0, zloC0, B.bin("mul", SC, B.bin("mul", SC, vzC, @"c_dt256"), isDynC), &pzhi, &pzlo);

        for (int it = 0; it < iters; it++) {
            NSString *yExactFlr = B.bin("sub", SC, B.bin("sub", SC, flrLim, pyhi), B.bin("mul", SC, pylo, @"c_inv256"));
            NSString *penFlr = B.bin("mul", SC, B.un("relu", SC, yExactFlr), isDynC);
            addDoubleSC(pyhi, pylo, B.bin("mul", SC, penFlr, @"c_s256"), &pyhi, &pylo);

            NSString *pxhiW = B.rsh(S1, pxhi, "shW"), *pxloW = B.rsh(S1, pxlo, "shW");
            NSString *pyhiW = B.rsh(S1, pyhi, "shW"), *pyloW = B.rsh(S1, pylo, "shW");
            NSString *pzhiW = B.rsh(S1, pzhi, "shW"), *pzloW = B.rsh(S1, pzlo, "shW");

            NSString *dx = B.bin("add", SNN, B.bin("sub", SNN, pxhi, pxhiW), B.bin("mul", SNN, B.bin("sub", SNN, pxlo, pxloW), @"c_inv256"));
            NSString *dy = B.bin("add", SNN, B.bin("sub", SNN, pyhi, pyhiW), B.bin("mul", SNN, B.bin("sub", SNN, pylo, pyloW), @"c_inv256"));
            NSString *dz = B.bin("add", SNN, B.bin("sub", SNN, pzhi, pzhiW), B.bin("mul", SNN, B.bin("sub", SNN, pzlo, pzloW), @"c_inv256"));

            NSString *ox = B.un("relu", SNN, B.bin("sub", SNN, hxSum, B.un("abs", SNN, dx)));
            NSString *oy = B.un("relu", SNN, B.bin("sub", SNN, hySum, B.un("abs", SNN, dy)));
            NSString *oz = B.un("relu", SNN, B.bin("sub", SNN, hzSum, B.un("abs", SNN, dz)));

            NSString *gOxy  = B.cmp("logical_and", SNN, B.cmp("greater", SNN, ox, @"c_zero"), B.cmp("greater", SNN, oy, @"c_zero"));
            NSString *gOxyz = B.cmp("logical_and", SNN, gOxy, B.cmp("greater", SNN, oz, @"c_zero"));
            NSString *ovAll = B.bin("mul", SNN, B.sel(SNN, @"c_one", @"c_zero", gOxyz), @"m_ns");

            NSString *cYbest = B.cmp("logical_and", SNN, B.cmp("less_equal", SNN, oy, ox), B.cmp("less_equal", SNN, oy, oz));
            NSString *cXleZ  = B.cmp("less_equal", SNN, ox, oz);

            NSString *mY    = B.sel(SNN, @"c_one", @"c_zero", cYbest);
            NSString *notY  = B.bin("sub", SNN, @"c_one", mY);
            NSString *mXraw = B.sel(SNN, @"c_one", @"c_zero", cXleZ);
            NSString *mX    = B.bin("mul", SNN, notY, mXraw);
            NSString *mZ    = B.bin("mul", SNN, notY, B.bin("sub", SNN, @"c_one", mXraw));

            NSString *sDx     = B.sel(SNN, @"c_one", B.sel(SNN, @"c_neg1", @"c_zero", B.cmp("less", SNN, dx, @"c_zero")), B.cmp("greater", SNN, dx, @"c_zero"));
            NSString *isAbove = B.sel(SNN, @"c_sup", @"c_zero", B.cmp("greater_equal", SNN, dy, @"c_zero"));
            NSString *sDz     = B.sel(SNN, @"c_one", B.sel(SNN, @"c_neg1", @"c_zero", B.cmp("less", SNN, dz, @"c_zero")), B.cmp("greater", SNN, dz, @"c_zero"));

            NSString *corX = B.rsum(SC, B.bin("mul", SNN, B.bin("mul", SNN, B.bin("mul", SNN, B.bin("mul", SNN, ovAll, mX), sDx), B.bin("mul", SNN, ox, wFrac)), @"c_latr"), "redAx");
            NSString *corYMat = B.bin("mul", SNN, B.bin("mul", SNN, B.bin("mul", SNN, ovAll, mY), oy), isAbove);
            NSString *corY = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = reduce_max(axes = redAx, keep_dims = tru, x = %@)[name = string(\"%@\")];\n", SC, corY, corYMat, corY];
            NSString *corZ = B.rsum(SC, B.bin("mul", SNN, B.bin("mul", SNN, B.bin("mul", SNN, B.bin("mul", SNN, ovAll, mZ), sDz), B.bin("mul", SNN, oz, wFrac)), @"c_latr"), "redAx");

            addDoubleSC(pxhi, pxlo, B.bin("mul", SC, B.bin("mul", SC, corX, isDynC), @"c_s256"), &pxhi, &pxlo);
            addDoubleSC(pyhi, pylo, B.bin("mul", SC, B.bin("mul", SC, corY, isDynC), @"c_s256"), &pyhi, &pylo);
            addDoubleSC(pzhi, pzlo, B.bin("mul", SC, B.bin("mul", SC, corZ, isDynC), @"c_s256"), &pzhi, &pzlo);

            NSString *wx = B.bin("sub", SC, B.un("relu", SC, B.bin("sub", SC, limLoX, pxhi)), B.un("relu", SC, B.bin("sub", SC, pxhi, limHiX)));
            NSString *wz = B.bin("sub", SC, B.un("relu", SC, B.bin("sub", SC, limLoZ, pzhi)), B.un("relu", SC, B.bin("sub", SC, pzhi, limHiZ)));
            addDoubleSC(pxhi, pxlo, B.bin("mul", SC, B.bin("mul", SC, wx, isDynC), @"c_s256"), &pxhi, &pxlo);
            addDoubleSC(pzhi, pzlo, B.bin("mul", SC, B.bin("mul", SC, wz, isDynC), @"c_s256"), &pzhi, &pzlo);
        }

        NSString *yExactFlrEnd = B.bin("sub", SC, B.bin("sub", SC, flrLim, pyhi), B.bin("mul", SC, pylo, @"c_inv256"));
        NSString *penFlrEnd = B.bin("mul", SC, B.un("relu", SC, yExactFlrEnd), isDynC);
        addDoubleSC(pyhi, pylo, B.bin("mul", SC, penFlrEnd, @"c_s256"), &pyhi, &pylo);

        NSString *dpxTot = B.bin("add", SC, B.bin("sub", SC, pxhi, xhiC0), B.bin("mul", SC, B.bin("sub", SC, pxlo, xloC0), @"c_inv256"));
        NSString *dpyTot = B.bin("add", SC, B.bin("sub", SC, pyhi, yhiC0), B.bin("mul", SC, B.bin("sub", SC, pylo, yloC0), @"c_inv256"));
        NSString *dpzTot = B.bin("add", SC, B.bin("sub", SC, pzhi, zhiC0), B.bin("mul", SC, B.bin("sub", SC, pzlo, zloC0), @"c_inv256"));

        NSString *vxRaw = B.clip(SC, B.bin("mul", SC, B.bin("mul", SC, dpxTot, @"c_invdt"), @"c_adamp"), "v_lo", "v_hi");
        NSString *vyRaw = B.clip(SC, B.bin("mul", SC, B.bin("mul", SC, dpyTot, @"c_invdt"), @"c_adamp"), "v_lo", "v_hi");
        NSString *vzRaw = B.clip(SC, B.bin("mul", SC, B.bin("mul", SC, dpzTot, @"c_invdt"), @"c_adamp"), "v_lo", "v_hi");

        NSString *v2 = B.bin("add", SC, B.bin("add", SC, B.bin("mul", SC, vxRaw, vxRaw), B.bin("mul", SC, vyRaw, vyRaw)), B.bin("mul", SC, vzRaw, vzRaw));
        NSString *awake = B.clip(SC, B.bin("mul", SC, B.un("relu", SC, B.bin("sub", SC, v2, @"c_slp")), @"c_200"), "z_lo", "o_hi");
        NSString *vKeep = B.bin("mul", SC, isDynC, awake);

        NSString *vx1 = B.clip(SC, B.bin("mul", SC, vxRaw, vKeep), "v_lo", "v_hi");
        NSString *vy1 = B.clip(SC, B.bin("mul", SC, vyRaw, vKeep), "v_lo", "v_hi");
        NSString *vz1 = B.clip(SC, B.bin("mul", SC, vzRaw, vKeep), "v_lo", "v_hi");

        NSString *oXhi = B.rsh(S1, pxhi, "shW"), *oYhi = B.rsh(S1, pyhi, "shW"), *oZhi = B.rsh(S1, pzhi, "shW");
        NSString *oXlo = B.rsh(S1, pxlo, "shW"), *oYlo = B.rsh(S1, pylo, "shW"), *oZlo = B.rsh(S1, pzlo, "shW");
        NSString *oVx  = B.rsh(S1, vx1,  "shW"), *oVy  = B.rsh(S1, vy1,  "shW"), *oVz  = B.rsh(S1, vz1,  "shW");

        [mil appendFormat:@"        tensor<fp16, [1, 14, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, %@, %@, %@, hx, hy, hz, invm, flg))[name = string(\"out_cat\")];\n",
         N, oXhi, oYhi, oZhi, oXlo, oYlo, oZlo, oVx, oVy, oVz];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *res = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)14 * N, errBuf, errBufSize);
        free(blob);
        return res;
    }
}

ANEKernel *physics_compile_bitonic_broadphase_3d(int numBodies, int windowRadius, float dt, float halfWorld, float floorY, float gravity, float kCol, float colDamp, float kWall, float airDamp, char *errBuf, size_t errBufSize) {
    if (numBodies <= 0 || numBodies > 256) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "bitonic_broadphase_3d supports 1..256 bodies");
        return NULL;
    }
    if (!mil_all_finite({dt, halfWorld, floorY, gravity, kCol, colDamp, kWall, airDamp}) || dt <= 0.0f || halfWorld <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "bitonic_broadphase_3d requires finite parameters with dt > 0 and halfWorld > 0");
        return NULL;
    }
    @autoreleasepool {
        int N = 64;
        while (N < numBodies && N < 256) N <<= 1;
        int W = std::max(4, std::min(24, windowRadius));
        halfWorld = fmaxf(halfWorld, 0.25f);
        const int C = 10;
        const int KWin = 2 * W;

        std::vector<float> dirMasks;
        int numStages = 0;
        for (int k = 2; k <= N; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = 0; i < N; i++) {
                    bool asc = ((i & k) == 0);
                    bool lo  = ((i & j) == 0);
                    dirMasks.push_back((asc == lo) ? 1.0f : -1.0f);
                }
                numStages++;
            }
        }
        size_t blobBytes = 0;
        uint8_t *blob = mil_make_blob_checked(dirMasks.data(), dirMasks.size(), &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/bitonic_bp.bin", blob, blobBytes};

        char S1[40], SW2[40], SPAD[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SW2, sizeof(SW2), "[1, %d, 1, %d]", KWin, N);
        snprintf(SPAD, sizeof(SPAD), "[1, 1, 1, %d]", N + 2 * W);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, %d, 1, %d]> s_in) {\n", C, N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        int32 ax3 = const()[name = string(\"ax3\"), val = int32(3)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        tensor<int32, [1]> redAx1 = const()[name = string(\"redAx1\"), val = tensor<int32, [1]>([1])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> sz9 = const()[name = string(\"sz9\"), val = tensor<int32, [4]>([1, 9, 1, %d])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> shFlat = const()[name = string(\"shFlat\"), val = tensor<int32, [4]>([1, %d, 1, %d])];\n", C, N];
        for (int c = 0; c < C; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

        for (int d = 1; d < N; d <<= 1) {
            int g = N / (2 * d);
            [mil appendFormat:@"        tensor<int32, [4]> sh_%d = const()[name = string(\"sh_%d\"), val = tensor<int32, [4]>([1, %d, %d, %d])];\n", d, d, C, g, 2 * d];
            [mil appendFormat:@"        tensor<int32, [4]> sb0_%d = const()[name = string(\"sb0_%d\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n", d, d];
            [mil appendFormat:@"        tensor<int32, [4]> sb1_%d = const()[name = string(\"sb1_%d\"), val = tensor<int32, [4]>([0, 0, 0, %d])];\n", d, d, d];
            [mil appendFormat:@"        tensor<int32, [4]> ssz_%d = const()[name = string(\"ssz_%d\"), val = tensor<int32, [4]>([1, %d, %d, %d])];\n", d, d, C, g, d];
        }

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> all_dirs = const()[name = string(\"all_dirs\"), val = tensor<fp16, [1, %d, 1, %d]>(BLOBFILE(path = string(\"@model_path/weights/bitonic_bp.bin\"), offset = uint64(64)))];\n",
         numStages, N, numStages, N];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        float invCell = 16.0f / (2.0f * halfWorld);
        addC("c_hw", halfWorld); addC("c_nhw", -halfWorld); addC("c_ic", invCell);
        addC("c_q25", 0.25f); addC("c_4", 4.0f); addC("c_16", 16.0f); addC("c_64", 64.0f);
        addC("c_1024", 1024.0f); addC("c_one", 1.0f); addC("c_zero", 0.0f);
        addC("c_40", 40.0f); addC("c_200", 200.0f); addC("c_dt", dt); addC("c_ngdt", -gravity * dt);
        addC("c_kcd", kCol * dt); addC("c_cdd", -colDamp * dt); addC("c_kwd", kWall * dt);
        addC("c_flr", floorY); addC("c_adamp", airDamp);
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 g_hi = const()[name = string(\"g_hi\"), val = fp16(15.0)];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-24.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(24.0)];\n"];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> padZero = const()[name = string(\"padZero\"), val = tensor<fp16, [1, 1, 1, %d]>([[[[", W, W];
        for (int i = 0; i < W; i++) [mil appendFormat:@"%s0.0", i ? "," : ""];
        [mil appendString:@"]]]])];\n"];

        [mil appendFormat:@"        tensor<fp16, [1, 9, 1, %d]> head9 = slice_by_size(begin = b0, size = sz9, x = s_in)[name = string(\"head9\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, %s> in_x = slice_by_size(begin = b0, size = sz1, x = s_in)[name = string(\"in_x\")];\n", S1];
        [mil appendFormat:@"        tensor<fp16, %s> in_z = slice_by_size(begin = b2, size = sz1, x = s_in)[name = string(\"in_z\")];\n", S1];
        [mil appendFormat:@"        tensor<fp16, %s> in_r = slice_by_size(begin = b6, size = sz1, x = s_in)[name = string(\"in_r\")];\n", S1];

        MilSSA B(mil);
        auto computeMorton = [&](NSString *xT, NSString *zT, NSString *rT) -> NSString * {
            NSString *gx = B.clip(S1, B.un("floor", S1, B.bin("mul", S1, B.bin("add", S1, xT, @"c_hw"), @"c_ic")), "z_lo", "g_hi");
            NSString *gz = B.clip(S1, B.un("floor", S1, B.bin("mul", S1, B.bin("add", S1, zT, @"c_hw"), @"c_ic")), "z_lo", "g_hi");
            NSString *qx = B.un("floor", S1, B.bin("mul", S1, gx, @"c_q25"));
            NSString *rx = B.bin("sub", S1, gx, B.bin("mul", S1, qx, @"c_4"));
            NSString *qz = B.un("floor", S1, B.bin("mul", S1, gz, @"c_q25"));
            NSString *rz = B.bin("sub", S1, gz, B.bin("mul", S1, qz, @"c_4"));
            NSString *mk = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, qx, @"c_64"), B.bin("mul", S1, qz, @"c_16")), B.bin("add", S1, B.bin("mul", S1, rx, @"c_4"), rz));
            NSString *act = B.clip(S1, B.bin("mul", S1, rT, @"c_200"), "z_lo", "o_hi");
            NSString *inact = B.bin("sub", S1, @"c_one", act);
            return B.bin("add", S1, B.bin("mul", S1, mk, act), B.bin("mul", S1, @"c_1024", inact));
        };

        NSString *initKey = computeMorton(@"in_x", @"in_z", @"in_r");
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> sort0 = concat(axis = ax1, interleave = fls, values = (head9, %@))[name = string(\"sort0\")];\n", C, N, initKey];

        NSString *cur = @"sort0";
        int st = 0;
        for (int k = 2; k <= N; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                int g = N / (2 * j);
                [mil appendFormat:@"        tensor<int32, [4]> bd_%d = const()[name = string(\"bd_%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", st, st, st];
                [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dm_%d = slice_by_size(begin = bd_%d, size = sz1, x = all_dirs)[name = string(\"dm_%d\")];\n", N, st, st, st];
                [mil appendFormat:@"        tensor<fp16, [1, %d, %d, %d]> rs_%d = reshape(shape = sh_%d, x = %@)[name = string(\"rs_%d\")];\n", C, g, 2 * j, st, j, cur, st];
                [mil appendFormat:@"        tensor<fp16, [1, %d, %d, %d]> h0_%d = slice_by_size(begin = sb0_%d, size = ssz_%d, x = rs_%d)[name = string(\"h0_%d\")];\n", C, g, j, st, j, j, st, st];
                [mil appendFormat:@"        tensor<fp16, [1, %d, %d, %d]> h1_%d = slice_by_size(begin = sb1_%d, size = ssz_%d, x = rs_%d)[name = string(\"h1_%d\")];\n", C, g, j, st, j, j, st, st];
                [mil appendFormat:@"        tensor<fp16, [1, %d, %d, %d]> ct_%d = concat(axis = ax3, interleave = fls, values = (h1_%d, h0_%d))[name = string(\"ct_%d\")];\n", C, g, 2 * j, st, st, st, st];
                [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> pt_%d = reshape(shape = shFlat, x = ct_%d)[name = string(\"pt_%d\")];\n", C, N, st, st, st];
                [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> ks_%d = slice_by_size(begin = b9, size = sz1, x = %@)[name = string(\"ks_%d\")];\n", N, st, cur, st];
                [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> kp_%d = slice_by_size(begin = b9, size = sz1, x = pt_%d)[name = string(\"kp_%d\")];\n", N, st, st, st];
                [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> df_%d = sub(x = ks_%d, y = kp_%d)[name = string(\"df_%d\")];\n", N, st, st, st, st];
                [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> sd_%d = mul(x = df_%d, y = dm_%d)[name = string(\"sd_%d\")];\n", N, st, st, st, st];
                [mil appendFormat:@"        tensor<bool, [1, 1, 1, %d]> sw_%d = greater(x = sd_%d, y = c_zero)[name = string(\"sw_%d\")];\n", N, st, st, st];
                [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> nx_%d = select(a = pt_%d, b = %@, cond = sw_%d)[name = string(\"nx_%d\")];\n", C, N, st, st, cur, st, st];
                cur = [NSString stringWithFormat:@"nx_%d", st];
                st++;
            }
        }

        const char *sNames[10] = {"sx","sy","sz","svx","svy","svz","srad","sinvm","sbid","skey"};
        for (int c = 0; c < 10; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = %@)[name = string(\"sl_%s\")];\n", S1, sNames[c], c, cur, sNames[c]];

        for (int wi = 0; wi < KWin; wi++) {
            int off = (wi < W) ? (wi - W) : (wi - W + 1);
            [mil appendFormat:@"        tensor<int32, [4]> wb_%d = const()[name = string(\"wb_%d\"), val = tensor<int32, [4]>([0, 0, 0, %d])];\n", wi, wi, W + off];
        }

        auto buildNeighbors = [&](NSString *src, NSString *padT, const char *tag) -> NSString * {
            NSString *padded = [NSString stringWithFormat:@"pad_%s", tag];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax3, interleave = fls, values = (%@, %@, %@))[name = string(\"%@\")];\n",
             SPAD, padded, padT, src, padT, padded];
            NSMutableString *vals = [NSMutableString string];
            for (int wi = 0; wi < KWin; wi++) {
                NSString *sl = [NSString stringWithFormat:@"nb_%s_%d", tag, wi];
                [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = wb_%d, size = sz1, x = %@)[name = string(\"%@\")];\n",
                 S1, sl, wi, padded, sl];
                if (wi > 0) [vals appendString:@", "];
                [vals appendString:sl];
            }
            NSString *cat = [NSString stringWithFormat:@"nb_%s_all", tag];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax1, interleave = fls, values = (%@))[name = string(\"%@\")];\n",
             SW2, cat, vals, cat];
            return cat;
        };

        NSString *sAct = B.clip(S1, B.bin("mul", S1, @"srad", @"c_200"), "z_lo", "o_hi");
        NSString *nbX  = buildNeighbors(@"sx",   @"padZero", "x");
        NSString *nbY  = buildNeighbors(@"sy",   @"padZero", "y");
        NSString *nbZ  = buildNeighbors(@"sz",   @"padZero", "z");
        NSString *nbVx = buildNeighbors(@"svx",  @"padZero", "vx");
        NSString *nbVy = buildNeighbors(@"svy",  @"padZero", "vy");
        NSString *nbVz = buildNeighbors(@"svz",  @"padZero", "vz");
        NSString *nbR  = buildNeighbors(@"srad", @"padZero", "r");
        NSString *nbAct = buildNeighbors(sAct,   @"padZero", "act");
        NSString *pairAct = B.bin("mul", SW2, sAct, nbAct);

        NSString *dx = B.bin("sub", SW2, @"sx", nbX);
        NSString *dy = B.bin("sub", SW2, @"sy", nbY);
        NSString *dz = B.bin("sub", SW2, @"sz", nbZ);
        NSString *d2 = B.bin("add", SW2, B.bin("add", SW2, B.bin("mul", SW2, dx, dx), B.bin("mul", SW2, dy, dy)), B.bin("mul", SW2, dz, dz));
        NSString *rsum = B.bin("add", SW2, @"srad", nbR);
        NSString *ovRaw = B.un("relu", SW2, B.bin("sub", SW2, B.bin("mul", SW2, rsum, rsum), d2));
        NSString *ov = B.bin("mul", SW2, ovRaw, pairAct);
        NSString *touch = B.bin("mul", SW2, B.clip(SW2, B.bin("mul", SW2, ov, @"c_40"), "z_lo", "o_hi"), pairAct);

        NSString *fx_el = B.bin("mul", S1, B.rsum(S1, B.bin("mul", SW2, ov, dx), "redAx1"), @"c_kcd");
        NSString *fy_el = B.bin("mul", S1, B.rsum(S1, B.bin("mul", SW2, ov, dy), "redAx1"), @"c_kcd");
        NSString *fz_el = B.bin("mul", S1, B.rsum(S1, B.bin("mul", SW2, ov, dz), "redAx1"), @"c_kcd");

        NSString *fx_dp = B.bin("mul", S1, B.rsum(S1, B.bin("mul", SW2, touch, B.bin("sub", SW2, @"svx", nbVx)), "redAx1"), @"c_cdd");
        NSString *fy_dp = B.bin("mul", S1, B.rsum(S1, B.bin("mul", SW2, touch, B.bin("sub", SW2, @"svy", nbVy)), "redAx1"), @"c_cdd");
        NSString *fz_dp = B.bin("mul", S1, B.rsum(S1, B.bin("mul", SW2, touch, B.bin("sub", SW2, @"svz", nbVz)), "redAx1"), @"c_cdd");

        NSString *limHi = B.bin("sub", S1, @"c_hw", @"srad");
        NSString *limLo = B.bin("add", S1, @"c_nhw", @"srad");
        NSString *fx_w = B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, limLo, @"sx")), B.un("relu", S1, B.bin("sub", S1, @"sx", limHi))), @"c_kwd");
        NSString *fz_w = B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, limLo, @"sz")), B.un("relu", S1, B.bin("sub", S1, @"sz", limHi))), @"c_kwd");
        NSString *fy_w = B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, B.bin("add", S1, @"c_flr", @"srad"), @"sy")), @"c_kwd");
        NSString *isDyn = B.clip(S1, B.bin("mul", S1, @"sinvm", @"c_200"), "z_lo", "o_hi");

        NSString *dvx = B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, fx_el, fx_dp), fx_w), @"sinvm");
        NSString *dvy = B.bin("add", S1, B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, fy_el, fy_dp), fy_w), @"sinvm"), B.bin("mul", S1, isDyn, @"c_ngdt"));
        NSString *dvz = B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, fz_el, fz_dp), fz_w), @"sinvm");

        NSString *vx1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"svx", dvx), @"c_adamp"), isDyn), "v_lo", "v_hi");
        NSString *vy1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"svy", dvy), @"c_adamp"), isDyn), "v_lo", "v_hi");
        NSString *vz1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"svz", dvz), @"c_adamp"), isDyn), "v_lo", "v_hi");

        NSString *x1 = B.bin("add", S1, @"sx", B.bin("mul", S1, vx1, @"c_dt"));
        NSString *y1 = B.bin("add", S1, @"sy", B.bin("mul", S1, vy1, @"c_dt"));
        NSString *z1 = B.bin("add", S1, @"sz", B.bin("mul", S1, vz1, @"c_dt"));
        NSString *newKey = computeMorton(x1, z1, @"srad");

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, srad, sinvm, sbid, %@))[name = string(\"out_cat\")];\n",
         C, N, x1, y1, z1, vx1, vy1, vz1, newKey];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *res = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)C * N, errBuf, errBufSize);
        free(blob);
        return res;
    }
}

ANEKernel *physics_compile_continuum_25d(int gridSize, int substeps, float dt, float reposeTan, float sandRate, float slurryRate, char *errBuf, size_t errBufSize) {
    if (gridSize <= 0 || !mil_all_finite({dt, reposeTan, sandRate, slurryRate}) || dt <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid 2.5D continuum parameters");
        return NULL;
    }
    @autoreleasepool {
        int S = mil_align32_bounded(gridSize, 2048);
        if (S == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "2.5D continuum grid size out of range");
            return NULL;
        }
        int steps = std::max(1, std::min(6, substeps));
        float dtScale = fminf(fmaxf(dt * 120.0f, 0.25f), 4.0f);

        size_t plane = (size_t)S * (size_t)S;
        std::vector<float> coordBuf((size_t)2 * plane, 0.0f);
        for (int y = 0; y < S; y++) {
            float ny = -1.0f + 2.0f * ((float)y + 0.5f) / (float)S;
            for (int x = 0; x < S; x++) {
                float nx = -1.0f + 2.0f * ((float)x + 0.5f) / (float)S;
                coordBuf[(size_t)y * (size_t)S + (size_t)x] = nx;
                coordBuf[plane + (size_t)y * (size_t)S + (size_t)x] = ny;
            }
        }
        std::vector<float> zColData((size_t)S, 0.0f);
        std::vector<std::vector<float>> chunks = {coordBuf, zColData};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/cont25d.bin", blob, blobBytes};

        char SS[40], SH[40], SV[40], SCOL[40], SROW[40];
        snprintf(SS, sizeof(SS), "[1, 1, %d, %d]", S, S);
        snprintf(SH, sizeof(SH), "[1, 1, %d, %d]", S, S - 1);
        snprintf(SV, sizeof(SV), "[1, 1, %d, %d]", S - 1, S);
        snprintf(SCOL, sizeof(SCOL), "[1, 1, %d, 1]", S);
        snprintf(SROW, sizeof(SROW), "[1, 1, 1, %d]", S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 12, %d, %d]> a_state, tensor<fp16, [1, 1, 1, 32]> b_cmd) {\n", S, S];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        int32 ax2 = const()[name = string(\"ax2\"), val = int32(2)];\n"];
        [mil appendString:@"        int32 ax3 = const()[name = string(\"ax3\"), val = int32(3)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        tensor<int32, [2]> redHW = const()[name = string(\"redHW\"), val = tensor<int32, [2]>([2, 3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> szS = const()[name = string(\"szS\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S, S];
        [mil appendFormat:@"        tensor<int32, [4]> szH = const()[name = string(\"szH\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S, S - 1];
        [mil appendFormat:@"        tensor<int32, [4]> szV = const()[name = string(\"szV\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S - 1, S];
        [mil appendString:@"        tensor<int32, [4]> szc = const()[name = string(\"szc\"), val = tensor<int32, [4]>([1, 1, 1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b00 = const()[name = string(\"b00\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> bx1 = const()[name = string(\"bx1\"), val = tensor<int32, [4]>([0, 0, 0, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> by1 = const()[name = string(\"by1\"), val = tensor<int32, [4]>([0, 0, 1, 0])];\n"];
        for (int c = 0; c < 12; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];
        const int contCmdIdx[5] = {2, 4, 5, 6, 9};
        for (int k = 0; k < 5; k++)
            [mil appendFormat:@"        tensor<int32, [4]> cb%d = const()[name = string(\"cb%d\"), val = tensor<int32, [4]>([0, 0, 0, %d])];\n", contCmdIdx[k], contCmdIdx[k], contCmdIdx[k]];

        [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> gxy = const()[name = string(\"gxy\"), val = tensor<fp16, [1, 2, %d, %d]>(BLOBFILE(path = string(\"@model_path/weights/cont25d.bin\"), offset = uint64(%llu)))];\n",
         S, S, S, S, (unsigned long long)offsets[0]];
        [mil appendFormat:@"        tensor<fp16, %s> zCol = const()[name = string(\"zCol\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/cont25d.bin\"), offset = uint64(%llu)))];\n",
         SCOL, SCOL, (unsigned long long)offsets[1]];
        [mil appendFormat:@"        tensor<fp16, %s> zRow = const()[name = string(\"zRow\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/cont25d.bin\"), offset = uint64(%llu)))];\n",
         SROW, SROW, (unsigned long long)offsets[1]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_rep", fmaxf(reposeTan, 0.0f));
        addC("c_srate", fmaxf(sandRate, 0.0f) * dtScale);
        addC("c_lrate", fmaxf(slurryRate, 0.0f) * dtScale);
        addC("c_wetk", 0.65f);
        addC("c_half", 0.5f);
        addC("c_q24", 0.24f);
        addC("c_one", 1.0f);
        addC("c_zero", 0.0f);
        addC("c_eps", 0.001f);
        addC("c_meps", 0.00025f);
        addC("c_vdec", 0.92f);
        addC("c_vjam", 0.94f);
        addC("c_rimr", 1.35f);
        addC("c_rimw", 0.45f);
        addC("c_ddec", 0.96f);
        addC("c_dkick", 2.5f);
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 r_lo = const()[name = string(\"r_lo\"), val = fp16(0.05)];\n"];
        [mil appendString:@"        fp16 r_hi = const()[name = string(\"r_hi\"), val = fp16(0.80)];\n"];

        const char *cNames[12] = {
            "hbed","sand","slur","qx","qy","wet","visc","rub","vax","vay","dust","fmask"
        };
        for (int c = 0; c < 12; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = szS, x = a_state)[name = string(\"s_%s\")];\n", SS, cNames[c], c, cNames[c]];

        [mil appendFormat:@"        tensor<fp16, %s> gx = slice_by_size(begin = b0, size = szS, x = gxy)[name = string(\"gx\")];\n", SS];
        [mil appendFormat:@"        tensor<fp16, %s> gy = slice_by_size(begin = b1, size = szS, x = gxy)[name = string(\"gy\")];\n", SS];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_ax = slice_by_size(begin = cb2, size = szc, x = b_cmd)[name = string(\"c_ax\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_ay = slice_by_size(begin = cb4, size = szc, x = b_cmd)[name = string(\"c_ay\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_df = slice_by_size(begin = cb5, size = szc, x = b_cmd)[name = string(\"c_df\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_ar = slice_by_size(begin = cb6, size = szc, x = b_cmd)[name = string(\"c_ar\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_oob = slice_by_size(begin = cb9, size = szc, x = b_cmd)[name = string(\"c_oob\")];\n"];

        MilSSA B(mil);
        NSString *sandC = @"sand", *slurC = @"slur", *wetC = @"wet", *viscC = @"visc", *dustC = @"dust";
        NSString *qxC = @"qx", *qyC = @"qy";

        NSString *radCl = B.clip("[1, 1, 1, 1]", @"c_ar", "r_lo", "r_hi");
        NSString *rad2 = B.bin("mul", "[1, 1, 1, 1]", radCl, radCl);
        NSString *adx = B.bin("sub", SS, @"gx", @"c_ax");
        NSString *ady = B.bin("sub", SS, @"gy", @"c_ay");
        NSString *r2 = B.bin("add", SS, B.bin("mul", SS, adx, adx), B.bin("mul", SS, ady, ady));
        NSString *rDist = B.un("sqrt", SS, B.bin("add", SS, r2, @"c_eps"));
        NSString *mIn = B.un("relu", SS, B.bin("sub", SS, @"c_one", B.bin("real_div", SS, r2, rad2)));
        NSString *rimCen = B.bin("mul", "[1, 1, 1, 1]", radCl, @"c_rimr");
        NSString *rimW = B.bin("mul", "[1, 1, 1, 1]", radCl, @"c_rimw");
        NSString *rimD = B.bin("sub", SS, rDist, rimCen);
        NSString *mRim = B.un("relu", SS, B.bin("sub", SS, @"c_one", B.bin("real_div", SS, B.bin("mul", SS, rimD, rimD), B.bin("mul", "[1, 1, 1, 1]", rimW, rimW))));

        NSString *dispWant = B.bin("mul", SS, B.un("relu", "[1, 1, 1, 1]", @"c_df"), mIn);
        NSString *dispCap = B.bin("mul", SS, sandC, @"c_half");
        NSString *disp = B.bin("minimum", SS, dispWant, dispCap);
        NSString *remMass = B.rmean("[1, 1, 1, 1]", disp, "redHW");
        NSString *rimSum = B.bin("add", "[1, 1, 1, 1]", B.rmean("[1, 1, 1, 1]", mRim, "redHW"), @"c_meps");
        NSString *bermAdd = B.bin("mul", SS, mRim, B.bin("real_div", "[1, 1, 1, 1]", remMass, rimSum));
        sandC = B.bin("add", SS, B.bin("sub", SS, sandC, disp), bermAdd);
        dustC = B.bin("add", SS, B.bin("mul", SS, dustC, @"c_ddec"), B.bin("mul", SS, disp, @"c_dkick"));
        viscC = B.clip(SS, B.bin("add", SS, B.bin("mul", SS, viscC, @"c_vdec"), B.bin("mul", SS, mIn, B.un("relu", "[1, 1, 1, 1]", @"c_oob"))), "z_lo", "o_hi");

        auto sliceH = [&](NSString *xT, bool right) -> NSString * {
            NSString *o = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = %s, size = szH, x = %@)[name = string(\"%@\")];\n",
             SH, o, right ? "bx1" : "b00", xT, o];
            return o;
        };
        auto sliceV = [&](NSString *xT, bool down) -> NSString * {
            NSString *o = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = %s, size = szV, x = %@)[name = string(\"%@\")];\n",
             SV, o, down ? "by1" : "b00", xT, o];
            return o;
        };
        auto padFluxH = [&](NSString *fH, bool leftZero) -> NSString * {
            NSString *o = [NSString stringWithFormat:@"v%d", B.id++];
            if (leftZero)
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax3, interleave = fls, values = (zCol, %@))[name = string(\"%@\")];\n", SS, o, fH, o];
            else
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax3, interleave = fls, values = (%@, zCol))[name = string(\"%@\")];\n", SS, o, fH, o];
            return o;
        };
        auto padFluxV = [&](NSString *fV, bool topZero) -> NSString * {
            NSString *o = [NSString stringWithFormat:@"v%d", B.id++];
            if (topZero)
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax2, interleave = fls, values = (zRow, %@))[name = string(\"%@\")];\n", SS, o, fV, o];
            else
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax2, interleave = fls, values = (%@, zRow))[name = string(\"%@\")];\n", SS, o, fV, o];
            return o;
        };

        NSString *baseH = B.bin("add", SS, @"hbed", @"rub");
        for (int st = 0; st < steps; st++) {
            NSString *H = B.bin("add", SS, baseH, sandC);
            NSString *HL = sliceH(H, false), *HR = sliceH(H, true);
            NSString *sL = sliceH(sandC, false), *sR = sliceH(sandC, true);
            NSString *wL = sliceH(wetC, false), *wR = sliceH(wetC, true);
            NSString *thrH = B.bin("mul", SH, @"c_rep", B.bin("add", SH, @"c_one", B.bin("mul", SH, @"c_wetk", B.bin("mul", SH, B.bin("add", SH, wL, wR), @"c_half"))));
            NSString *dH = B.bin("sub", SH, HL, HR);
            NSString *fLR = B.bin("minimum", SH, B.bin("mul", SH, B.un("relu", SH, B.bin("sub", SH, dH, thrH)), @"c_srate"), B.bin("mul", SH, sL, @"c_q24"));
            NSString *fRL = B.bin("minimum", SH, B.bin("mul", SH, B.un("relu", SH, B.bin("sub", SH, B.bin("sub", SH, @"c_zero", dH), thrH)), @"c_srate"), B.bin("mul", SH, sR, @"c_q24"));
            NSString *fE = B.bin("sub", SH, fLR, fRL);
            NSString *divX = B.bin("sub", SS, padFluxH(fE, true), padFluxH(fE, false));

            NSString *HT = sliceV(H, false), *HB = sliceV(H, true);
            NSString *sT = sliceV(sandC, false), *sB = sliceV(sandC, true);
            NSString *wT = sliceV(wetC, false), *wB = sliceV(wetC, true);
            NSString *thrV = B.bin("mul", SV, @"c_rep", B.bin("add", SV, @"c_one", B.bin("mul", SV, @"c_wetk", B.bin("mul", SV, B.bin("add", SV, wT, wB), @"c_half"))));
            NSString *dV = B.bin("sub", SV, HT, HB);
            NSString *fTB = B.bin("minimum", SV, B.bin("mul", SV, B.un("relu", SV, B.bin("sub", SV, dV, thrV)), @"c_srate"), B.bin("mul", SV, sT, @"c_q24"));
            NSString *fBT = B.bin("minimum", SV, B.bin("mul", SV, B.un("relu", SV, B.bin("sub", SV, B.bin("sub", SV, @"c_zero", dV), thrV)), @"c_srate"), B.bin("mul", SV, sB, @"c_q24"));
            NSString *fS = B.bin("sub", SV, fTB, fBT);
            NSString *divY = B.bin("sub", SS, padFluxV(fS, true), padFluxV(fS, false));

            sandC = B.bin("add", SS, sandC, B.bin("add", SS, divX, divY));

            NSString *mob = B.bin("sub", SS, @"c_one", B.bin("mul", SS, viscC, @"c_vjam"));
            NSString *SL = B.bin("add", SS, baseH, B.bin("add", SS, sandC, slurC));
            NSString *sHL = sliceH(SL, false), *sHR = sliceH(SL, true);
            NSString *lL = sliceH(slurC, false), *lR = sliceH(slurC, true);
            NSString *mHL = B.bin("mul", SH, B.bin("add", SH, sliceH(mob, false), sliceH(mob, true)), @"c_half");
            NSString *dlH = B.bin("sub", SH, sHL, sHR);
            NSString *flLR = B.bin("minimum", SH, B.bin("mul", SH, B.bin("mul", SH, B.un("relu", SH, dlH), @"c_lrate"), mHL), B.bin("mul", SH, lL, @"c_q24"));
            NSString *flRL = B.bin("minimum", SH, B.bin("mul", SH, B.bin("mul", SH, B.un("relu", SH, B.bin("sub", SH, @"c_zero", dlH)), @"c_lrate"), mHL), B.bin("mul", SH, lR, @"c_q24"));
            NSString *flE = B.bin("sub", SH, flLR, flRL);
            NSString *divLX = B.bin("sub", SS, padFluxH(flE, true), padFluxH(flE, false));

            NSString *sVT = sliceV(SL, false), *sVB = sliceV(SL, true);
            NSString *lT = sliceV(slurC, false), *lB = sliceV(slurC, true);
            NSString *mVL = B.bin("mul", SV, B.bin("add", SV, sliceV(mob, false), sliceV(mob, true)), @"c_half");
            NSString *dlV = B.bin("sub", SV, sVT, sVB);
            NSString *flTB = B.bin("minimum", SV, B.bin("mul", SV, B.bin("mul", SV, B.un("relu", SV, dlV), @"c_lrate"), mVL), B.bin("mul", SV, lT, @"c_q24"));
            NSString *flBT = B.bin("minimum", SV, B.bin("mul", SV, B.bin("mul", SV, B.un("relu", SV, B.bin("sub", SV, @"c_zero", dlV)), @"c_lrate"), mVL), B.bin("mul", SV, lB, @"c_q24"));
            NSString *flS = B.bin("sub", SV, flTB, flBT);
            NSString *divLY = B.bin("sub", SS, padFluxV(flS, true), padFluxV(flS, false));

            slurC = B.bin("add", SS, slurC, B.bin("add", SS, divLX, divLY));
            qxC = padFluxH(flE, false);
            qyC = padFluxV(flS, false);
        }

        [mil appendFormat:@"        tensor<fp16, [1, 12, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (hbed, %@, %@, %@, %@, %@, %@, rub, vax, vay, %@, %@))[name = string(\"out_cat\")];\n",
         S, S, sandC, slurC, qxC, qyC, wetC, viscC, dustC, mIn];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *res = ane_compile_mil_with_cmd(mil.UTF8String, &wb, 1, (size_t)12 * S * S, 32, errBuf, errBufSize);
        free(blob);
        return res;
    }
}

ANEKernel *physics_compile_material_fracture_3d(int numBodies, int xpbdIters, float dt, float halfArena, float floorY, float gravity, float airDamp, char *errBuf, size_t errBufSize) {
    if (numBodies <= 0 || !mil_all_finite({dt, halfArena, floorY, gravity, airDamp}) || dt <= 0.0f || halfArena <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid material fracture parameters");
        return NULL;
    }
    @autoreleasepool {
        int N = mil_align32_bounded(numBodies, 1024);
        if (N == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Material fracture body count out of range");
            return NULL;
        }
        int iters = std::max(1, std::min(4, xpbdIters));
        int totalC = 12 + 3 * N;

        char S1[40], SC[40], SNN[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SC, sizeof(SC), "[1, %d, 1, 1]", N);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, %d, 1, %d]> s_in) {\n", totalC, N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        tensor<int32, [1]> redAx = const()[name = string(\"redAx\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shC = const()[name = string(\"shC\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> szN = const()[name = string(\"szN\"), val = tensor<int32, [4]>([1, %d, 1, %d])];\n", N, N];
        for (int c = 0; c < 12; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];
        [mil appendFormat:@"        tensor<int32, [4]> bL = const()[name = string(\"bL\"), val = tensor<int32, [4]>([0, 12, 0, 0])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> bK = const()[name = string(\"bK\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", 12 + N];
        [mil appendFormat:@"        tensor<int32, [4]> bB = const()[name = string(\"bB\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", 12 + 2 * N];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        float safeDt = fmaxf(dt, 1e-4f);
        addC("c_dt", safeDt); addC("c_invdt", 1.0f / safeDt); addC("c_ngdt", -gravity * safeDt);
        addC("c_flr", floorY); addC("c_half", halfArena); addC("c_nhalf", -halfArena);
        addC("c_adamp", airDamp); addC("c_zero", 0.0f); addC("c_one", 1.0f); addC("c_neg1", -1.0f);
        addC("c_halfv", 0.5f); addC("c_eps", 0.002f); addC("c_200", 200.0f);
        addC("c_thk", 0.72f); addC("c_plas", 0.35f); addC("c_colr", 0.45f); addC("c_relax", 0.65f);
        addC("c_fric", 0.08f);
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-20.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(20.0)];\n"];
        [mil appendString:@"        fp16 d2_hi = const()[name = string(\"d2_hi\"), val = fp16(60000.0)];\n"];

        const char *cNames[12] = {"x0","y0","z0","vx0","vy0","vz0","rad","invm","dmg","temp","myld","mcmp"};
        for (int c = 0; c < 12; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = s_in)[name = string(\"s_%s\")];\n", S1, cNames[c], c, cNames[c]];
        [mil appendFormat:@"        tensor<fp16, %s> L0 = slice_by_size(begin = bL, size = szN, x = s_in)[name = string(\"s_L\")];\n", SNN];
        [mil appendFormat:@"        tensor<fp16, %s> K0 = slice_by_size(begin = bK, size = szN, x = s_in)[name = string(\"s_K\")];\n", SNN];
        [mil appendFormat:@"        tensor<fp16, %s> B0 = slice_by_size(begin = bB, size = szN, x = s_in)[name = string(\"s_B\")];\n", SNN];

        MilSSA B(mil);
        NSString *x0C = B.rsh(SC, @"x0", "shC"), *y0C = B.rsh(SC, @"y0", "shC"), *z0C = B.rsh(SC, @"z0", "shC");
        NSString *vxC = B.rsh(SC, @"vx0", "shC"), *vyC = B.rsh(SC, @"vy0", "shC"), *vzC = B.rsh(SC, @"vz0", "shC");
        NSString *radC = B.rsh(SC, @"rad", "shC"), *wC = B.rsh(SC, @"invm", "shC");
        NSString *dmgC = B.rsh(SC, @"dmg", "shC"), *tmpC = B.rsh(SC, @"temp", "shC");
        NSString *yldC = B.rsh(SC, @"myld", "shC"), *cmpC = B.rsh(SC, @"mcmp", "shC");

        NSString *isDynC = B.clip(SC, B.bin("mul", SC, wC, @"c_200"), "z_lo", "o_hi");
        NSString *rSum = B.bin("add", SNN, radC, @"rad");
        NSString *wFrac = B.bin("real_div", SNN, wC, B.bin("add", SNN, B.bin("add", SNN, wC, @"invm"), @"c_eps"));
        NSString *tmpPair = B.bin("mul", SNN, B.bin("add", SNN, tmpC, @"temp"), @"c_halfv");
        NSString *yldPair = B.bin("mul", SNN, B.bin("add", SNN, yldC, @"myld"), @"c_halfv");
        NSString *cmpPair = B.bin("mul", SNN, B.bin("add", SNN, cmpC, @"mcmp"), @"c_halfv");
        NSString *flrLim = B.bin("add", SC, @"c_flr", radC);
        NSString *limHi = B.bin("sub", SC, @"c_half", radC);
        NSString *limLo = B.bin("add", SC, @"c_nhalf", radC);

        NSString *vyP = B.bin("add", SC, vyC, B.bin("mul", SC, isDynC, @"c_ngdt"));
        NSString *px = B.bin("add", SC, x0C, B.bin("mul", SC, B.bin("mul", SC, vxC, @"c_dt"), isDynC));
        NSString *py = B.bin("add", SC, y0C, B.bin("mul", SC, B.bin("mul", SC, vyP, @"c_dt"), isDynC));
        NSString *pz = B.bin("add", SC, z0C, B.bin("mul", SC, B.bin("mul", SC, vzC, @"c_dt"), isDynC));

        NSString *Lcur = @"L0";
        NSString *Kcur = @"K0";

        for (int it = 0; it < iters; it++) {
            NSString *pxW = B.rsh(S1, px, "shW"), *pyW = B.rsh(S1, py, "shW"), *pzW = B.rsh(S1, pz, "shW");
            NSString *dx = B.bin("sub", SNN, px, pxW), *dy = B.bin("sub", SNN, py, pyW), *dz = B.bin("sub", SNN, pz, pzW);
            NSString *d2 = B.clip(SNN, B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, dx, dx), B.bin("mul", SNN, dy, dy)), B.bin("mul", SNN, dz, dz)), "z_lo", "d2_hi");
            NSString *dist = B.un("sqrt", SNN, B.bin("add", SNN, d2, @"c_eps"));

            NSString *hasBond = B.clip(SNN, B.bin("mul", SNN, B.un("relu", SNN, Kcur), @"c_200"), "z_lo", "o_hi");
            NSString *errJ = B.bin("sub", SNN, dist, Lcur);

            if (it == 0) {
                NSString *tensS = B.un("relu", SNN, errJ);
                NSString *compS = B.un("relu", SNN, B.bin("sub", SNN, @"c_zero", errJ));
                NSString *compLim = B.bin("mul", SNN, @"B0", cmpPair);

                NSString *oTens = B.un("relu", SNN, B.bin("sub", SNN, tensS, @"B0"));
                NSString *oComp = B.un("relu", SNN, B.bin("sub", SNN, compS, compLim));
                NSString *over = B.clip(SNN, B.bin("mul", SNN, B.bin("add", SNN, oTens, oComp), @"c_200"), "z_lo", "o_hi");

                NSString *snapped = B.bin("mul", SNN, hasBond, over);
                NSString *keep = B.bin("sub", SNN, @"c_one", snapped);
                Kcur = B.bin("mul", SNN, Kcur, keep);
                hasBond = B.bin("mul", SNN, hasBond, keep);
                dmgC = B.bin("add", SC, dmgC, B.rsum(SC, snapped, "redAx"));

                NSString *absErr = B.un("abs", SNN, errJ);
                NSString *yieldEx = B.un("relu", SNN, B.bin("sub", SNN, absErr, yldPair));
                NSString *gErr = [NSString stringWithFormat:@"v%d", B.id++];
                [mil appendFormat:@"        tensor<bool, %s> %@ = greater_equal(x = %@, y = c_zero)[name = string(\"%@\")];\n", SNN, gErr, errJ, gErr];
                NSString *sErr = [NSString stringWithFormat:@"v%d", B.id++];
                [mil appendFormat:@"        tensor<fp16, %s> %@ = select(a = c_one, b = c_neg1, cond = %@)[name = string(\"%@\")];\n", SNN, sErr, gErr, sErr];
                NSString *dL = B.bin("mul", SNN, B.bin("mul", SNN, B.bin("mul", SNN, sErr, yieldEx), @"c_plas"), hasBond);
                Lcur = B.bin("add", SNN, Lcur, dL);
                errJ = B.bin("sub", SNN, dist, Lcur);
            }

            NSString *kEff = B.bin("mul", SNN, Kcur, B.un("relu", SNN, B.bin("sub", SNN, @"c_one", B.bin("mul", SNN, tmpPair, @"c_thk"))));
            NSString *jNum = B.bin("mul", SNN, B.bin("mul", SNN, B.bin("mul", SNN, kEff, wFrac), errJ), @"c_relax");
            NSString *penC = B.un("relu", SNN, B.bin("sub", SNN, rSum, dist));
            NSString *notSelf = B.clip(SNN, B.bin("mul", SNN, B.un("relu", SNN, d2), @"c_200"), "z_lo", "o_hi");
            NSString *cNum = B.bin("mul", SNN, B.bin("mul", SNN, B.bin("mul", SNN, penC, notSelf), wFrac), @"c_colr");
            NSString *fac = B.bin("real_div", SNN, B.bin("sub", SNN, cNum, jNum), dist);

            NSString *cx = B.rsum(SC, B.bin("mul", SNN, fac, dx), "redAx");
            NSString *cy = B.rsum(SC, B.bin("mul", SNN, fac, dy), "redAx");
            NSString *cz = B.rsum(SC, B.bin("mul", SNN, fac, dz), "redAx");

            px = B.bin("add", SC, px, B.bin("mul", SC, cx, isDynC));
            py = B.bin("add", SC, py, B.bin("mul", SC, cy, isDynC));
            pz = B.bin("add", SC, pz, B.bin("mul", SC, cz, isDynC));

            py = B.bin("add", SC, py, B.bin("mul", SC, B.un("relu", SC, B.bin("sub", SC, flrLim, py)), isDynC));
            px = B.bin("add", SC, px, B.bin("mul", SC, B.bin("sub", SC, B.un("relu", SC, B.bin("sub", SC, limLo, px)), B.un("relu", SC, B.bin("sub", SC, px, limHi))), isDynC));
            pz = B.bin("add", SC, pz, B.bin("mul", SC, B.bin("sub", SC, B.un("relu", SC, B.bin("sub", SC, limLo, pz)), B.un("relu", SC, B.bin("sub", SC, pz, limHi))), isDynC));
        }

        NSString *onFlr = B.clip(SC, B.bin("mul", SC, B.un("relu", SC, B.bin("sub", SC, B.bin("add", SC, flrLim, @"c_eps"), py)), @"c_200"), "z_lo", "o_hi");
        NSString *fDamp = B.bin("sub", SC, @"c_one", B.bin("mul", SC, onFlr, @"c_fric"));

        NSString *vx1 = B.clip(SC, B.bin("mul", SC, B.bin("mul", SC, B.bin("mul", SC, B.bin("sub", SC, px, x0C), @"c_invdt"), @"c_adamp"), fDamp), "v_lo", "v_hi");
        NSString *vy1 = B.clip(SC, B.bin("mul", SC, B.bin("mul", SC, B.bin("sub", SC, py, y0C), @"c_invdt"), @"c_adamp"), "v_lo", "v_hi");
        NSString *vz1 = B.clip(SC, B.bin("mul", SC, B.bin("mul", SC, B.bin("mul", SC, B.bin("sub", SC, pz, z0C), @"c_invdt"), @"c_adamp"), fDamp), "v_lo", "v_hi");

        NSString *pxO = B.rsh(S1, px, "shW"), *pyO = B.rsh(S1, py, "shW"), *pzO = B.rsh(S1, pz, "shW");
        NSString *vxO = B.rsh(S1, vx1, "shW"), *vyO = B.rsh(S1, vy1, "shW"), *vzO = B.rsh(S1, vz1, "shW");
        NSString *dmgO = B.rsh(S1, dmgC, "shW");

        [mil appendFormat:@"        tensor<fp16, [1, 12, 1, %d]> out12 = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, rad, invm, %@, temp, myld, mcmp))[name = string(\"out12\")];\n",
         N, pxO, pyO, pzO, vxO, vyO, vzO, dmgO];
        NSString *Bout = B.bin("mul", SNN, @"B0", @"c_one");
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (out12, %@, %@, %@))[name = string(\"out_cat\")];\n",
         totalC, N, Lcur, Kcur, Bout];
        [mil appendString:@"    } -> (out);\n}\n"];

        return ane_compile_mil(mil.UTF8String, NULL, 0, (size_t)totalC * N, errBuf, errBufSize);
    }
}

ANEKernel *physics_compile_peridynamic_shell_25d(int gridSize, int substeps, float c2, float damping, float breakThresh, char *errBuf, size_t errBufSize) {
    if (gridSize <= 0 || !mil_all_finite({c2, damping, breakThresh})) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid peridynamic shell parameters");
        return NULL;
    }
    @autoreleasepool {
        int S = mil_align32_bounded(gridSize, 2048);
        if (S == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Peridynamic shell grid size out of range");
            return NULL;
        }
        int steps = std::max(1, std::min(8, substeps));

        std::vector<float> zCol(S, 0.0f);
        size_t blobBytes = 0;
        uint8_t *blob = mil_make_blob_checked(zCol.data(), (size_t)S, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/peri_z.bin", blob, blobBytes};

        char SS[40], SH[40], SV[40], SCOL[40], SROW[40];
        snprintf(SS, sizeof(SS), "[1, 1, %d, %d]", S, S);
        snprintf(SH, sizeof(SH), "[1, 1, %d, %d]", S, S - 1);
        snprintf(SV, sizeof(SV), "[1, 1, %d, %d]", S - 1, S);
        snprintf(SCOL, sizeof(SCOL), "[1, 1, %d, 1]", S);
        snprintf(SROW, sizeof(SROW), "[1, 1, 1, %d]", S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 10, %d, %d]> s_in) {\n", S, S];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        int32 ax2 = const()[name = string(\"ax2\"), val = int32(2)];\n"];
        [mil appendString:@"        int32 ax3 = const()[name = string(\"ax3\"), val = int32(3)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> szS = const()[name = string(\"szS\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S, S];
        [mil appendFormat:@"        tensor<int32, [4]> szH = const()[name = string(\"szH\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S, S - 1];
        [mil appendFormat:@"        tensor<int32, [4]> szV = const()[name = string(\"szV\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S - 1, S];
        [mil appendString:@"        tensor<int32, [4]> b00 = const()[name = string(\"b00\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> bx1 = const()[name = string(\"bx1\"), val = tensor<int32, [4]>([0, 0, 0, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> by1 = const()[name = string(\"by1\"), val = tensor<int32, [4]>([0, 0, 1, 0])];\n"];
        for (int c = 0; c < 10; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

        [mil appendFormat:@"        tensor<fp16, %s> zCol = const()[name = string(\"zCol\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/peri_z.bin\"), offset = uint64(64)))];\n", SCOL, SCOL];
        [mil appendFormat:@"        tensor<fp16, %s> zRow = const()[name = string(\"zRow\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/peri_z.bin\"), offset = uint64(64)))];\n", SROW, SROW];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_two", 2.0f); addC("c_c2", c2); addC("c_c2d", c2 * 0.5f);
        addC("c_dmp", damping); addC("c_brk", breakThresh);
        addC("c_one", 1.0f); addC("c_zero", 0.0f);
        [mil appendString:@"        fp16 u_lo = const()[name = string(\"u_lo\"), val = fp16(-8.0)];\n"];
        [mil appendString:@"        fp16 u_hi = const()[name = string(\"u_hi\"), val = fp16(8.0)];\n"];

        const char *cNames[10] = {"uc","up","bE","bW","bS","bN","bSE","bSW","bNE","bNW"};
        for (int c = 0; c < 10; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = szS, x = s_in)[name = string(\"s_%s\")];\n", SS, cNames[c], c, cNames[c]];

        MilSSA B(mil);
        auto shiftX = [&](NSString *xT, bool fromRight) -> NSString * {
            NSString *sl = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = %s, size = szH, x = %@)[name = string(\"%@\")];\n",
             SH, sl, fromRight ? "bx1" : "b00", xT, sl];
            NSString *ct = [NSString stringWithFormat:@"v%d", B.id++];
            if (fromRight)
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax3, interleave = fls, values = (%@, zCol))[name = string(\"%@\")];\n", SS, ct, sl, ct];
            else
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax3, interleave = fls, values = (zCol, %@))[name = string(\"%@\")];\n", SS, ct, sl, ct];
            return ct;
        };
        auto shiftY = [&](NSString *xT, bool fromDown) -> NSString * {
            NSString *sl = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = %s, size = szV, x = %@)[name = string(\"%@\")];\n",
             SV, sl, fromDown ? "by1" : "b00", xT, sl];
            NSString *ct = [NSString stringWithFormat:@"v%d", B.id++];
            if (fromDown)
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax2, interleave = fls, values = (%@, zRow))[name = string(\"%@\")];\n", SS, ct, sl, ct];
            else
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax2, interleave = fls, values = (zRow, %@))[name = string(\"%@\")];\n", SS, ct, sl, ct];
            return ct;
        };

        NSString *uc = @"uc", *up = @"up";
        NSString *bE = @"bE", *bW = @"bW", *bS = @"bS", *bN = @"bN";
        NSString *bSE = @"bSE", *bSW = @"bSW", *bNE = @"bNE", *bNW = @"bNW";

        auto bondStep = [&](NSString *uNb, NSString * __strong &bond, NSString *scaleC) -> NSString * {
            NSString *du = B.bin("sub", SS, uNb, uc);
            NSString *adu = B.un("abs", SS, du);
            NSString *brkC = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<bool, %s> %@ = greater(x = %@, y = c_brk)[name = string(\"%@\")];\n", SS, brkC, adu, brkC];
            NSString *keep = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = select(a = c_zero, b = c_one, cond = %@)[name = string(\"%@\")];\n", SS, keep, brkC, keep];
            bond = B.bin("mul", SS, bond, keep);
            return B.bin("mul", SS, B.bin("mul", SS, du, bond), scaleC);
        };

        for (int st = 0; st < steps; st++) {
            NSString *uE = shiftX(uc, true);
            NSString *uW = shiftX(uc, false);
            NSString *uS = shiftY(uc, true);
            NSString *uN = shiftY(uc, false);
            NSString *uSE = shiftY(uE, true);
            NSString *uSW = shiftY(uW, true);
            NSString *uNE = shiftY(uE, false);
            NSString *uNW = shiftY(uW, false);

            NSString *f0 = B.bin("add", SS, B.bin("add", SS, bondStep(uE, bE, @"c_c2"), bondStep(uW, bW, @"c_c2")),
                                            B.bin("add", SS, bondStep(uS, bS, @"c_c2"), bondStep(uN, bN, @"c_c2")));
            NSString *f1 = B.bin("add", SS, B.bin("add", SS, bondStep(uSE, bSE, @"c_c2d"), bondStep(uSW, bSW, @"c_c2d")),
                                            B.bin("add", SS, bondStep(uNE, bNE, @"c_c2d"), bondStep(uNW, bNW, @"c_c2d")));
            NSString *fTot = B.bin("add", SS, f0, f1);
            NSString *uNext = B.clip(SS, B.bin("mul", SS, B.bin("add", SS, B.bin("sub", SS, B.bin("mul", SS, uc, @"c_two"), up), fTot), @"c_dmp"), "u_lo", "u_hi");
            up = uc;
            uc = uNext;
        }

        [mil appendFormat:@"        tensor<fp16, [1, 10, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, %@, %@, %@, %@))[name = string(\"out_cat\")];\n",
         S, S, uc, up, bE, bW, bS, bN, bSE, bSW, bNE, bNW];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *res = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)10 * S * S, errBuf, errBufSize);
        free(blob);
        return res;
    }
}

ANEKernel *physics_compile_volumetric_fog_3d(int gridXY, int gridZ, float tau, float buoyancy, float fogDecay, char *errBuf, size_t errBufSize) {
    if (gridXY <= 0 || gridZ <= 0 || !mil_all_finite({tau, buoyancy, fogDecay})) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid 3D volumetric fog parameters");
        return NULL;
    }
    @autoreleasepool {
        int S = mil_align32_bounded(gridXY, 2048);
        if (S == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "3D volumetric fog grid size out of range");
            return NULL;
        }
        int Z = std::max(4, std::min(16, gridZ));
        int totalC = 18 * Z + 4;

        size_t plane = (size_t)S * (size_t)S;
        std::vector<float> gxyz((size_t)3 * (size_t)Z * plane, 0.0f);
        for (int z = 0; z < Z; z++) {
            float nz = -1.0f + 2.0f * ((float)z + 0.5f) / (float)Z;
            for (int y = 0; y < S; y++) {
                float ny = -1.0f + 2.0f * ((float)y + 0.5f) / (float)S;
                for (int x = 0; x < S; x++) {
                    float nx = -1.0f + 2.0f * ((float)x + 0.5f) / (float)S;
                    size_t cell = (size_t)y * (size_t)S + (size_t)x;
                    gxyz[(size_t)z * plane + cell] = nx;
                    gxyz[(size_t)(Z + z) * plane + cell] = ny;
                    gxyz[(size_t)(2 * Z + z) * plane + cell] = nz;
                }
            }
        }
        std::vector<float> zSlice(plane, 0.0f);
        std::vector<float> zCol((size_t)Z * (size_t)S, 0.0f);
        std::vector<float> zRow((size_t)Z * (size_t)S, 0.0f);
        std::vector<float> sobelW(2 * 9, 0.0f);
        const float sxk[9] = {-1,0,1,-2,0,2,-1,0,1};
        const float syk[9] = {-1,-2,-1,0,0,0,1,2,1};
        for (int i = 0; i < 9; i++) { sobelW[i] = sxk[i] * 0.25f; sobelW[9 + i] = syk[i] * 0.25f; }
        std::vector<float> zBias(2, 0.0f);

        std::vector<std::vector<float>> chunks = {gxyz, zSlice, zCol, zRow, sobelW, zBias};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/fog3d.bin", blob, blobBytes};

        char SZ[40], SZH[40], SZV[40], SZZ[40], S11[40], S21[40];
        snprintf(SZ,  sizeof(SZ),  "[1, %d, %d, %d]", Z, S, S);
        snprintf(SZH, sizeof(SZH), "[1, %d, %d, %d]", Z, S, S - 1);
        snprintf(SZV, sizeof(SZV), "[1, %d, %d, %d]", Z, S - 1, S);
        snprintf(SZZ, sizeof(SZZ), "[1, %d, %d, %d]", Z - 1, S, S);
        snprintf(S11, sizeof(S11), "[1, 1, %d, %d]", S, S);
        snprintf(S21, sizeof(S21), "[1, 2, %d, %d]", S, S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, %d, %d, %d]> a_state, tensor<fp16, [1, 1, 1, 32]> b_cmd) {\n", totalC, S, S];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        int32 ax2 = const()[name = string(\"ax2\"), val = int32(2)];\n"];
        [mil appendString:@"        int32 ax3 = const()[name = string(\"ax3\"), val = int32(3)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        string padSame = const()[name = string(\"padSame\"), val = string(\"same\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st1 = const()[name = string(\"st1\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd0 = const()[name = string(\"pd0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        int32 gr1 = const()[name = string(\"gr1\"), val = int32(1)];\n"];
        [mil appendString:@"        tensor<int32, [1]> redC = const()[name = string(\"redC\"), val = tensor<int32, [1]>([1])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> szZ = const()[name = string(\"szZ\"), val = tensor<int32, [4]>([1, %d, %d, %d])];\n", Z, S, S];
        [mil appendFormat:@"        tensor<int32, [4]> szH = const()[name = string(\"szH\"), val = tensor<int32, [4]>([1, %d, %d, %d])];\n", Z, S, S - 1];
        [mil appendFormat:@"        tensor<int32, [4]> szV = const()[name = string(\"szV\"), val = tensor<int32, [4]>([1, %d, %d, %d])];\n", Z, S - 1, S];
        [mil appendFormat:@"        tensor<int32, [4]> szZm1 = const()[name = string(\"szZm1\"), val = tensor<int32, [4]>([1, %d, %d, %d])];\n", Z - 1, S, S];
        [mil appendString:@"        tensor<int32, [4]> szc = const()[name = string(\"szc\"), val = tensor<int32, [4]>([1, 1, 1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b00 = const()[name = string(\"b00\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> bx1 = const()[name = string(\"bx1\"), val = tensor<int32, [4]>([0, 0, 0, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> by1 = const()[name = string(\"by1\"), val = tensor<int32, [4]>([0, 0, 1, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> bz1 = const()[name = string(\"bz1\"), val = tensor<int32, [4]>([0, 1, 0, 0])];\n"];
        for (int q = 0; q < 18; q++)
            [mil appendFormat:@"        tensor<int32, [4]> bq%d = const()[name = string(\"bq%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", q, q, q * Z];
        for (int c = 0; c < 16; c++)
            [mil appendFormat:@"        tensor<int32, [4]> cb%d = const()[name = string(\"cb%d\"), val = tensor<int32, [4]>([0, 0, 0, %d])];\n", c, c, c];

        [mil appendFormat:@"        tensor<fp16, [1, %d, %d, %d]> gxyz = const()[name = string(\"gxyz\"), val = tensor<fp16, [1, %d, %d, %d]>(BLOBFILE(path = string(\"@model_path/weights/fog3d.bin\"), offset = uint64(%llu)))];\n",
         3 * Z, S, S, 3 * Z, S, S, (unsigned long long)offsets[0]];
        [mil appendFormat:@"        tensor<fp16, %s> zSl = const()[name = string(\"zSl\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/fog3d.bin\"), offset = uint64(%llu)))];\n",
         S11, S11, (unsigned long long)offsets[1]];
        [mil appendFormat:@"        tensor<fp16, [1, %d, %d, 1]> zCol = const()[name = string(\"zCol\"), val = tensor<fp16, [1, %d, %d, 1]>(BLOBFILE(path = string(\"@model_path/weights/fog3d.bin\"), offset = uint64(%llu)))];\n",
         Z, S, Z, S, (unsigned long long)offsets[2]];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> zRow = const()[name = string(\"zRow\"), val = tensor<fp16, [1, %d, 1, %d]>(BLOBFILE(path = string(\"@model_path/weights/fog3d.bin\"), offset = uint64(%llu)))];\n",
         Z, S, Z, S, (unsigned long long)offsets[3]];
        [mil appendFormat:@"        tensor<fp16, [2, 1, 3, 3]> sobW = const()[name = string(\"sobW\"), val = tensor<fp16, [2, 1, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/fog3d.bin\"), offset = uint64(%llu)))];\n",
         (unsigned long long)offsets[4]];
        [mil appendFormat:@"        tensor<fp16, [2]> sobB = const()[name = string(\"sobB\"), val = tensor<fp16, [2]>(BLOBFILE(path = string(\"@model_path/weights/fog3d.bin\"), offset = uint64(%llu)))];\n",
         (unsigned long long)offsets[5]];

        float invTau = 1.0f / fmaxf(0.55f, tau);
        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_om", invTau); addC("c_1mom", 1.0f - invTau);
        addC("c_w0", 2.0f / 9.0f); addC("c_w1", 1.0f / 9.0f); addC("c_w2", 1.0f / 72.0f);
        addC("c_3", 3.0f); addC("c_45", 4.5f); addC("c_15", 1.5f);
        addC("c_buoy", buoyancy); addC("c_fdec", fogDecay); addC("c_tdec", 0.985f);
        addC("c_adv", 0.35f); addC("c_one", 1.0f); addC("c_zero", 0.0f);
        addC("c_invZ", 1.0f / (float)Z);
        addC("c_zcut", -1.0f + 2.0f / (float)Z);
        addC("c_zscale", (float)Z);
        [mil appendString:@"        fp16 u_lo = const()[name = string(\"u_lo\"), val = fp16(-0.28)];\n"];
        [mil appendString:@"        fp16 u_hi = const()[name = string(\"u_hi\"), val = fp16(0.28)];\n"];
        [mil appendString:@"        fp16 f_lo = const()[name = string(\"f_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 f_hi = const()[name = string(\"f_hi\"), val = fp16(4.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 e_hi = const()[name = string(\"e_hi\"), val = fp16(2.0)];\n"];
        [mil appendString:@"        fp16 r_lo = const()[name = string(\"r_lo\"), val = fp16(0.05)];\n"];
        [mil appendString:@"        fp16 r_hi = const()[name = string(\"r_hi\"), val = fp16(0.80)];\n"];

        for (int q = 0; q < 15; q++)
            [mil appendFormat:@"        tensor<fp16, %s> g%d = slice_by_size(begin = bq%d, size = szZ, x = a_state)[name = string(\"sg%d\")];\n", SZ, q, q, q];
        [mil appendFormat:@"        tensor<fp16, %s> fog0 = slice_by_size(begin = bq15, size = szZ, x = a_state)[name = string(\"sfog\")];\n", SZ];
        [mil appendFormat:@"        tensor<fp16, %s> tmp0 = slice_by_size(begin = bq16, size = szZ, x = a_state)[name = string(\"stmp\")];\n", SZ];
        [mil appendFormat:@"        tensor<fp16, %s> sol0 = slice_by_size(begin = bq17, size = szZ, x = a_state)[name = string(\"ssol\")];\n", SZ];

        [mil appendFormat:@"        tensor<fp16, %s> gx = slice_by_size(begin = bq0, size = szZ, x = gxyz)[name = string(\"gx\")];\n", SZ];
        [mil appendFormat:@"        tensor<fp16, %s> gy = slice_by_size(begin = bq1, size = szZ, x = gxyz)[name = string(\"gy\")];\n", SZ];
        [mil appendFormat:@"        tensor<fp16, %s> gz = slice_by_size(begin = bq2, size = szZ, x = gxyz)[name = string(\"gz\")];\n", SZ];

        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_ax = slice_by_size(begin = cb2, size = szc, x = b_cmd)[name = string(\"c_ax\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_ay = slice_by_size(begin = cb3, size = szc, x = b_cmd)[name = string(\"c_ay\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_az = slice_by_size(begin = cb4, size = szc, x = b_cmd)[name = string(\"c_az\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_ar = slice_by_size(begin = cb6, size = szc, x = b_cmd)[name = string(\"c_ar\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_emit_raw = slice_by_size(begin = cb7, size = szc, x = b_cmd)[name = string(\"c_emit_raw\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_avx = slice_by_size(begin = cb12, size = szc, x = b_cmd)[name = string(\"c_avx\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_avy = slice_by_size(begin = cb13, size = szc, x = b_cmd)[name = string(\"c_avy\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_avz = slice_by_size(begin = cb14, size = szc, x = b_cmd)[name = string(\"c_avz\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_aflg = slice_by_size(begin = cb15, size = szc, x = b_cmd)[name = string(\"c_aflg\")];\n"];

        MilSSA B(mil);
        auto shX = [&](NSString *xT, int dir) -> NSString * {
            if (dir == 0) return xT;
            NSString *sl = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = %s, size = szH, x = %@)[name = string(\"%@\")];\n",
             SZH, sl, dir < 0 ? "bx1" : "b00", xT, sl];
            NSString *ct = [NSString stringWithFormat:@"v%d", B.id++];
            if (dir > 0)
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax3, interleave = fls, values = (zCol, %@))[name = string(\"%@\")];\n", SZ, ct, sl, ct];
            else
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax3, interleave = fls, values = (%@, zCol))[name = string(\"%@\")];\n", SZ, ct, sl, ct];
            return ct;
        };
        auto shY = [&](NSString *xT, int dir) -> NSString * {
            if (dir == 0) return xT;
            NSString *sl = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = %s, size = szV, x = %@)[name = string(\"%@\")];\n",
             SZV, sl, dir < 0 ? "by1" : "b00", xT, sl];
            NSString *ct = [NSString stringWithFormat:@"v%d", B.id++];
            if (dir > 0)
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax2, interleave = fls, values = (zRow, %@))[name = string(\"%@\")];\n", SZ, ct, sl, ct];
            else
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax2, interleave = fls, values = (%@, zRow))[name = string(\"%@\")];\n", SZ, ct, sl, ct];
            return ct;
        };
        auto shZ = [&](NSString *xT, int dir) -> NSString * {
            if (dir == 0) return xT;
            NSString *sl = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = %s, size = szZm1, x = %@)[name = string(\"%@\")];\n",
             SZZ, sl, dir < 0 ? "bz1" : "b00", xT, sl];
            NSString *ct = [NSString stringWithFormat:@"v%d", B.id++];
            if (dir > 0)
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax1, interleave = fls, values = (zSl, %@))[name = string(\"%@\")];\n", SZ, ct, sl, ct];
            else
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax1, interleave = fls, values = (%@, zSl))[name = string(\"%@\")];\n", SZ, ct, sl, ct];
            return ct;
        };

        const int cx[15] = {0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1};
        const int cy[15] = {0, 0, 0, 1,-1, 0, 0, 1, 1,-1,-1, 1, 1,-1,-1};
        const int cz[15] = {0, 0, 0, 0, 0, 1,-1, 1, 1, 1, 1,-1,-1,-1,-1};

        NSString *gS[15];
        for (int q = 0; q < 15; q++) {
            NSString *t = [NSString stringWithFormat:@"g%d", q];
            t = shX(t, cx[q]);
            t = shY(t, cy[q]);
            t = shZ(t, cz[q]);
            gS[q] = t;
        }

        NSString *rho = gS[0];
        for (int q = 1; q < 15; q++) rho = B.bin("add", SZ, rho, gS[q]);

        NSString *ux = B.bin("sub", SZ, gS[1], gS[2]);
        NSString *uy = B.bin("sub", SZ, gS[3], gS[4]);
        NSString *uz = B.bin("sub", SZ, gS[5], gS[6]);
        for (int q = 7; q < 15; q++) {
            ux = B.bin(cx[q] > 0 ? "add" : "sub", SZ, ux, gS[q]);
            uy = B.bin(cy[q] > 0 ? "add" : "sub", SZ, uy, gS[q]);
            uz = B.bin(cz[q] > 0 ? "add" : "sub", SZ, uz, gS[q]);
        }

        NSString *radCl = B.clip("[1, 1, 1, 1]", @"c_ar", "r_lo", "r_hi");
        NSString *rad2 = B.bin("mul", "[1, 1, 1, 1]", radCl, radCl);
        NSString *adx = B.bin("sub", SZ, @"gx", @"c_ax");
        NSString *ady = B.bin("sub", SZ, @"gy", @"c_ay");
        NSString *adz = B.bin("sub", SZ, @"gz", @"c_az");
        NSString *ar2 = B.bin("add", SZ, B.bin("add", SZ, B.bin("mul", SZ, adx, adx), B.bin("mul", SZ, ady, ady)), B.bin("mul", SZ, adz, adz));
        NSString *mAct = B.bin("mul", SZ, B.un("relu", SZ, B.bin("sub", SZ, @"c_one", B.bin("real_div", SZ, ar2, rad2))), B.un("relu", "[1, 1, 1, 1]", @"c_aflg"));

        NSString *openMask = B.bin("sub", SZ, @"c_one", @"sol0");
        ux = B.clip(SZ, B.bin("mul", SZ, B.bin("add", SZ, ux, B.bin("mul", SZ, mAct, @"c_avx")), openMask), "u_lo", "u_hi");
        uy = B.clip(SZ, B.bin("mul", SZ, B.bin("add", SZ, uy, B.bin("mul", SZ, mAct, @"c_avy")), openMask), "u_lo", "u_hi");
        uz = B.clip(SZ, B.bin("mul", SZ, B.bin("add", SZ, B.bin("add", SZ, uz, B.bin("mul", SZ, @"tmp0", @"c_buoy")), B.bin("mul", SZ, mAct, @"c_avz")), openMask), "u_lo", "u_hi");

        NSString *u2 = B.bin("add", SZ, B.bin("add", SZ, B.bin("mul", SZ, ux, ux), B.bin("mul", SZ, uy, uy)), B.bin("mul", SZ, uz, uz));
        NSString *u2t = B.bin("mul", SZ, u2, @"c_15");

        NSString *gOut[15];
        for (int q = 0; q < 15; q++) {
            NSString *wName = (q == 0) ? @"c_w0" : ((q <= 6) ? @"c_w1" : @"c_w2");
            NSString *cu = @"c_zero";
            if (cx[q] != 0) cu = (cx[q] > 0) ? ux : B.bin("sub", SZ, @"c_zero", ux);
            if (cy[q] != 0) cu = (cy[q] > 0) ? B.bin("add", SZ, cu, uy) : B.bin("sub", SZ, cu, uy);
            if (cz[q] != 0) cu = (cz[q] > 0) ? B.bin("add", SZ, cu, uz) : B.bin("sub", SZ, cu, uz);
            NSString *poly = (q == 0)
                ? B.bin("sub", SZ, rho, u2t)
                : B.bin("add", SZ, rho, B.bin("sub", SZ, B.bin("add", SZ, B.bin("mul", SZ, cu, @"c_3"), B.bin("mul", SZ, B.bin("mul", SZ, cu, cu), @"c_45")), u2t));
            NSString *geq = B.bin("mul", SZ, poly, wName);
            gOut[q] = B.bin("mul", SZ, B.bin("add", SZ, B.bin("mul", SZ, gS[q], @"c_1mom"), B.bin("mul", SZ, geq, @"c_om")), openMask);
        }

        auto advect3D = [&](NSString *fld, NSString *decC) -> NSString * {
            NSString *fXm = shX(fld, +1), *fXp = shX(fld, -1);
            NSString *fYm = shY(fld, +1), *fYp = shY(fld, -1);
            NSString *fZm = shZ(fld, +1), *fZp = shZ(fld, -1);
            NSString *uxP = B.un("relu", SZ, ux), *uxN = B.un("relu", SZ, B.bin("sub", SZ, @"c_zero", ux));
            NSString *uyP = B.un("relu", SZ, uy), *uyN = B.un("relu", SZ, B.bin("sub", SZ, @"c_zero", uy));
            NSString *uzP = B.un("relu", SZ, uz), *uzN = B.un("relu", SZ, B.bin("sub", SZ, @"c_zero", uz));
            NSString *dfx = B.bin("add", SZ, B.bin("mul", SZ, uxP, B.bin("sub", SZ, fXm, fld)), B.bin("mul", SZ, uxN, B.bin("sub", SZ, fXp, fld)));
            NSString *dfy = B.bin("add", SZ, B.bin("mul", SZ, uyP, B.bin("sub", SZ, fYm, fld)), B.bin("mul", SZ, uyN, B.bin("sub", SZ, fYp, fld)));
            NSString *dfz = B.bin("add", SZ, B.bin("mul", SZ, uzP, B.bin("sub", SZ, fZm, fld)), B.bin("mul", SZ, uzN, B.bin("sub", SZ, fZp, fld)));
            NSString *upd = B.bin("add", SZ, fld, B.bin("mul", SZ, B.bin("add", SZ, B.bin("add", SZ, dfx, dfy), dfz), @"c_adv"));
            return B.clip(SZ, B.bin("mul", SZ, B.bin("mul", SZ, upd, decC), openMask), "f_lo", "f_hi");
        };

        NSString *fogParted = B.bin("mul", SZ, @"fog0", B.un("relu", SZ, B.bin("sub", SZ, @"c_one", mAct)));
        NSString *fog1 = advect3D(fogParted, @"c_fdec");
        NSString *tmp1 = advect3D(@"tmp0", @"c_tdec");
        NSString *cEmit = B.clip("[1, 1, 1, 1]", @"c_emit_raw", "f_lo", "e_hi");
        NSString *cTKeep = B.clip("[1, 1, 1, 1]", @"c_emit_raw", "f_lo", "o_hi");
        NSString *floorMask = B.clip(SZ, B.bin("mul", SZ, B.un("relu", SZ, B.bin("sub", SZ, @"c_zcut", @"gz")), @"c_zscale"), "f_lo", "o_hi");
        NSString *tmpFloor = B.bin("mul", SZ, B.bin("mul", SZ, @"tmp0", floorMask), openMask);
        fog1 = B.clip(SZ, B.bin("maximum", SZ, fog1, B.bin("mul", SZ, tmpFloor, cEmit)), "f_lo", "f_hi");
        tmp1 = B.clip(SZ, B.bin("maximum", SZ, tmp1, B.bin("mul", SZ, tmpFloor, cTKeep)), "f_lo", "f_hi");

        NSString *tmpAvg = B.bin("mul", S11, B.rsum(S11, tmp1, "redC"), @"c_invZ");
        NSString *fogMax = [NSString stringWithFormat:@"v%d", B.id++];
        [mil appendFormat:@"        tensor<fp16, %s> %@ = reduce_max(axes = redC, keep_dims = tru, x = %@)[name = string(\"%@\")];\n", S11, fogMax, fog1, fogMax];
        NSString *tmpMax = [NSString stringWithFormat:@"v%d", B.id++];
        [mil appendFormat:@"        tensor<fp16, %s> %@ = reduce_max(axes = redC, keep_dims = tru, x = %@)[name = string(\"%@\")];\n", S11, tmpMax, tmp1, tmpMax];
        NSString *sch2 = [NSString stringWithFormat:@"v%d", B.id++];
        [mil appendFormat:@"        tensor<fp16, %s> %@ = conv(bias = sobB, dilations = st1, groups = gr1, pad = pd0, pad_type = padSame, strides = st1, weight = sobW, x = %@)[name = string(\"%@\")];\n",
         S21, sch2, tmpAvg, sch2];

        NSMutableString *outVals = [NSMutableString string];
        for (int q = 0; q < 15; q++) [outVals appendFormat:@"%s%@", q ? ", " : "", gOut[q]];
        [outVals appendFormat:@", %@, %@, sol0, %@, %@, %@", fog1, tmp1, sch2, fogMax, tmpMax];
        [mil appendFormat:@"        tensor<fp16, [1, %d, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (%@))[name = string(\"out_cat\")];\n",
         totalC, S, S, outVals];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *res = ane_compile_mil_with_cmd(mil.UTF8String, &wb, 1, (size_t)totalC * S * S, 32, errBuf, errBufSize);
        free(blob);
        return res;
    }
}

ANEKernel *physics_compile_shockwave_euler_3d(int gridXY, int gridZ, int substeps, float cfl, float gammaGas, char *errBuf, size_t errBufSize) {
    if (gridXY <= 0 || gridZ <= 0 || !mil_all_finite({cfl, gammaGas}) || cfl <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid 3D Euler shockwave parameters");
        return NULL;
    }
    @autoreleasepool {
        int S = mil_align32_bounded(gridXY, 2048);
        if (S == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "3D Euler shockwave grid size out of range");
            return NULL;
        }
        int Z = std::max(4, std::min(16, gridZ));
        int steps = std::max(1, std::min(6, substeps));
        int totalC = 6 * Z + 4;

        std::vector<float> zSlice((size_t)S * (size_t)S, 0.0f);
        std::vector<float> zCol((size_t)Z * (size_t)S, 0.0f);
        std::vector<float> zRow((size_t)Z * (size_t)S, 0.0f);
        std::vector<float> sobelW(2 * 9, 0.0f);
        const float sxk[9] = {-1,0,1,-2,0,2,-1,0,1};
        const float syk[9] = {-1,-2,-1,0,0,0,1,2,1};
        for (int i = 0; i < 9; i++) { sobelW[i] = sxk[i] * 0.25f; sobelW[9 + i] = syk[i] * 0.25f; }
        std::vector<float> zBias(2, 0.0f);

        std::vector<std::vector<float>> chunks = {zSlice, zCol, zRow, sobelW, zBias};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/euler3d.bin", blob, blobBytes};

        char SZ[40], SZH[40], SZV[40], SZZ[40], S11[40], S21[40];
        snprintf(SZ,  sizeof(SZ),  "[1, %d, %d, %d]", Z, S, S);
        snprintf(SZH, sizeof(SZH), "[1, %d, %d, %d]", Z, S, S - 1);
        snprintf(SZV, sizeof(SZV), "[1, %d, %d, %d]", Z, S - 1, S);
        snprintf(SZZ, sizeof(SZZ), "[1, %d, %d, %d]", Z - 1, S, S);
        snprintf(S11, sizeof(S11), "[1, 1, %d, %d]", S, S);
        snprintf(S21, sizeof(S21), "[1, 2, %d, %d]", S, S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, %d, %d, %d]> s_in) {\n", totalC, S, S];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        int32 ax2 = const()[name = string(\"ax2\"), val = int32(2)];\n"];
        [mil appendString:@"        int32 ax3 = const()[name = string(\"ax3\"), val = int32(3)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        string padSame = const()[name = string(\"padSame\"), val = string(\"same\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st1 = const()[name = string(\"st1\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd0 = const()[name = string(\"pd0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        int32 gr1 = const()[name = string(\"gr1\"), val = int32(1)];\n"];
        [mil appendString:@"        tensor<int32, [1]> redC = const()[name = string(\"redC\"), val = tensor<int32, [1]>([1])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> szZ = const()[name = string(\"szZ\"), val = tensor<int32, [4]>([1, %d, %d, %d])];\n", Z, S, S];
        [mil appendFormat:@"        tensor<int32, [4]> szH = const()[name = string(\"szH\"), val = tensor<int32, [4]>([1, %d, %d, %d])];\n", Z, S, S - 1];
        [mil appendFormat:@"        tensor<int32, [4]> szV = const()[name = string(\"szV\"), val = tensor<int32, [4]>([1, %d, %d, %d])];\n", Z, S - 1, S];
        [mil appendFormat:@"        tensor<int32, [4]> szZm1 = const()[name = string(\"szZm1\"), val = tensor<int32, [4]>([1, %d, %d, %d])];\n", Z - 1, S, S];
        [mil appendString:@"        tensor<int32, [4]> b00 = const()[name = string(\"b00\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> bx1 = const()[name = string(\"bx1\"), val = tensor<int32, [4]>([0, 0, 0, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> by1 = const()[name = string(\"by1\"), val = tensor<int32, [4]>([0, 0, 1, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> bz1 = const()[name = string(\"bz1\"), val = tensor<int32, [4]>([0, 1, 0, 0])];\n"];
        for (int q = 0; q < 6; q++)
            [mil appendFormat:@"        tensor<int32, [4]> bq%d = const()[name = string(\"bq%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", q, q, q * Z];

        [mil appendFormat:@"        tensor<fp16, %s> zSl = const()[name = string(\"zSl\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/euler3d.bin\"), offset = uint64(%llu)))];\n",
         S11, S11, (unsigned long long)offsets[0]];
        [mil appendFormat:@"        tensor<fp16, [1, %d, %d, 1]> zCol = const()[name = string(\"zCol\"), val = tensor<fp16, [1, %d, %d, 1]>(BLOBFILE(path = string(\"@model_path/weights/euler3d.bin\"), offset = uint64(%llu)))];\n",
         Z, S, Z, S, (unsigned long long)offsets[1]];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> zRow = const()[name = string(\"zRow\"), val = tensor<fp16, [1, %d, 1, %d]>(BLOBFILE(path = string(\"@model_path/weights/euler3d.bin\"), offset = uint64(%llu)))];\n",
         Z, S, Z, S, (unsigned long long)offsets[2]];
        [mil appendFormat:@"        tensor<fp16, [2, 1, 3, 3]> sobW = const()[name = string(\"sobW\"), val = tensor<fp16, [2, 1, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/euler3d.bin\"), offset = uint64(%llu)))];\n",
         (unsigned long long)offsets[3]];
        [mil appendFormat:@"        tensor<fp16, [2]> sobB = const()[name = string(\"sobB\"), val = tensor<fp16, [2]>(BLOBFILE(path = string(\"@model_path/weights/euler3d.bin\"), offset = uint64(%llu)))];\n",
         (unsigned long long)offsets[4]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        float safeGamma = fmaxf(gammaGas, 1.01f);
        addC("c_hcfl", 0.5f * cfl);
        addC("c_nl", 0.30f * (safeGamma - 1.0f));
        addC("c_visc", 0.06f);
        addC("c_dmp", 0.996f);
        addC("c_tdmp", 0.985f);
        addC("c_one", 1.0f);
        addC("c_invZ", 1.0f / (float)Z);
        [mil appendString:@"        fp16 p_lo = const()[name = string(\"p_lo\"), val = fp16(-6.0)];\n"];
        [mil appendString:@"        fp16 p_hi = const()[name = string(\"p_hi\"), val = fp16(18.0)];\n"];
        [mil appendString:@"        fp16 m_lo = const()[name = string(\"m_lo\"), val = fp16(-18.0)];\n"];
        [mil appendString:@"        fp16 m_hi = const()[name = string(\"m_hi\"), val = fp16(18.0)];\n"];

        [mil appendFormat:@"        tensor<fp16, %s> dp0 = slice_by_size(begin = bq0, size = szZ, x = s_in)[name = string(\"sdp\")];\n", SZ];
        [mil appendFormat:@"        tensor<fp16, %s> mx0 = slice_by_size(begin = bq1, size = szZ, x = s_in)[name = string(\"smx\")];\n", SZ];
        [mil appendFormat:@"        tensor<fp16, %s> my0 = slice_by_size(begin = bq2, size = szZ, x = s_in)[name = string(\"smy\")];\n", SZ];
        [mil appendFormat:@"        tensor<fp16, %s> mz0 = slice_by_size(begin = bq3, size = szZ, x = s_in)[name = string(\"smz\")];\n", SZ];
        [mil appendFormat:@"        tensor<fp16, %s> tb0 = slice_by_size(begin = bq4, size = szZ, x = s_in)[name = string(\"stb\")];\n", SZ];
        [mil appendFormat:@"        tensor<fp16, %s> sol = slice_by_size(begin = bq5, size = szZ, x = s_in)[name = string(\"ssol\")];\n", SZ];

        MilSSA B(mil);
        auto shX = [&](NSString *xT, int dir) -> NSString * {
            NSString *sl = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = %s, size = szH, x = %@)[name = string(\"%@\")];\n",
             SZH, sl, dir < 0 ? "bx1" : "b00", xT, sl];
            NSString *ct = [NSString stringWithFormat:@"v%d", B.id++];
            if (dir > 0)
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax3, interleave = fls, values = (zCol, %@))[name = string(\"%@\")];\n", SZ, ct, sl, ct];
            else
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax3, interleave = fls, values = (%@, zCol))[name = string(\"%@\")];\n", SZ, ct, sl, ct];
            return ct;
        };
        auto shY = [&](NSString *xT, int dir) -> NSString * {
            NSString *sl = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = %s, size = szV, x = %@)[name = string(\"%@\")];\n",
             SZV, sl, dir < 0 ? "by1" : "b00", xT, sl];
            NSString *ct = [NSString stringWithFormat:@"v%d", B.id++];
            if (dir > 0)
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax2, interleave = fls, values = (zRow, %@))[name = string(\"%@\")];\n", SZ, ct, sl, ct];
            else
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax2, interleave = fls, values = (%@, zRow))[name = string(\"%@\")];\n", SZ, ct, sl, ct];
            return ct;
        };
        auto shZ = [&](NSString *xT, int dir) -> NSString * {
            NSString *sl = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = %s, size = szZm1, x = %@)[name = string(\"%@\")];\n",
             SZZ, sl, dir < 0 ? "bz1" : "b00", xT, sl];
            NSString *ct = [NSString stringWithFormat:@"v%d", B.id++];
            if (dir > 0)
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax1, interleave = fls, values = (zSl, %@))[name = string(\"%@\")];\n", SZ, ct, sl, ct];
            else
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax1, interleave = fls, values = (%@, zSl))[name = string(\"%@\")];\n", SZ, ct, sl, ct];
            return ct;
        };

        NSString *openM = B.bin("sub", SZ, @"c_one", @"sol");
        NSString *dp = @"dp0", *mx = @"mx0", *my = @"my0", *mz = @"mz0", *tb = @"tb0";

        for (int st = 0; st < steps; st++) {
            NSString *pNL = B.bin("mul", SZ, dp, B.bin("add", SZ, @"c_one", B.bin("mul", SZ, B.un("relu", SZ, dp), @"c_nl")));

            NSString *pXp = shX(pNL, -1), *pXm = shX(pNL, +1);
            NSString *pYp = shY(pNL, -1), *pYm = shY(pNL, +1);
            NSString *pZp = shZ(pNL, -1), *pZm = shZ(pNL, +1);

            NSString *sXp = shX(@"sol", -1), *sXm = shX(@"sol", +1);
            NSString *sYp = shY(@"sol", -1), *sYm = shY(@"sol", +1);
            NSString *sZp = shZ(@"sol", -1), *sZm = shZ(@"sol", +1);

            pXp = B.bin("add", SZ, B.bin("mul", SZ, pXp, B.bin("sub", SZ, @"c_one", sXp)), B.bin("mul", SZ, pNL, sXp));
            pXm = B.bin("add", SZ, B.bin("mul", SZ, pXm, B.bin("sub", SZ, @"c_one", sXm)), B.bin("mul", SZ, pNL, sXm));
            pYp = B.bin("add", SZ, B.bin("mul", SZ, pYp, B.bin("sub", SZ, @"c_one", sYp)), B.bin("mul", SZ, pNL, sYp));
            pYm = B.bin("add", SZ, B.bin("mul", SZ, pYm, B.bin("sub", SZ, @"c_one", sYm)), B.bin("mul", SZ, pNL, sYm));
            pZp = B.bin("add", SZ, B.bin("mul", SZ, pZp, B.bin("sub", SZ, @"c_one", sZp)), B.bin("mul", SZ, pNL, sZp));
            pZm = B.bin("add", SZ, B.bin("mul", SZ, pZm, B.bin("sub", SZ, @"c_one", sZm)), B.bin("mul", SZ, pNL, sZm));

            NSString *dpx = B.bin("sub", SZ, pXp, pXm);
            NSString *dpy = B.bin("sub", SZ, pYp, pYm);
            NSString *dpz = B.bin("sub", SZ, pZp, pZm);

            mx = B.clip(SZ, B.bin("mul", SZ, B.bin("mul", SZ, B.bin("sub", SZ, mx, B.bin("mul", SZ, dpx, @"c_hcfl")), @"c_dmp"), openM), "m_lo", "m_hi");
            my = B.clip(SZ, B.bin("mul", SZ, B.bin("mul", SZ, B.bin("sub", SZ, my, B.bin("mul", SZ, dpy, @"c_hcfl")), @"c_dmp"), openM), "m_lo", "m_hi");
            mz = B.clip(SZ, B.bin("mul", SZ, B.bin("mul", SZ, B.bin("sub", SZ, mz, B.bin("mul", SZ, dpz, @"c_hcfl")), @"c_dmp"), openM), "m_lo", "m_hi");

            NSString *divM = B.bin("add", SZ, B.bin("add", SZ, B.bin("sub", SZ, shX(mx, -1), shX(mx, +1)), B.bin("sub", SZ, shY(my, -1), shY(my, +1))), B.bin("sub", SZ, shZ(mz, -1), shZ(mz, +1)));
            NSString *pNext = B.bin("sub", SZ, dp, B.bin("mul", SZ, divM, @"c_hcfl"));
            dp = B.clip(SZ, B.bin("mul", SZ, B.bin("mul", SZ, pNext, @"c_dmp"), openM), "p_lo", "p_hi");
            tb = B.clip(SZ, B.bin("mul", SZ, B.bin("mul", SZ, B.bin("add", SZ, tb, B.bin("mul", SZ, B.un("relu", SZ, dp), @"c_visc")), @"c_tdmp"), openM), "p_lo", "p_hi");
        }

        NSString *pAvg = B.bin("mul", S11, B.rsum(S11, dp, "redC"), @"c_invZ");
        NSString *pPeak = [NSString stringWithFormat:@"v%d", B.id++];
        [mil appendFormat:@"        tensor<fp16, %s> %@ = reduce_max(axes = redC, keep_dims = tru, x = %@)[name = string(\"%@\")];\n", S11, pPeak, dp, pPeak];
        NSString *tPeak = [NSString stringWithFormat:@"v%d", B.id++];
        [mil appendFormat:@"        tensor<fp16, %s> %@ = reduce_max(axes = redC, keep_dims = tru, x = %@)[name = string(\"%@\")];\n", S11, tPeak, tb, tPeak];
        NSString *sch2 = [NSString stringWithFormat:@"v%d", B.id++];
        [mil appendFormat:@"        tensor<fp16, %s> %@ = conv(bias = sobB, dilations = st1, groups = gr1, pad = pd0, pad_type = padSame, strides = st1, weight = sobW, x = %@)[name = string(\"%@\")];\n",
         S21, sch2, pAvg, sch2];

        [mil appendFormat:@"        tensor<fp16, [1, %d, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, sol, %@, %@, %@))[name = string(\"out_cat\")];\n",
         totalC, S, S, dp, mx, my, mz, tb, sch2, pPeak, tPeak];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *res = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)totalC * S * S, errBuf, errBufSize);
        free(blob);
        return res;
    }
}

ANEKernel *physics_compile_sky_clouds_2d(int size, int substeps, char *errBuf, size_t errBufSize) {
    if (size <= 0) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid sky clouds parameters");
        return NULL;
    }
    int S = mil_align32_bounded(size, 1024);
    if (S == 0) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Sky clouds grid size out of range");
        return NULL;
    }
    int steps = std::max(1, std::min(4, substeps));
    @autoreleasepool {
        std::vector<float> wBlur(9, 0.0f);
        const float bk[9] = {1, 2, 1, 2, 4, 2, 1, 2, 1};
        for (int i = 0; i < 9; i++) wBlur[i] = bk[i] / 16.0f;
        std::vector<float> zBias(1, 0.0f);

        std::vector<std::vector<float>> chunks = {wBlur, zBias};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/sky_clouds.bin", blob, blobBytes};

        char S1[40], SH[40], SV[40], SC[40], SR[40];
        snprintf(S1, sizeof(S1), "[1, 1, %d, %d]", S, S);
        snprintf(SH, sizeof(SH), "[1, 1, %d, %d]", S, S - 1);
        snprintf(SV, sizeof(SV), "[1, 1, %d, %d]", S - 1, S);
        snprintf(SC, sizeof(SC), "[1, 1, %d, 1]", S);
        snprintf(SR, sizeof(SR), "[1, 1, 1, %d]", S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 4, %d, %d]> a_state, tensor<fp16, [1, 1, 1, 32]> b_cmd) {\n", S, S];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        int32 ax2 = const()[name = string(\"ax2\"), val = int32(2)];\n"];
        [mil appendString:@"        int32 ax3 = const()[name = string(\"ax3\"), val = int32(3)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        string padSame = const()[name = string(\"padSame\"), val = string(\"same\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st1 = const()[name = string(\"st1\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd0 = const()[name = string(\"pd0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        int32 gr1 = const()[name = string(\"gr1\"), val = int32(1)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S, S];
        [mil appendFormat:@"        tensor<int32, [4]> szH = const()[name = string(\"szH\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S, S - 1];
        [mil appendFormat:@"        tensor<int32, [4]> szV = const()[name = string(\"szV\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S - 1, S];
        [mil appendFormat:@"        tensor<int32, [4]> szCol = const()[name = string(\"szCol\"), val = tensor<int32, [4]>([1, 1, %d, 1])];\n", S];
        [mil appendFormat:@"        tensor<int32, [4]> szRow = const()[name = string(\"szRow\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", S];
        [mil appendString:@"        tensor<int32, [4]> szc = const()[name = string(\"szc\"), val = tensor<int32, [4]>([1, 1, 1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b00 = const()[name = string(\"b00\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> bc1 = const()[name = string(\"bc1\"), val = tensor<int32, [4]>([0, 1, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> bx1 = const()[name = string(\"bx1\"), val = tensor<int32, [4]>([0, 0, 0, 1])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> bxL = const()[name = string(\"bxL\"), val = tensor<int32, [4]>([0, 0, 0, %d])];\n", S - 1];
        [mil appendString:@"        tensor<int32, [4]> by1 = const()[name = string(\"by1\"), val = tensor<int32, [4]>([0, 0, 1, 0])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> byL = const()[name = string(\"byL\"), val = tensor<int32, [4]>([0, 0, %d, 0])];\n", S - 1];
        [mil appendString:@"        tensor<int32, [4]> cb1 = const()[name = string(\"cb1\"), val = tensor<int32, [4]>([0, 0, 0, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> cb2 = const()[name = string(\"cb2\"), val = tensor<int32, [4]>([0, 0, 0, 2])];\n"];
        [mil appendString:@"        tensor<int32, [4]> cb3 = const()[name = string(\"cb3\"), val = tensor<int32, [4]>([0, 0, 0, 3])];\n"];
        [mil appendString:@"        tensor<int32, [4]> cb5 = const()[name = string(\"cb5\"), val = tensor<int32, [4]>([0, 0, 0, 5])];\n"];
        [mil appendString:@"        tensor<int32, [4]> cb12 = const()[name = string(\"cb12\"), val = tensor<int32, [4]>([0, 0, 0, 12])];\n"];
        [mil appendString:@"        tensor<int32, [4]> cb13 = const()[name = string(\"cb13\"), val = tensor<int32, [4]>([0, 0, 0, 13])];\n"];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 3, 3]> wBlur = const()[name = string(\"wBlur\"), val = tensor<fp16, [1, 1, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/sky_clouds.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[0]];
        [mil appendFormat:@"        tensor<fp16, [1]> zB = const()[name = string(\"zB\"), val = tensor<fp16, [1]>(BLOBFILE(path = string(\"@model_path/weights/sky_clouds.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[1]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_zero", 0.0f); addC("c_one", 1.0f); addC("c_half", 0.5f);
        addC("c_dpar1", 1.35f); addC("c_dpar2", -0.30f); addC("c_dpar3", 1.20f);
        addC("c_anti", 0.14f); addC("c_detw", 0.30f);
        addC("c_w0", 0.35f); addC("c_w1", 0.30f); addC("c_w2", 0.25f); addC("c_w3", 0.20f); addC("c_w4", 0.15f);
        addC("c_bk", 1.25f); addC("c_pk", 2.20f); addC("c_pbase", 0.32f); addC("c_pgain", 0.96f);
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 d_hi = const()[name = string(\"d_hi\"), val = fp16(1.35)];\n"];
        [mil appendString:@"        fp16 l_hi = const()[name = string(\"l_hi\"), val = fp16(1.50)];\n"];
        [mil appendString:@"        fp16 w_lo = const()[name = string(\"w_lo\"), val = fp16(-0.35)];\n"];
        [mil appendString:@"        fp16 w_hi = const()[name = string(\"w_hi\"), val = fp16(0.35)];\n"];
        [mil appendString:@"        fp16 dt_hi = const()[name = string(\"dt_hi\"), val = fp16(2.0)];\n"];
        [mil appendString:@"        fp16 sp_hi = const()[name = string(\"sp_hi\"), val = fp16(0.40)];\n"];
        [mil appendString:@"        fp16 s_lo = const()[name = string(\"s_lo\"), val = fp16(-1.0)];\n"];
        [mil appendString:@"        fp16 sb_lo = const()[name = string(\"sb_lo\"), val = fp16(0.25)];\n"];
        [mil appendString:@"        fp16 sb_hi = const()[name = string(\"sb_hi\"), val = fp16(2.50)];\n"];
        [mil appendString:@"        fp16 od_hi = const()[name = string(\"od_hi\"), val = fp16(3.50)];\n"];

        [mil appendFormat:@"        tensor<fp16, %s> dens = slice_by_size(begin = b00, size = sz1, x = a_state)[name = string(\"sl_d\")];\n", S1];
        [mil appendFormat:@"        tensor<fp16, %s> det = slice_by_size(begin = bc1, size = sz1, x = a_state)[name = string(\"sl_det\")];\n", S1];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_dt_raw = slice_by_size(begin = cb1, size = szc, x = b_cmd)[name = string(\"c_dt_raw\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_sx_raw = slice_by_size(begin = cb2, size = szc, x = b_cmd)[name = string(\"c_sx_raw\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_sy_raw = slice_by_size(begin = cb3, size = szc, x = b_cmd)[name = string(\"c_sy_raw\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_sb_raw = slice_by_size(begin = cb5, size = szc, x = b_cmd)[name = string(\"c_sb_raw\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_wx_raw = slice_by_size(begin = cb12, size = szc, x = b_cmd)[name = string(\"c_wx_raw\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_wy_raw = slice_by_size(begin = cb13, size = szc, x = b_cmd)[name = string(\"c_wy_raw\")];\n"];

        MilSSA B(mil);
        auto shX = [&](NSString *xT, int dir) -> NSString * {
            NSString *edge = B.fresh("ex");
            NSString *body = B.fresh("bx");
            NSString *ct = B.fresh("cx");
            if (dir > 0) {
                [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = bxL, size = szCol, x = %@)[name = string(\"%@\")];\n", SC, edge, xT, edge];
                [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = b00, size = szH, x = %@)[name = string(\"%@\")];\n", SH, body, xT, body];
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax3, interleave = fls, values = (%@, %@))[name = string(\"%@\")];\n", S1, ct, edge, body, ct];
            } else {
                [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = b00, size = szCol, x = %@)[name = string(\"%@\")];\n", SC, edge, xT, edge];
                [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = bx1, size = szH, x = %@)[name = string(\"%@\")];\n", SH, body, xT, body];
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax3, interleave = fls, values = (%@, %@))[name = string(\"%@\")];\n", S1, ct, body, edge, ct];
            }
            return ct;
        };
        auto shY = [&](NSString *xT, int dir) -> NSString * {
            NSString *edge = B.fresh("ey");
            NSString *body = B.fresh("by");
            NSString *ct = B.fresh("cy");
            if (dir > 0) {
                [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = byL, size = szRow, x = %@)[name = string(\"%@\")];\n", SR, edge, xT, edge];
                [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = b00, size = szV, x = %@)[name = string(\"%@\")];\n", SV, body, xT, body];
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax2, interleave = fls, values = (%@, %@))[name = string(\"%@\")];\n", S1, ct, edge, body, ct];
            } else {
                [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = b00, size = szRow, x = %@)[name = string(\"%@\")];\n", SR, edge, xT, edge];
                [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = by1, size = szV, x = %@)[name = string(\"%@\")];\n", SV, body, xT, body];
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax2, interleave = fls, values = (%@, %@))[name = string(\"%@\")];\n", S1, ct, body, edge, ct];
            }
            return ct;
        };
        auto advect2D = [&](NSString *fld, NSString *vx, NSString *vy, const char *hiName) -> NSString * {
            NSString *vxP = B.un("relu", "[1, 1, 1, 1]", vx);
            NSString *vxN = B.un("relu", "[1, 1, 1, 1]", B.bin("sub", "[1, 1, 1, 1]", @"c_zero", vx));
            NSString *vyP = B.un("relu", "[1, 1, 1, 1]", vy);
            NSString *vyN = B.un("relu", "[1, 1, 1, 1]", B.bin("sub", "[1, 1, 1, 1]", @"c_zero", vy));
            NSString *dfx = B.bin("add", S1, B.bin("mul", S1, vxP, B.bin("sub", S1, shX(fld, +1), fld)), B.bin("mul", S1, vxN, B.bin("sub", S1, shX(fld, -1), fld)));
            NSString *dfy = B.bin("add", S1, B.bin("mul", S1, vyP, B.bin("sub", S1, shY(fld, +1), fld)), B.bin("mul", S1, vyN, B.bin("sub", S1, shY(fld, -1), fld)));
            NSString *adv = B.bin("add", S1, fld, B.bin("add", S1, dfx, dfy));
            NSString *bl = B.fresh("bl");
            [mil appendFormat:@"        tensor<fp16, %s> %@ = conv(bias = zB, dilations = st1, groups = gr1, pad = pd0, pad_type = padSame, strides = st1, weight = wBlur, x = %@)[name = string(\"%@\")];\n", S1, bl, adv, bl];
            NSString *spd = B.clip("[1, 1, 1, 1]", B.bin("add", "[1, 1, 1, 1]", B.bin("add", "[1, 1, 1, 1]", vxP, vxN), B.bin("add", "[1, 1, 1, 1]", vyP, vyN)), "z_lo", "sp_hi");
            NSString *sharp = B.bin("add", S1, adv, B.bin("mul", S1, B.bin("mul", "[1, 1, 1, 1]", spd, @"c_anti"), B.bin("sub", S1, adv, bl)));
            return B.clip(S1, sharp, "z_lo", hiName);
        };
        auto approxExpNeg = [&](NSString *xPos) -> NSString * {
            NSString *x2 = B.bin("mul", S1, xPos, xPos);
            NSString *den = B.bin("add", S1, @"c_one", B.bin("add", S1, xPos, B.bin("mul", S1, x2, @"c_half")));
            return B.clip(S1, B.bin("real_div", S1, @"c_one", den), "z_lo", "o_hi");
        };

        NSString *dtCl = B.clip("[1, 1, 1, 1]", @"c_dt_raw", "z_lo", "dt_hi");
        NSString *wx = B.clip("[1, 1, 1, 1]", B.bin("mul", "[1, 1, 1, 1]", @"c_wx_raw", dtCl), "w_lo", "w_hi");
        NSString *wy = B.clip("[1, 1, 1, 1]", B.bin("mul", "[1, 1, 1, 1]", @"c_wy_raw", dtCl), "w_lo", "w_hi");
        NSString *dwx = B.clip("[1, 1, 1, 1]", B.bin("mul", "[1, 1, 1, 1]", wx, @"c_dpar1"), "w_lo", "w_hi");
        NSString *dwy = B.clip("[1, 1, 1, 1]", B.bin("add", "[1, 1, 1, 1]", B.bin("mul", "[1, 1, 1, 1]", wx, @"c_dpar2"), B.bin("mul", "[1, 1, 1, 1]", wy, @"c_dpar3")), "w_lo", "w_hi");

        NSString *dCur = @"dens";
        NSString *detCur = @"det";
        for (int i = 0; i < steps; i++) {
            dCur = advect2D(dCur, wx, wy, "d_hi");
            detCur = advect2D(detCur, dwx, dwy, "o_hi");
        }

        NSString *detMod = B.bin("mul", S1, B.bin("mul", S1, B.bin("sub", S1, detCur, @"c_half"), @"c_detw"), dCur);
        NSString *eff = B.clip(S1, B.bin("add", S1, dCur, detMod), "z_lo", "d_hi");

        NSString *sxCl = B.clip("[1, 1, 1, 1]", @"c_sx_raw", "s_lo", "o_hi");
        NSString *syCl = B.clip("[1, 1, 1, 1]", @"c_sy_raw", "s_lo", "o_hi");
        NSString *sxP0 = B.un("relu", "[1, 1, 1, 1]", sxCl);
        NSString *sxN0 = B.un("relu", "[1, 1, 1, 1]", B.bin("sub", "[1, 1, 1, 1]", @"c_zero", sxCl));
        NSString *syP0 = B.un("relu", "[1, 1, 1, 1]", syCl);
        NSString *syN0 = B.un("relu", "[1, 1, 1, 1]", B.bin("sub", "[1, 1, 1, 1]", @"c_zero", syCl));
        NSString *sNorm = B.bin("maximum", "[1, 1, 1, 1]", @"c_half", B.bin("add", "[1, 1, 1, 1]", B.bin("add", "[1, 1, 1, 1]", sxP0, sxN0), B.bin("add", "[1, 1, 1, 1]", syP0, syN0)));
        NSString *invSN = B.bin("real_div", "[1, 1, 1, 1]", @"c_one", sNorm);
        NSString *sxP = B.bin("mul", "[1, 1, 1, 1]", sxP0, invSN);
        NSString *sxN = B.bin("mul", "[1, 1, 1, 1]", sxN0, invSN);
        NSString *syP = B.bin("mul", "[1, 1, 1, 1]", syP0, invSN);
        NSString *syN = B.bin("mul", "[1, 1, 1, 1]", syN0, invSN);

        auto stepSun = [&](NSString *f) -> NSString * {
            NSString *ax = B.bin("add", S1, B.bin("mul", S1, sxP, shX(f, -1)), B.bin("mul", S1, sxN, shX(f, +1)));
            NSString *ay = B.bin("add", S1, B.bin("mul", S1, syP, shY(f, -1)), B.bin("mul", S1, syN, shY(f, +1)));
            return B.bin("add", S1, ax, ay);
        };
        NSString *s1 = stepSun(eff);
        NSString *s2 = stepSun(s1);
        NSString *s3 = stepSun(s2);
        NSString *s4 = stepSun(s3);
        NSString *od = B.clip(S1, B.bin("add", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, eff, @"c_w0"), B.bin("mul", S1, s1, @"c_w1")), B.bin("add", S1, B.bin("mul", S1, s2, @"c_w2"), B.bin("mul", S1, s3, @"c_w3"))), B.bin("mul", S1, s4, @"c_w4")), "z_lo", "od_hi");

        NSString *beer = approxExpNeg(B.bin("mul", S1, od, @"c_bk"));
        NSString *powder = B.bin("sub", S1, @"c_one", approxExpNeg(B.bin("mul", S1, eff, @"c_pk")));
        NSString *sbCl = B.clip("[1, 1, 1, 1]", @"c_sb_raw", "sb_lo", "sb_hi");
        NSString *sunLit = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, beer, B.bin("add", S1, @"c_pbase", B.bin("mul", S1, powder, @"c_pgain"))), sbCl), "z_lo", "l_hi");
        NSString *trans = approxExpNeg(B.bin("mul", S1, eff, @"c_bk"));

        [mil appendFormat:@"        tensor<fp16, [1, 4, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@))[name = string(\"out_cat\")];\n", S, S, dCur, detCur, sunLit, trans];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *res = ane_compile_mil_with_cmd(mil.UTF8String, &wb, 1, (size_t)4 * S * S, 32, errBuf, errBufSize);
        free(blob);
        return res;
    }
}

