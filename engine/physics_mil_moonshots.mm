#import "physics_mil_common.h"

ANEKernel *physics_compile_neural_multigrid_2d(int gridSize, int mode, int postPolishIters, char *errBuf, size_t errBufSize) {
    if (gridSize <= 0 || (mode != 0 && mode != 1)) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid multigrid parameters");
        return NULL;
    }
    @autoreleasepool {
        int S = mil_align32_bounded(gridSize, 2048);
        if (S == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Multigrid size out of range");
            return NULL;
        }
        if (S < 64) S = 64;
        int S1 = S / 2, S2 = S / 4, S3 = S / 8;
        int polish = std::max(1, std::min(48, postPolishIters));

        std::vector<float> lapW = {
            0.0f, -1.0f,  0.0f,
           -1.0f,  4.0f, -1.0f,
            0.0f, -1.0f,  0.0f
        };
        std::vector<float> restW = {
            0.25f, 0.50f, 0.25f,
            0.50f, 1.00f, 0.50f,
            0.25f, 0.50f, 0.25f
        };
        std::vector<float> smW = {
            0.0625f, 0.125f, 0.0625f,
            0.1250f, 0.250f, 0.1250f,
            0.0625f, 0.125f, 0.0625f
        };
        std::vector<float> avgW = {0.25f, 0.25f, 0.25f, 0.25f};
        std::vector<float> upW  = {1.0f, 1.0f, 1.0f, 1.0f};
        std::vector<float> zB   = {0.0f};

        std::vector<std::vector<float>> chunks = {lapW, restW, smW, avgW, upW, zB};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/mg2d.bin", blob, blobBytes};

        char SH0[40], SH1[40], SH2[40], SH3[40];
        snprintf(SH0, sizeof(SH0), "[1, 1, %d, %d]", S, S);
        snprintf(SH1, sizeof(SH1), "[1, 1, %d, %d]", S1, S1);
        snprintf(SH2, sizeof(SH2), "[1, 1, %d, %d]", S2, S2);
        snprintf(SH3, sizeof(SH3), "[1, 1, %d, %d]", S3, S3);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 4, %d, %d]> s_in) {\n", S, S];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        string padSame = const()[name = string(\"padSame\"), val = string(\"same\")];\n"];
        [mil appendString:@"        string padValid = const()[name = string(\"padValid\"), val = string(\"valid\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st1 = const()[name = string(\"st1\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [2]> st2 = const()[name = string(\"st2\"), val = tensor<int32, [2]>([2, 2])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd0 = const()[name = string(\"pd0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        int32 gr1 = const()[name = string(\"gr1\"), val = int32(1)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S, S];
        for (int c = 0; c < 3; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 3, 3]> lapW = const()[name = string(\"lapW\"), val = tensor<fp16, [1, 1, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/mg2d.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[0]];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 3, 3]> restW = const()[name = string(\"restW\"), val = tensor<fp16, [1, 1, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/mg2d.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[1]];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 3, 3]> smW = const()[name = string(\"smW\"), val = tensor<fp16, [1, 1, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/mg2d.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[2]];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 2, 2]> avgW = const()[name = string(\"avgW\"), val = tensor<fp16, [1, 1, 2, 2]>(BLOBFILE(path = string(\"@model_path/weights/mg2d.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[3]];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 2, 2]> upW = const()[name = string(\"upW\"), val = tensor<fp16, [1, 1, 2, 2]>(BLOBFILE(path = string(\"@model_path/weights/mg2d.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[4]];
        [mil appendFormat:@"        tensor<fp16, [1]> zB = const()[name = string(\"zB\"), val = tensor<fp16, [1]>(BLOBFILE(path = string(\"@model_path/weights/mg2d.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[5]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_one", 1.0f); addC("c_w10", 0.25f); addC("c_w08", 0.20f);
        addC("c_wc1", 0.30f); addC("c_wc2", 0.20f);
        [mil appendString:@"        fp16 p_lo = const()[name = string(\"p_lo\"), val = fp16(-2000.0)];\n"];
        [mil appendString:@"        fp16 p_hi = const()[name = string(\"p_hi\"), val = fp16(2000.0)];\n"];
        [mil appendString:@"        fp16 r_lo = const()[name = string(\"r_lo\"), val = fp16(-8000.0)];\n"];
        [mil appendString:@"        fp16 r_hi = const()[name = string(\"r_hi\"), val = fp16(8000.0)];\n"];

        [mil appendFormat:@"        tensor<fp16, %s> p0 = slice_by_size(begin = b0, size = sz1, x = s_in)[name = string(\"s_p\")];\n", SH0];
        [mil appendFormat:@"        tensor<fp16, %s> rhs0 = slice_by_size(begin = b1, size = sz1, x = s_in)[name = string(\"s_rhs\")];\n", SH0];
        [mil appendFormat:@"        tensor<fp16, %s> sol0 = slice_by_size(begin = b2, size = sz1, x = s_in)[name = string(\"s_sol\")];\n", SH0];

        MilSSA B(mil);
        auto convOp = [&](const char *outShp, const char *wName, const char *padNm, const char *stNm, NSString *src) -> NSString * {
            NSString *v = B.fresh("cv");
            [mil appendFormat:@"        tensor<fp16, %s> %@ = conv(bias = zB, dilations = st1, groups = gr1, pad = pd0, pad_type = %s, strides = %s, weight = %s, x = %@)[name = string(\"%@\")];\n",
             outShp, v, padNm, stNm, wName, src, v];
            return v;
        };
        auto upOp = [&](const char *outShp, NSString *src) -> NSString * {
            NSString *u = B.fresh("ct");
            [mil appendFormat:@"        tensor<fp16, %s> %@ = conv_transpose(bias = zB, dilations = st1, groups = gr1, pad = pd0, pad_type = padValid, strides = st2, weight = upW, x = %@)[name = string(\"%@\")];\n",
             outShp, u, src, u];
            return convOp(outShp, "smW", "padSame", "st1", u);
        };
        auto smooth = [&](const char *shp, NSString *p, NSString *rhs, NSString *opn, const char *wConst) -> NSString * {
            NSString *Ap = convOp(shp, "lapW", "padSame", "st1", p);
            NSString *r = B.bin("sub", shp, rhs, Ap);
            return B.clip(shp, B.bin("mul", shp, B.bin("add", shp, p, B.bin("mul", shp, r, [NSString stringWithUTF8String:wConst])), opn), "p_lo", "p_hi");
        };

        NSString *open0 = B.bin("sub", SH0, @"c_one", @"sol0");
        NSString *p = @"p0";

        if (mode == 1) {
            NSString *open1 = convOp(SH1, "avgW", "padValid", "st2", open0);
            NSString *open2 = convOp(SH2, "avgW", "padValid", "st2", open1);
            NSString *open3 = convOp(SH3, "avgW", "padValid", "st2", open2);

            p = smooth(SH0, p, @"rhs0", open0, "c_w08");
            p = smooth(SH0, p, @"rhs0", open0, "c_w08");
            NSString *r0 = B.bin("mul", SH0, B.bin("sub", SH0, @"rhs0", convOp(SH0, "lapW", "padSame", "st1", p)), open0);

            NSString *rhs1 = B.clip(SH1, convOp(SH1, "restW", "padSame", "st2", r0), "r_lo", "r_hi");
            NSString *e1 = B.bin("mul", SH1, B.bin("mul", SH1, rhs1, @"c_w08"), open1);
            e1 = smooth(SH1, e1, rhs1, open1, "c_w08");
            NSString *r1 = B.bin("mul", SH1, B.bin("sub", SH1, rhs1, convOp(SH1, "lapW", "padSame", "st1", e1)), open1);

            NSString *rhs2 = B.clip(SH2, convOp(SH2, "restW", "padSame", "st2", r1), "r_lo", "r_hi");
            NSString *e2 = B.bin("mul", SH2, B.bin("mul", SH2, rhs2, @"c_w08"), open2);
            e2 = smooth(SH2, e2, rhs2, open2, "c_w08");
            NSString *r2 = B.bin("mul", SH2, B.bin("sub", SH2, rhs2, convOp(SH2, "lapW", "padSame", "st1", e2)), open2);

            NSString *rhs3 = B.clip(SH3, convOp(SH3, "restW", "padSame", "st2", r2), "r_lo", "r_hi");
            NSString *e3 = B.bin("mul", SH3, B.bin("mul", SH3, rhs3, @"c_wc1"), open3);
            for (int k = 0; k < 10; k++) {
                e3 = smooth(SH3, e3, rhs3, open3, (k & 1) ? "c_wc2" : "c_wc1");
            }

            e2 = B.clip(SH2, B.bin("mul", SH2, B.bin("add", SH2, e2, upOp(SH2, e3)), open2), "r_lo", "r_hi");
            e2 = smooth(SH2, e2, rhs2, open2, "c_w08");
            e2 = smooth(SH2, e2, rhs2, open2, "c_w08");

            e1 = B.clip(SH1, B.bin("mul", SH1, B.bin("add", SH1, e1, upOp(SH1, e2)), open1), "r_lo", "r_hi");
            e1 = smooth(SH1, e1, rhs1, open1, "c_w08");
            e1 = smooth(SH1, e1, rhs1, open1, "c_w08");

            p = B.clip(SH0, B.bin("mul", SH0, B.bin("add", SH0, p, upOp(SH0, e1)), open0), "p_lo", "p_hi");
        }

        for (int k = 0; k < polish; k++) {
            p = smooth(SH0, p, @"rhs0", open0, "c_w10");
        }

        NSString *resFinal = B.bin("mul", SH0, B.bin("sub", SH0, @"rhs0", convOp(SH0, "lapW", "padSame", "st1", p)), open0);
        NSString *rhsOut = B.bin("mul", SH0, @"rhs0", @"c_one");
        NSString *solOut = B.bin("mul", SH0, @"sol0", @"c_one");

        [mil appendFormat:@"        tensor<fp16, [1, 4, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@))[name = string(\"out_cat\")];\n",
         S, S, p, rhsOut, solOut, resFinal];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *res = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)4 * S * S, errBuf, errBufSize);
        free(blob);
        return res;
    }
}

ANEKernel *physics_compile_qtt_diffusion_128(int rank, int substeps, float alpha, int nsIters, char *errBuf, size_t errBufSize) {
    if (rank <= 0 || !isfinite(alpha)) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid QTT diffusion parameters");
        return NULL;
    }
    @autoreleasepool {
        int R = std::max(8, std::min(16, rank));
        int N = 128;
        int steps = std::max(1, std::min(16, substeps));
        int nsN = std::max(0, std::min(8, nsIters));
        float aSafe = std::max(0.0f, std::min(0.45f, alpha));

        std::vector<float> diffW = {aSafe, 1.0f - 2.0f * aSafe, aSafe};
        std::vector<float> diffB = {0.0f};
        std::vector<float> eye3((size_t)R * R, 0.0f);
        for (int i = 0; i < R; i++) eye3[(size_t)i * R + i] = 3.0f;

        std::vector<std::vector<float>> chunks = {diffW, diffB, eye3};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/qtt128.bin", blob, blobBytes};

        char SM[40], SR[40];
        snprintf(SM, sizeof(SM), "[1, 1, %d, %d]", R, N);
        snprintf(SR, sizeof(SR), "[1, 1, %d, %d]", R, R);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 5, %d, %d]> s_in) {\n", R, N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        string padSame = const()[name = string(\"padSame\"), val = string(\"same\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st1 = const()[name = string(\"st1\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd0 = const()[name = string(\"pd0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        int32 gr1 = const()[name = string(\"gr1\"), val = int32(1)];\n"];
        [mil appendString:@"        tensor<int32, [2]> redHW = const()[name = string(\"redHW\"), val = tensor<int32, [2]>([2, 3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", R, N];
        for (int c = 0; c < 5; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 3]> diffW = const()[name = string(\"diffW\"), val = tensor<fp16, [1, 1, 1, 3]>(BLOBFILE(path = string(\"@model_path/weights/qtt128.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[0]];
        [mil appendFormat:@"        tensor<fp16, [1]> diffB = const()[name = string(\"diffB\"), val = tensor<fp16, [1]>(BLOBFILE(path = string(\"@model_path/weights/qtt128.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[1]];
        [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> c_3I = const()[name = string(\"c_3I\"), val = tensor<fp16, [1, 1, %d, %d]>(BLOBFILE(path = string(\"@model_path/weights/qtt128.bin\"), offset = uint64(%llu)))];\n",
         R, R, R, R, (unsigned long long)offsets[2]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_one", 1.0f); addC("c_half", 0.5f); addC("c_eps", 0.0002f);

        [mil appendFormat:@"        tensor<fp16, %s> ux = slice_by_size(begin = b0, size = sz1, x = s_in)[name = string(\"s_ux\")];\n", SM];
        [mil appendFormat:@"        tensor<fp16, %s> uy = slice_by_size(begin = b1, size = sz1, x = s_in)[name = string(\"s_uy\")];\n", SM];
        [mil appendFormat:@"        tensor<fp16, %s> uz = slice_by_size(begin = b2, size = sz1, x = s_in)[name = string(\"s_uz\")];\n", SM];
        [mil appendFormat:@"        tensor<fp16, %s> glo = slice_by_size(begin = b3, size = sz1, x = s_in)[name = string(\"s_glo\")];\n", SM];
        [mil appendFormat:@"        tensor<fp16, %s> ghi = slice_by_size(begin = b4, size = sz1, x = s_in)[name = string(\"s_ghi\")];\n", SM];

        MilSSA B(mil);
        auto diffStep = [&](NSString *u) -> NSString * {
            NSString *v = B.fresh("df");
            [mil appendFormat:@"        tensor<fp16, %s> %@ = conv(bias = diffB, dilations = st1, groups = gr1, pad = pd0, pad_type = padSame, strides = st1, weight = diffW, x = %@)[name = string(\"%@\")];\n",
             SM, v, u, v];
            return v;
        };
        auto mm = [&](const char *shp, NSString *a, NSString *b, bool tx, bool ty) -> NSString * {
            NSString *v = B.fresh("mm");
            [mil appendFormat:@"        tensor<fp16, %s> %@ = matmul(transpose_x = %s, transpose_y = %s, x = %@, y = %@)[name = string(\"%@\")];\n",
             shp, v, tx ? "tru" : "fls", ty ? "tru" : "fls", a, b, v];
            return v;
        };

        NSString *uX = @"ux", *uY = @"uy", *uZ = @"uz", *gL = @"glo", *gH = @"ghi";
        for (int st = 0; st < steps; st++) {
            uX = diffStep(uX);
            uY = diffStep(uY);
            uZ = diffStep(uZ);
        }

        if (nsN > 0) {
            NSString *maxAbs = B.rmax("[1, 1, 1, 1]", B.un("abs", SM, uX), "redHW");
            NSString *uSc = B.bin("real_div", SM, uX, B.bin("add", "[1, 1, 1, 1]", maxAbs, @"c_eps"));
            NSString *nrm2 = B.rsum("[1, 1, 1, 1]", B.bin("mul", SM, uSc, uSc), "redHW");
            NSString *invN = B.bin("real_div", "[1, 1, 1, 1]", @"c_one", B.un("sqrt", "[1, 1, 1, 1]", B.bin("add", "[1, 1, 1, 1]", nrm2, @"c_eps")));
            NSString *Q = B.bin("mul", SM, uSc, invN);
            for (int it = 0; it < nsN; it++) {
                NSString *gram = mm(SR, Q, Q, false, true);
                NSString *d3 = B.bin("sub", SR, @"c_3I", gram);
                Q = B.bin("mul", SM, mm(SM, d3, Q, false, false), @"c_half");
            }
            NSString *Rmat = mm(SR, uX, Q, false, true);
            gL = mm(SM, Rmat, gL, true, false);
            gH = mm(SM, Rmat, gH, true, false);
            uX = Q;
        } else {
            gL = B.bin("mul", SM, gL, @"c_one");
            gH = B.bin("mul", SM, gH, @"c_one");
        }

        [mil appendFormat:@"        tensor<fp16, [1, 5, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@))[name = string(\"out_cat\")];\n",
         R, N, uX, uY, uZ, gL, gH];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *res = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)5 * R * N, errBuf, errBufSize);
        free(blob);
        return res;
    }
}

ANEKernel *physics_compile_koopman_phnn_coupler(int numPorts, int substeps, float dt, char *errBuf, size_t errBufSize) {
    if (numPorts <= 0 || !isfinite(dt) || dt <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid Koopman/pHNN coupler parameters");
        return NULL;
    }
    @autoreleasepool {
        int N = mil_align32_bounded(numPorts, 4096);
        if (N == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Koopman/pHNN port count out of range");
            return NULL;
        }
        int steps = std::max(1, std::min(8, substeps));

        std::vector<float> K(64, 0.0f);
        for (int i = 0; i < 8; i++) K[i * 8 + i] = 1.0f;
        const int pairs[6][2] = {{0,1},{2,3},{4,5},{6,7},{0,4},{1,5}};
        const float angs[6] = {0.18f, 0.23f, 0.14f, 0.21f, 0.11f, 0.09f};
        for (int p = 0; p < 6; p++) {
            int a = pairs[p][0], b = pairs[p][1];
            float c = cosf(angs[p]), s = sinf(angs[p]);
            std::vector<float> nxt = K;
            for (int col = 0; col < 8; col++) {
                nxt[a * 8 + col] = c * K[a * 8 + col] - s * K[b * 8 + col];
                nxt[b * 8 + col] = s * K[a * 8 + col] + c * K[b * 8 + col];
            }
            K = nxt;
        }
        for (int i = 0; i < 64; i++) K[i] *= 0.992f;
        std::vector<float> kBias(8, 0.0f);

        std::vector<std::vector<float>> chunks = {K, kBias};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/koop_phnn.bin", blob, blobBytes};

        char SN[40], S8[40];
        snprintf(SN, sizeof(SN), "[1, 1, 1, %d]", N);
        snprintf(S8, sizeof(S8), "[1, 8, 1, %d]", N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 16, 1, %d]> a_state, tensor<fp16, [1, 1, 1, 32]> b_cmd) {\n", N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        string padValid = const()[name = string(\"padValid\"), val = string(\"valid\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st1 = const()[name = string(\"st1\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd0 = const()[name = string(\"pd0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        int32 gr1 = const()[name = string(\"gr1\"), val = int32(1)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendString:@"        tensor<int32, [4]> szc = const()[name = string(\"szc\"), val = tensor<int32, [4]>([1, 1, 1, 1])];\n"];
        for (int c = 0; c < 14; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];
        [mil appendString:@"        tensor<int32, [4]> cb4 = const()[name = string(\"cb4\"), val = tensor<int32, [4]>([0, 0, 0, 4])];\n"];

        [mil appendFormat:@"        tensor<fp16, [8, 8, 1, 1]> kw = const()[name = string(\"kw\"), val = tensor<fp16, [8, 8, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/koop_phnn.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[0]];
        [mil appendFormat:@"        tensor<fp16, [8]> kb = const()[name = string(\"kb\"), val = tensor<fp16, [8]>(BLOBFILE(path = string(\"@model_path/weights/koop_phnn.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[1]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_dt", dt); addC("c_hdt", 0.5f * dt); addC("c_half", 0.5f); addC("c_one", 1.0f);
        addC("c_eps", 0.0001f); addC("c_inj", 0.08f);
        [mil appendString:@"        fp16 d_lo = const()[name = string(\"d_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 d_hi = const()[name = string(\"d_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 s_lo = const()[name = string(\"s_lo\"), val = fp16(-64.0)];\n"];
        [mil appendString:@"        fp16 s_hi = const()[name = string(\"s_hi\"), val = fp16(64.0)];\n"];

        const char *cNames[14] = {"qs","ps","ks","ims","qf","pf","kf","imf","tu","tv","tt","tw","gc","dr"};
        for (int c = 0; c < 14; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = a_state)[name = string(\"s_%s\")];\n", SN, cNames[c], c, cNames[c]];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> u_ext = slice_by_size(begin = cb4, size = szc, x = b_cmd)[name = string(\"s_uext\")];\n"];

        MilSSA B(mil);
        NSString *imsP = B.un("relu", SN, @"ims");
        NSString *imfP = B.un("relu", SN, @"imf");
        NSString *sqMs = B.un("sqrt", SN, B.bin("add", SN, imsP, @"c_eps"));
        NSString *sqMf = B.un("sqrt", SN, B.bin("add", SN, imfP, @"c_eps"));
        NSString *invSqMs = B.bin("real_div", SN, @"c_one", sqMs);
        NSString *invSqMf = B.bin("real_div", SN, @"c_one", sqMf);
        NSString *theta = B.bin("mul", SN, B.bin("mul", SN, @"gc", B.bin("mul", SN, sqMs, sqMf)), @"c_dt");
        NSString *cTh = B.un("cos", SN, theta);
        NSString *sTh = B.un("sin", SN, theta);
        NSString *rPos = B.bin("mul", SN, @"dr", @"dr");
        NSString *dmpF = B.clip(SN, B.bin("sub", SN, @"c_one", B.bin("mul", SN, rPos, @"c_dt")), "d_lo", "d_hi");

        NSString *uHdt = B.bin("mul", "[1, 1, 1, 1]", @"u_ext", @"c_hdt");
        NSString *qs = @"qs", *ps = @"ps", *qf = @"qf", *pf = @"pf";
        NSString *tu = @"tu", *tv = @"tv", *tt = @"tt", *tw = @"tw";

        for (int st = 0; st < steps; st++) {
            ps = B.bin("sub", SN, ps, B.bin("mul", SN, B.bin("mul", SN, @"ks", qs), @"c_hdt"));
            pf = B.bin("add", SN, B.bin("sub", SN, pf, B.bin("mul", SN, B.bin("mul", SN, @"kf", qf), @"c_hdt")), uHdt);

            qs = B.clip(SN, B.bin("add", SN, qs, B.bin("mul", SN, B.bin("mul", SN, ps, imsP), @"c_dt")), "s_lo", "s_hi");
            qf = B.clip(SN, B.bin("add", SN, qf, B.bin("mul", SN, B.bin("mul", SN, pf, imfP), @"c_dt")), "s_lo", "s_hi");

            ps = B.clip(SN, B.bin("sub", SN, ps, B.bin("mul", SN, B.bin("mul", SN, @"ks", qs), @"c_hdt")), "s_lo", "s_hi");
            pf = B.clip(SN, B.bin("add", SN, B.bin("sub", SN, pf, B.bin("mul", SN, B.bin("mul", SN, @"kf", qf), @"c_hdt")), uHdt), "s_lo", "s_hi");

            NSString *ws = B.bin("mul", SN, ps, sqMs);
            NSString *wf = B.bin("mul", SN, pf, sqMf);
            NSString *wScale = B.bin("add", SN, B.bin("maximum", SN, B.un("abs", SN, ws), B.un("abs", SN, wf)), @"c_eps");
            NSString *wsS = B.bin("real_div", SN, ws, wScale);
            NSString *wfS = B.bin("real_div", SN, wf, wScale);
            NSString *ek0 = B.bin("add", SN, B.bin("mul", SN, wsS, wsS), B.bin("mul", SN, wfS, wfS));
            NSString *wsR = B.bin("add", SN, B.bin("mul", SN, cTh, wsS), B.bin("mul", SN, sTh, wfS));
            NSString *wfR = B.bin("sub", SN, B.bin("mul", SN, cTh, wfS), B.bin("mul", SN, sTh, wsS));
            NSString *ek1 = B.bin("add", SN, B.bin("mul", SN, wsR, wsR), B.bin("mul", SN, wfR, wfR));
            NSString *pScale = B.clip(SN, B.un("sqrt", SN, B.bin("real_div", SN, B.bin("add", SN, ek0, @"c_eps"), B.bin("add", SN, ek1, @"c_eps"))), "d_lo", "d_hi");
            NSString *wsN = B.bin("mul", SN, B.bin("mul", SN, wsR, pScale), wScale);
            NSString *wfN = B.bin("mul", SN, B.bin("mul", SN, wfR, pScale), wScale);
            ps = B.clip(SN, B.bin("mul", SN, B.bin("mul", SN, wsN, invSqMs), dmpF), "s_lo", "s_hi");
            pf = B.clip(SN, B.bin("mul", SN, B.bin("mul", SN, wfN, invSqMf), dmpF), "s_lo", "s_hi");

            NSString *sTu = B.un("sin", SN, tu), *sTv = B.un("sin", SN, tv);
            NSString *sTt = B.un("sin", SN, tt), *sTw = B.un("sin", SN, tw);
            NSString *zIn = B.fresh("zin");
            [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, %@, %@))[name = string(\"%@\")];\n",
             S8, zIn, tu, tv, tt, tw, sTu, sTv, sTt, sTw, zIn];
            NSString *zOut = B.fresh("zout");
            [mil appendFormat:@"        tensor<fp16, %s> %@ = conv(bias = kb, dilations = st1, groups = gr1, pad = pd0, pad_type = padValid, strides = st1, weight = kw, x = %@)[name = string(\"%@\")];\n",
             S8, zOut, zIn, zOut];
            NSString *z0 = B.fresh("z0"), *z1 = B.fresh("z1"), *z2 = B.fresh("z2"), *z3 = B.fresh("z3");
            [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = b0, size = sz1, x = %@)[name = string(\"%@\")];\n", SN, z0, zOut, z0];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = b1, size = sz1, x = %@)[name = string(\"%@\")];\n", SN, z1, zOut, z1];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = b2, size = sz1, x = %@)[name = string(\"%@\")];\n", SN, z2, zOut, z2];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = slice_by_size(begin = b3, size = sz1, x = %@)[name = string(\"%@\")];\n", SN, z3, zOut, z3];
            NSString *inj = B.bin("mul", SN, B.un("sin", SN, pf), @"c_inj");
            tu = B.clip(SN, B.bin("add", SN, z0, inj), "s_lo", "s_hi");
            tv = B.clip(SN, z1, "s_lo", "s_hi");
            tt = B.clip(SN, z2, "s_lo", "s_hi");
            tw = B.clip(SN, z3, "s_lo", "s_hi");
        }

        NSString *hqS = B.bin("mul", SN, @"ks", B.bin("mul", SN, B.bin("mul", SN, qs, @"c_half"), qs));
        NSString *hpS = B.bin("mul", SN, @"ims", B.bin("mul", SN, B.bin("mul", SN, ps, @"c_half"), ps));
        NSString *hSol = B.bin("add", SN, hqS, hpS);
        NSString *hqF = B.bin("mul", SN, @"kf", B.bin("mul", SN, B.bin("mul", SN, qf, @"c_half"), qf));
        NSString *hpF = B.bin("mul", SN, @"imf", B.bin("mul", SN, B.bin("mul", SN, pf, @"c_half"), pf));
        NSString *hFld = B.bin("add", SN, hqF, hpF);
        NSString *hTot = B.bin("add", SN, hSol, hFld);
        NSString *eTurb = B.bin("add", SN, B.bin("mul", SN, B.bin("mul", SN, tu, @"c_half"), tu), B.bin("mul", SN, B.bin("mul", SN, tv, @"c_half"), tv));

        NSString *ksO = B.bin("mul", SN, @"ks", @"c_one");
        NSString *imsO = B.bin("mul", SN, @"ims", @"c_one");
        NSString *kfO = B.bin("mul", SN, @"kf", @"c_one");
        NSString *imfO = B.bin("mul", SN, @"imf", @"c_one");
        NSString *gcO = B.bin("mul", SN, @"gc", @"c_one");
        NSString *drO = B.bin("mul", SN, @"dr", @"c_one");

        [mil appendFormat:@"        tensor<fp16, [1, 16, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@))[name = string(\"out_cat\")];\n",
         N, qs, ps, ksO, imsO, qf, pf, kfO, imfO, tu, tv, tt, tw, gcO, drO, hTot, eTurb];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *res = ane_compile_mil_with_cmd(mil.UTF8String, &wb, 1, (size_t)16 * N, 32, errBuf, errBufSize);
        free(blob);
        return res;
    }
}

ANEKernel *physics_compile_parareal_fine_batch_2d(int gridSize, int numSlices, int fineSubsteps, float alpha, char *errBuf, size_t errBufSize) {
    if (gridSize <= 0 || numSlices <= 0 || !isfinite(alpha)) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid Parareal fine batch parameters");
        return NULL;
    }
    @autoreleasepool {
        int S = mil_align32_bounded(gridSize, 2048);
        if (S == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Parareal fine grid size out of range");
            return NULL;
        }
        int K = std::max(1, std::min(8, numSlices));
        int steps = std::max(1, std::min(16, fineSubsteps));

        std::vector<float> fw((size_t)K * 9, 0.0f);
        float a = std::max(0.01f, std::min(0.22f, alpha));
        const float k3[9] = {
            0.0f, a, 0.0f,
            a, 1.0f - 4.0f * a, a,
            0.0f, a, 0.0f
        };
        for (int c = 0; c < K; c++)
            for (int j = 0; j < 9; j++) fw[(size_t)c * 9 + j] = k3[j];
        std::vector<float> fb(K, 0.0f);

        std::vector<std::vector<float>> chunks = {fw, fb};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/parafine.bin", blob, blobBytes};

        char SK[40];
        snprintf(SK, sizeof(SK), "[1, %d, %d, %d]", K, S, S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, %s> s_in) {\n", SK];
        [mil appendString:@"        string padSame = const()[name = string(\"padSame\"), val = string(\"same\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st1 = const()[name = string(\"st1\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd0 = const()[name = string(\"pd0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendFormat:@"        int32 grK = const()[name = string(\"grK\"), val = int32(%d)];\n", K];
        [mil appendFormat:@"        tensor<fp16, [%d, 1, 3, 3]> fw = const()[name = string(\"fw\"), val = tensor<fp16, [%d, 1, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/parafine.bin\"), offset = uint64(%llu)))];\n",
         K, K, (unsigned long long)offsets[0]];
        [mil appendFormat:@"        tensor<fp16, [%d]> fb = const()[name = string(\"fb\"), val = tensor<fp16, [%d]>(BLOBFILE(path = string(\"@model_path/weights/parafine.bin\"), offset = uint64(%llu)))];\n",
         K, K, (unsigned long long)offsets[1]];

        NSString *u = @"s_in";
        for (int st = 0; st < steps; st++) {
            NSString *nxt = [NSString stringWithFormat:@"u_%d", st];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = conv(bias = fb, dilations = st1, groups = grK, pad = pd0, pad_type = padSame, strides = st1, weight = fw, x = %@)[name = string(\"%@\")];\n",
             SK, nxt, u, nxt];
            u = nxt;
        }
        [mil appendFormat:@"    } -> (%@);\n}\n", u];

        ANEKernel *res = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)K * S * S, errBuf, errBufSize);
        free(blob);
        return res;
    }
}

ANEKernel *physics_compile_parareal_coarse_2d(int gridSize, float alphaCoarse, char *errBuf, size_t errBufSize) {
    if (gridSize <= 0 || !isfinite(alphaCoarse)) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid Parareal coarse parameters");
        return NULL;
    }
    @autoreleasepool {
        int S = mil_align32_bounded(gridSize, 2048);
        if (S == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Parareal coarse grid size out of range");
            return NULL;
        }
        float a = std::max(0.01f, std::min(0.22f, alphaCoarse));
        std::vector<float> cw = {
            0.0f, a, 0.0f,
            a, 1.0f - 4.0f * a, a,
            0.0f, a, 0.0f
        };
        std::vector<float> cb = {0.0f};
        std::vector<std::vector<float>> chunks = {cw, cb};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/paracoarse.bin", blob, blobBytes};

        char SS[40];
        snprintf(SS, sizeof(SS), "[1, 1, %d, %d]", S, S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, %s> s_in) {\n", SS];
        [mil appendString:@"        string padSame = const()[name = string(\"padSame\"), val = string(\"same\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st1 = const()[name = string(\"st1\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd0 = const()[name = string(\"pd0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        int32 gr1 = const()[name = string(\"gr1\"), val = int32(1)];\n"];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 3, 3]> cw = const()[name = string(\"cw\"), val = tensor<fp16, [1, 1, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/paracoarse.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[0]];
        [mil appendFormat:@"        tensor<fp16, [1]> cb = const()[name = string(\"cb\"), val = tensor<fp16, [1]>(BLOBFILE(path = string(\"@model_path/weights/paracoarse.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[1]];
        [mil appendFormat:@"        tensor<fp16, %s> u0 = conv(bias = cb, dilations = st1, groups = gr1, pad = pd0, pad_type = padSame, strides = st1, weight = cw, x = s_in)[name = string(\"u0\")];\n", SS];
        [mil appendFormat:@"        tensor<fp16, %s> u1 = conv(bias = cb, dilations = st1, groups = gr1, pad = pd0, pad_type = padSame, strides = st1, weight = cw, x = u0)[name = string(\"u1\")];\n", SS];
        [mil appendString:@"    } -> (u1);\n}\n"];

        ANEKernel *res = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)S * S, errBuf, errBufSize);
        free(blob);
        return res;
    }
}

ANEKernel *physics_compile_radiative_gi_2d(int gridSize, int bounces, float decay, char *errBuf, size_t errBufSize) {
    if (gridSize <= 0 || !isfinite(decay)) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid radiative GI parameters");
        return NULL;
    }
    @autoreleasepool {
        int S = mil_align32_bounded(gridSize, 2048);
        if (S == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Radiative GI grid size out of range");
            return NULL;
        }
        int steps = std::max(2, std::min(12, bounces));

        std::vector<float> diffW(3 * 9, 0.0f);
        const float k3[9] = {
            0.0625f, 0.1875f, 0.0625f,
            0.1875f, 0.0000f, 0.1875f,
            0.0625f, 0.1875f, 0.0625f
        };
        for (int c = 0; c < 3; c++)
            for (int j = 0; j < 9; j++) diffW[(size_t)c * 9 + j] = k3[j];
        std::vector<float> diffB(3, 0.0f);

        std::vector<std::vector<float>> chunks = {diffW, diffB};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/radgi2d.bin", blob, blobBytes};

        char SS[40], S3[40];
        snprintf(SS, sizeof(SS), "[1, 1, %d, %d]", S, S);
        snprintf(S3, sizeof(S3), "[1, 3, %d, %d]", S, S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 8, %d, %d]> s_in) {\n", S, S];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        string padSame = const()[name = string(\"padSame\"), val = string(\"same\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st1 = const()[name = string(\"st1\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd0 = const()[name = string(\"pd0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        int32 gr3 = const()[name = string(\"gr3\"), val = int32(3)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S, S];
        [mil appendFormat:@"        tensor<int32, [4]> sz3 = const()[name = string(\"sz3\"), val = tensor<int32, [4]>([1, 3, %d, %d])];\n", S, S];
        [mil appendString:@"        tensor<int32, [4]> b0 = const()[name = string(\"b0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b3 = const()[name = string(\"b3\"), val = tensor<int32, [4]>([0, 3, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b6 = const()[name = string(\"b6\"), val = tensor<int32, [4]>([0, 6, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b7 = const()[name = string(\"b7\"), val = tensor<int32, [4]>([0, 7, 0, 0])];\n"];

        [mil appendFormat:@"        tensor<fp16, [3, 1, 3, 3]> dw = const()[name = string(\"dw\"), val = tensor<fp16, [3, 1, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/radgi2d.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[0]];
        [mil appendFormat:@"        tensor<fp16, [3]> db = const()[name = string(\"db\"), val = tensor<fp16, [3]>(BLOBFILE(path = string(\"@model_path/weights/radgi2d.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[1]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        float safeDecay = fmaxf(0.0f, fminf(0.999f, decay));
        addC("c_one", 1.0f); addC("c_dec", safeDecay);
        [mil appendString:@"        fp16 l_lo = const()[name = string(\"l_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 l_hi = const()[name = string(\"l_hi\"), val = fp16(16.0)];\n"];

        [mil appendFormat:@"        tensor<fp16, %s> rad = slice_by_size(begin = b0, size = sz3, x = s_in)[name = string(\"s_rad\")];\n", S3];
        [mil appendFormat:@"        tensor<fp16, %s> emi = slice_by_size(begin = b3, size = sz3, x = s_in)[name = string(\"s_emi\")];\n", S3];
        [mil appendFormat:@"        tensor<fp16, %s> wall = slice_by_size(begin = b6, size = sz1, x = s_in)[name = string(\"s_wall\")];\n", SS];
        [mil appendFormat:@"        tensor<fp16, %s> alb = slice_by_size(begin = b7, size = sz1, x = s_in)[name = string(\"s_alb\")];\n", SS];

        MilSSA B(mil);
        NSString *openM = B.bin("sub", SS, @"c_one", @"wall");
        NSString *trans = B.bin("mul", SS, B.bin("mul", SS, openM, @"c_dec"), @"alb");
        NSString *L = @"rad";
        for (int st = 0; st < steps; st++) {
            NSString *bl = B.fresh("gi");
            [mil appendFormat:@"        tensor<fp16, %s> %@ = conv(bias = db, dilations = st1, groups = gr3, pad = pd0, pad_type = padSame, strides = st1, weight = dw, x = %@)[name = string(\"%@\")];\n",
             S3, bl, L, bl];
            L = B.clip(S3, B.bin("add", S3, @"emi", B.bin("mul", S3, bl, trans)), "l_lo", "l_hi");
        }

        NSString *emiO = B.bin("mul", S3, @"emi", @"c_one");
        NSString *wallO = B.bin("mul", SS, @"wall", @"c_one");
        NSString *albO = B.bin("mul", SS, @"alb", @"c_one");

        [mil appendFormat:@"        tensor<fp16, [1, 8, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@))[name = string(\"out_cat\")];\n",
         S, S, L, emiO, wallO, albO];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *res = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)8 * S * S, errBuf, errBufSize);
        free(blob);
        return res;
    }
}
