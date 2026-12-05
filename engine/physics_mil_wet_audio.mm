#import "physics_mil_common.h"

ANEKernel *physics_compile_wet_body_film_3d(int gridSize, int substeps, float gravFlow, float evapRate, float dripThresh, char *errBuf, size_t errBufSize) {
    if (gridSize <= 0 || !mil_all_finite({gravFlow, evapRate, dripThresh})) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid wet body film parameters");
        return NULL;
    }
    @autoreleasepool {
        int S = mil_align32_bounded(gridSize, 2048);
        if (S == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Wet body film grid size out of range");
            return NULL;
        }
        int steps = std::max(1, std::min(6, substeps));

        std::vector<std::vector<float>> chunks = {
            std::vector<float>((size_t)S, 0.0f),
            std::vector<float>((size_t)S, 0.0f),
        };
        std::vector<uint64_t> offs;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offs, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/wetbody_z.bin", blob, blobBytes};

        char SS[40], SH[40], SV[40], SCOL[40], SROW[40];
        snprintf(SS, sizeof(SS), "[1, 1, %d, %d]", S, S);
        snprintf(SH, sizeof(SH), "[1, 1, %d, %d]", S, S - 1);
        snprintf(SV, sizeof(SV), "[1, 1, %d, %d]", S - 1, S);
        snprintf(SCOL, sizeof(SCOL), "[1, 1, %d, 1]", S);
        snprintf(SROW, sizeof(SROW), "[1, 1, 1, %d]", S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 8, %d, %d]> s_in) {\n", S, S];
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
        for (int c = 0; c < 8; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

        [mil appendFormat:@"        tensor<fp16, %s> zCol = const()[name = string(\"zCol\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/wetbody_z.bin\"), offset = uint64(%llu)))];\n", SCOL, SCOL, (unsigned long long)offs[0]];
        [mil appendFormat:@"        tensor<fp16, %s> zRow = const()[name = string(\"zRow\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/wetbody_z.bin\"), offset = uint64(%llu)))];\n", SROW, SROW, (unsigned long long)offs[1]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_gflw", gravFlow);
        addC("c_lat", 0.08f);
        addC("c_pin", 0.12f);
        addC("c_evap", evapRate);
        addC("c_evbase", 0.15f);
        addC("c_dthr", dripThresh);
        addC("c_drat", 0.35f);
        addC("c_q24", 0.24f);
        addC("c_mudry", 0.85f);
        addC("c_mudrp", 0.71f);
        addC("c_muks", 8.0f);
        addC("c_zero", 0.0f);
        addC("c_neg1", -1.0f);
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 h_hi = const()[name = string(\"h_hi\"), val = fp16(4.0)];\n"];

        const char *cNames[6] = {"hf","vxf","vyf","slope","rough","temps"};
        for (int c = 0; c < 6; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = szS, x = s_in)[name = string(\"s_%s\")];\n", SS, cNames[c], c, cNames[c]];

        MilSSA B(mil);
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
        auto padH = [&](NSString *fH, bool leftZero) -> NSString * {
            NSString *o = [NSString stringWithFormat:@"v%d", B.id++];
            if (leftZero)
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax3, interleave = fls, values = (zCol, %@))[name = string(\"%@\")];\n", SS, o, fH, o];
            else
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax3, interleave = fls, values = (%@, zCol))[name = string(\"%@\")];\n", SS, o, fH, o];
            return o;
        };
        auto padV = [&](NSString *fV, bool topZero) -> NSString * {
            NSString *o = [NSString stringWithFormat:@"v%d", B.id++];
            if (topZero)
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax2, interleave = fls, values = (zRow, %@))[name = string(\"%@\")];\n", SS, o, fV, o];
            else
                [mil appendFormat:@"        tensor<fp16, %s> %@ = concat(axis = ax2, interleave = fls, values = (%@, zRow))[name = string(\"%@\")];\n", SS, o, fV, o];
            return o;
        };

        NSString *hf = B.clip(SS, @"hf", "z_lo", "h_hi"), *vx = @"vxf", *vy = @"vyf", *dripAcc = @"c_zero";
        NSString *pinMap = B.bin("mul", SS, @"rough", @"c_pin");
        NSString *evMap = B.bin("mul", SS, @"c_evap", B.un("relu", SS, B.bin("add", SS, @"c_evbase", @"temps")));

        for (int st = 0; st < steps; st++) {
            NSString *mob = B.un("relu", SS, B.bin("sub", SS, hf, pinMap));

            NSString *mT = sliceV(mob, false), *sT = sliceV(@"slope", false), *hT = sliceV(hf, false);
            NSString *hB = sliceV(hf, true);
            NSString *fDownRaw = B.bin("add", SV, B.bin("mul", SV, B.bin("mul", SV, mT, B.un("relu", SV, sT)), @"c_gflw"),
                                                  B.bin("mul", SV, B.un("relu", SV, B.bin("sub", SV, hT, hB)), @"c_lat"));
            NSString *fDown = B.bin("minimum", SV, fDownRaw, B.bin("mul", SV, hT, @"c_q24"));
            NSString *fUp = B.bin("minimum", SV, B.bin("mul", SV, B.un("relu", SV, B.bin("sub", SV, hB, hT)), @"c_lat"), B.bin("mul", SV, hB, @"c_q24"));
            NSString *fV = B.bin("sub", SV, fDown, fUp);
            NSString *divY = B.bin("sub", SS, padV(fV, true), padV(fV, false));

            NSString *hL = sliceH(hf, false), *hR = sliceH(hf, true);
            NSString *fLR = B.bin("minimum", SH, B.bin("mul", SH, B.un("relu", SH, B.bin("sub", SH, hL, hR)), @"c_lat"), B.bin("mul", SH, hL, @"c_q24"));
            NSString *fRL = B.bin("minimum", SH, B.bin("mul", SH, B.un("relu", SH, B.bin("sub", SH, hR, hL)), @"c_lat"), B.bin("mul", SH, hR, @"c_q24"));
            NSString *fH = B.bin("sub", SH, fLR, fRL);
            NSString *divX = B.bin("sub", SS, padH(fH, true), padH(fH, false));

            NSString *hMoved = B.un("relu", SS, B.bin("add", SS, hf, B.bin("add", SS, divX, divY)));
            NSString *dripStep = B.bin("mul", SS, B.un("relu", SS, B.bin("sub", SS, hMoved, @"c_dthr")), @"c_drat");
            dripAcc = B.bin("add", SS, dripAcc, dripStep);
            hf = B.clip(SS, B.un("relu", SS, B.bin("sub", SS, B.bin("sub", SS, hMoved, dripStep), evMap)), "z_lo", "h_hi");
            vx = padH(fH, false);
            vy = padV(fV, false);
        }

        NSString *wetFrac = B.clip(SS, B.bin("mul", SS, hf, @"c_muks"), "z_lo", "o_hi");
        NSString *muOut = B.bin("add", SS, B.negate(SS, B.bin("mul", SS, wetFrac, @"c_mudrp"), @"c_neg1"), @"c_mudry");

        [mil appendFormat:@"        tensor<fp16, [1, 8, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, slope, rough, temps, %@, %@))[name = string(\"out_cat\")];\n",
         S, S, hf, vx, vy, dripAcc, muOut];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *res = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)8 * S * S, errBuf, errBufSize);
        free(blob);
        return res;
    }
}

ANEKernel *physics_compile_wet_cloth_3d(int gridN, int substeps, float dt, float kSpring, float gravity, float wickRate, char *errBuf, size_t errBufSize) {
    if (gridN <= 0 || !mil_all_finite({dt, kSpring, gravity, wickRate}) || dt <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid wet cloth parameters");
        return NULL;
    }
    @autoreleasepool {
        int S = mil_align32_bounded(gridN, 2048);
        if (S == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Wet cloth grid size out of range");
            return NULL;
        }
        int steps = std::max(1, std::min(6, substeps));

        std::vector<float> lapW(3 * 3 * 3, 0.0f);
        const float lk[9] = {0.25f, 1.0f, 0.25f, 1.0f, -5.0f, 1.0f, 0.25f, 1.0f, 0.25f};
        for (int c = 0; c < 3; c++)
            for (int k = 0; k < 9; k++) lapW[c * 9 + k] = lk[k] * kSpring * dt;
        std::vector<float> lapB(3, 0.0f);

        std::vector<float> wickW(9, 0.0f);
        const float wk[9] = {0.0f, 0.25f, 0.0f, 0.25f, -1.0f, 0.25f, 0.0f, 0.25f, 0.0f};
        for (int k = 0; k < 9; k++) wickW[k] = wk[k] * wickRate;
        std::vector<float> wickB(1, 0.0f);

        std::vector<std::vector<float>> chunks = {lapW, lapB, wickW, wickB};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/wetcloth.bin", blob, blobBytes};

        char SS[40], S3[40];
        snprintf(SS, sizeof(SS), "[1, 1, %d, %d]", S, S);
        snprintf(S3, sizeof(S3), "[1, 3, %d, %d]", S, S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 10, %d, %d]> s_in) {\n", S, S];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        string padSame = const()[name = string(\"padSame\"), val = string(\"same\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st1 = const()[name = string(\"st1\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd0 = const()[name = string(\"pd0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        int32 gr1 = const()[name = string(\"gr1\"), val = int32(1)];\n"];
        [mil appendString:@"        int32 gr3 = const()[name = string(\"gr3\"), val = int32(3)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S, S];
        [mil appendFormat:@"        tensor<int32, [4]> sz3 = const()[name = string(\"sz3\"), val = tensor<int32, [4]>([1, 3, %d, %d])];\n", S, S];
        const int wcBIdx[5] = {0, 3, 6, 7, 8};
        for (int k = 0; k < 5; k++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", wcBIdx[k], wcBIdx[k], wcBIdx[k]];

        [mil appendFormat:@"        tensor<fp16, [3, 1, 3, 3]> lw = const()[name = string(\"lw\"), val = tensor<fp16, [3, 1, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/wetcloth.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[0]];
        [mil appendFormat:@"        tensor<fp16, [3]> lb = const()[name = string(\"lb\"), val = tensor<fp16, [3]>(BLOBFILE(path = string(\"@model_path/weights/wetcloth.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[1]];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 3, 3]> ww = const()[name = string(\"ww\"), val = tensor<fp16, [1, 1, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/wetcloth.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[2]];
        [mil appendFormat:@"        tensor<fp16, [1]> wb0 = const()[name = string(\"wb0\"), val = tensor<fp16, [1]>(BLOBFILE(path = string(\"@model_path/weights/wetcloth.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[3]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_dt", dt); addC("c_ngdt", -gravity * dt);
        addC("c_wmass", 1.8f); addC("c_one", 1.0f); addC("c_dmp", 0.991f); addC("c_100", 100.0f);
        addC("c_cling", 0.22f); addC("c_dthr", 0.85f); addC("c_drat", 0.25f);
        [mil appendString:@"        tensor<fp16, [1, 3, 1, 1]> c_gvec = const()[name = string(\"c_gvec\"), val = tensor<fp16, [1, 3, 1, 1]>([[[[0.0]], [[-1.0]], [[0.0]]]])];\n"];
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-12.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(12.0)];\n"];
        [mil appendString:@"        fp16 p_lo = const()[name = string(\"p_lo\"), val = fp16(-4.0)];\n"];
        [mil appendString:@"        fp16 p_hi = const()[name = string(\"p_hi\"), val = fp16(4.0)];\n"];

        [mil appendFormat:@"        tensor<fp16, %s> pos = slice_by_size(begin = b0, size = sz3, x = s_in)[name = string(\"s_pos\")];\n", S3];
        [mil appendFormat:@"        tensor<fp16, %s> vel = slice_by_size(begin = b3, size = sz3, x = s_in)[name = string(\"s_vel\")];\n", S3];
        [mil appendFormat:@"        tensor<fp16, %s> wet = slice_by_size(begin = b6, size = sz1, x = s_in)[name = string(\"s_wet\")];\n", SS];
        [mil appendFormat:@"        tensor<fp16, %s> invm = slice_by_size(begin = b7, size = sz1, x = s_in)[name = string(\"s_im\")];\n", SS];
        [mil appendFormat:@"        tensor<fp16, %s> bprox = slice_by_size(begin = b8, size = sz1, x = s_in)[name = string(\"s_bp\")];\n", SS];

        MilSSA B(mil);
        NSString *pC = @"pos", *vC = @"vel", *wC = @"wet", *dripC = @"c_zero";
        addC("c_zero", 0.0f);
        NSString *isDyn = B.clip(SS, B.bin("mul", SS, B.un("relu", SS, @"invm"), @"c_100"), "z_lo", "o_hi");

        for (int st = 0; st < steps; st++) {
            NSString *dw = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = conv(bias = wb0, dilations = st1, groups = gr1, pad = pd0, pad_type = padSame, strides = st1, weight = ww, x = %@)[name = string(\"%@\")];\n",
             SS, dw, wC, dw];
            NSString *wNext = B.clip(SS, B.bin("add", SS, wC, dw), "z_lo", "o_hi");
            NSString *dr = B.bin("mul", SS, B.un("relu", SS, B.bin("sub", SS, wNext, @"c_dthr")), @"c_drat");
            dripC = B.bin("add", SS, dripC, dr);
            wC = B.bin("sub", SS, wNext, dr);

            NSString *spr = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = conv(bias = lb, dilations = st1, groups = gr3, pad = pd0, pad_type = padSame, strides = st1, weight = lw, x = %@)[name = string(\"%@\")];\n",
             S3, spr, pC, spr];

            NSString *massMul = B.bin("add", SS, @"c_one", B.bin("mul", SS, wC, @"c_wmass"));
            NSString *invMEff = B.bin("real_div", SS, @"invm", massMul);
            NSString *gravScale = B.bin("mul", SS, B.bin("mul", SS, isDyn, massMul), @"c_ngdt");
            NSString *grav3 = B.bin("mul", S3, @"c_gvec", B.bin("sub", SS, @"c_zero", gravScale));

            NSString *clingDmp = B.bin("sub", SS, @"c_dmp", B.bin("mul", SS, B.bin("mul", SS, wC, @"bprox"), @"c_cling"));
            NSString *dv = B.bin("add", S3, B.bin("mul", S3, spr, invMEff), grav3);
            vC = B.clip(S3, B.bin("mul", S3, B.bin("mul", S3, B.bin("add", S3, vC, dv), clingDmp), isDyn), "v_lo", "v_hi");
            pC = B.clip(S3, B.bin("add", S3, pC, B.bin("mul", S3, vC, @"c_dt")), "p_lo", "p_hi");
        }

        [mil appendFormat:@"        tensor<fp16, [1, 10, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, invm, bprox, %@))[name = string(\"out_cat\")];\n",
         S, S, pC, vC, wC, dripC];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *res = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)10 * S * S, errBuf, errBufSize);
        free(blob);
        return res;
    }
}

ANEKernel *physics_compile_wet_hair_3d(int segments, int numStrands, int neighborWindow, int substeps, float dt, float gravity, float clumpStrength, char *errBuf, size_t errBufSize) {
    if (segments <= 0 || numStrands <= 0 || !mil_all_finite({dt, gravity, clumpStrength}) || dt <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid wet hair parameters");
        return NULL;
    }
    @autoreleasepool {
        int L = std::max(8, std::min(32, segments));
        int S = mil_align32_bounded(numStrands, 4096);
        if (S == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Wet hair strand count out of range");
            return NULL;
        }
        int W = std::max(2, std::min(8, neighborWindow));
        int KWin = 2 * W;
        int KW = 2 * W + 1;
        int steps = std::max(1, std::min(4, substeps));

        std::vector<float> nbW((size_t)KWin * KW, 0.0f);
        for (int wi = 0; wi < KWin; wi++) {
            int tap = (wi < W) ? wi : (wi + 1);
            nbW[(size_t)wi * KW + tap] = 1.0f;
        }
        std::vector<float> nbB(KWin, 0.0f);
        std::vector<float> sumW(KWin, 1.0f);
        std::vector<float> sumB(1, 0.0f);
        std::vector<float> upW = {1.0f, 0.0f, 0.0f};
        std::vector<float> dnW = {0.0f, 0.0f, 1.0f};
        std::vector<float> oneB(1, 0.0f);
        std::vector<float> hasUp(L, 1.0f); hasUp[0] = 0.0f;
        std::vector<float> hasDn(L, 1.0f); hasDn[L - 1] = 0.0f;
        std::vector<float> nbValid((size_t)KWin * S, 0.0f);
        for (int wi = 0; wi < KWin; wi++) {
            int off = (wi < W) ? (wi - W) : (wi - W + 1);
            for (int s = 0; s < S; s++) {
                int ns = s + off;
                nbValid[(size_t)wi * S + s] = (ns >= 0 && ns < S) ? 1.0f : 0.0f;
            }
        }

        std::vector<std::vector<float>> chunks = {nbW, nbB, sumW, sumB, upW, dnW, oneB, hasUp, hasDn, nbValid};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/wethair.bin", blob, blobBytes};

        char SLS[40], SWLS[40];
        snprintf(SLS,  sizeof(SLS),  "[1, 1, %d, %d]", L, S);
        snprintf(SWLS, sizeof(SWLS), "[1, %d, %d, %d]", KWin, L, S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 12, %d, %d]> a_state, tensor<fp16, [1, 1, 1, 32]> b_cmd) {\n", L, S];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        string padSame = const()[name = string(\"padSame\"), val = string(\"same\")];\n"];
        [mil appendString:@"        string padValid = const()[name = string(\"padValid\"), val = string(\"valid\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st1 = const()[name = string(\"st1\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd0 = const()[name = string(\"pd0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        int32 gr1 = const()[name = string(\"gr1\"), val = int32(1)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", L, S];
        [mil appendString:@"        tensor<int32, [4]> szc = const()[name = string(\"szc\"), val = tensor<int32, [4]>([1, 1, 1, 1])];\n"];
        for (int c = 0; c < 11; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];
        for (int c = 12; c < 15; c++)
            [mil appendFormat:@"        tensor<int32, [4]> cb%d = const()[name = string(\"cb%d\"), val = tensor<int32, [4]>([0, 0, 0, %d])];\n", c, c, c];

        [mil appendFormat:@"        tensor<fp16, [%d, 1, 1, %d]> nbW = const()[name = string(\"nbW\"), val = tensor<fp16, [%d, 1, 1, %d]>(BLOBFILE(path = string(\"@model_path/weights/wethair.bin\"), offset = uint64(%llu)))];\n",
         KWin, KW, KWin, KW, (unsigned long long)offsets[0]];
        [mil appendFormat:@"        tensor<fp16, [%d]> nbB = const()[name = string(\"nbB\"), val = tensor<fp16, [%d]>(BLOBFILE(path = string(\"@model_path/weights/wethair.bin\"), offset = uint64(%llu)))];\n",
         KWin, KWin, (unsigned long long)offsets[1]];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> sumW = const()[name = string(\"sumW\"), val = tensor<fp16, [1, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/wethair.bin\"), offset = uint64(%llu)))];\n",
         KWin, KWin, (unsigned long long)offsets[2]];
        [mil appendFormat:@"        tensor<fp16, [1]> sumB = const()[name = string(\"sumB\"), val = tensor<fp16, [1]>(BLOBFILE(path = string(\"@model_path/weights/wethair.bin\"), offset = uint64(%llu)))];\n",
         (unsigned long long)offsets[3]];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 3, 1]> upW = const()[name = string(\"upW\"), val = tensor<fp16, [1, 1, 3, 1]>(BLOBFILE(path = string(\"@model_path/weights/wethair.bin\"), offset = uint64(%llu)))];\n",
         (unsigned long long)offsets[4]];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 3, 1]> dnW = const()[name = string(\"dnW\"), val = tensor<fp16, [1, 1, 3, 1]>(BLOBFILE(path = string(\"@model_path/weights/wethair.bin\"), offset = uint64(%llu)))];\n",
         (unsigned long long)offsets[5]];
        [mil appendFormat:@"        tensor<fp16, [1]> oneB = const()[name = string(\"oneB\"), val = tensor<fp16, [1]>(BLOBFILE(path = string(\"@model_path/weights/wethair.bin\"), offset = uint64(%llu)))];\n",
         (unsigned long long)offsets[6]];
        [mil appendFormat:@"        tensor<fp16, [1, 1, %d, 1]> hasUp = const()[name = string(\"hasUp\"), val = tensor<fp16, [1, 1, %d, 1]>(BLOBFILE(path = string(\"@model_path/weights/wethair.bin\"), offset = uint64(%llu)))];\n",
         L, L, (unsigned long long)offsets[7]];
        [mil appendFormat:@"        tensor<fp16, [1, 1, %d, 1]> hasDn = const()[name = string(\"hasDn\"), val = tensor<fp16, [1, 1, %d, 1]>(BLOBFILE(path = string(\"@model_path/weights/wethair.bin\"), offset = uint64(%llu)))];\n",
         L, L, (unsigned long long)offsets[8]];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> nbValid = const()[name = string(\"nbValid\"), val = tensor<fp16, [1, %d, 1, %d]>(BLOBFILE(path = string(\"@model_path/weights/wethair.bin\"), offset = uint64(%llu)))];\n",
         KWin, S, KWin, S, (unsigned long long)offsets[9]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_dt", dt); addC("c_ngdt", -gravity * dt); addC("c_ks", 160.0f * dt);
        addC("c_wgrav", 1.2f); addC("c_one", 1.0f); addC("c_zero", 0.0f); addC("c_eps", 0.0004f);
        addC("c_rrep", 0.08f); addC("c_krep", 180.0f * dt);
        addC("c_rclp", 0.30f); addC("c_kclp", clumpStrength * dt);
        addC("c_dmp", 0.985f); addC("c_vshk", 3.5f); addC("c_shdr", 0.06f);
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-14.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(14.0)];\n"];

        const char *cNames[11] = {"px","py","pz","vx","vy","vz","pin","wet","rdx","rdy","rdz"};
        for (int c = 0; c < 11; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = a_state)[name = string(\"s_%s\")];\n", SLS, cNames[c], c, cNames[c]];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_wx = slice_by_size(begin = cb12, size = szc, x = b_cmd)[name = string(\"c_wx\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_wy = slice_by_size(begin = cb13, size = szc, x = b_cmd)[name = string(\"c_wy\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_wz = slice_by_size(begin = cb14, size = szc, x = b_cmd)[name = string(\"c_wz\")];\n"];

        MilSSA B(mil);
        auto convOp = [&](const char *outShp, const char *wName, const char *bName, const char *padNm, NSString *src) -> NSString * {
            NSString *v = B.fresh("cv");
            [mil appendFormat:@"        tensor<fp16, %s> %@ = conv(bias = %s, dilations = st1, groups = gr1, pad = pd0, pad_type = %s, strides = st1, weight = %s, x = %@)[name = string(\"%@\")];\n",
             outShp, v, bName, padNm, wName, src, v];
            return v;
        };

        NSString *px = @"px", *py = @"py", *pz = @"pz";
        NSString *vx = @"vx", *vy = @"vy", *vz = @"vz";
        NSString *wet = @"wet", *shedAcc = @"c_zero";
        NSString *wxDt = B.bin("mul", "[1, 1, 1, 1]", @"c_wx", @"c_dt");
        NSString *wyDt = B.bin("mul", "[1, 1, 1, 1]", @"c_wy", @"c_dt");
        NSString *wzDt = B.bin("mul", "[1, 1, 1, 1]", @"c_wz", @"c_dt");

        for (int st = 0; st < steps; st++) {
            NSString *pxU = convOp(SLS, "upW", "oneB", "padSame", px);
            NSString *pyU = convOp(SLS, "upW", "oneB", "padSame", py);
            NSString *pzU = convOp(SLS, "upW", "oneB", "padSame", pz);
            NSString *pxD = convOp(SLS, "dnW", "oneB", "padSame", px);
            NSString *pyD = convOp(SLS, "dnW", "oneB", "padSame", py);
            NSString *pzD = convOp(SLS, "dnW", "oneB", "padSame", pz);

            NSString *fxS = B.bin("mul", SLS, B.bin("add", SLS, B.bin("mul", SLS, B.bin("sub", SLS, B.bin("add", SLS, pxU, @"rdx"), px), @"hasUp"), B.bin("mul", SLS, B.bin("sub", SLS, B.bin("sub", SLS, pxD, @"rdx"), px), @"hasDn")), @"c_ks");
            NSString *fyS = B.bin("mul", SLS, B.bin("add", SLS, B.bin("mul", SLS, B.bin("sub", SLS, B.bin("add", SLS, pyU, @"rdy"), py), @"hasUp"), B.bin("mul", SLS, B.bin("sub", SLS, B.bin("sub", SLS, pyD, @"rdy"), py), @"hasDn")), @"c_ks");
            NSString *fzS = B.bin("mul", SLS, B.bin("add", SLS, B.bin("mul", SLS, B.bin("sub", SLS, B.bin("add", SLS, pzU, @"rdz"), pz), @"hasUp"), B.bin("mul", SLS, B.bin("sub", SLS, B.bin("sub", SLS, pzD, @"rdz"), pz), @"hasDn")), @"c_ks");

            NSString *nbX = convOp(SWLS, "nbW", "nbB", "padSame", px);
            NSString *nbY = convOp(SWLS, "nbW", "nbB", "padSame", py);
            NSString *nbZ = convOp(SWLS, "nbW", "nbB", "padSame", pz);
            NSString *nbWt = convOp(SWLS, "nbW", "nbB", "padSame", wet);

            NSString *dx = B.bin("sub", SWLS, px, nbX);
            NSString *dy = B.bin("sub", SWLS, py, nbY);
            NSString *dz = B.bin("sub", SWLS, pz, nbZ);
            NSString *d2 = B.bin("add", SWLS, B.bin("add", SWLS, B.bin("mul", SWLS, dx, dx), B.bin("mul", SWLS, dy, dy)), B.bin("mul", SWLS, dz, dz));
            NSString *dist = B.un("sqrt", SWLS, B.bin("add", SWLS, d2, @"c_eps"));

            NSString *fRep = B.bin("mul", SWLS, B.un("relu", SWLS, B.bin("sub", SWLS, @"c_rrep", dist)), @"c_krep");
            NSString *inClp = B.bin("minimum", SWLS, B.un("relu", SWLS, B.bin("sub", SWLS, @"c_rclp", dist)), B.un("relu", SWLS, B.bin("sub", SWLS, dist, @"c_rrep")));
            NSString *wPair = B.bin("mul", SWLS, wet, nbWt);
            NSString *fClp = B.bin("mul", SWLS, B.bin("mul", SWLS, inClp, wPair), @"c_kclp");
            NSString *fac = B.bin("mul", SWLS, B.bin("real_div", SWLS, B.bin("sub", SWLS, fRep, fClp), dist), @"nbValid");

            NSString *fxC = convOp(SLS, "sumW", "sumB", "padValid", B.bin("mul", SWLS, fac, dx));
            NSString *fyC = convOp(SLS, "sumW", "sumB", "padValid", B.bin("mul", SWLS, fac, dy));
            NSString *fzC = convOp(SLS, "sumW", "sumB", "padValid", B.bin("mul", SWLS, fac, dz));

            NSString *gravW = B.bin("mul", SLS, @"c_ngdt", B.bin("add", SLS, @"c_one", B.bin("mul", SLS, wet, @"c_wgrav")));
            NSString *dvx = B.bin("add", SLS, B.bin("add", SLS, fxS, fxC), wxDt);
            NSString *dvy = B.bin("add", SLS, B.bin("add", SLS, B.bin("add", SLS, fyS, fyC), gravW), wyDt);
            NSString *dvz = B.bin("add", SLS, B.bin("add", SLS, fzS, fzC), wzDt);

            vx = B.clip(SLS, B.bin("mul", SLS, B.bin("mul", SLS, B.bin("add", SLS, vx, dvx), @"c_dmp"), @"pin"), "v_lo", "v_hi");
            vy = B.clip(SLS, B.bin("mul", SLS, B.bin("mul", SLS, B.bin("add", SLS, vy, dvy), @"c_dmp"), @"pin"), "v_lo", "v_hi");
            vz = B.clip(SLS, B.bin("mul", SLS, B.bin("mul", SLS, B.bin("add", SLS, vz, dvz), @"c_dmp"), @"pin"), "v_lo", "v_hi");

            px = B.bin("add", SLS, px, B.bin("mul", SLS, vx, @"c_dt"));
            py = B.bin("add", SLS, py, B.bin("mul", SLS, vy, @"c_dt"));
            pz = B.bin("add", SLS, pz, B.bin("mul", SLS, vz, @"c_dt"));

            NSString *spd = B.un("sqrt", SLS, B.bin("add", SLS, B.bin("add", SLS, B.bin("add", SLS, B.bin("mul", SLS, vx, vx), B.bin("mul", SLS, vy, vy)), B.bin("mul", SLS, vz, vz)), @"c_eps"));
            NSString *shRaw = B.bin("mul", SLS, B.bin("mul", SLS, B.un("relu", SLS, B.bin("sub", SLS, spd, @"c_vshk")), wet), @"c_shdr");
            NSString *shStep = B.bin("minimum", SLS, shRaw, wet);
            shedAcc = B.bin("add", SLS, shedAcc, shStep);
            wet = B.un("relu", SLS, B.bin("sub", SLS, wet, shStep));
        }

        NSString *pinO = B.bin("mul", SLS, @"pin", @"c_one");
        NSString *rdxO = B.bin("mul", SLS, @"rdx", @"c_one");
        NSString *rdyO = B.bin("mul", SLS, @"rdy", @"c_one");
        NSString *rdzO = B.bin("mul", SLS, @"rdz", @"c_one");

        [mil appendFormat:@"        tensor<fp16, [1, 12, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@))[name = string(\"out_cat\")];\n",
         L, S, px, py, pz, vx, vy, vz, pinO, wet, rdxO, rdyO, rdzO, shedAcc];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *res = ane_compile_mil_with_cmd(mil.UTF8String, &wb, 1, (size_t)12 * L * S, 32, errBuf, errBufSize);
        free(blob);
        return res;
    }
}

ANEKernel *physics_compile_acoustic_diffraction_25d(int gridSize, int substeps, float c2, float airDamp, char *errBuf, size_t errBufSize) {
    if (gridSize <= 0 || !mil_all_finite({c2, airDamp})) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid 2.5D acoustic diffraction parameters");
        return NULL;
    }
    @autoreleasepool {
        int S = mil_align32_bounded(gridSize, 2048);
        if (S == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "2.5D acoustic grid size out of range");
            return NULL;
        }
        int steps = std::max(1, std::min(8, substeps));

        std::vector<float> lapW(9, 0.0f);
        const float lk[9] = {0.1667f, 0.6667f, 0.1667f, 0.6667f, -3.3333f, 0.6667f, 0.1667f, 0.6667f, 0.1667f};
        for (int k = 0; k < 9; k++) lapW[k] = lk[k] * c2;
        std::vector<float> lapB(1, 0.0f);

        std::vector<std::vector<float>> chunks = {lapW, lapB};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/acoustic25d.bin", blob, blobBytes};

        char SS[40];
        snprintf(SS, sizeof(SS), "[1, 1, %d, %d]", S, S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 6, %d, %d]> s_in) {\n", S, S];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        string padSame = const()[name = string(\"padSame\"), val = string(\"same\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st1 = const()[name = string(\"st1\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd0 = const()[name = string(\"pd0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        int32 gr1 = const()[name = string(\"gr1\"), val = int32(1)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S, S];
        for (int c = 0; c < 6; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 3, 3]> lw = const()[name = string(\"lw\"), val = tensor<fp16, [1, 1, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/acoustic25d.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[0]];
        [mil appendFormat:@"        tensor<fp16, [1]> lb = const()[name = string(\"lb\"), val = tensor<fp16, [1]>(BLOBFILE(path = string(\"@model_path/weights/acoustic25d.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[1]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_two", 2.0f); addC("c_dmp", airDamp); addC("c_one", 1.0f);
        addC("c_edec", 0.94f); addC("c_egain", 0.35f);
        [mil appendString:@"        fp16 p_lo = const()[name = string(\"p_lo\"), val = fp16(-12.0)];\n"];
        [mil appendString:@"        fp16 p_hi = const()[name = string(\"p_hi\"), val = fp16(12.0)];\n"];

        const char *cNames[6] = {"pc","pp","wall","absb","wech","env"};
        for (int c = 0; c < 6; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = s_in)[name = string(\"s_%s\")];\n", SS, cNames[c], c, cNames[c]];

        MilSSA B(mil);
        NSString *openM = B.bin("sub", SS, @"c_one", @"wall");
        NSString *dmpMap = B.un("relu", SS, B.bin("sub", SS, @"c_dmp", @"absb"));
        NSString *pc = @"pc", *pp = @"pp", *env = @"env";

        for (int st = 0; st < steps; st++) {
            NSString *lap = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = conv(bias = lb, dilations = st1, groups = gr1, pad = pd0, pad_type = padSame, strides = st1, weight = lw, x = %@)[name = string(\"%@\")];\n",
             SS, lap, pc, lap];
            NSString *pNext = B.clip(SS, B.bin("mul", SS, B.bin("mul", SS, B.bin("add", SS, B.bin("sub", SS, B.bin("mul", SS, pc, @"c_two"), pp), lap), dmpMap), openM), "p_lo", "p_hi");
            env = B.bin("add", SS, B.bin("mul", SS, env, @"c_edec"), B.bin("mul", SS, B.un("abs", SS, pNext), @"c_egain"));
            pp = pc;
            pc = pNext;
        }

        NSString *wallO = B.bin("mul", SS, @"wall", @"c_one");
        NSString *absbO = B.bin("mul", SS, @"absb", @"c_one");
        NSString *wechO = B.bin("mul", SS, @"wech", @"c_one");

        [mil appendFormat:@"        tensor<fp16, [1, 6, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@))[name = string(\"out_cat\")];\n",
         S, S, pc, pp, wallO, absbO, wechO, env];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *res = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)6 * S * S, errBuf, errBufSize);
        free(blob);
        return res;
    }
}

