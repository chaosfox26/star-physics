#import "physics_mil_common.h"

static inline bool validate_weather_eco_dims(int gridH, int gridW, int *outH, int *outW, char *errBuf, size_t errBufSize, const char *name) {
    if (gridH <= 0 || gridH > 64 || gridW <= 0 || gridW > 256) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "%s requires 1 <= gridH <= 64 and 1 <= gridW <= 256", name);
        return false;
    }
    int W = mil_align32_bounded(gridW, 256);
    if (W <= 0 || (long long)gridH * (long long)W > 2048LL) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "%s requires gridH * align32(gridW) <= 2048", name);
        return false;
    }
    *outH = gridH;
    *outW = W;
    return true;
}

ANEKernel *physics_compile_weather_sim_3d(
    int gridH,
    int gridW,
    const PhysicsWeatherSimConfig *cfg,
    char *errBuf,
    size_t errBufSize
) {
    if (!cfg) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "weather_sim_3d requires non-NULL config");
        return NULL;
    }
    int H = 0, W = 0;
    if (!validate_weather_eco_dims(gridH, gridW, &H, &W, errBuf, errBufSize, "weather_sim_3d")) return NULL;
    if (!mil_all_finite({
            cfg->dt, cfg->domainHalfXZ, cfg->domainHeight, cfg->groundY,
            cfg->rainFallSpeed, cfg->snowFallSpeed, cfg->hailFallSpeed, cfg->hailBounce,
            cfg->airDrag, cfg->gustTurbulence, cfg->tornadoSwirl, cfg->tornadoUpdraft,
            cfg->wetnessRate, cfg->dryRate, cfg->snowAccumRate, cfg->snowMeltRate,
            cfg->droughtRate, cfg->chargeRate, cfg->blendRate}) ||
        cfg->dt <= 0.0f || cfg->dt > 0.25f ||
        cfg->domainHalfXZ < 2.0f || cfg->domainHalfXZ > 256.0f ||
        cfg->domainHeight < 2.0f || cfg->domainHeight > 128.0f ||
        cfg->groundY < -256.0f || cfg->groundY > 256.0f ||
        cfg->rainFallSpeed < 1.0f || cfg->rainFallSpeed > 40.0f ||
        cfg->snowFallSpeed < 0.1f || cfg->snowFallSpeed > 12.0f ||
        cfg->hailFallSpeed < 2.0f || cfg->hailFallSpeed > 50.0f ||
        cfg->hailBounce < 0.0f || cfg->hailBounce > 0.90f ||
        cfg->airDrag < 0.0f || cfg->airDrag > 32.0f ||
        cfg->gustTurbulence < 0.0f || cfg->gustTurbulence > 20.0f ||
        cfg->tornadoSwirl < 0.0f || cfg->tornadoSwirl > 60.0f ||
        cfg->tornadoUpdraft < 0.0f || cfg->tornadoUpdraft > 40.0f ||
        cfg->wetnessRate < 0.0f || cfg->wetnessRate > 8.0f ||
        cfg->dryRate < 0.0f || cfg->dryRate > 8.0f ||
        cfg->snowAccumRate < 0.0f || cfg->snowAccumRate > 8.0f ||
        cfg->snowMeltRate < 0.0f || cfg->snowMeltRate > 8.0f ||
        cfg->droughtRate < 0.0f || cfg->droughtRate > 8.0f ||
        cfg->chargeRate < 0.0f || cfg->chargeRate > 8.0f ||
        cfg->blendRate < 0.05f || cfg->blendRate > 32.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid weather_sim_3d parameters");
        return NULL;
    }

    size_t N = (size_t)H * (size_t)W;
    std::vector<float> wPhase(N), wFreq(N), wCellR2(N), wRespY(N);
    for (int r = 0; r < H; r++) {
        float v = (((float)r + 0.5f) / (float)H) * 2.0f - 1.0f;
        for (int c = 0; c < W; c++) {
            size_t idx = (size_t)r * (size_t)W + (size_t)c;
            float u = (((float)c + 0.5f) / (float)W) * 2.0f - 1.0f;
            wPhase[idx] = fmodf((float)idx * 2.39996323f, 6.28318531f);
            float ffrac = fmodf((float)(idx + 1) * 0.61803399f, 1.0f);
            wFreq[idx] = 0.85f + 0.85f * ffrac;
            wCellR2[idx] = u * u + v * v;
            float rfrac = fmodf((float)(idx + 7) * 0.38196601f, 1.0f);
            wRespY[idx] = (0.02f + 0.16f * rfrac) * cfg->domainHeight;
        }
    }

    @autoreleasepool {
        std::vector<std::vector<float>> chunks = {wPhase, wFreq, wCellR2, wRespY};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/weather_seeds.bin", blob, blobBytes};

        char S1[48];
        snprintf(S1, sizeof(S1), "[1, 1, %d, %d]", H, W);

        const float domSpan = 2.0f * cfg->domainHalfXZ;
        const float defVRad = fmaxf(2.0f, fminf(64.0f, 0.40f * cfg->domainHalfXZ));
        const float rScale = fmaxf(cfg->domainHalfXZ / 32.0f, 1.0f);
        const float invRScale = 1.0f / rScale;
        const float rSafeNorm = 0.25f * invRScale;
        const float r2EpsNorm = fmaxf(0.0005f * invRScale * invRScale, 0.0001f);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:
            @"    func main<" MIL_OPSET ">(tensor<fp16, [1, 16, %d, %d]> a_state, "
             "tensor<fp16, [1, 1, 1, 32]> b_cmd) {\n",
            H, W];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", H, W];
        [mil appendString:@"        tensor<int32, [4]> szc = const()[name = string(\"szc\"), val = tensor<int32, [4]>([1, 1, 1, 1])];\n"];
        for (int c = 0; c < 16; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];
        for (int ci = 0; ci < 16; ci++)
            [mil appendFormat:@"        tensor<int32, [4]> cb%d = const()[name = string(\"cb%d\"), val = tensor<int32, [4]>([0, 0, 0, %d])];\n", ci, ci, ci];

        const char *wNames[4] = {"w_phase", "w_freq", "w_cell_r2", "w_resp_y"};
        for (int wi = 0; wi < 4; wi++) {
            [mil appendFormat:
                @"        tensor<fp16, %s> %s = const()[name = string(\"%s\"), "
                 "val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/weather_seeds.bin\"), offset = uint64(%llu)))];\n",
                S1, wNames[wi], wNames[wi], S1, (unsigned long long)offsets[wi]];
        }

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_zero", 0.0f);
        addC("c_one", 1.0f);
        addC("c_neg1", -1.0f);
        addC("c_half", 0.5f);
        addC("c_nhalf", -0.5f);
        addC("c_1p5", 1.5f);
        addC("c_2p5", 2.5f);
        addC("c_3p5", 3.5f);
        addC("c_4p5", 4.5f);
        addC("c_5p5", 5.5f);
        addC("c_eps", 0.0005f);
        addC("c_001", 0.001f);
        addC("c_n01", -0.01f);
        addC("c_003", 0.03f);
        addC("c_005", 0.05f);
        addC("c_006", 0.06f);
        addC("c_010", 0.10f);
        addC("c_020", 0.20f);
        addC("c_025", 0.25f);
        addC("c_030", 0.30f);
        addC("c_035", 0.35f);
        addC("c_040", 0.40f);
        addC("c_045", 0.45f);
        addC("c_055", 0.55f);
        addC("c_060", 0.60f);
        addC("c_065", 0.65f);
        addC("c_070", 0.70f);
        addC("c_072", 0.72f);
        addC("c_075", 0.75f);
        addC("c_080", 0.80f);
        addC("c_083", 0.83f);
        addC("c_085", 0.85f);
        addC("c_095", 0.95f);
        addC("c_110", 1.10f);
        addC("c_117", 1.17f);
        addC("c_120", 1.20f);
        addC("c_125", 1.25f);
        addC("c_135", 1.35f);
        addC("c_140", 1.40f);
        addC("c_160", 1.60f);
        addC("c_180", 1.80f);
        addC("c_200", 2.00f);
        addC("c_285", 2.85f);
        addC("c_300", 3.00f);
        addC("c_500", 5.00f);
        addC("c_pi", 3.141593f);
        addC("c_2pi", 6.283185f);
        addC("c_inv2pi", 0.159155f);
        addC("c_g981", 9.81f);
        addC("c_inv981", 1.0f / 9.81f);
        addC("c_inv25", 0.04f);
        addC("c_dt", cfg->dt);
        addC("c_dom_h", cfg->domainHalfXZ);
        addC("c_dom_sp", domSpan);
        addC("c_dom_isp", 1.0f / domSpan);
        addC("c_r_inv", invRScale);
        addC("c_rsafe_n", rSafeNorm);
        addC("c_r2_eps", r2EpsNorm);
        addC("c_dom_y", cfg->domainHeight);
        addC("c_gndy", cfg->groundY);
        addC("c_rfall", cfg->rainFallSpeed);
        addC("c_sfall", cfg->snowFallSpeed);
        addC("c_hfall", cfg->hailFallSpeed);
        addC("c_hbnc", cfg->hailBounce);
        addC("c_drag", cfg->airDrag);
        addC("c_gust", cfg->gustTurbulence);
        addC("c_tswirl", cfg->tornadoSwirl);
        addC("c_tup", cfg->tornadoUpdraft);
        addC("c_def_vr", defVRad);
        addC("c_wetr", cfg->wetnessRate);
        addC("c_dryr", cfg->dryRate);
        addC("c_snwr", cfg->snowAccumRate);
        addC("c_mltr", cfg->snowMeltRate);
        addC("c_drtr", cfg->droughtRate);
        addC("c_chgr", cfg->chargeRate);
        addC("c_blend", cfg->blendRate);

        auto addS = [&](const char *nm, float v) {
            [mil appendFormat:@"        fp16 %s = const()[name = string(\"%s\"), val = fp16(%.6f)];\n", nm, nm, v];
        };
        addS("z_lo", 0.0f);
        addS("o_hi", 1.0f);
        addS("m1_lo", -1.0f);
        addS("dt_hi", 2.0f);
        addS("m6_hi", 6.0f);
        addS("qa_hi", 4.0f);
        addS("d_hi", 16.0f);
        addS("g_lo", -60.0f);
        addS("gs_lo", 0.20f);
        addS("v_lo", -60.0f);
        addS("v_hi", 60.0f);
        addS("w_lo", -40.0f);
        addS("w_hi", 40.0f);
        addS("wy_lo", -20.0f);
        addS("wy_hi", 20.0f);
        addS("c_lo", -2048.0f);
        addS("c_hi", 2048.0f);
        addS("px_lo", -4096.0f);
        addS("px_hi", 4096.0f);
        addS("gy_lo", -256.0f);
        addS("gy_hi", 256.0f);
        addS("py_lo", -512.0f);
        addS("py_hi", 512.0f);
        addS("dom_lo", -cfg->domainHalfXZ);
        addS("dom_hi", cfg->domainHalfXZ);
        addS("vr_hi", 64.0f);
        addS("ph_lo", -3.141593f);
        addS("ph_hi", 3.141593f);
        addS("r_lo", -0.5f);
        addS("rw_hi", 1.2f);
        addS("up_hi", 1.5f);
        addS("sn_lo", 0.15f);
        addS("vb_lo", 0.35f);
        addS("vb_hi", 1.2f);
        addS("hb_lo", 0.5f);
        addS("hb_hi", 30.0f);

        const char *sNames[16] = {
            "px0","py0","pz0","vx0","vy0","vz0","ph0","bnc0",
            "vis0","modS0","intS0","tmpS0","wet0","snw0","drt0","chg0"
        };
        for (int c = 0; c < 16; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = a_state)[name = string(\"s_%s\")];\n", S1, sNames[c], c, sNames[c]];

        const char *cNames[16] = {
            "cmd_gy","cmd_dts","cmd_bx","cmd_by","cmd_bz","cmd_bp","cmd_br",
            "cmd_qa","cmd_qp","cmd_thr","cmd_str","cmd_brk","cmd_wx","cmd_wy","cmd_wz","cmd_flg"
        };
        for (int ci = 0; ci < 16; ci++)
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = slice_by_size(begin = cb%d, size = szc, x = b_cmd)[name = string(\"%s\")];\n", cNames[ci], ci, cNames[ci]];

        MilSSA B(mil);
        NSString *zeroS1 = B.bin("mul", S1, @"w_phase", @"c_zero");
        NSString *oneS1 = B.bin("add", S1, zeroS1, @"c_one");
        NSString *g981S1 = B.bin("add", S1, zeroS1, @"c_g981");
        NSString *defVRadS1 = B.bin("add", S1, zeroS1, @"c_def_vr");
        NSString *bncSetS1 = B.bin("add", S1, zeroS1, @"c_080");
        NSString *c055S1 = B.bin("add", S1, zeroS1, @"c_055");
        NSString *c035S1 = B.bin("add", S1, zeroS1, @"c_035");
        NSString *c020S1 = B.bin("add", S1, zeroS1, @"c_020");
        NSString *c120S1 = B.bin("add", S1, zeroS1, @"c_120");

        auto maskF = [&](NSString *cond) -> NSString * {
            return B.sel(S1, oneS1, zeroS1, cond);
        };
        auto selF = [&](NSString *a, NSString *b, NSString *m) -> NSString * {
            return B.sel(S1, b, a, B.cmp("greater", S1, m, @"c_half"));
        };
        auto expDecay = [&](NSString *rate, NSString *dtS) -> NSString * {
            NSString *x = B.clip(S1, B.bin("mul", S1, rate, dtS), "z_lo", "d_hi");
            NSString *x2 = B.bin("mul", S1, B.bin("mul", S1, x, x), @"c_half");
            NSString *den = B.bin("add", S1, B.bin("add", S1, x, x2), @"c_one");
            return B.scalar_div(S1, @"c_one", den, @"c_zero");
        };
        auto wrapXZ = [&](NSString *rel) -> NSString * {
            NSString *rClip = B.clip(S1, rel, "px_lo", "px_hi");
            NSString *u = B.bin("mul", S1, B.bin("add", S1, rClip, @"c_dom_h"), @"c_dom_isp");
            NSString *fl = B.un("floor", S1, u);
            return B.clip(S1, B.bin("sub", S1, rClip, B.bin("mul", S1, fl, @"c_dom_sp")), "dom_lo", "dom_hi");
        };

        NSString *px0c = B.clip(S1, @"px0", "px_lo", "px_hi");
        NSString *py0c = B.clip(S1, @"py0", "py_lo", "py_hi");
        NSString *pz0c = B.clip(S1, @"pz0", "px_lo", "px_hi");
        NSString *vx0c = B.clip(S1, @"vx0", "v_lo", "v_hi");
        NSString *vy0c = B.clip(S1, @"vy0", "v_lo", "v_hi");
        NSString *vz0c = B.clip(S1, @"vz0", "v_lo", "v_hi");
        NSString *ph0c = B.clip(S1, @"ph0", "px_lo", "px_hi");
        NSString *bnc0c = B.clip(S1, @"bnc0", "z_lo", "o_hi");
        NSString *vis0c = B.clip(S1, @"vis0", "z_lo", "dt_hi");
        NSString *modS0c = B.clip(S1, @"modS0", "z_lo", "m6_hi");
        NSString *intS0c = B.clip(S1, @"intS0", "z_lo", "o_hi");
        NSString *tmpS0c = B.clip(S1, @"tmpS0", "z_lo", "o_hi");
        NSString *wet0c = B.clip(S1, @"wet0", "z_lo", "o_hi");
        NSString *snw0c = B.clip(S1, @"snw0", "z_lo", "o_hi");
        NSString *drt0c = B.clip(S1, @"drt0", "z_lo", "o_hi");
        NSString *chg0c = B.clip(S1, @"chg0", "z_lo", "o_hi");

        NSString *gyCmd = B.clip_cmd(S1, zeroS1, @"cmd_gy", "g_lo", "z_lo");
        NSString *useGy = maskF(B.cmp("less", S1, gyCmd, @"c_n01"));
        NSString *gravMag = selF(g981S1, B.un("abs", S1, gyCmd), useGy);
        NSString *gravScale = B.clip(S1, B.bin("mul", S1, gravMag, @"c_inv981"), "gs_lo", "qa_hi");

        NSString *dtScale = B.clip_cmd(S1, zeroS1, @"cmd_dts", "z_lo", "dt_hi");
        NSString *isRun = maskF(B.cmp("greater", S1, dtScale, @"c_001"));
        NSString *dtEff = B.bin("mul", S1, dtScale, @"c_dt");

        NSString *cx = B.clip_cmd(S1, zeroS1, @"cmd_bx", "c_lo", "c_hi");
        NSString *gndOff = B.clip_cmd(S1, zeroS1, @"cmd_by", "gy_lo", "gy_hi");
        NSString *gndY = B.clip(S1, B.bin("add", S1, gndOff, @"c_gndy"), "py_lo", "py_hi");
        NSString *ceilY = B.clip(S1, B.bin("add", S1, gndY, @"c_dom_y"), "py_lo", "py_hi");
        NSString *cz = B.clip_cmd(S1, zeroS1, @"cmd_bz", "c_lo", "c_hi");
        NSString *intCmd = B.clip_cmd(S1, zeroS1, @"cmd_bp", "z_lo", "o_hi");
        NSString *vRadCmd = B.clip_cmd(S1, zeroS1, @"cmd_br", "z_lo", "vr_hi");
        NSString *vRad = selF(defVRadS1, B.clip(S1, vRadCmd, "o_hi", "vr_hi"), maskF(B.cmp("greater", S1, vRadCmd, @"c_010")));
        NSString *qAmp = B.clip_cmd(S1, zeroS1, @"cmd_qa", "z_lo", "qa_hi");
        NSString *qPh = B.clip_cmd(S1, zeroS1, @"cmd_qp", "px_lo", "px_hi");
        NSString *thrCmd = B.clip_cmd(S1, zeroS1, @"cmd_thr", "m1_lo", "o_hi");
        NSString *strCmd = B.clip_cmd(S1, zeroS1, @"cmd_str", "z_lo", "o_hi");
        NSString *brkCmd = B.clip_cmd(S1, zeroS1, @"cmd_brk", "z_lo", "o_hi");
        NSString *windX = B.clip_cmd(S1, zeroS1, @"cmd_wx", "w_lo", "w_hi");
        NSString *windY = B.clip_cmd(S1, zeroS1, @"cmd_wy", "wy_lo", "wy_hi");
        NSString *windZ = B.clip_cmd(S1, zeroS1, @"cmd_wz", "w_lo", "w_hi");
        NSString *modeCmd = B.clip_cmd(S1, zeroS1, @"cmd_flg", "z_lo", "m6_hi");

        NSString *mClear = maskF(B.cmp("less", S1, modeCmd, @"c_half"));
        NSString *mRain = B.bin("mul", S1, maskF(B.cmp("greater_equal", S1, modeCmd, @"c_half")), maskF(B.cmp("less", S1, modeCmd, @"c_1p5")));
        NSString *mStorm = B.bin("mul", S1, maskF(B.cmp("greater_equal", S1, modeCmd, @"c_1p5")), maskF(B.cmp("less", S1, modeCmd, @"c_2p5")));
        NSString *mSnow = B.bin("mul", S1, maskF(B.cmp("greater_equal", S1, modeCmd, @"c_2p5")), maskF(B.cmp("less", S1, modeCmd, @"c_3p5")));
        NSString *mHail = B.bin("mul", S1, maskF(B.cmp("greater_equal", S1, modeCmd, @"c_3p5")), maskF(B.cmp("less", S1, modeCmd, @"c_4p5")));
        NSString *mBlizz = B.bin("mul", S1, maskF(B.cmp("greater_equal", S1, modeCmd, @"c_4p5")), maskF(B.cmp("less", S1, modeCmd, @"c_5p5")));
        NSString *mTorn = maskF(B.cmp("greater_equal", S1, modeCmd, @"c_5p5"));

        NSString *blendX = B.clip(S1, B.bin("mul", S1, dtEff, @"c_blend"), "z_lo", "d_hi");
        NSString *blendA = B.clip(S1, B.bin("real_div", S1, blendX, B.bin("add", S1, blendX, @"c_one")), "z_lo", "o_hi");
        NSString *modS1 = B.clip(S1, B.bin("add", S1, modS0c, B.bin("mul", S1, B.bin("sub", S1, modeCmd, modS0c), blendA)), "z_lo", "m6_hi");
        NSString *notClear = B.one_minus(S1, mClear, @"c_neg1", @"c_one");
        NSString *tgtInt = B.bin("mul", S1, intCmd, notClear);
        NSString *intS1 = B.clip(S1, B.bin("add", S1, intS0c, B.bin("mul", S1, B.bin("sub", S1, tgtInt, intS0c), blendA)), "z_lo", "o_hi");

        NSString *defTemp = B.bin("add", S1,
            B.bin("add", S1, B.bin("mul", S1, mClear, @"c_075"), B.bin("mul", S1, mRain, @"c_045")),
            B.bin("add", S1,
                B.bin("add", S1, B.bin("mul", S1, mStorm, @"c_040"), B.bin("mul", S1, mSnow, @"c_010")),
                B.bin("add", S1, B.bin("mul", S1, mHail, @"c_025"),
                    B.bin("add", S1, B.bin("mul", S1, mBlizz, @"c_005"), B.bin("mul", S1, mTorn, @"c_045")))));
        NSString *tgtTemp = B.clip(S1, B.bin("add", S1, defTemp, B.bin("mul", S1, thrCmd, @"c_half")), "z_lo", "o_hi");
        NSString *tmpS1 = B.clip(S1, B.bin("add", S1, tmpS0c, B.bin("mul", S1, B.bin("sub", S1, tgtTemp, tmpS0c), blendA)), "z_lo", "o_hi");

        NSString *turbModes = B.bin("add", S1, B.bin("add", S1, mStorm, mSnow), B.bin("add", S1, mBlizz, mTorn));
        NSString *phStep = B.bin("mul", S1, B.bin("mul", S1, dtEff, @"w_freq"), B.bin("add", S1, @"c_160", B.bin("mul", S1, turbModes, @"c_140")));
        NSString *phRaw = B.bin("add", S1, ph0c, phStep);
        NSString *phK = B.un("floor", S1, B.bin("mul", S1, B.bin("add", S1, phRaw, @"c_pi"), @"c_inv2pi"));
        NSString *ph1 = B.clip(S1, B.bin("sub", S1, phRaw, B.bin("mul", S1, phK, @"c_2pi")), "ph_lo", "ph_hi");

        NSString *gModeW = B.bin("add", S1,
            B.bin("add", S1, B.bin("mul", S1, mClear, @"c_025"), B.bin("mul", S1, mRain, @"c_035")),
            B.bin("add", S1,
                B.bin("add", S1, mStorm, B.bin("mul", S1, mSnow, @"c_085")),
                B.bin("add", S1, B.bin("mul", S1, mHail, @"c_030"),
                    B.bin("add", S1, B.bin("mul", S1, mBlizz, @"c_160"), B.bin("mul", S1, mTorn, @"c_120")))));
        NSString *gMag = B.bin("mul", S1, B.bin("mul", S1, @"c_gust", B.bin("add", S1, qAmp, @"c_one")), gModeW);
        NSString *ang1 = B.bin("add", S1, B.bin("add", S1, ph1, @"w_phase"), qPh);
        NSString *ang2 = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, ph1, @"c_117"), @"w_phase"), qPh);
        NSString *gustX = B.bin("mul", S1, B.un("sin", S1, ang1), gMag);
        NSString *gustZ = B.bin("mul", S1, B.un("cos", S1, ang2), gMag);
        NSString *lightModes = B.bin("add", S1, B.bin("add", S1, mSnow, mBlizz), mClear);
        NSString *gustY = B.bin("mul", S1, B.bin("mul", S1, B.un("sin", S1, B.bin("add", S1, B.bin("mul", S1, ph1, @"c_083"), @"w_phase")), gMag), B.bin("mul", S1, lightModes, @"c_025"));

        NSString *rx0 = wrapXZ(B.bin("sub", S1, px0c, cx));
        NSString *rz0 = wrapXZ(B.bin("sub", S1, pz0c, cz));
        NSString *rxN = B.bin("mul", S1, rx0, @"c_r_inv");
        NSString *rzN = B.bin("mul", S1, rz0, @"c_r_inv");
        NSString *vRadN = B.bin("mul", S1, vRad, @"c_r_inv");
        NSString *r2N = B.bin("add", S1, B.bin("mul", S1, rxN, rxN), B.bin("mul", S1, rzN, rzN));
        NSString *rDistN = B.un("sqrt", S1, B.bin("add", S1, r2N, @"c_r2_eps"));
        NSString *rSafeN = B.bin("maximum", S1, rDistN, @"c_rsafe_n");
        NSString *urx = B.bin("real_div", S1, rxN, rSafeN);
        NSString *urz = B.bin("real_div", S1, rzN, rSafeN);
        NSString *utx = B.negate(S1, urz, @"c_neg1");
        NSString *utz = urx;

        NSString *vCoreDen = B.bin("add", S1, rSafeN, B.bin("mul", S1, vRadN, @"c_035"));
        NSString *vOutDen = B.bin("add", S1, rSafeN, vRadN);
        NSString *ringW = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("real_div", S1, rSafeN, vCoreDen), B.bin("real_div", S1, vRadN, vOutDen)), @"c_2p5"), "z_lo", "rw_hi");
        NSString *tornEff = B.bin("mul", S1, mTorn, B.bin("maximum", S1, intS1, @"c_035"));
        NSString *aTan = B.bin("mul", S1, B.bin("mul", S1, @"c_tswirl", ringW), tornEff);
        NSString *rWallN = B.bin("mul", S1, vRadN, @"c_025");
        NSString *rErr = B.clip(S1, B.bin("real_div", S1, B.bin("sub", S1, rDistN, rWallN), vRadN), "r_lo", "o_hi");
        NSString *aRad = B.bin("mul", S1, B.negate(S1, B.bin("mul", S1, B.bin("mul", S1, rErr, @"c_tswirl"), @"c_045"), @"c_neg1"), tornEff);
        NSString *aTornX = B.bin("add", S1, B.bin("mul", S1, utx, aTan), B.bin("mul", S1, urx, aRad));
        NSString *aTornZ = B.bin("add", S1, B.bin("mul", S1, utz, aTan), B.bin("mul", S1, urz, aRad));
        NSString *upW = B.clip(S1, B.bin("real_div", S1, vRadN, B.bin("add", S1, rDistN, B.bin("mul", S1, vRadN, @"c_half"))), "z_lo", "up_hi");
        NSString *aTornY = B.bin("mul", S1, B.bin("mul", S1, @"c_tup", upW), tornEff);

        NSString *vFall = B.bin("add", S1,
            B.bin("mul", S1, B.bin("add", S1, mRain, B.bin("mul", S1, mStorm, @"c_135")), @"c_rfall"),
            B.bin("add", S1,
                B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, mClear, @"c_035"), mSnow),
                    B.bin("add", S1, B.bin("mul", S1, mBlizz, @"c_140"), B.bin("mul", S1, mTorn, @"c_040"))), @"c_sfall"),
                B.bin("mul", S1, mHail, @"c_hfall")));

        NSString *snowBlizz = B.bin("add", S1, mSnow, mBlizz);
        NSString *hDrag = B.bin("mul", S1, @"c_drag", B.bin("add", S1, @"c_085", B.bin("mul", S1, snowBlizz, @"c_200")));
        NSString *hDx = B.clip(S1, B.bin("mul", S1, hDrag, dtEff), "z_lo", "d_hi");
        NSString *hAlpha = B.clip(S1, B.bin("real_div", S1, hDx, B.bin("add", S1, hDx, @"c_one")), "z_lo", "o_hi");
        NSString *vxTgt = B.bin("add", S1, windX, gustX);
        NSString *vzTgt = B.bin("add", S1, windZ, gustZ);
        NSString *vxCand = B.clip(S1, B.bin("add", S1, B.bin("add", S1, vx0c, B.bin("mul", S1, B.bin("sub", S1, vxTgt, vx0c), hAlpha)), B.bin("mul", S1, aTornX, dtEff)), "v_lo", "v_hi");
        NSString *vzCand = B.clip(S1, B.bin("add", S1, B.bin("add", S1, vz0c, B.bin("mul", S1, B.bin("sub", S1, vzTgt, vz0c), hAlpha)), B.bin("mul", S1, aTornZ, dtEff)), "v_lo", "v_hi");

        NSString *vyTgt = B.bin("add", S1, B.bin("add", S1, B.negate(S1, B.bin("mul", S1, vFall, gravScale), @"c_neg1"), windY), gustY);
        NSString *vDrag = B.bin("mul", S1, @"c_drag", B.bin("add", S1, @"c_120", B.bin("mul", S1, snowBlizz, @"c_1p5")));
        NSString *vDx = B.clip(S1, B.bin("mul", S1, vDrag, dtEff), "z_lo", "d_hi");
        NSString *vAlpha = B.clip(S1, B.bin("real_div", S1, vDx, B.bin("add", S1, vDx, @"c_one")), "z_lo", "o_hi");
        NSString *vyNonHail = B.clip(S1, B.bin("add", S1, B.bin("add", S1, vy0c, B.bin("mul", S1, B.bin("sub", S1, vyTgt, vy0c), vAlpha)), B.bin("mul", S1, aTornY, dtEff)), "v_lo", "v_hi");

        NSString *hailTermNeg = B.negate(S1, B.bin("mul", S1, @"c_hfall", gravScale), @"c_neg1");
        NSString *vyHailStep = B.bin("add", S1, vy0c, B.bin("mul", S1, B.bin("add", S1, B.negate(S1, B.bin("mul", S1, gravMag, @"c_180"), @"c_neg1"), B.bin("mul", S1, windY, @"c_020")), dtEff));
        NSString *vyHail = B.clip(S1, B.bin("maximum", S1, vyHailStep, hailTermNeg), "v_lo", "w_hi");
        NSString *vyPre = selF(vyNonHail, vyHail, mHail);

        NSString *rxNext = wrapXZ(B.bin("add", S1, rx0, B.bin("mul", S1, vxCand, dtEff)));
        NSString *rzNext = wrapXZ(B.bin("add", S1, rz0, B.bin("mul", S1, vzCand, dtEff)));
        NSString *px1 = B.clip(S1, B.bin("add", S1, cx, rxNext), "px_lo", "px_hi");
        NSString *pz1 = B.clip(S1, B.bin("add", S1, cz, rzNext), "px_lo", "px_hi");
        NSString *pyCand = B.bin("add", S1, py0c, B.bin("mul", S1, vyPre, dtEff));

        NSString *hitFloor = maskF(B.cmp("less_equal", S1, pyCand, gndY));
        NSString *hitCeil = maskF(B.cmp("greater", S1, pyCand, ceilY));
        NSString *canBounce = B.bin("mul", S1, B.bin("mul", S1, mHail, hitFloor),
            B.bin("mul", S1, maskF(B.cmp("less", S1, bnc0c, @"c_half")), maskF(B.cmp("less", S1, vyPre, @"c_nhalf"))));
        NSString *hailResp = B.bin("mul", S1, B.bin("mul", S1, mHail, hitFloor), B.one_minus(S1, canBounce, @"c_neg1", @"c_one"));
        NSString *wrapFloor = B.bin("mul", S1, B.one_minus(S1, mHail, @"c_neg1", @"c_one"), hitFloor);

        NSString *pyBnc = B.bin("add", S1, gndY, @"c_006");
        NSString *vyBnc = B.clip(S1, B.bin("mul", S1, B.un("abs", S1, vyPre), @"c_hbnc"), "hb_lo", "hb_hi");
        NSString *vxBnc = B.clip(S1, B.bin("add", S1, B.bin("mul", S1, vxCand, @"c_072"), B.bin("mul", S1, gustX, @"c_025")), "v_lo", "v_hi");
        NSString *vzBnc = B.clip(S1, B.bin("add", S1, B.bin("mul", S1, vzCand, @"c_072"), B.bin("mul", S1, gustZ, @"c_025")), "v_lo", "v_hi");

        NSString *pyHailResp = B.bin("sub", S1, ceilY, @"w_resp_y");
        NSString *vyHailResp = B.negate(S1, B.bin("mul", S1, B.bin("mul", S1, @"c_hfall", gravScale), @"c_055"), @"c_neg1");
        NSString *pyWrapFl = B.bin("minimum", S1, B.bin("maximum", S1, B.bin("add", S1, pyCand, @"c_dom_y"), gndY), ceilY);
        NSString *pyWrapCl = B.bin("maximum", S1, B.bin("minimum", S1, B.bin("sub", S1, pyCand, @"c_dom_y"), ceilY), B.bin("add", S1, gndY, @"c_010"));

        NSString *pyStep = selF(pyCand, pyWrapFl, wrapFloor);
        pyStep = selF(pyStep, pyHailResp, hailResp);
        pyStep = selF(pyStep, pyBnc, canBounce);
        pyStep = selF(pyStep, pyWrapCl, hitCeil);
        NSString *py1 = B.clip(S1, pyStep, "py_lo", "py_hi");

        NSString *vx1 = selF(vxCand, vxBnc, canBounce);
        NSString *vz1 = selF(vzCand, vzBnc, canBounce);
        NSString *vyStep = selF(vyPre, vyHailResp, hailResp);
        vyStep = selF(vyStep, vyBnc, canBounce);
        NSString *vyCeil = selF(vyStep, B.bin("mul", S1, vyStep, @"c_035"), mTorn);
        NSString *vy1 = B.clip(S1, selF(vyStep, vyCeil, hitCeil), "v_lo", "v_hi");

        NSString *bncKeep = B.bin("mul", S1, bnc0c, mHail);
        NSString *bnc1 = selF(bncKeep, zeroS1, B.bin("maximum", S1, hailResp, hitCeil));
        bnc1 = selF(bnc1, bncSetS1, canBounce);

        NSString *visBase = B.bin("add", S1,
            B.bin("add", S1, B.bin("mul", S1, mClear, @"c_005"), mRain),
            B.bin("add", S1,
                B.bin("add", S1, B.bin("mul", S1, mStorm, @"c_140"), B.bin("mul", S1, mSnow, @"c_075")),
                B.bin("add", S1, B.bin("mul", S1, mHail, @"c_110"),
                    B.bin("add", S1, B.bin("mul", S1, mBlizz, @"c_125"), B.bin("mul", S1, mTorn, @"c_1p5")))));
        NSString *vis1 = B.clip(S1, B.bin("mul", S1, visBase, B.bin("maximum", S1, intS1, B.bin("mul", S1, mClear, @"c_005"))), "z_lo", "dt_hi");

        NSString *openSky = B.one_minus(S1, brkCmd, @"c_neg1", @"c_one");
        NSString *windSpd = B.un("sqrt", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, windX, windX), B.bin("mul", S1, windZ, windZ)), @"c_eps"));

        NSString *coldFac = B.clip(S1, B.bin("mul", S1, B.bin("sub", S1, c055S1, tmpS1), @"c_2p5"), "sn_lo", "o_hi");
        NSString *snowDrive = B.bin("add", S1, mSnow, B.bin("add", S1, B.bin("mul", S1, mBlizz, @"c_1p5"), B.bin("mul", S1, mHail, @"c_025")));
        NSString *snowIn = B.bin("mul", S1, B.bin("mul", S1, openSky, intS1), B.bin("mul", S1, snowDrive, coldFac));
        NSString *meltFac = B.bin("add", S1,
            B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, tmpS1, @"c_035")), @"c_160"),
            B.bin("add", S1,
                B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, mRain, mStorm), intS1), @"c_120"),
                B.bin("mul", S1, B.bin("mul", S1, mClear, tmpS1), @"c_half")));
        NSString *meltRate = B.bin("mul", S1, @"c_mltr", meltFac);
        NSString *snwDec = B.bin("mul", S1, snw0c, expDecay(meltRate, dtEff));
        NSString *meltDelta = B.un("relu", S1, B.bin("sub", S1, snw0c, snwDec));
        NSString *snwGain = B.bin("mul", S1, B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, @"c_snwr", snowIn), dtEff), "z_lo", "o_hi"), B.one_minus(S1, snw0c, @"c_neg1", @"c_one"));
        NSString *snw1 = B.clip(S1, B.bin("add", S1, snwDec, snwGain), "z_lo", "o_hi");

        NSString *wetDrive = B.bin("add", S1, mRain,
            B.bin("add", S1, B.bin("mul", S1, mStorm, @"c_180"),
                B.bin("add", S1, B.bin("mul", S1, mHail, @"c_065"), B.bin("mul", S1, mTorn, @"c_half"))));
        NSString *wetIn = B.bin("mul", S1, B.bin("mul", S1, openSky, intS1), wetDrive);
        NSString *dryAct = B.one_minus(S1, B.clip(S1, wetIn, "z_lo", "o_hi"), @"c_neg1", @"c_one");
        NSString *dryEnv = B.bin("add", S1, B.bin("add", S1, @"c_035", B.bin("mul", S1, tmpS1, @"c_125")), B.bin("mul", S1, strCmd, @"c_060"));
        NSString *dryWind = B.bin("add", S1, @"c_one", B.bin("mul", S1, windSpd, @"c_003"));
        NSString *dryRate = B.bin("mul", S1, B.bin("mul", S1, @"c_dryr", dryAct), B.bin("mul", S1, dryEnv, dryWind));
        NSString *wetDec = B.bin("mul", S1, wet0c, expDecay(dryRate, dtEff));
        NSString *wetAdd = B.bin("add", S1, B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, @"c_wetr", wetIn), dtEff), "z_lo", "o_hi"), B.bin("mul", S1, meltDelta, @"c_half"));
        NSString *wet1 = B.clip(S1, B.bin("add", S1, wetDec, B.bin("mul", S1, wetAdd, B.one_minus(S1, wet0c, @"c_neg1", @"c_one"))), "z_lo", "o_hi");

        NSString *moistPres = B.clip(S1, B.bin("add", S1,
            B.bin("mul", S1, B.bin("add", S1, wet1, snw1), @"c_180"),
            B.bin("mul", S1, B.bin("add", S1, wetIn, snowIn), @"c_200")), "z_lo", "qa_hi");
        NSString *quenchRate = B.bin("mul", S1, B.bin("mul", S1, moistPres, @"c_drtr"), @"c_300");
        NSString *dryGndW = B.clip(S1, B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, c035S1, wet1)), @"c_285"), "z_lo", "o_hi");
        NSString *dryGndS = B.clip(S1, B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, c020S1, snw1)), @"c_500"), "z_lo", "o_hi");
        NSString *aridIn = B.bin("mul", S1, B.bin("mul", S1, mClear, B.bin("mul", S1, dryGndW, dryGndS)),
            B.bin("add", S1, B.bin("add", S1, @"c_040", B.bin("mul", S1, tmpS1, @"c_080")), strCmd));
        NSString *drtDec = B.bin("mul", S1, drt0c, expDecay(quenchRate, dtEff));
        NSString *drtGain = B.bin("mul", S1, B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, @"c_drtr", aridIn), dtEff), "z_lo", "o_hi"), B.one_minus(S1, drt0c, @"c_neg1", @"c_one"));
        NSString *drt1 = B.clip(S1, B.bin("add", S1, drtDec, drtGain), "z_lo", "o_hi");

        NSString *windNorm = B.clip(S1, B.bin("mul", S1, windSpd, @"c_inv25"), "z_lo", "o_hi");
        NSString *vortCell = B.clip(S1, B.bin("sub", S1, c120S1, B.bin("mul", S1, @"w_cell_r2", @"c_half")), "vb_lo", "vb_hi");
        NSString *vortBoost = B.bin("mul", S1, B.bin("mul", S1, mTorn, intS1), vortCell);
        NSString *stormDrv = B.bin("mul", S1, intS1, B.bin("add", S1,
            B.bin("add", S1, B.bin("mul", S1, mStorm, @"c_095"), B.bin("mul", S1, mHail, @"c_070")),
            B.bin("add", S1, B.bin("mul", S1, mBlizz, @"c_080"),
                B.bin("add", S1, mTorn, B.bin("mul", S1, mRain, @"c_020")))));
        NSString *chgTgt = B.clip(S1, B.bin("add", S1, B.bin("maximum", S1, stormDrv, B.bin("mul", S1, windNorm, @"c_065")), B.bin("mul", S1, vortBoost, @"c_025")), "z_lo", "o_hi");
        NSString *chgX = B.clip(S1, B.bin("mul", S1, @"c_chgr", dtEff), "z_lo", "d_hi");
        NSString *chgA = B.clip(S1, B.bin("real_div", S1, chgX, B.bin("add", S1, chgX, @"c_one")), "z_lo", "o_hi");
        NSString *chg1 = B.clip(S1, B.bin("add", S1, chg0c, B.bin("mul", S1, B.bin("sub", S1, chgTgt, chg0c), chgA)), "z_lo", "o_hi");

        NSString *oPx = selF(px0c, px1, isRun);
        NSString *oPy = selF(py0c, py1, isRun);
        NSString *oPz = selF(pz0c, pz1, isRun);
        NSString *oVx = selF(vx0c, vx1, isRun);
        NSString *oVy = selF(vy0c, vy1, isRun);
        NSString *oVz = selF(vz0c, vz1, isRun);
        NSString *oPh = selF(ph0c, ph1, isRun);
        NSString *oBnc = selF(bnc0c, bnc1, isRun);
        NSString *oVis = selF(vis0c, vis1, isRun);
        NSString *oModS = selF(modS0c, modS1, isRun);
        NSString *oIntS = selF(intS0c, intS1, isRun);
        NSString *oTmpS = selF(tmpS0c, tmpS1, isRun);
        NSString *oWet = selF(wet0c, wet1, isRun);
        NSString *oSnw = selF(snw0c, snw1, isRun);
        NSString *oDrt = selF(drt0c, drt1, isRun);
        NSString *oChg = selF(chg0c, chg1, isRun);

        [mil appendFormat:
            @"        tensor<fp16, [1, 16, %d, %d]> a_out = concat(axis = ax1, interleave = fls, values = ("
             "%@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@"
             "))[name = string(\"a_out\")];\n",
            H, W,
            oPx, oPy, oPz, oVx, oVy, oVz, oPh, oBnc,
            oVis, oModS, oIntS, oTmpS, oWet, oSnw, oDrt, oChg];
        [mil appendFormat:
            @"        tensor<fp16, [1, 4, %d, %d]> b_aux = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@))[name = string(\"b_aux\")];\n",
            H, W, oWet, oSnw, oDrt, oChg];
        [mil appendString:@"    } -> (a_out, b_aux);\n}\n"];

        ANEKernel *k = ane_compile_mil_ex(
            mil.UTF8String, &wb, 1,
            (size_t)16 * N, 32, 0, (size_t)4 * N,
            errBuf, errBufSize
        );
        free(blob);
        return k;
    }
}

ANEKernel *physics_compile_ecosystem_boids_3d(
    int gridH,
    int gridW,
    const PhysicsEcosystemBoidsConfig *cfg,
    char *errBuf,
    size_t errBufSize
) {
    if (!cfg) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ecosystem_boids_3d requires non-NULL config");
        return NULL;
    }
    int H = 0, W = 0;
    if (!validate_weather_eco_dims(gridH, gridW, &H, &W, errBuf, errBufSize, "ecosystem_boids_3d")) return NULL;
    if (!mil_all_finite({
            cfg->dt, cfg->halfWorld,
            cfg->aerialSpeed, cfg->aquaticSpeed, cfg->insectSpeed, cfg->landSpeed,
            cfg->maxAccel, cfg->tetherStiffness, cfg->orbitStrength,
            cfg->fleeRadius, cfg->fleeStrength, cfg->curiosityStrength, cfg->shelterStrength,
            cfg->aerialMinY, cfg->aerialMaxY, cfg->aquaticMinY, cfg->aquaticMaxY,
            cfg->insectMinY, cfg->insectMaxY, cfg->landMaxY, cfg->phaseRate}) ||
        cfg->dt <= 0.0f || cfg->dt > 0.25f ||
        cfg->halfWorld < 4.0f || cfg->halfWorld > 4096.0f ||
        cfg->aerialSpeed < 0.2f || cfg->aerialSpeed > 32.0f ||
        cfg->aquaticSpeed < 0.1f || cfg->aquaticSpeed > 16.0f ||
        cfg->insectSpeed < 0.1f || cfg->insectSpeed > 16.0f ||
        cfg->landSpeed < 0.1f || cfg->landSpeed > 24.0f ||
        cfg->maxAccel < 0.5f || cfg->maxAccel > 80.0f ||
        cfg->tetherStiffness < 0.1f || cfg->tetherStiffness > 32.0f ||
        cfg->orbitStrength < 0.0f || cfg->orbitStrength > 20.0f ||
        cfg->fleeRadius < 0.5f || cfg->fleeRadius > 64.0f ||
        cfg->fleeStrength < 0.0f || cfg->fleeStrength > 60.0f ||
        cfg->curiosityStrength < 0.0f || cfg->curiosityStrength > 20.0f ||
        cfg->shelterStrength < 0.0f || cfg->shelterStrength > 40.0f ||
        cfg->aerialMinY < 0.0f || cfg->aerialMaxY > 256.0f || cfg->aerialMinY >= cfg->aerialMaxY ||
        cfg->aquaticMinY < -64.0f || cfg->aquaticMaxY > 0.5f || cfg->aquaticMinY >= cfg->aquaticMaxY ||
        cfg->insectMinY < 0.0f || cfg->insectMaxY > 64.0f || cfg->insectMinY >= cfg->insectMaxY ||
        cfg->landMaxY < 0.0f || cfg->landMaxY > 8.0f ||
        cfg->phaseRate < 0.1f || cfg->phaseRate > 40.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid ecosystem_boids_3d parameters");
        return NULL;
    }

    size_t N = (size_t)H * (size_t)W;
    std::vector<float> wPhase(N), wFreq(N), wDir(N), wAltU(N);
    for (size_t idx = 0; idx < N; idx++) {
        wPhase[idx] = fmodf((float)idx * 2.39996323f, 6.28318531f);
        float ffrac = fmodf((float)(idx + 3) * 0.61803399f, 1.0f);
        wFreq[idx] = 0.85f + 0.30f * ffrac;
        wDir[idx] = (idx & 1u) ? -1.0f : 1.0f;
        float afrac = fmodf((float)(idx + 5) * 0.75487767f, 1.0f);
        wAltU[idx] = 0.25f + 0.50f * afrac;
    }

    @autoreleasepool {
        std::vector<std::vector<float>> chunks = {wPhase, wFreq, wDir, wAltU};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/eco_seeds.bin", blob, blobBytes};

        char S1[48];
        snprintf(S1, sizeof(S1), "[1, 1, %d, %d]", H, W);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:
            @"    func main<" MIL_OPSET ">(tensor<fp16, [1, 16, %d, %d]> a_state, "
             "tensor<fp16, [1, 1, 1, 32]> b_cmd, tensor<fp16, [1, 4, %d, %d]> c_ext) {\n",
            H, W, H, W];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", H, W];
        [mil appendString:@"        tensor<int32, [4]> szc = const()[name = string(\"szc\"), val = tensor<int32, [4]>([1, 1, 1, 1])];\n"];
        for (int c = 0; c < 16; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];
        for (int ci = 0; ci < 16; ci++)
            [mil appendFormat:@"        tensor<int32, [4]> cb%d = const()[name = string(\"cb%d\"), val = tensor<int32, [4]>([0, 0, 0, %d])];\n", ci, ci, ci];

        const char *wNames[4] = {"w_phase", "w_freq", "w_dir", "w_alt_u"};
        for (int wi = 0; wi < 4; wi++) {
            [mil appendFormat:
                @"        tensor<fp16, %s> %s = const()[name = string(\"%s\"), "
                 "val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/eco_seeds.bin\"), offset = uint64(%llu)))];\n",
                S1, wNames[wi], wNames[wi], S1, (unsigned long long)offsets[wi]];
        }

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_zero", 0.0f);
        addC("c_one", 1.0f);
        addC("c_neg1", -1.0f);
        addC("c_half", 0.5f);
        addC("c_1p5", 1.5f);
        addC("c_2p5", 2.5f);
        addC("c_eps", 0.0005f);
        addC("c_001", 0.001f);
        addC("c_0025", 0.0025f);
        addC("c_005", 0.05f);
        addC("c_006", 0.06f);
        addC("c_008", 0.08f);
        addC("c_010", 0.10f);
        addC("c_012", 0.12f);
        addC("c_020", 0.20f);
        addC("c_025", 0.25f);
        addC("c_028", 0.28f);
        addC("c_030", 0.30f);
        addC("c_035", 0.35f);
        addC("c_040", 0.40f);
        addC("c_045", 0.45f);
        addC("c_060", 0.60f);
        addC("c_065", 0.65f);
        addC("c_070", 0.70f);
        addC("c_075", 0.75f);
        addC("c_085", 0.85f);
        addC("c_090", 0.90f);
        addC("c_110", 1.10f);
        addC("c_115", 1.15f);
        addC("c_120", 1.20f);
        addC("c_125", 1.25f);
        addC("c_135", 1.35f);
        addC("c_180", 1.80f);
        addC("c_200", 2.00f);
        addC("c_220", 2.20f);
        addC("c_300", 3.00f);
        addC("c_400", 4.00f);
        addC("c_600", 6.00f);
        addC("c_pi", 3.141593f);
        addC("c_2pi", 6.283185f);
        addC("c_inv2pi", 0.159155f);
        addC("c_dt", cfg->dt);
        addC("c_s_air", cfg->aerialSpeed);
        addC("c_s_aqu", cfg->aquaticSpeed);
        addC("c_s_ins", cfg->insectSpeed);
        addC("c_s_lnd", cfg->landSpeed);
        addC("c_macc", cfg->maxAccel);
        addC("c_kteth", cfg->tetherStiffness);
        addC("c_korb", cfg->orbitStrength);
        addC("c_frad", cfg->fleeRadius);
        addC("c_fstr", cfg->fleeStrength);
        addC("c_cstr", cfg->curiosityStrength);
        addC("c_sstr", cfg->shelterStrength);
        addC("c_amin_y", cfg->aerialMinY);
        addC("c_amax_y", cfg->aerialMaxY);
        addC("c_qmin_y", cfg->aquaticMinY);
        addC("c_qmax_y", cfg->aquaticMaxY);
        addC("c_imin_y", cfg->insectMinY);
        addC("c_imax_y", cfg->insectMaxY);
        addC("c_lmax_y", cfg->landMaxY);
        addC("c_prate", cfg->phaseRate);

        auto addS = [&](const char *nm, float v) {
            [mil appendFormat:@"        fp16 %s = const()[name = string(\"%s\"), val = fp16(%.6f)];\n", nm, nm, v];
        };
        addS("z_lo", 0.0f);
        addS("o_hi", 1.0f);
        addS("m1_lo", -1.0f);
        addS("dt_hi", 2.0f);
        addS("g3_hi", 3.0f);
        addS("gy_lo", -2.0f);
        addS("d_hi", 16.0f);
        addS("hw_lo", -cfg->halfWorld);
        addS("hw_hi", cfg->halfWorld);
        addS("py_lo", -512.0f);
        addS("py_hi", 512.0f);
        addS("v_lo", -32.0f);
        addS("v_hi", 32.0f);
        addS("w_lo", -30.0f);
        addS("w_hi", 30.0f);
        addS("wy_lo", -10.0f);
        addS("wy_hi", 10.0f);
        addS("hr_hi", 128.0f);
        addS("fr_lo", 0.5f);
        addS("fr_hi", 64.0f);
        addS("rel_lo", -160.0f);
        addS("rel_hi", 160.0f);
        addS("prel_lo", -128.0f);
        addS("prel_hi", 128.0f);
        addS("ry_lo", -128.0f);
        addS("ry_hi", 128.0f);
        addS("act_lo", 0.20f);
        addS("act_hi", 1.80f);
        addS("pl_hi", 1.50f);
        addS("ph_lo", -3.141593f);
        addS("ph_hi", 3.141593f);

        const char *sNames[16] = {
            "px0","py0","pz0","vx0","vy0","vz0","gld0",
            "hx0","hy0","hz0","hrad0","fx0","fz0","noc0","cur0","ph0"
        };
        for (int c = 0; c < 16; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = a_state)[name = string(\"s_%s\")];\n", S1, sNames[c], c, sNames[c]];

        [mil appendFormat:@"        tensor<fp16, %s> extChg0 = slice_by_size(begin = b3, size = sz1, x = c_ext)[name = string(\"e_chg\")];\n", S1];

        const char *cNames[16] = {
            "cmd_gy","cmd_dts","cmd_bx","cmd_by","cmd_bz","cmd_bp","cmd_br",
            "cmd_qa","cmd_qp","cmd_thr","cmd_str","cmd_brk","cmd_wx","cmd_wy","cmd_wz","cmd_flg"
        };
        for (int ci = 0; ci < 16; ci++)
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = slice_by_size(begin = cb%d, size = szc, x = b_cmd)[name = string(\"%s\")];\n", cNames[ci], ci, cNames[ci]];

        MilSSA B(mil);
        NSString *zeroS1 = B.bin("mul", S1, @"w_phase", @"c_zero");
        NSString *oneS1 = B.bin("add", S1, zeroS1, @"c_one");
        NSString *halfS1 = B.bin("add", S1, zeroS1, @"c_half");
        NSString *fRadDefS1 = B.bin("add", S1, zeroS1, @"c_frad");
        NSString *c028S1 = B.bin("add", S1, zeroS1, @"c_028");
        NSString *c035S1 = B.bin("add", S1, zeroS1, @"c_035");

        auto maskF = [&](NSString *cond) -> NSString * {
            return B.sel(S1, oneS1, zeroS1, cond);
        };
        auto selF = [&](NSString *a, NSString *b, NSString *m) -> NSString * {
            return B.sel(S1, b, a, B.cmp("greater", S1, m, @"c_half"));
        };
        auto expDecay = [&](NSString *rate, NSString *dtS) -> NSString * {
            NSString *x = B.clip(S1, B.bin("mul", S1, rate, dtS), "z_lo", "d_hi");
            NSString *x2 = B.bin("mul", S1, B.bin("mul", S1, x, x), @"c_half");
            NSString *den = B.bin("add", S1, B.bin("add", S1, x, x2), @"c_one");
            return B.scalar_div(S1, @"c_one", den, @"c_zero");
        };

        NSString *px0c = B.clip(S1, @"px0", "hw_lo", "hw_hi");
        NSString *py0c = B.clip(S1, @"py0", "py_lo", "py_hi");
        NSString *pz0c = B.clip(S1, @"pz0", "hw_lo", "hw_hi");
        NSString *vx0c = B.clip(S1, @"vx0", "v_lo", "v_hi");
        NSString *vy0c = B.clip(S1, @"vy0", "v_lo", "v_hi");
        NSString *vz0c = B.clip(S1, @"vz0", "v_lo", "v_hi");
        NSString *gld0c = B.clip(S1, @"gld0", "z_lo", "g3_hi");
        NSString *hx0c = B.clip(S1, @"hx0", "hw_lo", "hw_hi");
        NSString *hy0c = B.clip(S1, @"hy0", "py_lo", "py_hi");
        NSString *hz0c = B.clip(S1, @"hz0", "hw_lo", "hw_hi");
        NSString *hrad0c = B.clip(S1, @"hrad0", "z_lo", "hr_hi");
        NSString *fx0c = B.clip(S1, @"fx0", "m1_lo", "o_hi");
        NSString *fz0c = B.clip(S1, @"fz0", "m1_lo", "o_hi");
        NSString *noc0c = B.clip(S1, @"noc0", "z_lo", "o_hi");
        NSString *cur0c = B.clip(S1, @"cur0", "m1_lo", "o_hi");
        NSString *ph0c = B.clip(S1, @"ph0", "ph_lo", "ph_hi");

        NSString *altBias = B.clip_cmd(S1, zeroS1, @"cmd_gy", "gy_lo", "dt_hi");
        NSString *dtScale = B.clip_cmd(S1, zeroS1, @"cmd_dts", "z_lo", "dt_hi");
        NSString *plX = B.clip_cmd(S1, zeroS1, @"cmd_bx", "hw_lo", "hw_hi");
        NSString *plY = B.clip_cmd(S1, zeroS1, @"cmd_by", "py_lo", "py_hi");
        NSString *plZ = B.clip_cmd(S1, zeroS1, @"cmd_bz", "hw_lo", "hw_hi");
        NSString *plPow = B.clip_cmd(S1, zeroS1, @"cmd_bp", "z_lo", "g3_hi");
        NSString *fRadCmd = B.clip_cmd(S1, zeroS1, @"cmd_br", "z_lo", "fr_hi");
        NSString *fleeR = selF(fRadDefS1, B.clip(S1, fRadCmd, "fr_lo", "fr_hi"), maskF(B.cmp("greater", S1, fRadCmd, @"c_010")));
        NSString *stormCmd = B.clip_cmd(S1, zeroS1, @"cmd_qa", "z_lo", "o_hi");
        NSString *stormExt = B.clip(S1, @"extChg0", "z_lo", "o_hi");
        NSString *storm = B.bin("maximum", S1, stormCmd, stormExt);
        NSString *todCmd = B.clip_cmd(S1, zeroS1, @"cmd_qp", "z_lo", "o_hi");
        NSString *actBias = B.clip_cmd(S1, zeroS1, @"cmd_thr", "m1_lo", "o_hi");
        NSString *orbBias = B.clip_cmd(S1, zeroS1, @"cmd_str", "m1_lo", "o_hi");
        NSString *brkCmd = B.clip_cmd(S1, zeroS1, @"cmd_brk", "z_lo", "o_hi");
        NSString *windX = B.clip_cmd(S1, zeroS1, @"cmd_wx", "w_lo", "w_hi");
        NSString *windY = B.clip_cmd(S1, zeroS1, @"cmd_wy", "wy_lo", "wy_hi");
        NSString *windZ = B.clip_cmd(S1, zeroS1, @"cmd_wz", "w_lo", "w_hi");
        NSString *flgCmd = B.clip_cmd(S1, zeroS1, @"cmd_flg", "z_lo", "o_hi");

        NSString *isRun = maskF(B.cmp("greater", S1, dtScale, @"c_001"));
        NSString *isAct = maskF(B.cmp("greater", S1, hrad0c, @"c_005"));
        NSString *isAdv = B.bin("mul", S1, isRun, isAct);
        NSString *dtEff = B.bin("mul", S1, dtScale, @"c_dt");

        NSString *gAir = maskF(B.cmp("less", S1, gld0c, @"c_half"));
        NSString *gAqua = B.bin("mul", S1, maskF(B.cmp("greater_equal", S1, gld0c, @"c_half")), maskF(B.cmp("less", S1, gld0c, @"c_1p5")));
        NSString *gIns = B.bin("mul", S1, maskF(B.cmp("greater_equal", S1, gld0c, @"c_1p5")), maskF(B.cmp("less", S1, gld0c, @"c_2p5")));
        NSString *gLand = maskF(B.cmp("greater_equal", S1, gld0c, @"c_2p5"));

        NSString *minRelY = B.bin("add", S1,
            B.bin("mul", S1, gAir, @"c_amin_y"),
            B.bin("add", S1, B.bin("mul", S1, gAqua, @"c_qmin_y"), B.bin("mul", S1, gIns, @"c_imin_y")));
        NSString *maxRelY = B.bin("add", S1,
            B.bin("add", S1, B.bin("mul", S1, gAir, @"c_amax_y"), B.bin("mul", S1, gAqua, @"c_qmax_y")),
            B.bin("add", S1, B.bin("mul", S1, gIns, @"c_imax_y"), B.bin("mul", S1, gLand, @"c_lmax_y")));
        NSString *minY = B.clip(S1, B.bin("add", S1, hy0c, minRelY), "py_lo", "py_hi");
        NSString *maxY = B.clip(S1, B.bin("add", S1, hy0c, maxRelY), "py_lo", "py_hi");
        NSString *spanY = B.un("relu", S1, B.bin("sub", S1, maxY, minY));
        NSString *prefY = B.bin("add", S1, minY, B.bin("mul", S1, spanY, B.bin("add", S1, B.bin("mul", S1, B.bin("add", S1, gAir, B.bin("add", S1, gAqua, gIns)), @"w_alt_u"), B.bin("mul", S1, gLand, @"c_005"))));
        NSString *sheltFracY = B.bin("add", S1,
            B.bin("mul", S1, gAir, @"c_010"),
            B.bin("add", S1, B.bin("mul", S1, gAqua, @"c_012"), B.bin("mul", S1, gIns, @"c_008")));
        NSString *sheltY = B.bin("add", S1, minY, B.bin("mul", S1, spanY, sheltFracY));

        NSString *useTod = B.bin("maximum", S1, maskF(B.cmp("greater", S1, flgCmd, @"c_half")), maskF(B.cmp("greater", S1, todCmd, @"c_001")));
        NSString *todUse = selF(halfS1, todCmd, useTod);
        NSString *dayCos = B.un("cos", S1, B.bin("mul", S1, todUse, @"c_2pi"));
        NSString *dayFac = B.clip(S1, B.bin("sub", S1, halfS1, B.bin("mul", S1, dayCos, @"c_half")), "z_lo", "o_hi");
        NSString *diurnal = B.bin("add", S1,
            B.bin("mul", S1, B.one_minus(S1, noc0c, @"c_neg1", @"c_one"), dayFac),
            B.bin("mul", S1, noc0c, B.one_minus(S1, dayFac, @"c_neg1", @"c_one")));
        NSString *actMul = B.clip(S1, B.bin("add", S1, @"c_one", B.bin("mul", S1, actBias, @"c_085")), "act_lo", "act_hi");
        NSString *baseAct = B.clip(S1, B.bin("mul", S1,
            B.bin("mul", S1, B.bin("add", S1, @"c_010", B.bin("mul", S1, diurnal, @"c_090")), actMul),
            B.one_minus(S1, brkCmd, @"c_neg1", @"c_one")), "z_lo", "act_hi");
        NSString *roamAct = B.bin("mul", S1, baseAct, B.one_minus(S1, B.bin("mul", S1, storm, @"c_085"), @"c_neg1", @"c_one"));
        NSString *restSeek = B.clip(S1, B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, c028S1, baseAct)), @"c_2p5"), "z_lo", "o_hi");
        NSString *stormShelt = B.clip(S1, B.bin("mul", S1, storm, @"c_135"), "z_lo", "o_hi");
        NSString *shelterW = B.clip(S1, B.bin("maximum", S1, stormShelt, restSeek), "z_lo", "o_hi");

        NSString *pdx = B.clip(S1, B.bin("sub", S1, px0c, plX), "prel_lo", "prel_hi");
        NSString *pdy = B.clip(S1, B.bin("sub", S1, py0c, plY), "ry_lo", "ry_hi");
        NSString *pdz = B.clip(S1, B.bin("sub", S1, pz0c, plZ), "prel_lo", "prel_hi");
        NSString *pDist = B.un("sqrt", S1, B.bin("add", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, pdx, pdx), B.bin("mul", S1, pdy, pdy)), B.bin("mul", S1, pdz, pdz)), @"c_eps"));
        NSString *pdh2 = B.bin("add", S1, B.bin("mul", S1, pdx, pdx), B.bin("mul", S1, pdz, pdz));
        NSString *pdh = B.bin("maximum", S1, B.un("sqrt", S1, B.bin("add", S1, pdh2, @"c_eps")), @"c_005");
        NSString *hasPdh = maskF(B.cmp("greater", S1, pdh2, @"c_0025"));
        NSString *fDirX = selF(@"w_dir", B.bin("real_div", S1, pdx, pdh), hasPdh);
        NSString *fDirZ = selF(zeroS1, B.bin("real_div", S1, pdz, pdh), hasPdh);

        NSString *fleeUFull = B.clip(S1, B.bin("real_div", S1, B.un("relu", S1, B.bin("sub", S1, fleeR, pDist)), fleeR), "z_lo", "o_hi");
        NSString *closeR = B.bin("mul", S1, fleeR, @"c_045");
        NSString *fleeUClose = B.clip(S1, B.bin("real_div", S1, B.un("relu", S1, B.bin("sub", S1, closeR, pDist)), B.bin("maximum", S1, closeR, @"c_020")), "z_lo", "o_hi");
        NSString *isCurio = maskF(B.cmp("greater", S1, cur0c, @"c_010"));
        NSString *fleeU = selF(fleeUFull, fleeUClose, isCurio);
        NSString *fleeMag = B.bin("mul", S1, B.bin("mul", S1, fleeU, B.bin("add", S1, @"c_040", B.bin("mul", S1, fleeU, @"c_060"))), B.bin("mul", S1, @"c_fstr", plPow));

        NSString *curMaxR = B.bin("mul", S1, fleeR, @"c_135");
        NSString *curSpan = B.bin("maximum", S1, B.bin("mul", S1, fleeR, @"c_045"), @"c_020");
        NSString *curOut = B.clip(S1, B.bin("real_div", S1, B.un("relu", S1, B.bin("sub", S1, curMaxR, pDist)), curSpan), "z_lo", "o_hi");
        NSString *curIn = B.clip(S1, B.bin("real_div", S1, B.un("relu", S1, B.bin("sub", S1, pDist, closeR)), curSpan), "z_lo", "o_hi");
        NSString *curAct = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, isCurio, B.un("relu", S1, cur0c)), B.bin("mul", S1, B.bin("mul", S1, curOut, curIn), B.clip(S1, plPow, "z_lo", "o_hi"))), "z_lo", "o_hi");
        NSString *curMag = B.bin("mul", S1, curAct, @"c_cstr");

        NSString *pNet = B.bin("sub", S1, fleeMag, curMag);
        NSString *aFleeX = B.bin("mul", S1, fDirX, pNet);
        NSString *aFleeZ = B.bin("mul", S1, fDirZ, pNet);
        NSString *aFleeY = B.bin("mul", S1, B.bin("mul", S1, fleeU, B.bin("mul", S1, @"c_fstr", plPow)),
            B.bin("sub", S1,
                B.bin("add", S1, B.bin("mul", S1, gAir, @"c_045"), B.bin("mul", S1, gIns, @"c_025")),
                B.bin("mul", S1, gAqua, @"c_025")));

        NSString *hx = B.clip(S1, B.bin("sub", S1, px0c, hx0c), "rel_lo", "rel_hi");
        NSString *hz = B.clip(S1, B.bin("sub", S1, pz0c, hz0c), "rel_lo", "rel_hi");
        NSString *hr2 = B.bin("add", S1, B.bin("mul", S1, hx, hx), B.bin("mul", S1, hz, hz));
        NSString *hr = B.un("sqrt", S1, B.bin("add", S1, hr2, @"c_eps"));
        NSString *hrSafe = B.bin("maximum", S1, hr, @"c_010");
        NSString *urx = B.bin("real_div", S1, hx, hrSafe);
        NSString *urz = B.bin("real_div", S1, hz, hrSafe);

        NSString *hasOrbBias = maskF(B.cmp("greater", S1, B.un("abs", S1, orbBias), @"c_010"));
        NSString *orbSign = selF(@"w_dir", selF(B.negate(S1, oneS1, @"c_neg1"), oneS1, maskF(B.cmp("greater", S1, orbBias, @"c_zero"))), hasOrbBias);
        NSString *utx = B.bin("mul", S1, B.negate(S1, urz, @"c_neg1"), orbSign);
        NSString *utz = B.bin("mul", S1, urx, orbSign);

        NSString *homeSafe = B.bin("maximum", S1, hrad0c, @"c_one");
        NSString *rOrbit = B.bin("mul", S1, homeSafe, B.bin("add", S1, @"c_006", B.bin("mul", S1, @"c_060", B.one_minus(S1, B.bin("mul", S1, shelterW, @"c_085"), @"c_neg1", @"c_one"))));
        NSString *radOut = B.un("relu", S1, B.bin("sub", S1, hr, rOrbit));
        NSString *radIn = B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, rOrbit, hr)), B.one_minus(S1, curAct, @"c_neg1", @"c_one"));
        NSString *overB = B.un("relu", S1, B.bin("sub", S1, hr, B.bin("mul", S1, homeSafe, @"c_085")));
        NSString *overRatio = B.clip(S1, B.bin("real_div", S1, overB, homeSafe), "z_lo", "dt_hi");
        NSString *kRad = B.bin("mul", S1, @"c_kteth", B.bin("add", S1, B.bin("add", S1, @"c_one", B.bin("mul", S1, shelterW, @"c_200")), B.bin("mul", S1, overRatio, @"c_300")));
        NSString *radNet = B.bin("sub", S1, radOut, B.bin("mul", S1, radIn, @"c_012"));
        NSString *aTethX = B.negate(S1, B.bin("mul", S1, B.bin("mul", S1, urx, radNet), kRad), @"c_neg1");
        NSString *aTethZ = B.negate(S1, B.bin("mul", S1, B.bin("mul", S1, urz, radNet), kRad), @"c_neg1");

        NSString *sheltPull = B.bin("mul", S1, B.bin("mul", S1, @"c_sstr", stormShelt), B.clip(S1, B.bin("mul", S1, hr, @"c_065"), "z_lo", "o_hi"));
        NSString *aSheltX = B.negate(S1, B.bin("mul", S1, urx, sheltPull), @"c_neg1");
        NSString *aSheltZ = B.negate(S1, B.bin("mul", S1, urz, sheltPull), @"c_neg1");

        NSString *guildSpd = B.bin("add", S1,
            B.bin("add", S1, B.bin("mul", S1, gAir, @"c_s_air"), B.bin("mul", S1, gAqua, @"c_s_aqu")),
            B.bin("add", S1, B.bin("mul", S1, gIns, @"c_s_ins"), B.bin("mul", S1, gLand, @"c_s_lnd")));
        NSString *orbKeep = B.one_minus(S1, B.bin("mul", S1, curAct, @"c_075"), @"c_neg1", @"c_one");
        NSString *tgtCruise = B.bin("mul", S1, B.bin("mul", S1, guildSpd, roamAct), orbKeep);
        NSString *wAmp = B.bin("mul", S1, B.bin("mul", S1, roamAct, orbKeep), B.bin("add", S1,
            B.bin("add", S1, B.bin("mul", S1, gAir, @"c_030"), B.bin("mul", S1, gAqua, @"c_035")),
            B.bin("add", S1, B.bin("mul", S1, gIns, @"c_115"), B.bin("mul", S1, gLand, @"c_045"))));
        NSString *wandX = B.bin("mul", S1, B.un("sin", S1, B.bin("add", S1, B.bin("mul", S1, ph0c, @"c_070"), @"w_phase")), wAmp);
        NSString *wandZ = B.bin("mul", S1, B.un("cos", S1, B.bin("add", S1, B.bin("mul", S1, ph0c, @"c_090"), @"w_phase")), wAmp);
        NSString *curDesSpd = B.bin("mul", S1, B.bin("mul", S1, curAct, guildSpd), @"c_065");
        NSString *desVx = B.bin("sub", S1, B.bin("add", S1, B.bin("mul", S1, utx, tgtCruise), wandX), B.bin("mul", S1, fDirX, curDesSpd));
        NSString *desVz = B.bin("sub", S1, B.bin("add", S1, B.bin("mul", S1, utz, tgtCruise), wandZ), B.bin("mul", S1, fDirZ, curDesSpd));
        NSString *aOrbX = B.bin("mul", S1, B.bin("sub", S1, desVx, vx0c), @"c_korb");
        NSString *aOrbZ = B.bin("mul", S1, B.bin("sub", S1, desVz, vz0c), @"c_korb");

        NSString *oscY = B.bin("mul", S1, B.un("sin", S1, B.bin("add", S1, ph0c, @"w_phase")),
            B.bin("mul", S1, roamAct, B.bin("add", S1, B.bin("mul", S1, gAir, @"c_045"), B.bin("add", S1, B.bin("mul", S1, gAqua, @"c_012"), B.bin("mul", S1, gIns, @"c_035")))));
        NSString *tgtY = B.bin("add", S1,
            B.bin("add", S1, B.bin("mul", S1, prefY, B.one_minus(S1, shelterW, @"c_neg1", @"c_one")), B.bin("mul", S1, sheltY, shelterW)),
            B.bin("add", S1, oscY, B.bin("mul", S1, altBias, B.bin("add", S1, gAir, gIns))));
        NSString *kBandY = B.bin("add", S1, @"c_2p5", B.bin("add", S1, B.bin("mul", S1, gLand, @"c_400"), B.bin("mul", S1, gAqua, @"c_300")));
        NSString *dBandY = B.bin("add", S1, @"c_180", B.bin("add", S1, B.bin("mul", S1, gLand, @"c_400"), B.bin("mul", S1, gAqua, @"c_200")));
        NSString *aBandY = B.bin("sub", S1, B.bin("mul", S1, B.bin("sub", S1, tgtY, py0c), kBandY), B.bin("mul", S1, vy0c, dBandY));

        NSString *wMask = B.bin("add", S1, B.bin("mul", S1, gAir, @"c_035"), B.bin("mul", S1, gIns, @"c_045"));
        NSString *aWindX = B.bin("mul", S1, windX, wMask);
        NSString *aWindY = B.bin("mul", S1, B.bin("mul", S1, windY, wMask), @"c_030");
        NSString *aWindZ = B.bin("mul", S1, windZ, wMask);

        NSString *axRaw = B.bin("add", S1, B.bin("add", S1, aTethX, aSheltX), B.bin("add", S1, B.bin("add", S1, aOrbX, aFleeX), aWindX));
        NSString *ayRaw = B.bin("add", S1, B.bin("add", S1, aBandY, aFleeY), aWindY);
        NSString *azRaw = B.bin("add", S1, B.bin("add", S1, aTethZ, aSheltZ), B.bin("add", S1, B.bin("add", S1, aOrbZ, aFleeZ), aWindZ));

        NSString *aLen = B.un("sqrt", S1, B.bin("add", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, axRaw, axRaw), B.bin("mul", S1, ayRaw, ayRaw)), B.bin("mul", S1, azRaw, azRaw)), @"c_eps"));
        NSString *aScale = B.clip(S1, B.scalar_div(S1, @"c_macc", B.bin("maximum", S1, aLen, @"c_eps"), @"c_zero"), "z_lo", "o_hi");
        NSString *ax = B.bin("mul", S1, axRaw, aScale);
        NSString *ay = B.bin("mul", S1, ayRaw, aScale);
        NSString *az = B.bin("mul", S1, azRaw, aScale);

        NSString *vDamp = expDecay(c035S1, dtEff);
        NSString *vxPre = B.bin("mul", S1, B.bin("add", S1, vx0c, B.bin("mul", S1, ax, dtEff)), vDamp);
        NSString *vyPre = B.bin("mul", S1, B.bin("add", S1, vy0c, B.bin("mul", S1, ay, dtEff)), vDamp);
        NSString *vzPre = B.bin("mul", S1, B.bin("add", S1, vz0c, B.bin("mul", S1, az, dtEff)), vDamp);

        NSString *vMax = B.bin("mul", S1, guildSpd, B.bin("add", S1, @"c_one", B.bin("mul", S1, B.bin("mul", S1, fleeU, B.clip(S1, plPow, "z_lo", "pl_hi")), @"c_085")));
        NSString *vLen = B.un("sqrt", S1, B.bin("add", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, vxPre, vxPre), B.bin("mul", S1, vyPre, vyPre)), B.bin("mul", S1, vzPre, vzPre)), @"c_eps"));
        NSString *vScale = B.clip(S1, B.bin("real_div", S1, vMax, B.bin("maximum", S1, vLen, @"c_eps")), "z_lo", "o_hi");
        NSString *vx1 = B.clip(S1, B.bin("mul", S1, vxPre, vScale), "v_lo", "v_hi");
        NSString *vy1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, vyPre, vScale), B.one_minus(S1, B.bin("mul", S1, gLand, @"c_075"), @"c_neg1", @"c_one")), "v_lo", "v_hi");
        NSString *vz1 = B.clip(S1, B.bin("mul", S1, vzPre, vScale), "v_lo", "v_hi");

        NSString *pxRaw = B.bin("add", S1, px0c, B.bin("mul", S1, vx1, dtEff));
        NSString *pyRaw = B.bin("add", S1, py0c, B.bin("mul", S1, vy1, dtEff));
        NSString *pzRaw = B.bin("add", S1, pz0c, B.bin("mul", S1, vz1, dtEff));

        NSString *dx1 = B.clip(S1, B.bin("sub", S1, pxRaw, hx0c), "rel_lo", "rel_hi");
        NSString *dz1 = B.clip(S1, B.bin("sub", S1, pzRaw, hz0c), "rel_lo", "rel_hi");
        NSString *r1 = B.un("sqrt", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, dx1, dx1), B.bin("mul", S1, dz1, dz1)), @"c_eps"));
        NSString *rCap = B.bin("maximum", S1, B.bin("mul", S1, hrad0c, @"c_125"), @"c_half");
        NSString *rScale = B.clip(S1, B.bin("real_div", S1, rCap, B.bin("maximum", S1, r1, @"c_eps")), "z_lo", "o_hi");
        NSString *px1 = B.clip(S1, B.bin("add", S1, hx0c, B.bin("mul", S1, dx1, rScale)), "hw_lo", "hw_hi");
        NSString *pz1 = B.clip(S1, B.bin("add", S1, hz0c, B.bin("mul", S1, dz1, rScale)), "hw_lo", "hw_hi");
        NSString *py1 = B.clip(S1, B.bin("minimum", S1, B.bin("maximum", S1, pyRaw, minY), maxY), "py_lo", "py_hi");

        NSString *hSpd2 = B.bin("add", S1, B.bin("mul", S1, vx1, vx1), B.bin("mul", S1, vz1, vz1));
        NSString *hSpd = B.un("sqrt", S1, B.bin("add", S1, hSpd2, @"c_eps"));
        NSString *hasMove = maskF(B.cmp("greater", S1, hSpd, @"c_008"));
        NSString *tvx = B.bin("real_div", S1, vx1, B.bin("maximum", S1, hSpd, @"c_008"));
        NSString *tvz = B.bin("real_div", S1, vz1, B.bin("maximum", S1, hSpd, @"c_008"));

        NSString *f02 = B.bin("add", S1, B.bin("mul", S1, fx0c, fx0c), B.bin("mul", S1, fz0c, fz0c));
        NSString *f0Ok = maskF(B.cmp("greater", S1, f02, @"c_010"));
        NSString *f0Len = B.bin("maximum", S1, B.un("sqrt", S1, B.bin("add", S1, f02, @"c_eps")), @"c_010");
        NSString *fxBase = selF(zeroS1, B.bin("real_div", S1, fx0c, f0Len), f0Ok);
        NSString *fzBase = selF(oneS1, B.bin("real_div", S1, fz0c, f0Len), f0Ok);

        NSString *hTurn = B.clip(S1, B.bin("mul", S1, dtEff, @"c_600"), "z_lo", "o_hi");
        NSString *fxMix = selF(fxBase, B.bin("add", S1, fxBase, B.bin("mul", S1, B.bin("sub", S1, tvx, fxBase), hTurn)), hasMove);
        NSString *fzMix = selF(fzBase, B.bin("add", S1, fzBase, B.bin("mul", S1, B.bin("sub", S1, tvz, fzBase), hTurn)), hasMove);
        NSString *fm2 = B.bin("add", S1, B.bin("mul", S1, fxMix, fxMix), B.bin("mul", S1, fzMix, fzMix));
        NSString *fmOk = maskF(B.cmp("greater", S1, fm2, @"c_010"));
        NSString *fmLen = B.bin("maximum", S1, B.un("sqrt", S1, B.bin("add", S1, fm2, @"c_eps")), @"c_010");
        NSString *fx1 = selF(fxBase, B.bin("real_div", S1, fxMix, fmLen), fmOk);
        NSString *fz1 = selF(fzBase, B.bin("real_div", S1, fzMix, fmLen), fmOk);

        NSString *spdRatio = B.clip(S1, B.bin("real_div", S1, hSpd, B.bin("maximum", S1, guildSpd, @"c_020")), "z_lo", "dt_hi");
        NSString *gOscMul = B.bin("add", S1,
            B.bin("add", S1, B.bin("mul", S1, gAir, @"c_110"), B.bin("mul", S1, gAqua, @"c_120")),
            B.bin("add", S1, B.bin("mul", S1, gIns, @"c_220"), B.bin("mul", S1, gLand, @"c_090")));
        NSString *oscRate = B.bin("mul", S1, B.bin("mul", S1, @"c_prate", @"w_freq"), B.bin("mul", S1, gOscMul, B.bin("add", S1, @"c_025", B.bin("mul", S1, spdRatio, @"c_075"))));
        NSString *phRaw = B.bin("add", S1, ph0c, B.bin("mul", S1, oscRate, dtEff));
        NSString *phK = B.un("floor", S1, B.bin("mul", S1, B.bin("add", S1, phRaw, @"c_pi"), @"c_inv2pi"));
        NSString *ph1 = B.clip(S1, B.bin("sub", S1, phRaw, B.bin("mul", S1, phK, @"c_2pi")), "ph_lo", "ph_hi");

        NSString *oPx = selF(px0c, px1, isAdv);
        NSString *oPy = selF(py0c, py1, isAdv);
        NSString *oPz = selF(pz0c, pz1, isAdv);
        NSString *oVx = selF(vx0c, vx1, isAdv);
        NSString *oVy = selF(vy0c, vy1, isAdv);
        NSString *oVz = selF(vz0c, vz1, isAdv);
        NSString *oFx = selF(fx0c, fx1, isAdv);
        NSString *oFz = selF(fz0c, fz1, isAdv);
        NSString *oPh = selF(ph0c, ph1, isAdv);

        [mil appendFormat:
            @"        tensor<fp16, [1, 16, %d, %d]> a_out = concat(axis = ax1, interleave = fls, values = ("
             "%@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@"
             "))[name = string(\"a_out\")];\n",
            H, W,
            oPx, oPy, oPz, oVx, oVy, oVz, gld0c,
            hx0c, hy0c, hz0c, hrad0c, oFx, oFz, noc0c, cur0c, oPh];
        [mil appendString:@"    } -> (a_out);\n}\n"];

        ANEKernel *k = ane_compile_mil_ex(
            mil.UTF8String, &wb, 1,
            (size_t)16 * N, 32, (size_t)4 * N, 0,
            errBuf, errBufSize
        );
        free(blob);
        return k;
    }
}
