#import "physics_mil_common.h"

static inline bool validate_grid_dims(int gridH, int gridW, int *outH, int *outW, char *errBuf, size_t errBufSize, const char *name) {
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

ANEKernel *physics_compile_character_motion_3d(
    int gridH,
    int gridW,
    const PhysicsCharacterMotionConfig *cfg,
    char *errBuf,
    size_t errBufSize
) {
    if (!cfg) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "character_motion_3d requires non-NULL config");
        return NULL;
    }
    int H = 0, W = 0;
    if (!validate_grid_dims(gridH, gridW, &H, &W, errBuf, errBufSize, "character_motion_3d")) return NULL;
    if (!mil_all_finite({
            cfg->dt, cfg->gravity, cfg->halfArena, cfg->baseSpeed,
            cfg->groundAccel, cfg->groundBrake, cfg->airAccel, cfg->airDrag,
            cfg->jumpVelocity, cfg->doubleJumpVelocity, cfg->maxAirJumps,
            cfg->minWalkableNy, cfg->slopeUphillPenalty, cfg->minUphillScale,
            cfg->dodgeSpeed, cfg->dodgeDuration, cfg->dodgeDrag,
            cfg->lungeSpeed, cfg->lungeDuration, cfg->lungeDrag,
            cfg->waterDrag, cfg->waterSpeedPenalty}) ||
        cfg->dt <= 0.0f || cfg->dt > 0.25f ||
        cfg->gravity < 0.0f || cfg->gravity > 100.0f ||
        cfg->halfArena < 1.0f || cfg->halfArena > 4096.0f ||
        cfg->baseSpeed <= 0.0f || cfg->baseSpeed > 32.0f ||
        cfg->groundAccel < 0.0f || cfg->groundAccel > 400.0f ||
        cfg->groundBrake < 0.0f || cfg->groundBrake > 400.0f ||
        cfg->airAccel < 0.0f || cfg->airAccel > 200.0f ||
        cfg->airDrag < 0.0f || cfg->airDrag > 32.0f ||
        cfg->jumpVelocity < 0.0f || cfg->jumpVelocity > 30.0f ||
        cfg->doubleJumpVelocity < 0.0f || cfg->doubleJumpVelocity > 30.0f ||
        cfg->maxAirJumps < 0.0f || cfg->maxAirJumps > 8.0f ||
        cfg->minWalkableNy < 0.1f || cfg->minWalkableNy > 0.99f ||
        cfg->slopeUphillPenalty < 0.0f || cfg->slopeUphillPenalty > 2.0f ||
        cfg->minUphillScale < 0.05f || cfg->minUphillScale > 1.0f ||
        cfg->dodgeSpeed < 0.0f || cfg->dodgeSpeed > 32.0f ||
        cfg->dodgeDuration < 0.0f || cfg->dodgeDuration > 5.0f ||
        cfg->dodgeDrag < 0.1f || cfg->dodgeDrag > 64.0f ||
        cfg->lungeSpeed < 0.0f || cfg->lungeSpeed > 32.0f ||
        cfg->lungeDuration < 0.0f || cfg->lungeDuration > 5.0f ||
        cfg->lungeDrag < 0.1f || cfg->lungeDrag > 64.0f ||
        cfg->waterDrag < 0.0f || cfg->waterDrag > 64.0f ||
        cfg->waterSpeedPenalty < 0.0f || cfg->waterSpeedPenalty > 0.95f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid character_motion_3d parameters");
        return NULL;
    }

    size_t N = (size_t)H * (size_t)W;
    std::vector<float> idxGrid(N);
    for (size_t i = 0; i < N; i++) idxGrid[i] = (float)i;

    @autoreleasepool {
        size_t blobBytes = 0;
        uint8_t *blob = mil_make_blob_checked(idxGrid.data(), N, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/charmot_idx.bin", blob, blobBytes};

        char S1[48];
        snprintf(S1, sizeof(S1), "[1, 1, %d, %d]", H, W);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:
            @"    func main<" MIL_OPSET ">(tensor<fp16, [1, 24, %d, %d]> a_state, "
             "tensor<fp16, [1, 1, 1, 32]> b_cmd, tensor<fp16, [1, 4, %d, %d]> c_ext) {\n",
            H, W, H, W];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", H, W];
        [mil appendString:@"        tensor<int32, [4]> szc = const()[name = string(\"szc\"), val = tensor<int32, [4]>([1, 1, 1, 1])];\n"];
        for (int c = 0; c < 23; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];
        for (int ci = 0; ci < 16; ci++)
            [mil appendFormat:@"        tensor<int32, [4]> cb%d = const()[name = string(\"cb%d\"), val = tensor<int32, [4]>([0, 0, 0, %d])];\n", ci, ci, ci];

        [mil appendFormat:
            @"        tensor<fp16, %s> w_idx = const()[name = string(\"w_idx\"), "
             "val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/charmot_idx.bin\"), offset = uint64(64)))];\n",
            S1, S1];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_zero", 0.0f);
        addC("c_one", 1.0f);
        addC("c_neg1", -1.0f);
        addC("c_half", 0.5f);
        addC("c_nhalf", -0.5f);
        addC("c_1p5", 1.5f);
        addC("c_eps", 0.0005f);
        addC("c_001", 0.001f);
        addC("c_0004", 0.0004f);
        addC("c_01", 0.01f);
        addC("c_015", 0.015f);
        addC("c_02", 0.02f);
        addC("c_025", 0.025f);
        addC("c_05", 0.05f);
        addC("c_18", 0.18f);
        addC("c_19", 0.19f);
        addC("c_25", 0.25f);
        addC("c_65", 0.65f);
        addC("c_81", 0.81f);
        addC("c_dt", cfg->dt);
        addC("c_ngrav", -cfg->gravity);
        addC("c_bspd", cfg->baseSpeed);
        addC("c_gacc", cfg->groundAccel);
        addC("c_gbrk", cfg->groundBrake);
        addC("c_rev_acc", fmaxf(cfg->groundAccel, cfg->groundBrake));
        addC("c_aacc", cfg->airAccel);
        addC("c_adrg", cfg->airDrag);
        addC("c_jvel", cfg->jumpVelocity);
        addC("c_djvel", cfg->doubleJumpVelocity);
        addC("c_maxaj", cfg->maxAirJumps);
        addC("c_mny", cfg->minWalkableNy);
        addC("c_upen", cfg->slopeUphillPenalty);
        addC("c_dspd", cfg->dodgeSpeed);
        addC("c_ddur", cfg->dodgeDuration);
        addC("c_ddrg", cfg->dodgeDrag);
        addC("c_lspd", cfg->lungeSpeed);
        addC("c_ldur", cfg->lungeDuration);
        addC("c_ldrg", cfg->lungeDrag);
        addC("c_wdrg", cfg->waterDrag);
        addC("c_wpen", cfg->waterSpeedPenalty);

        auto addS = [&](const char *nm, float v) {
            [mil appendFormat:@"        fp16 %s = const()[name = string(\"%s\"), val = fp16(%.6f)];\n", nm, nm, v];
        };
        addS("z_lo", 0.0f);
        addS("o_hi", 1.0f);
        addS("dt_hi", 2.0f);
        addS("sm_hi", 3.0f);
        addS("d_hi", 16.0f);
        addS("v_lo", -32.0f);
        addS("v_hi", 32.0f);
        addS("vy_lo", -40.0f);
        addS("vy_hi", 30.0f);
        addS("g_lo", -60.0f);
        addS("g_hi", 20.0f);
        addS("sn_lo", -0.85f);
        addS("sn_hi", 0.85f);
        addS("up_lo", cfg->minUphillScale);
        addS("ws_lo", 0.25f);
        addS("bs_lo", 0.05f);
        addS("ar_lo", -cfg->halfArena);
        addS("ar_hi", cfg->halfArena);
        addS("py_lo", -512.0f);
        addS("py_hi", 512.0f);
        addS("sl_lo", -4.0f);
        addS("sl_hi", 2050.0f);
        addS("tm_hi", 10.0f);

        const char *sNames[23] = {
            "px0","py0","pz0","vx0","vy0","vz0",
            "desX0","desZ0","spdM0","gndY0","snx0","snz0",
            "wDep0","impVx0","impVz0","gnd0","airJ0","bTim0",
            "lVx0","lVz0","facX0","facZ0","bDrg0"
        };
        for (int c = 0; c < 23; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = a_state)[name = string(\"s_%s\")];\n", S1, sNames[c], c, sNames[c]];

        const char *eNames[4] = {"extVx0","extVy0","extVz0","extFrz0"};
        for (int c = 0; c < 4; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = c_ext)[name = string(\"e_%s\")];\n", S1, eNames[c], c, eNames[c]];

        const char *cNames[16] = {
            "cmd_gy","cmd_dts","cmd_bx","cmd_by","cmd_bz","cmd_bp","cmd_br",
            "cmd_qa","cmd_qp","cmd_thr","cmd_str","cmd_brk","cmd_wx","cmd_wy","cmd_wz","cmd_flg"
        };
        for (int ci = 0; ci < 16; ci++)
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = slice_by_size(begin = cb%d, size = szc, x = b_cmd)[name = string(\"%s\")];\n", cNames[ci], ci, cNames[ci]];

        MilSSA B(mil);
        NSString *zeroS1 = B.bin("mul", S1, @"w_idx", @"c_zero");
        NSString *oneS1 = B.bin("add", S1, zeroS1, @"c_one");
        NSString *maxAjS1 = B.bin("add", S1, zeroS1, @"c_maxaj");
        NSString *ngravS1 = B.bin("add", S1, zeroS1, @"c_ngrav");
        NSString *jvelS1 = B.bin("add", S1, zeroS1, @"c_jvel");
        NSString *djvelS1 = B.bin("add", S1, zeroS1, @"c_djvel");
        NSString *dspdS1 = B.bin("add", S1, zeroS1, @"c_dspd");
        NSString *lspdS1 = B.bin("add", S1, zeroS1, @"c_lspd");
        NSString *ddurS1 = B.bin("add", S1, zeroS1, @"c_ddur");
        NSString *ldurS1 = B.bin("add", S1, zeroS1, @"c_ldur");
        NSString *ddrgS1 = B.bin("add", S1, zeroS1, @"c_ddrg");
        NSString *ldrgS1 = B.bin("add", S1, zeroS1, @"c_ldrg");
        NSString *gaccS1 = B.bin("add", S1, zeroS1, @"c_gacc");
        NSString *gbrkS1 = B.bin("add", S1, zeroS1, @"c_gbrk");
        NSString *revAccS1 = B.bin("add", S1, zeroS1, @"c_rev_acc");
        NSString *aaccS1 = B.bin("add", S1, zeroS1, @"c_aacc");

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

        NSString *gyCmd = B.clip_cmd(S1, zeroS1, @"cmd_gy", "g_lo", "g_hi");
        NSString *useGyCmd = maskF(B.cmp("greater", S1, B.un("abs", S1, gyCmd), @"c_01"));
        NSString *effGrav = selF(ngravS1, gyCmd, useGyCmd);

        NSString *dtScale = B.clip_cmd(S1, zeroS1, @"cmd_dts", "z_lo", "dt_hi");
        NSString *isRun = maskF(B.cmp("greater", S1, dtScale, @"c_001"));

        NSString *extVx = B.clip(S1, @"extVx0", "v_lo", "v_hi");
        NSString *extVy = B.clip(S1, @"extVy0", "vy_lo", "vy_hi");
        NSString *extVz = B.clip(S1, @"extVz0", "v_lo", "v_hi");
        NSString *extFrz = B.clip(S1, @"extFrz0", "z_lo", "o_hi");
        NSString *extTimeMul = B.one_minus(S1, extFrz, @"c_neg1", @"c_one");
        NSString *dtEff = B.bin("mul", S1, B.bin("mul", S1, dtScale, @"c_dt"), extTimeMul);
        NSString *isAdv = B.bin("mul", S1, isRun, maskF(B.cmp("greater", S1, extTimeMul, @"c_001")));

        NSString *flgCmd = B.clip_cmd(S1, zeroS1, @"cmd_flg", "z_lo", "o_hi");
        NSString *cmdOn = maskF(B.cmp("greater", S1, flgCmd, @"c_half"));
        NSString *slotCmd = B.clip_cmd(S1, zeroS1, @"cmd_wy", "sl_lo", "sl_hi");
        NSString *selAll = maskF(B.cmp("less", S1, slotCmd, @"c_nhalf"));
        NSString *selOne = maskF(B.cmp("less", S1, B.un("abs", S1, B.bin("sub", S1, @"w_idx", slotCmd)), @"c_half"));
        NSString *actorSel = B.bin("mul", S1, cmdOn, B.bin("maximum", S1, selAll, selOne));

        NSString *thrCmd = B.clip_cmd(S1, zeroS1, @"cmd_thr", "v_lo", "v_hi");
        NSString *strCmd = B.clip_cmd(S1, zeroS1, @"cmd_str", "v_lo", "v_hi");
        NSString *brkCmd = B.clip_cmd(S1, zeroS1, @"cmd_brk", "z_lo", "o_hi");
        NSString *spdCmd = B.clip_cmd(S1, zeroS1, @"cmd_wx", "z_lo", "sm_hi");
        NSString *bSclRaw = B.clip_cmd(S1, zeroS1, @"cmd_wz", "z_lo", "dt_hi");
        NSString *terrEn = maskF(B.cmp("greater", S1, B.clip_cmd(S1, zeroS1, @"cmd_br", "z_lo", "o_hi"), @"c_half"));
        NSString *terrSel = B.bin("mul", S1, actorSel, terrEn);
        NSString *gndYCmd = B.clip_cmd(S1, zeroS1, @"cmd_bx", "py_lo", "py_hi");
        NSString *snxCmd = B.clip_cmd(S1, zeroS1, @"cmd_by", "sn_lo", "sn_hi");
        NSString *snzCmd = B.clip_cmd(S1, zeroS1, @"cmd_bz", "sn_lo", "sn_hi");
        NSString *wDepCmd = B.clip_cmd(S1, zeroS1, @"cmd_bp", "z_lo", "o_hi");
        NSString *jmpCmd = B.clip_cmd(S1, zeroS1, @"cmd_qa", "z_lo", "dt_hi");
        NSString *bstCmd = B.clip_cmd(S1, zeroS1, @"cmd_qp", "z_lo", "sm_hi");

        NSString *desX = selF(B.clip(S1, @"desX0", "v_lo", "v_hi"), thrCmd, actorSel);
        NSString *desZ = selF(B.clip(S1, @"desZ0", "v_lo", "v_hi"), strCmd, actorSel);
        NSString *spdMSt = B.clip(S1, @"spdM0", "z_lo", "sm_hi");
        NSString *hasSpdCmd = maskF(B.cmp("greater", S1, spdCmd, @"c_001"));
        NSString *stZero = maskF(B.cmp("less_equal", S1, spdMSt, @"c_001"));
        NSString *spdDefault = selF(spdMSt, oneS1, B.bin("mul", S1, actorSel, stZero));
        NSString *spdBase = selF(spdDefault, spdCmd, B.bin("mul", S1, actorSel, hasSpdCmd));
        NSString *brkKeep = selF(oneS1, B.one_minus(S1, brkCmd, @"c_neg1", @"c_one"), actorSel);
        NSString *effSpdM = B.bin("mul", S1, spdBase, brkKeep);

        NSString *gndY = selF(B.clip(S1, @"gndY0", "py_lo", "py_hi"), gndYCmd, terrSel);
        NSString *snx = selF(B.clip(S1, @"snx0", "sn_lo", "sn_hi"), snxCmd, terrSel);
        NSString *snz = selF(B.clip(S1, @"snz0", "sn_lo", "sn_hi"), snzCmd, terrSel);
        NSString *wDep = selF(B.clip(S1, @"wDep0", "z_lo", "o_hi"), wDepCmd, terrSel);

        NSString *d2 = B.bin("add", S1, B.bin("mul", S1, desX, desX), B.bin("mul", S1, desZ, desZ));
        NSString *dLen = B.un("sqrt", S1, B.bin("add", S1, d2, @"c_eps"));
        NSString *hasIn = maskF(B.cmp("greater", S1, d2, @"c_0004"));
        NSString *normDen = B.bin("maximum", S1, dLen, @"c_one");
        NSString *moveX = selF(zeroS1, B.bin("real_div", S1, desX, normDen), hasIn);
        NSString *moveZ = selF(zeroS1, B.bin("real_div", S1, desZ, normDen), hasIn);

        NSString *uDen = B.bin("maximum", S1, dLen, @"c_01");
        NSString *unitX = B.bin("real_div", S1, desX, uDen);
        NSString *unitZ = B.bin("real_div", S1, desZ, uDen);
        NSString *fXRaw = selF(@"facX0", unitX, hasIn);
        NSString *fZRaw = selF(@"facZ0", unitZ, hasIn);
        NSString *f2 = B.bin("add", S1, B.bin("mul", S1, fXRaw, fXRaw), B.bin("mul", S1, fZRaw, fZRaw));
        NSString *fOk = maskF(B.cmp("greater", S1, f2, @"c_01"));
        NSString *fLen = B.bin("maximum", S1, B.un("sqrt", S1, B.bin("add", S1, f2, @"c_eps")), @"c_01");
        NSString *facX1 = selF(zeroS1, B.bin("real_div", S1, fXRaw, fLen), fOk);
        NSString *facZ1 = selF(oneS1, B.bin("real_div", S1, fZRaw, fLen), fOk);

        NSString *sn2 = B.bin("minimum", S1, B.bin("add", S1, B.bin("mul", S1, snx, snx), B.bin("mul", S1, snz, snz)), @"c_81");
        NSString *sny = B.un("sqrt", S1, B.bin("maximum", S1, B.one_minus(S1, sn2, @"c_neg1", @"c_one"), @"c_19"));
        NSString *isWalk = maskF(B.cmp("greater_equal", S1, sny, @"c_mny"));

        NSString *nearGnd = B.bin("mul", S1,
            maskF(B.cmp("less_equal", S1, @"py0", B.bin("add", S1, gndY, @"c_025"))),
            maskF(B.cmp("less_equal", S1, @"vy0", @"c_05")));
        NSString *wasGnd = B.bin("maximum", S1, maskF(B.cmp("greater", S1, @"gnd0", @"c_half")), nearGnd);

        NSString *dotHN = B.bin("add", S1, B.bin("mul", S1, moveX, snx), B.bin("mul", S1, moveZ, snz));
        NSString *uphill = B.un("relu", S1, B.bin("sub", S1, zeroS1, dotHN));
        NSString *upScale = B.clip(S1, B.bin("real_div", S1, B.bin("sub", S1, sny, B.bin("mul", S1, uphill, @"c_upen")), sny), "up_lo", "o_hi");
        NSString *sny2 = B.bin("mul", S1, sny, sny);
        NSString *slopeProj = B.bin("real_div", S1, sny, B.un("sqrt", S1, B.bin("add", S1, B.bin("add", S1, sny2, B.bin("mul", S1, dotHN, dotHN)), @"c_eps")));
        NSString *gndSlopeFac = B.bin("mul", S1, B.bin("mul", S1, upScale, slopeProj), isWalk);
        NSString *effSlopeFac = selF(oneS1, gndSlopeFac, wasGnd);

        NSString *wSpdMul = B.clip(S1, B.one_minus(S1, B.bin("mul", S1, wDep, @"c_wpen"), @"c_neg1", @"c_one"), "ws_lo", "o_hi");
        NSString *wDragRate = B.bin("mul", S1, wDep, @"c_wdrg");

        NSString *tSpd = B.bin("mul", S1, B.bin("mul", S1, B.bin("mul", S1, @"c_bspd", effSpdM), effSlopeFac), wSpdMul);
        NSString *tvx = B.bin("mul", S1, moveX, tSpd);
        NSString *tvz = B.bin("mul", S1, moveZ, tSpd);

        NSString *lVxCur = B.clip(S1, @"lVx0", "v_lo", "v_hi");
        NSString *lVzCur = B.clip(S1, @"lVz0", "v_lo", "v_hi");
        NSString *dvx = B.bin("sub", S1, tvx, lVxCur);
        NSString *dvz = B.bin("sub", S1, tvz, lVzCur);
        NSString *dvLen = B.un("sqrt", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, dvx, dvx), B.bin("mul", S1, dvz, dvz)), @"c_eps"));

        NSString *lSpd = B.un("sqrt", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, lVxCur, lVxCur), B.bin("mul", S1, lVzCur, lVzCur)), @"c_eps"));
        NSString *isRev = maskF(B.cmp("less", S1, B.bin("add", S1, B.bin("mul", S1, lVxCur, moveX), B.bin("mul", S1, lVzCur, moveZ)), @"c_zero"));
        NSString *gndMoveRate = selF(gaccS1, revAccS1, isRev);
        NSString *gndWalkRate = selF(gbrkS1, gndMoveRate, hasIn);
        NSString *airCoastRate = B.bin("mul", S1, lSpd, @"c_adrg");
        NSString *gndRate = selF(airCoastRate, gndWalkRate, isWalk);
        NSString *airRate = selF(airCoastRate, aaccS1, hasIn);
        NSString *baseRate = selF(airRate, gndRate, wasGnd);

        NSString *inBurst0 = maskF(B.cmp("greater", S1, @"bTim0", @"c_001"));
        NSString *burstCtlMul = selF(oneS1, B.bin("add", S1, zeroS1, @"c_25"), inBurst0);
        NSString *maxDv = B.bin("mul", S1, B.bin("mul", S1, baseRate, burstCtlMul), dtEff);
        NSString *stepFrac = B.clip(S1, B.bin("real_div", S1, maxDv, B.bin("maximum", S1, dvLen, @"c_eps")), "z_lo", "o_hi");
        NSString *lVxStep = B.bin("add", S1, lVxCur, B.bin("mul", S1, dvx, stepFrac));
        NSString *lVzStep = B.bin("add", S1, lVzCur, B.bin("mul", S1, dvz, stepFrac));

        NSString *steepMask = B.bin("mul", S1, wasGnd, B.one_minus(S1, isWalk, @"c_neg1", @"c_one"));
        NSString *slideMag = B.bin("mul", S1, B.bin("mul", S1, B.un("abs", S1, effGrav), @"c_65"), dtEff);
        NSString *lVxSlide = B.bin("add", S1, lVxStep, B.bin("mul", S1, B.bin("mul", S1, snx, slideMag), steepMask));
        NSString *lVzSlide = B.bin("add", S1, lVzStep, B.bin("mul", S1, B.bin("mul", S1, snz, slideMag), steepMask));

        NSString *wDecay = expDecay(wDragRate, dtEff);
        NSString *lVx1 = B.clip(S1, B.bin("mul", S1, lVxSlide, wDecay), "v_lo", "v_hi");
        NSString *lVz1 = B.clip(S1, B.bin("mul", S1, lVzSlide, wDecay), "v_lo", "v_hi");

        NSString *trigDodge = B.bin("mul", S1, B.bin("mul", S1, isAdv, actorSel),
            B.bin("mul", S1, maskF(B.cmp("greater", S1, bstCmd, @"c_half")), maskF(B.cmp("less_equal", S1, bstCmd, @"c_1p5"))));
        NSString *trigLunge = B.bin("mul", S1, B.bin("mul", S1, isAdv, actorSel),
            maskF(B.cmp("greater", S1, bstCmd, @"c_1p5")));
        NSString *trigBurst = B.bin("maximum", S1, trigDodge, trigLunge);
        NSString *hasBScl = maskF(B.cmp("greater", S1, bSclRaw, @"c_05"));
        NSString *bScl = selF(oneS1, B.clip(S1, bSclRaw, "bs_lo", "dt_hi"), hasBScl);
        NSString *bSpd = B.bin("mul", S1, B.bin("mul", S1, selF(dspdS1, lspdS1, trigLunge), bScl), wSpdMul);
        NSString *bDurNew = selF(ddurS1, ldurS1, trigLunge);
        NSString *bDrgNew = selF(ddrgS1, ldrgS1, trigLunge);

        NSString *curBDrg = B.bin("maximum", S1, @"bDrg0", @"c_half");
        NSString *impDecay = expDecay(B.bin("add", S1, curBDrg, wDragRate), dtEff);
        NSString *impVxDec = B.bin("mul", S1, B.clip(S1, @"impVx0", "v_lo", "v_hi"), impDecay);
        NSString *impVzDec = B.bin("mul", S1, B.clip(S1, @"impVz0", "v_lo", "v_hi"), impDecay);
        NSString *bTimDec = B.un("relu", S1, B.bin("sub", S1, B.clip(S1, @"bTim0", "z_lo", "tm_hi"), dtEff));
        NSString *impSpd = B.un("sqrt", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, impVxDec, impVxDec), B.bin("mul", S1, impVzDec, impVzDec)), @"c_eps"));
        NSString *keepImp = B.bin("maximum", S1, maskF(B.cmp("greater", S1, bTimDec, @"c_001")), maskF(B.cmp("greater", S1, impSpd, @"c_02")));
        NSString *impVxClean = B.bin("mul", S1, impVxDec, keepImp);
        NSString *impVzClean = B.bin("mul", S1, impVzDec, keepImp);

        NSString *impVx1 = B.clip(S1, selF(impVxClean, B.bin("mul", S1, facX1, bSpd), trigBurst), "v_lo", "v_hi");
        NSString *impVz1 = B.clip(S1, selF(impVzClean, B.bin("mul", S1, facZ1, bSpd), trigBurst), "v_lo", "v_hi");
        NSString *bTim1 = selF(bTimDec, bDurNew, trigBurst);
        NSString *bDrg1 = selF(@"bDrg0", bDrgNew, trigBurst);

        NSString *vxTot = B.clip(S1, B.bin("add", S1, B.bin("add", S1, lVx1, impVx1), extVx), "v_lo", "v_hi");
        NSString *vzTot = B.clip(S1, B.bin("add", S1, B.bin("add", S1, lVz1, impVz1), extVz), "v_lo", "v_hi");

        NSString *airJBase = selF(B.clip(S1, @"airJ0", "z_lo", "tm_hi"), maxAjS1, wasGnd);
        NSString *wantJump = B.bin("mul", S1, B.bin("mul", S1, isAdv, actorSel), maskF(B.cmp("greater", S1, jmpCmd, @"c_half")));
        NSString *canGndJ = B.bin("mul", S1, wantJump, wasGnd);
        NSString *canAirJ = B.bin("mul", S1, B.bin("mul", S1, wantJump, B.one_minus(S1, wasGnd, @"c_neg1", @"c_one")),
            maskF(B.cmp("greater", S1, airJBase, @"c_half")));
        NSString *doJump = B.bin("maximum", S1, canGndJ, canAirJ);
        NSString *jumpVy = selF(djvelS1, jvelS1, canGndJ);
        NSString *airJPost = selF(airJBase, B.un("relu", S1, B.bin("sub", S1, airJBase, @"c_one")), canAirJ);

        NSString *vyBase = selF(B.clip(S1, @"vy0", "vy_lo", "vy_hi"), jumpVy, doJump);
        NSString *wVyDecay = expDecay(B.bin("mul", S1, wDragRate, @"c_half"), dtEff);
        NSString *vyDamped = B.bin("mul", S1, vyBase, wVyDecay);
        NSString *hasExtUp = maskF(B.cmp("greater", S1, extVy, @"c_05"));
        NSString *hasExtVy = B.bin("mul", S1, maskF(B.cmp("greater", S1, B.un("abs", S1, extVy), @"c_05")), B.one_minus(S1, doJump, @"c_neg1", @"c_one"));
        NSString *stayGndPre = B.bin("mul", S1, B.bin("mul", S1, wasGnd, B.one_minus(S1, doJump, @"c_neg1", @"c_one")),
            B.bin("mul", S1, B.one_minus(S1, hasExtUp, @"c_neg1", @"c_one"),
                maskF(B.cmp("less_equal", S1, @"py0", B.bin("add", S1, gndY, @"c_18")))));
        NSString *vyGrav = B.clip(S1, B.bin("add", S1, vyDamped, B.bin("mul", S1, effGrav, dtEff)), "vy_lo", "vy_hi");
        NSString *vyDriven = selF(vyGrav, extVy, hasExtVy);
        NSString *vyCand = selF(vyDriven, zeroS1, stayGndPre);

        NSString *pyAir = B.bin("add", S1, @"py0", B.bin("mul", S1, vyCand, dtEff));
        NSString *pyCand = selF(pyAir, gndY, stayGndPre);
        NSString *hitGnd = B.bin("mul", S1, B.bin("mul", S1,
            maskF(B.cmp("less_equal", S1, pyCand, B.bin("add", S1, gndY, @"c_015"))),
            maskF(B.cmp("less_equal", S1, vyCand, @"c_05"))),
            B.one_minus(S1, doJump, @"c_neg1", @"c_one"));
        NSString *gnd1 = B.bin("maximum", S1, stayGndPre, hitGnd);
        NSString *py1 = B.clip(S1, selF(pyCand, gndY, gnd1), "py_lo", "py_hi");
        NSString *vy1 = selF(vyCand, zeroS1, gnd1);
        NSString *airJ1 = selF(airJPost, maxAjS1, gnd1);

        NSString *px1 = B.clip(S1, B.bin("add", S1, @"px0", B.bin("mul", S1, vxTot, dtEff)), "ar_lo", "ar_hi");
        NSString *pz1 = B.clip(S1, B.bin("add", S1, @"pz0", B.bin("mul", S1, vzTot, dtEff)), "ar_lo", "ar_hi");

        NSString *ddx = B.bin("sub", S1, px1, @"px0");
        NSString *ddy = B.bin("sub", S1, py1, @"py0");
        NSString *ddz = B.bin("sub", S1, pz1, @"pz0");
        NSString *disp2 = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, ddx, ddx), B.bin("mul", S1, ddy, ddy)), B.bin("mul", S1, ddz, ddz));
        NSString *dispRaw = B.un("sqrt", S1, B.bin("add", S1, disp2, @"c_eps"));
        NSString *disp1 = selF(zeroS1, dispRaw, maskF(B.cmp("greater", S1, disp2, @"c_0004")));

        NSString *oPx = selF(@"px0", px1, isAdv);
        NSString *oPy = selF(@"py0", py1, isAdv);
        NSString *oPz = selF(@"pz0", pz1, isAdv);
        NSString *oVx = selF(@"vx0", vxTot, isAdv);
        NSString *oVy = selF(@"vy0", vy1, isAdv);
        NSString *oVz = selF(@"vz0", vzTot, isAdv);
        NSString *oDesX = selF(@"desX0", desX, isRun);
        NSString *oDesZ = selF(@"desZ0", desZ, isRun);
        NSString *oSpdM = selF(@"spdM0", effSpdM, isRun);
        NSString *oGndY = selF(@"gndY0", gndY, isRun);
        NSString *oSnx = selF(@"snx0", snx, isRun);
        NSString *oSnz = selF(@"snz0", snz, isRun);
        NSString *oWDep = selF(@"wDep0", wDep, isRun);
        NSString *oImpVx = selF(@"impVx0", impVx1, isAdv);
        NSString *oImpVz = selF(@"impVz0", impVz1, isAdv);
        NSString *oGnd = selF(@"gnd0", gnd1, isAdv);
        NSString *oAirJ = selF(@"airJ0", airJ1, isAdv);
        NSString *oBTim = selF(@"bTim0", bTim1, isAdv);
        NSString *oLVx = selF(@"lVx0", lVx1, isAdv);
        NSString *oLVz = selF(@"lVz0", lVz1, isAdv);
        NSString *oFacX = selF(@"facX0", facX1, isAdv);
        NSString *oFacZ = selF(@"facZ0", facZ1, isAdv);
        NSString *oBDrg = selF(@"bDrg0", bDrg1, isAdv);
        NSString *oDisp = selF(zeroS1, disp1, isAdv);

        [mil appendFormat:
            @"        tensor<fp16, [1, 24, %d, %d]> a_out = concat(axis = ax1, interleave = fls, values = ("
             "%@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@"
             "))[name = string(\"a_out\")];\n",
            H, W,
            oPx, oPy, oPz, oVx, oVy, oVz,
            oDesX, oDesZ, oSpdM, oGndY, oSnx, oSnz,
            oWDep, oImpVx, oImpVz, oGnd, oAirJ, oBTim,
            oLVx, oLVz, oFacX, oFacZ, oBDrg, oDisp];
        [mil appendString:@"    } -> (a_out);\n}\n"];

        ANEKernel *k = ane_compile_mil_ex(
            mil.UTF8String, &wb, 1,
            (size_t)24 * N, 32, (size_t)4 * N, 0,
            errBuf, errBufSize
        );
        free(blob);
        return k;
    }
}

ANEKernel *physics_compile_combat_dynamics_3d(
    int gridH,
    int gridW,
    const PhysicsCombatDynamicsConfig *cfg,
    char *errBuf,
    size_t errBufSize
) {
    if (!cfg) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "combat_dynamics_3d requires non-NULL config");
        return NULL;
    }
    int H = 0, W = 0;
    if (!validate_grid_dims(gridH, gridW, &H, &W, errBuf, errBufSize, "combat_dynamics_3d")) return NULL;
    if (!mil_all_finite({
            cfg->dt, cfg->gravity, cfg->halfArena,
            cfg->knockbackSpeed, cfg->knockbackDuration, cfg->knockbackFriction,
            cfg->pullMaxSpeed, cfg->pullDuration, cfg->pullStopRadius,
            cfg->launchHorizSpeed, cfg->launchVertSpeed, cfg->launchRecoveryDuration, cfg->launchLandFriction,
            cfg->airDrag, cfg->parryRecoilSpeed, cfg->parryStaggerDuration,
            cfg->ribbonStiffness, cfg->ribbonDamping, cfg->ribbonCoupling, cfg->ribbonGravity, cfg->ribbonMaxLen}) ||
        cfg->dt <= 0.0f || cfg->dt > 0.25f ||
        cfg->gravity < 0.0f || cfg->gravity > 100.0f ||
        cfg->halfArena < 1.0f || cfg->halfArena > 4096.0f ||
        cfg->knockbackSpeed < 0.0f || cfg->knockbackSpeed > 32.0f ||
        cfg->knockbackDuration < 0.0f || cfg->knockbackDuration > 10.0f ||
        cfg->knockbackFriction < 0.1f || cfg->knockbackFriction > 64.0f ||
        cfg->pullMaxSpeed < 0.0f || cfg->pullMaxSpeed > 32.0f ||
        cfg->pullDuration < 0.0f || cfg->pullDuration > 10.0f ||
        cfg->pullStopRadius < 0.0f || cfg->pullStopRadius > 32.0f ||
        cfg->launchHorizSpeed < 0.0f || cfg->launchHorizSpeed > 32.0f ||
        cfg->launchVertSpeed < 0.0f || cfg->launchVertSpeed > 30.0f ||
        cfg->launchRecoveryDuration < 0.0f || cfg->launchRecoveryDuration > 10.0f ||
        cfg->launchLandFriction < 0.0f || cfg->launchLandFriction > 1.0f ||
        cfg->airDrag < 0.0f || cfg->airDrag > 32.0f ||
        cfg->parryRecoilSpeed < 0.0f || cfg->parryRecoilSpeed > 32.0f ||
        cfg->parryStaggerDuration < 0.0f || cfg->parryStaggerDuration > 10.0f ||
        cfg->ribbonStiffness < 0.0f || cfg->ribbonStiffness > 500.0f ||
        cfg->ribbonDamping < 0.0f || cfg->ribbonDamping > 100.0f ||
        cfg->ribbonCoupling < 0.0f || cfg->ribbonCoupling > 8.0f ||
        cfg->ribbonGravity < 0.0f || cfg->ribbonGravity > 50.0f ||
        cfg->ribbonMaxLen < 0.05f || cfg->ribbonMaxLen > 16.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid combat_dynamics_3d parameters");
        return NULL;
    }

    size_t N = (size_t)H * (size_t)W;
    std::vector<float> idxGrid(N);
    for (size_t i = 0; i < N; i++) idxGrid[i] = (float)i;

    @autoreleasepool {
        size_t blobBytes = 0;
        uint8_t *blob = mil_make_blob_checked(idxGrid.data(), N, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/combat_idx.bin", blob, blobBytes};

        char S1[48];
        snprintf(S1, sizeof(S1), "[1, 1, %d, %d]", H, W);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:
            @"    func main<" MIL_OPSET ">(tensor<fp16, [1, 24, %d, %d]> a_state, "
             "tensor<fp16, [1, 1, 1, 32]> b_cmd) {\n",
            H, W];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", H, W];
        [mil appendString:@"        tensor<int32, [4]> szc = const()[name = string(\"szc\"), val = tensor<int32, [4]>([1, 1, 1, 1])];\n"];
        for (int c = 0; c < 23; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];
        for (int ci = 0; ci < 16; ci++)
            [mil appendFormat:@"        tensor<int32, [4]> cb%d = const()[name = string(\"cb%d\"), val = tensor<int32, [4]>([0, 0, 0, %d])];\n", ci, ci, ci];

        [mil appendFormat:
            @"        tensor<fp16, %s> w_idx = const()[name = string(\"w_idx\"), "
             "val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/combat_idx.bin\"), offset = uint64(64)))];\n",
            S1, S1];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_zero", 0.0f);
        addC("c_one", 1.0f);
        addC("c_two", 2.0f);
        addC("c_neg1", -1.0f);
        addC("c_half", 0.5f);
        addC("c_nhalf", -0.5f);
        addC("c_1p5", 1.5f);
        addC("c_2p5", 2.5f);
        addC("c_3p5", 3.5f);
        addC("c_4p5", 4.5f);
        addC("c_5p5", 5.5f);
        addC("c_6p5", 6.5f);
        addC("c_eps", 0.0005f);
        addC("c_001", 0.001f);
        addC("c_008", 0.008f);
        addC("c_01", 0.01f);
        addC("c_015", 0.015f);
        addC("c_02", 0.02f);
        addC("c_05", 0.05f);
        addC("c_10", 0.10f);
        addC("c_35", 0.35f);
        addC("c_40", 0.40f);
        addC("c_80", 0.80f);
        addC("c_4p0", 4.0f);
        addC("c_dt", cfg->dt);
        addC("c_ngrav", -cfg->gravity);
        addC("c_kb_spd", cfg->knockbackSpeed);
        addC("c_kb_dur", cfg->knockbackDuration);
        addC("c_kb_frc", cfg->knockbackFriction);
        addC("c_kb_frc_rec", cfg->knockbackFriction * 1.5f);
        addC("c_pl_spd", cfg->pullMaxSpeed);
        addC("c_pl_dur", cfg->pullDuration);
        addC("c_pl_rad", cfg->pullStopRadius);
        addC("c_ln_h", cfg->launchHorizSpeed);
        addC("c_ln_v", cfg->launchVertSpeed);
        addC("c_ln_rec", cfg->launchRecoveryDuration);
        addC("c_ln_frc", cfg->launchLandFriction);
        addC("c_adrg", cfg->airDrag);
        addC("c_pr_spd", cfg->parryRecoilSpeed);
        addC("c_pr_dur", cfg->parryStaggerDuration);
        addC("c_rk", cfg->ribbonStiffness);
        addC("c_rc", cfg->ribbonDamping);
        addC("c_rcpl", cfg->ribbonCoupling);
        addC("c_rgrv", -cfg->ribbonGravity);
        addC("c_rmax", cfg->ribbonMaxLen);

        auto addS = [&](const char *nm, float v) {
            [mil appendFormat:@"        fp16 %s = const()[name = string(\"%s\"), val = fp16(%.6f)];\n", nm, nm, v];
        };
        addS("z_lo", 0.0f);
        addS("o_hi", 1.0f);
        addS("dt_hi", 2.0f);
        addS("im_hi", 4.0f);
        addS("im_lo_p", 0.25f);
        addS("im_lo_l", 0.40f);
        addS("im_hi_l", 1.50f);
        addS("m_hi", 8.0f);
        addS("tm_hi", 10.0f);
        addS("d_hi", 16.0f);
        addS("v_lo", -32.0f);
        addS("v_hi", 32.0f);
        addS("vy_lo", -40.0f);
        addS("vy_hi", 30.0f);
        addS("g_lo", -60.0f);
        addS("g_hi", 20.0f);
        addS("rad_lo", 0.25f);
        addS("rad_hi", 64.0f);
        addS("sw_lo", -96.0f);
        addS("sw_hi", 96.0f);
        addS("pl_lo", -128.0f);
        addS("pl_hi", 128.0f);
        addS("ar_lo", -cfg->halfArena);
        addS("ar_hi", cfg->halfArena);
        addS("py_lo", -512.0f);
        addS("py_hi", 512.0f);
        addS("sl_lo", -4.0f);
        addS("sl_hi", 2050.0f);
        addS("rm_lo", -cfg->ribbonMaxLen);
        addS("rm_hi", cfg->ribbonMaxLen);

        const char *sNames[23] = {
            "px0","py0","pz0","vx0","vy0","vz0",
            "gndY0","invM0","stg0","lnSt0","plTim0",
            "plAx0","plAy0","plAz0","hsTim0","hsScl0",
            "rbX0","rbY0","rbZ0","rbVx0","rbVy0","rbVz0",
            "impE0"
        };
        for (int c = 0; c < 23; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = a_state)[name = string(\"s_%s\")];\n", S1, sNames[c], c, sNames[c]];

        const char *cNames[16] = {
            "cmd_gy","cmd_dts","cmd_bx","cmd_by","cmd_bz","cmd_bp","cmd_br",
            "cmd_qa","cmd_qp","cmd_thr","cmd_str","cmd_brk","cmd_wx","cmd_wy","cmd_wz","cmd_flg"
        };
        for (int ci = 0; ci < 16; ci++)
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = slice_by_size(begin = cb%d, size = szc, x = b_cmd)[name = string(\"%s\")];\n", cNames[ci], ci, cNames[ci]];

        MilSSA B(mil);
        NSString *zeroS1 = B.bin("mul", S1, @"w_idx", @"c_zero");
        NSString *oneS1 = B.bin("add", S1, zeroS1, @"c_one");
        NSString *twoS1 = B.bin("add", S1, zeroS1, @"c_two");
        NSString *negOneS1 = B.bin("add", S1, zeroS1, @"c_neg1");
        NSString *ngravS1 = B.bin("add", S1, zeroS1, @"c_ngrav");
        NSString *kbSpdS1 = B.bin("add", S1, zeroS1, @"c_kb_spd");
        NSString *kbDurS1 = B.bin("add", S1, zeroS1, @"c_kb_dur");
        NSString *kbFrcS1 = B.bin("add", S1, zeroS1, @"c_kb_frc");
        NSString *kbFrcRecS1 = B.bin("add", S1, zeroS1, @"c_kb_frc_rec");
        NSString *plDurS1 = B.bin("add", S1, zeroS1, @"c_pl_dur");
        NSString *lnHS1 = B.bin("add", S1, zeroS1, @"c_ln_h");
        NSString *lnVS1 = B.bin("add", S1, zeroS1, @"c_ln_v");
        NSString *lnRecS1 = B.bin("add", S1, zeroS1, @"c_ln_rec");
        NSString *prSpdS1 = B.bin("add", S1, zeroS1, @"c_pr_spd");
        NSString *prDurS1 = B.bin("add", S1, zeroS1, @"c_pr_dur");
        NSString *rgrvS1 = B.bin("add", S1, zeroS1, @"c_rgrv");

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

        NSString *gyCmd = B.clip_cmd(S1, zeroS1, @"cmd_gy", "g_lo", "g_hi");
        NSString *effGrav = selF(ngravS1, gyCmd, maskF(B.cmp("greater", S1, B.un("abs", S1, gyCmd), @"c_01")));

        NSString *dtScale = B.clip_cmd(S1, zeroS1, @"cmd_dts", "z_lo", "dt_hi");
        NSString *isRun = maskF(B.cmp("greater", S1, dtScale, @"c_001"));
        NSString *dtReal = B.bin("mul", S1, dtScale, @"c_dt");

        NSString *invM = B.clip(S1, @"invM0", "z_lo", "im_hi");
        NSString *isDyn = maskF(B.cmp("greater", S1, invM, @"c_001"));
        NSString *gndY = B.clip(S1, @"gndY0", "py_lo", "py_hi");

        NSString *modeCmd = B.clip_cmd(S1, zeroS1, @"cmd_flg", "z_lo", "m_hi");
        NSString *slotCmd = B.clip_cmd(S1, zeroS1, @"cmd_brk", "sl_lo", "sl_hi");
        NSString *selAll = maskF(B.cmp("less", S1, slotCmd, @"c_nhalf"));
        NSString *selOne = maskF(B.cmp("less", S1, B.un("abs", S1, B.bin("sub", S1, @"w_idx", slotCmd)), @"c_half"));
        NSString *targetSel = B.bin("maximum", S1, selAll, selOne);

        NSString *mKB = B.bin("mul", S1, maskF(B.cmp("greater", S1, modeCmd, @"c_half")), maskF(B.cmp("less", S1, modeCmd, @"c_1p5")));
        NSString *mPull = B.bin("mul", S1, maskF(B.cmp("greater_equal", S1, modeCmd, @"c_1p5")), maskF(B.cmp("less", S1, modeCmd, @"c_2p5")));
        NSString *mLnch = B.bin("mul", S1, maskF(B.cmp("greater_equal", S1, modeCmd, @"c_2p5")), maskF(B.cmp("less", S1, modeCmd, @"c_3p5")));
        NSString *mPrry = B.bin("mul", S1, maskF(B.cmp("greater_equal", S1, modeCmd, @"c_3p5")), maskF(B.cmp("less", S1, modeCmd, @"c_4p5")));
        NSString *mShck = B.bin("mul", S1, maskF(B.cmp("greater_equal", S1, modeCmd, @"c_4p5")), maskF(B.cmp("less", S1, modeCmd, @"c_5p5")));
        NSString *mRib = B.bin("mul", S1, maskF(B.cmp("greater_equal", S1, modeCmd, @"c_5p5")), maskF(B.cmp("less", S1, modeCmd, @"c_6p5")));

        NSString *trigKB = B.bin("mul", S1, B.bin("mul", S1, isRun, isDyn), B.bin("mul", S1, targetSel, mKB));
        NSString *trigPull = B.bin("mul", S1, B.bin("mul", S1, isRun, isDyn), B.bin("mul", S1, targetSel, mPull));
        NSString *trigLnch = B.bin("mul", S1, B.bin("mul", S1, isRun, isDyn), B.bin("mul", S1, targetSel, mLnch));
        NSString *trigPrry = B.bin("mul", S1, B.bin("mul", S1, isRun, isDyn), B.bin("mul", S1, targetSel, mPrry));
        NSString *trigShck = B.bin("mul", S1, B.bin("mul", S1, isRun, isDyn), mShck);
        NSString *trigRib = B.bin("mul", S1, isRun, B.bin("mul", S1, targetSel, mRib));

        NSString *bxCmd = B.clip_cmd(S1, zeroS1, @"cmd_bx", "ar_lo", "ar_hi");
        NSString *byCmd = B.clip_cmd(S1, zeroS1, @"cmd_by", "py_lo", "py_hi");
        NSString *bzCmd = B.clip_cmd(S1, zeroS1, @"cmd_bz", "ar_lo", "ar_hi");
        NSString *bpCmd = B.clip_cmd(S1, zeroS1, @"cmd_bp", "z_lo", "v_hi");
        NSString *brCmd = B.clip_cmd(S1, zeroS1, @"cmd_br", "z_lo", "rad_hi");
        NSString *hsDurCmd = B.clip_cmd(S1, zeroS1, @"cmd_qa", "z_lo", "tm_hi");
        NSString *hsSclCmd = B.clip_cmd(S1, zeroS1, @"cmd_qp", "z_lo", "o_hi");
        NSString *dirXRaw = B.clip_cmd(S1, zeroS1, @"cmd_thr", "v_lo", "v_hi");
        NSString *dirZRaw = B.clip_cmd(S1, zeroS1, @"cmd_str", "v_lo", "v_hi");
        NSString *wxCmd = B.clip_cmd(S1, zeroS1, @"cmd_wx", "v_lo", "v_hi");
        NSString *wyCmd = B.clip_cmd(S1, zeroS1, @"cmd_wy", "v_lo", "v_hi");
        NSString *wzCmd = B.clip_cmd(S1, zeroS1, @"cmd_wz", "v_lo", "v_hi");

        NSString *d2 = B.bin("add", S1, B.bin("mul", S1, dirXRaw, dirXRaw), B.bin("mul", S1, dirZRaw, dirZRaw));
        NSString *dValid = maskF(B.cmp("greater", S1, d2, @"c_001"));
        NSString *dLen = B.bin("maximum", S1, B.un("sqrt", S1, B.bin("add", S1, d2, @"c_eps")), @"c_01");
        NSString *dirX = selF(zeroS1, B.bin("real_div", S1, dirXRaw, dLen), dValid);
        NSString *dirZ = selF(negOneS1, B.bin("real_div", S1, dirZRaw, dLen), dValid);

        NSString *swDx = B.clip(S1, B.bin("sub", S1, @"px0", bxCmd), "sw_lo", "sw_hi");
        NSString *swDy = B.clip(S1, B.bin("sub", S1, @"py0", byCmd), "sw_lo", "sw_hi");
        NSString *swDz = B.clip(S1, B.bin("sub", S1, @"pz0", bzCmd), "sw_lo", "sw_hi");
        NSString *swR2 = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, swDx, swDx), B.bin("mul", S1, swDy, swDy)), B.bin("mul", S1, swDz, swDz));
        NSString *swR = B.un("sqrt", S1, B.bin("add", S1, swR2, @"c_eps"));
        NSString *swRad = B.clip(S1, brCmd, "rad_lo", "rad_hi");
        NSString *swU = B.clip(S1, B.bin("real_div", S1, B.un("relu", S1, B.bin("sub", S1, swRad, swR)), swRad), "z_lo", "o_hi");
        NSString *swFall = B.bin("mul", S1, B.bin("mul", S1, swU, swU), trigShck);
        NSString *swHasHit = maskF(B.cmp("greater", S1, swFall, @"c_001"));
        NSString *swH2 = B.bin("add", S1, B.bin("mul", S1, swDx, swDx), B.bin("mul", S1, swDz, swDz));
        NSString *swHLen = B.bin("maximum", S1, B.un("sqrt", S1, B.bin("add", S1, swH2, @"c_eps")), @"c_01");
        NSString *swHasDir = maskF(B.cmp("greater", S1, swH2, @"c_001"));
        NSString *swUx = selF(zeroS1, B.bin("real_div", S1, swDx, swHLen), swHasDir);
        NSString *swUz = selF(oneS1, B.bin("real_div", S1, swDz, swHLen), swHasDir);
        NSString *swSpd = B.bin("mul", S1, B.bin("mul", S1, selF(kbSpdS1, bpCmd, maskF(B.cmp("greater", S1, bpCmd, @"c_01"))), swFall), invM);
        NSString *swVy = B.bin("mul", S1, swSpd, @"c_35");
        NSString *swLifts = B.bin("mul", S1, swHasHit, maskF(B.cmp("greater", S1, swVy, @"c_1p5")));

        NSString *hsTimCur = B.clip(S1, @"hsTim0", "z_lo", "tm_hi");
        NSString *hsSclCur = B.clip(S1, @"hsScl0", "z_lo", "o_hi");
        NSString *hsTarget = B.bin("maximum", S1, targetSel, swHasHit);
        NSString *trigHS = B.bin("mul", S1, B.bin("mul", S1, isRun, hsTarget), maskF(B.cmp("greater", S1, hsDurCmd, @"c_001")));
        NSString *hsTimIn = selF(hsTimCur, B.bin("maximum", S1, hsTimCur, hsDurCmd), trigHS);
        NSString *hsSclIn = selF(hsSclCur, hsSclCmd, trigHS);
        NSString *inHS = maskF(B.cmp("greater", S1, hsTimIn, @"c_eps"));
        NSString *effTS = B.bin("mul", S1, selF(oneS1, hsSclIn, inHS), isRun);
        NSString *dtPhys = B.bin("mul", S1, dtReal, effTS);
        NSString *isPhys = maskF(B.cmp("greater", S1, dtPhys, @"c_eps"));
        NSString *hsTim1 = selF(hsTimCur, B.un("relu", S1, B.bin("sub", S1, hsTimIn, dtReal)), isRun);

        NSString *hasBp = maskF(B.cmp("greater", S1, bpCmd, @"c_01"));
        NSString *hasBr = maskF(B.cmp("greater", S1, brCmd, @"c_10"));
        NSString *kbSpd = B.bin("mul", S1, selF(kbSpdS1, bpCmd, hasBp), invM);
        NSString *prSpd = B.bin("mul", S1, selF(prSpdS1, bpCmd, hasBp), invM);
        NSString *lnHSpd = B.bin("mul", S1, selF(lnHS1, bpCmd, hasBp), invM);
        NSString *lnVSpd = B.bin("mul", S1, selF(lnVS1, B.clip(S1, brCmd, "z_lo", "vy_hi"), hasBr), B.clip(S1, invM, "im_lo_l", "im_hi_l"));

        NSString *vxCur = B.clip(S1, @"vx0", "v_lo", "v_hi");
        NSString *vyCur = B.clip(S1, @"vy0", "vy_lo", "vy_hi");
        NSString *vzCur = B.clip(S1, @"vz0", "v_lo", "v_hi");

        NSString *vxImp = B.bin("add", S1, vxCur, B.bin("mul", S1, B.bin("mul", S1, dirX, kbSpd), trigKB));
        NSString *vzImp = B.bin("add", S1, vzCur, B.bin("mul", S1, B.bin("mul", S1, dirZ, kbSpd), trigKB));
        vxImp = B.bin("add", S1, vxImp, B.bin("mul", S1, B.bin("mul", S1, dirX, prSpd), trigPrry));
        vzImp = B.bin("add", S1, vzImp, B.bin("mul", S1, B.bin("mul", S1, dirZ, prSpd), trigPrry));
        vxImp = B.bin("add", S1, vxImp, B.bin("mul", S1, B.bin("mul", S1, dirX, lnHSpd), trigLnch));
        vzImp = B.bin("add", S1, vzImp, B.bin("mul", S1, B.bin("mul", S1, dirZ, lnHSpd), trigLnch));
        NSString *vyImp = selF(vyCur, lnVSpd, trigLnch);
        vxImp = B.bin("add", S1, vxImp, B.bin("mul", S1, swUx, swSpd));
        vzImp = B.bin("add", S1, vzImp, B.bin("mul", S1, swUz, swSpd));
        vyImp = B.bin("add", S1, vyImp, swVy);
        vxImp = B.clip(S1, vxImp, "v_lo", "v_hi");
        vyImp = B.clip(S1, vyImp, "vy_lo", "vy_hi");
        vzImp = B.clip(S1, vzImp, "v_lo", "v_hi");

        NSString *plAx = selF(B.clip(S1, @"plAx0", "ar_lo", "ar_hi"), bxCmd, trigPull);
        NSString *plAy = selF(B.clip(S1, @"plAy0", "py_lo", "py_hi"), byCmd, trigPull);
        NSString *plAz = selF(B.clip(S1, @"plAz0", "ar_lo", "ar_hi"), bzCmd, trigPull);
        NSString *plTimIn = selF(B.clip(S1, @"plTim0", "z_lo", "tm_hi"), plDurS1, trigPull);

        NSString *stgIn = B.clip(S1, @"stg0", "z_lo", "tm_hi");
        stgIn = selF(stgIn, B.bin("maximum", S1, stgIn, kbDurS1), trigKB);
        stgIn = selF(stgIn, B.bin("maximum", S1, stgIn, plDurS1), trigPull);
        stgIn = selF(stgIn, B.bin("maximum", S1, stgIn, prDurS1), trigPrry);
        stgIn = selF(stgIn, B.bin("maximum", S1, stgIn, B.bin("mul", S1, kbDurS1, swFall)), swHasHit);

        NSString *lnStIn = B.clip(S1, @"lnSt0", "z_lo", "dt_hi");
        NSString *anyAirTrig = B.bin("maximum", S1, trigLnch, swLifts);
        lnStIn = selF(lnStIn, oneS1, anyAirTrig);

        NSString *inAir = B.bin("mul", S1, maskF(B.cmp("greater", S1, lnStIn, @"c_half")), maskF(B.cmp("less", S1, lnStIn, @"c_1p5")));
        NSString *inRec = maskF(B.cmp("greater_equal", S1, lnStIn, @"c_1p5"));
        NSString *inPull = B.bin("mul", S1, isDyn, B.bin("mul", S1, maskF(B.cmp("greater", S1, plTimIn, @"c_001")), B.one_minus(S1, inAir, @"c_neg1", @"c_one")));

        NSString *toX = B.clip(S1, B.bin("sub", S1, plAx, @"px0"), "pl_lo", "pl_hi");
        NSString *toZ = B.clip(S1, B.bin("sub", S1, plAz, @"pz0"), "pl_lo", "pl_hi");
        NSString *toDist = B.un("sqrt", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, toX, toX), B.bin("mul", S1, toZ, toZ)), @"c_eps"));
        NSString *toRem = B.un("relu", S1, B.bin("sub", S1, toDist, @"c_pl_rad"));
        NSString *arrived = B.bin("mul", S1, isPhys, maskF(B.cmp("less_equal", S1, toRem, @"c_05")));
        NSString *safeDtPull = B.bin("maximum", S1, dtPhys, @"c_008");
        NSString *pullCap = B.bin("mul", S1, @"c_pl_spd", B.clip(S1, invM, "im_lo_p", "dt_hi"));
        NSString *pullSpd = B.bin("minimum", S1, pullCap, B.bin("real_div", S1, toRem, safeDtPull));
        NSString *pullActive = B.bin("mul", S1, inPull, B.one_minus(S1, arrived, @"c_neg1", @"c_one"));
        NSString *pDirX = B.bin("real_div", S1, toX, B.bin("maximum", S1, toDist, @"c_01"));
        NSString *pDirZ = B.bin("real_div", S1, toZ, B.bin("maximum", S1, toDist, @"c_01"));
        NSString *pullVx = B.bin("mul", S1, pDirX, pullSpd);
        NSString *pullVz = B.bin("mul", S1, pDirZ, pullSpd);

        NSString *gndFric = selF(kbFrcS1, kbFrcRecS1, inRec);
        NSString *hDecay = expDecay(selF(gndFric, B.bin("add", S1, zeroS1, @"c_adrg"), inAir), dtPhys);
        NSString *vxDec = B.bin("mul", S1, vxImp, hDecay);
        NSString *vzDec = B.bin("mul", S1, vzImp, hDecay);
        NSString *vxSel = selF(vxDec, pullVx, pullActive);
        NSString *vzSel = selF(vzDec, pullVz, pullActive);
        NSString *pullArrivedMask = B.bin("mul", S1, inPull, arrived);
        vxSel = selF(vxSel, zeroS1, pullArrivedMask);
        vzSel = selF(vzSel, zeroS1, pullArrivedMask);

        NSString *vyAir = B.clip(S1, B.bin("add", S1, vyImp, B.bin("mul", S1, effGrav, dtPhys)), "vy_lo", "vy_hi");
        NSString *vySel = selF(zeroS1, vyAir, inAir);

        NSString *pxNext = B.clip(S1, B.bin("add", S1, @"px0", B.bin("mul", S1, vxSel, dtPhys)), "ar_lo", "ar_hi");
        NSString *pzNext = B.clip(S1, B.bin("add", S1, @"pz0", B.bin("mul", S1, vzSel, dtPhys)), "ar_lo", "ar_hi");
        NSString *pyAirNext = B.bin("add", S1, @"py0", B.bin("mul", S1, vySel, dtPhys));
        NSString *pyNextPre = selF(gndY, pyAirNext, inAir);

        NSString *landed = B.bin("mul", S1, B.bin("mul", S1, isPhys, inAir),
            B.bin("mul", S1, B.bin("mul", S1,
                maskF(B.cmp("less_equal", S1, pyNextPre, B.bin("add", S1, gndY, @"c_015"))),
                maskF(B.cmp("less_equal", S1, vySel, @"c_zero"))),
                B.one_minus(S1, anyAirTrig, @"c_neg1", @"c_one")));

        NSString *py1 = B.clip(S1, selF(pyNextPre, gndY, landed), "py_lo", "py_hi");
        NSString *vxLand = B.bin("mul", S1, vxSel, @"c_ln_frc");
        NSString *vzLand = B.bin("mul", S1, vzSel, @"c_ln_frc");
        NSString *vxPost = selF(vxSel, vxLand, landed);
        NSString *vzPost = selF(vzSel, vzLand, landed);
        NSString *vyPost = selF(vySel, zeroS1, landed);

        NSString *stgDec = B.un("relu", S1, B.bin("sub", S1, stgIn, dtPhys));
        NSString *stg1 = selF(stgDec, B.bin("maximum", S1, stgDec, lnRecS1), landed);
        NSString *plTimDec = B.un("relu", S1, B.bin("sub", S1, plTimIn, dtPhys));
        NSString *plTim1 = selF(plTimDec, zeroS1, arrived);

        NSString *recDone = B.bin("mul", S1, inRec, maskF(B.cmp("less_equal", S1, stg1, @"c_001")));
        NSString *lnStAfterLand = selF(lnStIn, twoS1, landed);
        NSString *lnSt1 = selF(lnStAfterLand, zeroS1, recDone);

        NSString *hSpd = B.un("sqrt", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, vxPost, vxPost), B.bin("mul", S1, vzPost, vzPost)), @"c_eps"));
        NSString *snapZero = B.bin("mul", S1, B.bin("mul", S1, isPhys, B.one_minus(S1, inAir, @"c_neg1", @"c_one")),
            B.bin("mul", S1, maskF(B.cmp("less", S1, hSpd, @"c_02")),
                maskF(B.cmp("less_equal", S1, stg1, @"c_001"))));
        NSString *vx1 = B.clip(S1, selF(vxPost, zeroS1, snapZero), "v_lo", "v_hi");
        NSString *vz1 = B.clip(S1, selF(vzPost, zeroS1, snapZero), "v_lo", "v_hi");
        NSString *vy1 = B.clip(S1, vyPost, "vy_lo", "vy_hi");

        NSString *rbXCur = B.clip(S1, @"rbX0", "rm_lo", "rm_hi");
        NSString *rbYCur = B.clip(S1, @"rbY0", "rm_lo", "rm_hi");
        NSString *rbZCur = B.clip(S1, @"rbZ0", "rm_lo", "rm_hi");
        NSString *rbVxCur = B.clip(S1, @"rbVx0", "v_lo", "v_hi");
        NSString *rbVyCur = B.clip(S1, @"rbVy0", "v_lo", "v_hi");
        NSString *rbVzCur = B.clip(S1, @"rbVz0", "v_lo", "v_hi");

        NSString *dvActX = B.bin("sub", S1, vxImp, vxCur);
        NSString *dvActY = B.bin("sub", S1, vyImp, vyCur);
        NSString *dvActZ = B.bin("sub", S1, vzImp, vzCur);
        NSString *rbVxIn = B.bin("sub", S1, rbVxCur, B.bin("mul", S1, dvActX, @"c_rcpl"));
        NSString *rbVyIn = B.bin("sub", S1, rbVyCur, B.bin("mul", S1, dvActY, @"c_rcpl"));
        NSString *rbVzIn = B.bin("sub", S1, rbVzCur, B.bin("mul", S1, dvActZ, @"c_rcpl"));

        rbVxIn = B.bin("add", S1, rbVxIn, B.bin("mul", S1, B.bin("mul", S1, dirZ, prSpd), B.bin("mul", S1, trigPrry, @"c_80")));
        rbVyIn = B.bin("add", S1, rbVyIn, B.bin("mul", S1, prSpd, B.bin("mul", S1, trigPrry, @"c_40")));
        rbVzIn = B.bin("sub", S1, rbVzIn, B.bin("mul", S1, B.bin("mul", S1, dirX, prSpd), B.bin("mul", S1, trigPrry, @"c_80")));

        rbVxIn = B.bin("add", S1, rbVxIn, B.bin("mul", S1, wxCmd, trigRib));
        rbVyIn = B.bin("add", S1, rbVyIn, B.bin("mul", S1, wyCmd, trigRib));
        rbVzIn = B.bin("add", S1, rbVzIn, B.bin("mul", S1, wzCmd, trigRib));

        NSString *idleDrive = B.bin("mul", S1, B.bin("mul", S1, isPhys, targetSel), maskF(B.cmp("less", S1, modeCmd, @"c_half")));
        NSString *drvX = B.bin("mul", S1, wxCmd, idleDrive);
        NSString *drvY = B.bin("add", S1, rgrvS1, B.bin("mul", S1, wyCmd, idleDrive));
        NSString *drvZ = B.bin("mul", S1, wzCmd, idleDrive);

        NSString *kDt = B.bin("mul", S1, @"c_rk", dtPhys);
        NSString *cDt = B.bin("mul", S1, @"c_rc", dtPhys);
        NSString *rbDen = B.bin("add", S1, B.bin("add", S1, cDt, B.bin("mul", S1, kDt, dtPhys)), @"c_one");
        NSString *rbNumX = B.bin("add", S1, rbVxIn, B.bin("sub", S1, B.bin("mul", S1, drvX, dtPhys), B.bin("mul", S1, rbXCur, kDt)));
        NSString *rbNumY = B.bin("add", S1, rbVyIn, B.bin("sub", S1, B.bin("mul", S1, drvY, dtPhys), B.bin("mul", S1, rbYCur, kDt)));
        NSString *rbNumZ = B.bin("add", S1, rbVzIn, B.bin("sub", S1, B.bin("mul", S1, drvZ, dtPhys), B.bin("mul", S1, rbZCur, kDt)));
        NSString *rbVx1 = B.clip(S1, B.bin("real_div", S1, rbNumX, rbDen), "v_lo", "v_hi");
        NSString *rbVy1 = B.clip(S1, B.bin("real_div", S1, rbNumY, rbDen), "v_lo", "v_hi");
        NSString *rbVz1 = B.clip(S1, B.bin("real_div", S1, rbNumZ, rbDen), "v_lo", "v_hi");

        NSString *rbXRaw = B.bin("add", S1, rbXCur, B.bin("mul", S1, rbVx1, dtPhys));
        NSString *rbYRaw = B.bin("add", S1, rbYCur, B.bin("mul", S1, rbVy1, dtPhys));
        NSString *rbZRaw = B.bin("add", S1, rbZCur, B.bin("mul", S1, rbVz1, dtPhys));
        NSString *rbLen = B.un("sqrt", S1, B.bin("add", S1, B.bin("add", S1, B.bin("add", S1,
            B.bin("mul", S1, rbXRaw, rbXRaw), B.bin("mul", S1, rbYRaw, rbYRaw)), B.bin("mul", S1, rbZRaw, rbZRaw)), @"c_eps"));
        NSString *rbClamp = B.clip(S1, B.scalar_div(S1, @"c_rmax", B.bin("maximum", S1, rbLen, @"c_eps"), @"c_zero"), "z_lo", "o_hi");
        NSString *rbX1 = B.clip(S1, B.bin("mul", S1, rbXRaw, rbClamp), "rm_lo", "rm_hi");
        NSString *rbY1 = B.clip(S1, B.bin("mul", S1, rbYRaw, rbClamp), "rm_lo", "rm_hi");
        NSString *rbZ1 = B.clip(S1, B.bin("mul", S1, rbZRaw, rbClamp), "rm_lo", "rm_hi");

        NSString *impSpike = B.bin("add", S1,
            B.bin("add", S1, B.bin("mul", S1, trigKB, @"c_one"), B.bin("mul", S1, trigLnch, @"c_1p5")),
            B.bin("add", S1, B.bin("mul", S1, trigPrry, @"c_1p5"),
                B.bin("add", S1, B.bin("mul", S1, swFall, @"c_two"),
                    B.bin("mul", S1, B.bin("mul", S1, landed, B.un("abs", S1, vySel)), @"c_40"))));
        NSString *impEDec = B.bin("mul", S1, B.clip(S1, @"impE0", "z_lo", "tm_hi"), expDecay(B.bin("add", S1, zeroS1, @"c_4p0"), dtPhys));
        NSString *impE1 = B.clip(S1, B.bin("add", S1, impEDec, impSpike), "z_lo", "tm_hi");

        NSString *dynRun = B.bin("mul", S1, isRun, isDyn);
        NSString *oPx = selF(@"px0", pxNext, dynRun);
        NSString *oPy = selF(@"py0", py1, dynRun);
        NSString *oPz = selF(@"pz0", pzNext, dynRun);
        NSString *oVx = selF(@"vx0", vx1, dynRun);
        NSString *oVy = selF(@"vy0", vy1, dynRun);
        NSString *oVz = selF(@"vz0", vz1, dynRun);
        NSString *oStg = selF(@"stg0", stg1, dynRun);
        NSString *oLnSt = selF(@"lnSt0", lnSt1, dynRun);
        NSString *oPlTim = selF(@"plTim0", plTim1, dynRun);
        NSString *oPlAx = selF(@"plAx0", plAx, dynRun);
        NSString *oPlAy = selF(@"plAy0", plAy, dynRun);
        NSString *oPlAz = selF(@"plAz0", plAz, dynRun);
        NSString *oHsTim = selF(@"hsTim0", hsTim1, isRun);
        NSString *oHsScl = selF(@"hsScl0", hsSclIn, isRun);
        NSString *oRbX = selF(@"rbX0", rbX1, isRun);
        NSString *oRbY = selF(@"rbY0", rbY1, isRun);
        NSString *oRbZ = selF(@"rbZ0", rbZ1, isRun);
        NSString *oRbVx = selF(@"rbVx0", rbVx1, isRun);
        NSString *oRbVy = selF(@"rbVy0", rbVy1, isRun);
        NSString *oRbVz = selF(@"rbVz0", rbVz1, isRun);
        NSString *oImpE = selF(@"impE0", impE1, isRun);

        NSString *auxVx = B.bin("mul", S1, oVx, effTS);
        NSString *auxVy = B.bin("mul", S1, oVy, effTS);
        NSString *auxVz = B.bin("mul", S1, oVz, effTS);
        NSString *auxFrz = B.bin("mul", S1, B.one_minus(S1, effTS, @"c_neg1", @"c_one"), isRun);

        [mil appendFormat:
            @"        tensor<fp16, [1, 24, %d, %d]> a_out = concat(axis = ax1, interleave = fls, values = ("
             "%@, %@, %@, %@, %@, %@, gndY0, invM0, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@"
             "))[name = string(\"a_out\")];\n",
            H, W,
            oPx, oPy, oPz, oVx, oVy, oVz,
            oStg, oLnSt, oPlTim, oPlAx, oPlAy, oPlAz,
            oHsTim, oHsScl, oRbX, oRbY, oRbZ, oRbVx, oRbVy, oRbVz,
            oImpE, effTS];
        [mil appendFormat:
            @"        tensor<fp16, [1, 4, %d, %d]> b_aux = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@))[name = string(\"b_aux\")];\n",
            H, W, auxVx, auxVy, auxVz, auxFrz];
        [mil appendString:@"    } -> (a_out, b_aux);\n}\n"];

        ANEKernel *k = ane_compile_mil_ex(
            mil.UTF8String, &wb, 1,
            (size_t)24 * N, 32, 0, (size_t)4 * N,
            errBuf, errBufSize
        );
        free(blob);
        return k;
    }
}
