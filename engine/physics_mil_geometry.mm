#import "physics_mil_common.h"

ANEKernel *physics_compile_obb_3d(int N, float dt, float halfArena, float floorY, float gravity, float kFloor, float dFloor, float kFric, float kCol, float dCol, float dTan, float linDamp, float angDamp, char *errBuf, size_t errBufSize) {
    if (N <= 0 || N > 1024 ||
        !mil_all_finite({dt, halfArena, floorY, gravity, kFloor, dFloor, kFric, kCol, dCol, dTan, linDamp, angDamp}) ||
        dt <= 0.0f || halfArena <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid OBB parameters");
        return NULL;
    }
    @autoreleasepool {
        const int M = 8 * N;
        std::vector<float> sx(8), sy(8), sz(8);
        for (int c = 0; c < 8; c++) {
            sx[c] = (c & 1) ? 1.0f : -1.0f;
            sy[c] = (c & 2) ? 1.0f : -1.0f;
            sz[c] = (c & 4) ? 1.0f : -1.0f;
        }
        std::vector<float> notSelf((size_t)M * N, 1.0f);
        for (int k = 0; k < M; k++) notSelf[(size_t)k * N + (k % N)] = 0.0f;
        std::vector<uint64_t> offs;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked({sx, sy, sz, notSelf}, offs, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;

        char S1[32], S8[32], SM1[32], SMN[32];
        snprintf(S1,  sizeof(S1),  "[1, 1, 1, %d]", N);
        snprintf(S8,  sizeof(S8),  "[1, 8, 1, %d]", N);
        snprintf(SM1, sizeof(SM1), "[1, %d, 1, 1]", M);
        snprintf(SMN, sizeof(SMN), "[1, %d, 1, %d]", M, N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 17, 1, %d]> s_in) {\n", N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        tensor<int32, [1]> red1 = const()[name = string(\"red1\"), val = tensor<int32, [1]>([1])];\n"];
        [mil appendString:@"        tensor<int32, [1]> red3 = const()[name = string(\"red3\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shM1 = const()[name = string(\"shM1\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", M];
        [mil appendFormat:@"        tensor<int32, [4]> sh8N = const()[name = string(\"sh8N\"), val = tensor<int32, [4]>([1, 8, 1, %d])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        for (int c = 0; c < 17; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

        [mil appendFormat:@"        tensor<fp16, [1, 8, 1, 1]> c_sx = const()[name = string(\"c_sx\"), val = tensor<fp16, [1, 8, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n", offs[0]];
        [mil appendFormat:@"        tensor<fp16, [1, 8, 1, 1]> c_sy = const()[name = string(\"c_sy\"), val = tensor<fp16, [1, 8, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n", offs[1]];
        [mil appendFormat:@"        tensor<fp16, [1, 8, 1, 1]> c_sz = const()[name = string(\"c_sz\"), val = tensor<fp16, [1, 8, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n", offs[2]];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> c_ns = const()[name = string(\"c_ns\"), val = tensor<fp16, [1, %d, 1, %d]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n", M, N, M, N, offs[3]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_one", 1.0f); addC("c_two", 2.0f); addC("c_40", 40.0f); addC("c_50", 50.0f);
        addC("c_100", 100.0f); addC("c_1000", 1000.0f); addC("c_tol", 0.015f); addC("c_eps", 0.001f); addC("c_6", 6.0f); addC("c_005", 0.05f);
        addC("c_097", 0.92f); addC("c_pad", 0.016f);
        addC("c_dt", dt); addC("c_hdt", 0.5f * dt); addC("c_nhdt", -0.5f * dt); addC("c_ngdt", -gravity * dt);
        addC("c_flr", floorY); addC("c_ha", halfArena); addC("c_nha", -halfArena);
        addC("c_kf", kFloor); addC("c_df", dFloor); addC("c_fr", -kFric);
        addC("c_kc", kCol); addC("c_dc", dCol); addC("c_dtan", dTan);
        addC("c_ld", linDamp); addC("c_ad", angDamp);

        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 m_one = const()[name = string(\"m_one\"), val = fp16(-1.0)];\n"];
        [mil appendString:@"        fp16 f_lo = const()[name = string(\"f_lo\"), val = fp16(-80.0)];\n"];
        [mil appendString:@"        fp16 f_hi = const()[name = string(\"f_hi\"), val = fp16(80.0)];\n"];
        [mil appendString:@"        fp16 cf_lo = const()[name = string(\"cf_lo\"), val = fp16(-200.0)];\n"];
        [mil appendString:@"        fp16 cf_hi = const()[name = string(\"cf_hi\"), val = fp16(200.0)];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-16.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(16.0)];\n"];
        [mil appendString:@"        fp16 w_lo = const()[name = string(\"w_lo\"), val = fp16(-12.0)];\n"];
        [mil appendString:@"        fp16 w_hi = const()[name = string(\"w_hi\"), val = fp16(12.0)];\n"];

        const char *chNames[17] = {"px","py","pz","vx","vy","vz","qx","qy","qz","qw","wx","wy","wz","hx","hy","hz","invm"};
        for (int c = 0; c < 17; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = s_in)[name = string(\"s_%s\")];\n", S1, chNames[c], c, chNames[c]];

        MilSSA B(mil);
        NSString *px=@"px", *py=@"py", *pz=@"pz", *vx=@"vx", *vy=@"vy", *vz=@"vz";
        NSString *qx=@"qx", *qy=@"qy", *qz=@"qz", *qw=@"qw", *wx=@"wx", *wy=@"wy", *wz=@"wz";
        NSString *hx=@"hx", *hy=@"hy", *hz=@"hz", *invm=@"invm";

        NSString *qxx = B.bin("mul", S1, qx, qx), *qyy = B.bin("mul", S1, qy, qy), *qzz = B.bin("mul", S1, qz, qz);
        NSString *qxy = B.bin("mul", S1, qx, qy), *qxz = B.bin("mul", S1, qx, qz), *qyz = B.bin("mul", S1, qy, qz);
        NSString *qwx = B.bin("mul", S1, qw, qx), *qwy = B.bin("mul", S1, qw, qy), *qwz = B.bin("mul", S1, qw, qz);

        NSString *ux = B.bin("sub", S1, @"c_one", B.bin("mul", S1, B.bin("add", S1, qyy, qzz), @"c_two"));
        NSString *uy = B.bin("mul", S1, B.bin("add", S1, qxy, qwz), @"c_two");
        NSString *uz = B.bin("mul", S1, B.bin("sub", S1, qxz, qwy), @"c_two");

        NSString *vxa = B.bin("mul", S1, B.bin("sub", S1, qxy, qwz), @"c_two");
        NSString *vya = B.bin("sub", S1, @"c_one", B.bin("mul", S1, B.bin("add", S1, qxx, qzz), @"c_two"));
        NSString *vza = B.bin("mul", S1, B.bin("add", S1, qyz, qwx), @"c_two");

        NSString *wxa = B.bin("mul", S1, B.bin("add", S1, qxz, qwy), @"c_two");
        NSString *wya = B.bin("mul", S1, B.bin("sub", S1, qyz, qwx), @"c_two");
        NSString *wza = B.bin("sub", S1, @"c_one", B.bin("mul", S1, B.bin("add", S1, qxx, qyy), @"c_two"));

        NSString *exx = B.bin("mul", S1, ux, hx), *exy = B.bin("mul", S1, uy, hx), *exz = B.bin("mul", S1, uz, hx);
        NSString *eyx = B.bin("mul", S1, vxa, hy), *eyy = B.bin("mul", S1, vya, hy), *eyz = B.bin("mul", S1, vza, hy);
        NSString *ezx = B.bin("mul", S1, wxa, hz), *ezy = B.bin("mul", S1, wya, hz), *ezz = B.bin("mul", S1, wza, hz);

        NSString *rx = B.bin("add", S8, B.bin("add", S8, B.bin("mul", S8, @"c_sx", exx), B.bin("mul", S8, @"c_sy", eyx)), B.bin("mul", S8, @"c_sz", ezx));
        NSString *ry = B.bin("add", S8, B.bin("add", S8, B.bin("mul", S8, @"c_sx", exy), B.bin("mul", S8, @"c_sy", eyy)), B.bin("mul", S8, @"c_sz", ezy));
        NSString *rz = B.bin("add", S8, B.bin("add", S8, B.bin("mul", S8, @"c_sx", exz), B.bin("mul", S8, @"c_sy", eyz)), B.bin("mul", S8, @"c_sz", ezz));

        NSString *cx = B.bin("add", S8, px, rx), *cy = B.bin("add", S8, py, ry), *cz = B.bin("add", S8, pz, rz);
        NSString *vcx = B.bin("add", S8, vx, B.bin("sub", S8, B.bin("mul", S8, wy, rz), B.bin("mul", S8, wz, ry)));
        NSString *vcy = B.bin("add", S8, vy, B.bin("sub", S8, B.bin("mul", S8, wz, rx), B.bin("mul", S8, wx, rz)));
        NSString *vcz = B.bin("add", S8, vz, B.bin("sub", S8, B.bin("mul", S8, wx, ry), B.bin("mul", S8, wy, rx)));

        NSString *fpen = B.un("relu", S8, B.bin("sub", S8, @"c_flr", cy));
        NSString *fhit = B.clip(S8, B.bin("mul", S8, fpen, @"c_40"), "z_lo", "o_hi");
        NSString *ffycRaw = B.clip(S8, B.un("relu", S8, B.bin("sub", S8, B.bin("mul", S8, fpen, @"c_kf"), B.bin("mul", S8, vcy, @"c_df"))), "z_lo", "cf_hi");
        NSString *ffyc = B.bin("mul", S8, ffycRaw, fhit);
        NSString *ffxf = B.bin("mul", S8, B.bin("mul", S8, vcx, @"c_fr"), fhit);
        NSString *ffzf = B.bin("mul", S8, B.bin("mul", S8, vcz, @"c_fr"), fhit);

        NSString *wxl = B.un("relu", S8, B.bin("sub", S8, @"c_nha", cx));
        NSString *wxr = B.un("relu", S8, B.bin("sub", S8, cx, @"c_ha"));
        NSString *fwx = B.bin("mul", S8, B.bin("sub", S8, wxl, wxr), @"c_kf");
        NSString *wzl = B.un("relu", S8, B.bin("sub", S8, @"c_nha", cz));
        NSString *wzr = B.un("relu", S8, B.bin("sub", S8, cz, @"c_ha"));
        NSString *fwz = B.bin("mul", S8, B.bin("sub", S8, wzl, wzr), @"c_kf");
        NSString *ffxc = B.clip(S8, B.bin("add", S8, ffxf, fwx), "cf_lo", "cf_hi");
        NSString *ffzc = B.clip(S8, B.bin("add", S8, ffzf, fwz), "cf_lo", "cf_hi");

        NSString *cxP = B.bin("add", S8, px, B.bin("mul", S8, rx, @"c_097"));
        NSString *cyP = B.bin("add", S8, py, B.bin("mul", S8, ry, @"c_097"));
        NSString *czP = B.bin("add", S8, pz, B.bin("mul", S8, rz, @"c_097"));
        NSString *cxM = B.rsh(SM1, cxP, "shM1"), *cyM = B.rsh(SM1, cyP, "shM1"), *czM = B.rsh(SM1, czP, "shM1");
        NSString *vcxM = B.rsh(SM1, vcx, "shM1"), *vcyM = B.rsh(SM1, vcy, "shM1"), *vczM = B.rsh(SM1, vcz, "shM1");
        NSString *dx = B.bin("sub", SMN, cxM, px), *dy = B.bin("sub", SMN, cyM, py), *dz = B.bin("sub", SMN, czM, pz);

        NSString *lx = B.bin("add", SMN, B.bin("add", SMN, B.bin("mul", SMN, dx, ux),  B.bin("mul", SMN, dy, uy)),  B.bin("mul", SMN, dz, uz));
        NSString *ly = B.bin("add", SMN, B.bin("add", SMN, B.bin("mul", SMN, dx, vxa), B.bin("mul", SMN, dy, vya)), B.bin("mul", SMN, dz, vza));
        NSString *lz = B.bin("add", SMN, B.bin("add", SMN, B.bin("mul", SMN, dx, wxa), B.bin("mul", SMN, dy, wya)), B.bin("mul", SMN, dz, wza));

        NSString *hxp = B.bin("add", S1, hx, @"c_pad"), *hyp = B.bin("add", S1, hy, @"c_pad"), *hzp = B.bin("add", S1, hz, @"c_pad");
        NSString *penX = B.bin("sub", SMN, hxp, B.un("abs", SMN, lx));
        NSString *penY = B.bin("sub", SMN, hyp, B.un("abs", SMN, ly));
        NSString *penZ = B.bin("sub", SMN, hzp, B.un("abs", SMN, lz));
        NSString *minP = B.un("relu", SMN, B.bin("minimum", SMN, B.bin("minimum", SMN, penX, penY), penZ));
        NSString *inside = B.bin("mul", SMN, B.clip(SMN, B.bin("mul", SMN, minP, @"c_100"), "z_lo", "o_hi"), @"c_ns");

        NSString *isX  = B.clip(SMN, B.bin("mul", SMN, B.un("relu", SMN, B.bin("sub", SMN, @"c_tol", B.bin("sub", SMN, penX, minP))), @"c_1000"), "z_lo", "o_hi");
        NSString *isY0 = B.clip(SMN, B.bin("mul", SMN, B.un("relu", SMN, B.bin("sub", SMN, @"c_tol", B.bin("sub", SMN, penY, minP))), @"c_1000"), "z_lo", "o_hi");
        NSString *notX = B.bin("sub", SMN, @"c_one", isX);
        NSString *isY  = B.bin("mul", SMN, isY0, notX);
        NSString *isZ  = B.bin("mul", SMN, notX, B.bin("sub", SMN, @"c_one", isY));

        NSString *nlx = B.bin("mul", SMN, isX, B.clip(SMN, B.bin("mul", SMN, lx, @"c_50"), "m_one", "o_hi"));
        NSString *nly = B.bin("mul", SMN, isY, B.clip(SMN, B.bin("mul", SMN, ly, @"c_50"), "m_one", "o_hi"));
        NSString *nlz = B.bin("mul", SMN, isZ, B.clip(SMN, B.bin("mul", SMN, lz, @"c_50"), "m_one", "o_hi"));

        NSString *nx = B.bin("add", SMN, B.bin("add", SMN, B.bin("mul", SMN, nlx, ux), B.bin("mul", SMN, nly, vxa)), B.bin("mul", SMN, nlz, wxa));
        NSString *ny = B.bin("add", SMN, B.bin("add", SMN, B.bin("mul", SMN, nlx, uy), B.bin("mul", SMN, nly, vya)), B.bin("mul", SMN, nlz, wya));
        NSString *nz = B.bin("add", SMN, B.bin("add", SMN, B.bin("mul", SMN, nlx, uz), B.bin("mul", SMN, nly, vza)), B.bin("mul", SMN, nlz, wza));

        NSString *vjx = B.bin("add", SMN, vx, B.bin("sub", SMN, B.bin("mul", SMN, wy, dz), B.bin("mul", SMN, wz, dy)));
        NSString *vjy = B.bin("add", SMN, vy, B.bin("sub", SMN, B.bin("mul", SMN, wz, dx), B.bin("mul", SMN, wx, dz)));
        NSString *vjz = B.bin("add", SMN, vz, B.bin("sub", SMN, B.bin("mul", SMN, wx, dy), B.bin("mul", SMN, wy, dx)));
        NSString *rvx = B.bin("sub", SMN, vcxM, vjx), *rvy = B.bin("sub", SMN, vcyM, vjy), *rvz = B.bin("sub", SMN, vczM, vjz);

        NSString *vn = B.bin("add", SMN, B.bin("add", SMN, B.bin("mul", SMN, rvx, nx), B.bin("mul", SMN, rvy, ny)), B.bin("mul", SMN, rvz, nz));
        NSString *fnP = B.bin("mul", SMN, B.un("relu", SMN, B.bin("sub", SMN, B.bin("mul", SMN, minP, @"c_kc"), B.bin("mul", SMN, vn, @"c_dc"))), inside);
        NSString *tmul = B.bin("mul", SMN, inside, @"c_dtan");
        NSString *vtx = B.bin("sub", SMN, rvx, B.bin("mul", SMN, vn, nx));
        NSString *vty = B.bin("sub", SMN, rvy, B.bin("mul", SMN, vn, ny));
        NSString *vtz = B.bin("sub", SMN, rvz, B.bin("mul", SMN, vn, nz));
        NSString *fpx = B.clip(SMN, B.bin("sub", SMN, B.bin("mul", SMN, fnP, nx), B.bin("mul", SMN, vtx, tmul)), "cf_lo", "cf_hi");
        NSString *fpy = B.clip(SMN, B.bin("sub", SMN, B.bin("mul", SMN, fnP, ny), B.bin("mul", SMN, vty, tmul)), "cf_lo", "cf_hi");
        NSString *fpz = B.clip(SMN, B.bin("sub", SMN, B.bin("mul", SMN, fnP, nz), B.bin("mul", SMN, vtz, tmul)), "cf_lo", "cf_hi");

        NSString *fcx = B.bin("add", S8, B.rsh(S8, B.rsum(SM1, fpx, "red3"), "sh8N"), ffxc);
        NSString *fcy = B.bin("add", S8, B.rsh(S8, B.rsum(SM1, fpy, "red3"), "sh8N"), ffyc);
        NSString *fcz = B.bin("add", S8, B.rsh(S8, B.rsum(SM1, fpz, "red3"), "sh8N"), ffzc);
        NSString *fix = B.rsum(S1, fcx, "red1"), *fiy = B.rsum(S1, fcy, "red1"), *fiz = B.rsum(S1, fcz, "red1");
        NSString *tix = B.rsum(S1, B.bin("sub", S8, B.bin("mul", S8, ry, fcz), B.bin("mul", S8, rz, fcy)), "red1");
        NSString *tiy = B.rsum(S1, B.bin("sub", S8, B.bin("mul", S8, rz, fcx), B.bin("mul", S8, rx, fcz)), "red1");
        NSString *tiz = B.rsum(S1, B.bin("sub", S8, B.bin("mul", S8, rx, fcy), B.bin("mul", S8, ry, fcx)), "red1");

        NSString *fjx = B.rsum(S1, fpx, "red1"), *fjy = B.rsum(S1, fpy, "red1"), *fjz = B.rsum(S1, fpz, "red1");
        NSString *tjx = B.rsum(S1, B.bin("sub", SMN, B.bin("mul", SMN, dy, fpz), B.bin("mul", SMN, dz, fpy)), "red1");
        NSString *tjy = B.rsum(S1, B.bin("sub", SMN, B.bin("mul", SMN, dz, fpx), B.bin("mul", SMN, dx, fpz)), "red1");
        NSString *tjz = B.rsum(S1, B.bin("sub", SMN, B.bin("mul", SMN, dx, fpy), B.bin("mul", SMN, dy, fpx)), "red1");

        NSString *ftx = B.clip(S1, B.bin("sub", S1, fix, fjx), "f_lo", "f_hi");
        NSString *fty = B.clip(S1, B.bin("sub", S1, fiy, fjy), "f_lo", "f_hi");
        NSString *ftz = B.clip(S1, B.bin("sub", S1, fiz, fjz), "f_lo", "f_hi");
        NSString *ttx = B.clip(S1, B.bin("sub", S1, tix, tjx), "f_lo", "f_hi");
        NSString *tty = B.clip(S1, B.bin("sub", S1, tiy, tjy), "f_lo", "f_hi");
        NSString *ttz = B.clip(S1, B.bin("sub", S1, tiz, tjz), "f_lo", "f_hi");

        NSString *isDyn = B.clip(S1, B.bin("mul", S1, invm, @"c_100"), "z_lo", "o_hi");
        NSString *imdt = B.bin("mul", S1, invm, @"c_dt");
        NSString *h2s = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, hx, hx), B.bin("mul", S1, hy, hy)), B.bin("add", S1, B.bin("mul", S1, hz, hz), @"c_005"));
        NSString *invIDt = B.bin("real_div", S1, B.bin("mul", S1, imdt, @"c_6"), h2s);

        NSString *vx1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, vx, B.bin("mul", S1, ftx, imdt)), @"c_ld"), isDyn), "v_lo", "v_hi");
        NSString *vy1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, vy, B.bin("mul", S1, fty, imdt)), B.bin("mul", S1, isDyn, @"c_ngdt")), @"c_ld"), isDyn), "v_lo", "v_hi");
        NSString *vz1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, vz, B.bin("mul", S1, ftz, imdt)), @"c_ld"), isDyn), "v_lo", "v_hi");

        NSString *wx1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, wx, B.bin("mul", S1, ttx, invIDt)), @"c_ad"), isDyn), "w_lo", "w_hi");
        NSString *wy1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, wy, B.bin("mul", S1, tty, invIDt)), @"c_ad"), isDyn), "w_lo", "w_hi");
        NSString *wz1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, wz, B.bin("mul", S1, ttz, invIDt)), @"c_ad"), isDyn), "w_lo", "w_hi");

        NSString *px1 = B.bin("add", S1, px, B.bin("mul", S1, vx1, @"c_dt"));
        NSString *py1 = B.bin("add", S1, py, B.bin("mul", S1, vy1, @"c_dt"));
        NSString *pz1 = B.bin("add", S1, pz, B.bin("mul", S1, vz1, @"c_dt"));

        NSString *dqx = B.bin("mul", S1, B.bin("add", S1, B.bin("sub", S1, B.bin("mul", S1, wx1, qw), B.bin("mul", S1, wz1, qy)), B.bin("mul", S1, wy1, qz)), @"c_hdt");
        NSString *dqy = B.bin("mul", S1, B.bin("add", S1, B.bin("sub", S1, B.bin("mul", S1, wy1, qw), B.bin("mul", S1, wx1, qz)), B.bin("mul", S1, wz1, qx)), @"c_hdt");
        NSString *dqz = B.bin("mul", S1, B.bin("add", S1, B.bin("sub", S1, B.bin("mul", S1, wz1, qw), B.bin("mul", S1, wy1, qx)), B.bin("mul", S1, wx1, qy)), @"c_hdt");
        NSString *dqw = B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, wx1, qx), B.bin("mul", S1, wy1, qy)), B.bin("mul", S1, wz1, qz)), @"c_nhdt");

        NSString *qxr = B.bin("add", S1, qx, dqx), *qyr = B.bin("add", S1, qy, dqy);
        NSString *qzr = B.bin("add", S1, qz, dqz), *qwr = B.bin("add", S1, qw, dqw);
        NSString *qn2 = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, qxr, qxr), B.bin("mul", S1, qyr, qyr)), B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, qzr, qzr), B.bin("mul", S1, qwr, qwr)), @"c_eps"));
        NSString *qlen = B.un("sqrt", S1, qn2);
        NSString *qx1 = B.bin("real_div", S1, qxr, qlen), *qy1 = B.bin("real_div", S1, qyr, qlen);
        NSString *qz1 = B.bin("real_div", S1, qzr, qlen), *qw1 = B.bin("real_div", S1, qwr, qlen);

        [mil appendFormat:@"        tensor<fp16, [1, 17, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, hx, hy, hz, invm))[name = string(\"out_cat\")];\n",
         N, px1, py1, pz1, vx1, vy1, vz1, qx1, qy1, qz1, qw1, wx1, wy1, wz1];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEWeightBlob wb = {"@model_path/weights/weight.bin", blob, blobBytes};
        ANEKernel *k = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)17 * N, errBuf, errBufSize);
        free(blob);
        return k;
    }
}

ANEKernel *physics_compile_raycast_trimesh_3d(int R, const PhysicsTri3D *tris, int numTris, char *errBuf, size_t errBufSize) {
    if (R <= 0 || R > 4096) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid ray count");
        return NULL;
    }
    if (numTris < 0 || numTris > 65536 || (numTris > 0 && !tris)) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid triangle array or count");
        return NULL;
    }
    @autoreleasepool {
        int T = (numTris == 0) ? 32 : mil_align32_bounded(numTris, 65536);
        if (T == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Triangle count out of range");
            return NULL;
        }
        std::vector<float> v0x(T, 0), v0y(T, -500), v0z(T, 0);
        std::vector<float> e1x(T, 0), e1y(T, 0), e1z(T, 0);
        std::vector<float> e2x(T, 0), e2y(T, 0), e2z(T, 0);
        std::vector<float> invS1(T, 0), invS2(T, 0);
        std::vector<float> tnx(T, 0), tny(T, 1), tnz(T, 0);
        for (int i = 0; i < numTris; i++) {
            float ax = tris[i].v0[0], ay = tris[i].v0[1], az = tris[i].v0[2];
            float bx = tris[i].v1[0], by = tris[i].v1[1], bz = tris[i].v1[2];
            float cx = tris[i].v2[0], cy = tris[i].v2[1], cz = tris[i].v2[2];
            if (!mil_all_finite({ax, ay, az, bx, by, bz, cx, cy, cz})) continue;
            if (fabsf(ax) > 16000.0f || fabsf(ay) > 16000.0f || fabsf(az) > 16000.0f) continue;
            float u1 = bx - ax, u2 = by - ay, u3 = bz - az;
            float w1 = cx - ax, w2 = cy - ay, w3 = cz - az;
            float s1 = sqrtf(u1*u1 + u2*u2 + u3*u3);
            float s2 = sqrtf(w1*w1 + w2*w2 + w3*w3);
            if (isfinite(s1) && isfinite(s2) && s1 >= 1e-3f && s2 >= 1e-3f) {
                float nu1 = u1 / s1, nu2 = u2 / s1, nu3 = u3 / s1;
                float nw1 = w1 / s2, nw2 = w2 / s2, nw3 = w3 / s2;
                float nx = nu2*nw3 - nu3*nw2, ny = nu3*nw1 - nu1*nw3, nz = nu1*nw2 - nu2*nw1;
                float nl = sqrtf(nx*nx + ny*ny + nz*nz);
                if (isfinite(nl) && nl > 1e-6f) {
                    v0x[i] = ax; v0y[i] = ay; v0z[i] = az;
                    e1x[i] = nu1; e1y[i] = nu2; e1z[i] = nu3;
                    e2x[i] = nw1; e2y[i] = nw2; e2z[i] = nw3;
                    invS1[i] = 1.0f / s1;
                    invS2[i] = 1.0f / s2;
                    tnx[i] = nx / nl; tny[i] = ny / nl; tnz[i] = nz / nl;
                }
            }
        }
        std::vector<uint64_t> offs;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked({v0x,v0y,v0z, e1x,e1y,e1z, e2x,e2y,e2z, invS1,invS2, tnx,tny,tnz}, offs, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;

        char SR[32], SR1[32], SRT[32], ST[32];
        snprintf(SR,  sizeof(SR),  "[1, 1, 1, %d]", R);
        snprintf(SR1, sizeof(SR1), "[1, %d, 1, 1]", R);
        snprintf(SRT, sizeof(SRT), "[1, %d, 1, %d]", R, T);
        snprintf(ST,  sizeof(ST),  "[1, 1, 1, %d]", T);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 8, 1, %d]> s_in) {\n", R];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        tensor<int32, [1]> redT = const()[name = string(\"redT\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shR1 = const()[name = string(\"shR1\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", R];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", R];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", R];
        for (int c = 0; c < 6; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

        const char *tNames[14] = {"v0x","v0y","v0z","e1x","e1y","e1z","e2x","e2y","e2z","invS1","invS2","tnx","tny","tnz"};
        for (int i = 0; i < 14; i++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = const()[name = string(\"%s\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n",
             ST, tNames[i], tNames[i], ST, offs[i]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_zero", 0.0f); addC("c_half", 0.5f); addC("c_one", 1.0f); addC("c_one_e", 1.004f);
        addC("c_miss", 100.0f); addC("c_maxt", 99.5f); addC("c_eps", 0.0005f);
        addC("c_500", 500.0f); addC("c_002", 0.002f); addC("c_01", 0.01f); addC("c_tol", 0.03f);
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 uv_lo = const()[name = string(\"uv_lo\"), val = fp16(-4.0)];\n"];
        [mil appendString:@"        fp16 uv_hi = const()[name = string(\"uv_hi\"), val = fp16(4.0)];\n"];
        [mil appendString:@"        fp16 p_lo = const()[name = string(\"p_lo\"), val = fp16(-4096.0)];\n"];
        [mil appendString:@"        fp16 p_hi = const()[name = string(\"p_hi\"), val = fp16(4096.0)];\n"];
        [mil appendString:@"        fp16 t_hi = const()[name = string(\"t_hi\"), val = fp16(100.0)];\n"];

        const char *rNames[6] = {"ox","oy","oz","dx","dy","dz"};
        for (int c = 0; c < 6; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = s_in)[name = string(\"s_%s\")];\n", SR, rNames[c], c, rNames[c]];

        MilSSA B(mil);
        NSString *oxC = B.rsh(SR1, @"ox", "shR1"), *oyC = B.rsh(SR1, @"oy", "shR1"), *ozC = B.rsh(SR1, @"oz", "shR1");
        NSString *dxC = B.rsh(SR1, @"dx", "shR1"), *dyC = B.rsh(SR1, @"dy", "shR1"), *dzC = B.rsh(SR1, @"dz", "shR1");

        NSString *hx = B.bin("sub", SRT, B.bin("mul", SRT, dyC, @"e2z"), B.bin("mul", SRT, dzC, @"e2y"));
        NSString *hy = B.bin("sub", SRT, B.bin("mul", SRT, dzC, @"e2x"), B.bin("mul", SRT, dxC, @"e2z"));
        NSString *hz = B.bin("sub", SRT, B.bin("mul", SRT, dxC, @"e2y"), B.bin("mul", SRT, dyC, @"e2x"));
        NSString *a = B.bin("add", SRT, B.bin("add", SRT, B.bin("mul", SRT, @"e1x", hx), B.bin("mul", SRT, @"e1y", hy)), B.bin("mul", SRT, @"e1z", hz));
        NSString *aOk = B.cmp("greater", SRT, B.un("abs", SRT, a), @"c_002");
        NSString *aSafe = B.sel(SRT, a, @"c_one", aOk);
        NSString *invA = B.sel(SRT, B.bin("real_div", SRT, @"c_one", aSafe), @"c_zero", aOk);

        NSString *sx = B.bin("sub", SRT, oxC, @"v0x"), *sy = B.bin("sub", SRT, oyC, @"v0y"), *sz = B.bin("sub", SRT, ozC, @"v0z");
        NSString *uDot = B.clip(SRT, B.bin("mul", SRT, B.bin("add", SRT, B.bin("add", SRT, B.bin("mul", SRT, sx, hx), B.bin("mul", SRT, sy, hy)), B.bin("mul", SRT, sz, hz)), invA), "p_lo", "p_hi");
        NSString *u = B.clip(SRT, B.bin("mul", SRT, uDot, @"invS1"), "uv_lo", "uv_hi");

        NSString *qx = B.bin("sub", SRT, B.bin("mul", SRT, sy, @"e1z"), B.bin("mul", SRT, sz, @"e1y"));
        NSString *qy = B.bin("sub", SRT, B.bin("mul", SRT, sz, @"e1x"), B.bin("mul", SRT, sx, @"e1z"));
        NSString *qz = B.bin("sub", SRT, B.bin("mul", SRT, sx, @"e1y"), B.bin("mul", SRT, sy, @"e1x"));
        NSString *vDot = B.clip(SRT, B.bin("mul", SRT, B.bin("add", SRT, B.bin("add", SRT, B.bin("mul", SRT, dxC, qx), B.bin("mul", SRT, dyC, qy)), B.bin("mul", SRT, dzC, qz)), invA), "p_lo", "p_hi");
        NSString *v = B.clip(SRT, B.bin("mul", SRT, vDot, @"invS2"), "uv_lo", "uv_hi");
        NSString *t = B.clip(SRT, B.bin("mul", SRT, B.bin("add", SRT, B.bin("add", SRT, B.bin("mul", SRT, @"e2x", qx), B.bin("mul", SRT, @"e2y", qy)), B.bin("mul", SRT, @"e2z", qz)), invA), "uv_lo", "t_hi");

        NSString *gu  = B.clip(SRT, B.bin("mul", SRT, B.un("relu", SRT, B.bin("add", SRT, u, @"c_002")), @"c_500"), "z_lo", "o_hi");
        NSString *gv  = B.clip(SRT, B.bin("mul", SRT, B.un("relu", SRT, B.bin("add", SRT, v, @"c_002")), @"c_500"), "z_lo", "o_hi");
        NSString *guv = B.clip(SRT, B.bin("mul", SRT, B.un("relu", SRT, B.bin("sub", SRT, @"c_one_e", B.bin("add", SRT, u, v))), @"c_500"), "z_lo", "o_hi");
        NSString *gt = B.clip(SRT, B.bin("mul", SRT, B.un("relu", SRT, B.bin("sub", SRT, t, @"c_01")), @"c_500"), "z_lo", "o_hi");
        NSString *gtMax = B.clip(SRT, B.bin("mul", SRT, B.un("relu", SRT, B.bin("sub", SRT, @"c_maxt", t)), @"c_500"), "z_lo", "o_hi");
        NSString *ga = B.clip(SRT, B.bin("mul", SRT, B.un("relu", SRT, B.bin("sub", SRT, B.un("abs", SRT, a), @"c_002")), @"c_500"), "z_lo", "o_hi");
        NSString *hit = B.bin("mul", SRT, B.bin("mul", SRT, B.bin("mul", SRT, gu, gv), B.bin("mul", SRT, guv, B.bin("mul", SRT, gt, gtMax))), ga);

        NSString *tcand = B.sel(SRT, t, @"c_miss", B.cmp("greater", SRT, hit, @"c_half"));
        NSString *tminC = B.rmin(SR1, tcand, "redT");
        NSString *closestT = B.rsh(SR, tminC, "shW");
        NSString *rayHit = B.rsh(SR, B.rmax(SR1, hit, "redT"), "shW");

        NSString *win = B.bin("mul", SRT, B.clip(SRT, B.bin("mul", SRT, B.un("relu", SRT, B.bin("sub", SRT, @"c_tol", B.bin("sub", SRT, tcand, tminC))), @"c_500"), "z_lo", "o_hi"), hit);
        NSString *wsum = B.bin("add", SR, B.rsh(SR, B.rsum(SR1, win, "redT"), "shW"), @"c_eps");
        NSString *hnx = B.bin("real_div", SR, B.rsh(SR, B.rsum(SR1, B.bin("mul", SRT, win, @"tnx"), "redT"), "shW"), wsum);
        NSString *hny = B.bin("real_div", SR, B.rsh(SR, B.rsum(SR1, B.bin("mul", SRT, win, @"tny"), "redT"), "shW"), wsum);
        NSString *hnz = B.bin("real_div", SR, B.rsh(SR, B.rsum(SR1, B.bin("mul", SRT, win, @"tnz"), "redT"), "shW"), wsum);

        NSString *hitX = B.bin("add", SR, @"ox", B.bin("mul", SR, @"dx", closestT));
        NSString *hitY = B.bin("add", SR, @"oy", B.bin("mul", SR, @"dy", closestT));
        NSString *hitZ = B.bin("add", SR, @"oz", B.bin("mul", SR, @"dz", closestT));

        [mil appendFormat:@"        tensor<fp16, [1, 8, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, %@, %@))[name = string(\"out_cat\")];\n",
         R, closestT, rayHit, hitX, hitY, hitZ, hnx, hny, hnz];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEWeightBlob wb = {"@model_path/weights/weight.bin", blob, blobBytes};
        ANEKernel *k = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)8 * R, errBuf, errBufSize);
        free(blob);
        return k;
    }
}

ANEKernel *physics_compile_trimesh_capsule_world_3d(int N, const PhysicsTri3D *tris, int numTris, float dt, float halfArena, float floorY, float gravity, float kTri, float dTri, float kCol, float colDamp, float airDamp, float floorFric, char *errBuf, size_t errBufSize) {
    if (N <= 0 || N > 4096 ||
        !mil_all_finite({dt, halfArena, floorY, gravity, kTri, dTri, kCol, colDamp, airDamp, floorFric}) ||
        dt <= 0.0f || halfArena <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid capsule trimesh parameters");
        return NULL;
    }
    if (numTris < 0 || numTris > 65536 || (numTris > 0 && !tris)) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid triangle array or count");
        return NULL;
    }
    @autoreleasepool {
        int T = (numTris == 0) ? 32 : mil_align32_bounded(numTris, 65536);
        if (T == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Triangle count out of range");
            return NULL;
        }
        std::vector<float> v0x(T, 0), v0y(T, -500), v0z(T, 0);
        std::vector<float> e1x(T, 0), e1y(T, 0), e1z(T, 0);
        std::vector<float> e2x(T, 0), e2y(T, 0), e2z(T, 0);
        std::vector<float> tnx(T, 0), tny(T, 1), tnz(T, 0);
        std::vector<float> bux(T, 0), buy(T, 0), buz(T, 0);
        std::vector<float> bvx(T, 0), bvy(T, 0), bvz(T, 0);
        std::vector<float> triAct(T, 0);
        for (int i = 0; i < numTris; i++) {
            float ax = tris[i].v0[0], ay = tris[i].v0[1], az = tris[i].v0[2];
            float bx = tris[i].v1[0], by = tris[i].v1[1], bz = tris[i].v1[2];
            float cx = tris[i].v2[0], cy = tris[i].v2[1], cz = tris[i].v2[2];
            if (!mil_all_finite({ax, ay, az, bx, by, bz, cx, cy, cz})) continue;
            if (fabsf(ax) > 4096.0f || fabsf(ay) > 4096.0f || fabsf(az) > 4096.0f) continue;
            float u1 = bx - ax, u2 = by - ay, u3 = bz - az;
            float w1 = cx - ax, w2 = cy - ay, w3 = cz - az;
            if (fabsf(u1) > 4096.0f || fabsf(u2) > 4096.0f || fabsf(u3) > 4096.0f ||
                fabsf(w1) > 4096.0f || fabsf(w2) > 4096.0f || fabsf(w3) > 4096.0f) continue;
            float d00 = u1*u1 + u2*u2 + u3*u3;
            float d01 = u1*w1 + u2*w2 + u3*w3;
            float d11 = w1*w1 + w2*w2 + w3*w3;
            float nx = u2*w3 - u3*w2, ny = u3*w1 - u1*w3, nz = u1*w2 - u2*w1;
            float nl = sqrtf(nx*nx + ny*ny + nz*nz);
            float denom = d00*d11 - d01*d01;
            if (d00 <= 1e-10f || d11 <= 1e-10f || nl <= 1e-6f || denom <= 1e-5f * d00 * d11) continue;
            float invD = 1.0f / denom;
            float ux = (d11 * u1 - d01 * w1) * invD, uy = (d11 * u2 - d01 * w2) * invD, uz = (d11 * u3 - d01 * w3) * invD;
            float vx = (d00 * w1 - d01 * u1) * invD, vy = (d00 * w2 - d01 * u2) * invD, vz = (d00 * w3 - d01 * u3) * invD;
            float maxB = fmaxf(fmaxf(fabsf(ux), fmaxf(fabsf(uy), fabsf(uz))), fmaxf(fabsf(vx), fmaxf(fabsf(vy), fabsf(vz))));
            if (!isfinite(maxB) || maxB > 250.0f) continue;
            v0x[i] = ax; v0y[i] = ay; v0z[i] = az;
            e1x[i] = u1; e1y[i] = u2; e1z[i] = u3;
            e2x[i] = w1; e2y[i] = w2; e2z[i] = w3;
            tnx[i] = nx / nl; tny[i] = ny / nl; tnz[i] = nz / nl;
            bux[i] = ux; buy[i] = uy; buz[i] = uz;
            bvx[i] = vx; bvy[i] = vy; bvz[i] = vz;
            triAct[i] = 1.0f;
        }
        std::vector<uint64_t> offs;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked({v0x,v0y,v0z, e1x,e1y,e1z, e2x,e2y,e2z, tnx,tny,tnz, bux,buy,buz, bvx,bvy,bvz, triAct}, offs, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;

        char S1[32], SC[32], SNT[32], SNN[32], ST[32];
        snprintf(S1,  sizeof(S1),  "[1, 1, 1, %d]", N);
        snprintf(SC,  sizeof(SC),  "[1, %d, 1, 1]", N);
        snprintf(SNT, sizeof(SNT), "[1, %d, 1, %d]", N, T);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);
        snprintf(ST,  sizeof(ST),  "[1, 1, 1, %d]", T);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 10, 1, %d]> s_in) {\n", N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        tensor<int32, [1]> red3 = const()[name = string(\"red3\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shC = const()[name = string(\"shC\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        for (int c = 0; c < 9; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

        const char *tNames[19] = {"v0x","v0y","v0z","e1x","e1y","e1z","e2x","e2y","e2z","tnx","tny","tnz","bux","buy","buz","bvx","bvy","bvz","triAct"};
        for (int i = 0; i < 19; i++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = const()[name = string(\"%s\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n",
             ST, tNames[i], tNames[i], ST, offs[i]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_one", 1.0f); addC("c_eps", 0.0005f); addC("c_40", 40.0f); addC("c_100", 100.0f);
        addC("c_045", 0.45f); addC("c_skin", 0.08f);
        addC("c_dt", dt); addC("c_ngdt", -gravity * dt);
        addC("c_kt", kTri * dt); addC("c_dtri", dTri * dt);
        addC("c_kcd", kCol * dt); addC("c_cdd", -colDamp * dt);
        addC("c_flr", floorY); addC("c_ha", halfArena); addC("c_nha", -halfArena);
        addC("c_kw", 480.0f * dt); addC("c_ad", airDamp); addC("c_fr", floorFric);
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-16.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(16.0)];\n"];
        [mil appendString:@"        fp16 q_lo = const()[name = string(\"q_lo\"), val = fp16(-64.0)];\n"];
        [mil appendString:@"        fp16 q_hi = const()[name = string(\"q_hi\"), val = fp16(64.0)];\n"];

        const char *cNames[9] = {"px","py","pz","vx","vy","vz","rad","hh","invm"};
        for (int c = 0; c < 9; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = s_in)[name = string(\"s_%s\")];\n", S1, cNames[c], c, cNames[c]];

        MilSSA B(mil);
        NSString *pxC = B.rsh(SC, @"px", "shC"), *pyC = B.rsh(SC, @"py", "shC"), *pzC = B.rsh(SC, @"pz", "shC");
        NSString *vxC = B.rsh(SC, @"vx", "shC"), *vyC = B.rsh(SC, @"vy", "shC"), *vzC = B.rsh(SC, @"vz", "shC");
        NSString *radC = B.rsh(SC, @"rad", "shC"), *hhC = B.rsh(SC, @"hh", "shC");

        NSString *capTop = B.bin("add", SC, pyC, hhC);
        NSString *capBot = B.bin("sub", SC, pyC, hhC);
        NSString *rx = B.bin("sub", SNT, pxC, @"v0x"), *ry = B.bin("sub", SNT, capBot, @"v0y"), *rz = B.bin("sub", SNT, pzC, @"v0z");
        NSString *sd = B.bin("add", SNT, B.bin("add", SNT, B.bin("mul", SNT, rx, @"tnx"), B.bin("mul", SNT, ry, @"tny")), B.bin("mul", SNT, rz, @"tnz"));
        NSString *qx = B.clip(SNT, B.bin("sub", SNT, rx, B.bin("mul", SNT, sd, @"tnx")), "q_lo", "q_hi");
        NSString *qy = B.clip(SNT, B.bin("sub", SNT, ry, B.bin("mul", SNT, sd, @"tny")), "q_lo", "q_hi");
        NSString *qz = B.clip(SNT, B.bin("sub", SNT, rz, B.bin("mul", SNT, sd, @"tnz")), "q_lo", "q_hi");

        NSString *u0 = B.bin("add", SNT, B.bin("add", SNT, B.bin("mul", SNT, qx, @"bux"), B.bin("mul", SNT, qy, @"buy")), B.bin("mul", SNT, qz, @"buz"));
        NSString *v0 = B.bin("add", SNT, B.bin("add", SNT, B.bin("mul", SNT, qx, @"bvx"), B.bin("mul", SNT, qy, @"bvy")), B.bin("mul", SNT, qz, @"bvz"));
        NSString *uc = B.clip(SNT, u0, "z_lo", "o_hi");
        NSString *vc = B.clip(SNT, v0, "z_lo", "o_hi");
        NSString *uvs = B.bin("maximum", SNT, @"c_one", B.bin("add", SNT, uc, vc));
        NSString *uf = B.bin("real_div", SNT, uc, uvs);
        NSString *vf = B.bin("real_div", SNT, vc, uvs);

        NSString *cpx = B.bin("add", SNT, @"v0x", B.bin("add", SNT, B.bin("mul", SNT, uf, @"e1x"), B.bin("mul", SNT, vf, @"e2x")));
        NSString *cpy = B.bin("add", SNT, @"v0y", B.bin("add", SNT, B.bin("mul", SNT, uf, @"e1y"), B.bin("mul", SNT, vf, @"e2y")));
        NSString *cpz = B.bin("add", SNT, @"v0z", B.bin("add", SNT, B.bin("mul", SNT, uf, @"e1z"), B.bin("mul", SNT, vf, @"e2z")));

        NSString *segY = B.bin("minimum", SNT, capTop, B.bin("maximum", SNT, capBot, cpy));

        NSString *tx = B.bin("sub", SNT, pxC, cpx), *ty = B.bin("sub", SNT, segY, cpy), *tz = B.bin("sub", SNT, pzC, cpz);
        NSString *td2 = B.bin("add", SNT, B.bin("add", SNT, B.bin("mul", SNT, tx, tx), B.bin("mul", SNT, ty, ty)), B.bin("add", SNT, B.bin("mul", SNT, tz, tz), @"c_eps"));
        NSString *tdist = B.un("sqrt", SNT, td2);
        NSString *tpen = B.bin("mul", SNT, B.un("relu", SNT, B.bin("sub", SNT, radC, tdist)), @"triAct");
        NSString *thit = B.clip(SNT, B.bin("mul", SNT, tpen, @"c_40"), "z_lo", "o_hi");

        NSString *pnx = B.bin("real_div", SNT, tx, tdist), *pny = B.bin("real_div", SNT, ty, tdist), *pnz = B.bin("real_div", SNT, tz, tdist);
        NSString *tvn = B.bin("add", SNT, B.bin("add", SNT, B.bin("mul", SNT, vxC, pnx), B.bin("mul", SNT, vyC, pny)), B.bin("mul", SNT, vzC, pnz));
        NSString *tfn = B.bin("mul", SNT, B.un("relu", SNT, B.bin("sub", SNT, B.bin("mul", SNT, tpen, @"c_kt"), B.bin("mul", SNT, tvn, @"c_dtri"))), thit);

        NSString *ftx = B.rsh(S1, B.rsum(SC, B.bin("mul", SNT, tfn, pnx), "red3"), "shW");
        NSString *fty = B.rsh(S1, B.rsum(SC, B.bin("mul", SNT, tfn, pny), "red3"), "shW");
        NSString *ftz = B.rsh(S1, B.rsum(SC, B.bin("mul", SNT, tfn, pnz), "red3"), "shW");

        NSString *radSkin = B.bin("add", SC, radC, @"c_skin");
        NSString *tnear = B.bin("mul", SNT, B.clip(SNT, B.bin("mul", SNT, B.un("relu", SNT, B.bin("sub", SNT, radSkin, tdist)), @"c_40"), "z_lo", "o_hi"), @"triAct");
        NSString *walkable = B.clip(SNT, B.bin("mul", SNT, B.un("relu", SNT, B.bin("sub", SNT, pny, @"c_045")), @"c_40"), "z_lo", "o_hi");
        NSString *onTri = B.rsh(S1, B.rmax(SC, B.bin("mul", SNT, tnear, walkable), "red3"), "shW");

        NSString *bdx = B.bin("sub", SNN, pxC, @"px"), *bdy = B.bin("sub", SNN, pyC, @"py"), *bdz = B.bin("sub", SNN, pzC, @"pz");
        NSString *bd2 = B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, bdx, bdx), B.bin("mul", SNN, bdy, bdy)), B.bin("mul", SNN, bdz, bdz));
        NSString *actW = B.clip(S1, B.bin("mul", S1, @"rad", @"c_100"), "z_lo", "o_hi");
        NSString *actC = B.clip(SC, B.bin("mul", SC, radC, @"c_100"), "z_lo", "o_hi");
        NSString *pairAct = B.bin("mul", SNN, actC, actW);
        NSString *rsum = B.bin("add", SNN, radC, @"rad");
        NSString *ov = B.bin("mul", SNN, B.un("relu", SNN, B.bin("sub", SNN, B.bin("mul", SNN, rsum, rsum), bd2)), pairAct);
        NSString *touch = B.bin("mul", SNN, B.clip(SNN, B.bin("mul", SNN, ov, @"c_40"), "z_lo", "o_hi"), pairAct);
        NSString *fbx = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, ov, bdx), "red3"), "shW"), @"c_kcd");
        NSString *fby = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, ov, bdy), "red3"), "shW"), @"c_kcd");
        NSString *fbz = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, ov, bdz), "red3"), "shW"), @"c_kcd");
        NSString *dpx = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, touch, B.bin("sub", SNN, vxC, @"vx")), "red3"), "shW"), @"c_cdd");
        NSString *dpy = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, touch, B.bin("sub", SNN, vyC, @"vy")), "red3"), "shW"), @"c_cdd");
        NSString *dpz = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, touch, B.bin("sub", SNN, vzC, @"vz")), "red3"), "shW"), @"c_cdd");

        NSString *effH = B.bin("add", S1, @"rad", @"hh");
        NSString *pyb = B.un("relu", S1, B.bin("sub", S1, B.bin("add", S1, @"c_flr", effH), @"py"));
        NSString *fyw = B.bin("mul", S1, pyb, @"c_kw");
        NSString *limHi = B.bin("sub", S1, @"c_ha", @"rad"), *limLo = B.bin("add", S1, @"c_nha", @"rad");
        NSString *fxw = B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, limLo, @"px")), B.un("relu", S1, B.bin("sub", S1, @"px", limHi))), @"c_kw");
        NSString *fzw = B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, limLo, @"pz")), B.un("relu", S1, B.bin("sub", S1, @"pz", limHi))), @"c_kw");

        NSString *onFlr = B.clip(S1, B.bin("mul", S1, pyb, @"c_40"), "z_lo", "o_hi");
        NSString *grounded = B.clip(S1, B.bin("add", S1, onFlr, onTri), "z_lo", "o_hi");
        NSString *frMul = B.bin("sub", S1, @"c_one", B.bin("mul", S1, grounded, @"c_fr"));

        NSString *isDyn = B.clip(S1, B.bin("mul", S1, @"invm", @"c_100"), "z_lo", "o_hi");
        NSString *dvx = B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, ftx, fbx), B.bin("add", S1, dpx, fxw)), @"invm");
        NSString *dvy = B.bin("add", S1, B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, fty, fby), B.bin("add", S1, dpy, fyw)), @"invm"), B.bin("mul", S1, isDyn, @"c_ngdt"));
        NSString *dvz = B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, ftz, fbz), B.bin("add", S1, dpz, fzw)), @"invm");

        NSString *vx1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"vx", dvx), @"c_ad"), frMul), isDyn), "v_lo", "v_hi");
        NSString *vy1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"vy", dvy), @"c_ad"), isDyn), "v_lo", "v_hi");
        NSString *vz1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"vz", dvz), @"c_ad"), frMul), isDyn), "v_lo", "v_hi");

        NSString *px1 = B.bin("add", S1, @"px", B.bin("mul", S1, vx1, @"c_dt"));
        NSString *py1 = B.bin("add", S1, @"py", B.bin("mul", S1, vy1, @"c_dt"));
        NSString *pz1 = B.bin("add", S1, @"pz", B.bin("mul", S1, vz1, @"c_dt"));

        [mil appendFormat:@"        tensor<fp16, [1, 10, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, rad, hh, invm, %@))[name = string(\"out_cat\")];\n",
         N, px1, py1, pz1, vx1, vy1, vz1, grounded];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEWeightBlob wb = {"@model_path/weights/weight.bin", blob, blobBytes};
        ANEKernel *k = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)10 * N, errBuf, errBufSize);
        free(blob);
        return k;
    }
}

ANEKernel *physics_compile_spatial_tiled_3d(int K, int B_cnt, float dt, float halfArena, float floorY, float gravity, float kCol, float colDamp, float kWall, float airDamp, float floorFric, char *errBuf, size_t errBufSize) {
    if (K <= 0 || B_cnt <= 0 || K > 256 || B_cnt > 4096 ||
        !mil_all_finite({dt, halfArena, floorY, gravity, kCol, colDamp, kWall, airDamp, floorFric}) ||
        dt <= 0.0f || halfArena <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid spatial tile parameters");
        return NULL;
    }
    @autoreleasepool {
        char S1[32], SC[32], SBB[32];
        snprintf(S1,  sizeof(S1),  "[%d, 1, 1, %d]", K, B_cnt);
        snprintf(SC,  sizeof(SC),  "[%d, %d, 1, 1]", K, B_cnt);
        snprintf(SBB, sizeof(SBB), "[%d, %d, 1, %d]", K, B_cnt, B_cnt);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [%d, 8, 1, %d]> s_in) {\n", K, B_cnt];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        tensor<int32, [1]> redAx = const()[name = string(\"redAx\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shC = const()[name = string(\"shC\"), val = tensor<int32, [4]>([%d, %d, 1, 1])];\n", K, B_cnt];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([%d, 1, 1, %d])];\n", K, B_cnt];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([%d, 1, 1, %d])];\n", K, B_cnt];
        for (int c = 0; c < 8; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_kcd", kCol * dt); addC("c_cdd", -colDamp * dt); addC("c_kwd", kWall * dt);
        addC("c_half", halfArena); addC("c_nhalf", -halfArena); addC("c_flr", floorY); addC("c_ceil", floorY + 8.5f);
        addC("c_ngdt", -gravity * dt); addC("c_dt", dt); addC("c_adamp", airDamp); addC("c_fric", floorFric);
        addC("c_one", 1.0f); addC("c_40", 40.0f); addC("c_100", 100.0f);
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-16.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(16.0)];\n"];

        const char *cNames[8] = {"x0","y0","z0","vx0","vy0","vz0","rad","invm"};
        for (int c = 0; c < 8; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = s_in)[name = string(\"s_%s\")];\n", S1, cNames[c], c, cNames[c]];

        MilSSA B(mil);
        NSString *dx = B.bin("sub", SBB, B.rsh(SC, @"x0", "shC"), @"x0");
        NSString *dy = B.bin("sub", SBB, B.rsh(SC, @"y0", "shC"), @"y0");
        NSString *dz = B.bin("sub", SBB, B.rsh(SC, @"z0", "shC"), @"z0");
        NSString *d2 = B.bin("add", SBB, B.bin("add", SBB, B.bin("mul", SBB, dx, dx), B.bin("mul", SBB, dy, dy)), B.bin("mul", SBB, dz, dz));
        NSString *radC = B.rsh(SC, @"rad", "shC");
        NSString *actW = B.clip(S1, B.bin("mul", S1, @"rad", @"c_100"), "z_lo", "o_hi");
        NSString *actC = B.clip(SC, B.bin("mul", SC, radC, @"c_100"), "z_lo", "o_hi");
        NSString *pairAct = B.bin("mul", SBB, actC, actW);
        NSString *rsum = B.bin("add", SBB, radC, @"rad");
        NSString *ov = B.bin("mul", SBB, B.un("relu", SBB, B.bin("sub", SBB, B.bin("mul", SBB, rsum, rsum), d2)), pairAct);
        NSString *touch = B.bin("mul", SBB, B.clip(SBB, B.bin("mul", SBB, ov, @"c_40"), "z_lo", "o_hi"), pairAct);

        NSString *fx_el = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SBB, ov, dx), "redAx"), "shW"), @"c_kcd");
        NSString *fy_el = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SBB, ov, dy), "redAx"), "shW"), @"c_kcd");
        NSString *fz_el = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SBB, ov, dz), "redAx"), "shW"), @"c_kcd");

        NSString *fx_dp = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SBB, touch, B.bin("sub", SBB, B.rsh(SC, @"vx0", "shC"), @"vx0")), "redAx"), "shW"), @"c_cdd");
        NSString *fy_dp = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SBB, touch, B.bin("sub", SBB, B.rsh(SC, @"vy0", "shC"), @"vy0")), "redAx"), "shW"), @"c_cdd");
        NSString *fz_dp = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SBB, touch, B.bin("sub", SBB, B.rsh(SC, @"vz0", "shC"), @"vz0")), "redAx"), "shW"), @"c_cdd");

        NSString *limHi = B.bin("sub", S1, @"c_half", @"rad"), *limLo = B.bin("add", S1, @"c_nhalf", @"rad");
        NSString *isDyn = B.clip(S1, B.bin("mul", S1, @"invm", @"c_100"), "z_lo", "o_hi");
        NSString *fx_w = B.bin("mul", S1, B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, limLo, @"x0")), B.un("relu", S1, B.bin("sub", S1, @"x0", limHi))), isDyn), @"c_kwd");
        NSString *fz_w = B.bin("mul", S1, B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, limLo, @"z0")), B.un("relu", S1, B.bin("sub", S1, @"z0", limHi))), isDyn), @"c_kwd");
        NSString *pyb = B.un("relu", S1, B.bin("sub", S1, B.bin("add", S1, @"c_flr", @"rad"), @"y0"));
        NSString *pyt = B.un("relu", S1, B.bin("sub", S1, @"y0", B.bin("sub", S1, @"c_ceil", @"rad")));
        NSString *fy_w = B.bin("mul", S1, B.bin("mul", S1, B.bin("sub", S1, pyb, pyt), isDyn), @"c_kwd");

        NSString *frMul = B.bin("sub", S1, @"c_one", B.bin("mul", S1, B.clip(S1, B.bin("mul", S1, pyb, @"c_40"), "z_lo", "o_hi"), @"c_fric"));

        NSString *dvx = B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, fx_el, fx_dp), fx_w), @"invm");
        NSString *dvy = B.bin("add", S1, B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, fy_el, fy_dp), fy_w), @"invm"), B.bin("mul", S1, isDyn, @"c_ngdt"));
        NSString *dvz = B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, fz_el, fz_dp), fz_w), @"invm");

        NSString *vxT = B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"vx0", dvx), @"c_adamp"), frMul);
        NSString *vyT = B.bin("mul", S1, B.bin("add", S1, @"vy0", dvy), @"c_adamp");
        NSString *vzT = B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"vz0", dvz), @"c_adamp"), frMul);

        NSString *spd2 = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, vxT, vxT), B.bin("mul", S1, vyT, vyT)), B.bin("mul", S1, vzT, vzT));
        addC("c_slp_th", 0.012f); addC("c_slp_k", 80.0f); addC("c_slp_d", 0.45f);
        NSString *isSlow = B.clip(S1, B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, @"c_slp_th", spd2)), @"c_slp_k"), "z_lo", "o_hi");
        NSString *isGnd = B.clip(S1, B.bin("mul", S1, pyb, @"c_40"), "z_lo", "o_hi");
        NSString *slpMul = B.bin("sub", S1, @"c_one", B.bin("mul", S1, B.bin("mul", S1, isSlow, isGnd), @"c_slp_d"));

        NSString *vx1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, vxT, slpMul), isDyn), "v_lo", "v_hi");
        NSString *vy1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, vyT, slpMul), isDyn), "v_lo", "v_hi");
        NSString *vz1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, vzT, slpMul), isDyn), "v_lo", "v_hi");

        NSString *x1 = B.bin("add", S1, @"x0", B.bin("mul", S1, vx1, @"c_dt"));
        NSString *y1 = B.bin("add", S1, @"y0", B.bin("mul", S1, vy1, @"c_dt"));
        NSString *z1 = B.bin("add", S1, @"z0", B.bin("mul", S1, vz1, @"c_dt"));

        [mil appendFormat:@"        tensor<fp16, [%d, 8, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, rad, invm))[name = string(\"out_cat\")];\n",
         K, B_cnt, x1, y1, z1, vx1, vy1, vz1];
        [mil appendString:@"    } -> (out);\n}\n"];

        return ane_compile_mil(mil.UTF8String, NULL, 0, (size_t)K * 8 * B_cnt, errBuf, errBufSize);
    }
}

ANEKernel *physics_compile_particles_massive_3d(int batchTiles, int gridH, int gridW, int substeps, float dt, float halfArena, float floorY, float gravity, float swirl, float pull, float updraft, float damping, const PhysicsColliderSphere *obstacles, int numObstacles, char *errBuf, size_t errBufSize) {
    if (batchTiles <= 0 || batchTiles > 64 || gridH <= 0 || gridH > 2048 || gridW <= 0 || gridW > 2048 ||
        numObstacles < 0 || (numObstacles > 0 && !obstacles) ||
        !mil_all_finite({dt, halfArena, floorY, gravity, swirl, pull, updraft, damping}) ||
        dt <= 0.0f || halfArena <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid massive particle parameters");
        return NULL;
    }
    @autoreleasepool {
        int B_cnt = batchTiles;
        int H = std::max(32, gridH);
        int W = mil_align32_bounded(gridW, 2048);
        int steps = std::max(1, std::min(substeps, 8));
        int M = std::max(0, std::min(numObstacles, 16));
        for (int m = 0; m < M; m++) {
            if (!mil_all_finite({obstacles[m].cx, obstacles[m].cy, obstacles[m].cz, obstacles[m].radius}) ||
                fabsf(obstacles[m].cx) > 16000.0f || fabsf(obstacles[m].cy) > 16000.0f || fabsf(obstacles[m].cz) > 16000.0f ||
                obstacles[m].radius < 0.0f || obstacles[m].radius > 250.0f) {
                if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid particle obstacle parameters");
                return NULL;
            }
        }

        char S1[48];
        snprintf(S1, sizeof(S1), "[%d, 1, %d, %d]", B_cnt, H, W);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [%d, 6, %d, %d]> s_in) {\n", B_cnt, H, W];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([%d, 1, %d, %d])];\n", B_cnt, H, W];
        for (int c = 0; c < 6; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_dt", dt);
        addC("c_ngdt", -gravity * dt);
        addC("c_sw", swirl * dt);
        addC("c_nsw", -swirl * dt);
        addC("c_npull", -pull * dt);
        addC("c_up", updraft * dt);
        addC("c_r2up", 2.2f);
        addC("c_damp", damping);
        halfArena = fmaxf(halfArena, 0.25f);
        addC("c_half", halfArena);
        addC("c_nhalf", -halfArena);
        addC("c_flr", floorY);
        addC("c_ceil", floorY + 7.5f);
        addC("c_kw", 180.0f * dt);
        addC("c_kobs", 260.0f * dt);

        for (int m = 0; m < M && obstacles; m++) {
            char nm[24];
            snprintf(nm, sizeof(nm), "ox_%d", m); addC(nm, obstacles[m].cx);
            snprintf(nm, sizeof(nm), "oy_%d", m); addC(nm, obstacles[m].cy);
            snprintf(nm, sizeof(nm), "oz_%d", m); addC(nm, obstacles[m].cz);
            snprintf(nm, sizeof(nm), "or2_%d", m); addC(nm, obstacles[m].radius * obstacles[m].radius);
        }

        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-14.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(14.0)];\n"];
        [mil appendFormat:@"        fp16 p_lo = const()[name = string(\"p_lo\"), val = fp16(%.4f)];\n", -(halfArena + 0.25f)];
        [mil appendFormat:@"        fp16 p_hi = const()[name = string(\"p_hi\"), val = fp16(%.4f)];\n", +(halfArena + 0.25f)];
        [mil appendFormat:@"        fp16 y_lo = const()[name = string(\"y_lo\"), val = fp16(%.4f)];\n", floorY - 0.25f];
        [mil appendFormat:@"        fp16 y_hi = const()[name = string(\"y_hi\"), val = fp16(%.4f)];\n", floorY + 7.75f];

        const char *cNames[6] = {"x","y","z","vx","vy","vz"};
        for (int c = 0; c < 6; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s0 = slice_by_size(begin = b%d, size = sz1, x = s_in)[name = string(\"s_%s\")];\n", S1, cNames[c], c, cNames[c]];

        MilSSA B(mil);
        NSString *px = @"x0", *py = @"y0", *pz = @"z0";
        NSString *vx = @"vx0", *vy = @"vy0", *vz = @"vz0";

        for (int s = 0; s < steps; s++) {
            NSString *r2 = B.bin("add", S1, B.bin("mul", S1, px, px), B.bin("mul", S1, pz, pz));
            NSString *up = B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, @"c_r2up", r2)), @"c_up");

            NSString *fx = B.bin("add", S1, B.bin("mul", S1, pz, @"c_nsw"), B.bin("mul", S1, px, @"c_npull"));
            NSString *fz = B.bin("add", S1, B.bin("mul", S1, px, @"c_sw"),  B.bin("mul", S1, pz, @"c_npull"));
            NSString *fy = B.bin("add", S1, up, @"c_ngdt");

            fx = B.bin("add", S1, fx, B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, @"c_nhalf", px)), B.un("relu", S1, B.bin("sub", S1, px, @"c_half"))), @"c_kw"));
            fz = B.bin("add", S1, fz, B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, @"c_nhalf", pz)), B.un("relu", S1, B.bin("sub", S1, pz, @"c_half"))), @"c_kw"));
            fy = B.bin("add", S1, fy, B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, @"c_flr", py)), B.un("relu", S1, B.bin("sub", S1, py, @"c_ceil"))), @"c_kw"));

            for (int m = 0; m < M && obstacles; m++) {
                NSString *ox = [NSString stringWithFormat:@"ox_%d", m];
                NSString *oy = [NSString stringWithFormat:@"oy_%d", m];
                NSString *oz = [NSString stringWithFormat:@"oz_%d", m];
                NSString *or2 = [NSString stringWithFormat:@"or2_%d", m];
                NSString *dx = B.bin("sub", S1, px, ox);
                NSString *dy = B.bin("sub", S1, py, oy);
                NSString *dz = B.bin("sub", S1, pz, oz);
                NSString *d2 = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, dx, dx), B.bin("mul", S1, dy, dy)), B.bin("mul", S1, dz, dz));
                NSString *pen = B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, or2, d2)), @"c_kobs");
                fx = B.bin("add", S1, fx, B.bin("mul", S1, pen, dx));
                fy = B.bin("add", S1, fy, B.bin("mul", S1, pen, dy));
                fz = B.bin("add", S1, fz, B.bin("mul", S1, pen, dz));
            }

            vx = B.clip(S1, B.bin("mul", S1, B.bin("add", S1, vx, fx), @"c_damp"), "v_lo", "v_hi");
            vy = B.clip(S1, B.bin("mul", S1, B.bin("add", S1, vy, fy), @"c_damp"), "v_lo", "v_hi");
            vz = B.clip(S1, B.bin("mul", S1, B.bin("add", S1, vz, fz), @"c_damp"), "v_lo", "v_hi");

            px = B.clip(S1, B.bin("add", S1, px, B.bin("mul", S1, vx, @"c_dt")), "p_lo", "p_hi");
            py = B.clip(S1, B.bin("add", S1, py, B.bin("mul", S1, vy, @"c_dt")), "y_lo", "y_hi");
            pz = B.clip(S1, B.bin("add", S1, pz, B.bin("mul", S1, vz, @"c_dt")), "p_lo", "p_hi");
        }

        [mil appendFormat:@"        tensor<fp16, [%d, 6, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@))[name = string(\"out_cat\")];\n",
         B_cnt, H, W, px, py, pz, vx, vy, vz];
        [mil appendString:@"    } -> (out);\n}\n"];

        return ane_compile_mil(mil.UTF8String, NULL, 0, (size_t)B_cnt * 6 * H * W, errBuf, errBufSize);
    }
}

ANEKernel *physics_compile_joint_constraints_3d(int numBodies, const PhysicsJoint3D *joints, int numJoints, float dt, float halfArena, float floorY, float gravity, float kCol, float colDamp, float kWall, float airDamp, float floorFric, char *errBuf, size_t errBufSize) {
    if (numBodies <= 0 || numJoints < 0 || (numJoints > 0 && !joints) ||
        !mil_all_finite({dt, halfArena, floorY, gravity, kCol, colDamp, kWall, airDamp, floorFric}) ||
        dt <= 0.0f || halfArena <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid joint constraint parameters");
        return NULL;
    }
    @autoreleasepool {
        int N = mil_align32_bounded(numBodies, 2048);
        if (N == 0) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Joint constraint body count out of range");
            return NULL;
        }
        std::vector<float> wStiff((size_t)N * N, 0.0f);
        std::vector<float> wRest((size_t)N * N, 0.0f);
        std::vector<float> wDamp((size_t)N * N, 0.0f);

        for (int j = 0; j < numJoints; j++) {
            int a = joints[j].bodyA, b = joints[j].bodyB;
            if (!mil_all_finite({joints[j].restLen, joints[j].stiffness, joints[j].damping}) ||
                joints[j].restLen < 0.0f || joints[j].restLen > 16000.0f ||
                joints[j].stiffness < 0.0f || joints[j].damping < 0.0f ||
                joints[j].stiffness * dt > 16000.0f || joints[j].damping * dt > 16000.0f) {
                if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid joint parameters or FP16 overflow");
                return NULL;
            }
            if (a < 0 || a >= N || b < 0 || b >= N || a == b) continue;
            wStiff[(size_t)a * N + b] = joints[j].stiffness * dt;
            wStiff[(size_t)b * N + a] = joints[j].stiffness * dt;
            wRest[(size_t)a * N + b]  = joints[j].restLen;
            wRest[(size_t)b * N + a]  = joints[j].restLen;
            wDamp[(size_t)a * N + b]  = joints[j].damping * dt;
            wDamp[(size_t)b * N + a]  = joints[j].damping * dt;
        }

        std::vector<std::vector<float>> chunks = {wStiff, wRest, wDamp};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/joints.bin", blob, blobBytes};

        char S1[40], SC[40], SNN[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SC, sizeof(SC), "[1, %d, 1, 1]", N);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 8, 1, %d]> s_in) {\n", N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        tensor<int32, [1]> redAx = const()[name = string(\"redAx\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shC = const()[name = string(\"shC\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        for (int c = 0; c < 8; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

        [mil appendFormat:@"        tensor<fp16, %s> w_stiff = const()[name = string(\"w_stiff\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/joints.bin\"), offset = uint64(%llu)))];\n", SNN, SNN, (unsigned long long)offsets[0]];
        [mil appendFormat:@"        tensor<fp16, %s> w_rest = const()[name = string(\"w_rest\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/joints.bin\"), offset = uint64(%llu)))];\n", SNN, SNN, (unsigned long long)offsets[1]];
        [mil appendFormat:@"        tensor<fp16, %s> w_damp = const()[name = string(\"w_damp\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/joints.bin\"), offset = uint64(%llu)))];\n", SNN, SNN, (unsigned long long)offsets[2]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_kcd", kCol * dt); addC("c_cdd", -colDamp * dt); addC("c_kwd", kWall * dt);
        addC("c_half", halfArena); addC("c_nhalf", -halfArena); addC("c_flr", floorY); addC("c_ceil", floorY + 8.5f);
        addC("c_ngdt", -gravity * dt); addC("c_dt", dt); addC("c_adamp", airDamp); addC("c_fric", floorFric);
        addC("c_one", 1.0f); addC("c_40", 40.0f); addC("c_100", 100.0f); addC("c_eps", 0.002f);
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-15.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(15.0)];\n"];
        [mil appendString:@"        fp16 d2_hi = const()[name = string(\"d2_hi\"), val = fp16(60000.0)];\n"];

        const char *cNames[8] = {"x0","y0","z0","vx0","vy0","vz0","rad","invm"};
        for (int c = 0; c < 8; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = s_in)[name = string(\"s_%s\")];\n", S1, cNames[c], c, cNames[c]];

        MilSSA B(mil);
        NSString *dx = B.bin("sub", SNN, B.rsh(SC, @"x0", "shC"), @"x0");
        NSString *dy = B.bin("sub", SNN, B.rsh(SC, @"y0", "shC"), @"y0");
        NSString *dz = B.bin("sub", SNN, B.rsh(SC, @"z0", "shC"), @"z0");
        NSString *d2 = B.clip(SNN, B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, dx, dx), B.bin("mul", SNN, dy, dy)), B.bin("mul", SNN, dz, dz)), "z_lo", "d2_hi");
        NSString *dist = B.un("sqrt", SNN, B.bin("add", SNN, d2, @"c_eps"));

        NSString *stretch = B.bin("sub", SNN, @"w_rest", dist);
        NSString *jCoeff = B.bin("real_div", SNN, B.bin("mul", SNN, @"w_stiff", stretch), dist);
        NSString *dvx_rel = B.bin("sub", SNN, B.rsh(SC, @"vx0", "shC"), @"vx0");
        NSString *dvy_rel = B.bin("sub", SNN, B.rsh(SC, @"vy0", "shC"), @"vy0");
        NSString *dvz_rel = B.bin("sub", SNN, B.rsh(SC, @"vz0", "shC"), @"vz0");

        NSString *fx_j = B.rsh(S1, B.rsum(SC, B.bin("sub", SNN, B.bin("mul", SNN, jCoeff, dx), B.bin("mul", SNN, @"w_damp", dvx_rel)), "redAx"), "shW");
        NSString *fy_j = B.rsh(S1, B.rsum(SC, B.bin("sub", SNN, B.bin("mul", SNN, jCoeff, dy), B.bin("mul", SNN, @"w_damp", dvy_rel)), "redAx"), "shW");
        NSString *fz_j = B.rsh(S1, B.rsum(SC, B.bin("sub", SNN, B.bin("mul", SNN, jCoeff, dz), B.bin("mul", SNN, @"w_damp", dvz_rel)), "redAx"), "shW");

        NSString *rsum = B.bin("add", SNN, B.rsh(SC, @"rad", "shC"), @"rad");
        NSString *ov = B.un("relu", SNN, B.bin("sub", SNN, B.bin("mul", SNN, rsum, rsum), d2));
        NSString *touch = B.clip(SNN, B.bin("mul", SNN, ov, @"c_40"), "z_lo", "o_hi");

        NSString *fx_c = B.bin("add", S1, B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, ov, dx), "redAx"), "shW"), @"c_kcd"),
                                          B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, touch, dvx_rel), "redAx"), "shW"), @"c_cdd"));
        NSString *fy_c = B.bin("add", S1, B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, ov, dy), "redAx"), "shW"), @"c_kcd"),
                                          B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, touch, dvy_rel), "redAx"), "shW"), @"c_cdd"));
        NSString *fz_c = B.bin("add", S1, B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, ov, dz), "redAx"), "shW"), @"c_kcd"),
                                          B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, touch, dvz_rel), "redAx"), "shW"), @"c_cdd"));

        NSString *limHi = B.bin("sub", S1, @"c_half", @"rad"), *limLo = B.bin("add", S1, @"c_nhalf", @"rad");
        NSString *isDyn = B.clip(S1, B.bin("mul", S1, @"invm", @"c_100"), "z_lo", "o_hi");
        NSString *fx_w = B.bin("mul", S1, B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, limLo, @"x0")), B.un("relu", S1, B.bin("sub", S1, @"x0", limHi))), isDyn), @"c_kwd");
        NSString *fz_w = B.bin("mul", S1, B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, limLo, @"z0")), B.un("relu", S1, B.bin("sub", S1, @"z0", limHi))), isDyn), @"c_kwd");
        NSString *pyb = B.un("relu", S1, B.bin("sub", S1, B.bin("add", S1, @"c_flr", @"rad"), @"y0"));
        NSString *pyt = B.un("relu", S1, B.bin("sub", S1, @"y0", B.bin("sub", S1, @"c_ceil", @"rad")));
        NSString *fy_w = B.bin("mul", S1, B.bin("mul", S1, B.bin("sub", S1, pyb, pyt), isDyn), @"c_kwd");

        NSString *frMul = B.bin("sub", S1, @"c_one", B.bin("mul", S1, B.clip(S1, B.bin("mul", S1, pyb, @"c_40"), "z_lo", "o_hi"), @"c_fric"));

        NSString *dvx = B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, fx_j, fx_c), fx_w), @"invm");
        NSString *dvy = B.bin("add", S1, B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, fy_j, fy_c), fy_w), @"invm"), B.bin("mul", S1, isDyn, @"c_ngdt"));
        NSString *dvz = B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, fz_j, fz_c), fz_w), @"invm");

        NSString *vx1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"vx0", dvx), @"c_adamp"), frMul), isDyn), "v_lo", "v_hi");
        NSString *vy1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"vy0", dvy), @"c_adamp"), isDyn), "v_lo", "v_hi");
        NSString *vz1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"vz0", dvz), @"c_adamp"), frMul), isDyn), "v_lo", "v_hi");

        NSString *x1 = B.bin("add", S1, @"x0", B.bin("mul", S1, vx1, @"c_dt"));
        NSString *y1 = B.bin("add", S1, @"y0", B.bin("mul", S1, vy1, @"c_dt"));
        NSString *z1 = B.bin("add", S1, @"z0", B.bin("mul", S1, vz1, @"c_dt"));

        [mil appendFormat:@"        tensor<fp16, [1, 8, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, rad, invm))[name = string(\"out_cat\")];\n",
         N, x1, y1, z1, vx1, vy1, vz1];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *k = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)8 * N, errBuf, errBufSize);
        free(blob);
        return k;
    }
}

static ANEKernel *compile_vehicles_3d_impl(int numVehicles, float dt, float halfArena, float floorY, float gravity, float kSusp, float dSusp, float restLen, float driveForce, float latGrip, float steerRate, float kCol, bool useCmd, char *errBuf, size_t errBufSize) {
    int N = mil_align32_bounded(numVehicles, 1024);
    if (N <= 0) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "vehicles_3d requires 1 <= numVehicles <= 1024");
        return NULL;
    }
    if (!mil_all_finite({dt, halfArena, floorY, gravity, kSusp, dSusp, restLen, driveForce, latGrip, steerRate, kCol}) || dt <= 0.0f || halfArena <= 0.0f || restLen <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "vehicles_3d requires finite parameters with dt > 0, halfArena > 0, restLen > 0");
        return NULL;
    }
    @autoreleasepool {
        uint8_t *blob = NULL;
        size_t blobBytes = 0;
        ANEWeightBlob wb = {"@model_path/weights/veh_p0.bin", NULL, 0};
        if (useCmd) {
            std::vector<float> p0Mask(N, 0.0f);
            p0Mask[0] = 1.0f;
            blob = mil_make_blob_checked(p0Mask.data(), (size_t)N, &blobBytes, errBuf, errBufSize);
            if (!blob) return NULL;
            wb.data = blob;
            wb.size = blobBytes;
        }

        char S1[40], SC[40], SNN[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SC, sizeof(SC), "[1, %d, 1, 1]", N);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);

        const char *inName = useCmd ? "a_state" : "s_in";
        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        if (useCmd)
            [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 20, 1, %d]> a_state, tensor<fp16, [1, 1, 1, 32]> b_cmd) {\n", N];
        else
            [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 20, 1, %d]> s_in) {\n", N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        tensor<int32, [1]> redAx = const()[name = string(\"redAx\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shC = const()[name = string(\"shC\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        for (int c = 0; c < 16; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];
        if (useCmd) {
            [mil appendString:@"        tensor<int32, [4]> szc = const()[name = string(\"szc\"), val = tensor<int32, [4]>([1, 1, 1, 1])];\n"];
            const int cIdx[4] = {9, 10, 11, 15};
            for (int k = 0; k < 4; k++)
                [mil appendFormat:@"        tensor<int32, [4]> cb%d = const()[name = string(\"cb%d\"), val = tensor<int32, [4]>([0, 0, 0, %d])];\n", cIdx[k], cIdx[k], cIdx[k]];
            [mil appendFormat:@"        tensor<fp16, %s> m_p0 = const()[name = string(\"m_p0\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/veh_p0.bin\"), offset = uint64(64)))];\n", S1, S1];
        }

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_dt", dt); addC("c_hdt", 0.5f * dt); addC("c_ngdt", -gravity * dt);
        addC("c_ks", kSusp * dt); addC("c_ds", dSusp * dt); addC("c_rest", restLen);
        addC("c_drv", driveForce * dt); addC("c_lat", latGrip * dt); addC("c_str", steerRate * dt);
        addC("c_kcol", kCol * dt); addC("c_rcol2", 3.24f);
        addC("c_flr", floorY); addC("c_half", halfArena); addC("c_nhalf", -halfArena); addC("c_kw", 160.0f * dt);
        addC("c_one", 1.0f); addC("c_two", 2.0f); addC("c_zero", 0.0f); addC("c_eps", 0.0005f);
        addC("c_ldamp", 0.996f); addC("c_adamp", 0.965f); addC("c_invI", 1.6f);
        addC("c_rmp_x", 5.0f); addC("c_rmp_z0", 1.5f); addC("c_rmp_z1", -2.5f); addC("c_rmp_s", 0.35f); addC("c_rmp_k", 8.0f);
        addC("c_20", 20.0f); addC("c_brk", 6.5f * dt);
        addC("c_whx", 0.65f); addC("c_nwhx", -0.65f); addC("c_why", -0.30f); addC("c_whz", 1.15f); addC("c_nwhz", -1.15f);

        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-20.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(20.0)];\n"];
        [mil appendString:@"        fp16 w_lo = const()[name = string(\"w_lo\"), val = fp16(-8.0)];\n"];
        [mil appendString:@"        fp16 w_hi = const()[name = string(\"w_hi\"), val = fp16(8.0)];\n"];

        const char *cNames[16] = {
            "px","py","pz","vx","vy","vz","qx","qy","qz","qw","wx","wy","wz","thr","str","brk"
        };
        for (int c = 0; c < 16; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = %s)[name = string(\"s_%s\")];\n", S1, cNames[c], c, inName, cNames[c]];

        MilSSA B(mil);
        NSString *effThr = @"thr", *effStr = @"str", *effBrk = @"brk";
        if (useCmd) {
            [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_thr = slice_by_size(begin = cb9, size = szc, x = b_cmd)[name = string(\"c_thr\")];\n"];
            [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_strc = slice_by_size(begin = cb10, size = szc, x = b_cmd)[name = string(\"c_strc\")];\n"];
            [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_brkc = slice_by_size(begin = cb11, size = szc, x = b_cmd)[name = string(\"c_brkc\")];\n"];
            [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_flg = slice_by_size(begin = cb15, size = szc, x = b_cmd)[name = string(\"c_flg\")];\n"];
            NSString *useP0 = B.bin("mul", S1, @"m_p0", B.clip("[1, 1, 1, 1]", @"c_flg", "z_lo", "o_hi"));
            NSString *keepP = B.bin("sub", S1, @"c_one", useP0);
            effThr = B.bin("add", S1, B.bin("mul", S1, @"thr", keepP), B.bin("mul", S1, @"c_thr", useP0));
            effStr = B.bin("add", S1, B.bin("mul", S1, @"str", keepP), B.bin("mul", S1, @"c_strc", useP0));
            effBrk = B.bin("add", S1, B.bin("mul", S1, @"brk", keepP), B.bin("mul", S1, @"c_brkc", useP0));
        }

        NSString *xx = B.bin("mul", S1, @"qx", @"qx"), *yy = B.bin("mul", S1, @"qy", @"qy"), *zz = B.bin("mul", S1, @"qz", @"qz");
        NSString *xy = B.bin("mul", S1, @"qx", @"qy"), *xz = B.bin("mul", S1, @"qx", @"qz"), *yz = B.bin("mul", S1, @"qy", @"qz");
        NSString *wxq = B.bin("mul", S1, @"qw", @"qx"), *wyq = B.bin("mul", S1, @"qw", @"qy"), *wzq = B.bin("mul", S1, @"qw", @"qz");

        NSString *r00 = B.bin("sub", S1, @"c_one", B.bin("mul", S1, @"c_two", B.bin("add", S1, yy, zz)));
        NSString *r10 = B.bin("mul", S1, @"c_two", B.bin("add", S1, xy, wzq));
        NSString *r20 = B.bin("mul", S1, @"c_two", B.bin("sub", S1, xz, wyq));

        NSString *r01 = B.bin("mul", S1, @"c_two", B.bin("sub", S1, xy, wzq));
        NSString *r11 = B.bin("sub", S1, @"c_one", B.bin("mul", S1, @"c_two", B.bin("add", S1, xx, zz)));
        NSString *r21 = B.bin("mul", S1, @"c_two", B.bin("add", S1, yz, wxq));

        NSString *r02 = B.bin("mul", S1, @"c_two", B.bin("add", S1, xz, wyq));
        NSString *r12 = B.bin("mul", S1, @"c_two", B.bin("sub", S1, yz, wxq));
        NSString *r22 = B.bin("sub", S1, @"c_one", B.bin("mul", S1, @"c_two", B.bin("add", S1, xx, yy)));

        NSString *fx = @"c_zero", *fy = @"c_zero", *fz = @"c_zero";
        NSString *tx = @"c_zero", *ty = @"c_zero", *tz = @"c_zero";
        NSString *wComps[4];
        NSString *gndCount = @"c_zero";

        const char *lxNames[4] = {"c_nwhx", "c_whx", "c_nwhx", "c_whx"};
        const char *lzNames[4] = {"c_nwhz", "c_nwhz", "c_whz", "c_whz"};

        for (int w = 0; w < 4; w++) {
            NSString *lx = [NSString stringWithUTF8String:lxNames[w]];
            NSString *lz = [NSString stringWithUTF8String:lzNames[w]];
            NSString *rx = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, r00, lx), B.bin("mul", S1, r01, @"c_why")), B.bin("mul", S1, r02, lz));
            NSString *ry = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, r10, lx), B.bin("mul", S1, r11, @"c_why")), B.bin("mul", S1, r12, lz));
            NSString *rz = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, r20, lx), B.bin("mul", S1, r21, @"c_why")), B.bin("mul", S1, r22, lz));

            NSString *wpx = B.bin("add", S1, @"px", rx);
            NSString *wpy = B.bin("add", S1, @"py", ry);
            NSString *wpz = B.bin("add", S1, @"pz", rz);

            NSString *inX = B.clip(S1, B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, @"c_rmp_x", B.bin("mul", S1, wpx, wpx))), @"c_rmp_k"), "z_lo", "o_hi");
            NSString *inZ0 = B.clip(S1, B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, @"c_rmp_z0", wpz)), @"c_rmp_k"), "z_lo", "o_hi");
            NSString *inZ1 = B.clip(S1, B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, wpz, @"c_rmp_z1")), @"c_rmp_k"), "z_lo", "o_hi");
            NSString *rampH = B.bin("mul", S1, B.bin("mul", S1, inX, B.bin("mul", S1, inZ0, inZ1)), B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, @"c_rmp_z0", wpz)), @"c_rmp_s"));
            NSString *terrY = B.bin("add", S1, @"c_flr", rampH);

            NSString *comp = B.un("relu", S1, B.bin("sub", S1, B.bin("add", S1, terrY, @"c_rest"), wpy));
            wComps[w] = comp;
            NSString *wTouch = B.clip(S1, B.bin("mul", S1, comp, @"c_20"), "z_lo", "o_hi");
            gndCount = B.bin("add", S1, gndCount, wTouch);

            NSString *wvy = B.bin("add", S1, @"vy", B.bin("sub", S1, B.bin("mul", S1, @"wz", rx), B.bin("mul", S1, @"wx", rz)));
            NSString *fsusp = B.un("relu", S1, B.bin("sub", S1, B.bin("mul", S1, comp, @"c_ks"), B.bin("mul", S1, B.bin("mul", S1, wTouch, wvy), @"c_ds")));

            fy = B.bin("add", S1, fy, fsusp);
            tx = B.bin("add", S1, tx, B.bin("mul", S1, B.bin("sub", S1, @"c_zero", rz), fsusp));
            tz = B.bin("add", S1, tz, B.bin("mul", S1, rx, fsusp));
        }

        NSString *gndFrac = B.clip(S1, gndCount, "z_lo", "o_hi");
        NSString *fwdX = B.bin("sub", S1, @"c_zero", r02);
        NSString *fwdZ = B.bin("sub", S1, @"c_zero", r22);
        NSString *vFwd = B.bin("add", S1, B.bin("mul", S1, @"vx", fwdX), B.bin("mul", S1, @"vz", fwdZ));
        NSString *vLat = B.bin("add", S1, B.bin("mul", S1, @"vx", r00),  B.bin("mul", S1, @"vz", r20));

        NSString *fDrive = B.bin("mul", S1, B.bin("mul", S1, effThr, @"c_drv"), gndFrac);
        NSString *fBrake = B.bin("mul", S1, B.bin("mul", S1, B.bin("mul", S1, effBrk, vFwd), @"c_brk"), gndFrac);
        NSString *fLat = B.bin("mul", S1, B.bin("mul", S1, vLat, @"c_lat"), gndFrac);

        fx = B.bin("add", S1, fx, B.bin("sub", S1, B.bin("mul", S1, B.bin("sub", S1, fDrive, fBrake), fwdX), B.bin("mul", S1, fLat, r00)));
        fz = B.bin("add", S1, fz, B.bin("sub", S1, B.bin("mul", S1, B.bin("sub", S1, fDrive, fBrake), fwdZ), B.bin("mul", S1, fLat, r20)));
        ty = B.bin("add", S1, ty, B.bin("mul", S1, B.bin("mul", S1, B.bin("mul", S1, effStr, vFwd), @"c_str"), gndFrac));

        NSString *cdx = B.bin("sub", SNN, B.rsh(SC, @"px", "shC"), @"px");
        NSString *cdy = B.bin("sub", SNN, B.rsh(SC, @"py", "shC"), @"py");
        NSString *cdz = B.bin("sub", SNN, B.rsh(SC, @"pz", "shC"), @"pz");
        NSString *cd2 = B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, cdx, cdx), B.bin("mul", SNN, cdy, cdy)), B.bin("mul", SNN, cdz, cdz));
        NSString *cov = B.un("relu", SNN, B.bin("sub", SNN, @"c_rcol2", cd2));
        fx = B.bin("add", S1, fx, B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, cov, cdx), "redAx"), "shW"), @"c_kcol"));
        fz = B.bin("add", S1, fz, B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, cov, cdz), "redAx"), "shW"), @"c_kcol"));

        fx = B.bin("add", S1, fx, B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, @"c_nhalf", @"px")), B.un("relu", S1, B.bin("sub", S1, @"px", @"c_half"))), @"c_kw"));
        fz = B.bin("add", S1, fz, B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, @"c_nhalf", @"pz")), B.un("relu", S1, B.bin("sub", S1, @"pz", @"c_half"))), @"c_kw"));

        NSString *vx1 = B.clip(S1, B.bin("mul", S1, B.bin("add", S1, @"vx", fx), @"c_ldamp"), "v_lo", "v_hi");
        NSString *vy1 = B.clip(S1, B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, @"vy", fy), @"c_ngdt"), @"c_ldamp"), "v_lo", "v_hi");
        NSString *vz1 = B.clip(S1, B.bin("mul", S1, B.bin("add", S1, @"vz", fz), @"c_ldamp"), "v_lo", "v_hi");

        NSString *wx1 = B.clip(S1, B.bin("mul", S1, B.bin("add", S1, @"wx", B.bin("mul", S1, tx, @"c_invI")), @"c_adamp"), "w_lo", "w_hi");
        NSString *wy1 = B.clip(S1, B.bin("mul", S1, B.bin("add", S1, @"wy", B.bin("mul", S1, ty, @"c_invI")), @"c_adamp"), "w_lo", "w_hi");
        NSString *wz1 = B.clip(S1, B.bin("mul", S1, B.bin("add", S1, @"wz", B.bin("mul", S1, tz, @"c_invI")), @"c_adamp"), "w_lo", "w_hi");

        NSString *px1 = B.bin("add", S1, @"px", B.bin("mul", S1, vx1, @"c_dt"));
        NSString *py1 = B.bin("add", S1, @"py", B.bin("mul", S1, vy1, @"c_dt"));
        NSString *pz1 = B.bin("add", S1, @"pz", B.bin("mul", S1, vz1, @"c_dt"));

        NSString *dqx = B.bin("mul", S1, @"c_hdt", B.bin("add", S1, B.bin("mul", S1, wx1, @"qw"), B.bin("sub", S1, B.bin("mul", S1, wy1, @"qz"), B.bin("mul", S1, wz1, @"qy"))));
        NSString *dqy = B.bin("mul", S1, @"c_hdt", B.bin("add", S1, B.bin("mul", S1, wy1, @"qw"), B.bin("sub", S1, B.bin("mul", S1, wz1, @"qx"), B.bin("mul", S1, wx1, @"qz"))));
        NSString *dqz = B.bin("mul", S1, @"c_hdt", B.bin("add", S1, B.bin("mul", S1, wz1, @"qw"), B.bin("sub", S1, B.bin("mul", S1, wx1, @"qy"), B.bin("mul", S1, wy1, @"qx"))));
        NSString *dqw = B.bin("mul", S1, @"c_hdt", B.bin("sub", S1, B.bin("sub", S1, B.bin("sub", S1, @"c_zero", B.bin("mul", S1, wx1, @"qx")), B.bin("mul", S1, wy1, @"qy")), B.bin("mul", S1, wz1, @"qz")));

        NSString *nqx = B.bin("add", S1, @"qx", dqx), *nqy = B.bin("add", S1, @"qy", dqy), *nqz = B.bin("add", S1, @"qz", dqz), *nqw = B.bin("add", S1, @"qw", dqw);
        NSString *qNorm = B.un("sqrt", S1, B.bin("add", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, nqx, nqx), B.bin("mul", S1, nqy, nqy)), B.bin("add", S1, B.bin("mul", S1, nqz, nqz), B.bin("mul", S1, nqw, nqw))), @"c_eps"));
        NSString *qx1 = B.bin("real_div", S1, nqx, qNorm), *qy1 = B.bin("real_div", S1, nqy, qNorm), *qz1 = B.bin("real_div", S1, nqz, qNorm), *qw1 = B.bin("real_div", S1, nqw, qNorm);

        [mil appendFormat:@"        tensor<fp16, [1, 20, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@))[name = string(\"out_cat\")];\n",
         N, px1, py1, pz1, vx1, vy1, vz1, qx1, qy1, qz1, qw1, wx1, wy1, wz1, effThr, effStr, effBrk, wComps[0], wComps[1], wComps[2], wComps[3]];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *res = useCmd
            ? ane_compile_mil_with_cmd(mil.UTF8String, &wb, 1, (size_t)20 * N, 32, errBuf, errBufSize)
            : ane_compile_mil(mil.UTF8String, NULL, 0, (size_t)20 * N, errBuf, errBufSize);
        free(blob);
        return res;
    }
}

ANEKernel *physics_compile_vehicles_3d(int numVehicles, float dt, float halfArena, float floorY, float gravity, float kSusp, float dSusp, float restLen, float driveForce, float latGrip, float steerRate, float kCol, char *errBuf, size_t errBufSize) {
    return compile_vehicles_3d_impl(numVehicles, dt, halfArena, floorY, gravity, kSusp, dSusp, restLen, driveForce, latGrip, steerRate, kCol, false, errBuf, errBufSize);
}

ANEKernel *physics_compile_shape_sweeps_3d(int numSlots, char *errBuf, size_t errBufSize) {
    int N = mil_align32_bounded(numSlots, 1024);
    if (N <= 0) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "shape_sweeps_3d requires 1 <= numSlots <= 1024");
        return NULL;
    }
    @autoreleasepool {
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
        for (int c = 0; c < 11; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_one", 1.0f); addC("c_two", 2.0f); addC("c_zero", 0.0f); addC("c_eps", 0.0005f); addC("c_big", 500.0f); addC("c_100", 100.0f); addC("c_1p5", 1.5f);
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];

        const char *cNames[11] = {"ox","oy","oz","dx","dy","dz","qrad","cx","cy","cz","crad"};
        for (int c = 0; c < 11; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = s_in)[name = string(\"s_%s\")];\n", S1, cNames[c], c, cNames[c]];

        MilSSA B(mil);
        NSString *oxC = B.rsh(SC, @"ox", "shC"), *oyC = B.rsh(SC, @"oy", "shC"), *ozC = B.rsh(SC, @"oz", "shC");
        NSString *dxC = B.rsh(SC, @"dx", "shC"), *dyC = B.rsh(SC, @"dy", "shC"), *dzC = B.rsh(SC, @"dz", "shC");
        NSString *qrC = B.rsh(SC, @"qrad", "shC");

        NSString *mx = B.bin("sub", SNN, oxC, @"cx");
        NSString *my = B.bin("sub", SNN, oyC, @"cy");
        NSString *mz = B.bin("sub", SNN, ozC, @"cz");
        NSString *rSum = B.bin("add", SNN, qrC, @"crad");
        NSString *rSum2 = B.bin("mul", SNN, rSum, rSum);

        NSString *m2 = B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, mx, mx), B.bin("mul", SNN, my, my)), B.bin("mul", SNN, mz, mz));
        NSString *cVal = B.bin("sub", SNN, m2, rSum2);
        NSString *cAct = B.clip(S1, B.bin("mul", S1, B.un("relu", S1, @"crad"), @"c_100"), "z_lo", "o_hi");
        NSString *ovValid = B.bin("mul", SNN, B.clip(SNN, B.bin("mul", SNN, B.un("relu", SNN, B.bin("sub", SNN, @"c_zero", cVal)), @"c_big"), "z_lo", "o_hi"), cAct);
        NSString *ovCount = B.rsh(S1, B.rsum(SC, ovValid, "redAx"), "shW");

        NSString *dMax = B.bin("add", SC, B.bin("maximum", SC, B.un("abs", SC, dxC), B.bin("maximum", SC, B.un("abs", SC, dyC), B.un("abs", SC, dzC))), @"c_eps");
        NSString *qxC = B.bin("real_div", SC, dxC, dMax), *qyC = B.bin("real_div", SC, dyC, dMax), *qzC = B.bin("real_div", SC, dzC, dMax);
        NSString *qLen = B.un("sqrt", SC, B.bin("add", SC, B.bin("add", SC, B.bin("add", SC, B.bin("mul", SC, qxC, qxC), B.bin("mul", SC, qyC, qyC)), B.bin("mul", SC, qzC, qzC)), @"c_eps"));
        NSString *dLen = B.bin("maximum", SC, B.bin("mul", SC, dMax, qLen), @"c_eps");
        NSString *uxC = B.bin("real_div", SC, qxC, qLen), *uyC = B.bin("real_div", SC, qyC, qLen), *uzC = B.bin("real_div", SC, qzC, qLen);
        NSString *proj = B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, mx, uxC), B.bin("mul", SNN, my, uyC)), B.bin("mul", SNN, mz, uzC));
        NSString *ppx = B.bin("sub", SNN, mx, B.bin("mul", SNN, proj, uxC));
        NSString *ppy = B.bin("sub", SNN, my, B.bin("mul", SNN, proj, uyC));
        NSString *ppz = B.bin("sub", SNN, mz, B.bin("mul", SNN, proj, uzC));
        NSString *perp2 = B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, ppx, ppx), B.bin("mul", SNN, ppy, ppy)), B.bin("mul", SNN, ppz, ppz));
        NSString *disc = B.bin("sub", SNN, rSum2, perp2);
        NSString *hasDisc = B.clip(SNN, B.bin("mul", SNN, B.un("relu", SNN, disc), @"c_big"), "z_lo", "o_hi");
        NSString *tRaw = B.bin("real_div", SNN, B.bin("sub", SNN, B.bin("sub", SNN, @"c_zero", proj), B.un("sqrt", SNN, B.bin("add", SNN, B.un("relu", SNN, disc), @"c_eps"))), dLen);
        NSString *tIn0 = B.clip(SNN, B.bin("mul", SNN, B.un("relu", SNN, B.bin("add", SNN, tRaw, @"c_eps")), @"c_big"), "z_lo", "o_hi");
        NSString *tIn1 = B.clip(SNN, B.bin("mul", SNN, B.un("relu", SNN, B.bin("sub", SNN, @"c_one", tRaw)), @"c_big"), "z_lo", "o_hi");
        NSString *hitSweep = B.bin("mul", SNN, B.bin("mul", SNN, hasDisc, cAct), B.bin("mul", SNN, tIn0, tIn1));
        NSString *hitAny = B.clip(SNN, B.bin("add", SNN, hitSweep, ovValid), "z_lo", "o_hi");
        NSString *tEff = B.bin("mul", SNN, B.un("relu", SNN, tRaw), B.bin("sub", SNN, @"c_one", ovValid));
        NSString *tCand = B.sel(SNN, tEff, @"c_two", B.cmp("greater", SNN, hitAny, @"c_zero"));

        NSString *minT_C = @"swp_minT";
        [mil appendFormat:@"        tensor<fp16, %s> %@ = reduce_min(axes = redAx, keep_dims = tru, x = %@)[name = string(\"%@\")];\n", SC, minT_C, tCand, minT_C];
        NSString *outHitT = B.rsh(S1, minT_C, "shW");
        NSString *outHitF = B.clip(S1, B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, @"c_1p5", outHitT)), @"c_big"), "z_lo", "o_hi");

        [mil appendFormat:@"        tensor<fp16, [1, 14, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (ox, oy, oz, dx, dy, dz, qrad, cx, cy, cz, crad, %@, %@, %@))[name = string(\"out_cat\")];\n",
         N, outHitT, outHitF, ovCount];
        [mil appendString:@"    } -> (out);\n}\n"];

        return ane_compile_mil(mil.UTF8String, NULL, 0, (size_t)14 * N, errBuf, errBufSize);
    }
}

ANEKernel *physics_compile_neural_sdf_world_3d(int numBodies, float dt, float halfArena, float gravity, float kSurf, float dSurf, float kCol, float colDamp, float airDamp, char *errBuf, size_t errBufSize) {
    int N = mil_align32_bounded(numBodies, 1024);
    if (N <= 0) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "neural_sdf_world_3d requires 1 <= numBodies <= 1024");
        return NULL;
    }
    if (!mil_all_finite({dt, halfArena, gravity, kSurf, dSurf, kCol, colDamp, airDamp}) || dt <= 0.0f || halfArena <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "neural_sdf_world_3d requires finite parameters with dt > 0 and halfArena > 0");
        return NULL;
    }
    @autoreleasepool {
        const int H1 = 32, H2 = 32;

        std::vector<float> W1(H1 * 3, 0.0f), B1(H1, 0.0f);
        std::vector<float> W2(H2 * H1, 0.0f), B2(H2, 0.0f);
        std::vector<float> W3(4 * H2, 0.0f), B3(4, 0.0f);

        const float freqX[8] = {0.45f, 0.00f, 0.45f, 0.45f, 0.90f, 0.00f, 0.30f, 0.60f};
        const float freqZ[8] = {0.00f, 0.45f, 0.45f,-0.45f, 0.00f, 0.90f, 0.60f,-0.30f};
        const float ampH[8]  = {0.42f, 0.38f, 0.22f,-0.18f, 0.12f, 0.10f, 0.14f,-0.10f};
        for (int k = 0; k < 8; k++) {
            int iSin = k, iCos = 8 + k;
            W1[iSin * 3 + 0] = freqX[k]; W1[iSin * 3 + 2] = freqZ[k]; B1[iSin] = 0.0f;
            W1[iCos * 3 + 0] = freqX[k]; W1[iCos * 3 + 2] = freqZ[k]; B1[iCos] = 1.5707963f;
        }
        W1[17 * 3 + 0] = 0.18f; B1[17] = 0.0f;
        W1[18 * 3 + 2] = 0.18f; B1[18] = 0.0f;
        W1[19 * 3 + 0] = 0.18f; B1[19] = 1.5707963f;
        W1[20 * 3 + 2] = 0.18f; B1[20] = 1.5707963f;

        for (int k = 0; k < 21; k++) W2[k * H1 + k] = 1.0f;

        for (int k = 0; k < 8; k++) {
            W3[0 * H2 + k] = -ampH[k];
            W3[1 * H2 + (8 + k)] = -ampH[k] * freqX[k];
            W3[3 * H2 + (8 + k)] = -ampH[k] * freqZ[k];
        }
        W3[0 * H2 + 19] = 1.15f;
        W3[0 * H2 + 20] = 1.15f;
        W3[1 * H2 + 17] = -1.15f * 0.18f;
        W3[3 * H2 + 18] = -1.15f * 0.18f;
        B3[0] = +0.35f;
        B3[2] = 1.0f;

        std::vector<std::vector<float>> chunks = {W1, B1, W2, B2, W3, B3};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/nsdf.bin", blob, blobBytes};

        char S1[40], SC[40], SNN[40], S3[40], S4[40], SH1[40], SH2[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SC, sizeof(SC), "[1, %d, 1, 1]", N);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);
        snprintf(S3, sizeof(S3), "[1, 3, 1, %d]", N);
        snprintf(S4, sizeof(S4), "[1, 4, 1, %d]", N);
        snprintf(SH1, sizeof(SH1), "[1, %d, 1, %d]", H1, N);
        snprintf(SH2, sizeof(SH2), "[1, %d, 1, %d]", H2, N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 8, 1, %d]> s_in) {\n", N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        string padValid = const()[name = string(\"padValid\"), val = string(\"valid\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st1 = const()[name = string(\"st1\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd0 = const()[name = string(\"pd0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        int32 gr1 = const()[name = string(\"gr1\"), val = int32(1)];\n"];
        [mil appendString:@"        tensor<int32, [1]> redAx = const()[name = string(\"redAx\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shC = const()[name = string(\"shC\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> sz3 = const()[name = string(\"sz3\"), val = tensor<int32, [4]>([1, 3, 1, %d])];\n", N];
        for (int c = 0; c < 8; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

        [mil appendFormat:@"        tensor<fp16, [%d, 3, 1, 1]> w1 = const()[name = string(\"w1\"), val = tensor<fp16, [%d, 3, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/nsdf.bin\"), offset = uint64(%llu)))];\n", H1, H1, (unsigned long long)offsets[0]];
        [mil appendFormat:@"        tensor<fp16, [%d]> bias1 = const()[name = string(\"bias1\"), val = tensor<fp16, [%d]>(BLOBFILE(path = string(\"@model_path/weights/nsdf.bin\"), offset = uint64(%llu)))];\n", H1, H1, (unsigned long long)offsets[1]];
        [mil appendFormat:@"        tensor<fp16, [%d, %d, 1, 1]> w2 = const()[name = string(\"w2\"), val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/nsdf.bin\"), offset = uint64(%llu)))];\n", H2, H1, H2, H1, (unsigned long long)offsets[2]];
        [mil appendFormat:@"        tensor<fp16, [%d]> bias2 = const()[name = string(\"bias2\"), val = tensor<fp16, [%d]>(BLOBFILE(path = string(\"@model_path/weights/nsdf.bin\"), offset = uint64(%llu)))];\n", H2, H2, (unsigned long long)offsets[3]];
        [mil appendFormat:@"        tensor<fp16, [4, %d, 1, 1]> w3 = const()[name = string(\"w3\"), val = tensor<fp16, [4, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/nsdf.bin\"), offset = uint64(%llu)))];\n", H2, H2, (unsigned long long)offsets[4]];
        [mil appendFormat:@"        tensor<fp16, [4]> bias3 = const()[name = string(\"bias3\"), val = tensor<fp16, [4]>(BLOBFILE(path = string(\"@model_path/weights/nsdf.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[5]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_ks", kSurf * dt); addC("c_ds", dSurf * dt);
        addC("c_kcd", kCol * dt); addC("c_cdd", -colDamp * dt); addC("c_kwd", 420.0f * dt);
        addC("c_half", halfArena); addC("c_nhalf", -halfArena); addC("c_ngdt", -gravity * dt);
        addC("c_dt", dt); addC("c_adamp", airDamp); addC("c_eps", 0.001f); addC("c_40", 40.0f); addC("c_100", 100.0f);
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-16.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(16.0)];\n"];

        const char *cNames[8] = {"x0","y0","z0","vx0","vy0","vz0","rad","invm"};
        for (int c = 0; c < 8; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = s_in)[name = string(\"s_%s\")];\n", S1, cNames[c], c, cNames[c]];
        [mil appendFormat:@"        tensor<fp16, %s> pos3 = slice_by_size(begin = b0, size = sz3, x = s_in)[name = string(\"s_pos3\")];\n", S3];

        [mil appendFormat:@"        tensor<fp16, %s> z1_lin = conv(bias = bias1, dilations = st1, groups = gr1, pad = pd0, pad_type = padValid, strides = st1, weight = w1, x = pos3)[name = string(\"mlp_l1\")];\n", SH1];
        [mil appendFormat:@"        tensor<fp16, %s> a1 = sin(x = z1_lin)[name = string(\"mlp_a1\")];\n", SH1];
        [mil appendFormat:@"        tensor<fp16, %s> z2_lin = conv(bias = bias2, dilations = st1, groups = gr1, pad = pd0, pad_type = padValid, strides = st1, weight = w2, x = a1)[name = string(\"mlp_l2\")];\n", SH2];
        [mil appendFormat:@"        tensor<fp16, %s> sdf4 = conv(bias = bias3, dilations = st1, groups = gr1, pad = pd0, pad_type = padValid, strides = st1, weight = w3, x = z2_lin)[name = string(\"mlp_l3\")];\n", S4];

        [mil appendFormat:@"        tensor<fp16, %s> sdf_h = slice_by_size(begin = b0, size = sz1, x = sdf4)[name = string(\"s_sd\")];\n", S1];
        [mil appendFormat:@"        tensor<fp16, %s> sdf_d = add(x = y0, y = sdf_h)[name = string(\"s_sdd\")];\n", S1];
        [mil appendFormat:@"        tensor<fp16, %s> raw_nx = slice_by_size(begin = b1, size = sz1, x = sdf4)[name = string(\"s_nx\")];\n", S1];
        [mil appendFormat:@"        tensor<fp16, %s> raw_ny = slice_by_size(begin = b2, size = sz1, x = sdf4)[name = string(\"s_ny\")];\n", S1];
        [mil appendFormat:@"        tensor<fp16, %s> raw_nz = slice_by_size(begin = b3, size = sz1, x = sdf4)[name = string(\"s_nz\")];\n", S1];

        MilSSA B(mil);
        NSString *nLen = B.un("sqrt", S1, B.bin("add", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, @"raw_nx", @"raw_nx"), B.bin("mul", S1, @"raw_ny", @"raw_ny")), B.bin("mul", S1, @"raw_nz", @"raw_nz")), @"c_eps"));
        NSString *nx = B.bin("real_div", S1, @"raw_nx", nLen);
        NSString *ny = B.bin("real_div", S1, @"raw_ny", nLen);
        NSString *nz = B.bin("real_div", S1, @"raw_nz", nLen);

        NSString *sPen = B.un("relu", S1, B.bin("sub", S1, @"rad", @"sdf_d"));
        NSString *sTouch = B.clip(S1, B.bin("mul", S1, sPen, @"c_40"), "z_lo", "o_hi");
        NSString *vn = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, @"vx0", nx), B.bin("mul", S1, @"vy0", ny)), B.bin("mul", S1, @"vz0", nz));
        NSString *fMag = B.un("relu", S1, B.bin("sub", S1, B.bin("mul", S1, sPen, @"c_ks"), B.bin("mul", S1, B.bin("mul", S1, sTouch, vn), @"c_ds")));

        NSString *fx_s = B.bin("mul", S1, fMag, nx);
        NSString *fy_s = B.bin("mul", S1, fMag, ny);
        NSString *fz_s = B.bin("mul", S1, fMag, nz);

        NSString *dx = B.bin("sub", SNN, B.rsh(SC, @"x0", "shC"), @"x0");
        NSString *dy = B.bin("sub", SNN, B.rsh(SC, @"y0", "shC"), @"y0");
        NSString *dz = B.bin("sub", SNN, B.rsh(SC, @"z0", "shC"), @"z0");
        NSString *d2 = B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, dx, dx), B.bin("mul", SNN, dy, dy)), B.bin("mul", SNN, dz, dz));
        NSString *rsum = B.bin("add", SNN, B.rsh(SC, @"rad", "shC"), @"rad");
        NSString *ov = B.un("relu", SNN, B.bin("sub", SNN, B.bin("mul", SNN, rsum, rsum), d2));
        NSString *touch = B.clip(SNN, B.bin("mul", SNN, ov, @"c_40"), "z_lo", "o_hi");

        NSString *fx_c = B.bin("add", S1, B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, ov, dx), "redAx"), "shW"), @"c_kcd"),
                                          B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, touch, B.bin("sub", SNN, B.rsh(SC, @"vx0", "shC"), @"vx0")), "redAx"), "shW"), @"c_cdd"));
        NSString *fy_c = B.bin("add", S1, B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, ov, dy), "redAx"), "shW"), @"c_kcd"),
                                          B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, touch, B.bin("sub", SNN, B.rsh(SC, @"vy0", "shC"), @"vy0")), "redAx"), "shW"), @"c_cdd"));
        NSString *fz_c = B.bin("add", S1, B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, ov, dz), "redAx"), "shW"), @"c_kcd"),
                                          B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, touch, B.bin("sub", SNN, B.rsh(SC, @"vz0", "shC"), @"vz0")), "redAx"), "shW"), @"c_cdd"));

        NSString *limHi = B.bin("sub", S1, @"c_half", @"rad"), *limLo = B.bin("add", S1, @"c_nhalf", @"rad");
        NSString *fx_w = B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, limLo, @"x0")), B.un("relu", S1, B.bin("sub", S1, @"x0", limHi))), @"c_kwd");
        NSString *fz_w = B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, limLo, @"z0")), B.un("relu", S1, B.bin("sub", S1, @"z0", limHi))), @"c_kwd");
        NSString *isDyn = B.clip(S1, B.bin("mul", S1, @"invm", @"c_100"), "z_lo", "o_hi");

        NSString *dvx = B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, fx_s, fx_c), fx_w), @"invm");
        NSString *dvy = B.bin("add", S1, B.bin("mul", S1, B.bin("add", S1, fy_s, fy_c), @"invm"), B.bin("mul", S1, isDyn, @"c_ngdt"));
        NSString *dvz = B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, fz_s, fz_c), fz_w), @"invm");

        NSString *vx1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"vx0", dvx), @"c_adamp"), isDyn), "v_lo", "v_hi");
        NSString *vy1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"vy0", dvy), @"c_adamp"), isDyn), "v_lo", "v_hi");
        NSString *vz1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"vz0", dvz), @"c_adamp"), isDyn), "v_lo", "v_hi");

        NSString *x1 = B.bin("add", S1, @"x0", B.bin("mul", S1, vx1, @"c_dt"));
        NSString *y1 = B.bin("add", S1, @"y0", B.bin("mul", S1, vy1, @"c_dt"));
        NSString *z1 = B.bin("add", S1, @"z0", B.bin("mul", S1, vz1, @"c_dt"));

        [mil appendFormat:@"        tensor<fp16, [1, 8, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, rad, invm))[name = string(\"out_cat\")];\n",
         N, x1, y1, z1, vx1, vy1, vz1];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *k = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)8 * N, errBuf, errBufSize);
        free(blob);
        return k;
    }
}


ANEKernel *physics_compile_xpbd_breakable_3d(int numBodies, int xpbdIters, float dt, float halfArena, float floorY, float gravity, float breakStrain, float colStiff, float airDamp, char *errBuf, size_t errBufSize) {
    int N = mil_align32_bounded(numBodies, 1024);
    if (N <= 0) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "xpbd_breakable_3d requires 1 <= numBodies <= 1024");
        return NULL;
    }
    if (xpbdIters <= 0 || !mil_all_finite({dt, halfArena, floorY, gravity, breakStrain, colStiff, airDamp}) || dt <= 0.0f || halfArena <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "xpbd_breakable_3d requires xpbdIters > 0 and finite parameters with dt > 0, halfArena > 0");
        return NULL;
    }
    @autoreleasepool {
        int iters = std::max(1, std::min(xpbdIters, 8));
        int totalC = 10 + N;

        char S1[40], SC[40], SNN[40], SL[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SC, sizeof(SC), "[1, %d, 1, 1]", N);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);
        snprintf(SL, sizeof(SL), "[1, %d, 1, %d]", N, N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, %d, 1, %d]> s_in) {\n", totalC, N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        tensor<int32, [1]> redAx = const()[name = string(\"redAx\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shC = const()[name = string(\"shC\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> szL = const()[name = string(\"szL\"), val = tensor<int32, [4]>([1, %d, 1, %d])];\n", N, N];
        for (int c = 0; c < 11; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        float safeDt = fmaxf(dt, 1e-4f);
        addC("c_dt", safeDt); addC("c_invdt", 1.0f / safeDt); addC("c_ngdt", -gravity * safeDt);
        addC("c_adamp", airDamp); addC("c_relax", 0.32f); addC("c_colr", colStiff);
        addC("c_brk", breakStrain); addC("c_half", halfArena); addC("c_nhalf", -halfArena); addC("c_flr", floorY);
        addC("c_one", 1.0f); addC("c_zero", 0.0f); addC("c_eps", 0.001f); addC("c_100", 100.0f); addC("c_200", 200.0f);
        addC("c_onemfric", 0.08f);

        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-20.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(20.0)];\n"];
        [mil appendString:@"        fp16 d2_hi = const()[name = string(\"d2_hi\"), val = fp16(60000.0)];\n"];

        const char *cNames[10] = {"x0","y0","z0","vx0","vy0","vz0","rad","invm","dmg0","fx_ext"};
        for (int c = 0; c < 10; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = s_in)[name = string(\"s_%s\")];\n", S1, cNames[c], c, cNames[c]];
        [mil appendFormat:@"        tensor<fp16, %s> L_mat = slice_by_size(begin = b10, size = szL, x = s_in)[name = string(\"s_Lmat\")];\n", SL];

        MilSSA B(mil);
        NSString *x0C = B.rsh(SC, @"x0", "shC");
        NSString *y0C = B.rsh(SC, @"y0", "shC");
        NSString *z0C = B.rsh(SC, @"z0", "shC");
        NSString *vx0C = B.rsh(SC, @"vx0", "shC");
        NSString *vy0C = B.rsh(SC, @"vy0", "shC");
        NSString *vz0C = B.rsh(SC, @"vz0", "shC");
        NSString *radC = B.rsh(SC, @"rad", "shC");
        NSString *invmC = B.rsh(SC, @"invm", "shC");
        NSString *dmgC = B.rsh(SC, @"dmg0", "shC");
        NSString *fxC = B.rsh(SC, @"fx_ext", "shC");

        NSString *isDynC = B.clip(SC, B.bin("mul", SC, B.un("relu", SC, invmC), @"c_100"), "z_lo", "o_hi");
        NSString *zS1 = B.bin("mul", S1, @"invm", @"c_zero");
        NSString *wInn = B.bin("add", SNN, invmC, zS1);
        NSString *wSum = B.bin("add", SNN, B.bin("add", SNN, invmC, @"invm"), @"c_eps");
        NSString *wFrac = B.bin("real_div", SNN, wInn, wSum);

        NSString *vxP = B.bin("mul", SC, B.bin("add", SC, vx0C, B.bin("mul", SC, fxC, invmC)), isDynC);
        NSString *vyP = B.bin("mul", SC, B.bin("add", SC, vy0C, B.bin("mul", SC, isDynC, @"c_ngdt")), isDynC);
        NSString *vzP = B.bin("mul", SC, vz0C, isDynC);

        NSString *px = B.bin("add", SC, x0C, B.bin("mul", SC, vxP, @"c_dt"));
        NSString *py = B.bin("add", SC, y0C, B.bin("mul", SC, vyP, @"c_dt"));
        NSString *pz = B.bin("add", SC, z0C, B.bin("mul", SC, vzP, @"c_dt"));
        NSString *Lcur = @"L_mat";

        NSString *rSum = B.bin("add", SNN, radC, @"rad");
        NSString *limHi = B.bin("sub", SC, @"c_half", radC);
        NSString *limLo = B.bin("add", SC, @"c_nhalf", radC);
        NSString *flrLim = B.bin("add", SC, @"c_flr", radC);

        for (int it = 0; it < iters; it++) {
            NSString *pxW = B.rsh(S1, px, "shW");
            NSString *pyW = B.rsh(S1, py, "shW");
            NSString *pzW = B.rsh(S1, pz, "shW");
            NSString *dx = B.bin("sub", SNN, px, pxW);
            NSString *dy = B.bin("sub", SNN, py, pyW);
            NSString *dz = B.bin("sub", SNN, pz, pzW);
            NSString *d2 = B.clip(SNN, B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, dx, dx), B.bin("mul", SNN, dy, dy)), B.bin("mul", SNN, dz, dz)), "z_lo", "d2_hi");
            NSString *dist = B.un("sqrt", SNN, B.bin("add", SNN, d2, @"c_eps"));

            NSString *hasBond = B.clip(SNN, B.bin("mul", SNN, B.un("relu", SNN, Lcur), @"c_200"), "z_lo", "o_hi");
            NSString *errJ = B.bin("sub", SNN, dist, Lcur);

            if (it == 0) {
                NSString *absErr = B.un("abs", SNN, errJ);
                NSString *over = B.clip(SNN, B.bin("mul", SNN, B.un("relu", SNN, B.bin("sub", SNN, absErr, @"c_brk")), @"c_200"), "z_lo", "o_hi");
                NSString *snapped = B.bin("mul", SNN, hasBond, over);
                NSString *keep = B.bin("sub", SNN, @"c_one", snapped);
                Lcur = B.bin("mul", SNN, Lcur, keep);
                hasBond = B.bin("mul", SNN, hasBond, keep);
                dmgC = B.bin("add", SC, dmgC, B.rsum(SC, snapped, "redAx"));
            }

            NSString *jNum = B.bin("mul", SNN, B.bin("mul", SNN, hasBond, B.bin("mul", SNN, wFrac, errJ)), @"c_relax");
            NSString *penC = B.un("relu", SNN, B.bin("sub", SNN, rSum, dist));
            NSString *notSelf = B.clip(SNN, B.bin("mul", SNN, B.un("relu", SNN, d2), @"c_200"), "z_lo", "o_hi");
            NSString *cNum = B.bin("mul", SNN, B.bin("mul", SNN, B.bin("mul", SNN, penC, notSelf), wFrac), @"c_colr");
            NSString *totNum = B.bin("sub", SNN, cNum, jNum);
            NSString *fac = B.bin("real_div", SNN, totNum, dist);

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
        NSString *fDamp = B.bin("sub", SC, @"c_one", B.bin("mul", SC, onFlr, @"c_onemfric"));

        NSString *vx1 = B.clip(SC, B.bin("mul", SC, B.bin("mul", SC, B.bin("mul", SC, B.bin("sub", SC, px, x0C), @"c_invdt"), @"c_adamp"), fDamp), "v_lo", "v_hi");
        NSString *vy1 = B.clip(SC, B.bin("mul", SC, B.bin("mul", SC, B.bin("sub", SC, py, y0C), @"c_invdt"), @"c_adamp"), "v_lo", "v_hi");
        NSString *vz1 = B.clip(SC, B.bin("mul", SC, B.bin("mul", SC, B.bin("mul", SC, B.bin("sub", SC, pz, z0C), @"c_invdt"), @"c_adamp"), fDamp), "v_lo", "v_hi");

        NSString *pxO = B.rsh(S1, px, "shW");
        NSString *pyO = B.rsh(S1, py, "shW");
        NSString *pzO = B.rsh(S1, pz, "shW");
        NSString *vxO = B.rsh(S1, vx1, "shW");
        NSString *vyO = B.rsh(S1, vy1, "shW");
        NSString *vzO = B.rsh(S1, vz1, "shW");
        NSString *dmgO = B.rsh(S1, dmgC, "shW");
        NSString *zExt = B.bin("mul", S1, @"fx_ext", @"c_zero");

        [mil appendFormat:@"        tensor<fp16, [1, 10, 1, %d]> out10 = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, rad, invm, %@, %@))[name = string(\"out10_cat\")];\n",
         N, pxO, pyO, pzO, vxO, vyO, vzO, dmgO, zExt];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (out10, %@))[name = string(\"out_cat\")];\n",
         totalC, N, Lcur];
        [mil appendString:@"    } -> (out);\n}\n"];

        return ane_compile_mil(mil.UTF8String, NULL, 0, (size_t)totalC * N, errBuf, errBufSize);
    }
}

ANEKernel *physics_compile_ccd_bullets_3d(int numSlots, float dt, float restitution, char *errBuf, size_t errBufSize) {
    int N = mil_align32_bounded(numSlots, 1024);
    if (N <= 0) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ccd_bullets_3d requires 1 <= numSlots <= 1024");
        return NULL;
    }
    if (!mil_all_finite({dt, restitution}) || dt <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "ccd_bullets_3d requires finite parameters with dt > 0");
        return NULL;
    }
    @autoreleasepool {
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

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_dt", dt); addC("c_nrest", -restitution); addC("c_one", 1.0f); addC("c_two", 2.0f);
        addC("c_zero", 0.0f); addC("c_eps", 0.0005f); addC("c_big", 500.0f); addC("c_100", 100.0f);
        addC("c_1p5", 1.5f); addC("c_098", 0.98f); addC("c_tiny", 0.0002f); addC("c_neg1", -1.0f);
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 t_lo = const()[name = string(\"t_lo\"), val = fp16(-1000.0)];\n"];
        [mil appendString:@"        fp16 t_hi = const()[name = string(\"t_hi\"), val = fp16(1000.0)];\n"];
        addC("c_half", 0.5f);

        const char *cNames[14] = {"px","py","pz","vx","vy","vz","rad","wx","wy","wz","hx","hy","hz","hit0"};
        for (int c = 0; c < 14; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = s_in)[name = string(\"s_%s\")];\n", S1, cNames[c], c, cNames[c]];

        MilSSA B(mil);
        NSString *dx = B.bin("mul", S1, @"vx", @"c_dt");
        NSString *dy = B.bin("mul", S1, @"vy", @"c_dt");
        NSString *dz = B.bin("mul", S1, @"vz", @"c_dt");

        auto safeInv = [&](NSString *v) -> NSString * {
            NSString *sgn = B.sel(S1, @"c_one", @"c_neg1", B.cmp("greater_equal", S1, v, @"c_zero"));
            return B.bin("real_div", S1, @"c_one", B.bin("add", S1, v, B.bin("mul", S1, sgn, @"c_tiny")));
        };
        NSString *invDxC = B.rsh(SC, safeInv(dx), "shC");
        NSString *invDyC = B.rsh(SC, safeInv(dy), "shC");
        NSString *invDzC = B.rsh(SC, safeInv(dz), "shC");

        NSString *pxC = B.rsh(SC, @"px", "shC"), *pyC = B.rsh(SC, @"py", "shC"), *pzC = B.rsh(SC, @"pz", "shC"), *rC = B.rsh(SC, @"rad", "shC");
        NSString *exX = B.bin("add", SNN, @"hx", rC), *exY = B.bin("add", SNN, @"hy", rC), *exZ = B.bin("add", SNN, @"hz", rC);

        NSString *tx1 = B.clip(SNN, B.bin("mul", SNN, B.bin("sub", SNN, B.bin("sub", SNN, @"wx", exX), pxC), invDxC), "t_lo", "t_hi");
        NSString *tx2 = B.clip(SNN, B.bin("mul", SNN, B.bin("sub", SNN, B.bin("add", SNN, @"wx", exX), pxC), invDxC), "t_lo", "t_hi");
        NSString *ty1 = B.clip(SNN, B.bin("mul", SNN, B.bin("sub", SNN, B.bin("sub", SNN, @"wy", exY), pyC), invDyC), "t_lo", "t_hi");
        NSString *ty2 = B.clip(SNN, B.bin("mul", SNN, B.bin("sub", SNN, B.bin("add", SNN, @"wy", exY), pyC), invDyC), "t_lo", "t_hi");
        NSString *tz1 = B.clip(SNN, B.bin("mul", SNN, B.bin("sub", SNN, B.bin("sub", SNN, @"wz", exZ), pzC), invDzC), "t_lo", "t_hi");
        NSString *tz2 = B.clip(SNN, B.bin("mul", SNN, B.bin("sub", SNN, B.bin("add", SNN, @"wz", exZ), pzC), invDzC), "t_lo", "t_hi");

        NSString *txLo = B.bin("minimum", SNN, tx1, tx2), *txHi = B.bin("maximum", SNN, tx1, tx2);
        NSString *tyLo = B.bin("minimum", SNN, ty1, ty2), *tyHi = B.bin("maximum", SNN, ty1, ty2);
        NSString *tzLo = B.bin("minimum", SNN, tz1, tz2), *tzHi = B.bin("maximum", SNN, tz1, tz2);

        NSString *tEnt = B.bin("maximum", SNN, B.bin("maximum", SNN, txLo, tyLo), tzLo);
        NSString *tExt = B.bin("minimum", SNN, B.bin("minimum", SNN, txHi, tyHi), tzHi);
        NSString *tEnt0 = B.un("relu", SNN, tEnt);

        NSString *okOrder = B.clip(SNN, B.bin("mul", SNN, B.un("relu", SNN, B.bin("add", SNN, B.bin("sub", SNN, tExt, tEnt0), @"c_eps")), @"c_big"), "z_lo", "o_hi");
        NSString *okLe1   = B.clip(SNN, B.bin("mul", SNN, B.un("relu", SNN, B.bin("sub", SNN, @"c_one", tEnt0)), @"c_big"), "z_lo", "o_hi");
        NSString *okGt0   = B.clip(SNN, B.bin("mul", SNN, B.un("relu", SNN, tExt), @"c_big"), "z_lo", "o_hi");
        NSString *wAct    = B.clip(S1,  B.bin("mul", S1,  B.un("relu", S1, @"hx"), @"c_100"), "z_lo", "o_hi");
        NSString *isHit   = B.bin("mul", SNN, B.bin("mul", SNN, okOrder, okLe1), B.bin("mul", SNN, okGt0, wAct));

        NSString *tCand = B.sel(SNN, tEnt0, @"c_two", B.cmp("greater", SNN, isHit, @"c_half"));
        NSString *minT_C = @"ccd_minT";
        [mil appendFormat:@"        tensor<fp16, %s> %@ = reduce_min(axes = redAx, keep_dims = tru, x = %@)[name = string(\"%@\")];\n", SC, minT_C, tCand, minT_C];
        NSString *toi = B.rsh(S1, minT_C, "shW");
        NSString *hitF = B.clip(S1, B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, @"c_1p5", toi)), @"c_big"), "z_lo", "o_hi");
        NSString *noHit = B.bin("sub", S1, @"c_one", hitF);

        NSString *moveFrac = B.bin("add", S1, B.bin("mul", S1, hitF, B.bin("mul", S1, toi, @"c_098")), noHit);
        NSString *px1 = B.bin("add", S1, @"px", B.bin("mul", S1, dx, moveFrac));
        NSString *py1 = B.bin("add", S1, @"py", B.bin("mul", S1, dy, moveFrac));
        NSString *pz1 = B.bin("add", S1, @"pz", B.bin("mul", S1, dz, moveFrac));

        NSString *vScale = B.bin("add", S1, B.bin("mul", S1, hitF, @"c_nrest"), noHit);
        NSString *vx1 = B.bin("mul", S1, @"vx", vScale);
        NSString *vy1 = B.bin("mul", S1, @"vy", vScale);
        NSString *vz1 = B.bin("mul", S1, @"vz", vScale);
        NSString *hitOut = B.clip(S1, B.bin("add", S1, @"hit0", hitF), "z_lo", "o_hi");

        [mil appendFormat:@"        tensor<fp16, [1, 14, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, rad, wx, wy, wz, hx, hy, hz, %@))[name = string(\"out_cat\")];\n",
         N, px1, py1, pz1, vx1, vy1, vz1, hitOut];
        [mil appendString:@"    } -> (out);\n}\n"];

        return ane_compile_mil(mil.UTF8String, NULL, 0, (size_t)14 * N, errBuf, errBufSize);
    }
}

ANEKernel *physics_compile_dynamic_trimesh_3d(int numSlots, float dt, float halfArena, float floorY, float gravity, float kTri, float dTri, float kCol, float colDamp, float airDamp, char *errBuf, size_t errBufSize) {
    int N = mil_align32_bounded(numSlots, 1024);
    if (N <= 0) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "dynamic_trimesh_3d requires 1 <= numSlots <= 1024");
        return NULL;
    }
    if (!mil_all_finite({dt, halfArena, floorY, gravity, kTri, dTri, kCol, colDamp, airDamp}) || dt <= 0.0f || halfArena <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "dynamic_trimesh_3d requires finite parameters with dt > 0 and halfArena > 0");
        return NULL;
    }
    @autoreleasepool {
        char S1[40], SC[40], SNN[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SC, sizeof(SC), "[1, %d, 1, 1]", N);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 17, 1, %d]> s_in) {\n", N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        tensor<int32, [1]> redAx = const()[name = string(\"redAx\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shC = const()[name = string(\"shC\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        for (int c = 0; c < 17; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_kt", kTri * dt); addC("c_dt_d", dTri * dt);
        addC("c_kcd", kCol * dt); addC("c_cdd", -colDamp * dt); addC("c_kwd", 480.0f * dt);
        addC("c_half", halfArena); addC("c_nhalf", -halfArena); addC("c_flr", floorY);
        addC("c_ngdt", -gravity * dt); addC("c_dt", dt); addC("c_adamp", airDamp);
        addC("c_one", 1.0f); addC("c_eps", 0.001f); addC("c_40", 40.0f); addC("c_100", 100.0f);
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-18.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(18.0)];\n"];

        const char *cNames[17] = {
            "x0","y0","z0","vx0","vy0","vz0","rad","invm",
            "v0x","v0y","v0z","v1x","v1y","v1z","v2x","v2y","v2z"
        };
        for (int c = 0; c < 17; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = s_in)[name = string(\"s_%s\")];\n", S1, cNames[c], c, cNames[c]];

        MilSSA B(mil);
        NSString *e1x = B.bin("sub", S1, @"v1x", @"v0x"), *e1y = B.bin("sub", S1, @"v1y", @"v0y"), *e1z = B.bin("sub", S1, @"v1z", @"v0z");
        NSString *e2x = B.bin("sub", S1, @"v2x", @"v0x"), *e2y = B.bin("sub", S1, @"v2y", @"v0y"), *e2z = B.bin("sub", S1, @"v2z", @"v0z");

        NSString *m1 = B.bin("add", S1, B.bin("maximum", S1, B.un("abs", S1, e1x), B.bin("maximum", S1, B.un("abs", S1, e1y), B.un("abs", S1, e1z))), @"c_eps");
        NSString *m2 = B.bin("add", S1, B.bin("maximum", S1, B.un("abs", S1, e2x), B.bin("maximum", S1, B.un("abs", S1, e2y), B.un("abs", S1, e2z))), @"c_eps");
        NSString *q1x = B.bin("real_div", S1, e1x, m1), *q1y = B.bin("real_div", S1, e1y, m1), *q1z = B.bin("real_div", S1, e1z, m1);
        NSString *q2x = B.bin("real_div", S1, e2x, m2), *q2y = B.bin("real_div", S1, e2y, m2), *q2z = B.bin("real_div", S1, e2z, m2);
        NSString *s1Raw = B.bin("mul", S1, m1, B.un("sqrt", S1, B.bin("add", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, q1x, q1x), B.bin("mul", S1, q1y, q1y)), B.bin("mul", S1, q1z, q1z)), @"c_eps")));
        NSString *s2Raw = B.bin("mul", S1, m2, B.un("sqrt", S1, B.bin("add", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, q2x, q2x), B.bin("mul", S1, q2y, q2y)), B.bin("mul", S1, q2z, q2z)), @"c_eps")));
        NSString *s1 = B.bin("maximum", S1, s1Raw, @"c_eps");
        NSString *s2 = B.bin("maximum", S1, s2Raw, @"c_eps");
        NSString *ne1x = B.bin("real_div", S1, e1x, s1), *ne1y = B.bin("real_div", S1, e1y, s1), *ne1z = B.bin("real_div", S1, e1z, s1);
        NSString *ne2x = B.bin("real_div", S1, e2x, s2), *ne2y = B.bin("real_div", S1, e2y, s2), *ne2z = B.bin("real_div", S1, e2z, s2);
        NSString *nd01 = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, ne1x, ne2x), B.bin("mul", S1, ne1y, ne2y)), B.bin("mul", S1, ne1z, ne2z));
        NSString *sin2 = B.un("relu", S1, B.bin("sub", S1, @"c_one", B.bin("mul", S1, nd01, nd01)));
        NSString *ndet = B.bin("add", S1, sin2, @"c_eps");
        NSString *s1Ok = B.clip(S1, B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, s1Raw, @"c_eps")), @"c_100"), "z_lo", "o_hi");
        NSString *s2Ok = B.clip(S1, B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, s2Raw, @"c_eps")), @"c_100"), "z_lo", "o_hi");
        NSString *snOk = B.clip(S1, B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, sin2, @"c_eps")), @"c_100"), "z_lo", "o_hi");
        NSString *triAct = B.bin("mul", S1, B.bin("mul", S1, s1Ok, s2Ok), snOk);

        NSString *pxC = B.rsh(SC, @"x0", "shC"), *pyC = B.rsh(SC, @"y0", "shC"), *pzC = B.rsh(SC, @"z0", "shC");
        NSString *vxC = B.rsh(SC, @"vx0", "shC"), *vyC = B.rsh(SC, @"vy0", "shC"), *vzC = B.rsh(SC, @"vz0", "shC");
        NSString *rC  = B.rsh(SC, @"rad", "shC");

        NSString *rx = B.bin("sub", SNN, pxC, @"v0x"), *ry = B.bin("sub", SNN, pyC, @"v0y"), *rz = B.bin("sub", SNN, pzC, @"v0z");
        NSString *nd20 = B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, rx, ne1x), B.bin("mul", SNN, ry, ne1y)), B.bin("mul", SNN, rz, ne1z));
        NSString *nd21 = B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, rx, ne2x), B.bin("mul", SNN, ry, ne2y)), B.bin("mul", SNN, rz, ne2z));

        NSString *uRaw = B.bin("real_div", SNN, B.bin("real_div", SNN, B.bin("sub", SNN, nd20, B.bin("mul", SNN, nd01, nd21)), ndet), s1);
        NSString *vRaw = B.bin("real_div", SNN, B.bin("real_div", SNN, B.bin("sub", SNN, nd21, B.bin("mul", SNN, nd01, nd20)), ndet), s2);
        NSString *uC = B.clip(SNN, uRaw, "z_lo", "o_hi");
        NSString *vC = B.clip(SNN, vRaw, "z_lo", "o_hi");
        NSString *uvSum = B.bin("maximum", SNN, @"c_one", B.bin("add", SNN, uC, vC));
        NSString *uF = B.bin("real_div", SNN, uC, uvSum);
        NSString *vF = B.bin("real_div", SNN, vC, uvSum);

        NSString *cpx = B.bin("add", SNN, B.bin("add", SNN, @"v0x", B.bin("mul", SNN, uF, e1x)), B.bin("mul", SNN, vF, e2x));
        NSString *cpy = B.bin("add", SNN, B.bin("add", SNN, @"v0y", B.bin("mul", SNN, uF, e1y)), B.bin("mul", SNN, vF, e2y));
        NSString *cpz = B.bin("add", SNN, B.bin("add", SNN, @"v0z", B.bin("mul", SNN, uF, e1z)), B.bin("mul", SNN, vF, e2z));

        NSString *tx = B.bin("sub", SNN, pxC, cpx), *ty = B.bin("sub", SNN, pyC, cpy), *tz = B.bin("sub", SNN, pzC, cpz);
        NSString *tdist = B.un("sqrt", SNN, B.bin("add", SNN, B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, tx, tx), B.bin("mul", SNN, ty, ty)), B.bin("mul", SNN, tz, tz)), @"c_eps"));
        NSString *tPen = B.bin("mul", SNN, B.un("relu", SNN, B.bin("sub", SNN, rC, tdist)), triAct);
        NSString *tTouch = B.clip(SNN, B.bin("mul", SNN, tPen, @"c_40"), "z_lo", "o_hi");
        NSString *tnx = B.bin("real_div", SNN, tx, tdist), *tny = B.bin("real_div", SNN, ty, tdist), *tnz = B.bin("real_div", SNN, tz, tdist);
        NSString *tvn = B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, vxC, tnx), B.bin("mul", SNN, vyC, tny)), B.bin("mul", SNN, vzC, tnz));
        NSString *tfMag = B.un("relu", SNN, B.bin("sub", SNN, B.bin("mul", SNN, tPen, @"c_kt"), B.bin("mul", SNN, B.bin("mul", SNN, tTouch, tvn), @"c_dt_d")));

        NSString *fx_t = B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, tfMag, tnx), "redAx"), "shW");
        NSString *fy_t = B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, tfMag, tny), "redAx"), "shW");
        NSString *fz_t = B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, tfMag, tnz), "redAx"), "shW");

        NSString *dx = B.bin("sub", SNN, pxC, @"x0"), *dy = B.bin("sub", SNN, pyC, @"y0"), *dz = B.bin("sub", SNN, pzC, @"z0");
        NSString *d2 = B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, dx, dx), B.bin("mul", SNN, dy, dy)), B.bin("mul", SNN, dz, dz));
        NSString *rsum = B.bin("add", SNN, rC, @"rad");
        NSString *ov = B.un("relu", SNN, B.bin("sub", SNN, B.bin("mul", SNN, rsum, rsum), d2));
        NSString *touch = B.clip(SNN, B.bin("mul", SNN, ov, @"c_40"), "z_lo", "o_hi");

        NSString *fx_c = B.bin("add", S1, B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, ov, dx), "redAx"), "shW"), @"c_kcd"),
                                          B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, touch, B.bin("sub", SNN, vxC, @"vx0")), "redAx"), "shW"), @"c_cdd"));
        NSString *fy_c = B.bin("add", S1, B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, ov, dy), "redAx"), "shW"), @"c_kcd"),
                                          B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, touch, B.bin("sub", SNN, vyC, @"vy0")), "redAx"), "shW"), @"c_cdd"));
        NSString *fz_c = B.bin("add", S1, B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, ov, dz), "redAx"), "shW"), @"c_kcd"),
                                          B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, touch, B.bin("sub", SNN, vzC, @"vz0")), "redAx"), "shW"), @"c_cdd"));

        NSString *limHi = B.bin("sub", S1, @"c_half", @"rad"), *limLo = B.bin("add", S1, @"c_nhalf", @"rad");
        NSString *fx_w = B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, limLo, @"x0")), B.un("relu", S1, B.bin("sub", S1, @"x0", limHi))), @"c_kwd");
        NSString *fz_w = B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, limLo, @"z0")), B.un("relu", S1, B.bin("sub", S1, @"z0", limHi))), @"c_kwd");
        NSString *fy_w = B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, B.bin("add", S1, @"c_flr", @"rad"), @"y0")), @"c_kwd");
        NSString *isDyn = B.clip(S1, B.bin("mul", S1, @"invm", @"c_100"), "z_lo", "o_hi");

        NSString *dvx = B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, fx_t, fx_c), fx_w), @"invm");
        NSString *dvy = B.bin("add", S1, B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, fy_t, fy_c), fy_w), @"invm"), B.bin("mul", S1, isDyn, @"c_ngdt"));
        NSString *dvz = B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, fz_t, fz_c), fz_w), @"invm");

        NSString *vx1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"vx0", dvx), @"c_adamp"), isDyn), "v_lo", "v_hi");
        NSString *vy1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"vy0", dvy), @"c_adamp"), isDyn), "v_lo", "v_hi");
        NSString *vz1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"vz0", dvz), @"c_adamp"), isDyn), "v_lo", "v_hi");

        NSString *x1 = B.bin("add", S1, @"x0", B.bin("mul", S1, vx1, @"c_dt"));
        NSString *y1 = B.bin("add", S1, @"y0", B.bin("mul", S1, vy1, @"c_dt"));
        NSString *z1 = B.bin("add", S1, @"z0", B.bin("mul", S1, vz1, @"c_dt"));

        [mil appendFormat:@"        tensor<fp16, [1, 17, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, rad, invm, v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z))[name = string(\"out_cat\")];\n",
         N, x1, y1, z1, vx1, vy1, vz1];
        [mil appendString:@"    } -> (out);\n}\n"];

        return ane_compile_mil(mil.UTF8String, NULL, 0, (size_t)17 * N, errBuf, errBufSize);
    }
}

ANEKernel *physics_compile_rigid_bodies_cmd_3d(int N, float dt, float halfArena, float floorY, float kCol, float colDamp, float kWall, float airDamp, float floorFric, char *errBuf, size_t errBufSize) {
    if (N <= 0 || N > 2048) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "rigid_bodies_cmd_3d requires 1 <= N <= 2048");
        return NULL;
    }
    if (!mil_all_finite({dt, halfArena, floorY, kCol, colDamp, kWall, airDamp, floorFric}) || dt <= 0.0f || halfArena <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "rigid_bodies_cmd_3d requires finite parameters with dt > 0 and halfArena > 0");
        return NULL;
    }
    @autoreleasepool {
        char S1[40], SC[40], SNN[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SC, sizeof(SC), "[1, %d, 1, 1]", N);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 8, 1, %d]> a_state, tensor<fp16, [1, 1, 1, 32]> b_cmd) {\n", N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shC = const()[name = string(\"shC\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendString:@"        tensor<int32, [1]> redAx = const()[name = string(\"redAx\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendString:@"        tensor<int32, [4]> szc = const()[name = string(\"szc\"), val = tensor<int32, [4]>([1, 1, 1, 1])];\n"];
        for (int c = 0; c < 8; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];
        const int rbCmdIdx[7] = {0, 2, 3, 4, 5, 7, 8};
        for (int k = 0; k < 7; k++)
            [mil appendFormat:@"        tensor<int32, [4]> cb%d = const()[name = string(\"cb%d\"), val = tensor<int32, [4]>([0, 0, 0, %d])];\n", rbCmdIdx[k], rbCmdIdx[k], rbCmdIdx[k]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_kcd", kCol * dt); addC("c_cdd", -colDamp * dt); addC("c_kwd", kWall * dt);
        addC("c_half", halfArena); addC("c_nhalf", -halfArena); addC("c_flr", floorY); addC("c_ceil", floorY + 7.5f);
        addC("c_dt", dt); addC("c_adamp", airDamp); addC("c_fric", floorFric);
        addC("c_one", 1.0f); addC("c_40", 40.0f); addC("c_100", 100.0f);
        addC("c_b0", 0.45f); addC("c_b1", 0.65f); addC("c_b2", 0.50f); addC("c_up", 0.85f); addC("c_bup", 0.25f);
        addC("c_qfrq", 1.4f); addC("c_q0", 0.72f); addC("c_q1", 0.55f); addC("c_eps", 0.001f);
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-16.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(16.0)];\n"];
        [mil appendString:@"        fp16 p_hi = const()[name = string(\"p_hi\"), val = fp16(15.0)];\n"];

        const char *sNames[8] = {"x0", "y0", "z0", "vx0", "vy0", "vz0", "rad", "invm"};
        for (int c = 0; c < 8; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = a_state)[name = string(\"s_%s\")];\n", S1, sNames[c], c, sNames[c]];

        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_gy = slice_by_size(begin = cb0, size = szc, x = b_cmd)[name = string(\"c_gy\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_bx = slice_by_size(begin = cb2, size = szc, x = b_cmd)[name = string(\"c_bx\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_by = slice_by_size(begin = cb3, size = szc, x = b_cmd)[name = string(\"c_by\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_bz = slice_by_size(begin = cb4, size = szc, x = b_cmd)[name = string(\"c_bz\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_bp = slice_by_size(begin = cb5, size = szc, x = b_cmd)[name = string(\"c_bp\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_qa = slice_by_size(begin = cb7, size = szc, x = b_cmd)[name = string(\"c_qa\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_qp = slice_by_size(begin = cb8, size = szc, x = b_cmd)[name = string(\"c_qp\")];\n"];

        MilSSA B(mil);
        NSString *xc = B.rsh(SC, @"x0", "shC"), *yc = B.rsh(SC, @"y0", "shC"), *zc = B.rsh(SC, @"z0", "shC");
        NSString *dx = B.bin("sub", SNN, xc, @"x0"), *dy = B.bin("sub", SNN, yc, @"y0"), *dz = B.bin("sub", SNN, zc, @"z0");
        NSString *d2 = B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, dx, dx), B.bin("mul", SNN, dy, dy)), B.bin("mul", SNN, dz, dz));
        NSString *rsum = B.bin("add", SNN, B.rsh(SC, @"rad", "shC"), @"rad");
        NSString *ov = B.un("relu", SNN, B.bin("sub", SNN, B.bin("mul", SNN, rsum, rsum), d2));
        NSString *touch = B.clip(SNN, B.bin("mul", SNN, ov, @"c_40"), "z_lo", "o_hi");

        NSString *fx_el = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, ov, dx), "redAx"), "shW"), @"c_kcd");
        NSString *fy_el = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, ov, dy), "redAx"), "shW"), @"c_kcd");
        NSString *fz_el = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, ov, dz), "redAx"), "shW"), @"c_kcd");

        NSString *rvx = B.bin("sub", SNN, B.rsh(SC, @"vx0", "shC"), @"vx0");
        NSString *rvy = B.bin("sub", SNN, B.rsh(SC, @"vy0", "shC"), @"vy0");
        NSString *rvz = B.bin("sub", SNN, B.rsh(SC, @"vz0", "shC"), @"vz0");
        NSString *fx_dp = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, touch, rvx), "redAx"), "shW"), @"c_cdd");
        NSString *fy_dp = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, touch, rvy), "redAx"), "shW"), @"c_cdd");
        NSString *fz_dp = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SNN, touch, rvz), "redAx"), "shW"), @"c_cdd");

        NSString *limHi = B.bin("sub", S1, @"c_half", @"rad");
        NSString *limLo = B.bin("add", S1, @"c_nhalf", @"rad");
        NSString *fx_w = B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, limLo, @"x0")), B.un("relu", S1, B.bin("sub", S1, @"x0", limHi))), @"c_kwd");
        NSString *fz_w = B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, limLo, @"z0")), B.un("relu", S1, B.bin("sub", S1, @"z0", limHi))), @"c_kwd");
        NSString *pyb = B.un("relu", S1, B.bin("sub", S1, B.bin("add", S1, @"c_flr", @"rad"), @"y0"));
        NSString *pyt = B.un("relu", S1, B.bin("sub", S1, @"y0", B.bin("sub", S1, @"c_ceil", @"rad")));
        NSString *fy_w = B.bin("mul", S1, B.bin("sub", S1, pyb, pyt), @"c_kwd");

        NSString *onFlr = B.clip(S1, B.bin("mul", S1, pyb, @"c_40"), "z_lo", "o_hi");
        NSString *frMul = B.bin("sub", S1, @"c_one", B.bin("mul", S1, onFlr, @"c_fric"));
        NSString *isDyn = B.clip(S1, B.bin("mul", S1, @"invm", @"c_100"), "z_lo", "o_hi");
        NSString *gravV = B.bin("mul", S1, isDyn, B.bin("mul", "[1, 1, 1, 1]", @"c_gy", @"c_dt"));

        NSString *bdx = B.bin("sub", S1, @"x0", @"c_bx");
        NSString *bdy = B.bin("add", S1, B.bin("sub", S1, @"y0", @"c_by"), @"c_up");
        NSString *bdz = B.bin("sub", S1, @"z0", @"c_bz");
        NSString *bd2 = B.bin("add", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, bdx, bdx), B.bin("mul", S1, bdy, bdy)), B.bin("mul", S1, bdz, bdz)), @"c_b2");
        NSString *blen = B.un("sqrt", S1, B.bin("add", S1, bd2, @"c_eps"));
        NSString *bpush = B.clip(S1, B.bin("real_div", S1, B.bin("mul", S1, @"c_bp", B.bin("add", S1, @"c_b0", B.bin("mul", S1, @"c_b1", @"invm"))), bd2), "z_lo", "p_hi");
        NSString *bscale = B.bin("real_div", S1, bpush, blen);
        NSString *bvx = B.bin("mul", S1, bdx, bscale);
        NSString *bvy = B.bin("add", S1, B.bin("mul", S1, bdy, bscale), B.bin("mul", S1, bpush, @"c_bup"));
        NSString *bvz = B.bin("mul", S1, bdz, bscale);

        NSString *qsin = B.un("sin", S1, B.bin("add", S1, B.bin("mul", S1, @"x0", @"c_qfrq"), @"c_qp"));
        NSString *qcos = B.un("cos", S1, B.bin("mul", S1, @"z0", @"c_qfrq"));
        NSString *qvx = B.bin("mul", S1, qsin, @"c_qa");
        NSString *qvy = B.bin("mul", S1, B.bin("add", S1, @"c_q0", B.bin("mul", S1, B.un("abs", S1, qsin), @"c_q1")), @"c_qa");
        NSString *qvz = B.bin("mul", S1, qcos, @"c_qa");

        NSString *dvx = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, fx_el, fx_dp), fx_w), @"invm"), bvx), qvx);
        NSString *dvy = B.bin("add", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, fy_el, fy_dp), fy_w), @"invm"), gravV), bvy), qvy);
        NSString *dvz = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, B.bin("add", S1, B.bin("add", S1, fz_el, fz_dp), fz_w), @"invm"), bvz), qvz);

        NSString *vx1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"vx0", dvx), @"c_adamp"), frMul), isDyn), "v_lo", "v_hi");
        NSString *vy1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"vy0", dvy), @"c_adamp"), isDyn), "v_lo", "v_hi");
        NSString *vz1 = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("mul", S1, B.bin("add", S1, @"vz0", dvz), @"c_adamp"), frMul), isDyn), "v_lo", "v_hi");

        NSString *x1 = B.bin("add", S1, @"x0", B.bin("mul", S1, vx1, @"c_dt"));
        NSString *y1 = B.bin("add", S1, @"y0", B.bin("mul", S1, vy1, @"c_dt"));
        NSString *z1 = B.bin("add", S1, @"z0", B.bin("mul", S1, vz1, @"c_dt"));

        [mil appendFormat:@"        tensor<fp16, [1, 8, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, rad, invm))[name = string(\"out_cat\")];\n",
         N, x1, y1, z1, vx1, vy1, vz1];
        [mil appendString:@"    } -> (out);\n}\n"];

        return ane_compile_mil_with_cmd(mil.UTF8String, NULL, 0, (size_t)8 * N, 32, errBuf, errBufSize);
    }
}

ANEKernel *physics_compile_vehicles_cmd_3d(int numVehicles, float dt, float halfArena, float floorY, float gravity, float kSusp, float dSusp, float restLen, float driveForce, float latGrip, float steerRate, float kCol, char *errBuf, size_t errBufSize) {
    return compile_vehicles_3d_impl(numVehicles, dt, halfArena, floorY, gravity, kSusp, dSusp, restLen, driveForce, latGrip, steerRate, kCol, true, errBuf, errBufSize);
}

ANEKernel *physics_compile_foliage_drift_3d(
    int gridH,
    int gridW,
    const PhysicsFoliageConfig *cfg,
    const PhysicsFoliageSpec *specs,
    int numSpecs,
    char *errBuf,
    size_t errBufSize
) {
    if (!cfg || !specs || numSpecs <= 0 || gridH <= 0 || gridH > 512 || gridW <= 0 || gridW > 512 ||
        !mil_all_finite({cfg->dt, cfg->pondCx, cfg->pondCz, cfg->pondRx, cfg->pondRz,
                         cfg->waterY, cfg->waveHalfExtent, cfg->bankBaseY,
                         cfg->bridgeHalfX, cfg->bridgeHalfZ, cfg->bridgeBaseY, cfg->bridgeArchY,
                         cfg->worldHalfX, cfg->worldHalfZ, cfg->airDrag, cfg->waterDriftScale}) ||
        cfg->dt <= 0.0f || cfg->dt > 0.25f ||
        fabsf(cfg->pondCx) > 200.0f || fabsf(cfg->pondCz) > 200.0f ||
        cfg->pondRx <= 0.1f || cfg->pondRx > 100.0f || cfg->pondRz <= 0.1f || cfg->pondRz > 100.0f ||
        fabsf(cfg->waterY) > 50.0f || fabsf(cfg->bankBaseY) > 50.0f ||
        cfg->waveHalfExtent <= 0.1f || cfg->waveHalfExtent > 200.0f ||
        cfg->bridgeHalfX < 0.0f || cfg->bridgeHalfX > 100.0f ||
        cfg->bridgeHalfZ < 0.0f || cfg->bridgeHalfZ > 100.0f ||
        fabsf(cfg->bridgeBaseY) > 50.0f || fabsf(cfg->bridgeArchY) > 50.0f ||
        cfg->worldHalfX <= 1.0f || cfg->worldHalfX > 200.0f ||
        cfg->worldHalfZ <= 1.0f || cfg->worldHalfZ > 200.0f ||
        cfg->airDrag < 0.0f || cfg->airDrag > 2.0f ||
        cfg->waterDriftScale < 0.0f || cfg->waterDriftScale > 2.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid foliage drift parameters");
        return NULL;
    }
    int H = std::max(8, gridH);
    int W = mil_align32_bounded(gridW, 512);
    if (W == 0 || ((H * W) % 8) != 0) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Foliage grid dimensions out of range");
        return NULL;
    }
    for (int s = 0; s < numSpecs; s++) {
        const PhysicsFoliageSpec &sp = specs[s];
        if (!mil_all_finite({sp.spawnX, sp.spawnY, sp.spawnZ, sp.fallSpeed, sp.flutterAmp,
                             sp.flutterFreq, sp.windDrag, sp.phase, sp.settleLifetime, sp.liftThreshold})) {
            if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Non-finite foliage particle spec");
            return NULL;
        }
    }
    size_t N = (size_t)H * (size_t)W;
    int bankSize = (int)(N / 8);
    const bool hasBridge = (cfg->bridgeHalfX > 0.05f && cfg->bridgeHalfZ > 0.05f);
    const float spawnLo = cfg->waterY + 0.2f;
    const float spawnHi = std::max(cfg->waterY + 9.2f,
                                   (hasBridge ? (cfg->bridgeBaseY + std::max(0.0f, cfg->bridgeArchY)) : cfg->bankBaseY) + 6.0f);
    const float ceilY = spawnHi + 0.5f;
    const float twoPi = 6.28318530717958647692f;

    std::vector<float> wSx(N), wSy(N), wSz(N), wVfall(N), wFamp(N), wFfrq(N), wWdrag(N), wPhase(N), wInvLife(N), wLift(N);
    for (size_t i = 0; i < N; i++) {
        const PhysicsFoliageSpec &sp = specs[i % (size_t)numSpecs];
        wSx[i] = std::clamp(sp.spawnX, -cfg->worldHalfX + 0.2f, cfg->worldHalfX - 0.2f);
        wSy[i] = std::clamp(sp.spawnY, spawnLo, spawnHi);
        wSz[i] = std::clamp(sp.spawnZ, -cfg->worldHalfZ + 0.2f, cfg->worldHalfZ - 0.2f);
        wVfall[i] = std::clamp(sp.fallSpeed, 0.08f, 2.0f);
        wFamp[i] = std::clamp(sp.flutterAmp, 0.0f, 1.5f);
        wFfrq[i] = std::clamp(sp.flutterFreq, 0.25f, 4.0f);
        wWdrag[i] = std::clamp(sp.windDrag, 0.05f, 2.0f);
        float ph = fmodf(sp.phase, twoPi);
        if (ph < 0.0f) ph += twoPi;
        wPhase[i] = ph;
        wInvLife[i] = 1.0f / std::max(1.0f, sp.settleLifetime);
        wLift[i] = std::clamp(sp.liftThreshold, 0.2f, 64.0f);
    }

    @autoreleasepool {
        std::vector<std::vector<float>> chunks = {
            wSx, wSy, wSz, wVfall, wFamp, wFfrq, wWdrag, wPhase, wInvLife, wLift
        };
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/foliage3d.bin", blob, blobBytes};

        char S1[48], SB[48];
        snprintf(S1, sizeof(S1), "[1, 1, %d, %d]", H, W);
        snprintf(SB, sizeof(SB), "[1, 8, 1, %d]", bankSize);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 8, %d, %d]> a_state, tensor<fp16, [1, 1, 1, 32]> b_cmd) {\n", H, W];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        int32 ax3 = const()[name = string(\"ax3\"), val = int32(3)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        tensor<int32, [1]> redAx = const()[name = string(\"redAx\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", H, W];
        [mil appendString:@"        tensor<int32, [4]> szc = const()[name = string(\"szc\"), val = tensor<int32, [4]>([1, 1, 1, 1])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shBank = const()[name = string(\"shBank\"), val = tensor<int32, [4]>([1, 8, 1, %d])];\n", bankSize];
        [mil appendString:@"        tensor<int32, [4]> shAux = const()[name = string(\"shAux\"), val = tensor<int32, [4]>([1, 1, 1, 32])];\n"];
        for (int c = 0; c < 8; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];
        const int cmdIdx[] = {1, 7, 8, 12, 13, 14};
        for (int ci : cmdIdx)
            [mil appendFormat:@"        tensor<int32, [4]> cb%d = const()[name = string(\"cb%d\"), val = tensor<int32, [4]>([0, 0, 0, %d])];\n", ci, ci, ci];

        const char *wNames[10] = {"w_sx","w_sy","w_sz","w_vfall","w_famp","w_ffrq","w_wdrag","w_phase","w_invlife","w_lift"};
        for (int w = 0; w < 10; w++) {
            [mil appendFormat:@"        tensor<fp16, %s> %s = const()[name = string(\"%s\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/foliage3d.bin\"), offset = uint64(%llu)))];\n",
             S1, wNames[w], wNames[w], S1, (unsigned long long)offsets[w]];
        }

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_zero", 0.0f); addC("c_one", 1.0f); addC("c_neg1", -1.0f); addC("c_half", 0.5f);
        addC("c_dt", cfg->dt);
        addC("c_drag", std::clamp(cfg->airDrag, 0.02f, 0.65f));
        addC("c_wdrift", std::clamp(cfg->waterDriftScale, 0.0f, 0.5f));
        addC("c_pcx", cfg->pondCx); addC("c_pcz", cfg->pondCz);
        addC("c_iprx", 1.0f / cfg->pondRx); addC("c_iprz", 1.0f / cfg->pondRz);
        addC("c_iwav", 1.0f / cfg->waveHalfExtent);
        addC("c_wy", cfg->waterY);
        addC("c_bank_y", cfg->bankBaseY);
        addC("c_has_br", hasBridge ? 1.0f : 0.0f);
        addC("c_br_hx", std::max(0.1f, cfg->bridgeHalfX));
        addC("c_br_hz", std::max(0.1f, cfg->bridgeHalfZ));
        addC("c_br_ihx", 1.0f / std::max(0.1f, cfg->bridgeHalfX));
        addC("c_br_by", cfg->bridgeBaseY);
        addC("c_br_ay", cfg->bridgeArchY);
        addC("c_br_clear", 0.35f);
        addC("c_pi2", 1.5707963f);
        addC("c_whx", cfg->worldHalfX);
        addC("c_whz", cfg->worldHalfZ);
        addC("c_ceil_y", ceilY);
        addC("c_eps", 0.0005f);
        addC("c_002", 0.002f); addC("c_006", 0.006f); addC("c_016", 0.016f); addC("c_018", 0.018f);
        addC("c_lift_dy", 0.095f); addC("c_wrelax", 0.10f); addC("c_022", 0.22f); addC("c_lift_vy", 0.40f);
        addC("c_028", 0.028f); addC("c_034", 0.034f); addC("c_030", 0.30f); addC("c_gmid", 0.675f);
        addC("c_gamp", 0.325f); addC("c_055b", 0.55f); addC("c_075", 0.75f); addC("c_080", 0.80f);
        addC("c_082", 0.82f); addC("c_0975", 0.975f); addC("c_096", 0.96f); addC("c_095", 0.95f);
        addC("c_0995", 0.995f); addC("c_15", 15.0f);
        addC("c_gx", 0.26f); addC("c_gz", -0.21f); addC("c_gt", 0.75f); addC("c_gp", 0.30f);
        addC("c_sx", 0.16f); addC("c_sz", 0.14f); addC("c_s87", 0.87f); addC("c_s70", 0.70f);
        addC("c_s131", 1.31f); addC("c_009", 0.09f); addC("c_015", 0.15f);
        addC("c_wfreq", 0.50f);
        addC("c_hx1", 0.31f); addC("c_hz1", 0.13f); addC("c_ha1", 0.19f);
        addC("c_hz2", 0.61f); addC("c_hx2", -0.09f); addC("c_ha2", 0.17f);
        addC("c_n11", -0.11f); addC("c_3", 3.0f); addC("c_8", 8.0f); addC("c_025", 0.25f);
        addC("c_001", 0.01f);

        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 dt_hi = const()[name = string(\"dt_hi\"), val = fp16(2.0)];\n"];
        [mil appendString:@"        fp16 a_hi = const()[name = string(\"a_hi\"), val = fp16(0.5)];\n"];
        [mil appendString:@"        fp16 m1_lo = const()[name = string(\"m1_lo\"), val = fp16(-1.0)];\n"];
        [mil appendString:@"        fp16 g_hi = const()[name = string(\"g_hi\"), val = fp16(2.5)];\n"];
        [mil appendString:@"        fp16 vx_lo = const()[name = string(\"vx_lo\"), val = fp16(-3.4)];\n"];
        [mil appendString:@"        fp16 vx_hi = const()[name = string(\"vx_hi\"), val = fp16(3.4)];\n"];
        [mil appendString:@"        fp16 vy_lo = const()[name = string(\"vy_lo\"), val = fp16(-1.2)];\n"];
        [mil appendString:@"        fp16 vy_hi = const()[name = string(\"vy_hi\"), val = fp16(0.45)];\n"];
        [mil appendString:@"        fp16 u_lo = const()[name = string(\"u_lo\"), val = fp16(-0.94)];\n"];
        [mil appendString:@"        fp16 u_hi = const()[name = string(\"u_hi\"), val = fp16(0.94)];\n"];
        [mil appendString:@"        fp16 tm_lo = const()[name = string(\"tm_lo\"), val = fp16(-4096.0)];\n"];
        [mil appendString:@"        fp16 tm_hi = const()[name = string(\"tm_hi\"), val = fp16(4096.0)];\n"];
        [mil appendString:@"        fp16 r_lo = const()[name = string(\"r_lo\"), val = fp16(-64.0)];\n"];
        [mil appendString:@"        fp16 r_hi = const()[name = string(\"r_hi\"), val = fp16(64.0)];\n"];

        const char *cNames[8] = {"px0","py0","pz0","vx0","vy0","vz0","set0","sflg0"};
        for (int c = 0; c < 8; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = a_state)[name = string(\"s_%s\")];\n", S1, cNames[c], c, cNames[c]];

        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_dts_raw = slice_by_size(begin = cb1, size = szc, x = b_cmd)[name = string(\"c_dts_raw\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_gamp_raw = slice_by_size(begin = cb7, size = szc, x = b_cmd)[name = string(\"c_gamp_raw\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_time_raw = slice_by_size(begin = cb8, size = szc, x = b_cmd)[name = string(\"c_time_raw\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_wx_raw = slice_by_size(begin = cb12, size = szc, x = b_cmd)[name = string(\"c_wx_raw\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_wy_raw = slice_by_size(begin = cb13, size = szc, x = b_cmd)[name = string(\"c_wy_raw\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_wz_raw = slice_by_size(begin = cb14, size = szc, x = b_cmd)[name = string(\"c_wz_raw\")];\n"];

        MilSSA B(mil);
        NSString *zeroS1 = B.bin("mul", S1, @"w_sx", @"c_zero");
        NSString *oneS1 = B.bin("add", S1, zeroS1, @"c_one");
        NSString *halfS1 = B.bin("add", S1, zeroS1, @"c_half");
        NSString *liftVyS1 = B.bin("add", S1, zeroS1, @"c_lift_vy");
        NSString *c006S1 = B.bin("add", S1, zeroS1, @"c_006");
        auto maskF = [&](NSString *cond) -> NSString * {
            return B.sel(S1, oneS1, zeroS1, cond);
        };
        auto selF = [&](NSString *a, NSString *b, NSString *m) -> NSString * {
            return B.sel(S1, b, a, B.cmp("greater", S1, m, @"c_half"));
        };
        auto lerpF = [&](NSString *a, NSString *b, NSString *t) -> NSString * {
            NSString *om = B.one_minus(S1, t, @"c_neg1", @"c_one");
            return B.bin("add", S1, B.bin("mul", S1, om, a), B.bin("mul", S1, b, t));
        };

        NSString *dtScale = B.clip_cmd(S1, zeroS1, @"c_dts_raw", "z_lo", "dt_hi");
        NSString *dtEff = B.bin("mul", S1, dtScale, @"c_dt");
        NSString *alpha = B.clip(S1, B.bin("mul", S1, dtScale, @"c_drag"), "z_lo", "a_hi");
        NSString *gAmp = B.clip_cmd(S1, zeroS1, @"c_gamp_raw", "z_lo", "g_hi");
        NSString *cTime = B.clip_cmd(S1, zeroS1, @"c_time_raw", "tm_lo", "tm_hi");
        NSString *wxCmd = B.clip_cmd(S1, zeroS1, @"c_wx_raw", "vx_lo", "vx_hi");
        NSString *wyCmd = B.clip_cmd(S1, zeroS1, @"c_wy_raw", "vy_lo", "vy_hi");
        NSString *wzCmd = B.clip_cmd(S1, zeroS1, @"c_wz_raw", "vx_lo", "vx_hi");
        NSString *isRunning = maskF(B.cmp("greater", S1, dtScale, @"c_001"));
        NSString *watRelax = B.clip(S1, B.bin("mul", S1, B.bin("mul", S1, dtScale, @"c_wrelax"), isRunning), "z_lo", "a_hi");

        NSString *gPh = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, @"px0", @"c_gx"), B.bin("mul", S1, @"pz0", @"c_gz")),
                              B.bin("add", S1, B.bin("mul", S1, cTime, @"c_gt"), B.bin("mul", S1, @"w_phase", @"c_gp")));
        NSString *gWave = B.bin("add", S1, B.bin("mul", S1, B.un("sin", S1, gPh), @"c_gamp"), @"c_gmid");
        NSString *gLocal = B.bin("mul", S1, B.bin("mul", S1, gWave, @"w_wdrag"), gAmp);

        NSString *swAng = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, @"w_ffrq", cTime), @"w_phase"),
                                B.bin("add", S1, B.bin("mul", S1, @"px0", @"c_sx"), B.bin("mul", S1, @"pz0", @"c_sz")));
        NSString *swBoost = B.bin("add", S1, B.bin("mul", S1, gAmp, @"c_055b"), @"c_one");
        NSString *fAmpEff = B.bin("mul", S1, @"w_famp", swBoost);
        NSString *wdGW = B.bin("mul", S1, gWave, @"w_wdrag");

        NSString *twx = B.clip(S1, B.bin("add", S1, B.bin("mul", S1, wdGW, wxCmd), B.bin("mul", S1, fAmpEff, B.un("sin", S1, swAng))), "vx_lo", "vx_hi");
        NSString *twz = B.clip(S1, B.bin("add", S1, B.bin("mul", S1, wdGW, wzCmd), B.bin("mul", S1, fAmpEff, B.un("cos", S1, B.bin("add", S1, B.bin("mul", S1, swAng, @"c_s87"), @"c_s70")))), "vx_lo", "vx_hi");
        NSString *vyFlut = B.bin("mul", S1, B.bin("mul", S1, @"w_famp", B.bin("add", S1, B.bin("mul", S1, gAmp, @"c_015"), @"c_009")), B.un("sin", S1, B.bin("mul", S1, swAng, @"c_s131")));
        NSString *vyGustLift = B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, gLocal, @"c_075")), @"c_030");
        NSString *twy = B.clip(S1, B.bin("add", S1, B.bin("add", S1, B.bin("sub", S1, vyFlut, @"w_vfall"), B.bin("mul", S1, wdGW, wyCmd)), vyGustLift), "vy_lo", "vy_hi");

        NSString *fSet0 = maskF(B.cmp("greater", S1, @"set0", @"c_002"));
        NSString *fWat0 = B.bin("mul", S1, fSet0, maskF(B.cmp("greater", S1, @"sflg0", @"c_075")));
        NSString *fLand0 = B.bin("mul", S1, fSet0, B.one_minus(S1, fWat0, @"c_neg1", @"c_one"));

        NSString *fCanLift = B.bin("mul", S1, B.bin("mul", S1, fLand0, maskF(B.cmp("less", S1, @"set0", @"c_082"))),
                                   B.bin("mul", S1, maskF(B.cmp("greater", S1, gLocal, @"w_lift")), isRunning));

        NSString *vxAir = B.bin("add", S1, @"vx0", B.bin("mul", S1, B.bin("sub", S1, twx, @"vx0"), alpha));
        NSString *vyAir = B.bin("add", S1, @"vy0", B.bin("mul", S1, B.bin("sub", S1, twy, @"vy0"), alpha));
        NSString *vzAir = B.bin("add", S1, @"vz0", B.bin("mul", S1, B.bin("sub", S1, twz, @"vz0"), alpha));

        NSString *rx0 = B.clip(S1, B.bin("mul", S1, B.bin("sub", S1, @"px0", @"c_pcx"), @"c_iprx"), "r_lo", "r_hi");
        NSString *rz0 = B.clip(S1, B.bin("mul", S1, B.bin("sub", S1, @"pz0", @"c_pcz"), @"c_iprz"), "r_lo", "r_hi");
        NSString *r0 = B.un("sqrt", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, rx0, rx0), B.bin("mul", S1, rz0, rz0)), @"c_eps"));
        NSString *shoreKeep = B.clip(S1, B.bin("mul", S1, B.un("relu", S1, B.bin("add", S1, B.negate(S1, r0, @"c_neg1"), @"c_095")), @"c_15"), "z_lo", "o_hi");
        NSString *wAng = B.bin("add", S1, B.bin("mul", S1, cTime, @"c_wfreq"), @"w_phase");
        NSString *wSrfX = B.bin("mul", S1, B.bin("add", S1, B.bin("mul", S1, wxCmd, @"c_wdrift"), B.bin("mul", S1, B.un("sin", S1, wAng), @"c_028")), shoreKeep);
        NSString *wSrfZ = B.bin("mul", S1, B.bin("add", S1, B.bin("mul", S1, wzCmd, @"c_wdrift"), B.bin("mul", S1, B.un("cos", S1, wAng), @"c_034")), shoreKeep);
        NSString *vxWat = B.bin("add", S1, @"vx0", B.bin("mul", S1, B.bin("sub", S1, wSrfX, @"vx0"), watRelax));
        NSString *vzWat = B.bin("add", S1, @"vz0", B.bin("mul", S1, B.bin("sub", S1, wSrfZ, @"vz0"), watRelax));

        NSString *vx1 = selF(vxAir, vxWat, fWat0);
        NSString *vy1 = selF(vyAir, zeroS1, fWat0);
        NSString *vz1 = selF(vzAir, vzWat, fWat0);
        vx1 = selF(vx1, zeroS1, fLand0);
        vy1 = selF(vy1, zeroS1, fLand0);
        vz1 = selF(vz1, zeroS1, fLand0);
        vx1 = selF(vx1, B.bin("mul", S1, twx, @"c_075"), fCanLift);
        vy1 = selF(vy1, liftVyS1, fCanLift);
        vz1 = selF(vz1, B.bin("mul", S1, twz, @"c_075"), fCanLift);

        NSString *px1 = B.bin("add", S1, @"px0", B.bin("mul", S1, vx1, dtEff));
        NSString *pyStep = B.bin("add", S1, @"py0", B.bin("mul", S1, vy1, dtEff));
        NSString *py1 = selF(pyStep, B.bin("add", S1, @"py0", @"c_lift_dy"), fCanLift);
        NSString *pz1 = B.bin("add", S1, @"pz0", B.bin("mul", S1, vz1, dtEff));
        NSString *notLift = B.one_minus(S1, fCanLift, @"c_neg1", @"c_one");
        NSString *set1 = B.bin("mul", S1, @"set0", notLift);
        NSString *fSet1 = B.bin("mul", S1, fSet0, notLift);

        NSString *rx1 = B.clip(S1, B.bin("mul", S1, B.bin("sub", S1, px1, @"c_pcx"), @"c_iprx"), "r_lo", "r_hi");
        NSString *rz1 = B.clip(S1, B.bin("mul", S1, B.bin("sub", S1, pz1, @"c_pcz"), @"c_iprz"), "r_lo", "r_hi");
        NSString *r1 = B.un("sqrt", S1, B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, rx1, rx1), B.bin("mul", S1, rz1, rz1)), @"c_eps"));
        NSString *fInPond = maskF(B.cmp("less", S1, r1, @"c_0975"));
        NSString *bank = B.clip(S1, B.bin("mul", S1, B.bin("sub", S1, r1, @"c_096"), @"c_3"), "z_lo", "o_hi");
        NSString *h1 = B.bin("mul", S1, B.un("sin", S1, B.bin("add", S1, B.bin("mul", S1, px1, @"c_hx1"), B.bin("mul", S1, pz1, @"c_hz1"))), @"c_ha1");
        NSString *h2 = B.bin("mul", S1, B.un("cos", S1, B.bin("add", S1, B.bin("mul", S1, pz1, @"c_hz2"), B.bin("mul", S1, px1, @"c_hx2"))), @"c_ha2");
        NSString *hills = B.bin("add", S1, h1, h2);
        NSString *rise = B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, B.negate(S1, pz1, @"c_neg1"), @"c_8")), @"c_025");
        NSString *gndRaw = B.bin("add", S1, lerpF(@"c_n11", B.bin("add", S1, hills, @"c_bank_y"), bank), rise);
        NSString *gndY = B.bin("maximum", S1, gndRaw, @"c_wy");

        NSString *brArg = B.bin("mul", S1, B.clip(S1, B.bin("mul", S1, px1, @"c_br_ihx"), "m1_lo", "o_hi"), @"c_pi2");
        NSString *brY = B.bin("add", S1, B.bin("mul", S1, B.un("cos", S1, brArg), @"c_br_ay"), @"c_br_by");
        NSString *notWat0 = B.one_minus(S1, fWat0, @"c_neg1", @"c_one");
        NSString *aboveBr = maskF(B.cmp("greater_equal", S1, @"py0", B.bin("sub", S1, brY, @"c_br_clear")));
        NSString *fOnBr = B.bin("mul", S1, B.bin("mul", S1, B.bin("mul", S1, notWat0, aboveBr), @"c_has_br"),
                                B.bin("mul", S1, maskF(B.cmp("less", S1, B.un("abs", S1, px1), @"c_br_hx")),
                                      maskF(B.cmp("less", S1, B.un("abs", S1, pz1), @"c_br_hz"))));
        NSString *surfY = selF(gndY, brY, fOnBr);
        NSString *fOverWater = B.bin("mul", S1, fInPond, B.one_minus(S1, fOnBr, @"c_neg1", @"c_one"));

        NSString *fAirNow = B.one_minus(S1, fSet1, @"c_neg1", @"c_one");
        NSString *fHitY = maskF(B.cmp("less", S1, py1, B.bin("add", S1, surfY, @"c_018")));
        NSString *fJustLanded = B.bin("mul", S1, B.bin("mul", S1, fAirNow, fHitY), isRunning);
        NSString *fSetNow = B.clip(S1, B.bin("add", S1, fSet1, fJustLanded), "z_lo", "o_hi");

        NSString *py2 = selF(py1, B.bin("add", S1, surfY, @"c_016"), fSetNow);
        NSString *vxLand = B.bin("mul", S1, B.bin("mul", S1, vx1, @"c_022"), fOverWater);
        NSString *vzLand = B.bin("mul", S1, B.bin("mul", S1, vz1, @"c_022"), fOverWater);
        NSString *vx2 = selF(vx1, vxLand, fJustLanded);
        NSString *vy2 = selF(vy1, zeroS1, fSetNow);
        NSString *vz2 = selF(vz1, vzLand, fJustLanded);

        NSString *setAdv = B.bin("add", S1, set1, B.bin("mul", S1, @"w_invlife", dtEff));
        NSString *set2 = selF(B.bin("mul", S1, setAdv, fSet1), c006S1, fJustLanded);
        NSString *sflgVal = selF(halfS1, oneS1, fOverWater);
        NSString *sflg2 = B.bin("mul", S1, sflgVal, fSetNow);

        NSString *fOobX = maskF(B.cmp("greater", S1, B.un("abs", S1, px1), @"c_whx"));
        NSString *fOobZ = maskF(B.cmp("greater", S1, B.un("abs", S1, pz1), @"c_whz"));
        NSString *fOobY = maskF(B.cmp("greater", S1, py2, @"c_ceil_y"));
        NSString *fExp = maskF(B.cmp("greater", S1, set2, @"c_0995"));
        NSString *fRespawn = B.clip(S1, B.bin("add", S1, B.bin("add", S1, fExp, fOobX), B.bin("add", S1, fOobZ, fOobY)), "z_lo", "o_hi");
        NSString *notRespawn = B.one_minus(S1, fRespawn, @"c_neg1", @"c_one");

        NSString *pxOut = selF(px1, @"w_sx", fRespawn);
        NSString *pyOut = selF(py2, @"w_sy", fRespawn);
        NSString *pzOut = selF(pz1, @"w_sz", fRespawn);
        NSString *vxOut = selF(vx2, B.bin("mul", S1, wxCmd, @"c_030"), fRespawn);
        NSString *vyOut = selF(vy2, B.negate(S1, B.bin("mul", S1, @"w_vfall", @"c_080"), @"c_neg1"), fRespawn);
        NSString *vzOut = selF(vz2, B.bin("mul", S1, wzCmd, @"c_030"), fRespawn);
        NSString *setOut = B.bin("mul", S1, set2, notRespawn);
        NSString *sflgOut = B.bin("mul", S1, sflg2, notRespawn);

        [mil appendFormat:@"        tensor<fp16, [1, 8, %d, %d]> a_out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, %@, %@))[name = string(\"a_out\")];\n",
         H, W, pxOut, pyOut, pzOut, vxOut, vyOut, vzOut, setOut, sflgOut];

        NSString *fTouch = B.bin("mul", S1, B.bin("mul", S1, fJustLanded, fOverWater),
                                 B.bin("mul", S1, notRespawn, isRunning));
        NSString *ux = B.clip(S1, B.bin("mul", S1, B.bin("sub", S1, px1, @"c_pcx"), @"c_iwav"), "u_lo", "u_hi");
        NSString *uz = B.clip(S1, B.bin("mul", S1, B.bin("sub", S1, pz1, @"c_pcz"), @"c_iwav"), "u_lo", "u_hi");
        NSString *hitB = B.rsh(SB, fTouch, "shBank");
        NSString *uxB = B.rsh(SB, B.bin("mul", S1, ux, fTouch), "shBank");
        NSString *uzB = B.rsh(SB, B.bin("mul", S1, uz, fTouch), "shBank");

        NSString *wSum = B.rsum("[1, 8, 1, 1]", hitB, "redAx");
        NSString *invW = B.scalar_div("[1, 8, 1, 1]", @"c_one", B.bin("add", "[1, 8, 1, 1]", wSum, @"c_eps"), @"c_zero");
        NSString *rxB = B.bin("mul", "[1, 8, 1, 1]", B.rsum("[1, 8, 1, 1]", uxB, "redAx"), invW);
        NSString *rzB = B.bin("mul", "[1, 8, 1, 1]", B.rsum("[1, 8, 1, 1]", uzB, "redAx"), invW);
        NSString *ampB = B.clip("[1, 8, 1, 1]", wSum, "z_lo", "o_hi");
        NSString *padB = B.bin("mul", "[1, 8, 1, 1]", ampB, @"c_zero");

        [mil appendFormat:@"        tensor<fp16, [1, 8, 1, 4]> aux_cat = concat(axis = ax3, interleave = fls, values = (%@, %@, %@, %@))[name = string(\"aux_cat\")];\n",
         rxB, rzB, ampB, padB];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 32]> b_aux = reshape(shape = shAux, x = aux_cat)[name = string(\"b_aux\")];\n"];
        [mil appendString:@"    } -> (a_out, b_aux);\n}\n"];

        ANEKernel *k = ane_compile_mil_ex(mil.UTF8String, &wb, 1, (size_t)8 * N, 32, 0, 32, errBuf, errBufSize);
        free(blob);
        return k;
    }
}

