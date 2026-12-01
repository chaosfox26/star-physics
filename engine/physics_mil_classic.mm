#import "physics_mil_common.h"

ANEKernel *physics_compile_wave_tank(int S, int substeps, float damping, float c2, char *errBuf, size_t errBufSize) {
    if (S <= 0 || S > 2048 || !mil_all_finite({damping, c2})) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid wave tank parameters");
        return NULL;
    }
    substeps = std::max(1, std::min(64, substeps));
    @autoreleasepool {
        float w[2 * 2 * 3 * 3] = {0};
        auto setW = [&](int co, int ci, int y, int x, float v) {
            w[((co * 2 + ci) * 3 + y) * 3 + x] = v;
        };
        float card = c2 * 0.80f * damping;
        float diag = c2 * 0.20f * damping;
        setW(0, 0, 0, 1, card); setW(0, 0, 2, 1, card);
        setW(0, 0, 1, 0, card); setW(0, 0, 1, 2, card);
        setW(0, 0, 0, 0, diag); setW(0, 0, 0, 2, diag);
        setW(0, 0, 2, 0, diag); setW(0, 0, 2, 2, diag);
        setW(0, 0, 1, 1, (2.0f - 4.0f * (c2 * 0.80f) - 4.0f * (c2 * 0.20f)) * damping);
        setW(0, 1, 1, 1, -1.0f * damping);
        setW(1, 0, 1, 1, 1.0f);

        size_t blobSize = 0;
        uint8_t *blob = mil_make_blob_checked(w, 36, &blobSize, errBuf, errBufSize);
        if (!blob) return NULL;

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 3, %d, %d]> x) {\n", S, S];
        [mil appendString:@"        string pt = const()[name = string(\"pt\"), val = string(\"same\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        tensor<int32, [4]> b_uv = const()[name = string(\"b_uv\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> s_uv = const()[name = string(\"s_uv\"), val = tensor<int32, [4]>([1, 2, %d, %d])];\n", S, S];
        [mil appendString:@"        tensor<int32, [4]> b_m = const()[name = string(\"b_m\"), val = tensor<int32, [4]>([0, 2, 0, 0])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> s_m = const()[name = string(\"s_m\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S, S];
        [mil appendString:@"        tensor<fp16, [2, 2, 3, 3]> W = const()[name = string(\"W\"), val = tensor<fp16, [2, 2, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/wave.bin\"), offset = uint64(64)))];\n"];
        [mil appendString:@"        fp16 c_hi = const()[name = string(\"c_hi\"), val = fp16(3.5)];\n"];
        [mil appendString:@"        fp16 c_lo = const()[name = string(\"c_lo\"), val = fp16(-3.5)];\n"];

        [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> uv0 = slice_by_size(begin = b_uv, size = s_uv, x = x)[name = string(\"sl_uv\")];\n", S, S];
        [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> mask = slice_by_size(begin = b_m, size = s_m, x = x)[name = string(\"sl_m\")];\n", S, S];
        [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> mask2 = concat(axis = ax1, interleave = fls, values = (mask, mask))[name = string(\"m2\")];\n", S, S];

        for (int i = 0; i < substeps; i++) {
            NSString *inp = (i == 0) ? @"uv0" : [NSString stringWithFormat:@"uvm_%d", i - 1];
            [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> uv_c_%d = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W, x = %@)[name = string(\"wconv_%d\")];\n", S, S, i, inp, i];
            [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> uv_cl_%d = clip(alpha = c_lo, beta = c_hi, x = uv_c_%d)[name = string(\"wclip_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> uvm_%d = mul(x = uv_cl_%d, y = mask2)[name = string(\"wmask_%d\")];\n", S, S, i, i, i];
        }
        [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (uvm_%d, mask))[name = string(\"out_cat\")];\n", S, S, substeps - 1];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEWeightBlob wb = {"@model_path/weights/wave.bin", blob, blobSize};
        ANEKernel *k = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)3 * S * S, errBuf, errBufSize);
        free(blob);
        return k;
    }
}

ANEKernel *physics_compile_wave_cmd_2d(int size, int substeps, float damping, float c2, char *errBuf, size_t errBufSize) {
    if (size <= 0 || !mil_all_finite({damping, c2})) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid command wave parameters");
        return NULL;
    }
    int S = mil_align32_bounded(size, 1024);
    if (S == 0) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Command wave grid size out of range");
        return NULL;
    }
    int steps = std::max(1, std::min(16, substeps));
    @autoreleasepool {
        std::vector<float> wWave(2 * 2 * 3 * 3, 0.0f);
        auto setW = [&](int co, int ci, int y, int x, float v) {
            wWave[((co * 2 + ci) * 3 + y) * 3 + x] = v;
        };
        float card = c2 * 0.80f * damping;
        float diag = c2 * 0.20f * damping;
        setW(0, 0, 0, 1, card); setW(0, 0, 2, 1, card);
        setW(0, 0, 1, 0, card); setW(0, 0, 1, 2, card);
        setW(0, 0, 0, 0, diag); setW(0, 0, 0, 2, diag);
        setW(0, 0, 2, 0, diag); setW(0, 0, 2, 2, diag);
        setW(0, 0, 1, 1, (2.0f - 4.0f * (c2 * 0.80f) - 4.0f * (c2 * 0.20f)) * damping);
        setW(0, 1, 1, 1, -1.0f * damping);
        setW(1, 0, 1, 1, 1.0f);

        std::vector<float> wGrad(2 * 9, 0.0f);
        const float sxk[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
        const float syk[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};
        for (int i = 0; i < 9; i++) {
            wGrad[i] = sxk[i] * 0.125f;
            wGrad[9 + i] = syk[i] * 0.125f;
        }

        size_t plane = (size_t)S * (size_t)S;
        std::vector<float> gxy(2 * plane, 0.0f);
        for (int y = 0; y < S; y++) {
            float ny = -1.0f + 2.0f * ((float)y + 0.5f) / (float)S;
            for (int x = 0; x < S; x++) {
                float nx = -1.0f + 2.0f * ((float)x + 0.5f) / (float)S;
                size_t cell = (size_t)y * (size_t)S + (size_t)x;
                gxy[cell] = nx;
                gxy[plane + cell] = ny;
            }
        }
        std::vector<float> zBias(2, 0.0f);

        std::vector<std::vector<float>> chunks = {wWave, wGrad, gxy, zBias};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/wave_cmd.bin", blob, blobBytes};

        char S1[40], S2[40];
        snprintf(S1, sizeof(S1), "[1, 1, %d, %d]", S, S);
        snprintf(S2, sizeof(S2), "[1, 2, %d, %d]", S, S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 5, %d, %d]> a_state, tensor<fp16, [1, 1, 1, 32]> b_cmd) {\n", S, S];
        [mil appendString:@"        string pt = const()[name = string(\"pt\"), val = string(\"same\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        tensor<int32, [4]> b_u0 = const()[name = string(\"b_u0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b_u1 = const()[name = string(\"b_u1\"), val = tensor<int32, [4]>([0, 1, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b_m = const()[name = string(\"b_m\"), val = tensor<int32, [4]>([0, 2, 0, 0])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> s_1 = const()[name = string(\"s_1\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S, S];
        [mil appendString:@"        tensor<int32, [4]> szc = const()[name = string(\"szc\"), val = tensor<int32, [4]>([1, 1, 1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> cb2 = const()[name = string(\"cb2\"), val = tensor<int32, [4]>([0, 0, 0, 2])];\n"];
        [mil appendString:@"        tensor<int32, [4]> cb3 = const()[name = string(\"cb3\"), val = tensor<int32, [4]>([0, 0, 0, 3])];\n"];
        [mil appendString:@"        tensor<int32, [4]> cb5 = const()[name = string(\"cb5\"), val = tensor<int32, [4]>([0, 0, 0, 5])];\n"];
        [mil appendString:@"        tensor<int32, [4]> cb6 = const()[name = string(\"cb6\"), val = tensor<int32, [4]>([0, 0, 0, 6])];\n"];
        [mil appendString:@"        tensor<int32, [4]> cb12 = const()[name = string(\"cb12\"), val = tensor<int32, [4]>([0, 0, 0, 12])];\n"];
        [mil appendString:@"        tensor<int32, [4]> cb13 = const()[name = string(\"cb13\"), val = tensor<int32, [4]>([0, 0, 0, 13])];\n"];
        [mil appendString:@"        tensor<int32, [4]> cb14 = const()[name = string(\"cb14\"), val = tensor<int32, [4]>([0, 0, 0, 14])];\n"];
        [mil appendFormat:@"        tensor<fp16, [2, 2, 3, 3]> W = const()[name = string(\"W\"), val = tensor<fp16, [2, 2, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/wave_cmd.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[0]];
        [mil appendFormat:@"        tensor<fp16, [2, 1, 3, 3]> Wg = const()[name = string(\"Wg\"), val = tensor<fp16, [2, 1, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/wave_cmd.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[1]];
        [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> gxy = const()[name = string(\"gxy\"), val = tensor<fp16, [1, 2, %d, %d]>(BLOBFILE(path = string(\"@model_path/weights/wave_cmd.bin\"), offset = uint64(%llu)))];\n", S, S, S, S, (unsigned long long)offsets[2]];
        [mil appendFormat:@"        tensor<fp16, [2]> zB = const()[name = string(\"zB\"), val = tensor<fp16, [2]>(BLOBFILE(path = string(\"@model_path/weights/wave_cmd.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[3]];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_one = const()[name = string(\"c_one\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[1.0]]]])];\n"];
        [mil appendString:@"        fp16 c_hi = const()[name = string(\"c_hi\"), val = fp16(3.5)];\n"];
        [mil appendString:@"        fp16 c_lo = const()[name = string(\"c_lo\"), val = fp16(-3.5)];\n"];
        [mil appendString:@"        fp16 p_hi = const()[name = string(\"p_hi\"), val = fp16(1.5)];\n"];
        [mil appendString:@"        fp16 p_lo = const()[name = string(\"p_lo\"), val = fp16(-1.5)];\n"];
        [mil appendString:@"        fp16 r_lo = const()[name = string(\"r_lo\"), val = fp16(0.03)];\n"];
        [mil appendString:@"        fp16 r_hi = const()[name = string(\"r_hi\"), val = fp16(0.50)];\n"];

        [mil appendFormat:@"        tensor<fp16, %s> u0 = slice_by_size(begin = b_u0, size = s_1, x = a_state)[name = string(\"sl_u0\")];\n", S1];
        [mil appendFormat:@"        tensor<fp16, %s> u1 = slice_by_size(begin = b_u1, size = s_1, x = a_state)[name = string(\"sl_u1\")];\n", S1];
        [mil appendFormat:@"        tensor<fp16, %s> mask = slice_by_size(begin = b_m, size = s_1, x = a_state)[name = string(\"sl_m\")];\n", S1];
        [mil appendFormat:@"        tensor<fp16, %s> mask2 = concat(axis = ax1, interleave = fls, values = (mask, mask))[name = string(\"m2\")];\n", S2];
        [mil appendFormat:@"        tensor<fp16, %s> gx = slice_by_size(begin = b_u0, size = s_1, x = gxy)[name = string(\"gx\")];\n", S1];
        [mil appendFormat:@"        tensor<fp16, %s> gy = slice_by_size(begin = b_u1, size = s_1, x = gxy)[name = string(\"gy\")];\n", S1];

        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_bx = slice_by_size(begin = cb2, size = szc, x = b_cmd)[name = string(\"c_bx\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_by = slice_by_size(begin = cb3, size = szc, x = b_cmd)[name = string(\"c_by\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_bp = slice_by_size(begin = cb5, size = szc, x = b_cmd)[name = string(\"c_bp\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_br = slice_by_size(begin = cb6, size = szc, x = b_cmd)[name = string(\"c_br\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_wx = slice_by_size(begin = cb12, size = szc, x = b_cmd)[name = string(\"c_wx\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_wy = slice_by_size(begin = cb13, size = szc, x = b_cmd)[name = string(\"c_wy\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_wz = slice_by_size(begin = cb14, size = szc, x = b_cmd)[name = string(\"c_wz\")];\n"];

        MilSSA B(mil);
        NSString *rCl = B.clip("[1, 1, 1, 1]", @"c_br", "r_lo", "r_hi");
        NSString *r2 = B.bin("mul", "[1, 1, 1, 1]", rCl, rCl);
        NSString *bpCl = B.clip("[1, 1, 1, 1]", @"c_bp", "p_lo", "p_hi");
        NSString *wzCl = B.clip("[1, 1, 1, 1]", @"c_wz", "p_lo", "p_hi");

        NSString *dx1 = B.bin("sub", S1, @"gx", @"c_bx");
        NSString *dy1 = B.bin("sub", S1, @"gy", @"c_by");
        NSString *d1 = B.bin("add", S1, B.bin("mul", S1, dx1, dx1), B.bin("mul", S1, dy1, dy1));
        NSString *f1 = B.un("relu", S1, B.bin("sub", S1, @"c_one", B.bin("real_div", S1, d1, r2)));
        NSString *imp1 = B.bin("mul", S1, f1, bpCl);

        NSString *dx2 = B.bin("sub", S1, @"gx", @"c_wx");
        NSString *dy2 = B.bin("sub", S1, @"gy", @"c_wy");
        NSString *d2 = B.bin("add", S1, B.bin("mul", S1, dx2, dx2), B.bin("mul", S1, dy2, dy2));
        NSString *f2 = B.un("relu", S1, B.bin("sub", S1, @"c_one", B.bin("real_div", S1, d2, r2)));
        NSString *imp2 = B.bin("mul", S1, f2, wzCl);

        NSString *u0Inj = B.clip(S1, B.bin("mul", S1, B.bin("add", S1, @"u0", B.bin("add", S1, imp1, imp2)), @"mask"), "c_lo", "c_hi");
        [mil appendFormat:@"        tensor<fp16, %s> uv0 = concat(axis = ax1, interleave = fls, values = (%@, u1))[name = string(\"uv0\")];\n", S2, u0Inj];

        for (int i = 0; i < steps; i++) {
            NSString *inp = (i == 0) ? @"uv0" : [NSString stringWithFormat:@"uvm_%d", i - 1];
            [mil appendFormat:@"        tensor<fp16, %s> uv_c_%d = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W, x = %@)[name = string(\"wconv_%d\")];\n", S2, i, inp, i];
            [mil appendFormat:@"        tensor<fp16, %s> uv_cl_%d = clip(alpha = c_lo, beta = c_hi, x = uv_c_%d)[name = string(\"wclip_%d\")];\n", S2, i, i, i];
            [mil appendFormat:@"        tensor<fp16, %s> uvm_%d = mul(x = uv_cl_%d, y = mask2)[name = string(\"wmask_%d\")];\n", S2, i, i, i];
        }
        [mil appendFormat:@"        tensor<fp16, %s> u_fin = slice_by_size(begin = b_u0, size = s_1, x = uvm_%d)[name = string(\"u_fin\")];\n", S1, steps - 1];
        [mil appendFormat:@"        tensor<fp16, %s> grad_raw = conv(bias = zB, dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wg, x = u_fin)[name = string(\"grad_conv\")];\n", S2];
        [mil appendFormat:@"        tensor<fp16, %s> grad_cl = clip(alpha = c_lo, beta = c_hi, x = grad_raw)[name = string(\"grad_cl\")];\n", S2];
        [mil appendFormat:@"        tensor<fp16, %s> grad_m = mul(x = grad_cl, y = mask2)[name = string(\"grad_m\")];\n", S2];
        [mil appendFormat:@"        tensor<fp16, [1, 5, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (uvm_%d, mask, grad_m))[name = string(\"out_cat\")];\n", S, S, steps - 1];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *k = ane_compile_mil_with_cmd(mil.UTF8String, &wb, 1, (size_t)5 * S * S, 32, errBuf, errBufSize);
        free(blob);
        return k;
    }
}

ANEKernel *physics_compile_cloth_mesh(int N, int substeps, float dt, float kSpring, float damping, float gravity, float windZ, char *errBuf, size_t errBufSize) {
    if (N <= 0 || N > 2048 || !mil_all_finite({dt, kSpring, damping, gravity, windZ}) || dt <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid cloth parameters");
        return NULL;
    }
    substeps = std::max(1, std::min(64, substeps));
    @autoreleasepool {
        float w[3 * 3 * 3 * 3] = {0};
        auto setW = [&](int co, int ci, int y, int x, float v) {
            w[((co * 3 + ci) * 3 + y) * 3 + x] = v;
        };
        float ks = kSpring * dt;
        float kd = 0.45f * ks;
        float center = -(4.0f * ks + 4.0f * kd);
        for (int c = 0; c < 3; c++) {
            setW(c, c, 0, 1, ks); setW(c, c, 2, 1, ks);
            setW(c, c, 1, 0, ks); setW(c, c, 1, 2, ks);
            setW(c, c, 0, 0, kd); setW(c, c, 0, 2, kd);
            setW(c, c, 2, 0, kd); setW(c, c, 2, 2, kd);
            setW(c, c, 1, 1, center);
        }
        size_t wSize = 0;
        uint8_t *wBlob = mil_make_blob_checked(w, 81, &wSize, errBuf, errBufSize);
        if (!wBlob) return NULL;

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 7, %d, %d]> x) {\n", N, N];
        [mil appendString:@"        string pt = const()[name = string(\"pt\"), val = string(\"same\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_dt = const()[name = string(\"c_dt\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_damp = const()[name = string(\"c_damp\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", damping];
        [mil appendFormat:@"        tensor<fp16, [1, 3, 1, 1]> c_ext = const()[name = string(\"c_ext\"), val = tensor<fp16, [1, 3, 1, 1]>([[[[0.0]], [[%.6f]], [[%.6f]]]])];\n", -gravity * dt, windZ * dt];
        [mil appendString:@"        fp16 p_lo = const()[name = string(\"p_lo\"), val = fp16(-3.5)];\n"];
        [mil appendString:@"        fp16 p_hi = const()[name = string(\"p_hi\"), val = fp16(3.5)];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-12.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(12.0)];\n"];
        [mil appendString:@"        tensor<int32, [4]> b_p = const()[name = string(\"b_p\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> s_p = const()[name = string(\"s_p\"), val = tensor<int32, [4]>([1, 3, %d, %d])];\n", N, N];
        [mil appendString:@"        tensor<int32, [4]> b_v = const()[name = string(\"b_v\"), val = tensor<int32, [4]>([0, 3, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b_m = const()[name = string(\"b_m\"), val = tensor<int32, [4]>([0, 6, 0, 0])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> s_m = const()[name = string(\"s_m\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", N, N];
        [mil appendString:@"        tensor<fp16, [3, 3, 3, 3]> W = const()[name = string(\"W\"), val = tensor<fp16, [3, 3, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/cloth_w.bin\"), offset = uint64(64)))];\n"];

        [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> p0 = slice_by_size(begin = b_p, size = s_p, x = x)[name = string(\"sl_p\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> v0 = slice_by_size(begin = b_v, size = s_p, x = x)[name = string(\"sl_v\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> m1 = slice_by_size(begin = b_m, size = s_m, x = x)[name = string(\"sl_m\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> m3 = concat(axis = ax1, interleave = fls, values = (m1, m1, m1))[name = string(\"m3\")];\n", N, N];

        for (int i = 0; i < substeps; i++) {
            NSString *pin = (i == 0) ? @"p0" : [NSString stringWithFormat:@"p_%d", i - 1];
            NSString *vin = (i == 0) ? @"v0" : [NSString stringWithFormat:@"v_%d", i - 1];
            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> dvc_%d = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W, x = %@)[name = string(\"cconv_%d\")];\n", N, N, i, pin, i];
            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> dv_%d = add(x = dvc_%d, y = c_ext)[name = string(\"cext_%d\")];\n", N, N, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> va_%d = add(x = %@, y = dv_%d)[name = string(\"cva_%d\")];\n", N, N, i, vin, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> vd_%d = mul(x = va_%d, y = c_damp)[name = string(\"cvd_%d\")];\n", N, N, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> vc_%d = clip(alpha = v_lo, beta = v_hi, x = vd_%d)[name = string(\"cvc_%d\")];\n", N, N, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> v_%d = mul(x = vc_%d, y = m3)[name = string(\"cvm_%d\")];\n", N, N, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> dp_%d = mul(x = v_%d, y = c_dt)[name = string(\"cdp_%d\")];\n", N, N, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> pa_%d = add(x = %@, y = dp_%d)[name = string(\"cpa_%d\")];\n", N, N, i, pin, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> p_%d = clip(alpha = p_lo, beta = p_hi, x = pa_%d)[name = string(\"cpc_%d\")];\n", N, N, i, i, i];
        }
        [mil appendFormat:@"        tensor<fp16, [1, 7, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (p_%d, v_%d, m1))[name = string(\"out_cat\")];\n", N, N, substeps - 1, substeps - 1];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEWeightBlob wb = {"@model_path/weights/cloth_w.bin", wBlob, wSize};
        ANEKernel *k = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)7 * N * N, errBuf, errBufSize);
        free(wBlob);
        return k;
    }
}

ANEKernel *physics_compile_rigid_bodies(int N, int substeps, float dt, float radius, float halfArena, float gravity, float kCol, float kWall, float damping, char *errBuf, size_t errBufSize) {
    if (N <= 0 || N > 4096 || !mil_all_finite({dt, radius, halfArena, gravity, kCol, kWall, damping}) ||
        dt <= 0.0f || radius <= 0.0f || halfArena <= radius) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid 2D rigid body parameters");
        return NULL;
    }
    substeps = std::max(1, std::min(64, substeps));
    @autoreleasepool {
        float d2Thresh = (2.0f * radius) * (2.0f * radius);
        float wallLim = halfArena - radius;
        float kColDt = kCol * dt;
        float kWallDt = kWall * dt;
        float negGravDt = -gravity * dt;

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 4, 1, %d]> s_in) {\n", N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shC = const()[name = string(\"shC\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendString:@"        tensor<int32, [1]> redAx = const()[name = string(\"redAx\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b0 = const()[name = string(\"b0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b1 = const()[name = string(\"b1\"), val = tensor<int32, [4]>([0, 1, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b2 = const()[name = string(\"b2\"), val = tensor<int32, [4]>([0, 2, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b3 = const()[name = string(\"b3\"), val = tensor<int32, [4]>([0, 3, 0, 0])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_d2 = const()[name = string(\"c_d2\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", d2Thresh];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_kcd = const()[name = string(\"c_kcd\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", kColDt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_kwd = const()[name = string(\"c_kwd\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", kWallDt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_wlim = const()[name = string(\"c_wlim\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", wallLim];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_nwlim = const()[name = string(\"c_nwlim\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", -wallLim];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_ngdt = const()[name = string(\"c_ngdt\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", negGravDt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_dt = const()[name = string(\"c_dt\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_damp = const()[name = string(\"c_damp\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", damping];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-15.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(15.0)];\n"];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> x0 = slice_by_size(begin = b0, size = sz1, x = s_in)[name = string(\"sx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> y0 = slice_by_size(begin = b1, size = sz1, x = s_in)[name = string(\"sy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vx0 = slice_by_size(begin = b2, size = sz1, x = s_in)[name = string(\"svx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vy0 = slice_by_size(begin = b3, size = sz1, x = s_in)[name = string(\"svy\")];\n", N];

        for (int s = 0; s < substeps; s++) {
            NSString *xi = (s == 0) ? @"x0" : [NSString stringWithFormat:@"x_%d", s - 1];
            NSString *yi = (s == 0) ? @"y0" : [NSString stringWithFormat:@"y_%d", s - 1];
            NSString *vxi = (s == 0) ? @"vx0" : [NSString stringWithFormat:@"vx_%d", s - 1];
            NSString *vyi = (s == 0) ? @"vy0" : [NSString stringWithFormat:@"vy_%d", s - 1];

            [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> xc_%d = reshape(shape = shC, x = %@)[name = string(\"xc_%d\")];\n", N, s, xi, s];
            [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dx_%d = sub(x = xc_%d, y = %@)[name = string(\"dx_%d\")];\n", N, N, s, s, xi, s];

            [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> yc_%d = reshape(shape = shC, x = %@)[name = string(\"yc_%d\")];\n", N, s, yi, s];
            [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dy_%d = sub(x = yc_%d, y = %@)[name = string(\"dy_%d\")];\n", N, N, s, s, yi, s];

            [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dx2_%d = mul(x = dx_%d, y = dx_%d)[name = string(\"dx2_%d\")];\n", N, N, s, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dy2_%d = mul(x = dy_%d, y = dy_%d)[name = string(\"dy2_%d\")];\n", N, N, s, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> d2_%d = add(x = dx2_%d, y = dy2_%d)[name = string(\"d2_%d\")];\n", N, N, s, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> mg_%d = sub(x = c_d2, y = d2_%d)[name = string(\"mg_%d\")];\n", N, N, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ov_%d = relu(x = mg_%d)[name = string(\"ov_%d\")];\n", N, N, s, s, s];

            [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> fxp_%d = mul(x = ov_%d, y = dx_%d)[name = string(\"fxp_%d\")];\n", N, N, s, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> fyp_%d = mul(x = ov_%d, y = dy_%d)[name = string(\"fyp_%d\")];\n", N, N, s, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> fxr_%d = reduce_sum(axes = redAx, keep_dims = tru, x = fxp_%d)[name = string(\"fxr_%d\")];\n", N, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> fyr_%d = reduce_sum(axes = redAx, keep_dims = tru, x = fyp_%d)[name = string(\"fyr_%d\")];\n", N, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fxs_%d = reshape(shape = shW, x = fxr_%d)[name = string(\"fxs_%d\")];\n", N, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fys_%d = reshape(shape = shW, x = fyr_%d)[name = string(\"fys_%d\")];\n", N, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dvxc_%d = mul(x = fxs_%d, y = c_kcd)[name = string(\"dvxc_%d\")];\n", N, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dvyc_%d = mul(x = fys_%d, y = c_kcd)[name = string(\"dvyc_%d\")];\n", N, s, s, s];

            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> ml_%d = sub(x = c_nwlim, y = %@)[name = string(\"ml_%d\")];\n", N, s, xi, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pl_%d = relu(x = ml_%d)[name = string(\"pl_%d\")];\n", N, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> mr_%d = sub(x = %@, y = c_wlim)[name = string(\"mr_%d\")];\n", N, s, xi, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pr_%d = relu(x = mr_%d)[name = string(\"pr_%d\")];\n", N, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> wx_%d = sub(x = pl_%d, y = pr_%d)[name = string(\"wx_%d\")];\n", N, s, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dvxw_%d = mul(x = wx_%d, y = c_kwd)[name = string(\"dvxw_%d\")];\n", N, s, s, s];

            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> mb_%d = sub(x = c_nwlim, y = %@)[name = string(\"mb_%d\")];\n", N, s, yi, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pb_%d = relu(x = mb_%d)[name = string(\"pb_%d\")];\n", N, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> mt_%d = sub(x = %@, y = c_wlim)[name = string(\"mt_%d\")];\n", N, s, yi, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pt_%d = relu(x = mt_%d)[name = string(\"pt_%d\")];\n", N, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> wy_%d = sub(x = pb_%d, y = pt_%d)[name = string(\"wy_%d\")];\n", N, s, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dvyw_%d = mul(x = wy_%d, y = c_kwd)[name = string(\"dvyw_%d\")];\n", N, s, s, s];

            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dvx_%d = add(x = dvxc_%d, y = dvxw_%d)[name = string(\"dvx_%d\")];\n", N, s, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dvy0_%d = add(x = dvyc_%d, y = dvyw_%d)[name = string(\"dvy0_%d\")];\n", N, s, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dvy_%d = add(x = dvy0_%d, y = c_ngdt)[name = string(\"dvy_%d\")];\n", N, s, s, s];

            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vxa_%d = add(x = %@, y = dvx_%d)[name = string(\"vxa_%d\")];\n", N, s, vxi, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vya_%d = add(x = %@, y = dvy_%d)[name = string(\"vya_%d\")];\n", N, s, vyi, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vxd_%d = mul(x = vxa_%d, y = c_damp)[name = string(\"vxd_%d\")];\n", N, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vyd_%d = mul(x = vya_%d, y = c_damp)[name = string(\"vyd_%d\")];\n", N, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vx_%d = clip(alpha = v_lo, beta = v_hi, x = vxd_%d)[name = string(\"vxc_%d\")];\n", N, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vy_%d = clip(alpha = v_lo, beta = v_hi, x = vyd_%d)[name = string(\"vyc_%d\")];\n", N, s, s, s];

            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> stepx_%d = mul(x = vx_%d, y = c_dt)[name = string(\"stx_%d\")];\n", N, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> stepy_%d = mul(x = vy_%d, y = c_dt)[name = string(\"sty_%d\")];\n", N, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> x_%d = add(x = %@, y = stepx_%d)[name = string(\"xn_%d\")];\n", N, s, xi, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> y_%d = add(x = %@, y = stepy_%d)[name = string(\"yn_%d\")];\n", N, s, yi, s, s];
        }

        [mil appendFormat:@"        tensor<fp16, [1, 4, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (x_%d, y_%d, vx_%d, vy_%d))[name = string(\"out_cat\")];\n", N, substeps - 1, substeps - 1, substeps - 1, substeps - 1];
        [mil appendString:@"    } -> (out);\n}\n"];

        return ane_compile_mil(mil.UTF8String, NULL, 0, (size_t)4 * N, errBuf, errBufSize);
    }
}

ANEKernel *physics_compile_destruction_blast(int S, int substeps, float fractureThresh, float damageRate, char *errBuf, size_t errBufSize) {
    if (S <= 0 || S > 2048 || !mil_all_finite({fractureThresh, damageRate})) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid destruction blast parameters");
        return NULL;
    }
    substeps = std::max(1, std::min(64, substeps));
    @autoreleasepool {
        float damping = 0.986f;
        float c2 = 0.24f;
        float wWave[2 * 2 * 3 * 3] = {0};
        auto setW = [&](float *arr, int C, int co, int ci, int y, int x, float v) {
            arr[((co * C + ci) * 3 + y) * 3 + x] = v;
        };
        float card = c2 * 0.80f * damping;
        float diag = c2 * 0.20f * damping;
        setW(wWave, 2, 0, 0, 0, 1, card); setW(wWave, 2, 0, 0, 2, 1, card);
        setW(wWave, 2, 0, 0, 1, 0, card); setW(wWave, 2, 0, 0, 1, 2, card);
        setW(wWave, 2, 0, 0, 0, 0, diag); setW(wWave, 2, 0, 0, 0, 2, diag);
        setW(wWave, 2, 0, 0, 2, 0, diag); setW(wWave, 2, 0, 0, 2, 2, diag);
        setW(wWave, 2, 0, 0, 1, 1, (2.0f - 4.0f * (c2 * 0.80f) - 4.0f * (c2 * 0.20f)) * damping);
        setW(wWave, 2, 0, 1, 1, 1, -1.0f * damping);
        setW(wWave, 2, 1, 0, 1, 1, 1.0f);

        float wImpact[9] = {
            0.35f, 0.60f, 0.35f,
            0.60f, 0.90f, 0.60f,
            0.35f, 0.60f, 0.35f
        };

        float wThermal[2 * 2 * 3 * 3] = {0};
        setW(wThermal, 2, 0, 0, 1, 1, 0.44f);
        setW(wThermal, 2, 0, 0, 2, 1, 0.21f);
        setW(wThermal, 2, 0, 0, 0, 1, 0.075f);
        setW(wThermal, 2, 0, 0, 1, 0, 0.12f);
        setW(wThermal, 2, 0, 0, 1, 2, 0.12f);
        setW(wThermal, 2, 1, 1, 2, 1, 0.34f);
        setW(wThermal, 2, 1, 1, 2, 0, 0.11f);
        setW(wThermal, 2, 1, 1, 2, 2, 0.11f);
        setW(wThermal, 2, 1, 1, 1, 1, 0.294f);
        setW(wThermal, 2, 1, 1, 1, 0, 0.07f);
        setW(wThermal, 2, 1, 1, 1, 2, 0.07f);
        setW(wThermal, 2, 1, 0, 1, 1, 0.085f);

        std::vector<uint64_t> offs;
        size_t totalSz = 0;
        uint8_t *packed = mil_pack_chunks_checked({
            std::vector<float>(wWave, wWave + 36),
            std::vector<float>(wImpact, wImpact + 9),
            std::vector<float>(wThermal, wThermal + 36)
        }, offs, &totalSz, errBuf, errBufSize);
        if (!packed) return NULL;

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 6, %d, %d]> s_in) {\n", S, S];
        [mil appendString:@"        string pt = const()[name = string(\"pt\"), val = string(\"same\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        tensor<int32, [4]> b_p = const()[name = string(\"b_p\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> s_2 = const()[name = string(\"s_2\"), val = tensor<int32, [4]>([1, 2, %d, %d])];\n", S, S];
        [mil appendFormat:@"        tensor<int32, [4]> s_1 = const()[name = string(\"s_1\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S, S];
        [mil appendString:@"        tensor<int32, [4]> b_hp = const()[name = string(\"b_hp\"), val = tensor<int32, [4]>([0, 2, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b_th = const()[name = string(\"b_th\"), val = tensor<int32, [4]>([0, 3, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b_fl = const()[name = string(\"b_fl\"), val = tensor<int32, [4]>([0, 5, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b_c0 = const()[name = string(\"b_c0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b_c1 = const()[name = string(\"b_c1\"), val = tensor<int32, [4]>([0, 1, 0, 0])];\n"];

        [mil appendFormat:@"        tensor<fp16, [2, 2, 3, 3]> W_wave = const()[name = string(\"W_wave\"), val = tensor<fp16, [2, 2, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offs[0]];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 3, 3]> W_imp = const()[name = string(\"W_imp\"), val = tensor<fp16, [1, 1, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offs[1]];
        [mil appendFormat:@"        tensor<fp16, [2, 2, 3, 3]> W_thm = const()[name = string(\"W_thm\"), val = tensor<fp16, [2, 2, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offs[2]];

        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_one = const()[name = string(\"c_one\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[1.0]]]])];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_ten = const()[name = string(\"c_ten\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[12.0]]]])];\n"];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_thr = const()[name = string(\"c_thr\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", fractureThresh];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_dmg = const()[name = string(\"c_dmg\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", damageRate];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_spark = const()[name = string(\"c_spark\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[3.2]]]])];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_dust = const()[name = string(\"c_dust\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[2.4]]]])];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_fdec = const()[name = string(\"c_fdec\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[0.80]]]])];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_recoil = const()[name = string(\"c_recoil\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[0.22]]]])];\n"];
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 p_lo = const()[name = string(\"p_lo\"), val = fp16(-10.0)];\n"];
        [mil appendString:@"        fp16 p_hi = const()[name = string(\"p_hi\"), val = fp16(10.0)];\n"];
        [mil appendString:@"        fp16 t_hi = const()[name = string(\"t_hi\"), val = fp16(6.0)];\n"];

        [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> uv0 = slice_by_size(begin = b_p, size = s_2, x = s_in)[name = string(\"sl_uv\")];\n", S, S];
        [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> hp0 = slice_by_size(begin = b_hp, size = s_1, x = s_in)[name = string(\"sl_hp\")];\n", S, S];
        [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> th0 = slice_by_size(begin = b_th, size = s_2, x = s_in)[name = string(\"sl_th\")];\n", S, S];
        [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> fl0 = slice_by_size(begin = b_fl, size = s_1, x = s_in)[name = string(\"sl_fl\")];\n", S, S];

        for (int i = 0; i < substeps; i++) {
            NSString *uvIn = (i == 0) ? @"uv0" : [NSString stringWithFormat:@"uv_%d", i - 1];
            NSString *hpIn = (i == 0) ? @"hp0" : [NSString stringWithFormat:@"hp_%d", i - 1];
            NSString *thIn = (i == 0) ? @"th0" : [NSString stringWithFormat:@"th_%d", i - 1];
            NSString *flIn = (i == 0) ? @"fl0" : [NSString stringWithFormat:@"fl_%d", i - 1];

            [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> uvc_%d = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W_wave, x = %@)[name = string(\"dwv_%d\")];\n", S, S, i, uvIn, i];
            [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> uvcl_%d = clip(alpha = p_lo, beta = p_hi, x = uvc_%d)[name = string(\"dcl_%d\")];\n", S, S, i, i, i];

            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> pnow_%d = slice_by_size(begin = b_c0, size = s_1, x = uvcl_%d)[name = string(\"dpn_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> pabs_%d = abs(x = pnow_%d)[name = string(\"dpa_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> pimp_%d = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W_imp, x = pabs_%d)[name = string(\"dimp_%d\")];\n", S, S, i, i, i];

            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> ovs_%d = sub(x = pimp_%d, y = c_thr)[name = string(\"dovs_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> ovr_%d = relu(x = ovs_%d)[name = string(\"dovr_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> dmg_%d = mul(x = ovr_%d, y = c_dmg)[name = string(\"ddmg_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> hps_%d = sub(x = %@, y = dmg_%d)[name = string(\"dhps_%d\")];\n", S, S, i, hpIn, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> hp_%d = relu(x = hps_%d)[name = string(\"dhp_%d\")];\n", S, S, i, i, i];

            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> shat_%d = sub(x = %@, y = hp_%d)[name = string(\"dsh_%d\")];\n", S, S, i, hpIn, i, i];

            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> hpm_%d = mul(x = hp_%d, y = c_ten)[name = string(\"dhpm_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> sol_%d = clip(alpha = z_lo, beta = o_hi, x = hpm_%d)[name = string(\"dsol_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> air_%d = sub(x = c_one, y = sol_%d)[name = string(\"dair_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> air2_%d = concat(axis = ax1, interleave = fls, values = (air_%d, air_%d))[name = string(\"da2_%d\")];\n", S, S, i, i, i, i];

            [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> uvm_%d = mul(x = uvcl_%d, y = air2_%d)[name = string(\"duvm_%d\")];\n", S, S, i, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> pop_%d = mul(x = shat_%d, y = c_recoil)[name = string(\"dpop_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> p0m_%d = slice_by_size(begin = b_c0, size = s_1, x = uvm_%d)[name = string(\"dp0m_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> p1m_%d = slice_by_size(begin = b_c1, size = s_1, x = uvm_%d)[name = string(\"dp1m_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> p0r_%d = add(x = p0m_%d, y = pop_%d)[name = string(\"dp0r_%d\")];\n", S, S, i, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> uv_%d = concat(axis = ax1, interleave = fls, values = (p0r_%d, p1m_%d))[name = string(\"duv_%d\")];\n", S, S, i, i, i, i];

            [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> thc_%d = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W_thm, x = %@)[name = string(\"dthc_%d\")];\n", S, S, i, thIn, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> spk_%d = mul(x = shat_%d, y = c_spark)[name = string(\"dspk_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> dst_%d = mul(x = shat_%d, y = c_dust)[name = string(\"ddst_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> inj_%d = concat(axis = ax1, interleave = fls, values = (spk_%d, dst_%d))[name = string(\"dinj_%d\")];\n", S, S, i, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> tha_%d = add(x = thc_%d, y = inj_%d)[name = string(\"dtha_%d\")];\n", S, S, i, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> thm_%d = mul(x = tha_%d, y = air2_%d)[name = string(\"dthm_%d\")];\n", S, S, i, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> th_%d = clip(alpha = z_lo, beta = t_hi, x = thm_%d)[name = string(\"dth_%d\")];\n", S, S, i, i, i];

            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> fld_%d = mul(x = %@, y = c_fdec)[name = string(\"dfld_%d\")];\n", S, S, i, flIn, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> fla_%d = add(x = fld_%d, y = spk_%d)[name = string(\"dfla_%d\")];\n", S, S, i, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> fl_%d = clip(alpha = z_lo, beta = t_hi, x = fla_%d)[name = string(\"dfl_%d\")];\n", S, S, i, i, i];
        }

        [mil appendFormat:@"        tensor<fp16, [1, 6, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (uv_%d, hp_%d, th_%d, fl_%d))[name = string(\"out_cat\")];\n", S, S, substeps - 1, substeps - 1, substeps - 1, substeps - 1];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEWeightBlob wb = {"@model_path/weights/weight.bin", packed, totalSz};
        ANEKernel *k = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)6 * S * S, errBuf, errBufSize);
        free(packed);
        return k;
    }
}

ANEKernel *physics_compile_rigid_bodies_3d(int N, float dt, float halfArena, float floorY, float gravity, float kCol, float colDamp, float kWall, float airDamp, float floorFric, char *errBuf, size_t errBufSize) {
    if (N <= 0 || N > 4096 ||
        !mil_all_finite({dt, halfArena, floorY, gravity, kCol, colDamp, kWall, airDamp, floorFric}) ||
        dt <= 0.0f || halfArena <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid 3D rigid body parameters");
        return NULL;
    }
    @autoreleasepool {
        float kColDt = kCol * dt;
        float kWallDt = kWall * dt;
        float negGravDt = -gravity * dt;
        float cDampDt = colDamp * dt;

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 8, 1, %d]> s_in) {\n", N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shC = const()[name = string(\"shC\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendString:@"        tensor<int32, [1]> redAx = const()[name = string(\"redAx\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        for (int c = 0; c < 8; c++) {
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];
        }

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_kcd = const()[name = string(\"c_kcd\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", kColDt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_cdd = const()[name = string(\"c_cdd\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", -cDampDt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_kwd = const()[name = string(\"c_kwd\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", kWallDt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_half = const()[name = string(\"c_half\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", halfArena];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_nhalf = const()[name = string(\"c_nhalf\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", -halfArena];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_flr = const()[name = string(\"c_flr\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", floorY];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_ceil = const()[name = string(\"c_ceil\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", floorY + 7.5f];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_ngdt = const()[name = string(\"c_ngdt\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", negGravDt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_dt = const()[name = string(\"c_dt\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_adamp = const()[name = string(\"c_adamp\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", airDamp];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_fric = const()[name = string(\"c_fric\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", floorFric];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_one = const()[name = string(\"c_one\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[1.0]]]])];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_40 = const()[name = string(\"c_40\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[40.0]]]])];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_100 = const()[name = string(\"c_100\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[100.0]]]])];\n"];
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-16.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(16.0)];\n"];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> x0 = slice_by_size(begin = b0, size = sz1, x = s_in)[name = string(\"sx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> y0 = slice_by_size(begin = b1, size = sz1, x = s_in)[name = string(\"sy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> z0 = slice_by_size(begin = b2, size = sz1, x = s_in)[name = string(\"sz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vx0 = slice_by_size(begin = b3, size = sz1, x = s_in)[name = string(\"svx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vy0 = slice_by_size(begin = b4, size = sz1, x = s_in)[name = string(\"svy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vz0 = slice_by_size(begin = b5, size = sz1, x = s_in)[name = string(\"svz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> rad = slice_by_size(begin = b6, size = sz1, x = s_in)[name = string(\"sr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> invm = slice_by_size(begin = b7, size = sz1, x = s_in)[name = string(\"sm\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> xc = reshape(shape = shC, x = x0)[name = string(\"xc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dx = sub(x = xc, y = x0)[name = string(\"dx\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> yc = reshape(shape = shC, x = y0)[name = string(\"yc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dy = sub(x = yc, y = y0)[name = string(\"dy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> zc = reshape(shape = shC, x = z0)[name = string(\"zc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dz = sub(x = zc, y = z0)[name = string(\"dz\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dx2 = mul(x = dx, y = dx)[name = string(\"dx2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dy2 = mul(x = dy, y = dy)[name = string(\"dy2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dz2 = mul(x = dz, y = dz)[name = string(\"dz2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> d2xy = add(x = dx2, y = dy2)[name = string(\"d2xy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> d2 = add(x = d2xy, y = dz2)[name = string(\"d2\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> rc = reshape(shape = shC, x = rad)[name = string(\"rc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rsum = add(x = rc, y = rad)[name = string(\"rsum\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rsum2 = mul(x = rsum, y = rsum)[name = string(\"rsum2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> mg = sub(x = rsum2, y = d2)[name = string(\"mg\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ov = relu(x = mg)[name = string(\"ov\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ov40 = mul(x = ov, y = c_40)[name = string(\"ov40\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> touch = clip(alpha = z_lo, beta = o_hi, x = ov40)[name = string(\"touch\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> fxp = mul(x = ov, y = dx)[name = string(\"fxp\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> fyp = mul(x = ov, y = dy)[name = string(\"fyp\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> fzp = mul(x = ov, y = dz)[name = string(\"fzp\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> fxr = reduce_sum(axes = redAx, keep_dims = tru, x = fxp)[name = string(\"fxr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> fyr = reduce_sum(axes = redAx, keep_dims = tru, x = fyp)[name = string(\"fyr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> fzr = reduce_sum(axes = redAx, keep_dims = tru, x = fzp)[name = string(\"fzr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fxs = reshape(shape = shW, x = fxr)[name = string(\"fxs\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fys = reshape(shape = shW, x = fyr)[name = string(\"fys\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fzs = reshape(shape = shW, x = fzr)[name = string(\"fzs\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fx_el = mul(x = fxs, y = c_kcd)[name = string(\"fxel\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fy_el = mul(x = fys, y = c_kcd)[name = string(\"fyel\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fz_el = mul(x = fzs, y = c_kcd)[name = string(\"fzel\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> vxc = reshape(shape = shC, x = vx0)[name = string(\"vxc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rvx = sub(x = vxc, y = vx0)[name = string(\"rvx\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> vyc = reshape(shape = shC, x = vy0)[name = string(\"vyc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rvy = sub(x = vyc, y = vy0)[name = string(\"rvy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> vzc = reshape(shape = shC, x = vz0)[name = string(\"vzc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rvz = sub(x = vzc, y = vz0)[name = string(\"rvz\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dpx = mul(x = touch, y = rvx)[name = string(\"dpx\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dpy = mul(x = touch, y = rvy)[name = string(\"dpy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dpz = mul(x = touch, y = rvz)[name = string(\"dpz\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> dpxr = reduce_sum(axes = redAx, keep_dims = tru, x = dpx)[name = string(\"dpxr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> dpyr = reduce_sum(axes = redAx, keep_dims = tru, x = dpy)[name = string(\"dpyr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> dpzr = reduce_sum(axes = redAx, keep_dims = tru, x = dpz)[name = string(\"dpzr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dpxs = reshape(shape = shW, x = dpxr)[name = string(\"dpxs\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dpys = reshape(shape = shW, x = dpyr)[name = string(\"dpys\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dpzs = reshape(shape = shW, x = dpzr)[name = string(\"dpzs\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fx_dp = mul(x = dpxs, y = c_cdd)[name = string(\"fxdp\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fy_dp = mul(x = dpys, y = c_cdd)[name = string(\"fydp\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fz_dp = mul(x = dpzs, y = c_cdd)[name = string(\"fzdp\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> limHi = sub(x = c_half, y = rad)[name = string(\"lhi\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> limLo = add(x = c_nhalf, y = rad)[name = string(\"llo\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> mxl = sub(x = limLo, y = x0)[name = string(\"mxl\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pxl = relu(x = mxl)[name = string(\"pxl\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> mxr = sub(x = x0, y = limHi)[name = string(\"mxr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pxr = relu(x = mxr)[name = string(\"pxr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> wx = sub(x = pxl, y = pxr)[name = string(\"wx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fx_w = mul(x = wx, y = c_kwd)[name = string(\"fxw\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> mzl = sub(x = limLo, y = z0)[name = string(\"mzl\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pzl = relu(x = mzl)[name = string(\"pzl\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> mzr = sub(x = z0, y = limHi)[name = string(\"mzr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pzr = relu(x = mzr)[name = string(\"pzr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> wz = sub(x = pzl, y = pzr)[name = string(\"wz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fz_w = mul(x = wz, y = c_kwd)[name = string(\"fzw\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> yFlr = add(x = c_flr, y = rad)[name = string(\"yflr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> yCeil = sub(x = c_ceil, y = rad)[name = string(\"yceil\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> myb = sub(x = yFlr, y = y0)[name = string(\"myb\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pyb = relu(x = myb)[name = string(\"pyb\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> myt = sub(x = y0, y = yCeil)[name = string(\"myt\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pyt = relu(x = myt)[name = string(\"pyt\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> wy = sub(x = pyb, y = pyt)[name = string(\"wy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fy_w = mul(x = wy, y = c_kwd)[name = string(\"fyw\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pyb40 = mul(x = pyb, y = c_40)[name = string(\"pyb40\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> onFlr = clip(alpha = z_lo, beta = o_hi, x = pyb40)[name = string(\"onflr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> frAmt = mul(x = onFlr, y = c_fric)[name = string(\"framt\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> frMul = sub(x = c_one, y = frAmt)[name = string(\"frmul\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> m100 = mul(x = invm, y = c_100)[name = string(\"m100\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> isDyn = clip(alpha = z_lo, beta = o_hi, x = m100)[name = string(\"isdyn\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> gravV = mul(x = isDyn, y = c_ngdt)[name = string(\"gravv\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fx0 = add(x = fx_el, y = fx_dp)[name = string(\"fx0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fx1 = add(x = fx0, y = fx_w)[name = string(\"fx1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dvx = mul(x = fx1, y = invm)[name = string(\"dvx\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fy0 = add(x = fy_el, y = fy_dp)[name = string(\"fy0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fy1 = add(x = fy0, y = fy_w)[name = string(\"fy1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dvy0 = mul(x = fy1, y = invm)[name = string(\"dvy0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dvy = add(x = dvy0, y = gravV)[name = string(\"dvy\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fz0 = add(x = fz_el, y = fz_dp)[name = string(\"fz0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fz1 = add(x = fz0, y = fz_w)[name = string(\"fz1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dvz = mul(x = fz1, y = invm)[name = string(\"dvz\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vxa = add(x = vx0, y = dvx)[name = string(\"vxa\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vya = add(x = vy0, y = dvy)[name = string(\"vya\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vza = add(x = vz0, y = dvz)[name = string(\"vza\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vxd = mul(x = vxa, y = c_adamp)[name = string(\"vxd\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vyd = mul(x = vya, y = c_adamp)[name = string(\"vyd\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vzd = mul(x = vza, y = c_adamp)[name = string(\"vzd\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vxf = mul(x = vxd, y = frMul)[name = string(\"vxf\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vzf = mul(x = vzd, y = frMul)[name = string(\"vzf\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vxs = mul(x = vxf, y = isDyn)[name = string(\"vxs\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vys = mul(x = vyd, y = isDyn)[name = string(\"vys\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vzs = mul(x = vzf, y = isDyn)[name = string(\"vzs\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vx1 = clip(alpha = v_lo, beta = v_hi, x = vxs)[name = string(\"vx1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vy1 = clip(alpha = v_lo, beta = v_hi, x = vys)[name = string(\"vy1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vz1 = clip(alpha = v_lo, beta = v_hi, x = vzs)[name = string(\"vz1\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> stx = mul(x = vx1, y = c_dt)[name = string(\"stx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> sty = mul(x = vy1, y = c_dt)[name = string(\"sty\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> stz = mul(x = vz1, y = c_dt)[name = string(\"stz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> x1 = add(x = x0, y = stx)[name = string(\"x1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> y1 = add(x = y0, y = sty)[name = string(\"y1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> z1 = add(x = z0, y = stz)[name = string(\"z1\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 8, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (x1, y1, z1, vx1, vy1, vz1, rad, invm))[name = string(\"out_cat\")];\n", N];
        [mil appendString:@"    } -> (out);\n}\n"];

        return ane_compile_mil(mil.UTF8String, NULL, 0, (size_t)8 * N, errBuf, errBufSize);
    }
}

ANEKernel *physics_compile_particles_65k(int S, int substeps, float dt, float halfArena, float floorY, float gravity, float swirl, float pull, float updraft, float damping, char *errBuf, size_t errBufSize) {
    if (S <= 0 || S > 2048 ||
        !mil_all_finite({dt, halfArena, floorY, gravity, swirl, pull, updraft, damping}) || dt <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid particle parameters");
        return NULL;
    }
    substeps = std::max(1, std::min(64, substeps));
    halfArena = fmaxf(halfArena, 0.25f);
    @autoreleasepool {
        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 6, %d, %d]> s_in) {\n", S, S];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S, S];
        for (int c = 0; c < 6; c++) {
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];
        }
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_dt = const()[name = string(\"c_dt\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_damp = const()[name = string(\"c_damp\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", damping];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_sw = const()[name = string(\"c_sw\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", swirl * dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_nsw = const()[name = string(\"c_nsw\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", -swirl * dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_npull = const()[name = string(\"c_npull\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", -pull * dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_up = const()[name = string(\"c_up\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", updraft * dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_ng = const()[name = string(\"c_ng\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", -gravity * dt];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_r2cut = const()[name = string(\"c_r2cut\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[1.8]]]])];\n"];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_flr = const()[name = string(\"c_flr\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", floorY];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_ceil = const()[name = string(\"c_ceil\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", floorY + 6.2f];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_hi = const()[name = string(\"c_hi\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", halfArena];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_lo = const()[name = string(\"c_lo\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", -halfArena];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_kw = const()[name = string(\"c_kw\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", 180.0f * dt];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-12.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(12.0)];\n"];
        [mil appendFormat:@"        fp16 p_lo = const()[name = string(\"p_lo\"), val = fp16(%.4f)];\n", -(halfArena + 0.25f)];
        [mil appendFormat:@"        fp16 p_hi = const()[name = string(\"p_hi\"), val = fp16(%.4f)];\n", +(halfArena + 0.25f)];
        [mil appendFormat:@"        fp16 y_lo = const()[name = string(\"y_lo\"), val = fp16(%.4f)];\n", floorY - 0.25f];
        [mil appendFormat:@"        fp16 y_hi = const()[name = string(\"y_hi\"), val = fp16(%.4f)];\n", floorY + 6.45f];

        [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> x0 = slice_by_size(begin = b0, size = sz1, x = s_in)[name = string(\"sx\")];\n", S, S];
        [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> y0 = slice_by_size(begin = b1, size = sz1, x = s_in)[name = string(\"sy\")];\n", S, S];
        [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> z0 = slice_by_size(begin = b2, size = sz1, x = s_in)[name = string(\"sz\")];\n", S, S];
        [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vx0 = slice_by_size(begin = b3, size = sz1, x = s_in)[name = string(\"svx\")];\n", S, S];
        [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vy0 = slice_by_size(begin = b4, size = sz1, x = s_in)[name = string(\"svy\")];\n", S, S];
        [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vz0 = slice_by_size(begin = b5, size = sz1, x = s_in)[name = string(\"svz\")];\n", S, S];

        for (int s = 0; s < substeps; s++) {
            NSString *xc = (s == 0) ? @"x0" : [NSString stringWithFormat:@"x_%d", s - 1];
            NSString *yc = (s == 0) ? @"y0" : [NSString stringWithFormat:@"y_%d", s - 1];
            NSString *zc = (s == 0) ? @"z0" : [NSString stringWithFormat:@"z_%d", s - 1];
            NSString *vxc = (s == 0) ? @"vx0" : [NSString stringWithFormat:@"vx_%d", s - 1];
            NSString *vyc = (s == 0) ? @"vy0" : [NSString stringWithFormat:@"vy_%d", s - 1];
            NSString *vzc = (s == 0) ? @"vz0" : [NSString stringWithFormat:@"vz_%d", s - 1];

            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> x2_%d = mul(x = %@, y = %@)[name = string(\"x2_%d\")];\n", S, S, s, xc, xc, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> z2_%d = mul(x = %@, y = %@)[name = string(\"z2_%d\")];\n", S, S, s, zc, zc, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> r2_%d = add(x = x2_%d, y = z2_%d)[name = string(\"r2_%d\")];\n", S, S, s, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> um_%d = sub(x = c_r2cut, y = r2_%d)[name = string(\"um_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> ur_%d = relu(x = um_%d)[name = string(\"ur_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> uf_%d = mul(x = ur_%d, y = c_up)[name = string(\"uf_%d\")];\n", S, S, s, s, s];

            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> swx_%d = mul(x = %@, y = c_nsw)[name = string(\"swx_%d\")];\n", S, S, s, zc, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> plx_%d = mul(x = %@, y = c_npull)[name = string(\"plx_%d\")];\n", S, S, s, xc, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> fxv_%d = add(x = swx_%d, y = plx_%d)[name = string(\"fxv_%d\")];\n", S, S, s, s, s, s];

            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> swz_%d = mul(x = %@, y = c_sw)[name = string(\"swz_%d\")];\n", S, S, s, xc, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> plz_%d = mul(x = %@, y = c_npull)[name = string(\"plz_%d\")];\n", S, S, s, zc, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> fzv_%d = add(x = swz_%d, y = plz_%d)[name = string(\"fzv_%d\")];\n", S, S, s, s, s, s];

            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> yb_%d = sub(x = c_flr, y = %@)[name = string(\"yb_%d\")];\n", S, S, s, yc, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> pyb_%d = relu(x = yb_%d)[name = string(\"pyb_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> yt_%d = sub(x = %@, y = c_ceil)[name = string(\"yt_%d\")];\n", S, S, s, yc, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> pyt_%d = relu(x = yt_%d)[name = string(\"pyt_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> wy_%d = sub(x = pyb_%d, y = pyt_%d)[name = string(\"wy_%d\")];\n", S, S, s, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> fyw_%d = mul(x = wy_%d, y = c_kw)[name = string(\"fyw_%d\")];\n", S, S, s, s, s];

            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> xl_%d = sub(x = c_lo, y = %@)[name = string(\"xl_%d\")];\n", S, S, s, xc, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> pxl_%d = relu(x = xl_%d)[name = string(\"pxl_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> xr_%d = sub(x = %@, y = c_hi)[name = string(\"xr_%d\")];\n", S, S, s, xc, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> pxr_%d = relu(x = xr_%d)[name = string(\"pxr_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> wx_%d = sub(x = pxl_%d, y = pxr_%d)[name = string(\"wx_%d\")];\n", S, S, s, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> fxw_%d = mul(x = wx_%d, y = c_kw)[name = string(\"fxw_%d\")];\n", S, S, s, s, s];

            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> zl_%d = sub(x = c_lo, y = %@)[name = string(\"zl_%d\")];\n", S, S, s, zc, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> pzl_%d = relu(x = zl_%d)[name = string(\"pzl_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> zr_%d = sub(x = %@, y = c_hi)[name = string(\"zr_%d\")];\n", S, S, s, zc, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> pzr_%d = relu(x = zr_%d)[name = string(\"pzr_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> wz_%d = sub(x = pzl_%d, y = pzr_%d)[name = string(\"wz_%d\")];\n", S, S, s, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> fzw_%d = mul(x = wz_%d, y = c_kw)[name = string(\"fzw_%d\")];\n", S, S, s, s, s];

            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> fx_%d = add(x = fxv_%d, y = fxw_%d)[name = string(\"fx_%d\")];\n", S, S, s, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> fy0_%d = add(x = uf_%d, y = c_ng)[name = string(\"fy0_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> fy_%d = add(x = fy0_%d, y = fyw_%d)[name = string(\"fy_%d\")];\n", S, S, s, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> fz_%d = add(x = fzv_%d, y = fzw_%d)[name = string(\"fz_%d\")];\n", S, S, s, s, s, s];

            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vxa_%d = add(x = %@, y = fx_%d)[name = string(\"vxa_%d\")];\n", S, S, s, vxc, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vya_%d = add(x = %@, y = fy_%d)[name = string(\"vya_%d\")];\n", S, S, s, vyc, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vza_%d = add(x = %@, y = fz_%d)[name = string(\"vza_%d\")];\n", S, S, s, vzc, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vxd_%d = mul(x = vxa_%d, y = c_damp)[name = string(\"vxd_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vyd_%d = mul(x = vya_%d, y = c_damp)[name = string(\"vyd_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vzd_%d = mul(x = vza_%d, y = c_damp)[name = string(\"vzd_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vx_%d = clip(alpha = v_lo, beta = v_hi, x = vxd_%d)[name = string(\"vx_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vy_%d = clip(alpha = v_lo, beta = v_hi, x = vyd_%d)[name = string(\"vy_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vz_%d = clip(alpha = v_lo, beta = v_hi, x = vzd_%d)[name = string(\"vz_%d\")];\n", S, S, s, s, s];

            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> dx_%d = mul(x = vx_%d, y = c_dt)[name = string(\"dx_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> dy_%d = mul(x = vy_%d, y = c_dt)[name = string(\"dy_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> dz_%d = mul(x = vz_%d, y = c_dt)[name = string(\"dz_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> xn_%d = add(x = %@, y = dx_%d)[name = string(\"xn_%d\")];\n", S, S, s, xc, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> yn_%d = add(x = %@, y = dy_%d)[name = string(\"yn_%d\")];\n", S, S, s, yc, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> zn_%d = add(x = %@, y = dz_%d)[name = string(\"zn_%d\")];\n", S, S, s, zc, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> x_%d = clip(alpha = p_lo, beta = p_hi, x = xn_%d)[name = string(\"x_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> y_%d = clip(alpha = y_lo, beta = y_hi, x = yn_%d)[name = string(\"y_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> z_%d = clip(alpha = p_lo, beta = p_hi, x = zn_%d)[name = string(\"z_%d\")];\n", S, S, s, s, s];
        }
        int last = substeps - 1;
        [mil appendFormat:@"        tensor<fp16, [1, 6, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (x_%d, y_%d, z_%d, vx_%d, vy_%d, vz_%d))[name = string(\"out_cat\")];\n", S, S, last, last, last, last, last, last];
        [mil appendString:@"    } -> (out);\n}\n"];

        return ane_compile_mil(mil.UTF8String, NULL, 0, (size_t)6 * S * S, errBuf, errBufSize);
    }
}

ANEKernel *physics_compile_hair_strands(int L, int S, int substeps, float dt, float kStretch, float kBend, float damping, float gravity, float windX, float windZ, char *errBuf, size_t errBufSize) {
    if (L <= 0 || S <= 0 || L > 1024 || S > 4096 ||
        !mil_all_finite({dt, kStretch, kBend, damping, gravity, windX, windZ}) || dt <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid hair parameters");
        return NULL;
    }
    substeps = std::max(1, std::min(64, substeps));
    @autoreleasepool {
        float w[3 * 3 * 5 * 1] = {0};
        auto setW = [&](int co, int ci, int y, float v) {
            w[((co * 3 + ci) * 5 + y)] = v;
        };
        float ks = kStretch * dt;
        float kb = kBend * dt;
        float ctr = -(2.0f * ks + 2.0f * kb);
        for (int c = 0; c < 3; c++) {
            setW(c, c, 0, kb);
            setW(c, c, 1, ks);
            setW(c, c, 2, ctr);
            setW(c, c, 3, ks);
            setW(c, c, 4, kb);
        }
        size_t wSize = 0;
        uint8_t *wBlob = mil_make_blob_checked(w, 45, &wSize, errBuf, errBufSize);
        if (!wBlob) return NULL;

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 7, %d, %d]> s_in) {\n", L, S];
        [mil appendString:@"        string pt = const()[name = string(\"pt\"), val = string(\"same\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_dt = const()[name = string(\"c_dt\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_damp = const()[name = string(\"c_damp\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", damping];
        [mil appendFormat:@"        tensor<fp16, [1, 3, 1, 1]> c_ext = const()[name = string(\"c_ext\"), val = tensor<fp16, [1, 3, 1, 1]>([[[[%.6f]], [[%.6f]], [[%.6f]]]])];\n", windX * dt, -gravity * dt, windZ * dt];
        [mil appendString:@"        fp16 p_lo = const()[name = string(\"p_lo\"), val = fp16(-3.5)];\n"];
        [mil appendString:@"        fp16 p_hi = const()[name = string(\"p_hi\"), val = fp16(3.5)];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-12.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(12.0)];\n"];
        [mil appendString:@"        tensor<int32, [4]> b_p = const()[name = string(\"b_p\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> s_p = const()[name = string(\"s_p\"), val = tensor<int32, [4]>([1, 3, %d, %d])];\n", L, S];
        [mil appendString:@"        tensor<int32, [4]> b_v = const()[name = string(\"b_v\"), val = tensor<int32, [4]>([0, 3, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b_m = const()[name = string(\"b_m\"), val = tensor<int32, [4]>([0, 6, 0, 0])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> s_m = const()[name = string(\"s_m\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", L, S];
        [mil appendString:@"        tensor<fp16, [3, 3, 5, 1]> W = const()[name = string(\"W\"), val = tensor<fp16, [3, 3, 5, 1]>(BLOBFILE(path = string(\"@model_path/weights/hair.bin\"), offset = uint64(64)))];\n"];

        [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> p0 = slice_by_size(begin = b_p, size = s_p, x = s_in)[name = string(\"sl_p\")];\n", L, S];
        [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> v0 = slice_by_size(begin = b_v, size = s_p, x = s_in)[name = string(\"sl_v\")];\n", L, S];
        [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> m1 = slice_by_size(begin = b_m, size = s_m, x = s_in)[name = string(\"sl_m\")];\n", L, S];
        [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> m3 = concat(axis = ax1, interleave = fls, values = (m1, m1, m1))[name = string(\"m3\")];\n", L, S];

        for (int i = 0; i < substeps; i++) {
            NSString *pc = (i == 0) ? @"p0" : [NSString stringWithFormat:@"p_%d", i - 1];
            NSString *vc = (i == 0) ? @"v0" : [NSString stringWithFormat:@"v_%d", i - 1];
            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> fs_%d = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W, x = %@)[name = string(\"hconv_%d\")];\n", L, S, i, pc, i];
            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> f_%d = add(x = fs_%d, y = c_ext)[name = string(\"hf_%d\")];\n", L, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> va_%d = add(x = %@, y = f_%d)[name = string(\"hva_%d\")];\n", L, S, i, vc, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> vd_%d = mul(x = va_%d, y = c_damp)[name = string(\"hvd_%d\")];\n", L, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> vm_%d = mul(x = vd_%d, y = m3)[name = string(\"hvm_%d\")];\n", L, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> v_%d = clip(alpha = v_lo, beta = v_hi, x = vm_%d)[name = string(\"hv_%d\")];\n", L, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> dp_%d = mul(x = v_%d, y = c_dt)[name = string(\"hdp_%d\")];\n", L, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> pn_%d = add(x = %@, y = dp_%d)[name = string(\"hpn_%d\")];\n", L, S, i, pc, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> p_%d = clip(alpha = p_lo, beta = p_hi, x = pn_%d)[name = string(\"hp_%d\")];\n", L, S, i, i, i];
        }
        int last = substeps - 1;
        [mil appendFormat:@"        tensor<fp16, [1, 7, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (p_%d, v_%d, m1))[name = string(\"out_cat\")];\n", L, S, last, last];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEWeightBlob wb = {"@model_path/weights/hair.bin", wBlob, wSize};
        ANEKernel *k = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)7 * L * S, errBuf, errBufSize);
        free(wBlob);
        return k;
    }
}
ANEKernel *physics_compile_nbody_gravity_3d(int N, float dt, float G, float eps2, float damping, char *errBuf, size_t errBufSize) {
    if (N <= 0 || N > 4096 || !mil_all_finite({dt, G, eps2, damping}) || dt <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid N-body parameters");
        return NULL;
    }
    @autoreleasepool {
        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 7, 1, %d]> s_in) {\n", N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shC = const()[name = string(\"shC\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendString:@"        tensor<int32, [1]> redAx = const()[name = string(\"redAx\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        for (int c = 0; c < 7; c++) {
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];
        }
        float safeEps2 = fmaxf(eps2, 0.002f);
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_eps2 = const()[name = string(\"c_eps2\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", safeEps2];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_zero = const()[name = string(\"c_zero\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[0.0]]]])];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_m15 = const()[name = string(\"c_m15\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[-1.5]]]])];\n"];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_gdt = const()[name = string(\"c_gdt\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", G * dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_dt = const()[name = string(\"c_dt\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_damp = const()[name = string(\"c_damp\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", damping];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-12.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(12.0)];\n"];
        [mil appendString:@"        fp16 p_lo = const()[name = string(\"p_lo\"), val = fp16(-7.5)];\n"];
        [mil appendString:@"        fp16 p_hi = const()[name = string(\"p_hi\"), val = fp16(7.5)];\n"];
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 inv3_hi = const()[name = string(\"inv3_hi\"), val = fp16(4096.0)];\n"];
        [mil appendString:@"        fp16 w_hi = const()[name = string(\"w_hi\"), val = fp16(16000.0)];\n"];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> x0 = slice_by_size(begin = b0, size = sz1, x = s_in)[name = string(\"sx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> y0 = slice_by_size(begin = b1, size = sz1, x = s_in)[name = string(\"sy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> z0 = slice_by_size(begin = b2, size = sz1, x = s_in)[name = string(\"sz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vx0 = slice_by_size(begin = b3, size = sz1, x = s_in)[name = string(\"svx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vy0 = slice_by_size(begin = b4, size = sz1, x = s_in)[name = string(\"svy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vz0 = slice_by_size(begin = b5, size = sz1, x = s_in)[name = string(\"svz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> mass = slice_by_size(begin = b6, size = sz1, x = s_in)[name = string(\"sm\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> xc = reshape(shape = shC, x = x0)[name = string(\"xc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dx = sub(x = x0, y = xc)[name = string(\"dx\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> yc = reshape(shape = shC, x = y0)[name = string(\"yc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dy = sub(x = y0, y = yc)[name = string(\"dy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> zc = reshape(shape = shC, x = z0)[name = string(\"zc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dz = sub(x = z0, y = zc)[name = string(\"dz\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dx2 = mul(x = dx, y = dx)[name = string(\"dx2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dy2 = mul(x = dy, y = dy)[name = string(\"dy2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dz2 = mul(x = dz, y = dz)[name = string(\"dz2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dxy = add(x = dx2, y = dy2)[name = string(\"dxy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> d2 = add(x = dxy, y = dz2)[name = string(\"d2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> r2s = add(x = d2, y = c_eps2)[name = string(\"r2s\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> inv3_raw = pow(x = r2s, y = c_m15)[name = string(\"inv3_raw\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> inv3 = clip(alpha = z_lo, beta = inv3_hi, x = inv3_raw)[name = string(\"inv3\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> w_raw0 = mul(x = inv3, y = mass)[name = string(\"w_raw0\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> w_raw = clip(alpha = z_lo, beta = w_hi, x = w_raw0)[name = string(\"w_raw\")];\n", N, N];
        [mil appendFormat:@"        tensor<bool, [1, %d, 1, %d]> nz = greater(x = d2, y = c_zero)[name = string(\"nz\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> w = select(a = w_raw, b = c_zero, cond = nz)[name = string(\"w\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> fxp = mul(x = w, y = dx)[name = string(\"fxp\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> fyp = mul(x = w, y = dy)[name = string(\"fyp\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> fzp = mul(x = w, y = dz)[name = string(\"fzp\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> fxr = reduce_sum(axes = redAx, keep_dims = tru, x = fxp)[name = string(\"fxr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> fyr = reduce_sum(axes = redAx, keep_dims = tru, x = fyp)[name = string(\"fyr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> fzr = reduce_sum(axes = redAx, keep_dims = tru, x = fzp)[name = string(\"fzr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fxs = reshape(shape = shW, x = fxr)[name = string(\"fxs\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fys = reshape(shape = shW, x = fyr)[name = string(\"fys\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fzs = reshape(shape = shW, x = fzr)[name = string(\"fzs\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dvx = mul(x = fxs, y = c_gdt)[name = string(\"dvx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dvy = mul(x = fys, y = c_gdt)[name = string(\"dvy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dvz = mul(x = fzs, y = c_gdt)[name = string(\"dvz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vxa = add(x = vx0, y = dvx)[name = string(\"vxa\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vya = add(x = vy0, y = dvy)[name = string(\"vya\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vza = add(x = vz0, y = dvz)[name = string(\"vza\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vxd = mul(x = vxa, y = c_damp)[name = string(\"vxd\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vyd = mul(x = vya, y = c_damp)[name = string(\"vyd\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vzd = mul(x = vza, y = c_damp)[name = string(\"vzd\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vx1 = clip(alpha = v_lo, beta = v_hi, x = vxd)[name = string(\"vx1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vy1 = clip(alpha = v_lo, beta = v_hi, x = vyd)[name = string(\"vy1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vz1 = clip(alpha = v_lo, beta = v_hi, x = vzd)[name = string(\"vz1\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> stx = mul(x = vx1, y = c_dt)[name = string(\"stx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> sty = mul(x = vy1, y = c_dt)[name = string(\"sty\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> stz = mul(x = vz1, y = c_dt)[name = string(\"stz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> xn = add(x = x0, y = stx)[name = string(\"xn\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> yn = add(x = y0, y = sty)[name = string(\"yn\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> zn = add(x = z0, y = stz)[name = string(\"zn\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> x1 = clip(alpha = p_lo, beta = p_hi, x = xn)[name = string(\"x1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> y1 = clip(alpha = p_lo, beta = p_hi, x = yn)[name = string(\"y1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> z1 = clip(alpha = p_lo, beta = p_hi, x = zn)[name = string(\"z1\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 7, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (x1, y1, z1, vx1, vy1, vz1, mass))[name = string(\"out_cat\")];\n", N];
        [mil appendString:@"    } -> (out);\n}\n"];

        return ane_compile_mil(mil.UTF8String, NULL, 0, (size_t)7 * N, errBuf, errBufSize);
    }
}

ANEKernel *physics_compile_fluid_navier_stokes(int S, int substeps, float dt, float visc, float dyeDecay, float buoyancy, char *errBuf, size_t errBufSize) {
    if (S <= 0 || S > 2048 || !mil_all_finite({dt, visc, dyeDecay, buoyancy}) || dt <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid fluid parameters");
        return NULL;
    }
    substeps = std::max(1, std::min(64, substeps));
    @autoreleasepool {
        std::vector<float> wGrad(12 * 6 * 9, 0.0f);
        auto setG = [&](int co, int ci, int y, int x, float v) { wGrad[((co * 6 + ci) * 3 + y) * 3 + x] = v; };
        for (int c = 0; c < 6; c++) {
            setG(c, c, 1, 2,  0.5f);
            setG(c, c, 1, 0, -0.5f);
            setG(6 + c, c, 2, 1,  0.5f);
            setG(6 + c, c, 0, 1, -0.5f);
        }

        std::vector<float> wDiff(6 * 6 * 9, 0.0f);
        auto setD = [&](int co, int ci, int y, int x, float v) { wDiff[((co * 6 + ci) * 3 + y) * 3 + x] = v; };
        for (int c = 0; c < 6; c++) {
            float alpha = (c < 2) ? visc : (c == 2 ? 0.0f : 0.035f);
            float decay = (c < 2) ? 0.996f : (c == 2 ? 0.98f : dyeDecay);
            setD(c, c, 1, 1, (1.0f - 4.0f * alpha) * decay);
            setD(c, c, 0, 1, alpha * decay); setD(c, c, 2, 1, alpha * decay);
            setD(c, c, 1, 0, alpha * decay); setD(c, c, 1, 2, alpha * decay);
        }

        std::vector<float> wPres(1 * 3 * 9, 0.0f);
        auto setP = [&](int ci, int y, int x, float v) { wPres[(ci * 3 + y) * 3 + x] = v; };
        setP(2, 0, 1, 0.245f); setP(2, 2, 1, 0.245f); setP(2, 1, 0, 0.245f); setP(2, 1, 2, 0.245f);
        setP(0, 1, 2, -0.125f); setP(0, 1, 0, +0.125f);
        setP(1, 2, 1, -0.125f); setP(1, 0, 1, +0.125f);

        std::vector<uint64_t> offs;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked({wGrad, wDiff, wPres}, offs, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 6, %d, %d]> s_in) {\n", S, S];
        [mil appendString:@"        string pt = const()[name = string(\"pt\"), val = string(\"same\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendFormat:@"        tensor<fp16, [12, 6, 3, 3]> WG = const()[name = string(\"WG\"), val = tensor<fp16, [12, 6, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n", offs[0]];
        [mil appendFormat:@"        tensor<fp16, [6, 6, 3, 3]> WD = const()[name = string(\"WD\"), val = tensor<fp16, [6, 6, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n", offs[1]];
        [mil appendFormat:@"        tensor<fp16, [1, 3, 3, 3]> WP = const()[name = string(\"WP\"), val = tensor<fp16, [1, 3, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n", offs[2]];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_ndt = const()[name = string(\"c_ndt\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", -dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_buoy = const()[name = string(\"c_buoy\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", -buoyancy * dt];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_pg = const()[name = string(\"c_pg\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[-0.65]]]])];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-2.4)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(2.4)];\n"];
        [mil appendString:@"        fp16 d_lo = const()[name = string(\"d_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 d_hi = const()[name = string(\"d_hi\"), val = fp16(4.0)];\n"];
        [mil appendString:@"        fp16 p_lo = const()[name = string(\"p_lo\"), val = fp16(-3.0)];\n"];
        [mil appendString:@"        fp16 p_hi = const()[name = string(\"p_hi\"), val = fp16(3.0)];\n"];

        [mil appendString:@"        tensor<int32, [4]> b0 = const()[name = string(\"b0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b1 = const()[name = string(\"b1\"), val = tensor<int32, [4]>([0, 1, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b2 = const()[name = string(\"b2\"), val = tensor<int32, [4]>([0, 2, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b3 = const()[name = string(\"b3\"), val = tensor<int32, [4]>([0, 3, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b6 = const()[name = string(\"b6\"), val = tensor<int32, [4]>([0, 6, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b8 = const()[name = string(\"b8\"), val = tensor<int32, [4]>([0, 8, 0, 0])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S, S];
        [mil appendFormat:@"        tensor<int32, [4]> sz3 = const()[name = string(\"sz3\"), val = tensor<int32, [4]>([1, 3, %d, %d])];\n", S, S];
        [mil appendFormat:@"        tensor<int32, [4]> sz6 = const()[name = string(\"sz6\"), val = tensor<int32, [4]>([1, 6, %d, %d])];\n", S, S];

        for (int i = 0; i < substeps; i++) {
            NSString *cur = (i == 0) ? @"s_in" : [NSString stringWithFormat:@"st_%d", i - 1];
            [mil appendFormat:@"        tensor<fp16, [1, 12, %d, %d]> gr_%d = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = WG, x = %@)[name = string(\"gr_%d\")];\n", S, S, i, cur, i];
            [mil appendFormat:@"        tensor<fp16, [1, 6, %d, %d]> df_%d = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = WD, x = %@)[name = string(\"df_%d\")];\n", S, S, i, cur, i];
            [mil appendFormat:@"        tensor<fp16, [1, 6, %d, %d]> gx_%d = slice_by_size(begin = b0, size = sz6, x = gr_%d)[name = string(\"gx_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 6, %d, %d]> gy_%d = slice_by_size(begin = b6, size = sz6, x = gr_%d)[name = string(\"gy_%d\")];\n", S, S, i, i, i];

            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vx_%d = slice_by_size(begin = b0, size = sz1, x = %@)[name = string(\"vx_%d\")];\n", S, S, i, cur, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vy_%d = slice_by_size(begin = b1, size = sz1, x = %@)[name = string(\"vy_%d\")];\n", S, S, i, cur, i];
            [mil appendFormat:@"        tensor<fp16, [1, 6, %d, %d]> ax_%d = mul(x = vx_%d, y = gx_%d)[name = string(\"ax_%d\")];\n", S, S, i, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 6, %d, %d]> ay_%d = mul(x = vy_%d, y = gy_%d)[name = string(\"ay_%d\")];\n", S, S, i, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 6, %d, %d]> ad_%d = add(x = ax_%d, y = ay_%d)[name = string(\"ad_%d\")];\n", S, S, i, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 6, %d, %d]> adt_%d = mul(x = ad_%d, y = c_ndt)[name = string(\"adt_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 6, %d, %d]> ph_%d = add(x = df_%d, y = adt_%d)[name = string(\"ph_%d\")];\n", S, S, i, i, i, i];

            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> vvp_%d = slice_by_size(begin = b0, size = sz3, x = ph_%d)[name = string(\"vvp_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> pn0_%d = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = WP, x = vvp_%d)[name = string(\"pn0_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> p_%d = clip(alpha = p_lo, beta = p_hi, x = pn0_%d)[name = string(\"p_%d\")];\n", S, S, i, i, i];

            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> dpx_%d = slice_by_size(begin = b2, size = sz1, x = gr_%d)[name = string(\"dpx_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> dpy_%d = slice_by_size(begin = b8, size = sz1, x = gr_%d)[name = string(\"dpy_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vx1_%d = slice_by_size(begin = b0, size = sz1, x = ph_%d)[name = string(\"vx1_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vy1_%d = slice_by_size(begin = b1, size = sz1, x = ph_%d)[name = string(\"vy1_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> dr_%d = slice_by_size(begin = b3, size = sz1, x = ph_%d)[name = string(\"dr_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> pxa_%d = mul(x = dpx_%d, y = c_pg)[name = string(\"pxa_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> pya_%d = mul(x = dpy_%d, y = c_pg)[name = string(\"pya_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> by_%d = mul(x = dr_%d, y = c_buoy)[name = string(\"by_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vxn_%d = add(x = vx1_%d, y = pxa_%d)[name = string(\"vxn_%d\")];\n", S, S, i, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vy2_%d = add(x = vy1_%d, y = pya_%d)[name = string(\"vy2_%d\")];\n", S, S, i, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vyn_%d = add(x = vy2_%d, y = by_%d)[name = string(\"vyn_%d\")];\n", S, S, i, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vxc_%d = clip(alpha = v_lo, beta = v_hi, x = vxn_%d)[name = string(\"vxc_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> vyc_%d = clip(alpha = v_lo, beta = v_hi, x = vyn_%d)[name = string(\"vyc_%d\")];\n", S, S, i, i, i];

            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> dye0_%d = slice_by_size(begin = b3, size = sz3, x = ph_%d)[name = string(\"dy0_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 3, %d, %d]> dye_%d = clip(alpha = d_lo, beta = d_hi, x = dye0_%d)[name = string(\"dy_%d\")];\n", S, S, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 6, %d, %d]> st_%d = concat(axis = ax1, interleave = fls, values = (vxc_%d, vyc_%d, p_%d, dye_%d))[name = string(\"st_%d\")];\n", S, S, i, i, i, i, i, i];
        }
        [mil appendFormat:@"    } -> (st_%d);\n}\n", substeps - 1];

        ANEWeightBlob wb = {"@model_path/weights/weight.bin", blob, blobBytes};
        ANEKernel *k = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)6 * S * S, errBuf, errBufSize);
        free(blob);
        return k;
    }
}

ANEKernel *physics_compile_softbody_3d(int substeps, float dt, float kSpring, float damping, float gravity, float floorY, char *errBuf, size_t errBufSize) {
    if (!mil_all_finite({dt, kSpring, damping, gravity, floorY}) || dt <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid softbody parameters");
        return NULL;
    }
    substeps = std::max(1, std::min(64, substeps));
    @autoreleasepool {
        std::vector<float> w3d(24 * 24 * 9, 0.0f);
        auto setW = [&](int co, int ci, int ky, int kx, float v) {
            w3d[((co * 24 + ci) * 3 + ky) * 3 + kx] = v;
        };
        float ks = kSpring * dt;
        float kd = 0.40f * ks;
        for (int axis = 0; axis < 3; axis++) {
            for (int z = 0; z < 8; z++) {
                int co = axis * 8 + z;
                float sumW = 0.0f;
                for (int dz = -1; dz <= 1; dz++) {
                    int nz = z + dz;
                    if (nz < 0 || nz >= 8) continue;
                    int ci = axis * 8 + nz;
                    for (int dy = -1; dy <= 1; dy++) {
                        for (int dx = -1; dx <= 1; dx++) {
                            int manh = abs(dx) + abs(dy) + abs(dz);
                            if (manh == 0) continue;
                            float w = (manh == 1) ? ks : (manh == 2 ? kd : 0.20f * ks);
                            setW(co, ci, dy + 1, dx + 1, w);
                            sumW += w;
                        }
                    }
                }
                setW(co, co, 1, 1, -sumW);
            }
        }
        std::vector<float> restY(8 * 8 * 32, 0.0f);
        for (int z = 0; z < 8; z++)
            for (int y = 0; y < 8; y++)
                for (int x = 0; x < 32; x++)
                    restY[(z * 8 + y) * 32 + x] = -1.05f + (float)y * 0.30f;

        std::vector<float> zeros2k(8 * 8 * 32, 0.0f);
        std::vector<uint64_t> offs;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked({w3d, restY, zeros2k}, offs, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendString:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 48, 8, 32]> s_in) {\n"];
        [mil appendString:@"        string pt = const()[name = string(\"pt\"), val = string(\"same\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendFormat:@"        tensor<fp16, [24, 24, 3, 3]> W3 = const()[name = string(\"W3\"), val = tensor<fp16, [24, 24, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n", offs[0]];
        [mil appendFormat:@"        tensor<fp16, [1, 8, 8, 32]> restY = const()[name = string(\"restY\"), val = tensor<fp16, [1, 8, 8, 32]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n", offs[1]];
        [mil appendFormat:@"        tensor<fp16, [1, 8, 8, 32]> c_z8 = const()[name = string(\"c_z8\"), val = tensor<fp16, [1, 8, 8, 32]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n", offs[2]];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_dt = const()[name = string(\"c_dt\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_damp = const()[name = string(\"c_damp\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", damping];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_ng = const()[name = string(\"c_ng\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", -gravity * dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_flr = const()[name = string(\"c_flr\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", floorY];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_kf = const()[name = string(\"c_kf\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", 420.0f * dt];
        [mil appendString:@"        fp16 p_lo = const()[name = string(\"p_lo\"), val = fp16(-3.8)];\n"];
        [mil appendString:@"        fp16 p_hi = const()[name = string(\"p_hi\"), val = fp16(3.8)];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-12.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(12.0)];\n"];
        [mil appendString:@"        tensor<int32, [4]> b0 = const()[name = string(\"b0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b8 = const()[name = string(\"b8\"), val = tensor<int32, [4]>([0, 8, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b24 = const()[name = string(\"b24\"), val = tensor<int32, [4]>([0, 24, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> sz8 = const()[name = string(\"sz8\"), val = tensor<int32, [4]>([1, 8, 8, 32])];\n"];
        [mil appendString:@"        tensor<int32, [4]> sz24 = const()[name = string(\"sz24\"), val = tensor<int32, [4]>([1, 24, 8, 32])];\n"];

        [mil appendString:@"        tensor<fp16, [1, 24, 8, 32]> p0 = slice_by_size(begin = b0, size = sz24, x = s_in)[name = string(\"sl_p\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 24, 8, 32]> v0 = slice_by_size(begin = b24, size = sz24, x = s_in)[name = string(\"sl_v\")];\n"];

        for (int i = 0; i < substeps; i++) {
            NSString *pc = (i == 0) ? @"p0" : [NSString stringWithFormat:@"p_%d", i - 1];
            NSString *vc = (i == 0) ? @"v0" : [NSString stringWithFormat:@"v_%d", i - 1];
            [mil appendFormat:@"        tensor<fp16, [1, 24, 8, 32]> fs_%d = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W3, x = %@)[name = string(\"fs_%d\")];\n", i, pc, i];
            [mil appendFormat:@"        tensor<fp16, [1, 8, 8, 32]> dy_%d = slice_by_size(begin = b8, size = sz8, x = %@)[name = string(\"dy_%d\")];\n", i, pc, i];
            [mil appendFormat:@"        tensor<fp16, [1, 8, 8, 32]> yw_%d = add(x = restY, y = dy_%d)[name = string(\"yw_%d\")];\n", i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 8, 8, 32]> fl_%d = sub(x = c_flr, y = yw_%d)[name = string(\"fl_%d\")];\n", i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 8, 8, 32]> fp_%d = relu(x = fl_%d)[name = string(\"fp_%d\")];\n", i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 8, 8, 32]> ff_%d = mul(x = fp_%d, y = c_kf)[name = string(\"ff_%d\")];\n", i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 8, 8, 32]> fy_%d = add(x = ff_%d, y = c_ng)[name = string(\"fy_%d\")];\n", i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 24, 8, 32]> fe_%d = concat(axis = ax1, interleave = fls, values = (c_z8, fy_%d, c_z8))[name = string(\"fe_%d\")];\n", i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 24, 8, 32]> ft_%d = add(x = fs_%d, y = fe_%d)[name = string(\"ft_%d\")];\n", i, i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 24, 8, 32]> va_%d = add(x = %@, y = ft_%d)[name = string(\"va_%d\")];\n", i, vc, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 24, 8, 32]> vd_%d = mul(x = va_%d, y = c_damp)[name = string(\"vd_%d\")];\n", i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 24, 8, 32]> v_%d = clip(alpha = v_lo, beta = v_hi, x = vd_%d)[name = string(\"v_%d\")];\n", i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 24, 8, 32]> dp_%d = mul(x = v_%d, y = c_dt)[name = string(\"dp_%d\")];\n", i, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 24, 8, 32]> pn_%d = add(x = %@, y = dp_%d)[name = string(\"pn_%d\")];\n", i, pc, i, i];
            [mil appendFormat:@"        tensor<fp16, [1, 24, 8, 32]> p_%d = clip(alpha = p_lo, beta = p_hi, x = pn_%d)[name = string(\"p_%d\")];\n", i, i, i];
        }
        int last = substeps - 1;
        [mil appendFormat:@"        tensor<fp16, [1, 48, 8, 32]> out = concat(axis = ax1, interleave = fls, values = (p_%d, v_%d))[name = string(\"out_cat\")];\n", last, last];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEWeightBlob wb = {"@model_path/weights/weight.bin", blob, blobBytes};
        ANEKernel *k = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)48 * 8 * 32, errBuf, errBufSize);
        free(blob);
        return k;
    }
}

ANEKernel *physics_compile_ragdoll_swarm_3d(int numRagdolls, float dt, float halfArena, float floorY, float gravity, float kBone, float kCol, float colDamp, float kWall, char *errBuf, size_t errBufSize) {
    if (numRagdolls <= 0 || numRagdolls > 512 ||
        !mil_all_finite({dt, halfArena, floorY, gravity, kBone, kCol, colDamp, kWall}) ||
        dt <= 0.0f || halfArena <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid ragdoll parameters");
        return NULL;
    }
    @autoreleasepool {
        const int J = 8;
        const int N = numRagdolls * J;
        std::vector<float> boneK((size_t)N * (size_t)N, 0.0f);
        std::vector<float> boneR2((size_t)N * (size_t)N, 0.0f);
        auto link = [&](int base, int a, int b, float restLen, float stiff) {
            size_t i = (size_t)(base + a), j = (size_t)(base + b);
            size_t nsz = (size_t)N;
            boneK[i * nsz + j] = boneK[j * nsz + i] = stiff * dt;
            boneR2[i * nsz + j] = boneR2[j * nsz + i] = restLen * restLen;
        };
        for (int r = 0; r < numRagdolls; r++) {
            int b = r * J;
            link(b, 0, 1, 0.42f, kBone);
            link(b, 1, 7, 0.36f, kBone);
            link(b, 7, 2, 0.36f, kBone);
            link(b, 1, 2, 0.70f, kBone * 0.5f);
            link(b, 1, 3, 0.58f, kBone);
            link(b, 1, 4, 0.58f, kBone);
            link(b, 2, 5, 0.68f, kBone);
            link(b, 2, 6, 0.68f, kBone);
        }
        std::vector<uint64_t> offs;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked({boneK, boneR2}, offs, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 8, 1, %d]> s_in) {\n", N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shC = const()[name = string(\"shC\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendString:@"        tensor<int32, [1]> redAx = const()[name = string(\"redAx\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        for (int c = 0; c < 8; c++) {
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];
        }
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> BK = const()[name = string(\"BK\"), val = tensor<fp16, [1, %d, 1, %d]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n", N, N, N, N, offs[0]];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> BR2 = const()[name = string(\"BR2\"), val = tensor<fp16, [1, %d, 1, %d]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n", N, N, N, N, offs[1]];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_kcd = const()[name = string(\"c_kcd\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", kCol * dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_cdd = const()[name = string(\"c_cdd\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", -colDamp * dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_kwd = const()[name = string(\"c_kwd\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", kWall * dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_half = const()[name = string(\"c_half\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", halfArena];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_nhalf = const()[name = string(\"c_nhalf\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", -halfArena];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_flr = const()[name = string(\"c_flr\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", floorY];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_ceil = const()[name = string(\"c_ceil\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", floorY + 8.0f];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_ngdt = const()[name = string(\"c_ngdt\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", -gravity * dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_dt = const()[name = string(\"c_dt\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", dt];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_adamp = const()[name = string(\"c_adamp\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[0.992]]]])];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_40 = const()[name = string(\"c_40\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[40.0]]]])];\n"];
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 s_lo = const()[name = string(\"s_lo\"), val = fp16(-2.5)];\n"];
        [mil appendString:@"        fp16 s_hi = const()[name = string(\"s_hi\"), val = fp16(2.5)];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-15.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(15.0)];\n"];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> x0 = slice_by_size(begin = b0, size = sz1, x = s_in)[name = string(\"sx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> y0 = slice_by_size(begin = b1, size = sz1, x = s_in)[name = string(\"sy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> z0 = slice_by_size(begin = b2, size = sz1, x = s_in)[name = string(\"sz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vx0 = slice_by_size(begin = b3, size = sz1, x = s_in)[name = string(\"svx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vy0 = slice_by_size(begin = b4, size = sz1, x = s_in)[name = string(\"svy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vz0 = slice_by_size(begin = b5, size = sz1, x = s_in)[name = string(\"svz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> rad = slice_by_size(begin = b6, size = sz1, x = s_in)[name = string(\"sr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> invm = slice_by_size(begin = b7, size = sz1, x = s_in)[name = string(\"sm\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> xc = reshape(shape = shC, x = x0)[name = string(\"xc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dx = sub(x = xc, y = x0)[name = string(\"dx\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> yc = reshape(shape = shC, x = y0)[name = string(\"yc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dy = sub(x = yc, y = y0)[name = string(\"dy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> zc = reshape(shape = shC, x = z0)[name = string(\"zc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dz = sub(x = zc, y = z0)[name = string(\"dz\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dx2 = mul(x = dx, y = dx)[name = string(\"dx2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dy2 = mul(x = dy, y = dy)[name = string(\"dy2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dz2 = mul(x = dz, y = dz)[name = string(\"dz2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dxy = add(x = dx2, y = dy2)[name = string(\"dxy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> d2 = add(x = dxy, y = dz2)[name = string(\"d2\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> rc = reshape(shape = shC, x = rad)[name = string(\"rc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rsum = add(x = rc, y = rad)[name = string(\"rsum\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rsum2 = mul(x = rsum, y = rsum)[name = string(\"rsum2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> mg = sub(x = rsum2, y = d2)[name = string(\"mg\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ov = relu(x = mg)[name = string(\"ov\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> fcol = mul(x = ov, y = c_kcd)[name = string(\"fcol\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> berr0 = sub(x = BR2, y = d2)[name = string(\"berr0\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> berr = clip(alpha = s_lo, beta = s_hi, x = berr0)[name = string(\"berr\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> fbone = mul(x = berr, y = BK)[name = string(\"fbone\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ktot = add(x = fcol, y = fbone)[name = string(\"ktot\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> fxp = mul(x = ktot, y = dx)[name = string(\"fxp\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> fyp = mul(x = ktot, y = dy)[name = string(\"fyp\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> fzp = mul(x = ktot, y = dz)[name = string(\"fzp\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> fxr = reduce_sum(axes = redAx, keep_dims = tru, x = fxp)[name = string(\"fxr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> fyr = reduce_sum(axes = redAx, keep_dims = tru, x = fyp)[name = string(\"fyr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> fzr = reduce_sum(axes = redAx, keep_dims = tru, x = fzp)[name = string(\"fzr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fx_el = reshape(shape = shW, x = fxr)[name = string(\"fxel\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fy_el = reshape(shape = shW, x = fyr)[name = string(\"fyel\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fz_el = reshape(shape = shW, x = fzr)[name = string(\"fzel\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ov40 = mul(x = ov, y = c_40)[name = string(\"ov40\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> tb0 = add(x = ov40, y = BK)[name = string(\"tb0\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> touch = clip(alpha = z_lo, beta = o_hi, x = tb0)[name = string(\"touch\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> vxc = reshape(shape = shC, x = vx0)[name = string(\"vxc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rvx = sub(x = vxc, y = vx0)[name = string(\"rvx\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> vyc = reshape(shape = shC, x = vy0)[name = string(\"vyc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rvy = sub(x = vyc, y = vy0)[name = string(\"rvy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> vzc = reshape(shape = shC, x = vz0)[name = string(\"vzc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rvz = sub(x = vzc, y = vz0)[name = string(\"rvz\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dpx = mul(x = touch, y = rvx)[name = string(\"dpx\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dpy = mul(x = touch, y = rvy)[name = string(\"dpy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dpz = mul(x = touch, y = rvz)[name = string(\"dpz\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> dpxr = reduce_sum(axes = redAx, keep_dims = tru, x = dpx)[name = string(\"dpxr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> dpyr = reduce_sum(axes = redAx, keep_dims = tru, x = dpy)[name = string(\"dpyr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> dpzr = reduce_sum(axes = redAx, keep_dims = tru, x = dpz)[name = string(\"dpzr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dpxs = reshape(shape = shW, x = dpxr)[name = string(\"dpxs\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dpys = reshape(shape = shW, x = dpyr)[name = string(\"dpys\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dpzs = reshape(shape = shW, x = dpzr)[name = string(\"dpzs\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fx_dp = mul(x = dpxs, y = c_cdd)[name = string(\"fxdp\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fy_dp = mul(x = dpys, y = c_cdd)[name = string(\"fydp\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fz_dp = mul(x = dpzs, y = c_cdd)[name = string(\"fzdp\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> limHi = sub(x = c_half, y = rad)[name = string(\"lhi\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> limLo = add(x = c_nhalf, y = rad)[name = string(\"llo\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> mxl = sub(x = limLo, y = x0)[name = string(\"mxl\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pxl = relu(x = mxl)[name = string(\"pxl\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> mxr = sub(x = x0, y = limHi)[name = string(\"mxr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pxr = relu(x = mxr)[name = string(\"pxr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> wx = sub(x = pxl, y = pxr)[name = string(\"wx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fx_w = mul(x = wx, y = c_kwd)[name = string(\"fxw\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> mzl = sub(x = limLo, y = z0)[name = string(\"mzl\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pzl = relu(x = mzl)[name = string(\"pzl\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> mzr = sub(x = z0, y = limHi)[name = string(\"mzr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pzr = relu(x = mzr)[name = string(\"pzr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> wz = sub(x = pzl, y = pzr)[name = string(\"wz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fz_w = mul(x = wz, y = c_kwd)[name = string(\"fzw\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> yFlr = add(x = c_flr, y = rad)[name = string(\"yflr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> yCeil = sub(x = c_ceil, y = rad)[name = string(\"yceil\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> myb = sub(x = yFlr, y = y0)[name = string(\"myb\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pyb = relu(x = myb)[name = string(\"pyb\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> myt = sub(x = y0, y = yCeil)[name = string(\"myt\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pyt = relu(x = myt)[name = string(\"pyt\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> wy = sub(x = pyb, y = pyt)[name = string(\"wy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fy_w = mul(x = wy, y = c_kwd)[name = string(\"fyw\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> invmPos = relu(x = invm)[name = string(\"invmPos\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> isDyn0 = mul(x = invmPos, y = c_40)[name = string(\"isDyn0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> isDyn = clip(alpha = z_lo, beta = o_hi, x = isDyn0)[name = string(\"isDyn\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fx0 = add(x = fx_el, y = fx_dp)[name = string(\"fx0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fx1 = add(x = fx0, y = fx_w)[name = string(\"fx1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fxm = mul(x = fx1, y = invmPos)[name = string(\"fxm\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fy0 = add(x = fy_el, y = fy_dp)[name = string(\"fy0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fy1 = add(x = fy0, y = fy_w)[name = string(\"fy1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fym = mul(x = fy1, y = invmPos)[name = string(\"fym\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fyg = mul(x = c_ngdt, y = isDyn)[name = string(\"fyg\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fy2 = add(x = fym, y = fyg)[name = string(\"fy2\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fz0 = add(x = fz_el, y = fz_dp)[name = string(\"fz0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fz1 = add(x = fz0, y = fz_w)[name = string(\"fz1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fzm = mul(x = fz1, y = invmPos)[name = string(\"fzm\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vxa = add(x = vx0, y = fxm)[name = string(\"vxa\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vya = add(x = vy0, y = fy2)[name = string(\"vya\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vza = add(x = vz0, y = fzm)[name = string(\"vza\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vxd0 = mul(x = vxa, y = c_adamp)[name = string(\"vxd0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vyd0 = mul(x = vya, y = c_adamp)[name = string(\"vyd0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vzd0 = mul(x = vza, y = c_adamp)[name = string(\"vzd0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vxd = mul(x = vxd0, y = isDyn)[name = string(\"vxd\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vyd = mul(x = vyd0, y = isDyn)[name = string(\"vyd\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vzd = mul(x = vzd0, y = isDyn)[name = string(\"vzd\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vx1 = clip(alpha = v_lo, beta = v_hi, x = vxd)[name = string(\"vx1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vy1 = clip(alpha = v_lo, beta = v_hi, x = vyd)[name = string(\"vy1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vz1 = clip(alpha = v_lo, beta = v_hi, x = vzd)[name = string(\"vz1\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> stx = mul(x = vx1, y = c_dt)[name = string(\"stx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> sty = mul(x = vy1, y = c_dt)[name = string(\"sty\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> stz = mul(x = vz1, y = c_dt)[name = string(\"stz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> x1 = add(x = x0, y = stx)[name = string(\"x1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> y1 = add(x = y0, y = sty)[name = string(\"y1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> z1 = add(x = z0, y = stz)[name = string(\"z1\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 8, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (x1, y1, z1, vx1, vy1, vz1, rad, invm))[name = string(\"out_cat\")];\n", N];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEWeightBlob wb = {"@model_path/weights/weight.bin", blob, blobBytes};
        ANEKernel *k = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)8 * N, errBuf, errBufSize);
        free(blob);
        return k;
    }
}

ANEKernel *physics_compile_gameplay_world_3d(int N, float dt, float halfArena, float floorY, float gravity, float kCol, float colDamp, float kWall, float airDamp, float floorFric, float impactThresh, float dmgScale, char *errBuf, size_t errBufSize) {
    if (N <= 0 || N > 4096 ||
        !mil_all_finite({dt, halfArena, floorY, gravity, kCol, colDamp, kWall, airDamp, floorFric, impactThresh, dmgScale}) ||
        dt <= 0.0f || halfArena <= 0.0f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid gameplay world parameters");
        return NULL;
    }
    @autoreleasepool {
        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 10, 1, %d]> s_in) {\n", N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shC = const()[name = string(\"shC\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendString:@"        tensor<int32, [1]> redAx = const()[name = string(\"redAx\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        for (int c = 0; c < 9; c++) {
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];
        }
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_kcd = const()[name = string(\"c_kcd\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", kCol * dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_cdd = const()[name = string(\"c_cdd\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", -colDamp * dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_kwd = const()[name = string(\"c_kwd\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", kWall * dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_half = const()[name = string(\"c_half\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", halfArena];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_nhalf = const()[name = string(\"c_nhalf\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", -halfArena];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_flr = const()[name = string(\"c_flr\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", floorY];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_ceil = const()[name = string(\"c_ceil\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", floorY + 8.5f];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_ngdt = const()[name = string(\"c_ngdt\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", -gravity * dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_dt = const()[name = string(\"c_dt\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", dt];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_adamp = const()[name = string(\"c_adamp\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", airDamp];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_fric = const()[name = string(\"c_fric\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", floorFric];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_ithr = const()[name = string(\"c_ithr\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", impactThresh];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> c_dmgs = const()[name = string(\"c_dmgs\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", dmgScale];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_one = const()[name = string(\"c_one\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[1.0]]]])];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_20 = const()[name = string(\"c_20\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[20.0]]]])];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_40 = const()[name = string(\"c_40\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[40.0]]]])];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_100 = const()[name = string(\"c_100\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[100.0]]]])];\n"];
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 v_lo = const()[name = string(\"v_lo\"), val = fp16(-18.0)];\n"];
        [mil appendString:@"        fp16 v_hi = const()[name = string(\"v_hi\"), val = fp16(18.0)];\n"];
        [mil appendString:@"        fp16 rv_hi = const()[name = string(\"rv_hi\"), val = fp16(60000.0)];\n"];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> x0 = slice_by_size(begin = b0, size = sz1, x = s_in)[name = string(\"sx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> y0 = slice_by_size(begin = b1, size = sz1, x = s_in)[name = string(\"sy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> z0 = slice_by_size(begin = b2, size = sz1, x = s_in)[name = string(\"sz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vx0 = slice_by_size(begin = b3, size = sz1, x = s_in)[name = string(\"svx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vy0 = slice_by_size(begin = b4, size = sz1, x = s_in)[name = string(\"svy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vz0 = slice_by_size(begin = b5, size = sz1, x = s_in)[name = string(\"svz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> rad = slice_by_size(begin = b6, size = sz1, x = s_in)[name = string(\"sr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> invm = slice_by_size(begin = b7, size = sz1, x = s_in)[name = string(\"sm\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> hp0 = slice_by_size(begin = b8, size = sz1, x = s_in)[name = string(\"shp\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> xc = reshape(shape = shC, x = x0)[name = string(\"xc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dx = sub(x = xc, y = x0)[name = string(\"dx\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> yc = reshape(shape = shC, x = y0)[name = string(\"yc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dy = sub(x = yc, y = y0)[name = string(\"dy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> zc = reshape(shape = shC, x = z0)[name = string(\"zc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dz = sub(x = zc, y = z0)[name = string(\"dz\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dx2 = mul(x = dx, y = dx)[name = string(\"dx2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dy2 = mul(x = dy, y = dy)[name = string(\"dy2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dz2 = mul(x = dz, y = dz)[name = string(\"dz2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dxy = add(x = dx2, y = dy2)[name = string(\"dxy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> d2 = add(x = dxy, y = dz2)[name = string(\"d2\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> rc = reshape(shape = shC, x = rad)[name = string(\"rc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rsum = add(x = rc, y = rad)[name = string(\"rsum\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rsum2 = mul(x = rsum, y = rsum)[name = string(\"rsum2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> mg = sub(x = rsum2, y = d2)[name = string(\"mg\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ov = relu(x = mg)[name = string(\"ov\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ov40 = mul(x = ov, y = c_40)[name = string(\"ov40\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> touch = clip(alpha = z_lo, beta = o_hi, x = ov40)[name = string(\"touch\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> fxp = mul(x = ov, y = dx)[name = string(\"fxp\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> fyp = mul(x = ov, y = dy)[name = string(\"fyp\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> fzp = mul(x = ov, y = dz)[name = string(\"fzp\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> fxr = reduce_sum(axes = redAx, keep_dims = tru, x = fxp)[name = string(\"fxr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> fyr = reduce_sum(axes = redAx, keep_dims = tru, x = fyp)[name = string(\"fyr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> fzr = reduce_sum(axes = redAx, keep_dims = tru, x = fzp)[name = string(\"fzr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fxs = reshape(shape = shW, x = fxr)[name = string(\"fxs\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fys = reshape(shape = shW, x = fyr)[name = string(\"fys\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fzs = reshape(shape = shW, x = fzr)[name = string(\"fzs\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fx_el = mul(x = fxs, y = c_kcd)[name = string(\"fxel\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fy_el = mul(x = fys, y = c_kcd)[name = string(\"fyel\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fz_el = mul(x = fzs, y = c_kcd)[name = string(\"fzel\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> vxc = reshape(shape = shC, x = vx0)[name = string(\"vxc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rvx = sub(x = vxc, y = vx0)[name = string(\"rvx\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> vyc = reshape(shape = shC, x = vy0)[name = string(\"vyc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rvy = sub(x = vyc, y = vy0)[name = string(\"rvy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> vzc = reshape(shape = shC, x = vz0)[name = string(\"vzc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rvz = sub(x = vzc, y = vz0)[name = string(\"rvz\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dpx = mul(x = touch, y = rvx)[name = string(\"dpx\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dpy = mul(x = touch, y = rvy)[name = string(\"dpy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dpz = mul(x = touch, y = rvz)[name = string(\"dpz\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> dpxr = reduce_sum(axes = redAx, keep_dims = tru, x = dpx)[name = string(\"dpxr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> dpyr = reduce_sum(axes = redAx, keep_dims = tru, x = dpy)[name = string(\"dpyr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> dpzr = reduce_sum(axes = redAx, keep_dims = tru, x = dpz)[name = string(\"dpzr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dpxs = reshape(shape = shW, x = dpxr)[name = string(\"dpxs\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dpys = reshape(shape = shW, x = dpyr)[name = string(\"dpys\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dpzs = reshape(shape = shW, x = dpzr)[name = string(\"dpzs\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fx_dp = mul(x = dpxs, y = c_cdd)[name = string(\"fxdp\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fy_dp = mul(x = dpys, y = c_cdd)[name = string(\"fydp\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fz_dp = mul(x = dpzs, y = c_cdd)[name = string(\"fzdp\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rvx2 = mul(x = rvx, y = rvx)[name = string(\"rvx2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rvy2 = mul(x = rvy, y = rvy)[name = string(\"rvy2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rvz2 = mul(x = rvz, y = rvz)[name = string(\"rvz2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rvxy = add(x = rvx2, y = rvy2)[name = string(\"rvxy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rv2_raw = add(x = rvxy, y = rvz2)[name = string(\"rv2_raw\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rv2 = clip(alpha = z_lo, beta = rv_hi, x = rv2_raw)[name = string(\"rv2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> impp = mul(x = touch, y = rv2)[name = string(\"impp\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> impr = reduce_sum(axes = redAx, keep_dims = tru, x = impp)[name = string(\"impr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> imps = reshape(shape = shW, x = impr)[name = string(\"imps\")];\n", N];

        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_skin = const()[name = string(\"c_skin\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[0.14]]]])];\n"];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rsk = add(x = rsum, y = c_skin)[name = string(\"rsk\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rsk2 = mul(x = rsk, y = rsk)[name = string(\"rsk2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> msk = sub(x = rsk2, y = d2)[name = string(\"msk\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ovsk = relu(x = msk)[name = string(\"ovsk\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ovs40 = mul(x = ovsk, y = c_40)[name = string(\"ovs40\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> nearT = clip(alpha = z_lo, beta = o_hi, x = ovs40)[name = string(\"neart\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dyp = relu(x = dy)[name = string(\"dyp\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dyp20 = mul(x = dyp, y = c_20)[name = string(\"dyp20\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> above = clip(alpha = z_lo, beta = o_hi, x = dyp20)[name = string(\"above\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> supP = mul(x = nearT, y = above)[name = string(\"supp\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> supR = reduce_sum(axes = redAx, keep_dims = tru, x = supP)[name = string(\"supr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> onObj = reshape(shape = shW, x = supR)[name = string(\"onobj\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> limHi = sub(x = c_half, y = rad)[name = string(\"lhi\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> limLo = add(x = c_nhalf, y = rad)[name = string(\"llo\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> mxl = sub(x = limLo, y = x0)[name = string(\"mxl\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pxl = relu(x = mxl)[name = string(\"pxl\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> mxr = sub(x = x0, y = limHi)[name = string(\"mxr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pxr = relu(x = mxr)[name = string(\"pxr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> wx = sub(x = pxl, y = pxr)[name = string(\"wx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fx_w = mul(x = wx, y = c_kwd)[name = string(\"fxw\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> mzl = sub(x = limLo, y = z0)[name = string(\"mzl\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pzl = relu(x = mzl)[name = string(\"pzl\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> mzr = sub(x = z0, y = limHi)[name = string(\"mzr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pzr = relu(x = mzr)[name = string(\"pzr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> wz = sub(x = pzl, y = pzr)[name = string(\"wz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fz_w = mul(x = wz, y = c_kwd)[name = string(\"fzw\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> yFlr = add(x = c_flr, y = rad)[name = string(\"yflr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> yCeil = sub(x = c_ceil, y = rad)[name = string(\"yceil\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> myb = sub(x = yFlr, y = y0)[name = string(\"myb\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pyb = relu(x = myb)[name = string(\"pyb\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> myt = sub(x = y0, y = yCeil)[name = string(\"myt\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pyt = relu(x = myt)[name = string(\"pyt\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> wy = sub(x = pyb, y = pyt)[name = string(\"wy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fy_w = mul(x = wy, y = c_kwd)[name = string(\"fyw\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> pyb40 = mul(x = pyb, y = c_40)[name = string(\"pyb40\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> onFlr = clip(alpha = z_lo, beta = o_hi, x = pyb40)[name = string(\"onflr\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> grd0 = add(x = onFlr, y = onObj)[name = string(\"grd0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> grounded = clip(alpha = z_lo, beta = o_hi, x = grd0)[name = string(\"grd\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> frAmt = mul(x = grounded, y = c_fric)[name = string(\"framt\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> frMul = sub(x = c_one, y = frAmt)[name = string(\"frmul\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> m100 = mul(x = invm, y = c_100)[name = string(\"m100\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> isDyn = clip(alpha = z_lo, beta = o_hi, x = m100)[name = string(\"isdyn\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> gravV = mul(x = isDyn, y = c_ngdt)[name = string(\"gravv\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> impM = sub(x = imps, y = c_ithr)[name = string(\"impm\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> impR = relu(x = impM)[name = string(\"impr2\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dmg0 = mul(x = impR, y = c_dmgs)[name = string(\"dmg0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dmg = mul(x = dmg0, y = isDyn)[name = string(\"dmg\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> hpM = sub(x = hp0, y = dmg)[name = string(\"hpm\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> hp1 = relu(x = hpM)[name = string(\"hp1\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fx0 = add(x = fx_el, y = fx_dp)[name = string(\"fx0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fx1 = add(x = fx0, y = fx_w)[name = string(\"fx1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dvx = mul(x = fx1, y = invm)[name = string(\"dvx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fy0 = add(x = fy_el, y = fy_dp)[name = string(\"fy0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fy1 = add(x = fy0, y = fy_w)[name = string(\"fy1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dvy0 = mul(x = fy1, y = invm)[name = string(\"dvy0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dvy = add(x = dvy0, y = gravV)[name = string(\"dvy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fz0 = add(x = fz_el, y = fz_dp)[name = string(\"fz0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fz1 = add(x = fz0, y = fz_w)[name = string(\"fz1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dvz = mul(x = fz1, y = invm)[name = string(\"dvz\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vxa = add(x = vx0, y = dvx)[name = string(\"vxa\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vya = add(x = vy0, y = dvy)[name = string(\"vya\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vza = add(x = vz0, y = dvz)[name = string(\"vza\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vxd = mul(x = vxa, y = c_adamp)[name = string(\"vxd\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vyd = mul(x = vya, y = c_adamp)[name = string(\"vyd\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vzd = mul(x = vza, y = c_adamp)[name = string(\"vzd\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vxf = mul(x = vxd, y = frMul)[name = string(\"vxf\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vzf = mul(x = vzd, y = frMul)[name = string(\"vzf\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vxs = mul(x = vxf, y = isDyn)[name = string(\"vxs\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vys = mul(x = vyd, y = isDyn)[name = string(\"vys\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vzs = mul(x = vzf, y = isDyn)[name = string(\"vzs\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vx1 = clip(alpha = v_lo, beta = v_hi, x = vxs)[name = string(\"vx1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vy1 = clip(alpha = v_lo, beta = v_hi, x = vys)[name = string(\"vy1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vz1 = clip(alpha = v_lo, beta = v_hi, x = vzs)[name = string(\"vz1\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> stx = mul(x = vx1, y = c_dt)[name = string(\"stx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> sty = mul(x = vy1, y = c_dt)[name = string(\"sty\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> stz = mul(x = vz1, y = c_dt)[name = string(\"stz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> x1 = add(x = x0, y = stx)[name = string(\"x1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> y1 = add(x = y0, y = sty)[name = string(\"y1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> z1 = add(x = z0, y = stz)[name = string(\"z1\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 10, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (x1, y1, z1, vx1, vy1, vz1, rad, invm, hp1, grounded))[name = string(\"out_cat\")];\n", N];
        [mil appendString:@"    } -> (out);\n}\n"];

        return ane_compile_mil(mil.UTF8String, NULL, 0, (size_t)10 * N, errBuf, errBufSize);
    }
}

ANEKernel *physics_compile_raycast_batch_3d(int N, char *errBuf, size_t errBufSize) {
    if (N <= 0 || N > 2048) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "raycast_batch_3d requires 1 <= N <= 2048");
        return NULL;
    }
    @autoreleasepool {
        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 10, 1, %d]> s_in) {\n", N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shC = const()[name = string(\"shC\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendString:@"        tensor<int32, [1]> redObj = const()[name = string(\"redObj\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendString:@"        tensor<int32, [1]> redRay = const()[name = string(\"redRay\"), val = tensor<int32, [1]>([1])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        for (int c = 0; c < 10; c++) {
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];
        }
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_half = const()[name = string(\"c_half\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[0.5]]]])];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_miss = const()[name = string(\"c_miss\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[100.0]]]])];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_maxt = const()[name = string(\"c_maxt\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[99.5]]]])];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_eps = const()[name = string(\"c_eps\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[0.001]]]])];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_200 = const()[name = string(\"c_200\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[200.0]]]])];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_50 = const()[name = string(\"c_50\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[50.0]]]])];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_tol = const()[name = string(\"c_tol\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[0.08]]]])];\n"];
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> cx = slice_by_size(begin = b0, size = sz1, x = s_in)[name = string(\"scx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> cy = slice_by_size(begin = b1, size = sz1, x = s_in)[name = string(\"scy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> cz = slice_by_size(begin = b2, size = sz1, x = s_in)[name = string(\"scz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> rad = slice_by_size(begin = b3, size = sz1, x = s_in)[name = string(\"srad\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> ox = slice_by_size(begin = b4, size = sz1, x = s_in)[name = string(\"sox\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> oy = slice_by_size(begin = b5, size = sz1, x = s_in)[name = string(\"soy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> oz = slice_by_size(begin = b6, size = sz1, x = s_in)[name = string(\"soz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dx = slice_by_size(begin = b7, size = sz1, x = s_in)[name = string(\"sdx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dy = slice_by_size(begin = b8, size = sz1, x = s_in)[name = string(\"sdy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dz = slice_by_size(begin = b9, size = sz1, x = s_in)[name = string(\"sdz\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> adx = abs(x = dx)[name = string(\"adx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> ady = abs(x = dy)[name = string(\"ady\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> adz = abs(x = dz)[name = string(\"adz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> amxy = maximum(x = adx, y = ady)[name = string(\"amxy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> amax = maximum(x = amxy, y = adz)[name = string(\"amax\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dscale = add(x = amax, y = c_eps)[name = string(\"dscale\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> qx = real_div(x = dx, y = dscale)[name = string(\"qx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> qy = real_div(x = dy, y = dscale)[name = string(\"qy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> qz = real_div(x = dz, y = dscale)[name = string(\"qz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dx2 = mul(x = qx, y = qx)[name = string(\"dx2\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dy2 = mul(x = qy, y = qy)[name = string(\"dy2\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dz2 = mul(x = qz, y = qz)[name = string(\"dz2\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dxy2 = add(x = dx2, y = dy2)[name = string(\"dxy2\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dze = add(x = dz2, y = c_eps)[name = string(\"dze\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dlen2 = add(x = dxy2, y = dze)[name = string(\"dlen2\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> dlen = sqrt(x = dlen2)[name = string(\"dlen\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> ndx = real_div(x = qx, y = dlen)[name = string(\"ndx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> ndy = real_div(x = qy, y = dlen)[name = string(\"ndy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> ndz = real_div(x = qz, y = dlen)[name = string(\"ndz\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> oxc = reshape(shape = shC, x = ox)[name = string(\"oxc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> oyc = reshape(shape = shC, x = oy)[name = string(\"oyc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> ozc = reshape(shape = shC, x = oz)[name = string(\"ozc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> dxc = reshape(shape = shC, x = ndx)[name = string(\"dxc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> dyc = reshape(shape = shC, x = ndy)[name = string(\"dyc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> dzc = reshape(shape = shC, x = ndz)[name = string(\"dzc\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> lx = sub(x = cx, y = oxc)[name = string(\"lx\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ly = sub(x = cy, y = oyc)[name = string(\"ly\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> lz = sub(x = cz, y = ozc)[name = string(\"lz\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> px = mul(x = lx, y = dxc)[name = string(\"px\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> py = mul(x = ly, y = dyc)[name = string(\"py\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> pz = mul(x = lz, y = dzc)[name = string(\"pz\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> pxy = add(x = px, y = py)[name = string(\"pxy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> tca = add(x = pxy, y = pz)[name = string(\"tca\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> tpos = relu(x = tca)[name = string(\"tpos\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> tdx = mul(x = tpos, y = dxc)[name = string(\"tdx\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> tdy = mul(x = tpos, y = dyc)[name = string(\"tdy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> tdz = mul(x = tpos, y = dzc)[name = string(\"tdz\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ppx = sub(x = lx, y = tdx)[name = string(\"ppx\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ppy = sub(x = ly, y = tdy)[name = string(\"ppy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ppz = sub(x = lz, y = tdz)[name = string(\"ppz\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ppx2 = mul(x = ppx, y = ppx)[name = string(\"ppx2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ppy2 = mul(x = ppy, y = ppy)[name = string(\"ppy2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ppz2 = mul(x = ppz, y = ppz)[name = string(\"ppz2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ppxy2 = add(x = ppx2, y = ppy2)[name = string(\"ppxy2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> d2 = add(x = ppxy2, y = ppz2)[name = string(\"d2\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> r2 = mul(x = rad, y = rad)[name = string(\"r2\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> mg = sub(x = r2, y = d2)[name = string(\"mg\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> mgp = relu(x = mg)[name = string(\"mgp\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> mge = add(x = mgp, y = c_eps)[name = string(\"mge\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> thc = sqrt(x = mge)[name = string(\"thc\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ten0 = sub(x = tpos, y = thc)[name = string(\"ten0\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> t_ent = relu(x = ten0)[name = string(\"tent\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> mg200 = mul(x = mgp, y = c_200)[name = string(\"mg200\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> h1 = clip(alpha = z_lo, beta = o_hi, x = mg200)[name = string(\"h1\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> tc50 = mul(x = tpos, y = c_50)[name = string(\"tc50\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> h2 = clip(alpha = z_lo, beta = o_hi, x = tc50)[name = string(\"h2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> trng = sub(x = c_maxt, y = t_ent)[name = string(\"trng\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> trp = relu(x = trng)[name = string(\"trp\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> tr200 = mul(x = trp, y = c_200)[name = string(\"tr200\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> h3 = clip(alpha = z_lo, beta = o_hi, x = tr200)[name = string(\"h3\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> h12 = mul(x = h1, y = h2)[name = string(\"h12\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> hit = mul(x = h12, y = h3)[name = string(\"hit\")];\n", N, N];

        [mil appendFormat:@"        tensor<bool, [1, %d, 1, %d]> hitb = greater(x = hit, y = c_half)[name = string(\"hitb\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> tcand = select(a = t_ent, b = c_miss, cond = hitb)[name = string(\"tcand\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> tminC = reduce_min(axes = redObj, keep_dims = tru, x = tcand)[name = string(\"tminc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> closestT = reshape(shape = shW, x = tminC)[name = string(\"ct\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> rhitC = reduce_max(axes = redObj, keep_dims = tru, x = hit)[name = string(\"rhitc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> rayHit = reshape(shape = shW, x = rhitC)[name = string(\"rhit\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> dtmin = sub(x = tcand, y = tminC)[name = string(\"dtmin\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> wmg = sub(x = c_tol, y = dtmin)[name = string(\"wmg\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> wmp = relu(x = wmg)[name = string(\"wmp\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> wm200 = mul(x = wmp, y = c_200)[name = string(\"wm200\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> isWin0 = clip(alpha = z_lo, beta = o_hi, x = wm200)[name = string(\"iswin0\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> isWin = mul(x = isWin0, y = hit)[name = string(\"iswin\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> objHit = reduce_max(axes = redRay, keep_dims = tru, x = isWin)[name = string(\"objhit\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> hdx = mul(x = ndx, y = closestT)[name = string(\"hdx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> hdy = mul(x = ndy, y = closestT)[name = string(\"hdy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> hdz = mul(x = ndz, y = closestT)[name = string(\"hdz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> hitX = add(x = ox, y = hdx)[name = string(\"hitx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> hitY = add(x = oy, y = hdy)[name = string(\"hity\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> hitZ = add(x = oz, y = hdz)[name = string(\"hitz\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 10, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (closestT, rayHit, objHit, hitX, hitY, hitZ, rad, dx, dy, dz))[name = string(\"out_cat\")];\n", N];
        [mil appendString:@"    } -> (out);\n}\n"];

        return ane_compile_mil(mil.UTF8String, NULL, 0, (size_t)10 * N, errBuf, errBufSize);
    }
}

ANEKernel *physics_compile_pond_wave_2d(int size, int substeps, float damping, float c2, float ripplePower, float rippleRadius, char *errBuf, size_t errBufSize) {
    if (size <= 0 || !mil_all_finite({damping, c2, ripplePower, rippleRadius}) ||
        damping <= 0.5f || damping > 0.9995f || c2 <= 0.005f || c2 > 0.35f ||
        rippleRadius <= 0.005f || rippleRadius > 0.5f) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Invalid pond wave parameters");
        return NULL;
    }
    int S = mil_align32_bounded(size, 1024);
    if (S == 0) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Pond wave grid size out of range");
        return NULL;
    }
    int steps = std::max(1, std::min(8, substeps));
    float pPow = std::clamp(ripplePower, 0.0f, 0.35f);
    float pRad = std::clamp(rippleRadius, 0.012f, 0.35f);
    float invPR2 = 1.0f / (pRad * pRad);
    @autoreleasepool {
        std::vector<float> wWave(2 * 2 * 3 * 3, 0.0f);
        auto setW = [&](int co, int ci, int y, int x, float v) {
            wWave[((co * 2 + ci) * 3 + y) * 3 + x] = v;
        };
        float card = c2 * 0.80f * damping;
        float diag = c2 * 0.20f * damping;
        setW(0, 0, 0, 1, card); setW(0, 0, 2, 1, card);
        setW(0, 0, 1, 0, card); setW(0, 0, 1, 2, card);
        setW(0, 0, 0, 0, diag); setW(0, 0, 0, 2, diag);
        setW(0, 0, 2, 0, diag); setW(0, 0, 2, 2, diag);
        setW(0, 0, 1, 1, (2.0f - 4.0f * (c2 * 0.80f) - 4.0f * (c2 * 0.20f)) * damping);
        setW(0, 1, 1, 1, -1.0f * damping);
        setW(1, 0, 1, 1, 1.0f);

        std::vector<float> wGrad(2 * 9, 0.0f);
        const float sxk[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
        const float syk[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};
        for (int i = 0; i < 9; i++) {
            wGrad[i] = sxk[i] * 0.125f;
            wGrad[9 + i] = syk[i] * 0.125f;
        }

        size_t plane = (size_t)S * (size_t)S;
        std::vector<float> gxy(2 * plane, 0.0f);
        for (int y = 0; y < S; y++) {
            float ny = -1.0f + 2.0f * ((float)y + 0.5f) / (float)S;
            for (int x = 0; x < S; x++) {
                float nx = -1.0f + 2.0f * ((float)x + 0.5f) / (float)S;
                size_t cell = (size_t)y * (size_t)S + (size_t)x;
                gxy[cell] = nx;
                gxy[plane + cell] = ny;
            }
        }
        std::vector<float> zBias(2, 0.0f);

        std::vector<std::vector<float>> chunks = {wWave, wGrad, gxy, zBias};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = mil_pack_chunks_checked(chunks, offsets, &blobBytes, errBuf, errBufSize);
        if (!blob) return NULL;
        ANEWeightBlob wb = {"@model_path/weights/pond_wave.bin", blob, blobBytes};

        char S1[40], S2[40];
        snprintf(S1, sizeof(S1), "[1, 1, %d, %d]", S, S);
        snprintf(S2, sizeof(S2), "[1, 2, %d, %d]", S, S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<" MIL_OPSET ">(tensor<fp16, [1, 5, %d, %d]> a_state, tensor<fp16, [1, 1, 1, 32]> b_cmd, tensor<fp16, [1, 1, 1, 32]> c_ext) {\n", S, S];
        [mil appendString:@"        string pt = const()[name = string(\"pt\"), val = string(\"same\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        tensor<int32, [4]> b_u0 = const()[name = string(\"b_u0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b_u1 = const()[name = string(\"b_u1\"), val = tensor<int32, [4]>([0, 1, 0, 0])];\n"];
        [mil appendString:@"        tensor<int32, [4]> b_m = const()[name = string(\"b_m\"), val = tensor<int32, [4]>([0, 2, 0, 0])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> s_1 = const()[name = string(\"s_1\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S, S];
        [mil appendString:@"        tensor<int32, [4]> szc = const()[name = string(\"szc\"), val = tensor<int32, [4]>([1, 1, 1, 1])];\n"];
        for (int c = 0; c < 32; c++) {
            const bool needCmd = (c == 2 || c == 3 || c == 5 || c == 6 || c == 7 || c == 8 || c == 12 || c == 13 || c == 14);
            const bool needExt = ((c % 4) != 3);
            if (needCmd || needExt) {
                [mil appendFormat:@"        tensor<int32, [4]> cb%d = const()[name = string(\"cb%d\"), val = tensor<int32, [4]>([0, 0, 0, %d])];\n", c, c, c];
            }
        }
        [mil appendFormat:@"        tensor<fp16, [2, 2, 3, 3]> W = const()[name = string(\"W\"), val = tensor<fp16, [2, 2, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/pond_wave.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[0]];
        [mil appendFormat:@"        tensor<fp16, [2, 1, 3, 3]> Wg = const()[name = string(\"Wg\"), val = tensor<fp16, [2, 1, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/pond_wave.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[1]];
        [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> gxy = const()[name = string(\"gxy\"), val = tensor<fp16, [1, 2, %d, %d]>(BLOBFILE(path = string(\"@model_path/weights/pond_wave.bin\"), offset = uint64(%llu)))];\n", S, S, S, S, (unsigned long long)offsets[2]];
        [mil appendFormat:@"        tensor<fp16, [2]> zB = const()[name = string(\"zB\"), val = tensor<fp16, [2]>(BLOBFILE(path = string(\"@model_path/weights/pond_wave.bin\"), offset = uint64(%llu)))];\n", (unsigned long long)offsets[3]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_zero", 0.0f);
        addC("c_one", 1.0f);
        addC("c_neg1", -1.0f);
        addC("c_beps", 0.0005f);
        addC("c_inv_pr2", invPR2);
        addC("c_nppow", -pPow);
        addC("c_k1x", 31.0f); addC("c_k1y", -15.5f); addC("c_w1", 2.0f); addC("c_a1", 0.48f);
        addC("c_k2x", 12.0f); addC("c_k2y", 41.0f);  addC("c_w2", 2.5f); addC("c_a2", 0.34f);
        addC("c_k3x", -26.0f); addC("c_k3y", 32.0f); addC("c_w3", 3.0f); addC("c_a3", 0.18f);

        [mil appendString:@"        fp16 c_hi = const()[name = string(\"c_hi\"), val = fp16(1.25)];\n"];
        [mil appendString:@"        fp16 c_lo = const()[name = string(\"c_lo\"), val = fp16(-1.25)];\n"];
        [mil appendString:@"        fp16 k_hi = const()[name = string(\"k_hi\"), val = fp16(0.25)];\n"];
        [mil appendString:@"        fp16 k_lo = const()[name = string(\"k_lo\"), val = fp16(-0.25)];\n"];
        [mil appendString:@"        fp16 r_lo = const()[name = string(\"r_lo\"), val = fp16(0.025)];\n"];
        [mil appendString:@"        fp16 r_hi = const()[name = string(\"r_hi\"), val = fp16(0.35)];\n"];
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 d2_hi = const()[name = string(\"d2_hi\"), val = fp16(0.25)];\n"];
        [mil appendString:@"        fp16 b_hi = const()[name = string(\"b_hi\"), val = fp16(0.18)];\n"];
        [mil appendString:@"        fp16 bt_lo = const()[name = string(\"bt_lo\"), val = fp16(-4096.0)];\n"];
        [mil appendString:@"        fp16 bt_hi = const()[name = string(\"bt_hi\"), val = fp16(4096.0)];\n"];

        [mil appendFormat:@"        tensor<fp16, %s> u0 = slice_by_size(begin = b_u0, size = s_1, x = a_state)[name = string(\"sl_u0\")];\n", S1];
        [mil appendFormat:@"        tensor<fp16, %s> u1 = slice_by_size(begin = b_u1, size = s_1, x = a_state)[name = string(\"sl_u1\")];\n", S1];
        [mil appendFormat:@"        tensor<fp16, %s> mask = slice_by_size(begin = b_m, size = s_1, x = a_state)[name = string(\"sl_m\")];\n", S1];
        [mil appendFormat:@"        tensor<fp16, %s> mask2 = concat(axis = ax1, interleave = fls, values = (mask, mask))[name = string(\"m2\")];\n", S2];
        [mil appendFormat:@"        tensor<fp16, %s> gx = slice_by_size(begin = b_u0, size = s_1, x = gxy)[name = string(\"gx\")];\n", S1];
        [mil appendFormat:@"        tensor<fp16, %s> gy = slice_by_size(begin = b_u1, size = s_1, x = gxy)[name = string(\"gy\")];\n", S1];

        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_bx = slice_by_size(begin = cb2, size = szc, x = b_cmd)[name = string(\"c_bx\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_by = slice_by_size(begin = cb3, size = szc, x = b_cmd)[name = string(\"c_by\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_bp = slice_by_size(begin = cb5, size = szc, x = b_cmd)[name = string(\"c_bp\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_br = slice_by_size(begin = cb6, size = szc, x = b_cmd)[name = string(\"c_br\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_ba = slice_by_size(begin = cb7, size = szc, x = b_cmd)[name = string(\"c_ba\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_bt = slice_by_size(begin = cb8, size = szc, x = b_cmd)[name = string(\"c_bt\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_wx = slice_by_size(begin = cb12, size = szc, x = b_cmd)[name = string(\"c_wx\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_wy = slice_by_size(begin = cb13, size = szc, x = b_cmd)[name = string(\"c_wy\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_wz = slice_by_size(begin = cb14, size = szc, x = b_cmd)[name = string(\"c_wz\")];\n"];

        MilSSA B(mil);
        NSString *u0In = B.clip(S1, @"u0", "c_lo", "c_hi");
        NSString *u1In = B.clip(S1, @"u1", "c_lo", "c_hi");
        NSString *zeroS1 = B.bin("mul", S1, @"gx", @"c_zero");
        NSString *rCl = B.clip_cmd(S1, zeroS1, @"c_br", "r_lo", "r_hi");
        NSString *r2 = B.bin("add", S1, B.bin("mul", S1, rCl, rCl), @"c_beps");
        NSString *bpCl = B.clip_cmd(S1, zeroS1, @"c_bp", "k_lo", "k_hi");
        NSString *wzCl = B.clip_cmd(S1, zeroS1, @"c_wz", "k_lo", "k_hi");

        NSString *dx1 = B.bin("sub", S1, @"gx", @"c_bx");
        NSString *dy1 = B.bin("sub", S1, @"gy", @"c_by");
        NSString *d1 = B.bin("add", S1, B.bin("mul", S1, dx1, dx1), B.bin("mul", S1, dy1, dy1));
        NSString *f1 = B.un("relu", S1, B.one_minus(S1, B.bin("real_div", S1, d1, r2), @"c_neg1", @"c_one"));
        NSString *impTotal = B.bin("mul", S1, B.bin("mul", S1, f1, f1), bpCl);

        NSString *dx2 = B.bin("sub", S1, @"gx", @"c_wx");
        NSString *dy2 = B.bin("sub", S1, @"gy", @"c_wy");
        NSString *d2 = B.bin("add", S1, B.bin("mul", S1, dx2, dx2), B.bin("mul", S1, dy2, dy2));
        NSString *f2 = B.un("relu", S1, B.one_minus(S1, B.bin("real_div", S1, d2, r2), @"c_neg1", @"c_one"));
        impTotal = B.bin("add", S1, impTotal, B.bin("mul", S1, B.bin("mul", S1, f2, f2), wzCl));

        for (int slot = 0; slot < 8; slot++) {
            NSString *sx = [NSString stringWithFormat:@"ex_%d", slot];
            NSString *sy = [NSString stringWithFormat:@"ey_%d", slot];
            NSString *sa = [NSString stringWithFormat:@"ea_%d", slot];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %@ = slice_by_size(begin = cb%d, size = szc, x = c_ext)[name = string(\"%@\")];\n", sx, slot * 4 + 0, sx];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %@ = slice_by_size(begin = cb%d, size = szc, x = c_ext)[name = string(\"%@\")];\n", sy, slot * 4 + 1, sy];
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %@ = slice_by_size(begin = cb%d, size = szc, x = c_ext)[name = string(\"%@\")];\n", sa, slot * 4 + 2, sa];
            NSString *ampCl = B.clip_cmd(S1, zeroS1, sa, "z_lo", "o_hi");
            NSString *ampPow = B.bin("mul", S1, ampCl, @"c_nppow");
            NSString *pdx = B.bin("sub", S1, @"gx", sx);
            NSString *pdy = B.bin("sub", S1, @"gy", sy);
            NSString *pd2 = B.clip(S1, B.bin("add", S1, B.bin("mul", S1, pdx, pdx), B.bin("mul", S1, pdy, pdy)), "z_lo", "d2_hi");
            NSString *pf = B.un("relu", S1, B.one_minus(S1, B.bin("mul", S1, pd2, @"c_inv_pr2"), @"c_neg1", @"c_one"));
            NSString *pbell = B.bin("mul", S1, pf, pf);
            impTotal = B.bin("add", S1, impTotal, B.bin("mul", S1, pbell, ampPow));
        }

        NSString *u0Inj = B.clip(S1, B.bin("mul", S1, B.bin("add", S1, u0In, impTotal), @"mask"), "c_lo", "c_hi");
        [mil appendFormat:@"        tensor<fp16, %s> uv0 = concat(axis = ax1, interleave = fls, values = (%@, %@))[name = string(\"uv0\")];\n", S2, u0Inj, u1In];

        for (int i = 0; i < steps; i++) {
            NSString *inp = (i == 0) ? @"uv0" : [NSString stringWithFormat:@"uvm_%d", i - 1];
            [mil appendFormat:@"        tensor<fp16, %s> uv_c_%d = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W, x = %@)[name = string(\"wconv_%d\")];\n", S2, i, inp, i];
            [mil appendFormat:@"        tensor<fp16, %s> uv_cl_%d = clip(alpha = c_lo, beta = c_hi, x = uv_c_%d)[name = string(\"wclip_%d\")];\n", S2, i, i, i];
            [mil appendFormat:@"        tensor<fp16, %s> uvm_%d = mul(x = uv_cl_%d, y = mask2)[name = string(\"wmask_%d\")];\n", S2, i, i, i];
        }

        [mil appendFormat:@"        tensor<fp16, %s> u_fin = slice_by_size(begin = b_u0, size = s_1, x = uvm_%d)[name = string(\"u_fin\")];\n", S1, steps - 1];
        NSString *bAmp = B.clip_cmd(S1, zeroS1, @"c_ba", "z_lo", "b_hi");
        NSString *bTime = B.clip_cmd(S1, zeroS1, @"c_bt", "bt_lo", "bt_hi");
        NSString *ph1 = B.bin("sub", S1, B.bin("add", S1, B.bin("mul", S1, @"gx", @"c_k1x"), B.bin("mul", S1, @"gy", @"c_k1y")), B.bin("mul", S1, bTime, @"c_w1"));
        NSString *ph2 = B.bin("sub", S1, B.bin("add", S1, B.bin("mul", S1, @"gx", @"c_k2x"), B.bin("mul", S1, @"gy", @"c_k2y")), B.bin("mul", S1, bTime, @"c_w2"));
        NSString *ph3 = B.bin("sub", S1, B.bin("add", S1, B.bin("mul", S1, @"gx", @"c_k3x"), B.bin("mul", S1, @"gy", @"c_k3y")), B.bin("mul", S1, bTime, @"c_w3"));
        NSString *bMix = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, B.un("sin", S1, ph1), @"c_a1"), B.bin("mul", S1, B.un("sin", S1, ph2), @"c_a2")), B.bin("mul", S1, B.un("sin", S1, ph3), @"c_a3"));
        NSString *uBreezeRaw = B.bin("mul", S1, B.bin("mul", S1, bMix, bAmp), @"mask");
        NSString *uBreeze = B.sel(S1, uBreezeRaw, zeroS1, B.cmp("greater", S1, bAmp, @"c_beps"));
        NSString *uGradSrc = B.clip(S1, B.bin("add", S1, @"u_fin", uBreeze), "c_lo", "c_hi");

        [mil appendFormat:@"        tensor<fp16, %s> grad_raw = conv(bias = zB, dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wg, x = %@)[name = string(\"grad_conv\")];\n", S2, uGradSrc];
        [mil appendFormat:@"        tensor<fp16, %s> grad_cl = clip(alpha = c_lo, beta = c_hi, x = grad_raw)[name = string(\"grad_cl\")];\n", S2];
        [mil appendFormat:@"        tensor<fp16, %s> grad_m = mul(x = grad_cl, y = mask2)[name = string(\"grad_m\")];\n", S2];
        [mil appendFormat:@"        tensor<fp16, [1, 5, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (uvm_%d, mask, grad_m))[name = string(\"out_cat\")];\n", S, S, steps - 1];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *k = ane_compile_mil_ex(mil.UTF8String, &wb, 1, (size_t)5 * S * S, 32, 32, 0, errBuf, errBufSize);
        free(blob);
        return k;
    }
}

