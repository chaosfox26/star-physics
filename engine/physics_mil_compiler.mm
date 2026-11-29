#import "physics_mil_compiler.h"
#import <Foundation/Foundation.h>
#import <vector>
#import <stdlib.h>

static const char *MIL_HEADER =
    "program(1.3)\n"
    "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n"
    "{\n";

ANEKernel *physics_compile_wave_tank(int S, int substeps, float damping, float c2, char *errBuf, size_t errBufSize) {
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
        uint8_t *blob = ane_make_fp16_blob(w, 36, &blobSize);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 3, %d, %d]> x) {\n", S, S];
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

ANEKernel *physics_compile_cloth_mesh(int N, int substeps, float dt, float kSpring, float damping, float gravity, float windZ, char *errBuf, size_t errBufSize) {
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
        uint8_t *wBlob = ane_make_fp16_blob(w, 81, &wSize);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 7, %d, %d]> x) {\n", N, N];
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
    @autoreleasepool {
        float d2Thresh = (2.0f * radius) * (2.0f * radius);
        float wallLim = halfArena - radius;
        float kColDt = kCol * dt;
        float kWallDt = kWall * dt;
        float negGravDt = -gravity * dt;

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 4, 1, %d]> s_in) {\n", N];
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

        auto align64 = [](size_t v) -> size_t { return (v + 63) & ~(size_t)63; };
        size_t off0 = 64;
        size_t off1 = off0 + 64 + align64(36 * sizeof(uint16_t));
        size_t off2 = off1 + 64 + align64(9 * sizeof(uint16_t));
        size_t totalSz = off2 + 64 + align64(36 * sizeof(uint16_t));
        uint8_t *packed = (uint8_t *)calloc(1, totalSz);
        *(uint32_t *)(packed + 0) = 3;
        *(uint32_t *)(packed + 4) = 2;
        auto writeChunk = [&](size_t chunkOff, const float *vals, size_t cnt) {
            size_t dBytes = cnt * sizeof(uint16_t);
            *(uint32_t *)(packed + chunkOff + 0) = 0xDEADBEEF;
            *(uint32_t *)(packed + chunkOff + 4) = 2;
            *(uint64_t *)(packed + chunkOff + 8) = (uint64_t)dBytes;
            *(uint64_t *)(packed + chunkOff + 16) = (uint64_t)(chunkOff + 64);
            __fp16 *dst = (__fp16 *)(packed + chunkOff + 64);
            for (size_t i = 0; i < cnt; i++) dst[i] = (__fp16)vals[i];
        };
        writeChunk(off0, wWave, 36);
        writeChunk(off1, wImpact, 9);
        writeChunk(off2, wThermal, 36);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 6, %d, %d]> s_in) {\n", S, S];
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

        [mil appendFormat:@"        tensor<fp16, [2, 2, 3, 3]> W_wave = const()[name = string(\"W_wave\"), val = tensor<fp16, [2, 2, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n", off0];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 3, 3]> W_imp = const()[name = string(\"W_imp\"), val = tensor<fp16, [1, 1, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n", off1];
        [mil appendFormat:@"        tensor<fp16, [2, 2, 3, 3]> W_thm = const()[name = string(\"W_thm\"), val = tensor<fp16, [2, 2, 3, 3]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n", off2];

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
    @autoreleasepool {
        float kColDt = kCol * dt;
        float kWallDt = kWall * dt;
        float negGravDt = -gravity * dt;
        float cDampDt = colDamp * dt;

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 8, 1, %d]> s_in) {\n", N];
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
    @autoreleasepool {
        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 6, %d, %d]> s_in) {\n", S, S];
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
        [mil appendString:@"        fp16 p_lo = const()[name = string(\"p_lo\"), val = fp16(-3.95)];\n"];
        [mil appendString:@"        fp16 p_hi = const()[name = string(\"p_hi\"), val = fp16(3.95)];\n"];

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
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> y_%d = clip(alpha = p_lo, beta = p_hi, x = yn_%d)[name = string(\"y_%d\")];\n", S, S, s, s, s];
            [mil appendFormat:@"        tensor<fp16, [1, 1, %d, %d]> z_%d = clip(alpha = p_lo, beta = p_hi, x = zn_%d)[name = string(\"z_%d\")];\n", S, S, s, s, s];
        }
        int last = substeps - 1;
        [mil appendFormat:@"        tensor<fp16, [1, 6, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (x_%d, y_%d, z_%d, vx_%d, vy_%d, vz_%d))[name = string(\"out_cat\")];\n", S, S, last, last, last, last, last, last];
        [mil appendString:@"    } -> (out);\n}\n"];

        return ane_compile_mil(mil.UTF8String, NULL, 0, (size_t)6 * S * S, errBuf, errBufSize);
    }
}

ANEKernel *physics_compile_hair_strands(int L, int S, int substeps, float dt, float kStretch, float kBend, float damping, float gravity, float windX, float windZ, char *errBuf, size_t errBufSize) {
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
        uint8_t *wBlob = ane_make_fp16_blob(w, 45, &wSize);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 7, %d, %d]> s_in) {\n", L, S];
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

static uint8_t *pack_multi_fp16_chunks(const std::vector<std::vector<float>> &chunks, std::vector<uint64_t> &outOffsets, size_t *outBytes) {
    outOffsets.clear();
    size_t cur = 64;
    for (const auto &v : chunks) {
        cur = (cur + 63) & ~(size_t)63;
        outOffsets.push_back((uint64_t)cur);
        cur += 64 + v.size() * sizeof(uint16_t);
    }
    cur = (cur + 63) & ~(size_t)63;
    uint8_t *buf = (uint8_t *)calloc(1, cur);
    *(uint32_t *)(buf + 0) = 1;
    *(uint32_t *)(buf + 4) = 2;
    for (size_t c = 0; c < chunks.size(); c++) {
        size_t off = (size_t)outOffsets[c];
        size_t dataBytes = chunks[c].size() * sizeof(uint16_t);
        *(uint32_t *)(buf + off + 0) = 0xDEADBEEF;
        *(uint32_t *)(buf + off + 4) = 2;
        *(uint64_t *)(buf + off + 8) = (uint64_t)dataBytes;
        *(uint64_t *)(buf + off + 16) = (uint64_t)(off + 64);
        uint16_t *dst = (uint16_t *)(buf + off + 64);
        for (size_t i = 0; i < chunks[c].size(); i++) {
            __fp16 h = (__fp16)chunks[c][i];
            memcpy(&dst[i], &h, 2);
        }
    }
    if (outBytes) *outBytes = cur;
    return buf;
}

ANEKernel *physics_compile_nbody_gravity_3d(int N, float dt, float G, float eps2, float damping, char *errBuf, size_t errBufSize) {
    @autoreleasepool {
        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 7, 1, %d]> s_in) {\n", N];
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
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> inv3 = pow(x = r2s, y = c_m15)[name = string(\"inv3\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> w_raw = mul(x = inv3, y = mass)[name = string(\"w_raw\")];\n", N, N];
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
        uint8_t *blob = pack_multi_fp16_chunks({wGrad, wDiff, wPres}, offs, &blobBytes);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 6, %d, %d]> s_in) {\n", S, S];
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
        uint8_t *blob = pack_multi_fp16_chunks({w3d, restY, zeros2k}, offs, &blobBytes);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendString:@"    func main<ios18>(tensor<fp16, [1, 48, 8, 32]> s_in) {\n"];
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
    @autoreleasepool {
        const int J = 8;
        const int N = numRagdolls * J;
        std::vector<float> boneK(N * N, 0.0f);
        std::vector<float> boneR2(N * N, 0.0f);
        auto link = [&](int base, int a, int b, float restLen, float stiff) {
            int i = base + a, j = base + b;
            boneK[i * N + j] = boneK[j * N + i] = stiff * dt;
            boneR2[i * N + j] = boneR2[j * N + i] = restLen * restLen;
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
        uint8_t *blob = pack_multi_fp16_chunks({boneK, boneR2}, offs, &blobBytes);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 8, 1, %d]> s_in) {\n", N];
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

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fx0 = add(x = fx_el, y = fx_dp)[name = string(\"fx0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fx1 = add(x = fx0, y = fx_w)[name = string(\"fx1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fy0 = add(x = fy_el, y = fy_dp)[name = string(\"fy0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fy1 = add(x = fy0, y = fy_w)[name = string(\"fy1\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fy2 = add(x = fy1, y = c_ngdt)[name = string(\"fy2\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fz0 = add(x = fz_el, y = fz_dp)[name = string(\"fz0\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> fz1 = add(x = fz0, y = fz_w)[name = string(\"fz1\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vxa = add(x = vx0, y = fx1)[name = string(\"vxa\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vya = add(x = vy0, y = fy2)[name = string(\"vya\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vza = add(x = vz0, y = fz1)[name = string(\"vza\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vxd = mul(x = vxa, y = c_adamp)[name = string(\"vxd\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vyd = mul(x = vya, y = c_adamp)[name = string(\"vyd\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> vzd = mul(x = vza, y = c_adamp)[name = string(\"vzd\")];\n", N];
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
    @autoreleasepool {
        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 10, 1, %d]> s_in) {\n", N];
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
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> rv2 = add(x = rvxy, y = rvz2)[name = string(\"rv2\")];\n", N, N];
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
    @autoreleasepool {
        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 10, 1, %d]> s_in) {\n", N];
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
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_one = const()[name = string(\"c_one\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[1.0]]]])];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_miss = const()[name = string(\"c_miss\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[100.0]]]])];\n"];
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

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> oxc = reshape(shape = shC, x = ox)[name = string(\"oxc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> oyc = reshape(shape = shC, x = oy)[name = string(\"oyc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> ozc = reshape(shape = shC, x = oz)[name = string(\"ozc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> dxc = reshape(shape = shC, x = dx)[name = string(\"dxc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> dyc = reshape(shape = shC, x = dy)[name = string(\"dyc\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, 1]> dzc = reshape(shape = shC, x = dz)[name = string(\"dzc\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> lx = sub(x = cx, y = oxc)[name = string(\"lx\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ly = sub(x = cy, y = oyc)[name = string(\"ly\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> lz = sub(x = cz, y = ozc)[name = string(\"lz\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> px = mul(x = lx, y = dxc)[name = string(\"px\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> py = mul(x = ly, y = dyc)[name = string(\"py\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> pz = mul(x = lz, y = dzc)[name = string(\"pz\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> pxy = add(x = px, y = py)[name = string(\"pxy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> tca = add(x = pxy, y = pz)[name = string(\"tca\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> tpos = relu(x = tca)[name = string(\"tpos\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> lx2 = mul(x = lx, y = lx)[name = string(\"lx2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ly2 = mul(x = ly, y = ly)[name = string(\"ly2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> lz2 = mul(x = lz, y = lz)[name = string(\"lz2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> lxy = add(x = lx2, y = ly2)[name = string(\"lxy\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> l2 = add(x = lxy, y = lz2)[name = string(\"l2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> tp2 = mul(x = tpos, y = tpos)[name = string(\"tp2\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> d2raw = sub(x = l2, y = tp2)[name = string(\"d2raw\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> d2 = relu(x = d2raw)[name = string(\"d2\")];\n", N, N];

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
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> hit = mul(x = h1, y = h2)[name = string(\"hit\")];\n", N, N];

        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> nhit = sub(x = c_one, y = hit)[name = string(\"nhit\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> ta = mul(x = hit, y = t_ent)[name = string(\"ta\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> tb = mul(x = nhit, y = c_miss)[name = string(\"tb\")];\n", N, N];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> tcand = add(x = ta, y = tb)[name = string(\"tcand\")];\n", N, N];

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

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> hdx = mul(x = dx, y = closestT)[name = string(\"hdx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> hdy = mul(x = dy, y = closestT)[name = string(\"hdy\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> hdz = mul(x = dz, y = closestT)[name = string(\"hdz\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> hitX = add(x = ox, y = hdx)[name = string(\"hitx\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> hitY = add(x = oy, y = hdy)[name = string(\"hity\")];\n", N];
        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> hitZ = add(x = oz, y = hdz)[name = string(\"hitz\")];\n", N];

        [mil appendFormat:@"        tensor<fp16, [1, 10, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (closestT, rayHit, objHit, hitX, hitY, hitZ, rad, dx, dy, dz))[name = string(\"out_cat\")];\n", N];
        [mil appendString:@"    } -> (out);\n}\n"];

        return ane_compile_mil(mil.UTF8String, NULL, 0, (size_t)10 * N, errBuf, errBufSize);
    }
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
};

ANEKernel *physics_compile_obb_3d(int N, float dt, float halfArena, float floorY, float gravity, float kFloor, float dFloor, float kFric, float kCol, float dCol, float dTan, float linDamp, float angDamp, char *errBuf, size_t errBufSize) {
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
        uint8_t *blob = pack_multi_fp16_chunks({sx, sy, sz, notSelf}, offs, &blobBytes);

        char S1[32], S8[32], SM1[32], SMN[32];
        snprintf(S1,  sizeof(S1),  "[1, 1, 1, %d]", N);
        snprintf(S8,  sizeof(S8),  "[1, 8, 1, %d]", N);
        snprintf(SM1, sizeof(SM1), "[1, %d, 1, 1]", M);
        snprintf(SMN, sizeof(SMN), "[1, %d, 1, %d]", M, N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 17, 1, %d]> s_in) {\n", N];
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
        NSString *ffyc = B.bin("mul", S8, B.un("relu", S8, B.bin("sub", S8, B.bin("mul", S8, fpen, @"c_kf"), B.bin("mul", S8, vcy, @"c_df"))), fhit);
        NSString *ffxf = B.bin("mul", S8, B.bin("mul", S8, vcx, @"c_fr"), fhit);
        NSString *ffzf = B.bin("mul", S8, B.bin("mul", S8, vcz, @"c_fr"), fhit);

        NSString *wxl = B.un("relu", S8, B.bin("sub", S8, @"c_nha", cx));
        NSString *wxr = B.un("relu", S8, B.bin("sub", S8, cx, @"c_ha"));
        NSString *fwx = B.bin("mul", S8, B.bin("sub", S8, wxl, wxr), @"c_kf");
        NSString *wzl = B.un("relu", S8, B.bin("sub", S8, @"c_nha", cz));
        NSString *wzr = B.un("relu", S8, B.bin("sub", S8, cz, @"c_ha"));
        NSString *fwz = B.bin("mul", S8, B.bin("sub", S8, wzl, wzr), @"c_kf");
        NSString *ffxc = B.bin("add", S8, ffxf, fwx);
        NSString *ffzc = B.bin("add", S8, ffzf, fwz);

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
        NSString *fpx = B.bin("sub", SMN, B.bin("mul", SMN, fnP, nx), B.bin("mul", SMN, vtx, tmul));
        NSString *fpy = B.bin("sub", SMN, B.bin("mul", SMN, fnP, ny), B.bin("mul", SMN, vty, tmul));
        NSString *fpz = B.bin("sub", SMN, B.bin("mul", SMN, fnP, nz), B.bin("mul", SMN, vtz, tmul));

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
    if (numTris > 0 && !tris) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Null triangle array");
        return NULL;
    }
    @autoreleasepool {
        int T = ((numTris + 31) / 32) * 32;
        if (T < 32) T = 32;
        std::vector<float> v0x(T, 0), v0y(T, -500), v0z(T, 0);
        std::vector<float> e1x(T, 0), e1y(T, 0), e1z(T, 0);
        std::vector<float> e2x(T, 0), e2y(T, 0), e2z(T, 0);
        std::vector<float> tnx(T, 0), tny(T, 1), tnz(T, 0);
        for (int i = 0; i < numTris; i++) {
            float ax = tris[i].v0[0], ay = tris[i].v0[1], az = tris[i].v0[2];
            float bx = tris[i].v1[0], by = tris[i].v1[1], bz = tris[i].v1[2];
            float cx = tris[i].v2[0], cy = tris[i].v2[1], cz = tris[i].v2[2];
            float u1 = bx - ax, u2 = by - ay, u3 = bz - az;
            float w1 = cx - ax, w2 = cy - ay, w3 = cz - az;
            float nx = u2*w3 - u3*w2, ny = u3*w1 - u1*w3, nz = u1*w2 - u2*w1;
            float nl = sqrtf(nx*nx + ny*ny + nz*nz) + 1e-6f;
            v0x[i] = ax; v0y[i] = ay; v0z[i] = az;
            e1x[i] = u1; e1y[i] = u2; e1z[i] = u3;
            e2x[i] = w1; e2y[i] = w2; e2z[i] = w3;
            tnx[i] = nx / nl; tny[i] = ny / nl; tnz[i] = nz / nl;
        }
        std::vector<uint64_t> offs;
        size_t blobBytes = 0;
        uint8_t *blob = pack_multi_fp16_chunks({v0x,v0y,v0z, e1x,e1y,e1z, e2x,e2y,e2z, tnx,tny,tnz}, offs, &blobBytes);

        char SR[32], SR1[32], SRT[32], ST[32];
        snprintf(SR,  sizeof(SR),  "[1, 1, 1, %d]", R);
        snprintf(SR1, sizeof(SR1), "[1, %d, 1, 1]", R);
        snprintf(SRT, sizeof(SRT), "[1, %d, 1, %d]", R, T);
        snprintf(ST,  sizeof(ST),  "[1, 1, 1, %d]", T);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 8, 1, %d]> s_in) {\n", R];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        tensor<int32, [1]> redT = const()[name = string(\"redT\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shR1 = const()[name = string(\"shR1\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", R];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", R];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", R];
        for (int c = 0; c < 6; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

        const char *tNames[12] = {"v0x","v0y","v0z","e1x","e1y","e1z","e2x","e2y","e2z","tnx","tny","tnz"};
        for (int i = 0; i < 12; i++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = const()[name = string(\"%s\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n",
             ST, tNames[i], tNames[i], ST, offs[i]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_one", 1.0f); addC("c_one_e", 1.004f); addC("c_miss", 100.0f); addC("c_eps", 0.0005f);
        addC("c_500", 500.0f); addC("c_002", 0.002f); addC("c_01", 0.01f); addC("c_tol", 0.03f);
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];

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
        NSString *invA = B.bin("real_div", SRT, a, B.bin("add", SRT, B.bin("mul", SRT, a, a), @"c_eps"));

        NSString *sx = B.bin("sub", SRT, oxC, @"v0x"), *sy = B.bin("sub", SRT, oyC, @"v0y"), *sz = B.bin("sub", SRT, ozC, @"v0z");
        NSString *u = B.bin("mul", SRT, B.bin("add", SRT, B.bin("add", SRT, B.bin("mul", SRT, sx, hx), B.bin("mul", SRT, sy, hy)), B.bin("mul", SRT, sz, hz)), invA);

        NSString *qx = B.bin("sub", SRT, B.bin("mul", SRT, sy, @"e1z"), B.bin("mul", SRT, sz, @"e1y"));
        NSString *qy = B.bin("sub", SRT, B.bin("mul", SRT, sz, @"e1x"), B.bin("mul", SRT, sx, @"e1z"));
        NSString *qz = B.bin("sub", SRT, B.bin("mul", SRT, sx, @"e1y"), B.bin("mul", SRT, sy, @"e1x"));
        NSString *v = B.bin("mul", SRT, B.bin("add", SRT, B.bin("add", SRT, B.bin("mul", SRT, dxC, qx), B.bin("mul", SRT, dyC, qy)), B.bin("mul", SRT, dzC, qz)), invA);
        NSString *t = B.bin("mul", SRT, B.bin("add", SRT, B.bin("add", SRT, B.bin("mul", SRT, @"e2x", qx), B.bin("mul", SRT, @"e2y", qy)), B.bin("mul", SRT, @"e2z", qz)), invA);

        NSString *gu  = B.clip(SRT, B.bin("mul", SRT, B.un("relu", SRT, B.bin("add", SRT, u, @"c_002")), @"c_500"), "z_lo", "o_hi");
        NSString *gv  = B.clip(SRT, B.bin("mul", SRT, B.un("relu", SRT, B.bin("add", SRT, v, @"c_002")), @"c_500"), "z_lo", "o_hi");
        NSString *guv = B.clip(SRT, B.bin("mul", SRT, B.un("relu", SRT, B.bin("sub", SRT, @"c_one_e", B.bin("add", SRT, u, v))), @"c_500"), "z_lo", "o_hi");
        NSString *gt = B.clip(SRT, B.bin("mul", SRT, B.un("relu", SRT, B.bin("sub", SRT, t, @"c_01")), @"c_500"), "z_lo", "o_hi");
        NSString *ga = B.clip(SRT, B.bin("mul", SRT, B.un("relu", SRT, B.bin("sub", SRT, B.un("abs", SRT, a), @"c_002")), @"c_500"), "z_lo", "o_hi");
        NSString *hit = B.bin("mul", SRT, B.bin("mul", SRT, B.bin("mul", SRT, gu, gv), B.bin("mul", SRT, guv, gt)), ga);

        NSString *tcand = B.bin("add", SRT, B.bin("mul", SRT, hit, t), B.bin("mul", SRT, B.bin("sub", SRT, @"c_one", hit), @"c_miss"));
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
    if (numTris > 0 && !tris) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Null triangle array");
        return NULL;
    }
    @autoreleasepool {
        int T = ((numTris + 31) / 32) * 32;
        if (T < 32) T = 32;
        std::vector<float> v0x(T, 0), v0y(T, -500), v0z(T, 0);
        std::vector<float> e1x(T, 0), e1y(T, 0), e1z(T, 0);
        std::vector<float> e2x(T, 0), e2y(T, 0), e2z(T, 0);
        std::vector<float> tnx(T, 0), tny(T, 1), tnz(T, 0);
        std::vector<float> bux(T, 0), buy(T, 0), buz(T, 0);
        std::vector<float> bvx(T, 0), bvy(T, 0), bvz(T, 0);
        for (int i = 0; i < numTris; i++) {
            float ax = tris[i].v0[0], ay = tris[i].v0[1], az = tris[i].v0[2];
            float u1 = tris[i].v1[0] - ax, u2 = tris[i].v1[1] - ay, u3 = tris[i].v1[2] - az;
            float w1 = tris[i].v2[0] - ax, w2 = tris[i].v2[1] - ay, w3 = tris[i].v2[2] - az;
            float nx = u2*w3 - u3*w2, ny = u3*w1 - u1*w3, nz = u1*w2 - u2*w1;
            float nl = sqrtf(nx*nx + ny*ny + nz*nz) + 1e-6f;
            float d00 = u1*u1 + u2*u2 + u3*u3;
            float d01 = u1*w1 + u2*w2 + u3*w3;
            float d11 = w1*w1 + w2*w2 + w3*w3;
            float denom = (d00*d11 - d01*d01);
            if (fabsf(denom) < 1e-6f) denom = 1e-6f;
            float invD = 1.0f / denom;
            v0x[i] = ax; v0y[i] = ay; v0z[i] = az;
            e1x[i] = u1; e1y[i] = u2; e1z[i] = u3;
            e2x[i] = w1; e2y[i] = w2; e2z[i] = w3;
            tnx[i] = nx / nl; tny[i] = ny / nl; tnz[i] = nz / nl;
            bux[i] = (d11 * u1 - d01 * w1) * invD;
            buy[i] = (d11 * u2 - d01 * w2) * invD;
            buz[i] = (d11 * u3 - d01 * w3) * invD;
            bvx[i] = (d00 * w1 - d01 * u1) * invD;
            bvy[i] = (d00 * w2 - d01 * u2) * invD;
            bvz[i] = (d00 * w3 - d01 * u3) * invD;
        }
        std::vector<uint64_t> offs;
        size_t blobBytes = 0;
        uint8_t *blob = pack_multi_fp16_chunks({v0x,v0y,v0z, e1x,e1y,e1z, e2x,e2y,e2z, tnx,tny,tnz, bux,buy,buz, bvx,bvy,bvz}, offs, &blobBytes);

        char S1[32], SC[32], SNT[32], SNN[32], ST[32];
        snprintf(S1,  sizeof(S1),  "[1, 1, 1, %d]", N);
        snprintf(SC,  sizeof(SC),  "[1, %d, 1, 1]", N);
        snprintf(SNT, sizeof(SNT), "[1, %d, 1, %d]", N, T);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);
        snprintf(ST,  sizeof(ST),  "[1, 1, 1, %d]", T);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 10, 1, %d]> s_in) {\n", N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        tensor<int32, [1]> red3 = const()[name = string(\"red3\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shC = const()[name = string(\"shC\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        for (int c = 0; c < 9; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

        const char *tNames[18] = {"v0x","v0y","v0z","e1x","e1y","e1z","e2x","e2y","e2z","tnx","tny","tnz","bux","buy","buz","bvx","bvy","bvz"};
        for (int i = 0; i < 18; i++)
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
        NSString *qx = B.bin("sub", SNT, rx, B.bin("mul", SNT, sd, @"tnx"));
        NSString *qy = B.bin("sub", SNT, ry, B.bin("mul", SNT, sd, @"tny"));
        NSString *qz = B.bin("sub", SNT, rz, B.bin("mul", SNT, sd, @"tnz"));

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
        NSString *tpen = B.un("relu", SNT, B.bin("sub", SNT, radC, tdist));
        NSString *thit = B.clip(SNT, B.bin("mul", SNT, tpen, @"c_40"), "z_lo", "o_hi");

        NSString *pnx = B.bin("real_div", SNT, tx, tdist), *pny = B.bin("real_div", SNT, ty, tdist), *pnz = B.bin("real_div", SNT, tz, tdist);
        NSString *tvn = B.bin("add", SNT, B.bin("add", SNT, B.bin("mul", SNT, vxC, pnx), B.bin("mul", SNT, vyC, pny)), B.bin("mul", SNT, vzC, pnz));
        NSString *tfn = B.bin("mul", SNT, B.un("relu", SNT, B.bin("sub", SNT, B.bin("mul", SNT, tpen, @"c_kt"), B.bin("mul", SNT, tvn, @"c_dtri"))), thit);

        NSString *ftx = B.rsh(S1, B.rsum(SC, B.bin("mul", SNT, tfn, pnx), "red3"), "shW");
        NSString *fty = B.rsh(S1, B.rsum(SC, B.bin("mul", SNT, tfn, pny), "red3"), "shW");
        NSString *ftz = B.rsh(S1, B.rsum(SC, B.bin("mul", SNT, tfn, pnz), "red3"), "shW");

        NSString *radSkin = B.bin("add", SC, radC, @"c_skin");
        NSString *tnear = B.clip(SNT, B.bin("mul", SNT, B.un("relu", SNT, B.bin("sub", SNT, radSkin, tdist)), @"c_40"), "z_lo", "o_hi");
        NSString *walkable = B.clip(SNT, B.bin("mul", SNT, B.un("relu", SNT, B.bin("sub", SNT, pny, @"c_045")), @"c_40"), "z_lo", "o_hi");
        NSString *onTri = B.rsh(S1, B.rmax(SC, B.bin("mul", SNT, tnear, walkable), "red3"), "shW");

        NSString *bdx = B.bin("sub", SNN, pxC, @"px"), *bdy = B.bin("sub", SNN, pyC, @"py"), *bdz = B.bin("sub", SNN, pzC, @"pz");
        NSString *bd2 = B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, bdx, bdx), B.bin("mul", SNN, bdy, bdy)), B.bin("mul", SNN, bdz, bdz));
        NSString *rsum = B.bin("add", SNN, radC, @"rad");
        NSString *ov = B.un("relu", SNN, B.bin("sub", SNN, B.bin("mul", SNN, rsum, rsum), bd2));
        NSString *touch = B.clip(SNN, B.bin("mul", SNN, ov, @"c_40"), "z_lo", "o_hi");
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
    @autoreleasepool {
        char S1[32], SC[32], SBB[32];
        snprintf(S1,  sizeof(S1),  "[%d, 1, 1, %d]", K, B_cnt);
        snprintf(SC,  sizeof(SC),  "[%d, %d, 1, 1]", K, B_cnt);
        snprintf(SBB, sizeof(SBB), "[%d, %d, 1, %d]", K, B_cnt, B_cnt);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [%d, 8, 1, %d]> s_in) {\n", K, B_cnt];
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
        NSString *rsum = B.bin("add", SBB, B.rsh(SC, @"rad", "shC"), @"rad");
        NSString *ov = B.un("relu", SBB, B.bin("sub", SBB, B.bin("mul", SBB, rsum, rsum), d2));
        NSString *touch = B.clip(SBB, B.bin("mul", SBB, ov, @"c_40"), "z_lo", "o_hi");

        NSString *fx_el = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SBB, ov, dx), "redAx"), "shW"), @"c_kcd");
        NSString *fy_el = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SBB, ov, dy), "redAx"), "shW"), @"c_kcd");
        NSString *fz_el = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SBB, ov, dz), "redAx"), "shW"), @"c_kcd");

        NSString *fx_dp = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SBB, touch, B.bin("sub", SBB, B.rsh(SC, @"vx0", "shC"), @"vx0")), "redAx"), "shW"), @"c_cdd");
        NSString *fy_dp = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SBB, touch, B.bin("sub", SBB, B.rsh(SC, @"vy0", "shC"), @"vy0")), "redAx"), "shW"), @"c_cdd");
        NSString *fz_dp = B.bin("mul", S1, B.rsh(S1, B.rsum(SC, B.bin("mul", SBB, touch, B.bin("sub", SBB, B.rsh(SC, @"vz0", "shC"), @"vz0")), "redAx"), "shW"), @"c_cdd");

        NSString *limHi = B.bin("sub", S1, @"c_half", @"rad"), *limLo = B.bin("add", S1, @"c_nhalf", @"rad");
        NSString *fx_w = B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, limLo, @"x0")), B.un("relu", S1, B.bin("sub", S1, @"x0", limHi))), @"c_kwd");
        NSString *fz_w = B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, limLo, @"z0")), B.un("relu", S1, B.bin("sub", S1, @"z0", limHi))), @"c_kwd");
        NSString *pyb = B.un("relu", S1, B.bin("sub", S1, B.bin("add", S1, @"c_flr", @"rad"), @"y0"));
        NSString *pyt = B.un("relu", S1, B.bin("sub", S1, @"y0", B.bin("sub", S1, @"c_ceil", @"rad")));
        NSString *fy_w = B.bin("mul", S1, B.bin("sub", S1, pyb, pyt), @"c_kwd");

        NSString *frMul = B.bin("sub", S1, @"c_one", B.bin("mul", S1, B.clip(S1, B.bin("mul", S1, pyb, @"c_40"), "z_lo", "o_hi"), @"c_fric"));
        NSString *isDyn = B.clip(S1, B.bin("mul", S1, @"invm", @"c_100"), "z_lo", "o_hi");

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
    @autoreleasepool {
        int B_cnt = std::max(1, batchTiles);
        int H = std::max(32, gridH);
        int W = std::max(32, ((gridW + 31) / 32) * 32);
        int steps = std::max(1, std::min(substeps, 8));
        int M = std::max(0, std::min(numObstacles, 16));

        char S1[48];
        snprintf(S1, sizeof(S1), "[%d, 1, %d, %d]", B_cnt, H, W);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [%d, 6, %d, %d]> s_in) {\n", B_cnt, H, W];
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
            py = B.clip(S1, B.bin("add", S1, py, B.bin("mul", S1, vy, @"c_dt")), "p_lo", "p_hi");
            pz = B.clip(S1, B.bin("add", S1, pz, B.bin("mul", S1, vz, @"c_dt")), "p_lo", "p_hi");
        }

        [mil appendFormat:@"        tensor<fp16, [%d, 6, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@))[name = string(\"out_cat\")];\n",
         B_cnt, H, W, px, py, pz, vx, vy, vz];
        [mil appendString:@"    } -> (out);\n}\n"];

        return ane_compile_mil(mil.UTF8String, NULL, 0, (size_t)B_cnt * 6 * H * W, errBuf, errBufSize);
    }
}

ANEKernel *physics_compile_joint_constraints_3d(int numBodies, const PhysicsJoint3D *joints, int numJoints, float dt, float halfArena, float floorY, float gravity, float kCol, float colDamp, float kWall, float airDamp, float floorFric, char *errBuf, size_t errBufSize) {
    if (numJoints > 0 && !joints) {
        if (errBuf && errBufSize) snprintf(errBuf, errBufSize, "Null joint array");
        return NULL;
    }
    @autoreleasepool {
        int N = std::max(32, ((numBodies + 31) / 32) * 32);
        std::vector<float> wStiff((size_t)N * N, 0.0f);
        std::vector<float> wRest((size_t)N * N, 0.0f);
        std::vector<float> wDamp((size_t)N * N, 0.0f);

        for (int j = 0; j < numJoints; j++) {
            int a = joints[j].bodyA, b = joints[j].bodyB;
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
        uint8_t *blob = pack_multi_fp16_chunks(chunks, offsets, &blobBytes);
        ANEWeightBlob wb = {"@model_path/weights/joints.bin", blob, blobBytes};

        char S1[40], SC[40], SNN[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SC, sizeof(SC), "[1, %d, 1, 1]", N);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 8, 1, %d]> s_in) {\n", N];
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

        const char *cNames[8] = {"x0","y0","z0","vx0","vy0","vz0","rad","invm"};
        for (int c = 0; c < 8; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = s_in)[name = string(\"s_%s\")];\n", S1, cNames[c], c, cNames[c]];

        MilSSA B(mil);
        NSString *dx = B.bin("sub", SNN, B.rsh(SC, @"x0", "shC"), @"x0");
        NSString *dy = B.bin("sub", SNN, B.rsh(SC, @"y0", "shC"), @"y0");
        NSString *dz = B.bin("sub", SNN, B.rsh(SC, @"z0", "shC"), @"z0");
        NSString *d2 = B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, dx, dx), B.bin("mul", SNN, dy, dy)), B.bin("mul", SNN, dz, dz));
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
        NSString *fx_w = B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, limLo, @"x0")), B.un("relu", S1, B.bin("sub", S1, @"x0", limHi))), @"c_kwd");
        NSString *fz_w = B.bin("mul", S1, B.bin("sub", S1, B.un("relu", S1, B.bin("sub", S1, limLo, @"z0")), B.un("relu", S1, B.bin("sub", S1, @"z0", limHi))), @"c_kwd");
        NSString *pyb = B.un("relu", S1, B.bin("sub", S1, B.bin("add", S1, @"c_flr", @"rad"), @"y0"));
        NSString *pyt = B.un("relu", S1, B.bin("sub", S1, @"y0", B.bin("sub", S1, @"c_ceil", @"rad")));
        NSString *fy_w = B.bin("mul", S1, B.bin("sub", S1, pyb, pyt), @"c_kwd");

        NSString *frMul = B.bin("sub", S1, @"c_one", B.bin("mul", S1, B.clip(S1, B.bin("mul", S1, pyb, @"c_40"), "z_lo", "o_hi"), @"c_fric"));
        NSString *isDyn = B.clip(S1, B.bin("mul", S1, @"invm", @"c_100"), "z_lo", "o_hi");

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

ANEKernel *physics_compile_vehicles_3d(int numVehicles, float dt, float halfArena, float floorY, float gravity, float kSusp, float dSusp, float restLen, float driveForce, float latGrip, float steerRate, float kCol, char *errBuf, size_t errBufSize) {
    @autoreleasepool {
        int N = std::max(32, ((numVehicles + 31) / 32) * 32);
        char S1[40], SC[40], SNN[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SC, sizeof(SC), "[1, %d, 1, 1]", N);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 20, 1, %d]> s_in) {\n", N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        tensor<int32, [1]> redAx = const()[name = string(\"redAx\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shC = const()[name = string(\"shC\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        for (int c = 0; c < 20; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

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

        const char *cNames[20] = {
            "px","py","pz","vx","vy","vz","qx","qy","qz","qw","wx","wy","wz",
            "thr","str","brk","cfl","cfr","crl","crr"
        };
        for (int c = 0; c < 20; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = s_in)[name = string(\"s_%s\")];\n", S1, cNames[c], c, cNames[c]];

        MilSSA B(mil);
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

        NSString *fDrive = B.bin("mul", S1, B.bin("mul", S1, @"thr", @"c_drv"), gndFrac);
        NSString *fBrake = B.bin("mul", S1, B.bin("mul", S1, B.bin("mul", S1, @"brk", vFwd), @"c_brk"), gndFrac);
        NSString *fLat = B.bin("mul", S1, B.bin("mul", S1, vLat, @"c_lat"), gndFrac);

        fx = B.bin("add", S1, fx, B.bin("sub", S1, B.bin("mul", S1, B.bin("sub", S1, fDrive, fBrake), fwdX), B.bin("mul", S1, fLat, r00)));
        fz = B.bin("add", S1, fz, B.bin("sub", S1, B.bin("mul", S1, B.bin("sub", S1, fDrive, fBrake), fwdZ), B.bin("mul", S1, fLat, r20)));
        ty = B.bin("add", S1, ty, B.bin("mul", S1, B.bin("mul", S1, B.bin("mul", S1, @"str", vFwd), @"c_str"), gndFrac));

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

        [mil appendFormat:@"        tensor<fp16, [1, 20, 1, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, %@, thr, str, brk, %@, %@, %@, %@))[name = string(\"out_cat\")];\n",
         N, px1, py1, pz1, vx1, vy1, vz1, qx1, qy1, qz1, qw1, wx1, wy1, wz1, wComps[0], wComps[1], wComps[2], wComps[3]];
        [mil appendString:@"    } -> (out);\n}\n"];

        return ane_compile_mil(mil.UTF8String, NULL, 0, (size_t)20 * N, errBuf, errBufSize);
    }
}

ANEKernel *physics_compile_shape_sweeps_3d(int numSlots, char *errBuf, size_t errBufSize) {
    @autoreleasepool {
        int N = std::max(32, ((numSlots + 31) / 32) * 32);
        char S1[40], SC[40], SNN[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SC, sizeof(SC), "[1, %d, 1, 1]", N);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 14, 1, %d]> s_in) {\n", N];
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

        NSString *aVal = B.bin("add", SC, B.bin("add", SC, B.bin("add", SC, B.bin("mul", SC, dxC, dxC), B.bin("mul", SC, dyC, dyC)), B.bin("mul", SC, dzC, dzC)), @"c_eps");
        NSString *bVal = B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, mx, dxC), B.bin("mul", SNN, my, dyC)), B.bin("mul", SNN, mz, dzC));
        NSString *disc = B.bin("sub", SNN, B.bin("mul", SNN, bVal, bVal), B.bin("mul", SNN, aVal, cVal));
        NSString *hasDisc = B.clip(SNN, B.bin("mul", SNN, B.un("relu", SNN, disc), @"c_big"), "z_lo", "o_hi");
        NSString *tRaw = B.bin("real_div", SNN, B.bin("sub", SNN, B.bin("sub", SNN, @"c_zero", bVal), B.un("sqrt", SNN, B.bin("add", SNN, B.un("relu", SNN, disc), @"c_eps"))), aVal);
        NSString *tIn0 = B.clip(SNN, B.bin("mul", SNN, B.un("relu", SNN, B.bin("add", SNN, tRaw, @"c_eps")), @"c_big"), "z_lo", "o_hi");
        NSString *tIn1 = B.clip(SNN, B.bin("mul", SNN, B.un("relu", SNN, B.bin("sub", SNN, @"c_one", tRaw)), @"c_big"), "z_lo", "o_hi");
        NSString *hitSweep = B.bin("mul", SNN, B.bin("mul", SNN, hasDisc, cAct), B.bin("mul", SNN, tIn0, tIn1));
        NSString *hitAny = B.clip(SNN, B.bin("add", SNN, hitSweep, ovValid), "z_lo", "o_hi");
        NSString *tEff = B.bin("mul", SNN, B.un("relu", SNN, tRaw), B.bin("sub", SNN, @"c_one", ovValid));
        NSString *tCand = B.bin("add", SNN, B.bin("mul", SNN, hitAny, tEff), B.bin("mul", SNN, B.bin("sub", SNN, @"c_one", hitAny), @"c_two"));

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
    @autoreleasepool {
        int N = std::max(32, ((numBodies + 31) / 32) * 32);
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
        uint8_t *blob = pack_multi_fp16_chunks(chunks, offsets, &blobBytes);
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
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 8, 1, %d]> s_in) {\n", N];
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
    @autoreleasepool {
        int N = std::max(32, ((numBodies + 31) / 32) * 32);
        int iters = std::max(1, std::min(xpbdIters, 8));
        int totalC = 10 + N;

        char S1[40], SC[40], SNN[40], SL[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SC, sizeof(SC), "[1, %d, 1, 1]", N);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);
        snprintf(SL, sizeof(SL), "[1, %d, 1, %d]", N, N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, %d, 1, %d]> s_in) {\n", totalC, N];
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
            NSString *d2 = B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, dx, dx), B.bin("mul", SNN, dy, dy)), B.bin("mul", SNN, dz, dz));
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
    @autoreleasepool {
        int N = std::max(32, ((numSlots + 31) / 32) * 32);
        char S1[40], SC[40], SNN[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SC, sizeof(SC), "[1, %d, 1, 1]", N);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 14, 1, %d]> s_in) {\n", N];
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

        const char *cNames[14] = {"px","py","pz","vx","vy","vz","rad","wx","wy","wz","hx","hy","hz","hit0"};
        for (int c = 0; c < 14; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = s_in)[name = string(\"s_%s\")];\n", S1, cNames[c], c, cNames[c]];

        MilSSA B(mil);
        NSString *dx = B.bin("mul", S1, @"vx", @"c_dt");
        NSString *dy = B.bin("mul", S1, @"vy", @"c_dt");
        NSString *dz = B.bin("mul", S1, @"vz", @"c_dt");

        auto safeInv = [&](NSString *v) -> NSString * {
            NSString *ge0 = B.fresh("ge");
            [mil appendFormat:@"        tensor<bool, %s> %@ = greater_equal(x = %@, y = c_zero)[name = string(\"%@\")];\n", S1, ge0, v, ge0];
            NSString *sgn = B.fresh("sg");
            [mil appendFormat:@"        tensor<fp16, %s> %@ = select(a = c_one, b = c_neg1, cond = %@)[name = string(\"%@\")];\n", S1, sgn, ge0, sgn];
            NSString *den = B.bin("add", S1, v, B.bin("mul", S1, sgn, @"c_tiny"));
            return B.bin("real_div", S1, @"c_one", den);
        };
        NSString *invDxC = B.rsh(SC, safeInv(dx), "shC");
        NSString *invDyC = B.rsh(SC, safeInv(dy), "shC");
        NSString *invDzC = B.rsh(SC, safeInv(dz), "shC");

        NSString *pxC = B.rsh(SC, @"px", "shC"), *pyC = B.rsh(SC, @"py", "shC"), *pzC = B.rsh(SC, @"pz", "shC"), *rC = B.rsh(SC, @"rad", "shC");
        NSString *exX = B.bin("add", SNN, @"hx", rC), *exY = B.bin("add", SNN, @"hy", rC), *exZ = B.bin("add", SNN, @"hz", rC);

        NSString *tx1 = B.bin("mul", SNN, B.bin("sub", SNN, B.bin("sub", SNN, @"wx", exX), pxC), invDxC);
        NSString *tx2 = B.bin("mul", SNN, B.bin("sub", SNN, B.bin("add", SNN, @"wx", exX), pxC), invDxC);
        NSString *ty1 = B.bin("mul", SNN, B.bin("sub", SNN, B.bin("sub", SNN, @"wy", exY), pyC), invDyC);
        NSString *ty2 = B.bin("mul", SNN, B.bin("sub", SNN, B.bin("add", SNN, @"wy", exY), pyC), invDyC);
        NSString *tz1 = B.bin("mul", SNN, B.bin("sub", SNN, B.bin("sub", SNN, @"wz", exZ), pzC), invDzC);
        NSString *tz2 = B.bin("mul", SNN, B.bin("sub", SNN, B.bin("add", SNN, @"wz", exZ), pzC), invDzC);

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

        NSString *tCand = B.bin("add", SNN, B.bin("mul", SNN, isHit, tEnt0), B.bin("mul", SNN, B.bin("sub", SNN, @"c_one", isHit), @"c_two"));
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
    @autoreleasepool {
        int N = std::max(32, ((numSlots + 31) / 32) * 32);
        char S1[40], SC[40], SNN[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SC, sizeof(SC), "[1, %d, 1, 1]", N);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 17, 1, %d]> s_in) {\n", N];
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
        addC("c_one", 1.0f); addC("c_zero", 0.0f); addC("c_eps", 0.001f); addC("c_40", 40.0f); addC("c_100", 100.0f);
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

        NSString *d00 = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, e1x, e1x), B.bin("mul", S1, e1y, e1y)), B.bin("mul", S1, e1z, e1z));
        NSString *d01 = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, e1x, e2x), B.bin("mul", S1, e1y, e2y)), B.bin("mul", S1, e1z, e2z));
        NSString *d11 = B.bin("add", S1, B.bin("add", S1, B.bin("mul", S1, e2x, e2x), B.bin("mul", S1, e2y, e2y)), B.bin("mul", S1, e2z, e2z));
        NSString *det = B.bin("add", S1, B.un("relu", S1, B.bin("sub", S1, B.bin("mul", S1, d00, d11), B.bin("mul", S1, d01, d01))), @"c_eps");
        NSString *triAct = B.clip(S1, B.bin("mul", S1, B.un("relu", S1, B.bin("sub", S1, det, @"c_eps")), @"c_100"), "z_lo", "o_hi");

        NSString *pxC = B.rsh(SC, @"x0", "shC"), *pyC = B.rsh(SC, @"y0", "shC"), *pzC = B.rsh(SC, @"z0", "shC");
        NSString *vxC = B.rsh(SC, @"vx0", "shC"), *vyC = B.rsh(SC, @"vy0", "shC"), *vzC = B.rsh(SC, @"vz0", "shC");
        NSString *rC  = B.rsh(SC, @"rad", "shC");

        NSString *rx = B.bin("sub", SNN, pxC, @"v0x"), *ry = B.bin("sub", SNN, pyC, @"v0y"), *rz = B.bin("sub", SNN, pzC, @"v0z");
        NSString *d20 = B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, rx, e1x), B.bin("mul", SNN, ry, e1y)), B.bin("mul", SNN, rz, e1z));
        NSString *d21 = B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, rx, e2x), B.bin("mul", SNN, ry, e2y)), B.bin("mul", SNN, rz, e2z));

        NSString *uRaw = B.bin("real_div", SNN, B.bin("sub", SNN, B.bin("mul", SNN, d11, d20), B.bin("mul", SNN, d01, d21)), det);
        NSString *vRaw = B.bin("real_div", SNN, B.bin("sub", SNN, B.bin("mul", SNN, d00, d21), B.bin("mul", SNN, d01, d20)), det);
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
    @autoreleasepool {
        char S1[40], SC[40], SNN[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SC, sizeof(SC), "[1, %d, 1, 1]", N);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 8, 1, %d]> a_state, tensor<fp16, [1, 1, 1, 32]> b_cmd) {\n", N];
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
        for (int c = 0; c < 16; c++)
            [mil appendFormat:@"        tensor<int32, [4]> cb%d = const()[name = string(\"cb%d\"), val = tensor<int32, [4]>([0, 0, 0, %d])];\n", c, c, c];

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
    @autoreleasepool {
        int N = std::max(32, ((numVehicles + 31) / 32) * 32);
        std::vector<float> p0Mask(N, 0.0f);
        p0Mask[0] = 1.0f;
        size_t blobBytes = 0;
        uint8_t *blob = ane_make_fp16_blob(p0Mask.data(), (size_t)N, &blobBytes);
        ANEWeightBlob wb = {"@model_path/weights/veh_p0.bin", blob, blobBytes};

        char S1[40], SC[40], SNN[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SC, sizeof(SC), "[1, %d, 1, 1]", N);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 20, 1, %d]> a_state, tensor<fp16, [1, 1, 1, 32]> b_cmd) {\n", N];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        bool tru = const()[name = string(\"tru\"), val = bool(true)];\n"];
        [mil appendString:@"        tensor<int32, [1]> redAx = const()[name = string(\"redAx\"), val = tensor<int32, [1]>([3])];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> shC = const()[name = string(\"shC\"), val = tensor<int32, [4]>([1, %d, 1, 1])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> shW = const()[name = string(\"shW\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, 1, %d])];\n", N];
        [mil appendString:@"        tensor<int32, [4]> szc = const()[name = string(\"szc\"), val = tensor<int32, [4]>([1, 1, 1, 1])];\n"];
        for (int c = 0; c < 20; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];
        for (int c = 0; c < 16; c++)
            [mil appendFormat:@"        tensor<int32, [4]> cb%d = const()[name = string(\"cb%d\"), val = tensor<int32, [4]>([0, 0, 0, %d])];\n", c, c, c];

        [mil appendFormat:@"        tensor<fp16, %s> m_p0 = const()[name = string(\"m_p0\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/veh_p0.bin\"), offset = uint64(64)))];\n", S1, S1];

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

        const char *cNames[20] = {
            "px","py","pz","vx","vy","vz","qx","qy","qz","qw","wx","wy","wz",
            "thr","str","brk","cfl","cfr","crl","crr"
        };
        for (int c = 0; c < 20; c++)
            [mil appendFormat:@"        tensor<fp16, %s> %s = slice_by_size(begin = b%d, size = sz1, x = a_state)[name = string(\"s_%s\")];\n", S1, cNames[c], c, cNames[c]];

        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_thr = slice_by_size(begin = cb9, size = szc, x = b_cmd)[name = string(\"c_thr\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_strc = slice_by_size(begin = cb10, size = szc, x = b_cmd)[name = string(\"c_strc\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_brkc = slice_by_size(begin = cb11, size = szc, x = b_cmd)[name = string(\"c_brkc\")];\n"];
        [mil appendString:@"        tensor<fp16, [1, 1, 1, 1]> c_flg = slice_by_size(begin = cb15, size = szc, x = b_cmd)[name = string(\"c_flg\")];\n"];

        MilSSA B(mil);
        NSString *useP0 = B.bin("mul", S1, @"m_p0", B.clip("[1, 1, 1, 1]", @"c_flg", "z_lo", "o_hi"));
        NSString *keepP = B.bin("sub", S1, @"c_one", useP0);
        NSString *effThr = B.bin("add", S1, B.bin("mul", S1, @"thr", keepP), B.bin("mul", S1, @"c_thr", useP0));
        NSString *effStr = B.bin("add", S1, B.bin("mul", S1, @"str", keepP), B.bin("mul", S1, @"c_strc", useP0));
        NSString *effBrk = B.bin("add", S1, B.bin("mul", S1, @"brk", keepP), B.bin("mul", S1, @"c_brkc", useP0));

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

        ANEKernel *res = ane_compile_mil_with_cmd(mil.UTF8String, &wb, 1, (size_t)20 * N, 32, errBuf, errBufSize);
        free(blob);
        return res;
    }
}

ANEKernel *physics_compile_double_fp16_stack_3d(int numBodies, int xpbdIters, float dt, float halfArena, float floorY, float gravity, float airDamp, char *errBuf, size_t errBufSize) {
    @autoreleasepool {
        int N = std::max(32, ((numBodies + 31) / 32) * 32);
        int iters = std::max(1, std::min(6, xpbdIters));

        std::vector<float> notSelf(N * N, 1.0f);
        for (int i = 0; i < N; i++) notSelf[i * N + i] = 0.0f;
        size_t blobBytes = 0;
        uint8_t *blob = ane_make_fp16_blob(notSelf.data(), (size_t)N * N, &blobBytes);
        ANEWeightBlob wb = {"@model_path/weights/not_self.bin", blob, blobBytes};

        char S1[40], SC[40], SNN[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SC, sizeof(SC), "[1, %d, 1, 1]", N);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 14, 1, %d]> s_in) {\n", N];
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
        addC("c_dt", dt);
        addC("c_invdt", 1.0f / dt);
        addC("c_dt256", dt * 256.0f);
        addC("c_s256", 256.0f);
        addC("c_inv256", 0.00390625f);
        addC("c_ngdt", -gravity * dt);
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
        addC("c_fric", 0.14f);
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
            NSString *cry = B.un("floor", SC, loSum);
            *outHi = B.bin("add", SC, hi, B.bin("mul", SC, cry, @"c_inv256"));
            *outLo = B.bin("sub", SC, loSum, cry);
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

            NSString *gOx = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<bool, %s> %@ = greater(x = %@, y = c_zero)[name = string(\"%@\")];\n", SNN, gOx, ox, gOx];
            NSString *gOy = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<bool, %s> %@ = greater(x = %@, y = c_zero)[name = string(\"%@\")];\n", SNN, gOy, oy, gOy];
            NSString *gOz = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<bool, %s> %@ = greater(x = %@, y = c_zero)[name = string(\"%@\")];\n", SNN, gOz, oz, gOz];
            NSString *gOxy = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<bool, %s> %@ = logical_and(x = %@, y = %@)[name = string(\"%@\")];\n", SNN, gOxy, gOx, gOy, gOxy];
            NSString *gOxyz = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<bool, %s> %@ = logical_and(x = %@, y = %@)[name = string(\"%@\")];\n", SNN, gOxyz, gOxy, gOz, gOxyz];
            NSString *ovRaw = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = select(a = c_one, b = c_zero, cond = %@)[name = string(\"%@\")];\n", SNN, ovRaw, gOxyz, ovRaw];
            NSString *ovAll = B.bin("mul", SNN, ovRaw, @"m_ns");

            NSString *cYleX = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<bool, %s> %@ = less_equal(x = %@, y = %@)[name = string(\"%@\")];\n", SNN, cYleX, oy, ox, cYleX];
            NSString *cYleZ = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<bool, %s> %@ = less_equal(x = %@, y = %@)[name = string(\"%@\")];\n", SNN, cYleZ, oy, oz, cYleZ];
            NSString *cYbest = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<bool, %s> %@ = logical_and(x = %@, y = %@)[name = string(\"%@\")];\n", SNN, cYbest, cYleX, cYleZ, cYbest];
            NSString *cXleZ = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<bool, %s> %@ = less_equal(x = %@, y = %@)[name = string(\"%@\")];\n", SNN, cXleZ, ox, oz, cXleZ];

            NSString *mY = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = select(a = c_one, b = c_zero, cond = %@)[name = string(\"%@\")];\n", SNN, mY, cYbest, mY];
            NSString *notY = B.bin("sub", SNN, @"c_one", mY);
            NSString *mXraw = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = select(a = c_one, b = c_zero, cond = %@)[name = string(\"%@\")];\n", SNN, mXraw, cXleZ, mXraw];
            NSString *mX = B.bin("mul", SNN, notY, mXraw);
            NSString *mZ = B.bin("mul", SNN, notY, B.bin("sub", SNN, @"c_one", mXraw));

            NSString *gDx = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<bool, %s> %@ = greater_equal(x = %@, y = c_zero)[name = string(\"%@\")];\n", SNN, gDx, dx, gDx];
            NSString *sDx = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = select(a = c_one, b = c_neg1, cond = %@)[name = string(\"%@\")];\n", SNN, sDx, gDx, sDx];

            NSString *gDy = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<bool, %s> %@ = greater_equal(x = %@, y = c_zero)[name = string(\"%@\")];\n", SNN, gDy, dy, gDy];
            NSString *isAbove = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = select(a = c_sup, b = c_zero, cond = %@)[name = string(\"%@\")];\n", SNN, isAbove, gDy, isAbove];

            NSString *gDz = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<bool, %s> %@ = greater_equal(x = %@, y = c_zero)[name = string(\"%@\")];\n", SNN, gDz, dz, gDz];
            NSString *sDz = [NSString stringWithFormat:@"v%d", B.id++];
            [mil appendFormat:@"        tensor<fp16, %s> %@ = select(a = c_one, b = c_neg1, cond = %@)[name = string(\"%@\")];\n", SNN, sDz, gDz, sDz];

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

        NSString *vxRaw = B.bin("mul", SC, B.bin("mul", SC, dpxTot, @"c_invdt"), @"c_adamp");
        NSString *vyRaw = B.bin("mul", SC, B.bin("mul", SC, dpyTot, @"c_invdt"), @"c_adamp");
        NSString *vzRaw = B.bin("mul", SC, B.bin("mul", SC, dpzTot, @"c_invdt"), @"c_adamp");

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
    @autoreleasepool {
        int N = 64;
        while (N < numBodies && N < 256) N <<= 1;
        int W = std::max(4, std::min(24, windowRadius));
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
        uint8_t *blob = ane_make_fp16_blob(dirMasks.data(), dirMasks.size(), &blobBytes);
        ANEWeightBlob wb = {"@model_path/weights/bitonic_bp.bin", blob, blobBytes};

        char S1[40], SW2[40], SPAD[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SW2, sizeof(SW2), "[1, %d, 1, %d]", KWin, N);
        snprintf(SPAD, sizeof(SPAD), "[1, 1, 1, %d]", N + 2 * W);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, %d, 1, %d]> s_in) {\n", C, N];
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

        [mil appendFormat:@"        tensor<fp16, [1, 1, 1, %d]> padFar = const()[name = string(\"padFar\"), val = tensor<fp16, [1, 1, 1, %d]>([[[[", W, W];
        for (int i = 0; i < W; i++) [mil appendFormat:@"%s-500.0", i ? "," : ""];
        [mil appendString:@"]]]])];\n"];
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

        NSString *nbX  = buildNeighbors(@"sx",   @"padFar",  "x");
        NSString *nbY  = buildNeighbors(@"sy",   @"padFar",  "y");
        NSString *nbZ  = buildNeighbors(@"sz",   @"padFar",  "z");
        NSString *nbVx = buildNeighbors(@"svx",  @"padZero", "vx");
        NSString *nbVy = buildNeighbors(@"svy",  @"padZero", "vy");
        NSString *nbVz = buildNeighbors(@"svz",  @"padZero", "vz");
        NSString *nbR  = buildNeighbors(@"srad", @"padZero", "r");

        NSString *dx = B.bin("sub", SW2, @"sx", nbX);
        NSString *dy = B.bin("sub", SW2, @"sy", nbY);
        NSString *dz = B.bin("sub", SW2, @"sz", nbZ);
        NSString *d2 = B.bin("add", SW2, B.bin("add", SW2, B.bin("mul", SW2, dx, dx), B.bin("mul", SW2, dy, dy)), B.bin("mul", SW2, dz, dz));
        NSString *rsum = B.bin("add", SW2, @"srad", nbR);
        NSString *ov = B.un("relu", SW2, B.bin("sub", SW2, B.bin("mul", SW2, rsum, rsum), d2));
        NSString *touch = B.clip(SW2, B.bin("mul", SW2, ov, @"c_40"), "z_lo", "o_hi");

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
    @autoreleasepool {
        int S = std::max(32, ((gridSize + 31) / 32) * 32);
        int steps = std::max(1, std::min(6, substeps));

        std::vector<float> coordBuf(2 * S * S, 0.0f);
        for (int y = 0; y < S; y++) {
            float ny = -1.0f + 2.0f * ((float)y + 0.5f) / (float)S;
            for (int x = 0; x < S; x++) {
                float nx = -1.0f + 2.0f * ((float)x + 0.5f) / (float)S;
                coordBuf[0 * S * S + y * S + x] = nx;
                coordBuf[1 * S * S + y * S + x] = ny;
            }
        }
        std::vector<float> zColData(S, 0.0f);
        std::vector<std::vector<float>> chunks = {coordBuf, zColData};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = pack_multi_fp16_chunks(chunks, offsets, &blobBytes);
        ANEWeightBlob wb = {"@model_path/weights/cont25d.bin", blob, blobBytes};

        char SS[40], SH[40], SV[40], SCOL[40], SROW[40];
        snprintf(SS, sizeof(SS), "[1, 1, %d, %d]", S, S);
        snprintf(SH, sizeof(SH), "[1, 1, %d, %d]", S, S - 1);
        snprintf(SV, sizeof(SV), "[1, 1, %d, %d]", S - 1, S);
        snprintf(SCOL, sizeof(SCOL), "[1, 1, %d, 1]", S);
        snprintf(SROW, sizeof(SROW), "[1, 1, 1, %d]", S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 12, %d, %d]> a_state, tensor<fp16, [1, 1, 1, 32]> b_cmd) {\n", S, S];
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
        for (int c = 0; c < 16; c++)
            [mil appendFormat:@"        tensor<int32, [4]> cb%d = const()[name = string(\"cb%d\"), val = tensor<int32, [4]>([0, 0, 0, %d])];\n", c, c, c];

        [mil appendFormat:@"        tensor<fp16, [1, 2, %d, %d]> gxy = const()[name = string(\"gxy\"), val = tensor<fp16, [1, 2, %d, %d]>(BLOBFILE(path = string(\"@model_path/weights/cont25d.bin\"), offset = uint64(%llu)))];\n",
         S, S, S, S, (unsigned long long)offsets[0]];
        [mil appendFormat:@"        tensor<fp16, %s> zCol = const()[name = string(\"zCol\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/cont25d.bin\"), offset = uint64(%llu)))];\n",
         SCOL, SCOL, (unsigned long long)offsets[1]];
        [mil appendFormat:@"        tensor<fp16, %s> zRow = const()[name = string(\"zRow\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/cont25d.bin\"), offset = uint64(%llu)))];\n",
         SROW, SROW, (unsigned long long)offsets[1]];

        auto addC = [&](const char *nm, float v) {
            [mil appendFormat:@"        tensor<fp16, [1, 1, 1, 1]> %s = const()[name = string(\"%s\"), val = tensor<fp16, [1, 1, 1, 1]>([[[[%.6f]]]])];\n", nm, nm, v];
        };
        addC("c_rep", reposeTan);
        addC("c_srate", sandRate);
        addC("c_lrate", slurryRate);
        addC("c_wetk", 0.65f);
        addC("c_half", 0.5f);
        addC("c_q24", 0.24f);
        addC("c_one", 1.0f);
        addC("c_zero", 0.0f);
        addC("c_eps", 0.001f);
        addC("c_vdec", 0.92f);
        addC("c_vjam", 0.94f);
        addC("c_rimr", 1.35f);
        addC("c_rimw", 0.45f);
        addC("c_ddec", 0.96f);
        addC("c_dkick", 2.5f);
        addC("c_dt", dt);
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
        NSString *remMass = B.rsum("[1, 1, 1, 1]", disp, "redHW");
        NSString *rimSum = B.bin("add", "[1, 1, 1, 1]", B.rsum("[1, 1, 1, 1]", mRim, "redHW"), @"c_eps");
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
    @autoreleasepool {
        int N = std::max(32, ((numBodies + 31) / 32) * 32);
        int iters = std::max(1, std::min(4, xpbdIters));
        int totalC = 12 + 3 * N;

        char S1[40], SC[40], SNN[40];
        snprintf(S1, sizeof(S1), "[1, 1, 1, %d]", N);
        snprintf(SC, sizeof(SC), "[1, %d, 1, 1]", N);
        snprintf(SNN, sizeof(SNN), "[1, %d, 1, %d]", N, N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, %d, 1, %d]> s_in) {\n", totalC, N];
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
            NSString *d2 = B.bin("add", SNN, B.bin("add", SNN, B.bin("mul", SNN, dx, dx), B.bin("mul", SNN, dy, dy)), B.bin("mul", SNN, dz, dz));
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
    @autoreleasepool {
        int S = std::max(32, ((gridSize + 31) / 32) * 32);
        int steps = std::max(1, std::min(8, substeps));

        std::vector<float> zCol(S, 0.0f);
        size_t blobBytes = 0;
        uint8_t *blob = ane_make_fp16_blob(zCol.data(), (size_t)S, &blobBytes);
        ANEWeightBlob wb = {"@model_path/weights/peri_z.bin", blob, blobBytes};

        char SS[40], SH[40], SV[40], SCOL[40], SROW[40];
        snprintf(SS, sizeof(SS), "[1, 1, %d, %d]", S, S);
        snprintf(SH, sizeof(SH), "[1, 1, %d, %d]", S, S - 1);
        snprintf(SV, sizeof(SV), "[1, 1, %d, %d]", S - 1, S);
        snprintf(SCOL, sizeof(SCOL), "[1, 1, %d, 1]", S);
        snprintf(SROW, sizeof(SROW), "[1, 1, 1, %d]", S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 10, %d, %d]> s_in) {\n", S, S];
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
    @autoreleasepool {
        int S = std::max(32, ((gridXY + 31) / 32) * 32);
        int Z = std::max(4, std::min(16, gridZ));
        int totalC = 18 * Z + 4;

        std::vector<float> gxyz(3 * Z * S * S, 0.0f);
        for (int z = 0; z < Z; z++) {
            float nz = -1.0f + 2.0f * ((float)z + 0.5f) / (float)Z;
            for (int y = 0; y < S; y++) {
                float ny = -1.0f + 2.0f * ((float)y + 0.5f) / (float)S;
                for (int x = 0; x < S; x++) {
                    float nx = -1.0f + 2.0f * ((float)x + 0.5f) / (float)S;
                    gxyz[(0 * Z + z) * S * S + y * S + x] = nx;
                    gxyz[(1 * Z + z) * S * S + y * S + x] = ny;
                    gxyz[(2 * Z + z) * S * S + y * S + x] = nz;
                }
            }
        }
        std::vector<float> zSlice(S * S, 0.0f);
        std::vector<float> zCol(Z * S, 0.0f);
        std::vector<float> zRow(Z * S, 0.0f);
        std::vector<float> sobelW(2 * 9, 0.0f);
        const float sxk[9] = {-1,0,1,-2,0,2,-1,0,1};
        const float syk[9] = {-1,-2,-1,0,0,0,1,2,1};
        for (int i = 0; i < 9; i++) { sobelW[i] = sxk[i] * 0.25f; sobelW[9 + i] = syk[i] * 0.25f; }
        std::vector<float> zBias(2, 0.0f);

        std::vector<std::vector<float>> chunks = {gxyz, zSlice, zCol, zRow, sobelW, zBias};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = pack_multi_fp16_chunks(chunks, offsets, &blobBytes);
        ANEWeightBlob wb = {"@model_path/weights/fog3d.bin", blob, blobBytes};

        char SZ[40], SZH[40], SZV[40], SZZ[40], S11[40], S21[40];
        snprintf(SZ,  sizeof(SZ),  "[1, %d, %d, %d]", Z, S, S);
        snprintf(SZH, sizeof(SZH), "[1, %d, %d, %d]", Z, S, S - 1);
        snprintf(SZV, sizeof(SZV), "[1, %d, %d, %d]", Z, S - 1, S);
        snprintf(SZZ, sizeof(SZZ), "[1, %d, %d, %d]", Z - 1, S, S);
        snprintf(S11, sizeof(S11), "[1, 1, %d, %d]", S, S);
        snprintf(S21, sizeof(S21), "[1, 2, %d, %d]", S, S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, %d, %d, %d]> a_state, tensor<fp16, [1, 1, 1, 32]> b_cmd) {\n", totalC, S, S];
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
        addC("c_adv", 0.35f); addC("c_one", 1.0f); addC("c_zero", 0.0f); addC("c_eps", 0.002f);
        addC("c_invZ", 1.0f / (float)Z);
        [mil appendString:@"        fp16 u_lo = const()[name = string(\"u_lo\"), val = fp16(-0.28)];\n"];
        [mil appendString:@"        fp16 u_hi = const()[name = string(\"u_hi\"), val = fp16(0.28)];\n"];
        [mil appendString:@"        fp16 f_lo = const()[name = string(\"f_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 f_hi = const()[name = string(\"f_hi\"), val = fp16(4.0)];\n"];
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
    @autoreleasepool {
        int S = std::max(32, ((gridXY + 31) / 32) * 32);
        int Z = std::max(4, std::min(16, gridZ));
        int steps = std::max(1, std::min(6, substeps));
        int totalC = 6 * Z + 4;

        std::vector<float> zSlice(S * S, 0.0f);
        std::vector<float> zCol(Z * S, 0.0f);
        std::vector<float> zRow(Z * S, 0.0f);
        std::vector<float> sobelW(2 * 9, 0.0f);
        const float sxk[9] = {-1,0,1,-2,0,2,-1,0,1};
        const float syk[9] = {-1,-2,-1,0,0,0,1,2,1};
        for (int i = 0; i < 9; i++) { sobelW[i] = sxk[i] * 0.25f; sobelW[9 + i] = syk[i] * 0.25f; }
        std::vector<float> zBias(2, 0.0f);

        std::vector<std::vector<float>> chunks = {zSlice, zCol, zRow, sobelW, zBias};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = pack_multi_fp16_chunks(chunks, offsets, &blobBytes);
        ANEWeightBlob wb = {"@model_path/weights/euler3d.bin", blob, blobBytes};

        char SZ[40], SZH[40], SZV[40], SZZ[40], S11[40], S21[40];
        snprintf(SZ,  sizeof(SZ),  "[1, %d, %d, %d]", Z, S, S);
        snprintf(SZH, sizeof(SZH), "[1, %d, %d, %d]", Z, S, S - 1);
        snprintf(SZV, sizeof(SZV), "[1, %d, %d, %d]", Z, S - 1, S);
        snprintf(SZZ, sizeof(SZZ), "[1, %d, %d, %d]", Z - 1, S, S);
        snprintf(S11, sizeof(S11), "[1, 1, %d, %d]", S, S);
        snprintf(S21, sizeof(S21), "[1, 2, %d, %d]", S, S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, %d, %d, %d]> s_in) {\n", totalC, S, S];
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
        addC("c_cfl", cfl);
        addC("c_hcfl", 0.5f * cfl);
        addC("c_nl", 0.30f * (gammaGas - 1.0f));
        addC("c_visc", 0.06f);
        addC("c_dmp", 0.996f);
        addC("c_tdmp", 0.985f);
        addC("c_one", 1.0f);
        addC("c_invZ", 1.0f / (float)Z);
        [mil appendString:@"        fp16 p_lo = const()[name = string(\"p_lo\"), val = fp16(-6.0)];\n"];
        [mil appendString:@"        fp16 p_hi = const()[name = string(\"p_hi\"), val = fp16(18.0)];\n"];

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

            mx = B.clip(SZ, B.bin("mul", SZ, B.bin("mul", SZ, B.bin("sub", SZ, mx, B.bin("mul", SZ, dpx, @"c_hcfl")), @"c_dmp"), openM), "p_lo", "p_hi");
            my = B.clip(SZ, B.bin("mul", SZ, B.bin("mul", SZ, B.bin("sub", SZ, my, B.bin("mul", SZ, dpy, @"c_hcfl")), @"c_dmp"), openM), "p_lo", "p_hi");
            mz = B.clip(SZ, B.bin("mul", SZ, B.bin("mul", SZ, B.bin("sub", SZ, mz, B.bin("mul", SZ, dpz, @"c_hcfl")), @"c_dmp"), openM), "p_lo", "p_hi");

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

ANEKernel *physics_compile_wet_body_film_3d(int gridSize, int substeps, float gravFlow, float evapRate, float dripThresh, char *errBuf, size_t errBufSize) {
    @autoreleasepool {
        int S = std::max(32, ((gridSize + 31) / 32) * 32);
        int steps = std::max(1, std::min(6, substeps));

        std::vector<float> zCol(S, 0.0f);
        size_t blobBytes = 0;
        uint8_t *blob = ane_make_fp16_blob(zCol.data(), (size_t)S, &blobBytes);
        ANEWeightBlob wb = {"@model_path/weights/wetbody_z.bin", blob, blobBytes};

        char SS[40], SH[40], SV[40], SCOL[40], SROW[40];
        snprintf(SS, sizeof(SS), "[1, 1, %d, %d]", S, S);
        snprintf(SH, sizeof(SH), "[1, 1, %d, %d]", S, S - 1);
        snprintf(SV, sizeof(SV), "[1, 1, %d, %d]", S - 1, S);
        snprintf(SCOL, sizeof(SCOL), "[1, 1, %d, 1]", S);
        snprintf(SROW, sizeof(SROW), "[1, 1, 1, %d]", S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 8, %d, %d]> s_in) {\n", S, S];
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

        [mil appendFormat:@"        tensor<fp16, %s> zCol = const()[name = string(\"zCol\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/wetbody_z.bin\"), offset = uint64(64)))];\n", SCOL, SCOL];
        [mil appendFormat:@"        tensor<fp16, %s> zRow = const()[name = string(\"zRow\"), val = tensor<fp16, %s>(BLOBFILE(path = string(\"@model_path/weights/wetbody_z.bin\"), offset = uint64(64)))];\n", SROW, SROW];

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
        addC("c_one", 1.0f);
        addC("c_zero", 0.0f);
        [mil appendString:@"        fp16 z_lo = const()[name = string(\"z_lo\"), val = fp16(0.0)];\n"];
        [mil appendString:@"        fp16 o_hi = const()[name = string(\"o_hi\"), val = fp16(1.0)];\n"];
        [mil appendString:@"        fp16 h_hi = const()[name = string(\"h_hi\"), val = fp16(4.0)];\n"];

        const char *cNames[8] = {"hf","vxf","vyf","slope","rough","temps","drip","muf"};
        for (int c = 0; c < 8; c++)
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

        NSString *hf = @"hf", *vx = @"vxf", *vy = @"vyf", *dripAcc = @"c_zero";
        NSString *pinMap = B.bin("mul", SS, @"rough", @"c_pin");
        NSString *evMap = B.bin("mul", SS, @"c_evap", B.bin("add", SS, @"c_evbase", @"temps"));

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
        NSString *muOut = B.bin("sub", SS, @"c_mudry", B.bin("mul", SS, wetFrac, @"c_mudrp"));

        [mil appendFormat:@"        tensor<fp16, [1, 8, %d, %d]> out = concat(axis = ax1, interleave = fls, values = (%@, %@, %@, slope, rough, temps, %@, %@))[name = string(\"out_cat\")];\n",
         S, S, hf, vx, vy, dripAcc, muOut];
        [mil appendString:@"    } -> (out);\n}\n"];

        ANEKernel *res = ane_compile_mil(mil.UTF8String, &wb, 1, (size_t)8 * S * S, errBuf, errBufSize);
        free(blob);
        return res;
    }
}

ANEKernel *physics_compile_wet_cloth_3d(int gridN, int substeps, float dt, float kSpring, float gravity, float wickRate, char *errBuf, size_t errBufSize) {
    @autoreleasepool {
        int S = std::max(32, ((gridN + 31) / 32) * 32);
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
        uint8_t *blob = pack_multi_fp16_chunks(chunks, offsets, &blobBytes);
        ANEWeightBlob wb = {"@model_path/weights/wetcloth.bin", blob, blobBytes};

        char SS[40], S3[40];
        snprintf(SS, sizeof(SS), "[1, 1, %d, %d]", S, S);
        snprintf(S3, sizeof(S3), "[1, 3, %d, %d]", S, S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 10, %d, %d]> s_in) {\n", S, S];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        string padSame = const()[name = string(\"padSame\"), val = string(\"same\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st1 = const()[name = string(\"st1\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd0 = const()[name = string(\"pd0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        int32 gr1 = const()[name = string(\"gr1\"), val = int32(1)];\n"];
        [mil appendString:@"        int32 gr3 = const()[name = string(\"gr3\"), val = int32(3)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S, S];
        [mil appendFormat:@"        tensor<int32, [4]> sz3 = const()[name = string(\"sz3\"), val = tensor<int32, [4]>([1, 3, %d, %d])];\n", S, S];
        for (int c = 0; c < 10; c++)
            [mil appendFormat:@"        tensor<int32, [4]> b%d = const()[name = string(\"b%d\"), val = tensor<int32, [4]>([0, %d, 0, 0])];\n", c, c, c];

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
    @autoreleasepool {
        int L = std::max(8, std::min(32, segments));
        int S = std::max(32, ((numStrands + 31) / 32) * 32);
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
        uint8_t *blob = pack_multi_fp16_chunks(chunks, offsets, &blobBytes);
        ANEWeightBlob wb = {"@model_path/weights/wethair.bin", blob, blobBytes};

        char SLS[40], SWLS[40];
        snprintf(SLS,  sizeof(SLS),  "[1, 1, %d, %d]", L, S);
        snprintf(SWLS, sizeof(SWLS), "[1, %d, %d, %d]", KWin, L, S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 12, %d, %d]> a_state, tensor<fp16, [1, 1, 1, 32]> b_cmd) {\n", L, S];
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
    @autoreleasepool {
        int S = std::max(32, ((gridSize + 31) / 32) * 32);
        int steps = std::max(1, std::min(8, substeps));

        std::vector<float> lapW(9, 0.0f);
        const float lk[9] = {0.1667f, 0.6667f, 0.1667f, 0.6667f, -3.3333f, 0.6667f, 0.1667f, 0.6667f, 0.1667f};
        for (int k = 0; k < 9; k++) lapW[k] = lk[k] * c2;
        std::vector<float> lapB(1, 0.0f);

        std::vector<std::vector<float>> chunks = {lapW, lapB};
        std::vector<uint64_t> offsets;
        size_t blobBytes = 0;
        uint8_t *blob = pack_multi_fp16_chunks(chunks, offsets, &blobBytes);
        ANEWeightBlob wb = {"@model_path/weights/acoustic25d.bin", blob, blobBytes};

        char SS[40];
        snprintf(SS, sizeof(SS), "[1, 1, %d, %d]", S, S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 6, %d, %d]> s_in) {\n", S, S];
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

ANEKernel *physics_compile_neural_multigrid_2d(int gridSize, int mode, int postPolishIters, char *errBuf, size_t errBufSize) {
    @autoreleasepool {
        int S = std::max(64, ((gridSize + 31) / 32) * 32);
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
        uint8_t *blob = pack_multi_fp16_chunks(chunks, offsets, &blobBytes);
        ANEWeightBlob wb = {"@model_path/weights/mg2d.bin", blob, blobBytes};

        char SH0[40], SH1[40], SH2[40], SH3[40];
        snprintf(SH0, sizeof(SH0), "[1, 1, %d, %d]", S, S);
        snprintf(SH1, sizeof(SH1), "[1, 1, %d, %d]", S1, S1);
        snprintf(SH2, sizeof(SH2), "[1, 1, %d, %d]", S2, S2);
        snprintf(SH3, sizeof(SH3), "[1, 1, %d, %d]", S3, S3);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 4, %d, %d]> s_in) {\n", S, S];
        [mil appendString:@"        int32 ax1 = const()[name = string(\"ax1\"), val = int32(1)];\n"];
        [mil appendString:@"        bool fls = const()[name = string(\"fls\"), val = bool(false)];\n"];
        [mil appendString:@"        string padSame = const()[name = string(\"padSame\"), val = string(\"same\")];\n"];
        [mil appendString:@"        string padValid = const()[name = string(\"padValid\"), val = string(\"valid\")];\n"];
        [mil appendString:@"        tensor<int32, [2]> st1 = const()[name = string(\"st1\"), val = tensor<int32, [2]>([1, 1])];\n"];
        [mil appendString:@"        tensor<int32, [2]> st2 = const()[name = string(\"st2\"), val = tensor<int32, [2]>([2, 2])];\n"];
        [mil appendString:@"        tensor<int32, [4]> pd0 = const()[name = string(\"pd0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
        [mil appendString:@"        int32 gr1 = const()[name = string(\"gr1\"), val = int32(1)];\n"];
        [mil appendFormat:@"        tensor<int32, [4]> sz1 = const()[name = string(\"sz1\"), val = tensor<int32, [4]>([1, 1, %d, %d])];\n", S, S];
        for (int c = 0; c < 4; c++)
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

            NSString *rhs1 = convOp(SH1, "restW", "padSame", "st2", r0);
            NSString *e1 = B.bin("mul", SH1, B.bin("mul", SH1, rhs1, @"c_w08"), open1);
            e1 = smooth(SH1, e1, rhs1, open1, "c_w08");
            NSString *r1 = B.bin("mul", SH1, B.bin("sub", SH1, rhs1, convOp(SH1, "lapW", "padSame", "st1", e1)), open1);

            NSString *rhs2 = convOp(SH2, "restW", "padSame", "st2", r1);
            NSString *e2 = B.bin("mul", SH2, B.bin("mul", SH2, rhs2, @"c_w08"), open2);
            e2 = smooth(SH2, e2, rhs2, open2, "c_w08");
            NSString *r2 = B.bin("mul", SH2, B.bin("sub", SH2, rhs2, convOp(SH2, "lapW", "padSame", "st1", e2)), open2);

            NSString *rhs3 = convOp(SH3, "restW", "padSame", "st2", r2);
            NSString *e3 = B.bin("mul", SH3, B.bin("mul", SH3, rhs3, @"c_wc1"), open3);
            for (int k = 0; k < 10; k++) {
                e3 = smooth(SH3, e3, rhs3, open3, (k & 1) ? "c_wc2" : "c_wc1");
            }

            e2 = B.bin("mul", SH2, B.bin("add", SH2, e2, upOp(SH2, e3)), open2);
            e2 = smooth(SH2, e2, rhs2, open2, "c_w08");
            e2 = smooth(SH2, e2, rhs2, open2, "c_w08");

            e1 = B.bin("mul", SH1, B.bin("add", SH1, e1, upOp(SH1, e2)), open1);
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
        uint8_t *blob = pack_multi_fp16_chunks(chunks, offsets, &blobBytes);
        ANEWeightBlob wb = {"@model_path/weights/qtt128.bin", blob, blobBytes};

        char SM[40], SR[40];
        snprintf(SM, sizeof(SM), "[1, 1, %d, %d]", R, N);
        snprintf(SR, sizeof(SR), "[1, 1, %d, %d]", R, R);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 5, %d, %d]> s_in) {\n", R, N];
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
            NSString *nrm2 = B.rsum("[1, 1, 1, 1]", B.bin("mul", SM, uX, uX), "redHW");
            NSString *invN = B.bin("real_div", "[1, 1, 1, 1]", @"c_one", B.un("sqrt", "[1, 1, 1, 1]", B.bin("add", "[1, 1, 1, 1]", nrm2, @"c_eps")));
            NSString *Q = B.bin("mul", SM, uX, invN);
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
    @autoreleasepool {
        int N = std::max(32, ((numPorts + 31) / 32) * 32);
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
        uint8_t *blob = pack_multi_fp16_chunks(chunks, offsets, &blobBytes);
        ANEWeightBlob wb = {"@model_path/weights/koop_phnn.bin", blob, blobBytes};

        char SN[40], S8[40];
        snprintf(SN, sizeof(SN), "[1, 1, 1, %d]", N);
        snprintf(S8, sizeof(S8), "[1, 8, 1, %d]", N);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 16, 1, %d]> a_state, tensor<fp16, [1, 1, 1, 32]> b_cmd) {\n", N];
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
        NSString *sqMs = B.un("sqrt", SN, B.bin("add", SN, @"ims", @"c_eps"));
        NSString *sqMf = B.un("sqrt", SN, B.bin("add", SN, @"imf", @"c_eps"));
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

            qs = B.clip(SN, B.bin("add", SN, qs, B.bin("mul", SN, B.bin("mul", SN, ps, @"ims"), @"c_dt")), "s_lo", "s_hi");
            qf = B.clip(SN, B.bin("add", SN, qf, B.bin("mul", SN, B.bin("mul", SN, pf, @"imf"), @"c_dt")), "s_lo", "s_hi");

            ps = B.clip(SN, B.bin("sub", SN, ps, B.bin("mul", SN, B.bin("mul", SN, @"ks", qs), @"c_hdt")), "s_lo", "s_hi");
            pf = B.clip(SN, B.bin("add", SN, B.bin("sub", SN, pf, B.bin("mul", SN, B.bin("mul", SN, @"kf", qf), @"c_hdt")), uHdt), "s_lo", "s_hi");

            NSString *ws = B.bin("mul", SN, ps, sqMs);
            NSString *wf = B.bin("mul", SN, pf, sqMf);
            NSString *ek0 = B.bin("add", SN, B.bin("mul", SN, ws, ws), B.bin("mul", SN, wf, wf));
            NSString *wsR = B.bin("add", SN, B.bin("mul", SN, cTh, ws), B.bin("mul", SN, sTh, wf));
            NSString *wfR = B.bin("sub", SN, B.bin("mul", SN, cTh, wf), B.bin("mul", SN, sTh, ws));
            NSString *ek1 = B.bin("add", SN, B.bin("mul", SN, wsR, wsR), B.bin("mul", SN, wfR, wfR));
            NSString *pScale = B.clip(SN, B.un("sqrt", SN, B.bin("real_div", SN, B.bin("add", SN, ek0, @"c_eps"), B.bin("add", SN, ek1, @"c_eps"))), "d_lo", "d_hi");
            NSString *wsN = B.bin("mul", SN, wsR, pScale);
            NSString *wfN = B.bin("mul", SN, wfR, pScale);
            ps = B.bin("mul", SN, B.bin("mul", SN, wsN, invSqMs), dmpF);
            pf = B.bin("mul", SN, B.bin("mul", SN, wfN, invSqMf), dmpF);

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

        NSString *hSol = B.bin("mul", SN, B.bin("add", SN, B.bin("mul", SN, @"ks", B.bin("mul", SN, qs, qs)), B.bin("mul", SN, @"ims", B.bin("mul", SN, ps, ps))), @"c_half");
        NSString *hFld = B.bin("mul", SN, B.bin("add", SN, B.bin("mul", SN, @"kf", B.bin("mul", SN, qf, qf)), B.bin("mul", SN, @"imf", B.bin("mul", SN, pf, pf))), @"c_half");
        NSString *hTot = B.bin("add", SN, hSol, hFld);
        NSString *eTurb = B.bin("mul", SN, B.bin("add", SN, B.bin("mul", SN, tu, tu), B.bin("mul", SN, tv, tv)), @"c_half");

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
    @autoreleasepool {
        int S = std::max(32, ((gridSize + 31) / 32) * 32);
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
        uint8_t *blob = pack_multi_fp16_chunks(chunks, offsets, &blobBytes);
        ANEWeightBlob wb = {"@model_path/weights/parafine.bin", blob, blobBytes};

        char SK[40];
        snprintf(SK, sizeof(SK), "[1, %d, %d, %d]", K, S, S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, %s> s_in) {\n", SK];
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
    @autoreleasepool {
        int S = std::max(32, ((gridSize + 31) / 32) * 32);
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
        uint8_t *blob = pack_multi_fp16_chunks(chunks, offsets, &blobBytes);
        ANEWeightBlob wb = {"@model_path/weights/paracoarse.bin", blob, blobBytes};

        char SS[40];
        snprintf(SS, sizeof(SS), "[1, 1, %d, %d]", S, S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, %s> s_in) {\n", SS];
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
    @autoreleasepool {
        int S = std::max(32, ((gridSize + 31) / 32) * 32);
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
        uint8_t *blob = pack_multi_fp16_chunks(chunks, offsets, &blobBytes);
        ANEWeightBlob wb = {"@model_path/weights/radgi2d.bin", blob, blobBytes};

        char SS[40], S3[40];
        snprintf(SS, sizeof(SS), "[1, 1, %d, %d]", S, S);
        snprintf(S3, sizeof(S3), "[1, 3, %d, %d]", S, S);

        NSMutableString *mil = [NSMutableString stringWithUTF8String:MIL_HEADER];
        [mil appendFormat:@"    func main<ios18>(tensor<fp16, [1, 8, %d, %d]> s_in) {\n", S, S];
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
        addC("c_one", 1.0f); addC("c_dec", decay);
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
