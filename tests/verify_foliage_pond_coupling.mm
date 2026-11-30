#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../include/star_physics.h"

static bool all_finite(const std::vector<float> &v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

int main(void) {
    @autoreleasepool {
        if (!sp_init()) {
            fprintf(stderr, "FAIL: sp_init failed\n");
            return 1;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "FAIL: no Metal device\n");
            return 1;
        }

        const int H = 32, W = 32;
        const size_t N = (size_t)H * (size_t)W;
        SPFoliageConfig cfg{};
        cfg.dt = 1.0f / 60.0f;
        cfg.pond_cx = 0.0f;
        cfg.pond_cz = 1.65f;
        cfg.pond_rx = 7.28f;
        cfg.pond_rz = 7.15f;
        cfg.water_y = 0.016f;
        cfg.wave_half_extent = 8.2f;
        cfg.bank_base_y = 0.48f;
        cfg.bridge_half_x = 7.4f;
        cfg.bridge_half_z = 1.36f;
        cfg.bridge_base_y = 0.56f;
        cfg.bridge_arch_y = 1.35f;
        cfg.world_half_x = 16.5f;
        cfg.world_half_z = 15.5f;
        cfg.air_drag = 0.16f;
        cfg.water_drift_scale = 0.08f;

        std::vector<SPFoliageSpec> specs(N);
        for (size_t i = 0; i < N; i++) {
            float a = (float)(i % 64) * (6.2831853f / 64.0f);
            specs[i].spawn_x = -6.0f + 12.0f * ((float)(i % 32) / 31.0f);
            specs[i].spawn_y = 3.5f + 2.5f * ((float)(i / 32) / 31.0f);
            specs[i].spawn_z = -4.0f + 10.0f * ((float)(i / 32) / 31.0f);
            specs[i].fall_speed = 0.35f + 0.30f * ((float)(i % 7) / 6.0f);
            specs[i].flutter_amp = 0.22f;
            specs[i].flutter_freq = 1.25f + 0.25f * (float)(i % 5);
            specs[i].wind_drag = (i < 768) ? 1.0f : 0.78f;
            specs[i].phase = a;
            specs[i].settle_lifetime = 8.0f + 4.0f * ((float)(i % 5) / 4.0f);
            specs[i].lift_threshold = (i == 1000) ? 0.55f : 1.15f;
        }
        // Particle 0: controlled drop directly over open pond water (x=0, z=4.0)
        specs[0].spawn_x = 0.0f;
        specs[0].spawn_y = 4.5f;
        specs[0].spawn_z = 4.0f;
        specs[0].fall_speed = 0.60f;
        specs[0].flutter_amp = 0.0f;
        specs[0].wind_drag = 0.5f;
        // Particle 1000: dry leaf over grassy shore (x=-10.0, z=4.0)
        specs[1000].spawn_x = -10.0f;
        specs[1000].spawn_y = 4.0f;
        specs[1000].spawn_z = 4.0f;
        specs[1000].fall_speed = 0.80f;
        specs[1000].flutter_amp = 0.0f;
        specs[1000].wind_drag = 1.0f;
        specs[1000].lift_threshold = 0.50f;

        char err[256] = {0};
        SPKernel *foliage = sp_create_foliage_drift_3d(H, W, &cfg, specs.data(), (int)N, err, sizeof(err));
        if (!foliage) {
            fprintf(stderr, "FAIL: sp_create_foliage_drift_3d: %s\n", err);
            return 1;
        }
        const int WS = 256;
        SPKernel *wave = sp_create_pond_wave_2d(WS, 2, 0.986f, 0.14f, 0.065f, 0.026f, err, sizeof(err));
        if (!wave) {
            fprintf(stderr, "FAIL: sp_create_pond_wave_2d: %s\n", err);
            sp_destroy_kernel(foliage);
            return 1;
        }
        if (!sp_link_kernels(foliage, wave)) {
            fprintf(stderr, "FAIL: sp_link_kernels failed\n");
            sp_destroy_kernel(wave);
            sp_destroy_kernel(foliage);
            return 1;
        }

        // Seed foliage: park particles 1..999 high in air so particle 0 is the ONLY pond touch
        std::vector<float> fstate(8 * N, 0.0f);
        for (size_t i = 0; i < N; i++) {
            fstate[0 * N + i] = specs[i].spawn_x;
            fstate[1 * N + i] = 6.0f;
            fstate[2 * N + i] = specs[i].spawn_z;
            fstate[4 * N + i] = -specs[i].fall_speed;
        }
        fstate[0 * N + 0] = 0.0f;
        fstate[1 * N + 0] = 0.25f;
        fstate[2 * N + 0] = 4.0f;
        fstate[4 * N + 0] = -0.60f;
        fstate[0 * N + 1000] = -10.0f;
        fstate[1 * N + 1000] = 0.72f;
        fstate[2 * N + 1000] = 4.0f;
        fstate[4 * N + 1000] = -0.80f;
        sp_write_state_f32(foliage, fstate.data(), fstate.size());

        // Seed pond wave with smooth absorbing shoreline sponge
        const size_t wplane = (size_t)WS * (size_t)WS;
        std::vector<float> wstate(5 * wplane, 0.0f);
        for (int y = 0; y < WS; y++) {
            float wz = cfg.pond_cz + (-1.0f + 2.0f * ((float)y + 0.5f) / (float)WS) * cfg.wave_half_extent;
            for (int x = 0; x < WS; x++) {
                float wx = cfg.pond_cx + (-1.0f + 2.0f * ((float)x + 0.5f) / (float)WS) * cfg.wave_half_extent;
                float rx = (wx - cfg.pond_cx) / cfg.pond_rx;
                float rz = (wz - cfg.pond_cz) / cfg.pond_rz;
                float rad = sqrtf(rx * rx + rz * rz);
                float mask = 0.0f;
                if (x >= 2 && x < WS - 2 && y >= 2 && y < WS - 2 && rad < 0.995f) {
                    float t = std::clamp((rad - 0.84f) / (0.995f - 0.84f), 0.0f, 1.0f);
                    mask = 1.0f - t * t * (3.0f - 2.0f * t);
                }
                wstate[2 * wplane + (size_t)y * (size_t)WS + (size_t)x] = mask;
            }
        }
        sp_write_state_f32(wave, wstate.data(), wstate.size());

        // Test 1: Async hardware-fenced NPU-to-NPU petal drop -> wave ripple with ZERO CPU locks
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        uint64_t seq = 0;
        sp_reset_cpu_state_lock_count();

        SPCommandPacket fcmd{};
        fcmd.dt_scale = 1.0f;
        SPCommandPacket wcmd{};
        wcmd.blast_radius = 0.045f;

        for (int s = 0; s < 45; s++) {
            fcmd.quake_phase = fmodf((float)s / 60.0f, 25.132741f);
            wcmd.quake_phase = fmodf((float)s / 60.0f, 12.566370f);
            sp_write_cmd(foliage, &fcmd);
            sp_write_cmd(wave, &wcmd);
            if (!sp_step_async_chain_metal(foliage, 1, (__bridge void *)ev, &seq, NULL, 0, err, sizeof(err)) ||
                !sp_step_async_chain_metal(wave, 1, (__bridge void *)ev, &seq, NULL, 0, err, sizeof(err))) {
                fprintf(stderr, "FAIL: async chain step %d: %s\n", s, err);
                return 1;
            }
        }
        if (![ev waitUntilSignaledValue:seq timeoutMS:2000]) {
            fprintf(stderr, "FAIL: hardware fence wait timed out\n");
            return 1;
        }
        uint64_t locks_after_chain = sp_get_cpu_state_lock_count();
        if (locks_after_chain != 0) {
            fprintf(stderr, "FAIL: expected 0 steady-state CPU state locks, got %llu\n",
                    (unsigned long long)locks_after_chain);
            return 1;
        }

        // Read back state to verify petal 0 settled smoothly on water (zero bounce) & created a real wave ripple
        sp_read_state_f32(foliage, fstate.data(), fstate.size());
        sp_read_state_f32(wave, wstate.data(), wstate.size());
        if (!all_finite(fstate) || !all_finite(wstate)) {
            fprintf(stderr, "FAIL: non-finite values detected\n");
            return 1;
        }
        float p0_y = fstate[1 * N + 0];
        float p0_vy = fstate[4 * N + 0];
        float p0_set = fstate[6 * N + 0];
        float p0_flg = fstate[7 * N + 0];
        float p1000_flg = fstate[7 * N + 1000];
        float max_wave = 0.0f;
        float ripple_near_p0 = 0.0f;
        int tx0 = (int)((((0.0f - cfg.pond_cx) / cfg.wave_half_extent) * 0.5f + 0.5f) * WS);
        int ty0 = (int)((((4.0f - cfg.pond_cz) / cfg.wave_half_extent) * 0.5f + 0.5f) * WS);
        for (int y = 0; y < WS; y++) {
            for (int x = 0; x < WS; x++) {
                float ah = fabsf(wstate[(size_t)y * (size_t)WS + (size_t)x]);
                if (ah > max_wave) max_wave = ah;
                if (abs(x - tx0) <= 28 && abs(y - ty0) <= 28 && ah > ripple_near_p0)
                    ripple_near_p0 = ah;
            }
        }
        printf("Test 1 (NPU petal->pond ripple): p0 y=%.4f vy=%.4f set=%.3f flg=%.2f | p1000 flg=%.2f | ripple_near=%.5f max_wave=%.5f | locks=%llu\n",
               p0_y, p0_vy, p0_set, p0_flg, p1000_flg, ripple_near_p0, max_wave, (unsigned long long)locks_after_chain);
        if (fabsf(p0_y - (cfg.water_y + 0.016f)) > 0.008f || fabsf(p0_vy) > 0.01f || p0_flg < 0.9f) {
            fprintf(stderr, "FAIL: petal 0 did not settle cleanly on pond water without bouncing\n");
            return 1;
        }
        if (ripple_near_p0 < 0.004f || max_wave > 0.50f) {
            fprintf(stderr, "FAIL: petal-to-pond NPU ripple outside clean expected range\n");
            return 1;
        }
        if (fabsf(p1000_flg - 0.5f) > 0.1f) {
            fprintf(stderr, "FAIL: dry leaf 1000 did not settle on land (flg=%.2f)\n", p1000_flg);
            return 1;
        }

        // Test 2: Wind gust lifts dry leaf 1000 off the ground while wet petal 0 stays floating on pond
        float p1000_y_before = fstate[1 * N + 1000];
        fcmd.quake_amp = 1.8f;
        fcmd.wind_x = 2.4f;
        fcmd.wind_y = 0.15f;
        fcmd.wind_z = 0.8f;
        for (int s = 0; s < 20; s++) {
            fcmd.quake_phase = fmodf((float)(45 + s) / 60.0f, 25.132741f);
            sp_write_cmd(foliage, &fcmd);
            if (sp_step(foliage, err, sizeof(err)) < 0.0) {
                fprintf(stderr, "FAIL: gust step %d: %s\n", s, err);
                return 1;
            }
        }
        sp_read_state_f32(foliage, fstate.data(), fstate.size());
        float p1000_y_after = fstate[1 * N + 1000];
        float p1000_flg_after = fstate[7 * N + 1000];
        float p0_flg_after = fstate[7 * N + 0];
        printf("Test 2 (Wind gust lift): dry leaf y %.4f -> %.4f (flg %.2f), wet petal flg=%.2f\n",
               p1000_y_before, p1000_y_after, p1000_flg_after, p0_flg_after);
        if (p1000_flg_after > 0.1f || p1000_y_after <= p1000_y_before + 0.03f) {
            fprintf(stderr, "FAIL: wind gust did not lift dry settled leaf cleanly\n");
            return 1;
        }
        if (p0_flg_after < 0.9f) {
            fprintf(stderr, "FAIL: wet petal on pond should remain floating on water surface\n");
            return 1;
        }

        // Test 3: 300-step stress + timing + wind-drifted volumetric fog persistence
        SPKernel *fog = sp_create_volumetric_fog_3d(64, 8, 0.72f, 0.04f, err, sizeof(err));
        if (!fog) {
            fprintf(stderr, "FAIL: sp_create_volumetric_fog_3d: %s\n", err);
            return 1;
        }
        const size_t fplane = 64 * 64;
        std::vector<float> fogs((18 * 8 + 4) * fplane, 0.0f);
        const float w0 = 2.0f/9.0f, w1 = 1.0f/9.0f, w2 = 1.0f/72.0f;
        for (int q = 0; q < 15; q++) {
            float wq = (q == 0) ? w0 : (q <= 6 ? w1 : w2);
            for (int z = 0; z < 8; z++)
                std::fill_n(fogs.data() + (size_t)(q * 8 + z) * fplane, fplane, wq);
        }
        for (int y = 26; y < 38; y++) {
            for (int x = 26; x < 38; x++) {
                size_t c = (size_t)y * 64 + (size_t)x;
                fogs[(size_t)(15 * 8 + 0) * fplane + c] = 1.0f;
                fogs[(size_t)(16 * 8 + 0) * fplane + c] = 0.85f;
            }
        }
        sp_write_state_f32(fog, fogs.data(), fogs.size());

        SPCommandPacket fog_cmd{};
        fog_cmd.dt_scale = 1.0f;
        fog_cmd.quake_amp = 1.40f;
        fog_cmd.throttle = 0.018f;
        fog_cmd.steer = -0.008f;
        fog_cmd.flags = 0.0f;

        double f_us = 0.0, w_us = 0.0, fog_us = 0.0;
        const int kStress = 300;
        for (int s = 0; s < kStress; s++) {
            float t = (float)s / 60.0f;
            fcmd.quake_phase = fmodf(t, 25.132741f);
            fcmd.wind_x = 0.55f + 0.90f * sinf(t * 0.8f);
            fcmd.wind_z = 0.30f + 0.45f * cosf(t * 0.6f);
            fcmd.wind_y = 0.05f * sinf(t * 1.1f);
            fcmd.quake_amp = 0.65f + 0.55f * (0.5f + 0.5f * sinf(t * 0.7f));
            wcmd.quake_phase = fmodf(t, 12.566370f);
            wcmd.quake_amp = 0.035f;
            sp_write_cmd(foliage, &fcmd);
            sp_write_cmd(wave, &wcmd);
            sp_write_cmd(fog, &fog_cmd);
            double tf = sp_step(foliage, err, sizeof(err));
            double tw = sp_step(wave, err, sizeof(err));
            double t3 = sp_step(fog, err, sizeof(err));
            if (tf < 0.0 || tw < 0.0 || t3 < 0.0) {
                fprintf(stderr, "FAIL: stress step %d failed: %s\n", s, err);
                return 1;
            }
            f_us += tf;
            w_us += tw;
            fog_us += t3;
        }
        sp_read_state_f32(foliage, fstate.data(), fstate.size());
        sp_read_state_f32(wave, wstate.data(), wstate.size());
        sp_read_state_f32(fog, fogs.data(), fogs.size());
        if (!all_finite(fstate) || !all_finite(wstate) || !all_finite(fogs)) {
            fprintf(stderr, "FAIL: non-finite values after %d stress steps\n", kStress);
            return 1;
        }
        float max_w_stress = 0.0f, max_fog_z3 = 0.0f, fog_cx_num = 0.0f, fog_cx_den = 0.0f;
        for (size_t i = 0; i < wplane; i++) max_w_stress = fmaxf(max_w_stress, fabsf(wstate[i]));
        for (int y = 0; y < 64; y++) {
            for (int x = 0; x < 64; x++) {
                float d = fogs[(size_t)(15 * 8 + 3) * fplane + (size_t)y * 64 + (size_t)x];
                if (d > max_fog_z3) max_fog_z3 = d;
                fog_cx_num += (float)x * d;
                fog_cx_den += d;
            }
        }
        float fog_mean_x = fog_cx_den > 1e-4f ? (fog_cx_num / fog_cx_den) : 31.5f;
        printf("Test 3 (300-step stability): foliage=%.1fus wave256=%.1fus fog=%.1fus | max_wave=%.4f | fog_z3_max=%.4f fog_cx=%.2f (center=31.5)\n",
               f_us / kStress, w_us / kStress, fog_us / kStress, max_w_stress, max_fog_z3, fog_mean_x);
        if (max_w_stress > 0.65f) {
            fprintf(stderr, "FAIL: pond wave became unstable (max_w=%.4f)\n", max_w_stress);
            return 1;
        }
        if (max_fog_z3 < 0.15f || fog_mean_x <= 32.0f) {
            fprintf(stderr, "FAIL: volumetric fog did not sustain rising wind-drifted steam (z3=%.4f cx=%.2f)\n",
                    max_fog_z3, fog_mean_x);
            return 1;
        }

        // Test 4: Code Tester regression guards (under-bridge float, pause freeze, extreme phase, unbind/self-link, bounds)
        fstate[0 * N + 0] = 0.0f;
        fstate[1 * N + 0] = 0.032f;
        fstate[2 * N + 0] = 1.42f;
        fstate[3 * N + 0] = 0.0f;
        fstate[4 * N + 0] = 0.0f;
        fstate[5 * N + 0] = -0.35f;
        fstate[6 * N + 0] = 0.10f;
        fstate[7 * N + 0] = 1.0f;
        sp_write_state_f32(foliage, fstate.data(), fstate.size());
        fcmd.dt_scale = 1.0f;
        fcmd.wind_x = 0.0f; fcmd.wind_y = 0.0f; fcmd.wind_z = -2.5f; fcmd.quake_amp = 0.2f; fcmd.quake_phase = 1.0f;
        sp_write_cmd(foliage, &fcmd);
        for (int s = 0; s < 40; s++) {
            if (sp_step(foliage, err, sizeof(err)) < 0.0) {
                fprintf(stderr, "FAIL: under-bridge step failed: %s\n", err);
                return 1;
            }
        }
        sp_read_state_f32(foliage, fstate.data(), fstate.size());
        float ub_y = fstate[1 * N + 0], ub_z = fstate[2 * N + 0], ub_flg = fstate[7 * N + 0];
        if (ub_z >= 1.36f || ub_y > 0.06f || ub_flg < 0.9f) {
            fprintf(stderr, "FAIL: floating petal under bridge teleported or stalled (y=%.4f z=%.4f flg=%.2f)\n", ub_y, ub_z, ub_flg);
            return 1;
        }

        // Pause freeze check (dt_scale = 0)
        float pz_before = fstate[2 * N + 0], vz_before = fstate[5 * N + 0];
        fcmd.dt_scale = 0.0f;
        sp_write_cmd(foliage, &fcmd);
        for (int s = 0; s < 10; s++) {
            if (sp_step(foliage, err, sizeof(err)) < 0.0) return 1;
        }
        sp_read_state_f32(foliage, fstate.data(), fstate.size());
        if (fabsf(fstate[2 * N + 0] - pz_before) > 1e-3f || fabsf(fstate[5 * N + 0] - vz_before) > 1e-3f) {
            fprintf(stderr, "FAIL: paused foliage drifted (z %.4f->%.4f vz %.4f->%.4f)\n",
                    pz_before, fstate[2 * N + 0], vz_before, fstate[5 * N + 0]);
            return 1;
        }

        // Extreme quake_phase = 25000.0f with quake_amp = 0.0f (FP16 sin overflow guard)
        fcmd.dt_scale = 1.0f; fcmd.quake_phase = 25000.0f;
        wcmd.quake_phase = 25000.0f; wcmd.quake_amp = 0.0f;
        sp_write_cmd(foliage, &fcmd);
        sp_write_cmd(wave, &wcmd);
        if (sp_step(foliage, err, sizeof(err)) < 0.0 || sp_step(wave, err, sizeof(err)) < 0.0) {
            fprintf(stderr, "FAIL: extreme phase step failed: %s\n", err);
            return 1;
        }
        std::vector<float> aux_out(32, 0.0f);
        sp_read_aux_output_f32(foliage, aux_out.data(), aux_out.size());
        sp_read_state_f32(foliage, fstate.data(), fstate.size());
        sp_read_state_f32(wave, wstate.data(), wstate.size());
        if (!all_finite(aux_out) || !all_finite(fstate) || !all_finite(wstate)) {
            fprintf(stderr, "FAIL: extreme quake_phase produced non-finite output\n");
            return 1;
        }

        // Self-link rejection, clean NULL unbind, and high water_y / large phase validation
        if (sp_link_kernels(foliage, foliage) || sp_link_kernels(wave, wave)) {
            fprintf(stderr, "FAIL: sp_link_kernels accepted self-link\n");
            return 1;
        }
        if (!sp_bind_ext_input_surface(wave, NULL)) {
            fprintf(stderr, "FAIL: sp_bind_ext_input_surface(wave, NULL) failed to unbind\n");
            return 1;
        }
        SPFoliageConfig bad_cfg = cfg;
        bad_cfg.water_y = 60.0f;
        if (sp_create_foliage_drift_3d(8, 32, &bad_cfg, specs.data(), 1, err, sizeof(err)) != NULL) {
            fprintf(stderr, "FAIL: out-of-range water_y=60.0 should be rejected\n");
            return 1;
        }
        SPFoliageConfig high_cfg = cfg;
        high_cfg.water_y = 10.0f;
        SPFoliageSpec hi_spec = specs[0];
        hi_spec.spawn_y = 14.0f;
        hi_spec.phase = 100000.0f;
        SPKernel *hi_k = sp_create_foliage_drift_3d(8, 32, &high_cfg, &hi_spec, 1, err, sizeof(err));
        if (!hi_k) {
            fprintf(stderr, "FAIL: high water_y=10.0 + large phase=1e5 should compile cleanly: %s\n", err);
            return 1;
        }
        std::vector<float> hi_state(8 * 8 * 32, 0.0f);
        sp_write_state_f32(hi_k, hi_state.data(), hi_state.size());
        sp_write_cmd(hi_k, &fcmd);
        if (sp_step(hi_k, err, sizeof(err)) < 0.0) {
            fprintf(stderr, "FAIL: hi_k step failed: %s\n", err);
            return 1;
        }
        sp_read_state_f32(hi_k, hi_state.data(), hi_state.size());
        if (!all_finite(hi_state)) {
            fprintf(stderr, "FAIL: hi_k produced non-finite output\n");
            return 1;
        }
        sp_destroy_kernel(hi_k);
        printf("Test 4 (Regression guards): under-bridge z=%.2f y=%.4f flg=%.2f | pause/phase/unbind/bounds OK\n",
               ub_z, ub_y, ub_flg);

        sp_destroy_kernel(fog);
        sp_destroy_kernel(wave);
        sp_destroy_kernel(foliage);
        printf("PASS: All NPU foliage + pond wave coupling + gust lift + rising wind-drifted fog checks passed!\n");
        return 0;
    }
}
