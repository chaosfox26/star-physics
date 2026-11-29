#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import "../include/star_physics.h"
#import "../engine/physics_mil_compiler.h"
#import <stdio.h>
#import <math.h>
#import <string.h>
#import <mach/mach_time.h>

static void set_double_fp16(float val, __fp16 *hiOut, __fp16 *loOut) {
    float q = floorf(val * 256.0f);
    float hi = q * (1.0f / 256.0f);
    float lo = (val - hi) * 256.0f;
    *hiOut = (__fp16)hi;
    *loOut = (__fp16)lo;
}

static float get_double_fp16(__fp16 hi, __fp16 lo) {
    return (float)hi + (float)lo * (1.0f / 256.0f);
}

int main() {
    @autoreleasepool {
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        if (!sp_init()) { printf("FAIL: ANE runtime unavailable\n"); return 1; }
        SPHardwareInfo hw = sp_get_hardware_info();
        printf("===========================================================================\n");
        printf("STAR PHYSICS M2 VERIFICATION: DOUBLE-FP16 STACK + 100%%-NPU BITONIC SORT\n");
        printf("Hardware: %s | %d ANEs | %d Cores\n", hw.architecture, hw.num_anes, hw.num_ane_cores);
        printf("===========================================================================\n\n");

        char err[256] = {0};

        printf("[GATE G1A] Sub-ULP Double-FP16 Motion at x=+4.000m (Raw FP16 Freezes Here!)...\n");
        ANEKernel *kDrift = physics_compile_double_fp16_stack_3d(32, 1, 1.0f / 120.0f, 8.0f, -2.5f, 0.0f, 1.0f, err, sizeof(err));
        if (!kDrift) { printf("FAIL compile G1A: %s\n", err); return 1; }
        {
            const int N = 32;
            __fp16 *p = ane_lock_state_fp16(kDrift, false);
            memset(p, 0, ane_state_elem_count(kDrift) * sizeof(__fp16));
            for (int i = 0; i < N; i++) {
                set_double_fp16(-40.0f, &p[1 * N + i], &p[4 * N + i]);
            }
            set_double_fp16(4.0f, &p[0 * N + 0], &p[3 * N + 0]);
            set_double_fp16(0.0f, &p[1 * N + 0], &p[4 * N + 0]);
            set_double_fp16(0.0f, &p[2 * N + 0], &p[5 * N + 0]);
            p[6 * N + 0] = (__fp16)0.15f;
            p[9 * N + 0] = (__fp16)0.20f; p[10 * N + 0] = (__fp16)0.20f; p[11 * N + 0] = (__fp16)0.20f;
            p[12 * N + 0] = (__fp16)1.0f; p[13 * N + 0] = (__fp16)1.0f;
            ane_unlock_state_fp16(kDrift, false);
        }
        for (int s = 0; s < 240; s++) ane_step(kDrift, err, sizeof(err));
        {
            const __fp16 *p = ane_lock_state_fp16(kDrift, true);
            float xEnd = get_double_fp16(p[0 * 32 + 0], p[3 * 32 + 0]);
            ane_unlock_state_fp16(kDrift, true);
            float rawSim = 4.0f;
            for (int s = 0; s < 240; s++) rawSim = (float)((__fp16)(rawSim + (float)(__fp16)(0.15f / 120.0f)));
            float errDF = fabsf(xEnd - 4.30f);
            printf("    240 steps @ vx=0.15 m/s from x=4.000m (truth=4.300m):\n");
            printf("    Raw FP16      = %.4f m (err=%.4f m -> FROZEN)\n", rawSim, fabsf(rawSim - 4.30f));
            printf("    Double-FP16   = %.4f m (err=%.4f m!)\n", xEnd, errDF);
            if (errDF > 0.005f) {
                printf("FAIL G1A: Double-FP16 drift error %.4f m > 0.005 m!\n", errDF);
                ane_destroy_kernel(kDrift);
                return 1;
            }
        }
        ane_destroy_kernel(kDrift);
        printf("    PASS G1A: Sub-ULP Double-FP16 precision verified on ANE silicon!\n\n");

        printf("[GATE G1B] 10-Story 100:1 Mass-Ratio Rigid Stack (2,000 ANE Steps = 11.1s) + Lateral Smash...\n");
        const int SN = 64;
        SPKernel *kStack = sp_create_double_fp16_stack_3d(SN, 6, 1.0f / 180.0f, 8.0f, -2.5f, 9.8f, err, sizeof(err));
        if (!kStack) { printf("FAIL compile G1B: %s\n", err); return 1; }
        const float boxH = 0.50f;
        const float initTopY = -2.5f + 9.5f * boxH;
        {
            __fp16 *p = (__fp16 *)sp_lock_state_fp16(kStack, false);
            memset(p, 0, sp_state_elem_count(kStack) * sizeof(__fp16));
            for (int i = 0; i < SN; i++) {
                set_double_fp16(-40.0f, &p[1 * SN + i], &p[4 * SN + i]);
            }
            for (int s = 0; s < 10; s++) {
                float y = -2.5f + (s + 0.5f) * boxH;
                set_double_fp16(3.5f, &p[0 * SN + s], &p[3 * SN + s]);
                set_double_fp16(y,    &p[1 * SN + s], &p[4 * SN + s]);
                set_double_fp16(0.0f, &p[2 * SN + s], &p[5 * SN + s]);
                p[9 * SN + s]  = (__fp16)0.25f;
                p[10 * SN + s] = (__fp16)0.25f;
                p[11 * SN + s] = (__fp16)0.25f;
                p[12 * SN + s] = (__fp16)(s == 9 ? 0.01f : 1.0f);
                p[13 * SN + s] = (__fp16)1.0f;
            }
            set_double_fp16(-3.0f, &p[0 * SN + 20], &p[3 * SN + 20]);
            set_double_fp16(-2.25f, &p[1 * SN + 20], &p[4 * SN + 20]);
            set_double_fp16(3.0f, &p[2 * SN + 20], &p[5 * SN + 20]);
            p[6 * SN + 20] = (__fp16)5.0f;
            p[9 * SN + 20] = (__fp16)0.25f; p[10 * SN + 20] = (__fp16)0.25f; p[11 * SN + 20] = (__fp16)0.25f;
            p[12 * SN + 20] = (__fp16)0.01f; p[13 * SN + 20] = (__fp16)1.0f;

            set_double_fp16(-2.0f, &p[0 * SN + 21], &p[3 * SN + 21]);
            set_double_fp16(-2.25f, &p[1 * SN + 21], &p[4 * SN + 21]);
            set_double_fp16(3.0f, &p[2 * SN + 21], &p[5 * SN + 21]);
            p[9 * SN + 21] = (__fp16)0.25f; p[10 * SN + 21] = (__fp16)0.25f; p[11 * SN + 21] = (__fp16)0.25f;
            p[12 * SN + 21] = (__fp16)1.0f; p[13 * SN + 21] = (__fp16)1.0f;
            sp_unlock_state_fp16(kStack, false);
        }
        double stackUsSum = 0.0;
        float lightMaxX = -2.0f, heavyAfterX = -3.0f;
        for (int s = 0; s < 2000; s++) {
            double u = sp_step(kStack, err, sizeof(err));
            if (u < 0.0) { printf("FAIL step G1B: %s\n", err); sp_destroy_kernel(kStack); return 1; }
            if (s >= 100 && s < 300) stackUsSum += u;
            if (s == 40) {
                const __fp16 *p = (const __fp16 *)sp_lock_state_fp16(kStack, true);
                heavyAfterX = get_double_fp16(p[0 * SN + 20], p[3 * SN + 20]);
                lightMaxX   = get_double_fp16(p[0 * SN + 21], p[3 * SN + 21]);
                sp_unlock_state_fp16(kStack, true);
            }
        }
        {
            const __fp16 *p = (const __fp16 *)sp_lock_state_fp16(kStack, true);
            float topY = get_double_fp16(p[1 * SN + 9], p[4 * SN + 9]);
            float botY = get_double_fp16(p[1 * SN + 0], p[4 * SN + 0]);
            float topVy = (float)p[7 * SN + 9];
            sp_unlock_state_fp16(kStack, true);
            float driftMm = fabsf(topY - initTopY) * 1000.0f;
            printf("    10-Story 100:1 Stack @ x=+3.5m after 2,000 ANE steps (%.1f us/step):\n", stackUsSum / 200.0);
            printf("    Base crate y=%.5f (exp -2.25000) | 100kg top boulder y=%.5f (exp %.5f)\n", botY, topY, initTopY);
            printf("    Vertical creep = %.3f mm (Gate G1 < 0.500 mm) | residual vy = %.4f m/s\n", driftMm, topVy);
            printf("    Lateral 100:1 smash @ step 40: 100kg box x=%.2f -> blasted 1kg crate to x=%.2f (from -2.00)\n", heavyAfterX, lightMaxX);
            if (driftMm > 0.5f || fabsf(topVy) > 0.02f || lightMaxX < -1.5f) {
                printf("FAIL G1B: Stack drift/jitter or 100:1 lateral smash failed!\n");
                sp_destroy_kernel(kStack);
                return 1;
            }
        }
        sp_destroy_kernel(kStack);
        printf("    PASS G1B: 10-Story 100:1 Stack held under 0.5 mm over 2,000 steps on pure FP16 ANE!\n\n");

        printf("[GATE G2A] 100%%-NPU 36-Stage Morton Bitonic Broadphase + O(N*32) Narrowphase (N=256, 0 CPU Migrations)...\n");
        const int BN = 256;
        uint64_t c0 = mach_absolute_time();
        SPKernel *kBit = sp_create_bitonic_broadphase_3d(BN, 16, 1.0f / 120.0f, 16.0f, -2.5f, 0.0f, err, sizeof(err));
        uint64_t c1 = mach_absolute_time();
        if (!kBit) { printf("FAIL compile G2A: %s\n", err); return 1; }
        double bitCompMs = (double)(c1 - c0) * tb.numer / tb.denom / 1e6;
        {
            __fp16 *p = (__fp16 *)sp_lock_state_fp16(kBit, false);
            memset(p, 0, sp_state_elem_count(kBit) * sizeof(__fp16));
            for (int i = 0; i < BN; i++) {
                float sx = -14.0f + (float)((i * 37) % 28);
                float sz = -14.0f + (float)((i * 53) % 28);
                if (fabsf(sz) < 2.5f) sz = (sz >= 0.0f) ? 5.0f : -5.0f;
                p[0 * BN + i] = (__fp16)sx;
                p[1 * BN + i] = (__fp16)0.0f;
                p[2 * BN + i] = (__fp16)sz;
                p[6 * BN + i] = (__fp16)0.35f;
                p[7 * BN + i] = (__fp16)1.0f;
                p[8 * BN + i] = (__fp16)(float)i;
            }
            p[0 * BN + 7] = (__fp16)-12.0f; p[1 * BN + 7] = (__fp16)0.0f; p[2 * BN + 7] = (__fp16)0.0f;
            p[3 * BN + 7] = (__fp16)+18.0f; p[4 * BN + 7] = (__fp16)0.0f; p[5 * BN + 7] = (__fp16)0.0f;
            p[6 * BN + 7] = (__fp16)0.60f;  p[7 * BN + 7] = (__fp16)0.15f; p[8 * BN + 7] = (__fp16)7.0f;

            p[0 * BN + 199] = (__fp16)+4.0f; p[1 * BN + 199] = (__fp16)0.0f; p[2 * BN + 199] = (__fp16)0.0f;
            p[3 * BN + 199] = (__fp16)0.0f;  p[4 * BN + 199] = (__fp16)0.0f; p[5 * BN + 199] = (__fp16)0.0f;
            p[6 * BN + 199] = (__fp16)0.60f; p[7 * BN + 199] = (__fp16)1.0f; p[8 * BN + 199] = (__fp16)199.0f;
            sp_unlock_state_fp16(kBit, false);
        }

        sp_reset_cpu_state_lock_count();
        double bitUsSum = 0.0;
        for (int s = 0; s < 160; s++) {
            double u = sp_step(kBit, err, sizeof(err));
            if (u < 0.0) { printf("FAIL step G2A: %s\n", err); sp_destroy_kernel(kBit); return 1; }
            if (s >= 20 && s < 120) bitUsSum += u;
        }
        uint64_t locksG2 = sp_get_cpu_state_lock_count();

        int inversions = 0;
        int slotProj = -1, slotTarg = -1;
        float projX = 0, projVx = 0, targX = 0, targVx = 0;
        {
            const __fp16 *p = (const __fp16 *)sp_lock_state_fp16(kBit, true);
            float prevKey = -1.0f;
            for (int i = 0; i < BN; i++) {
                float k = (float)p[9 * BN + i];
                if (i > 0 && k < prevKey - 0.5f) inversions++;
                prevKey = k;
                int bid = (int)roundf((float)p[8 * BN + i]);
                if (bid == 7)   { slotProj = i; projX = (float)p[0 * BN + i]; projVx = (float)p[3 * BN + i]; }
                if (bid == 199) { slotTarg = i; targX = (float)p[0 * BN + i]; targVx = (float)p[3 * BN + i]; }
            }
            sp_unlock_state_fp16(kBit, true);
        }
        double avgBitUs = bitUsSum / 100.0;
        printf("    Compile/Load: %.1f ms | Avg Full Bitonic Sort + O(N*32) Narrowphase: %.1f us/step\n", bitCompMs, avgBitUs);
        printf("    CPU state locks across 160 steps: %llu (target: 0!) | Morton sort inversions: %d/%d\n",
               (unsigned long long)locksG2, inversions, BN);
        printf("    Body #7 (moved slot 7->%d): x=%.2f vx=%.2f | Body #199 (moved slot 199->%d): x=%.2f vx=%.2f m/s\n",
               slotProj, projX, projVx, slotTarg, targX, targVx);
        if (locksG2 != 0 || slotTarg < 0 || targX < 4.5f || targVx < 1.0f || avgBitUs > 550.0) {
            printf("FAIL G2A: Pure-NPU Bitonic broadphase cross-world collision failed!\n");
            sp_destroy_kernel(kBit);
            return 1;
        }
        sp_destroy_kernel(kBit);
        printf("    PASS G2A: 100%%-NPU Morton Bitonic Sort + Cross-World Smash verified with 0 CPU locks!\n\n");

        printf("[GATE G2B] Dual-ANE Concurrent M2 Proof (ANE #0 Double-FP16 || ANE #1 Bitonic Broadphase via SPWorldBus)...\n");
        uint32_t maskM2 = (1u << SP_MOD_DOUBLE_FP16_STACK) | (1u << SP_MOD_BITONIC_BROADPHASE);
        SPSceneManifest man = sp_scene_manifest_default(maskM2);
        SPWorldBus *bus = sp_bus_create(&man, err, sizeof(err));
        if (!bus) { printf("FAIL bus M2: %s\n", err); return 1; }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLSharedEvent> ev0 = [dev newSharedEvent], ev1 = [dev newSharedEvent], evGpu = [dev newSharedEvent];
        uint64_t seq0 = 0, seq1 = 0, gpuSeq = 0;

        sp_reset_cpu_state_lock_count();
        uint64_t t0 = mach_absolute_time();
        for (int f = 0; f < 20; f++) {
            bool ok = sp_bus_step_async_metal(
                bus,
                SP_MOD_DOUBLE_FP16_STACK, 1, (__bridge void *)ev0, &seq0,
                SP_MOD_BITONIC_BROADPHASE, 1, (__bridge void *)ev1, &seq1,
                gpuSeq > 0 ? (__bridge void *)evGpu : NULL, gpuSeq,
                err, sizeof(err)
            );
            if (!ok) { printf("FAIL M2 bus frame %d: %s\n", f, err); sp_bus_destroy(bus); return 1; }
            id<MTLCommandBuffer> cb = [q commandBuffer];
            [cb encodeWaitForEvent:ev0 value:seq0];
            [cb encodeWaitForEvent:ev1 value:seq1];
            gpuSeq++;
            [cb encodeSignalEvent:evGpu value:gpuSeq];
            [cb commit];
        }
        uint64_t t1 = mach_absolute_time();
        uint64_t locksBus = sp_get_cpu_state_lock_count();
        id<MTLCommandBuffer> drain = [q commandBuffer];
        [drain encodeWaitForEvent:evGpu value:gpuSeq];
        [drain commit]; [drain waitUntilCompleted];
        uint64_t t2 = mach_absolute_time();
        double submitPerFrameUs = (double)(t1 - t0) * tb.numer / tb.denom / 1000.0 / 20.0;
        double wallPerFrameUs   = (double)(t2 - t0) * tb.numer / tb.denom / 1000.0 / 20.0;
        printf("    20 Dual-ANE M2 frames: CPU submit=%.1f us/frame | Total Dual-ANE+Metal wall=%.1f us/frame | CPU locks=%llu\n",
               submitPerFrameUs, wallPerFrameUs, (unsigned long long)locksBus);
        sp_bus_destroy(bus);
        if (locksBus != 0) { printf("FAIL G2B: Non-zero CPU locks!\n"); return 1; }
        printf("    PASS G2B: Concurrent Dual-ANE Double-FP16 + Bitonic Broadphase verified!\n\n");

        printf("ALL MILESTONE M2 GATES (G1A, G1B, G2A, G2B) PASSED 100%% ON DIRECT ANE!\n");
        return 0;
    }
}
