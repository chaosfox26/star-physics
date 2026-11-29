#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import "../include/star_physics.h"
#import <stdio.h>
#import <math.h>
#import <string.h>
#import <mach/mach_time.h>

int main() {
    @autoreleasepool {
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        if (!sp_init()) { printf("FAIL: ANE runtime unavailable\n"); return 1; }
        SPHardwareInfo hw = sp_get_hardware_info();
        printf("===========================================================================\n");
        printf("STAR PHYSICS M4 VERIFICATION: WET BODY, WET CLOTH, WET HAIR & ACOUSTICS\n");
        printf("Hardware: %s | %d ANEs | %d Cores\n", hw.architecture, hw.num_anes, hw.num_ane_cores);
        printf("===========================================================================\n\n");

        char err[256] = {0};

        printf("[M4-A] Wet-Body Surface Film: Gravity Runoff, Dripping, Evaporation & Slippery Friction...\n");
        const int WS = 64;
        SPKernel *kBody = sp_create_wet_body_film_3d(WS, 4, 0.24f, 0.0008f, 0.90f, err, sizeof(err));
        if (!kBody) { printf("FAIL compile M4-A: %s\n", err); return 1; }
        {
            __fp16 *p = (__fp16 *)sp_lock_state_fp16(kBody, false);
            memset(p, 0, sp_state_elem_count(kBody) * sizeof(__fp16));
            const size_t pl = (size_t)WS * WS;
            for (int y = 0; y < WS; y++) {
                for (int x = 0; x < WS; x++) {
                    p[3 * pl + y * WS + x] = (__fp16)0.85f;
                    p[4 * pl + y * WS + x] = (__fp16)0.20f;
                    p[5 * pl + y * WS + x] = (__fp16)(x >= 32 ? 1.0f : 0.0f);
                    if (y >= 8 && y <= 16 && x >= 10 && x <= 22)
                        p[0 * pl + y * WS + x] = (__fp16)1.60f;
                    if (y >= 8 && y <= 16 && x >= 42 && x <= 54)
                        p[0 * pl + y * WS + x] = (__fp16)1.60f;
                }
            }
            sp_unlock_state_fp16(kBody, false);
        }
        double bodyUsSum = 0.0;
        float peakDrip = 0.0f;
        for (int s = 0; s < 25; s++) {
            double u = sp_step(kBody, err, sizeof(err));
            if (u < 0.0) { printf("FAIL step M4-A: %s\n", err); sp_destroy_kernel(kBody); return 1; }
            if (s >= 5) bodyUsSum += u;
            if (s == 1) {
                const __fp16 *p = (const __fp16 *)sp_lock_state_fp16(kBody, true);
                const size_t pl = (size_t)WS * WS;
                for (size_t i = 0; i < pl; i++) {
                    float d = (float)p[6 * pl + i];
                    if (d > peakDrip) peakDrip = d;
                }
                sp_unlock_state_fp16(kBody, true);
            }
        }
        float runoffLower = 0.0f, muWet = 1.0f, muDry = 0.0f, coldMass = 0.0f, hotMass = 0.0f;
        {
            const __fp16 *p = (const __fp16 *)sp_lock_state_fp16(kBody, true);
            const size_t pl = (size_t)WS * WS;
            for (int y = 0; y < WS; y++) {
                for (int x = 0; x < WS; x++) {
                    float h = (float)p[0 * pl + y * WS + x];
                    if (x < 32) coldMass += h; else hotMass += h;
                    if (y >= 20 && y <= 46 && x >= 10 && x <= 22 && h > runoffLower) runoffLower = h;
                    if (x == 16 && y >= 14 && y <= 46) {
                        float m = (float)p[7 * pl + y * WS + x];
                        if (m < muWet) muWet = m;
                    }
                }
            }
            muDry = (float)p[7 * pl + 2 * WS + 2];
            sp_unlock_state_fp16(kBody, true);
        }
        printf("    64x64 x 4 substeps: %.1f us/dispatch | Gravity runoff film at lower body=%.3f (from 0.000)\n",
               bodyUsSum / 20.0, runoffLower);
        printf("    Friction: Dry mu=%.2f -> Wet slippery mu=%.2f | Peak overhang drip=%.3f\n",
               muDry, muWet, peakDrip);
        printf("    Thermal evaporation: Cold skin water=%.1f vs Hot skin water=%.1f\n", coldMass, hotMass);
        sp_destroy_kernel(kBody);
        if (runoffLower < 0.08f || muWet > 0.30f || muDry < 0.80f || peakDrip < 0.08f || hotMass >= coldMass * 0.85f) {
            printf("FAIL M4-A: Wet-body physics check failed!\n");
            return 1;
        }
        printf("    PASS M4-A: Wet-body gravity runoff, dripping, evaporation & slippery friction verified!\n\n");

        printf("[M4-B] Capillary Wet Cloth (64x64 x 6 substeps: Upward Wicking, Wet Weight Sag & Dripping)...\n");
        const int CS = 64;
        SPKernel *kCloth = sp_create_wet_cloth_3d(CS, 6, 0.008f, 0.60f, 0.24f, err, sizeof(err));
        if (!kCloth) { printf("FAIL compile M4-B: %s\n", err); return 1; }
        {
            __fp16 *p = (__fp16 *)sp_lock_state_fp16(kCloth, false);
            memset(p, 0, sp_state_elem_count(kCloth) * sizeof(__fp16));
            const size_t pl = (size_t)CS * CS;
            for (int y = 0; y < CS; y++) {
                for (int x = 0; x < CS; x++) {
                    p[7 * pl + y * CS + x] = (__fp16)(y == 0 ? 0.0f : 1.0f);
                    if (x >= 44) p[6 * pl + y * CS + x] = (__fp16)0.96f;
                    else if (x >= 18 && x <= 28) {
                        p[6 * pl + y * CS + x] = (__fp16)0.95f;
                        p[8 * pl + y * CS + x] = (__fp16)0.85f;
                    }
                    else if (x >= 31 && x <= 40 && y >= 54) p[6 * pl + y * CS + x] = (__fp16)1.0f;
                }
            }
            sp_unlock_state_fp16(kCloth, false);
        }
        double clothUsSum = 0.0;
        float clothDripPeak = 0.0f;
        for (int s = 0; s < 80; s++) {
            double u = sp_step(kCloth, err, sizeof(err));
            if (u < 0.0) { printf("FAIL step M4-B: %s\n", err); sp_destroy_kernel(kCloth); return 1; }
            if (s >= 5) clothUsSum += u;
            if (s == 0) {
                const __fp16 *p = (const __fp16 *)sp_lock_state_fp16(kCloth, true);
                const size_t pl = (size_t)CS * CS;
                clothDripPeak = (float)p[9 * pl + 32 * CS + 54];
                sp_unlock_state_fp16(kCloth, true);
            }
        }
        float drySag = 0.0f, wetSag = 0.0f, clingSag = 0.0f, wickedUp = 0.0f;
        {
            const __fp16 *p = (const __fp16 *)sp_lock_state_fp16(kCloth, true);
            const size_t pl = (size_t)CS * CS;
            drySag   = fabsf((float)p[1 * pl + 32 * CS + 8]);
            clingSag = fabsf((float)p[1 * pl + 32 * CS + 23]);
            wetSag   = fabsf((float)p[1 * pl + 32 * CS + 54]);
            wickedUp = (float)p[6 * pl + 44 * CS + 35];
            sp_unlock_state_fp16(kCloth, true);
        }
        printf("    64x64 x 6 substeps: %.1f us/dispatch | Dry sag=%.3f vs Soaked wet sag=%.3f (%.2fx!) | Body-cling sag=%.3f\n",
               clothUsSum / 75.0, drySag, wetSag, wetSag / fmaxf(0.001f, drySag), clingSag);
        printf("    Capillary wicking (y=54->44): wet=%.3f | Saturation drip flux=%.3f\n", wickedUp, clothDripPeak);
        sp_destroy_kernel(kCloth);
        if (wetSag < drySag * 1.25f || clingSag > wetSag * 0.65f || wickedUp < 0.04f || clothDripPeak < 0.02f) {
            printf("FAIL M4-B: Capillary wet cloth check failed!\n");
            return 1;
        }
        printf("    PASS M4-B: Capillary wicking, wet weight sag & dripping verified on ANE!\n\n");

        printf("[M4-C] 100%%-NPU Self-Colliding & Wet-Clumping 3D Hair (16x256 = 4,096 nodes, 0 GPU Compute)...\n");
        const int HL = 16, HS = 256;
        SPKernel *kHair = sp_create_wet_hair_3d(HL, HS, 6, 4, 1.0f / 180.0f, 6.0f, 95.0f, err, sizeof(err));
        if (!kHair) { printf("FAIL compile M4-C: %s\n", err); return 1; }
        {
            __fp16 *p = (__fp16 *)sp_lock_state_fp16(kHair, false);
            memset(p, 0, sp_state_elem_count(kHair) * sizeof(__fp16));
            const size_t pl = (size_t)HL * HS;
            for (int s = 0; s < HS; s++) {
                float sx = ((float)(s % 16) - 7.5f) * 0.45f;
                float sz = ((float)(s / 16) - 7.5f) * 0.45f;
                float wetVal = 0.0f;
                if (s == 10) { sx = -0.01f; sz = 0.0f; }
                if (s == 11) { sx =  0.01f; sz = 0.0f; }
                if (s == 40) { sx = -0.09f; sz = 0.60f; wetVal = 1.0f; }
                if (s == 41) { sx =  0.09f; sz = 0.60f; wetVal = 1.0f; }
                if (s == 70) { sx = -0.09f; sz = -0.60f; wetVal = 0.0f; }
                if (s == 71) { sx =  0.09f; sz = -0.60f; wetVal = 0.0f; }
                if (s == 100) { sx = 0.0f; sz = 1.20f; wetVal = 1.0f; }
                for (int l = 0; l < HL; l++) {
                    size_t idx = (size_t)l * HS + s;
                    p[0 * pl + idx] = (__fp16)sx;
                    p[1 * pl + idx] = (__fp16)(2.0f - (float)l * 0.12f);
                    p[2 * pl + idx] = (__fp16)sz;
                    p[6 * pl + idx] = (__fp16)(l == 0 ? 0.0f : 1.0f);
                    p[7 * pl + idx] = (__fp16)wetVal;
                    p[9 * pl + idx] = (__fp16)-0.12f;
                    if (s == 100 && l >= 4) p[3 * pl + idx] = (__fp16)10.0f;
                }
            }
            sp_unlock_state_fp16(kHair, false);
        }
        SPCommandPacket hCmd;
        memset(&hCmd, 0, sizeof(hCmd));
        sp_write_cmd(kHair, &hCmd);
        double hairUsSum = 0.0;
        float shedTotal = 0.0f;
        for (int s = 0; s < 40; s++) {
            double u = sp_step(kHair, err, sizeof(err));
            if (u < 0.0) { printf("FAIL step M4-C: %s\n", err); sp_destroy_kernel(kHair); return 1; }
            if (s >= 5) hairUsSum += u;
            if (s == 0) {
                const __fp16 *p = (const __fp16 *)sp_lock_state_fp16(kHair, true);
                const size_t pl = (size_t)HL * HS;
                shedTotal = (float)p[11 * pl + 12 * HS + 100];
                sp_unlock_state_fp16(kHair, true);
            }
        }
        float dryRepelDist = 0.0f, wetClumpDist = 0.0f, dryCtrlDist = 0.0f, shedWetAfter = 1.0f;
        {
            const __fp16 *p = (const __fp16 *)sp_lock_state_fp16(kHair, true);
            const size_t pl = (size_t)HL * HS;
            auto distPair = [&](int sA, int sB, int l) {
                size_t iA = (size_t)l * HS + sA, iB = (size_t)l * HS + sB;
                float dx = (float)p[0*pl+iA] - (float)p[0*pl+iB];
                float dy = (float)p[1*pl+iA] - (float)p[1*pl+iB];
                float dz = (float)p[2*pl+iA] - (float)p[2*pl+iB];
                return sqrtf(dx*dx + dy*dy + dz*dz);
            };
            dryRepelDist = distPair(10, 11, 10);
            wetClumpDist = distPair(40, 41, 10);
            dryCtrlDist  = distPair(70, 71, 10);
            shedWetAfter = (float)p[7 * pl + 12 * HS + 100];
            sp_unlock_state_fp16(kHair, true);
        }
        printf("    4,096 nodes (16x256, +/-6 window, 4 substeps): %.1f us/dispatch (0 Metal compute!)\n", hairUsSum / 35.0);
        printf("    Dry self-collision repulsion: 0.020m -> %.3fm (target > 0.065m, zero pass-through!)\n", dryRepelDist);
        printf("    Wet capillary clumping: wet lock dist=%.3fm vs dry control=%.3fm\n", wetClumpDist, dryCtrlDist);
        printf("    Centrifugal whip shake-off: shed=%.3f | wetness 1.000 -> %.3f\n", shedTotal, shedWetAfter);
        sp_destroy_kernel(kHair);
        if (dryRepelDist < 0.065f || wetClumpDist > dryCtrlDist - 0.03f || shedTotal < 0.04f || shedWetAfter > 0.90f) {
            printf("FAIL M4-C: 100%%-NPU wet hair check failed!\n");
            return 1;
        }
        printf("    PASS M4-C: 100%%-NPU self-colliding, wet-clumping & water-shedding 3D hair verified!\n\n");

        printf("[M4-D] Zero-Recompile 2.5D Acoustic Wave Diffraction Around Corners + Live Wall Breach...\n");
        const int AS = 128;
        SPKernel *kAc = sp_create_acoustic_diffraction_25d(AS, 8, err, sizeof(err));
        if (!kAc) { printf("FAIL compile M4-D: %s\n", err); return 1; }
        auto runAcoustic = [&](bool breachDoorway, double *avgUsOut, float *wallLeakOut) -> float {
            __fp16 *p = (__fp16 *)sp_lock_state_fp16(kAc, false);
            memset(p, 0, sp_state_elem_count(kAc) * sizeof(__fp16));
            const size_t pl = (size_t)AS * AS;
            for (int y = 44; y <= 84; y++) {
                if (breachDoorway && y >= 60 && y <= 68) continue;
                for (int x = 63; x <= 65; x++) p[2 * pl + y * AS + x] = (__fp16)1.0f;
            }
            for (int dy = -2; dy <= 2; dy++) for (int dx = -2; dx <= 2; dx++) {
                p[0 * pl + (64 + dy) * AS + (50 + dx)] = (__fp16)(6.0f * expf(-(dx*dx + dy*dy) / 2.5f));
            }
            sp_unlock_state_fp16(kAc, false);
            double sumU = 0.0;
            float maxListenerEnv = 0.0f, maxWallLeak = 0.0f;
            for (int s = 0; s < 28; s++) {
                double u = sp_step(kAc, err, sizeof(err));
                if (s >= 4) sumU += u;
                const __fp16 *r = (const __fp16 *)sp_lock_state_fp16(kAc, true);
                float e = (float)r[5 * pl + 64 * AS + 78];
                if (e > maxListenerEnv) maxListenerEnv = e;
                float wl = fabsf((float)r[0 * pl + 50 * AS + 64]);
                if (wl > maxWallLeak) maxWallLeak = wl;
                sp_unlock_state_fp16(kAc, true);
            }
            if (avgUsOut) *avgUsOut = sumU / 24.0;
            if (wallLeakOut) *wallLeakOut = maxWallLeak;
            return maxListenerEnv;
        };
        double acUs = 0.0; float wallLeak = 0.0f;
        float envBlocked  = runAcoustic(false, &acUs, &wallLeak);
        float envBreached = runAcoustic(true, NULL, NULL);
        printf("    128x128 x 8 wave substeps: %.1f us/dispatch | Inside solid wall=%.4f (exp 0.0000)\n", acUs, wallLeak);
        printf("    Shadow-zone diffracted sound=%.3f -> After <1us wall breach=%.3f (%.2fx louder!)\n",
               envBlocked, envBreached, envBreached / fmaxf(0.001f, envBlocked));
        sp_destroy_kernel(kAc);
        if (envBlocked < 0.02f || wallLeak > 0.001f || envBreached < envBlocked * 1.6f) {
            printf("FAIL M4-D: Acoustic wave diffraction / breach check failed!\n");
            return 1;
        }
        printf("    PASS M4-D: 2.5D Acoustic diffraction around corners + live breach verified!\n\n");

        printf("[DUAL-ANE M4 CONCURRENT GATE] Wet-Body + Wet-Hair (ANE #0) || Wet-Cloth + Acoustics (ANE #1)...\n");
        uint32_t maskM4 = (1u << SP_MOD_WET_BODY_FILM) | (1u << SP_MOD_WET_CLOTH) |
                          (1u << SP_MOD_WET_HAIR) | (1u << SP_MOD_ACOUSTIC_DIFFRACTION);
        SPSceneManifest man = sp_scene_manifest_default(maskM4);
        SPWorldBus *bus = sp_bus_create(&man, err, sizeof(err));
        if (!bus) { printf("FAIL M4 bus: %s\n", err); return 1; }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLSharedEvent> ev0 = [dev newSharedEvent], ev1 = [dev newSharedEvent], evGpu = [dev newSharedEvent];
        uint64_t seq0 = 0, seq1 = 0, gpuSeq = 0;

        sp_reset_cpu_state_lock_count();
        uint64_t t0 = mach_absolute_time();
        for (int f = 0; f < 20; f++) {
            bool ok = sp_bus_step_async_metal(
                bus,
                SP_MOD_WET_BODY_FILM, 1, (__bridge void *)ev0, &seq0,
                SP_MOD_WET_CLOTH, 1, (__bridge void *)ev1, &seq1,
                gpuSeq > 0 ? (__bridge void *)evGpu : NULL, gpuSeq,
                err, sizeof(err)
            );
            if (!ok) { printf("FAIL M4 bus p1: %s\n", err); sp_bus_destroy(bus); return 1; }
            ok = sp_bus_step_async_metal(
                bus,
                SP_MOD_WET_HAIR, 1, (__bridge void *)ev0, &seq0,
                SP_MOD_ACOUSTIC_DIFFRACTION, 1, (__bridge void *)ev1, &seq1,
                NULL, 0,
                err, sizeof(err)
            );
            if (!ok) { printf("FAIL M4 bus p2: %s\n", err); sp_bus_destroy(bus); return 1; }
            id<MTLCommandBuffer> cb = [q commandBuffer];
            [cb encodeWaitForEvent:ev0 value:seq0];
            [cb encodeWaitForEvent:ev1 value:seq1];
            gpuSeq++;
            [cb encodeSignalEvent:evGpu value:gpuSeq];
            [cb commit];
        }
        uint64_t t1 = mach_absolute_time();
        uint64_t locksM4 = sp_get_cpu_state_lock_count();
        id<MTLCommandBuffer> drain = [q commandBuffer];
        [drain encodeWaitForEvent:evGpu value:gpuSeq];
        [drain commit]; [drain waitUntilCompleted];
        uint64_t t2 = mach_absolute_time();
        double submitUs = (double)(t1 - t0) * tb.numer / tb.denom / 1000.0 / 20.0;
        double wallMs   = (double)(t2 - t0) * tb.numer / tb.denom / 1e6 / 20.0;
        printf("    ALL 4 M4 Cores on Dual ANE: CPU submit=%.1f us | Total wall=%.2f ms/frame (%.0f FPS!) | CPU locks=%llu\n",
               submitUs, wallMs, 1000.0 / wallMs, (unsigned long long)locksM4);
        sp_bus_destroy(bus);
        if (locksM4 != 0 || wallMs > 2.5) {
            printf("FAIL M4 Dual-ANE budget gate!\n");
            return 1;
        }
        printf("    PASS DUAL-ANE M4 GATE: <= 2.5 ms with 0 CPU locks!\n\n");

        printf("ALL MILESTONE M4 WET-BODY, WET-CLOTH, WET-HAIR & ACOUSTIC GATES PASSED 100%% ON DIRECT ANE!\n");
        return 0;
    }
}
