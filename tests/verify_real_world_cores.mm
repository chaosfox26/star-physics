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
        printf("STAR PHYSICS M3 REAL-WORLD CORES VERIFICATION (SAND, FRACTURE, 3D FOG/BLAST)\n");
        printf("Hardware: %s | %d ANEs | %d Cores\n", hw.architecture, hw.num_anes, hw.num_ane_cores);
        printf("===========================================================================\n\n");

        char err[256] = {0};

        printf("[CORE A] Mass-Conserving 2.5D Sand + Raised Berm + Non-Newtonian Oobleck (128x128, 1,000 substeps)...\n");
        const int CS = 128;
        SPKernel *kCont = sp_create_continuum_25d(CS, 4, 1.0f / 120.0f, 0.6745f, err, sizeof(err));
        if (!kCont) { printf("FAIL compile Core A: %s\n", err); return 1; }
        double initSandMass = 0.0;
        {
            __fp16 *p = (__fp16 *)sp_lock_state_fp16(kCont, false);
            memset(p, 0, sp_state_elem_count(kCont) * sizeof(__fp16));
            const size_t pl = (size_t)CS * CS;
            for (int y = 0; y < CS; y++) {
                for (int x = 0; x < CS; x++) {
                    float dx = (float)(x - 36), dy = (float)(y - 64);
                    float d2 = dx * dx + dy * dy;
                    float sand = 1.0f + ((d2 < 3.0f) ? 5.0f : 0.0f);
                    p[1 * pl + y * CS + x] = (__fp16)sand;
                    initSandMass += (double)(float)(__fp16)sand;

                    float ox1 = (float)(x - 96), oy1 = (float)(y - 36);
                    float ox2 = (float)(x - 96), oy2 = (float)(y - 92);
                    if (ox1 * ox1 + oy1 * oy1 < 25.0f) {
                        p[2 * pl + y * CS + x] = (__fp16)2.0f;
                        p[6 * pl + y * CS + x] = (__fp16)0.0f;
                    }
                    if (ox2 * ox2 + oy2 * oy2 < 25.0f) {
                        p[2 * pl + y * CS + x] = (__fp16)2.0f;
                        p[6 * pl + y * CS + x] = (__fp16)1.0f;
                    }
                }
            }
            sp_unlock_state_fp16(kCont, false);
        }
        SPCommandPacket cCmd;
        memset(&cCmd, 0, sizeof(cCmd));
        cCmd.blast_x = 0.0f; cCmd.blast_z = 0.0f; cCmd.blast_power = 0.45f; cCmd.blast_radius = 0.18f;
        cCmd.throttle = 0.0f;
        sp_write_cmd(kCont, &cCmd);
        double contUsSum = 0.0;
        float freeSlurPeak = 0.0f, jamSlurPeak = 0.0f;
        for (int s = 0; s < 250; s++) {
            if (s == 1) {
                cCmd.blast_power = 0.0f;
                cCmd.blast_x = (96.0f / 64.0f) - 1.0f;
                cCmd.blast_z = (92.0f / 64.0f) - 1.0f;
                cCmd.blast_radius = 0.22f;
                cCmd.throttle = 1.0f;
                sp_write_cmd(kCont, &cCmd);
            }
            if (s == 20) {
                const __fp16 *p = (const __fp16 *)sp_lock_state_fp16(kCont, true);
                const size_t pl = (size_t)CS * CS;
                freeSlurPeak = (float)p[2 * pl + 36 * CS + 96];
                jamSlurPeak  = (float)p[2 * pl + 92 * CS + 96];
                sp_unlock_state_fp16(kCont, true);
                cCmd.throttle = 0.0f;
                sp_write_cmd(kCont, &cCmd);
            }
            double u = sp_step(kCont, err, sizeof(err));
            if (u < 0.0) { printf("FAIL step Core A: %s\n", err); sp_destroy_kernel(kCont); return 1; }
            if (s >= 25 && s < 125) contUsSum += u;
        }
        double endSandMass = 0.0;
        float dunePeak = 0.0f, craterCenter = 0.0f, craterRimMax = 0.0f;
        {
            const __fp16 *p = (const __fp16 *)sp_lock_state_fp16(kCont, true);
            const size_t pl = (size_t)CS * CS;
            for (int y = 0; y < CS; y++) {
                for (int x = 0; x < CS; x++) {
                    float s = (float)p[1 * pl + y * CS + x];
                    endSandMass += (double)s;
                    if (x == 36 && y == 64) dunePeak = s;
                    if (x == 64 && y == 64) craterCenter = s;
                    float cr = sqrtf((float)((x - 64) * (x - 64) + (y - 64) * (y - 64)));
                    if (cr >= 11.0f && cr <= 19.0f && s > craterRimMax) craterRimMax = s;
                }
            }
            sp_unlock_state_fp16(kCont, true);
        }
        double massDriftPct = fabs(endSandMass - initSandMass) / initSandMass * 100.0;
        printf("    128x128 x 4 fused substeps: %.1f us/dispatch | 1,000-step sand mass drift = %.4f%% (target < 0.20%%)\n",
               contUsSum / 100.0, massDriftPct);
        printf("    Avalanche dune peak: 6.00 -> %.2f | Crater center=%.2f vs Raised Berm=%.2f\n",
               dunePeak, craterCenter, craterRimMax);
        printf("    Oobleck Slurry: Liquid peak=%.3f vs Shear-Jammed peak=%.3f\n", freeSlurPeak, jamSlurPeak);
        sp_destroy_kernel(kCont);
        if (massDriftPct > 0.20 || dunePeak > 4.2f || craterRimMax <= craterCenter + 0.05f || jamSlurPeak <= freeSlurPeak * 2.0f) {
            printf("FAIL Core A: Conservation/berm/Oobleck check failed!\n");
            return 1;
        }
        printf("    PASS CORE A: Mass-conserving sand, raised berm & Oobleck jamming verified on ANE!\n\n");

        printf("[CORE B1] Unified L_mat+ Material Fracture (Glass, Concrete Asymmetry, Plastic Heated Steel)...\n");
        const int FN = 32;
        SPKernel *kFrac = sp_create_material_fracture_3d(FN, 2, 1.0f / 120.0f, 6.0f, -2.5f, 0.0f, err, sizeof(err));
        if (!kFrac) { printf("FAIL compile Core B1: %s\n", err); return 1; }
        {
            __fp16 *p = (__fp16 *)sp_lock_state_fp16(kFrac, false);
            memset(p, 0, sp_state_elem_count(kFrac) * sizeof(__fp16));
            for (int i = 0; i < FN; i++) p[1 * FN + i] = (__fp16)-40.0f;
            auto setNode = [&](int idx, float x, float y, float z, float vx, float invm, float temp, float yld, float cmult) {
                p[0*FN+idx]=(__fp16)x; p[1*FN+idx]=(__fp16)y; p[2*FN+idx]=(__fp16)z;
                p[3*FN+idx]=(__fp16)vx; p[6*FN+idx]=(__fp16)0.15f; p[7*FN+idx]=(__fp16)invm;
                p[9*FN+idx]=(__fp16)temp; p[10*FN+idx]=(__fp16)yld; p[11*FN+idx]=(__fp16)cmult;
            };
            auto setBond = [&](int a, int b, float L0, float K0, float B0) {
                p[(12 + a) * FN + b] = (__fp16)L0; p[(12 + b) * FN + a] = (__fp16)L0;
                p[(12 + FN + a) * FN + b] = (__fp16)K0; p[(12 + FN + b) * FN + a] = (__fp16)K0;
                p[(12 + 2*FN + a) * FN + b] = (__fp16)B0; p[(12 + 2*FN + b) * FN + a] = (__fp16)B0;
            };
            setNode(0, -3.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 10.0f, 1.0f);
            setNode(1, -1.90f, 0.0f, 0.0f, 6.0f, 1.0f, 0.0f, 10.0f, 1.0f);
            setBond(0, 1, 1.0f, 1.0f, 0.04f);

            setNode(2, -3.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 10.0f, 8.0f);
            setNode(3, -2.08f, 1.0f, 0.0f, -2.5f, 1.0f, 0.0f, 10.0f, 8.0f);
            setBond(2, 3, 1.0f, 1.0f, 0.06f);

            setNode(4, -3.0f, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 10.0f, 8.0f);
            setNode(5, -1.85f, 2.0f, 0.0f, 4.0f, 1.0f, 0.0f, 10.0f, 8.0f);
            setBond(4, 5, 1.0f, 1.0f, 0.06f);

            setNode(6, -3.0f, 3.0f, 0.0f, 0.0f, 0.0f, 0.85f, 0.04f, 1.0f);
            setNode(7, -1.65f, 3.0f, 0.0f, 5.0f, 1.0f, 0.85f, 0.04f, 1.0f);
            setBond(6, 7, 1.0f, 1.0f, 0.65f);
            sp_unlock_state_fp16(kFrac, false);
        }
        double fracUsSum = 0.0;
        for (int s = 0; s < 30; s++) {
            double u = sp_step(kFrac, err, sizeof(err));
            if (u < 0.0) { printf("FAIL step Core B1: %s\n", err); sp_destroy_kernel(kFrac); return 1; }
            if (s >= 5) fracUsSum += u;
        }
        float kGlass, kConcComp, kConcTens, kSteel, lSteel;
        {
            const __fp16 *p = (const __fp16 *)sp_lock_state_fp16(kFrac, true);
            kGlass    = (float)p[(12 + FN + 0) * FN + 1];
            kConcComp = (float)p[(12 + FN + 2) * FN + 3];
            kConcTens = (float)p[(12 + FN + 4) * FN + 5];
            kSteel    = (float)p[(12 + FN + 6) * FN + 7];
            lSteel    = (float)p[(12 + 6) * FN + 7];
            sp_unlock_state_fp16(kFrac, true);
        }
        printf("    L_mat+ Unified Fracture step: %.1f us/step\n", fracUsSum / 25.0);
        printf("    Glass K=%.2f (exp 0.00 SHATTERED) | Concrete Comp K=%.2f (exp 1.00 INTACT) vs Tens K=%.2f (exp 0.00 SNAPPED)\n",
               kGlass, kConcComp, kConcTens);
        printf("    Heated Steel K=%.2f (exp 1.00 INTACT) | Plastic rest length L_mat: 1.000 -> %.3f (PERMANENTLY BENT!)\n",
               kSteel, lSteel);
        sp_destroy_kernel(kFrac);
        if (kGlass > 0.1f || kConcComp < 0.5f || kConcTens > 0.1f || kSteel < 0.5f || lSteel < 1.08f) {
            printf("FAIL Core B1: Material-specific constitutive behavior mismatch!\n");
            return 1;
        }
        printf("    PASS CORE B1: All 3 distinct material fracture/plastic regimes verified in ONE ANE kernel!\n\n");

        printf("[CORE B2] Auto-Sleeping 2.5D Peridynamic Shatter Shell (64x64, 6 fused substeps)...\n");
        const int PS = 64;
        SPKernel *kPeri = sp_create_peridynamic_shell_25d(PS, 6, 0.35f, err, sizeof(err));
        if (!kPeri) { printf("FAIL compile Core B2: %s\n", err); return 1; }
        {
            __fp16 *p = (__fp16 *)sp_lock_state_fp16(kPeri, false);
            memset(p, 0, sp_state_elem_count(kPeri) * sizeof(__fp16));
            const size_t pl = (size_t)PS * PS;
            for (int c = 2; c < 10; c++)
                for (size_t i = 0; i < pl; i++) p[c * pl + i] = (__fp16)1.0f;
            for (int dy = -2; dy <= 2; dy++) for (int dx = -2; dx <= 2; dx++) {
                float g = 3.2f * expf(-(dx*dx + dy*dy) / 2.5f);
                p[0 * pl + (32 + dy) * PS + (32 + dx)] = (__fp16)g;
            }
            sp_unlock_state_fp16(kPeri, false);
        }
        double periUsSum = 0.0;
        for (int s = 0; s < 20; s++) {
            double u = sp_step(kPeri, err, sizeof(err));
            if (u < 0.0) { printf("FAIL step Core B2: %s\n", err); sp_destroy_kernel(kPeri); return 1; }
            if (s >= 5) periUsSum += u;
        }
        int brokenBonds = 0; float cornerIntact = 0.0f;
        {
            const __fp16 *p = (const __fp16 *)sp_lock_state_fp16(kPeri, true);
            const size_t pl = (size_t)PS * PS;
            for (int c = 2; c < 10; c++)
                for (size_t i = 0; i < pl; i++)
                    if ((float)p[c * pl + i] < 0.5f) brokenBonds++;
            cornerIntact = (float)p[2 * pl + 2 * PS + 2];
            sp_unlock_state_fp16(kPeri, true);
        }
        printf("    64x64 x 6 substeps: %.1f us/dispatch | Severed crack bonds=%d | Far corner intact=%.1f\n",
               periUsSum / 15.0, brokenBonds, cornerIntact);
        sp_destroy_kernel(kPeri);
        if (brokenBonds < 80 || cornerIntact < 0.9f) {
            printf("FAIL Core B2: Peridynamic crack propagation check failed!\n");
            return 1;
        }
        printf("    PASS CORE B2: Branching 2.5D Peridynamic fracture shell verified on ANE!\n\n");

        printf("[CORE C1] 3D Volumetric D3Q15 Parting Fog (64x64x8 = 32,768 voxels) + Buoyancy + Schlieren...\n");
        const int FS = 64, FZ = 8;
        SPKernel *kFog = sp_create_volumetric_fog_3d(FS, FZ, 0.72f, 0.06f, err, sizeof(err));
        if (!kFog) { printf("FAIL compile Core C1: %s\n", err); return 1; }
        {
            __fp16 *p = (__fp16 *)sp_lock_state_fp16(kFog, false);
            memset(p, 0, sp_state_elem_count(kFog) * sizeof(__fp16));
            const size_t pl = (size_t)FS * FS;
            for (int z = 0; z < FZ; z++) {
                for (size_t i = 0; i < pl; i++) p[(15 * FZ + z) * pl + i] = (__fp16)1.0f;
            }
            for (int dy = -3; dy <= 3; dy++) for (int dx = -3; dx <= 3; dx++) {
                p[(16 * FZ + 1) * pl + (16 + dy) * FS + (16 + dx)] = (__fp16)3.5f;
                p[(16 * FZ + 2) * pl + (16 + dy) * FS + (16 + dx)] = (__fp16)3.5f;
            }
            sp_unlock_state_fp16(kFog, false);
        }
        SPCommandPacket fCmd;
        memset(&fCmd, 0, sizeof(fCmd));
        fCmd.blast_x = 0.0f; fCmd.blast_y = 0.0f; fCmd.blast_z = 0.0f;
        fCmd.blast_radius = 0.25f;
        fCmd.wind_x = 0.22f; fCmd.wind_y = 0.0f; fCmd.wind_z = 0.0f;
        fCmd.flags = 1.0f;
        sp_write_cmd(kFog, &fCmd);
        double fogUsSum = 0.0;
        for (int s = 0; s < 35; s++) {
            double u = sp_step(kFog, err, sizeof(err));
            if (u < 0.0) { printf("FAIL step Core C1: %s\n", err); sp_destroy_kernel(kFog); return 1; }
            if (s >= 5) fogUsSum += u;
        }
        float fogParted = 1.0f, fogFar = 0.0f, upperHeat = 0.0f, schHeatPeak = 0.0f;
        {
            const __fp16 *p = (const __fp16 *)sp_lock_state_fp16(kFog, true);
            const size_t pl = (size_t)FS * FS;
            fogParted = (float)p[(15 * FZ + 4) * pl + 32 * FS + 32];
            fogFar    = (float)p[(15 * FZ + 4) * pl + 56 * FS + 56];
            upperHeat = (float)p[(16 * FZ + 4) * pl + 16 * FS + 16];
            for (size_t i = 0; i < pl; i++) {
                float gx = fabsf((float)p[(18 * FZ + 0) * pl + i]);
                float gy = fabsf((float)p[(18 * FZ + 1) * pl + i]);
                if (gx + gy > schHeatPeak) schHeatPeak = gx + gy;
            }
            sp_unlock_state_fp16(kFog, true);
        }
        printf("    3D D3Q15 Fog (32,768 voxels): %.1f us/step | Fog parted center=%.3f vs far=%.3f\n",
               fogUsSum / 30.0, fogParted, fogFar);
        printf("    3D Thermal buoyancy Z=1->Z=4: temp=%.3f | Zero-Copy Schlieren |grad T| peak=%.3f\n",
               upperHeat, schHeatPeak);
        sp_destroy_kernel(kFog);
        if (fogParted > 0.25f || fogFar < 0.65f || upperHeat < 0.05f || schHeatPeak < 0.05f) {
            printf("FAIL Core C1: 3D fog parting / buoyancy / Schlieren check failed!\n");
            return 1;
        }
        printf("    PASS CORE C1: 3D Volumetric Parting Fog + Thermal Buoyancy + Schlieren verified on ANE!\n\n");

        printf("[CORE C2] 3D Compressible Euler Shockwave (64x64x8, 4 fused substeps) + Wall Reflection + Schlieren...\n");
        SPKernel *kShock = sp_create_shockwave_euler_3d(FS, FZ, 4, 0.28f, err, sizeof(err));
        if (!kShock) { printf("FAIL compile Core C2: %s\n", err); return 1; }
        {
            __fp16 *p = (__fp16 *)sp_lock_state_fp16(kShock, false);
            memset(p, 0, sp_state_elem_count(kShock) * sizeof(__fp16));
            const size_t pl = (size_t)FS * FS;
            for (int z = 0; z < FZ; z++)
                for (int y = 0; y < FS; y++)
                    for (int x = 40; x <= 42; x++)
                        p[(5 * FZ + z) * pl + y * FS + x] = (__fp16)1.0f;
            for (int dz = -1; dz <= 1; dz++)
                for (int dy = -2; dy <= 2; dy++)
                    for (int dx = -2; dx <= 2; dx++) {
                        float g = 8.0f * expf(-(dx*dx + dy*dy + dz*dz) / 2.2f);
                        p[(0 * FZ + (4 + dz)) * pl + (32 + dy) * FS + (30 + dx)] = (__fp16)g;
                    }
            sp_unlock_state_fp16(kShock, false);
        }
        double shockUsSum = 0.0;
        float wallPeakP = 0.0f, behindWallP = 0.0f, schPressPeak = 0.0f;
        for (int s = 0; s < 16; s++) {
            double u = sp_step(kShock, err, sizeof(err));
            if (u < 0.0) { printf("FAIL step Core C2: %s\n", err); sp_destroy_kernel(kShock); return 1; }
            if (s >= 2) shockUsSum += u;
            const __fp16 *p = (const __fp16 *)sp_lock_state_fp16(kShock, true);
            const size_t pl = (size_t)FS * FS;
            float wp = (float)p[(0 * FZ + 4) * pl + 32 * FS + 39];
            if (wp > wallPeakP) wallPeakP = wp;
            float bp = fabsf((float)p[(0 * FZ + 4) * pl + 32 * FS + 44]);
            if (bp > behindWallP) behindWallP = bp;
            for (size_t i = 0; i < pl; i++) {
                float gx = fabsf((float)p[(6 * FZ + 0) * pl + i]);
                float gy = fabsf((float)p[(6 * FZ + 1) * pl + i]);
                if (gx + gy > schPressPeak) schPressPeak = gx + gy;
            }
            sp_unlock_state_fp16(kShock, true);
        }
        printf("    3D Euler Shockwave (32,768 voxels x 4 substeps): %.1f us/dispatch\n", shockUsSum / 14.0);
        printf("    Wall-face shock overpressure=%.3f | Behind rigid wall=%.4f (exp 0.0000) | Schlieren |grad p|=%.3f\n",
               wallPeakP, behindWallP, schPressPeak);
        sp_destroy_kernel(kShock);
        if (wallPeakP < 0.20f || behindWallP > 0.001f || schPressPeak < 0.05f) {
            printf("FAIL Core C2: 3D shockwave propagation/reflection/Schlieren check failed!\n");
            return 1;
        }
        printf("    PASS CORE C2: 3D Compressible Euler Shockwave + Wall Reflection + Schlieren verified on ANE!\n\n");

        printf("[DUAL-ANE BUDGET GATE] Running ALL 3 Signature Cores Concurrently via SPWorldBus (Target <= 3.5 ms)...\n");
        uint32_t maskM3 = (1u << SP_MOD_CONTINUUM_25D) | (1u << SP_MOD_MATERIAL_FRACTURE) |
                          (1u << SP_MOD_VOLUMETRIC_FOG_3D) | (1u << SP_MOD_SHOCKWAVE_EULER_3D);
        SPSceneManifest man = sp_scene_manifest_default(maskM3);
        SPWorldBus *bus = sp_bus_create(&man, err, sizeof(err));
        if (!bus) { printf("FAIL M3 bus: %s\n", err); return 1; }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLSharedEvent> ev0 = [dev newSharedEvent], ev1 = [dev newSharedEvent], evGpu = [dev newSharedEvent];
        uint64_t seq0 = 0, seq1 = 0, gpuSeq = 0;

        sp_reset_cpu_state_lock_count();
        uint64_t t0 = mach_absolute_time();
        for (int f = 0; f < 20; f++) {
            bool ok = sp_bus_step_async_metal(
                bus,
                SP_MOD_CONTINUUM_25D, 1, (__bridge void *)ev0, &seq0,
                SP_MOD_VOLUMETRIC_FOG_3D, 1, (__bridge void *)ev1, &seq1,
                gpuSeq > 0 ? (__bridge void *)evGpu : NULL, gpuSeq,
                err, sizeof(err)
            );
            if (!ok) { printf("FAIL M3 bus part 1: %s\n", err); sp_bus_destroy(bus); return 1; }
            ok = sp_bus_step_async_metal(
                bus,
                SP_MOD_MATERIAL_FRACTURE, 1, (__bridge void *)ev0, &seq0,
                SP_MOD_SHOCKWAVE_EULER_3D, 1, (__bridge void *)ev1, &seq1,
                NULL, 0,
                err, sizeof(err)
            );
            if (!ok) { printf("FAIL M3 bus part 2: %s\n", err); sp_bus_destroy(bus); return 1; }
            id<MTLCommandBuffer> cb = [q commandBuffer];
            [cb encodeWaitForEvent:ev0 value:seq0];
            [cb encodeWaitForEvent:ev1 value:seq1];
            gpuSeq++;
            [cb encodeSignalEvent:evGpu value:gpuSeq];
            [cb commit];
        }
        uint64_t t1 = mach_absolute_time();
        uint64_t locksM3 = sp_get_cpu_state_lock_count();
        id<MTLCommandBuffer> drain = [q commandBuffer];
        [drain encodeWaitForEvent:evGpu value:gpuSeq];
        [drain commit]; [drain waitUntilCompleted];
        uint64_t t2 = mach_absolute_time();
        double submitUs = (double)(t1 - t0) * tb.numer / tb.denom / 1000.0 / 20.0;
        double wallMs   = (double)(t2 - t0) * tb.numer / tb.denom / 1e6 / 20.0;
        printf("    ALL 4 M3 Cores concurrently on Dual ANE (Sand+Fracture || 3D Fog+3D Shockwave):\n");
        printf("    CPU submit = %.1f us/frame | Total Dual-ANE+Metal wall = %.2f ms/frame (%.0f FPS!) | CPU locks = %llu\n",
               submitUs, wallMs, 1000.0 / wallMs, (unsigned long long)locksM3);
        sp_bus_destroy(bus);
        if (locksM3 != 0 || wallMs > 3.5) {
            printf("FAIL Dual-ANE budget gate: locks=%llu wall=%.2f ms!\n", (unsigned long long)locksM3, wallMs);
            return 1;
        }
        printf("    PASS DUAL-ANE BUDGET GATE: <= 3.5 ms with 0 CPU locks!\n\n");

        printf("ALL MILESTONE M3 REAL-WORLD CORES PASSED 100%% ON DIRECT ANE!\n");
        return 0;
    }
}
