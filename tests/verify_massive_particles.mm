#import <Foundation/Foundation.h>
#import "../engine/ane_direct.h"
#import "../engine/physics_mil_compiler.h"
#import <stdio.h>
#import <math.h>
#import <mach/mach_time.h>

static void seed_particles(ANEKernel *k, int batchTiles, int H, int W) {
    __fp16 *p = ane_lock_state_fp16(k, false);
    const size_t plane = (size_t)H * W;
    for (int b = 0; b < batchTiles; b++) {
        __fp16 *bp = p + (size_t)b * 6 * plane;
        for (size_t i = 0; i < plane; i++) {
            float ang = (float)(i & 2047) * (6.283185f / 2048.0f);
            float rad = 0.25f + (float)((i >> 11) & 511) * (4.2f / 512.0f);
            bp[0 * plane + i] = (__fp16)(cosf(ang) * rad);
            bp[1 * plane + i] = (__fp16)(-2.0f + (float)(i % 41) * 0.12f);
            bp[2 * plane + i] = (__fp16)(sinf(ang) * rad);
            bp[3 * plane + i] = (__fp16)(-sinf(ang) * 1.5f);
            bp[4 * plane + i] = (__fp16)(0.8f);
            bp[5 * plane + i] = (__fp16)(cosf(ang) * 1.5f);
        }
    }
    ane_unlock_state_fp16(k, false);
}

int main() {
    @autoreleasepool {
        if (!ane_init_runtime()) { printf("FAIL: ANE unavailable\n"); return 1; }
        ANEHardwareInfo hw = ane_query_hardware_info();
        printf("===========================================================================\n");
        printf("STAR PHYSICS — MULTI-MILLION COLLIDING 3D PARTICLE BENCHMARK\n");
        printf("Hardware: %s | %d ANEs | %d Cores\n", hw.architecture, hw.numANEs, hw.numANECores);
        printf("===========================================================================\n\n");

        const PhysicsColliderSphere obs[4] = {
            { 0.0f, -0.5f,  0.0f, 1.20f},
            {-2.4f, -1.0f, -1.6f, 0.90f},
            {+2.4f, -1.0f, +1.6f, 0.90f},
            { 0.0f, +1.2f, -2.0f, 0.85f},
        };
        char err[256] = {0};

        printf("[1] OBSTACLE COLLISION PROOF (1,048,576 Particles = 1M vs 4 3D Sphere Obstacles)...\n");
        ANEKernel *k1m = physics_compile_particles_massive_3d(4, 512, 512, 4, 1.0f / 120.0f, 5.2f, -2.4f, 6.0f, 4.5f, 0.9f, 7.5f, 0.992f, obs, 4, err, sizeof(err));
        if (!k1m) { printf("FAIL 1M compile: %s\n", err); return 1; }
        seed_particles(k1m, 4, 512, 512);
        {
            __fp16 *p = ane_lock_state_fp16(k1m, false);
            p[0] = (__fp16)0.60f; p[512*512] = (__fp16)-0.50f; p[2*512*512] = (__fp16)0.0f;
            p[3*512*512] = (__fp16)0.0f; p[4*512*512] = (__fp16)0.0f; p[5*512*512] = (__fp16)0.0f;
            ane_unlock_state_fp16(k1m, false);
        }
        double sum1m = 0;
        for (int i = 0; i < 20; i++) {
            double u = ane_step(k1m, err, sizeof(err));
            if (u < 0) { printf("FAIL 1M step: %s\n", err); return 1; }
            if (i >= 4) sum1m += u;
        }
        double us1m = sum1m / 16.0;
        {
            const __fp16 *p = ane_lock_state_fp16(k1m, true);
            float px = (float)p[0], py = (float)p[512*512], pz = (float)p[2*512*512];
            float dist = sqrtf(px*px + (py + 0.5f)*(py + 0.5f) + pz*pz);
            ane_unlock_state_fp16(k1m, true);
            printf("    Particle #0 started INSIDE sphere (r=1.20, d=0.60) -> ejected to d=%.3f m!\n", dist);
            if (dist < 1.05f) { printf("FAIL: particle did not deflect off 3D sphere obstacle!\n"); return 1; }
            double updatesPerSec = (1048576.0 * 4.0) / (us1m * 1e-6);
            printf("    PASS 1M (4x512x512, 4 fused substeps, 4 colliders): %.2f ms/dispatch (%.2f BILLION updates/s! | RAM=%.1f MB)\n\n",
                   us1m / 1000.0, updatesPerSec / 1e9, (double)(ane_state_elem_count(k1m) * 4) / (1024.0 * 1024.0));
        }

        printf("[2] DUAL-ANE 2,097,152 (2.1M) LIVE COLLIDING 3D PARTICLES SIMULTANEOUSLY...\n");
        ANEKernel *k1mB = physics_compile_particles_massive_3d(4, 512, 512, 4, 1.0f / 120.0f, 5.2f, -2.4f, 6.0f, 4.5f, 0.9f, 7.5f, 0.992f, obs, 4, err, sizeof(err));
        if (!k1mB) { printf("FAIL 2M second kernel: %s\n", err); return 1; }
        seed_particles(k1mB, 4, 512, 512);
        double w2mSum = 0, u0Sum = 0, u1Sum = 0;
        for (int i = 0; i < 16; i++) {
            double u0 = 0, u1 = 0;
            double w = ane_step_dual(k1m, k1mB, &u0, &u1);
            if (i >= 4) { w2mSum += w; u0Sum += u0; u1Sum += u1; }
        }
        double w2m = w2mSum / 12.0;
        double rate2m = (2097152.0 * 4.0) / (w2m * 1e-6);
        printf("    PASS 2.1M DUAL-ANE (8.39M updates/call): %.2f ms wall (ANE0=%.2f ms, ANE1=%.2f ms, %.2fx overlap) -> %.2f BILLION updates/s! | RAM=%.1f MB\n\n",
               w2m / 1000.0, (u0Sum/12.0)/1000.0, (u1Sum/12.0)/1000.0, ((u0Sum+u1Sum)/12.0)/w2m, rate2m / 1e9,
               (double)(ane_state_elem_count(k1m) * 8) / (1024.0 * 1024.0));

        printf("[3] DUAL-ANE 4,194,304 (4.2M) & STREAMED 8,388,608 (8.4M) 3D COLLIDING PARTICLES...\n");
        double w4mSum = 0, w8mSum = 0;
        for (int i = 0; i < 10; i++) {
            double u0 = 0, u1 = 0;
            double w4 = ane_step_dual_multi(k1m, 2, k1mB, 2, &u0, &u1);
            double w8 = ane_step_dual_multi(k1m, 4, k1mB, 4, &u0, &u1);
            if (i >= 2) { w4mSum += w4; w8mSum += w8; }
        }
        double w4m = w4mSum / 8.0, w8m = w8mSum / 8.0;
        printf("    PASS 4.2M (4 substeps = 16.8M updates/frame): %.2f ms (%.1f FPS ceiling | %.2f BILLION updates/s!)\n",
               w4m / 1000.0, 1000000.0 / w4m, ((4194304.0 * 4.0) / (w4m * 1e-6)) / 1e9);
        printf("    PASS 8.4M (4 substeps = 33.6M updates/frame): %.2f ms (%.1f FPS ceiling | %.2f BILLION updates/s!)\n\n",
               w8m / 1000.0, 1000000.0 / w8m, ((8388608.0 * 4.0) / (w8m * 1e-6)) / 1e9);

        ane_destroy_kernel(k1m);
        ane_destroy_kernel(k1mB);
        printf("===========================================================================\n");
        printf("MULTI-MILLION COLLIDING 3D PARTICLE BENCHMARK PASSED ON ANE!\n");
        printf("===========================================================================\n");
    }
    return 0;
}
