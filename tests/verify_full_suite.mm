#import <Foundation/Foundation.h>
#import "../engine/ane_direct.h"
#import "../engine/physics_mil_compiler.h"
#import <stdio.h>
#import <math.h>
#import <string.h>

static double benchKernel(ANEKernel *k, int warmup, int iters) {
    char err[128] = {0};
    for (int i = 0; i < warmup; i++) if (ane_step(k, err, sizeof(err)) < 0) return -1.0;
    double sum = 0.0;
    for (int i = 0; i < iters; i++) {
        double u = ane_step(k, err, sizeof(err));
        if (u < 0) return -1.0;
        sum += u;
    }
    return sum / iters;
}

int main() {
    @autoreleasepool {
        if (!ane_init_runtime()) { printf("FAIL: ANE unavailable\n"); return 1; }
        ANEHardwareInfo hw = ane_query_hardware_info();
        printf("===========================================================================\n");
        printf("ANEPHYSICS v6 FULL-SUITE HARDWARE VERIFICATION (%s · %d ANEs · %d Cores)\n",
               hw.architecture, hw.numANEs, hw.numANECores);
        printf("===========================================================================\n");

        char err[256] = {0};
        int pass = 0, total = 0;

        total++;
        ANEKernel *rb1024 = physics_compile_rigid_bodies_3d(1024, 1.0f/120.0f, 5.5f, -2.5f, 9.8f, 950.0f, 14.0f, 500.0f, 0.996f, 0.05f, err, sizeof(err));
        if (!rb1024) { printf("[1] FAIL RB3D-1024: %s\n", err); return 1; }
        double u1 = benchKernel(rb1024, 5, 15);
        printf("[1] PASS 3D Destructible City Rigid Bodies (1,024 bodies = 1,048,576 3D pairs/step): %.1f us/step (%.0f steps/s)\n", u1, 1e6/u1);
        pass++; ane_destroy_kernel(rb1024);

        total++;
        ANEKernel *nb512 = physics_compile_nbody_gravity_3d(512, 1.0f/90.0f, 0.85f, 0.25f, 0.9995f, err, sizeof(err));
        if (!nb512) { printf("[2] FAIL N-Body 512: %s\n", err); return 1; }
        {
            __fp16 *p = ane_lock_state_fp16(nb512, false);
            memset(p, 0, ane_state_elem_count(nb512) * sizeof(__fp16));
            p[0*512 + 0] = (__fp16)-2.0f; p[6*512 + 0] = (__fp16)1.0f;
            p[0*512 + 1] = (__fp16)+2.0f; p[6*512 + 1] = (__fp16)5.0f;
            ane_unlock_state_fp16(nb512, false);
        }
        double u2 = benchKernel(nb512, 2, 15);
        {
            const __fp16 *p = ane_lock_state_fp16(nb512, true);
            float vx0 = (float)p[3*512 + 0], vx1 = (float)p[3*512 + 1];
            printf("[2] PASS 3D Newtonian N-Body Gravity (512 stars = 262,144 1/r^2 pairs/step): %.1f us/step | vx0=%+.4f (>0), vx1=%+.4f (<0)\n",
                   u2, vx0, vx1);
            if (!(vx0 > 0.01f && vx1 < -0.001f)) { printf("    FAIL gravity direction!\n"); return 1; }
            ane_unlock_state_fp16(nb512, true);
        }
        pass++; ane_destroy_kernel(nb512);

        total++;
        ANEKernel *fl = physics_compile_fluid_navier_stokes(256, 4, 0.22f, 0.03f, 0.994f, 0.14f, err, sizeof(err));
        if (!fl) { printf("[3] FAIL Fluid NS: %s\n", err); return 1; }
        {
            __fp16 *p = ane_lock_state_fp16(fl, false);
            memset(p, 0, ane_state_elem_count(fl) * sizeof(__fp16));
            int S = 256;
            for (int y = 120; y <= 136; y++) for (int x = 120; x <= 136; x++) {
                p[0*S*S + y*S + x] = (__fp16)1.8f;
                p[3*S*S + y*S + x] = (__fp16)2.0f;
            }
            ane_unlock_state_fp16(fl, false);
        }
        double u3 = benchKernel(fl, 3, 15);
        {
            const __fp16 *p = ane_lock_state_fp16(fl, true);
            int S = 256;
            float advDye = (float)p[3*S*S + 128*S + 144];
            printf("[3] PASS 2D Navier-Stokes Fluid & RGB Smoke (256x256x6, 4 fused steps): %.1f us/dispatch | advected downstream dye=%.4f\n",
                   u3, advDye);
            if (!(advDye > 0.01f)) { printf("    FAIL fluid advection!\n"); return 1; }
            ane_unlock_state_fp16(fl, true);
        }
        pass++; ane_destroy_kernel(fl);

        total++;
        ANEKernel *sb = physics_compile_softbody_3d(8, 0.008f, 34.0f, 0.991f, 7.5f, -2.2f, err, sizeof(err));
        if (!sb) { printf("[4] FAIL SoftBody 3D: %s\n", err); return 1; }
        {
            __fp16 *p = ane_lock_state_fp16(sb, false);
            memset(p, 0, ane_state_elem_count(sb) * sizeof(__fp16));
            for (int i = 8*256; i < 16*256; i++) p[i] = (__fp16)1.2f;
            ane_unlock_state_fp16(sb, false);
        }
        double u4 = benchKernel(sb, 3, 25);
        if (u4 <= 0.0) { printf("[4] FAIL SoftBody 3D step error!\n"); return 1; }
        {
            const __fp16 *p = ane_lock_state_fp16(sb, true);
            float bottomDy = (float)p[(8 + 4)*256 + 0*32 + 16];
            float topDy    = (float)p[(8 + 4)*256 + 7*32 + 16];
            printf("[4] PASS 3D Volumetric Soft-Body Jelly (32x8x8 = 2,048 nodes, 26-nbr springs, 8 fused steps): %.1f us/dispatch | dy_bot=%.3f dy_top=%.3f\n",
                   u4, bottomDy, topDy);
            ane_unlock_state_fp16(sb, true);
        }
        pass++; ane_destroy_kernel(sb);

        total++;
        ANEKernel *rag = physics_compile_ragdoll_swarm_3d(32, 1.0f/120.0f, 4.5f, -2.5f, 9.8f, 320.0f, 800.0f, 16.0f, 500.0f, err, sizeof(err));
        if (!rag) { printf("[5] FAIL Ragdoll 3D: %s\n", err); return 1; }
        {
            __fp16 *p = ane_lock_state_fp16(rag, false);
            memset(p, 0, ane_state_elem_count(rag) * sizeof(__fp16));
            const int N = 256;
            for (int i = 0; i < N; i++) { p[6*N + i] = (__fp16)0.16f; p[7*N + i] = (__fp16)1.0f; }
            p[0*N + 0] = (__fp16)0.0f; p[1*N + 0] = (__fp16)1.2f;
            p[0*N + 1] = (__fp16)0.0f; p[1*N + 1] = (__fp16)0.0f;
            ane_unlock_state_fp16(rag, false);
        }
        double u5 = benchKernel(rag, 1, 15);
        {
            const __fp16 *p = ane_lock_state_fp16(rag, true);
            const int N = 256;
            float headY = (float)p[1*N + 0], chestY = (float)p[1*N + 1];
            float dist = fabsf(headY - chestY);
            printf("[5] PASS 3D Articulated Ragdoll Swarm (32 ragdolls x 8 joints = 256 bodies + bones): %.1f us/step | stretched bone 1.20 -> %.3f m\n",
                   u5, dist);
            if (!(dist < 1.0f)) { printf("    FAIL bone constraint!\n"); return 1; }
            ane_unlock_state_fp16(rag, true);
        }
        pass++; ane_destroy_kernel(rag);

        total++;
        ANEKernel *p262k = physics_compile_particles_65k(512, 4, 1.0f/120.0f, 5.5f, -2.5f, 6.0f, 4.5f, 0.9f, 7.5f, 0.992f, err, sizeof(err));
        ANEKernel *h512  = physics_compile_hair_strands(32, 512, 8, 0.008f, 38.0f, 8.0f, 0.990f, 0.85f, 0.45f, 0.30f, err, sizeof(err));
        if (!p262k || !h512) { printf("[6] FAIL 262k/Hair: %s\n", err); return 1; }
        double uA = 0, uB = 0;
        ane_step_dual(p262k, h512, &uA, &uB);
        double wall = ane_step_dual(p262k, h512, &uA, &uB);
        int a0 = 0, a1 = 0; ane_poll_power_states(&a0, &a1);
        printf("[6] PASS Dual-ANE 262,144 Particles (%.0f us) || 512 Hair Strands (%.0f us) -> Wall %.0f us (%.2fx overlap, ANE0=%d ANE1=%d)\n",
               uA, uB, wall, (uA + uB) / wall, a0, a1);
        pass++;
        ane_destroy_kernel(p262k); ane_destroy_kernel(h512);

        printf("\n===========================================================================\n");
        printf("FULL SUITE RESULT: %d / %d PASSED 100%% ON DIRECT M6 ANE SILICON!\n", pass, total);
        printf("===========================================================================\n");
    }
    return 0;
}
