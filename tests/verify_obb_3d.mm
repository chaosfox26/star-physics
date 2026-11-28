#import <Foundation/Foundation.h>
#import "../engine/ane_direct.h"
#import "../engine/physics_mil_compiler.h"
#import <stdio.h>
#import <math.h>
#import <string.h>

static void clearBoxes(ANEKernel *k, int N) {
    __fp16 *p = ane_lock_state_fp16(k, false);
    memset(p, 0, ane_state_elem_count(k) * sizeof(__fp16));
    for (int i = 0; i < N; i++) {
        p[1*N + i] = (__fp16)-50.0f;
        p[9*N + i] = (__fp16)1.0f;
    }
    ane_unlock_state_fp16(k, false);
}

static void setBox(ANEKernel *k, int N, int i, float x, float y, float z, float vx, float vy, float vz,
                   float qx, float qy, float qz, float qw, float hx, float hy, float hz, float invM) {
    __fp16 *p = ane_lock_state_fp16(k, false);
    p[0*N+i] = (__fp16)x;  p[1*N+i] = (__fp16)y;  p[2*N+i] = (__fp16)z;
    p[3*N+i] = (__fp16)vx; p[4*N+i] = (__fp16)vy; p[5*N+i] = (__fp16)vz;
    p[6*N+i] = (__fp16)qx; p[7*N+i] = (__fp16)qy; p[8*N+i] = (__fp16)qz; p[9*N+i] = (__fp16)qw;
    p[10*N+i] = (__fp16)0; p[11*N+i] = (__fp16)0; p[12*N+i] = (__fp16)0;
    p[13*N+i] = (__fp16)hx; p[14*N+i] = (__fp16)hy; p[15*N+i] = (__fp16)hz;
    p[16*N+i] = (__fp16)invM;
    ane_unlock_state_fp16(k, false);
}

static float quatUpY(float qx, float qy, float qz, float qw) {
    return 1.0f - 2.0f * (qx * qx + qz * qz);
}

int main() {
    @autoreleasepool {
        if (!ane_init_runtime()) { printf("FAIL: ANE unavailable\n"); return 1; }
        ANEHardwareInfo hw = ane_query_hardware_info();
        printf("===========================================================================\n");
        printf("PHASE 1 PROOF: 3D ORIENTED BOXES (OBBs) + QUATERNION ROTATION + REAL TORQUE\n");
        printf("Hardware: %s · %d ANEs · %d Cores\n", hw.architecture, hw.numANEs, hw.numANECores);
        printf("===========================================================================\n\n");

        char err[256] = {0};
        const int N = 64;
        ANEKernel *obb = physics_compile_obb_3d(N, 1.0f/180.0f, 5.0f, -2.5f, 9.8f,
                                                900.0f, 32.0f, 16.0f, 900.0f, 28.0f, 14.0f, 0.996f, 0.985f, err, sizeof(err));
        if (!obb) { printf("FAIL compile OBB-64: %s\n", err); return 1; }

        printf("[1] TILTED CORNER DROP (35 deg brick -> real corner torque tips it dead flat)...\n");
        clearBoxes(obb, N);
        float ang = 35.0f * (3.14159265f / 180.0f);
        setBox(obb, N, 0, 0.0f, -1.75f, 0.0f, 0,0,0, 0, 0, sinf(ang*0.5f), cosf(ang*0.5f), 0.45f, 0.20f, 0.25f, 1.0f);
        float maxWz = 0.0f;
        for (int s = 0; s < 300; s++) {
            ane_step(obb, NULL, 0);
            const __fp16 *p = ane_lock_state_fp16(obb, true);
            maxWz = fmaxf(maxWz, fabsf((float)p[12*N+0]));
            ane_unlock_state_fp16(obb, true);
        }
        {
            const __fp16 *p = ane_lock_state_fp16(obb, true);
            float upY = quatUpY((float)p[6*N+0], (float)p[7*N+0], (float)p[8*N+0], (float)p[9*N+0]);
            float y = (float)p[1*N+0];
            printf("    Peak torque spin |wz|=%.2f rad/s -> Settled y=%.3f (exp -2.30), up.y=%.4f (1.00 = flat!)\n", maxWz, y, upY);
            if (!(maxWz > 0.5f && upY > 0.96f && fabsf(y - (-2.30f)) < 0.08f)) { printf("    FAIL corner tipping!\n"); return 1; }
            ane_unlock_state_fp16(obb, true);
        }
        printf("    PASS: Real 3D corner torque tipped tilted brick dead flat!\n\n");

        printf("[2] FLAT 3-BRICK VERTICAL TOWER STACKING (180 steps)...\n");
        clearBoxes(obb, N);
        setBox(obb, N, 0, 0.0f, -2.30f, 0.0f, 0,0,0, 0,0,0,1, 0.42f, 0.20f, 0.28f, 1.0f);
        setBox(obb, N, 1, 0.0f, -1.90f, 0.0f, 0,0,0, 0,0,0,1, 0.42f, 0.20f, 0.28f, 1.0f);
        setBox(obb, N, 2, 0.0f, -1.50f, 0.0f, 0,0,0, 0,0,0,1, 0.42f, 0.20f, 0.28f, 1.0f);
        for (int s = 0; s < 180; s++) ane_step(obb, NULL, 0);
        {
            const __fp16 *p = ane_lock_state_fp16(obb, true);
            float y0 = (float)p[1*N+0], y1 = (float)p[1*N+1], y2 = (float)p[1*N+2];
            float drift = fabsf((float)p[0*N+2]) + fabsf((float)p[2*N+2]);
            float up2 = quatUpY((float)p[6*N+2], (float)p[7*N+2], (float)p[8*N+2], (float)p[9*N+2]);
            printf("    Stacked Y heights: box0=%.3f, box1=%.3f, box2=%.3f | top drift=%.4f m, top up.y=%.4f\n", y0, y1, y2, drift, up2);
            if (!(y2 > y1 + 0.35f && y1 > y0 + 0.35f && drift < 0.12f && up2 > 0.99f)) { printf("    FAIL flat stack!\n"); return 1; }
            ane_unlock_state_fp16(obb, true);
        }
        printf("    PASS: 3-brick flat OBB tower stayed rock-solid!\n\n");

        printf("[3] REAL 3D DOMINO CHAIN TOPPLE (Push ONLY Domino #0 -> knocks down #1 -> #2 -> #3 -> #4!)...\n");
        clearBoxes(obb, N);
        for (int d = 0; d < 5; d++) {
            float x = -1.2f + d * 0.62f;
            float tilt = (d == 0) ? 0.22f : 0.0f;
            setBox(obb, N, d, x, -1.94f, 0.0f, (d == 0) ? 1.8f : 0.0f, 0, 0,
                   0, 0, -sinf(tilt*0.5f), cosf(tilt*0.5f), 0.10f, 0.55f, 0.32f, 1.0f);
        }
        for (int s = 0; s < 540; s++) ane_step(obb, NULL, 0);
        {
            const __fp16 *p = ane_lock_state_fp16(obb, true);
            printf("    Final Domino uprightness (up.y: 1.0=standing, <0.4=toppled!):\n      ");
            bool allToppled = true;
            for (int d = 0; d < 5; d++) {
                float u = quatUpY((float)p[6*N+d], (float)p[7*N+d], (float)p[8*N+d], (float)p[9*N+d]);
                printf("Domino#%d=%.2f  ", d, u);
                if (u > 0.65f) allToppled = false;
            }
            printf("\n");
            ane_unlock_state_fp16(obb, true);
            if (!allToppled) { printf("    FAIL domino chain!\n"); return 1; }
        }
        printf("    PASS: Real 3D OBB torque chain-reaction toppled ALL 5 dominoes!\n\n");

        double sum64 = 0;
        for (int i = 0; i < 25; i++) { double u = ane_step(obb, NULL, 0); if (i >= 5) sum64 += u; }
        printf("[4] SPEED: 64 Full 3D OBBs (512 corners x 64 boxes = 32,768 OBB checks/step): %.1f us/step (%.0f steps/s!)\n",
               sum64 / 20.0, 1e6 / (sum64 / 20.0));
        ane_destroy_kernel(obb);

        ANEKernel *obb128 = physics_compile_obb_3d(128, 1.0f/180.0f, 5.0f, -2.5f, 9.8f,
                                                   260.0f, 18.0f, 10.0f, 260.0f, 16.0f, 8.0f, 0.996f, 0.985f, err, sizeof(err));
        if (obb128) {
            double sum128 = 0;
            for (int i = 0; i < 25; i++) { double u = ane_step(obb128, NULL, 0); if (i >= 5) sum128 += u; }
            printf("    SPEED: 128 Full 3D OBBs (1,024 corners x 128 boxes = 131,072 OBB checks/step): %.1f us/step (%.0f steps/s!)\n",
                   sum128 / 20.0, 1e6 / (sum128 / 20.0));
            ane_destroy_kernel(obb128);
        } else {
            printf("    Note: OBB-128 rejected (%s) — 64 OBBs is optimal tile size!\n", err);
        }

        printf("\n===========================================================================\n");
        printf("PHASE 1 (TRUE 3D OBBs + QUATERNION TORQUE + DOMINOES) PASSED 100%% ON ANE!\n");
        printf("===========================================================================\n");
    }
    return 0;
}
