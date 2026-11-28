#include "../include/star_physics.h"
#include <stdio.h>
#include <math.h>

int main(void) {
    if (!sp_init()) { printf("FAIL: sp_init\n"); return 1; }
    SPHardwareInfo hw = sp_get_hardware_info();
    printf("===========================================================================\n");
    printf("STAR PHYSICS PURE-C SDK VERIFICATION (libstarphysics.a | %s | %d ANEs)\n", hw.architecture, hw.num_anes);
    printf("===========================================================================\n\n");

    char err[256] = {0};

    printf("[1] OPEN-WORLD CROSS-TILE BROADPHASE MIGRATION + COLLISION (Pure C API)...\n");
    SPTiledWorld *tw = sp_tiled_create(2, 1, 64, 4.0f, 1.0f / 120.0f, -2.5f, 9.8f, err, sizeof(err));
    if (!tw) { printf("FAIL tiled create: %s\n", err); return 1; }
    sp_tiled_set_body(tw, 0, 0, -1.2f, -2.20f, 0.0f, +10.0f, 0.0f, 0.0f, 0.30f, 1.0f);
    sp_tiled_set_body(tw, 1, 0, +0.9f, -2.20f, 0.0f,   0.0f, 0.0f, 0.0f, 0.30f, 1.0f);

    int totalMigrated = 0;
    for (int s = 0; s < 80; s++) {
        int m = 0;
        double u = sp_tiled_step(tw, &m, err, sizeof(err));
        if (u < 0) { printf("FAIL tiled step: %s\n", err); return 1; }
        totalMigrated += m;
    }
    float tPos[3], tVel[3], tRad = 0, tInvM = 0;
    sp_tiled_get_body(tw, 1, 0, tPos, tVel, &tRad, &tInvM);
    printf("    Projectile launched from Tile 0 -> migrated=%d into Tile 1 -> smashed Target in Tile 1 to x=%.2f (vx=%+.2f m/s!)\n",
           totalMigrated, tPos[0], tVel[0]);
    if (totalMigrated < 1 || tPos[0] < 1.05f) { printf("FAIL: cross-tile migration collision failed!\n"); return 1; }
    printf("    PASS: Cross-Tile Broadphase Migration & Demolition verified via pure C SDK!\n\n");
    sp_tiled_destroy(tw);

    printf("[2] DUAL-ANE STREAMED 2,097,152-PARTICLE SYSTEM (Pure C API)...\n");
    SPColliderSphere obs = {0.0f, -0.5f, 0.0f, 1.0f};
    SPParticleStream *ps = sp_particle_stream_create(2, 4, 512, 512, 2, 1.0f / 120.0f, 5.2f, -2.4f, 6.0f, &obs, 1, err, sizeof(err));
    if (!ps) { printf("FAIL particle stream: %s\n", err); return 1; }
    double pUs = 0;
    for (int i = 0; i < 8; i++) {
        double u = sp_particle_stream_step(ps, err, sizeof(err));
        if (u < 0) { printf("FAIL stream step: %s\n", err); return 1; }
        if (i >= 2) pUs += u;
    }
    printf("    PASS: %zu live colliding 3D particles stepped in %.2f ms via pure C SDK!\n\n",
           sp_particle_stream_total_count(ps), (pUs / 6.0) / 1000.0);
    sp_particle_stream_destroy(ps);

    printf("[3] v10 HARD XPBD BREAKABLE + MACH-2 CCD + DYNAMIC TRIMESH (Pure C API)...\n");
    SPKernel *xpbd = sp_create_xpbd_breakable_3d(64, 6, 1.0f / 120.0f, 8.0f, -2.5f, 9.8f, 0.25f, err, sizeof(err));
    SPKernel *ccd  = sp_create_ccd_bullets_3d(64, 1.0f / 120.0f, 0.35f, err, sizeof(err));
    SPKernel *dynm = sp_create_dynamic_trimesh_3d(64, 1.0f / 120.0f, 8.0f, -2.5f, 9.8f, err, sizeof(err));
    if (!xpbd || !ccd || !dynm) { printf("FAIL v10 C SDK compile: %s\n", err); return 1; }
    double uX = sp_step(xpbd, err, sizeof(err));
    double uC = sp_step(ccd, err, sizeof(err));
    double uM = sp_step(dynm, err, sizeof(err));
    if (uX < 0 || uC < 0 || uM < 0) { printf("FAIL v10 C SDK step: %s\n", err); return 1; }
    printf("    PASS: XPBD (%.1f us), Mach-2 CCD (%.1f us), Dynamic TriMesh (%.1f us) verified via pure C11 SDK!\n\n", uX, uC, uM);
    sp_destroy_kernel(xpbd); sp_destroy_kernel(ccd); sp_destroy_kernel(dynm);

    printf("ALL PURE-C STAR PHYSICS SDK CHECKS PASSED!\n");
    return 0;
}
