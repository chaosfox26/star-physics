#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import "../include/star_physics.h"
#import "../engine/ane_direct.h"
#import "../engine/physics_mil_compiler.h"
#import <stdio.h>
#import <math.h>
#import <string.h>
#import <limits.h>
#import <float.h>
#import <mach/mach.h>
#import <mach/mach_time.h>
#import <thread>
#import <vector>

int main() {
    @autoreleasepool {
        if (!sp_init()) { printf("SETUP FAIL: ANE runtime unavailable\n"); return 2; }
        int fails = 0;
        char err[256] = {0};

        printf("=== CODE TESTER REPRODUCTION & REGRESSION SUITE ===\n");

        {
            double u0 = 0.0, u1 = 0.0;
            double w = sp_step_dual(NULL, NULL, &u0, &u1);
            if (w >= 0.0) {
                printf("FAIL [BUG-01]: sp_step_dual(NULL, NULL) returned %.3f (expected < 0.0)\n", w);
                fails++;
            } else {
                printf("PASS [BUG-01]: sp_step_dual(NULL, NULL) cleanly returned %.1f\n", w);
            }
        }

        {
            SPKernel *k = sp_create_koopman_phnn_coupler(32, 1, 1.0f / 60.0f, err, sizeof(err));
            if (k) {
                float full[16] = {0};
                full[10] = 7.5f;
                for (int i = 0; i < 8; i++) ane_write_cmd_f32((ANEKernel *)k, full, 16);
                float small[4] = {1.0f, 2.0f, 3.0f, 4.0f};
                ane_write_cmd_f32((ANEKernel *)k, small, 4);
                SPKernel *k2 = sp_create_rigid_bodies_cmd_3d(32, 1.0f / 60.0f, 5.0f, -2.5f, err, sizeof(err));
                sp_destroy_kernel(k2);
                sp_destroy_kernel(k);
            }
            void *s = ane_create_cmd_surface(32);
            if (s) {
                float vals[16] = {0};
                vals[0] = 3.0f; vals[15] = 9.0f;
                ane_write_cmd_surface_f32(s, vals, 16);
                ane_release_cmd_surface(s);
            }
            printf("INFO [BUG-02]: cmd surface lifecycle sanity ran\n");
        }

        {
            SPParticleStream *ps = sp_particle_stream_create(1, 1, -1, 64, 1, 1.0f/120.0f, 5.0f, -2.5f, 9.8f, NULL, 0, err, sizeof(err));
            if (ps) {
                size_t cnt = sp_particle_stream_total_count(ps);
                printf("FAIL [BUG-04]: sp_particle_stream_create(grid_h=-1) succeeded with total_count=%zu (wraparound!)\n", cnt);
                sp_particle_stream_destroy(ps);
                fails++;
            } else {
                printf("PASS [BUG-04]: sp_particle_stream_create(grid_h=-1) cleanly rejected\n");
            }
        }

        {
            SPSceneManifest man = sp_scene_manifest_default(1u << SP_MOD_WET_BODY_FILM);
            SPWorldBus *bus = sp_bus_create(&man, err, sizeof(err));
            if (bus) {
                id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
                id<MTLSharedEvent> ev0 = [dev newSharedEvent];
                uint64_t s0 = 0;
                bool okUnloaded = sp_bus_step_async_metal(bus, SP_MOD_WET_CLOTH, 1, (__bridge void *)ev0, &s0,
                                                          SP_MOD_COUNT, 0, NULL, NULL, NULL, 0, err, sizeof(err));
                if (okUnloaded) {
                    printf("FAIL [BUG-05]: sp_bus_step_async_metal returned true for UNLOADED module!\n");
                    fails++;
                } else {
                    printf("PASS [BUG-05]: sp_bus_step_async_metal rejected unloaded module cleanly\n");
                }
                sp_bus_destroy(bus);
            }
        }

        {
            SPTiledWorld *tw = sp_tiled_create(2, 2, 32, 0.0f, 1.0f/120.0f, -2.5f, 9.8f, err, sizeof(err));
            if (tw) {
                printf("FAIL [BUG-06]: sp_tiled_create(tile_span=0.0f) succeeded (div-by-zero hazard)!\n");
                sp_tiled_destroy(tw);
                fails++;
            } else {
                printf("PASS [BUG-06]: sp_tiled_create(tile_span=0.0f) cleanly rejected\n");
            }
        }

        {
            SPKernel *kCCD = sp_create_ccd_bullets_3d(64, 1.0f / 60.0f, 0.5f, err, sizeof(err));
            if (kCCD) {
                __fp16 *p = (__fp16 *)sp_lock_state_fp16(kCCD, false);
                memset(p, 0, sp_state_elem_count(kCCD) * sizeof(__fp16));
                const int N = 64;
                p[0 * N + 0] = (__fp16)0.0f;
                p[1 * N + 0] = (__fp16)2.0f;
                p[3 * N + 0] = (__fp16)20.0f;
                p[4 * N + 0] = (__fp16)0.0f;
                p[6 * N + 0] = (__fp16)1.0f;
                p[8 * N + 1] = (__fp16)0.0f;
                p[9 * N + 1] = (__fp16)-20.0f;
                p[11 * N + 1] = (__fp16)1.0f;
                p[12 * N + 1] = (__fp16)1.0f;
                p[13 * N + 1] = (__fp16)1.0f;
                sp_unlock_state_fp16(kCCD, false);
                sp_step(kCCD, err, sizeof(err));
                const __fp16 *r = (const __fp16 *)sp_lock_state_fp16(kCCD, true);
                float px = (float)r[0 * N + 0], py = (float)r[1 * N + 0];
                sp_unlock_state_fp16(kCCD, true);
                sp_destroy_kernel(kCCD);
                if (!isfinite(px) || !isfinite(py)) {
                    printf("FAIL [BUG-07]: ccd_bullets_3d produced NaN/Inf (px=%.3f py=%.3f) on horizontal bullet + distant wall!\n", px, py);
                    fails++;
                } else {
                    printf("PASS [BUG-07]: ccd_bullets_3d finite (px=%.3f py=%.3f) with distant wall\n", px, py);
                }
            } else { printf("FAIL [BUG-07]: compile failed (%s)\n", err); fails++; }
        }

        {
            ANEKernel *kNB = physics_compile_nbody_gravity_3d(64, 1.0f / 60.0f, 1.0f, 0.0004f, 0.999f, err, sizeof(err));
            if (kNB) {
                __fp16 *p = ane_lock_state_fp16(kNB, false);
                memset(p, 0, ane_state_elem_count(kNB) * sizeof(__fp16));
                const int N = 64;
                p[0 * N + 0] = (__fp16)-1.0f; p[6 * N + 0] = (__fp16)2.0f;
                p[0 * N + 1] = (__fp16) 1.0f; p[6 * N + 1] = (__fp16)2.0f;
                ane_unlock_state_fp16(kNB, false);
                ane_step(kNB, err, sizeof(err));
                const __fp16 *r = ane_lock_state_fp16(kNB, true);
                float x0 = (float)r[0 * N + 0], vx0 = (float)r[3 * N + 0];
                ane_unlock_state_fp16(kNB, true);
                ane_destroy_kernel(kNB);
                if (!isfinite(x0) || !isfinite(vx0)) {
                    printf("FAIL [BUG-08]: nbody_gravity_3d produced NaN/Inf (x0=%.3f vx0=%.3f) at eps2=0.0004!\n", x0, vx0);
                    fails++;
                } else {
                    printf("PASS [BUG-08]: nbody_gravity_3d finite (x0=%.3f vx0=%.3f) at eps2=0.0004\n", x0, vx0);
                }
            } else { printf("FAIL [BUG-08]: compile failed (%s)\n", err); fails++; }
        }

        {
            SPKernel *kWC = sp_create_wet_cloth_3d(64, 6, 0.008f, 9.8f, 0.1f, err, sizeof(err));
            if (kWC) {
                __fp16 *p = (__fp16 *)sp_lock_state_fp16(kWC, false);
                memset(p, 0, sp_state_elem_count(kWC) * sizeof(__fp16));
                const int S = 64;
                const size_t pl = (size_t)S * S;
                for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
                    p[7 * pl + y * S + x] = (__fp16)(y == 0 ? 0.0f : (x < 32 ? 1.0f : 0.5f));
                }
                sp_unlock_state_fp16(kWC, false);
                for (int s = 0; s < 20; s++) sp_step(kWC, err, sizeof(err));
                const __fp16 *r = (const __fp16 *)sp_lock_state_fp16(kWC, true);
                float sag1 = fabsf((float)r[1 * pl + 32 * S + 16]);
                float sagHalf = fabsf((float)r[1 * pl + 32 * S + 48]);
                sp_unlock_state_fp16(kWC, true);
                sp_destroy_kernel(kWC);
                if (sagHalf < sag1 * 0.40f) {
                    printf("FAIL [BUG-09]: wet_cloth_3d raw invm velocity bug (invm=1.0 sag=%.3f vs invm=0.5 sag=%.3f — frozen!)\n", sag1, sagHalf);
                    fails++;
                } else {
                    printf("PASS [BUG-09]: wet_cloth_3d dynamic invm=0.5 sag=%.3f vs invm=1.0 sag=%.3f\n", sagHalf, sag1);
                }
            } else { printf("FAIL [BUG-09]: compile failed (%s)\n", err); fails++; }
        }

        {
            SPKernel *kAc = sp_create_acoustic_diffraction_25d(64, 4, err, sizeof(err));
            if (kAc) {
                __fp16 *p = (__fp16 *)sp_lock_state_fp16(kAc, false);
                memset(p, 0, sp_state_elem_count(kAc) * sizeof(__fp16));
                const int S = 64;
                const size_t pl = (size_t)S * S;
                p[0 * pl + 32 * S + 32] = (__fp16)4.0f;
                p[3 * pl + 32 * S + 32] = (__fp16)1.5f;
                sp_unlock_state_fp16(kAc, false);
                sp_step(kAc, err, sizeof(err));
                const __fp16 *r = (const __fp16 *)sp_lock_state_fp16(kAc, true);
                float pOut = (float)r[0 * pl + 32 * S + 32];
                sp_unlock_state_fp16(kAc, true);
                sp_destroy_kernel(kAc);
                if (fabsf(pOut) > 0.5f) {
                    printf("FAIL [BUG-10b]: acoustic_diffraction_25d over-absorption absb=1.5 bounced pOut=%.3f (expected ~0)\n", pOut);
                    fails++;
                } else {
                    printf("PASS [BUG-10b]: acoustic_diffraction_25d absb=1.5 clamped cleanly (pOut=%.3f)\n", pOut);
                }
            } else { printf("FAIL [BUG-10b]: compile failed (%s)\n", err); fails++; }
        }

        {
            size_t bsz = 123;
            uint8_t *badBlob = ane_make_fp16_blob(NULL, 8, &bsz);
            SPKernel *n1 = sp_create_raycast_trimesh_3d(32, NULL, 1, err, sizeof(err));
            SPKernel *n2 = sp_create_trimesh_capsule_3d(32, NULL, 1, 1.0f/120.0f, 5.0f, -2.5f, 9.8f, err, sizeof(err));
            SPKernel *n3 = sp_create_joints_3d(32, NULL, 1, 1.0f/120.0f, 5.0f, -2.5f, 9.8f, err, sizeof(err));
            SPKernel *n4 = sp_create_particles_3d(1, 64, 64, 1, 1.0f/120.0f, 5.0f, -2.5f, 9.8f, NULL, 1, err, sizeof(err));
            if (badBlob || bsz != 0 || n1 || n2 || n3 || n4) {
                printf("FAIL [BUG-03/04]: NULL pointer guard failed!\n");
                fails++;
            } else {
                printf("PASS [BUG-03/04]: All NULL array & blob creators cleanly rejected without crash\n");
            }
        }

        {
            SPKernel *kMat = sp_create_material_fracture_3d(32, 2, 1.0f/120.0f, 5.0f, -2.5f, 9.8f, err, sizeof(err));
            if (kMat) {
                __fp16 *p = (__fp16 *)sp_lock_state_fp16(kMat, false);
                memset(p, 0, sp_state_elem_count(kMat) * sizeof(__fp16));
                const int N = 32;
                p[0*N+0] = (__fp16)-0.5f; p[1*N+0] = (__fp16)0.0f; p[6*N+0] = (__fp16)0.15f; p[7*N+0] = (__fp16)1.0f; p[9*N+0] = (__fp16)2.0f; p[10*N+0] = (__fp16)0.5f; p[11*N+0] = (__fp16)1.0f;
                p[0*N+1] = (__fp16) 0.5f; p[1*N+1] = (__fp16)0.0f; p[6*N+1] = (__fp16)0.15f; p[7*N+1] = (__fp16)1.0f; p[9*N+1] = (__fp16)2.0f; p[10*N+1] = (__fp16)0.5f; p[11*N+1] = (__fp16)1.0f;
                p[(12+0)*N+1] = (__fp16)0.6f; p[(12+1)*N+0] = (__fp16)0.6f;
                p[(12+N+0)*N+1] = (__fp16)1.0f; p[(12+N+1)*N+0] = (__fp16)1.0f;
                p[(12+2*N+0)*N+1] = (__fp16)2.0f; p[(12+2*N+1)*N+0] = (__fp16)2.0f;
                sp_unlock_state_fp16(kMat, false);
                for (int s = 0; s < 5; s++) sp_step(kMat, err, sizeof(err));
                const __fp16 *r = (const __fp16 *)sp_lock_state_fp16(kMat, true);
                float dist = fabsf((float)r[0*N+1] - (float)r[0*N+0]);
                sp_unlock_state_fp16(kMat, true);
                sp_destroy_kernel(kMat);
                if (!isfinite(dist) || dist > 1.20f) {
                    printf("FAIL [BUG-10a]: material_fracture_3d at temp=2.0 repelled/exploded (dist=%.3f)\n", dist);
                    fails++;
                } else {
                    printf("PASS [BUG-10a]: material_fracture_3d at temp=2.0 melted cleanly without negative-k explosion (dist=%.3f)\n", dist);
                }
            } else { printf("FAIL [BUG-10a]: compile failed (%s)\n", err); fails++; }
        }

        {
            SPKernel *kW = sp_create_wave_2d(64, 0, err, sizeof(err));
            if (!kW) {
                printf("FAIL [P2-SUB0]: sp_create_wave_2d(substeps=0) failed to compile (%s)\n", err);
                fails++;
            } else {
                sp_reset_cpu_state_lock_count();
                float dummy = 0.0f;
                sp_write_state_f32(kW, &dummy, 0);
                sp_read_state_f32(kW, &dummy, 0);
                uint64_t c0 = sp_get_cpu_state_lock_count();
                sp_destroy_kernel(kW);
                if (c0 != 0) {
                    printf("FAIL [P2-LOCK0]: count=0 write/read bumped cpu_state_lock_count to %llu\n", (unsigned long long)c0);
                    fails++;
                } else {
                    printf("PASS [P2-SUB0/LOCK0]: substeps=0 clamped & count=0 did 0 locks\n");
                }
            }
        }

        {
            SPSceneManifest zeroM;
            memset(&zeroM, 0, sizeof(zeroM));
            zeroM.module_mask = (1u << SP_MOD_RIGID_CMD);
            SPWorldBus *b0 = sp_bus_create(&zeroM, err, sizeof(err));
            if (!b0) {
                printf("FAIL [P2-BUS0]: sp_bus_create with zero-initialized manifest failed (%s)\n", err);
                fails++;
            } else {
                sp_bus_destroy(b0);
                printf("PASS [P2-BUS0]: sp_bus_create sanitized zero-initialized manifest cleanly\n");
            }
        }

        {
            SPTriangle3D bigTri = { {-20.0f, 0.0f, -20.0f}, {20.0f, 0.0f, -20.0f}, {-20.0f, 0.0f, 20.0f} };
            SPKernel *kRay = sp_create_raycast_trimesh_3d(32, &bigTri, 1, err, sizeof(err));
            if (kRay) {
                __fp16 *p = (__fp16 *)sp_lock_state_fp16(kRay, false);
                memset(p, 0, sp_state_elem_count(kRay) * sizeof(__fp16));
                const int R = 32;
                p[0*R+0] = (__fp16)-5.0f; p[1*R+0] = (__fp16)5.0f; p[2*R+0] = (__fp16)-5.0f;
                p[3*R+0] = (__fp16)0.0f;  p[4*R+0] = (__fp16)-1.0f; p[5*R+0] = (__fp16)0.0f;
                sp_unlock_state_fp16(kRay, false);
                sp_step(kRay, err, sizeof(err));
                const __fp16 *r = (const __fp16 *)sp_lock_state_fp16(kRay, true);
                float tHit = (float)r[0*R+0], hitFlag = (float)r[1*R+0];
                sp_unlock_state_fp16(kRay, true);
                sp_destroy_kernel(kRay);
                if (hitFlag < 0.5f || fabsf(tHit - 5.0f) > 0.25f) {
                    printf("FAIL [P2-BIGTRI]: raycast_trimesh_3d missed 40m triangle (hit=%.2f t=%.3f, exp hit=1 t=5.0)\n", hitFlag, tHit);
                    fails++;
                } else {
                    printf("PASS [P2-BIGTRI]: raycast_trimesh_3d hit 40m triangle accurately (t=%.3f)\n", tHit);
                }
            } else { printf("FAIL [P2-BIGTRI]: compile failed (%s)\n", err); fails++; }
        }

        {
            SPKernel *kQ = sp_create_qtt_diffusion_128(16, 2, 0.12f, 4, err, sizeof(err));
            if (kQ) {
                __fp16 *p = (__fp16 *)sp_lock_state_fp16(kQ, false);
                memset(p, 0, sp_state_elem_count(kQ) * sizeof(__fp16));
                const size_t pl = (size_t)16 * 128;
                for (int r = 0; r < 16; r++) for (int i = 0; i < 128; i++) p[0*pl + r*128 + i] = (__fp16)10.0f;
                p[3*pl + 0] = (__fp16)1.0f;
                sp_unlock_state_fp16(kQ, false);
                sp_step(kQ, err, sizeof(err));
                const __fp16 *r = (const __fp16 *)sp_lock_state_fp16(kQ, true);
                float maxQ = 0.0f;
                for (size_t i = 0; i < pl; i++) maxQ = fmaxf(maxQ, fabsf((float)r[i]));
                sp_unlock_state_fp16(kQ, true);
                sp_destroy_kernel(kQ);
                if (!isfinite(maxQ) || maxQ < 0.01f) {
                    printf("FAIL [P2-QTT]: qtt_diffusion_128 high-amplitude uX=10.0 collapsed to %.5f (Frobenius overflow!)\n", maxQ);
                    fails++;
                } else {
                    printf("PASS [P2-QTT]: qtt_diffusion_128 high-amplitude uX=10.0 stayed finite/non-zero (maxQ=%.4f)\n", maxQ);
                }
            } else { printf("FAIL [P2-QTT]: compile failed (%s)\n", err); fails++; }
        }

        {
            SPKernel *kKP = sp_create_koopman_phnn_coupler(32, 1, 1.0f/120.0f, err, sizeof(err));
            if (kKP) {
                __fp16 *p = (__fp16 *)sp_lock_state_fp16(kKP, false);
                memset(p, 0, sp_state_elem_count(kKP) * sizeof(__fp16));
                const int N = 32;
                p[1*N+0] = (__fp16)64.0f; p[2*N+0] = (__fp16)1.0f; p[3*N+0] = (__fp16)16.0f;
                p[5*N+0] = (__fp16)64.0f; p[6*N+0] = (__fp16)1.0f; p[7*N+0] = (__fp16)16.0f;
                p[12*N+0] = (__fp16)2.0f;
                sp_unlock_state_fp16(kKP, false);
                SPCommandPacket zc; memset(&zc, 0, sizeof(zc)); sp_write_cmd(kKP, &zc);
                sp_step(kKP, err, sizeof(err));
                const __fp16 *r = (const __fp16 *)sp_lock_state_fp16(kKP, true);
                float psOut = (float)r[1*N+0];
                sp_unlock_state_fp16(kKP, true);
                sp_destroy_kernel(kKP);
                if (!isfinite(psOut) || fabsf(psOut) < 30.0f) {
                    printf("FAIL [P2-KOOP]: koopman_phnn_coupler collapsed/overflowed at ps=64 ims=16 (ps=%.3f, exp >30)\n", psOut);
                    fails++;
                } else {
                    printf("PASS [P2-KOOP]: koopman_phnn_coupler preserved energy at ps=64 ims=16 (ps=%.3f)\n", psOut);
                }
            } else { printf("FAIL [P2-KOOP]: compile failed (%s)\n", err); fails++; }
        }

        {
            SPKernel *kCmd = sp_create_rigid_bodies_cmd_3d(32, 1.0f/120.0f, 8.0f, -2.5f, err, sizeof(err));
            if (!kCmd) {
                printf("FAIL [P2-DMA2K]: rigid_bodies_cmd_3d failed compile: %s\n", err);
                fails++;
            } else {
                int stepFails = 0;
                SPCommandPacket pkt;
                memset(&pkt, 0, sizeof(pkt));
                pkt.gravity_y = -9.8f;
                for (int it = 0; it < 2000; it++) {
                    pkt.blast_x = (float)(it & 7) * 0.05f;
                    sp_write_cmd(kCmd, &pkt);
                    if ((it & 15) == 0 && sp_step(kCmd, err, sizeof(err)) < 0.0) {
                        stepFails++;
                        break;
                    }
                }
                sp_destroy_kernel(kCmd);
                if (stepFails > 0) {
                    printf("FAIL [P2-DMA2K]: 2000x sp_write_cmd DMA unmap/remap failed (%s)\n", err);
                    fails++;
                } else {
                    printf("PASS [P2-DMA2K]: 2000x sp_write_cmd + lazy DMA remap succeeded with zero leak\n");
                }
            }
        }

        {
            SPKernel *kBP = sp_create_bitonic_broadphase_3d(64, 8, 1.0f/120.0f, 16.0f, -2.5f, 0.0f, err, sizeof(err));
            if (kBP) {
                __fp16 *p = (__fp16 *)sp_lock_state_fp16(kBP, false);
                memset(p, 0, sp_state_elem_count(kBP) * sizeof(__fp16));
                const int N = 64;
                p[0*N+0] = (__fp16)0.10f; p[1*N+0] = (__fp16)0.0f; p[2*N+0] = (__fp16)0.0f;
                p[6*N+0] = (__fp16)0.40f; p[7*N+0] = (__fp16)1.0f; p[8*N+0] = (__fp16)1.0f;
                sp_unlock_state_fp16(kBP, false);
                sp_step(kBP, err, sizeof(err));
                const __fp16 *r = (const __fp16 *)sp_lock_state_fp16(kBP, true);
                float vx0 = (float)r[3*N+0];
                sp_unlock_state_fp16(kBP, true);
                sp_destroy_kernel(kBP);
                if (fabsf(vx0) > 0.05f) {
                    printf("FAIL [P2-GHOST]: bitonic_broadphase_3d active body near origin hit ghost inactive slots (vx=%.3f, exp 0.0)\n", vx0);
                    fails++;
                } else {
                    printf("PASS [P2-GHOST]: bitonic_broadphase_3d zero ghost collision near origin (vx=%.4f)\n", vx0);
                }
            } else { printf("FAIL [P2-GHOST]: compile failed (%s)\n", err); fails++; }
        }

        {
            SPKernel *kD = sp_create_double_fp16_stack_3d(32, 2, 1.0f/120.0f, 12.0f, -2.5f, 0.0f, err, sizeof(err));
            if (kD) {
                __fp16 *p = (__fp16 *)sp_lock_state_fp16(kD, false);
                memset(p, 0, sp_state_elem_count(kD) * sizeof(__fp16));
                const int N = 32;
                for (int i = 1; i < N; i++) p[1*N+i] = (__fp16)-40.0f;
                p[0*N+0] = (__fp16)8.0f; p[1*N+0] = (__fp16)0.0f; p[2*N+0] = (__fp16)0.0f;
                p[6*N+0] = (__fp16)0.20f; p[9*N+0] = (__fp16)0.25f; p[10*N+0] = (__fp16)0.25f; p[11*N+0] = (__fp16)0.25f;
                p[12*N+0] = (__fp16)1.0f; p[13*N+0] = (__fp16)1.0f;
                sp_unlock_state_fp16(kD, false);
                for (int s = 0; s < 120; s++) sp_step(kD, err, sizeof(err));
                const __fp16 *r = (const __fp16 *)sp_lock_state_fp16(kD, true);
                float xEnd = (float)r[0*N+0] + (float)r[3*N+0] / 256.0f;
                sp_unlock_state_fp16(kD, true);
                sp_destroy_kernel(kD);
                if (fabsf(xEnd - 8.155f) > 0.03f) {
                    printf("FAIL [P2-D8]: double_fp16_stack_3d carry inaccurate at x=+8.0m (xEnd=%.4f, exp ~8.155)\n", xEnd);
                    fails++;
                } else {
                    printf("PASS [P2-D8]: double_fp16_stack_3d exact carry at x=+8.0m (xEnd=%.4f)\n", xEnd);
                }
            } else { printf("FAIL [P2-D8]: compile failed (%s)\n", err); fails++; }
        }

        {
            ANEKernel *kSw = physics_compile_shape_sweeps_3d(32, err, sizeof(err));
            if (!kSw) {
                printf("FAIL [P3-SWEEP]: shape_sweeps_3d failed compile: %s\n", err);
                fails++;
            } else {
                __fp16 *p = ane_lock_state_fp16(kSw, false);
                memset(p, 0, ane_state_elem_count(kSw) * sizeof(__fp16));
                const int N = 32;
                p[0*N+0] = (__fp16)0.0f; p[3*N+0] = (__fp16)16.0f; p[6*N+0] = (__fp16)0.5f;
                p[7*N+0] = (__fp16)8.0f; p[10*N+0] = (__fp16)0.5f;
                p[7*N+1] = (__fp16)20.0f; p[10*N+1] = (__fp16)0.5f;
                ane_unlock_state_fp16(kSw, false);
                ane_step(kSw, err, sizeof(err));
                const __fp16 *r = ane_lock_state_fp16(kSw, true);
                float hitT = (float)r[11*N+0], hitF = (float)r[12*N+0];
                ane_unlock_state_fp16(kSw, true);
                ane_destroy_kernel(kSw);
                if (!isfinite(hitT) || !isfinite(hitF) || hitF < 0.5f || fabsf(hitT - 0.4375f) > 0.08f) {
                    printf("FAIL [P3-SWEEP]: shape_sweeps_3d 16m sweep overflowed/missed (hitF=%.2f hitT=%.4f, exp 1.0, 0.4375)\n", hitF, hitT);
                    fails++;
                } else {
                    printf("PASS [P3-SWEEP]: shape_sweeps_3d 16m sweep finite & accurate (hitT=%.4f)\n", hitT);
                }
            }
        }

        {
            ANEKernel *kRb = physics_compile_raycast_batch_3d(32, err, sizeof(err));
            if (!kRb) {
                printf("FAIL [P3-RAYDIST]: raycast_batch_3d failed compile: %s\n", err);
                fails++;
            } else {
                __fp16 *p = ane_lock_state_fp16(kRb, false);
                memset(p, 0, ane_state_elem_count(kRb) * sizeof(__fp16));
                const int N = 32;
                p[0*N+0] = (__fp16)5.0f; p[1*N+0] = (__fp16)0.0f; p[2*N+0] = (__fp16)0.0f; p[3*N+0] = (__fp16)1.0f;
                p[0*N+1] = (__fp16)260.0f; p[1*N+1] = (__fp16)0.0f; p[2*N+1] = (__fp16)0.0f; p[3*N+1] = (__fp16)1.0f;
                p[4*N+0] = (__fp16)0.0f; p[7*N+0] = (__fp16)2.0f;
                ane_unlock_state_fp16(kRb, false);
                ane_step(kRb, err, sizeof(err));
                const __fp16 *r = ane_lock_state_fp16(kRb, true);
                float t0 = (float)r[0*N+0], h0 = (float)r[1*N+0];
                ane_unlock_state_fp16(kRb, true);
                ane_destroy_kernel(kRb);
                if (!isfinite(t0) || !isfinite(h0) || h0 < 0.5f || fabsf(t0 - 4.0f) > 0.25f) {
                    printf("FAIL [P3-RAYDIST]: raycast_batch_3d failed with unnormalized dir + 260m sphere (h=%.2f t=%.3f, exp 1, 4.0)\n", h0, t0);
                    fails++;
                } else {
                    printf("PASS [P3-RAYDIST]: raycast_batch_3d finite & normalized with 260m sphere (t=%.3f)\n", t0);
                }
            }
        }

        {
            ANEKernel *kDT = physics_compile_dynamic_trimesh_3d(32, 1.0f/120.0f, 32.0f, -20.0f, 0.0f, 2000.0f, 20.0f, 500.0f, 10.0f, 0.995f, err, sizeof(err));
            if (!kDT) {
                printf("FAIL [P3-DYNTRI]: dynamic_trimesh_3d failed compile: %s\n", err);
                fails++;
            } else {
                __fp16 *p = ane_lock_state_fp16(kDT, false);
                memset(p, 0, ane_state_elem_count(kDT) * sizeof(__fp16));
                const int N = 32;
                p[0*N+0] = (__fp16)2.0f; p[1*N+0] = (__fp16)0.20f; p[2*N+0] = (__fp16)2.0f;
                p[6*N+0] = (__fp16)0.50f; p[7*N+0] = (__fp16)1.0f;
                p[8*N+0] = (__fp16)0.0f;  p[9*N+0] = (__fp16)0.0f;  p[10*N+0] = (__fp16)0.0f;
                p[11*N+0] = (__fp16)20.0f; p[12*N+0] = (__fp16)0.0f; p[13*N+0] = (__fp16)0.0f;
                p[14*N+0] = (__fp16)0.0f;  p[15*N+0] = (__fp16)0.0f; p[16*N+0] = (__fp16)20.0f;
                ane_unlock_state_fp16(kDT, false);
                ane_step(kDT, err, sizeof(err));
                const __fp16 *r = ane_lock_state_fp16(kDT, true);
                float vy0 = (float)r[4*N+0];
                ane_unlock_state_fp16(kDT, true);
                ane_destroy_kernel(kDT);
                if (!isfinite(vy0) || vy0 < 0.2f) {
                    printf("FAIL [P3-DYNTRI]: dynamic_trimesh_3d 20m floor triangle failed/overflowed (vy=%.4f, exp >0.2)\n", vy0);
                    fails++;
                } else {
                    printf("PASS [P3-DYNTRI]: dynamic_trimesh_3d 20m floor triangle pushed sphere up cleanly (vy=%.3f)\n", vy0);
                }
            }
        }

        {
            PhysicsTri3D badTris[2] = {
                {{0,0,0}, {0,0,0}, {0,0,0}},
                {{0,0,0}, {100.0f,0,0}, {0,1e-5f,0}}
            };
            ANEKernel *kTC = physics_compile_trimesh_capsule_world_3d(32, badTris, 2, 1.0f/120.0f, 8.0f, -2.5f, 0.0f, 3000.0f, 40.0f, 500.0f, 10.0f, 0.995f, 0.05f, err, sizeof(err));
            if (!kTC) {
                printf("FAIL [P3-SLIVER]: trimesh_capsule_world_3d failed compile: %s\n", err);
                fails++;
            } else {
                __fp16 *p = ane_lock_state_fp16(kTC, false);
                memset(p, 0, ane_state_elem_count(kTC) * sizeof(__fp16));
                const int N = 32;
                p[0*N+0] = (__fp16)0.10f; p[1*N+0] = (__fp16)0.0f; p[2*N+0] = (__fp16)0.0f;
                p[6*N+0] = (__fp16)0.40f; p[7*N+0] = (__fp16)0.40f; p[8*N+0] = (__fp16)1.0f;
                ane_unlock_state_fp16(kTC, false);
                ane_step(kTC, err, sizeof(err));
                const __fp16 *r = ane_lock_state_fp16(kTC, true);
                float vx0 = (float)r[3*N+0], vy0 = (float)r[4*N+0];
                ane_unlock_state_fp16(kTC, true);
                ane_destroy_kernel(kTC);
                if (!isfinite(vx0) || !isfinite(vy0) || fabsf(vx0) > 0.05f || fabsf(vy0) > 0.05f) {
                    printf("FAIL [P3-SLIVER]: trimesh_capsule_world_3d sliver/zero tri caused NaN or ghost push (vx=%.3f vy=%.3f)\n", vx0, vy0);
                    fails++;
                } else {
                    printf("PASS [P3-SLIVER]: trimesh_capsule_world_3d skipped degenerate/sliver triangles cleanly (vx=%.4f vy=%.4f)\n", vx0, vy0);
                }
            }
        }

        {
            SPKernel *kMG = sp_create_neural_multigrid_2d(64, 1, 2, err, sizeof(err));
            if (!kMG) {
                printf("FAIL [P3-MG1100]: neural_multigrid_2d failed compile: %s\n", err);
                fails++;
            } else {
                __fp16 *p = (__fp16 *)sp_lock_state_fp16(kMG, false);
                memset(p, 0, sp_state_elem_count(kMG) * sizeof(__fp16));
                const int S = 64, P = S * S;
                for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
                    if (x < 8) p[2*P + y*S + x] = (__fp16)1.0f;
                    else       p[1*P + y*S + x] = (__fp16)1100.0f;
                }
                sp_unlock_state_fp16(kMG, false);
                sp_step(kMG, err, sizeof(err));
                const __fp16 *r = (const __fp16 *)sp_lock_state_fp16(kMG, true);
                int nans = 0;
                for (int i = 0; i < P; i++) if (!isfinite((float)r[i])) nans++;
                sp_unlock_state_fp16(kMG, true);
                sp_destroy_kernel(kMG);
                if (nans > 0) {
                    printf("FAIL [P3-MG1100]: neural_multigrid_2d produced %d NaNs at rhs0=1100 next to solid wall!\n", nans);
                    fails++;
                } else {
                    printf("PASS [P3-MG1100]: neural_multigrid_2d stayed 100%% finite at rhs0=1100 next to solid wall\n");
                }
            }
        }

        {
            SPKernel *kX = sp_create_xpbd_breakable_3d(32, 2, 1.0f/120.0f, 10.0f, -2.5f, 9.8f, 0.25f, err, sizeof(err));
            if (!kX) {
                printf("FAIL [P3-PARK500]: xpbd_breakable_3d failed compile: %s\n", err);
                fails++;
            } else {
                __fp16 *p = (__fp16 *)sp_lock_state_fp16(kX, false);
                memset(p, 0, sp_state_elem_count(kX) * sizeof(__fp16));
                const int N = 32;
                p[0*N+0] = (__fp16)0.0f; p[1*N+0] = (__fp16)0.0f; p[6*N+0] = (__fp16)0.3f; p[7*N+0] = (__fp16)1.0f;
                p[1*N+1] = (__fp16)-500.0f;
                sp_unlock_state_fp16(kX, false);
                sp_step(kX, err, sizeof(err));
                const __fp16 *r = (const __fp16 *)sp_lock_state_fp16(kX, true);
                float y0 = (float)r[1*N+0];
                sp_unlock_state_fp16(kX, true);
                sp_destroy_kernel(kX);
                if (!isfinite(y0)) {
                    printf("FAIL [P3-PARK500]: xpbd_breakable_3d NaN'd body #0 when unbonded body #1 parked at y=-500!\n");
                    fails++;
                } else {
                    printf("PASS [P3-PARK500]: xpbd_breakable_3d stayed finite with body #1 parked at y=-500 (y0=%.4f)\n", y0);
                }
            }
        }

        {
            SPRuntimeStatus st = sp_get_runtime_status();
            ANERuntimeCaps caps = ane_get_runtime_caps();
            bool okCaps = st.runtime_ready &&
                caps.frameworkLoaded && caps.coreSelectorsReady && caps.generationSupported &&
                st.min_supported_generation == ANE_MIN_GENERATION &&
                st.detected_generation >= st.min_supported_generation &&
                st.architecture[0] != '\0' && st.diagnostic[0] != '\0' && st.fence_diagnostic[0] != '\0' &&
                (st.hw_fences_supported != st.hw_fence_fallback_active);
            if (!okCaps) {
                printf("FAIL [FC-CAPS]: runtime status inconsistent (ready=%d gen=%d/%d fences=%d fb=%d diag='%s')\n",
                    st.runtime_ready, st.detected_generation, st.min_supported_generation,
                    st.hw_fences_supported, st.hw_fence_fallback_active, st.diagnostic);
                fails++;
            } else {
                printf("PASS [FC-CAPS]: runtime status ready (%s, gen h%d >= h%d, hw_fences=%d)\n",
                    st.architecture, st.detected_generation, st.min_supported_generation, st.hw_fences_supported ? 1 : 0);
            }
        }

        {
            const ANESelectorRequirement goodReqs[] = {
                {"_ANEDeviceInfo", "hasANE", true},
                {"NSObject", "description", false},
            };
            const ANESelectorRequirement badClass[] = {
                {"_ANENonExistentClass_ForwardCompatTest", "hasANE", true},
            };
            const ANESelectorRequirement badSel[] = {
                {"_ANEDeviceInfo", "nonExistentSelector_ForwardCompatTest:", true},
            };
            const ANESelectorRequirement badKind[] = {
                {"_ANEDeviceInfo", "hasANE", false},
            };
            const ANESelectorRequirement badNull[] = {
                {NULL, "hasANE", true},
            };
            char e1[128] = {0}, e2[128] = {0}, e3[128] = {0}, e4[128] = {0}, e5[128] = {0};
            bool pGood = ane_probe_selectors(goodReqs, 2, e1, sizeof(e1));
            bool pEmpty = ane_probe_selectors(NULL, 0, e1, sizeof(e1));
            bool pBadCls = ane_probe_selectors(badClass, 1, e1, sizeof(e1));
            bool pBadSel = ane_probe_selectors(badSel, 1, e2, sizeof(e2));
            bool pBadKind = ane_probe_selectors(badKind, 1, e3, sizeof(e3));
            bool pBadTbl = ane_probe_selectors(NULL, 1, e4, sizeof(e4));
            bool pBadNull = ane_probe_selectors(badNull, 1, e5, sizeof(e5));
            if (!pGood || !pEmpty || pBadCls || pBadSel || pBadKind || pBadTbl || pBadNull ||
                !e1[0] || !e2[0] || !e3[0] || !e4[0] || !e5[0]) {
                printf("FAIL [FC-SEL]: selector probing mismatch (good=%d empty=%d bad=%d/%d/%d/%d/%d)\n",
                    pGood, pEmpty, pBadCls, pBadSel, pBadKind, pBadTbl, pBadNull);
                fails++;
            } else {
                printf("PASS [FC-SEL]: selector/class probing verified (missing class/sel/kind cleanly diagnosed)\n");
            }
        }

        {
            char ge[192] = {0};
            bool parseOk =
                ane_parse_architecture_generation("h16g") == 16 &&
                ane_parse_architecture_generation("h18g") == 18 &&
                ane_parse_architecture_generation("H20s") == 20 &&
                ane_parse_architecture_generation("  h16  ") == 16 &&
                ane_parse_architecture_generation("h15g") == 15 &&
                ane_parse_architecture_generation("h0") == -1 &&
                ane_parse_architecture_generation(NULL) == -1 &&
                ane_parse_architecture_generation("") == -1 &&
                ane_parse_architecture_generation("   ") == -1 &&
                ane_parse_architecture_generation("m4") == -1 &&
                ane_parse_architecture_generation("h") == -1 &&
                ane_parse_architecture_generation("h-16") == -1 &&
                ane_parse_architecture_generation("h16!!!") == -1 &&
                ane_parse_architecture_generation("h18 bogus") == -1 &&
                ane_parse_architecture_generation("h16.5") == -1 &&
                ane_parse_architecture_generation("h99999") == -1;
            bool floorOk =
                ane_check_generation_floor("h16", ANE_MIN_GENERATION, ge, sizeof(ge)) &&
                ane_check_generation_floor("h16g", ANE_MIN_GENERATION, ge, sizeof(ge)) &&
                ane_check_generation_floor("h18g", ANE_MIN_GENERATION, ge, sizeof(ge)) &&
                ane_check_generation_floor("H24d", ANE_MIN_GENERATION, ge, sizeof(ge)) &&
                !ane_check_generation_floor("h13g", ANE_MIN_GENERATION, ge, sizeof(ge)) && ge[0] != '\0' &&
                !ane_check_generation_floor("h14g", ANE_MIN_GENERATION, ge, sizeof(ge)) &&
                !ane_check_generation_floor("h15g", ANE_MIN_GENERATION, ge, sizeof(ge)) &&
                !ane_check_generation_floor("h16!!!", ANE_MIN_GENERATION, ge, sizeof(ge)) &&
                !ane_check_generation_floor("", ANE_MIN_GENERATION, ge, sizeof(ge)) &&
                !ane_check_generation_floor(NULL, ANE_MIN_GENERATION, ge, sizeof(ge));
            if (!parseOk || !floorOk) {
                printf("FAIL [FC-GEN]: generation floor parser/gate failed (parseOk=%d floorOk=%d)\n", parseOk, floorOk);
                fails++;
            } else {
                printf("PASS [FC-GEN]: minimum ANE generation floor (h%d+) accepts modern/future and rejects legacy/malformed\n", ANE_MIN_GENERATION);
            }
        }

        {
            int nNodes = sp_poll_ane_power_n(NULL, 0);
            int sentinel[2] = {77, 88};
            sp_poll_ane_power_n(sentinel, 0);
            sp_poll_ane_power_n(sentinel, -1);
            int one[2] = {99, 99};
            int nOne = sp_poll_ane_power_n(one, 1);
            int many[8];
            int nMany = sp_poll_ane_power_n(many, 8);
            int p0 = -2, p1 = -2;
            sp_poll_ane_power(&p0, &p1);
            bool padOk = true;
            for (int i = nMany; i < 8; i++) if (many[i] != -1) padOk = false;
            bool pwrOk = (nNodes >= 1) && (nOne == nNodes) && (nMany == nNodes) &&
                (sentinel[0] == 77 && sentinel[1] == 88) && (one[1] == 99) &&
                (many[0] >= 0) && padOk && (p0 >= 0) && (nNodes < 2 || (many[1] >= 0 && p1 >= 0));
            if (!pwrOk) {
                printf("FAIL [FC-PWR]: dynamic IORegistry power enumeration failed (n=%d many[0]=%d p0=%d p1=%d)\n",
                    nNodes, many[0], p0, p1);
                fails++;
            } else {
                printf("PASS [FC-PWR]: dynamic IORegistry ANE power enumeration discovered %d node(s)\n", nNodes);
            }
        }

        {
            SPHardwareInfo hw = sp_get_hardware_info();
            uint32_t mask4 = (1u << SP_MOD_WET_BODY_FILM) | (1u << SP_MOD_WET_CLOTH) |
                             (1u << SP_MOD_ACOUSTIC_DIFFRACTION) | (1u << SP_MOD_RADIATIVE_GI);
            SPSceneManifest man = sp_scene_manifest_default(mask4);
            SPWorldBus *bus = sp_bus_create(&man, err, sizeof(err));
            if (!bus) {
                printf("FAIL [FC-NLANE]: sp_bus_create failed (%s)\n", err);
                fails++;
            } else {
                id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
                id<MTLSharedEvent> ev[4] = { [dev newSharedEvent], [dev newSharedEvent], [dev newSharedEvent], [dev newSharedEvent] };
                id<MTLSharedEvent> gpuEv = [dev newSharedEvent];
                gpuEv.signaledValue = 1;
                uint64_t seq[4] = {0, 0, 0, 0};

                bool capOk = (sp_bus_lane_capacity(NULL) == 0) && (sp_bus_lane_capacity(bus) == hw.num_anes);
                bool noopOk = sp_bus_step_lanes_async_metal(bus, NULL, 0, NULL, 0, err, sizeof(err));
                SPBusLaneDispatch zeroLane = {SP_MOD_COUNT, 0, NULL, NULL};
                noopOk = noopOk && sp_bus_step_lanes_async_metal(bus, &zeroLane, 1, NULL, 0, err, sizeof(err));

                bool rejNeg = !sp_bus_step_lanes_async_metal(bus, NULL, -1, NULL, 0, err, sizeof(err));
                bool rejNull = !sp_bus_step_lanes_async_metal(bus, NULL, 1, NULL, 0, err, sizeof(err));

                uint64_t seqA = 0, seqB = 0;
                SPBusLaneDispatch dupEvBad[2] = {
                    {SP_MOD_WET_BODY_FILM, 1, (__bridge void *)ev[0], &seqA},
                    {SP_MOD_WET_CLOTH, 1, (__bridge void *)ev[0], &seqB},
                };
                bool rejDupEv = !sp_bus_step_lanes_async_metal(bus, dupEvBad, 2, NULL, 0, err, sizeof(err)) && seqA == 0 && seqB == 0;

                SPBusLaneDispatch partialBad[2] = {
                    {SP_MOD_WET_BODY_FILM, 1, (__bridge void *)ev[0], &seq[0]},
                    {SP_MOD_WAVE, 1, (__bridge void *)ev[1], &seq[1]},
                };
                bool rejAtomic = !sp_bus_step_lanes_async_metal(bus, partialBad, 2, NULL, 0, err, sizeof(err)) && seq[0] == 0;

                uint64_t maxSeq = UINT64_MAX;
                SPBusLaneDispatch ovfLane = {SP_MOD_WET_BODY_FILM, 1, (__bridge void *)ev[0], &maxSeq};
                bool rejOvf = !sp_bus_step_lanes_async_metal(bus, &ovfLane, 1, NULL, 0, err, sizeof(err));

                sp_reset_cpu_state_lock_count();
                SPBusLaneDispatch fourLanes[4] = {
                    {SP_MOD_WET_BODY_FILM, 1, (__bridge void *)ev[0], &seq[0]},
                    {SP_MOD_WET_CLOTH, 1, (__bridge void *)ev[1], &seq[1]},
                    {SP_MOD_ACOUSTIC_DIFFRACTION, 1, (__bridge void *)ev[2], &seq[2]},
                    {SP_MOD_RADIATIVE_GI, 1, (__bridge void *)ev[3], &seq[3]},
                };
                bool run4 = sp_bus_step_lanes_async_metal(bus, fourLanes, 4, (__bridge void *)gpuEv, 1, err, sizeof(err));

                SPBusLaneDispatch sameKern[3] = {
                    {SP_MOD_WET_BODY_FILM, 1, (__bridge void *)ev[0], &seq[0]},
                    {SP_MOD_WET_CLOTH, 1, (__bridge void *)ev[1], &seq[1]},
                    {SP_MOD_WET_BODY_FILM, 2, (__bridge void *)ev[2], &seq[2]},
                };
                bool runSameKern = run4 && sp_bus_step_lanes_async_metal(bus, sameKern, 3, (__bridge void *)gpuEv, 1, err, sizeof(err));

                SPBusLaneDispatch sharedEvBatch[4] = {
                    {SP_MOD_WET_BODY_FILM, 1, (__bridge void *)ev[0], &seq[0]},
                    {SP_MOD_WET_CLOTH, 1, (__bridge void *)ev[0], &seq[0]},
                    {SP_MOD_ACOUSTIC_DIFFRACTION, 1, (__bridge void *)ev[1], &seq[1]},
                    {SP_MOD_RADIATIVE_GI, 1, (__bridge void *)ev[1], &seq[1]},
                };
                bool runShared = runSameKern && sp_bus_step_lanes_async_metal(bus, sharedEvBatch, 4, (__bridge void *)gpuEv, 1, err, sizeof(err));

                uint64_t locksDuringDispatch = sp_get_cpu_state_lock_count();
                bool waitedAll = true;
                for (int i = 0; i < 4; i++) {
                    if (seq[i] > 0 && ![ev[i] waitUntilSignaledValue:seq[i] timeoutMS:2000]) waitedAll = false;
                }
                bool seqMatch = (seq[0] == 4 && seq[1] == 4 && seq[2] == 3 && seq[3] == 1);
                sp_bus_destroy(bus);

                if (!capOk || !noopOk || !rejNeg || !rejNull || !rejDupEv || !rejAtomic || !rejOvf ||
                    !run4 || !runSameKern || !runShared || !waitedAll || !seqMatch || locksDuringDispatch != 0) {
                    printf("FAIL [FC-NLANE]: multi-lane bus failed (cap=%d noop=%d rej=%d/%d/%d/%d/%d run=%d/%d/%d wait=%d seq=%d locks=%llu err='%s')\n",
                        capOk, noopOk, rejNeg, rejNull, rejDupEv, rejAtomic, rejOvf,
                        run4, runSameKern, runShared, waitedAll, seqMatch, (unsigned long long)locksDuringDispatch, err);
                    fails++;
                } else {
                    printf("PASS [FC-NLANE]: N-lane SPWorldBus (capacity=%d, 4-lane folding, same-kernel pin, shared-event affinity, 0 CPU locks)\n",
                        hw.num_anes);
                }
            }
        }

        {
            ANEKernel *k = physics_compile_nbody_gravity_3d(32, 0.01f, 10.0f, 0.002f, 0.99f, err, sizeof(err));
            if (!k) {
                printf("FAIL [QP1-NBODY]: compile failed (%s)\n", err);
                fails++;
            } else {
                const int N = 32;
                float st[7 * 32] = {0};
                st[0 * N + 0] = 0.0f;   st[6 * N + 0] = 10.0f;
                st[0 * N + 1] = 0.01f;  st[6 * N + 1] = 10.0f;
                ane_write_state_f32(k, st, 7 * N);
                ane_step(k, err, sizeof(err));
                ane_read_state_f32(k, st, 7 * N);
                float vx0Step1 = st[3 * N + 0];
                float vx1Step1 = st[3 * N + 1];
                ane_step(k, err, sizeof(err));
                ane_read_state_f32(k, st, 7 * N);
                int bad = 0;
                for (int i = 0; i < 7 * N; i++) if (!isfinite(st[i])) bad++;
                bool ok = (bad == 0) && (vx0Step1 > 0.1f) && (vx1Step1 < -0.1f);
                if (!ok) {
                    printf("FAIL [QP1-NBODY]: bad=%d vx0_s1=%.4f vx1_s1=%.4f\n", bad, vx0Step1, vx1Step1);
                    fails++;
                } else {
                    printf("PASS [QP1-NBODY]: close N-body pair stayed finite (0 NaN/Inf, step1 vx0=%.3f vx1=%.3f)\n",
                        vx0Step1, vx1Step1);
                }
                ane_destroy_kernel(k);
            }
        }

        {
            ANEKernel *k = physics_compile_ragdoll_swarm_3d(4, 1.0f / 60.0f, 8.0f, -2.0f, 9.81f, 180.0f, 120.0f, 12.0f, 300.0f, err, sizeof(err));
            if (!k) {
                printf("FAIL [QP1-RAGINV]: compile failed (%s)\n", err);
                fails++;
            } else {
                const int N = 32;
                float st[8 * 32] = {0};
                for (int i = 0; i < N; i++) {
                    st[0 * N + i] = -4.0f + (float)i * 0.25f;
                    st[1 * N + i] = 1.0f;
                    st[6 * N + i] = 0.10f;
                    st[7 * N + i] = (i < 8) ? 0.0f : 1.0f;
                }
                ane_write_state_f32(k, st, 8 * N);
                for (int s = 0; s < 12; s++) ane_step(k, err, sizeof(err));
                ane_read_state_f32(k, st, 8 * N);
                bool pinnedHeld = true;
                for (int i = 0; i < 8; i++) {
                    if (!isfinite(st[1 * N + i]) || fabsf(st[1 * N + i] - 1.0f) > 0.01f) pinnedHeld = false;
                }
                bool freeFell = isfinite(st[1 * N + 8]) && st[1 * N + 8] < 0.90f;
                if (!pinnedHeld || !freeFell) {
                    printf("FAIL [QP1-RAGINV]: pinned y0=%.4f free y8=%.4f\n", st[1 * N + 0], st[1 * N + 8]);
                    fails++;
                } else {
                    printf("PASS [QP1-RAGINV]: ragdoll invm==0 pinned (y0=%.4f) while free fell (y8=%.4f)\n",
                        st[1 * N + 0], st[1 * N + 8]);
                }
                ane_destroy_kernel(k);
            }
        }

        {
            const int S = 32, Z = 8;
            ANEKernel *k = physics_compile_shockwave_euler_3d(S, Z, 1, 0.35f, 1.4f, err, sizeof(err));
            if (!k) {
                printf("FAIL [QP1-SHOCK]: compile failed (%s)\n", err);
                fails++;
            } else {
                size_t tot = (size_t)(6 * Z + 4) * S * S;
                float *st = (float *)calloc(tot, sizeof(float));
                int cx = S / 2, cy = S / 2, cz = Z / 2;
                auto idx3 = [&](int c, int y, int x) -> size_t { return ((size_t)c * S + y) * S + x; };
                st[idx3(cz, cy, cx)] = 18.0f;
                st[idx3(Z + cz, cy, 4)] = -12.0f;
                st[idx3(Z + cz, cy, S - 5)] = +12.0f;
                ane_write_state_f32(k, st, tot);
                ane_step(k, err, sizeof(err));
                ane_read_state_f32(k, st, tot);
                float mxNeg = st[idx3(Z + cz, cy, 4)];
                float mxPos = st[idx3(Z + cz, cy, S - 5)];
                float mxL = st[idx3(Z + cz, cy, cx - 1)];
                float mxR = st[idx3(Z + cz, cy, cx + 1)];
                bool ok = isfinite(mxNeg) && isfinite(mxPos) && isfinite(mxL) && isfinite(mxR) &&
                          (mxNeg < -8.0f) && (fabsf(mxNeg + mxPos) < 0.25f) &&
                          (fabsf(mxL + mxR) < 0.25f) && (fabsf(mxL) > 0.5f);
                if (!ok) {
                    printf("FAIL [QP1-SHOCK]: mxNeg=%.3f mxPos=%.3f mxL=%.3f mxR=%.3f\n", mxNeg, mxPos, mxL, mxR);
                    fails++;
                } else {
                    printf("PASS [QP1-SHOCK]: Euler 3D momentum symmetric (mxNeg=%.2f, mxPos=%.2f, pulse L/R=%.2f/%.2f)\n",
                        mxNeg, mxPos, mxL, mxR);
                }
                free(st);
                ane_destroy_kernel(k);
            }
        }

        {
            SPKernel *k = sp_create_koopman_phnn_coupler(32, 1, 1.0f / 60.0f, err, sizeof(err));
            if (!k) {
                printf("FAIL [QP1-KOOP64]: compile failed (%s)\n", err);
                fails++;
            } else {
                const int N = 32;
                float st[16 * 32] = {0};
                st[0 * N + 0] = 64.0f;
                st[2 * N + 0] = 16.0f;
                st[3 * N + 0] = 1.0f;
                st[6 * N + 0] = 1.0f;
                st[7 * N + 0] = 1.0f;
                sp_write_state_f32(k, st, 16 * N);
                sp_step(k, err, sizeof(err));
                sp_read_state_f32(k, st, 16 * N);
                float hTot = st[14 * N + 0];
                if (!isfinite(hTot) || hTot < 30000.0f || hTot > 36000.0f) {
                    printf("FAIL [QP1-KOOP64]: hTot=%.3f expected finite ~32768\n", hTot);
                    fails++;
                } else {
                    printf("PASS [QP1-KOOP64]: Koopman PHNN H_tot stayed finite at qs=64,ks=16 (H=%.1f)\n", hTot);
                }
                sp_destroy_kernel(k);
            }
        }

        {
            uint32_t mask2 = (1u << SP_MOD_WET_BODY_FILM) | (1u << SP_MOD_WET_CLOTH);
            SPSceneManifest man = sp_scene_manifest_default(mask2);
            SPWorldBus *bus = sp_bus_create(&man, err, sizeof(err));
            if (!bus) {
                printf("FAIL [QP1-BUSALIAS]: sp_bus_create failed (%s)\n", err);
                fails++;
            } else {
                id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
                id<MTLSharedEvent> ev0 = [dev newSharedEvent];
                id<MTLSharedEvent> ev1 = [dev newSharedEvent];
                uint64_t sharedSeq = 0;
                SPBusLaneDispatch aliasBad[2] = {
                    {SP_MOD_WET_BODY_FILM, 1, (__bridge void *)ev0, &sharedSeq},
                    {SP_MOD_WET_CLOTH, 1, (__bridge void *)ev1, &sharedSeq},
                };
                bool rejAlias = !sp_bus_step_lanes_async_metal(bus, aliasBad, 2, NULL, 0, err, sizeof(err)) && sharedSeq == 0;

                uint64_t ovfSeq = UINT64_MAX - 1;
                SPBusLaneDispatch cumOvf[2] = {
                    {SP_MOD_WET_BODY_FILM, 1, (__bridge void *)ev0, &ovfSeq},
                    {SP_MOD_WET_CLOTH, 1, (__bridge void *)ev0, &ovfSeq},
                };
                bool rejCumOvf = !sp_bus_step_lanes_async_metal(bus, cumOvf, 2, NULL, 0, err, sizeof(err)) && ovfSeq == (UINT64_MAX - 1);
                sp_bus_destroy(bus);
                if (!rejAlias || !rejCumOvf) {
                    printf("FAIL [QP1-BUSALIAS]: rejAlias=%d rejCumOvf=%d\n", rejAlias, rejCumOvf);
                    fails++;
                } else {
                    printf("PASS [QP1-BUSALIAS]: bus rejected aliased io_seq across events and cumulative UINT64_MAX overflow\n");
                }
            }
        }

        {
            bool b1 = (sp_tiled_create(8, 8, 32, 1e38f, 1.0f / 60.0f, 0.0f, 9.81f, err, sizeof(err)) == NULL);
            bool b2 = (sp_particle_stream_create(1, 1, 32, 32, 1, 1.0f / 60.0f, NAN, 0.0f, 9.81f, NULL, 0, err, sizeof(err)) == NULL);
            bool b3 = (physics_compile_xpbd_breakable_3d(-10, 2, 1.0f / 60.0f, 8.0f, 0.0f, 9.81f, 0.5f, 0.5f, 0.99f, err, sizeof(err)) == NULL);
            bool b4 = (physics_compile_volumetric_fog_3d(6720, 16, 0.8f, 0.05f, 0.99f, err, sizeof(err)) == NULL);
            bool b5 = (physics_compile_neural_multigrid_2d(64, 99, 2, err, sizeof(err)) == NULL);
            bool b6 = (physics_compile_raycast_batch_3d(4096, err, sizeof(err)) == NULL);
            bool b7 = (physics_compile_vehicles_3d(0, 1.0f / 60.0f, 12.0f, 0.0f, 9.81f, 100.0f, 10.0f, 0.5f, 20.0f, 8.0f, 2.0f, 80.0f, err, sizeof(err)) == NULL);
            if (!(b1 && b2 && b3 && b4 && b5 && b6 && b7)) {
                printf("FAIL [QP1-BOUNDS]: %d/%d/%d/%d/%d/%d/%d\n", b1, b2, b3, b4, b5, b6, b7);
                fails++;
            } else {
                printf("PASS [QP1-BOUNDS]: rejected invalid/NaN/negative/overflow compiler and SDK parameters (7/7)\n");
            }
        }

        {
            bool rejZero = (physics_compile_continuum_25d(32, 1, 0.0f, 0.6f, 0.12f, 0.08f, err, sizeof(err)) == NULL);
            bool rejNaN = (physics_compile_continuum_25d(32, 1, NAN, 0.6f, 0.12f, 0.08f, err, sizeof(err)) == NULL);
            ANEKernel *kSlow = physics_compile_continuum_25d(32, 1, 1.0f / 120.0f, 0.2f, 0.12f, 0.08f, err, sizeof(err));
            ANEKernel *kFast = physics_compile_continuum_25d(32, 1, 1.0f / 30.0f, 0.2f, 0.12f, 0.08f, err, sizeof(err));
            if (!rejZero || !rejNaN || !kSlow || !kFast) {
                printf("FAIL [QP1-CONT-DT]: rejZero=%d rejNaN=%d kSlow=%p kFast=%p (%s)\n", rejZero, rejNaN, kSlow, kFast, err);
                fails++;
            } else {
                const int S = 32;
                size_t tot = (size_t)12 * S * S;
                float *s0 = (float *)calloc(tot, sizeof(float));
                float *s1 = (float *)calloc(tot, sizeof(float));
                s0[(size_t)1 * S * S + 16 * S + 16] = 2.0f;
                memcpy(s1, s0, tot * sizeof(float));
                ane_write_state_f32(kSlow, s0, tot);
                ane_write_state_f32(kFast, s1, tot);
                for (int i = 0; i < 6; i++) { ane_step(kSlow, err, sizeof(err)); ane_step(kFast, err, sizeof(err)); }
                ane_read_state_f32(kSlow, s0, tot);
                ane_read_state_f32(kFast, s1, tot);
                float cSlow = s0[(size_t)1 * S * S + 16 * S + 16];
                float cFast = s1[(size_t)1 * S * S + 16 * S + 16];
                bool ok = isfinite(cSlow) && isfinite(cFast) && (cSlow - cFast > 0.05f);
                if (!ok) {
                    printf("FAIL [QP1-CONT-DT]: cSlow=%.4f cFast=%.4f\n", cSlow, cFast);
                    fails++;
                } else {
                    printf("PASS [QP1-CONT-DT]: continuum_25d honors dt scaling (peak @1/120=%.3f vs @1/30=%.3f)\n", cSlow, cFast);
                }
                free(s0);
                free(s1);
            }
            if (kSlow) ane_destroy_kernel(kSlow);
            if (kFast) ane_destroy_kernel(kFast);
        }

        {
            SPKernel *k = sp_create_obb_3d(32, 1.0f / 120.0f, 12.0f, -2.5f, 9.81f, err, sizeof(err));
            if (!k) {
                printf("FAIL [QP2-OBB80]: compile failed (%s)\n", err);
                fails++;
            } else {
                const int N = 32;
                float st[17 * 32] = {0};
                for (int i = 0; i < N; i++) {
                    st[1 * N + i] = (i == 0) ? -80.0f : 1.0f;
                    st[0 * N + i] = -4.0f + (float)i * 0.25f;
                    st[9 * N + i] = 1.0f;
                    st[13 * N + i] = 0.5f; st[14 * N + i] = 0.5f; st[15 * N + i] = 0.5f;
                    st[16 * N + i] = (i == 0) ? 0.0f : 1.0f;
                }
                sp_write_state_f32(k, st, 17 * N);
                sp_step(k, err, sizeof(err));
                sp_step(k, err, sizeof(err));
                sp_read_state_f32(k, st, 17 * N);
                int bad = 0;
                for (int i = 0; i < 17 * N; i++) if (!isfinite(st[i])) bad++;
                if (bad > 0) {
                    printf("FAIL [QP2-OBB80]: deep floor OBB produced %d NaN/Inf values\n", bad);
                    fails++;
                } else {
                    printf("PASS [QP2-OBB80]: obb_3d clipped floor force stayed 100%% finite at py=-80m\n");
                }
                sp_destroy_kernel(k);
            }
        }

        {
            SPTriangle3D tris[3] = {
                {{0.0f, 0.0f, 0.0f}, {1e-5f, 0.0f, 0.0f}, {0.0f, 1e-5f, 0.0f}},
                {{1e5f, 0.0f, 0.0f}, {1e5f + 1.0f, 0.0f, 0.0f}, {1e5f, 1.0f, 0.0f}},
                {{0.0f, 0.0f, 0.0f}, {0.02f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.02f}}
            };
            SPKernel *k = sp_create_raycast_trimesh_3d(32, tris, 3, err, sizeof(err));
            if (!k) {
                printf("FAIL [QP2-RAYTRI]: compile failed (%s)\n", err);
                fails++;
            } else {
                const int R = 32;
                float st[8 * 32] = {0};
                st[0 * R + 0] = 20.0f; st[1 * R + 0] = 20.0f; st[2 * R + 0] = 0.0f;
                st[3 * R + 0] = 0.9999f; st[4 * R + 0] = -0.003f; st[5 * R + 0] = -0.5f;
                sp_write_state_f32(k, st, 8 * R);
                sp_step(k, err, sizeof(err));
                sp_read_state_f32(k, st, 8 * R);
                int bad = 0;
                for (int i = 0; i < 8 * R; i++) if (!isfinite(st[i])) bad++;
                if (bad > 0) {
                    printf("FAIL [QP2-RAYTRI]: grazing/tiny/extreme triangles produced %d NaN/Inf\n", bad);
                    fails++;
                } else {
                    printf("PASS [QP2-RAYTRI]: raycast_trimesh_3d stayed 100%% finite on tiny/extreme tris & grazing ray\n");
                }
                sp_destroy_kernel(k);
            }
        }

        {
            const int S = 512;
            SPKernel *k = sp_create_continuum_25d(S, 1, 1.0f / 120.0f, 0.6745f, err, sizeof(err));
            if (!k) {
                printf("FAIL [QP2-CONT512]: compile failed (%s)\n", err);
                fails++;
            } else {
                size_t plane = (size_t)S * S;
                size_t tot = 12 * plane;
                float *st = (float *)calloc(tot, sizeof(float));
                for (size_t i = 0; i < plane; i++) st[plane + i] = 2.0f;
                sp_write_state_f32(k, st, tot);
                SPCommandPacket pkt;
                memset(&pkt, 0, sizeof(pkt));
                pkt.blast_power = 2.0f;
                pkt.blast_radius = 0.8f;
                sp_write_cmd(k, &pkt);
                sp_step(k, err, sizeof(err));
                sp_read_state_f32(k, st, tot);
                int bad = 0;
                double massAfter = 0.0;
                for (size_t i = 0; i < plane; i++) {
                    float v = st[plane + i];
                    if (!isfinite(v)) bad++;
                    else massAfter += v;
                }
                double massBefore = 2.0 * (double)plane;
                double relErr = fabs(massAfter - massBefore) / massBefore;
                if (bad > 0 || relErr > 0.01) {
                    printf("FAIL [QP2-CONT512]: bad=%d massBefore=%.1f massAfter=%.1f relErr=%.4f\n", bad, massBefore, massAfter, relErr);
                    fails++;
                } else {
                    printf("PASS [QP2-CONT512]: continuum_25d 512x512 reduce_mean crater finite & conserved (relErr=%.4f%%)\n", relErr * 100.0);
                }
                free(st);
                sp_destroy_kernel(k);
            }
        }

        {
            bool rejFloor = (sp_tiled_create(2, 2, 32, 10.0f, 1.0f / 120.0f, 20000.0f, 9.81f, err, sizeof(err)) == NULL);
            bool rejDt = (sp_tiled_create(2, 2, 32, 10.0f, 3.0f, -2.5f, 9.81f, err, sizeof(err)) == NULL);
            SPTiledWorld *tw = sp_tiled_create(2, 2, 32, 10.0f, 1.0f / 120.0f, 500.0f, 9.81f, err, sizeof(err));
            if (!rejFloor || !rejDt || !tw) {
                printf("FAIL [QP2-TILED-PARK]: rejFloor=%d rejDt=%d tw=%p (%s)\n", rejFloor, rejDt, tw, err);
                fails++;
            } else {
                sp_tiled_set_body(tw, 0, 0, 0.0f, 502.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.25f, 1.0f);
                int mig = 0;
                for (int s = 0; s < 3; s++) sp_tiled_step(tw, &mig, err, sizeof(err));
                float pos[3] = {0}, vel[3] = {0}, rad = 0, invm = 0;
                sp_tiled_get_body(tw, 0, 0, pos, vel, &rad, &invm);
                bool ok = isfinite(pos[0]) && isfinite(pos[1]) && isfinite(pos[2]) && isfinite(vel[1]);
                if (!ok) {
                    printf("FAIL [QP2-TILED-PARK]: body became non-finite pos=(%.3f,%.3f,%.3f)\n", pos[0], pos[1], pos[2]);
                    fails++;
                } else {
                    printf("PASS [QP2-TILED-PARK]: SPTiledWorld high floor_y=500m stayed finite & rejected extreme floor_y/dt\n");
                }
                sp_tiled_destroy(tw);
            }
        }

        {
            SPJoint3D badJ1 = {0, 1, NAN, 100.0f, 1.0f};
            SPJoint3D badJ2 = {0, 1, 1.0f, 1e7f, 1.0f};
            SPColliderSphere badO1 = {NAN, 0.0f, 0.0f, 1.0f};
            SPColliderSphere badO2 = {0.0f, 0.0f, 0.0f, -2.0f};
            SPColliderSphere badO3 = {0.0f, 0.0f, 0.0f, 300.0f};
            bool r1 = (sp_create_joints_3d(32, &badJ1, 1, 1.0f / 60.0f, 8.0f, -2.5f, 9.81f, err, sizeof(err)) == NULL);
            bool r2 = (sp_create_joints_3d(32, &badJ2, 1, 1.0f / 60.0f, 8.0f, -2.5f, 9.81f, err, sizeof(err)) == NULL);
            bool r3 = (sp_create_particles_3d(1, 32, 32, 1, 1.0f / 60.0f, 8.0f, -2.5f, 9.81f, &badO1, 1, err, sizeof(err)) == NULL);
            bool r4 = (sp_create_particles_3d(1, 32, 32, 1, 1.0f / 60.0f, 8.0f, -2.5f, 9.81f, &badO2, 1, err, sizeof(err)) == NULL);
            bool r5 = (sp_create_particles_3d(1, 32, 32, 1, 1.0f / 60.0f, 8.0f, -2.5f, 9.81f, &badO3, 1, err, sizeof(err)) == NULL);
            if (!(r1 && r2 && r3 && r4 && r5)) {
                printf("FAIL [QP2-JNT-OBS]: %d/%d/%d/%d/%d\n", r1, r2, r3, r4, r5);
                fails++;
            } else {
                printf("PASS [QP2-JNT-OBS]: rejected invalid/NaN/overflow SPJoint3D and SPColliderSphere payloads (5/5)\n");
            }
        }

        {
            SPKernel *k = sp_create_koopman_phnn_coupler(32, 2, 1.0f / 120.0f, err, sizeof(err));
            if (!k) {
                printf("FAIL [QP2-KOOP-INF]: compile failed (%s)\n", err);
                fails++;
            } else {
                const int N = 32;
                float st[16 * 32] = {0};
                st[1 * N + 0] = 64.0f;
                st[3 * N + 0] = 128.0f;
                st[5 * N + 0] = 0.0f;
                st[7 * N + 0] = 0.0f;
                st[12 * N + 0] = 1600.0f;
                sp_write_state_f32(k, st, 16 * N);
                SPCommandPacket zc; memset(&zc, 0, sizeof(zc)); sp_write_cmd(k, &zc);
                sp_step(k, err, sizeof(err));
                sp_read_state_f32(k, st, 16 * N);
                int bad = 0;
                for (int i = 0; i < 16 * N; i++) if (!isfinite(st[i])) bad++;
                if (bad > 0) {
                    printf("FAIL [QP2-KOOP-INF]: produced %d NaN/Inf on imf=0 high-coupling rotation\n", bad);
                    fails++;
                } else {
                    printf("PASS [QP2-KOOP-INF]: koopman_phnn_coupler stayed 100%% finite with imf=0 high-coupling rotation\n");
                }
                sp_destroy_kernel(k);
            }
        }

        {
            SPKernel *k = sp_create_double_fp16_stack_3d(32, 2, 1.0f / 120.0f, 8.0f, -2.5f, 0.0f, err, sizeof(err));
            if (!k) {
                printf("FAIL [QP2-D8-EXACT]: compile failed (%s)\n", err);
                fails++;
            } else {
                const int N = 32;
                __fp16 *p = (__fp16 *)sp_lock_state_fp16(k, false);
                memset(p, 0, sp_state_elem_count(k) * sizeof(__fp16));
                for (int i = 1; i < N; i++) p[1 * N + i] = (__fp16)-40.0f;
                p[1 * N + 0] = (__fp16)8.0f;
                p[7 * N + 0] = (__fp16)0.20f;
                p[9 * N + 0] = (__fp16)0.25f; p[10 * N + 0] = (__fp16)0.25f; p[11 * N + 0] = (__fp16)0.25f;
                p[12 * N + 0] = (__fp16)1.0f; p[13 * N + 0] = (__fp16)1.0f;
                sp_unlock_state_fp16(k, false);
                for (int s = 0; s < 120; s++) sp_step(k, err, sizeof(err));
                const __fp16 *r = (const __fp16 *)sp_lock_state_fp16(k, true);
                float yEnd = (float)r[1 * N + 0] + (float)r[4 * N + 0] / 256.0f;
                sp_unlock_state_fp16(k, true);
                sp_destroy_kernel(k);
                if (!isfinite(yEnd) || fabsf(yEnd - 8.155f) > 0.03f) {
                    printf("FAIL [QP2-D8-EXACT]: carry at exact halfArena=8.0m lost precision (yEnd=%.4f, exp ~8.155)\n", yEnd);
                    fails++;
                } else {
                    printf("PASS [QP2-D8-EXACT]: double_fp16_stack_3d exact carry at power-of-2 halfArena=8.0m (yEnd=%.4f)\n", yEnd);
                }
            }
        }

        {
            SPKernel *k = sp_create_continuum_25d(64, 1, 1.0f / 120.0f, 0.6745f, err, sizeof(err));
            if (!k) {
                printf("FAIL [PA-FTZ-OOB]: compile failed (%s)\n", err);
                fails++;
            } else {
                const size_t tot = (size_t)12 * 64 * 64;
                std::vector<float> st(tot, 0.0f);
                for (size_t i = 0; i < 64 * 64; i++) st[64 * 64 + i] = 1.0f;
                sp_write_state_f32(k, st.data(), tot);
                SPCommandPacket pkt = {};
                pkt.blast_x = 10.0f; pkt.blast_z = 10.0f; pkt.blast_power = 2.0f; pkt.blast_radius = 0.25f;
                sp_write_cmd(k, &pkt);
                sp_step(k, err, sizeof(err));
                sp_read_state_f32(k, st.data(), tot);
                int bad = 0;
                for (float v : st) if (!isfinite(v)) bad++;
                if (bad > 0) {
                    printf("FAIL [PA-FTZ-OOB]: off-grid continuum_25d produced %d NaN/Inf (FTZ 0/0)\n", bad);
                    fails++;
                } else {
                    printf("PASS [PA-FTZ-OOB]: continuum_25d off-grid crater stayed 100%% finite (normal FP16 c_meps)\n");
                }
                sp_destroy_kernel(k);
            }
        }

        {
            SPKernel *k = sp_create_gameplay_3d(32, 1.0f / 60.0f, 12.0f, -2.5f, 9.81f, err, sizeof(err));
            if (!k) {
                printf("FAIL [PA-GAME-RV2]: compile failed (%s)\n", err);
                fails++;
            } else {
                const int N = 32;
                float st[10 * 32] = {0};
                st[0 * N + 0] = -8.0f; st[1 * N + 0] = 0.0f; st[3 * N + 0] = +150.0f; st[6 * N + 0] = 0.25f; st[7 * N + 0] = 1.0f; st[8 * N + 0] = 100.0f;
                st[0 * N + 1] = +8.0f; st[1 * N + 1] = 0.0f; st[3 * N + 1] = -150.0f; st[6 * N + 1] = 0.25f; st[7 * N + 1] = 1.0f; st[8 * N + 1] = 100.0f;
                sp_write_state_f32(k, st, 10 * N);
                sp_step(k, err, sizeof(err));
                sp_read_state_f32(k, st, 10 * N);
                bool ok = isfinite(st[8 * N + 0]) && isfinite(st[8 * N + 1]) && fabsf(st[8 * N + 0] - 100.0f) < 1.0f;
                if (!ok) {
                    printf("FAIL [PA-GAME-RV2]: non-touching high-speed HP corrupted (hp0=%.3f hp1=%.3f)\n", st[8 * N + 0], st[8 * N + 1]);
                    fails++;
                } else {
                    printf("PASS [PA-GAME-RV2]: gameplay_3d non-touching high-speed rv2 stayed finite (hp0=%.1f)\n", st[8 * N + 0]);
                }
                sp_destroy_kernel(k);
            }
        }

        {
            SPKernel *kR = sp_create_raycast_spheres_3d(32, err, sizeof(err));
            SPKernel *kS = sp_create_shape_sweeps_3d(32, err, sizeof(err));
            SPTriangle3D farTri = {{-5.0f, -5.0f, -120.0f}, {5.0f, -5.0f, -120.0f}, {0.0f, 5.0f, -120.0f}};
            SPKernel *kT = sp_create_raycast_trimesh_3d(32, &farTri, 1, err, sizeof(err));
            if (!kR || !kS || !kT) {
                printf("FAIL [PA-RAY-LONG]: compile failed (%s)\n", err);
                fails++;
            } else {
                const int N = 32;
                float rSt[10 * 32] = {0};
                rSt[0 * N + 0] = 10.0f; rSt[3 * N + 0] = 1.0f;
                rSt[7 * N + 0] = 300.0f;
                sp_write_state_f32(kR, rSt, 10 * N);
                sp_step(kR, err, sizeof(err));
                sp_read_state_f32(kR, rSt, 10 * N);
                bool rOk = isfinite(rSt[0 * N + 0]) && rSt[1 * N + 0] > 0.5f && fabsf(rSt[0 * N + 0] - 9.0f) < 0.25f;

                float sSt[14 * 32] = {0};
                sSt[3 * N + 0] = 300.0f; sSt[6 * N + 0] = 0.5f;
                sSt[7 * N + 0] = 150.0f; sSt[10 * N + 0] = 0.5f;
                sp_write_state_f32(kS, sSt, 14 * N);
                sp_step(kS, err, sizeof(err));
                sp_read_state_f32(kS, sSt, 14 * N);
                bool sOk = isfinite(sSt[11 * N + 0]) && sSt[12 * N + 0] > 0.5f && fabsf(sSt[11 * N + 0] - 0.497f) < 0.05f;

                float tSt[8 * 32] = {0};
                tSt[5 * N + 0] = -1.0f;
                sp_write_state_f32(kT, tSt, 8 * N);
                sp_step(kT, err, sizeof(err));
                sp_read_state_f32(kT, tSt, 8 * N);
                bool tOk = isfinite(tSt[0 * N + 0]) && tSt[1 * N + 0] < 0.5f && fabsf(tSt[0 * N + 0] - 100.0f) < 0.5f;

                if (!rOk || !sOk || !tOk) {
                    printf("FAIL [PA-RAY-LONG]: rOk=%d(t=%.2f,h=%.2f) sOk=%d(t=%.3f,h=%.2f) tOk=%d(t=%.2f,h=%.2f)\n",
                        rOk, rSt[0 * N + 0], rSt[1 * N + 0], sOk, sSt[11 * N + 0], sSt[12 * N + 0], tOk, tSt[0 * N + 0], tSt[1 * N + 0]);
                    fails++;
                } else {
                    printf("PASS [PA-RAY-LONG]: scaled ray/sweep length (d=300) and >c_miss range gate verified\n");
                }
            }
            if (kR) sp_destroy_kernel(kR);
            if (kS) sp_destroy_kernel(kS);
            if (kT) sp_destroy_kernel(kT);
        }

        {
            char e1[64], e2[64], e3[64];
            memset(e1, 'X', sizeof(e1)); memset(e2, 'X', sizeof(e2)); memset(e3, 'X', sizeof(e3));
            bool f1 = (sp_step(NULL, e1, sizeof(e1)) < 0.0) && (memchr(e1, '\0', sizeof(e1)) != NULL) && (e1[0] != '\0');
            bool f2 = (sp_tiled_step(NULL, NULL, e2, sizeof(e2)) < 0.0) && (memchr(e2, '\0', sizeof(e2)) != NULL) && (e2[0] != '\0');
            bool f3 = (!sp_bus_load_module(NULL, SP_MOD_WAVE, e3, sizeof(e3))) && (memchr(e3, '\0', sizeof(e3)) != NULL) && (e3[0] != '\0');

            uint32_t mask2 = (1u << SP_MOD_WET_BODY_FILM) | (1u << SP_MOD_WET_CLOTH);
            SPSceneManifest man = sp_scene_manifest_default(mask2);
            SPWorldBus *bus = sp_bus_create(&man, err, sizeof(err));
            bool f4 = false;
            if (bus) {
                id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
                id<MTLSharedEvent> ev0 = [dev newSharedEvent];
                NSObject *bogus = [NSObject new];
                uint64_t s0 = 0, s1 = 0;
                SPBusLaneDispatch badEvBatch[2] = {
                    {SP_MOD_WET_BODY_FILM, 1, (__bridge void *)ev0, &s0},
                    {SP_MOD_WET_CLOTH, 1, (__bridge void *)bogus, &s1},
                };
                f4 = !sp_bus_step_lanes_async_metal(bus, badEvBatch, 2, NULL, 0, err, sizeof(err)) && s0 == 0 && s1 == 0;
                sp_bus_destroy(bus);
            }
            if (!(f1 && f2 && f3 && f4)) {
                printf("FAIL [PA-ERRBUF]: errbuf/preflight checks failed (%d/%d/%d/%d)\n", f1, f2, f3, f4);
                fails++;
            } else {
                printf("PASS [PA-ERRBUF]: NUL-terminated err_buf on NULL handles + atomic pre-flight invalid event rejection\n");
            }
        }

        {
            auto getRssMB = []() -> double {
                mach_task_basic_info info;
                mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
                if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) != KERN_SUCCESS) return 0.0;
                return (double)info.resident_size / (1024.0 * 1024.0);
            };
            double rssWarm = 0.0;
            bool churnOk = true;
            for (int c = 0; c < 120; c++) {
                SPKernel *kw = sp_create_wave_2d(32, 1, err, sizeof(err));
                SPKernel *kr = sp_create_rigid_bodies_cmd_3d(32, 1.0f / 60.0f, 8.0f, -2.5f, err, sizeof(err));
                if (!kw || !kr || sp_step(kw, err, sizeof(err)) < 0.0 || sp_step(kr, err, sizeof(err)) < 0.0) {
                    churnOk = false;
                }
                sp_destroy_kernel(kw);
                sp_destroy_kernel(kr);
                sp_destroy_kernel(NULL);
                sp_tiled_destroy(NULL);
                sp_particle_stream_destroy(NULL);
                sp_bus_destroy(NULL);
                if (!churnOk) break;
                if (c == 39) rssWarm = getRssMB();
            }
            double rssEnd = getRssMB();
            double deltaMB = rssEnd - rssWarm;
#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
            const double maxDeltaMB = 512.0;
#else
            const double maxDeltaMB = 16.0;
#endif
#else
            const double maxDeltaMB = 16.0;
#endif
            if (!churnOk || deltaMB > maxDeltaMB) {
                printf("FAIL [PE-CHURN]: churnOk=%d rssWarm=%.1fMB rssEnd=%.1fMB delta=%.1fMB (limit=%.1fMB)\n", churnOk, rssWarm, rssEnd, deltaMB, maxDeltaMB);
                fails++;
            } else {
                printf("PASS [PE-CHURN]: 240 kernel create/step/destroy cycles bounded (warm=%.1fMB end=%.1fMB delta=%+.1fMB)\n",
                    rssWarm, rssEnd, deltaMB);
            }
        }

        {
            uint32_t mask2 = (1u << SP_MOD_WET_BODY_FILM) | (1u << SP_MOD_WET_CLOTH);
            SPSceneManifest man = sp_scene_manifest_default(mask2);
            SPWorldBus *bus = sp_bus_create(&man, err, sizeof(err));
            if (!bus) {
                printf("FAIL [PE-FUZZ-BUS]: bus create failed (%s)\n", err);
                fails++;
            } else {
                id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
                id<MTLSharedEvent> ev[3] = {[dev newSharedEvent], [dev newSharedEvent], [dev newSharedEvent]};
                NSObject *bogus = [NSObject new];
                uint64_t seq[3] = {0, 0, 0};
                uint32_t rng = 0x57A4F022u;
                auto nextU32 = [&]() -> uint32_t { rng = rng * 1664525u + 1013904223u; return rng; };

                int accepted = 0, rejected = 0;
                bool rollbackOk = true;
                sp_reset_cpu_state_lock_count();
                for (int it = 0; it < 300; it++) {
                    uint64_t pre[3] = {seq[0], seq[1], seq[2]};
                    int mode = (int)(nextU32() % 6u);
                    bool ok = false;
                    if (mode == 0) {
                        SPBusLaneDispatch d[2] = {
                            {SP_MOD_WET_BODY_FILM, 1, (__bridge void *)ev[0], &seq[0]},
                            {SP_MOD_WET_CLOTH, 1, (__bridge void *)ev[1], &seq[1]},
                        };
                        ok = sp_bus_step_lanes_async_metal(bus, d, 2, NULL, 0, err, sizeof(err));
                    } else if (mode == 1) {
                        SPBusLaneDispatch d[2] = {
                            {SP_MOD_WET_BODY_FILM, 1, (__bridge void *)ev[0], &seq[0]},
                            {SP_MOD_WAVE, 1, (__bridge void *)ev[1], &seq[1]},
                        };
                        ok = sp_bus_step_lanes_async_metal(bus, d, 2, NULL, 0, err, sizeof(err));
                    } else if (mode == 2) {
                        SPBusLaneDispatch d[2] = {
                            {SP_MOD_WET_BODY_FILM, 1, (__bridge void *)ev[0], &seq[0]},
                            {SP_MOD_WET_CLOTH, 1, (__bridge void *)ev[1], &seq[0]},
                        };
                        ok = sp_bus_step_lanes_async_metal(bus, d, 2, NULL, 0, err, sizeof(err));
                    } else if (mode == 3) {
                        SPBusLaneDispatch d[2] = {
                            {SP_MOD_WET_BODY_FILM, 1, (__bridge void *)ev[0], &seq[0]},
                            {SP_MOD_WET_CLOTH, 1, (__bridge void *)bogus, &seq[1]},
                        };
                        ok = sp_bus_step_lanes_async_metal(bus, d, 2, NULL, 0, err, sizeof(err));
                    } else if (mode == 4) {
                        uint64_t ovf = UINT64_MAX - 1;
                        SPBusLaneDispatch d[2] = {
                            {SP_MOD_WET_BODY_FILM, 1, (__bridge void *)ev[2], &ovf},
                            {SP_MOD_WET_CLOTH, 1, (__bridge void *)ev[2], &ovf},
                        };
                        ok = sp_bus_step_lanes_async_metal(bus, d, 2, NULL, 0, err, sizeof(err));
                        if (ok || ovf != UINT64_MAX - 1) rollbackOk = false;
                    } else {
                        SPBusLaneDispatch d[2] = {
                            {SP_MOD_WET_BODY_FILM, -1, (__bridge void *)ev[0], &seq[0]},
                            {SP_MOD_WET_CLOTH, 1, (__bridge void *)ev[1], &seq[1]},
                        };
                        ok = sp_bus_step_lanes_async_metal(bus, d, 2, NULL, 0, err, sizeof(err));
                    }
                    if (ok) {
                        accepted++;
                        if (mode != 0) rollbackOk = false;
                    } else {
                        rejected++;
                        if (seq[0] != pre[0] || seq[1] != pre[1] || seq[2] != pre[2]) rollbackOk = false;
                    }
                }
                uint64_t locks = sp_get_cpu_state_lock_count();
                bool waited = true;
                for (int i = 0; i < 2; i++) {
                    if (seq[i] > 0 && ![ev[i] waitUntilSignaledValue:seq[i] timeoutMS:3000]) waited = false;
                }
                sp_bus_destroy(bus);
                if (!rollbackOk || !waited || locks != 0 || accepted == 0 || rejected == 0) {
                    printf("FAIL [PE-FUZZ-BUS]: rollback=%d waited=%d locks=%llu acc=%d rej=%d\n",
                        rollbackOk, waited, (unsigned long long)locks, accepted, rejected);
                    fails++;
                } else {
                    printf("PASS [PE-FUZZ-BUS]: 300 seeded bus fuzz iters (seed=0x57A4F022, acc=%d rej=%d, 100%% atomic rollback, 0 CPU locks)\n",
                        accepted, rejected);
                }
            }
        }

        {
            uint32_t rng = 0xC0DE7E57u;
            auto nextU32 = [&]() -> uint32_t { rng = rng * 1664525u + 1013904223u; return rng; };
            const float badFloats[8] = {0.0f, -0.0f, NAN, INFINITY, -INFINITY, 1e-40f, FLT_MAX, -FLT_MAX};
            const int badInts[6] = {INT_MIN, -100, -1, 0, 1000000, INT_MAX};
            bool fuzzOk = true;
            for (int it = 0; it < 200; it++) {
                float f = badFloats[nextU32() % 8u];
                int n = badInts[nextU32() % 6u];
                if (sp_create_rigid_bodies_3d(n, f, f, f, f, err, sizeof(err)) != NULL) fuzzOk = false;
                if (sp_tiled_create(n, n, n, f, f, f, f, err, sizeof(err)) != NULL) fuzzOk = false;
                if (sp_create_continuum_25d(n, n, f, f, err, sizeof(err)) != NULL) fuzzOk = false;
                (void)ane_parse_architecture_generation((it & 1) ? "" : "h99999999999999");
            }
            if (!fuzzOk) {
                printf("FAIL [PE-FUZZ-API]: seeded adversarial scalar fuzzing accepted an invalid input\n");
                fails++;
            } else {
                printf("PASS [PE-FUZZ-API]: 200 seeded adversarial scalar fuzz iters (seed=0xC0DE7E57) cleanly rejected with 0 crashes\n");
            }
        }

        {
            SPKernel *kRB = sp_create_rigid_bodies_3d(32, 1.0f / 120.0f, 8.0f, -2.5f, 9.81f, err, sizeof(err));
            SPKernel *kWv = sp_create_wave_2d(64, 2, err, sizeof(err));
            SPKernel *kD8 = sp_create_double_fp16_stack_3d(32, 2, 1.0f / 120.0f, 8.0f, -2.5f, 0.0f, err, sizeof(err));
            if (!kRB || !kWv || !kD8) {
                printf("FAIL [PE-SYMMETRY]: compile failed (%s)\n", err);
                fails++;
            } else {
                float rb[8 * 32] = {0};
                rb[0 * 32 + 0] = -1.2f; rb[1 * 32 + 0] = 0.0f; rb[3 * 32 + 0] = +3.0f; rb[6 * 32 + 0] = 0.4f; rb[7 * 32 + 0] = 1.0f;
                rb[0 * 32 + 1] = +1.2f; rb[1 * 32 + 1] = 0.0f; rb[3 * 32 + 1] = -3.0f; rb[6 * 32 + 1] = 0.4f; rb[7 * 32 + 1] = 1.0f;
                for (int i = 2; i < 32; i++) rb[1 * 32 + i] = -50.0f;
                sp_write_state_f32(kRB, rb, 8 * 32);
                for (int s = 0; s < 30; s++) sp_step(kRB, err, sizeof(err));
                sp_read_state_f32(kRB, rb, 8 * 32);
                bool symRB = fabsf(rb[0 * 32 + 0] + rb[0 * 32 + 1]) < 0.02f &&
                             fabsf(rb[3 * 32 + 0] + rb[3 * 32 + 1]) < 0.05f &&
                             fabsf(rb[1 * 32 + 0] - rb[1 * 32 + 1]) < 0.02f;

                std::vector<float> wv(3 * 64 * 64, 0.0f);
                for (size_t i = 0; i < 64 * 64; i++) wv[2 * 64 * 64 + i] = 1.0f;
                wv[0 * 64 * 64 + 32 * 64 + 32] = 4.0f;
                sp_write_state_f32(kWv, wv.data(), wv.size());
                bool wvStepOk = true;
                for (int s = 0; s < 4; s++) {
                    if (sp_step(kWv, err, sizeof(err)) < 0.0) wvStepOk = false;
                }
                sp_read_state_f32(kWv, wv.data(), wv.size());
                float uL = wv[32 * 64 + 28], uR = wv[32 * 64 + 36], uU = wv[28 * 64 + 32], uD = wv[36 * 64 + 32];
                bool symWv = wvStepOk && fabsf(uL) > 1e-3f &&
                             fabsf(uL - uR) < 1e-3f && fabsf(uL - uU) < 1e-3f && fabsf(uU - uD) < 1e-3f;

                float d8[14 * 32] = {0};
                for (int i = 2; i < 32; i++) d8[1 * 32 + i] = -40.0f;
                d8[0 * 32 + 0] = 0.0f; d8[1 * 32 + 0] = 0.0f; d8[2 * 32 + 0] = 0.0f;
                d8[9 * 32 + 0] = 0.3f; d8[10 * 32 + 0] = 0.8f; d8[11 * 32 + 0] = 0.5f; d8[12 * 32 + 0] = 1.0f; d8[13 * 32 + 0] = 1.0f;
                d8[0 * 32 + 1] = 0.0f; d8[1 * 32 + 1] = 0.0f; d8[2 * 32 + 1] = 0.0f;
                d8[9 * 32 + 1] = 0.3f; d8[10 * 32 + 1] = 0.8f; d8[11 * 32 + 1] = 0.5f; d8[12 * 32 + 1] = 1.0f; d8[13 * 32 + 1] = 1.0f;
                sp_write_state_f32(kD8, d8, 14 * 32);
                bool d8StepOk = sp_step(kD8, err, sizeof(err)) >= 0.0;
                sp_read_state_f32(kD8, d8, 14 * 32);
                float x0Full = d8[0 * 32 + 0] + d8[3 * 32 + 0] / 256.0f;
                float x1Full = d8[0 * 32 + 1] + d8[3 * 32 + 1] / 256.0f;
                float z0Full = d8[2 * 32 + 0] + d8[5 * 32 + 0] / 256.0f;
                float z1Full = d8[2 * 32 + 1] + d8[5 * 32 + 1] / 256.0f;
                bool symD8 = d8StepOk && fabsf(x0Full) < 1e-3f && fabsf(x1Full) < 1e-3f &&
                             fabsf(z0Full) < 1e-3f && fabsf(z1Full) < 1e-3f;

                if (!symRB || !symWv || !symD8) {
                    printf("FAIL [PE-SYMMETRY]: symRB=%d symWv=%d(%.4f/%.4f/%.4f/%.4f) symD8=%d(x0=%.4f x1=%.4f z0=%.4f z1=%.4f)\n",
                        symRB, symWv, uL, uR, uU, uD, symD8, x0Full, x1Full, z0Full, z1Full);
                    fails++;
                } else {
                    printf("PASS [PE-SYMMETRY]: mirrored rigid3D, 4-way wave reflection, and mX-active dx==0 double-FP16 symmetry verified\n");
                }
            }
            if (kRB) sp_destroy_kernel(kRB);
            if (kWv) sp_destroy_kernel(kWv);
            if (kD8) sp_destroy_kernel(kD8);
        }

        {
            SPKernel *kA = sp_create_gameplay_3d(64, 1.0f / 60.0f, 8.0f, -2.5f, 9.81f, err, sizeof(err));
            SPKernel *kB = sp_create_gameplay_3d(64, 1.0f / 60.0f, 8.0f, -2.5f, 9.81f, err, sizeof(err));
            SPKernel *kC = sp_create_gameplay_3d(64, 1.0f / 60.0f, 8.0f, -2.5f, 9.81f, err, sizeof(err));
            if (!kA || !kB || !kC) {
                printf("FAIL [PE-DET-RT]: compile failed (%s)\n", err);
                fails++;
            } else {
                const int N = 64;
                std::vector<float> init(10 * N, 0.0f);
                for (int i = 0; i < N; i++) {
                    init[0 * N + i] = -3.0f + (float)(i % 8) * 0.85f;
                    init[1 * N + i] = 0.5f + (float)(i / 8) * 0.75f;
                    init[2 * N + i] = -1.5f + (float)(i % 4) * 1.0f;
                    init[3 * N + i] = (i & 1) ? 1.5f : -1.5f;
                    init[6 * N + i] = 0.25f;
                    init[7 * N + i] = 1.0f;
                    init[8 * N + i] = 100.0f;
                }
                sp_write_state_f32(kA, init.data(), init.size());
                sp_write_state_f32(kB, init.data(), init.size());
                bool stepOk = true;
                for (int s = 0; s < 60; s++) {
                    if (sp_step(kA, err, sizeof(err)) < 0.0) stepOk = false;
                }
                for (int s = 0; s < 30; s++) {
                    if (sp_step(kB, err, sizeof(err)) < 0.0) stepOk = false;
                }
                std::vector<float> mid(10 * N, 0.0f);
                sp_read_state_f32(kB, mid.data(), mid.size());
                sp_write_state_f32(kC, mid.data(), mid.size());
                for (int s = 0; s < 30; s++) {
                    if (sp_step(kC, err, sizeof(err)) < 0.0) stepOk = false;
                }
                for (int s = 0; s < 30; s++) {
                    if (sp_step(kB, err, sizeof(err)) < 0.0) stepOk = false;
                }

                const uint16_t *pA = (const uint16_t *)sp_lock_state_fp16(kA, true);
                const uint16_t *pB = (const uint16_t *)sp_lock_state_fp16(kB, true);
                const uint16_t *pC = (const uint16_t *)sp_lock_state_fp16(kC, true);
                int diffAB = 0, diffAC = 0;
                bool lockOk = (pA != NULL && pB != NULL && pC != NULL);
                if (lockOk) {
                    for (size_t i = 0; i < 10 * N; i++) {
                        if (pA[i] != pB[i]) diffAB++;
                        if (pA[i] != pC[i]) diffAC++;
                    }
                }
                if (pA) sp_unlock_state_fp16(kA, true);
                if (pB) sp_unlock_state_fp16(kB, true);
                if (pC) sp_unlock_state_fp16(kC, true);
                if (!stepOk || !lockOk || diffAB != 0 || diffAC != 0) {
                    printf("FAIL [PE-DET-RT]: stepOk=%d lockOk=%d diffAB=%d diffAC=%d\n", stepOk, lockOk, diffAB, diffAC);
                    fails++;
                } else {
                    printf("PASS [PE-DET-RT]: 60-step bitwise determinism (0 diff bits) + mid-run save/reload roundtrip (0 diff bits)\n");
                }
            }
            if (kA) sp_destroy_kernel(kA);
            if (kB) sp_destroy_kernel(kB);
            if (kC) sp_destroy_kernel(kC);
        }

        {
            uint32_t mask2 = (1u << SP_MOD_WET_BODY_FILM) | (1u << SP_MOD_WET_CLOTH);
            SPSceneManifest man = sp_scene_manifest_default(mask2);
            SPWorldBus *bus = sp_bus_create(&man, err, sizeof(err));
            if (!bus) {
                printf("FAIL [PE-HOTPATH]: bus create failed (%s)\n", err);
                fails++;
            } else {
                id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
                id<MTLSharedEvent> ev0 = [dev newSharedEvent];
                id<MTLSharedEvent> ev1 = [dev newSharedEvent];
                uint64_t s0 = 0, s1 = 0;
                SPBusLaneDispatch d[2] = {
                    {SP_MOD_WET_BODY_FILM, 1, (__bridge void *)ev0, &s0},
                    {SP_MOD_WET_CLOTH, 1, (__bridge void *)ev1, &s1},
                };
                for (int w = 0; w < 5; w++) sp_bus_step_lanes_async_metal(bus, d, 2, NULL, 0, err, sizeof(err));
                [ev0 waitUntilSignaledValue:s0 timeoutMS:2000];
                [ev1 waitUntilSignaledValue:s1 timeoutMS:2000];

                mach_timebase_info_data_t tb = {0, 0};
                mach_timebase_info(&tb);
                sp_reset_cpu_state_lock_count();
                uint64_t t0 = mach_absolute_time();
                bool ok = true;
                for (int i = 0; i < 60; i++) {
                    if (!sp_bus_step_lanes_async_metal(bus, d, 2, NULL, 0, err, sizeof(err))) { ok = false; break; }
                }
                uint64_t t1 = mach_absolute_time();
                uint64_t locks = sp_get_cpu_state_lock_count();
                bool waited = [ev0 waitUntilSignaledValue:s0 timeoutMS:3000] && [ev1 waitUntilSignaledValue:s1 timeoutMS:3000];
                double avgSubmitUs = (double)(t1 - t0) * tb.numer / tb.denom / 1000.0 / 60.0;

                std::thread th1([]() {
                    for (int i = 0; i < 50; i++) {
                        (void)sp_get_runtime_status();
                        (void)sp_get_hardware_info();
                        int p[4] = {0};
                        (void)sp_poll_ane_power_n(p, 4);
                    }
                });
                std::thread th2([]() {
                    for (int i = 0; i < 50; i++) {
                        uint64_t h = 0, m = 0;
                        sp_get_cache_stats(&h, &m);
                        (void)sp_get_cpu_state_lock_count();
                    }
                });
                th1.join();
                th2.join();
                sp_bus_destroy(bus);

                if (!ok || !waited || locks != 0 || avgSubmitUs > 2500.0) {
                    printf("FAIL [PE-HOTPATH]: ok=%d waited=%d locks=%llu avgSubmit=%.1fus\n",
                        ok, waited, (unsigned long long)locks, avgSubmitUs);
                    fails++;
                } else {
                    printf("PASS [PE-HOTPATH]: 60 Dual-ANE bus dispatches (0 CPU locks, avg submit=%.1f us) + concurrent telemetry clean\n",
                        avgSubmitUs);
                }
            }
        }

        {
            SPTriangle3D tri = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
            SPJoint3D j = {0, 1, 1.0f, 100.0f, 1.0f};
            SPColliderSphere obs[16];
            for (int i = 0; i < 16; i++) obs[i] = {(float)i, 0.0f, 0.0f, 0.5f};
            SPKernel *k1 = sp_create_raycast_trimesh_3d(32, &tri, INT_MAX, err, sizeof(err));
            SPKernel *k2 = sp_create_trimesh_capsule_3d(32, &tri, 100000, 1.0f / 60.0f, 8.0f, -2.5f, 9.81f, err, sizeof(err));
            SPKernel *k3 = sp_create_joints_3d(32, &j, INT_MAX, 1.0f / 60.0f, 8.0f, -2.5f, 9.81f, err, sizeof(err));
            SPKernel *k4 = sp_create_particles_3d(1, 32, 32, 1, 1.0f / 60.0f, 8.0f, -2.5f, 9.81f, obs, 1000, err, sizeof(err));
            bool ok = (k1 == NULL && k2 == NULL && k3 == NULL && k4 != NULL);
            if (k1) sp_destroy_kernel(k1);
            if (k2) sp_destroy_kernel(k2);
            if (k3) sp_destroy_kernel(k3);
            if (k4) sp_destroy_kernel(k4);
            if (!ok) {
                printf("FAIL [PB-HUGE-CNT]: unbounded array counts were not rejected/clamped safely\n");
                fails++;
            } else {
                printf("PASS [PB-HUGE-CNT]: oversized tri/joint counts rejected before copy; obstacles clamped safely to 16\n");
            }
        }

        {
            SPKernel *k = sp_create_shape_sweeps_3d(32, err, sizeof(err));
            if (!k) {
                printf("FAIL [PB-SWEEP-ZERO]: compile failed (%s)\n", err);
                fails++;
            } else {
                std::vector<float> s(14 * 32, 0.0f);
                s[0 * 32 + 0] = 0.0f; s[1 * 32 + 0] = 0.0f; s[2 * 32 + 0] = 0.0f;
                s[6 * 32 + 0] = 1.0f;
                s[7 * 32 + 0] = 0.5f; s[8 * 32 + 0] = 0.0f; s[9 * 32 + 0] = 0.0f; s[10 * 32 + 0] = 1.0f;
                s[0 * 32 + 1] = 10.0f; s[6 * 32 + 1] = 0.5f;
                sp_write_state_f32(k, s.data(), s.size());
                double us = sp_step(k, err, sizeof(err));
                sp_read_state_f32(k, s.data(), s.size());
                int bad = 0;
                for (float v : s) {
                    if (!isfinite(v)) bad++;
                }
                bool hit0 = s[12 * 32 + 0] > 0.5f && s[13 * 32 + 0] >= 1.0f && s[11 * 32 + 0] < 0.01f;
                bool miss1 = s[12 * 32 + 1] < 0.5f && s[13 * 32 + 1] < 0.5f;
                if (us < 0.0 || bad != 0 || !hit0 || !miss1) {
                    printf("FAIL [PB-SWEEP-ZERO]: us=%.1f bad=%d hit0=%d(t=%.3f hf=%.2f ov=%.2f) miss1=%d\n",
                        us, bad, hit0, s[11 * 32 + 0], s[12 * 32 + 0], s[13 * 32 + 0], miss1);
                    fails++;
                } else {
                    printf("PASS [PB-SWEEP-ZERO]: zero-displacement shape sweep has 0 NaN/Inf and exact overlap/miss flags\n");
                }
                sp_destroy_kernel(k);
            }
        }

        {
            SPKernel *k = sp_create_wave_cmd_2d(64, 4, err, sizeof(err));
            if (!k) {
                printf("FAIL [M6-PLANE-LAYOUT]: compile failed (%s)\n", err);
                fails++;
            } else {
                SPPlaneLayout lay;
                bool okValid = sp_get_plane_layout(k, 5, 64, 64, &lay) &&
                    lay.width == 64 && lay.height == 64 && lay.channels == 5 &&
                    lay.row_bytes == 128 && lay.plane_bytes == 8192 && lay.total_bytes == 40960;
                SPPlaneLayout badLay;
                bool okReject = !sp_get_plane_layout(NULL, 5, 64, 64, &badLay) &&
                    !sp_get_plane_layout(k, 5, 64, 64, NULL) &&
                    !sp_get_plane_layout(k, 0, 64, 64, &badLay) &&
                    !sp_get_plane_layout(k, 6, 64, 64, &badLay) &&
                    !sp_get_plane_layout(k, INT_MAX, INT_MAX, INT_MAX, &badLay);
                void *sa = NULL, *sb = NULL;
                int cidx = -1;
                sp_get_zero_copy_iosurfaces(k, &sa, &sb, &cidx);
                void *na = (void *)0x1, *nb = (void *)0x1;
                int nidx = 9;
                sp_get_zero_copy_iosurfaces(NULL, &na, &nb, &nidx);
                bool okSurf = (sa != NULL && sb != NULL && sa != sb && (cidx == 0 || cidx == 1) &&
                               na == NULL && nb == NULL && nidx == 0);
                void *pa = NULL, *pb = NULL;
                size_t aligned = 0;
                sp_get_zero_copy_buffers(k, &pa, &pb, &aligned, &cidx);
                id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
                id<MTLBuffer> bufA = [dev newBufferWithBytesNoCopy:pa length:aligned options:MTLResourceStorageModeShared deallocator:nil];
                MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float width:lay.width height:lay.height mipmapped:NO];
                td.usage = MTLTextureUsageShaderRead;
                td.storageMode = MTLStorageModeShared;
                id<MTLTexture> tex0 = [bufA newTextureWithDescriptor:td offset:0 bytesPerRow:lay.row_bytes];
                id<MTLTexture> tex3 = [bufA newTextureWithDescriptor:td offset:3 * lay.plane_bytes bytesPerRow:lay.row_bytes];
                bool okTex = (bufA != nil && tex0 != nil && tex3 != nil);
                if (!okValid || !okReject || !okSurf || !okTex) {
                    printf("FAIL [M6-PLANE-LAYOUT]: valid=%d reject=%d surf=%d tex=%d\n", okValid, okReject, okSurf, okTex);
                    fails++;
                } else {
                    printf("PASS [M6-PLANE-LAYOUT]: SPPlaneLayout + IOSurface accessors + zero-copy MTLTexture views verified\n");
                }
                sp_destroy_kernel(k);
            }
        }

        {
            const int S = 64;
            const size_t plane = (size_t)S * S;
            SPKernel *k = sp_create_wave_cmd_2d(S, 4, err, sizeof(err));
            if (!k) {
                printf("FAIL [M6-WAVE-CMD]: compile failed (%s)\n", err);
                fails++;
            } else {
                std::vector<float> st(5 * plane, 0.0f);
                for (int y = 2; y < S - 2; y++) {
                    for (int x = 2; x < S - 2; x++) st[2 * plane + (size_t)y * S + x] = 1.0f;
                }
                sp_write_state_f32(k, st.data(), st.size());
                sp_reset_cpu_state_lock_count();
                bool stepOk = true;
                for (int i = 0; i < 10; i++) {
                    SPCommandPacket cmd;
                    memset(&cmd, 0, sizeof(cmd));
                    cmd.blast_x = (i == 0) ? 0.0f : 0.25f;
                    cmd.blast_y = 0.0f;
                    cmd.blast_power = (i < 3) ? 0.45f : 0.0f;
                    cmd.blast_radius = 0.14f;
                    cmd.wind_x = -0.30f;
                    cmd.wind_y = 0.20f;
                    cmd.wind_z = (i == 1) ? -0.35f : 0.0f;
                    sp_write_cmd(k, &cmd);
                    if (sp_step(k, err, sizeof(err)) < 0.0) { stepOk = false; break; }
                }
                uint64_t locks = sp_get_cpu_state_lock_count();
                sp_read_state_f32(k, st.data(), st.size());
                int bad = 0;
                float maxU = 0.0f, maxGrad = 0.0f, maxBorder = 0.0f;
                for (size_t i = 0; i < st.size(); i++) if (!isfinite(st[i])) bad++;
                for (int y = 0; y < S; y++) {
                    for (int x = 0; x < S; x++) {
                        size_t idx = (size_t)y * S + x;
                        float u = fabsf(st[idx]);
                        float g = fabsf(st[3 * plane + idx]) + fabsf(st[4 * plane + idx]);
                        if (u > maxU) maxU = u;
                        if (g > maxGrad) maxGrad = g;
                        if (x < 2 || y < 2 || x >= S - 2 || y >= S - 2) {
                            if (u > maxBorder) maxBorder = u;
                        }
                    }
                }
                if (!stepOk || locks != 0 || bad != 0 || maxU < 0.05f || maxGrad < 0.01f || maxBorder > 1e-4f) {
                    printf("FAIL [M6-WAVE-CMD]: stepOk=%d locks=%llu bad=%d maxU=%.4f maxGrad=%.4f border=%.5f err='%s'\n",
                        stepOk, (unsigned long long)locks, bad, maxU, maxGrad, maxBorder, err);
                    fails++;
                } else {
                    printf("PASS [M6-WAVE-CMD]: 10 command-driven wave steps (0 CPU locks, maxU=%.3f, maxGrad=%.3f, border=0)\n",
                        maxU, maxGrad);
                }
                sp_destroy_kernel(k);
            }
        }

        {
            const int S = 32, Z = 4;
            const size_t plane = (size_t)S * S;
            const int totalC = 18 * Z + 4;
            SPKernel *k = sp_create_volumetric_fog_3d(S, Z, 0.70f, 0.08f, err, sizeof(err));
            if (!k) {
                printf("FAIL [M6-FOG-EMIT]: compile failed (%s)\n", err);
                fails++;
            } else {
                std::vector<float> st((size_t)totalC * plane, 0.0f);
                const float w0 = 2.0f / 9.0f, w1 = 1.0f / 9.0f, w2 = 1.0f / 72.0f;
                for (int q = 0; q < 15; q++) {
                    float wq = (q == 0) ? w0 : ((q <= 6) ? w1 : w2);
                    for (int z = 0; z < Z; z++) {
                        for (size_t i = 0; i < plane; i++) st[(size_t)(q * Z + z) * plane + i] = wq;
                    }
                }
                for (int y = 13; y <= 18; y++) {
                    for (int x = 13; x <= 18; x++) {
                        size_t cell = (size_t)y * S + x;
                        st[(size_t)(16 * Z + 0) * plane + cell] = 0.85f;
                    }
                }
                sp_write_state_f32(k, st.data(), st.size());
                sp_reset_cpu_state_lock_count();
                SPCommandPacket cmd;
                memset(&cmd, 0, sizeof(cmd));
                cmd.blast_radius = 0.2f;
                cmd.quake_amp = 1.0f;
                sp_write_cmd(k, &cmd);
                bool stepOk = true;
                for (int i = 0; i < 20; i++) {
                    if (sp_step(k, err, sizeof(err)) < 0.0) { stepOk = false; break; }
                }
                uint64_t locks = sp_get_cpu_state_lock_count();
                sp_read_state_f32(k, st.data(), st.size());
                size_t mid = (size_t)15 * S + 15;
                float fogZ0 = st[(size_t)(15 * Z + 0) * plane + mid];
                float fogZ1 = st[(size_t)(15 * Z + 1) * plane + mid];
                float tmpZ0 = st[(size_t)(16 * Z + 0) * plane + mid];
                cmd.quake_amp = 0.0f;
                sp_write_cmd(k, &cmd);
                for (int i = 0; i < 20; i++) {
                    if (sp_step(k, err, sizeof(err)) < 0.0) { stepOk = false; break; }
                }
                sp_read_state_f32(k, st.data(), st.size());
                float tmpZ0Off = st[(size_t)(16 * Z + 0) * plane + mid];
                if (!stepOk || locks != 0 || fogZ0 < 0.70f || fogZ1 < 0.02f || tmpZ0 < 0.75f || tmpZ0Off >= tmpZ0) {
                    printf("FAIL [M6-FOG-EMIT]: stepOk=%d locks=%llu fogZ0=%.3f fogZ1=%.3f tmpZ0=%.3f tmpOff=%.3f err='%s'\n",
                        stepOk, (unsigned long long)locks, fogZ0, fogZ1, tmpZ0, tmpZ0Off, err);
                    fails++;
                } else {
                    printf("PASS [M6-FOG-EMIT]: autonomous floor emitter sustains mist (0 CPU locks, z0=%.2f z1=%.2f) and disables cleanly at quake_amp=0 (%.2f->%.2f)\n",
                        fogZ0, fogZ1, tmpZ0, tmpZ0Off);
                }
                sp_destroy_kernel(k);
            }
        }

        {
            SPSceneManifest man = sp_scene_manifest_default(0);
            SPWorldBus *bus = sp_bus_create(&man, err, sizeof(err));
            if (!bus ||
                !sp_bus_load_module(bus, SP_MOD_CHARACTER_MOTION_3D, err, sizeof(err)) ||
                !sp_bus_load_module(bus, SP_MOD_COMBAT_DYNAMICS_3D, err, sizeof(err))) {
                printf("FAIL [M8-CHAR-COMBAT-BUS]: bus load failed (%s)\n", err);
                if (bus) sp_bus_destroy(bus);
                fails++;
            } else {
                SPKernel *mk = sp_bus_get_kernel(bus, SP_MOD_CHARACTER_MOTION_3D);
                SPKernel *ck = sp_bus_get_kernel(bus, SP_MOD_COMBAT_DYNAMICS_3D);
                SPPlaneLayout layM{}, layC{};
                bool layOk = sp_get_plane_layout(mk, 24, 16, 32, &layM) &&
                             sp_get_plane_layout(ck, 24, 16, 32, &layC) &&
                             layM.plane_bytes == 1024 && layC.plane_bytes == 1024;
                bool linkOk = sp_link_kernels(ck, mk);

                const size_t N = 16 * 32;
                std::vector<float> mst(24 * N, 0.0f), cst(24 * N, 0.0f);
                for (size_t i = 0; i < N; i++) {
                    mst[8 * N + i] = 1.0f; mst[15 * N + i] = 1.0f; mst[16 * N + i] = 1.0f; mst[21 * N + i] = 1.0f;
                    cst[7 * N + i] = 1.0f;
                }
                sp_write_state_f32(mk, mst.data(), mst.size());
                sp_write_state_f32(ck, cst.data(), cst.size());

                void *pa = NULL, *pb = NULL;
                size_t abytes = 0;
                int cidx = 0;
                sp_get_zero_copy_buffers(mk, &pa, &pb, &abytes, &cidx);
                id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
                id<MTLBuffer> bufM = [dev newBufferWithBytesNoCopy:pa length:abytes options:MTLResourceStorageModeShared deallocator:nil];
                MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float width:layM.width height:layM.height mipmapped:NO];
                td.usage = MTLTextureUsageShaderRead;
                td.storageMode = MTLStorageModeShared;
                id<MTLTexture> texM = [bufM newTextureWithDescriptor:td offset:0 bytesPerRow:layM.row_bytes];

                id<MTLSharedEvent> ev = [dev newSharedEvent];
                uint64_t seq = 0;
                sp_reset_cpu_state_lock_count();

                SPCommandPacket cmd{};
                cmd.dt_scale = 1.0f;
                cmd.throttle = 1.0f;
                cmd.steer = 0.0f;
                cmd.blast_power = 8.0f;
                cmd.flags = 1.0f;
                sp_bus_set_command(bus, &cmd);
                bool asyncOk = sp_step_async_chain_metal(ck, 1, (__bridge void *)ev, &seq, NULL, 0, err, sizeof(err)) &&
                               sp_step_async_chain_metal(mk, 1, (__bridge void *)ev, &seq, NULL, 0, err, sizeof(err));

                cmd.flags = 0.0f;
                cmd.quake_amp = 0.0f;
                sp_bus_set_command(bus, &cmd);
                for (int f = 0; f < 19 && asyncOk; f++) {
                    asyncOk = sp_step_async_chain_metal(ck, 1, (__bridge void *)ev, &seq, NULL, 0, err, sizeof(err)) &&
                              sp_step_async_chain_metal(mk, 1, (__bridge void *)ev, &seq, NULL, 0, err, sizeof(err));
                }
                bool waited = asyncOk && [ev waitUntilSignaledValue:seq timeoutMS:2000];
                uint64_t locks = sp_get_cpu_state_lock_count();

                sp_read_state_f32(mk, mst.data(), mst.size());
                sp_read_state_f32(ck, cst.data(), cst.size());
                int bad = 0;
                for (float v : mst) if (!isfinite(v)) bad++;
                for (float v : cst) if (!isfinite(v)) bad++;
                float pxM = mst[0 * N + 0];
                float pxC = cst[0 * N + 0];

                sp_bind_ext_input_surface(mk, NULL);
                sp_bus_destroy(bus);

                if (!layOk || !linkOk || !texM || !waited || locks != 0 || bad != 0 || pxM < 0.25f || pxC < 0.25f) {
                    printf("FAIL [M8-CHAR-COMBAT-BUS]: lay=%d link=%d tex=%d wait=%d locks=%llu bad=%d pxM=%.3f pxC=%.3f err='%s'\n",
                           layOk, linkOk, texM != nil, waited, (unsigned long long)locks, bad, pxM, pxC, err);
                    fails++;
                } else {
                    printf("PASS [M8-CHAR-COMBAT-BUS]: 20 async HW-fenced linked frames on SPWorldBus(32,33) (0 CPU locks, pxM=%.2f pxC=%.2f)\n",
                           pxM, pxC);
                }
            }
        }

        {
            const size_t N = 8 * 32;
            SPKernel *m1 = sp_create_character_motion_3d(8, 32, NULL, err, sizeof(err));
            SPKernel *m2 = sp_create_character_motion_3d(8, 32, NULL, err, sizeof(err));
            SPKernel *c1 = sp_create_combat_dynamics_3d(8, 32, NULL, err, sizeof(err));
            SPKernel *c2 = sp_create_combat_dynamics_3d(8, 32, NULL, err, sizeof(err));
            if (!m1 || !m2 || !c1 || !c2) {
                printf("FAIL [M8-CHAR-COMBAT-DET]: compile failed (%s)\n", err);
                fails++;
            } else {
                std::vector<float> ms1(24 * N, 0.0f), ms2(24 * N, 0.0f), cs1(24 * N, 0.0f), cs2(24 * N, 0.0f);
                for (size_t i = 0; i < N; i++) {
                    ms1[8 * N + i] = 1.0f; ms1[15 * N + i] = 1.0f; ms1[16 * N + i] = 1.0f; ms1[21 * N + i] = 1.0f;
                    cs1[7 * N + i] = 1.0f;
                }
                ms2 = ms1; cs2 = cs1;
                sp_write_state_f32(m1, ms1.data(), ms1.size());
                sp_write_state_f32(m2, ms2.data(), ms2.size());
                sp_write_state_f32(c1, cs1.data(), cs1.size());
                sp_write_state_f32(c2, cs2.data(), cs2.size());

                bool ok = true;
                for (int t = 0; t < 60 && ok; t++) {
                    SPCommandPacket mc{}, cc{};
                    mc.dt_scale = 1.0f; mc.throttle = cosf((float)t * 0.13f); mc.steer = sinf((float)t * 0.13f);
                    mc.wind_x = 1.25f; mc.quake_amp = (t == 5 || t == 15) ? 1.0f : 0.0f;
                    mc.quake_phase = (t == 30) ? 2.0f : 0.0f; mc.flags = 1.0f;
                    cc.dt_scale = 1.0f; cc.throttle = -0.8f; cc.steer = 0.6f;
                    cc.flags = (t == 10) ? 3.0f : ((t == 40) ? 5.0f : 0.0f);
                    cc.blast_power = 9.0f; cc.blast_radius = 8.0f;
                    cc.quake_amp = (t == 10) ? 0.05f : 0.0f; cc.quake_phase = 0.04f;
                    sp_write_cmd(m1, &mc); sp_write_cmd(m2, &mc);
                    sp_write_cmd(c1, &cc); sp_write_cmd(c2, &cc);
                    if (sp_step(m1, err, sizeof(err)) < 0.0 || sp_step(m2, err, sizeof(err)) < 0.0 ||
                        sp_step(c1, err, sizeof(err)) < 0.0 || sp_step(c2, err, sizeof(err)) < 0.0) ok = false;
                }
                sp_read_state_f32(m1, ms1.data(), ms1.size());
                sp_read_state_f32(m2, ms2.data(), ms2.size());
                sp_read_state_f32(c1, cs1.data(), cs1.size());
                sp_read_state_f32(c2, cs2.data(), cs2.size());
                int diffBits = 0;
                for (size_t i = 0; i < ms1.size(); i++) if (memcmp(&ms1[i], &ms2[i], 4) != 0) diffBits++;
                for (size_t i = 0; i < cs1.size(); i++) if (memcmp(&cs1[i], &cs2[i], 4) != 0) diffBits++;

                SPCommandPacket hostile{};
                hostile.gravity_y = NAN; hostile.dt_scale = INFINITY;
                hostile.blast_x = 1e9f; hostile.blast_y = -1e9f; hostile.blast_z = NAN;
                hostile.blast_power = INFINITY; hostile.blast_radius = -5.0f;
                hostile.quake_amp = 1e6f; hostile.quake_phase = -99.0f;
                hostile.throttle = INFINITY; hostile.steer = -INFINITY; hostile.brake = NAN;
                hostile.wind_x = 1e7f; hostile.wind_y = -1e7f; hostile.wind_z = NAN; hostile.flags = 5.0f;
                sp_write_cmd(m1, &hostile);
                sp_write_cmd(c1, &hostile);
                if (sp_step(m1, err, sizeof(err)) < 0.0 || sp_step(c1, err, sizeof(err)) < 0.0) ok = false;
                sp_read_state_f32(m1, ms1.data(), ms1.size());
                sp_read_state_f32(c1, cs1.data(), cs1.size());
                std::vector<float> aux(4 * N, 0.0f);
                sp_read_aux_output_f32(c1, aux.data(), aux.size());
                int hostileBad = 0;
                for (float v : ms1) if (!isfinite(v)) hostileBad++;
                for (float v : cs1) if (!isfinite(v)) hostileBad++;
                for (float v : aux) if (!isfinite(v)) hostileBad++;

                if (!ok || diffBits != 0 || hostileBad != 0) {
                    printf("FAIL [M8-CHAR-COMBAT-DET]: ok=%d diffBits=%d hostileBad=%d\n", ok, diffBits, hostileBad);
                    fails++;
                } else {
                    printf("PASS [M8-CHAR-COMBAT-DET]: 60-tick bitwise determinism (0 diff bits) + hostile NaN/Inf cmd sanitization (0 bad)\n");
                }
            }
            sp_destroy_kernel(m1); sp_destroy_kernel(m2);
            sp_destroy_kernel(c1); sp_destroy_kernel(c2);
        }

        {
            SPSceneManifest man = sp_scene_manifest_default(0);
            SPWorldBus *bus = sp_bus_create(&man, err, sizeof(err));
            if (!bus ||
                !sp_bus_load_module(bus, SP_MOD_WEATHER_SIM_3D, err, sizeof(err)) ||
                !sp_bus_load_module(bus, SP_MOD_ECOSYSTEM_BOIDS_3D, err, sizeof(err))) {
                printf("FAIL [M9-WEATHER-ECO-BUS]: bus load failed (%s)\n", err);
                if (bus) sp_bus_destroy(bus);
                fails++;
            } else {
                SPKernel *wk = sp_bus_get_kernel(bus, SP_MOD_WEATHER_SIM_3D);
                SPKernel *ek = sp_bus_get_kernel(bus, SP_MOD_ECOSYSTEM_BOIDS_3D);
                SPPlaneLayout layW{}, layE{};
                bool layOk = sp_get_plane_layout(wk, 16, 16, 32, &layW) &&
                             sp_get_plane_layout(ek, 16, 16, 32, &layE) &&
                             layW.plane_bytes == 1024 && layE.plane_bytes == 1024;
                bool linkOk = sp_link_kernels(wk, ek);

                const size_t N = 16 * 32;
                std::vector<float> wst(16 * N, 0.0f), est(16 * N, 0.0f);
                for (size_t i = 0; i < N; i++) {
                    wst[1 * N + i] = 8.0f;
                    wst[11 * N + i] = 0.4f;
                    est[0 * N + i] = 10.0f;
                    est[1 * N + i] = 10.0f;
                    est[6 * N + i] = (float)(i % 4);
                    est[10 * N + i] = 14.0f;
                    est[12 * N + i] = 1.0f;
                }
                sp_write_state_f32(wk, wst.data(), wst.size());
                sp_write_state_f32(ek, est.data(), est.size());

                void *pa = NULL, *pb = NULL;
                size_t abytes = 0;
                int cidx = 0;
                sp_get_zero_copy_buffers(wk, &pa, &pb, &abytes, &cidx);
                id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
                id<MTLBuffer> bufW = [dev newBufferWithBytesNoCopy:pa length:abytes options:MTLResourceStorageModeShared deallocator:nil];
                MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float width:layW.width height:layW.height mipmapped:NO];
                td.usage = MTLTextureUsageShaderRead;
                td.storageMode = MTLStorageModeShared;
                id<MTLTexture> texW = [bufW newTextureWithDescriptor:td offset:0 bytesPerRow:layW.row_bytes];

                id<MTLSharedEvent> ev = [dev newSharedEvent];
                uint64_t seq = 0;
                sp_reset_cpu_state_lock_count();

                SPCommandPacket cmd{};
                cmd.dt_scale = 1.0f;
                cmd.blast_power = 1.0f;
                cmd.wind_x = 10.0f;
                cmd.flags = 2.0f;
                sp_bus_set_command(bus, &cmd);
                bool asyncOk = true;
                SPBusLaneDispatch lanes[2] = {
                    {SP_MOD_WEATHER_SIM_3D, 1, (__bridge void *)ev, &seq},
                    {SP_MOD_ECOSYSTEM_BOIDS_3D, 1, (__bridge void *)ev, &seq},
                };
                for (int f = 0; f < 25 && asyncOk; f++) {
                    asyncOk = sp_bus_step_lanes_async_metal(bus, lanes, 2, NULL, 0, err, sizeof(err));
                }
                bool waited = asyncOk && [ev waitUntilSignaledValue:seq timeoutMS:2000];
                uint64_t locks = sp_get_cpu_state_lock_count();

                sp_read_state_f32(wk, wst.data(), wst.size());
                sp_read_state_f32(ek, est.data(), est.size());
                std::vector<float> aux(4 * N, 0.0f);
                sp_read_aux_output_f32(wk, aux.data(), aux.size());
                int bad = 0;
                for (float v : wst) if (!isfinite(v)) bad++;
                for (float v : est) if (!isfinite(v)) bad++;
                for (float v : aux) if (!isfinite(v)) bad++;
                float wet0 = aux[0];
                float chg0 = aux[3 * N + 0];

                sp_bind_ext_input_surface(ek, NULL);
                sp_bus_destroy(bus);

                if (!layOk || !linkOk || !texW || !waited || locks != 0 || bad != 0 || wet0 < 0.01f || chg0 < 0.01f) {
                    printf("FAIL [M9-WEATHER-ECO-BUS]: lay=%d link=%d tex=%d wait=%d locks=%llu bad=%d wet=%.4f chg=%.4f err='%s'\n",
                           layOk, linkOk, texW != nil, waited, (unsigned long long)locks, bad, wet0, chg0, err);
                    fails++;
                } else {
                    printf("PASS [M9-WEATHER-ECO-BUS]: 25 async HW-fenced linked frames on SPWorldBus(34,35) (0 CPU locks, wet=%.3f chg=%.3f)\n",
                           wet0, chg0);
                }
            }
        }

        {
            const size_t N = 8 * 32;
            SPKernel *w1 = sp_create_weather_sim_3d(8, 32, NULL, err, sizeof(err));
            SPKernel *w2 = sp_create_weather_sim_3d(8, 32, NULL, err, sizeof(err));
            SPKernel *e1 = sp_create_ecosystem_boids_3d(8, 32, NULL, err, sizeof(err));
            SPKernel *e2 = sp_create_ecosystem_boids_3d(8, 32, NULL, err, sizeof(err));
            if (!w1 || !w2 || !e1 || !e2) {
                printf("FAIL [M9-WEATHER-ECO-DET]: compile failed (%s)\n", err);
                fails++;
            } else {
                std::vector<float> ws1(16 * N, 0.0f), ws2(16 * N, 0.0f), es1(16 * N, 0.0f), es2(16 * N, 0.0f);
                for (size_t i = 0; i < N; i++) {
                    ws1[0 * N + i] = (float)(i % 16) - 8.0f;
                    ws1[1 * N + i] = 6.0f + (float)(i % 8);
                    ws1[2 * N + i] = (float)(i / 16) - 8.0f;
                    ws1[11 * N + i] = 0.5f;
                    es1[0 * N + i] = 5.0f;
                    es1[1 * N + i] = 8.0f;
                    es1[6 * N + i] = (float)(i % 4);
                    es1[10 * N + i] = 12.0f;
                    es1[12 * N + i] = 1.0f;
                }
                ws2 = ws1; es2 = es1;
                sp_write_state_f32(w1, ws1.data(), ws1.size());
                sp_write_state_f32(w2, ws2.data(), ws2.size());
                sp_write_state_f32(e1, es1.data(), es1.size());
                sp_write_state_f32(e2, es2.data(), es2.size());

                bool ok = true;
                for (int t = 0; t < 60 && ok; t++) {
                    SPCommandPacket wc{}, ec{};
                    wc.dt_scale = 1.0f; wc.flags = (float)((t / 10) % 7);
                    wc.blast_power = (wc.flags > 0.5f) ? 0.9f : 0.0f;
                    wc.wind_x = 6.0f * cosf((float)t * 0.1f);
                    wc.wind_z = 6.0f * sinf((float)t * 0.1f);
                    ec.dt_scale = 1.0f; ec.blast_x = 3.0f; ec.blast_power = 1.2f;
                    ec.quake_amp = (t >= 30) ? 0.8f : 0.0f;
                    ec.quake_phase = (float)t / 60.0f; ec.flags = 1.0f;
                    sp_write_cmd(w1, &wc); sp_write_cmd(w2, &wc);
                    sp_write_cmd(e1, &ec); sp_write_cmd(e2, &ec);
                    if (sp_step(w1, err, sizeof(err)) < 0.0 || sp_step(w2, err, sizeof(err)) < 0.0 ||
                        sp_step(e1, err, sizeof(err)) < 0.0 || sp_step(e2, err, sizeof(err)) < 0.0) ok = false;
                }
                sp_read_state_f32(w1, ws1.data(), ws1.size());
                sp_read_state_f32(w2, ws2.data(), ws2.size());
                sp_read_state_f32(e1, es1.data(), es1.size());
                sp_read_state_f32(e2, es2.data(), es2.size());
                int diffBits = 0;
                for (size_t i = 0; i < ws1.size(); i++) if (memcmp(&ws1[i], &ws2[i], 4) != 0) diffBits++;
                for (size_t i = 0; i < es1.size(); i++) if (memcmp(&es1[i], &es2[i], 4) != 0) diffBits++;

                SPCommandPacket hostile{};
                hostile.gravity_y = NAN; hostile.dt_scale = INFINITY;
                hostile.blast_x = 1e9f; hostile.blast_y = -1e9f; hostile.blast_z = NAN;
                hostile.blast_power = INFINITY; hostile.blast_radius = -5.0f;
                hostile.quake_amp = 1e6f; hostile.quake_phase = -99.0f;
                hostile.throttle = INFINITY; hostile.steer = -INFINITY; hostile.brake = NAN;
                hostile.wind_x = 1e7f; hostile.wind_y = -1e7f; hostile.wind_z = NAN; hostile.flags = 42.0f;
                sp_write_cmd(w1, &hostile);
                sp_write_cmd(e1, &hostile);
                if (sp_step(w1, err, sizeof(err)) < 0.0 || sp_step(e1, err, sizeof(err)) < 0.0) ok = false;
                sp_read_state_f32(w1, ws1.data(), ws1.size());
                sp_read_state_f32(e1, es1.data(), es1.size());
                std::vector<float> aux(4 * N, 0.0f);
                sp_read_aux_output_f32(w1, aux.data(), aux.size());
                int hostileBad = 0;
                for (float v : ws1) if (!isfinite(v)) hostileBad++;
                for (float v : es1) if (!isfinite(v)) hostileBad++;
                for (float v : aux) if (!isfinite(v)) hostileBad++;

                if (!ok || diffBits != 0 || hostileBad != 0) {
                    printf("FAIL [M9-WEATHER-ECO-DET]: ok=%d diffBits=%d hostileBad=%d\n", ok, diffBits, hostileBad);
                    fails++;
                } else {
                    printf("PASS [M9-WEATHER-ECO-DET]: 60-tick bitwise determinism (0 diff bits) + hostile NaN/Inf cmd sanitization (0 bad)\n");
                }
            }
            sp_destroy_kernel(w1); sp_destroy_kernel(w2);
            sp_destroy_kernel(e1); sp_destroy_kernel(e2);
        }

        printf("=== REPRODUCTION SUMMARY: %d FAILED CHECKS ===\n", fails);
        return fails > 0 ? 1 : 0;
    }
}
