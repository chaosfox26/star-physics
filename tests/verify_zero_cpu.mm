#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import "../include/star_physics.h"
#import <stdio.h>
#import <math.h>
#import <string.h>
#import <mach/mach_time.h>

static double ns_to_us(uint64_t dt, mach_timebase_info_data_t tb) {
    return (double)dt * tb.numer / tb.denom / 1000.0;
}

int main() {
    @autoreleasepool {
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        if (!sp_init()) { printf("FAIL: ANE runtime unavailable\n"); return 1; }
        SPHardwareInfo hw = sp_get_hardware_info();
        printf("===========================================================================\n");
        printf("STAR PHYSICS M1 ZERO-CPU & MODULAR BUS VERIFICATION (%s | %d ANEs | %d Cores)\n",
               hw.architecture, hw.num_anes, hw.num_ane_cores);
        printf("===========================================================================\n\n");

        char err[256] = {0};

        printf("[1] Testing Persistent ANE Compiled Cache & Modular SPSceneManifest...\n");
        uint32_t maskA = (1u << SP_MOD_RIGID_CMD) | (1u << SP_MOD_XPBD_BREAKABLE);
        SPSceneManifest m = sp_scene_manifest_default(maskA);
        m.rigid_bodies = 128;
        m.xpbd_bodies = 64;
        m.xpbd_iters = 2;

        uint64_t t0 = mach_absolute_time();
        SPWorldBus *bus1 = sp_bus_create(&m, err, sizeof(err));
        uint64_t t1 = mach_absolute_time();
        if (!bus1) { printf("FAIL bus1: %s\n", err); return 1; }
        double firstMs = ns_to_us(t1 - t0, tb) / 1000.0;
        sp_bus_destroy(bus1);

        uint64_t hitsBefore = 0, missesBefore = 0;
        sp_get_cache_stats(&hitsBefore, &missesBefore);

        uint64_t t2 = mach_absolute_time();
        SPWorldBus *bus = sp_bus_create(&m, err, sizeof(err));
        uint64_t t3 = mach_absolute_time();
        if (!bus) { printf("FAIL bus2: %s\n", err); return 1; }
        double warmMs = ns_to_us(t3 - t2, tb) / 1000.0;

        uint64_t hitsAfter = 0, missesAfter = 0;
        sp_get_cache_stats(&hitsAfter, &missesAfter);
        uint64_t warmHits = hitsAfter - hitsBefore;
        printf("    First load: %.2f ms | Warm cached reload (2 kernels): %.2f ms (cache hits: +%llu)\n",
               firstMs, warmMs, (unsigned long long)warmHits);
        if (warmHits < 2 || warmMs > 120.0) {
            printf("FAIL: Expected >=2 warm cache hits and <120 ms reload!\n");
            sp_bus_destroy(bus);
            return 1;
        }
        printf("    PASS: Persistent ANE binary cache verified!\n\n");

        printf("[2] Testing On-Demand Module Load / Unload...\n");
        if (sp_bus_active_module_count(bus) != 2 || sp_bus_is_loaded(bus, SP_MOD_VEHICLES_CMD)) {
            printf("FAIL: Unexpected initial module state\n");
            sp_bus_destroy(bus);
            return 1;
        }
        if (!sp_bus_load_module(bus, SP_MOD_VEHICLES_CMD, err, sizeof(err))) {
            printf("FAIL load vehicles: %s\n", err);
            sp_bus_destroy(bus);
            return 1;
        }
        sp_bus_unload_module(bus, SP_MOD_XPBD_BREAKABLE);
        if (sp_bus_active_module_count(bus) != 2 || !sp_bus_is_loaded(bus, SP_MOD_VEHICLES_CMD) || sp_bus_is_loaded(bus, SP_MOD_XPBD_BREAKABLE)) {
            printf("FAIL: Module load/unload mismatch\n");
            sp_bus_destroy(bus);
            return 1;
        }
        printf("    PASS: On-demand load/unload verified (active=%d)\n\n", sp_bus_active_module_count(bus));

        printf("[3] Testing 30 Frames of Zero-CPU Dual-ANE Async HW Chaining + SPCommandPacket...\n");
        SPKernel *rigidK = sp_bus_get_kernel(bus, SP_MOD_RIGID_CMD);
        SPKernel *vehK   = sp_bus_get_kernel(bus, SP_MOD_VEHICLES_CMD);

        {
            const int N = 128;
            __fp16 *rp = (__fp16 *)sp_lock_state_fp16(rigidK, false);
            memset(rp, 0, sp_state_elem_count(rigidK) * sizeof(__fp16));
            for (int i = 0; i < N; i++) rp[1 * N + i] = (__fp16)-50.0f;
            rp[0 * N + 0] = (__fp16)0.25f;
            rp[1 * N + 0] = (__fp16)-2.10f;
            rp[2 * N + 0] = (__fp16)0.15f;
            rp[6 * N + 0] = (__fp16)0.35f;
            rp[7 * N + 0] = (__fp16)1.0f;
            sp_unlock_state_fp16(rigidK, false);

            const int VN = 32;
            __fp16 *vp = (__fp16 *)sp_lock_state_fp16(vehK, false);
            memset(vp, 0, sp_state_elem_count(vehK) * sizeof(__fp16));
            for (int i = 0; i < VN; i++) {
                vp[0 * VN + i] = (__fp16)((i - 16) * 2.5f);
                vp[1 * VN + i] = (__fp16)-1.95f;
                vp[2 * VN + i] = (__fp16)0.0f;
                vp[9 * VN + i] = (__fp16)1.0f;
            }
            vp[0 * VN + 0] = (__fp16)0.0f;
            vp[1 * VN + 0] = (__fp16)-1.85f;
            vp[2 * VN + 0] = (__fp16)0.0f;
            sp_unlock_state_fp16(vehK, false);
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLSharedEvent> ev0 = [dev newSharedEvent];
        id<MTLSharedEvent> ev1 = [dev newSharedEvent];
        id<MTLSharedEvent> evGpu = [dev newSharedEvent];
        uint64_t seq0 = 0, seq1 = 0, gpuSeq = 0;

        sp_reset_cpu_state_lock_count();

        SPCommandPacket cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.gravity_y = -9.8f;
        cmd.dt_scale = 1.0f;
        cmd.throttle = 1.0f;
        cmd.steer = 0.0f;
        cmd.brake = 0.0f;
        cmd.flags = 1.0f;
        sp_bus_set_command(bus, &cmd);

        double submitSumUs = 0.0;
        const int frames = 30;
        for (int f = 0; f < frames; f++) {
            if (f == 10) {
                cmd.gravity_y = 0.0f;
                cmd.blast_x = 0.0f;
                cmd.blast_y = -2.3f;
                cmd.blast_z = 0.0f;
                cmd.blast_power = 42.0f;
                cmd.blast_radius = 0.5f;
                sp_bus_set_command(bus, &cmd);
            } else if (f == 12) {
                cmd.blast_power = 0.0f;
                sp_bus_set_command(bus, &cmd);
            }

            uint64_t s0 = mach_absolute_time();
            bool ok = sp_bus_step_async_metal(
                bus,
                SP_MOD_RIGID_CMD, 2, (__bridge void *)ev0, &seq0,
                SP_MOD_VEHICLES_CMD, 2, (__bridge void *)ev1, &seq1,
                gpuSeq > 0 ? (__bridge void *)evGpu : NULL, gpuSeq,
                err, sizeof(err)
            );
            uint64_t s1 = mach_absolute_time();
            if (!ok) { printf("FAIL async step frame %d: %s\n", f, err); sp_bus_destroy(bus); return 1; }
            if (f >= 5) submitSumUs += ns_to_us(s1 - s0, tb);

            id<MTLCommandBuffer> cb = [q commandBuffer];
            [cb encodeWaitForEvent:ev0 value:seq0];
            [cb encodeWaitForEvent:ev1 value:seq1];
            gpuSeq++;
            [cb encodeSignalEvent:evGpu value:gpuSeq];
            [cb commit];
        }

        uint64_t cpuLocksDuringRun = sp_get_cpu_state_lock_count();

        id<MTLCommandBuffer> drain = [q commandBuffer];
        [drain encodeWaitForEvent:evGpu value:gpuSeq];
        [drain commit];
        [drain waitUntilCompleted];

        const __fp16 *rpOut = (const __fp16 *)sp_lock_state_fp16(rigidK, true);
        float rx = (float)rpOut[0 * 128 + 0], ry = (float)rpOut[1 * 128 + 0], rz = (float)rpOut[2 * 128 + 0];
        float rvy = (float)rpOut[4 * 128 + 0];
        sp_unlock_state_fp16(rigidK, true);

        const __fp16 *vpOut = (const __fp16 *)sp_lock_state_fp16(vehK, true);
        float vpz = (float)vpOut[2 * 32 + 0], vvz = (float)vpOut[5 * 32 + 0];
        sp_unlock_state_fp16(vehK, true);

        double avgSubmitUs = submitSumUs / (frames - 5);
        printf("    CPU state locks over %d frames: %llu (target: 0!)\n", frames, (unsigned long long)cpuLocksDuringRun);
        printf("    Avg non-blocking Dual-ANE submit (4 chained dispatches): %.1f us/frame\n", avgSubmitUs);
        printf("    On-ANE Nuke + Zero-G rigid body[0]: pos=(%.2f, %.2f, %.2f) vy=%.2f m/s\n", rx, ry, rz, rvy);
        printf("    On-ANE Throttle vehicle[0]: z=%.2f m vz=%.2f m/s\n", vpz, vvz);
        if (cpuLocksDuringRun != 0 || ry < -1.0f || rvy < 2.0f || fabsf(vpz) < 0.15f) {
            printf("FAIL: Zero-CPU command packet physics assertion failed!\n");
            sp_bus_destroy(bus);
            return 1;
        }
        printf("    PASS: 0 CPU state locks, on-ANE nuke + zero-G + vehicle driving verified!\n\n");
        sp_bus_destroy(bus);

        printf("[4] Testing Aligned Neural SDF Terrain Surface (B3[0] = +0.35 fix)...\n");
        SPKernel *nsdf = sp_create_neural_sdf_3d(64, 1.0f / 120.0f, 5.2f, 9.8f, err, sizeof(err));
        if (!nsdf) { printf("FAIL nsdf compile: %s\n", err); return 1; }
        {
            __fp16 *np = (__fp16 *)sp_lock_state_fp16(nsdf, false);
            memset(np, 0, sp_state_elem_count(nsdf) * sizeof(__fp16));
            for (int i = 0; i < 64; i++) np[1 * 64 + i] = (__fp16)5.0f;
            np[0 * 64 + 0] = (__fp16)0.0f;
            np[1 * 64 + 0] = (__fp16)0.5f;
            np[2 * 64 + 0] = (__fp16)0.0f;
            np[6 * 64 + 0] = (__fp16)0.20f;
            np[7 * 64 + 0] = (__fp16)1.0f;
            sp_unlock_state_fp16(nsdf, false);
        }
        for (int s = 0; s < 240; s++) sp_step(nsdf, err, sizeof(err));
        const __fp16 *npOut = (const __fp16 *)sp_lock_state_fp16(nsdf, true);
        float nx = (float)npOut[0 * 64 + 0];
        float ny = (float)npOut[1 * 64 + 0];
        float nz = (float)npOut[2 * 64 + 0];
        sp_unlock_state_fp16(nsdf, true);
        sp_destroy_kernel(nsdf);

        const float freqX[8] = {0.45f, 0.00f, 0.45f, 0.45f, 0.90f, 0.00f, 0.30f, 0.60f};
        const float freqZ[8] = {0.00f, 0.45f, 0.45f,-0.45f, 0.00f, 0.90f, 0.60f,-0.30f};
        const float ampH[8]  = {0.42f, 0.38f, 0.22f,-0.18f, 0.12f, 0.10f, 0.14f,-0.10f};
        float waveS = 0.0f;
        for (int k = 0; k < 8; k++) waveS += ampH[k] * sinf(freqX[k] * nx + freqZ[k] * nz);
        float expectedCanyonY = -0.35f - 1.15f * (cosf(0.18f * nx) + cosf(0.18f * nz)) + waveS + 0.20f;
        float errY = fabsf(ny - expectedCanyonY);
        printf("    Sphere settled at (%.2f, %.3f, %.2f) | visual canyon + radius = %.3f (delta=%.3f m)\n",
               nx, ny, nz, expectedCanyonY, errY);
        if (errY > 0.15f) {
            printf("FAIL: Neural SDF surface still misaligned (delta=%.3f m)!\n", errY);
            return 1;
        }
        printf("    PASS: Neural SDF physics surface matches visual canyon geometry!\n\n");

        printf("ALL M1 ZERO-CPU FOUNDATION GATES PASSED!\n");
        return 0;
    }
}
