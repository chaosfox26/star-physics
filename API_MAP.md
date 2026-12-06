# Star Physics — Public C11 API Map

Caller-facing reference for the **Star Physics** public C11 SDK (`include/star_physics.h` + `build/libstarphysics.a`). External integrators need only this single header and static library — zero Objective-C, zero Core ML, and zero private Apple headers are required.

> For internal engine architecture, runtime dispatch internals, MIL 1.3 compiler shapes, showcase app modes, Metal shaders, and verification targets, see [CODE_MAP.md](CODE_MAP.md).
>
> **Pure Physics Scope:** Star Physics focuses exclusively on physical simulation on the Apple Neural Engine. Optional Direct-ANE graphics, lighting, atmospheric rendering, and post-processing filters (such as sky cloud lighting, shadow moment pre-filtering, SSAO, and multi-scale bloom) live in the companion add-on library **Star Physics FX** (`libstarphysics_fx.a`), designed to link side-by-side over the same zero-copy `IOSurface` / `MTLSharedEvent` pipeline.

---

## 1. Quick-Start Integration

- **Header:** `#include "star_physics.h"` (strict C11 & C++17 `-Wall -Wextra -Wpedantic` clean; self-contained, including only `<stddef.h>`, `<stdint.h>`, `<stdbool.h>`).
- **Build static libraries:** `make lib` → `build/libstarphysics.a` (macOS Direct ANE + optional CoreML ANE test backend); `make lib-ios` → `build/ios/libstarphysics_ios.a` (iOS 26.0+ `arm64` public CoreML ANE backend with zero private frameworks).
- **Link flags (headless C11/C++):**
  ```bash
  clang -std=c11 app.c build/libstarphysics.a -lc++ -lobjc \
    -framework Foundation -framework IOSurface -framework IOKit -o app
  ```
- **Optional Metal interop:** Add `-framework Metal` when passing `id<MTLSharedEvent>` (`__bridge void *`) to async functions or wrapping `sp_get_zero_copy_buffers()` pointers with `newBufferWithBytesNoCopy:`.
- **Minimum Hardware & OS:** Apple Silicon Mac with ANE generation `h16+` (queryable at runtime via `sp_get_runtime_status().min_supported_generation`) running macOS with `AppleNeuralEngine.framework` (MIL 1.3 / `ios18` opset). Legacy silicon (`< h16`), Intel Macs, and non-Apple platforms fail closed during `sp_init()`. Not eligible for Mac App Store distribution (direct/notarized native macOS builds only).

---

## 2. Stability Tiers & Global Contracts

### 2.1 Stability Tiers

| Tier | Scope | Compatibility Expectation |
|---|---|---|
| **Stable Core** | Runtime lifecycle, hardware/status diagnostics, kernel execution & sync, zero-copy buffer access, core rigid/OBB/trimesh/raycast/sweep/joint/vehicle/XPBD/CCD/cloth/wave/fluid/hair/particle/ragdoll/N-body/Double-FP16/Bitonic solvers, `SPTiledWorld`, `SPParticleStream`, and `SPWorldBus`. | Public C11 ABI & behavioral contracts preserved across minor releases; breaking changes require explicit opt-in. |
| **Experimental / Lab** | Specialized continuum, material fracture, peridynamics, 3D volumetric fog, 3D compressible Euler shockwave, wet-body/wet-cloth/wet-hair/acoustic solvers, Neural SDF, and Milestone-5 theoretical moonshot solvers (Multigrid, QTT, Koopman/pHNN, Parareal, Radiative GI). | Hardware-verified on ANE, but parameter tuning, channel layouts, or solver signatures may evolve across releases. |
| **Internal-Only** | Engine/runtime transport and MIL compiler headers under `engine/`. | Never include directly from external callers; see [CODE_MAP.md](CODE_MAP.md). |

### 2.2 Global Ownership, Error, Stride & Thread-Safety Rules

1. **Ownership & Lifetime:**
   - Every `sp_create_*`, `sp_tiled_create`, `sp_particle_stream_create`, and `sp_bus_create` allocates and returns an opaque handle owned by the caller. Release with the matching `sp_destroy_kernel`, `sp_tiled_destroy`, `sp_particle_stream_destroy`, or `sp_bus_destroy`. All destroy functions safely accept `NULL` (no-op).
   - Borrowed pointers returned by `sp_tiled_kernel`, `sp_particle_stream_chunk_kernel`, `sp_bus_get_kernel`, `sp_get_zero_copy_buffers`, `sp_get_zero_copy_iosurfaces`, and `sp_get_aux_output_surface` remain valid only while their parent container/kernel is alive; never destroy borrowed `SPKernel *` handles directly.
   - Input arrays (`tris`, `joints`, `obstacles`, `lanes`, `cmd`, `manifest`, `cfg`, `specs`) are borrowed only for the duration of the call.
   - `sp_bind_ext_input_surface(k, surf)` retains `surf` internally (`CFRetain`) until replaced, unbound via `sp_bind_ext_input_surface(k, NULL)`, or `sp_destroy_kernel(k)` is called. Auxiliary output surfaces (`b_aux`) are single-buffered per producer kernel, so linked producer→consumer pairs must serialize via a hardware shared-event dependency (e.g., same async chain lane) rather than pipelining producer step `t+1` concurrently against consumer step `t`.
   - Borrowed `MTLSharedEvent` pointers (`void *`) passed to async APIs must remain retained by the caller until the signaled sequence value has completed on hardware.
2. **Error Semantics:**
   - Optional `err_buf` / `err_size` pairs accept `NULL` or `0`; when non-`NULL` and `err_size > 0`, failed calls write a NUL-terminated diagnostic string.
   - Constructors return `NULL` on invalid/non-finite/out-of-range inputs or ANE compilation failure.
   - Stepping functions return `< 0.0` (microseconds APIs) or `false` (bool APIs) on failure.
   - Batched async scheduling (`sp_bus_step_lanes_async_metal`, `sp_bus_step_async_metal`) pre-validates all lane descriptors, modules, event handles, aliasing rules, and cumulative sequence bounds upfront, leaving caller `io_seq` counters 100% unchanged on any validation rejection. If an ANE firmware submission error occurs mid-chain after earlier steps/lanes already submitted to hardware, `*io_seq` reflects the exact number of submitted steps so callers stay synchronized with hardware.
3. **32-Element Tensor Stride Alignment:**
   - Several constructors pad body/grid widths up to multiples of `32` (`>= 32`) for ANE DMA alignment. Callers using `sp_write_state_f32`, `sp_read_state_f32`, or `sp_lock_state_fp16` should always query `sp_state_elem_count(k)` to confirm the allocated FP16 element count.
4. **Thread Safety:**
   - `sp_init()`, `sp_get_runtime_status()`, `sp_get_hardware_info()`, `sp_poll_ane_power_n()`, `sp_poll_ane_power()`, `sp_get_cache_stats()`, `sp_get_cpu_state_lock_count()`, and `sp_reset_cpu_state_lock_count()` are safe to call from any thread.
   - Distinct `SPKernel *` handles may be compiled or stepped concurrently across threads (compilation serializes internal compiler state automatically; execution runs concurrently across hardware ANEs).
   - A single `SPKernel *`, `SPTiledWorld *`, `SPParticleStream *`, or `SPWorldBus *` handle is **not** thread-safe for concurrent mutation/stepping; serialize calls on the same handle externally (and do not issue `sp_step_dual*` concurrently on the same kernel from multiple threads). Command ring depth supports up to 8 queued `sp_write_cmd` / `sp_bus_set_command` updates in flight before reusing the oldest slot.

---

## 3. Public Types & Enums (`include/star_physics.h`)

| Symbol | Kind | Tier | Ownership & Contract |
|---|---|---|---|
| `SPKernel` | Opaque handle | Stable Core | Owns compiled ANE program, ping-pong FP16 `IOSurface` state pair, optional 8-slot command ring, optional external input binding (`c_ext`), and optional single-buffered auxiliary output (`b_aux`). Freed via `sp_destroy_kernel()`. |
| `SPTiledWorld` | Opaque handle | Stable Core | Owns spatial-tiled `SPKernel` + tile grid metadata (`<= 64` tiles, `<= 4096` bodies/tile). Freed via `sp_tiled_destroy()`. |
| `SPParticleStream` | Opaque handle | Stable Core | Owns `num_chunks` colliding particle `SPKernel`s stepped in Dual-ANE pairs. Freed via `sp_particle_stream_destroy()`. |
| `SPWorldBus` | Opaque handle | Stable Core | Owns up to 36 lazy-compiled `SPModuleKind` kernels + shared 8-slot command `IOSurface` ring. Freed via `sp_bus_destroy()`. |
| `SPCommandPacket` | Value struct (16 `float`s) | Stable Core | Live zero-recompile control payload: `gravity_y`, `dt_scale`, `blast_x/y/z`, `blast_power`, `blast_radius`, `quake_amp`, `quake_phase`, `throttle`, `steer`, `brake`, `wind_x/y/z`, `flags` (clamped `[0.0, 1.0]` linear blend weight for player-0 control override in `SP_MOD_VEHICLES_CMD`: `0.0` = state-driven, `1.0` = full command override; also drives `SP_MOD_CHARACTER_MOTION_3D`, `SP_MOD_COMBAT_DYNAMICS_3D`, `SP_MOD_WEATHER_SIM_3D`, and `SP_MOD_ECOSYSTEM_BOIDS_3D` with `0` CPU state locks). Caller-owned stack/value struct. |
| `SPModuleKind` | Enum (`0..35`, `SP_MOD_COUNT = 36`) | Stable Core (0–3, 5–17, 32–35) / Experimental (4, 18–31) | Identifies modules inside `SPWorldBus`: `SP_MOD_RIGID_CMD` (0), `SP_MOD_XPBD_BREAKABLE` (1), `SP_MOD_OBB` (2), `SP_MOD_VEHICLES_CMD` (3), `SP_MOD_NEURAL_SDF` (4), `SP_MOD_PARTICLES` (5), `SP_MOD_HAIR` (6), `SP_MOD_FLUID` (7), `SP_MOD_BLAST` (8), `SP_MOD_CLOTH` (9), `SP_MOD_SOFTBODY` (10), `SP_MOD_WAVE` (11), `SP_MOD_NBODY` (12), `SP_MOD_RAGDOLLS` (13), `SP_MOD_CCD_BULLETS` (14), `SP_MOD_DYNAMIC_TRIMESH` (15), `SP_MOD_DOUBLE_FP16_STACK` (16), `SP_MOD_BITONIC_BROADPHASE` (17), `SP_MOD_CONTINUUM_25D` (18), `SP_MOD_MATERIAL_FRACTURE` (19), `SP_MOD_PERIDYNAMIC_SHELL` (20), `SP_MOD_VOLUMETRIC_FOG_3D` (21), `SP_MOD_SHOCKWAVE_EULER_3D` (22), `SP_MOD_WET_BODY_FILM` (23), `SP_MOD_WET_CLOTH` (24), `SP_MOD_WET_HAIR` (25), `SP_MOD_ACOUSTIC_DIFFRACTION` (26), `SP_MOD_NEURAL_MULTIGRID` (27), `SP_MOD_QTT_DIFFUSION_128` (28), `SP_MOD_KOOPMAN_PHNN` (29), `SP_MOD_PARAREAL_FINE` (30), `SP_MOD_RADIATIVE_GI` (31), `SP_MOD_CHARACTER_MOTION_3D` (32, lazy-loaded via `sp_bus_load_module`), `SP_MOD_COMBAT_DYNAMICS_3D` (33, lazy-loaded via `sp_bus_load_module`), `SP_MOD_WEATHER_SIM_3D` (34, lazy-loaded via `sp_bus_load_module`), `SP_MOD_ECOSYSTEM_BOIDS_3D` (35, lazy-loaded via `sp_bus_load_module`). |
| `SPSceneManifest` | Value struct | Stable Core | `SPWorldBus` declarative config (`module_mask` covering legacy bits `0..31`, `dt`, `half_arena`, `floor_y`, `gravity`, per-module sizes; modules `32..35` load via `sp_bus_load_module()`). Initialize via `sp_scene_manifest_default()`. |
| `SPHardwareInfo` | Value struct | Stable Core | Snapshot of `has_ane`, `num_anes`, `num_ane_cores`, `architecture[64]`, `ane0_power`, `ane1_power`. Returned by value. |
| `SPRuntimeStatus` | Value struct | Stable Core | Upfront probe summary: `runtime_ready`, `hw_fences_supported`, `hw_fence_fallback_active`, `detected_generation`, `min_supported_generation`, `architecture[64]`, `diagnostic[256]`, `fence_diagnostic[256]`. Returned by value. |
| `SPBusLaneDispatch` | Value struct | Stable Core | One async lane descriptor for `sp_bus_step_lanes_async_metal`: `{SPModuleKind module, int steps, void *signal_event, uint64_t *io_seq}`. |
| `SPTriangle3D` | Value struct (`float v0[3], v1[3], v2[3]`) | Stable Core | 3D triangle vertices (compile-time `sizeof` + `offsetof` verified). Degenerate/non-finite/out-of-range triangles are skipped during mesh baking. |
| `SPColliderSphere` | Value struct (`float cx, cy, cz, radius`) | Stable Core | 3D sphere obstacle. Center coordinates must be finite (`|c| <= 16000`), `0 <= radius <= 250`. |
| `SPJoint3D` | Value struct (`int body_a, body_b; float rest_len, stiffness, damping`) | Stable Core | Spring/damper joint between `body_a` and `body_b`. All floats must be finite, non-negative, and FP16-safe (`rest_len <= 16000`, `stiffness * dt <= 16000`, `damping * dt <= 16000`). |
| `SPPlaneLayout` | Value struct (`size_t width, height, channels, row_bytes, plane_bytes, total_bytes`) | Stable Core | Byte-stride layout descriptor populated by `sp_get_plane_layout()` for zero-copy Metal `MTLPixelFormatR16Float` 2D texture views over ping-pong ANE buffers. |
| `SPFoliageSpec` | Value struct (`spawn_x/y/z`, `fall_speed`, `flutter_amp`, `flutter_freq`, `wind_drag`, `phase`, `settle_lifetime`, `lift_threshold`) | Experimental / Lab | Per-particle baked parameters for `sp_create_foliage_drift_3d` (compile-time `sizeof` + `offsetof` verified). All fields must be finite; `phase` is wrapped modulo `2π` during packing. |
| `SPFoliageConfig` | Value struct (`dt`, `pond_cx/cz`, `pond_rx/rz`, `water_y`, `wave_half_extent`, `bank_base_y`, `bridge_half_x/z`, `bridge_base_y`, `bridge_arch_y`, `world_half_x/z`, `air_drag`, `water_drift_scale`) | Experimental / Lab | Scene geometry and aerodynamic config for `sp_create_foliage_drift_3d` (compile-time `sizeof` + `offsetof` verified). All fields must be finite and within FP16-safe bounds (`dt ∈ (0, 0.25]`, `|pond_c| <= 200`, `pond_r ∈ (0.1, 100]`, `|water_y|, |bank_base_y|, |bridge_base_y|, |bridge_arch_y| <= 50`, `world_half ∈ (1, 200]`). |
| `SPCharacterMotionConfig` | Value struct (22 `float`s) | Stable Core | Config for `sp_create_character_motion_3d` (compile-time `sizeof` + `offsetof` verified; initialize via `sp_character_motion_config_default()`): `dt`, `gravity`, `half_arena`, `base_speed`, `ground_accel`, `ground_brake`, `air_accel`, `air_drag`, `jump_velocity`, `double_jump_velocity`, `max_air_jumps`, `min_walkable_ny`, `slope_uphill_penalty`, `min_uphill_scale`, `dodge_speed/duration/drag`, `lunge_speed/duration/drag`, `water_drag`, `water_speed_penalty`. |
| `SPCombatDynamicsConfig` | Value struct (21 `float`s) | Stable Core | Config for `sp_create_combat_dynamics_3d` (compile-time `sizeof` + `offsetof` verified; initialize via `sp_combat_dynamics_config_default()`): `dt`, `gravity`, `half_arena`, `knockback_speed/duration/friction`, `pull_max_speed/duration/stop_radius`, `launch_horiz_speed/vert_speed/recovery_duration/land_friction`, `air_drag`, `parry_recoil_speed/stagger_duration`, `ribbon_stiffness/damping/coupling/gravity/max_len`. |
| `SPWeatherSimConfig` | Value struct (19 `float`s) | Stable Core | Config for `sp_create_weather_sim_3d` (compile-time `sizeof` + `offsetof` verified; initialize via `sp_weather_sim_config_default()`): `dt`, `domain_half_xz`, `domain_height`, `ground_y`, `rain_fall_speed`, `snow_fall_speed`, `hail_fall_speed`, `hail_bounce`, `air_drag`, `gust_turbulence`, `tornado_swirl`, `tornado_updraft`, `wetness_rate`, `dry_rate`, `snow_accum_rate`, `snow_melt_rate`, `drought_rate`, `charge_rate`, `blend_rate`. |
| `SPEcosystemBoidsConfig` | Value struct (21 `float`s) | Stable Core | Config for `sp_create_ecosystem_boids_3d` (compile-time `sizeof` + `offsetof` verified; initialize via `sp_ecosystem_boids_config_default()`): `dt`, `half_world`, `aerial/aquatic/insect/land_speed`, `max_accel`, `tether_stiffness`, `orbit_strength`, `flee_radius/strength`, `curiosity_strength`, `shelter_strength`, `aerial/aquatic/insect_min/max_y`, `land_max_y`, `phase_rate`. |
| `SPWeightBlob` | Value struct (`const char *virtual_path; const uint8_t *data; size_t size`) | Stable Core | Borrowed MIL weight blob descriptor for custom MIL compilation (`sp_compile_mil_ex`), canonical SHA-256 hashing (`sp_coreml_compute_model_key`), and offline MIL capture (`SPMilCaptureInfo`). |
| `SPMilCaptureInfo` | Value struct (`model_key_hex`, `mil_text`, `mil_text_bytes`, `weights`, `num_weights`, `state/cmd/ext_in/aux_out_elems_fp16`) | Stable Core | Read-only payload delivered to `SPMilCaptureCallback` when capturing generated MIL graphs + weights for offline AOT `.mlmodelc` compilation. Valid only for the duration of the callback. |

---

## 4. Runtime Lifecycle, Diagnostics & Telemetry (10 functions — Stable Core)

| Function | Preconditions & Parameters | Return & Error Contract | Thread Safety |
|---|---|---|---|
| `bool sp_init(void)` | None. Idempotent after first call. | Returns `true` iff `AppleNeuralEngine.framework`, required selectors, and `h16+` floor pass. On `false`, inspect `sp_get_runtime_status().diagnostic`. | Thread-safe |
| `SPRuntimeStatus sp_get_runtime_status(void)` | None (automatically runs one-time runtime init if not yet initialized). | Returns snapshot by value with NUL-terminated `architecture`, `diagnostic`, and `fence_diagnostic`. | Thread-safe |
| `SPHardwareInfo sp_get_hardware_info(void)` | None (automatically initializes runtime if needed; returns zeroed info on failure). | Returns hardware/power snapshot by value. | Thread-safe |
| `int sp_poll_ane_power_n(int *out_states, int max_states)` | `out_states` may be `NULL` when `max_states <= 0` to query node count only. | Writes up to `max_states` power states (padding unused entries with `-1`); returns total discovered ANE IORegistry nodes (`>= 0`). | Thread-safe |
| `void sp_poll_ane_power(int *ane0, int *ane1)` | Either output pointer may be `NULL`. | Writes ANE0/ANE1 power state (`-1` if absent). | Thread-safe |
| `bool sp_verify_fail_closed(char *msg_buf, size_t msg_size)` | None (`msg_buf` optional; auto-initializes runtime). | Returns `true` iff deliberately invalid MIL is rejected by the ANE compiler without silent CPU fallback. | Thread-safe |
| `void sp_set_mil_capture_hook(SPMilCaptureCallback cb, void *user_ctx, bool intercept_compile)` | `cb` may be `NULL` to clear hook. | Registers an optional callback invoked inside `sp_compile_mil_ex` / `sp_create_*` with exact MIL + weights + canonical SHA-256 key; when `intercept_compile` is `true`, returns `NULL` without compiling for offline AOT packaging. | Thread-safe |
| `bool sp_coreml_compute_model_key(const char *mil_text, const SPWeightBlob *weights, size_t num_weights, char *out_hex, size_t out_hex_size)` | `mil_text != NULL`, `out_hex != NULL`, `out_hex_size >= 65`, `(num_weights == 0 || weights != NULL)`. | Computes canonical 64-lowercase-hex SHA-256 (`SP_COREML_V1\n`, weights sorted by `virtual_path`) matching precompiled `<key>.mlmodelc` filenames. | Thread-safe |
| `void sp_coreml_set_model_dir(const char *dir)` | `dir` may be `NULL` or `""` to revert to bundle `models/` discovery. | Sets custom directory searched first for precompiled `<key>.mlmodelc` and `models_manifest.json` on the public CoreML ANE backend. | Thread-safe |
| `bool sp_coreml_verify_compute_plan(const char *mlmodelc_path, char *err_buf, size_t err_size)` | `mlmodelc_path != NULL` pointing to a compiled `.mlmodelc` directory. | Runs public CoreML `MLComputePlan` with `MLComputeUnitsCPUAndNeuralEngine`, failing loudly (`false`) if any scheduled compute op drops off the Apple Neural Engine. | Thread-safe |

---

## 5. Kernel Execution, Sync, Command & Zero-Copy Access (24 functions — Stable Core)

| Function | Preconditions & Parameters | Return & Error Contract | Ownership / Thread Safety |
|---|---|---|---|
| `SPKernel *sp_compile_mil_ex(const char *mil_text, const SPWeightBlob *weights, size_t num_weights, size_t state_elems_fp16, size_t cmd_elems_fp16, size_t ext_in_elems_fp16, size_t aux_out_elems_fp16, char *err_buf, size_t err_size)` | `mil_text != NULL`, `state_elems_fp16 > 0`, `(num_weights == 0 || weights != NULL)`. | Compiles/loads a custom MIL 1.3 graph with optional command (`b_cmd`), external input (`c_ext`), and aux output (`b_aux`) surfaces on the active ANE backend. | Returns caller-owned `SPKernel *` (`NULL` on error). |
| `void sp_destroy_kernel(SPKernel *k)` | `k` may be `NULL`. Caller must finish all in-flight GPU/ANE work and drop any Metal no-copy wrappers before calling. | Frees `k` and its owned surfaces/model. | Transfers ownership back to SDK; do not use `k` concurrently. |
| `double sp_step(SPKernel *k, char *err_buf, size_t err_size)` | `k != NULL`. | Returns wall time in µs (`>= 0.0`) on success, `< 0.0` on error (`err_buf` populated). Advances ping-pong buffer index. | Serialize per `k`. |
| `double sp_step_dual(SPKernel *k0, SPKernel *k1, double *us0, double *us1)` | Both `k0 != NULL` and `k1 != NULL`; `us0`/`us1` optional. | Steps `k0` and `k1` concurrently (1 step each); returns total wall µs (`>= 0.0`) or `< 0.0` if either handle is `NULL` or fails. | Do not access `k0` or `k1` concurrently elsewhere. |
| `double sp_step_dual_multi(SPKernel *k0, int steps0, SPKernel *k1, int steps1, double *us0, double *us1)` | `steps0 >= 0`, `steps1 >= 0`; `steps0 > 0` requires `k0 != NULL`; `steps1 > 0` requires `k1 != NULL`. | Runs `steps0`/`steps1` concurrently (`0` steps on both returns `0.0`); returns total wall µs (`>= 0.0`) or `< 0.0` on invalid args/failure. | Same as `sp_step_dual`. |
| `bool sp_step_async_metal(SPKernel *k, void *signal_mtl_shared_event, uint64_t signal_value, void *wait_mtl_shared_event, uint64_t wait_value, char *err_buf, size_t err_size)` | `k != NULL`; `signal_mtl_shared_event` optional (`__bridge void *` to `id<MTLSharedEvent>`, or `NULL` for wait-only/fire-and-forget); `wait_mtl_shared_event` optional. | Returns `true` when queued (or completed via Direct-ANE sync fallback if `hw_fence_fallback_active`); `false` on error. | Borrowed Metal events must stay alive until `signal_value` completes. Serialize per `k`. |
| `bool sp_step_async_chain_metal(SPKernel *k, int steps, void *lane_mtl_shared_event, uint64_t *io_lane_seq, void *gpu_done_mtl_shared_event, uint64_t gpu_wait_value, char *err_buf, size_t err_size)` | `k != NULL`, `steps >= 1`, `lane_mtl_shared_event != NULL`, `io_lane_seq != NULL`, `*io_lane_seq <= UINT64_MAX - steps`. | Rejects `steps < 1` or overflow atomically without mutating `*io_lane_seq`. On `true`, `*io_lane_seq` advances by `steps`; on mid-chain firmware error, `*io_lane_seq` reflects submitted steps. | Borrowed events; serialize per `k` and `io_lane_seq`. |
| `void sp_write_cmd(SPKernel *k, const SPCommandPacket *cmd)` | `k != NULL`, `cmd != NULL` (no-op if either is `NULL` or kernel has no command input). | Packs and writes 16 floats to FP16 into next command ring buffer. | Borrows `cmd`; serialize per `k`. |
| `void sp_write_cmd_f32(SPKernel *k, const float *cmd_f32, size_t count)` | `k != NULL`, `cmd_f32 != NULL`, `count > 0` (no-op otherwise or if kernel lacks `b_cmd`). | Writes arbitrary-width FP32 command vector (converted to FP16, zero-padded to `cmd_elems`) into the next command ring slot for custom/batched kernels. | Borrows `cmd_f32`; serialize per `k`. |
| `void sp_get_cache_stats(uint64_t *hits, uint64_t *misses)` | Either output pointer may be `NULL`. | Writes compiled-kernel cache hit/miss counters. | Thread-safe |
| `uint64_t sp_get_cpu_state_lock_count(void)` | None. | Returns cumulative CPU `IOSurfaceLock` count across `sp_lock_state_fp16` / `sp_write_state_f32` / `sp_read_state_f32` / `sp_read_aux_output_f32`. | Thread-safe |
| `void sp_reset_cpu_state_lock_count(void)` | None. | Resets CPU state lock counter to `0`. | Thread-safe |
| `size_t sp_state_elem_count(SPKernel *k)` | `k` may be `NULL`. | Returns FP16 element count of one state buffer (`0` if `k == NULL`). | Read-only safe while `k` is alive. |
| `void *sp_lock_state_fp16(SPKernel *k, bool read_only)` | `k != NULL`. Pair every non-`NULL` return with `sp_unlock_state_fp16(k, read_only)`. | Returns `__fp16 *` (`void *`) to active state buffer, or `NULL` on failure. Increments CPU lock counter. | Serialize per `k`; do not step `k` while locked. |
| `void sp_unlock_state_fp16(SPKernel *k, bool read_only)` | `k != NULL`; `read_only` must match `sp_lock_state_fp16`. | Unlocks active state buffer. | Serialize per `k`. |
| `void sp_write_state_f32(SPKernel *k, const float *src, size_t count)` | `k != NULL`, `src != NULL` (no-op if `count == 0` or pointers `NULL`). Clamps copy to `sp_state_elem_count(k)`. | Converts FP32 → FP16 into active state buffer. | Borrows `src`; serialize per `k`. |
| `void sp_read_state_f32(SPKernel *k, float *dst, size_t count)` | `k != NULL`, `dst != NULL` (no-op if `count == 0` or pointers `NULL`). Clamps copy to `sp_state_elem_count(k)`. | Converts FP16 → FP32 from active state buffer. | Borrows `dst`; serialize per `k`. |
| `void sp_get_zero_copy_buffers(SPKernel *k, void **ptr_a, void **ptr_b, size_t *aligned_bytes, int *current_idx)` | `k` may be `NULL` (zeroes all non-`NULL` outputs); output pointers optional. | Exposes page-aligned ping-pong base pointers A/B, byte size, and active index (`0` or `1`) for Metal `newBufferWithBytesNoCopy:`. | Borrowed pointers valid only until `sp_destroy_kernel(k)`. |
| `void sp_get_zero_copy_iosurfaces(SPKernel *k, void **surf_a, void **surf_b, int *current_idx)` | `k` may be `NULL` (zeroes all non-`NULL` outputs); output pointers optional. | Exposes borrowed `IOSurfaceRef` (`void *`) ping-pong handles A/B and active index (`0` or `1`) for zero-copy GPU/Metal interop. | Borrowed handles valid only until `sp_destroy_kernel(k)`. |
| `bool sp_get_plane_layout(SPKernel *k, int channels, int height, int width, SPPlaneLayout *out)` | `k != NULL`, `out != NULL`, `channels > 0`, `height > 0`, `width > 0`. | Validates overflow bounds and `channels * height * width <= sp_state_elem_count(k)`, populating FP16 `row_bytes`, `plane_bytes`, and `total_bytes` for zero-copy `MTLTexture` plane views (zeroes `*out` on `false`). | Read-only safe while `k` is alive. |
| `void *sp_get_aux_output_surface(SPKernel *k)` | `k` may be `NULL`. | Returns borrowed `IOSurfaceRef` (`void *`) of `k`'s single-buffered auxiliary output (`b_aux`), or `NULL` if `k == NULL` or `k` has no aux output. | Borrowed handle valid only until `sp_destroy_kernel(k)`. |
| `bool sp_bind_ext_input_surface(SPKernel *k, void *io_surface_ref)` | `k != NULL` with external input (`c_ext`); `io_surface_ref` is an `IOSurfaceRef` with sufficient byte size, or `NULL` to unbind back to the zeroed default surface. | Retains `io_surface_ref` (or unbinds on `NULL`) and invalidates cached sync requests; returns `false` if `k` lacks `c_ext` or `io_surface_ref` is undersized. | Retains surface until replaced/unbound/destroyed; serialize per `k`. |
| `bool sp_link_kernels(SPKernel *producer, SPKernel *consumer)` | Both non-`NULL`, `producer != consumer`, `producer` has `b_aux` with element count `>= consumer`'s `c_ext` element count (`> 0`). | Binds `producer`'s `b_aux` `IOSurface` directly into `consumer`'s `c_ext` input for zero-CPU NPU-to-NPU coupling; returns `false` on mismatch or self-link. | Serialize producer→consumer via shared-event dependency; unbind or destroy `consumer` before `producer`. |
| `void sp_read_aux_output_f32(SPKernel *k, float *dst, size_t count)` | `k != NULL` with `b_aux`, `dst != NULL`, `count > 0` (no-op otherwise). | Converts FP16 → FP32 from `b_aux` (clamped to aux element count); increments CPU lock counter (diagnostics/tests only). | Borrows `dst`; serialize per `k`. |

---

## 6. Direct Kernel Constructors & Config Helpers (`sp_create_*`, 48 constructors + 4 config helpers)

All constructors allocate and return a caller-owned `SPKernel *` (`NULL` on invalid/non-finite/out-of-range inputs or ANE compile failure, writing a NUL-terminated reason into `err_buf` when supplied). Free every non-`NULL` result with `sp_destroy_kernel()`. Unless noted, `dt > 0`, `half_arena > 0`, grid/body counts `> 0`, and all float arguments must be finite.

### 6.1 Stable Core Solvers (31 constructors + 4 config helpers)

| Constructor | Exact Parameter Bounds & Alignment |
|---|---|
| `sp_create_obb_3d(num_boxes, dt, half_arena, floor_y, gravity, err_buf, err_size)` | `1 <= num_boxes <= 1024` (exact width, not padded); 3D OBBs + quaternion torque. |
| `sp_create_trimesh_capsule_3d(num_bodies, tris, num_tris, dt, half_arena, floor_y, gravity, err_buf, err_size)` | `1 <= num_bodies <= 4096`; `0 <= num_tris <= 65536` (`tris != NULL` when `> 0`); invalid/sliver/`|coord| > 4096` triangles skipped during baking. |
| `sp_create_raycast_trimesh_3d(num_rays, tris, num_tris, err_buf, err_size)` | `1 <= num_rays <= 4096`; `0 <= num_tris <= 65536` (`tris != NULL` when `> 0`); invalid/degenerate/`|coord| > 16000` triangles skipped; hits gated to `0.01 < t < 99.5` (miss = `100.0`). |
| `sp_create_raycast_spheres_3d(num_slots, err_buf, err_size)` | `1 <= num_slots <= 2048`; batched 3D ray-vs-sphere LOS (hits `< 99.5`, miss = `100.0`). |
| `sp_create_shape_sweeps_3d(num_slots, err_buf, err_size)` | `1 <= num_slots <= 1024` (padded to 32); 3D Minkowski sphere sweeps & trigger overlaps. |
| `sp_create_joints_3d(num_bodies, joints, num_joints, dt, half_arena, floor_y, gravity, err_buf, err_size)` | `1 <= num_bodies <= 2048` (padded to 32); `0 <= num_joints <= 1048576` (`joints != NULL` when `> 0`); all joint floats finite, non-negative, FP16-safe. |
| `sp_create_vehicles_3d(num_vehicles, dt, half_arena, floor_y, gravity, err_buf, err_size)` | `1 <= num_vehicles <= 1024` (padded to 32); 4-wheel suspension vehicles (state-driven controls). |
| `sp_create_vehicles_cmd_3d(num_vehicles, dt, half_arena, floor_y, gravity, err_buf, err_size)` | `1 <= num_vehicles <= 1024` (padded to 32); 4-wheel vehicles with live `SPCommandPacket` player-0 override (`flags` clamped `[0.0, 1.0]` linear blend weight). |
| `sp_create_xpbd_breakable_3d(num_bodies, xpbd_iters, dt, half_arena, floor_y, gravity, break_strain, err_buf, err_size)` | `1 <= num_bodies <= 1024` (padded to 32), `xpbd_iters > 0` (clamped `1..8`); live breakable `L_mat` joints. |
| `sp_create_ccd_bullets_3d(num_slots, dt, restitution, err_buf, err_size)` | `1 <= num_slots <= 1024` (padded to 32), `dt > 0`; swept slab TOI anti-tunneling. |
| `sp_create_dynamic_trimesh_3d(num_slots, dt, half_arena, floor_y, gravity, err_buf, err_size)` | `1 <= num_slots <= 1024` (padded to 32); runtime-editable `IOSurface` triangle mesh. |
| `sp_create_rigid_bodies_cmd_3d(num_bodies, dt, half_arena, floor_y, err_buf, err_size)` | `1 <= num_bodies <= 2048`; 3D rigid bodies with live `SPCommandPacket` gravity/blast/quake. |
| `sp_create_double_fp16_stack_3d(num_bodies, xpbd_iters, dt, half_arena, floor_y, gravity, err_buf, err_size)` | `1 <= num_bodies <= 2048` (padded to 32), `xpbd_iters` clamped `1..6`; 21-bit Double-FP16 stacker (up to `±1024 m`). |
| `sp_create_bitonic_broadphase_3d(num_bodies, window_radius, dt, half_world, floor_y, gravity, err_buf, err_size)` | `1 <= num_bodies <= 256` (pow2 padded `64..256`), `window_radius` clamped `4..24`. |
| `sp_create_gameplay_3d(num_bodies, dt, half_arena, floor_y, gravity, err_buf, err_size)` | `1 <= num_bodies <= 4096`; deterministic 3D rigid bodies + HP damage + grounding sensor. |
| `sp_create_rigid_bodies_3d(num_bodies, dt, half_arena, floor_y, gravity, err_buf, err_size)` | `1 <= num_bodies <= 4096`; classic `N×N` 3D spheres. |
| `sp_create_particles_3d(batch_tiles, grid_h, grid_w, substeps, dt, half_arena, floor_y, gravity, obstacles, num_obstacles, err_buf, err_size)` | `1 <= batch_tiles <= 64`, `1 <= grid_h <= 2048` (clamped `>= 32`), `1 <= grid_w <= 2048` (padded to 32), `substeps` clamped `1..8`, `num_obstacles >= 0` (`<= 16` baked, `obstacles != NULL` when `> 0`, finite centers `<= 16000`, `0 <= radius <= 250`). |
| `sp_create_hair_3d(segments, num_strands, substeps, dt, gravity, err_buf, err_size)` | `1 <= segments <= 1024`, `1 <= num_strands <= 4096`, `substeps` clamped `1..64`. |
| `sp_create_ragdolls_3d(num_ragdolls, dt, half_arena, floor_y, gravity, err_buf, err_size)` | `1 <= num_ragdolls <= 512` (8 bodies/ragdoll); honors `invm == 0` pinned joints. |
| `sp_create_nbody_3d(num_bodies, dt, grav_const, err_buf, err_size)` | `1 <= num_bodies <= 4096`, `dt > 0`; softened Newtonian `1/r²` gravity. |
| `sp_create_fluid_2d(size, substeps, dt, err_buf, err_size)` | `1 <= size <= 2048`, `dt > 0`, `substeps` clamped `1..64`; 2D Navier-Stokes & RGB dye. |
| `sp_create_softbody_3d(substeps, dt, gravity, floor_y, err_buf, err_size)` | Fixed `32×8×8` volumetric jelly (`substeps` clamped `1..64`, `dt > 0`). |
| `sp_create_cloth_3d(grid_n, substeps, dt, gravity, err_buf, err_size)` | `1 <= grid_n <= 2048`, `dt > 0`, `substeps` clamped `1..64`. |
| `sp_create_wave_2d(size, substeps, err_buf, err_size)` | `1 <= size <= 2048`, `substeps` clamped `1..64`; isotropic wave optics + solid walls. |
| `sp_create_wave_cmd_2d(size, substeps, err_buf, err_size)` | `1 <= size <= 1024` (padded to 32), `substeps` clamped `1..16`; command-driven dual-impulse wave optics (`b_cmd` splashes/wakes) + on-ANE Sobel `(dh/dx, dh/dz)` normals (`[1, 5, S, S]`, `0` CPU locks). |
| `sp_create_pond_wave_2d(size, substeps, damping, c2, ripple_power, ripple_radius, err_buf, err_size)` | `1 <= size <= 1024` (padded to 32), `substeps` clamped `1..8`, `damping ∈ (0.5, 0.9995]`, `c2 ∈ (0.005, 0.35]`, finite `ripple_power` clamped `[0.0, 0.35]`, `ripple_radius ∈ (0.005, 0.5]` (clamped `[0.012, 0.35]`); calm absorbing pond wave solver (`[1, 5, S, S]` + `b_cmd[32]` + `c_ext[32]`) injecting 8 live NPU-to-NPU touchdown ripples from `c_ext` + 2 wakes from `b_cmd` + non-feedback capillary breeze gradient (`quake_amp`/`quake_phase`, `0` CPU locks). |
| `sp_character_motion_config_default()` | Pure helper returning default `SPCharacterMotionConfig` (`dt=1/60`, `gravity=20`, `base_speed=6.0`, `dodge_duration=0.25`, `lunge_duration=0.50`, `max_air_jumps=1`). |
| `sp_combat_dynamics_config_default()` | Pure helper returning default `SPCombatDynamicsConfig` (`dt=1/60`, `gravity=22`, `knockback_duration=0.50`, `pull_stop_radius=1.20`, `launch_recovery_duration=1.0`, `ribbon_max_len=1.50`). |
| `sp_weather_sim_config_default()` | Pure helper returning default `SPWeatherSimConfig` (`dt=1/60`, `domain_half_xz=24`, `domain_height=20`, `rain=14`, `snow=1.6`, `hail=22`, `hail_bounce=0.42`, `tornado_swirl=18`, `charge_rate=0.55`, `blend_rate=2.5`). |
| `sp_ecosystem_boids_config_default()` | Pure helper returning default `SPEcosystemBoidsConfig` (`dt=1/60`, `half_world=256`, `aerial=7.5`, `aquatic=2.2`, `insect=2.8`, `land=3.8`, `max_accel=12`, `flee_radius=9.0`, `curiosity_strength=4.5`, `shelter_strength=4.5`). |
| `sp_create_character_motion_3d(grid_h, grid_w, cfg, err_buf, err_size)` | `1 <= grid_h <= 64`, `1 <= grid_w <= 256` (padded to 32), `grid_h * align32(grid_w) <= 2048`, `cfg` optional (`NULL` uses defaults; non-`NULL` validates finite FP16-safe bounds); batched multi-actor 3D locomotion (`[1, 24, H, W]` + `b_cmd[32]` + optional `c_ext[4*H*W]`): 360° normalized steering, smooth accel/braking, slope projection & steep-slope slide, jump/double-jump gravity, sprint scaling, dodge/lunge impulse decay, air control, water drag (`0` CPU locks). |
| `sp_create_combat_dynamics_3d(grid_h, grid_w, cfg, err_buf, err_size)` | `1 <= grid_h <= 64`, `1 <= grid_w <= 256` (padded to 32), `grid_h * align32(grid_w) <= 2048`, `cfg` optional (`NULL` uses defaults; non-`NULL` validates finite FP16-safe bounds); batched multi-actor 3D combat dynamics (`[1, 24, H, W]` + `b_cmd[32]` → `(a_out, b_aux[4*H*W])`): knockback stumble decay, collision-safe pull clamping, upward+backward launch with ground-contact landing & recovery, parry recoil, radial shockwaves, Backward-Euler ribbon/weapon inertia, exact-resume hitstop time-dilation (`0` CPU locks; links to `character_motion_3d` via `sp_link_kernels`). |
| `sp_create_weather_sim_3d(grid_h, grid_w, cfg, err_buf, err_size)` | `1 <= grid_h <= 64`, `1 <= grid_w <= 256` (padded to 32), `grid_h * align32(grid_w) <= 2048`, `cfg` optional (`NULL` uses defaults; non-`NULL` validates finite FP16-safe bounds); batched 3D regional weather particle & surface-state kernel (`[1, 16, H, W]` + `b_cmd[32]` → `(a_out, b_aux[4*H*W])`): 7 precipitation modes (`clear/rain/storm/snow/hail/blizzard/tornado`), bouncing hailstones, tornado vortex swirl/updraft, wind & gust turbulence, player-centered wraparound, persistent surface `wetness/snow_accum/drought/storm_charge` exported in `b_aux`, smooth blending & exact pause freeze (`0` CPU locks). |
| `sp_create_ecosystem_boids_3d(grid_h, grid_w, cfg, err_buf, err_size)` | `1 <= grid_h <= 64`, `1 <= grid_w <= 256` (padded to 32), `grid_h * align32(grid_w) <= 2048`, `cfg` optional (`NULL` uses defaults; non-`NULL` validates finite FP16-safe bounds and ordered guild altitude bands); batched 3D wildlife ecosystem boids (`[1, 16, H, W]` + `b_cmd[32]` + optional `c_ext[4*H*W]`): 4 guilds (aerial, aquatic, insect, terrestrial), habitat tether/orbit & altitude bands, diurnal/nocturnal rest curve, weather shelter seeking (via `b_cmd` or `sp_link_kernels` from `weather_sim_3d`), smooth player flee/curiosity scatter, unit headings & phase oscillator (`0` CPU locks). |
| `sp_create_blast_2d(size, substeps, err_buf, err_size)` | `1 <= size <= 2048`, `substeps` clamped `1..64`; 2D shockwave/fracture/smoke. |

### 6.2 Experimental / Lab Solvers (17 constructors)

| Constructor | Exact Parameter Bounds & Alignment |
|---|---|
| `sp_create_neural_sdf_3d(num_bodies, dt, half_arena, gravity, err_buf, err_size)` | `1 <= num_bodies <= 1024` (padded to 32); embedded `3→32→32→4` MLP terrain collision world. |
| `sp_create_continuum_25d(grid_size, substeps, dt, repose_tan, err_buf, err_size)` | `1 <= grid_size <= 2048` (padded to 32), `dt > 0`, `substeps` clamped `1..6`; conservative sand/mud/Oobleck + `SPCommandPacket`. |
| `sp_create_material_fracture_3d(num_bodies, xpbd_iters, dt, half_arena, floor_y, gravity, err_buf, err_size)` | `1 <= num_bodies <= 1024` (padded to 32), `xpbd_iters` clamped `1..4`; unified `L_mat+` glass/concrete/steel fracture. |
| `sp_create_peridynamic_shell_25d(grid_size, substeps, break_thresh, err_buf, err_size)` | `1 <= grid_size <= 2048` (padded to 32), `substeps` clamped `1..8`; auto-sleeping 8-neighbor shatter shell. |
| `sp_create_volumetric_fog_3d(grid_xy, grid_z, tau, buoyancy, err_buf, err_size)` | `1 <= grid_xy <= 2048` (padded to 32), `grid_z > 0` (clamped `4..16`), finite `tau` (clamped `>= 0.55`); 3D D3Q15 fog + Schlieren + `SPCommandPacket` (`quake_amp > 0` activates autonomous `z=0` floor emitter with `0` CPU locks; `throttle`/`steer` add optional ambient horizontal breeze clamped to `[-0.08, 0.08]`). |
| `sp_create_shockwave_euler_3d(grid_xy, grid_z, substeps, cfl, err_buf, err_size)` | `1 <= grid_xy <= 2048` (padded to 32), `grid_z > 0` (clamped `4..16`), `cfl > 0`, `substeps` clamped `1..6`; 3D compressible Euler + Schlieren. |
| `sp_create_wet_body_film_3d(grid_size, substeps, grav_flow, evap_rate, drip_thresh, err_buf, err_size)` | `1 <= grid_size <= 2048` (padded to 32), `substeps` clamped `1..6`; UV-atlas film runoff, drip, evaporation & wet friction. |
| `sp_create_wet_cloth_3d(grid_n, substeps, dt, gravity, wick_rate, err_buf, err_size)` | `1 <= grid_n <= 2048` (padded to 32), `dt > 0`, `substeps` clamped `1..6`; capillary wicking, body-cling & stylized wet weight sag. |
| `sp_create_wet_hair_3d(segments, num_strands, neighbor_window, substeps, dt, gravity, clump_strength, err_buf, err_size)` | `segments > 0` (clamped `8..32`), `1 <= num_strands <= 4096` (padded to 32), `neighbor_window` clamped `2..8`, `substeps` clamped `1..4`, `dt > 0`; 100%-NPU self-colliding & wet-clumping hair + `SPCommandPacket`. |
| `sp_create_acoustic_diffraction_25d(grid_size, substeps, err_buf, err_size)` | `1 <= grid_size <= 2048` (padded to 32), `substeps` clamped `1..8`; 2.5D acoustic diffraction & live wall breach. |
| `sp_create_neural_multigrid_2d(grid_size, mode, post_polish_iters, err_buf, err_size)` | `1 <= grid_size <= 2048` (padded to 32 and clamped `>= 64`), `mode ∈ {0, 1}` (`1` = 4-level V-cycle + polish, `0` = Jacobi smooths only), `post_polish_iters` clamped `1..48`. |
| `sp_create_qtt_diffusion_128(rank, substeps, alpha, ns_iters, err_buf, err_size)` | `rank > 0` (clamped `8..16`), `substeps` clamped `1..16`, `alpha` clamped `[0.0, 0.45]`, `ns_iters` clamped `0..8` (`0` disables Newton-Schulz); compressed `128³` 3D diffusion. |
| `sp_create_koopman_phnn_coupler(num_ports, substeps, dt, err_buf, err_size)` | `1 <= num_ports <= 4096` (padded to 32), `dt > 0`, `substeps` clamped `1..8`; passive `J=-J^T` coupler + Koopman turbulence + `SPCommandPacket`. |
| `sp_create_parareal_fine_batch_2d(grid_size, num_slices, fine_substeps, alpha, err_buf, err_size)` | `1 <= grid_size <= 2048` (padded to 32), `num_slices > 0` (clamped `1..8`), `fine_substeps` clamped `1..16`, `alpha` clamped `[0.01, 0.22]`. |
| `sp_create_parareal_coarse_2d(grid_size, alpha_coarse, err_buf, err_size)` | `1 <= grid_size <= 2048` (padded to 32), `alpha_coarse` clamped `[0.01, 0.22]`; 2-step coarse Parareal propagator. |
| `sp_create_radiative_gi_2d(grid_size, bounces, decay, err_buf, err_size)` | `1 <= grid_size <= 2048` (padded to 32), `bounces` clamped `2..12`, `decay` clamped `[0.0, 0.999]`; multi-bounce radiative global illumination. |
| `sp_create_foliage_drift_3d(grid_h, grid_w, cfg, specs, num_specs, err_buf, err_size)` | `1 <= grid_h, grid_w <= 512` (`grid_h` clamped `>= 8`, `grid_w` padded to 32), `cfg != NULL`, `specs != NULL`, `1 <= num_specs <= 262144` (all finite); zero-bounce aerodynamic 3D falling/floating/gust-lifted foliage (`[1, 8, H, W]` + `b_cmd[32]` → `(a_out, b_aux[32])`) with 8-bank direct NPU-to-NPU water-touchdown ripple extraction (`0` CPU locks). |

---

## 7. High-Level Containers & Multi-Lane World Bus (24 functions — Stable Core)

### 7.1 `SPTiledWorld` (6 functions)

| Function | Preconditions & Contract |
|---|---|
| `SPTiledWorld *sp_tiled_create(grid_x, grid_z, bodies_per_tile, tile_span, dt, floor_y, gravity, err_buf, err_size)` | `grid_x, grid_z >= 1`, `grid_x * grid_z <= 64`, `1 <= bodies_per_tile <= 4096` (padded to 32), `tile_span > 0`, `max(grid_x, grid_z) * tile_span * 0.5 <= 30000`, `0 < dt <= 0.25`, `|floor_y| <= 1000`, `|gravity| <= 1000`. Returns owned `SPTiledWorld *` or `NULL`. |
| `void sp_tiled_destroy(SPTiledWorld *w)` | Safe on `NULL`; destroys owned kernel and frees `w`. |
| `bool sp_tiled_set_body(SPTiledWorld *w, int tile_idx, int slot, float wx, float wy, float wz, float vx, float vy, float vz, float radius, float inv_mass)` | Returns `false` if `w == NULL`, `tile_idx`/`slot` out of range, any float non-finite, `|wx,wy,wz,vx,vy,vz| > 65000`, or `radius`/`inv_mass` outside `[0, 65000]`. |
| `bool sp_tiled_get_body(SPTiledWorld *w, int tile_idx, int slot, float out_pos[3], float out_vel[3], float *out_radius, float *out_inv_mass)` | Returns `false` if `w == NULL` or index out of range; any output pointer may be `NULL`. |
| `double sp_tiled_step(SPTiledWorld *w, int *out_migrated, char *err_buf, size_t err_size)` | Steps tiled kernel on ANE and migrates cross-boundary bodies between tiles; returns µs (`>= 0.0`) or `< 0.0` on error (`err_buf` populated). |
| `SPKernel *sp_tiled_kernel(SPTiledWorld *w)` | Returns borrowed `SPKernel *` (`NULL` if `w == NULL`). Do not call `sp_destroy_kernel()`. |

### 7.2 `SPParticleStream` (6 functions)

| Function | Preconditions & Contract |
|---|---|
| `SPParticleStream *sp_particle_stream_create(num_chunks, batch_tiles, grid_h, grid_w, substeps, dt, half_arena, floor_y, gravity, obstacles, num_obstacles, err_buf, err_size)` | `num_chunks >= 1`, `1 <= batch_tiles <= 64`, `1 <= grid_h, grid_w <= 2048`, `substeps >= 1` (clamped `1..8`), `dt > 0`, `0 < half_arena <= 30000`, all floats finite, valid `obstacles`. Returns owned `SPParticleStream *` or `NULL`. |
| `void sp_particle_stream_destroy(SPParticleStream *ps)` | Safe on `NULL`; destroys all chunk kernels and frees `ps`. |
| `double sp_particle_stream_step(SPParticleStream *ps, char *err_buf, size_t err_size)` | Steps all chunks concurrently in Dual-ANE pairs; returns total wall µs (`>= 0.0`) or `< 0.0` on error. |
| `size_t sp_particle_stream_total_count(SPParticleStream *ps)` | Returns total live 3D particle count across all chunks (`0` if `ps == NULL`). |
| `int sp_particle_stream_chunk_count(SPParticleStream *ps)` | Returns `num_chunks` (`0` if `ps == NULL`). |
| `SPKernel *sp_particle_stream_chunk_kernel(SPParticleStream *ps, int chunk_idx)` | Returns borrowed chunk `SPKernel *` (`NULL` if `ps == NULL` or out of range). Do not destroy directly. |

### 7.3 `SPWorldBus` (12 functions)

| Function | Preconditions & Contract |
|---|---|
| `SPSceneManifest sp_scene_manifest_default(uint32_t module_mask)` | Pure helper returning a valid default `SPSceneManifest` with the requested `module_mask`. |
| `SPWorldBus *sp_bus_create(const SPSceneManifest *manifest, char *err_buf, size_t err_size)` | `manifest` may be `NULL` (uses `sp_scene_manifest_default(0)`; zeroed/non-finite fields sanitized to defaults). Compiles modules set in `module_mask` and binds shared 8-slot command ring. Returns owned `SPWorldBus *` or `NULL`. |
| `void sp_bus_destroy(SPWorldBus *bus)` | Safe on `NULL`; destroys all loaded kernels, releases shared command ring, and frees `bus`. |
| `bool sp_bus_load_module(SPWorldBus *bus, SPModuleKind mod, char *err_buf, size_t err_size)` | Lazy-compiles `mod` if not yet loaded (`true` if already loaded); `false` on invalid `bus`/`mod` or compile/bind error (`err_buf` populated). |
| `void sp_bus_unload_module(SPWorldBus *bus, SPModuleKind mod)` | Unloads and destroys `mod` if loaded; safe no-op otherwise. |
| `bool sp_bus_is_loaded(const SPWorldBus *bus, SPModuleKind mod)` | Returns `true` iff `bus != NULL`, `mod` valid, and kernel loaded. |
| `SPKernel *sp_bus_get_kernel(const SPWorldBus *bus, SPModuleKind mod)` | Returns borrowed `SPKernel *` (`NULL` if not loaded). Do not destroy directly. |
| `int sp_bus_active_module_count(const SPWorldBus *bus)` | Returns count of currently loaded modules (`0` if `bus == NULL`). |
| `int sp_bus_lane_capacity(const SPWorldBus *bus)` | Returns detected concurrent hardware ANE lane capacity (`0` if `bus == NULL`). |
| `void sp_bus_set_command(SPWorldBus *bus, const SPCommandPacket *cmd)` | Broadcasts `cmd` into the bus's shared 8-slot command ring for all command-enabled modules (no-op if `NULL` or surface lock fails). |
| `bool sp_bus_step_lanes_async_metal(SPWorldBus *bus, const SPBusLaneDispatch *lanes, int num_lanes, void *gpu_done_ev, uint64_t gpu_wait_val, char *err_buf, size_t err_size)` | Pre-validates all `num_lanes >= 0` descriptors atomically before any dispatch (loaded modules, bridgeable `signal_event`/`gpu_done_ev`, non-`NULL` `io_seq`, no distinct-event `io_seq` aliasing, no distinct-`io_seq` shared-event mismatch, no cumulative `UINT64_MAX` overflow). Schedules across `sp_bus_lane_capacity(bus)` hardware lanes with `0` CPU state locks and `0` steady-state heap allocations. |
| `bool sp_bus_step_async_metal(SPWorldBus *bus, SPModuleKind mod_ane0, int steps0, void *ev0, uint64_t *seq0, SPModuleKind mod_ane1, int steps1, void *ev1, uint64_t *seq1, void *gpu_done_ev, uint64_t gpu_wait_val, char *err_buf, size_t err_size)` | Convenience 2-lane wrapper forwarding directly to `sp_bus_step_lanes_async_metal()`. |

---

## 8. Minimal Copy-Paste C11 Usage Patterns

### 8.1 Runtime Initialization & Synchronous Step

```c
#include "star_physics.h"
#include <stdio.h>

int run_once(void) {
    if (!sp_init()) {
        SPRuntimeStatus st = sp_get_runtime_status();
        fprintf(stderr, "ANE init failed: %s\n", st.diagnostic);
        return 1;
    }

    char err[256] = {0};
    SPKernel *k = sp_create_rigid_bodies_3d(64, 1.0f / 60.0f, 8.0f, -2.5f, 9.81f, err, sizeof(err));
    if (!k) {
        fprintf(stderr, "Compile failed: %s\n", err);
        return 1;
    }

    float state[8 * 64] = {0};
    state[1 * 64 + 0] = 2.0f;
    state[6 * 64 + 0] = 0.25f;
    state[7 * 64 + 0] = 1.0f;
    sp_write_state_f32(k, state, 8 * 64);

    double us = sp_step(k, err, sizeof(err));
    if (us < 0.0) fprintf(stderr, "Step failed: %s\n", err);
    else sp_read_state_f32(k, state, 8 * 64);

    sp_destroy_kernel(k);
    return us < 0.0 ? 1 : 0;
}
```

### 8.2 Dynamic N-Lane Async `SPWorldBus` Dispatch (Zero CPU State Locks)

```c
SPSceneManifest man = sp_scene_manifest_default(
    (1u << SP_MOD_RIGID_CMD) | (1u << SP_MOD_OBB)
);
SPWorldBus *bus = sp_bus_create(&man, err, sizeof(err));

SPCommandPacket cmd = {0};
cmd.gravity_y = -9.81f;
sp_bus_set_command(bus, &cmd);

SPBusLaneDispatch lanes[2] = {
    {SP_MOD_RIGID_CMD, 1, mtl_shared_ev0, &seq0},
    {SP_MOD_OBB,       1, mtl_shared_ev1, &seq1},
};
if (!sp_bus_step_lanes_async_metal(bus, lanes, 2, gpu_done_ev, gpu_seq, err, sizeof(err))) {
    fprintf(stderr, "Bus dispatch rejected: %s\n", err);
}
```
