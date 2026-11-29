# Star Physics — API & Code Map

Complete developer index of every file, public C11 API symbol, internal ANE runtime primitive, MIL 1.3 physics compiler, showcase app mode/method, Metal display shader, and verification target in Star Physics.

> **Architecture Invariant:** Zero Core ML, zero Metal compute shaders, zero CPU physics fallback. All physics executes directly on Apple Silicon ANE hardware via `AppleNeuralEngine.framework` (`_ANEInMemoryModel`, MIL 1.3, `MIL_OPSET = "ios18"`).

---

## 1. Repository Layout & Layer Map

| Path | Layer | Role |
|---|---|---|
| `include/star_physics.h` | Public C11 SDK | Pure-C11 public ABI: opaque handles, structs, enums, 87 exported `sp_*` entry points. |
| `engine/star_physics.mm` | SDK Facade & Bus | C11 wrapper implementations, `SPTiledWorld` cross-tile migration, `SPParticleStream` Dual-ANE streaming, dynamic N-lane `SPWorldBus`. |
| `engine/ane_direct.h` | Internal Runtime API | Internal C/ObjC++ header for ANE probing, `ANE_MIN_GENERATION` (`16`), `MIL_OPSET` (`"ios18"`), compilation, zero-copy `IOSurface`, and HW fences. |
| `engine/ane_direct.mm` | Internal ANE Bridge | Sole file touching private `AppleNeuralEngine.framework`; upfront selector probing, `ANEBackendOps` vtable, FW-to-FW fence self-probe + sync fallback, dynamic IORegistry power-state enumeration, 8-slot command ring, content-addressed kernel cache. |
| `engine/physics_mil_compiler.h` | Internal Compiler API | Declarations for all 44 `physics_compile_*` MIL 1.3 graph generators + `PhysicsTri3D`, `PhysicsColliderSphere`, `PhysicsJoint3D`. |
| `engine/physics_mil_common.h` | Shared MIL Helpers | `MIL_HEADER`, `pack_multi_fp16_chunks`, `mil_align32_bounded`, `mil_all_finite`, `mil_pack_chunks_checked`, `mil_make_blob_checked`, and `MilSSA` flat-SSA builder. |
| `engine/physics_mil_classic.mm` | MIL Compilers (13) | Wave, cloth, 2D/3D rigid bodies, blast, 65k particles, hair strands, N-body, 2D Navier-Stokes fluid, 3D softbody, ragdolls, gameplay 3D, sphere raycast batch. |
| `engine/physics_mil_geometry.mm` | MIL Compilers (14) | OBBs, trimesh raycast, trimesh-capsule, spatial-tiled 3D, massive particles, joint constraints, vehicles (regular & cmd), shape sweeps, neural SDF, XPBD breakable, Mach-2 CCD, dynamic trimesh, rigid bodies cmd. |
| `engine/physics_mil_continuum.mm` | MIL Compilers (7) | Double-FP16 stacker, Morton bitonic broadphase, 2.5D sand/mud/Oobleck continuum, unified `L_mat+` material fracture, 2.5D peridynamic shatter shell, 3D D3Q15 volumetric fog, 3D compressible Euler shockwave. |
| `engine/physics_mil_wet_audio.mm` | MIL Compilers (4) | Wet-body surface film, capillary wet cloth, 100%-NPU self-colliding/wet-clumping hair, 2.5D acoustic diffraction. |
| `engine/physics_mil_moonshots.mm` | MIL Compilers (6) | Neural/Chebyshev 4-level multigrid V-cycle, QTT compressed `128³` diffusion + Newton-Schulz, Koopman + Port-Hamiltonian coupler, Parareal batched fine & coarse integrators, multi-bounce radiative GI. |
| `app/ANEPhysicsApp.mm` | Retina Metal Showcase | Interactive 17-mode macOS `NSView` + `CAMetalLayer` showcase app (`FullSuiteView`, `AppController`) with lazy ANE compilation and zero-copy `MTLBuffer` rendering. |
| `app/ANEPhysicsShaders.h` | Metal Display Shaders | 28 vertex/fragment Metal rendering shaders (`0` compute kernels) reading ANE `IOSurface` FP16 buffers directly. |
| `Makefile` | Build & Test Driver | Builds `build/libstarphysics.a`, `ANEPhysics.app`, and all 16 live ANE silicon verification/benchmark binaries (`-Os -flto=thin -Wl,-dead_strip`). |
| `tests/` | Verification Suites | 16 hardware-verified test & benchmark programs covering C11 ABI, numerical stability, multi-lane scheduling, fail-closed checks, and benchmarks. |

---

## 2. Public C11 SDK (`include/star_physics.h` → `engine/star_physics.mm`)

### 2.1 Public Opaque Handles & Data Types

| Symbol | Kind | Purpose |
|---|---|---|
| `SPKernel` | Opaque struct | Compiled ANE physics kernel owning ping-pong FP16 `IOSurface` buffers and optional command surface ring. |
| `SPTiledWorld` | Opaque struct | Multi-tile open-world 3D rigid-body container with cross-tile migration (`sp_tiled_*`). |
| `SPParticleStream` | Opaque struct | Multi-chunk Dual-ANE streamed 3D particle system (`sp_particle_stream_*`). |
| `SPWorldBus` | Opaque struct | Lazy-loading multi-module physics orchestrator with shared command surface and dynamic N-lane async Metal/ANE dispatch (`sp_bus_*`). |
| `SPCommandPacket` | Struct (16 floats) | Zero-recompile live control packet (`gravity_y`, `dt_scale`, `blast_*`, `quake_*`, `throttle`, `steer`, `brake`, `wind_*`, `flags`). |
| `SPModuleKind` | Enum (32 values) | Module IDs `SP_MOD_RIGID_CMD` (0) through `SP_MOD_RADIATIVE_GI` (31), plus `SP_MOD_COUNT` (32). |
| `SPSceneManifest` | Struct | Declarative configuration for `sp_bus_create`: active `module_mask`, `dt`, arena bounds, and per-module capacities. |
| `SPHardwareInfo` | Struct | ANE availability, `num_anes`, `num_ane_cores`, `architecture` string (e.g. `"h18g"`), and `ane0_power`/`ane1_power` states. |
| `SPRuntimeStatus` | Struct | Upfront probe summary: `runtime_ready`, `hw_fences_supported`, `hw_fence_fallback_active`, `detected_generation`, `min_supported_generation`, `architecture`, `diagnostic`, `fence_diagnostic`. |
| `SPBusLaneDispatch` | Struct | Single lane dispatch descriptor for `sp_bus_step_lanes_async_metal`: `{module, steps, signal_event, io_seq}`. |
| `SPTriangle3D` | Struct (`float[3]` × 3) | Triangle vertices `v0, v1, v2` (layout-verified via `static_assert` against `PhysicsTri3D`). |
| `SPColliderSphere` | Struct (`4 floats`) | Obstacle sphere `{cx, cy, cz, radius}` (layout-verified against `PhysicsColliderSphere`). |
| `SPJoint3D` | Struct | Distance/spring joint `{body_a, body_b, rest_len, stiffness, damping}` (layout-verified against `PhysicsJoint3D`). |

### 2.2 Runtime Lifecycle, Diagnostics & Telemetry (6 functions)

| Function | Behavior |
|---|---|
| `sp_init()` | Initializes ANE runtime, runs upfront selector probe, enforces `ANE_MIN_GENERATION` (`h16+`), and runs FW-to-FW fence self-probe. |
| `sp_get_runtime_status()` | Returns `SPRuntimeStatus` snapshot with readiness, generation floor, fence probe status, and diagnostics. |
| `sp_get_hardware_info()` | Queries `ANEHardwareInfo` (ANE count, core count, architecture string, live ANE0/ANE1 power states). |
| `sp_poll_ane_power_n(out_states, max_states)` | Dynamically enumerates all ANE IORegistry power-state nodes (`H11ANE*` / ANE driver classes); fills `out_states` (padding unused slots with `-1`) and returns total discovered node count. |
| `sp_poll_ane_power(ane0, ane1)` | Legacy 2-slot convenience wrapper over `sp_poll_ane_power_n`. |
| `sp_verify_fail_closed(msg_buf, msg_size)` | Compiles an intentionally invalid MIL program and confirms the ANE compiler rejects it without silent CPU fallback. |

### 2.3 Kernel Execution, Sync, Command & Zero-Copy Buffer Access (16 functions)

| Function | Behavior |
|---|---|
| `sp_destroy_kernel(k)` | Unmaps DMA requests, releases `IOSurface` buffers and compiled `_ANEInMemoryModel`, and frees `SPKernel`. |
| `sp_step(k, err_buf, err_size)` | Runs one synchronous ANE evaluation, flips ping-pong state index, and returns wall time in microseconds (`< 0.0` on error). |
| `sp_step_dual(k0, k1, us0, us1)` | Dispatches `k0` and `k1` concurrently across two threads/ANEs for 1 step each; returns total wall time (`< 0.0` if both NULL or failed). |
| `sp_step_dual_multi(k0, steps0, k1, steps1, us0, us1)` | Runs `steps0` on `k0` and `steps1` on `k1` concurrently; rejects invalid/non-positive steps when kernel is non-NULL. |
| `sp_step_async_metal(k, sig_ev, sig_val, wait_ev, wait_val, err, sz)` | Queues one asynchronous ANE step waiting on `wait_ev >= wait_val` and signaling `sig_ev = sig_val` via hardware FW-to-FW fences (or Direct-ANE sync fallback if probed unavailable). |
| `sp_step_async_chain_metal(k, steps, lane_ev, io_seq, gpu_ev, gpu_val, err, sz)` | Chains `steps` back-to-back async ANE evaluations on one `MTLSharedEvent` lane with atomic `UINT64_MAX` overflow protection. |
| `sp_write_cmd(k, cmd)` | Writes 16-float `SPCommandPacket` into the kernel's next 8-slot command ring `IOSurface` (zero-recompile runtime control). |
| `sp_get_cache_stats(hits, misses)` | Reports compiled MIL disk/memory cache hit & miss counters. |
| `sp_get_cpu_state_lock_count()` | Returns total CPU `IOSurfaceLock` calls made through `ane_lock_state_fp16` / `ane_write_state_f32` / `ane_read_state_f32`. |
| `sp_reset_cpu_state_lock_count()` | Resets the CPU state lock telemetry counter to `0` (used to verify `0` CPU locks in GPU/ANE steady-state loops). |
| `sp_state_elem_count(k)` | Returns total FP16 element count in one ping-pong state buffer (`0` if `k == NULL`). |
| `sp_lock_state_fp16(k, read_only)` | Locks the current active `IOSurface` for direct CPU `__fp16 *` access; increments lock counter. |
| `sp_unlock_state_fp16(k, read_only)` | Unlocks the current active `IOSurface` (must match `read_only` flag passed to `sp_lock_state_fp16`). |
| `sp_write_state_f32(k, src, count)` | Converts `count` FP32 values to FP16 and writes them into the active state `IOSurface` (no-op if `count == 0`). |
| `sp_read_state_f32(k, dst, count)` | Reads and converts `count` FP16 values from the active state `IOSurface` into FP32 (no-op if `count == 0`). |
| `sp_get_zero_copy_buffers(k, ptr_a, ptr_b, aligned_bytes, current_idx)` | Exposes page-aligned base pointers for ping-pong surfaces A/B so Metal can wrap them via `newBufferWithBytesNoCopy:`. |

### 2.4 Direct Kernel Constructors (`sp_create_*`, 41 functions)

Every `sp_create_*` function forwards validated parameters (with tuned default material/damping constants where omitted) to the corresponding `physics_compile_*` MIL compiler (Section 4):

| Public Constructor | Underlying MIL Compiler | Domain |
|---|---|---|
| `sp_create_obb_3d` | `physics_compile_obb_3d` | 3D oriented boxes + quaternion torque |
| `sp_create_trimesh_capsule_3d` | `physics_compile_trimesh_capsule_world_3d` | 3D capsules colliding with static triangle mesh |
| `sp_create_raycast_trimesh_3d` | `physics_compile_raycast_trimesh_3d` | Batched 3D Möller–Trumbore ray-vs-triangle queries |
| `sp_create_raycast_spheres_3d` | `physics_compile_raycast_batch_3d` | Batched 3D ray-vs-sphere LOS queries |
| `sp_create_shape_sweeps_3d` | `physics_compile_shape_sweeps_3d` | Batched 3D sphere sweeps & overlap counts |
| `sp_create_joints_3d` | `physics_compile_joint_constraints_3d` | Arbitrary user-defined spring/damper joint graph |
| `sp_create_vehicles_3d` | `physics_compile_vehicles_3d` | 3D 4-wheel suspension vehicles (state controls) |
| `sp_create_neural_sdf_3d` | `physics_compile_neural_sdf_world_3d` | Embedded `3→32→32→4` SIREN-like MLP terrain world |
| `sp_create_xpbd_breakable_3d` | `physics_compile_xpbd_breakable_3d` | Iterative XPBD + live `L_mat` breakable joints |
| `sp_create_ccd_bullets_3d` | `physics_compile_ccd_bullets_3d` | Swept slab TOI anti-tunneling CCD |
| `sp_create_dynamic_trimesh_3d` | `physics_compile_dynamic_trimesh_3d` | Runtime-editable `IOSurface` triangle mesh |
| `sp_create_rigid_bodies_cmd_3d` | `physics_compile_rigid_bodies_cmd_3d` | 3D rigid bodies with live `SPCommandPacket` blasts/quakes/gravity |
| `sp_create_vehicles_cmd_3d` | `physics_compile_vehicles_cmd_3d` | 3D 4-wheel vehicles with live `SPCommandPacket` throttle/steer/brake |
| `sp_create_double_fp16_stack_3d` | `physics_compile_double_fp16_stack_3d` | 21-bit Double-FP16 residual XPBD stacker |
| `sp_create_bitonic_broadphase_3d` | `physics_compile_bitonic_broadphase_3d` | 36-stage Morton bitonic broadphase + windowed narrowphase |
| `sp_create_continuum_25d` | `physics_compile_continuum_25d` | Conservative 2.5D sand/mud/Oobleck continuum |
| `sp_create_material_fracture_3d` | `physics_compile_material_fracture_3d` | Unified `L_mat+` glass/concrete/steel fracture & plasticity |
| `sp_create_peridynamic_shell_25d` | `physics_compile_peridynamic_shell_25d` | Auto-sleeping 2.5D 8-neighbor peridynamic shatter shell |
| `sp_create_volumetric_fog_3d` | `physics_compile_volumetric_fog_3d` | 3D D3Q15 volumetric parting fog + thermal buoyancy + Schlieren |
| `sp_create_shockwave_euler_3d` | `physics_compile_shockwave_euler_3d` | 3D compressible Euler shockwave + Schlieren |
| `sp_create_wet_body_film_3d` | `physics_compile_wet_body_film_3d` | UV-atlas wet-body film runoff, dripping, evaporation & friction |
| `sp_create_wet_cloth_3d` | `physics_compile_wet_cloth_3d` | Capillary wet cloth (upward wicking, wet weight sag, cling) |
| `sp_create_wet_hair_3d` | `physics_compile_wet_hair_3d` | 100%-NPU self-colliding & wet-clumping 3D hair |
| `sp_create_acoustic_diffraction_25d` | `physics_compile_acoustic_diffraction_25d` | Zero-recompile 2.5D acoustic diffraction & wall breach |
| `sp_create_neural_multigrid_2d` | `physics_compile_neural_multigrid_2d` | 4-level Chebyshev/Neural multigrid V-cycle (`mode=1`) or Jacobi smooths (`mode=0`) |
| `sp_create_qtt_diffusion_128` | `physics_compile_qtt_diffusion_128` | QTT compressed `128³` 3D diffusion + Newton-Schulz orthogonalization |
| `sp_create_koopman_phnn_coupler` | `physics_compile_koopman_phnn_coupler` | `1×1` Deep Koopman turbulence + passive Port-Hamiltonian coupler |
| `sp_create_parareal_fine_batch_2d` | `physics_compile_parareal_fine_batch_2d` | Time-parallel Parareal batched fine `F` integrator |
| `sp_create_parareal_coarse_2d` | `physics_compile_parareal_coarse_2d` | Time-parallel Parareal coarse `G` integrator |
| `sp_create_radiative_gi_2d` | `physics_compile_radiative_gi_2d` | Direct-ANE multi-bounce radiative global illumination |
| `sp_create_gameplay_3d` | `physics_compile_gameplay_world_3d` | Deterministic 3D gameplay world with HP & grounding |
| `sp_create_rigid_bodies_3d` | `physics_compile_rigid_bodies_3d` | Classic `N×N` 3D rigid body spheres |
| `sp_create_particles_3d` | `physics_compile_particles_massive_3d` | Batched 3D colliding particle vortex with obstacle spheres |
| `sp_create_hair_3d` | `physics_compile_hair_strands` | Independent multi-strand 3D hair |
| `sp_create_ragdolls_3d` | `physics_compile_ragdoll_swarm_3d` | 3D 8-joint articulated ragdoll swarm |
| `sp_create_nbody_3d` | `physics_compile_nbody_gravity_3d` | 3D Newtonian `1/r²` N-body gravity |
| `sp_create_fluid_2d` | `physics_compile_fluid_navier_stokes` | 2D Navier-Stokes fluid & RGB smoke |
| `sp_create_softbody_3d` | `physics_compile_softbody_3d` | 3D `32×8×8` volumetric jelly soft-body |
| `sp_create_cloth_3d` | `physics_compile_cloth_mesh` | 3D elastic cloth mesh |
| `sp_create_wave_2d` | `physics_compile_wave_tank` | 2D isotropic wave optics + solid obstacles |
| `sp_create_blast_2d` | `physics_compile_destruction_blast` | 2D fracture, shockwave & fire/smoke |

### 2.5 High-Level Containers & Multi-Lane World Bus (24 functions)

| Group | Functions | Behavior |
|---|---|---|
| **Tiled Open World** (`SPTiledWorld`, 6) | `sp_tiled_create`, `sp_tiled_destroy`, `sp_tiled_set_body`, `sp_tiled_get_body`, `sp_tiled_step`, `sp_tiled_kernel` | Manages `grid_x × grid_z` spatial tiles backed by `physics_compile_spatial_tiled_3d`; validates FP16 bounds (`tile_span`, `floor_y`, `dt`, `gravity`), steps on ANE, and migrates bodies crossing tile edges into neighboring tile slots. |
| **Streamed Particles** (`SPParticleStream`, 6) | `sp_particle_stream_create`, `sp_particle_stream_destroy`, `sp_particle_stream_step`, `sp_particle_stream_total_count`, `sp_particle_stream_chunk_count`, `sp_particle_stream_chunk_kernel` | Orchestrates `num_chunks` particle kernels (`sp_create_particles_3d`) stepped in concurrent pairs via `sp_step_dual` for 2M–8M+ live 3D particles. |
| **Dynamic N-Lane World Bus** (`SPWorldBus`, 12) | `sp_scene_manifest_default`, `sp_bus_create`, `sp_bus_destroy`, `sp_bus_load_module`, `sp_bus_unload_module`, `sp_bus_is_loaded`, `sp_bus_get_kernel`, `sp_bus_active_module_count`, `sp_bus_lane_capacity`, `sp_bus_set_command`, `sp_bus_step_lanes_async_metal`, `sp_bus_step_async_metal` | Lazy-compiles up to 32 `SPModuleKind` kernels sharing one live `SPCommandPacket` `IOSurface`. `sp_bus_step_lanes_async_metal` atomically validates all lanes (rejecting unloaded modules, `signal_event`/`io_seq` aliasing mismatches, and cumulative `UINT64_MAX` overflow), pins shared kernels/events to preserve ordering, and folds arbitrary lane counts onto `hw.num_anes` concurrent worker lanes (`sp_bus_step_async_metal` is the 2-lane wrapper). |

---

## 3. Internal ANE Transport Runtime (`engine/ane_direct.h` / `engine/ane_direct.mm`)

### 3.1 Internal Architecture & `ANEBackendOps` Dispatch Boundary

All private `AppleNeuralEngine.framework` interaction is localized inside `engine/ane_direct.mm` behind a 13-slot `ANEBackendOps` vtable (`g_privateANEBackend`):

| `ANEBackendOps` Slot | Implementation (`engine/ane_direct.mm`) | Responsibility |
|---|---|---|
| `init_backend` | `ane_priv_init_backend` | Loads `/System/Library/PrivateFrameworks/AppleNeuralEngine.framework`, resolves 9 private classes, runs upfront selector probes (`kCoreReqs` + `kFenceReqs`), checks `ANE_MIN_GENERATION`, and calls `ane_priv_probe_hw_fences`. |
| `query_hw` | `ane_priv_query_hw` | Queries `_ANEDeviceInfo` for `hasANE`, `numANEs`, `numANECores`, `aneArchitectureType`, and live IORegistry power states. |
| `compile_load` | `ane_priv_compile_load` | Content-addressed disk/temp staging (`ane_priv_stage_and_compile`), compiles & loads `_ANEInMemoryModel` with `QoS = 21`, caches compiled artifact paths (calling `purgeCompiledModel` on stale/failed cache load). |
| `unload_destroy` | `ane_priv_unload_destroy` | Unloads `_ANEInMemoryModel` (`unloadWithQoS:error:`) and releases the retained handle while preserving the persistent disk cache. |
| `wrap_surface` / `release_surface` | `ane_priv_wrap_surface` / `ane_priv_release_surface` | Wraps/releases `IOSurfaceRef` in `_ANEIOSurfaceObject`. |
| `build_sync_request` / `release_request` | `ane_priv_build_sync_request` / `ane_priv_release_request` | Builds/releases `_ANERequest` binding `[inObj]` (or `[inObj, cmdObj]`) and `[outObj]` without CPU copies. |
| `map_request` / `unmap_request` | `ane_priv_map_request` / `ane_priv_unmap_request` | Pre-maps/unmaps DMA descriptors on the ANE model (`mapIOSurfacesWithRequest:cacheInference:error:`). |
| `eval_sync` | `ane_priv_eval_sync` | Executes synchronous `_ANEInMemoryModel` evaluation (`evaluateWithQoS:options:request:error:`). |
| `eval_async_hw_sync` | `ane_priv_eval_async_hw_sync` | Dispatches hardware FW-to-FW `IOSurfaceSharedEvent` wait/signal request (`ane_priv_submit_fw_fence`), or falls back cleanly to Direct-ANE synchronous eval + CPU shared-event wait/signal if `hwFenceFallbackActive` is set. |

### 3.2 Exported Internal Runtime Functions (`engine/ane_direct.h`)

| Function | Behavior |
|---|---|
| `ane_init_runtime()` | One-time thread-safe initialization of `g_backend` (`g_privateANEBackend`) and `g_caps`. |
| `ane_get_runtime_caps()` | Returns full `ANERuntimeCaps` struct (framework/selector/generation/fence probe states & diagnostics). |
| `ane_parse_architecture_generation(arch)` | Parses `"h16g"` / `"H18"` → integer generation (`16`, `18`), returning `-1` on malformed/empty input. |
| `ane_check_generation_floor(arch, minGen, err, sz)` | Validates parsed generation `>= minGen`; populates diagnostic string on failure. |
| `ane_probe_selectors(reqs, count, err, sz)` | Probes arbitrary `{className, selectorName, isClassMethod}` tables using `NSClassFromString` + `respondsToSelector:` / `instancesRespondToSelector:`. |
| `ane_query_hardware_info()` | Queries `ANEHardwareInfo` via `g_backend->query_hw()`. |
| `ane_poll_power_states_n(out, max)` / `ane_poll_power_states(p0, p1)` | Enumerates all ANE IORegistry power-state entries (`collect_ane_power_entries` sorted numerically by `compare_ane_entry_names`). |
| `ane_make_fp16_blob(vals, count, outBytes)` | Allocates a 64-byte-header + 64-byte-chunk-header CoreML/MIL FP16 weight blob (`0xDEADBEEF` magic). |
| `ane_compile_mil` / `ane_compile_mil_with_cmd` | Compiles MIL text + weight blobs, allocates page-aligned ping-pong `IOSurface` buffers + optional 8-slot command ring, and marks `syncReqDirty` for lazy DMA request mapping on first synchronous `ane_step`. |
| `ane_destroy_kernel(k)` | Tears down requests, model, state surfaces, and owned/retained command surfaces. |
| `ane_write_state_f32` / `ane_read_state_f32` | FP32↔FP16 state transfer into/out of current active `IOSurface` (checks non-NULL base pointer). |
| `ane_write_cmd_f32` | Locks next command ring `IOSurface`, writes FP16 command payload, and advances `cmdRingIdx` / marks `syncReqDirty` only if lock & base succeed. |
| `ane_create_cmd_surface` / `ane_release_cmd_surface` / `ane_write_cmd_surface_f32` / `ane_bind_shared_cmd_surface` | Standalone shared command `IOSurface` lifecycle so `SPWorldBus` can broadcast one command buffer across all command-enabled kernels. |
| `ane_lock_state_fp16` / `ane_unlock_state_fp16` / `ane_state_elem_count` / `ane_get_zero_copy_buffers` | Direct FP16 pointer access, element count query, and zero-copy Metal buffer exposure. |
| `ane_step` / `ane_step_async_hw_sync` / `ane_step_async_hw_sync_ex` / `ane_step_async_chain_multi` / `ane_step_dual` / `ane_step_dual_multi` | Synchronous single/dual stepping and asynchronous hardware-fenced single/chained stepping. |
| `ane_get_cache_stats` / `ane_get_cpu_state_lock_count` / `ane_reset_cpu_state_lock_count` / `ane_verify_fail_closed` | Cache counters, CPU-lock audit counters, and fail-closed compiler proof. |

---

## 4. Shared MIL Helpers & All 44 MIL 1.3 Physics Compilers

### 4.1 Shared Helpers (`engine/physics_mil_common.h`)

| Symbol | Purpose |
|---|---|
| `MIL_HEADER` | Standard MIL 1.3 program preamble (`program(1.3)` + buildInfo dict). |
| `pack_multi_fp16_chunks` | Packs multiple FP32 vectors into one 64-byte-aligned multi-chunk FP16 blob with overflow checks. |
| `mil_align32_bounded(n, maxN)` | Validates `1 <= n <= maxN` and rounds up to a multiple of 32 (`>= 32`), returning `0` on invalid bounds. |
| `mil_all_finite({vals...})` | Returns `true` iff every float argument is finite (`isfinite`). |
| `mil_pack_chunks_checked` | Checked wrapper around `pack_multi_fp16_chunks` that verifies chunk count and fills `errBuf` on OOM/overflow. |
| `mil_make_blob_checked` | Checked wrapper around `ane_make_fp16_blob` that fills `errBuf` on OOM/overflow. |
| `MilSSA` | Flat-SSA MIL emitter struct with methods `fresh`, `bin`, `un`, `clip`, `rsum`, `rmean`, `rmin`, `rmax`, `rsh`, `cmp`, `sel`. |

### 4.2 Classic Solvers (`engine/physics_mil_classic.mm` — 13 compilers)

| Compiler | State Shape | Key Method & Safety Invariants |
|---|---|---|
| `physics_compile_wave_tank` | `[1, 3, S, S]` | 9-point isotropic Laplacian wave optics + solid obstacle mask; `substeps` clamped `1..64`. |
| `physics_compile_cloth_mesh` | `[1, 7, N, N]` | 8-neighbor structural/shear/bend springs + wind + pin mask; validates `dt > 0` and finite inputs. |
| `physics_compile_rigid_bodies` | `[1, 4, 1, N]` | 2D `N×N` colliding debris (`x, y, vx, vy`); rejects `radius >= halfArena`. |
| `physics_compile_destruction_blast` | `[1, 6, S, S]` | 2D shockwave + ReLU fracture threshold + rising smoke/fire convs (`mil_pack_chunks_checked`). |
| `physics_compile_rigid_bodies_3d` | `[1, 8, 1, N]` | 3D `N×N` spheres (`x,y,z,vx,vy,vz,rad,invm`) with wall/floor friction & `invm==0` static mask. |
| `physics_compile_particles_65k` | `[1, 6, S, S]` | SRAM-resident 3D vortex particles (`S <= 2048`, `substeps <= 64`). |
| `physics_compile_hair_strands` | `[1, 7, L, S]` | Independent `L`-segment × `S`-strand 3D hair via vertical `5×1` convs (`0.0` cross-strand leak). |
| `physics_compile_nbody_gravity_3d` | `[1, 7, 1, N]` | Exact `1/r²` Newtonian gravity via `pow(-1.5)`; clips `inv3 <= 4096` and `w <= 16000` so close pairs never produce `Inf * 0 = NaN`. |
| `physics_compile_fluid_navier_stokes` | `[1, 6, S, S]` | 2D advection + Jacobi pressure projection + RGB dye (`S <= 2048`). |
| `physics_compile_softbody_3d` | `[1, 48, 8, 32]` | Fixed `32×8×8` volumetric jelly with 26-neighbor 3D springs & floor squash. |
| `physics_compile_ragdoll_swarm_3d` | `[1, 8, 1, 8*R]` | `R` × 8-joint articulated ragdolls (`(size_t)i*N+j` indexing); honors `invm==0` pinned joints on forces, gravity, and velocity. |
| `physics_compile_gameplay_world_3d` | `[1, 10, 1, N]` | Deterministic 3D rigid bodies + HP impact damage + grounding sensor. |
| `physics_compile_raycast_batch_3d` | `[1, 10, 1, N]` | `N×N` 3D ray-vs-sphere batch (`1 <= N <= 2048`) returning closest `t`, hit flag, object hit flag, and world hit point. |

### 4.3 Geometry, Vehicles, Joints, Sweeps, CCD & Command Solvers (`engine/physics_mil_geometry.mm` — 14 compilers)

| Compiler | State Shape | Key Method & Safety Invariants |
|---|---|---|
| `physics_compile_obb_3d` | `[1, 17, 1, N]` | 8-corner local-frame SAT 3D OBBs + symmetric forces & quaternion torque (`1 <= N <= 1024`). |
| `physics_compile_raycast_trimesh_3d` | `[1, 8, 1, R]` | Watertight Möller–Trumbore ray-vs-baked-trimesh (`R <= 4096`, `numTris <= 65536`, max-component edge scaling). |
| `physics_compile_trimesh_capsule_world_3d` | `[1, 10, 1, N]` | 3D capsules vs baked triangle mesh + pairwise collisions + sliver-triangle filter. |
| `physics_compile_spatial_tiled_3d` | `[K, 8, 1, B]` | Batched `K` independent tiles × `B` bodies with energy sleeping (`K <= 256`, `B <= 4096`; `SPTiledWorld` caps `K <= 64`). |
| `physics_compile_particles_massive_3d` | `[B, 6, H, W]` | Batched 3D particles colliding against baked `PhysicsColliderSphere` obstacles (`numObstacles >= 0`, clamped to `<= 16` baked spheres). |
| `physics_compile_joint_constraints_3d` | `[1, 8, 1, N]` | Arbitrary `N×N` stiffness/rest-length/damping joint weight blobs + pairwise collisions. |
| `physics_compile_vehicles_3d` | `[1, 20, 1, N]` | 4-wheel spring-damper quaternion chassis + ramp terrain + steering/drift torque (`compile_vehicles_3d_impl`, `useCmd=false`). |
| `physics_compile_vehicles_cmd_3d` | `[1, 20, 1, N]` + `b_cmd[32]` | Live `SPCommandPacket` player-0 throttle/steer/brake override (`compile_vehicles_3d_impl`, `useCmd=true`). |
| `physics_compile_shape_sweeps_3d` | `[1, 14, 1, N]` | Exact Minkowski sphere-vs-sphere sweep TOI + blast/trigger overlap counts (`N <= 1024`). |
| `physics_compile_neural_sdf_world_3d` | `[1, 8, 1, N]` | Embedded `3→32→32→4` MLP (`1×1` convs + `sin`) terrain SDF & normal evaluation (`mil_pack_chunks_checked`). |
| `physics_compile_xpbd_breakable_3d` | `[1, 10+N, 1, N]` | Iterative XPBD (`1..8` iters) + live `IOSurface` bond matrix `L_mat` that snaps when strain `> breakStrain`. |
| `physics_compile_ccd_bullets_3d` | `[1, 14, 1, N]` | Analytical swept slab TOI anti-tunneling against AABB walls (`restitution` bounce). |
| `physics_compile_dynamic_trimesh_3d` | `[1, 17, 1, N]` | Runtime-editable `IOSurface` triangle vertices (`ch8..16`); guards `s1/s2 >= c_eps` to prevent FP16 subnormal FTZ `0/0 = NaN`. |
| `physics_compile_rigid_bodies_cmd_3d` | `[1, 8, 1, N]` + `b_cmd[32]` | 3D rigid bodies with live `SPCommandPacket` gravity, blast impulse, and seismic quake (`1 <= N <= 2048`). |

### 4.4 Precision, Broadphase, Continuum, Fracture & Volumetric Solvers (`engine/physics_mil_continuum.mm` — 7 compilers)

| Compiler | State Shape | Key Method & Safety Invariants |
|---|---|---|
| `physics_compile_double_fp16_stack_3d` | `[1, 14, 1, N]` | Scaled-residual Double-FP16 (`p_hi + p_lo * 2^-8`) XPBD stacker (power-of-2 adaptive `carryQ` in `{1..128}`, covering up to `±1024 m`). |
| `physics_compile_bitonic_broadphase_3d` | `[1, 10, 1, N]` | 36-stage branchless 3D Morton Z-order bitonic sort + `±W` windowed narrowphase (`N` padded to pow2 `64..256`). |
| `physics_compile_continuum_25d` | `[1, 12, S, S]` + `b_cmd[32]` | Antisymmetric edge-flux 2.5D sand, mud & Oobleck shear-jamming continuum; honors `dt` via `dtScale = clamp(dt * 120, 0.25, 4.0)` (exact `1.0x` at `1/120`). |
| `physics_compile_material_fracture_3d` | `[1, 12+3*N, 1, N]` | Unified `L_mat+` constitutive kernel: brittle glass, asymmetric concrete compression/tension, thermal softening, plastic steel bending. |
| `physics_compile_peridynamic_shell_25d` | `[1, 10, S, S]` | Auto-sleeping 8-neighbor bond-severing wave shell (`S <= 2048`, `substeps` clamped `1..8`). |
| `physics_compile_volumetric_fog_3d` | `[1, 18*Z+4, S, S]` + `b_cmd[32]` | 3D D3Q15 perturbation LBM parting fog + thermal buoyancy + Sobel `|∇T|` Schlieren tail (`S <= 2048`, `Z` clamped `4..16`). |
| `physics_compile_shockwave_euler_3d` | `[1, 6*Z+4, S, S]` | 3D nonlinear compressible Euler shockwave + wall reflection + Sobel `|∇p|` Schlieren; symmetric momentum bounds `m_lo = -18.0, m_hi = 18.0`. |

### 4.5 Wet-Surface, Wet-Cloth, Wet-Hair & Acoustic Solvers (`engine/physics_mil_wet_audio.mm` — 4 compilers)

| Compiler | State Shape | Key Method & Safety Invariants |
|---|---|---|
| `physics_compile_wet_body_film_3d` | `[1, 8, S, S]` | UV-atlas surface film gravity runoff, overhang dripping, thermal evaporation, and live wet-friction map. |
| `physics_compile_wet_cloth_3d` | `[1, 10, N, N]` | Upward capillary wicking, body-cling adhesion, saturation drip flux, and intentional stylized wet-weight sag boost (`massMul`). |
| `physics_compile_wet_hair_3d` | `[1, 12, L, S]` + `b_cmd[32]` | 100%-NPU systolic conv neighbor window (`±W`) dry self-collision, wet capillary clumping, and centrifugal whip shedding. |
| `physics_compile_acoustic_diffraction_25d` | `[1, 6, S, S]` | Zero-recompile 2.5D isotropic acoustic wave diffraction around live wall masks (`absb` clamped to `[0, 1]`). |

### 4.6 Theoretical Moonshot Solvers (`engine/physics_mil_moonshots.mm` — 6 compilers)

| Compiler | State Shape | Key Method & Safety Invariants |
|---|---|---|
| `physics_compile_neural_multigrid_2d` | `[1, 4, S, S]` | `mode == 1`: 4-level Chebyshev/Neural V-cycle (`S -> S/2 -> S/4 -> S/8 -> S`) + `postPolishIters` (`1..48`) smooths; `mode == 0`: skips V-cycle and runs `postPolishIters` (`1..48`) Jacobi smooths (rejects other `mode` values). |
| `physics_compile_qtt_diffusion_128` | `[1, 5, R, 128]` | Quantized Tensor Train `128³` 3D diffusion + pure-`matmul` Newton-Schulz polar orthogonalization (`rank > 0`, clamped `R` to `8..16`). |
| `physics_compile_koopman_phnn_coupler` | `[1, 16, 1, N]` + `b_cmd[32]` | Strictly passive `J = -J^T` Port-Hamiltonian solid↔fluid coupler + `1×1` Deep Koopman turbulence; pre-scales by `0.5` before `ks`/`ims`/`kf`/`imf` so `H_tot` stays FP16-finite up to `qs = 64, ks = 16`. |
| `physics_compile_parareal_fine_batch_2d` | `[1, K, S, S]` | Batched `K`-slice Parareal fine propagator `F` evaluated simultaneously in 1 ANE dispatch. |
| `physics_compile_parareal_coarse_2d` | `[1, 1, S, S]` | Fast Parareal coarse propagator `G` paired on ANE #0 against batched fine `F` on ANE #1. |
| `physics_compile_radiative_gi_2d` | `[1, 8, S, S]` | Direct-ANE multi-bounce colored radiative global illumination around opaque walls (`0.0` wall leak). |

---

## 5. Showcase Application (`app/ANEPhysicsApp.mm` & `app/ANEPhysicsShaders.h`)

### 5.1 Interactive Showcase Modes (`SimMode` enum in `app/ANEPhysicsApp.mm`)

| Mode ID | Enum | ANE Kernel(s) | Render Pipeline(s) |
|---|---|---|---|
| `0` | `MODE_OBB_TORQUE` | `_obbK` (`128` 3D OBBs) | `floor3DVS/FS`, `obb3DVS/body3DFS` |
| `1` | `MODE_TRIMESH_CAP` | `_triCapK`, `_rayTriK` | `floor3DVS/FS`, `trimesh3DVS/body3DFS`, `capsule3DVS/body3DFS`, `laserBeamVS/lineFS` |
| `2` | `MODE_TILED_4096` | `_tiled4096K` (`16×256` bodies), `_blastK` (Dual ANE) | `floor3DVS/FS`, `tiled4096VS/body3DFS` |
| `3` | `MODE_GAMEPLAY_3D` | `_gameK`, `_rayK` | `floor3DVS/FS`, `body3DVS/FS`, `laserBeamVS/lineFS` |
| `4` | `MODE_CITY_1024` | `_cityK` (`1,024` bodies), `_blastK` (Dual ANE) | `floor3DVS/FS`, `body3DVS/FS` |
| `5` | `MODE_VFX_262K` | `_part262kK` (`1,048,576` particles), `_hair512K` (Dual ANE) | `particle262kVS/FS`, `hair512VS/lineFS` |
| `6` | `MODE_RAGDOLLS_3D` | `_ragdollK` (`32×8` joints), `_blastK` (Dual ANE) | `floor3DVS/FS`, `body3DVS/FS`, `ragdollBoneVS/lineFS` |
| `7` | `MODE_NBODY_512` | `_nbodyK` (`512` stars) | `nbody512VS/particle262kFS` |
| `8` | `MODE_FLUID_NS` | `_fluidK` (`256×256×6`) | `fsQuadVS/fluidFS` |
| `9` | `MODE_SOFTBODY_3D` | `_softBodyK` (`32×8×8`) | `floor3DVS/FS`, `softbody3DVS/particle262kFS` |
| `10` | `MODE_CLOTH_3D` | `_clothK` (`64×64`) | `clothVS/clothFS` |
| `11` | `MODE_WAVE_OPTICS` | `_waveK` (`256×256`) | `fsQuadVS/waveFS` |
| `12` | `MODE_BLAST_2D` | `_blastK`, `_shrap2DK` (Dual ANE) | `fsQuadVS/destructionFS`, `shrapnel2DVS/FS` |
| `13` | `MODE_VEHICLES_3D` | `_vehK` (`32` vehicles) | `floor3DVS/FS`, `trimesh3DVS/body3DFS`, `vehicle3DVS/body3DFS` |
| `14` | `MODE_JOINTS_3D` | `_jointK` (joint bridge) | `floor3DVS/FS`, `body3DVS/FS`, `jointLinkVS/lineFS` |
| `15` | `MODE_NEURAL_SDF` | `_nsdfK` (`512` bodies on MLP terrain) | `trimesh3DVS/body3DFS`, `nsdfBodyVS/body3DFS` |
| `16` | `MODE_XPBD_DESTR` | `_xpbdK` (breakable skyscraper), `_blastK` (Dual ANE) | `floor3DVS/FS`, `body3DVS/FS`, `xpbdGirderVS/lineFS` |

### 5.2 Key Showcase Classes & Methods (`app/ANEPhysicsApp.mm`)

| Class / Scope | Method Group | Key Methods / Helpers |
|---|---|---|
| Free helpers | Zero-Copy & Math | `wrapZeroCopy`, `clampf`, `safeNormalize3`, `is3DMode`, `buildCubeMesh`, `buildBoulderMesh` |
| `FullSuiteView` (`NSView`) | Lifecycle & Lazy Loading | `initWithFrame:`, `initAllSolversAndDisplay:errSize:`, `shutdownEngines`, `isModeLoaded:`, `ensureModeLoaded:`, `loadModeAsync:then:`, `switchToMode:then:`, `flushAsyncLanesForEdit` |
| `FullSuiteView` | Scene Reset & Actions | `resetOBBScene:`, `resetTriMeshCapsuleScene`, `resetTiled4096Scene`, `nukeTiled4096`, `resetPlayableGame`, `load3DCityScene:`, `triggerCityAirstrike`, `triggerCityMegaNuke`, `resetVFX262kAndHair`, `resetRagdolls3D`, `resetNBodyGalaxies`, `resetFluidJets`, `dropSoftBodyJelly`, `resetCloth:`, `applyWavePreset`, `load2DBlastPreset`, `resetVehiclesScene`, `resetJointBridgeScene`, `resetNeuralSDFScene`, `resetXPBDSkyscraper`, `detonateXPBDTower:z:`, `toggleGravityMode` |
| `FullSuiteView` | Frame Loop & Input | `stepAndPresent`, `dispatchPhysicsFrame:`, `renderSceneFrame:`, `updateOverlayBanner`, `clearKeyState`, `resignFirstResponder`, `keyDown:`, `keyUp:`, `mouseDown:`, `mouseDragged:`, `rightMouseDragged:`, `scrollWheel:`, `apply2DPointer:prev:isRight:`, `updateAimRayFromPt:` |
| `AppController` (`NSApplicationDelegate`) | UI & Window Controls | `applicationDidFinishLaunching:`, `tick`, `modeChanged:`, `actOBBDom`..`actFailClosed`, `applicationWillTerminate:` |

### 5.3 Metal Display Shaders (`app/ANEPhysicsShaders.h` — 28 shaders, 0 compute kernels)

| Shader Pair / Function | Purpose |
|---|---|
| `floor3DVS` / `floor3DFS` | Procedural checkerboard & grid floor plane with contact shadow grid. |
| `body3DVS` / `body3DFS` | Instanced 3D sphere shading (lit by directional + rim light) for City, Gameplay, Ragdolls, Joints, XPBD nodes. |
| `obb3DVS` | Instanced 3D oriented box transform using quaternion + half-extents directly from ANE FP16 buffer. |
| `trimesh3DVS` / `capsule3DVS` | Static level triangle mesh geometry + 3D character capsules. |
| `tiled4096VS` | Instanced 4,096-body tiled open-world renderer indexing tile/local slots directly (`tile * 8 * 256`) and coloring by tile hue. |
| `ragdollBoneVS`, `laserBeamVS`, `xpbdGirderVS`, `jointLinkVS`, `hair512VS` + `lineFS` | Unlit colored line primitives for ragdoll skeletons, raycast lasers, intact XPBD girders, joint links, and 512-strand hair. |
| `vehicle3DVS` / `nsdfBodyVS` | Instanced 3D vehicle chassis + wheel suspension visualization and Neural SDF canyon bodies. |
| `particle262kVS` / `particle262kFS`, `nbody512VS`, `softbody3DVS` | Point-sprite billboards for 262k particles, 512 N-body stars, and 2,048 volumetric jelly nodes. |
| `fsQuadVS` + `fluidFS`, `destructionFS`, `waveFS` | Fullscreen 2D field visualizers sampling ANE FP16 textures (`sampleANE`) for Navier-Stokes fluid, 2D blast/fire, and wave optics. |
| `shrapnel2DVS` / `shrapnel2DFS` | Instanced 2D shrapnel debris overlays on top of `destructionFS`. |
| `clothVS` / `clothFS` | Perspective 3D elastic cloth mesh renderer with near-plane denominator guard (`max(0.25, 2.4 - P.z * 0.55)`). |

---

## 6. Verification & Benchmark Matrix (`Makefile` → `tests/`)

| Make Target | Source File | What It Verifies on Live ANE Silicon |
|---|---|---|
| `make verify-code-tester` | `tests/verify_code_tester.mm` | 43 pass/fail regression & hardening gates + 1 informational lifecycle sanity check: runtime selector/generation probing, IORegistry power enumeration, N-lane bus aliasing/overflow, FP16 edge-case numerics (`obb_3d`, `raycast_trimesh_3d`, `continuum_25d` 512×512 `reduce_mean` + `dt`, `SPTiledWorld` parked slots, `nbody`, `ragdoll invm`, `euler3d` symmetry, `koopman`, `double-fp16` exact power-of-2 `carryQ`, `multigrid`, `dynamic trimesh`, `sliver tris`, `bounds`). |
| `make verify-sdk` | `tests/verify_c_sdk.c` | Pure-C11 (`-std=c11`) link & execution proof against `build/libstarphysics.a` (`SPTiledWorld` migration, 2.1M streamed particles, XPBD, CCD, dynamic trimesh). |
| `make verify` | `tests/verify_ane_only.mm` | Core 8-part fail-closed & Dual-ANE verification (wave, cloth, rigid, blast, power states). |
| `make verify-full` | `tests/verify_full_suite.mm` | 1,024-body City, N-body, Navier-Stokes fluid, 3D soft-body, 32 ragdolls, 262k particles & 512-strand hair. |
| `make verify-gameplay` | `tests/verify_gameplay_ane.mm` | 0-bit determinism, 10 km floating origin, HP impact damage, grounding sensor, Dual-ANE 256-ray LOS. |
| `make verify-obb` | `tests/verify_obb_3d.mm` | 3D OBB stacking, quaternion torque & domino chain reaction. |
| `make verify-trimesh` | `tests/verify_trimesh_capsule.mm` | Watertight Möller–Trumbore ray-trimesh + 30° ramp capsule climbing & wall stopping. |
| `make verify-particles` | `tests/verify_massive_particles.mm` | 1M–8.39M colliding 3D particles & Dual-ANE streaming throughput. |
| `make verify-flagship` | `tests/verify_star_sdk_solvers.mm` | Vehicles, arbitrary joints, shape sweeps, neural SDF, XPBD skyscraper collapse, Mach-2 CCD, dynamic trimesh. |
| `make verify-battlefield` | `tests/verify_battlefield_scale.mm` | Combined multi-solver battlefield throughput & Dual-ANE concurrency. |
| `make verify-zero-cpu` | `tests/verify_zero_cpu.mm` | `MTLSharedEvent` FW-to-FW fencing & `0` CPU state locks in live `SPWorldBus` loop. |
| `make verify-precision-broadphase` | `tests/verify_precision_broadphase.mm` | Double-FP16 10-story `100:1` mass-ratio stacking (`0.183 mm`) + 36-stage Morton bitonic broadphase (`0/256` inversions). |
| `make verify-real-world-cores` | `tests/verify_real_world_cores.mm` | 2.5D sand/Oobleck continuum (`0.0006%` mass drift), unified `L_mat+` fracture, peridynamic shatter, 3D D3Q15 fog, 3D Euler shockwave. |
| `make verify-wet-hair-audio` | `tests/verify_wet_hair_audio.mm` | Wet-body film, capillary wet cloth, 100%-NPU self-colliding/wet-clumping hair, 2.5D acoustic diffraction & Dual-ANE M4 gate. |
| `make verify-moonshots` | `tests/verify_moonshots.mm` | Neural/Chebyshev multigrid (`14.5×+` vs Jacobi), QTT `128³` diffusion (`204.8×` compression), Koopman PHNN (`10,000` steps), Dual-ANE Parareal & Radiative GI. |
| `make bench-offload` | `tests/bench_gpu_offload.mm` | ANE offload speedup benchmark comparing GPU-render + ANE-physics concurrency. |
