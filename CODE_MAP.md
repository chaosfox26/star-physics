# Star Physics — Internal Contributor Code Map

Internal contributor map indexing every file, internal `ANEBackendOps` runtime boundary (macOS Direct ANE + iOS public CoreML ANE), `engine/star_physics.mm` facade/bus implementation, shared MIL helpers, all 51 MIL 1.3 physics compilers (with verified tensor shapes and safety invariants), all 17 showcase app modes, all 28 Metal display shaders, and all 20 verification suites.

> **Public Caller Contract:** External SDK callers should use [API_MAP.md](API_MAP.md) (`include/star_physics.h` + `build/libstarphysics.a`), which documents public types, stability tiers, ownership, error semantics, and thread safety without internal engine clutter.
>
> **Architecture Invariant:** Zero Core ML, zero Metal compute shaders, zero CPU physics fallback. All physics executes directly on Apple Silicon ANE hardware via `AppleNeuralEngine.framework` (`_ANEInMemoryModel`, MIL 1.3, `MIL_OPSET = "ios18"`).

---

## 1. Repository Layout & Layer Map

| Path | Layer | Role |
|---|---|---|
| `include/star_physics.h` | Public C11 SDK | Pure-C11 public ABI: opaque handles, structs, enums, 110 exported `sp_*` entry points. |
| `engine/star_physics.mm` | SDK Facade & Bus | C11 wrapper implementations, `SPTiledWorld` cross-tile migration, `SPParticleStream` Dual-ANE streaming, dynamic N-lane `SPWorldBus`. |
| `engine/ane_direct.h` | Internal Runtime API | Internal C/ObjC++ header for ANE probing, `ANE_MIN_GENERATION` (`16`), `MIL_OPSET` (`"ios18"`), canonical CoreML SHA-256 hashing, MIL capture hook, compilation, zero-copy `IOSurface`, multi-IO kernel linking (`c_ext`/`b_aux`), and HW fences. |
| `engine/ane_backend_internal.h` | Internal Backend ABI | Shared internal `ANEKernel`, `ANEBackendOps`, and platform-tuned `ANE_CMD_RING_SIZE` (`3` on iOS, `8` on macOS) shared between `ane_direct.mm` and `ane_coreml_ios.mm`. |
| `engine/ane_direct.mm` | Internal ANE Bridge | Sole file touching private `AppleNeuralEngine.framework` & `IOKit` (strictly guarded `#if !TARGET_OS_IPHONE`); upfront selector probing, `ANEBackendOps` vtable, FW-to-FW fence self-probe + sync fallback, canonical `SP_COREML_V1\n` SHA-256 hashing, MIL capture hook, command ring, content-addressed kernel cache. |
| `engine/ane_coreml_ios.mm` | Public CoreML ANE Backend | 100% public Apple-framework (`CoreML`, `CoreVideo`, `IOSurface`, `Metal`, `Foundation`) `g_coreMLANEBackend` behind `ANEBackendOps` (default on iOS 26+, registerable on macOS for parity testing): AOT `<sha256>.mlmodelc` + `models_manifest.json` loader (`MLComputeUnitsCPUAndNeuralEngine`), fail-loud `MLComputePlan` 100% ANE verifier, 64B-aligned 2D `'L00h'` `IOSurface` → `CVPixelBuffer` → `MLMultiArray` zero-copy `outputBackings`, and per-lane serial GCD + `MTLSharedEventListener` async bridge (`0` CPU state locks). |
| `engine/physics_mil_compiler.h` | Internal Compiler API | Declarations for all 51 `physics_compile_*` MIL 1.3 graph generators + `PhysicsTri3D`, `PhysicsColliderSphere`, `PhysicsJoint3D`, `PhysicsFoliageSpec`, `PhysicsFoliageConfig`, `PhysicsCharacterMotionConfig`, `PhysicsCombatDynamicsConfig`, `PhysicsWeatherSimConfig`, `PhysicsEcosystemBoidsConfig`. |
| `engine/physics_mil_common.h` | Shared MIL Helpers | `MIL_HEADER`, `pack_multi_fp16_chunks`, `mil_align32_bounded`, `mil_all_finite`, `mil_pack_chunks_checked`, `mil_make_blob_checked`, and `MilSSA` flat-SSA builder. |
| `engine/physics_mil_classic.mm` | MIL Compilers (15) | Wave, command-driven wave + normals, calm absorbing pond wave + 8-slot external ripple coupling, cloth, 2D/3D rigid bodies, blast, 65k particles, hair strands, N-body, 2D Navier-Stokes fluid, 3D softbody, ragdolls, gameplay 3D, sphere raycast batch. |
| `engine/physics_mil_geometry.mm` | MIL Compilers (15) | OBBs, trimesh raycast, trimesh-capsule, spatial-tiled 3D, massive particles, joint constraints, vehicles (regular & cmd), shape sweeps, neural SDF, XPBD breakable, Mach-2 CCD, dynamic trimesh, rigid bodies cmd, aerodynamic 3D foliage drift + 8-bank water-touch extractor. |
| `engine/physics_mil_continuum.mm` | MIL Compilers (7) | Double-FP16 stacker, Morton bitonic broadphase, 2.5D sand/mud/Oobleck continuum, unified `L_mat+` material fracture, 2.5D peridynamic shatter shell, 3D D3Q15 volumetric fog (with autonomous floor emitter & ambient breeze), 3D compressible Euler shockwave. |
| `engine/physics_mil_wet_audio.mm` | MIL Compilers (4) | Wet-body surface film, capillary wet cloth, 100%-NPU self-colliding/wet-clumping hair, 2.5D acoustic diffraction. |
| `engine/physics_mil_moonshots.mm` | MIL Compilers (6) | Neural/Chebyshev 4-level multigrid V-cycle, QTT compressed `128³` diffusion + Newton-Schulz, Koopman + Port-Hamiltonian coupler, Parareal batched fine & coarse integrators, multi-bounce radiative GI. |
| `engine/physics_mil_character_combat.mm` | MIL Compilers (2) | Multi-actor 3D character locomotion (360° normalized steering, slope projection/slide, jump/double-jump, sprint, dodge/lunge decay, water drag, `c_ext` link) and multi-actor 3D combat dynamics (knockback, collision-safe pull, launch+ground landing, parry recoil, shockwave, Backward-Euler ribbon inertia, exact-resume hitstop, `b_aux` link). |
| `engine/physics_mil_weather_ecosystem.mm` | MIL Compilers (2) | Regional 3D weather particles & persistent surface-state solver (7 modes, hail bounce, tornado vortex, player-centered wraparound, `b_aux` wetness/snow/drought/charge export) and 4-guild 3D wildlife ecosystem boids solver (habitat bounds, diurnal/nocturnal rest, storm shelter seeking, player flee/curiosity, unit heading & phase oscillator, `c_ext` storm link). |
| `app/ANEPhysicsApp.mm` | Retina Metal Showcase | Interactive 17-mode macOS `NSView` + `CAMetalLayer` showcase app (`FullSuiteView`, `AppController`) with lazy ANE compilation and zero-copy `MTLBuffer` rendering. |
| `app/ANEPhysicsShaders.h` | Metal Display Shaders | 28 vertex/fragment Metal rendering shaders (`0` compute kernels) reading ANE `IOSurface` FP16 buffers directly. |
| `Makefile` | Build & Test Driver | Atomically builds `build/libstarphysics.a`, `build/ios/libstarphysics_ios.a`, `ANEPhysics.app`, all 20 live ANE silicon verification/benchmark binaries (`-Os -flto=thin -Wl,-dead_strip`), and runs `make sync-starmap` / `make check-maps`. |
| `docs/index.html`, `docs/starmap-preview.jpg` | Interactive Code GPS | **Starmap Quest**: self-contained celestial turn-by-turn API & Code Map navigator with splash screen & social link-preview card (GitHub Pages online + full offline local-folder viewer, zero external dependencies). |
| `docs/sync_starmap.py` | Map & Starmap Sync | Zero-dependency Python 3 validator & generator (`make sync-starmap` / `make check-maps`) enforcing 1:1 parity across headers, `Makefile`, `API_MAP.md`, `CODE_MAP.md`, and `docs/index.html`. |
| `tests/` | Verification Suites | 20 hardware-verified test & benchmark programs covering C11 ABI, public CoreML ANE backend parity, numerical stability, multi-lane scheduling, NPU-to-NPU foliage/pond, combat/motion & weather/ecosystem coupling, fail-closed checks, and benchmarks. |

---

## 2. Internal SDK Facade & Bus Implementation (`engine/star_physics.mm`)

> Complete caller-facing public types, parameter bounds, ownership, error contracts, thread safety, and stability tiers for all 110 `sp_*` symbols live in [API_MAP.md](API_MAP.md).

### 2.1 Internal Structs, Casts & Compile-Time ABI Parity

| Symbol / Construct | Location | Role |
|---|---|---|
| `static_assert` ABI checks | `engine/star_physics.mm` | Verifies `sizeof` and `offsetof` parity between `SPTriangle3D`↔`PhysicsTri3D`, `SPColliderSphere`↔`PhysicsColliderSphere`, `SPJoint3D`↔`PhysicsJoint3D`, `SPFoliageSpec`↔`PhysicsFoliageSpec`, `SPFoliageConfig`↔`PhysicsFoliageConfig`, `SPCharacterMotionConfig`↔`PhysicsCharacterMotionConfig`, `SPCombatDynamicsConfig`↔`PhysicsCombatDynamicsConfig`, `SPWeatherSimConfig`↔`PhysicsWeatherSimConfig`, `SPEcosystemBoidsConfig`↔`PhysicsEcosystemBoidsConfig`, and `sizeof(SPCommandPacket) == 16 * sizeof(float)`. |
| `pack_cmd_packet` / `copy_tris` / `copy_joints` / `copy_obstacles` | `engine/star_physics.mm` | Strict-aliasing-safe and bounds-safe conversion helpers bridging public C11 POD structs to internal compiler structs. |
| `as_ane(SPKernel *)` / `as_sp(ANEKernel *)` | `engine/star_physics.mm` | Zero-overhead opaque-handle cast boundary between `SPKernel` and `ANEKernel`. |
| `struct SPTiledWorld` | `engine/star_physics.mm` | Owns `ANEKernel *kernel`, `gridX/gridZ`, `numTiles`, `bodiesPerTile`, `tileSpan`, `halfWorldX/Z`, and `parkY`; performs in-place `O(b)` amortized cross-tile migration via stack `freeCursor[64]`. |
| `struct SPParticleStream` | `engine/star_physics.mm` | Owns `std::vector<ANEKernel *> chunks` stepped in concurrent pairs via `ane_step_dual`. |
| `struct SPWorldBus` | `engine/star_physics.mm` | Owns `SPSceneManifest manifest`, `ANEKernel *kernels[SP_MOD_COUNT]`, `void *cmdRing[8]` (shared 8-slot command `IOSurface` ring), `cmdRingIdx`, and `numANEs` lane capacity. |
| `compile_bus_module` | `engine/star_physics.mm` | Maps each `SPModuleKind` (`0..35`) to its `physics_compile_*` compiler and binds the shared command surface (destroying `k` cleanly on bind failure; `sp_bus_create` guards `module_mask` shifts to `i < 32` while modules `32..35` lazy-load via `sp_bus_load_module`). |
| `validate_bus_lane_batch` | `engine/star_physics.mm` | Zero-heap (stack fast-path) pre-validation of all `SPBusLaneDispatch` entries atomically before any hardware dispatch (loaded modules, `ane_validate_shared_event` on all `signal_event`s and `gpu_done_ev`, `signal_event`/`io_seq` aliasing consistency, cumulative per-`io_seq` `UINT64_MAX` overflow). |

### 2.2 Public Constructor → Internal MIL Compiler Mapping (`sp_create_*` → `physics_compile_*`)

| Public Constructor (`include/star_physics.h`) | Internal MIL Compiler (`engine/physics_mil_*.mm`) |
|---|---|
| `sp_create_obb_3d` | `physics_compile_obb_3d` |
| `sp_create_trimesh_capsule_3d` | `physics_compile_trimesh_capsule_world_3d` |
| `sp_create_raycast_trimesh_3d` | `physics_compile_raycast_trimesh_3d` |
| `sp_create_raycast_spheres_3d` | `physics_compile_raycast_batch_3d` |
| `sp_create_shape_sweeps_3d` | `physics_compile_shape_sweeps_3d` |
| `sp_create_joints_3d` | `physics_compile_joint_constraints_3d` |
| `sp_create_vehicles_3d` | `physics_compile_vehicles_3d` |
| `sp_create_neural_sdf_3d` | `physics_compile_neural_sdf_world_3d` |
| `sp_create_xpbd_breakable_3d` | `physics_compile_xpbd_breakable_3d` |
| `sp_create_ccd_bullets_3d` | `physics_compile_ccd_bullets_3d` |
| `sp_create_dynamic_trimesh_3d` | `physics_compile_dynamic_trimesh_3d` |
| `sp_create_rigid_bodies_cmd_3d` | `physics_compile_rigid_bodies_cmd_3d` |
| `sp_create_vehicles_cmd_3d` | `physics_compile_vehicles_cmd_3d` |
| `sp_create_double_fp16_stack_3d` | `physics_compile_double_fp16_stack_3d` |
| `sp_create_bitonic_broadphase_3d` | `physics_compile_bitonic_broadphase_3d` |
| `sp_create_continuum_25d` | `physics_compile_continuum_25d` |
| `sp_create_material_fracture_3d` | `physics_compile_material_fracture_3d` |
| `sp_create_peridynamic_shell_25d` | `physics_compile_peridynamic_shell_25d` |
| `sp_create_volumetric_fog_3d` | `physics_compile_volumetric_fog_3d` |
| `sp_create_shockwave_euler_3d` | `physics_compile_shockwave_euler_3d` |
| `sp_create_wet_body_film_3d` | `physics_compile_wet_body_film_3d` |
| `sp_create_wet_cloth_3d` | `physics_compile_wet_cloth_3d` |
| `sp_create_wet_hair_3d` | `physics_compile_wet_hair_3d` |
| `sp_create_acoustic_diffraction_25d` | `physics_compile_acoustic_diffraction_25d` |
| `sp_create_neural_multigrid_2d` | `physics_compile_neural_multigrid_2d` |
| `sp_create_qtt_diffusion_128` | `physics_compile_qtt_diffusion_128` |
| `sp_create_koopman_phnn_coupler` | `physics_compile_koopman_phnn_coupler` |
| `sp_create_parareal_fine_batch_2d` | `physics_compile_parareal_fine_batch_2d` |
| `sp_create_parareal_coarse_2d` | `physics_compile_parareal_coarse_2d` |
| `sp_create_radiative_gi_2d` | `physics_compile_radiative_gi_2d` |
| `sp_create_gameplay_3d` | `physics_compile_gameplay_world_3d` |
| `sp_create_rigid_bodies_3d` | `physics_compile_rigid_bodies_3d` |
| `sp_create_particles_3d` | `physics_compile_particles_massive_3d` |
| `sp_create_hair_3d` | `physics_compile_hair_strands` |
| `sp_create_ragdolls_3d` | `physics_compile_ragdoll_swarm_3d` |
| `sp_create_nbody_3d` | `physics_compile_nbody_gravity_3d` |
| `sp_create_fluid_2d` | `physics_compile_fluid_navier_stokes` |
| `sp_create_softbody_3d` | `physics_compile_softbody_3d` |
| `sp_create_cloth_3d` | `physics_compile_cloth_mesh` |
| `sp_create_wave_2d` | `physics_compile_wave_tank` |
| `sp_create_wave_cmd_2d` | `physics_compile_wave_cmd_2d` |
| `sp_create_pond_wave_2d` | `physics_compile_pond_wave_2d` |
| `sp_create_foliage_drift_3d` | `physics_compile_foliage_drift_3d` |
| `sp_create_character_motion_3d` | `physics_compile_character_motion_3d` |
| `sp_create_combat_dynamics_3d` | `physics_compile_combat_dynamics_3d` |
| `sp_create_weather_sim_3d` | `physics_compile_weather_sim_3d` |
| `sp_create_ecosystem_boids_3d` | `physics_compile_ecosystem_boids_3d` |
| `sp_create_blast_2d` | `physics_compile_destruction_blast` |

---

## 3. Internal ANE Transport Runtime (`engine/ane_direct.h` / `engine/ane_direct.mm`)

### 3.1 Internal Architecture & `ANEBackendOps` Dispatch Boundary

All private `AppleNeuralEngine.framework` interaction is localized inside `engine/ane_direct.mm` behind a 12-function-slot (plus backend `name`) `ANEBackendOps` vtable (`g_privateANEBackend`):

| `ANEBackendOps` Slot | Implementation (`engine/ane_direct.mm`) | Responsibility |
|---|---|---|
| `init_backend` | `ane_priv_init_backend` | Loads `/System/Library/PrivateFrameworks/AppleNeuralEngine.framework`, resolves 9 private classes, runs upfront selector probes (`kCoreReqs` + `kFenceReqs`), checks `ANE_MIN_GENERATION`, and calls `ane_priv_probe_hw_fences`. |
| `query_hw` | `ane_priv_query_hw` | Queries `_ANEDeviceInfo` for `hasANE`, `numANEs`, `numANECores`, `aneArchitectureType`, and live IORegistry power states. |
| `compile_load` | `ane_priv_compile_load` | Content-addressed disk/temp staging (`ane_priv_stage_and_compile`), compiles & loads `_ANEInMemoryModel` with `QoS = 21`, caches compiled artifact paths (calling `purgeCompiledModel` on stale/failed cache load). |
| `unload_destroy` | `ane_priv_unload_destroy` | Unloads `_ANEInMemoryModel` (`unloadWithQoS:error:`) and releases the retained handle while preserving the persistent disk cache. |
| `wrap_surface` / `release_surface` | `ane_priv_wrap_surface` / `ane_priv_release_surface` | Wraps/releases `IOSurfaceRef` in `_ANEIOSurfaceObject`. |
| `build_sync_request` / `release_request` | `ane_priv_build_sync_request` / `ane_priv_release_request` | Builds/releases `_ANERequest` binding up to 3 inputs `[inObj, cmdObj?, extInObj?]` and up to 2 outputs `[outObj, auxOutObj?]` without CPU copies. |
| `map_request` / `unmap_request` | `ane_priv_map_request` / `ane_priv_unmap_request` | Pre-maps/unmaps DMA descriptors on the ANE model (`mapIOSurfacesWithRequest:cacheInference:error:`). |
| `eval_sync` | `ane_priv_eval_sync` | Executes synchronous `_ANEInMemoryModel` evaluation (`evaluateWithQoS:options:request:error:`). |
| `eval_async_hw_sync` | `ane_priv_eval_async_hw_sync` | Dispatches hardware FW-to-FW `IOSurfaceSharedEvent` wait/signal request (`ane_priv_submit_fw_fence`, supporting optional `extInObj` and `auxOutObj`), or falls back cleanly to Direct-ANE synchronous eval + CPU shared-event wait/signal if `hwFenceFallbackActive` is set. |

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
| `ane_compile_mil` / `ane_compile_mil_with_cmd` / `ane_compile_mil_ex` | Compiles MIL text + weight blobs, allocates page-aligned ping-pong `IOSurface` buffers + optional 8-slot command ring, optional zeroed default external input (`c_ext`), and optional single-buffered auxiliary output (`b_aux`), marking `syncReqDirty` for lazy DMA mapping. |
| `ane_destroy_kernel(k)` | Tears down requests, model, state surfaces, owned/retained command surfaces, and `extInDefaultSurf` / `extInBoundSurf` / `auxOutSurf`. |
| `ane_get_aux_output_surface` / `ane_aux_output_elem_count` / `ane_ext_input_elem_count` / `ane_bind_ext_input_surface` / `ane_read_aux_output_f32` | Zero-CPU NPU-to-NPU kernel linking (`c_ext` ↔ `b_aux`, with `NULL` unbind to default zeroed surface), element-count queries, and diagnostic aux readback (increments CPU lock counter). |
| `ane_write_state_f32` / `ane_read_state_f32` | FP32↔FP16 state transfer into/out of current active `IOSurface` (checks non-NULL base pointer). |
| `ane_write_cmd_f32` | Locks next command ring `IOSurface`, writes FP16 command payload, and advances `cmdRingIdx` / marks `syncReqDirty` only if lock & base succeed. |
| `ane_create_cmd_surface` / `ane_release_cmd_surface` / `ane_write_cmd_surface_f32` / `ane_bind_shared_cmd_surface` | Standalone shared command `IOSurface` lifecycle (`ane_write_cmd_surface_f32` returns `bool`) so `SPWorldBus` can broadcast one command buffer across all command-enabled kernels. |
| `ane_validate_shared_event` | Pre-flight checks that a `void *` event handle can bridge to `IOSurfaceSharedEvent` (or exposes CPU fallback selectors when `hwFenceFallbackActive`) before any batch dispatch. |
| `ane_lock_state_fp16` / `ane_unlock_state_fp16` / `ane_state_elem_count` / `ane_get_zero_copy_buffers` / `ane_get_zero_copy_iosurfaces` | Direct FP16 pointer access, element count query, zero-copy Metal buffer exposure, and raw ping-pong `IOSurfaceRef` exposure. |
| `ane_step` / `ane_step_async_hw_sync` / `ane_step_async_hw_sync_ex` / `ane_step_async_chain_multi` / `ane_step_dual` / `ane_step_dual_multi` | Synchronous single/dual stepping and asynchronous hardware-fenced single/chained stepping. |
| `ane_get_cache_stats` / `ane_get_cpu_state_lock_count` / `ane_reset_cpu_state_lock_count` / `ane_verify_fail_closed` | Cache counters, CPU-lock audit counters, and fail-closed compiler proof. |
| `ane_set_mil_capture_hook` / `ane_coreml_compute_model_key` | Registers optional MIL+weights capture callback (with optional compile interception) and computes canonical 64-hex SHA-256 (`SP_COREML_V1\n`, weights sorted by `virtualPath`) matching AOT `.mlmodelc` names. |
| `ane_coreml_set_model_dir` / `ane_coreml_set_verify_on_load` / `ane_coreml_verify_compute_plan` | Configures precompiled `.mlmodelc` search directory, toggles load-time `MLComputePlan` enforcement, and verifies 100% Neural Engine placement (`0` CPU/GPU fallback ops) via public CoreML `MLComputePlan`. |
| `ane_get_coreml_backend` / `ane_get_direct_backend` / `ane_register_backend` / `ane_get_active_backend_name` | Exposes `g_coreMLANEBackend` (default on iOS) and `g_privateANEBackend` (default on macOS), allows explicit backend switching for macOS side-by-side CoreML verification, and reports active backend name. |

---

## 4. Shared MIL Helpers & All 51 MIL 1.3 Physics Compilers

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

### 4.2 Classic Solvers (`engine/physics_mil_classic.mm` — 15 compilers)

| Compiler | State Shape | Key Method & Safety Invariants |
|---|---|---|
| `physics_compile_wave_tank` | `[1, 3, S, S]` | 9-point isotropic Laplacian wave optics + solid obstacle mask; `substeps` clamped `1..64`. |
| `physics_compile_wave_cmd_2d` | `[1, 5, S, S]` + `b_cmd[32]` | Command-driven dual-impulse wave optics (`b_cmd` splashes/wakes) + 9-point Laplacian substeps (`1..16`) + on-ANE Sobel `(dh/dx, dh/dz)` normals (`0` CPU locks). |
| `physics_compile_pond_wave_2d` | `[1, 5, S, S]` + `b_cmd[32]` + `c_ext[32]` | Calm absorbing pond wave solver (`substeps` clamped `1..8`, `damping ∈ (0.5, 0.9995]`, `c2 ∈ (0.005, 0.35]`, `ripplePower` clamped `[0.0, 0.35]`, `rippleRadius ∈ (0.005, 0.5]` clamped `[0.012, 0.35]`): injects 8 external NPU touchdown ripples from `c_ext` + 2 wakes from `b_cmd`, clamps capillary phase to `[-4096, 4096]` and gates breeze shimmer (`bAmp > 0.0005`) solely into the Sobel gradient source (never fed back into PDE state). |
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

### 4.3 Geometry, Vehicles, Joints, Sweeps, CCD & Command Solvers (`engine/physics_mil_geometry.mm` — 15 compilers)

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
| `physics_compile_foliage_drift_3d` | `[1, 8, H, W]` + `b_cmd[32]` → `(a_out, b_aux[32])` | Zero-bounce aerodynamic 3D foliage solver (`px, py, pz, vx, vy, vz, settle, surf_flag`): canopy spawns, flutter/gust wind, dry-leaf gust lift, under-bridge floating/airborne clearance, single-frame water touchdown, and 8-bank direct NPU-to-NPU ripple reduction into `b_aux` (uses MIL `select` for binary state switches and clips `c_time` / elliptical radii to prevent FP16 overflow). |

### 4.4 Precision, Broadphase, Continuum, Fracture & Volumetric Solvers (`engine/physics_mil_continuum.mm` — 7 compilers)

| Compiler | State Shape | Key Method & Safety Invariants |
|---|---|---|
| `physics_compile_double_fp16_stack_3d` | `[1, 14, 1, N]` | Scaled-residual Double-FP16 (`p_hi + p_lo * 2^-8`) XPBD stacker (power-of-2 adaptive `carryQ` in `{1..128}`, covering up to `±1024 m`). |
| `physics_compile_bitonic_broadphase_3d` | `[1, 10, 1, N]` | 36-stage branchless 2D `(x, z)` Morton Z-order bitonic sort + `±W` windowed narrowphase (`N` padded to pow2 `64..256`). |
| `physics_compile_continuum_25d` | `[1, 12, S, S]` + `b_cmd[32]` | Antisymmetric edge-flux 2.5D sand, mud & Oobleck shear-jamming continuum; honors `dt` via `dtScale = clamp(dt * 120, 0.25, 4.0)` (exact `1.0x` at `1/120`). |
| `physics_compile_material_fracture_3d` | `[1, 12+3*N, 1, N]` | Unified `L_mat+` constitutive kernel: brittle glass, asymmetric concrete compression/tension, thermal softening, plastic steel bending. |
| `physics_compile_peridynamic_shell_25d` | `[1, 10, S, S]` | Auto-sleeping 8-neighbor bond-severing wave shell (`S <= 2048`, `substeps` clamped `1..8`). |
| `physics_compile_volumetric_fog_3d` | `[1, 18*Z+4, S, S]` + `b_cmd[32]` | 3D D3Q15 perturbation LBM parting fog + thermal buoyancy + autonomous `z=0` floor emitter (`quake_amp > 0`) + optional ambient horizontal breeze (`throttle`/`steer` clamped `[-0.08, 0.08]`) + Sobel `|∇T|` Schlieren tail (`S <= 2048`, `Z` clamped `4..16`). |
| `physics_compile_shockwave_euler_3d` | `[1, 6*Z+4, S, S]` | 3D nonlinear compressible Euler shockwave + wall reflection + Sobel `|∇p|` Schlieren; symmetric momentum bounds `m_lo = -18.0, m_hi = 18.0`. |

### 4.5 Wet-Surface, Wet-Cloth, Wet-Hair & Acoustic Solvers (`engine/physics_mil_wet_audio.mm` — 4 compilers)

| Compiler | State Shape | Key Method & Safety Invariants |
|---|---|---|
| `physics_compile_wet_body_film_3d` | `[1, 8, S, S]` | UV-atlas surface film gravity runoff, overhang dripping, thermal evaporation, and live wet-friction map. |
| `physics_compile_wet_cloth_3d` | `[1, 10, N, N]` | Upward capillary wicking, body-cling adhesion, saturation drip flux, and intentional stylized wet-weight sag boost (`massMul`). |
| `physics_compile_wet_hair_3d` | `[1, 12, L, S]` + `b_cmd[32]` | 100%-NPU systolic conv neighbor window (`±W`) dry self-collision, wet capillary clumping, and centrifugal whip shedding. |
| `physics_compile_acoustic_diffraction_25d` | `[1, 6, S, S]` | Zero-recompile 2.5D isotropic acoustic wave diffraction around live wall masks (`dmpMap = relu(c_dmp - absb)` clamps effective damping `>= 0`). |

### 4.6 Theoretical Moonshot Solvers (`engine/physics_mil_moonshots.mm` — 6 compilers)

| Compiler | State Shape | Key Method & Safety Invariants |
|---|---|---|
| `physics_compile_neural_multigrid_2d` | `[1, 4, S, S]` | `mode == 1`: 4-level Chebyshev/Neural V-cycle (`S -> S/2 -> S/4 -> S/8 -> S`) + `postPolishIters` (`1..48`) smooths; `mode == 0`: skips V-cycle and runs `postPolishIters` (`1..48`) Jacobi smooths (rejects other `mode` values). |
| `physics_compile_qtt_diffusion_128` | `[1, 5, R, 128]` | Quantized Tensor Train `128³` 3D diffusion + pure-`matmul` Newton-Schulz polar orthogonalization (`rank > 0`, clamped `R` to `8..16`). |
| `physics_compile_koopman_phnn_coupler` | `[1, 16, 1, N]` + `b_cmd[32]` | Strictly passive `J = -J^T` Port-Hamiltonian solid↔fluid coupler + `1×1` Deep Koopman turbulence; pre-scales by `0.5` before `ks`/`ims`/`kf`/`imf` so `H_tot` stays FP16-finite up to `qs = 64, ks = 16`. |
| `physics_compile_parareal_fine_batch_2d` | `[1, K, S, S]` | Batched `K`-slice Parareal fine propagator `F` evaluated simultaneously in 1 ANE dispatch. |
| `physics_compile_parareal_coarse_2d` | `[1, 1, S, S]` | Fast Parareal coarse propagator `G` paired on ANE #0 against batched fine `F` on ANE #1. |
| `physics_compile_radiative_gi_2d` | `[1, 8, S, S]` | Direct-ANE multi-bounce colored radiative global illumination around opaque walls (`0.0` wall leak). |

### 4.7 Character Motion & Combat Dynamics Solvers (`engine/physics_mil_character_combat.mm` — 2 compilers)

| Compiler | State Shape | Key Method & Safety Invariants |
|---|---|---|
| `physics_compile_character_motion_3d` | `[1, 24, H, W]` + `b_cmd[32]` + `c_ext[4*H*W]` | Multi-actor 3D character locomotion (`H*W <= 2048` exact FP16 actor slot indexing via `w_idx`): continuous 360° normalized desired heading (zero diagonal speed boost, zero snapping), smooth isotropic bounded acceleration & braking, walkable slope normal projection & unwalkable steep-slope slide, jump/double-jump/gravity arc, sprint momentum scaling, dodge/lunge burst impulses with Padé `[0/2]` exponential friction decay, air control, water wading drag, exact pause freeze (`dt_scale == 0`), and direct NPU-to-NPU `c_ext` combat/hitstop coupling (`0` CPU locks). |
| `physics_compile_combat_dynamics_3d` | `[1, 24, H, W]` + `b_cmd[32]` → `(a_out, b_aux[4*H*W])` | Multi-actor 3D combat dynamics (`H*W <= 2048` exact FP16 actor slot indexing via `w_idx`): knockback stumble decay, collision-safe pull-toward-anchor velocity clamping & early stop, upward+backward ballistic launch with ground-plane contact detection/damping & post-land recovery, parry-deflect recoil + ribbon clang whip, quadratic-falloff radial shockwaves (`r == 0` safe), unconditionally stable Backward-Euler weapon/ribbon spring inertia, exact-resume hitstop time-dilation, static `inv_mass == 0` preservation, and `b_aux` `(eff_vx, eff_vy, eff_vz, hitstop_freeze)` export (`0` CPU locks). |

### 4.8 Regional Weather & Living Wildlife Ecosystem Solvers (`engine/physics_mil_weather_ecosystem.mm` — 2 compilers)

| Compiler | State Shape | Key Method & Safety Invariants |
|---|---|---|
| `physics_compile_weather_sim_3d` | `[1, 16, H, W]` + `b_cmd[32]` → `(a_out, b_aux[4*H*W])` | Multi-particle + persistent surface-state 3D weather dynamics (`H*W <= 2048`, `weather_seeds.bin` deterministic phase/freq/radial/respawn chunks): 7 precipitation modes (`clear/rain/storm/snow/hail/blizzard/tornado`), wind + gust turbulence with `[-pi, pi]` wrapped phase, bouncing hailstones (`vy = |vy| * hailBounce`) with ceiling respawn, Rankine-style cyclonic tornado swirl + inward suction + helical updraft, exact `floor`-wrapped player-centered domain (`±domainHalfXZ`), persistent surface `wetness/snow_accum/drought/storm_charge` with Padé `[0/2]` exponential drying/melting/quenching exported directly in `b_aux`, smooth transition blending, exact pause freeze (`dt_scale == 0`), and strict FP16 NaN/Inf clamping (`0` CPU locks). |
| `physics_compile_ecosystem_boids_3d` | `[1, 16, H, W]` + `b_cmd[32]` + `c_ext[4*H*W]` | Multi-species 4-guild 3D wildlife ecosystem solver (`H*W <= 2048`, `eco_seeds.bin` deterministic phase/freq/orbit-dir/altitude chunks): aerial, aquatic, insect, and terrestrial guilds with hard altitude bands & smooth `1.25 * home_radius` habitat containment, smooth diurnal/nocturnal cosine activity curve, weather shelter seeking (driven by `max(b_cmd.quake_amp, c_ext_storm_charge)` for direct `sp_link_kernels(weather, ecosystem)` coupling), smooth player flee & mid-range curiosity steering with bounded acceleration/speed (`0` teleporting), unit horizontal heading tracking, `[-pi, pi]` wrapped wing/tail/forage oscillator, and exact pause freeze (`0` CPU locks). |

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
| `particle262kVS` / `particle262kFS`, `nbody512VS`, `softbody3DVS` | Point-sprite billboards for 1,048,576 (`4×262k`) batched particles, 512 N-body stars, and 2,048 volumetric jelly nodes. |
| `fsQuadVS` + `fluidFS`, `destructionFS`, `waveFS` | Fullscreen 2D field visualizers sampling ANE FP16 textures (`sampleANE`) for Navier-Stokes fluid, 2D blast/fire, and wave optics. |
| `shrapnel2DVS` / `shrapnel2DFS` | Instanced 2D shrapnel debris overlays on top of `destructionFS`. |
| `clothVS` / `clothFS` | Perspective 3D elastic cloth mesh renderer with near-plane denominator guard (`max(0.25, 2.4 - P.z * 0.55)`). |

---

## 6. Verification & Benchmark Matrix (`Makefile` → `tests/`)

| Make Target | Source File | What It Verifies on Live ANE Silicon |
|---|---|---|
| `make verify-coreml-ane` | `tests/verify_coreml_ane.mm` | End-to-end public CoreML ANE backend verification: canonical SHA-256 determinism, MIL capture → `.mlpackage` protobuf export → `xcrun coremlcompiler compile`, `MLComputePlan` 100% ANE placement (plus fail-loud rejection of `fp32` `erf` & tiny CPU-routed ops), 2D `'L00h'` zero-copy Metal `MTLBuffer`/`MTLTexture` views, sync & 2-lane async `MTLSharedEventListener` execution (`0` CPU state locks) with bit-exact (`0.000000` diff) parity vs Direct ANE across `pond_wave_2d`, `wet_body_film_3d`, and `foliage_drift_3d`. |
| `make verify-code-tester` | `tests/verify_code_tester.mm` | 62 pass/fail regression & Principal-Engine gates + 1 informational lifecycle sanity check: runtime selector/generation probing, IORegistry power enumeration, N-lane bus aliasing/overflow/pre-flight event validation, handle churn (240 cycles), seeded bus & scalar fuzzing + atomic rollback, domain symmetry, 60-step bitwise determinism + save/reload roundtrip, hot-path 0-lock latency + concurrent telemetry, M6 zero-copy plane layout/command wave/autonomous fog emitter, M8 `SPWorldBus(32,33)` async HW-fenced character/combat chaining + 60-tick determinism/hostile-NaN sanitization, M9 `SPWorldBus(34,35)` async HW-fenced weather/ecosystem chaining + 60-tick determinism/hostile-NaN sanitization, and FP16 edge-case numerics across all solvers. |
| `make verify-weather-ecosystem` | `tests/verify_weather_ecosystem.c` | Pure-C11 (`-std=c11 -Wall -Wextra -Wpedantic -Werror`) live ANE suite verifying `sp_create_weather_sim_3d` & `sp_create_ecosystem_boids_3d` (`0` steady-state CPU locks, all 7 weather modes, hail bounce, tornado swirl & updraft, player-centered wraparound, wetness rise & exponential drying, snow accum & melt, drought rise & quench, smooth blending, exact pause freeze, NaN/Inf resilience, all 4 wildlife guilds inside habitat/altitude bounds, diurnal/nocturnal rest, storm shelter seeking, player flee & curiosity without teleporting, `sp_link_kernels(weather, ecosystem)`, `SPWorldBus(34,35)`, 640-tick finite stress, and `< 0.5 ms` ANE latency). |
| `make verify-character-combat` | `tests/verify_character_combat.c` | Pure-C11 (`-std=c11 -Wall -Wextra -Wpedantic -Werror`) live ANE suite verifying `sp_create_character_motion_3d` & `sp_create_combat_dynamics_3d` (`0` steady-state CPU locks, 360° normalization, smooth accel/braking, slope/steep-slide, jump/double-jump, dodge vs lunge, water drag, knockback, pull clamp, launch+landing, parry, shockwave, ribbon spring, hitstop freeze & exact resume, `sp_link_kernels` NPU-to-NPU coupling, `SPWorldBus(32,33)`, 640-tick finite stress, and `< 0.5 ms` ANE latency). |
| `make verify-foliage` | `tests/verify_foliage_pond_coupling.mm` | Hardware-fenced NPU-to-NPU foliage→pond ripple coupling (`0` CPU locks), dry-leaf gust lift vs wet-petal floating retention, under-bridge floating clearance, pause freeze, extreme FP16 phase safety, self-link rejection, `NULL` unbind, and 300-step stability + wind-drifted volumetric fog. |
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
