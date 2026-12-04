# Development Notes & Relocated Code Comments

All explanatory code comments from the `ANEPhysics` codebase have been relocated here so the source files remain clean and concise while preserving full engineering rationale, tensor layouts, solver mathematics, and verification intent.

## Provenance & Scope

- **Relocated:** All ordinary explanatory comments (`//` and `/* ... */`) from `engine/`, `app/`, and `tests/`, including comments inside embedded Metal Shading Language (MSL) display shaders.
- **Retained in source:** None required (no compiler directives, linter suppressions, or license headers were present in comments).
- **Indexing:** Entries are grouped by project-relative file path and the nearest stable symbol or section header so references remain clear even as line numbers evolve.

## File Index

- [`engine/ane_direct.h`](#engineane-directh)
- [`engine/ane_direct.mm`](#engineane-directmm)
- [`engine/physics_mil_compiler.h`](#enginephysics-mil-compilerh)
- [`engine/physics_mil_compiler.mm`](#enginephysics-mil-compilermm) *(historical pre-split comments; current implementation split across `engine/physics_mil_{classic,geometry,continuum,wet_audio,moonshots}.mm` + `engine/physics_mil_common.h`)*
- [`app/ANEPhysicsApp.mm`](#appanephysicsappmm)
- [`tests/verify_ane_only.mm`](#testsverify-ane-onlymm)
- [`tests/verify_full_suite.mm`](#testsverify-full-suitemm)
- [`tests/verify_gameplay_ane.mm`](#testsverify-gameplay-anemm)
- [`tests/verify_obb_3d.mm`](#testsverify-obb-3dmm)
- [`tests/verify_trimesh_capsule.mm`](#testsverify-trimesh-capsulemm)
- [`tests/bench_gpu_offload.mm`](#testsbench-gpu-offloadmm)

## `engine/ane_direct.h`

### `File Scope`

- **`int ane0PowerState;`** — H11ANE CurrentPowerState from IOKit (0=sleep, 1=active)
- **`int ane1PowerState;`** — H11ANE1 CurrentPowerState from IOKit (0=sleep, 1=active)
### `ane_init_runtime`

- Query live Apple Neural Engine silicon & IOKit power states (read-only)
### `ane_poll_power_states`

- Build a MIL BLOBFILE weight buffer (64B file header + 64B chunk header + fp16 payload)
  Caller frees returned buffer with free().
- **`const char *virtualPath;`** — e.g. "@model_path/weights/wave.bin"
### `ane_compile_mil`

- Compile & load a raw MIL 1.3 program directly onto ANE hardware via _ANEInMemoryModel.
  STRICT NO-FALLBACK: If ANE hardware compiler rejects any op, returns NULL and fills errBuf.
### `ane_destroy_kernel`

- Destroy kernel, unload from ANE, release IOSurfaces, remove temp MIL dir
### `ane_write_state_f32`

- Direct zero-copy FP16 IOSurface ping-pong accessors
  Write initial/interactive state into current input surface
### `ane_read_state_f32`

- Read latest output state from current state surface
### `ane_lock_state_fp16`

- ZERO-COPY NATIVE ARM64 FP16 ACCESS (eliminates FP32<->FP16 staging copies!)
  Locks the active IOSurface directly; caller reads/writes native __fp16 elements and unlocks.
### `ane_get_zero_copy_buffers`

- TRUE ZERO-COPY UNIFIED MEMORY ACCESS FOR METAL DISPLAY:
  Returns page-aligned base pointers & byte sizes for both ping-pong IOSurfaces + current active index (0 or 1).
### `ane_step`

- Execute one fused ANE physics dispatch (zero-copy IOSurface ping-pong: in -> out, then swaps).
  Returns hardware dispatch duration in microseconds, or < 0.0 on error.
- TRUE ZERO-CPU-ROUNDTRIP HARDWARE-TO-HARDWARE ANE <-> METAL GPU SYNC!
### `ane_step_async_hw_sync`

- Submits one ANE dispatch ASYNCHRONOUSLY (~26 us CPU submit!) using
  kANEFDisableIOFencesUseSharedEventsKey + kANEFEnableFWToFWSignal + _ANESharedEvents:
  - Optional waitMtlSharedEvent: ANE waits in hardware for GPU to signal waitValue before running.
  - signalMtlSharedEvent: ANE firmware directly signals signalValue on the MTLSharedEvent when done.
  Immediately flips ping-pong index so Metal can immediately call [cb encodeWaitForEvent:] and
  draw straight from ane_get_zero_copy_buffers() with ZERO CPU wait and ZERO memcpy!
### `ane_step_dual`

- Execute two independent ANEKernels concurrently on separate high-priority GCD threads
  to engage BOTH ANEs! `steps0` and `steps1` allow hiding multiple fast ANE #1 steps
  completely inside a heavier ANE #0 dispatch with zero extra wall-clock time!
### `ane_verify_fail_closed`

- Execute a single fail-closed rejection probe: submits an intentionally invalid op to prove
  _ANEInMemoryModel rejects unsupported ops with an error rather than falling back to CPU/GPU.

## `engine/ane_direct.mm`

### `ANEKernel`

- **`void *modelPtr;`** — retained _ANEInMemoryModel
- **`void *tmpDirPtr;`** — *(removed in Milestone M1; temp staging directory is now cleaned up immediately inside `ane_priv_stage_and_compile`)*
- **`void *objAPtr;`** — retained _ANEIOSurfaceObject(surfA)
- **`void *objBPtr;`** — retained _ANEIOSurfaceObject(surfB)
- **`void *reqABPtr;`** — retained _ANERequest (surfA -> surfB)
- **`void *reqBAPtr;`** — retained _ANERequest (surfB -> surfA)
- **`int currentIdx;`** — 0 => surfA holds current state, 1 => surfB holds current state
### `ane_query_hardware_info`

- **`*(uint32_t *)(p + 68) = 2;`** — FP16
### `ane_compile_mil`

- Pre-map both ping-pong IOSurfaces directly into ANE DMA tables for minimum dispatch latency
### `ane_step_async_hw_sync`

- Keep req & shared event objects retained until ANE firmware signals async completion!
### `ane_verify_fail_closed`

- Submit a deliberately non-ANE-lowerable op (fp64 / unsupported op) to prove _ANEInMemoryModel
  fails closed instead of silently falling back to CPU or GPU.

## `engine/physics_mil_compiler.h`

### `physics_compile_wave_tank`

- 1. 2D Wave & Obstacle Tank: tensor [1, 3, 256, 256] FP16
  ch0 = u_cur (wave height), ch1 = u_prev, ch2 = obstacle_mask (1=open water, 0=solid wall)
  Runs `substeps` fused wave+reflection steps per single ANE dispatch!
### `physics_compile_cloth_mesh`

- 2. 2D Elastic Cloth & Soft-Body Mesh: tensor [1, 7, 64, 64] FP16
  ch0,ch1,ch2 = local displacement (dx, dy, dz) in [-4, +4] (FP16 safe!)
  ch3,ch4,ch5 = velocity (vx, vy, vz)
  ch6 = free_mask (0=pinned curtain hook, 1=free vertex)
  Runs `substeps` fused 8-neighbor structural+shear spring + gravity + wind + pin-mask steps on ANE!
### `physics_compile_rigid_bodies`

- 3. Branchless 2D Rigid-Body Collision Engine: tensor [1, 4, 1, N] FP16
  ch0=x, ch1=y, ch2=vx, ch3=vy — ALL in local tile coords [-4, +4] (immune to 64m FP16 freeze!)
  Runs fused all-pairs N x N elastic collisions + 4 solid walls + gravity + damping on ANE!
### `physics_compile_destruction_blast`

- 4. DESTRUCTIBLE BLAST, SHATTERING WALLS, EXPLODING ROCKS, FIREBALL & RISING SMOKE SOLVER
  Tensor: [1, 6, S, S] FP16 -> (p_cur, p_prev, hp, heat, smoke, flash)
  100% branchless MIL 1.3 running `substeps` fused steps straight on ANE silicon!
### `physics_compile_rigid_bodies_3d`

- 5. FULL 3D PHYSX-STYLE RIGID-BODY SOLVER (Variable Radius + Variable Mass + Static Pillars + 3D Contact Damping + Floor Friction!)
  Tensor: [1, 8, 1, N] FP16 (64B-aligned last axis!) ->
  ch0=x, ch1=y, ch2=z, ch3=vx, ch4=vy, ch5=vz, ch6=radius, ch7=invMass (0 = static immovable rock/pillar!)
  100% branchless MIL 1.3 running straight on ANE silicon — ZERO CPU/GPU fallback!
### `physics_compile_particles_65k`

- 6. 65,536-PARTICLE 3D GPU-OFFLOAD VORTEX & FOUNTAIN SWARM ON ANE!
  Tensor: [1, 6, S, S] FP16 (S=256 => 65,536 3D particles!) -> (x, y, z, vx, vy, vz)
  Runs `substeps` fused 3D vortex + updraft fountain + gravity + floor/wall bounce steps per ANE dispatch!
### `physics_compile_hair_strands`

- 7. 256-512 STRAND 3D INDEPENDENT HAIR / FUR SIMULATION ON ANE!
  Tensor: [1, 7, L, S] FP16 (L=32 segments x S=512 independent strands = 16,384 hair nodes!)
  ch0..2 = (dx, dy, dz), ch3..5 = (vx, vy, vz), ch6 = free_mask (0=pinned scalp root, 1=free hair)
  Uses vertical-only 5x1 1D strand stretch+bend convolution (ZERO horizontal cloth coupling!)
### `physics_compile_nbody_gravity_3d`

- 8. 3D NEWTONIAN N-BODY GRAVITATIONAL ASTROPHYSICS ON ANE!
  Tensor: [1, 7, 1, N] FP16 (N=512 => 262,144 exact 3D 1/r^2 gravity pairs/step!)
  ch0..2 = (x, y, z), ch3..5 = (vx, vy, vz), ch6 = mass
  Uses native ANE pow(r^2 + eps^2, -1.5) for softened Newtonian orbital gravity!
### `physics_compile_fluid_navier_stokes`

- 9. 2D TURBULENT NAVIER-STOKES FLUID & RGB SMOKE SOLVER ON ANE!
  Tensor: [1, 6, S, S] FP16 (S=256) -> (vx, vy, pressure, dyeR, dyeG, dyeB)
  Fused finite-difference advection + viscosity + divergence pressure projection + buoyancy!
### `physics_compile_softbody_3d`

- 10. 3D VOLUMETRIC SOFT-BODY / JELLY LATTICE ON ANE!
  Tensor: [1, 48, 8, 32] FP16 -> 8x8x32 = 2,048 3D nodes:
  ch 0..7 = dx(z), ch 8..15 = dy(z), ch 16..23 = dz(z),
  ch 24..31 = vx(z), ch 32..39 = vy(z), ch 40..47 = vz(z)
  Single 24-ch 3x3 conv computes FULL 26-neighbor 3D volumetric springs + floor squash/bounce + gravity!
### `physics_compile_ragdoll_swarm_3d`

- 11. 3D ARTICULATED RAGDOLL / COMPOUND RIG SWARM ON ANE!
  Tensor: [1, 8, 1, N] FP16 (32 ragdolls x 8 joints = 256 3D bodies) -> (x,y,z,vx,vy,vz,rad,invMass)
  Combines internal skeleton bone-length spring matrices + all-pairs 3D collisions + floor/walls!
### `physics_compile_gameplay_world_3d`

- 12. 3D GAMEPLAY PHYSICS WORLD SOLVER ON ANE! (Player Controller + Platform Grounding + Impact Damage HP!)
  Tensor: [1, 10, 1, N] FP16 -> (x, y, z, vx, vy, vz, radius, invMass, hp, contactSensor)
  - ANE computes exact `contactSensor` (ch9: 1.0 if grounded on floor OR standing on top of any raised platform/crate!)
  - ANE computes real-time collision impact damage and deducts `hp` (ch8) automatically on high-speed hits!
  - Compatible with floating-origin local tile shifting for infinite (10 km+) open worlds in FP16!
### `physics_compile_raycast_batch_3d`

- 13. 256-SIMULTANEOUS 3D GAMEPLAY RAYCAST BATCH ENGINE ON ANE! (65,536 Ray-Object Tests / Dispatch!)
  Input  [1, 10, 1, N] FP16: ch0..3=(obj cx,cy,cz,rad), ch4..6=(ray ox,oy,oz), ch7..9=(ray unit dx,dy,dz)
  Output [1, 10, 1, N] FP16: ch0=closest_t (100=miss), ch1=ray_hit(0/1), ch2=obj_hit_mask (occlusion-accurate!),
  ch3..5=(exact 3D hit point x,y,z), ch6..9=pass-through
### `physics_compile_obb_3d`

- 14. PHASE 1: TRUE 3D ORIENTED BOXES (OBBs) + QUATERNION ROTATION + REAL 3D TORQUE ON ANE!
  Tensor: [1, 17, 1, N] FP16 ->
  ch0..2=(px,py,pz), ch3..5=(vx,vy,vz), ch6..9=(qx,qy,qz,qw), ch10..12=(wx,wy,wz),
  ch13..15=(hx,hy,hz half-extents), ch16=invMass (0=static immovable OBB ramp/platform!)
  Evaluates ALL 8 corners of every box against floor, walls, AND every other box's oriented local frame
  with symmetric Newton-3rd-law Action-Reaction forces & real 3D torque (r x F)!
- 3D Triangle definition for Phase 2 arbitrary level geometry (ramps, stairs, doorways, walls, roofs!)
### `physics_compile_raycast_trimesh_3d`

- 15. PHASE 2A: EXACT MÖLLER-TRUMBORE 3D RAY-vs-TRIANGLE-MESH ENGINE ON ANE!
  Tests R simultaneous 3D rays against T arbitrary 3D triangles (e.g. 256 x 256 = 65,536 ray-tri tests/call!)
  Input  [1, 8, 1, R] FP16: ch0..2=(ox,oy,oz), ch3..5=(unit dx,dy,dz), ch6..7=unused
  Output [1, 8, 1, R] FP16: ch0=closest_t (100=miss), ch1=ray_hit(0/1), ch2..4=exact 3D hit point, ch5..7=hit triangle normal!
### `physics_compile_trimesh_capsule_world_3d`

- 16. PHASE 2B + 3: 3D CAPSULE CHARACTER CONTROLLER + DYNAMIC BODIES vs ARBITRARY 3D TRIANGLE MESH ON ANE!
  Tensor: [1, 10, 1, N] FP16 -> (x, y, z, vx, vy, vz, radius, halfHeight, invMass, groundedSensor)
  - halfHeight == 0 => sphere collider; halfHeight > 0 => TRUE vertical 3D Capsule collider (slides up stairs/ramps!)
  - Solves BOTH exact closest-point-on-triangle against ALL T level triangles AND all-pairs N x N body collisions!
### `physics_compile_spatial_tiled_3d`

- 17. PHASE 4: SPATIAL-TILE BROADPHASE 3D RIGID-BODY SOLVER (4,096 ACTIVE 3D BODIES IN 16 TILES x 256!)
  Tensor: [1, 8, 16, 256] FP16 -> 16 spatial tiles of 256 bodies = 4,096 active 3D rigid bodies!
  Solves all 16 tiles in ONE single batched ANE dispatch (16 x 65,536 = 1,048,576 pair checks vs 16.7M all-pairs!)

## `engine/physics_mil_compiler.mm`

### `physics_compile_wave_tank`

- SOLVER 1: 2D WAVE & SOLID OBSTACLE TANK (Fused Multi-Substep on ANE)
  Tensor: [1, 3, S, S] FP16 -> (u_cur, u_prev, obstacle_mask)
- 3x3 wave convolution kernel [C_out=2, C_in=2, 3, 3]
- 9-point isotropic Laplacian stencil (much rounder circular ripples than 5-point!)
- Duplicate mask to 2 channels so elementwise mul has exact matching shape [1, 2, S, S]
### `physics_compile_cloth_mesh`

- SOLVER 2: 3D ELASTIC CLOTH MESH (Fused Multi-Substep Structural+Shear Springs on ANE)
  Tensor: [1, 7, N, N] FP16 -> (dx, dy, dz, vx, vy, vz, free_mask)
  Uses 3x3 spring Laplacian conv + gravity + wind + branchless pin mask!
- 3-channel independent 3x3 spring-Laplacian conv [C_out=3, C_in=3, 3, 3]
  Computes F_spring = kSpring * (sum_cardinal(p_nbr - p) + 0.5 * sum_diag(p_nbr - p))
  Note: on edges with zero-padding, displacement is relative to rest grid, so zero-pad acts gently!
- **`float ks = kSpring * dt;`** — pre-multiplied by dt!
- **`float kd = 0.45f * ks;`** — diagonal shear springs
- dv = SpringConv(p) + ExternalForce*dt
- v_raw = (v + dv) * damping * free_mask
- p_next = clip(p + dt * v_next)
### `physics_compile_rigid_bodies`

- SOLVER 3: BRANCHLESS RIGID-BODY COLLISION ENGINE (All-Pairs N x N on ANE)
  Tensor: [1, 4, 1, N] FP16 (64B-aligned last axis!) -> (x, y, vx, vy) in local [-halfArena, +halfArena]
  Uses Apple's native [1, C=N, 1, S=N] layout via reshape + broadcast sub + reduce_sum!
- Pre-multiply by dt so intermediate forces stay well inside FP16 sweet spot!
- Native ANE [1, C=N, 1, S=N] pairwise differences: dx[i, j] = x[i] - x[j]
- d2 = dx^2 + dy^2, overlap = ReLU((2r)^2 - d2)
- Pairwise repulsion delta-v reduced over axis 3 (j) -> [1, N, 1, 1] -> reshape [1, 1, 1, N]
- 4-wall branchless arena boundaries in [-wallLim, +wallLim]
- Integrate velocity & position
- SOLVER 4: DESTRUCTIBLE BLAST, SHATTERING WALLS, EXPLODING ROCKS, FIRE & SMOKE
### `physics_compile_destruction_blast`

- Tensor: [1, 6, S, S] FP16 -> (p_cur, p_prev, hp, heat, smoke, shatter_flash)
  100% branchless MIL 1.3 on ANE silicon!
  - Shockwave reflects off intact walls/rocks
  - When blast pressure exceeds fractureThresh, walls & rocks CRACK and SHATTER!
  - Shattered material erupts into white-hot sparks (heat) + rising ash plumes (smoke)!
- Kernel 1: 9-point isotropic supersonic blast wave stencil [2, 2, 3, 3]
- Kernel 2: 3x3 impact stress transfer [1, 1, 3, 3] — couples adjacent blast pressure strongly INTO solid wall/rock surfaces!
- Kernel 3: Coupled Fireball Diffusion + Buoyant Rising Smoke [2, 2, 3, 3]
  ch0 = heat (diffuses outward + upward flame lick, cools gently at ~0.965)
  ch1 = smoke (buoyant upward plume + billow diffusion, lingers nicely at ~0.995 + fed by fire!)
  Heat -> Heat (sum = 0.965)
- **`setW(wThermal, 2, 0, 0, 2, 1, 0.21f);`** — sample below -> flames rise!
- Smoke -> Smoke (sum = 0.994: thick billowing rising ash plume!)
- Heat -> Smoke (fireball turns into thick dark smoke as it cools!)
- Pack all 3 kernels into ONE single BLOBFILE ("weight.bin") with 64-byte aligned chunks!
- **`size_t off0 = 64;`** — chunk 0 header (W_wave: 36 fp16 = 72B)
- **`size_t off1 = off0 + 64 + align64(36 * sizeof(uint16_t));`** — chunk 1 header (W_imp:  9 fp16 = 18B)
- **`size_t off2 = off1 + 64 + align64(9 * sizeof(uint16_t));`** — chunk 2 header (W_thm:  36 fp16 = 72B)
- **`*(uint32_t *)(packed + 0) = 3;`** — 3 chunks
- **`*(uint32_t *)(packed + 4) = 2;`** — version 2
- **`*(uint32_t *)(packed + chunkOff + 4) = 2;`** — FP16
- 1. Advance shockwave pressure via 9-point isotropic conv
- 2. Compute impact stress into adjacent walls/rocks: |p_cur| -> 3x3 impact stencil
- 3. Branchless Fracture Gate: damage = ReLU(impact - fractureThresh) * damageRate
- Exact shattered mass this substep = hp_before - hp_after (>= 0, 0 in open air!)
- 4. Branchless solid-wall mask from updated HP: open_air = 1 - clip(12*hp, 0, 1)
- Mask shockwave by surviving solid walls + add secondary fracture recoil pop when rocks blow up!
- 5. Coupled Fireball & Buoyant Rising Smoke + Shatter Sparks & Dust Injection!
- 6. Fracture flash channel (decays + spikes bright whenever stone/wall shatters)
- SOLVER 5: FULL 3D VARIABLE-RADIUS, VARIABLE-MASS RIGID-BODY SOLVER ON ANE
  Tensor: [1, 8, 1, N] FP16 -> (x, y, z, vx, vy, vz, radius, invMass)
### `physics_compile_rigid_bodies_3d`

- - Variable radius collisions: overlap = ReLU((r_i + r_j)^2 - (dx^2 + dy^2 + dz^2))
  - Relative-velocity contact damping (inelastic settling for stacked 3D brick walls!)
  - Per-body invMass (0 = immovable static stone pillars/ramps, 0.2 = heavy boulders, 1.0 = bricks!)
  - Galileo-exact gravity (invMass > 0 falls at -g, static invMass == 0 never moves)
  - Branchless 3D floor + ground friction + 4 arena walls!
- 1. 3D Pairwise differences [1, N, 1, N]
- d2 = dx^2 + dy^2 + dz^2
- 2. Variable-radius overlap gate: ov = ReLU((r_i + r_j)^2 - d2)
- Contact indicator mask: touch = clip(ov * 40, 0, 1)
- 3. Elastic repulsion + relative-velocity contact damping reduced over axis 3
- Relative velocity damping on touching pairs (self-damping is 0 automatically because vx[i]-vx[i]=0)
- 4. Branchless 3D Arena Walls + Floor + Ceiling (using per-body radius!)
  X walls: [-halfArena + rad, +halfArena - rad]
- Z walls
- Floor (floorY + rad) & Ceiling (ceilY - rad)
- Ground friction multiplier when touching floor: fric_mul = 1 - clip(pyb*40, 0, 1) * floorFric
- 5. Mass-weighted force accumulation + Galileo-exact gravity (static invMass==0 gets 0!)
- Integrate velocities (with air damp, ground friction, static lock, and velocity clamp)
- Integrate 3D positions
### `physics_compile_particles_65k`

- SOLVER 6: 65,536-PARTICLE 3D GPU-OFFLOAD VORTEX & FOUNTAIN SWARM ON ANE
  Tensor: [1, 6, S, S] FP16 -> (x, y, z, vx, vy, vz) in [-4, +4]
- 3D Swirling vortex + central updraft fountain + gravity
- Branchless floor / ceiling / walls
- Integrate velocities & positions
### `physics_compile_hair_strands`

- SOLVER 7: 256-STRAND 3D INDEPENDENT HAIR / FUR SIMULATION ON ANE
  Tensor: [1, 7, L, S] FP16 -> (dx, dy, dz, vx, vy, vz, free_mask)
  Uses vertical-only 5x1 stretch+bend 1D strand conv [3, 3, 5, 1] so all S strands
  flow independently without sticking to neighboring strands!
- 3-channel independent 5x1 vertical strand stretch+bend kernel [C_out=3, C_in=3, H=5, W=1]
- Helper: pack multiple float arrays into ONE single MIL 1.3 multi-chunk weight.bin (64-byte aligned chunks)
- **`size_t cur = 64;`** — 64-byte file header
- **`*(uint32_t *)(buf + off + 4) = 2;`** — FP16
### `physics_compile_nbody_gravity_3d`

- SOLVER 8: 3D NEWTONIAN N-BODY GRAVITATIONAL ASTROPHYSICS ON ANE
  Tensor: [1, 7, 1, N] FP16 -> (x, y, z, vx, vy, vz, mass)
  Exact O(N^2) softened 3D gravity: F_i = G * sum_j m_j * (p_j - p_i) / (|p_j - p_i|^2 + eps^2)^(3/2)
- dx[i, j] = x[j] - x[i] (pulls body i toward body j!)
### `physics_compile_fluid_navier_stokes`

- SOLVER 9: 2D TURBULENT NAVIER-STOKES FLUID & RGB SMOKE SOLVER ON ANE
  Tensor: [1, 6, S, S] FP16 -> (vx, vy, p, dyeR, dyeG, dyeB)
  One single 3x3 conv computes dx/dy gradients & Laplacians across all 6 channels!
- Pack 3 tiny 3x3 convolution kernels into ONE single multi-chunk weight.bin:
  W_grad [12, 6, 3, 3]: outputs (d/dx for ch 0..5, d/dy for ch 0..5)
  W_lap  [6, 6, 3, 3]:  outputs 5-point diffusion/viscosity + pressure Jacobi step
  W_div  [1, 3, 3, 3]:  outputs pressure_new = 0.25*sum(p_nbr) - 0.125*(dvx/dx + dvy/dy)
- d/dx: 0.5*(right - left)
- d/dy: 0.5*(down - up)
- **`float alpha = (c < 2) ? visc : (c == 2 ? 0.0f : 0.035f);`** — velocity viscosity + subtle dye diffusion
- p_new = 0.245*(pL+pR+pU+pD) - 0.125*((vxR-vxL) + (vyD-vyU))
- 1. Gradients of all 6 channels & diffusion
- 2. Advect all 6 channels by (vx, vy): phi_adv = df - dt * (vx*gx + vy*gy)
- 3. Pressure Jacobi projection (2 iterations fused!) + subtract grad(p) + dye buoyancy
- Pressure gradient from previous step's gradient channels (b2 = dP/dx, b8 = dP/dy)
### `physics_compile_softbody_3d`

- SOLVER 10: 3D VOLUMETRIC SOFT-BODY / JELLY LATTICE (32x8x8 = 2,048 NODES) ON ANE
  Tensor: [1, 48, 8, 32] FP16 (W=32 => exact 64-byte ANE row alignment!)
  ch 0..7=dx(z), 8..15=dy(z), 16..23=dz(z), 24..47=v(x,y,z)
  A SINGLE 24-channel 3x3 conv computes FULL 26-neighbor 3D volumetric springs!
- W_3d [24, 24, 3, 3]: 3 axes (x,y,z) x 8 Z-layers -> 26-neighbor 3D elastic lattice Laplacian!
- Rest Y coordinates [1, 8, 8, 32] (y in [-1.05, +1.05]) for exact 3D floor collision: y_world = restY + dy!
### `physics_compile_ragdoll_swarm_3d`

- SOLVER 11: 3D ARTICULATED RAGDOLL SWARM (32 RAGDOLLS x 8 JOINTS = 256 BODIES)
  Combines internal skeleton bone-length spring matrices + all-pairs 3D collisions!
  Joints per ragdoll: 0=Head, 1=Chest, 2=Pelvis, 3=LHand, 4=RHand, 5=LFoot, 6=RFoot, 7=MidSpine
- Build [1, N, 1, N] bone stiffness & rest-length-squared matrices packed in ONE weight.bin
- Skeleton bones + cross-bracing so ragdolls hold human silhouette while flopping!
- **`link(b, 0, 1, 0.42f, kBone);`** — Head - Chest
- **`link(b, 1, 7, 0.36f, kBone);`** — Chest - MidSpine
- **`link(b, 7, 2, 0.36f, kBone);`** — MidSpine - Pelvis
- **`link(b, 1, 2, 0.70f, kBone * 0.5f);`** — Chest - Pelvis posture brace
- **`link(b, 1, 3, 0.58f, kBone);`** — Chest - LHand
- **`link(b, 1, 4, 0.58f, kBone);`** — Chest - RHand
- **`link(b, 2, 5, 0.68f, kBone);`** — Pelvis - LFoot
- **`link(b, 2, 6, 0.68f, kBone);`** — Pelvis - RFoot
- Pairwise diffs dx = x_i - x_j
- 1. Collision overlap + 2. Internal Skeleton Bone-Length Spring Constraint!
  Combined pairwise force coefficient: coeff = c_kcd * ReLU((r_i+r_j)^2 - d2) + BK * clip(BR2 - d2, -2.5, 2.5)
  Notice: when d2 > BR2 (bone stretched), (BR2 - d2) < 0, times dx=(x_i-x_j) pulls i TOWARD j!!
- Relative velocity damping on both touching collisions & bone joints!
- Arena walls + floor + ceiling
- Integrate
### `physics_compile_gameplay_world_3d`

- SOLVER 12: 3D GAMEPLAY PHYSICS WORLD ON ANE (Platform Grounding + Impact Damage HP!)
  Tensor: [1, 10, 1, N] FP16 -> (x, y, z, vx, vy, vz, radius, invMass, hp, contactSensor)
- 1. 3D Pairwise collisions
- Elastic repulsion
- Relative velocity damping + GAMEPLAY IMPACT DAMAGE!
- Impact energy on touching pairs -> live ANE gameplay health (ch8) deduction!
- Raised Platform / Crate Grounding Sensor with 14cm foot-probe skin (just like Jolt/Unity CharacterController!)
- Arena walls + floor + ceiling
- Combined Grounded Sensor (Floor OR Standing on Platform/Crate!) + Surface Friction
- Dynamic mask + Galileo gravity + HP deduction
- Integrate velocities & positions
### `physics_compile_raycast_batch_3d`

- SOLVER 13: 256-SIMULTANEOUS 3D GAMEPLAY RAYCAST ENGINE ON ANE!
  65,536 Analytical 3D Ray-Sphere Tests + Closest-Hit Occlusion + 3D Hit Point!
  Input  [1, 10, 1, N]: ch0..3=(cx,cy,cz,rad), ch4..6=(ox,oy,oz), ch7..9=(dx,dy,dz)
  Output [1, 10, 1, N]: ch0=closest_t, ch1=ray_hit, ch2=obj_hit_mask, ch3..5=hit_xyz, ch6..9=pass
- Broadcast rays (axis 1) against objects (axis 3): L = C - O
- tca = dot(L, D)
- d2 = |L|^2 - tpos^2, margin = r^2 - d2
- Valid hit mask: hit = (margin > 0) AND (tca > 0)
- t_cand = hit * t_ent + (1 - hit) * 100.0
- Closest hit distance per ray via native ANE reduce_min!
- Occlusion-accurate object hit mask: ONLY the closest object hit by each ray gets flagged!
- Exact 3D hit point = O + D * closestT
### `MilSSA`

- Tiny flat-SSA MIL 1.3 builder helper (MIL 1.3 requires flat SSA statements, no nested op calls!)
### `physics_compile_obb_3d`

- SOLVER 14 (PHASE 1): TRUE 3D ORIENTED BOXES (OBBs) + QUATERNION ROTATION + REAL TORQUE!
  Tensor: [1, 17, 1, N] FP16 ->
  0..2: pos(x,y,z) | 3..5: vel(vx,vy,vz) | 6..9: quat(qx,qy,qz,qw)
  10..12: angVel(wx,wy,wz) | 13..15: halfExtents(hx,hy,hz) | 16: invMass
- 1. Quaternion -> 3x3 axes (u, v, w)
- 2. All 8 world-space corners & corner velocities [1, 8, 1, N]
- 3. Floor + 4 Arena Walls on all 8 corners (with real torque & floor friction!)
- 4. OBB-vs-OBB Collisions: ALL 8*N corners (slightly inset 0.97 + 1cm face pad so flush identical-width stacks get crisp face normals!)
- Winning shallowest face axis (SAT face normal!) — *1000 ensures crisp 1.0 with zero Z-leak!
- Relative velocity at contact point (including box j's angular velocity w_j x d_j!)
- 5A. ACTION on box i's corners + floor/walls -> net force & torque (r_c x F_c)
- 5B. NEWTON'S 3RD LAW REACTION on box j: F_j = -sum_k(F_pair), tau_j = -sum_k(d_j x F_pair)
- 6. Integrate Linear & Angular Velocity + Quaternion Orientation + Renormalize!
- Exact Quaternion derivative: dq = 0.5*dt * (w x q), then normalize via ANE sqrt + real_div!
### `physics_compile_raycast_trimesh_3d`

- SOLVER 15 (PHASE 2A): EXACT MÖLLER-TRUMBORE 3D RAY-vs-TRIANGLE-MESH ENGINE ON ANE!
  Input  [1, 8, 1, R]: (ox, oy, oz, dx, dy, dz, pad, pad)
  Output [1, 8, 1, R]: (closest_t, ray_hit, hit_x, hit_y, hit_z, hit_nx, hit_ny, hit_nz)
- Pad T up to a multiple of 32 (64-byte FP16 alignment!)
- Pack triangle arrays [1, 1, 1, T]: v0(x,y,z), e1(x,y,z), e2(x,y,z), n(x,y,z)
- h = D x e2
- a = dot(e1, h), safe inv_a = a / (a^2 + eps)
- s = O - v0, u = dot(s, h) * invA
- q = s x e1, v = dot(D, q) * invA, t = dot(e2, q) * invA
- Exact branchless WATER-TIGHT barycentric hit gate (2mm seam eps prevents rays slipping between quad triangles!)
- Winning triangle surface normal
### `physics_compile_trimesh_capsule_world_3d`

- SOLVER 16 (PHASE 2B + 3): 3D CAPSULE CHARACTER CONTROLLER & BODIES vs ARBITRARY 3D TRIANGLE MESH!
  Tensor: [1, 10, 1, N] FP16 -> (x, y, z, vx, vy, vz, radius, halfHeight, invMass, groundedSensor)
  - Exact closest point on EVERY triangle (v0, v1, v2) using precomputed dual barycentric basis!
  - Upright Capsule axis segment clamping: seg_y = py + clip(cp.y - py, -hh, +hh) (hh=0 => sphere!)
  - Plus full N x N dynamic body collisions + floor + 4 arena walls!
- Precompute for each triangle: v0, e1, e2, normal n, and dual barycentric vectors bu, bv!
  For any point q on the triangle plane: u = dot(q - v0, bu), v = dot(q - v0, bv)!
- 1. EXACT CLOSEST POINT ON EVERY 3D TRIANGLE + VERTICAL CAPSULE SEGMENT CLAMPING!
  Project capsule foot point (px, py - hh, pz) onto triangle plane for ramps/floors, while segY handles full shaft height!
- Barycentric (u, v) via precomputed dual basis -> clamp to triangle simplex!
- Closest point on triangle: cp = v0 + uf*e1 + vf*e2
- TRUE 3D VERTICAL CAPSULE AXIS CLOSEST POINT: segY = clamp(cpy, py - hh, py + hh)!
- Vector from triangle closest point to capsule axis closest point
- Outward contact normal & spring + velocity damping along normal
- Triangle-Mesh Slope Grounding Sensor (8cm foot skin & slope normal.y > 0.45 -> walkable ramp/stairs!)
- 2. N x N Dynamic Body-vs-Body Collisions
- 3. Floor (using capsule bottom = py - hh - rad!) & 4 Arena Walls
- 4. Integrate
### `physics_compile_spatial_tiled_3d`

- SOLVER 17 (PHASE 4): SPATIAL-TILE BROADPHASE 3D RIGID-BODY SOLVER (4,096 ACTIVE 3D BODIES!)
  Tensor: [1, 8, K, B] FP16 (K=16 spatial tiles x B=256 bodies = 4,096 active 3D rigid bodies!)
  Breaks the O(N^2) wall: 16 x 256^2 = 1.05M pair checks instead of 16.78M!
- Use batch dimension = K (spatial tiles)! ANE executes all K tiles in ONE single batched dispatch!
  Shape: [K, 8, 1, B] FP16 -> total elements = K * 8 * B = 4,096 * 8 = 32,768 FP16 (64 KB!)

## `app/ANEPhysicsApp.mm`

### `SimMode`

- **`MODE_OBB_TORQUE  = 0,`** — PHASE 1: 128 True 3D Oriented Boxes + Quaternion Rotation + Real 3D Torque (Dominoes & Jenga!)
- **`MODE_TRIMESH_CAP = 1,`** — PHASE 2+3: Playable 1.6m 3D Capsule + Real 3D Triangle-Mesh Level + Möller-Trumbore Ray-Triangle!
- **`MODE_TILED_4096  = 2,`** — PHASE 4: Spatial-Tile Broadphase — 4,096 ACTIVE 3D RIGID BODIES (16 Tiles x 256) in 521 us/step!
- **`MODE_GAMEPLAY_3D = 3,`** — PLAYABLE NPU GAME: WASD + Space Jump + ANE 256-Raycast Laser & Enemy LOS + ANE Impact Damage!
- **`MODE_CITY_1024   = 4,`** — Dual-ANE 1,024-Body 3D Destructible Multi-Building City + Live ANE #1 Shockwave/Fire Floor!
- **`MODE_VFX_262K    = 5,`** — HW MTLSharedEvent SYNC (0 CPU wait): 262,144 3D Particles (ANE #0) + 512 3D Hair Strands (ANE #1)!
- **`MODE_RAGDOLLS_3D = 6,`** — Dual-ANE: 32 Articulated 8-Joint 3D Ragdolls (256 Jointed Bodies) + Blast Floor!
- **`MODE_NBODY_512   = 7,`** — ANE 3D Newtonian N-Body Gravity: 512-Star Colliding 3D Spiral Galaxies (262,144 1/r^2 pairs/step)!
- **`MODE_FLUID_NS    = 8,`** — ANE 256x256 Turbulent Navier-Stokes Fluid & RGB Smoke!
- **`MODE_SOFTBODY_3D = 9,`** — ANE 32x8x8 (2,048-Node) 3D Volumetric Squishy Jelly Soft-Body!
- **`MODE_CLOTH_3D    = 10,`** — ANE 64x64 (4,096-Vertex, 24k Springs) 3D Elastic Cloth!
- **`MODE_WAVE_OPTICS = 11,`** — ANE 256x256 Isotropic Wave Tank + Solid Obstacles!
- **`MODE_BLAST_2D    = 12,`** — Dual-ANE 256x256 Destructible Masonry + 256 2D Shrapnel!
### `clampf`

- **`static constexpr int OBB_N   = 128;`** — 128 Full 3D Oriented Boxes with real Quaternion Rotation & Torque!
- **`static constexpr int CAP_N   = 128;`** — 128 3D Capsules/Bodies colliding against real 3D Triangle Mesh!
- **`static constexpr int TILE_K  = 16;`** — 16 spatial tiles x 256 bodies = 4,096 ACTIVE 3D RIGID BODIES!
- **`static constexpr int GAME_N  = 256;`** — 256 3D gameplay entities + 256 simultaneous 3D raycasts!
- **`static constexpr int PART_S  = 512;`** — 512x512 = 262,144 3D particles!
- **`static constexpr int HAIR_S  = 512;`** — 512 independent strands x 32 segs = 16,384 hair nodes!
- **`static constexpr int RAG_CNT = 32;`** — 32 articulated 8-joint 3D ragdolls = 256 bodies!
- **`static constexpr int NBODY_N = 512;`** — 512 gravitating 3D stars/black holes!
### `BodyMeta3D`

- **`float shapeType;`** — 0=brick/building block, 1=boulder, 2=static pillar/bridge, 3=molten cannonball/meteor
### `makeLookAt`

- DISPLAY-ONLY RETINA METAL SHADERS — ZERO GPU COMPUTE KERNELS!
  Every shader reads DIRECTLY from Dual ANE zero-copy IOSurfaces!
### `FloorVSOut (MSL Shader)`

- ---------- 1. 3D CITY FLOOR + LIVE ANE #1 BLAST/FIRE PROJECTION + FAST CONTACT SHADOWS ----------
### `floor3DFS (MSL Shader)`

- Urban road markings across the 3D city arena!
- Strided soft ambient shadows (capped to <=128 samples so 1,024-body Retina stays locked at 120 FPS!)
### `Body3DVSOut (MSL Shader)`

- ---------- 2. 3D INSTANCED RIGID BODIES (UP TO 1,024 3D BUILDING BLOCKS, BOULDERS & RAGDOLL JOINTS!) ----------
### `obb3DVS (MSL Shader)`

- ---------- PHASE 1: TRUE 3D ORIENTED BOXES (READS REAL ANE QUATERNION & HALF-EXTENTS ZERO-COPY!) ----------
- Real ANE-integrated Quaternion -> 3x3 rotation matrix (ZERO fake spin!)
- Cube mesh is [-0.94..+0.94], scale by 1.064 * (hx, hy, hz) for exact visual contact with OBB faces!
### `trimesh3DVS (MSL Shader)`

- ---------- PHASE 2+3: 3D ARCHITECTURAL TRIANGLE-MESH LEVEL & TRUE 3D CAPSULE CHARACTER SHADERS ----------
### `capsule3DVS (MSL Shader)`

- Stretch sphere vertically by (rad + hh) to show exact 1.6m-tall 3D Capsule silhouette!
### `tiled4096VS (MSL Shader)`

- ---------- PHASE 4: 4,096 BATCHED SPATIAL-TILE 3D BODIES ([16, 8, 1, 256] ZERO-COPY FROM ANE!) ----------
### `LineVSOut (MSL Shader)`

- ---------- 3. 3D RAGDOLL SKELETON BONES (READS DIRECTLY FROM ZERO-COPY ANE RAGDOLL IOSURFACE!) ----------
### `ragdollBoneVS (MSL Shader)`

- 32 ragdolls x 7 bones x 2 endpoints = 448 line vertices
### `LaserSeg3D (MSL Shader)`

- 3D Gameplay Laser Beams (Player Hitscan Sight + 24 AI Enemy LOS Rays — endpoints read directly from ANE #1 Raycast Engine!)
### `PartVSOut (MSL Shader)`

- ---------- 4. 262,144 3D PARTICLES (ZERO-COPY + HW MTLSharedEvent SYNC!) ----------
### `hair512VS (MSL Shader)`

- ---------- 5. 512 INDEPENDENT 3D HAIR STRANDS x 32 SEGMENTS (16,384 VERTICES!) ----------
### `nbody512VS (MSL Shader)`

- ---------- 6. 512-BODY 3D NEWTONIAN N-BODY GALAXIES (ZERO-COPY FROM ANE!) ----------
### `softbody3DVS (MSL Shader)`

- ---------- 7. 32x8x8 = 2,048-NODE 3D VOLUMETRIC SOFT-BODY JELLY (ZERO-COPY FROM ANE!) ----------
- 2048 nodes: z in 0..7, y in 0..7, x in 0..31 -> [1, 48, 8, 32]
### `GridUniforms (MSL Shader)`

- ---------- 8. 2D FLUID, DESTRUCTION, WAVE, SHRAPNEL & 3D CLOTH SHADERS ----------
### `@implementation FullSuiteView`

- 18 Direct-to-Silicon Apple Silicon ANE Physics Solvers — ZERO GPU compute, ZERO CPU fallback!
- **`ANEKernel *_obbK;`** — PHASE 1: 128 Full 3D Oriented Boxes + Quaternion Rotation + Real Torque!
- **`ANEKernel *_triCapK;`** — PHASE 2+3: 128 3D Capsules/Bodies vs Real 3D Triangle-Mesh Level!
- **`ANEKernel *_rayTriK;`** — PHASE 2A: 256 Simultaneous Exact Möller-Trumbore Ray-vs-Triangle-Mesh!
- **`ANEKernel *_tiled4096K;`** — PHASE 4: 16 Spatial Tiles x 256 Bodies = 4,096 ACTIVE 3D RIGID BODIES!
- **`ANEKernel *_gameK;`** — 256-body 3D Gameplay World (Player + Platform Grounding + Impact Damage HP!)
- **`ANEKernel *_rayK;`** — 256-simultaneous 3D Gameplay Raycast Engine (65,536 tests + occlusion!)
- **`ANEKernel *_cityK;`** — 1,024 3D rigid bodies (gravity)
- **`ANEKernel *_cityZGK;`** — 1,024 3D rigid bodies (Zero-G)
- **`ANEKernel *_blastK;`** — 256x256x6 destructible blast/fire/smoke
- **`ANEKernel *_part262kK;`** — 262,144 3D particles (512x512 x 4 substeps)
- **`ANEKernel *_hair512K;`** — 512 3D hair strands x 32 segs (16,384 nodes)
- **`ANEKernel *_ragdollK;`** — 32 articulated 8-joint 3D ragdolls (256 jointed bodies)
- **`ANEKernel *_nbodyK;`** — 512 3D Newtonian gravitating stars/black holes
- **`ANEKernel *_fluidK;`** — 256x256x6 Navier-Stokes turbulent fluid & RGB smoke
- **`ANEKernel *_softBodyK;`** — 32x8x8 (2,048-node) 3D volumetric squishy jelly
- **`ANEKernel *_clothK;`** — 64x64 (4,096-vertex) 3D cloth
- **`ANEKernel *_waveK;`** — 256x256 wave optics + solid obstacles
- **`ANEKernel *_shrap2DK;`** — 256 2D shrapnel rigid bodies
- TRUE ZERO-COPY Metal buffers wrapping EVERY ANE IOSurface directly!
- TRUE ZERO-CPU-ROUNDTRIP HARDWARE SYNC EVENTS (ANE firmware -> MTLSharedEvent -> Metal GPU!)
- Playable NPU Game State (WASD + Space Jump + Aim Raycast + Enemy LOS + Score!)
### `-[FullSuiteView initAllSolversAndDisplay:]`

- Build the Phase 2+3 Architectural 3D Level Triangle Mesh (30-deg Ramp + Upper Deck + Open Doorway Wall + Side Ramps!)
- 1. Wide 30-degree sloped ramp rising toward -Z (from z=+2.0, y=-2.5 up to z=-1.46, y=-0.50!)
  2. Elevated Upper Sniper Deck at y = -0.50
  3. Solid Wall with OPEN DOORWAY PORTAL at z = +3.2 (open portal x in [-1.1, +1.1]!)
- 4. Side angled cover walls
- Compile ALL 18 Direct-to-Silicon MIL 1.3 Physics Solvers straight onto Apple Silicon ANE!
- Display-Only Retina Metal Setup (ZERO GPU compute!)
- Wrap ALL ANE kernels' ping-pong IOSurfaces directly as TRUE ZERO-COPY Metal buffers!
- **`_laserBuf    = [_dev newBufferWithLength:32 * 48                     options:MTLResourc...`** — up to 32 LaserSeg3D (48B each)
- Background IOKit Dual-ANE power poller (0 us on UI thread!)
### `-[resetOBBScene:]`

- PHASE 1: 128 TRUE 3D ORIENTED BOXES (OBBs) + QUATERNION ROTATION + REAL TORQUE!
### `-[FullSuiteView resetOBBScene:]`

- **`p[9*OBB_N + i] = (__fp16)1.0f;`** — identity quat
- Build quaternion: R_y(yaw) * R_z(tiltZ)
- DOMINOES + FLAT-STACKED JENGA TOWER!
  1. 18-Domino curved line smashing right into a 5-story flat Jenga tower!
- 2. Flat-stacked 3D Jenga Tower at the end of the dominoes (x = +3.9!)
- 3. Second parallel flat-stacked brick wall in back (z = -2.4) + tilted dropping blocks!
- 4. Three tilted rectangular blocks dropping from midair so you immediately watch real corner torque tip them flat!
- MASSIVE 3D JENGA SKYSCRAPER + TUMBLING WRECKING CUBE!
### `-[resetTriMeshCapsuleScene]`

- PHASE 2 + 3: PLAYABLE 1.6m 3D CAPSULE CHARACTER + REAL TRIANGLE-MESH LEVEL!
### `-[FullSuiteView resetTriMeshCapsuleScene]`

- Slot 0: YOU — 1.6m-tall 3D Capsule Character (rad=0.30, halfHeight=0.50) at bottom of the 30-deg triangle ramp!
- 28 dynamic boulders & orbs perched on the upper deck & ramp ready to roll down!
### `-[resetTiled4096Scene]`

- PHASE 4: SPATIAL-TILE BROADPHASE — 4,096 ACTIVE 3D RIGID BODIES (16 TOWERS)!
### `-[FullSuiteView resetTiled4096Scene]`

- 16 spatial tiles in a 4x4 megacity grid — 256 active 3D blocks per tower = 4,096 ACTIVE 3D BODIES!
### `-[resetPlayableGame]`

- SCENE 0: PLAYABLE 3D NPU ARENA GAME (WASD + JUMP + ANE RAYCAST LASER + ENEMY LOS!)
### `-[FullSuiteView resetPlayableGame]`

- **`p[1*GAME_N + i] = (__fp16)-50.0f;`** — park inactive slots cleanly out of play
- Slot 0: THE PLAYER! (Glowing Cyan-Gold Hero!)
- Slots 1..30: Raised Static Stone Platforms, Jump Pads & Solid Cover Pillars (invMass = 0!)
- Stepping-stone jump staircase up to central sniper platform!
- Two tactical cover walls (hide behind these to break Enemy AI Line-of-Sight raycasts!)
- Raised east & west sniper towers
- Slots 32..95: Dynamic Pushable & Destructible Cover Crates!
- Slots 112..127: 16 Red Glowing Enemy Target Drones (ANE tracks HP + shoots live LOS rays toward player!)
### `-[FullSuiteView firePlayableWeapon]`

- 1. Apply INSTANT ANE Hitscan Laser Damage to whichever exposed enemy/crate ANE #1 Ray #0 hit!
- 2. Also fire a physical 3D Plasma Bolt (triggers ANE-computed collision impact damage!)
### `-[clearBlastFloor]`

- SCENE 1: 1,024-BODY FULLY DESTRUCTIBLE 3D MULTI-BUILDING CITY!
### `-[FullSuiteView load3DCityScene:]`

- FULL 3D DESTRUCTIBLE CITY WITH 7 MULTI-STORY BUILDINGS (~900+ LIVE 3D BLOCKS!)
  1. NW Glass Skyscraper (4x4 hollow x 10 stories = 124 blocks)
  2. NE Sandstone Skyscraper (4x4 hollow x 10 stories = 124 blocks)
  3. Central Grand Citadel (5x5 hollow x 7 stories = 121 blocks)
  4. SW Brick Apartment Building (4x3 hollow x 7 stories = 72 blocks)
  5. SE Concrete Office Tower (4x3 hollow x 8 stories = 82 blocks)
  6. North Command Keep (3x3 hollow x 9 stories = 73 blocks)
  7. South Twin Bridge Towers + Arched Bridge Deck (static cyan piers + destructible deck!)
- Static bridge piers (invMass=0 -> immovable) + destructible roadway blocks across!
- West & East perimeter guard walls
- Two giant opening wrecking boulders already screaming toward the Central Citadel!
- SCENE 1: MASSIVE 1,024-BODY BOULDER AVALANCHE VALLEY!
  Wide static diagonal canyon chute (invMass=0)
- Village of 6 brick houses waiting at the foot of the avalanche!
- 40 giant heavy granite boulders crashing down the ramp!
### `-[resetVFX262kAndHair]`

- SCENES 2-9: 262k PARTICLES+HAIR, 32 RAGDOLLS, N-BODY, FLUID, SOFT-BODY, CLOTH, WAVE, BLAST
### `-[FullSuiteView resetRagdolls3D]`

- 8 joints per ragdoll: 0=Head, 1=Chest, 2=Pelvis, 3=LHand, 4=RHand, 5=LFoot, 6=RFoot, 7=MidSpine
### `-[FullSuiteView resetNBodyGalaxies]`

- Two colliding 3D spiral galaxies (256 stars each) with supermassive black-hole cores!
- Supermassive core at base + 0
### `-[FullSuiteView resetFluidJets]`

- Inject two colliding turbulent neon plasma jets (left cyan -> right, right orange-magenta -> left)!
### `-[FullSuiteView dropSoftBodyJelly]`

- Lift entire 32x8x8 volumetric jelly block +2.0m into the air with a slight playful spin/tilt!
### `-[stepAndPresent]`

- MAIN FRAME LOOP: 100% DIRECT DUAL-ANE PHYSICS + ZERO-COPY RETINA METAL DISPLAY
### `-[FullSuiteView stepAndPresent]`

- Visual spin/cooling on 3D city & ragdoll metadata (zero physics math on CPU!)
- Continuous interactive jet emitter in Fluid mode so vortices stay alive & lush!
- 1. 100% DIRECT-TO-SILICON DUAL-ANE PHYSICS EXECUTION
- PHASE 1: 128 Full 3D Oriented Boxes with real Quaternion Rotation & Torque (3 substeps/frame!)
- PHASE 2 + 3: Playable 1.6m 3D Capsule Character + Real 3D Triangle-Mesh Level + Möller-Trumbore Ray-Triangle!
- Feed Player's Aim Ray (#0) into ANE #1 Möller-Trumbore Ray-vs-Triangle-Mesh solver!
### `LaserSeg3D`

- Read ANE #1 Möller-Trumbore triangle hit point & exact hit surface normal!
- **`ls[lc++] = {{end0.x, end0.y, end0.z, 1}, {nEnd.x, nEnd.y, nEnd.z, 1}, {1.0f, 0.85f, 0.2...`** — Yellow surface normal vector!
- PHASE 4: 4,096 ACTIVE 3D RIGID BODIES (16 Spatial Tiles x 256) on ANE #0 || Blast Floor on ANE #1!
- PLAYABLE NPU GAMEPLAY LOOP:
  1) Apply player WASD + Spacebar Jump (ONLY allowed if ANE's contactSensor says grounded!)
  2) Copy 256 world objects + build Player Aim Ray (#0) + 16 AI Enemy LOS Rays (#1..16)
  3) Run ANE #0 (3D Gameplay World + Grounding + Damage) || ANE #1 (256 Simultaneous 3D Raycasts) CONCURRENTLY!
- Camera-relative WASD steering
- ANE-Gated Platformer Jump!
- Check enemies whose ANE-computed HP hit 0 -> award score & clear!
- Gentle patrol hover velocity so targets move in 3D!
- Populate ANE #1's 256-Raycast tensor with live world objects + Player Aim Ray + 16 AI LOS Rays!
- Exclude player self from Ray #0 by offsetting origin just outside player radius along aim dir
- Rays #1..16: Live AI Enemy Line-of-Sight checks from each living enemy straight toward the player!
- CONCURRENT DUAL-ANE GAMEPLAY TICK (~206 us total!): ANE #0 World || ANE #1 256 Raycasts!
- Read ANE #1 raycast hit endpoints to draw crisp 3D Player Laser + AI Enemy LOS rays!
- Check if ANE ray hit the player (close to pNow) vs blocked by a cover wall!
- DUAL-ANE 3D CITY: ANE #0 runs 2 full 1,024-body 3D rigid-body steps (2.1M 3D pair checks!)
  WHILE ANE #1 runs 6 fused shockwave/fireball floor steps IN PARALLEL!
- TRUE ZERO-CPU-ROUNDTRIP HARDWARE MTLSharedEvent SYNC!
- 2. TRUE ZERO-COPY RETINA METAL DISPLAY (NO GPU COMPUTE!)
- Draw ALL 128 True 3D Oriented Boxes reading ANE's real Quaternion & Half-Extents zero-copy!
- Draw the real 3D Architectural Triangle-Mesh Level (30-deg Ramp + Upper Deck + Open Doorway Wall!)
- Draw the 1.6m-tall 3D Capsule Character + Dynamic Orbs directly from ANE #0 IOSurface!
- Draw ALL 4,096 ACTIVE 3D RIGID BODIES straight from ANE #0's [16, 8, 1, 256] Zero-Copy IOSurface!
- Draw LIVE ANE #1 3D Player Laser Sight + 16 Enemy Line-of-Sight Rays!
### `-[FullSuiteView updateAimRayFromPt:]`

- Intersect mouse ray with player's horizontal plane (y = player.y) to aim hero's 3D laser cleanly!

## `tests/verify_ane_only.mm`

### `main`

- 1. Fail-closed verification
- 2. Solver 1: 2D Wave & Solid Obstacle Tank (256x256, 8 fused substeps)
- Open water = 1.0, solid barrier wall with double slit at x=128!
- Drop ripple on left side of barrier at (90, 128)
- **`float wallLeak = fabsf(waveState[0 * WS * WS + 128 * WS + 128]);`** — inside solid wall!
- 3. Solver 2: 3D Elastic Cloth Mesh (64x64 = 4,096 vertices, 8 fused substeps)
- Pin top row hooks (row 0, every 16th vertex + corners) -> free_mask = 0.0; rest = 1.0
- **`float pinMove = fabsf(clothState[1 * CN * CN + 0 * CN + 0]);`** — pinned top-left corner dy
- **`float midSag = clothState[1 * CN * CN + (CN / 2) * CN + (CN / 2)];`** — center dy (should sag < 0!)
- **`float midWind = clothState[2 * CN * CN + (CN / 2) * CN + (CN / 2)];`** — center dz (wind > 0!)
- 4. Solver 3: Branchless Rigid-Body Collision Engine (128 bodies, 16,384 pairs/step on ANE)
- Set bodies 0 and 1 on direct head-on collision course at center!
- 5. DUAL-ANE CONCURRENT EXECUTION: Run Wave Tank (ANE 0) + Cloth Mesh (ANE 1) AT THE SAME TIME!
- 6. Solver 4: DESTRUCTIBLE BLAST, SHATTERING WALLS, FIREBALL & RISING SMOKE (256x256, 6 ch, 6 fused steps)
- 7. 256-Body Shrapnel Rigid Bodies (65,536 pair checks/step) + DUAL-ANE Blast + 256 Shrapnel!
- Pack 2 shrapnel steps on ANE #1 completely inside ANE #0's 6-step blast window!
- 8. FULL 3D VARIABLE-RADIUS, VARIABLE-MASS RIGID-BODY SOLVER (256 3D bodies, 65,536 pairs/step!)
- Body 0: Giant heavy 3D boulder (r=0.55, invMass=0.20) moving +X at 6.0 m/s
- Body 1: Light wall brick (r=0.26, invMass=1.0) right in its path!
- Body 2: Static immovable pillar (r=0.40, invMass=0.0)

## `tests/verify_full_suite.mm`

### `main`

- 1. 1,024-Body 3D Destructible City Rigid-Body Engine
- 2. 512-Body 3D Newtonian N-Body Gravity
- Body 0 at x=-2, Body 1 at x=+2 with heavy mass=5 -> must pull Body 0 toward +X!
- 3. 256x256 Turbulent Navier-Stokes Fluid & RGB Smoke
- **`p[0*S*S + y*S + x] = (__fp16)1.8f;`** — rightward jet
- **`p[3*S*S + y*S + x] = (__fp16)2.0f;`** — red dye
- 4. 32x8x8 Volumetric 3D Soft-Body Jelly Lattice (2,048 nodes!)
- Drop from +1.2m above center
- 5. 32 Articulated 8-Joint 3D Ragdolls (256 constrained + colliding 3D joints)
- Stretch ragdoll 0's head (joint 0) vs chest (joint 1) to 1.2m (rest=0.42m) -> bone must pull them together!
- **`p[0*N + 0] = (__fp16)0.0f; p[1*N + 0] = (__fp16)1.2f;`** — head
- **`p[0*N + 1] = (__fp16)0.0f; p[1*N + 1] = (__fp16)0.0f;`** — chest
- 6. 262,144-Particle Swarm + 512-Strand Hair Dual-ANE Concurrent Test
- **`ane_step_dual(p262k, h512, &uA, &uB);`** — warmup

## `tests/verify_gameplay_ane.mm`

### `seedGameplayTestWorld`

- Park inactive slots out of play at y = -50.0 (invMass = 0 so they never move or interact)
  Slot 0: Player hovering above a raised static platform at y = -0.15 (platform top is y = -0.70, touch at y = -0.35)
- Slot 1: Raised static platform directly under player at y = -1.2, rad = 0.50 (invMass=0!)
- Slot 2: Enemy target drone at x=+2.0, y=-1.5, z=0.0, HP=1.0
- Slot 3: Fast plasma projectile flying straight into Enemy Drone at vx = +14.0 m/s!
### `main`

- [1] BIT-EXACT DETERMINISM TEST (200 STEPS x 2 INDEPENDENT RUNS!)
- [2] RAISED-PLATFORM GROUNDING SENSOR + ANE IMPACT DAMAGE HP PROOF!
- Step 1: player is midair above platform -> contactSensor MUST be 0
- Run 90 steps: player lands & settles on raised static platform AND projectile slams enemy drone!
- [3] 256 SIMULTANEOUS 3D GAMEPLAY RAYCASTS (65,536 TESTS + OCCLUSION!)
- Place Cover Wall (obj #5) at z = +2.5, rad = 0.5 (front surface at z = +2.0!)
  Place Occluded Enemy (obj #6) directly BEHIND cover at z = +5.5, rad = 0.5
  Place Exposed Enemy (obj #7) off to the right at x = +4.0, rad = 0.5 (front surface at x = +3.5!)
- Ray #0: shoots straight down +Z -> MUST hit Cover #5 at t=2.0 and NOT Occluded Enemy #6!
- Ray #1: shoots straight down +X -> MUST hit Exposed Enemy #7 at t=3.5!
  Ray #2: shoots straight UP +Y -> MUST MISS (t=100.0, hit=0.0)!
- [4] 10-KILOMETER FLOATING-ORIGIN OPEN WORLD PROOF (SOLVES 64m FP16 FREEZE!)
- **`double worldOriginX = 10000.0;`** — Player starts TEN KILOMETERS from world origin!
- Local coords near 0.0, velocity = +1.0 m/s (the exact speed that FREEZES dead at 64m in raw FP16!)
- Run 240 steps (2.0 seconds of slow walking at 1 m/s at x = 10,000 m!) with automatic floating-origin rebasing!
- **`wp[3*N+0] = (__fp16)1.0f;`** — hold constant walk speed 1.0 m/s
- [5] DUAL-ANE CONCURRENT GAMEPLAY TICK (ANE #0 Physics || ANE #1 256 Raycasts)

## `tests/verify_obb_3d.mm`

### `clearBoxes`

- **`p[1*N + i] = (__fp16)-50.0f;`** — park inactive out of play
- **`p[9*N + i] = (__fp16)1.0f;`** — identity quaternion qw = 1
### `main`

- [1] TILTED CORNER DROP -> REAL TORQUE TIPPING & FLAT SETTLING!
- [2] FLAT 3-BRICK VERTICAL STACK STABILITY!
- [3] REAL 3D DOMINO CHAIN TOPPLE (5 TALL THIN DOMINOES)!
- **`float tilt = (d == 0) ? 0.22f : 0.0f;`** — tilt Domino #0 slightly right & give it a nudge!
- [4] SPEED BENCHMARK: 64 OBBs AND 128 OBBs!

## `tests/verify_trimesh_capsule.mm`

### `main`

- Build a REAL 3D architectural level triangle mesh:
  1. 30-degree sloped ramp rising along -Z (from z=+2.0, y=-2.5 up to z=-1.464, y=-0.50!)
  2. Wall with an OPEN DOORWAY PORTAL at z = -2.0 (left pillar x in [-4,-1], right pillar x in [+1,+4], lintel above y=0.5!)
  3. Upper platform deck at top of ramp (y = -0.50, z in [-3.5, -1.464])
  30-deg sloped ramp: width x in [-2.5, +2.5], rise dy=2.0 over run dz=3.464 -> slope angle = 30 deg, normal=(0, cos30, sin30)=(0, 0.866, 0.500)!
  Upper deck at y = -0.5
  Doorway wall at z = +3.0 (facing -Z toward origin): LEFT solid wall x in [-4, -1], RIGHT solid wall x in [+1, +4], OPEN PORTAL x in [-1, +1]!
- Lintel above doorway (y in [+1.2, +2.5], x in [-1, +1])
- [1] PHASE 2A: EXACT MÖLLER-TRUMBORE 3D RAY-vs-TRIANGLE-MESH (256 RAYS)!
- Ray 0: straight through OPEN DOORWAY PORTAL (x=0, y=0, z=0 -> +Z) -> MUST PASS THROUGH (miss=100.0)!
  Ray 1: at LEFT WALL beside doorway (x=-2.0, y=0, z=0 -> +Z) -> MUST HIT at exact t = 3.000 m!
  Ray 2: straight DOWN onto 30-deg SLOPED RAMP at (x=0, y=1.0, z=0.268 -> -Y) -> midpoint of ramp is y=-1.50 -> t=2.500 m, normal=(0, 0.866, 0.500)!
- [2] PHASE 2B + 3: TRUE 3D CAPSULE CHARACTER CONTROLLER CLIMBING 30-DEG TRIANGLE RAMP!
- Slot 0: 1.6m-tall 3D Capsule Character (rad=0.30, halfHeight=0.50 -> bottom at y-0.80) at foot of 30-deg ramp (z=+2.1)!
- Slot 1: Capsule walking straight into the solid LEFT doorway wall (x=-2.0, z=+2.0 -> +Z) -> MUST STOP before z=+3.0!
- Smooth character controller steering (never overwrite wall collision impulse!)
- [3] PHASE 4: SPATIAL-TILE BROADPHASE — 4,096 ACTIVE 3D RIGID BODIES IN ONE ANE DISPATCH!
- Seed all 16 tiles x 256 bodies = 4,096 active 3D falling & colliding bodies!

## `tests/bench_gpu_offload.mm`

### `VSOut (MSL Shader)`

- 1. Heavy AAA-style 3D Fragment Render Load (raymarched PBR lighting pass on 1920x1080 target)
  Simulates a saturated GPU rendering frame so we can measure REAL GPU time saved by offloading physics to ANE!
### `heavyRenderFS (MSL Shader)`

- 48-step volumetric/raymarch PBR lighting loop to keep Apple Silicon GPU ALU saturated (~6-10 ms/frame at 1080p)
- Sample 1 particle from the zero-copy ANE particle buffer so the render pass genuinely consumes ANE output!
### `gpuParticles65k (MSL Shader)`

- 2. Identical 65,536-Particle 3D Vortex & Fountain Physics Compute Shader (for honest GPU vs ANE offload comparison!)
### `gpuHairStrands (MSL Shader)`

- 3. Identical 256-Strand x 32-Segment 3D Hair Physics Compute Shader (8,192 nodes x 8 substeps)
### `main`

- 1. COMPILE 65,536-PARTICLE VORTEX SWARM & 256-STRAND 3D HAIR ON ANE!
- Seed 65,536 particles in a 3D ring around the center
- Test strand independence: zero wind test? We have uniform wind, so check root pin + lateral delta between nudged strand #10 vs #11!
- Give strand #10 an extra sideways kick at mid-strand (row 16), leave strand #11 & #12 untouched
- 3. ZERO-COPY + ZERO-CPU-ROUNDTRIP HARDWARE SYNC PROOF ON 65k PARTICLES!
- Immediately queue GPU wait BEFORE ANE finishes!
- 4. HEAD-TO-HEAD GPU RESOURCE OFFLOAD BENCHMARK!
  Saturated 1080p Raymarch Render + 4x 65k Particle Substeps + 8x Hair Substeps
- Run multiple particle/hair batches per frame to represent a heavy AAA visual VFX budget:
  - 16 x 4 substeps on 65,536 particles = 4,194,304 particle updates/frame!
  - 16 x 8 substeps on 8,192 hair nodes  = 1,048,576 hair-node updates/frame!
  While GPU renders a saturated 1080p 48-step volumetric raymarch pass (~2.5 ms/frame).
- (A) Baseline: Heavy 1080p Render ONLY
- (B) Traditional GPU Compute: Heavy 1080p Render + 1.05M Particle Updates + 262k Hair Updates ALL ON GPU
- (C) TRUE 3-WAY SILICON PARALLELISM (GPU Render || ANE #0 Particles || ANE #1 Hair)
  WITH ZERO-COPY IOSurface + ASYNC MTLSharedEvent HARDWARE SYNC!
  In a real double-buffered game loop, ANE simulates Frame N+1 particles & hair
  CONCURRENTLY while the GPU renders Frame N (zero stall, zero CPU wait!),
  and Frame N+1 GPU render simply encodes [cb encodeWaitForEvent:partEv] & hairEv!
- Kick off frame 0 physics on Dual ANEs asynchronously so frame 0 render can wait on it
- 1. GPU waits in hardware for current frame's ANE physics & renders heavy 1080p scene!
- 2. IMMEDIATELY (while GPU is busy rendering!) submit NEXT frame's 1.05M particle updates
  + 262k hair updates ASYNCHRONOUSLY onto Dual ANEs via MTLSharedEvent!
- Drain final async ANE pair
- 5. HONEST GAMEPLAY-PHYSICS CPU ROUNDTRIP LATENCY (UNIFIED MEMORY)
- CPU writes player projectile velocity directly into unified IOSurface
- ANE solves 256 3D bodies (65,536 pairs)
  CPU immediately reads updated position straight from unified memory (zero PCIe copy!)


## Star Physics v9 — Flagship Solvers & C11 SDK Engineering Notes

### `include/star_physics.h` & `engine/star_physics.mm`
- Exposes an opaque, pure-C11 API (`SPKernel`, `SPTiledWorld`, `SPParticleStream`) wrapping all 22 direct-ANE solvers with zero Objective-C or private Apple headers exposed to callers.
- `SPTiledWorld` (`sp_tiled_create` / `sp_tiled_step`) implements open-world cross-tile broadphase migration: after each batched `[K, 8, 1, B]` ANE step, dynamic bodies whose world coordinates cross a tile boundary are migrated into the destination tile's free slot so debris physically collides across tiles.
- `SPParticleStream` (`sp_particle_stream_create` / `sp_particle_stream_step`) schedules pairs of multi-million particle chunks concurrently across both ANEs (`ane_step_dual`) to scale from `1M` to `8.4M+` active colliding particles.

### `engine/physics_mil_compiler.mm` (v9 Solvers)
- `physics_compile_particles_massive_3d`: `[B, 6, H, W]` FP16 (`x, y, z, vx, vy, vz`) with baked 3D sphere obstacle colliders (`PhysicsColliderSphere`, up to 16), arena boundaries, vortex/updraft forces, and `1..8` fused substeps per dispatch.
- `physics_compile_spatial_tiled_3d` (Sleeping Upgrade): adds branchless energy-based sleeping (`speed^2 < 0.012` while grounded) to eliminate resting micro-jitter on large `4,096–8,192` body stacks while waking instantly on contact.
- `physics_compile_joint_constraints_3d`: `[1, 8, 1, N]` FP16 with user-supplied `PhysicsJoint3D` topology packed into three `N x N` FP16 weight matrices (`W_stiff`, `W_rest`, `W_damp`) via `pack_multi_fp16_chunks`, supporting pinned bridges, chains, pendulums, and articulated structures alongside `N x N` rigid-body collisions.
- `physics_compile_vehicles_3d`: `[1, 20, 1, N]` FP16 (`pos[3], vel[3], quat[4], angVel[3], ctrl[3: throttle, steer, brake], suspComp[4: FL, FR, RL, RR]`). Evaluates quaternion-rotated 4-wheel suspension spring-dampers against floor and analytic 3D launch ramp (using `relu` before `clip` for clean Apple Silicon ANE lowering), pitch/roll/yaw torque, steered traction, lateral grip/drift friction, and vehicle-to-vehicle collisions.
- `physics_compile_shape_sweeps_3d`: `[1, 14, 1, N]` FP16 batched query engine computing exact analytical Minkowski-sum sphere sweeps (`hitFraction`, `hitFlag`) and simultaneous trigger/blast-radius overlap counts (`overlapCount`) across `N x N` query-collider pairs.
- `physics_compile_neural_sdf_world_3d`: `[1, 8, 1, N]` FP16 rigid-body world embedding a 2-layer `3 -> 32 -> 32 -> 4` Fourier-feature MLP (`1x1` ANE `conv` + `sin` activation) that evaluates curved volcanic canyon SDF distance and exact analytical surface normals `(dist, nx, ny, nz)` directly on the ANE matrix unit alongside `N x N` pairwise collisions.

### `app/ANEPhysicsApp.mm` (v9 Lazy Loading & New Tabs)
- Converted eager 18-kernel startup compilation to lazy on-demand compilation (`ensureModeLoaded:`), compiling only the shared blast floor and active tab at boot to dramatically reduce startup latency and idle memory footprint.
- Upgraded Tab 5 (`5.1M VFX`) to render all `1,048,576` colliding 3D particles (`[4, 6, 512, 512]`) + `512` hair strands via `MTLSharedEvent` zero-CPU hardware sync, and added Tabs `13.Cars` (`MODE_VEHICLES_3D`), `14.Bridge` (`MODE_JOINTS_3D`), and `15.Neural` (`MODE_NEURAL_SDF`).


## Star Physics v10 — Battlefield-Scale Hard XPBD, Mach-2 CCD & Live Streamable TriMesh

### `engine/physics_mil_compiler.mm` (v10 Solvers #23–25)
- `physics_compile_xpbd_breakable_3d`: `[1, 10 + N, 1, N]` FP16 tensor packing per-body kinematics (`ch0..9`: `x, y, z, vx, vy, vz, rad, invm, dmg, fx_ext`) alongside a live mutable `N x N` structural rest-length adjacency matrix `L_mat` (`ch10..10+N-1`) directly inside the `IOSurface`. Runs `1..8` fused hard Extended Position-Based Dynamics (XPBD) constraint iterations + `N x N` pairwise 3D collisions + branchless strain-threshold breaking (`|dist - L_mat| > breakStrain` zeroes `L_mat` live with `0 µs` ANE recompile and accumulates snapped beam counts in `dmg`).
  - **Compiler Layout Discovery:** Per-body 1D math runs natively in channel-aligned `[1, N, 1, 1]` (`SC`) layout after a single entry reshape from `[1, 1, 1, N]`, eliminating illegal `[1,1,1,N] -> [1,N,1,1]` reshapes on computed tensors while aligning all bodies across the ANE's 16-channel SIMD width and fusing joint + collision corrections into a single `real_div` + 3 `reduce_sum`s per iteration.
- `physics_compile_ccd_bullets_3d`: `[1, 14, 1, N]` FP16 batched continuous swept Time-of-Impact (TOI) solver (`pos, vel, rad, wallCenter, wallHalfExtents, hitFlag`). Sweeps all `N` high-velocity projectiles against all `N` Minkowski-expanded AABB slabs (`[1, N, 1, N]`) via branchless analytical ray-slab intersection (`t_enter`, `t_exit`), selects the earliest impact via `reduce_min`, clamps the projectile right onto the impact face with zero tunneling (verified at `680 m/s` vs `10 cm` wall), and reflects velocity along the dominant hit normal.
- `physics_compile_dynamic_trimesh_3d`: `[1, 17, 1, N]` FP16 runtime-streamable 3D triangle mesh solver (`ch0..7`: dynamic spheres, `ch8..16`: live mutable `v0, v1, v2` triangle vertices stored directly inside `IOSurface`). Computes exact `N x N` point-to-triangle closest points via on-the-fly Gram-matrix `2x2` barycentric projection directly on ANE so worlds can stream geometry, breach walls, or carve craters in `<1 µs` without recompiling the ANE graph.

### `include/star_physics.h`, `engine/star_physics.mm` & `app/ANEPhysicsApp.mm` (v10)
- Exposed `sp_create_xpbd_breakable_3d`, `sp_create_ccd_bullets_3d`, and `sp_create_dynamic_trimesh_3d` in the pure-C11 static library (`libstarphysics.a`), verified by `tests/verify_c_sdk.c`.
- Added Tab `16.Demolish` (`MODE_XPBD_DESTR`) to `app/ANEPhysicsApp.mm`: dual 6-story skybridge-linked structural XPBD towers (`64` nodes, `2` unrolled XPBD iterations × `3` substeps at `dt = 1/180` = `6` effective XPBD iterations/frame on ANE #0 || live blast floor on ANE #1) rendering every unbroken steel girder from `L_mat` with live strain heat coloring (cyan → red) so girders visibly snap and collapse on detonation.
- Upgraded `FullSuiteView` tab & preset loading (`loadModeAsync:then:` / `switchToMode:then:`) to compile lazy ANE solvers asynchronously on a dedicated serial GCD queue (`_compileQ`) with `0 ms` UI stall, plus background pre-warming of `MODE_XPBD_DESTR` (`510 ms` compile vs `4.05 s` for 6-iter unroll — `8x` faster compile and `28%` faster per-step execution).


## Star Physics Milestone M1 — Zero-CPU Runtime Foundation, Persistent ANE Cache & Modular `SPWorldBus`

### `engine/ane_direct.h` & `engine/ane_direct.mm`
- **Persistent ANE Compiled Binary Cache (`ane_compile_mil_with_cmd`):** Queries `_ANEInMemoryModel` `compiledModelExists` before staging MIL text or calling `compileWithQoS:options:error:`. Cache hits skip compilation entirely and call `loadWithQoS:` directly (`~4.8–5.3 ms` warm reload for 2 kernels vs `~300–895 ms` cold compile — up to `180x` faster), automatically purging and recompiling if a stale cache entry ever fails to load, and removing staging temp directories immediately after compile. Exposed `ane_get_cache_stats`.
- **8-Slot Async Command Surface Ring (`ane_compile_mil_with_cmd`, `ane_write_cmd_f32`, `ane_bind_shared_cmd_surface`):** Supports 2-input ANE graphs (`a_state`, `b_cmd`) with an 8-surface ring buffer (`ANE_CMD_RING_SIZE = 8`) so asynchronous CPU command updates never overwrite an in-flight ANE frame's command packet.
- **Zero-CPU Hardware Event Chaining (`ane_step_async_hw_sync_ex`, `ane_step_async_chain_multi`):** Supports up to 2 hardware wait events (`lanePrev` + `gpuDone`) and chains arbitrary multi-substep ping-pong ANE dispatches strictly in silicon via `MTLSharedEvent` / `_ANESharedEvents` with zero CPU polling or `dispatch_group_wait`. Added atomic `ane_get_cpu_state_lock_count` / `ane_reset_cpu_state_lock_count` for automated zero-CPU verification.

### `engine/physics_mil_compiler.mm` (Command-Driven Kernels & Neural SDF Fix)
- **ANE Multi-Input ABI Discovery (`a_state` / `b_cmd` & `[1, 1, 1, 32]` Layout):** Apple's ANE compiler orders multi-input symbol indices alphabetically by MIL parameter name (`a_state` = index 0, `b_cmd` = index 1), and applies 64-byte row stride padding per channel. Packing `SPCommandPacket` as `[1, 1, 1, 32]` FP16 aligns all 16 scalar command fields contiguously at linear indices `0..15` with exact 64-byte DMA width.
- `physics_compile_rigid_bodies_cmd_3d`: 2-input rigid-body kernel reading live `gravity_y`, radial 3D blast/nuke `(x, y, z, power)`, and 3D earthquake `(amp, phase)` directly from `b_cmd` on ANE—eliminating duplicate zero-gravity kernels, CPU `memcpy`, and per-body CPU blast/quake loops.
- `physics_compile_vehicles_cmd_3d`: 2-input 4-wheel vehicle kernel blending player vehicle #0 `throttle`, `steer`, `brake` directly from `b_cmd` via a constant 1-hot mask blob (`veh_p0.bin`)—zero per-frame CPU state locks.
- `physics_compile_neural_sdf_world_3d`: Fixed `B3[0]` sign (`-0.35 -> +0.35`) and replaced nonlinear `4.0 * sin(0.25 * y)` vertical encoding with an exact linear skip (`sdf_d = y0 + sdf_h`), reducing physics-vs-visual canyon surface error from `>0.70 m` down to `0.014 m` (`1.4 cm`).

### `include/star_physics.h` & `engine/star_physics.mm` (Modular Bus API)
- Added pure-C11 `SPCommandPacket`, `SPModuleKind`, `SPSceneManifest`, and `SPWorldBus` (`sp_bus_create`, `sp_bus_load_module`, `sp_bus_unload_module`, `sp_bus_set_command`, `sp_bus_step_async_metal`) with an 8-slot shared command surface ring and adaptive Dual-ANE / Single-ANE hardware event scheduling.

### `app/ANEPhysicsApp.mm` (Zero-CPU Async Render & GPU Vertex Pulling)
- Replaced blocking `ane_step` / `ane_step_dual_multi` across 15 of 17 showcase tabs with non-blocking `ane_step_async_chain_multi` synchronized to Metal render command buffers via `_evLane0`, `_evLane1`, and `_evGpuDone` (`0` CPU wait per frame, with safe `flushAsyncLanesForEdit` only on interactive user clicks).
- Removed `_cityZGK` duplicate kernel, CPU gravity `memcpy`, per-frame City/Ragdoll CPU spin loop (`body3DVS` computes smooth spin in vertex shader), and CPU `LaserSeg3D` vertex-packing loops in `MODE_XPBD_DESTR` and `MODE_JOINTS_3D` (replaced by zero-copy `xpbdGirderVS` and `jointLinkVS` vertex shaders pulling live state directly from `IOSurface`).
- Verified by `tests/verify_zero_cpu.mm` (`make verify-zero-cpu`): `0` CPU state locks across 30 consecutive Dual-ANE async frames (`129.5 µs` avg submit for 4 chained dispatches), `4.8–5.3 ms` warm cached reload, and `0.014 m` Neural SDF surface alignment.


## Star Physics Milestone M2 — Double-FP16 Precision Stacking (`T1`) & 100%-NPU Bitonic Broadphase (`T2`)

### `engine/physics_mil_compiler.mm` (`physics_compile_double_fp16_stack_3d`)
- Tensor layout: `[1, 14, 1, N]` FP16 (`x_hi, y_hi, z_hi, x_lo, y_lo, z_lo, vx, vy, vz, hx, hy, hz, invm, flags`) with 1D per-body math executed natively in channel-aligned `[1, N, 1, 1]` (`SC`) layout.
- **Scaled-Residual Double-FP16 Integration:** Quantizes `p_hi` to exact `1/256` grid increments and accumulates sub-ULP fractional displacements scaled by `256.0` into `p_lo ∈ [0, 1)` using `carry = floor(p_lo + dp * 256.0)`, `p_hi += carry * 0.00390625`, `p_lo -= carry`. Because `floor` is nonlinear, the ANE compiler preserves the carry step verbatim, yielding `~1.9 µm` resolution at `±4.0 m` (where raw FP16 ULP is `3.9 mm` and freezes on small velocities).
- **Exact Boolean Contact & Shock-Propagating Support:** Replaces soft `clip(pen * 200)` attenuation with exact `greater(ox/oy/oz, 0)` boolean masks, exact `w_i / (w_i + w_j)` mass ratios on lateral impacts, and `reduce_max` upward support snap on vertical contacts (`dy >= 0`), deriving velocity from exact Double-FP16 deltas `((p_hi - p0_hi) + (p_lo - p0_lo) / 256) / dt`.
- Verified by `tests/verify_precision_broadphase.mm` (`make verify-precision-broadphase`): sub-ULP motion at `x = +4.0 m` lands at `4.3012 m` vs raw FP16 frozen at `4.0000 m`; 10-story `100:1` mass-ratio stack (`100 kg` on `9 x 1 kg`) holds to `0.183 mm` creep (`0.0000 m/s` residual `vy`) over `2,000` consecutive ANE steps at `159.7 µs/step`.

### `engine/physics_mil_compiler.mm` (`physics_compile_bitonic_broadphase_3d`)
- Tensor layout: `[1, 10, 1, N]` FP16 (`x, y, z, vx, vy, vz, rad, invm, body_id, morton_key`, `N ∈ {64, 128, 256}`).
- **Zero-`gather` Branchless Bitonic Sorting Network:** Because `gather(axis=3)` is rejected by the Apple Silicon ANE MIL compiler, each compare-exchange XOR stride `d ∈ {1, 2, ..., N/2}` is implemented via zero-FLOP layout swaps (`reshape([1, 10, N/(2d), 2d]) -> slice -> concat -> reshape`), paired with a single pre-packed FP16 sign-mask blob (`bitonic_bp.bin`) + `greater` + `select`. Computes 2-level 2D Z-order Morton keys purely via FP16 `floor` arithmetic (exact integers in `0..255`, `1024` sentinel for inactive slots).
- **Windowed `O(N · 2W)` Narrowphase:** Pads the Morton-sorted arrays via `concat` with constant `padFar`/`padZero` tensors, slices `2W` neighbor offsets (`±W`, skipping `0`) into `[1, 2W, 1, N]`, and runs exact 3D sphere-sphere collision + damping + `reduce_sum(axis=1)` completely on-chip with zero `N x N` matrices and zero CPU tile migration.
- Verified by `tests/verify_precision_broadphase.mm`: `N = 256`, `W = 16` full 36-stage Bitonic Sort + `O(N · 32)` narrowphase runs in `143.5 µs/step` (`0/256` inversions, `0` CPU state locks across `160` steps, cross-world projectile `body_id = 7` moved slot `7 -> 172` and smashed `body_id = 199` at slot `173` to `vx = +11.69 m/s`). Concurrent Dual-ANE `SPWorldBus` execution (Double-FP16 on ANE #0 || Bitonic Broadphase on ANE #1) completes in `190.6 µs/frame` total wall time (`89.0 µs` CPU submit, `0` CPU locks).

### `include/star_physics.h` & `engine/star_physics.mm`
- Exposed `sp_create_double_fp16_stack_3d`, `sp_create_bitonic_broadphase_3d`, `SP_MOD_DOUBLE_FP16_STACK`, and `SP_MOD_BITONIC_BROADPHASE` in the pure-C11 SDK and `SPWorldBus`.


## Star Physics Milestone M3 — Signature Real-World Physics Cores (Sand/Oobleck, `L_mat+` Fracture, 3D Fog & Shockwaves + Schlieren)

### `engine/physics_mil_compiler.mm` (5 New Direct-ANE Solvers #28–32)
- **`physics_compile_continuum_25d`** (`[1, 12, S, S]` FP16 + `[1, 1, 1, 32]` `b_cmd`): Conserved 2.5D sand, mud, and Oobleck continuum (`h_bedrock, dh_sand, dh_slurry, qx, qy, wetness, shear_visc, rubble, vx_air, vy_air, dust_plume, footprint_mask`). Computes antisymmetric cardinal edge fluxes (`F_E`, `F_S`) with wet-modulated `tan(34 deg)` repose threshold and `0.24 * dh` outflow cap so `div_X + div_Y` sums identically to zero across the domain. Stamped boulder/actor footprints displace crater sand conservatively onto an exact surrounding berm ring via `reduce_sum(disp) / reduce_sum(m_rim)`, while high-rate impacts jam `shear_visc` toward `1.0` (`3.9x` solid jamming in Oobleck). Measured `219–251 µs/dispatch` (`128x128 x 4` substeps) with `0.0006%` sand mass drift over `1,000` FP16 substeps.
- **`physics_compile_material_fracture_3d`** (`[1, 12 + 3N, 1, N]` FP16): Unified `L_mat+` constitutive XPBD graph packing per-node `temp`, `mat_yield`, `mat_comp_mult` alongside mutable `L_mat` (plastically deformable rest length), `K_mat` (live stiffness/intactness), and `B_mat` (per-bond tensile fracture limit). Supports brittle glass shatter, `8x` concrete compression/tension asymmetry, fire thermal softening `K * (1 - 0.72 * temp)`, and permanent plastic steel bending (`L_mat` live mutation) in a single `80.0 µs/step` zero-recompile kernel.
- **`physics_compile_peridynamic_shell_25d`** (`[1, 10, S, S]` FP16): Auto-sleeping 2.5D shatter/spall panel (`u_cur, u_prev`, plus 8 cardinal/diagonal intact bond channels) running 6 fused 8-neighbor shifted wave substeps with branchless `greater` + `select` bond severing (`140.5 µs/dispatch` at `64x64`).
- **`physics_compile_volumetric_fog_3d`** (`[1, 18*Z + 4, S, S]` FP16 + `b_cmd`): 3D perturbation D3Q15 Lattice-Boltzmann volumetric fog (`15` perturbation populations `g_0..g_14` centered at `0.0` + `fog, temp, solid` across `Z` slices packed along channels, plus 4 zero-copy tail channels for Sobel `(dT/dx, dT/dy)`, `fog_max`, `temp_max`). Moving actors passed via `b_cmd` inject 3D momentum and physically part fog (`center=0.000` vs `far=0.900`), while thermal buoyancy lifts heat across 3D Z-slices (`321.0 µs/step` for `64x64x8 = 32,768` voxels).
- **`physics_compile_shockwave_euler_3d`** (`[1, 6*Z + 4, S, S]` FP16): 3D perturbation nonlinear compressible Euler solver (`dp, mx, my, mz, temp_b, solid` across `Z` slices + 4 zero-copy Sobel `(dp/dx, dp/dy, p_peak, t_peak)` Schlieren refraction channels) fusing 4 substeps per dispatch with rigid wall reflection and zero behind-wall leakage (`295.7 µs/dispatch` for `32,768` voxels).

### `include/star_physics.h`, `engine/star_physics.mm` & `tests/verify_real_world_cores.mm`
- Exposed `sp_create_continuum_25d`, `sp_create_material_fracture_3d`, `sp_create_peridynamic_shell_25d`, `sp_create_volumetric_fog_3d`, `sp_create_shockwave_euler_3d`, and `SP_MOD_CONTINUUM_25D .. SP_MOD_SHOCKWAVE_EULER_3D` in `SPWorldBus`.
- Verified by `make verify-real-world-cores`: all 5 cores pass physical accuracy gates individually and execute concurrently on Dual ANE (`Sand + Fracture || 3D Fog + 3D Shockwave`) in `1.03 ms/frame` total Dual-ANE + Metal wall time (`970 FPS`, `0` CPU state locks).


## Star Physics Milestone M4 — Wet-Body Film, Capillary Wet Cloth, 100%-NPU Wet-Clumping Hair & 2.5D Acoustic Diffraction

### `engine/physics_mil_compiler.mm` (4 New Direct-ANE Solvers #33–36)
- **`physics_compile_wet_body_film_3d`** (`[1, 8, S, S]` FP16): Surface-normal UV-atlas shallow-film solver (`film_h, vx, vy, mu_dry, slope_ny, skin_temp, drip_flux, mu_fric`) running 4 fused substeps with gravity-driven downward sheet runoff, isotropic Laplacian beading, surface-tension overhang dripping (`relu(h - dripThresh)`), skin-temperature-modulated evaporation, and real-time slippery lubrication (`mu_fric = mu_dry / (1 + 8 * film_h)`). Verified at `124–187 µs/dispatch` (`64x64 x 4`): runoff `0.000 -> 0.530`, friction `0.85 -> 0.14`, overhang drip `0.102`, cold `119.1` vs hot `75.7`.
- **`physics_compile_wet_cloth_3d`** (`[1, 10, S, S]` FP16): Coupled cloth-and-capillary-moisture solver (`px, py, pz, vx, vy, vz, wet, inv_mass, body_prox, drip_out`) running 6 fused substeps with 3-channel grouped elastic spring conv + 2D capillary wicking diffusion, saturation dripping (`relu(wet - 0.85)`), wet-mass gravitational load (`1 + 1.8 * wet`), and wet body-cling damping (`wet * body_prox`). Verified at `103–154 µs/dispatch` (`64x64 x 6`): dry sag `0.943` vs soaked wet sag `2.963` (`3.14x`), body-cling sag `0.321`, upward capillary wicking `0.318`, saturation drip `0.090`.
- **`physics_compile_wet_hair_3d`** (`[1, 12, L, S]` FP16 + `[1, 1, 1, 32]` `b_cmd`): 100%-NPU per-strand 3D hair solver (`px, py, pz, vx, vy, vz, pin, wet, rdx, rdy, rdz, shed`) with zero GPU compute shaders. Uses native ANE systolic `1 x (2W+1)` shifted-identity convolutions (`nbW`) + boundary validity mask (`nbValid`) for `±W` cross-strand neighbor gathers, `1x1` conv (`sumW`) for pairwise force reduction, and `3x1` conv (`upW`/`dnW`) + `hasUp`/`hasDn` boundary masks for along-strand springs — avoiding FP16 far-pad overflow (`(-500)^2`) and eliminating all `concat`/`slice_by_size` neighbor shuffles. Models dry self-collision repulsion, linear-tent capillary wet clumping (`min(relu(r_clp - d), relu(d - r_rep)) * wet_i * wet_j`), wet gravity weight, wind (`b_cmd`), and centrifugal water shake-off (`relu(speed - v_shake) * wet`). Verified at `255.2 µs/dispatch` (`16x256 = 4,096` nodes, `±6` window, `4` substeps): dry repulsion `0.020 m -> 0.337 m`, wet clumping `0.132 m` vs dry `0.180 m`, shake-off `shed = 0.841` (`wet 1.000 -> 0.000`).
- **`physics_compile_acoustic_diffraction_25d`** (`[1, 6, S, S]` FP16): Zero-recompile 2.5D acoustic wave solver (`p_cur, p_prev, wall_mask, absorb, wet_echo, env`) running 8 fused isotropic 9-point Laplacian substeps per dispatch. Solid geometry lives in live `IOSurface` channel 2 (`wall_mask`) so walls can be breached in `<1 µs` with zero ANE recompilation. Verified at `158.6 µs/dispatch` (`128x128 x 8`): solid-wall leak `0.0000`, corner diffraction `0.045 -> 2.734` (`60.75x` louder) immediately after live doorway breach.

### `include/star_physics.h`, `engine/star_physics.mm` & `tests/verify_wet_hair_audio.mm`
- Exposed `sp_create_wet_body_film_3d`, `sp_create_wet_cloth_3d`, `sp_create_wet_hair_3d`, `sp_create_acoustic_diffraction_25d`, and `SP_MOD_WET_BODY_FILM .. SP_MOD_ACOUSTIC_DIFFRACTION` in `SPWorldBus`.
- Verified by `make verify-wet-hair-audio`: all 4 cores pass physical gates individually and run concurrently on Dual ANE (`Wet-Body + Wet-Hair` on ANE #0 || `Wet-Cloth + Acoustics` on ANE #1) in `0.48 ms/frame` total Dual-ANE + Metal wall time (`2,078 FPS`, `0` CPU state locks).


## Star Physics Milestone M5 — Theoretical Moonshot Lab (`T3` Multigrid, `T4` QTT `128^3`, `T5` Koopman/pHNN, `T6` Parareal & Radiative GI)

### `engine/physics_mil_compiler.mm` (5 New Direct-ANE Moonshot Solvers #37–41)
- **`physics_compile_neural_multigrid_2d` (`T3`, Gate `G3`):** `[1, 4, S, S]` FP16 (`p, rhs, solid, residual`) compiling a full 4-level V-Cycle (`128 -> 64 -> 32 -> 16 -> 32 -> 64 -> 128`) with `h^2`-scaled Full-Weighting restriction (`stride=2` `3x3` conv), Chebyshev alternating coarse smoothers (`16x16`), `conv_transpose` + bilinear prolongation, obstacle masking, and 4 exact analytical Jacobi polish passes in ONE ANE kernel. Verified A/B on `128x128`: `159–187 µs` achieves `0.26236` RMS residual vs `600` plain Jacobi iterations (`2,793 µs`) = **`14.94–16.74x` effective speedup**, with zero blow-up (`NaN=0`, residual `2.66 -> 1.66`) on an unseen `10x`-energy shockwave.
- **`physics_compile_qtt_diffusion_128` (`T4`, Gate `G4`):** `[1, 5, 16, 128]` FP16 (`Ux, Uy, Uz, G_lo, G_hi` = **`20.0 KB`**, `204.8x` smaller than dense `4,096 KB` `128^3` = `2,097,152` voxels). Steps 3D diffusion directly in compressed mode space (`8` fused 1D conv substeps per axis) and executes `6` pure-`matmul` **Newton-Schulz Polar Re-Orthogonalization** iterations (`X_{k+1} = 0.5 (3I - X_k X_k^T) X_k`, zero SVD!) followed by exact core absorption (`R = Ux Q^T`, `G <- R^T G`). Verified at `127–155 µs/dispatch` with `||Q Q^T - I_3||_F = 0.0008` and `1.717%` full `128^3` 3D L2 error vs FP64 analytical ground truth.
- **`physics_compile_koopman_phnn_coupler` (`T5`, Gate `G5`):** `[1, 16, 1, N]` FP16 + `b_cmd` (`N=128` coupled solid/fluid/turbulence ports). Combines time-reversible Störmer-Verlet springs + strictly passive skew-symmetric `J = -J^T` gyroscopic momentum rotation guarded by an FP16 kinetic-energy norm projection (`pScale <= 1.0`, eliminating FP16 `cos(theta)` rounding gain to `+0.10%` max gain and `2.00%` drift) with an 8D lifted `1x1`-conv Deep Koopman turbulence operator (`||K||_2 = 0.992 <= 0.995` via exact Givens rotations). Verified over `10,000` consecutive violent blast frames (`5,000` dispatches x `2` substeps) at `88.4 µs/dispatch` (`44.2 µs/step`) with `NaN=0`.
- **`physics_compile_parareal_coarse_2d` & `physics_compile_parareal_fine_batch_2d` (`T6a`, Gate `G6`):** Dual-ANE Parareal time-parallel integrator pairing a fast 2-substep coarse predictor `G` (ANE #0) with a batched `K=4` (`[1, 4, 64, 64]`, `groups=4`) 8-substep exact fine corrector `F` (ANE #1) evaluating 4 time intervals simultaneously in `140.5 µs/batch`, converging to `0.699%` L2 error vs 32 strictly sequential fine steps in 3 Parareal iterations.
- **`physics_compile_radiative_gi_2d` (`T6b`, Gate `G6`):** `[1, 8, S, S]` FP16 (`radRGB, emitRGB, wall, trans`) 8-bounce zero-self-trap radiative photon transport (`143.8 µs/dispatch`, `0.0000` wall leak, colored corner bounce into geometric shadow).

### `include/star_physics.h`, `engine/star_physics.mm` & `tests/verify_moonshots.mm`
- Exposed all 6 M5 compiler APIs in the pure-C11 SDK and added `SP_MOD_NEURAL_MULTIGRID .. SP_MOD_RADIATIVE_GI` (`SP_MOD_COUNT = 32`) to `SPWorldBus`.
- Verified by `make verify-moonshots`: all 4 moonshot gates (`G3`, `G4`, `G5`, `G6`) pass on real Dual ANE silicon, and an autonomous 3-frame `MTLSharedEvent` hardware ring running 4 M5 cores concurrently achieves `0.50 ms/frame` (`1,996 FPS`, `0` CPU state locks).


## Code Tester & Clean Code Hardening Pass (Pre-M6)

### Stage 1 — Code Tester Bug Hunt & Verified Repairs (Baseline `113ec90` -> `fc37184`)
Four independent read-only discovery audits (`ane_direct`, `star_physics`, `physics_mil_compiler`, `ANEPhysicsApp` + `Makefile`) identified and fixed the following confirmed root causes, verified with before/after reproductions in `tests/verify_code_tester.mm` (`make verify-code-tester`):
- **`engine/ane_direct.mm`:**
  - `ane_step_dual_multi` / `ane_step_dual` now validate `ane_init_runtime()`, reject NULL/negative-step lanes, serialize safely when `k0 == k1`, and propagate `-1.0` on any lane failure instead of returning positive wall time.
  - Added `dispatch_once` thread-safe init in `ane_init_runtime`, mutex-protected compile/cache staging (`g_compileMtx`), `hexId` non-empty check, NULL/overflow guards in `align_page_bytes` / `ane_make_fp16_blob` / `ane_compile_mil_with_cmd`, `@autoreleasepool` in `ane_create_cmd_surface` & `ane_poll_power_states`, bounds clamping in `ane_write_cmd_surface_f32`, trailing-element zeroing on partial `ane_write_cmd_f32` writes, allocation-size validation in `ane_bind_shared_cmd_surface`, teardown ordering (`unloadWithQoS:` before releasing `cmdRing`/`sharedCmdSurf`/`surfA`/`surfB`), zeroing out-params on NULL in `ane_get_zero_copy_buffers`, event-bridging failure checks in `ane_step_async_hw_sync_ex`, and runtime check in `ane_verify_fail_closed`.
- **`engine/star_physics.mm`:**
  - Added NULL-pointer guards on all 5 array-taking creators (`tris`, `joints`, `obstacles`), validated `grid_h/grid_w/batch_tiles > 0` in `sp_particle_stream_create` (computing `particlesPerChunk` from actual compiled `ane_state_elem_count / 6`), propagated `err_buf` on dual-ANE particle stream failures, validated `tile_span > 0` & finite `x/z` & dynamic `parkY = min(floor_y - 50, -50)` in `SPTiledWorld`, validated `cmdRing` allocations in `sp_bus_create`, and fixed `sp_bus_step_async_metal` (reject unloaded modules or missing events on requested lanes, fix Single-ANE `steps0 <= 0` barrier drop, serialize when `k0 == k1`).
- **`engine/physics_mil_*.mm` (MIL Numerical & Safety Fixes):**
  - `physics_compile_wet_cloth_3d`: replaced raw `invm` velocity multiplier with `isDyn = clip(relu(invm) * 100, 0, 1)` (fixed dynamic cloth freezing when `invm != 1.0`).
  - `physics_compile_acoustic_diffraction_25d`: clamped `dmpMap = relu(c_dmp - absb)` so over-absorption decays cleanly to `0.0` instead of bouncing negative.
  - `physics_compile_material_fracture_3d` & `physics_compile_xpbd_breakable_3d`: clamped `dt >= 1e-4`, guarded `kEff` with `relu(1 - tmpPair * 0.72)` against negative stiffness at high temperature, and fixed `notSelf` diagonal mask to use `relu(d2)`.
  - `physics_compile_ccd_bullets_3d`: replaced smooth `safeInv` sign approximation (which crossed `0.0`) with exact `greater_equal` + `select`.
  - `physics_compile_nbody_gravity_3d`: clamped `eps2 >= 0.002` and masked `d2 == 0` diagonal via `greater` + `select`.
  - `physics_compile_wet_body_film_3d`: clamped `relu(sT)` on downward gravity flux; `physics_compile_wet_hair_3d`: capped `shStep = minimum(shRaw, wet)`; `physics_compile_qtt_diffusion_128`: clamped `alpha ∈ [0, 0.45]`; `physics_compile_shockwave_euler_3d`: removed 7 dead `lapP` ops per substep.
- **`app/ANEPhysicsApp.mm` & `Makefile`:**
  - `flushAsyncLanesForEdit` now waits on `_evGpuDone` in addition to `_evLane0`/`_evLane1`; added missing flushes across interactive edit/reset/click paths; cleared `_zc*` on shutdown; fixed Tab 16 `_xpbdIntactBonds` & floor blast `gridSize = WS`; fixed Tab 3 `firePlayableWeapon` to use ray 0's hit point instead of all-rays `objHit`; added nil checks for all 21 PSOs; guarded background compile completion against clobbering active mode `_blastK` or firing stale `_pendingPostLoad`; fixed `toggleGravityMode`, `_gameLaserCount` reset, and HUD `autoresizingMask`.
  - Added header dependencies (`ENGINE_HDRS`) and `-flto=thin` C11 link consistency in `Makefile`.

### Stage 2 & Stage 3 — Clean Code Modularization & Post-Cleanup Recheck
- Split monolithic `engine/physics_mil_compiler.mm` (`5,874` lines) into shared internal header `engine/physics_mil_common.h` (`89` lines) plus 5 domain-named solver modules preserving all 44 `extern "C"` solver symbols verbatim:
  - `engine/physics_mil_classic.mm` (`1,546` lines, 13 solvers)
  - `engine/physics_mil_geometry.mm` (`1,892` lines, 14 solvers)
  - `engine/physics_mil_continuum.mm` (`1,311` lines, 7 solvers)
  - `engine/physics_mil_wet_audio.mm` (`492` lines, 4 solvers)
  - `engine/physics_mil_moonshots.mm` (`561` lines, 6 solvers)
- Extracted 564-line raw Metal shader string literal from `app/ANEPhysicsApp.mm` (`3,102 -> 2,539` lines) into `app/ANEPhysicsShaders.h` (`567` lines), deduplicated `LaserSeg3D` and `is3DMode()`, and removed unused ivars and unwired dead selectors.
- Post-cleanup Code Tester recheck passed all 9 hardware verification suites (`verify-code-tester`, `verify-zero-cpu`, `verify-precision-broadphase`, `verify-real-world-cores`, `verify-wet-hair-audio`, `verify-moonshots`, `verify-sdk`, `verify-battlefield`, `verify`) plus clean builds of `libstarphysics.a` and staged `ANEPhysics.app` with zero warnings and zero regressions.

### Pass 2 & Pass 3 — Deep Edge-Case Hardening, Structural Polish & Full 16-Suite Verification (`a363f90`, `46e578e`, `80f28f6` -> current)
Two additional full Code Tester + Clean Code passes hardened the engine, all 44 MIL compilers, Metal shaders, and showcase app against real-world scale, FP16 overflow, DMA mapping, concurrency, and UI lifecycle edge cases:
- **Runtime & C11 SDK (`engine/ane_direct.mm`, `engine/star_physics.mm`):**
  - Added `unmap_sync_requests(k)` calling `unmapIOSurfacesWithRequest:` before replacing/destroying sync requests and made `rebuild_sync_requests(k)` lazy inside `ane_step()` (eliminates ANE DMA mapping leaks across 2,000+ `ane_write_cmd_f32` updates and prevents live async remap races); checked both `mapIOSurfacesWithRequest:` returns.
  - Protected `unloadWithQoS:` with `g_compileMtx`; rejected 0-byte/NULL weight descriptors centrally in `ane_compile_mil_with_cmd`; added `size_t` overflow guards in `pack_multi_fp16_chunks`; checked `IOSurfaceLock == kIOReturnSuccess`, non-NULL base addresses, and `evs`/`req` non-nil in async HW sync; zero-count writes/reads no longer bump `cpu_state_lock_count`.
  - Sanitized all 16 `SPSceneManifest` fields from defaults in `sp_bus_create`; deduplicated wait events in `sp_bus_step_async_metal`; added full FP16-range (`<= 65000`) and finite checks in `sp_tiled_create/set_body/get_body/step`.
- **MIL Compiler Numerics & Hardware Quirks (`engine/physics_mil_*.mm`, `engine/physics_mil_common.h`):**
  - `raycast_trimesh_3d`: CPU-normalized edges `e1' = e1/s1`, `e2' = e2/s2` with `invS1, invS2` chunks and `select`-guarded `invA`/`tcand` (eliminated `L^4` FP16 overflow on large triangles — exact `t=5.000` on 40 m triangle).
  - `dynamic_trimesh_3d`: MIL-side max-component-scaled edge normalization (`s1, s2, ne1, ne2, sin2`), eliminating quartic `L^4` `det` overflow on 20 m+ floor triangles and small-triangle collapse.
  - `trimesh_capsule_world_3d`: rejected `N <= 0`, skipped zero-area/sliver triangles (`denom <= 1e-5 * d00 * d11` or `|bu,bv| > 1000`), and masked inactive `rad == 0` slots via `actC * actW` (using pre-reshaped `radC` to respect the ANE MIL no-reshape-on-computed-tensor rule).
  - `shape_sweeps_3d` & `raycast_batch_3d`: normalized ray/sweep direction and switched to direct perpendicular vector `p = m - proj * dir` + `select` (eliminated quartic `b^2 - ac` and `l2 - tp2` FP16 overflow/cancellation and unnormalized-direction bias).
  - `double_fp16_stack_3d`: adaptive power-of-2 carry quantum `carryQ` (`1/256 m` for `<= 8 m`, `1/128 m` for `<= 16 m`, up to `1/32 m` for `<= 64 m`) keeps `hi + cryQ * hstep` IEEE-754 FP16 exact across large arenas while preserving `1.2 mm` sub-ULP accuracy at `x = +4 m` and `0.183 mm` 10-story stack creep. **Verified ANE MIL compiler quirk:** emitting `hiNew = hi + cry*(1/256)` followed by `hiDelta = (hiNew - hi)*256` causes the ANE compiler to hoist `*256` into `cry*(1/256)` and corrupt `hiNew` in place (`4.0 -> 5.0`); adaptive `carryQ` avoids any `sub(add(hi, x), hi)` pattern entirely.
  - `bitonic_broadphase_3d`: validated `1..256` bodies, replaced `padFar = -500` with `padZero` + `nbAct` pair mask (eliminated ghost collisions with inactive slots near origin).
  - `qtt_diffusion_128`, `koopman_phnn_coupler`, `neural_multigrid_2d`, `obb_3d`, `ccd_bullets_3d`, `particles_65k`, `particles_massive_3d`, `wet_body_film_3d`: added scale-safe Frobenius/kinetic pre-scaling (`maxAbs` / `wScale`), V-cycle restriction/prolongation clipping (`[-8000, 8000]`), per-corner OBB force clipping (`[-200, 200]`), CCD slab clipping (`[-1000, 1000]`), separate Y clip bounds, `relu` guards on `ims/imf/evMap`, `substeps = max(1, substeps)` across all 8 classic solvers, and positive dimension validation.
- **Clean Code Modularization & App/Shader Hardening (`app/ANEPhysicsApp.mm`, `app/ANEPhysicsShaders.h`, `engine/physics_mil_common.h`, `Makefile`):**
  - Added `MilSSA::cmp` / `MilSSA::sel` helpers; unified duplicated `physics_compile_vehicles_3d` and `physics_compile_vehicles_cmd_3d` into shared `compile_vehicles_3d_impl` (`-177` lines) and stripped dead MIL slices/consts.
  - Extracted `effectiveCameraDistance`, `computeCameraRayFromPoint:outOrigin:outDir:outDist:`, `encodeFloor3DPass:uniforms:bodyBuf:`, and split `stepAndPresent` into `dispatchPhysicsFrame:`, `renderSceneFrame:`, and `updateOverlayBanner`.
  - Fixed `_gpuWaitedSeq0/_gpuWaitedSeq1` wait-gating, moved `_blastK` permanently onto Lane 1, stopped unneeded `_blastK` steps in OBB/Vehicles/Joints, fixed `refreshXPBDBondCounts` (`L_mat` channel `10 + i`), added `ZeroCopyPair::valid()` + kernel/lock `NULL` guards, matched `_depthTex` & `aspect` to `drawable.texture.width/height`, made `clampf` & `safeNormalize3` NaN-safe, and hardened `body3DVS`, `body3DFS`, `obb3DVS`, `capsule3DVS`, `tiled4096VS`, `clothVS`, and `clothFS` against uninitialized outputs, `pow(negative, 3.0)`, and `normalize(0)`.
  - Added `$(ENGINE_HDRS)` to all 9 direct-compile test targets in `Makefile`.
- **Full 16-Suite Verification & Known Limits:** All 16 test & benchmark suites (`verify`, `verify-full`, `verify-gameplay`, `verify-obb`, `verify-trimesh`, `verify-particles`, `verify-flagship`, `verify-battlefield`, `verify-zero-cpu`, `verify-precision-broadphase`, `verify-real-world-cores`, `verify-wet-hair-audio`, `verify-moonshots`, `verify-code-tester` [25/25 checks], `verify-sdk`, `bench-offload`) plus `libstarphysics.a` and staged `ANEPhysics.app` passed 100% from a clean build with zero compiler warnings. Remaining honest limits: interactive GUI pointer/resize paths in `ANEPhysicsApp.mm` were verified by compile/static audit (no automated macOS UI click harness), single-ANE hardware (`numANEs == 1`) was verified by static audit on this 2-ANE host, and `/Applications/ANEPhysics.app` remains at its prior installed binary until explicitly promoted via `make install`.


## Forward-Compatibility & Resilience Hardening (Pre-M6)

### `engine/ane_direct.h` & `engine/ane_direct.mm`
- **Public vs. Internal Contract:** `include/star_physics.h` is the sole public C11 interface (`SPKernel`, `SPTiledWorld`, `SPParticleStream`, `SPWorldBus`, `SPRuntimeStatus`, `SPBusLaneDispatch`). `engine/ane_direct.h`, `engine/physics_mil_compiler.h`, and `engine/physics_mil_common.h` are strictly internal engine interfaces.
- **Upfront Private Selector & Class Probing (`ane_probe_selectors`, `ane_priv_init_backend`):** Probes every required private `AppleNeuralEngine.framework` class and class/instance selector (`_ANEDeviceInfo`, `_ANEInMemoryModelDescriptor`, `_ANEInMemoryModel`, `_ANERequest`, `_ANEIOSurfaceObject`, `_ANESharedSignalEvent`, `_ANESharedWaitEvent`, `_ANESharedEvents`, `IOSurfaceSharedEvent`) upfront in `ane_init_runtime()`. Missing classes or selectors fail closed with the exact missing symbol recorded in `ANERuntimeCaps.diagnostic` / `SPRuntimeStatus.diagnostic` instead of triggering an unhandled Objective-C selector exception. Optional selectors (`unmapIOSurfacesWithRequest:`, `purgeCompiledModel`) are probed as capability flags.
- **Internal Backend Dispatch Table (`ANEBackendOps`):** All `_ANEInMemoryModel` / private framework touchpoints are isolated behind the static `ANEBackendOps` vtable inside `engine/ane_direct.mm` (`g_privateANEBackend`). Future macOS private selector updates or a future public Apple ANE compute API only require swapping or adding a backend implementation in this single file without modifying any of the 44 MIL compilers or `engine/star_physics.mm`.
- **Configurable Minimum ANE Generation Floor (`ANE_MIN_GENERATION = 16`):** `ane_parse_architecture_generation` and `ane_check_generation_floor` enforce a forward-only policy targeting modern and future Apple Silicon (`h16+`). Older generations (`< h16`) and unrecognized/missing ANE hardware fail closed during `ane_init_runtime()` / `sp_init()` with a clear diagnostic. Downstream forks can override `ANE_MIN_GENERATION` in `engine/ane_direct.h` or via `-DANE_MIN_GENERATION=...`; legacy silicon carries no official support.
- **Startup FW-to-FW Shared-Event Fence Self-Probe (`ane_priv_probe_hw_fences`):** Runs a tiny 1-op `[1, 1, 1, 32]` FP16 MIL 1.3 probe (`y = add(x, 0)`, excluded from user cache hit/miss counters) using `IOSurfaceSharedEvent` + `_ANESharedSignalEvent` + `_ANESharedWaitEvent` + `kANEFDisableIOFencesUseSharedEventsKey` + `kANEFEnableFWToFWSignal` (`waitUntilSignaledValue:1 timeoutMS:500`). If private fence keys ever change on a future macOS, `hwFencesSupported` clears, `hwFenceFallbackActive` activates, the failure reason is recorded in `fenceDiagnostic`, and `eval_async_hw_sync` falls back to explicit Direct-ANE `ane_step()` + `IOSurfaceSharedEvent` wait/signal (still 100% Direct ANE, zero CPU/GPU physics).
- **Dynamic IORegistry Power-State Enumeration (`ane_poll_power_states_n`, `ane_poll_power_states`):** Replaced hardcoded `"H11ANE"` / `"H11ANE1"` name comparisons with indexed IORegistry enumeration (`H11ANEIn` primary match, generic `IOService` ANE-node fallback) sorted naturally by prefix + numeric suffix, scaling automatically to `N` ANE engines.

### `engine/ane_direct.h`, `engine/physics_mil_common.h` & `engine/physics_mil_*.mm`
- **Centralized MIL Opset Tag (`MIL_OPSET`):** Defined once in `engine/ane_direct.h` (`#ifndef MIL_OPSET` / `#define MIL_OPSET "ios18"`) and inherited via `engine/physics_mil_common.h` across all 44 MIL compilers and the runtime probe/fail-closed programs (single source of truth; overridable via `-DMIL_OPSET='"..."'`).

### `include/star_physics.h` & `engine/star_physics.mm`
- **Runtime Diagnostics & Multi-ANE Telemetry:** Added `SPRuntimeStatus`, `sp_get_runtime_status()`, and `sp_poll_ane_power_n()`.
- **Dynamic N-Lane `SPWorldBus` Scheduling:** Added `SPBusLaneDispatch`, `sp_bus_lane_capacity()`, and `sp_bus_step_lanes_async_metal()`. Upfront validation checks all lane descriptors (including rejecting two active lanes sharing one `signal_event` with distinct `io_seq` counters and guarding `uint64_t` sequence overflow) before dispatching any hardware work; active dispatches are scheduled across `W = bus->numANEs` concurrent hardware lanes (`1`, `2`, `4+`), co-locating modules that share a `(signal_event, io_seq)` onto the same slot, folding excess lanes round-robin with `MTLSharedEvent` chaining (subsuming redundant waits on the same event), and pinning repeat dispatches of the same kernel onto its original slot to prevent ping-pong surface hazards. `sp_bus_step_async_metal()` delegates directly to `sp_bus_step_lanes_async_metal()`.

### Known Limitations & Compatibility Expectations
- Private `AppleNeuralEngine.framework` bindings are not eligible for Mac App Store distribution and can require updating `g_privateANEBackend` in `engine/ane_direct.mm` on future major macOS versions.
- Note on explicit Direct-ANE sync fallback (`hwFencesSupported == false`): unlike non-blocking FW-to-FW fences, the fallback blocks the calling thread in `wait_shared_event_cpu(..., 2000)` before stepping on ANE, so callers relying on `gpu_done_ev` must commit prior-frame GPU work before invoking `sp_bus_step_lanes_async_metal` / `sp_step_async_*` (matching all Star Physics callers).
- Live hardware verification executes on dual-ANE `h16+` Apple Silicon hardware (`2` ANEs, `32` cores); single-ANE (`num_anes == 1`), 4+-ANE (`num_anes >= 4`), legacy-chip (`< h16`), `dlopen`-failure, and failed-fence-fallback hardware paths are verified via deterministic unit checks (`ane_check_generation_floor`, `ane_probe_selectors`, N-lane bus folding) and static inspection rather than physical legacy/1-ANE/4-ANE machines.

## Quality Pass 1 & API/Code Mapping (`CODE_MAP.md`)

- **API & Code Map (`CODE_MAP.md`):** Added a full symbol-by-symbol index at `CODE_MAP.md` covering every file, all 87 public C11 `sp_*` symbols in `include/star_physics.h`, internal `ANEBackendOps` and runtime primitives in `engine/ane_direct.h/.mm`, shared helpers in `engine/physics_mil_common.h`, all 44 MIL 1.3 physics compilers (with exact tensor shapes and safety invariants), all 17 showcase modes and 28 Metal display shaders, and all 16 `Makefile` verification targets.
- **MIL Compiler Numerics & Bounds Hardening (`engine/physics_mil_common.h`, `engine/physics_mil_*.mm`):**
  - Added `mil_align32_bounded`, `mil_all_finite`, `mil_pack_chunks_checked`, and `mil_make_blob_checked` in `engine/physics_mil_common.h`; eliminated every unchecked weight-blob allocation across all 5 MIL compiler files.
  - `physics_compile_nbody_gravity_3d`: clipped `inv3 <= 4096.0` and `w <= 16000.0` so close high-mass pairs never generate FP16 `Inf * 0 = NaN` on zero-delta axes.
  - `physics_compile_ragdoll_swarm_3d`: applied `invmPos` / `isDyn` mask to forces, gravity, and velocity (so `invm == 0` pinned joints stay stationary) and widened matrix indexing to `(size_t)i * N + j`.
  - `physics_compile_shockwave_euler_3d`: replaced asymmetric `p_lo = -6.0` momentum clipping with symmetric `m_lo = -18.0, m_hi = 18.0` for `mx/my/mz`.
  - `physics_compile_koopman_phnn_coupler`: multiplied `c_half` before `ks`/`ims`/`kf`/`imf` so `H_tot` stays finite in FP16 up to `qs = 64, ks = 16`.
  - `physics_compile_continuum_25d`: validated `dt > 0` and applied `dtScale = clamp(dt * 120.0f, 0.25f, 4.0f)` to `c_srate` / `c_lrate` (preserving exact `1.0x` calibration at `1/120 s` while honoring caller `dt`).
  - `physics_compile_dynamic_trimesh_3d`: guarded `s1/s2 = maximum(sRaw, c_eps)` (`>= 0.001`) so degenerate edges never hit FP16 subnormal FTZ `0/0 = NaN`.
  - `physics_compile_double_fp16_stack_3d`: bounded `carryQ < 128.0f` for large coordinates.
  - `physics_compile_wet_cloth_3d` *(intentional calibration note)*: `massMul` intentionally applies a stylized wet-weight sag boost (`3.14x` transient sag over 80 steps, gated by `verify_wet_hair_audio.mm`).
  - Stripped dead MIL constants (`c_one` in `raycast_batch_3d`, unused `cb*` declarations in `rigid_bodies_cmd_3d` and `continuum_25d`, unused `c_eps` in `volumetric_fog_3d`).
- **Runtime, SDK, Showcase App & Shader Hardening:**
  - `engine/ane_direct.mm`: `ane_write_cmd_f32` now locks `nextIdx` before updating `cmdRingIdx` / `syncReqDirty`.
  - `engine/star_physics.mm`: `validate_bus_lane_batch` now rejects aliased `io_seq` across distinct `signal_event` handles and cumulative per-`io_seq` `UINT64_MAX` overflow; `sp_tiled_create` / `sp_particle_stream_create` validate FP16 parameter finiteness/bounds; added `static_assert` layout parity checks for `SPTriangle3D`, `SPColliderSphere`, and `SPJoint3D`.
  - `app/ANEPhysicsApp.mm`: switched `loadModeAsync:then:` zero-copy cleanup to `__block ZeroCopyPair z0, z1` cleared before `ane_destroy_kernel` (matching `shutdownEngines`, which clears member `_zc*` pairs before kernel teardown); guarded all 28 `ane_lock_state_fp16` call sites against `NULL`; added `_blastFloorDirty` so switching through intermediate modes still clears `_blastK`; clamped `vz` in `MODE_CLOTH_3D` drag; cleared WASD key state on mode switch and `resignFirstResponder`.
  - `app/ANEPhysicsShaders.h`: guarded `sampleANE` boundary (`max(0.0, float(S - 1) - 0.001)`) and `clothVS` perspective denominator (`max(0.25, 2.4 - P.z * 0.55)`).
  - `Makefile`: added `CC = clang`, `rm -f build/libstarphysics.a` before `ar rcs`, and `$(CC)` in `verify-sdk`.

## Quality Pass 2 — Adversarial Deep Audit & `CODE_MAP.md` Verification

- **MIL & Runtime Numerics/Bounds Hardening:**
  - `physics_compile_obb_3d`: clipped vertical floor force `ffyc` to `[0, cf_hi]` (`200.0`) before multiplying by `fhit`, preventing FP16 `(+Inf) + (-Inf) = NaN` torque explosion on deep-floor/parked OBBs.
  - `physics_compile_raycast_trimesh_3d`: validated triangle vertex finiteness, `|coord| <= 16000`, and `s1, s2 >= 1e-3f` (so `invS1/invS2 <= 1000`); clipped intermediate `uDot/vDot` (`[-4096, 4096]`), `u/v` (`[-4, 4]`), and `t` (`[-4, 200]`) to eliminate grazing-angle `(+Inf) + (-Inf) = NaN`.
  - `physics_compile_trimesh_capsule_world_3d`: validated triangle vertex/edge finiteness & `<= 4096`, tightened `maxB <= 250`, and clipped projected `qx/qy/qz` to `[-64, 64]` before barycentric dot products.
  - `physics_compile_continuum_25d`: added `MilSSA::rmean` (`reduce_mean`) and switched crater mass redistribution (`remMass` / `rimSum`) from `reduce_sum` to `reduce_mean` (`c_meps = 0.00006f`), eliminating `(+Inf)/(+Inf) = NaN` overflow on `S >= 384` grids while preserving exact mass ratios up to `2048×2048`.
  - `physics_compile_spatial_tiled_3d` & `sp_tiled_create`: masked wall/floor forces by `isDyn` before multiplying by `c_kwd` (also applied to `joint_constraints_3d`), bounded `sp_tiled_create` to `dt <= 0.25f` and `|floor_y| <= 1000.0f`, and aligned `parkY = floor_y - 50.0f`.
  - `physics_compile_joint_constraints_3d`, `physics_compile_xpbd_breakable_3d`, `physics_compile_material_fracture_3d`: validated all `PhysicsJoint3D` fields against `NaN`/negatives/FP16 overflow and clipped pairwise `d2` to `[0, 60000]` prior to `sqrt`.
  - `physics_compile_particles_massive_3d`: validated all `PhysicsColliderSphere` obstacle centers (`|coord| <= 16000`) and radii (`0 <= radius <= 250`) prior to MIL emission.
  - `physics_compile_koopman_phnn_coupler`: clipped post-rotation `ps`/`pf` to `[s_lo, s_hi]` (`[-64, 64]`) after multiplying by `invSqMs`/`invSqMf`, preventing `0 * (+Inf) = NaN` when `ims == 0` or `imf == 0`.
  - `physics_compile_double_fp16_stack_3d`: fixed off-by-one `maxCoord >= 8.0f * carryQ` so exact power-of-2 arena sizes (`8.0`, `16.0`, `32.0`) scale `carryQ` properly.
  - `engine/star_physics.mm` (`sp_bus_step_lanes_async_metal`): registered `signal_event` in `eventSlots` even when `slot` is inherited from `modSlot`.
  - Clean Code pass: stripped remaining dead MIL constants/slices (`c_one`, `drip`, `muf` in `wet_body_film_3d`; unused `b1,b2,b4,b5,b9` in `wet_cloth_3d`; unused `c_zero` in `dynamic_trimesh_3d`).
- **Showcase App (`app/ANEPhysicsApp.mm`) & Docs Sync:**
  - Guarded `_depthTex`, `[_cmdQ commandBuffer]`, and `[cb renderCommandEncoderWithDescriptor:]` before advancing `_gpuWaitedSeq0/_gpuWaitedSeq1/_gpuDoneSeq` (preventing sync deadlock on `nil` Metal handles); added `nil` checks for `_depthState` and all 13 static Metal buffers; reset `_gameLaserCount = 0`, `_screenShake = 0.0f`, and cross-3D `_blastFloorDirty` on mode switch; clamped `_overlayTop.frame` width `>= 0` and corrected the XPBD banner iteration label (`2-ITER`).
  - Audited and synchronized every symbol, count, tensor shape, and parameter bound in `CODE_MAP.md` against the codebase.
  - Hardened `tests/verify_code_tester.mm` (`sp_step(...) < 0.0` check in `P2-DMA2K`, fixed swapped `dt`/`floor_y` in `QP1-BOUNDS`, added `else { fails++; }` to all 10 previously unguarded `if (k)` blocks, and added 7 new live-silicon QP2 regression gates).

## Principal-Engine Quality Passes A & B (`API_MAP.md`, Invariant Provenance & Sanitizers)

> **Historical Note on MIL File Provenance:** Earlier sections above headed `engine/physics_mil_compiler.mm` document the original pre-split monolithic compiler file, which was subsequently split by domain into `engine/physics_mil_common.h` plus `engine/physics_mil_{classic,geometry,continuum,wet_audio,moonshots}.mm` (see `CODE_MAP.md`).

### Non-Obvious Invariants, Clamps & Calibration Provenance
- `engine/ane_direct.mm` (`QoS = 21` / `0x15`): Standard Apple Neural Engine firmware QoS level used across `_ANEInMemoryModel` compile, load, unload, and evaluation requests.
- `engine/ane_direct.mm` (`ane_priv_submit_fw_fence`): `(void)evs; (void)sigArr; (void)waitArr;` inside `doneBlock` intentionally retains the shared-event objects until ANE firmware invokes completion, preventing premature ARC release while hardware fences are in flight.
- `engine/star_physics.mm` (`sp_tiled_create`, `sp_tiled_step`, `compile_bus_module`): `halfArena <= 30000.0f` leaves headroom under FP16 max (`65504 / 2`); `rad <= 0.001f || invM <= 0.001f` identifies empty/parked tile slots; `0.6745f` is `tan(34°)` dry sand angle of repose.
- `engine/physics_mil_continuum.mm` (`physics_compile_continuum_25d`): `c_meps = 0.00025f` is strictly above the FP16 normal floor (`2^-14 ≈ 6.10e-5`) so FP16 flush-to-zero cannot turn `rmean(mRim) + c_meps` into `0/0 = NaN` when an impact center falls outside `[-1, 1]^2`.
- `engine/physics_mil_continuum.mm` (`physics_compile_volumetric_fog_3d`): `invTau = 1.0f / fmaxf(0.55f, tau)` keeps BGK LBM relaxation strictly above the `tau = 0.5` negative-viscosity stability threshold with FP16 margin.
- `engine/physics_mil_continuum.mm` (`physics_compile_double_fp16_stack_3d`): `c_latr = 0.55f` damps lateral contact oscillation and `c_slp = 0.015f` suppresses sub-millimeter resting micro-jitter; odd-symmetric sign masks (`dx > 0 ? +1 : (dx < 0 ? -1 : 0)`) preserve X/Z reflection symmetry at exact zero overlap offset.
- `engine/physics_mil_continuum.mm` (`physics_compile_material_fracture_3d`): `c_plas = 0.35f` (plastic rest-length yield transfer), `c_colr = 0.45f` (collision compliance), `c_relax = 0.65f` (XPBD relaxation), and `c_thk = 0.72f` (thermal softening).
- `engine/physics_mil_moonshots.mm` (`physics_compile_parareal_*`, `neural_multigrid_2d`, `qtt_diffusion_128`, `koopman_phnn_coupler`): Parareal `alpha ∈ [0.01, 0.22]` stays below the 2D 5-point explicit CFL limit (`0.25`) with FP16 margin; multigrid clamps `p ∈ [-2000, 2000]` and `r ∈ [-8000, 8000]` with Chebyshev/damped-Jacobi weights `{0.25, 0.20, 0.30, 0.20}`; QTT uses `c_eps = 0.0002f` (above FP16 FTZ) for Frobenius scaling; Koopman pHNN uses `c_eps = 0.0001f` for mass-root normalization and `c_inj = 0.08f` for bounded turbulence forcing.
- `engine/physics_mil_wet_audio.mm` (`physics_compile_wet_cloth_3d`, `physics_compile_wet_hair_3d`): Wet cloth uses `c_wmass = 1.8f` (intentional stylized wet-weight sag multiplier), `c_cling = 0.22f`, `c_dthr = 0.85f`, `c_drat = 0.25f`; wet hair uses `c_wgrav = 1.2f` and `c_eps = 0.0004f`.
- `engine/physics_mil_geometry.mm` (`physics_compile_obb_3d`, `physics_compile_trimesh_capsule_world_3d`): OBB `c_tol = 0.015f` / `c_pad = 0.016f` stabilize face-face stacking, and `c_097 = 0.92f` insets corner test points `8%` inward from box vertices to prevent edge-snagging; capsule `c_skin = 0.08f` and `c_045 = 0.45f` (`cos(~63°)`) define walkable slope grounding.

### Pass A Repairs & Hot-Path Hygiene
- Created dedicated caller-facing `API_MAP.md` (`Stable Core` vs. `Experimental / Lab`, ownership, error semantics, thread safety, exact bounds) and refocused `CODE_MAP.md` on internal architecture.
- Eliminated C++17 strict-aliasing struct pointer casts (`copy_tris`, `copy_joints`, `copy_obstacles`), subobject OOB `&cmd->gravity_y` arithmetic (`pack_cmd_packet`), and typed pointer writes into `calloc` weight buffers (`memcpy`), adding full `offsetof` + `sizeof` `static_assert`s in `engine/star_physics.mm`.
- Added `ane_validate_shared_event` pre-flight checks in `validate_bus_lane_batch` (atomic batch rejection on invalid event handles), replaced 3 per-frame `std::vector` heap allocations in `SPWorldBus` with stack fast-paths, cached static index/empty `NSArray`s in `ane_priv_submit_fw_fence`, added `O(b)` `freeCursor[64]` in `sp_tiled_step`, checked `ane_write_cmd_surface_f32` / `ane_bind_shared_cmd_surface` failures, wrapped `ane_compile_mil_with_cmd` in `@autoreleasepool`, guarded UTF-8 / `..` `virtualPath` in `ane_direct.mm`, and populated NUL-terminated `err_buf` on all 5 missing early-return error paths.
- Fixed MIL numerics & invariants: `continuum_25d` subnormal `c_meps` (`0.00025f`), `gameplay_world_3d` `rv2` clip (`[0, 60000]`), `raycast_trimesh_3d` / `raycast_batch_3d` `t < 99.5` range gate + scale-normalized ray length, `shape_sweeps_3d` scale-normalized displacement length, `trimesh_capsule_world_3d` `triAct` padding mask, `spatial_tiled_3d` `pairAct` parked-slot mask, and `double_fp16_stack_3d` odd-symmetric X/Z contact signs.

### Pass B Independent Verification & Follow-Up Repairs
- `engine/star_physics.mm`: Bounded `num_tris <= 65536`, `num_joints <= 1048576`, `num_bodies`, and `batch_tiles`/`grid_h`/`grid_w` before copying caller arrays, clamped obstacle copies to `min(num_obstacles, 16)`, caught `std::bad_alloc` inside `copy_tris`/`copy_joints`/`copy_obstacles` so no C++ exception escapes `extern "C"`, and validated `needWait = true` on all active `SPWorldBus` lane events in `validate_bus_lane_batch`.
- `engine/ane_direct.mm`: Hardened `ane_validate_shared_event` to require `g_aneLoaded && g_backend` and fail closed (`"ANE HW fences unavailable"`) when neither HW fences nor sync fallback are active.
- `engine/physics_mil_geometry.mm`: Floored `dLen = maximum(dMax * qLen, c_eps)` in `physics_compile_shape_sweeps_3d` so zero-displacement queries never flush `dLen` below FP16 min normal (`2^-14`) under FTZ.
- `tests/verify_code_tester.mm`: Fixed `[PE-SYMMETRY]` `symD8` to make X the minimum-penetration axis (exercising `sDx` with full `hi + lo/256` verification), added NULL/step guards in `[PE-DET-RT]`, and added `[PB-HUGE-CNT]` + `[PB-SWEEP-ZERO]` regression gates (`55` pass/fail gates total).
- Synchronized Pass B doc findings across `API_MAP.md` (`SPCommandPacket.flags` blend weight, `sp_create_radiative_gi_2d` `decay` clamp, `sp_create_joints_3d` upper bound), `CODE_MAP.md` (`ANEBackendOps` slot wording, `acoustic_diffraction_25d` `dmpMap`, `particle262kVS` `1,048,576` count, `55` gates), and `DEVELOPMENT.md` (replaced local die labels with generic Apple Silicon ANE wording).

## Milestone M6: Zero-Copy Texture Plane Layout & Autonomous Command-Driven Solvers

- **`engine/ane_direct.h` / `engine/ane_direct.mm` (`ane_get_zero_copy_iosurfaces`)**: Exposes the ping-pong `IOSurfaceRef` handles (`surfA`, `surfB`) and active index alongside `ane_get_zero_copy_buffers` so GPU display clients can bind zero-copy texture views without copying state.
- **`include/star_physics.h` / `engine/star_physics.mm` (`SPPlaneLayout`, `sp_get_plane_layout`, `sp_get_zero_copy_iosurfaces`)**: Overflow-checked FP16 plane byte-stride calculator (`row_bytes`, `plane_bytes`, `total_bytes`) validated against `sp_state_elem_count(k)` for direct `MTLPixelFormatR16Float` 2D texture views over ping-pong ANE buffers.
- **`engine/physics_mil_continuum.mm` (`physics_compile_volumetric_fog_3d`)**: Reads `b_cmd` slot `cb7` (`quake_amp`) to optionally sustain seeded `z = 0` warm floor vents (`cEmit = clip(cb7, 0, 2)`, `cTKeep = clip(cb7, 0, 1)`, masked to `z = 0` via `gz < -1 + 2/Z` and `openMask`). Bit-for-bit identical when `quake_amp == 0.0`, and enables indefinitely self-sustaining 3D buoyancy plumes with zero CPU state locks when `quake_amp > 0.0`.
- **`engine/physics_mil_classic.mm` (`physics_compile_wave_cmd_2d` / `sp_create_wave_cmd_2d`)**: `[1, 5, S, S]` FP16 + `b_cmd[32]` wave optics solver (`ch0=u_cur, ch1=u_prev, ch2=mask, ch3=dh_dx, ch4=dh_dz`). Injects two branchless radial impulses per dispatch from `b_cmd` (`blast_x/y/power/radius` and `wind_x/y/z`), integrates `1..16` fused 9-point isotropic Laplacian wave substeps masked by `mask`, and emits Sobel central-difference slopes `(dh_dx, dh_dz)` directly on ANE.
- **Pure-Physics Separation Note**: Rendering and post-processing filters (such as sky cloud lighting, shadow moment pre-filtering, SSAO, and multi-scale bloom) are intentionally kept out of Star Physics core and housed in the companion add-on library **Star Physics FX** (`libstarphysics_fx.a`).

## Milestone M7: Zero-CPU NPU-to-NPU Kernel Linking, Aerodynamic Foliage & Calm Pond Wave Solvers

- **`engine/ane_direct.h` / `engine/ane_direct.mm` (`ane_compile_mil_ex`, `ane_get_aux_output_surface`, `ane_bind_ext_input_surface`, `ane_read_aux_output_f32`)**:
  - Adds optional 3rd external input (`c_ext`, defaulting to a zeroed private `IOSurface` when unbound) and optional 2nd single-buffered auxiliary output (`b_aux`). Alphabetical MIL symbol names (`a_state`, `b_cmd`, `c_ext` -> `a_out`, `b_aux`) keep ANE input/output index arrays deterministic across sync and FW-fenced async requests.
  - Passing `NULL` to `ane_bind_ext_input_surface(k, NULL)` cleanly unbinds back to the zeroed default surface; `sp_link_kernels(producer, consumer)` rejects self-links (`producer == consumer`) and checks `producer->auxOutElems >= consumer->extInElems` in addition to allocation byte size. Because `b_aux` is single-buffered, linked pairs must serialize via a shared hardware fence (such as the same async chain lane).
- **`engine/physics_mil_geometry.mm` (`physics_compile_foliage_drift_3d`)**:
  - Zero-bounce first-order aerodynamic 3D foliage solver (`[1, 8, H, W]` = `px, py, pz, vx, vy, vz, settle, surf_flag` + `b_cmd[32]` -> `(a_out, b_aux[32])`). Uses MIL `select` (`selF`) for all binary state switches (preventing inactive-branch `Inf * 0 = NaN`), clips `c_time` to `[-4096, 4096]` and elliptical pond radii to `[-64, 64]`, wraps `sp.phase` modulo `2*pi`, gates bridge deck collisions by `notWat0 && (py0 >= brY - 0.35)` so floating pond petals and low airborne leaves pass cleanly underneath arched bridges without snapping upward, and reduces single-frame pond touchdowns across 8 banks directly into `b_aux[32]` (`rx, rz, amp, 0` per slot).
- **`engine/physics_mil_classic.mm` (`physics_compile_pond_wave_2d`)**:
  - Calm absorbing pond wave PDE (`[1, 5, S, S]` + `b_cmd[32]` + `c_ext[32]`) with configurable damping (`(0.5, 0.9995]`), wave speed (`c2 ∈ (0.005, 0.35]` strictly below the 9-point isotropic CFL limit `4/6.4 = 0.625`), `substeps` clamped `1..8`, `ripplePower` clamped `[0.0, 0.35]`, `rippleRadius ∈ (0.005, 0.5]` clamped `[0.012, 0.35]`, and smooth quartic ripple injection across all 8 external `c_ext` slots + 2 `b_cmd` wakes. Wind capillary shimmer (`omega = 2.0, 2.5, 3.0`, exact `4*pi` seamless wrap) is added strictly to the Sobel gradient input (`uGradSrc`) rather than PDE state, with `c_bt` clipped to `[-4096, 4096]` and gated by `select(bAmp > 0.0005)`.
- **`engine/physics_mil_continuum.mm` (`physics_compile_volumetric_fog_3d`)**:
  - Adds optional ambient horizontal breeze via `b_cmd[9..10]` (`throttle`/`steer`, clamped to `[-0.08, 0.08]`, zero-default backwards-compatible). Note that `SPWorldBus` shares the command packet across loaded modules, so callers combining `SP_MOD_VOLUMETRIC_FOG_3D` with `SP_MOD_VEHICLES_CMD` should be aware both read `throttle`/`steer`.

---

## Multi-Agent Engineering Handoff: Real-World Game Audit & Star Physics 2.0 Upgrade Blueprint

This section provides a self-contained record for any engineer or AI agent continuing work on **Star Physics** (and its companion add-on library **Star Physics FX**). Every constraint, file reference, and gap below was verified directly from source code and real Apple Silicon ANE hardware runs.

### 1. Verified Baseline State (`e74bd98`)
- **Public SDK Surface (`include/star_physics.h`):** `16` public types, `96` exported C11 `sp_*` entry points (`44` `sp_create_*` constructors), strict `-std=c11` and `-std=c++17` `-Wall -Wextra -Wpedantic -Werror` clean.
- **Internal Engine Surface:** `47` MIL 1.3 physics compilers across `engine/physics_mil_{classic,geometry,continuum,wet_audio,moonshots}.mm`, `41` internal `ane_*` runtime functions in `engine/ane_direct.h/.mm`, `17` hardware verification suites in `tests/` + `Makefile`, `build/libstarphysics.a` (`~1.5 MB`, built with `-Os -flto=thin`).
- **Docs Sync Status:** `API_MAP.md` (`96/96` public exports) and `CODE_MAP.md` (`47/47` MIL compilers) are mechanically synchronized (`0` missing symbols).
- **Verified Hardware Passes at `e74bd98`:** `make lib verify-foliage verify-sdk verify-zero-cpu verify-code-tester verify-real-world-cores` all passed (`0` failed checks, `0` steady-state CPU state locks, `foliage=120 us`, `wave256=207 us`, `fog=303 us`).

### 2. Core Non-Negotiable Architecture Rules
- **100% NPU-Only Physics:** Zero Core ML, zero Metal compute shaders for physics, zero CPU physics or CPU fallback. GPU is for display rendering only.
- **Zero Steady-State CPU State Locks:** `sp_get_cpu_state_lock_count() == 0` in steady-state render loops. Drive runtime updates via zero-lock command/dynamic rings, `MTLSharedEvent` hardware fences, and zero-copy `IOSurface` / `MTLTexture` / `MTLBuffer` views.
- **Fail Loudly & Honest Precision:** Never silently fall back, never hide errors, and never claim bit-exact FP16-vs-FP64 parity. Target bit-exact NPU-vs-NPU determinism (`0` diff across repeated runs) and verified precision tolerances (using floating-origin local frames and Double-FP16 where world scale demands it).
- **Zero Personal Info:** Never commit usernames, absolute home-directory paths, hostnames, emails, or personal hardware model labels into code, docs, or commit messages.

### 3. Real-World Game Engine Gap Audit (8 Structural Gaps Found in Production Integration)
Auditing a full multi-mode 3D game engine (ground combat arenas, space flight and large fleet battles, open-world garden environments, rigged character casts, and spatial audio) exposed **8 concrete architectural gaps** in Star Physics today:

1. **Scene-Specific Hardcoding vs. Runtime Data-Driven Geometry:**
   - `physics_compile_foliage_drift_3d` (`engine/physics_mil_geometry.mm`) hardcodes an analytic garden hill formula, one centered cosine bridge arch, one pond ellipse, and compile-time static spawn points (`foliage3d.bin`).
   - `compile_vehicles_3d_impl` hardcodes one demo ramp and fixed chassis geometry; `neural_sdf_world_3d` hardcodes one canyon MLP; `particles_massive_3d` caps static obstacles at `<= 16` baked at compile time; `ragdoll_swarm_3d` hardcodes an 8-joint stick figure; `softbody_3d` is fixed `32×8×8`.
   - **Missing:** Runtime `IOSurface` inputs for 2D heightfields, 3D SDF grids, and dynamic collider lists so levels load/update without ANE recompilation.
2. **16-Float `SPCommandPacket` Ceiling & Cross-Module Slot Collisions:**
   - Only `9` of `47` compilers accept `b_cmd`; `38` have zero lock-free runtime control.
   - Those `9` overload the same 16 float slots for incompatible semantics (`throttle`/`steer` control vehicle #0, fog wind, and Oobleck jamming simultaneously; `blast_x/y/z` mean explosion center, actor pos, footprint, or splash UV), breaking `sp_bus_set_command()` broadcast.
   - All command-driven kernels are limited to `1–2` active actors/blasts/wakes.
   - **Missing:** A ring-buffered bulk dynamic input `IOSurface` (`SPDynamicBatch`) carrying `64–256+` live colliders, emitters, gravity wells, wind zones, impulses, or skeletal bone roots per frame with `0` state locks.
3. **Missing Gameplay Event & Hit Readback Streams:**
   - No solver emits structured contact/hit events `(bodyA, bodyB, hitT, hitPoint, normal, impulse, materialId)`.
   - `raycast_trimesh_3d` only hits static baked tris (clamped `< 99.5 m`, no triangle/entity ID); `raycast_batch_3d` cannot link to live moving rigid bodies/OBBs/capsules; `ccd_bullets_3d` reflects velocity by `-restitution` on all 3 axes instead of across the hit normal.
   - `b_aux` (`engine/ane_direct.mm`) is single-buffered, preventing concurrent pipelining of producer step `t+1` against consumer/GPU reading step `t`.
4. **47 Isolated Silos Instead of One Composable World:**
   - Incompatible state layouts prevent mixed-shape collisions (OBB vs sphere vs capsule vs trimesh vs vehicle).
   - `bitonic_broadphase_3d` (`engine/physics_mil_continuum.mm`) is capped at `256` spheres and hashes 2D `(x, z)` only (ignoring `y`).
   - `SPTiledWorld` (`engine/star_physics.mm`) runs cross-tile migration via per-frame CPU `IOSurfaceLock` (`ane_lock_state_fp16`), violating zero-lock async chaining, and has no cross-tile boundary halos.
   - Only `1` kernel pair (`foliage_drift_3d` → `pond_wave_2d`) implements `sp_link_kernels`.
5. **Zero Character / Skeletal Attachment Physics:**
   - `cloth_mesh`, `wet_cloth_3d`, `hair_strands`, and `wet_hair_3d` only support static zero-velocity pins (`v *= pin`), lack live body-capsule collision avoidance, hard-clamp coordinates to `±3.5–4.0 m`, and lack rest-length preservation on Laplacian cloth/hair.
   - `joint_constraints_3d` and `ragdoll_swarm_3d` are pure distance springs without angular limits (hinge/ball/cone-twist), joint motors, or animated-skeleton blending.
6. **No Lock-Free Dynamic Entity Lifecycle:**
   - Spawning/despawning bullets, debris, particles, or enemies and applying targeted impulses currently require CPU `IOSurfaceLock` (`sp_write_state_f32` / `sp_lock_state_fp16`). `SPParticleStream` only supports synchronous stepping.
7. **Precision, `dt_scale`, `SPWorldBus` & Shader Ergonomics:**
   - `46` of `47` kernels use raw FP16 world coordinates (ULP `0.0625 m` at `64 m`, `0.5–1.0 m` at `512–2048 m`, overflow at `65,504 m`) with no floating-origin shift command.
   - `46` of `47` kernels hard-bake `dt` and ignore `b_cmd[1]` (`dt_scale`), preventing slow-motion, variable timestep, and ANE-side pause.
   - `SPWorldBus` is locked to a 32-bit `SPModuleKind` enum (`15` of `47` compilers excluded), cannot register custom `SPKernel *` handles or `sp_link_kernels` dependency DAGs, and hardcodes sizes for `23` of `32` modules.
   - `include/star_physics.h` lacks public `sp_aux_output_elem_count()` / `sp_ext_input_elem_count()` and has no shared C/MSL shader channel-layout header (`include/star_physics_interop.h`).
8. **Star Physics ↔ Star Physics FX Boundary Friction:**
   - `Star Physics FX` lacks `spfx_bind_input_surface()` / `spfx_bind_output_surface()` (cannot zero-copy link `pond_wave_2d` directly into `caustics_2d` without a GPU copy pass), lacks runtime `b_cmd` on `7` of `8` plugins, duplicates ANE `dlopen`/mutex/probe state, and does not throttle lanes to `numANEs`.

### 4. Repository & Starmap Quest Freshness Checklist (`Phase 0` Pending)
The following repository items are known stale as of `e74bd98` and should be refreshed cleanly:
- **Starmap Quest (`docs/index.html`):** Hardcoded UI/splash/header labels still show pre-M6 counts (`13 types · 87 C11 APIs · 44 MIL Compilers · 16 Suites` instead of `16 / 96 / 47 / 17`); `CATALOG.items` is missing `19` entries (`SPPlaneLayout`, `SPFoliageSpec`, `SPFoliageConfig`, 6 M7 `sp_*` APIs, 2 M7 compilers, 6 internal `ane_*` APIs, and `verify-foliage`); `127/250` existing items have drifted line numbers/snippets (`90` in `star_physics.h`, `36` in `ane_direct.mm`, `1` in `physics_mil_continuum.mm`); `SPTiledWorld`, `SPHardwareInfo`, and `SPRuntimeStatus` have mis-scraped descriptions. Replace manual patching with a deterministic generator script reading live headers + `API_MAP.md` + `CODE_MAP.md`.
- **`README.md`:** Contains 4 conflicting solver/API count sets (`42`, `44`, `45` vs actual `47`), omits M7 solvers/linking and `make verify-foliage`, omits 4 of 8 `Star Physics FX` plugins (`ssgi_2d`, `volumetric_shafts_2d`, `pcss_moments_2d`, `caustics_2d`), and describes 2D `(x, z)` Bitonic Broadphase as "3D Morton".
- **`app/ANEPhysicsApp.mm`:** Still has only the original `17` `SimMode` tabs (no M6/M7 foliage + pond ripple + volumetric fog showcase mode) and includes internal `engine/` headers instead of `include/star_physics.h`.

### 5. Star Physics 2.0 Master Architecture: 12 Universal Cores, Shared Field Bus, Wet/Sticky Materials & Recipe Registry

Instead of hardcoding thousands of disconnected effects, **Star Physics 2.0** collapses ~5,500+ macroscopic real-world phenomena (plus open-world action-RPG, arena, space-flight, and full wet/sticky skin & clothing simulation modes) into **12 reusable, data-driven NPU cores** communicating over one standardized zero-copy **`SPFieldBus`** and driven by a compact **Material & Substance Recipe Registry** (`include/star_physics_presets.h`):

#### 5.1 Engine Runtime Backbone (Milestone 1)
1. **Multi-Input & Ping-Pong Outputs (`engine/ane_direct.h/.mm`):** Expand `ane_compile_mil_ex` to up to **4 external `IOSurface` inputs (`c_ext0..3`)** and **ping-ponged `b_aux`** (`auxOutSurfA/B`) so producer step `t+1` pipelines cleanly alongside consumer/GPU reading step `t`. Expose `sp_aux_output_elem_count()`, `sp_ext_input_elem_count()`, and `include/star_physics_interop.h` (shared C/MSL channel constants).
2. **Zero-Lock Dynamic Stream (`SPDynamicBatch`):** 8-slot ring-buffered `IOSurface` carrying `64–256+` live items/frame (animated bone roots, 16 body capsules/character, gravity wells, moving obstacles, explosions, rain/slime/splash stamps, spawn/despawn records, sound emitters) with `0` steady-state CPU state locks.
3. **Standardized 6-Channel `SPFieldBus`:** All active solvers share zero-copy `IOSurface` views for: (1) Geometry & Colliders (heightmap, 3D SDF, moving capsules), (2) Flow & Velocity (3D wind/fluid/water wakes), (3) Pressure & Waves (3D blast shockwaves, rupture light, acoustic waves), (4) Thermal, Moisture & Substance (heat, water, sticky mass, dryness, wash-off), (5) Forces (gravity wells, Black Holes, EM/lightning), and (6) Compact Events (`b_aux`: hit pairs, overhang drips, peel-strand endpoints, shatter spawns, audio occlusion weights).
4. **Precision, Timing & Active-Zone Director (`SPWorldGraph`):** Character-local space (`±3 m`, ~`1 mm` FP16 precision anywhere in a 260 km world) for skin/cloth/hair/chains; floating-origin shift + Double-FP16 (`hi + lo`) for wide arenas/space flight; universal `dt_scale` (slow-mo/variable `dt`/pause); and on-demand scene-aware loading/unloading across Dual-ANE lanes (coexisting cleanly with `Star Physics FX` and any app neural AI models).

#### 5.2 The 12 Universal Parameterized NPU Cores (Milestones 2–6)
1. **Core 1 — Asymmetric Rigid Bodies, Debris & Swept CCD (`Double-FP16` + Floating Origin):** Full inertia tensor (`I_x != I_y != I_z`), gyroscopic torque, stick-slip friction, articulated ragdolls with angular limits, moving-sphere swept CCD (`SphereEntry`), structured hit-event `b_aux`.
2. **Core 2 — Unified Continuum, Fracture & Phase Change (`XPBD + MPM`):** Elastic-plastic-brittle stress tensors, thermal steel softening, fracture-to-chunks-to-dust cascades, Oobleck shear-thickening.
3. **Core 3 — Skeletal-Anchored Wet & Sticky Clothing (`sp_create_anchored_cloth_3d`):**
   - **Tensor layout (`[1, 14, H, W]`, character-local `±3 m`):** `px, py, pz, vx, vy, vz, pin_weight, wet, sticky, dryness, bond, bond_cap_id, strain_peel, drip_out`.
   - **Mechanics:** Rest-length-preserving XPBD structural/shear/bend constraints (`2–4` fused substeps), live animated bone pins (`c_ext0`), analytical collision against up to `16` moving body capsules (`SPDynamicBatch`, zero leg-clipping), capillary wicking, wet weight (`1.0x -> 2.1x`) & damped flutter, capillary skin-cling within `2–3 cm` of capsules, sticky adhesive bonding (`bond` latch), peel threshold (`tack * (sticky + skin_tack)`), slow viscous peel-off above threshold, cloth-to-cloth fold self-sticking, drying stiffening, water wash-off, hem dripping, and `b_aux` output of active `(cloth_pos, skin_anchor_pos, thickness)` stretching peel-strands.
4. **Core 4 — Skeletal-Anchored 1D Strands & Creature Chains (`sp_create_anchored_chains_3d`):** Character-local XPBD/Cosserat chains with live bone roots, 16-capsule collision, neighbor self-collision, and wet/sticky clumping & centrifugal shedding (powers hair, fur tufts, tails, giant ears, beards, swinging gear, hanging lanterns, weapon cords, and multi-chain creatures/dragons).
5. **Core 5 — Multi-Substance UV Surface Film (`sp_create_surface_film_3d` — Wet & Sticky Skin):**
   - **Tensor layout (`[1, 12, S, S]` UV atlas, e.g. `128x128` or `256x256`):** `h_water, h_sticky, dryness, vx, vy, tangent_gx, tangent_gy, rough_pin, body_temp, drip_out, mu_out, tack_out`.
   - **Mechanics:** Live 3D limb-tilt gravity projection (`tangent_gx/gy` × rotated gravity vector), Bingham plastic yield-stress flow (thin sticky layers hold on vertical skin; thick globs creep slowly), water dilution & wash-off of sticky coatings, sweat emission & evaporation, live friction `mu_out` (drops slick when wet; rises high when sticky), live splash/rain/slime stamps via `SPDynamicBatch`, 8-bank overhang drip `b_aux`, and **16-capsule summary transfer (`b_aux` <-> `c_ext`)** enabling zero-scatter, zero-CPU-lock bidirectional Skin <-> Cloth/Hair wetness & stickiness transfer.
6. **Core 6 — Data-Driven World Particles, Foliage & Droplets (`sp_create_world_particles_3d`):** Runtime `IOSurface` heightmap + obstacle/water mask (replacing hardcoded garden terrain), zero-lock burst/emitter spawn ring, moving actor colliders, touchdown `b_aux` (serves falling foliage, rain/snow/ash weather, combat sparks/shatter, space dust/plumes, and falling water droplets/slime globs emitted from Cores 3 & 5).
7. **Core 7 — Absorbing 2D Water & Ripples (`pond_wave_2d` upgraded):** Multi-wake `SPDynamicBatch` + `b_aux` coupling from petals, drips, wading feet, koi boids, and dragon downwash.
8. **Core 8 — 3D Fluid, Steam, Wind & Clouds:** Multi-actor 3D LBM/vorticity steam/smoke/elemental clouds + 3D wind/deflection vector field (animating tree canopies, shrubs, ferns, underwater weeds, and character-parting grass).
9. **Core 9 — 3D Compressible Shockwaves, Rupture Light & Acoustic Diffraction:** Supersonic pressure & Mach stems, multi-source 3D Rupture Light field, and `acoustic_diffraction_25d` outputting per-source occlusion/diffraction/reverb/Doppler weights to game audio mixers.
10. **Core 10 — Granular & Deformable Ground (`continuum_25d` upgraded):** Mass-conserving sand/snow/mud/ash footprints, craters, avalanches, and mud/wetness transfer onto boots/skin/cloth.
11. **Core 11 — Boids, Crowds, Flow-Fields & Universal Force Fields (`Double-FP16` + Floating Origin):** Gravity Wells & Black Holes pulling all bodies/debris/dust, EM/lightning preferring wet conductive surfaces, 3D boid ship/fish avoidance, and `128x128` Eikonal arena flow fields.
12. **Core 12 — Star Physics FX 2.0 (Zero-Copy Optics):** `spfx_bind_input_surface()` (zero GPU copy from Core 7/8/9), runtime `b_cmd` across all FX plugins, temporal bilateral denoising, Schlieren heat/shock refraction, and wet/sticky clearcoat/goo/peel-strand display helpers.

#### 5.3 Material & Substance Recipe Registry (`include/star_physics_presets.h`)
Built-in parameter presets (`Water`, `Sweat`, `Oil`, `Blood`, `Mud`, `Clay`, `Honey`, `TreeSap`, `Slime`, `Tar`, `Frost`, `SoapFoam`; solids `Glass`, `Concrete`, `Oak`, `Steel`, `HotSteel`, `Ice`, `Sand`, `Snow`, `Oobleck`; forces `PlanetaryGravity`, `BlackHole`, `StormWind`, `ZeroG`) feed Cores 1–12 so cross-domain chain reactions (slime coat -> skin-to-cloth sticking -> viscous peel strands -> water wash-off -> wet clinging cloth -> dripping ripples -> conductive lightning arc -> occluded 3D audio) emerge automatically without per-effect scripting.

#### 5.4 Mandatory Milestone Exit Gate (ALL AI Models & Contributors)
Every milestone or major API/compiler/test shift **MUST** pass all of the following before committing:
1. Hardware verification on Apple Silicon (`make lib` + affected `verify-*` suites + `verify-code-tester` + `verify-sdk` + `verify-zero-cpu` with `0` steady-state CPU state locks and strict C11/C++17 header compile).
2. **`API_MAP.md` sync:** `0` missing or stale public types, enums, or `sp_*` exports.
3. **`CODE_MAP.md` sync:** `0` missing or stale internal `ane_*` runtime APIs, `physics_compile_*` compilers, tensor shapes, files, or verification targets.
4. **Starmap Quest (`docs/index.html`) sync:** Run `make sync-starmap` (`python3 docs/sync_starmap.py`) and confirm `0` missing symbols, `0` stale counts, and `0` drifted line numbers/snippets.
5. **`README.md` sync:** Confirm `0` conflicting counts, updated solver/FX lists, and accurate build/verify commands.
6. Code Tester -> Clean Code -> Post-Cleanup Recheck + PII scan (`0` hits) + `clean-claude` / `claude-compression` (`git gc --prune=now`).

---

## Milestone M8: Batched 3D Character Motion & Combat Dynamics Solvers

- **Public SDK Surface Additions (`include/star_physics.h`, `engine/star_physics.mm`):**
  - Appended `SP_MOD_CHARACTER_MOTION_3D = 32` and `SP_MOD_COMBAT_DYNAMICS_3D = 33` (`SP_MOD_COUNT = 34`), preserving 100% ABI and behavioral compatibility for all 32 legacy `SPModuleKind` entries (`0..31`) and keeping `SPSceneManifest` layout unchanged (`sp_bus_create` guards `module_mask` shifts to `i < 32` to avoid UB on 32-bit `uint32_t`; modules `32` and `33` lazy-load via `sp_bus_load_module()`).
  - Added POD config structs `SPCharacterMotionConfig` (22 `float`s) and `SPCombatDynamicsConfig` (21 `float`s) with compile-time `sizeof`/`offsetof` `static_assert` parity against internal `PhysicsCharacterMotionConfig` / `PhysicsCombatDynamicsConfig`, default helpers `sp_character_motion_config_default()` / `sp_combat_dynamics_config_default()`, and constructors `sp_create_character_motion_3d()` / `sp_create_combat_dynamics_3d()` (`NULL` config uses defaults; non-`NULL` validates finite FP16-safe bounds).
  - Upgraded `Makefile` `build/libstarphysics.a` rule to archive into `build/libstarphysics.a.tmp` and atomically swap via `mv -f build/libstarphysics.a.tmp build/libstarphysics.a` so concurrent linkers never see a missing or partially written archive.
- **Internal MIL 1.3 Compilers (`engine/physics_mil_character_combat.mm`):**
  - **`physics_compile_character_motion_3d`** (`[1, 24, H, W]` + `b_cmd[32]` + optional `c_ext[4*H*W]`):
    - Channels `0..23`: `px, py, pz, vx, vy, vz, des_x, des_z, speed_mult, ground_y, slope_nx, slope_nz, water_depth, imp_vx, imp_vz, grounded, air_jumps, burst_timer, loco_vx, loco_vz, face_x, face_z, burst_drag, step_disp`.
    - `b_cmd` (`SPCommandPacket`): `gravity_y` (override when `|g| > 0.01`, else `-cfg.gravity`), `dt_scale` (`0.0` = exact pause freeze), `blast_x/y/z/power` + `blast_radius > 0.5` (live `ground_y/slope_nx/slope_nz/water_depth` override), `quake_amp > 0.5` (jump/double-jump trigger), `quake_phase` (`0.5..1.5` = dodge-roll, `> 1.5` = lunge), `throttle/steer` (desired 360° move dir X/Z), `brake` (`[0, 1]` voluntary stop/root factor), `wind_x` (`> 0.001` speed_mult override), `wind_y` (target actor slot `0..H*W-1`, or `< -0.5` for all actors), `wind_z` (optional burst scale), `flags > 0.5` (command override enable).
    - `c_ext` (`[1, 4, H, W]`): external `(ext_vx, ext_vy, ext_vz, ext_freeze)`. When `|ext_vy| > 0.05` and `!doJump`, adopts `ext_vy` directly rather than summing into `vy0` each tick, avoiding double-integration runaway during NPU-to-NPU linked launches (`sp_link_kernels(combat_k, motion_k)`).
  - **`physics_compile_combat_dynamics_3d`** (`[1, 24, H, W]` + `b_cmd[32]` → `(a_out, b_aux[4*H*W])`):
    - Channels `0..23`: `px, py, pz, vx, vy, vz, ground_y, inv_mass, stagger_timer, launch_state, pull_timer, pull_ax, pull_ay, pull_az, hitstop_timer, hitstop_scale, rib_x, rib_y, rib_z, rib_vx, rib_vy, rib_vz, impact_energy, eff_time_scale`.
    - `b_cmd` (`SPCommandPacket`): `gravity_y`, `dt_scale`, `blast_x/y/z` (pull anchor or shockwave epicenter), `blast_power` (impact speed override), `blast_radius` (shockwave radius or launch vertical speed override), `quake_amp` (hitstop duration trigger, standalone or combined with impacts), `quake_phase` (hitstop dilation scale `[0, 1]`), `throttle/steer` (impulse 360° direction X/Z), `brake` (target actor slot `0..H*W-1`, `< -0.5` = all), `wind_x/y/z` (weapon/ribbon swing impulse/drive), `flags` (`0`=idle, `1`=knockback, `2`=pull, `3`=launch, `4`=parry recoil, `5`=radial shockwave across all actors, `6`=ribbon swing burst, `7`=hitstop-only).
    - `b_aux` (`[1, 4, H, W]`): `(vx * eff_ts, vy * eff_ts, vz * eff_ts, (1 - eff_ts) * is_run)` for direct zero-lock `sp_link_kernels(combat_k, motion_k)` coupling.
- **Non-Obvious Invariants & ANE `ios18` Stability Provenance:**
  - **ANE `ios18` `one_minus(real_div(...))` fusion quirk:** On live Apple Silicon Dual-ANE hardware, feeding a `real_div` result directly into `B.one_minus` (`mul(-1) + 1`) collapsed both `upScale` (`1 - (uphill/sny)*upen`) and `swU` (`1 - swR/swRad`) to `1.0`. Rewriting algebraically to `real_div(sub(sny, mul(uphill, c_upen)), sny)` and `real_div(relu(sub(swRad, swR)), swRad)` avoids `one_minus(real_div(...))` completely and matches exact analytical FP16 expectations (`4.410` uphill vs `5.355` downhill; shockwave `6.72 > 1.47 > 0.00`).
  - **Exact FP16 actor slot indexing:** Bounding `grid_h * align32(grid_w) <= 2048` ensures every slot index in `w_idx` is 100% bit-exact in binary16 (`[-2048, 2048]`).
  - **Padé `[0/2]` exponential friction decay (`1 / (1 + x + 0.5*x^2)`):** Strictly passive in `(0, 1]` for all `x = clip(rate * dt, 0, 16)`, matching `exp(-x)` within `< 1` FP16 ULP over normal damping rates without transcendental LUT overhead.
  - **Backward-Euler ribbon spring-damper (`denom = 1 + c*dt + k*dt^2`):** Unconditionally A-stable across all valid stiffness/damping/timestep combinations, followed by radial clamp `|rib| <= ribbon_max_len`.
  - **Hitstop exact momentum preservation:** `hitstop_timer` ticks down in real un-dilated `dt_real`, while integration, gravity, friction, and ribbon updates run on `dt_phys = dt_real * eff_time_scale` so stored `(vx, vy, vz)` and `(rib_vx, rib_vy, rib_vz)` stay bit-exact across freeze ticks and resume cleanly.
  - **Unwalkable steep slopes & static `inv_mass == 0`:** Unwalkable slopes (`sny < min_walkable_ny`) switch ground rate from `ground_brake` to `airCoastRate` so downhill gravity sliding accelerates instead of being cancelled by zero-input braking; combat slots with `inv_mass == 0` preserve `px..plAz` untouched while still supporting standalone weapon/ribbon slots.
- **Milestone M8 Verification Evidence (Live Apple Silicon Dual-ANE, 32 Cores):**
  - Strict header checks (`-std=c11` and `-std=c++17`, `-Wall -Wextra -Wpedantic -Werror`): PASS.
  - All `17 / 17` live-ANE `verify-*` verification suites (`verify-character-combat`, `verify-code-tester` `60/60` gates + `1` info check, `verify-sdk`, `verify-zero-cpu`, `verify-foliage`, `verify`, `verify-full`, `verify-gameplay`, `verify-obb`, `verify-trimesh`, `verify-particles`, `verify-flagship`, `verify-battlefield`, `verify-precision-broadphase`, `verify-real-world-cores`, `verify-wet-hair-audio`, `verify-moonshots`), plus `make app` and ASan+UBSan (`verify_character_combat`): **100% PASS, 0 failures, `0` steady-state CPU state locks**.
  - Measured 640-tick ANE dispatch latency (`16×32 = 512` batched actors): `character_motion_3d = 136.0–142.6 µs/dispatch`, `combat_dynamics_3d = 137.0–146.9 µs/dispatch` (well under `500 µs`).

---

## Milestone M9: 3D Regional Weather Simulation & Multi-Species Living Wildlife Ecosystem Boids

- **Public SDK Surface Additions (`include/star_physics.h`, `engine/star_physics.mm`):**
  - Appended `SP_MOD_WEATHER_SIM_3D = 34` and `SP_MOD_ECOSYSTEM_BOIDS_3D = 35` (`SP_MOD_COUNT = 36`), preserving 100% ABI and behavioral compatibility for all 34 existing `SPModuleKind` entries (`0..33`) and unchanged `SPSceneManifest` layout (`sp_bus_create` guards `module_mask` shifts to `i < 32`; modules `32..35` lazy-load via `sp_bus_load_module()`).
  - Added POD config structs `SPWeatherSimConfig` (19 `float`s) and `SPEcosystemBoidsConfig` (21 `float`s) with compile-time `sizeof`/`offsetof` `static_assert` parity against internal `PhysicsWeatherSimConfig` / `PhysicsEcosystemBoidsConfig`, default helpers `sp_weather_sim_config_default()` / `sp_ecosystem_boids_config_default()`, and constructors `sp_create_weather_sim_3d()` / `sp_create_ecosystem_boids_3d()` (`NULL` config uses defaults; non-`NULL` validates finite FP16-safe bounds and ordered altitude bands).
- **Internal MIL 1.3 Compilers (`engine/physics_mil_weather_ecosystem.mm`):**
  - **`physics_compile_weather_sim_3d`** (`[1, 16, H, W]` + `b_cmd[32]` → `(a_out, b_aux[4*H*W])`, `H*align32(W) <= 2048`):
    - Channels `0..15`: `px, py, pz, vx, vy, vz, phase, bounce_age, size_vis, mode_smooth, intensity_smooth, temp_norm, wetness, snow_accum, drought, storm_charge`.
    - `b_aux` (`[1, 4, H, W]`): `(wetness, snow_accum, drought, storm_charge)` usable directly by zero-copy GPU shaders or linked consumer kernels (`sp_link_kernels`).
    - `b_cmd` (`SPCommandPacket`): `gravity_y` (`< -0.01` scales gravity vs `9.81`), `dt_scale` (`0.0` = exact pause freeze), `blast_x/z` (player-centered domain center XZ), `blast_y` (dynamic ground Y offset added to `cfg.ground_y`), `blast_power` (target precipitation intensity `[0, 1]`), `blast_radius` (tornado vortex radius `[1, 64]`, `<= 0.1` uses `0.40 * domain_half_xz`), `quake_amp` (extra gust turbulence boost `[0, 4]`), `quake_phase` (optional global gust phase), `throttle` (signed temperature delta `[-1, 1]` around mode default temp), `steer` (aridity/drought bias `[0, 1]`), `brake` (shelter/canopy cover `[0, 1]`), `wind_x/y/z` (ambient wind velocity), `flags` (precipitation mode `0`=clear/sun/drought, `1`=rain, `2`=storm/downpour, `3`=snow, `4`=hail, `5`=blizzard, `6`=tornado).
    - Deterministic 4-chunk weight blob (`weather_seeds.bin`: `w_phase`, `w_freq`, `w_cell_r2`, `w_resp_y`) provides slot-unique turbulence phases, frequencies, symmetric radial vortex cell distance, and staggered ceiling respawn heights.
  - **`physics_compile_ecosystem_boids_3d`** (`[1, 16, H, W]` + `b_cmd[32]` + optional `c_ext[4*H*W]`, `H*align32(W) <= 2048`):
    - Channels `0..15`: `px, py, pz, vx, vy, vz, guild, home_x, home_y, home_z, home_radius, heading_x, heading_z, nocturnal, curiosity, anim_phase`.
    - Guilds (`ch6`): `0` = aerial (sky band `[aerial_min_y, aerial_max_y]`), `1` = aquatic (water depth band `[aquatic_min_y, aquatic_max_y]`), `2` = fluttering insect (`[insect_min_y, insect_max_y]`), `3` = terrestrial (`[0, land_max_y]`). Slots with `home_radius <= 0.05` remain inactive/parked.
    - `b_cmd` (`SPCommandPacket`): `gravity_y` (optional vertical bias `[-2, 2]`), `dt_scale` (`0.0` = exact pause freeze), `blast_x/y/z` (player position), `blast_power` (player presence/threat multiplier `[0, 3]`), `blast_radius` (optional flee radius override `[0.5, 64]`), `quake_amp` (storm shelter intensity `[0, 1]`, combined via `max(quake_amp, c_ext_ch3)` when linked to `weather_sim_3d`), `quake_phase` (normalized time-of-day `[0, 1]`: `0.0` = midnight, `0.5` = noon), `throttle` (signed activity bias `[-1, 1]`), `steer` (optional orbit direction sign `[-1, 1]`), `brake` (global calm/rest `[0, 1]`), `wind_x/y/z` (ambient wind drift on aerial/insect guilds), `flags` (`> 0.5` enables explicit diurnal clock including `0.0` midnight; `<= 0.5` defaults `quake_phase == 0` to `0.5` noon).
    - `c_ext` (`[1, 4, H, W]`): reads channel 3 (`storm_charge`) so `sp_link_kernels(weather_k, eco_k)` drives automatic storm shelter seeking with zero CPU state locks.
- **Non-Obvious Invariants & FP16 Provenance:**
  - **Phase Wrapping (`[-pi, pi]`):** Both kernels wrap evolving turbulence/oscillator phases modulo `2*pi` via `floor((ph + pi) / (2*pi))` every tick so `sin`/`cos` stay at full binary16 precision indefinitely across arbitrarily long runs.
  - **ANE `ios18` `one_minus(real_div)` Avoidance:** All exponential blends use `alpha = clip((r * dt) / (1 + r * dt), 0, 1)` directly and all radial falloffs use `real_div(relu(sub(R, d)), R)` without chaining `real_div` into `one_minus`.
  - **Curiosity vs. Habitat Orbit & FP16 ULP:** Curious creatures (`ch14 > 0.1`) inside `[0.45 * flee_radius, 1.35 * flee_radius]` blend desired velocity directly toward the player (`0.65 * guild_speed`) while suppressing inner orbit drift (`orbKeep` & `radIn`), overcoming both orbit centrifugal acceleration and FP16 spatial ULP thresholds at mid-range world coordinates (`32–64 m`), while still backing smoothly away inside `0.45 * flee_radius`.
  - **Zero-Teleport Bounded Kinematics:** Acceleration is magnitude-clamped to `max_accel`, velocity is clamped to `guild_speed * (1 + 0.85 * flee_u * min(pl_pow, 1.5))`, horizontal position stays within `1.25 * home_radius`, and vertical position stays strictly inside each guild's altitude band.
  - **FP16 Radial & Offset Overflow Guards:** In `weather_sim_3d`, vortex radial coordinates `(rx0, rz0)` and `vRad` are normalized by `invRScale = 1 / max(domainHalfXZ / 32, 1)` (with consistently scaled `rSafeN = 0.25 * invRScale` and normal-range `r2EpsN = max(0.0005 * invRScale^2, 0.0001)`), keeping `r2N <= 2048` (`32x` below FP16 max `65504`) across the full `domain_half_xz <= 256` range while preserving exact core accuracy and avoiding `+inf / +inf = NaN`. In `ecosystem_boids_3d`, player relative offsets `(pdx, pdy, pdz)` clamp to `±128` (`pdx^2 + pdy^2 + pdz^2 <= 49152 < 65504`, well beyond `curMaxR <= 86.4`) and habitat relative offsets `(hx, hz, dx1, dz1)` clamp to `±160` (`hx^2 + hz^2 <= 51200 < 65504`, matching `1.25 * hr_hi = 160`).
- **Milestone M9 Verification Evidence (Live Apple Silicon Dual-ANE, 32 Cores):**
  - Strict standalone header checks (`-std=c11` and `-std=c++17`, `-Wall -Wextra -Wpedantic -Werror`): PASS.
  - All `19 / 19` live-ANE verification suites (`verify-weather-ecosystem`, `verify-code-tester` `62/62` gates + `1` info check, `verify-character-combat`, `verify-sdk`, `verify-zero-cpu`, `verify-foliage`, `verify`, `verify-full`, `verify-gameplay`, `verify-obb`, `verify-trimesh`, `verify-particles`, `verify-flagship`, `verify-battlefield`, `verify-precision-broadphase`, `verify-real-world-cores`, `verify-wet-hair-audio`, `verify-moonshots`), plus `make app` and ASan+UBSan (`verify_weather_ecosystem`): **100% PASS, 0 failures, `0` steady-state CPU state locks**.
  - Measured 640-tick ANE dispatch latency (`16×32 = 512` batched slots): `weather_sim_3d = 128.5–134.4 µs/dispatch`, `ecosystem_boids_3d = 128.1–134.3 µs/dispatch` (`137.6 / 137.9 µs` under ASan+UBSan; well under `500 µs`).
