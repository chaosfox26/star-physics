# Star Physics v10 — Direct-to-Silicon Dual-NPU Physics SDK & Simulator for macOS

**Zero Core ML. Zero Metal compute shaders. Zero CPU physics fallback.**

`Star Physics` compiles **32 distinct physics solvers** from raw **MIL 1.3** directly to Apple Silicon's Dual Neural Engine via `AppleNeuralEngine.framework` (`_ANEInMemoryModel`), packaged both as a drop-in pure-C11 static library (`include/star_physics.h` + `build/libstarphysics.a`) and a lazy-loaded Retina 3D Metal showcase app (`/Applications/ANEPhysics.app`). State is shared **zero-copy** via page-aligned `IOSurface` → `MTLBuffer` (`newBufferWithBytesNoCopy:`) with **true zero-CPU-roundtrip hardware sync** (`MTLSharedEvent` / `IOSurfaceSharedEvent`).

## All 32 Direct-ANE Solvers (Hardware-Verified on Dual-ANE Apple Silicon)

| # | Physics Domain | Scale & Capabilities | Measured ANE Speed |
|---|---|---|---|
| 1 | **Mass-Conserving 2.5D Sand, Mud & Oobleck Continuum** | **`128×128×12` × 4 fused antisymmetric edge-flux substeps** — `34°` wet/dry avalanching, conservative footprint craters + raised berms, non-Newtonian shear-thickening Oobleck (`3.9×` jamming), **`0.0006%` mass drift** over `1,000` FP16 steps | **`219–251 µs/dispatch`** |
| 2 | **Unified `L_mat+` Material Constitutive Fracture** | **Glass, Concrete, Wood & Heated Steel in ONE zero-recompile kernel** — brittle glass shatter, `8×` concrete compression/tension asymmetry, thermal fire softening, and permanent plastic steel bending (`L_mat` mutation) | **`80.0 µs/step`** (`12,500` steps/s) |
| 3 | **Auto-Sleeping 2.5D Peridynamic Shatter Shell** | **`64×64×10` × 6 fused 8-neighbor bond-severing wave substeps** — branching spiderweb glass fracture & concrete spalling with intact far-field margins | **`140.5 µs/dispatch`** |
| 4 | **3D Volumetric D3Q15 Parting Fog + Thermal Buoyancy + Schlieren** | **`64×64×8` (`32,768` 3D voxels)** perturbation LBM — moving actors physically part 3D fog (`0.000` wake vs `0.900` ambient), real 3D thermal buoyancy across Z-slices, live zero-copy Sobel `|∇T|` Schlieren heat-haze tail | **`321.0 µs/step`** (`3,115` steps/s) |
| 5 | **3D Compressible Euler Shockwave + Wall Reflection + Schlieren** | **`64×64×8` (`32,768` voxels) × 4 nonlinear compressible substeps** — supersonic shock fronts, rigid wall reflection (`0.0000` leak behind walls), live zero-copy Sobel `|∇p|` Schlieren optical refraction tail | **`295.7 µs/dispatch`** · All 4 M3 Cores Dual-ANE = **`1.03 ms` (`970 FPS`, `0` CPU locks)** |
| 6 | **Double-FP16 Scaled-Residual Hard XPBD Stacker** | **21-bit effective precision (`p_hi + p_lo × 2^-8` with exact `floor` carry)** — `10`-story `100:1` mass-ratio stack (`100 kg` on `9 × 1 kg`) holds to **`0.183 mm`** (`0.0000 m/s` jitter) over `2,000` steps where raw FP16 freezes | **`159.7 µs/step`** (`6,260` steps/s) |
| 7 | **100%-NPU 36-Stage Morton Bitonic Broadphase + `O(N·32)` Narrowphase** | **256 3D bodies** sorted branchlessly in 3D Z-order Morton curve (`0/256` inversions) + windowed `±16` narrowphase collisions across `32 m` open world with **`0` CPU migrations & `0` CPU locks** | **`143.5 µs/step`** (`6,968` full sorts + collisions/s) · Dual-ANE w/ Double-FP16 = **`190.6 µs` (`5,246 FPS`)** |
| 8 | **Hard Iterative XPBD + Live Breakable Joints** | **6 fused XPBD iterations** + live runtime breakable `L_mat` `[1, N, 1, N]` in `IOSurface` (`0 µs` recompile) — intact multi-story steel skyscrapers that snap girders and collapse dynamically | **`98.2–178 µs/step`** (`8,400+` steps/s) · Dual-ANE w/ 1M Debris = **`1.38 ms` (`726 FPS`)** |
| 9 | **Mach-2 Swept Anti-Tunneling CCD** | **64–256 high-velocity projectiles (`680 m/s`)** swept continuously via analytical slab TOI against thin `10 cm` walls (`0%` tunneling) | **`381–464 µs/batch`** |
| 10 | **Zero-Recompile Dynamic Streamable TriMesh** | **Runtime-editable 3D triangle mesh** stored live in `IOSurface` (`ch8..16`) — breach walls, open craters, or stream level geometry in `<1 µs` with **zero ANE recompilation** | **`133.7–161 µs/step`** (`7,480` steps/s) |
| 11 | **Massive Colliding 3D Particles (Dual-ANE Streamed)** | **1.05M – 8.39M live 3D particles** (`[B, 6, 512, 512]`, real 3D sphere obstacle collisions + arena + vortex + `MTLSharedEvent`) | **2.1M × 2 substeps in `2.66 ms`** (**`1.58B`** colliding updates/s, `376 FPS`!) · **1M × 4 substeps in `5.34 ms`** (`24 MB`) |
| 12 | **3D 4-Wheel Suspension Vehicles** | **64 simultaneous 3D vehicles** (`[1, 20, 1, N]`, quaternion chassis, 4 spring-damper wheels, ramp launch, steering/drift torque, vehicle collisions) | **`108–117 µs/step`** (`8,560` steps/s) |
| 13 | **Arbitrary Joint & Constraint Solver** | **Up to 256 bodies** with arbitrary user-defined joint matrix (`W_stiff, W_rest, W_damp`: bridges, chains, pendulums, hinges, pins + collisions) | **`108–113 µs/step`** (`8,880` steps/s) |
| 14 | **Batched 3D Shape Sweeps & Trigger Overlaps** | **256 simultaneous 3D sphere sweeps** (exact Minkowski distance) + **256 blast-radius / trigger-zone overlap counts** | **`208.8 µs/batch`** |
| 15 | **Neural SDF Curved Terrain World** | **Embedded `3 → 32 → 32 → 4` MLP** (`1×1` ANE convs + `sin`) colliding **512 3D rigid bodies** against smooth curved canyons + `N×N` pairs | **`243.7 µs/step`** (`4,103` steps/s) |
| 16 | **Open-World Spatial-Tile Broadphase + Sleeping** | **4,096 (`16×256`) – 8,192 (`32×256`) active 3D bodies** + energy sleeping + dynamic cross-tile body migration (`SPTiledWorld`) | **`534 µs`** (`4,096`) · **`1.05 ms`** (`8,192`) |
| 17 | **3D Oriented Boxes (OBBs) + Quaternion Torque** | **64–128 3D OBBs** (`[1, 17, 1, N]`, 8-corner local-frame SAT, symmetric Newton-3rd-law forces + `r × F` torque + flat stacking & dominoes) | **`189.8 µs`** (`64`) · **`410 µs`** (`128`) |
| 18 | **Watertight 3D Möller–Trumbore Ray-vs-TriMesh** | **256 simultaneous 3D rays × 3D triangle mesh** (exact distance, open-doorway pass-through, hit point, exact triangle normal) | **`182.5–192.7 µs/batch`** |
| 19 | **3D Capsule Character + Triangle-Mesh Level** | **128 3D capsules/orbs × real 3D triangle mesh** (`[1, 10, 1, N]`, climbs 30° ramps, stops cleanly on solid walls, slope grounding sensor) | **`117.5 µs/step`** (`8,510` steps/s) |
| 20 | **3D Gameplay Physics World** | **256 3D bodies** (`[1, 10, 1, 256]`, 0-bit deterministic, platform grounding sensor, ANE impact damage, 10 km floating origin) | **`121.8 µs/step`** (`0` diff bits) |
| 21 | **3D Raycast & AI LOS Batch** | **256 simultaneous 3D ray-sphere casts** with exact cover occlusion | **`190.8 µs/batch`** (`210 µs` Dual-ANE tick) |
| 22 | **3D Destructible City Rigid Bodies** | **1,024 3D bodies** (`1,048,576` 3D pairs/step), variable mass/size, static piers, friction | **`551.7 µs/step`** (`1,813` steps/s) |
| 23 | **3D Independent Multi-Strand Hair** | **512 strands × 32 segments** (`16,384` nodes, 8 fused substeps, vertical `5×1` conv) | **`110–139 µs`** (`0.000000` neighbor leak) |
| 24 | **3D Articulated Ragdoll Swarm** | **32 ragdolls × 8 joints** (`256` jointed + colliding 3D bodies + bone matrices) | **`174 µs/step`** (`5,740` steps/s) |
| 25 | **3D Newtonian N-Body Gravity** | **512 gravitating stars/black holes** (`262,144` exact `1/r²` pairs via `pow(-1.5)`) | **`181 µs/step`** (`5,520` steps/s) |
| 26 | **2D Navier-Stokes Fluid & RGB Smoke** | **256×256×6** (`vx, vy, p, RGB`, 4 fused advection + Jacobi pressure projection steps) | **`322 µs/dispatch`** |
| 27 | **3D Volumetric Soft-Body Jelly** | **32×8×8 = 2,048 3D nodes** (26-neighbor 3D springs, 8 fused substeps + floor squash) | **`103.8 µs/dispatch`** |
| 28 | **3D Elastic Cloth** | **64×64 = 4,096 vertices** (~24,000 springs, 8 fused substeps + pins) | **`102–127 µs/dispatch`** |
| 29 | **2D Wave Optics + Solid Obstacles** | **256×256**, 9-point isotropic Laplacian, 8 fused substeps | **`175–179 µs/dispatch`** |
| 30 | **Destructible Blast / Fracture / Fire** | **256×256×6**, branchless `ReLU` fracture + shockwaves + rising smoke (6 substeps) | **`287–315 µs/dispatch`** |
| 31 | **2D Shrapnel Rigid Bodies** | **256 2D colliding debris chunks** (`65,536` pairs/step) | **`108–131 µs/step`** |
| 32 | **65k–262k Compact Particle Vortex** | **65k–262k particles** (`512×512×6`, 4 fused substeps, 100% ANE SRAM-resident) | **`240–501 µs`** (`2.09B` updates/s) |

## C11 Static Library (`libstarphysics.a`)

Drop `include/star_physics.h` and `build/libstarphysics.a` into any C, C++, Swift, or Rust macOS project — no Objective-C or private Apple headers required by callers:

```bash
make lib                # Build compact build/libstarphysics.a
make verify-sdk         # Compile & run pure-C11 SDK proof (cross-tile migration, 2.1M particles, v10 solvers)
```

## Build, Verify & Run

```bash
make verify             # Core 8-part fail-closed & Dual-ANE verification suite
make verify-full        # 1,024-body City, N-Body, Fluid, Soft-Body, Ragdolls & 262k/Hair suite
make verify-gameplay    # 0-bit determinism, platform grounding, ANE damage & ray occlusion
make verify-obb         # 3D OBB tipping torque, 3-brick flat stack & 5-domino chain topple
make verify-trimesh     # Möller–Trumbore ray-triangle, 30° ramp capsule climb & 4,096 tiled bodies
make verify-particles   # 1M, 2.1M, 4.2M & 8.4M colliding 3D particle Dual-ANE benchmark
make verify-flagship    # Arbitrary joints, 64 3D vehicles, 256 sweeps/overlaps, Neural SDF & 8,192 tiled
make verify-battlefield # Hard breakable XPBD collapse, Mach-2 CCD, live dynamic TriMesh & Dual-ANE 1M debris
make verify-zero-cpu    # Persistent ANE cache, modular SPWorldBus, 0-CPU-lock async HW chaining & aligned Neural SDF
make verify-precision-broadphase # Double-FP16 10-story 100:1 stack (<0.2mm drift) + 100%-NPU 36-stage Bitonic Broadphase
make verify-real-world-cores     # Conserved sand/Oobleck, L_mat+ fracture, 2.5D Peridynamics, 3D fog/shockwave + Schlieren
make bench-offload      # Zero-copy, MTLSharedEvent HW sync, GPU-offload & gameplay-latency benchmarks
make install            # Build compressed lazy-loaded ANEPhysics.app (17 live tabs) -> /Applications/
```

## Documentation

- [DEVELOPMENT.md](DEVELOPMENT.md) — Engineering notes, tensor layouts, MIL 1.3 solver math, and all relocated source code comments.
- [CREDITS.md](CREDITS.md) — Dedicated file for authorship, contributor credits, and acknowledgments (kept strictly out of source code).

> **Note:** Direct `_ANEInMemoryModel` access uses Apple's private `AppleNeuralEngine.framework`. It requires no disabled macOS security settings or special entitlements locally, but is strictly for local research, custom builds, and prototyping—not Mac App Store distribution.
