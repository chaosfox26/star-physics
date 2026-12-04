# Star Physics v10 — Direct-to-Silicon Dual-NPU Physics SDK & Simulator for macOS

**Zero Core ML. Zero Metal compute shaders. Zero CPU physics fallback.**

`Star Physics` compiles **51 distinct MIL 1.3 physics compilers** across **48 hardware-verified domains** (`20` public types, `104` C11 `sp_*` APIs, `48` `sp_create_*` constructors) directly to Apple Silicon's Dual Neural Engine via `AppleNeuralEngine.framework` (`_ANEInMemoryModel`), packaged both as a drop-in pure-C11 static library (`include/star_physics.h` + `build/libstarphysics.a`) and a lazy-loaded Retina 3D Metal showcase app (`/Applications/ANEPhysics.app`). State is shared **zero-copy** via page-aligned `IOSurface` → `MTLBuffer` / `MTLTexture` (`newBufferWithBytesNoCopy:` + `sp_get_plane_layout()`) with **true zero-CPU-roundtrip hardware sync** (`MTLSharedEvent` / `IOSurfaceSharedEvent`) and direct **NPU-to-NPU `b_aux` → `c_ext` kernel linking** (`sp_link_kernels()`).

## 🌌 Starmap Quest — Interactive API & Code GPS

> *And so you don't get lost, we created **[Starmap Quest](docs/index.html)** — an interactive, turn-by-turn galactic code GPS covering all 20 public types, 104 C11 `sp_*` APIs, 51 MIL 1.3 compilers, 17 showcase modes, 28 Metal shaders, and 19 live silicon test suites (kept mechanically in zero-drift sync via `make sync-starmap` / `make check-maps`).*

- **Online (GitHub Pages):** Enable **Settings → Pages → Deploy from `main` / `/docs`** to run Starmap Quest directly in any browser with live repository code browsing, street-sign routing, optional GPS voice guidance, printable directions, and shareable `#route=<symbol>` *"Let Me Starmap That For You"* guided tours.
- **Offline (Zero Dependencies):** Open [`docs/index.html`](docs/index.html) directly in your browser (click **Attach Local Repo** to inspect every full source file offline with zero server and zero internet).

<details>
<summary><strong>🗺️ Quick-Jump Code GPS (Expand directly on GitHub — zero download)</strong></summary>

- **🛣️ Interstate C11 (Public SDK Ave):** [`include/star_physics.h`](include/star_physics.h) · Full caller contract in [`API_MAP.md`](API_MAP.md)
- **↗️ Exit 1 — World Bus & Facade Pkwy:** [`engine/star_physics.mm`](engine/star_physics.mm) (`SPTiledWorld`, `SPParticleStream`, zero-alloc N-lane `SPWorldBus`, `sp_link_kernels`)
- **⚙️ Exit 2 — MIL 1.3 Solver District (51 Compilers):** [`physics_mil_common.h`](engine/physics_mil_common.h) · [`classic`](engine/physics_mil_classic.mm) · [`geometry`](engine/physics_mil_geometry.mm) · [`continuum`](engine/physics_mil_continuum.mm) · [`wet_audio`](engine/physics_mil_wet_audio.mm) · [`moonshots`](engine/physics_mil_moonshots.mm) · [`character_combat`](engine/physics_mil_character_combat.mm) · [`weather_ecosystem`](engine/physics_mil_weather_ecosystem.mm)
- **⚡ Express Tunnel — Direct-ANE Silicon Bridge:** [`engine/ane_direct.h`](engine/ane_direct.h) · [`engine/ane_direct.mm`](engine/ane_direct.mm) (`ANEBackendOps` vtable, `h16+` floor, FW-to-FW fence probe, `c_ext`/`b_aux` linking)
- **🎨 Scenic Overlook — Retina Metal Showcase (0 Compute Shaders):** [`app/ANEPhysicsApp.mm`](app/ANEPhysicsApp.mm) · [`app/ANEPhysicsShaders.h`](app/ANEPhysicsShaders.h)
- **🏁 Silicon Proving Grounds (19 Verification Suites):** [`Makefile`](Makefile) · [`tests/verify_code_tester.mm`](tests/verify_code_tester.mm) · [`tests/verify_weather_ecosystem.c`](tests/verify_weather_ecosystem.c) · [`tests/verify_character_combat.c`](tests/verify_character_combat.c) · [`tests/verify_foliage_pond_coupling.mm`](tests/verify_foliage_pond_coupling.mm) · [`tests/verify_c_sdk.c`](tests/verify_c_sdk.c)

</details>

## All 48 Direct-ANE Physics Domains (51 MIL 1.3 Compilers — Hardware-Verified on Dual-ANE Apple Silicon)

| # | Physics Domain | Scale & Capabilities | Measured ANE Speed |
|---|---|---|---|
| 1 | **Neural/Chebyshev 4-Level Multigrid V-Cycle (`T3`)** | **`128×128` Poisson (`128→64→32→16→32→64→128` + 4 analytical polish)** — matches **`600`** plain Jacobi iterations in 1 pass (**`14.94–16.74×` speedup**), zero blow-up on unseen `10×` shockwaves | **`159–187 µs/pass`** |
| 2 | **QTT Compressed `128³` 3D PDE + Newton-Schulz (`T4`)** | **`128×128×128` (`2,097,152` voxels) in `20.0 KB` (`204.8×` compression!)** — 8 fused 3D diffusion substeps + 6 pure-`matmul` Newton-Schulz polar orthogonalization passes (`||QQ^T-I|| = 0.0008`, **`1.717%`** 3D L2 error, `0` SVD) | **`127–155 µs/dispatch`** |
| 3 | **`1×1` Deep Koopman Turbulence + Port-Hamiltonian Coupler (`T5`)** | **128 coupled solid↔fluid↔turbulence ports** — strictly passive `J=-J^T` Strang-Verlet + kinetic-norm guard (`+0.10%` max gain) & `||K||_2 = 0.992` Koopman turbulence (`0` blow-ups over **`10,000`** violent blast frames) | **`88.4 µs/dispatch`** (`44.2 µs/step`) |
| 4 | **Dual-ANE Parareal Time-Parallel Integrator (`T6a`)** | **Coarse `G` (ANE #0) ‖ Batched `K=4` Fine `F` (ANE #1)** — evaluates 4 time intervals simultaneously in 1 ANE dispatch (`0.699%` L2 error vs 32 sequential fine steps) | **`140.5 µs/batch`** |
| 5 | **Direct-ANE Multi-Bounce Radiative GI (`T6b`)** | **`64×64×8` × 8 zero-self-trap photon bounces** — colored light wraps around opaque walls (`0.0000` wall leak) inside an autonomous 3-frame Dual-ANE `MTLSharedEvent` ring | **`143.8 µs/dispatch`** · 4 Milestone-5 Cores Dual-ANE = **`0.50 ms` (`1,996 FPS`, `0` CPU locks)** |
| 6 | **Wet-Body Surface Film, Runoff, Dripping & Slippery Friction** | **`64×64×8` × 4 fused UV-atlas substeps** — gravity sheet runoff along body normals, surface-tension overhang dripping, thermal skin evaporation (`cold 119.1` vs `hot 75.7`), live slippery friction drop (`mu: 0.85 → 0.14`) | **`124–187 µs/dispatch`** |
| 7 | **Capillary Wet Cloth (Upward Wicking, Weight Sag & Body-Cling)** | **`64×64×10` × 6 fused substeps** — upward capillary wicking against gravity (`y=54→44`), `3.14×` soaked wet weight sag, wet body-cling adhesion (`0.321` vs `2.963`), and saturation drip flux | **`103–154 µs/dispatch`** |
| 8 | **100%-NPU Self-Colliding & Wet-Clumping 3D Hair** | **`16×256 = 4,096` nodes (`±6` systolic conv neighbor window × 4 substeps, `0` GPU compute shaders)** — dry self-collision repulsion (`0.020 m → 0.337 m`), wet capillary clumping (`0.132 m` vs `0.180 m`), centrifugal whip water shake-off (`shed=0.841`) | **`255.2 µs/dispatch`** |
| 9 | **Zero-Recompile 2.5D Acoustic Wave Diffraction + Live Wall Breach** | **`128×128×6` × 8 fused isotropic wave substeps** — true sound bending around corners (`0.0000` solid-wall leak) and live `<1 µs` wall-breach sound flooding (**`60.75×` louder**) | **`158.6 µs/dispatch`** · All 4 Milestone-4 Cores Dual-ANE = **`0.48 ms` (`2,078 FPS`, `0` CPU locks)** |
| 10 | **Mass-Conserving 2.5D Sand, Mud & Oobleck Continuum** | **`128×128×12` × 4 fused antisymmetric edge-flux substeps** — `34°` wet/dry avalanching, conservative footprint craters + raised berms, non-Newtonian shear-thickening Oobleck (`3.9×` jamming), **`0.0006%` mass drift** over `1,000` FP16 steps | **`219–251 µs/dispatch`** |
| 11 | **Unified `L_mat+` Material Constitutive Fracture** | **Glass, Concrete, Wood & Heated Steel in ONE zero-recompile kernel** — brittle glass shatter, `8×` concrete compression/tension asymmetry, thermal fire softening, and permanent plastic steel bending (`L_mat` mutation) | **`80.0 µs/step`** (`12,500` steps/s) |
| 12 | **Auto-Sleeping 2.5D Peridynamic Shatter Shell** | **`64×64×10` × 6 fused 8-neighbor bond-severing wave substeps** — branching spiderweb glass fracture & concrete spalling with intact far-field margins | **`140.5 µs/dispatch`** |
| 13 | **3D Volumetric D3Q15 Parting Fog + Thermal Buoyancy + Schlieren** | **`64×64×8` (`32,768` 3D voxels)** perturbation LBM — moving actors physically part 3D fog (`0.000` wake vs `0.900` ambient), real 3D thermal buoyancy across Z-slices, autonomous `z=0` floor emitter + ambient horizontal breeze (`throttle`/`steer`), live zero-copy Sobel `|∇T|` Schlieren heat-haze tail | **`321.0 µs/step`** (`3,115` steps/s) |
| 14 | **3D Compressible Euler Shockwave + Wall Reflection + Schlieren** | **`64×64×8` (`32,768` voxels) × 4 nonlinear compressible substeps** — supersonic shock fronts, rigid wall reflection (`0.0000` leak behind walls), live zero-copy Sobel `|∇p|` Schlieren optical refraction tail | **`295.7 µs/dispatch`** · All 4 Milestone-3 Cores Dual-ANE = **`1.03 ms` (`970 FPS`, `0` CPU locks)** |
| 15 | **Double-FP16 Scaled-Residual Hard XPBD Stacker** | **21-bit effective precision (`p_hi + p_lo × 2^-8` with exact `floor` carry)** — `10`-story `100:1` mass-ratio stack (`100 kg` on `9 × 1 kg`) holds to **`0.183 mm`** (`0.0000 m/s` jitter) over `2,000` steps where raw FP16 freezes | **`159.7 µs/step`** (`6,260` steps/s) |
| 16 | **100%-NPU 36-Stage Morton Bitonic Broadphase + `O(N·32)` Narrowphase** | **256 3D bodies** sorted branchlessly in 2D `(x, z)` Z-order Morton curve (`0/256` inversions) + windowed `±16` narrowphase collisions across `32 m` open world with **`0` CPU migrations & `0` CPU locks** | **`143.5 µs/step`** (`6,968` full sorts + collisions/s) · Dual-ANE w/ Double-FP16 = **`190.6 µs` (`5,246 FPS`)** |
| 17 | **Hard Iterative XPBD + Live Breakable Joints** | **6 fused XPBD iterations** + live runtime breakable `L_mat` `[1, N, 1, N]` in `IOSurface` (`0 µs` recompile) — intact multi-story steel skyscrapers that snap girders and collapse dynamically | **`98.2–178 µs/step`** (`8,400+` steps/s) · Dual-ANE w/ 1M Debris = **`1.38 ms` (`726 FPS`)** |
| 18 | **Mach-2 Swept Anti-Tunneling CCD** | **64–256 high-velocity projectiles (`680 m/s`)** swept continuously via analytical slab TOI against thin `10 cm` walls (`0%` tunneling) | **`381–464 µs/batch`** |
| 19 | **Zero-Recompile Dynamic Streamable TriMesh** | **Runtime-editable 3D triangle mesh** stored live in `IOSurface` (`ch8..16`) — breach walls, open craters, or stream level geometry in `<1 µs` with **zero ANE recompilation** | **`133.7–161 µs/step`** (`7,480` steps/s) |
| 20 | **Massive Colliding 3D Particles (Dual-ANE Streamed)** | **1.05M – 8.39M live 3D particles** (`[B, 6, 512, 512]`, real 3D sphere obstacle collisions + arena + vortex + `MTLSharedEvent`) | **2.1M × 2 substeps in `2.66 ms`** (**`1.58B`** colliding updates/s, `376 FPS`!) · **1M × 4 substeps in `5.34 ms`** (`24 MB`) |
| 21 | **3D 4-Wheel Suspension Vehicles** | **64 simultaneous 3D vehicles** (`[1, 20, 1, N]`, quaternion chassis, 4 spring-damper wheels, ramp launch, steering/drift torque, vehicle collisions) | **`108–117 µs/step`** (`8,560` steps/s) |
| 22 | **Arbitrary Joint & Constraint Solver** | **Up to 256 bodies** with arbitrary user-defined joint matrix (`W_stiff, W_rest, W_damp`: bridges, chains, pendulums, hinges, pins + collisions) | **`108–113 µs/step`** (`8,880` steps/s) |
| 23 | **Batched 3D Shape Sweeps & Trigger Overlaps** | **256 simultaneous 3D sphere sweeps** (exact Minkowski distance) + **256 blast-radius / trigger-zone overlap counts** | **`208.8 µs/batch`** |
| 24 | **Neural SDF Curved Terrain World** | **Embedded `3 → 32 → 32 → 4` MLP** (`1×1` ANE convs + `sin`) colliding **512 3D rigid bodies** against smooth curved canyons + `N×N` pairs | **`243.7 µs/step`** (`4,103` steps/s) |
| 25 | **Open-World Spatial-Tile Broadphase + Sleeping** | **4,096 (`16×256`) – 8,192 (`32×256`) active 3D bodies** + energy sleeping + dynamic cross-tile body migration (`SPTiledWorld`) | **`534 µs`** (`4,096`) · **`1.05 ms`** (`8,192`) |
| 26 | **3D Oriented Boxes (OBBs) + Quaternion Torque** | **64–128 3D OBBs** (`[1, 17, 1, N]`, 8-corner local-frame SAT, symmetric Newton-3rd-law forces + `r × F` torque + flat stacking & dominoes) | **`189.8 µs`** (`64`) · **`410 µs`** (`128`) |
| 27 | **Watertight 3D Möller–Trumbore Ray-vs-TriMesh** | **256 simultaneous 3D rays × 3D triangle mesh** (exact distance, open-doorway pass-through, hit point, exact triangle normal) | **`182.5–192.7 µs/batch`** |
| 28 | **3D Capsule Character + Triangle-Mesh Level** | **128 3D capsules/orbs × real 3D triangle mesh** (`[1, 10, 1, N]`, climbs 30° ramps, stops cleanly on solid walls, slope grounding sensor) | **`117.5 µs/step`** (`8,510` steps/s) |
| 29 | **3D Gameplay Physics World** | **256 3D bodies** (`[1, 10, 1, 256]`, 0-bit deterministic, platform grounding sensor, ANE impact damage, 10 km floating origin) | **`121.8 µs/step`** (`0` diff bits) |
| 30 | **3D Raycast & AI LOS Batch** | **256 simultaneous 3D ray-sphere casts** with exact cover occlusion | **`190.8 µs/batch`** (`210 µs` Dual-ANE tick) |
| 31 | **3D Destructible City Rigid Bodies** | **1,024 3D bodies** (`1,048,576` 3D pairs/step), variable mass/size, static piers, friction | **`551.7 µs/step`** (`1,813` steps/s) |
| 32 | **3D Independent Multi-Strand Hair** | **512 strands × 32 segments** (`16,384` nodes, 8 fused substeps, vertical `5×1` conv) | **`110–139 µs`** (`0.000000` neighbor leak) |
| 33 | **3D Articulated Ragdoll Swarm** | **32 ragdolls × 8 joints** (`256` jointed + colliding 3D bodies + bone matrices) | **`174 µs/step`** (`5,740` steps/s) |
| 34 | **3D Newtonian N-Body Gravity** | **512 gravitating stars/black holes** (`262,144` exact `1/r²` pairs via `pow(-1.5)`) | **`181 µs/step`** (`5,520` steps/s) |
| 35 | **2D Navier-Stokes Fluid & RGB Smoke** | **256×256×6** (`vx, vy, p, RGB`, 4 fused advection + Jacobi pressure projection steps) | **`322 µs/dispatch`** |
| 36 | **3D Volumetric Soft-Body Jelly** | **32×8×8 = 2,048 3D nodes** (26-neighbor 3D springs, 8 fused substeps + floor squash) | **`103.8 µs/dispatch`** |
| 37 | **3D Elastic Cloth** | **64×64 = 4,096 vertices** (~24,000 springs, 8 fused substeps + pins) | **`102–127 µs/dispatch`** |
| 38 | **2D Wave Optics + Solid Obstacles** | **256×256**, 9-point isotropic Laplacian, 8 fused substeps | **`175–179 µs/dispatch`** |
| 39 | **Destructible Blast / Fracture / Fire** | **256×256×6**, branchless `ReLU` fracture + shockwaves + rising smoke (6 substeps) | **`287–315 µs/dispatch`** |
| 40 | **2D Shrapnel Rigid Bodies** | **256 2D colliding debris chunks** (`65,536` pairs/step) | **`108–131 µs/step`** |
| 41 | **65k–262k Compact Particle Vortex** | **65k–262k particles** (`512×512×6`, 4 fused substeps, 100% ANE SRAM-resident) | **`240–501 µs`** (`2.09B` updates/s) |
| 42 | **Command-Driven 2D Wave Optics + On-ANE Normals** | **`128×128×5` (`u_cur, u_prev, mask, dh_dx, dh_dz`)** — live `b_cmd` dual-impulse splashes/wakes + fused 9-point substeps + Sobel surface slopes (`0` CPU locks, zero-copy `MTLTexture` planes) | **Real-time (`0` CPU locks)** |
| 43 | **Calm Absorbing 2D Pond Wave + 8-Slot NPU-to-NPU Ripple Coupling** | **`256×256×5` + `b_cmd[32]` + `c_ext[32]` (`sp_create_pond_wave_2d`)** — absorbing pond boundary, 8 direct NPU-to-NPU touchdown ripples from `c_ext` (`sp_link_kernels`), 2 wakes from `b_cmd`, and non-feedback capillary breeze shimmer | **Hardware-verified (`0` CPU locks)** |
| 44 | **Zero-Bounce Aerodynamic 3D Foliage Drift + 8-Bank Water-Touch Extractor** | **`[1, 8, H, W]` + `b_cmd[32]` → `(a_out, b_aux[32])` (`sp_create_foliage_drift_3d`)** — canopy spawns, aerodynamic flutter/wind gusts, dry-leaf lift vs. wet-petal floating, under-bridge clearance, and 8-bank direct NPU-to-NPU ripple extraction | **Hardware-verified (`0` CPU locks)** |
| 45 | **Batched 3D Character Locomotion, Slope, Jump, Dodge/Lunge & Water Physics** | **`[1, 24, H, W]` + `b_cmd[32]` + `c_ext[4·H·W]` (`sp_create_character_motion_3d`, up to `2,048` actors)** — continuous 360° normalized steering (`0` diagonal boost), bounded accel/braking inertia, slope projection & steep-slope slide, jump/double-jump gravity, sprint scaling, dodge-roll & lunge burst decay, air control, water drag, and direct NPU-to-NPU combat/hitstop coupling | **`136–166 µs/dispatch`** (`512` actors, `0` CPU locks) |
| 46 | **Batched 3D Combat Impacts, Launch, Pull, Parry, Shockwave, Ribbon & Hitstop** | **`[1, 24, H, W]` + `b_cmd[32]` → `(a_out, b_aux[4·H·W])` (`sp_create_combat_dynamics_3d`, up to `2,048` actors)** — knockback stumble decay, collision-safe pull clamping, upward+backward ballistic launch with ground-contact landing & recovery, parry-deflect recoil, radial shockwave falloff, unconditionally stable Backward-Euler weapon/ribbon inertia, and exact-resume hitstop time-dilation | **`137–147 µs/dispatch`** (`512` actors, `0` CPU locks) |
| 47 | **3D Regional Weather Particles & Persistent Environmental Surface States** | **`[1, 16, H, W]` + `b_cmd[32]` → `(a_out, b_aux[4·H·W])` (`sp_create_weather_sim_3d`, up to `2,048` slots)** — 7 precipitation modes (`clear/rain/storm/snow/hail/blizzard/tornado`), bouncing hailstones, tornado vortex swirl & updraft, wind & gust turbulence, player-centered wraparound, persistent `wetness/snow_accum/drought/storm_charge` exported in `b_aux`, smooth blending & exact pause freeze | **`128–138 µs/dispatch`** (`512` slots, `0` CPU locks) |
| 48 | **Multi-Species 4-Guild 3D Living Wildlife Ecosystem Boids** | **`[1, 16, H, W]` + `b_cmd[32]` + `c_ext[4·H·W]` (`sp_create_ecosystem_boids_3d`, up to `2,048` creatures)** — aerial, aquatic, insect & terrestrial guilds with habitat tether/orbit & vertical altitude bands, diurnal/nocturnal rest curve, weather shelter seeking (via `b_cmd` or `sp_link_kernels` from `weather_sim_3d`), smooth player flee/curiosity scatter, unit headings & phase oscillator | **`128–138 µs/dispatch`** (`512` creatures, `0` CPU locks) |

## Companion Add-on: Star Physics FX

To keep **Star Physics** strictly focused on pure physical simulation, optional Direct-ANE graphics, lighting, atmospheric rendering, and post-processing filters are packaged separately in the companion add-on library **Star Physics FX** (`include/star_physics_fx.h` + `libstarphysics_fx.a`). It shares the exact same Direct-ANE `IOSurface` → `MTLTexture` zero-copy and `MTLSharedEvent` hardware-fence architecture — providing all 8 ANE-offloaded rendering plugins (`sky_clouds_2d`, `shadow_moments_2d`, `pcss_moments_2d`, `caustics_2d`, `ssao_2d`, `ssgi_2d`, `volumetric_shafts_2d`, and `bloom_2d`) — so engines can link **Star Physics** alone for pure physics or link both libraries side-by-side without mixing rendering filters into the physics engine.

## C11 Public SDK (`include/star_physics.h` + `libstarphysics.a`)

Drop `include/star_physics.h` and `build/libstarphysics.a` into any C, C++, Swift, or Rust macOS project — no Objective-C or private Apple headers are required by callers:

```bash
make lib                # Build compact build/libstarphysics.a
make verify-sdk         # Compile & run pure-C11 SDK proof (cross-tile migration, 2.1M particles, v10 solvers)
```

## Public vs. Internal Interface Boundaries

| Layer | Files | Stability & Intended Audience |
|---|---|---|
| **Public C11 SDK (Supported Entry Point)** | `include/star_physics.h`, `build/libstarphysics.a` | Pure C11 opaque handles (`SPKernel`, `SPTiledWorld`, `SPParticleStream`, `SPWorldBus`), `SPRuntimeStatus` diagnostics (`sp_get_runtime_status`), and dynamic N-lane async scheduling (`sp_bus_step_lanes_async_metal`). |
| **Internal ANE Transport Bridge** | `engine/ane_direct.h`, `engine/ane_direct.mm` | Internal only. Isolates all private `AppleNeuralEngine.framework` selectors, upfront capability probing, `ANEBackendOps` vtable dispatch, FW-to-FW fence self-probing, and dynamic IORegistry power-state enumeration into one file. |
| **Internal MIL 1.3 IR Compilers** | `engine/physics_mil_compiler.h`, `engine/physics_mil_common.h`, `engine/physics_mil_*.mm` | Internal only. Emits flat-SSA MIL 1.3 graphs parameterized by `MIL_OPSET` (`ios18`) over FP16 `IOSurface` tensors. |
| **Showcase App** | `app/ANEPhysicsApp.mm`, `app/ANEPhysicsShaders.h` | Reference Retina Metal display client (`0` Metal compute shaders). |

## Hardware, OS & Support Policy

- **Supported Hardware (Forward-Only):** Modern and future Apple Silicon Macs with an active Apple Neural Engine of generation **`h16+`** (`ANE_MIN_GENERATION = 16`), scaling dynamically across `1`, `2`, `4+` concurrent ANE engines via `SPWorldBus` (`sp_bus_lane_capacity` / `sp_bus_step_lanes_async_metal`).
- **Supported OS & Toolchain:** macOS with `AppleNeuralEngine.framework` supporting MIL 1.3 (`ios18` opset), `IOSurface.framework`, `IOKit.framework`, `Foundation.framework`, and Apple Clang (`-std=c++17` / `-std=c11`). Metal (`Metal.framework`) is optional for headless C11 callers and required only for GPU display / `MTLSharedEvent` integration.
- **Unsupported Legacy Hardware Policy:** Legacy Apple Silicon generations (`< h16`), Intel Macs, and non-Apple platforms are intentionally out of scope and have **no official backport support**. `sp_init()` fails closed with an explicit diagnostic readable via `sp_get_runtime_status()` rather than failing partway through graph compilation. Downstream forks that wish to experiment on older silicon can override the single `ANE_MIN_GENERATION` macro in `engine/ane_direct.h` (or via `-DANE_MIN_GENERATION=...`) at their own risk.
- **Distribution Channel:** Direct `AppleNeuralEngine.framework` loading requires no disabled macOS security settings or special entitlements locally, but is **not permitted on the Mac App Store**; distribution is direct/notarized native macOS builds, research, and local prototyping only.

## Stability, Forward Compatibility & Known Limitations

- **Private Framework Risk (Localized to One File):** All private `AppleNeuralEngine.framework` classes and selectors are probed upfront in `ane_init_runtime()` and dispatched through an internal `ANEBackendOps` vtable in `engine/ane_direct.mm`. A macOS major upgrade that renames a private selector fails cleanly with the exact missing class/selector in `SPRuntimeStatus.diagnostic` instead of raising an unhandled Objective-C exception.
- **Hardware Fence Self-Probe & Fallback:** Startup executes a lightweight 1-op MIL 1.3 FW-to-FW `IOSurfaceSharedEvent` probe. If a future OS changes private fence keys (`kANEFDisableIOFencesUseSharedEventsKey` / `kANEFEnableFWToFWSignal`), Star Physics records the diagnostic in `SPRuntimeStatus.fence_diagnostic` and activates an explicit Direct-ANE synchronous-dispatch + shared-event signal fallback (still 100% Direct ANE, zero CPU/GPU physics).
- **FP16 Precision & Range:** Most solvers operate in native ANE FP16 (`±65504`, `~3.9 mm` ULP at `4 m`). Use `sp_create_double_fp16_stack_3d` (adaptive power-of-2 Double-FP16 carry covering up to `±1024 m`) or floating-origin tile shifting (`SPTiledWorld`) for high-precision stacking and large open worlds.
- **New-OS / New-Chip Bring-Up Gate:** Run the full hardware verification suite (`make verify-code-tester` plus domain suites) after any macOS upgrade or chip transition to catch selector changes, fence regressions, or silent MIL compiler constant-folding changes.
- **Verification Scope:** Single-ANE (`num_anes == 1`) scheduling and unsupported legacy-generation rejection are covered by static inspection and pure-logic unit tests (`ane_check_generation_floor`, `ane_probe_selectors`) on dual-ANE development hardware; interactive showcase app window/mouse events are verified by clean release compilation and static audit rather than GUI automation.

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
make verify-wet-hair-audio       # Wet-body film, capillary wet cloth, 100%-NPU wet-clumping 3D hair & 2.5D acoustic diffraction
make verify-moonshots            # T3 Neural Multigrid (15x), T4 QTT 128^3 (20KB), T5 Koopman/pHNN (10k frames), T6 Parareal & GI
make verify-code-tester          # Code Tester regression suite (runtime, selectors, gen floor, N-lane bus, MIL & NULL guards)
make verify-foliage              # Hardware-fenced NPU-to-NPU foliage->pond ripple coupling, gust lift & pause freeze (0 CPU locks)
make verify-character-combat     # Pure-C11 3D character locomotion & combat dynamics on ANE (512 actors, <0.15ms, 0 CPU locks)
make verify-weather-ecosystem    # Pure-C11 3D regional weather & 4-guild wildlife ecosystem boids on ANE (512 slots, <0.14ms, 0 CPU locks)
make bench-offload      # Zero-copy, MTLSharedEvent HW sync, GPU-offload & gameplay-latency benchmarks
make sync-starmap       # Validate API_MAP.md & CODE_MAP.md parity and regenerate docs/index.html (Starmap Quest)
make check-maps         # Fail non-zero if API_MAP.md, CODE_MAP.md, or docs/index.html drifted from live code
make install            # Build compressed lazy-loaded ANEPhysics.app (17 live tabs) -> /Applications/
```

## Documentation

- [docs/index.html](docs/index.html) — **Starmap Quest**: interactive celestial turn-by-turn API & Code GPS (works online via GitHub Pages and offline in any browser; synced via `docs/sync_starmap.py` / `make sync-starmap`).
- [API_MAP.md](API_MAP.md) — Caller-facing public C11 SDK manual (`include/star_physics.h` + `build/libstarphysics.a`): quick-start link flags, stability tiers (`Stable Core` vs. `Experimental / Lab`), all 20 public types/enums and 104 exported `sp_*` functions with ownership, error, and thread-safety contracts.
- [CODE_MAP.md](CODE_MAP.md) — Internal contributor map indexing every repository file, `ANEBackendOps` runtime primitive, all 51 MIL 1.3 compilers (with verified tensor shapes and invariants), 17 showcase modes, 28 Metal display shaders, and all 19 verification targets.
- [DEVELOPMENT.md](DEVELOPMENT.md) — Engineering notes, internal architecture, tensor layouts, MIL 1.3 solver math, invariant rationale, Star Physics 2.0 roadmap, and all relocated source code comments.
- [CREDITS.md](CREDITS.md) — Dedicated file for authorship, contributor credits, and acknowledgments (kept strictly out of source code).
