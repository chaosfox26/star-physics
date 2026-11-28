# ANEPhysics v8 — Full-Spectrum Direct-to-Silicon Dual-NPU Physics Engine for macOS

**Zero Core ML. Zero Metal compute shaders. Zero CPU physics fallback.**

`ANEPhysics` compiles **17 distinct physics solvers** from raw **MIL 1.3** directly to Apple Silicon's Dual Neural Engine (`h18g` on M6: 2 ANEs / 32 cores) via `AppleNeuralEngine.framework` (`_ANEInMemoryModel`), shares state **zero-copy** via page-aligned `IOSurface` → `MTLBuffer` (`newBufferWithBytesNoCopy:`), and supports **true zero-CPU-roundtrip hardware-to-hardware sync** (`IOSurfaceSharedEvent` / `MTLSharedEvent` with `kANEFDisableIOFencesUseSharedEventsKey` + `kANEFEnableFWToFWSignal`).

## All 17 Direct-ANE Solvers (Hardware-Verified on Apple Silicon M6)

| # | Physics Domain | Scale & Tensor | Measured ANE Speed |
|---|---|---|---|
| 1 | **3D Oriented Boxes (OBBs) + Quaternion Rotation & Torque** | **64–128 3D OBBs** (`[1, 17, 1, N]`, 8-corner local-frame SAT, symmetric Newton-3rd-law forces + `r × F` torque + flat stacking & dominoes) | **`186.8 µs`** (64) · **`388.9 µs`** (128) |
| 2 | **Watertight 3D Möller–Trumbore Ray-vs-Triangle-Mesh** | **256 simultaneous 3D rays × 3D triangle mesh** (exact distance, open-doorway pass-through, hit point, winning triangle normal) | **`182.5 µs/batch`** |
| 3 | **3D Capsule Character Controller + 3D Triangle-Mesh Level** | **64 3D capsules/orbs × real 3D triangle mesh** (`[1, 10, 1, 64]`, climbs 30° ramps, stops on solid walls, slope grounding sensor) | **`136.3 µs/step`** (`7,336` steps/s) |
| 4 | **Spatial-Tile Broadphase (Breaking `O(N²)`!)** | **4,096 active 3D rigid bodies** (`[16, 8, 1, 256]` — 16 spatial tiles × 256 bodies in a single batched ANE dispatch!) | **`521.8 µs/step`** (`1,916` steps/s) |
| 5 | **3D Gameplay Physics World** | **256 3D bodies** (`[1, 10, 1, 256]`, 100% bit-exact deterministic, platform grounding sensor, real-time ANE impact damage) | **`121.8 µs/step`** (`0` diff bits) |
| 6 | **3D Raycast & Enemy LOS Batch** | **256 simultaneous 3D ray-sphere casts** with exact cover occlusion | **`190.8 µs/batch`** (`206.5 µs` Dual-ANE tick) |
| 7 | **3D Destructible City Rigid Bodies** | **1,024 3D bodies** (`1,048,576` 3D pairs/step), variable mass/size, static piers, friction | **`582 µs/step`** (`1,718` steps/s) |
| 8 | **3D Particle Vortex & Fountain Swarm** | **262,144 3D particles** (`512×512×6`, 4 fused substeps = `1.05M` updates/call) | **`501–606 µs`** (**`2.09B`** updates/s) |
| 9 | **3D Independent Multi-Strand Hair** | **512 strands × 32 segments** (`16,384` nodes, 8 fused substeps, vertical `5×1` conv) | **`139–182 µs`** (`0.000000` neighbor leak) |
| 10 | **3D Articulated Ragdoll Swarm** | **32 ragdolls × 8 joints** (`256` jointed + colliding 3D bodies + bone matrices) | **`218 µs/step`** (`4,580` steps/s) |
| 11 | **3D Newtonian N-Body Gravity** | **512 gravitating stars/black holes** (`262,144` exact `1/r²` pairs via `pow(-1.5)`) | **`218 µs/step`** (`4,580` steps/s) |
| 12 | **2D Navier-Stokes Fluid & RGB Smoke** | **256×256×6** (`vx, vy, p, RGB`, 4 fused advection + Jacobi pressure projection steps) | **`347 µs/dispatch`** |
| 13 | **3D Volumetric Soft-Body Jelly** | **32×8×8 = 2,048 3D nodes** (26-neighbor 3D springs, 8 fused substeps + floor squash) | **`128 µs/dispatch`** |
| 14 | **3D Elastic Cloth** | **64×64 = 4,096 vertices** (~24,000 springs, 8 fused substeps + pins) | **`102 µs/dispatch`** |
| 15 | **2D Wave Optics + Solid Obstacles** | **256×256**, 9-point isotropic Laplacian, 8 fused substeps | **`175 µs/dispatch`** |
| 16 | **Destructible Blast / Fracture / Fire** | **256×256×6**, branchless `ReLU` fracture + shockwaves + rising smoke (6 substeps) | **`320 µs/dispatch`** |
| 17 | **2D Shrapnel Rigid Bodies** | **256 2D colliding debris chunks** (`65,536` pairs/step) | **`138 µs/step`** |

## Build, Verify & Run

```bash
make verify          # Core 8-part fail-closed & Dual-ANE verification suite
make bench-offload   # Zero-copy, MTLSharedEvent HW sync, GPU-offload & gameplay-latency benchmarks
make verify-full     # Full 1,024-body City, N-Body, Fluid, Soft-Body, Ragdoll & 262k/Hair suite
make verify-gameplay # Gameplay determinism (0-bit diff), platform grounding, ANE damage & ray occlusion
make verify-obb      # Phase 1: 3D OBB tipping torque, 3-brick flat stack & 5-domino chain topple
make verify-trimesh  # Phase 2–4: Möller–Trumbore ray-triangle, 30° ramp capsule climb & 4,096 tiled bodies
make app             # Build ANEPhysics.app (v8 — all 13 interactive Dual-ANE Retina 3D tabs!)
open ANEPhysics.app  # Launch live Dual-ANE simulator
```

## Documentation

- [DEVELOPMENT.md](DEVELOPMENT.md) — Engineering notes, tensor layouts, MIL 1.3 solver math, and all relocated source code comments.
- [CREDITS.md](CREDITS.md) — Dedicated file for authorship, contributor credits, and acknowledgments (kept strictly out of source code).

> **Note:** Direct `_ANEInMemoryModel` access uses Apple's private `AppleNeuralEngine.framework`. It requires no disabled macOS security settings or special entitlements locally, but is strictly for local research and prototyping—not Mac App Store distribution.
