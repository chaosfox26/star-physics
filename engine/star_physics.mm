#import "../include/star_physics.h"
#import "ane_direct.h"
#import "physics_mil_compiler.h"
#import <stdlib.h>
#import <string.h>
#import <math.h>
#import <vector>

struct SPTiledWorld {
    ANEKernel *kernel;
    int gridX;
    int gridZ;
    int numTiles;
    int bodiesPerTile;
    float tileSpan;
    float halfWorldX;
    float halfWorldZ;
};

struct SPParticleStream {
    std::vector<ANEKernel *> chunks;
    size_t particlesPerChunk;
};

static inline ANEKernel *as_ane(SPKernel *k) { return (ANEKernel *)k; }
static inline SPKernel *as_sp(ANEKernel *k) { return (SPKernel *)k; }

bool sp_init(void) { return ane_init_runtime(); }

SPHardwareInfo sp_get_hardware_info(void) {
    ANEHardwareInfo h = ane_query_hardware_info();
    SPHardwareInfo out;
    memset(&out, 0, sizeof(out));
    out.has_ane = h.hasANE;
    out.num_anes = h.numANEs;
    out.num_ane_cores = h.numANECores;
    strncpy(out.architecture, h.architecture, sizeof(out.architecture) - 1);
    out.ane0_power = h.ane0PowerState;
    out.ane1_power = h.ane1PowerState;
    return out;
}

void sp_poll_ane_power(int *ane0, int *ane1) { ane_poll_power_states(ane0, ane1); }
bool sp_verify_fail_closed(char *msg_buf, size_t msg_size) { return ane_verify_fail_closed(msg_buf, msg_size); }

void sp_destroy_kernel(SPKernel *k) { if (k) ane_destroy_kernel(as_ane(k)); }
double sp_step(SPKernel *k, char *err_buf, size_t err_size) { return ane_step(as_ane(k), err_buf, err_size); }
double sp_step_dual(SPKernel *k0, SPKernel *k1, double *us0, double *us1) { return ane_step_dual(as_ane(k0), as_ane(k1), us0, us1); }
double sp_step_dual_multi(SPKernel *k0, int steps0, SPKernel *k1, int steps1, double *us0, double *us1) {
    return ane_step_dual_multi(as_ane(k0), steps0, as_ane(k1), steps1, us0, us1);
}
bool sp_step_async_metal(SPKernel *k, void *signal_mtl_shared_event, uint64_t signal_value, void *wait_mtl_shared_event, uint64_t wait_value, char *err_buf, size_t err_size) {
    return ane_step_async_hw_sync(as_ane(k), signal_mtl_shared_event, signal_value, wait_mtl_shared_event, wait_value, err_buf, err_size);
}

size_t sp_state_elem_count(SPKernel *k) { return ane_state_elem_count(as_ane(k)); }
void *sp_lock_state_fp16(SPKernel *k, bool read_only) { return (void *)ane_lock_state_fp16(as_ane(k), read_only); }
void sp_unlock_state_fp16(SPKernel *k, bool read_only) { ane_unlock_state_fp16(as_ane(k), read_only); }
void sp_write_state_f32(SPKernel *k, const float *src, size_t count) { ane_write_state_f32(as_ane(k), src, count); }
void sp_read_state_f32(SPKernel *k, float *dst, size_t count) { ane_read_state_f32(as_ane(k), dst, count); }
void sp_get_zero_copy_buffers(SPKernel *k, void **ptr_a, void **ptr_b, size_t *aligned_bytes, int *current_idx) {
    ane_get_zero_copy_buffers(as_ane(k), ptr_a, ptr_b, aligned_bytes, current_idx);
}

SPKernel *sp_create_obb_3d(int num_boxes, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_obb_3d(num_boxes, dt, half_arena, floor_y, gravity, 900.0f, 32.0f, 16.0f, 900.0f, 28.0f, 14.0f, 0.996f, 0.985f, err_buf, err_size));
}

SPKernel *sp_create_trimesh_capsule_3d(int num_bodies, const SPTriangle3D *tris, int num_tris, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_trimesh_capsule_world_3d(num_bodies, (const PhysicsTri3D *)tris, num_tris, dt, half_arena, floor_y, gravity, 3800.0f, 55.0f, 900.0f, 24.0f, 0.994f, 0.05f, err_buf, err_size));
}

SPKernel *sp_create_raycast_trimesh_3d(int num_rays, const SPTriangle3D *tris, int num_tris, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_raycast_trimesh_3d(num_rays, (const PhysicsTri3D *)tris, num_tris, err_buf, err_size));
}

SPKernel *sp_create_raycast_spheres_3d(int num_slots, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_raycast_batch_3d(num_slots, err_buf, err_size));
}

SPKernel *sp_create_shape_sweeps_3d(int num_slots, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_shape_sweeps_3d(num_slots, err_buf, err_size));
}

SPKernel *sp_create_joints_3d(int num_bodies, const SPJoint3D *joints, int num_joints, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_joint_constraints_3d(num_bodies, (const PhysicsJoint3D *)joints, num_joints, dt, half_arena, floor_y, gravity, 800.0f, 16.0f, 480.0f, 0.992f, 0.06f, err_buf, err_size));
}

SPKernel *sp_create_vehicles_3d(int num_vehicles, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_vehicles_3d(num_vehicles, dt, half_arena, floor_y, gravity, 140.0f, 14.0f, 0.55f, 14.0f, 4.5f, 0.35f, 40.0f, err_buf, err_size));
}

SPKernel *sp_create_neural_sdf_3d(int num_bodies, float dt, float half_arena, float gravity, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_neural_sdf_world_3d(num_bodies, dt, half_arena, gravity, 650.0f, 18.0f, 700.0f, 14.0f, 0.994f, err_buf, err_size));
}

SPKernel *sp_create_xpbd_breakable_3d(int num_bodies, int xpbd_iters, float dt, float half_arena, float floor_y, float gravity, float break_strain, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_xpbd_breakable_3d(num_bodies, xpbd_iters, dt, half_arena, floor_y, gravity, break_strain, 0.45f, 0.992f, err_buf, err_size));
}

SPKernel *sp_create_ccd_bullets_3d(int num_slots, float dt, float restitution, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_ccd_bullets_3d(num_slots, dt, restitution, err_buf, err_size));
}

SPKernel *sp_create_dynamic_trimesh_3d(int num_slots, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_dynamic_trimesh_3d(num_slots, dt, half_arena, floor_y, gravity, 3600.0f, 50.0f, 900.0f, 20.0f, 0.995f, err_buf, err_size));
}

SPKernel *sp_create_gameplay_3d(int num_bodies, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_gameplay_world_3d(num_bodies, dt, half_arena, floor_y, gravity, 950.0f, 34.0f, 520.0f, 0.994f, 0.07f, 18.0f, 0.016f, err_buf, err_size));
}

SPKernel *sp_create_rigid_bodies_3d(int num_bodies, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_rigid_bodies_3d(num_bodies, dt, half_arena, floor_y, gravity, 920.0f, 15.0f, 520.0f, 0.995f, 0.055f, err_buf, err_size));
}

SPKernel *sp_create_particles_3d(int batch_tiles, int grid_h, int grid_w, int substeps, float dt, float half_arena, float floor_y, float gravity, const SPColliderSphere *obstacles, int num_obstacles, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_particles_massive_3d(batch_tiles, grid_h, grid_w, substeps, dt, half_arena, floor_y, gravity, 4.5f, 0.9f, 7.5f, 0.992f, (const PhysicsColliderSphere *)obstacles, num_obstacles, err_buf, err_size));
}

SPKernel *sp_create_hair_3d(int segments, int num_strands, int substeps, float dt, float gravity, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_hair_strands(segments, num_strands, substeps, dt, 38.0f, 8.0f, 0.990f, gravity, 0.45f, 0.30f, err_buf, err_size));
}

SPKernel *sp_create_ragdolls_3d(int num_ragdolls, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_ragdoll_swarm_3d(num_ragdolls, dt, half_arena, floor_y, gravity, 340.0f, 850.0f, 16.0f, 520.0f, err_buf, err_size));
}

SPKernel *sp_create_nbody_3d(int num_bodies, float dt, float grav_const, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_nbody_gravity_3d(num_bodies, dt, grav_const, 0.22f, 0.9996f, err_buf, err_size));
}

SPKernel *sp_create_fluid_2d(int size, int substeps, float dt, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_fluid_navier_stokes(size, substeps, dt, 0.025f, 0.995f, 0.16f, err_buf, err_size));
}

SPKernel *sp_create_softbody_3d(int substeps, float dt, float gravity, float floor_y, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_softbody_3d(substeps, dt, 34.0f, 0.991f, gravity, floor_y, err_buf, err_size));
}

SPKernel *sp_create_cloth_3d(int grid_n, int substeps, float dt, float gravity, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_cloth_mesh(grid_n, substeps, dt, 42.0f, 0.991f, gravity, 0.28f, err_buf, err_size));
}

SPKernel *sp_create_wave_2d(int size, int substeps, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_wave_tank(size, substeps, 0.996f, 0.22f, err_buf, err_size));
}

SPKernel *sp_create_blast_2d(int size, int substeps, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_destruction_blast(size, substeps, 0.72f, 0.85f, err_buf, err_size));
}

SPTiledWorld *sp_tiled_create(int grid_x, int grid_z, int bodies_per_tile, float tile_span, float dt, float floor_y, float gravity, char *err_buf, size_t err_size) {
    int gx = grid_x < 1 ? 1 : grid_x;
    int gz = grid_z < 1 ? 1 : grid_z;
    int k = gx * gz;
    int b = ((bodies_per_tile + 31) / 32) * 32;
    if (b < 32) b = 32;
    float halfArena = fmaxf(gx, gz) * tile_span * 0.5f;
    ANEKernel *kern = physics_compile_spatial_tiled_3d(k, b, dt, halfArena, floor_y, gravity, 920.0f, 14.0f, 500.0f, 0.995f, 0.055f, err_buf, err_size);
    if (!kern) return NULL;
    __fp16 *p = ane_lock_state_fp16(kern, false);
    memset(p, 0, ane_state_elem_count(kern) * sizeof(__fp16));
    for (int t = 0; t < k; t++) {
        __fp16 *tp = p + (size_t)t * 8 * b;
        for (int i = 0; i < b; i++) tp[1 * b + i] = (__fp16)-50.0f;
    }
    ane_unlock_state_fp16(kern, false);

    SPTiledWorld *w = new SPTiledWorld();
    w->kernel = kern;
    w->gridX = gx;
    w->gridZ = gz;
    w->numTiles = k;
    w->bodiesPerTile = b;
    w->tileSpan = tile_span;
    w->halfWorldX = gx * tile_span * 0.5f;
    w->halfWorldZ = gz * tile_span * 0.5f;
    return w;
}

void sp_tiled_destroy(SPTiledWorld *w) {
    if (!w) return;
    if (w->kernel) ane_destroy_kernel(w->kernel);
    delete w;
}

bool sp_tiled_set_body(SPTiledWorld *w, int tile_idx, int slot, float wx, float wy, float wz, float vx, float vy, float vz, float radius, float inv_mass) {
    if (!w || tile_idx < 0 || tile_idx >= w->numTiles || slot < 0 || slot >= w->bodiesPerTile) return false;
    int b = w->bodiesPerTile;
    __fp16 *p = ane_lock_state_fp16(w->kernel, false);
    __fp16 *tp = p + (size_t)tile_idx * 8 * b;
    tp[0 * b + slot] = (__fp16)wx; tp[1 * b + slot] = (__fp16)wy; tp[2 * b + slot] = (__fp16)wz;
    tp[3 * b + slot] = (__fp16)vx; tp[4 * b + slot] = (__fp16)vy; tp[5 * b + slot] = (__fp16)vz;
    tp[6 * b + slot] = (__fp16)radius; tp[7 * b + slot] = (__fp16)inv_mass;
    ane_unlock_state_fp16(w->kernel, false);
    return true;
}

bool sp_tiled_get_body(SPTiledWorld *w, int tile_idx, int slot, float out_pos[3], float out_vel[3], float *out_radius, float *out_inv_mass) {
    if (!w || tile_idx < 0 || tile_idx >= w->numTiles || slot < 0 || slot >= w->bodiesPerTile) return false;
    int b = w->bodiesPerTile;
    const __fp16 *p = ane_lock_state_fp16(w->kernel, true);
    const __fp16 *tp = p + (size_t)tile_idx * 8 * b;
    if (out_pos) { out_pos[0] = (float)tp[0 * b + slot]; out_pos[1] = (float)tp[1 * b + slot]; out_pos[2] = (float)tp[2 * b + slot]; }
    if (out_vel) { out_vel[0] = (float)tp[3 * b + slot]; out_vel[1] = (float)tp[4 * b + slot]; out_vel[2] = (float)tp[5 * b + slot]; }
    if (out_radius) *out_radius = (float)tp[6 * b + slot];
    if (out_inv_mass) *out_inv_mass = (float)tp[7 * b + slot];
    ane_unlock_state_fp16(w->kernel, true);
    return true;
}

double sp_tiled_step(SPTiledWorld *w, int *out_migrated, char *err_buf, size_t err_size) {
    if (!w) return -1.0;
    double us = ane_step(w->kernel, err_buf, err_size);
    if (us < 0.0) return us;

    int moved = 0;
    int b = w->bodiesPerTile;
    __fp16 *p = ane_lock_state_fp16(w->kernel, false);
    for (int t = 0; t < w->numTiles; t++) {
        __fp16 *tp = p + (size_t)t * 8 * b;
        for (int i = 0; i < b; i++) {
            float rad = (float)tp[6 * b + i];
            float invM = (float)tp[7 * b + i];
            if (rad <= 0.001f || invM <= 0.001f) continue;
            float x = (float)tp[0 * b + i];
            float z = (float)tp[2 * b + i];
            int gx = (int)floorf((x + w->halfWorldX) / w->tileSpan);
            int gz = (int)floorf((z + w->halfWorldZ) / w->tileSpan);
            if (gx < 0) gx = 0; else if (gx >= w->gridX) gx = w->gridX - 1;
            if (gz < 0) gz = 0; else if (gz >= w->gridZ) gz = w->gridZ - 1;
            int dstT = gz * w->gridX + gx;
            if (dstT == t) continue;

            __fp16 *dp = p + (size_t)dstT * 8 * b;
            for (int j = 0; j < b; j++) {
                if ((float)dp[6 * b + j] <= 0.001f) {
                    for (int c = 0; c < 8; c++) dp[c * b + j] = tp[c * b + i];
                    tp[1 * b + i] = (__fp16)-50.0f;
                    tp[3 * b + i] = (__fp16)0.0f; tp[4 * b + i] = (__fp16)0.0f; tp[5 * b + i] = (__fp16)0.0f;
                    tp[6 * b + i] = (__fp16)0.0f; tp[7 * b + i] = (__fp16)0.0f;
                    moved++;
                    break;
                }
            }
        }
    }
    ane_unlock_state_fp16(w->kernel, false);
    if (out_migrated) *out_migrated = moved;
    return us;
}

SPKernel *sp_tiled_kernel(SPTiledWorld *w) { return w ? as_sp(w->kernel) : NULL; }

SPParticleStream *sp_particle_stream_create(int num_chunks, int batch_tiles, int grid_h, int grid_w, int substeps, float dt, float half_arena, float floor_y, float gravity, const SPColliderSphere *obstacles, int num_obstacles, char *err_buf, size_t err_size) {
    int nc = num_chunks < 1 ? 1 : num_chunks;
    SPParticleStream *ps = new SPParticleStream();
    ps->particlesPerChunk = (size_t)(batch_tiles < 1 ? 1 : batch_tiles) * (size_t)grid_h * (size_t)grid_w;
    for (int i = 0; i < nc; i++) {
        ANEKernel *k = physics_compile_particles_massive_3d(batch_tiles, grid_h, grid_w, substeps, dt, half_arena, floor_y, gravity, 4.5f, 0.9f, 7.5f, 0.992f, (const PhysicsColliderSphere *)obstacles, num_obstacles, err_buf, err_size);
        if (!k) {
            sp_particle_stream_destroy(ps);
            return NULL;
        }
        ps->chunks.push_back(k);
    }
    return ps;
}

void sp_particle_stream_destroy(SPParticleStream *ps) {
    if (!ps) return;
    for (auto *k : ps->chunks) if (k) ane_destroy_kernel(k);
    delete ps;
}

double sp_particle_stream_step(SPParticleStream *ps, char *err_buf, size_t err_size) {
    if (!ps || ps->chunks.empty()) return -1.0;
    double totalUs = 0.0;
    size_t n = ps->chunks.size();
    for (size_t i = 0; i < n; i += 2) {
        if (i + 1 < n) {
            double u0 = 0.0, u1 = 0.0;
            double w = ane_step_dual(ps->chunks[i], ps->chunks[i + 1], &u0, &u1);
            if (w < 0.0) return w;
            totalUs += w;
        } else {
            double u = ane_step(ps->chunks[i], err_buf, err_size);
            if (u < 0.0) return u;
            totalUs += u;
        }
    }
    return totalUs;
}

size_t sp_particle_stream_total_count(SPParticleStream *ps) {
    return ps ? ps->chunks.size() * ps->particlesPerChunk : 0;
}

int sp_particle_stream_chunk_count(SPParticleStream *ps) {
    return ps ? (int)ps->chunks.size() : 0;
}

SPKernel *sp_particle_stream_chunk_kernel(SPParticleStream *ps, int chunk_idx) {
    if (!ps || chunk_idx < 0 || chunk_idx >= (int)ps->chunks.size()) return NULL;
    return as_sp(ps->chunks[chunk_idx]);
}
