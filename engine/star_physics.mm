#import "../include/star_physics.h"
#import "ane_direct.h"
#import "physics_mil_compiler.h"
#include <TargetConditionals.h>
#import <stdlib.h>
#import <stdio.h>
#import <string.h>
#import <math.h>
#import <stddef.h>
#import <algorithm>
#import <new>
#import <vector>

static_assert(sizeof(SPTriangle3D) == sizeof(PhysicsTri3D), "SPTriangle3D size mismatch");
static_assert(offsetof(SPTriangle3D, v0) == offsetof(PhysicsTri3D, v0) &&
              offsetof(SPTriangle3D, v1) == offsetof(PhysicsTri3D, v1) &&
              offsetof(SPTriangle3D, v2) == offsetof(PhysicsTri3D, v2), "SPTriangle3D offset mismatch");
static_assert(sizeof(SPColliderSphere) == sizeof(PhysicsColliderSphere), "SPColliderSphere size mismatch");
static_assert(offsetof(SPColliderSphere, cx) == offsetof(PhysicsColliderSphere, cx) &&
              offsetof(SPColliderSphere, cy) == offsetof(PhysicsColliderSphere, cy) &&
              offsetof(SPColliderSphere, cz) == offsetof(PhysicsColliderSphere, cz) &&
              offsetof(SPColliderSphere, radius) == offsetof(PhysicsColliderSphere, radius), "SPColliderSphere offset mismatch");
static_assert(sizeof(SPJoint3D) == sizeof(PhysicsJoint3D), "SPJoint3D size mismatch");
static_assert(offsetof(SPJoint3D, body_a) == offsetof(PhysicsJoint3D, bodyA) &&
              offsetof(SPJoint3D, body_b) == offsetof(PhysicsJoint3D, bodyB) &&
              offsetof(SPJoint3D, rest_len) == offsetof(PhysicsJoint3D, restLen) &&
              offsetof(SPJoint3D, stiffness) == offsetof(PhysicsJoint3D, stiffness) &&
              offsetof(SPJoint3D, damping) == offsetof(PhysicsJoint3D, damping), "SPJoint3D offset mismatch");
static_assert(sizeof(SPCommandPacket) == 16 * sizeof(float), "SPCommandPacket size mismatch");
static_assert(sizeof(SPFoliageSpec) == sizeof(PhysicsFoliageSpec), "SPFoliageSpec size mismatch");
static_assert(offsetof(SPFoliageSpec, spawn_x) == offsetof(PhysicsFoliageSpec, spawnX) &&
              offsetof(SPFoliageSpec, lift_threshold) == offsetof(PhysicsFoliageSpec, liftThreshold),
              "SPFoliageSpec offset mismatch");
static_assert(sizeof(SPFoliageConfig) == sizeof(PhysicsFoliageConfig), "SPFoliageConfig size mismatch");
static_assert(offsetof(SPFoliageConfig, dt) == offsetof(PhysicsFoliageConfig, dt) &&
              offsetof(SPFoliageConfig, water_drift_scale) == offsetof(PhysicsFoliageConfig, waterDriftScale),
              "SPFoliageConfig offset mismatch");
static_assert(sizeof(SPCharacterMotionConfig) == sizeof(PhysicsCharacterMotionConfig), "SPCharacterMotionConfig size mismatch");
static_assert(offsetof(SPCharacterMotionConfig, dt) == offsetof(PhysicsCharacterMotionConfig, dt) &&
              offsetof(SPCharacterMotionConfig, jump_velocity) == offsetof(PhysicsCharacterMotionConfig, jumpVelocity) &&
              offsetof(SPCharacterMotionConfig, water_speed_penalty) == offsetof(PhysicsCharacterMotionConfig, waterSpeedPenalty),
              "SPCharacterMotionConfig offset mismatch");
static_assert(sizeof(SPCombatDynamicsConfig) == sizeof(PhysicsCombatDynamicsConfig), "SPCombatDynamicsConfig size mismatch");
static_assert(offsetof(SPCombatDynamicsConfig, dt) == offsetof(PhysicsCombatDynamicsConfig, dt) &&
              offsetof(SPCombatDynamicsConfig, launch_horiz_speed) == offsetof(PhysicsCombatDynamicsConfig, launchHorizSpeed) &&
              offsetof(SPCombatDynamicsConfig, ribbon_max_len) == offsetof(PhysicsCombatDynamicsConfig, ribbonMaxLen),
              "SPCombatDynamicsConfig offset mismatch");
static_assert(sizeof(SPWeatherSimConfig) == sizeof(PhysicsWeatherSimConfig), "SPWeatherSimConfig size mismatch");
static_assert(offsetof(SPWeatherSimConfig, dt) == offsetof(PhysicsWeatherSimConfig, dt) &&
              offsetof(SPWeatherSimConfig, tornado_swirl) == offsetof(PhysicsWeatherSimConfig, tornadoSwirl) &&
              offsetof(SPWeatherSimConfig, blend_rate) == offsetof(PhysicsWeatherSimConfig, blendRate),
              "SPWeatherSimConfig offset mismatch");
static_assert(sizeof(SPEcosystemBoidsConfig) == sizeof(PhysicsEcosystemBoidsConfig), "SPEcosystemBoidsConfig size mismatch");
static_assert(offsetof(SPEcosystemBoidsConfig, dt) == offsetof(PhysicsEcosystemBoidsConfig, dt) &&
              offsetof(SPEcosystemBoidsConfig, flee_radius) == offsetof(PhysicsEcosystemBoidsConfig, fleeRadius) &&
              offsetof(SPEcosystemBoidsConfig, phase_rate) == offsetof(PhysicsEcosystemBoidsConfig, phaseRate),
              "SPEcosystemBoidsConfig offset mismatch");
static_assert(sizeof(SPWeightBlob) == sizeof(ANEWeightBlob), "SPWeightBlob size mismatch");
static_assert(offsetof(SPWeightBlob, virtual_path) == offsetof(ANEWeightBlob, virtualPath) &&
              offsetof(SPWeightBlob, data) == offsetof(ANEWeightBlob, data) &&
              offsetof(SPWeightBlob, size) == offsetof(ANEWeightBlob, size),
              "SPWeightBlob offset mismatch");
static_assert(sizeof(SPMilCaptureInfo) == sizeof(ANEMilCaptureInfo), "SPMilCaptureInfo size mismatch");
static_assert(offsetof(SPMilCaptureInfo, model_key_hex) == offsetof(ANEMilCaptureInfo, modelKeyHex) &&
              offsetof(SPMilCaptureInfo, mil_text) == offsetof(ANEMilCaptureInfo, milText) &&
              offsetof(SPMilCaptureInfo, mil_text_bytes) == offsetof(ANEMilCaptureInfo, milTextBytes) &&
              offsetof(SPMilCaptureInfo, weights) == offsetof(ANEMilCaptureInfo, weights) &&
              offsetof(SPMilCaptureInfo, num_weights) == offsetof(ANEMilCaptureInfo, numWeights) &&
              offsetof(SPMilCaptureInfo, state_elems_fp16) == offsetof(ANEMilCaptureInfo, stateElemsFP16) &&
              offsetof(SPMilCaptureInfo, cmd_elems_fp16) == offsetof(ANEMilCaptureInfo, cmdElemsFP16) &&
              offsetof(SPMilCaptureInfo, ext_in_elems_fp16) == offsetof(ANEMilCaptureInfo, extInElemsFP16) &&
              offsetof(SPMilCaptureInfo, aux_out_elems_fp16) == offsetof(ANEMilCaptureInfo, auxOutElemsFP16),
              "SPMilCaptureInfo offset mismatch");

static inline void pack_cmd_packet(const SPCommandPacket *cmd, float out[16]) {
    out[0]  = cmd->gravity_y;
    out[1]  = cmd->dt_scale;
    out[2]  = cmd->blast_x;
    out[3]  = cmd->blast_y;
    out[4]  = cmd->blast_z;
    out[5]  = cmd->blast_power;
    out[6]  = cmd->blast_radius;
    out[7]  = cmd->quake_amp;
    out[8]  = cmd->quake_phase;
    out[9]  = cmd->throttle;
    out[10] = cmd->steer;
    out[11] = cmd->brake;
    out[12] = cmd->wind_x;
    out[13] = cmd->wind_y;
    out[14] = cmd->wind_z;
    out[15] = cmd->flags;
}

static inline bool copy_tris(const SPTriangle3D *tris, int num_tris, std::vector<PhysicsTri3D> &out, char *err_buf, size_t err_size) {
    out.clear();
    if (num_tris <= 0 || !tris) return true;
    try {
        out.resize((size_t)num_tris);
    } catch (const std::bad_alloc &) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "Out of memory copying triangles");
        return false;
    }
    memcpy(out.data(), tris, (size_t)num_tris * sizeof(PhysicsTri3D));
    return true;
}

static inline bool copy_joints(const SPJoint3D *joints, int num_joints, std::vector<PhysicsJoint3D> &out, char *err_buf, size_t err_size) {
    out.clear();
    if (num_joints <= 0 || !joints) return true;
    try {
        out.resize((size_t)num_joints);
    } catch (const std::bad_alloc &) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "Out of memory copying joints");
        return false;
    }
    memcpy(out.data(), joints, (size_t)num_joints * sizeof(PhysicsJoint3D));
    return true;
}

static inline bool copy_obstacles(const SPColliderSphere *obs, int num_obs, std::vector<PhysicsColliderSphere> &out, char *err_buf, size_t err_size) {
    out.clear();
    if (num_obs <= 0 || !obs) return true;
    int clamped = std::min(num_obs, 16);
    try {
        out.resize((size_t)clamped);
    } catch (const std::bad_alloc &) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "Out of memory copying obstacles");
        return false;
    }
    memcpy(out.data(), obs, (size_t)clamped * sizeof(PhysicsColliderSphere));
    return true;
}

struct SPTiledWorld {
    ANEKernel *kernel;
    int gridX;
    int gridZ;
    int numTiles;
    int bodiesPerTile;
    float tileSpan;
    float halfWorldX;
    float halfWorldZ;
    float parkY;
};

struct SPParticleStream {
    std::vector<ANEKernel *> chunks;
    size_t particlesPerChunk;
};

static inline ANEKernel *as_ane(SPKernel *k) { return (ANEKernel *)k; }
static inline SPKernel *as_sp(ANEKernel *k) { return (SPKernel *)k; }

bool sp_init(void) { return ane_init_runtime(); }

SPRuntimeStatus sp_get_runtime_status(void) {
    bool ready = ane_init_runtime();
    ANERuntimeCaps c = ane_get_runtime_caps();
    SPRuntimeStatus out;
    memset(&out, 0, sizeof(out));
    out.runtime_ready = ready;
    out.hw_fences_supported = c.hwFencesSupported;
    out.hw_fence_fallback_active = c.hwFenceFallbackActive;
    out.detected_generation = c.detectedGeneration;
    out.min_supported_generation = c.minGeneration;
    strncpy(out.architecture, c.architecture, sizeof(out.architecture) - 1);
    strncpy(out.diagnostic, c.diagnostic, sizeof(out.diagnostic) - 1);
    strncpy(out.fence_diagnostic, c.fenceDiagnostic, sizeof(out.fence_diagnostic) - 1);
    return out;
}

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

int sp_poll_ane_power_n(int *out_states, int max_states) {
    return ane_poll_power_states_n(out_states, max_states);
}

void sp_poll_ane_power(int *ane0, int *ane1) { ane_poll_power_states(ane0, ane1); }
bool sp_verify_fail_closed(char *msg_buf, size_t msg_size) { return ane_verify_fail_closed(msg_buf, msg_size); }

void sp_set_mil_capture_hook(SPMilCaptureCallback cb, void *user_ctx, bool intercept_compile) {
    ane_set_mil_capture_hook((ANEMilCaptureCallback)cb, user_ctx, intercept_compile);
}

bool sp_coreml_compute_model_key(
    const char *mil_text,
    const SPWeightBlob *weights,
    size_t num_weights,
    char *out_hex,
    size_t out_hex_size
) {
    return ane_coreml_compute_model_key(mil_text, (const ANEWeightBlob *)weights, num_weights, out_hex, out_hex_size);
}

void sp_coreml_set_model_dir(const char *dir) {
    ane_coreml_set_model_dir(dir);
}

SPKernel *sp_compile_mil_ex(
    const char *mil_text,
    const SPWeightBlob *weights,
    size_t num_weights,
    size_t state_elems_fp16,
    size_t cmd_elems_fp16,
    size_t ext_in_elems_fp16,
    size_t aux_out_elems_fp16,
    char *err_buf,
    size_t err_size
) {
    return as_sp(ane_compile_mil_ex(
        mil_text,
        (const ANEWeightBlob *)weights,
        num_weights,
        state_elems_fp16,
        cmd_elems_fp16,
        ext_in_elems_fp16,
        aux_out_elems_fp16,
        err_buf,
        err_size
    ));
}

void sp_destroy_kernel(SPKernel *k) { if (k) ane_destroy_kernel(as_ane(k)); }
double sp_step(SPKernel *k, char *err_buf, size_t err_size) { return ane_step(as_ane(k), err_buf, err_size); }
double sp_step_dual(SPKernel *k0, SPKernel *k1, double *us0, double *us1) { return ane_step_dual(as_ane(k0), as_ane(k1), us0, us1); }
double sp_step_dual_multi(SPKernel *k0, int steps0, SPKernel *k1, int steps1, double *us0, double *us1) {
    return ane_step_dual_multi(as_ane(k0), steps0, as_ane(k1), steps1, us0, us1);
}
bool sp_step_async_metal(SPKernel *k, void *signal_mtl_shared_event, uint64_t signal_value, void *wait_mtl_shared_event, uint64_t wait_value, char *err_buf, size_t err_size) {
    return ane_step_async_hw_sync(as_ane(k), signal_mtl_shared_event, signal_value, wait_mtl_shared_event, wait_value, err_buf, err_size);
}
bool sp_step_async_chain_metal(SPKernel *k, int steps, void *lane_mtl_shared_event, uint64_t *io_lane_seq, void *gpu_done_mtl_shared_event, uint64_t gpu_wait_value, char *err_buf, size_t err_size) {
    return ane_step_async_chain_multi(as_ane(k), steps, lane_mtl_shared_event, io_lane_seq, gpu_done_mtl_shared_event, gpu_wait_value, err_buf, err_size);
}
void sp_write_cmd(SPKernel *k, const SPCommandPacket *cmd) {
    if (!k || !cmd) return;
    float pkt[16];
    pack_cmd_packet(cmd, pkt);
    ane_write_cmd_f32(as_ane(k), pkt, 16);
}
void sp_write_cmd_f32(SPKernel *k, const float *cmd_f32, size_t count) {
    if (!k || !cmd_f32 || count == 0) return;
    ane_write_cmd_f32(as_ane(k), cmd_f32, count);
}
void sp_get_cache_stats(uint64_t *hits, uint64_t *misses) { ane_get_cache_stats(hits, misses); }
uint64_t sp_get_cpu_state_lock_count(void) { return ane_get_cpu_state_lock_count(); }
void sp_reset_cpu_state_lock_count(void) { ane_reset_cpu_state_lock_count(); }

size_t sp_state_elem_count(SPKernel *k) { return ane_state_elem_count(as_ane(k)); }
void *sp_lock_state_fp16(SPKernel *k, bool read_only) { return (void *)ane_lock_state_fp16(as_ane(k), read_only); }
void sp_unlock_state_fp16(SPKernel *k, bool read_only) { ane_unlock_state_fp16(as_ane(k), read_only); }
void sp_write_state_f32(SPKernel *k, const float *src, size_t count) { ane_write_state_f32(as_ane(k), src, count); }
void sp_read_state_f32(SPKernel *k, float *dst, size_t count) { ane_read_state_f32(as_ane(k), dst, count); }
void sp_get_zero_copy_buffers(SPKernel *k, void **ptr_a, void **ptr_b, size_t *aligned_bytes, int *current_idx) {
    ane_get_zero_copy_buffers(as_ane(k), ptr_a, ptr_b, aligned_bytes, current_idx);
}

void sp_get_zero_copy_iosurfaces(SPKernel *k, void **surf_a, void **surf_b, int *current_idx) {
    ane_get_zero_copy_iosurfaces(as_ane(k), surf_a, surf_b, current_idx);
}

bool sp_get_plane_layout(SPKernel *k, int channels, int height, int width, SPPlaneLayout *out) {
    if (out) memset(out, 0, sizeof(*out));
    if (!k || !out || channels <= 0 || height <= 0 || width <= 0) return false;
    size_t c = (size_t)channels;
    size_t h = (size_t)height;
    size_t w = (size_t)width;
    if (w > SIZE_MAX / 2) return false;
    size_t row_bytes = w * 2;
    if (h > SIZE_MAX / row_bytes) return false;
    size_t plane_bytes = row_bytes * h;
    if (c > SIZE_MAX / plane_bytes) return false;
    size_t total_bytes = plane_bytes * c;
    size_t needed_elems = total_bytes / 2;
    if (needed_elems > sp_state_elem_count(k)) return false;
    out->width = w;
    out->height = h;
    out->channels = c;
    out->row_bytes = row_bytes;
    out->plane_bytes = plane_bytes;
    out->total_bytes = total_bytes;
    return true;
}

void *sp_get_aux_output_surface(SPKernel *k) {
    return ane_get_aux_output_surface(as_ane(k));
}

bool sp_bind_ext_input_surface(SPKernel *k, void *io_surface_ref) {
    return ane_bind_ext_input_surface(as_ane(k), io_surface_ref);
}

bool sp_link_kernels(SPKernel *producer, SPKernel *consumer) {
    if (!producer || !consumer || producer == consumer) return false;
    ANEKernel *p = as_ane(producer);
    ANEKernel *c = as_ane(consumer);
    size_t p_elems = ane_aux_output_elem_count(p);
    size_t c_elems = ane_ext_input_elem_count(c);
    if (p_elems == 0 || c_elems == 0 || p_elems < c_elems) return false;
    void *aux = ane_get_aux_output_surface(p);
    if (!aux) return false;
    return ane_bind_ext_input_surface(c, aux);
}

void sp_read_aux_output_f32(SPKernel *k, float *dst, size_t count) {
    ane_read_aux_output_f32(as_ane(k), dst, count);
}

SPKernel *sp_create_obb_3d(int num_boxes, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_obb_3d(num_boxes, dt, half_arena, floor_y, gravity, 900.0f, 32.0f, 16.0f, 900.0f, 28.0f, 14.0f, 0.996f, 0.985f, err_buf, err_size));
}

SPKernel *sp_create_trimesh_capsule_3d(int num_bodies, const SPTriangle3D *tris, int num_tris, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size) {
    if (num_bodies <= 0 || num_bodies > 4096 || num_tris < 0 || num_tris > 65536 || (num_tris > 0 && !tris)) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "Invalid trimesh capsule body or triangle count");
        return NULL;
    }
    std::vector<PhysicsTri3D> tmp;
    if (!copy_tris(tris, num_tris, tmp, err_buf, err_size)) return NULL;
    return as_sp(physics_compile_trimesh_capsule_world_3d(num_bodies, tmp.empty() ? NULL : tmp.data(), num_tris, dt, half_arena, floor_y, gravity, 3800.0f, 55.0f, 900.0f, 24.0f, 0.994f, 0.05f, err_buf, err_size));
}

SPKernel *sp_create_raycast_trimesh_3d(int num_rays, const SPTriangle3D *tris, int num_tris, char *err_buf, size_t err_size) {
    if (num_rays <= 0 || num_rays > 4096 || num_tris < 0 || num_tris > 65536 || (num_tris > 0 && !tris)) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "Invalid raycast trimesh ray or triangle count");
        return NULL;
    }
    std::vector<PhysicsTri3D> tmp;
    if (!copy_tris(tris, num_tris, tmp, err_buf, err_size)) return NULL;
    return as_sp(physics_compile_raycast_trimesh_3d(num_rays, tmp.empty() ? NULL : tmp.data(), num_tris, err_buf, err_size));
}

SPKernel *sp_create_raycast_spheres_3d(int num_slots, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_raycast_batch_3d(num_slots, err_buf, err_size));
}

SPKernel *sp_create_shape_sweeps_3d(int num_slots, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_shape_sweeps_3d(num_slots, err_buf, err_size));
}

SPKernel *sp_create_joints_3d(int num_bodies, const SPJoint3D *joints, int num_joints, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size) {
    if (num_bodies <= 0 || num_bodies > 2048 || num_joints < 0 || num_joints > 1048576 || (num_joints > 0 && !joints)) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "Invalid joint body or joint count");
        return NULL;
    }
    std::vector<PhysicsJoint3D> tmp;
    if (!copy_joints(joints, num_joints, tmp, err_buf, err_size)) return NULL;
    return as_sp(physics_compile_joint_constraints_3d(num_bodies, tmp.empty() ? NULL : tmp.data(), num_joints, dt, half_arena, floor_y, gravity, 800.0f, 16.0f, 480.0f, 0.992f, 0.06f, err_buf, err_size));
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

SPKernel *sp_create_rigid_bodies_cmd_3d(int num_bodies, float dt, float half_arena, float floor_y, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_rigid_bodies_cmd_3d(num_bodies, dt, half_arena, floor_y, 920.0f, 15.0f, 520.0f, 0.995f, 0.055f, err_buf, err_size));
}

SPKernel *sp_create_vehicles_cmd_3d(int num_vehicles, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_vehicles_cmd_3d(num_vehicles, dt, half_arena, floor_y, gravity, 140.0f, 14.0f, 0.55f, 14.0f, 4.5f, 0.35f, 40.0f, err_buf, err_size));
}

SPKernel *sp_create_double_fp16_stack_3d(int num_bodies, int xpbd_iters, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_double_fp16_stack_3d(num_bodies, xpbd_iters, dt, half_arena, floor_y, gravity, 0.996f, err_buf, err_size));
}

SPKernel *sp_create_bitonic_broadphase_3d(int num_bodies, int window_radius, float dt, float half_world, float floor_y, float gravity, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_bitonic_broadphase_3d(num_bodies, window_radius, dt, half_world, floor_y, gravity, 920.0f, 14.0f, 500.0f, 0.995f, err_buf, err_size));
}

SPKernel *sp_create_continuum_25d(int grid_size, int substeps, float dt, float repose_tan, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_continuum_25d(grid_size, substeps, dt, repose_tan, 0.22f, 0.24f, err_buf, err_size));
}

SPKernel *sp_create_material_fracture_3d(int num_bodies, int xpbd_iters, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_material_fracture_3d(num_bodies, xpbd_iters, dt, half_arena, floor_y, gravity, 0.994f, err_buf, err_size));
}

SPKernel *sp_create_peridynamic_shell_25d(int grid_size, int substeps, float break_thresh, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_peridynamic_shell_25d(grid_size, substeps, 0.16f, 0.992f, break_thresh, err_buf, err_size));
}

SPKernel *sp_create_volumetric_fog_3d(int grid_xy, int grid_z, float tau, float buoyancy, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_volumetric_fog_3d(grid_xy, grid_z, tau, buoyancy, 0.997f, err_buf, err_size));
}

SPKernel *sp_create_shockwave_euler_3d(int grid_xy, int grid_z, int substeps, float cfl, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_shockwave_euler_3d(grid_xy, grid_z, substeps, cfl, 1.4f, err_buf, err_size));
}

SPKernel *sp_create_wet_body_film_3d(int grid_size, int substeps, float grav_flow, float evap_rate, float drip_thresh, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_wet_body_film_3d(grid_size, substeps, grav_flow, evap_rate, drip_thresh, err_buf, err_size));
}

SPKernel *sp_create_wet_cloth_3d(int grid_n, int substeps, float dt, float gravity, float wick_rate, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_wet_cloth_3d(grid_n, substeps, dt, 38.0f, gravity, wick_rate, err_buf, err_size));
}

SPKernel *sp_create_wet_hair_3d(int segments, int num_strands, int neighbor_window, int substeps, float dt, float gravity, float clump_strength, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_wet_hair_3d(segments, num_strands, neighbor_window, substeps, dt, gravity, clump_strength, err_buf, err_size));
}

SPKernel *sp_create_acoustic_diffraction_25d(int grid_size, int substeps, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_acoustic_diffraction_25d(grid_size, substeps, 0.22f, 0.996f, err_buf, err_size));
}

SPKernel *sp_create_neural_multigrid_2d(int grid_size, int mode, int post_polish_iters, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_neural_multigrid_2d(grid_size, mode, post_polish_iters, err_buf, err_size));
}

SPKernel *sp_create_qtt_diffusion_128(int rank, int substeps, float alpha, int ns_iters, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_qtt_diffusion_128(rank, substeps, alpha, ns_iters, err_buf, err_size));
}

SPKernel *sp_create_koopman_phnn_coupler(int num_ports, int substeps, float dt, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_koopman_phnn_coupler(num_ports, substeps, dt, err_buf, err_size));
}

SPKernel *sp_create_parareal_fine_batch_2d(int grid_size, int num_slices, int fine_substeps, float alpha, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_parareal_fine_batch_2d(grid_size, num_slices, fine_substeps, alpha, err_buf, err_size));
}

SPKernel *sp_create_parareal_coarse_2d(int grid_size, float alpha_coarse, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_parareal_coarse_2d(grid_size, alpha_coarse, err_buf, err_size));
}

SPKernel *sp_create_radiative_gi_2d(int grid_size, int bounces, float decay, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_radiative_gi_2d(grid_size, bounces, decay, err_buf, err_size));
}

SPKernel *sp_create_gameplay_3d(int num_bodies, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_gameplay_world_3d(num_bodies, dt, half_arena, floor_y, gravity, 950.0f, 34.0f, 520.0f, 0.994f, 0.07f, 18.0f, 0.016f, err_buf, err_size));
}

SPKernel *sp_create_rigid_bodies_3d(int num_bodies, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_rigid_bodies_3d(num_bodies, dt, half_arena, floor_y, gravity, 920.0f, 15.0f, 520.0f, 0.995f, 0.055f, err_buf, err_size));
}

SPKernel *sp_create_particles_3d(int batch_tiles, int grid_h, int grid_w, int substeps, float dt, float half_arena, float floor_y, float gravity, const SPColliderSphere *obstacles, int num_obstacles, char *err_buf, size_t err_size) {
    if (batch_tiles <= 0 || batch_tiles > 64 || grid_h <= 0 || grid_h > 2048 || grid_w <= 0 || grid_w > 2048 ||
        num_obstacles < 0 || (num_obstacles > 0 && !obstacles)) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "Invalid particle dimensions or obstacle array");
        return NULL;
    }
    std::vector<PhysicsColliderSphere> tmp;
    if (!copy_obstacles(obstacles, num_obstacles, tmp, err_buf, err_size)) return NULL;
    return as_sp(physics_compile_particles_massive_3d(batch_tiles, grid_h, grid_w, substeps, dt, half_arena, floor_y, gravity, 4.5f, 0.9f, 7.5f, 0.992f, tmp.empty() ? NULL : tmp.data(), (int)tmp.size(), err_buf, err_size));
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

SPKernel *sp_create_wave_cmd_2d(int size, int substeps, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_wave_cmd_2d(size, substeps, 0.996f, 0.22f, err_buf, err_size));
}

SPKernel *sp_create_pond_wave_2d(int size, int substeps, float damping, float c2, float ripple_power, float ripple_radius, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_pond_wave_2d(size, substeps, damping, c2, ripple_power, ripple_radius, err_buf, err_size));
}

SPKernel *sp_create_foliage_drift_3d(int grid_h, int grid_w, const SPFoliageConfig *cfg, const SPFoliageSpec *specs, int num_specs, char *err_buf, size_t err_size) {
    if (!cfg || !specs || num_specs <= 0 || num_specs > 262144) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "Invalid foliage drift config or specs");
        return NULL;
    }
    PhysicsFoliageConfig pc{};
    pc.dt = cfg->dt;
    pc.pondCx = cfg->pond_cx; pc.pondCz = cfg->pond_cz;
    pc.pondRx = cfg->pond_rx; pc.pondRz = cfg->pond_rz;
    pc.waterY = cfg->water_y;
    pc.waveHalfExtent = cfg->wave_half_extent;
    pc.bankBaseY = cfg->bank_base_y;
    pc.bridgeHalfX = cfg->bridge_half_x;
    pc.bridgeHalfZ = cfg->bridge_half_z;
    pc.bridgeBaseY = cfg->bridge_base_y;
    pc.bridgeArchY = cfg->bridge_arch_y;
    pc.worldHalfX = cfg->world_half_x;
    pc.worldHalfZ = cfg->world_half_z;
    pc.airDrag = cfg->air_drag;
    pc.waterDriftScale = cfg->water_drift_scale;

    std::vector<PhysicsFoliageSpec> ps;
    try {
        ps.resize((size_t)num_specs);
    } catch (const std::bad_alloc &) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "Out of memory copying foliage specs");
        return NULL;
    }
    for (int i = 0; i < num_specs; i++) {
        ps[(size_t)i].spawnX = specs[i].spawn_x;
        ps[(size_t)i].spawnY = specs[i].spawn_y;
        ps[(size_t)i].spawnZ = specs[i].spawn_z;
        ps[(size_t)i].fallSpeed = specs[i].fall_speed;
        ps[(size_t)i].flutterAmp = specs[i].flutter_amp;
        ps[(size_t)i].flutterFreq = specs[i].flutter_freq;
        ps[(size_t)i].windDrag = specs[i].wind_drag;
        ps[(size_t)i].phase = specs[i].phase;
        ps[(size_t)i].settleLifetime = specs[i].settle_lifetime;
        ps[(size_t)i].liftThreshold = specs[i].lift_threshold;
    }
    return as_sp(physics_compile_foliage_drift_3d(grid_h, grid_w, &pc, ps.data(), num_specs, err_buf, err_size));
}

SPCharacterMotionConfig sp_character_motion_config_default(void) {
    SPCharacterMotionConfig c;
    memset(&c, 0, sizeof(c));
    c.dt = 1.0f / 60.0f;
    c.gravity = 20.0f;
    c.half_arena = 256.0f;
    c.base_speed = 6.0f;
    c.ground_accel = 28.0f;
    c.ground_brake = 34.0f;
    c.air_accel = 10.0f;
    c.air_drag = 0.35f;
    c.jump_velocity = 8.0f;
    c.double_jump_velocity = 7.2f;
    c.max_air_jumps = 1.0f;
    c.min_walkable_ny = 0.67f;
    c.slope_uphill_penalty = 0.35f;
    c.min_uphill_scale = 0.50f;
    c.dodge_speed = 11.5f;
    c.dodge_duration = 0.25f;
    c.dodge_drag = 7.0f;
    c.lunge_speed = 14.5f;
    c.lunge_duration = 0.50f;
    c.lunge_drag = 3.8f;
    c.water_drag = 5.5f;
    c.water_speed_penalty = 0.45f;
    return c;
}

SPCombatDynamicsConfig sp_combat_dynamics_config_default(void) {
    SPCombatDynamicsConfig c;
    memset(&c, 0, sizeof(c));
    c.dt = 1.0f / 60.0f;
    c.gravity = 22.0f;
    c.half_arena = 256.0f;
    c.knockback_speed = 7.5f;
    c.knockback_duration = 0.50f;
    c.knockback_friction = 8.5f;
    c.pull_max_speed = 14.0f;
    c.pull_duration = 0.50f;
    c.pull_stop_radius = 1.20f;
    c.launch_horiz_speed = 6.0f;
    c.launch_vert_speed = 9.5f;
    c.launch_recovery_duration = 1.0f;
    c.launch_land_friction = 0.35f;
    c.air_drag = 0.25f;
    c.parry_recoil_speed = 6.5f;
    c.parry_stagger_duration = 0.62f;
    c.ribbon_stiffness = 55.0f;
    c.ribbon_damping = 11.0f;
    c.ribbon_coupling = 0.45f;
    c.ribbon_gravity = 2.5f;
    c.ribbon_max_len = 1.50f;
    return c;
}

SPWeatherSimConfig sp_weather_sim_config_default(void) {
    SPWeatherSimConfig c;
    memset(&c, 0, sizeof(c));
    c.dt = 1.0f / 60.0f;
    c.domain_half_xz = 24.0f;
    c.domain_height = 20.0f;
    c.ground_y = 0.0f;
    c.rain_fall_speed = 14.0f;
    c.snow_fall_speed = 1.6f;
    c.hail_fall_speed = 22.0f;
    c.hail_bounce = 0.42f;
    c.air_drag = 1.2f;
    c.gust_turbulence = 2.2f;
    c.tornado_swirl = 18.0f;
    c.tornado_updraft = 12.0f;
    c.wetness_rate = 0.18f;
    c.dry_rate = 0.06f;
    c.snow_accum_rate = 0.12f;
    c.snow_melt_rate = 0.10f;
    c.drought_rate = 0.08f;
    c.charge_rate = 0.55f;
    c.blend_rate = 2.5f;
    return c;
}

SPEcosystemBoidsConfig sp_ecosystem_boids_config_default(void) {
    SPEcosystemBoidsConfig c;
    memset(&c, 0, sizeof(c));
    c.dt = 1.0f / 60.0f;
    c.half_world = 256.0f;
    c.aerial_speed = 7.5f;
    c.aquatic_speed = 2.2f;
    c.insect_speed = 2.8f;
    c.land_speed = 3.8f;
    c.max_accel = 12.0f;
    c.tether_stiffness = 2.4f;
    c.orbit_strength = 1.6f;
    c.flee_radius = 9.0f;
    c.flee_strength = 10.0f;
    c.curiosity_strength = 4.5f;
    c.shelter_strength = 4.5f;
    c.aerial_min_y = 4.0f;
    c.aerial_max_y = 22.0f;
    c.aquatic_min_y = -2.2f;
    c.aquatic_max_y = -0.15f;
    c.insect_min_y = 0.35f;
    c.insect_max_y = 3.5f;
    c.land_max_y = 0.35f;
    c.phase_rate = 6.0f;
    return c;
}

static inline PhysicsCharacterMotionConfig to_phys_char_motion(const SPCharacterMotionConfig &c) {
    PhysicsCharacterMotionConfig p;
    memcpy(&p, &c, sizeof(p));
    return p;
}

static inline PhysicsCombatDynamicsConfig to_phys_combat_dyn(const SPCombatDynamicsConfig &c) {
    PhysicsCombatDynamicsConfig p;
    memcpy(&p, &c, sizeof(p));
    return p;
}

static inline PhysicsWeatherSimConfig to_phys_weather_sim(const SPWeatherSimConfig &c) {
    PhysicsWeatherSimConfig p;
    memcpy(&p, &c, sizeof(p));
    return p;
}

static inline PhysicsEcosystemBoidsConfig to_phys_ecosystem_boids(const SPEcosystemBoidsConfig &c) {
    PhysicsEcosystemBoidsConfig p;
    memcpy(&p, &c, sizeof(p));
    return p;
}

SPKernel *sp_create_character_motion_3d(int grid_h, int grid_w, const SPCharacterMotionConfig *cfg, char *err_buf, size_t err_size) {
    SPCharacterMotionConfig local = cfg ? *cfg : sp_character_motion_config_default();
    PhysicsCharacterMotionConfig pc = to_phys_char_motion(local);
    return as_sp(physics_compile_character_motion_3d(grid_h, grid_w, &pc, err_buf, err_size));
}

SPKernel *sp_create_combat_dynamics_3d(int grid_h, int grid_w, const SPCombatDynamicsConfig *cfg, char *err_buf, size_t err_size) {
    SPCombatDynamicsConfig local = cfg ? *cfg : sp_combat_dynamics_config_default();
    PhysicsCombatDynamicsConfig pc = to_phys_combat_dyn(local);
    return as_sp(physics_compile_combat_dynamics_3d(grid_h, grid_w, &pc, err_buf, err_size));
}

SPKernel *sp_create_weather_sim_3d(int grid_h, int grid_w, const SPWeatherSimConfig *cfg, char *err_buf, size_t err_size) {
    SPWeatherSimConfig local = cfg ? *cfg : sp_weather_sim_config_default();
    PhysicsWeatherSimConfig pc = to_phys_weather_sim(local);
    return as_sp(physics_compile_weather_sim_3d(grid_h, grid_w, &pc, err_buf, err_size));
}

SPKernel *sp_create_ecosystem_boids_3d(int grid_h, int grid_w, const SPEcosystemBoidsConfig *cfg, char *err_buf, size_t err_size) {
    SPEcosystemBoidsConfig local = cfg ? *cfg : sp_ecosystem_boids_config_default();
    PhysicsEcosystemBoidsConfig pc = to_phys_ecosystem_boids(local);
    return as_sp(physics_compile_ecosystem_boids_3d(grid_h, grid_w, &pc, err_buf, err_size));
}

SPKernel *sp_create_blast_2d(int size, int substeps, char *err_buf, size_t err_size) {
    return as_sp(physics_compile_destruction_blast(size, substeps, 0.72f, 0.85f, err_buf, err_size));
}

SPTiledWorld *sp_tiled_create(int grid_x, int grid_z, int bodies_per_tile, float tile_span, float dt, float floor_y, float gravity, char *err_buf, size_t err_size) {
    if (grid_x < 1 || grid_z < 1 || bodies_per_tile < 1 || !isfinite(tile_span) || tile_span <= 0.0f ||
        !isfinite(dt) || dt <= 0.0f || dt > 0.25f || !isfinite(floor_y) || !isfinite(gravity) ||
        fabsf(floor_y) > 1000.0f || fabsf(gravity) > 1000.0f) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "Invalid SPTiledWorld parameters");
        return NULL;
    }
    if ((long long)grid_x * (long long)grid_z > 64 || bodies_per_tile > 4096) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "SPTiledWorld tile or body count out of range");
        return NULL;
    }
    int gx = grid_x;
    int gz = grid_z;
    int k = gx * gz;
    int b = ((bodies_per_tile + 31) / 32) * 32;
    if (b < 32) b = 32;
    float halfArena = fmaxf((float)gx, (float)gz) * tile_span * 0.5f;
    if (!isfinite(halfArena) || halfArena <= 0.0f || halfArena > 30000.0f) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "SPTiledWorld world span exceeds FP16 range");
        return NULL;
    }
    float parkY = floor_y - 50.0f;
    ANEKernel *kern = physics_compile_spatial_tiled_3d(k, b, dt, halfArena, floor_y, gravity, 920.0f, 14.0f, 500.0f, 0.995f, 0.055f, err_buf, err_size);
    if (!kern) return NULL;
    __fp16 *p = ane_lock_state_fp16(kern, false);
    if (!p) {
        ane_destroy_kernel(kern);
        if (err_buf && err_size) snprintf(err_buf, err_size, "Failed to lock SPTiledWorld state");
        return NULL;
    }
    memset(p, 0, ane_state_elem_count(kern) * sizeof(__fp16));
    for (int t = 0; t < k; t++) {
        __fp16 *tp = p + (size_t)t * 8 * b;
        for (int i = 0; i < b; i++) tp[1 * b + i] = (__fp16)parkY;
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
    w->parkY = parkY;
    return w;
}

void sp_tiled_destroy(SPTiledWorld *w) {
    if (!w) return;
    if (w->kernel) ane_destroy_kernel(w->kernel);
    delete w;
}

bool sp_tiled_set_body(SPTiledWorld *w, int tile_idx, int slot, float wx, float wy, float wz, float vx, float vy, float vz, float radius, float inv_mass) {
    if (!w || tile_idx < 0 || tile_idx >= w->numTiles || slot < 0 || slot >= w->bodiesPerTile) return false;
    if (!isfinite(wx) || !isfinite(wy) || !isfinite(wz) || !isfinite(vx) || !isfinite(vy) || !isfinite(vz) ||
        !isfinite(radius) || !isfinite(inv_mass) || radius < 0.0f || inv_mass < 0.0f ||
        fabsf(wx) > 65000.0f || fabsf(wy) > 65000.0f || fabsf(wz) > 65000.0f ||
        fabsf(vx) > 65000.0f || fabsf(vy) > 65000.0f || fabsf(vz) > 65000.0f ||
        radius > 65000.0f || inv_mass > 65000.0f) return false;
    int b = w->bodiesPerTile;
    __fp16 *p = ane_lock_state_fp16(w->kernel, false);
    if (!p) return false;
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
    if (!p) return false;
    const __fp16 *tp = p + (size_t)tile_idx * 8 * b;
    if (out_pos) { out_pos[0] = (float)tp[0 * b + slot]; out_pos[1] = (float)tp[1 * b + slot]; out_pos[2] = (float)tp[2 * b + slot]; }
    if (out_vel) { out_vel[0] = (float)tp[3 * b + slot]; out_vel[1] = (float)tp[4 * b + slot]; out_vel[2] = (float)tp[5 * b + slot]; }
    if (out_radius) *out_radius = (float)tp[6 * b + slot];
    if (out_inv_mass) *out_inv_mass = (float)tp[7 * b + slot];
    ane_unlock_state_fp16(w->kernel, true);
    return true;
}

double sp_tiled_step(SPTiledWorld *w, int *out_migrated, char *err_buf, size_t err_size) {
    if (out_migrated) *out_migrated = 0;
    if (!w) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "Null SPTiledWorld handle");
        return -1.0;
    }
    double us = ane_step(w->kernel, err_buf, err_size);
    if (us < 0.0) return us;

    int moved = 0;
    int b = w->bodiesPerTile;
    __fp16 *p = ane_lock_state_fp16(w->kernel, false);
    if (!p) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "Failed to lock SPTiledWorld state for migration");
        return -1.0;
    }
    int freeCursor[64];
    memset(freeCursor, 0, sizeof(freeCursor));
    for (int t = 0; t < w->numTiles; t++) {
        __fp16 *tp = p + (size_t)t * 8 * b;
        for (int i = 0; i < b; i++) {
            float rad = (float)tp[6 * b + i];
            float invM = (float)tp[7 * b + i];
            if (!isfinite(rad) || !isfinite(invM) || rad <= 0.001f || invM <= 0.001f) continue;
            float x = (float)tp[0 * b + i];
            float z = (float)tp[2 * b + i];
            if (!isfinite(x) || !isfinite(z)) continue;
            float fx = floorf((x + w->halfWorldX) / w->tileSpan);
            float fz = floorf((z + w->halfWorldZ) / w->tileSpan);
            int gx = (fx < 0.0f) ? 0 : ((fx >= (float)w->gridX) ? (w->gridX - 1) : (int)fx);
            int gz = (fz < 0.0f) ? 0 : ((fz >= (float)w->gridZ) ? (w->gridZ - 1) : (int)fz);
            int dstT = gz * w->gridX + gx;
            if (dstT == t) continue;

            __fp16 *dp = p + (size_t)dstT * 8 * b;
            int startJ = (dstT >= 0 && dstT < 64) ? freeCursor[dstT] : 0;
            int foundJ = -1;
            for (int probe = 0; probe < b; probe++) {
                int j = (startJ + probe) % b;
                if ((float)dp[6 * b + j] <= 0.001f) {
                    foundJ = j;
                    break;
                }
            }
            if (foundJ >= 0) {
                for (int c = 0; c < 8; c++) dp[c * b + foundJ] = tp[c * b + i];
                tp[0 * b + i] = (__fp16)0.0f;
                tp[1 * b + i] = (__fp16)w->parkY;
                tp[2 * b + i] = (__fp16)0.0f;
                tp[3 * b + i] = (__fp16)0.0f; tp[4 * b + i] = (__fp16)0.0f; tp[5 * b + i] = (__fp16)0.0f;
                tp[6 * b + i] = (__fp16)0.0f; tp[7 * b + i] = (__fp16)0.0f;
                if (dstT >= 0 && dstT < 64) freeCursor[dstT] = (foundJ + 1) % b;
                moved++;
            }
        }
    }
    ane_unlock_state_fp16(w->kernel, false);
    if (out_migrated) *out_migrated = moved;
    return us;
}

SPKernel *sp_tiled_kernel(SPTiledWorld *w) { return w ? as_sp(w->kernel) : NULL; }

SPParticleStream *sp_particle_stream_create(int num_chunks, int batch_tiles, int grid_h, int grid_w, int substeps, float dt, float half_arena, float floor_y, float gravity, const SPColliderSphere *obstacles, int num_obstacles, char *err_buf, size_t err_size) {
    if (num_chunks < 1 || batch_tiles < 1 || grid_h < 1 || grid_w < 1 || substeps < 1 || num_obstacles < 0 ||
        (num_obstacles > 0 && !obstacles) || !isfinite(dt) || dt <= 0.0f ||
        !isfinite(half_arena) || half_arena <= 0.0f || half_arena > 30000.0f ||
        !isfinite(floor_y) || !isfinite(gravity)) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "Invalid SPParticleStream parameters");
        return NULL;
    }
    std::vector<PhysicsColliderSphere> obsCopy;
    if (!copy_obstacles(obstacles, num_obstacles, obsCopy, err_buf, err_size)) return NULL;
    SPParticleStream *ps = new SPParticleStream();
    ps->particlesPerChunk = 0;
    for (int i = 0; i < num_chunks; i++) {
        ANEKernel *k = physics_compile_particles_massive_3d(batch_tiles, grid_h, grid_w, substeps, dt, half_arena, floor_y, gravity, 4.5f, 0.9f, 7.5f, 0.992f, obsCopy.empty() ? NULL : obsCopy.data(), (int)obsCopy.size(), err_buf, err_size);
        if (!k) {
            sp_particle_stream_destroy(ps);
            return NULL;
        }
        if (i == 0) ps->particlesPerChunk = ane_state_elem_count(k) / 6;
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
    if (!ps || ps->chunks.empty()) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "Invalid SPParticleStream");
        return -1.0;
    }
    double totalUs = 0.0;
    size_t n = ps->chunks.size();
    for (size_t i = 0; i < n; i += 2) {
        if (i + 1 < n) {
            double u0 = 0.0, u1 = 0.0;
            double w = ane_step_dual(ps->chunks[i], ps->chunks[i + 1], &u0, &u1);
            if (w < 0.0) {
                if (err_buf && err_size) snprintf(err_buf, err_size, "Dual-ANE particle chunk evaluation failed");
                return w;
            }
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

struct SPWorldBus {
    SPSceneManifest manifest;
    ANEKernel *kernels[SP_MOD_COUNT];
    void *cmdRing[8];
    int cmdRingIdx;
    int numANEs;
};

SPSceneManifest sp_scene_manifest_default(uint32_t module_mask) {
    SPSceneManifest m;
    memset(&m, 0, sizeof(m));
    m.module_mask = module_mask;
    m.dt = 1.0f / 120.0f;
    m.half_arena = 5.2f;
    m.floor_y = -2.5f;
    m.gravity = 9.8f;
    m.rigid_bodies = 256;
    m.xpbd_bodies = 64;
    m.xpbd_iters = 2;
    m.obb_boxes = 64;
    m.vehicles = 32;
    m.neural_bodies = 256;
    m.particle_batch = 1;
    m.particle_grid = 256;
    m.hair_strands = 256;
    m.hair_segments = 32;
    m.fluid_size = 128;
    m.blast_size = 128;
    return m;
}

static ANEKernel *compile_bus_module(const SPSceneManifest &m, SPModuleKind mod, void *cmdSurf, char *err_buf, size_t err_size) {
    ANEKernel *k = NULL;
    bool needsCmd = false;
    switch (mod) {
        case SP_MOD_RIGID_CMD:
            k = physics_compile_rigid_bodies_cmd_3d(m.rigid_bodies, m.dt, m.half_arena, m.floor_y, 920.0f, 15.0f, 520.0f, 0.995f, 0.055f, err_buf, err_size);
            needsCmd = true;
            break;
        case SP_MOD_XPBD_BREAKABLE:
            k = physics_compile_xpbd_breakable_3d(m.xpbd_bodies, m.xpbd_iters, m.dt, m.half_arena, m.floor_y, m.gravity, 0.25f, 0.45f, 0.992f, err_buf, err_size);
            break;
        case SP_MOD_OBB:
            k = physics_compile_obb_3d(m.obb_boxes, m.dt, m.half_arena, m.floor_y, m.gravity, 900.0f, 32.0f, 16.0f, 900.0f, 28.0f, 14.0f, 0.996f, 0.985f, err_buf, err_size);
            break;
        case SP_MOD_VEHICLES_CMD:
            k = physics_compile_vehicles_cmd_3d(m.vehicles, m.dt, m.half_arena, m.floor_y, m.gravity, 140.0f, 14.0f, 0.55f, 14.0f, 4.5f, 0.35f, 40.0f, err_buf, err_size);
            needsCmd = true;
            break;
        case SP_MOD_NEURAL_SDF:
            k = physics_compile_neural_sdf_world_3d(m.neural_bodies, m.dt, m.half_arena, m.gravity, 650.0f, 18.0f, 700.0f, 14.0f, 0.994f, err_buf, err_size);
            break;
        case SP_MOD_PARTICLES:
            k = physics_compile_particles_massive_3d(m.particle_batch, m.particle_grid, m.particle_grid, 4, m.dt, m.half_arena, m.floor_y, m.gravity, 4.5f, 0.9f, 7.5f, 0.992f, NULL, 0, err_buf, err_size);
            break;
        case SP_MOD_HAIR:
            k = physics_compile_hair_strands(m.hair_segments, m.hair_strands, 8, m.dt, 38.0f, 8.0f, 0.990f, m.gravity, 0.45f, 0.30f, err_buf, err_size);
            break;
        case SP_MOD_FLUID:
            k = physics_compile_fluid_navier_stokes(m.fluid_size, 4, m.dt, 0.025f, 0.995f, 0.16f, err_buf, err_size);
            break;
        case SP_MOD_BLAST:
            k = physics_compile_destruction_blast(m.blast_size, 4, 0.72f, 0.85f, err_buf, err_size);
            break;
        case SP_MOD_CLOTH:
            k = physics_compile_cloth_mesh(64, 6, m.dt, 42.0f, 0.991f, m.gravity, 0.28f, err_buf, err_size);
            break;
        case SP_MOD_SOFTBODY:
            k = physics_compile_softbody_3d(6, m.dt, 34.0f, 0.991f, m.gravity, m.floor_y, err_buf, err_size);
            break;
        case SP_MOD_WAVE:
            k = physics_compile_wave_tank(m.blast_size, 8, 0.996f, 0.22f, err_buf, err_size);
            break;
        case SP_MOD_NBODY:
            k = physics_compile_nbody_gravity_3d(256, m.dt, 1.2f, 0.22f, 0.9996f, err_buf, err_size);
            break;
        case SP_MOD_RAGDOLLS:
            k = physics_compile_ragdoll_swarm_3d(32, m.dt, m.half_arena, m.floor_y, m.gravity, 340.0f, 850.0f, 16.0f, 520.0f, err_buf, err_size);
            break;
        case SP_MOD_CCD_BULLETS:
            k = physics_compile_ccd_bullets_3d(64, m.dt, 0.35f, err_buf, err_size);
            break;
        case SP_MOD_DYNAMIC_TRIMESH:
            k = physics_compile_dynamic_trimesh_3d(64, m.dt, m.half_arena, m.floor_y, m.gravity, 3600.0f, 50.0f, 900.0f, 20.0f, 0.995f, err_buf, err_size);
            break;
        case SP_MOD_DOUBLE_FP16_STACK:
            k = physics_compile_double_fp16_stack_3d(64, 4, m.dt, m.half_arena, m.floor_y, m.gravity, 0.996f, err_buf, err_size);
            break;
        case SP_MOD_BITONIC_BROADPHASE:
            k = physics_compile_bitonic_broadphase_3d(256, 16, m.dt, 16.0f, m.floor_y, m.gravity, 920.0f, 14.0f, 500.0f, 0.995f, err_buf, err_size);
            break;
        case SP_MOD_CONTINUUM_25D:
            k = physics_compile_continuum_25d(128, 4, m.dt, 0.6745f, 0.22f, 0.24f, err_buf, err_size);
            needsCmd = true;
            break;
        case SP_MOD_MATERIAL_FRACTURE:
            k = physics_compile_material_fracture_3d(64, 2, m.dt, m.half_arena, m.floor_y, m.gravity, 0.994f, err_buf, err_size);
            break;
        case SP_MOD_PERIDYNAMIC_SHELL:
            k = physics_compile_peridynamic_shell_25d(64, 6, 0.16f, 0.992f, 0.35f, err_buf, err_size);
            break;
        case SP_MOD_VOLUMETRIC_FOG_3D:
            k = physics_compile_volumetric_fog_3d(64, 8, 0.72f, 0.04f, 0.997f, err_buf, err_size);
            needsCmd = true;
            break;
        case SP_MOD_SHOCKWAVE_EULER_3D:
            k = physics_compile_shockwave_euler_3d(64, 8, 4, 0.28f, 1.4f, err_buf, err_size);
            break;
        case SP_MOD_WET_BODY_FILM:
            k = physics_compile_wet_body_film_3d(64, 4, 0.24f, 0.0008f, 0.90f, err_buf, err_size);
            break;
        case SP_MOD_WET_CLOTH:
            k = physics_compile_wet_cloth_3d(64, 6, m.dt, 38.0f, m.gravity, 0.24f, err_buf, err_size);
            break;
        case SP_MOD_WET_HAIR:
            k = physics_compile_wet_hair_3d(16, 256, 6, 4, m.dt, m.gravity, 45.0f, err_buf, err_size);
            needsCmd = true;
            break;
        case SP_MOD_ACOUSTIC_DIFFRACTION:
            k = physics_compile_acoustic_diffraction_25d(128, 8, 0.22f, 0.996f, err_buf, err_size);
            break;
        case SP_MOD_NEURAL_MULTIGRID:
            k = physics_compile_neural_multigrid_2d(128, 1, 4, err_buf, err_size);
            break;
        case SP_MOD_QTT_DIFFUSION_128:
            k = physics_compile_qtt_diffusion_128(16, 8, 0.16f, 6, err_buf, err_size);
            break;
        case SP_MOD_KOOPMAN_PHNN:
            k = physics_compile_koopman_phnn_coupler(128, 4, m.dt, err_buf, err_size);
            needsCmd = true;
            break;
        case SP_MOD_PARAREAL_FINE:
            k = physics_compile_parareal_fine_batch_2d(64, 4, 8, 0.15f, err_buf, err_size);
            break;
        case SP_MOD_RADIATIVE_GI:
            k = physics_compile_radiative_gi_2d(64, 8, 0.985f, err_buf, err_size);
            break;
        case SP_MOD_CHARACTER_MOTION_3D: {
            SPCharacterMotionConfig cm = sp_character_motion_config_default();
            cm.dt = fminf(fmaxf(m.dt, 1e-4f), 0.25f);
            cm.gravity = fminf(fabsf(m.gravity), 100.0f);
            cm.half_arena = fminf(fmaxf(m.half_arena, 1.0f), 4096.0f);
            PhysicsCharacterMotionConfig pcm = to_phys_char_motion(cm);
            k = physics_compile_character_motion_3d(16, 32, &pcm, err_buf, err_size);
            needsCmd = true;
            break;
        }
        case SP_MOD_COMBAT_DYNAMICS_3D: {
            SPCombatDynamicsConfig cd = sp_combat_dynamics_config_default();
            cd.dt = fminf(fmaxf(m.dt, 1e-4f), 0.25f);
            cd.gravity = fminf(fabsf(m.gravity), 100.0f);
            cd.half_arena = fminf(fmaxf(m.half_arena, 1.0f), 4096.0f);
            PhysicsCombatDynamicsConfig pcd = to_phys_combat_dyn(cd);
            k = physics_compile_combat_dynamics_3d(16, 32, &pcd, err_buf, err_size);
            needsCmd = true;
            break;
        }
        case SP_MOD_WEATHER_SIM_3D: {
            SPWeatherSimConfig ws = sp_weather_sim_config_default();
            ws.dt = fminf(fmaxf(m.dt, 1e-4f), 0.25f);
            ws.ground_y = fminf(fmaxf(m.floor_y, -256.0f), 256.0f);
            PhysicsWeatherSimConfig pws = to_phys_weather_sim(ws);
            k = physics_compile_weather_sim_3d(16, 32, &pws, err_buf, err_size);
            needsCmd = true;
            break;
        }
        case SP_MOD_ECOSYSTEM_BOIDS_3D: {
            SPEcosystemBoidsConfig eb = sp_ecosystem_boids_config_default();
            eb.dt = fminf(fmaxf(m.dt, 1e-4f), 0.25f);
            eb.half_world = fminf(fmaxf(m.half_arena, 4.0f), 4096.0f);
            PhysicsEcosystemBoidsConfig peb = to_phys_ecosystem_boids(eb);
            k = physics_compile_ecosystem_boids_3d(16, 32, &peb, err_buf, err_size);
            needsCmd = true;
            break;
        }
        default:
            break;
    }
    if (k && needsCmd && cmdSurf && !ane_bind_shared_cmd_surface(k, cmdSurf)) {
        ane_destroy_kernel(k);
        if (err_buf && err_size) snprintf(err_buf, err_size, "Failed to bind shared command surface for bus module");
        return NULL;
    }
    return k;
}

SPWorldBus *sp_bus_create(const SPSceneManifest *manifest, char *err_buf, size_t err_size) {
    if (!ane_init_runtime()) {
        ANERuntimeCaps caps = ane_get_runtime_caps();
        if (err_buf && err_size) {
#if TARGET_OS_IPHONE
            const char *fallbackMsg = "CoreML Apple Neural Engine backend unavailable";
#else
            const char *fallbackMsg = "AppleNeuralEngine.framework unavailable";
#endif
            snprintf(err_buf, err_size, "%s",
                caps.diagnostic[0] ? caps.diagnostic : fallbackMsg);
        }
        return NULL;
    }
    SPWorldBus *bus = new SPWorldBus();
    memset(bus->kernels, 0, sizeof(bus->kernels));
    memset(bus->cmdRing, 0, sizeof(bus->cmdRing));
    SPSceneManifest def = sp_scene_manifest_default(0);
    bus->manifest = manifest ? *manifest : def;
    if (!isfinite(bus->manifest.dt) || bus->manifest.dt <= 0.0f) bus->manifest.dt = def.dt;
    if (!isfinite(bus->manifest.half_arena) || bus->manifest.half_arena <= 0.0f) bus->manifest.half_arena = def.half_arena;
    if (!isfinite(bus->manifest.floor_y)) bus->manifest.floor_y = def.floor_y;
    if (!isfinite(bus->manifest.gravity)) bus->manifest.gravity = def.gravity;
    if (bus->manifest.rigid_bodies <= 0) bus->manifest.rigid_bodies = def.rigid_bodies;
    if (bus->manifest.xpbd_bodies <= 0) bus->manifest.xpbd_bodies = def.xpbd_bodies;
    if (bus->manifest.xpbd_iters <= 0) bus->manifest.xpbd_iters = def.xpbd_iters;
    if (bus->manifest.obb_boxes <= 0) bus->manifest.obb_boxes = def.obb_boxes;
    if (bus->manifest.vehicles <= 0) bus->manifest.vehicles = def.vehicles;
    if (bus->manifest.neural_bodies <= 0) bus->manifest.neural_bodies = def.neural_bodies;
    if (bus->manifest.particle_batch <= 0) bus->manifest.particle_batch = def.particle_batch;
    if (bus->manifest.particle_grid <= 0) bus->manifest.particle_grid = def.particle_grid;
    if (bus->manifest.hair_strands <= 0) bus->manifest.hair_strands = def.hair_strands;
    if (bus->manifest.hair_segments <= 0) bus->manifest.hair_segments = def.hair_segments;
    if (bus->manifest.fluid_size <= 0) bus->manifest.fluid_size = def.fluid_size;
    if (bus->manifest.blast_size <= 0) bus->manifest.blast_size = def.blast_size;
    bus->cmdRingIdx = 0;
    for (int r = 0; r < 8; r++) {
        bus->cmdRing[r] = ane_create_cmd_surface(32);
        if (!bus->cmdRing[r]) {
            sp_bus_destroy(bus);
            if (err_buf && err_size) snprintf(err_buf, err_size, "Failed to allocate SPWorldBus command surface");
            return NULL;
        }
    }
    ANEHardwareInfo hw = ane_query_hardware_info();
    bus->numANEs = hw.numANEs > 0 ? hw.numANEs : 1;

    SPCommandPacket defCmd;
    memset(&defCmd, 0, sizeof(defCmd));
    defCmd.gravity_y = -bus->manifest.gravity;
    defCmd.dt_scale = 1.0f;
    float defPkt[16];
    pack_cmd_packet(&defCmd, defPkt);
    if (!ane_write_cmd_surface_f32(bus->cmdRing[0], defPkt, 16)) {
        sp_bus_destroy(bus);
        if (err_buf && err_size) snprintf(err_buf, err_size, "Failed to initialize SPWorldBus command surface");
        return NULL;
    }

    for (int i = 0; i < SP_MOD_COUNT && i < 32; i++) {
        if (bus->manifest.module_mask & (1u << i)) {
            if (!sp_bus_load_module(bus, (SPModuleKind)i, err_buf, err_size)) {
                sp_bus_destroy(bus);
                return NULL;
            }
        }
    }
    return bus;
}

void sp_bus_destroy(SPWorldBus *bus) {
    if (!bus) return;
    for (int i = 0; i < SP_MOD_COUNT; i++) {
        if (bus->kernels[i]) ane_destroy_kernel(bus->kernels[i]);
    }
    for (int r = 0; r < 8; r++) {
        if (bus->cmdRing[r]) ane_release_cmd_surface(bus->cmdRing[r]);
    }
    delete bus;
}

bool sp_bus_load_module(SPWorldBus *bus, SPModuleKind mod, char *err_buf, size_t err_size) {
    if (!bus || mod < 0 || mod >= SP_MOD_COUNT) {
        if (err_buf && err_size) snprintf(err_buf, err_size, !bus ? "Null SPWorldBus handle" : "Invalid SPModuleKind");
        return false;
    }
    if (bus->kernels[mod]) return true;
    ANEKernel *k = compile_bus_module(bus->manifest, mod, bus->cmdRing[bus->cmdRingIdx], err_buf, err_size);
    if (!k) return false;
    bus->kernels[mod] = k;
    return true;
}

void sp_bus_unload_module(SPWorldBus *bus, SPModuleKind mod) {
    if (!bus || mod < 0 || mod >= SP_MOD_COUNT) return;
    if (bus->kernels[mod]) {
        ane_destroy_kernel(bus->kernels[mod]);
        bus->kernels[mod] = NULL;
    }
}

bool sp_bus_is_loaded(const SPWorldBus *bus, SPModuleKind mod) {
    if (!bus || mod < 0 || mod >= SP_MOD_COUNT) return false;
    return bus->kernels[mod] != NULL;
}

SPKernel *sp_bus_get_kernel(const SPWorldBus *bus, SPModuleKind mod) {
    if (!bus || mod < 0 || mod >= SP_MOD_COUNT) return NULL;
    return as_sp(bus->kernels[mod]);
}

int sp_bus_active_module_count(const SPWorldBus *bus) {
    if (!bus) return 0;
    int c = 0;
    for (int i = 0; i < SP_MOD_COUNT; i++) if (bus->kernels[i]) c++;
    return c;
}

int sp_bus_lane_capacity(const SPWorldBus *bus) {
    return (bus && bus->numANEs > 0) ? bus->numANEs : 0;
}

void sp_bus_set_command(SPWorldBus *bus, const SPCommandPacket *cmd) {
    if (!bus || !cmd) return;
    int nextIdx = (bus->cmdRingIdx + 1) & 7;
    void *surf = bus->cmdRing[nextIdx];
    float pkt[16];
    pack_cmd_packet(cmd, pkt);
    if (!ane_write_cmd_surface_f32(surf, pkt, 16)) return;
    bus->cmdRingIdx = nextIdx;
    for (int i = 0; i < SP_MOD_COUNT; i++) {
        if (bus->kernels[i]) (void)ane_bind_shared_cmd_surface(bus->kernels[i], surf);
    }
}

static bool validate_bus_lane_batch(
    const SPWorldBus *bus,
    const SPBusLaneDispatch *lanes,
    int num_lanes,
    void *gpu_done_ev,
    uint64_t gpu_wait_val,
    char *err_buf,
    size_t err_size
) {
    if (!bus || num_lanes < 0 || (num_lanes > 0 && !lanes)) {
        if (err_buf && err_size) snprintf(err_buf, err_size, "Invalid SPWorldBus or lane dispatch array");
        return false;
    }
    struct SeqAccum {
        uint64_t *seqPtr;
        uint64_t totalSteps;
    };
    SeqAccum stackAccums[SP_MOD_COUNT];
    int stackAccumCount = 0;
    std::vector<SeqAccum> heapAccums;
    bool hasActiveLane = false;
    for (int i = 0; i < num_lanes; i++) {
        if (lanes[i].steps < 0) {
            if (err_buf && err_size) snprintf(err_buf, err_size, "Lane %d has negative step count", i);
            return false;
        }
        if (lanes[i].steps == 0) continue;
        hasActiveLane = true;
        if (lanes[i].module < 0 || lanes[i].module >= SP_MOD_COUNT || !bus->kernels[lanes[i].module]) {
            if (err_buf && err_size) snprintf(err_buf, err_size, "Lane %d module unloaded or invalid", i);
            return false;
        }
        if (!lanes[i].signal_event || !lanes[i].io_seq) {
            if (err_buf && err_size) snprintf(err_buf, err_size, "Lane %d missing event or sequence", i);
            return false;
        }
        if (!ane_validate_shared_event(lanes[i].signal_event, true, true, err_buf, err_size)) {
            return false;
        }
        for (int j = 0; j < i; j++) {
            if (lanes[j].steps == 0) continue;
            if (lanes[i].signal_event == lanes[j].signal_event && lanes[i].io_seq != lanes[j].io_seq) {
                if (err_buf && err_size) {
                    snprintf(err_buf, err_size,
                        "Lanes %d and %d share signal_event with distinct sequence counters", j, i);
                }
                return false;
            }
            if (lanes[i].io_seq == lanes[j].io_seq && lanes[i].signal_event != lanes[j].signal_event) {
                if (err_buf && err_size) {
                    snprintf(err_buf, err_size,
                        "Lanes %d and %d alias io_seq across distinct signal_event handles", j, i);
                }
                return false;
            }
        }
        uint64_t curSteps = (uint64_t)lanes[i].steps;
        bool found = false;
        for (int k = 0; k < stackAccumCount; k++) {
            if (stackAccums[k].seqPtr == lanes[i].io_seq) {
                if (stackAccums[k].totalSteps > UINT64_MAX - curSteps || *lanes[i].io_seq > UINT64_MAX - (stackAccums[k].totalSteps + curSteps)) {
                    if (err_buf && err_size) snprintf(err_buf, err_size, "Lane %d cumulative sequence counter overflow", i);
                    return false;
                }
                stackAccums[k].totalSteps += curSteps;
                found = true;
                break;
            }
        }
        if (!found) {
            for (auto &sa : heapAccums) {
                if (sa.seqPtr == lanes[i].io_seq) {
                    if (sa.totalSteps > UINT64_MAX - curSteps || *lanes[i].io_seq > UINT64_MAX - (sa.totalSteps + curSteps)) {
                        if (err_buf && err_size) snprintf(err_buf, err_size, "Lane %d cumulative sequence counter overflow", i);
                        return false;
                    }
                    sa.totalSteps += curSteps;
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            if (*lanes[i].io_seq > UINT64_MAX - curSteps) {
                if (err_buf && err_size) snprintf(err_buf, err_size, "Lane %d sequence counter overflow", i);
                return false;
            }
            if (stackAccumCount < SP_MOD_COUNT) stackAccums[stackAccumCount++] = {lanes[i].io_seq, curSteps};
            else heapAccums.push_back({lanes[i].io_seq, curSteps});
        }
    }
    if (hasActiveLane && gpu_done_ev && gpu_wait_val > 0) {
        if (!ane_validate_shared_event(gpu_done_ev, false, true, err_buf, err_size)) {
            return false;
        }
    }
    return true;
}

bool sp_bus_step_lanes_async_metal(
    SPWorldBus *bus,
    const SPBusLaneDispatch *lanes,
    int num_lanes,
    void *gpu_done_ev,
    uint64_t gpu_wait_val,
    char *err_buf,
    size_t err_size
) {
    if (!validate_bus_lane_batch(bus, lanes, num_lanes, gpu_done_ev, gpu_wait_val, err_buf, err_size)) return false;

    int hwLanes = bus->numANEs > 0 ? bus->numANEs : 1;
    struct SlotDep {
        void *ev;
        uint64_t seq;
    };
    struct EventSlot {
        void *ev;
        int slot;
    };
    SlotDep stackSlots[16];
    std::vector<SlotDep> heapSlots;
    SlotDep *slotLast = stackSlots;
    if (hwLanes <= 16) {
        for (int s = 0; s < hwLanes; s++) stackSlots[s] = {NULL, 0};
    } else {
        heapSlots.assign((size_t)hwLanes, {NULL, 0});
        slotLast = heapSlots.data();
    }
    EventSlot stackEvents[SP_MOD_COUNT];
    int stackEventCount = 0;
    std::vector<EventSlot> heapEvents;
    int modSlot[SP_MOD_COUNT];
    for (int m = 0; m < SP_MOD_COUNT; m++) modSlot[m] = -1;
    int nextSlot = 0;

    for (int i = 0; i < num_lanes; i++) {
        if (lanes[i].steps == 0) continue;
        SPModuleKind mod = lanes[i].module;
        ANEKernel *k = bus->kernels[mod];
        int slot = modSlot[mod];
        if (slot < 0) {
            for (int e = 0; e < stackEventCount; e++) {
                if (stackEvents[e].ev == lanes[i].signal_event) { slot = stackEvents[e].slot; break; }
            }
            if (slot < 0) {
                for (const auto &es : heapEvents) {
                    if (es.ev == lanes[i].signal_event) { slot = es.slot; break; }
                }
            }
        }
        if (slot < 0) {
            slot = nextSlot++ % hwLanes;
        }
        bool evTracked = false;
        for (int e = 0; e < stackEventCount; e++) {
            if (stackEvents[e].ev == lanes[i].signal_event) { evTracked = true; break; }
        }
        if (!evTracked) {
            for (const auto &es : heapEvents) {
                if (es.ev == lanes[i].signal_event) { evTracked = true; break; }
            }
        }
        if (!evTracked) {
            if (stackEventCount < SP_MOD_COUNT) stackEvents[stackEventCount++] = {lanes[i].signal_event, slot};
            else heapEvents.push_back({lanes[i].signal_event, slot});
        }
        modSlot[mod] = slot;

        void *depEv = gpu_done_ev;
        uint64_t depVal = gpu_wait_val;
        if (slotLast[slot].ev != NULL) {
            bool subsumed = (slotLast[slot].ev == lanes[i].signal_event &&
                             slotLast[slot].seq <= *lanes[i].io_seq);
            if (subsumed) {
                // Earlier entry on this same signal_event already waited on gpu_done_ev;
                // chaining via signal_event transitively preserves that ordering.
                depEv = NULL;
                depVal = 0;
            } else {
                depEv = slotLast[slot].ev;
                depVal = slotLast[slot].seq;
            }
        }
        if (!ane_step_async_chain_multi(k, lanes[i].steps, lanes[i].signal_event, lanes[i].io_seq,
                depEv, depVal, err_buf, err_size)) {
            return false;
        }
        slotLast[slot] = {lanes[i].signal_event, *lanes[i].io_seq};
    }
    return true;
}

bool sp_bus_step_async_metal(
    SPWorldBus *bus,
    SPModuleKind mod_ane0, int steps0, void *ev0, uint64_t *seq0,
    SPModuleKind mod_ane1, int steps1, void *ev1, uint64_t *seq1,
    void *gpu_done_ev, uint64_t gpu_wait_val,
    char *err_buf, size_t err_size
) {
    SPBusLaneDispatch lanes[2] = {
        {mod_ane0, steps0, ev0, seq0},
        {mod_ane1, steps1, ev1, seq1},
    };
    return sp_bus_step_lanes_async_metal(bus, lanes, 2, gpu_done_ev, gpu_wait_val, err_buf, err_size);
}
