#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SPKernel SPKernel;
typedef struct SPTiledWorld SPTiledWorld;
typedef struct SPParticleStream SPParticleStream;
typedef struct SPWorldBus SPWorldBus;

typedef struct {
    float gravity_y;
    float dt_scale;
    float blast_x;
    float blast_y;
    float blast_z;
    float blast_power;
    float blast_radius;
    float quake_amp;
    float quake_phase;
    float throttle;
    float steer;
    float brake;
    float wind_x;
    float wind_y;
    float wind_z;
    float flags;
} SPCommandPacket;

typedef enum {
    SP_MOD_RIGID_CMD = 0,
    SP_MOD_XPBD_BREAKABLE = 1,
    SP_MOD_OBB = 2,
    SP_MOD_VEHICLES_CMD = 3,
    SP_MOD_NEURAL_SDF = 4,
    SP_MOD_PARTICLES = 5,
    SP_MOD_HAIR = 6,
    SP_MOD_FLUID = 7,
    SP_MOD_BLAST = 8,
    SP_MOD_CLOTH = 9,
    SP_MOD_SOFTBODY = 10,
    SP_MOD_WAVE = 11,
    SP_MOD_NBODY = 12,
    SP_MOD_RAGDOLLS = 13,
    SP_MOD_CCD_BULLETS = 14,
    SP_MOD_DYNAMIC_TRIMESH = 15,
    SP_MOD_DOUBLE_FP16_STACK = 16,
    SP_MOD_BITONIC_BROADPHASE = 17,
    SP_MOD_CONTINUUM_25D = 18,
    SP_MOD_MATERIAL_FRACTURE = 19,
    SP_MOD_PERIDYNAMIC_SHELL = 20,
    SP_MOD_VOLUMETRIC_FOG_3D = 21,
    SP_MOD_SHOCKWAVE_EULER_3D = 22,
    SP_MOD_WET_BODY_FILM = 23,
    SP_MOD_WET_CLOTH = 24,
    SP_MOD_WET_HAIR = 25,
    SP_MOD_ACOUSTIC_DIFFRACTION = 26,
    SP_MOD_NEURAL_MULTIGRID = 27,
    SP_MOD_QTT_DIFFUSION_128 = 28,
    SP_MOD_KOOPMAN_PHNN = 29,
    SP_MOD_PARAREAL_FINE = 30,
    SP_MOD_RADIATIVE_GI = 31,
    SP_MOD_CHARACTER_MOTION_3D = 32,
    SP_MOD_COMBAT_DYNAMICS_3D = 33,
    SP_MOD_WEATHER_SIM_3D = 34,
    SP_MOD_ECOSYSTEM_BOIDS_3D = 35,
    SP_MOD_COUNT = 36
} SPModuleKind;

typedef struct {
    uint32_t module_mask;
    float dt;
    float half_arena;
    float floor_y;
    float gravity;
    int rigid_bodies;
    int xpbd_bodies;
    int xpbd_iters;
    int obb_boxes;
    int vehicles;
    int neural_bodies;
    int particle_batch;
    int particle_grid;
    int hair_strands;
    int hair_segments;
    int fluid_size;
    int blast_size;
} SPSceneManifest;

typedef struct {
    bool has_ane;
    int num_anes;
    int num_ane_cores;
    char architecture[64];
    int ane0_power;
    int ane1_power;
} SPHardwareInfo;

typedef struct {
    bool runtime_ready;
    bool hw_fences_supported;
    bool hw_fence_fallback_active;
    int detected_generation;
    int min_supported_generation;
    char architecture[64];
    char diagnostic[256];
    char fence_diagnostic[256];
} SPRuntimeStatus;

typedef struct {
    SPModuleKind module;
    int steps;
    void *signal_event;
    uint64_t *io_seq;
} SPBusLaneDispatch;

typedef struct {
    float v0[3];
    float v1[3];
    float v2[3];
} SPTriangle3D;

typedef struct {
    float cx, cy, cz, radius;
} SPColliderSphere;

typedef struct {
    int body_a;
    int body_b;
    float rest_len;
    float stiffness;
    float damping;
} SPJoint3D;

typedef struct {
    float spawn_x, spawn_y, spawn_z;
    float fall_speed;
    float flutter_amp;
    float flutter_freq;
    float wind_drag;
    float phase;
    float settle_lifetime;
    float lift_threshold;
} SPFoliageSpec;

typedef struct {
    float dt;
    float pond_cx, pond_cz;
    float pond_rx, pond_rz;
    float water_y;
    float wave_half_extent;
    float bank_base_y;
    float bridge_half_x;
    float bridge_half_z;
    float bridge_base_y;
    float bridge_arch_y;
    float world_half_x;
    float world_half_z;
    float air_drag;
    float water_drift_scale;
} SPFoliageConfig;

typedef struct {
    size_t width;
    size_t height;
    size_t channels;
    size_t row_bytes;
    size_t plane_bytes;
    size_t total_bytes;
} SPPlaneLayout;

typedef struct {
    float dt;
    float gravity;
    float half_arena;
    float base_speed;
    float ground_accel;
    float ground_brake;
    float air_accel;
    float air_drag;
    float jump_velocity;
    float double_jump_velocity;
    float max_air_jumps;
    float min_walkable_ny;
    float slope_uphill_penalty;
    float min_uphill_scale;
    float dodge_speed;
    float dodge_duration;
    float dodge_drag;
    float lunge_speed;
    float lunge_duration;
    float lunge_drag;
    float water_drag;
    float water_speed_penalty;
} SPCharacterMotionConfig;

typedef struct {
    float dt;
    float gravity;
    float half_arena;
    float knockback_speed;
    float knockback_duration;
    float knockback_friction;
    float pull_max_speed;
    float pull_duration;
    float pull_stop_radius;
    float launch_horiz_speed;
    float launch_vert_speed;
    float launch_recovery_duration;
    float launch_land_friction;
    float air_drag;
    float parry_recoil_speed;
    float parry_stagger_duration;
    float ribbon_stiffness;
    float ribbon_damping;
    float ribbon_coupling;
    float ribbon_gravity;
    float ribbon_max_len;
} SPCombatDynamicsConfig;

typedef struct {
    float dt;
    float domain_half_xz;
    float domain_height;
    float ground_y;
    float rain_fall_speed;
    float snow_fall_speed;
    float hail_fall_speed;
    float hail_bounce;
    float air_drag;
    float gust_turbulence;
    float tornado_swirl;
    float tornado_updraft;
    float wetness_rate;
    float dry_rate;
    float snow_accum_rate;
    float snow_melt_rate;
    float drought_rate;
    float charge_rate;
    float blend_rate;
} SPWeatherSimConfig;

typedef struct {
    float dt;
    float half_world;
    float aerial_speed;
    float aquatic_speed;
    float insect_speed;
    float land_speed;
    float max_accel;
    float tether_stiffness;
    float orbit_strength;
    float flee_radius;
    float flee_strength;
    float curiosity_strength;
    float shelter_strength;
    float aerial_min_y;
    float aerial_max_y;
    float aquatic_min_y;
    float aquatic_max_y;
    float insect_min_y;
    float insect_max_y;
    float land_max_y;
    float phase_rate;
} SPEcosystemBoidsConfig;

typedef struct {
    const char *virtual_path;
    const uint8_t *data;
    size_t size;
} SPWeightBlob;

typedef struct {
    const char *model_key_hex;
    const char *mil_text;
    size_t mil_text_bytes;
    const SPWeightBlob *weights;
    size_t num_weights;
    size_t state_elems_fp16;
    size_t cmd_elems_fp16;
    size_t ext_in_elems_fp16;
    size_t aux_out_elems_fp16;
} SPMilCaptureInfo;

typedef void (*SPMilCaptureCallback)(const SPMilCaptureInfo *info, void *user_ctx);

bool sp_init(void);
SPRuntimeStatus sp_get_runtime_status(void);
SPHardwareInfo sp_get_hardware_info(void);
int sp_poll_ane_power_n(int *out_states, int max_states);
void sp_poll_ane_power(int *ane0, int *ane1);
bool sp_verify_fail_closed(char *msg_buf, size_t msg_size);

void sp_set_mil_capture_hook(SPMilCaptureCallback cb, void *user_ctx, bool intercept_compile);
bool sp_coreml_compute_model_key(
    const char *mil_text,
    const SPWeightBlob *weights,
    size_t num_weights,
    char *out_hex,
    size_t out_hex_size
);
void sp_coreml_set_model_dir(const char *dir);
bool sp_coreml_verify_compute_plan(const char *mlmodelc_path, char *err_buf, size_t err_size);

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
);

void sp_destroy_kernel(SPKernel *k);
double sp_step(SPKernel *k, char *err_buf, size_t err_size);
double sp_step_dual(SPKernel *k0, SPKernel *k1, double *us0, double *us1);
double sp_step_dual_multi(SPKernel *k0, int steps0, SPKernel *k1, int steps1, double *us0, double *us1);
bool sp_step_async_metal(SPKernel *k, void *signal_mtl_shared_event, uint64_t signal_value, void *wait_mtl_shared_event, uint64_t wait_value, char *err_buf, size_t err_size);
bool sp_step_async_chain_metal(SPKernel *k, int steps, void *lane_mtl_shared_event, uint64_t *io_lane_seq, void *gpu_done_mtl_shared_event, uint64_t gpu_wait_value, char *err_buf, size_t err_size);
void sp_write_cmd(SPKernel *k, const SPCommandPacket *cmd);
void sp_write_cmd_f32(SPKernel *k, const float *cmd_f32, size_t count);
void sp_get_cache_stats(uint64_t *hits, uint64_t *misses);
uint64_t sp_get_cpu_state_lock_count(void);
void sp_reset_cpu_state_lock_count(void);

size_t sp_state_elem_count(SPKernel *k);
void *sp_lock_state_fp16(SPKernel *k, bool read_only);
void sp_unlock_state_fp16(SPKernel *k, bool read_only);
void sp_write_state_f32(SPKernel *k, const float *src, size_t count);
void sp_read_state_f32(SPKernel *k, float *dst, size_t count);
void sp_get_zero_copy_buffers(SPKernel *k, void **ptr_a, void **ptr_b, size_t *aligned_bytes, int *current_idx);
void sp_get_zero_copy_iosurfaces(SPKernel *k, void **surf_a, void **surf_b, int *current_idx);
bool sp_get_plane_layout(SPKernel *k, int channels, int height, int width, SPPlaneLayout *out);
void *sp_get_aux_output_surface(SPKernel *k);
bool sp_bind_ext_input_surface(SPKernel *k, void *io_surface_ref);
bool sp_link_kernels(SPKernel *producer, SPKernel *consumer);
void sp_read_aux_output_f32(SPKernel *k, float *dst, size_t count);

SPKernel *sp_create_obb_3d(int num_boxes, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size);
SPKernel *sp_create_trimesh_capsule_3d(int num_bodies, const SPTriangle3D *tris, int num_tris, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size);
SPKernel *sp_create_raycast_trimesh_3d(int num_rays, const SPTriangle3D *tris, int num_tris, char *err_buf, size_t err_size);
SPKernel *sp_create_raycast_spheres_3d(int num_slots, char *err_buf, size_t err_size);
SPKernel *sp_create_shape_sweeps_3d(int num_slots, char *err_buf, size_t err_size);
SPKernel *sp_create_joints_3d(int num_bodies, const SPJoint3D *joints, int num_joints, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size);
SPKernel *sp_create_vehicles_3d(int num_vehicles, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size);
SPKernel *sp_create_neural_sdf_3d(int num_bodies, float dt, float half_arena, float gravity, char *err_buf, size_t err_size);
SPKernel *sp_create_xpbd_breakable_3d(int num_bodies, int xpbd_iters, float dt, float half_arena, float floor_y, float gravity, float break_strain, char *err_buf, size_t err_size);
SPKernel *sp_create_ccd_bullets_3d(int num_slots, float dt, float restitution, char *err_buf, size_t err_size);
SPKernel *sp_create_dynamic_trimesh_3d(int num_slots, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size);
SPKernel *sp_create_rigid_bodies_cmd_3d(int num_bodies, float dt, float half_arena, float floor_y, char *err_buf, size_t err_size);
SPKernel *sp_create_vehicles_cmd_3d(int num_vehicles, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size);
SPKernel *sp_create_double_fp16_stack_3d(int num_bodies, int xpbd_iters, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size);
SPKernel *sp_create_bitonic_broadphase_3d(int num_bodies, int window_radius, float dt, float half_world, float floor_y, float gravity, char *err_buf, size_t err_size);
SPKernel *sp_create_continuum_25d(int grid_size, int substeps, float dt, float repose_tan, char *err_buf, size_t err_size);
SPKernel *sp_create_material_fracture_3d(int num_bodies, int xpbd_iters, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size);
SPKernel *sp_create_peridynamic_shell_25d(int grid_size, int substeps, float break_thresh, char *err_buf, size_t err_size);
SPKernel *sp_create_volumetric_fog_3d(int grid_xy, int grid_z, float tau, float buoyancy, char *err_buf, size_t err_size);
SPKernel *sp_create_shockwave_euler_3d(int grid_xy, int grid_z, int substeps, float cfl, char *err_buf, size_t err_size);
SPKernel *sp_create_wet_body_film_3d(int grid_size, int substeps, float grav_flow, float evap_rate, float drip_thresh, char *err_buf, size_t err_size);
SPKernel *sp_create_wet_cloth_3d(int grid_n, int substeps, float dt, float gravity, float wick_rate, char *err_buf, size_t err_size);
SPKernel *sp_create_wet_hair_3d(int segments, int num_strands, int neighbor_window, int substeps, float dt, float gravity, float clump_strength, char *err_buf, size_t err_size);
SPKernel *sp_create_acoustic_diffraction_25d(int grid_size, int substeps, char *err_buf, size_t err_size);
SPKernel *sp_create_neural_multigrid_2d(int grid_size, int mode, int post_polish_iters, char *err_buf, size_t err_size);
SPKernel *sp_create_qtt_diffusion_128(int rank, int substeps, float alpha, int ns_iters, char *err_buf, size_t err_size);
SPKernel *sp_create_koopman_phnn_coupler(int num_ports, int substeps, float dt, char *err_buf, size_t err_size);
SPKernel *sp_create_parareal_fine_batch_2d(int grid_size, int num_slices, int fine_substeps, float alpha, char *err_buf, size_t err_size);
SPKernel *sp_create_parareal_coarse_2d(int grid_size, float alpha_coarse, char *err_buf, size_t err_size);
SPKernel *sp_create_radiative_gi_2d(int grid_size, int bounces, float decay, char *err_buf, size_t err_size);
SPKernel *sp_create_gameplay_3d(int num_bodies, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size);
SPKernel *sp_create_rigid_bodies_3d(int num_bodies, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size);
SPKernel *sp_create_particles_3d(int batch_tiles, int grid_h, int grid_w, int substeps, float dt, float half_arena, float floor_y, float gravity, const SPColliderSphere *obstacles, int num_obstacles, char *err_buf, size_t err_size);
SPKernel *sp_create_hair_3d(int segments, int num_strands, int substeps, float dt, float gravity, char *err_buf, size_t err_size);
SPKernel *sp_create_ragdolls_3d(int num_ragdolls, float dt, float half_arena, float floor_y, float gravity, char *err_buf, size_t err_size);
SPKernel *sp_create_nbody_3d(int num_bodies, float dt, float grav_const, char *err_buf, size_t err_size);
SPKernel *sp_create_fluid_2d(int size, int substeps, float dt, char *err_buf, size_t err_size);
SPKernel *sp_create_softbody_3d(int substeps, float dt, float gravity, float floor_y, char *err_buf, size_t err_size);
SPKernel *sp_create_cloth_3d(int grid_n, int substeps, float dt, float gravity, char *err_buf, size_t err_size);
SPKernel *sp_create_wave_2d(int size, int substeps, char *err_buf, size_t err_size);
SPKernel *sp_create_wave_cmd_2d(int size, int substeps, char *err_buf, size_t err_size);
SPKernel *sp_create_pond_wave_2d(int size, int substeps, float damping, float c2, float ripple_power, float ripple_radius, char *err_buf, size_t err_size);
SPKernel *sp_create_foliage_drift_3d(int grid_h, int grid_w, const SPFoliageConfig *cfg, const SPFoliageSpec *specs, int num_specs, char *err_buf, size_t err_size);
SPCharacterMotionConfig sp_character_motion_config_default(void);
SPCombatDynamicsConfig sp_combat_dynamics_config_default(void);
SPWeatherSimConfig sp_weather_sim_config_default(void);
SPEcosystemBoidsConfig sp_ecosystem_boids_config_default(void);
SPKernel *sp_create_character_motion_3d(int grid_h, int grid_w, const SPCharacterMotionConfig *cfg, char *err_buf, size_t err_size);
SPKernel *sp_create_combat_dynamics_3d(int grid_h, int grid_w, const SPCombatDynamicsConfig *cfg, char *err_buf, size_t err_size);
SPKernel *sp_create_weather_sim_3d(int grid_h, int grid_w, const SPWeatherSimConfig *cfg, char *err_buf, size_t err_size);
SPKernel *sp_create_ecosystem_boids_3d(int grid_h, int grid_w, const SPEcosystemBoidsConfig *cfg, char *err_buf, size_t err_size);
SPKernel *sp_create_blast_2d(int size, int substeps, char *err_buf, size_t err_size);

SPTiledWorld *sp_tiled_create(int grid_x, int grid_z, int bodies_per_tile, float tile_span, float dt, float floor_y, float gravity, char *err_buf, size_t err_size);
void sp_tiled_destroy(SPTiledWorld *w);
bool sp_tiled_set_body(SPTiledWorld *w, int tile_idx, int slot, float wx, float wy, float wz, float vx, float vy, float vz, float radius, float inv_mass);
bool sp_tiled_get_body(SPTiledWorld *w, int tile_idx, int slot, float out_pos[3], float out_vel[3], float *out_radius, float *out_inv_mass);
double sp_tiled_step(SPTiledWorld *w, int *out_migrated, char *err_buf, size_t err_size);
SPKernel *sp_tiled_kernel(SPTiledWorld *w);

SPParticleStream *sp_particle_stream_create(int num_chunks, int batch_tiles, int grid_h, int grid_w, int substeps, float dt, float half_arena, float floor_y, float gravity, const SPColliderSphere *obstacles, int num_obstacles, char *err_buf, size_t err_size);
void sp_particle_stream_destroy(SPParticleStream *ps);
double sp_particle_stream_step(SPParticleStream *ps, char *err_buf, size_t err_size);
size_t sp_particle_stream_total_count(SPParticleStream *ps);
int sp_particle_stream_chunk_count(SPParticleStream *ps);
SPKernel *sp_particle_stream_chunk_kernel(SPParticleStream *ps, int chunk_idx);

SPSceneManifest sp_scene_manifest_default(uint32_t module_mask);
SPWorldBus *sp_bus_create(const SPSceneManifest *manifest, char *err_buf, size_t err_size);
void sp_bus_destroy(SPWorldBus *bus);
bool sp_bus_load_module(SPWorldBus *bus, SPModuleKind mod, char *err_buf, size_t err_size);
void sp_bus_unload_module(SPWorldBus *bus, SPModuleKind mod);
bool sp_bus_is_loaded(const SPWorldBus *bus, SPModuleKind mod);
SPKernel *sp_bus_get_kernel(const SPWorldBus *bus, SPModuleKind mod);
int sp_bus_active_module_count(const SPWorldBus *bus);
int sp_bus_lane_capacity(const SPWorldBus *bus);
void sp_bus_set_command(SPWorldBus *bus, const SPCommandPacket *cmd);
bool sp_bus_step_lanes_async_metal(
    SPWorldBus *bus,
    const SPBusLaneDispatch *lanes,
    int num_lanes,
    void *gpu_done_ev,
    uint64_t gpu_wait_val,
    char *err_buf,
    size_t err_size
);
bool sp_bus_step_async_metal(
    SPWorldBus *bus,
    SPModuleKind mod_ane0, int steps0, void *ev0, uint64_t *seq0,
    SPModuleKind mod_ane1, int steps1, void *ev1, uint64_t *seq1,
    void *gpu_done_ev, uint64_t gpu_wait_val,
    char *err_buf, size_t err_size
);

#ifdef __cplusplus
}
#endif
