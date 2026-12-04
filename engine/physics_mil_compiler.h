#pragma once
#include "ane_direct.h"

#ifdef __cplusplus
extern "C" {
#endif

ANEKernel *physics_compile_wave_tank(int size, int substeps, float damping, float c2, char *errBuf, size_t errBufSize);
ANEKernel *physics_compile_wave_cmd_2d(int size, int substeps, float damping, float c2, char *errBuf, size_t errBufSize);
ANEKernel *physics_compile_pond_wave_2d(int size, int substeps, float damping, float c2, float ripplePower, float rippleRadius, char *errBuf, size_t errBufSize);

typedef struct {
    float spawnX, spawnY, spawnZ;
    float fallSpeed;
    float flutterAmp;
    float flutterFreq;
    float windDrag;
    float phase;
    float settleLifetime;
    float liftThreshold;
} PhysicsFoliageSpec;

typedef struct {
    float dt;
    float pondCx, pondCz;
    float pondRx, pondRz;
    float waterY;
    float waveHalfExtent;
    float bankBaseY;
    float bridgeHalfX;
    float bridgeHalfZ;
    float bridgeBaseY;
    float bridgeArchY;
    float worldHalfX;
    float worldHalfZ;
    float airDrag;
    float waterDriftScale;
} PhysicsFoliageConfig;

ANEKernel *physics_compile_foliage_drift_3d(
    int gridH,
    int gridW,
    const PhysicsFoliageConfig *cfg,
    const PhysicsFoliageSpec *specs,
    int numSpecs,
    char *errBuf,
    size_t errBufSize
);

ANEKernel *physics_compile_cloth_mesh(int gridN, int substeps, float dt, float kSpring, float damping, float gravity, float windZ, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_rigid_bodies(int numBodies, int substeps, float dt, float radius, float halfArena, float gravity, float kCol, float kWall, float damping, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_destruction_blast(int size, int substeps, float fractureThresh, float damageRate, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_rigid_bodies_3d(int numBodies, float dt, float halfArena, float floorY, float gravity, float kCol, float colDamp, float kWall, float airDamp, float floorFric, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_particles_65k(int gridS, int substeps, float dt, float halfArena, float floorY, float gravity, float swirl, float pull, float updraft, float damping, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_hair_strands(int segments, int numStrands, int substeps, float dt, float kStretch, float kBend, float damping, float gravity, float windX, float windZ, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_nbody_gravity_3d(int numBodies, float dt, float G, float eps2, float damping, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_fluid_navier_stokes(int size, int substeps, float dt, float visc, float dyeDecay, float buoyancy, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_softbody_3d(int substeps, float dt, float kSpring, float damping, float gravity, float floorY, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_ragdoll_swarm_3d(int numRagdolls, float dt, float halfArena, float floorY, float gravity, float kBone, float kCol, float colDamp, float kWall, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_gameplay_world_3d(int numBodies, float dt, float halfArena, float floorY, float gravity, float kCol, float colDamp, float kWall, float airDamp, float floorFric, float impactThresh, float dmgScale, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_raycast_batch_3d(int numSlots, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_obb_3d(int numBoxes, float dt, float halfArena, float floorY, float gravity, float kFloor, float dFloor, float kFric, float kCol, float dCol, float dTan, float linDamp, float angDamp, char *errBuf, size_t errBufSize);

typedef struct {
    float v0[3];
    float v1[3];
    float v2[3];
} PhysicsTri3D;

ANEKernel *physics_compile_raycast_trimesh_3d(int numRays, const PhysicsTri3D *tris, int numTris, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_trimesh_capsule_world_3d(int numBodies, const PhysicsTri3D *tris, int numTris, float dt, float halfArena, float floorY, float gravity, float kTri, float dTri, float kCol, float colDamp, float airDamp, float floorFric, char *errBuf, size_t errBufSize);

typedef struct {
    float cx, cy, cz, radius;
} PhysicsColliderSphere;

typedef struct {
    int bodyA;
    int bodyB;
    float restLen;
    float stiffness;
    float damping;
} PhysicsJoint3D;

ANEKernel *physics_compile_spatial_tiled_3d(int numTiles, int bodiesPerTile, float dt, float halfArena, float floorY, float gravity, float kCol, float colDamp, float kWall, float airDamp, float floorFric, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_particles_massive_3d(int batchTiles, int gridH, int gridW, int substeps, float dt, float halfArena, float floorY, float gravity, float swirl, float pull, float updraft, float damping, const PhysicsColliderSphere *obstacles, int numObstacles, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_joint_constraints_3d(int numBodies, const PhysicsJoint3D *joints, int numJoints, float dt, float halfArena, float floorY, float gravity, float kCol, float colDamp, float kWall, float airDamp, float floorFric, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_vehicles_3d(int numVehicles, float dt, float halfArena, float floorY, float gravity, float kSusp, float dSusp, float restLen, float driveForce, float latGrip, float steerRate, float kCol, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_shape_sweeps_3d(int numSlots, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_neural_sdf_world_3d(int numBodies, float dt, float halfArena, float gravity, float kSurf, float dSurf, float kCol, float colDamp, float airDamp, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_xpbd_breakable_3d(int numBodies, int xpbdIters, float dt, float halfArena, float floorY, float gravity, float breakStrain, float colStiff, float airDamp, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_ccd_bullets_3d(int numSlots, float dt, float restitution, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_dynamic_trimesh_3d(int numSlots, float dt, float halfArena, float floorY, float gravity, float kTri, float dTri, float kCol, float colDamp, float airDamp, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_rigid_bodies_cmd_3d(int numBodies, float dt, float halfArena, float floorY, float kCol, float colDamp, float kWall, float airDamp, float floorFric, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_vehicles_cmd_3d(int numVehicles, float dt, float halfArena, float floorY, float gravity, float kSusp, float dSusp, float restLen, float driveForce, float latGrip, float steerRate, float kCol, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_double_fp16_stack_3d(int numBodies, int xpbdIters, float dt, float halfArena, float floorY, float gravity, float airDamp, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_bitonic_broadphase_3d(int numBodies, int windowRadius, float dt, float halfWorld, float floorY, float gravity, float kCol, float colDamp, float kWall, float airDamp, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_continuum_25d(int gridSize, int substeps, float dt, float reposeTan, float sandRate, float slurryRate, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_material_fracture_3d(int numBodies, int xpbdIters, float dt, float halfArena, float floorY, float gravity, float airDamp, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_peridynamic_shell_25d(int gridSize, int substeps, float c2, float damping, float breakThresh, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_volumetric_fog_3d(int gridXY, int gridZ, float tau, float buoyancy, float fogDecay, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_shockwave_euler_3d(int gridXY, int gridZ, int substeps, float cfl, float gammaGas, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_wet_body_film_3d(int gridSize, int substeps, float gravFlow, float evapRate, float dripThresh, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_wet_cloth_3d(int gridN, int substeps, float dt, float kSpring, float gravity, float wickRate, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_wet_hair_3d(int segments, int numStrands, int neighborWindow, int substeps, float dt, float gravity, float clumpStrength, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_acoustic_diffraction_25d(int gridSize, int substeps, float c2, float airDamp, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_neural_multigrid_2d(int gridSize, int mode, int postPolishIters, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_qtt_diffusion_128(int rank, int substeps, float alpha, int nsIters, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_koopman_phnn_coupler(int numPorts, int substeps, float dt, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_parareal_fine_batch_2d(int gridSize, int numSlices, int fineSubsteps, float alpha, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_parareal_coarse_2d(int gridSize, float alphaCoarse, char *errBuf, size_t errBufSize);

ANEKernel *physics_compile_radiative_gi_2d(int gridSize, int bounces, float decay, char *errBuf, size_t errBufSize);

typedef struct {
    float dt;
    float gravity;
    float halfArena;
    float baseSpeed;
    float groundAccel;
    float groundBrake;
    float airAccel;
    float airDrag;
    float jumpVelocity;
    float doubleJumpVelocity;
    float maxAirJumps;
    float minWalkableNy;
    float slopeUphillPenalty;
    float minUphillScale;
    float dodgeSpeed;
    float dodgeDuration;
    float dodgeDrag;
    float lungeSpeed;
    float lungeDuration;
    float lungeDrag;
    float waterDrag;
    float waterSpeedPenalty;
} PhysicsCharacterMotionConfig;

typedef struct {
    float dt;
    float gravity;
    float halfArena;
    float knockbackSpeed;
    float knockbackDuration;
    float knockbackFriction;
    float pullMaxSpeed;
    float pullDuration;
    float pullStopRadius;
    float launchHorizSpeed;
    float launchVertSpeed;
    float launchRecoveryDuration;
    float launchLandFriction;
    float airDrag;
    float parryRecoilSpeed;
    float parryStaggerDuration;
    float ribbonStiffness;
    float ribbonDamping;
    float ribbonCoupling;
    float ribbonGravity;
    float ribbonMaxLen;
} PhysicsCombatDynamicsConfig;

ANEKernel *physics_compile_character_motion_3d(
    int gridH,
    int gridW,
    const PhysicsCharacterMotionConfig *cfg,
    char *errBuf,
    size_t errBufSize
);

ANEKernel *physics_compile_combat_dynamics_3d(
    int gridH,
    int gridW,
    const PhysicsCombatDynamicsConfig *cfg,
    char *errBuf,
    size_t errBufSize
);

typedef struct {
    float dt;
    float domainHalfXZ;
    float domainHeight;
    float groundY;
    float rainFallSpeed;
    float snowFallSpeed;
    float hailFallSpeed;
    float hailBounce;
    float airDrag;
    float gustTurbulence;
    float tornadoSwirl;
    float tornadoUpdraft;
    float wetnessRate;
    float dryRate;
    float snowAccumRate;
    float snowMeltRate;
    float droughtRate;
    float chargeRate;
    float blendRate;
} PhysicsWeatherSimConfig;

typedef struct {
    float dt;
    float halfWorld;
    float aerialSpeed;
    float aquaticSpeed;
    float insectSpeed;
    float landSpeed;
    float maxAccel;
    float tetherStiffness;
    float orbitStrength;
    float fleeRadius;
    float fleeStrength;
    float curiosityStrength;
    float shelterStrength;
    float aerialMinY;
    float aerialMaxY;
    float aquaticMinY;
    float aquaticMaxY;
    float insectMinY;
    float insectMaxY;
    float landMaxY;
    float phaseRate;
} PhysicsEcosystemBoidsConfig;

ANEKernel *physics_compile_weather_sim_3d(
    int gridH,
    int gridW,
    const PhysicsWeatherSimConfig *cfg,
    char *errBuf,
    size_t errBufSize
);

ANEKernel *physics_compile_ecosystem_boids_3d(
    int gridH,
    int gridW,
    const PhysicsEcosystemBoidsConfig *cfg,
    char *errBuf,
    size_t errBufSize
);

#ifdef __cplusplus
}
#endif
