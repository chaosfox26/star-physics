#include "../include/star_physics.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GRID_H 16
#define GRID_W 32
#define ACTORS (GRID_H * GRID_W)
#define CHANNELS 24
#define STATE_ELEMS (CHANNELS * ACTORS)
#define AUX_ELEMS (4 * ACTORS)

static float st_get(const float *buf, int ch, int slot) {
    return buf[(size_t)ch * ACTORS + (size_t)slot];
}

static void st_set(float *buf, int ch, int slot, float val) {
    buf[(size_t)ch * ACTORS + (size_t)slot] = val;
}

static int check_all_finite(const float *buf, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(buf[i])) return 0;
    }
    return 1;
}

static void init_motion_state(float *st) {
    memset(st, 0, STATE_ELEMS * sizeof(float));
    for (int i = 0; i < ACTORS; i++) {
        st_set(st, 8, i, 1.0f);
        st_set(st, 15, i, 1.0f);
        st_set(st, 16, i, 1.0f);
        st_set(st, 21, i, 1.0f);
    }
}

static void init_combat_state(float *st) {
    memset(st, 0, STATE_ELEMS * sizeof(float));
    for (int i = 0; i < ACTORS; i++) {
        st_set(st, 7, i, 1.0f);
    }
}

int main(void) {
    if (!sp_init()) {
        fprintf(stderr, "FAIL: sp_init failed\n");
        return 1;
    }
    SPHardwareInfo hw = sp_get_hardware_info();
    printf("===========================================================================\n");
    printf("STAR PHYSICS CHARACTER MOTION & COMBAT DYNAMICS 3D LIVE ANE SUITE\n");
    printf("Hardware: %s | %d ANEs | %d Cores | Grid: %dx%d (%d batched actors)\n",
           hw.architecture, hw.num_anes, hw.num_ane_cores, GRID_H, GRID_W, ACTORS);
    printf("===========================================================================\n\n");

    char err[256] = {0};
    int fails = 0;

    SPCharacterMotionConfig mcfg = sp_character_motion_config_default();
    SPCombatDynamicsConfig ccfg = sp_combat_dynamics_config_default();

    SPKernel *mk = sp_create_character_motion_3d(GRID_H, GRID_W, &mcfg, err, sizeof(err));
    if (!mk) {
        fprintf(stderr, "FAIL: sp_create_character_motion_3d: %s\n", err);
        return 1;
    }
    SPKernel *ck = sp_create_combat_dynamics_3d(GRID_H, GRID_W, &ccfg, err, sizeof(err));
    if (!ck) {
        fprintf(stderr, "FAIL: sp_create_combat_dynamics_3d: %s\n", err);
        sp_destroy_kernel(mk);
        return 1;
    }

    float *mst = (float *)calloc(STATE_ELEMS, sizeof(float));
    float *cst = (float *)calloc(STATE_ELEMS, sizeof(float));
    float *aux = (float *)calloc(AUX_ELEMS, sizeof(float));
    if (!mst || !cst || !aux) {
        fprintf(stderr, "FAIL: out of memory\n");
        sp_destroy_kernel(ck);
        sp_destroy_kernel(mk);
        free(mst); free(cst); free(aux);
        return 1;
    }

    {
        printf("[1] Character Motion: 360-deg Heading Normalization, Accel/Brake, Sprint, Slope, Water...\n");
        init_motion_state(mst);
        st_set(mst, 6, 1, 1.0f); st_set(mst, 7, 1, 0.0f);
        st_set(mst, 6, 2, 1.0f); st_set(mst, 7, 2, 1.0f);
        const float deg15 = 15.0f * (3.14159265f / 180.0f);
        st_set(mst, 6, 3, cosf(deg15)); st_set(mst, 7, 3, sinf(deg15));
        st_set(mst, 6, 4, 1.0f); st_set(mst, 7, 4, 0.0f); st_set(mst, 8, 4, 1.55f);
        st_set(mst, 6, 5, 1.0f); st_set(mst, 7, 5, 0.0f); st_set(mst, 10, 5, -0.45f);
        st_set(mst, 6, 6, -1.0f); st_set(mst, 7, 6, 0.0f); st_set(mst, 10, 6, -0.45f);
        st_set(mst, 6, 7, 1.0f); st_set(mst, 7, 7, 0.0f); st_set(mst, 12, 7, 0.85f);
        st_set(mst, 6, 8, 0.0f); st_set(mst, 7, 8, 0.0f); st_set(mst, 10, 8, -0.80f);
        sp_write_state_f32(mk, mst, STATE_ELEMS);

        sp_reset_cpu_state_lock_count();
        SPCommandPacket cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.dt_scale = 1.0f;
        cmd.flags = 0.0f;
        sp_write_cmd(mk, &cmd);

        double sum_us = 0.0;
        float max_disp_slot1 = 0.0f;
        for (int t = 0; t < 45; t++) {
            double us = sp_step(mk, err, sizeof(err));
            if (us < 0.0) {
                fprintf(stderr, "FAIL: motion step %d: %s\n", t, err);
                fails++;
                break;
            }
            if (t >= 5) sum_us += us;
        }
        uint64_t locks_motion = sp_get_cpu_state_lock_count();
        sp_read_state_f32(mk, mst, STATE_ELEMS);

        float spd_card = hypotf(st_get(mst, 3, 1), st_get(mst, 5, 1));
        float spd_diag = hypotf(st_get(mst, 3, 2), st_get(mst, 5, 2));
        float vx15 = st_get(mst, 3, 3), vz15 = st_get(mst, 5, 3);
        float ang15_out = atan2f(vz15, vx15) * (180.0f / 3.14159265f);
        float spd_15 = hypotf(vx15, vz15);
        float spd_sprint = hypotf(st_get(mst, 3, 4), st_get(mst, 5, 4));
        float spd_uphill = hypotf(st_get(mst, 3, 5), st_get(mst, 5, 5));
        float spd_downhill = hypotf(st_get(mst, 3, 6), st_get(mst, 5, 6));
        float spd_water = hypotf(st_get(mst, 3, 7), st_get(mst, 5, 7));
        float steep_vx = st_get(mst, 3, 8);
        max_disp_slot1 = st_get(mst, 23, 1);

        printf("    Locks=%llu | Avg ANE latency=%.1f us | disp/tick=%.4f m (bound=%.4f m)\n",
               (unsigned long long)locks_motion, sum_us / 40.0, max_disp_slot1, mcfg.base_speed * mcfg.dt * 1.05f);
        printf("    Cardinal=%.3f m/s | Diagonal=%.3f m/s | 15deg=%.3f m/s @ %.2f deg\n",
               spd_card, spd_diag, spd_15, ang15_out);
        printf("    Sprint=%.3f | Uphill=%.3f | Downhill=%.3f | Water=%.3f | SteepSlide vx=%.3f\n",
               spd_sprint, spd_uphill, spd_downhill, spd_water, steep_vx);

        if (locks_motion != 0 || !check_all_finite(mst, STATE_ELEMS) ||
            fabsf(spd_card - mcfg.base_speed) > 0.15f ||
            fabsf(spd_diag - spd_card) > 0.08f ||
            fabsf(spd_15 - spd_card) > 0.08f ||
            fabsf(ang15_out - 15.0f) > 0.6f ||
            max_disp_slot1 > mcfg.base_speed * mcfg.dt * 1.05f ||
            spd_sprint < mcfg.base_speed * 1.45f ||
            spd_uphill >= spd_card * 0.90f ||
            spd_downhill <= spd_uphill + 0.30f ||
            spd_water >= spd_card * 0.68f ||
            steep_vx >= -1.0f) {
            fprintf(stderr, "FAIL [1]: Character motion kinematics invariant failed!\n");
            fails++;
        } else {
            printf("    PASS [1]: 360-deg normalization, sprint, slope, steep slide, water drag & 0 locks verified!\n\n");
        }
    }

    {
        printf("[2] Character Motion: Smooth Accel/Braking, Jump + Double-Jump Arc, Air Control, Dodge vs Lunge (0 CPU Locks)...\n");
        init_motion_state(mst);
        sp_write_state_f32(mk, mst, STATE_ELEMS);

        sp_reset_cpu_state_lock_count();
        SPCommandPacket cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.dt_scale = 1.0f;
        cmd.throttle = 1.0f;
        cmd.steer = 0.0f;
        cmd.wind_x = 1.0f;
        cmd.wind_y = 0.0f;
        cmd.flags = 1.0f;
        sp_write_cmd(mk, &cmd);
        sp_step(mk, err, sizeof(err));
        uint64_t locks_a = sp_get_cpu_state_lock_count();
        sp_read_state_f32(mk, mst, STATE_ELEMS);
        float vx_tick1 = st_get(mst, 3, 0);

        sp_reset_cpu_state_lock_count();
        for (int t = 0; t < 24; t++) sp_step(mk, err, sizeof(err));
        cmd.throttle = 0.0f;
        cmd.steer = 0.0f;
        sp_write_cmd(mk, &cmd);
        sp_step(mk, err, sizeof(err));
        uint64_t locks_b = sp_get_cpu_state_lock_count();
        sp_read_state_f32(mk, mst, STATE_ELEMS);
        float vx_brake1 = st_get(mst, 3, 0);
        sp_reset_cpu_state_lock_count();
        for (int t = 0; t < 25; t++) sp_step(mk, err, sizeof(err));
        uint64_t locks_c = sp_get_cpu_state_lock_count();
        sp_read_state_f32(mk, mst, STATE_ELEMS);
        float vx_stopped = st_get(mst, 3, 0);

        cmd.throttle = 0.0f;
        cmd.steer = 0.0f;
        cmd.quake_amp = 1.0f;
        sp_write_cmd(mk, &cmd);
        sp_reset_cpu_state_lock_count();
        sp_step(mk, err, sizeof(err));
        cmd.quake_amp = 0.0f;
        cmd.throttle = 1.0f;
        sp_write_cmd(mk, &cmd);
        for (int t = 0; t < 18; t++) sp_step(mk, err, sizeof(err));
        uint64_t locks_j1 = sp_get_cpu_state_lock_count();
        sp_read_state_f32(mk, mst, STATE_ELEMS);
        float y_jump1 = st_get(mst, 1, 0);
        float vx_air_steer = st_get(mst, 3, 0);
        float gnd_midair = st_get(mst, 15, 0);
        float airj_before_dj = st_get(mst, 16, 0);

        cmd.quake_amp = 1.0f;
        sp_write_cmd(mk, &cmd);
        sp_reset_cpu_state_lock_count();
        sp_step(mk, err, sizeof(err));
        cmd.quake_amp = 0.0f;
        sp_write_cmd(mk, &cmd);
        sp_read_state_f32(mk, mst, STATE_ELEMS);
        float vy_after_dj = st_get(mst, 4, 0);
        float airj_after_dj = st_get(mst, 16, 0);

        cmd.quake_amp = 1.0f;
        sp_write_cmd(mk, &cmd);
        sp_step(mk, err, sizeof(err));
        float vy_no_triple = 0.0f;
        sp_read_state_f32(mk, mst, STATE_ELEMS);
        vy_no_triple = st_get(mst, 4, 0);

        cmd.quake_amp = 0.0f;
        cmd.throttle = 0.0f;
        sp_write_cmd(mk, &cmd);
        sp_reset_cpu_state_lock_count();
        for (int t = 0; t < 90; t++) sp_step(mk, err, sizeof(err));
        uint64_t locks_land = sp_get_cpu_state_lock_count();
        sp_read_state_f32(mk, mst, STATE_ELEMS);
        float y_landed = st_get(mst, 1, 0);
        float gnd_landed = st_get(mst, 15, 0);
        float airj_reset = st_get(mst, 16, 0);

        init_motion_state(mst);
        sp_write_state_f32(mk, mst, STATE_ELEMS);
        memset(&cmd, 0, sizeof(cmd));
        cmd.dt_scale = 1.0f;
        cmd.throttle = 1.0f;
        cmd.steer = 0.0f;
        cmd.wind_x = 1.0f;
        cmd.wind_y = 0.0f;
        cmd.quake_phase = 1.0f;
        cmd.flags = 1.0f;
        sp_write_cmd(mk, &cmd);
        sp_reset_cpu_state_lock_count();
        sp_step(mk, err, sizeof(err));
        uint64_t locks_d1 = sp_get_cpu_state_lock_count();
        sp_read_state_f32(mk, mst, STATE_ELEMS);
        float dodge_peak = st_get(mst, 13, 0);
        cmd.quake_phase = 0.0f;
        cmd.throttle = 0.0f;
        sp_write_cmd(mk, &cmd);
        for (int t = 0; t < 29; t++) sp_step(mk, err, sizeof(err));
        sp_read_state_f32(mk, mst, STATE_ELEMS);
        float dodge_tail = st_get(mst, 13, 0);
        float dodge_dist = st_get(mst, 0, 0);

        cmd.throttle = 1.0f;
        cmd.wind_y = 1.0f;
        cmd.quake_phase = 2.0f;
        sp_write_cmd(mk, &cmd);
        sp_step(mk, err, sizeof(err));
        sp_read_state_f32(mk, mst, STATE_ELEMS);
        float lunge_peak = st_get(mst, 13, 1);
        cmd.quake_phase = 0.0f;
        cmd.throttle = 0.0f;
        sp_write_cmd(mk, &cmd);
        for (int t = 0; t < 44; t++) sp_step(mk, err, sizeof(err));
        sp_read_state_f32(mk, mst, STATE_ELEMS);
        float lunge_tail = st_get(mst, 13, 1);
        float lunge_dist = st_get(mst, 0, 1);

        printf("    Smooth accel tick1=%.3f (exp ~%.3f) | brake tick1=%.3f -> stop=%.4f\n",
               vx_tick1, mcfg.ground_accel * mcfg.dt, vx_brake1, vx_stopped);
        printf("    Jump y=%.2f airSteer vx=%.2f | DJ vy=%.2f (airJ %.0f->%.0f) | No3rd vy=%.2f | Land y=%.3f gnd=%.0f airJ=%.0f\n",
               y_jump1, vx_air_steer, vy_after_dj, airj_before_dj, airj_after_dj, vy_no_triple, y_landed, gnd_landed, airj_reset);
        printf("    Dodge peak=%.2f -> tail=%.2f dist=%.2f m | Lunge peak=%.2f -> tail=%.2f dist=%.2f m\n",
               dodge_peak, dodge_tail, dodge_dist, lunge_peak, lunge_tail, lunge_dist);

        if (locks_a != 0 || locks_b != 0 || locks_c != 0 || locks_j1 != 0 || locks_land != 0 || locks_d1 != 0 ||
            vx_tick1 <= 0.25f || vx_tick1 >= 0.70f ||
            vx_brake1 >= 5.75f || fabsf(vx_stopped) > 0.02f ||
            y_jump1 < 1.0f || gnd_midair > 0.5f || vx_air_steer < 1.0f ||
            airj_before_dj < 0.5f || vy_after_dj < 6.5f || airj_after_dj > 0.5f ||
            vy_no_triple >= vy_after_dj ||
            fabsf(y_landed) > 0.02f || gnd_landed < 0.5f || airj_reset < 0.5f ||
            dodge_peak < 10.5f || dodge_tail >= dodge_peak * 0.20f ||
            lunge_peak <= dodge_peak + 2.0f || lunge_tail >= lunge_peak * 0.25f ||
            lunge_dist <= dodge_dist + 1.0f) {
            fprintf(stderr, "FAIL [2]: Accel/brake, jump/double-jump, or dodge/lunge check failed!\n");
            fails++;
        } else {
            printf("    PASS [2]: Smooth accel/brake, jump/double-jump/no-triple, air steer, dodge vs lunge verified!\n\n");
        }
    }

    {
        printf("[3] Combat Dynamics: Knockback, Pull Clamp, Launch+Ground Contact, Parry, Shockwave, Ribbon, Hitstop...\n");
        init_combat_state(cst);
        st_set(cst, 0, 1, 8.0f); st_set(cst, 2, 1, 0.0f);
        st_set(cst, 0, 4, 52.0f); st_set(cst, 2, 4, 0.0f);
        st_set(cst, 0, 5, 55.0f); st_set(cst, 2, 5, 0.0f);
        st_set(cst, 0, 6, 62.0f); st_set(cst, 2, 6, 0.0f);
        st_set(cst, 0, 7, 50.0f); st_set(cst, 2, 7, 0.0f);
        st_set(cst, 7, 8, 0.0f); st_set(cst, 0, 8, 51.0f); st_set(cst, 1, 8, 2.5f);
        sp_write_state_f32(ck, cst, STATE_ELEMS);

        SPCommandPacket cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.dt_scale = 1.0f;
        cmd.flags = 1.0f;
        cmd.brake = 0.0f;
        cmd.throttle = -1.0f;
        cmd.steer = 0.0f;
        cmd.blast_power = 9.0f;
        sp_write_cmd(ck, &cmd);
        sp_reset_cpu_state_lock_count();
        sp_step(ck, err, sizeof(err));
        uint64_t locks_kb = sp_get_cpu_state_lock_count();
        sp_read_state_f32(ck, cst, STATE_ELEMS);
        float kb_vx0 = st_get(cst, 3, 0);
        float kb_stg0 = st_get(cst, 8, 0);
        float kb_rib0 = st_get(cst, 19, 0);

        cmd.flags = 2.0f;
        cmd.brake = 1.0f;
        cmd.blast_x = 0.0f; cmd.blast_y = 0.0f; cmd.blast_z = 0.0f;
        sp_write_cmd(ck, &cmd);
        sp_step(ck, err, sizeof(err));

        cmd.flags = 3.0f;
        cmd.brake = 2.0f;
        cmd.throttle = -1.0f; cmd.steer = 0.0f;
        cmd.blast_power = 6.5f;
        cmd.blast_radius = 9.5f;
        sp_write_cmd(ck, &cmd);
        sp_step(ck, err, sizeof(err));

        cmd.flags = 4.0f;
        cmd.brake = 3.0f;
        cmd.throttle = -1.0f; cmd.steer = 0.0f;
        cmd.blast_power = 7.0f;
        sp_write_cmd(ck, &cmd);
        sp_step(ck, err, sizeof(err));
        sp_read_state_f32(ck, cst, STATE_ELEMS);
        float parry_vx = st_get(cst, 3, 3);
        float parry_rib_vz = st_get(cst, 21, 3);

        cmd.flags = 5.0f;
        cmd.blast_x = 50.0f; cmd.blast_y = 0.0f; cmd.blast_z = 0.0f;
        cmd.blast_power = 12.0f;
        cmd.blast_radius = 8.0f;
        sp_write_cmd(ck, &cmd);
        sp_step(ck, err, sizeof(err));
        sp_read_state_f32(ck, cst, STATE_ELEMS);
        float sw_near_vx = st_get(cst, 3, 4);
        float sw_mid_vx = st_get(cst, 3, 5);
        float sw_far_vx = st_get(cst, 3, 6);
        float sw_zero_ok = isfinite(st_get(cst, 3, 7)) && isfinite(st_get(cst, 5, 7)) ? 1.0f : 0.0f;
        float static_y = st_get(cst, 1, 8);
        float static_vx = st_get(cst, 3, 8);

        cmd.flags = 6.0f;
        cmd.brake = 9.0f;
        cmd.wind_x = 8.0f; cmd.wind_y = 3.0f; cmd.wind_z = -4.0f;
        sp_write_cmd(ck, &cmd);
        sp_step(ck, err, sizeof(err));

        memset(&cmd, 0, sizeof(cmd));
        cmd.dt_scale = 1.0f;
        cmd.flags = 0.0f;
        sp_write_cmd(ck, &cmd);
        sp_reset_cpu_state_lock_count();

        float launch_apex = 0.0f;
        int launch_landed_tick = -1;
        float rib9_max = 0.0f;
        float pull_min_x = 100.0f;
        for (int t = 0; t < 80; t++) {
            if (sp_step(ck, err, sizeof(err)) < 0.0) {
                fprintf(stderr, "FAIL: combat step %d: %s\n", t, err);
                fails++;
                break;
            }
            if (t == 15 || t == 25 || t == 40 || t == 60 || t == 79) {
                sp_read_state_f32(ck, cst, STATE_ELEMS);
                float ly = st_get(cst, 1, 2);
                float lstate = st_get(cst, 9, 2);
                if (ly > launch_apex) launch_apex = ly;
                if (launch_landed_tick < 0 && lstate >= 1.5f) launch_landed_tick = t;
                float rlen = sqrtf(st_get(cst, 16, 9)*st_get(cst, 16, 9) + st_get(cst, 17, 9)*st_get(cst, 17, 9) + st_get(cst, 18, 9)*st_get(cst, 18, 9));
                if (rlen > rib9_max) rib9_max = rlen;
                float px1 = st_get(cst, 0, 1);
                if (px1 < pull_min_x) pull_min_x = px1;
            }
        }
        sp_read_state_f32(ck, cst, STATE_ELEMS);
        float kb_vx_end = st_get(cst, 3, 0);
        float pull_x_end = st_get(cst, 0, 1);
        float pull_vx_end = st_get(cst, 3, 1);
        float launch_x_end = st_get(cst, 0, 2);
        float launch_y_end = st_get(cst, 1, 2);
        float launch_st_end = st_get(cst, 9, 2);
        float launch_rec_stg = st_get(cst, 8, 2);

        printf("    KB vx %.2f -> %.3f (stg0=%.2f, rib_vx=%.2f) | Pull x 8.0 -> %.2f (min=%.2f, stop=%.2f, vx=%.3f)\n",
               kb_vx0, kb_vx_end, kb_stg0, kb_rib0, pull_x_end, pull_min_x, ccfg.pull_stop_radius, pull_vx_end);
        printf("    Launch apex=%.2f m, landed@t=%d, x=%.2f, y=%.3f, state=%.0f, rec_stg=%.2f\n",
               launch_apex, launch_landed_tick, launch_x_end, launch_y_end, launch_st_end, launch_rec_stg);
        printf("    Parry vx=%.2f rib_vz=%.2f | Shockwave near=%.2f > mid=%.2f > far=%.2f (r=0 ok=%.0f)\n",
               parry_vx, parry_rib_vz, sw_near_vx, sw_mid_vx, sw_far_vx, sw_zero_ok);
        printf("    Ribbon swing max=%.3f m | Static slot y=%.2f vx=%.3f\n", rib9_max, static_y, static_vx);

        if (locks_kb != 0 || !check_all_finite(cst, STATE_ELEMS) ||
            kb_vx0 > -6.5f || fabsf(kb_vx_end) > 0.25f || kb_stg0 < 0.40f || fabsf(kb_rib0) < 1.0f ||
            pull_x_end > ccfg.pull_stop_radius + 0.35f || pull_min_x < ccfg.pull_stop_radius - 0.10f || fabsf(pull_vx_end) > 0.1f ||
            launch_apex < 1.2f || launch_landed_tick < 0 || launch_x_end > -2.0f || fabsf(launch_y_end) > 0.03f ||
            launch_st_end < 1.5f || launch_rec_stg < 0.1f ||
            parry_vx > -5.0f || fabsf(parry_rib_vz) < 1.0f ||
            sw_near_vx <= sw_mid_vx + 1.0f || sw_mid_vx <= 0.5f || fabsf(sw_far_vx) > 0.01f || sw_zero_ok < 0.5f ||
            rib9_max < 0.08f || rib9_max > ccfg.ribbon_max_len + 0.02f ||
            fabsf(static_y - 2.5f) > 0.01f || fabsf(static_vx) > 0.001f) {
            fprintf(stderr, "FAIL [3]: Combat dynamics physics invariant failed!\n");
            fails++;
        } else {
            printf("    PASS [3]: Knockback, pull clamp, launch+landing, parry, shockwave, ribbon & static guard verified!\n\n");
        }
    }

    {
        printf("[4] Hitstop Freeze & Exact Momentum Resume + NPU-to-NPU sp_link_kernels(combat -> motion) (0 CPU Locks)...\n");
        init_combat_state(cst);
        sp_write_state_f32(ck, cst, STATE_ELEMS);

        SPCommandPacket cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.dt_scale = 1.0f;
        cmd.flags = 3.0f;
        cmd.brake = 0.0f;
        cmd.throttle = -1.0f; cmd.steer = 0.0f;
        cmd.blast_power = 8.0f;
        cmd.blast_radius = 10.0f;
        cmd.quake_amp = 5.0f / 60.0f;
        cmd.quake_phase = 0.0f;
        sp_write_cmd(ck, &cmd);
        sp_step(ck, err, sizeof(err));
        sp_read_state_f32(ck, cst, STATE_ELEMS);
        float vx_hs0 = st_get(cst, 3, 0), vy_hs0 = st_get(cst, 4, 0), px_hs0 = st_get(cst, 0, 0), py_hs0 = st_get(cst, 1, 0);

        memset(&cmd, 0, sizeof(cmd));
        cmd.dt_scale = 1.0f;
        cmd.flags = 0.0f;
        sp_write_cmd(ck, &cmd);
        sp_reset_cpu_state_lock_count();
        for (int t = 0; t < 4; t++) sp_step(ck, err, sizeof(err));
        uint64_t locks_hs = sp_get_cpu_state_lock_count();
        sp_read_state_f32(ck, cst, STATE_ELEMS);
        float vx_hs4 = st_get(cst, 3, 0), vy_hs4 = st_get(cst, 4, 0), px_hs4 = st_get(cst, 0, 0), py_hs4 = st_get(cst, 1, 0);

        sp_step(ck, err, sizeof(err));
        sp_read_state_f32(ck, cst, STATE_ELEMS);
        float px_res = st_get(cst, 0, 0), py_res = st_get(cst, 1, 0), eff_ts_res = st_get(cst, 23, 0);

        if (!sp_link_kernels(ck, mk)) {
            fprintf(stderr, "FAIL [4]: sp_link_kernels(ck, mk) returned false!\n");
            fails++;
        } else {
            init_motion_state(mst);
            init_combat_state(cst);
            sp_write_state_f32(mk, mst, STATE_ELEMS);
            sp_write_state_f32(ck, cst, STATE_ELEMS);

            sp_reset_cpu_state_lock_count();
            SPCommandPacket ccmd, mcmd;
            memset(&ccmd, 0, sizeof(ccmd));
            memset(&mcmd, 0, sizeof(mcmd));
            ccmd.dt_scale = 1.0f; ccmd.flags = 1.0f; ccmd.brake = 0.0f;
            ccmd.throttle = -1.0f; ccmd.blast_power = 10.0f;
            mcmd.dt_scale = 1.0f; mcmd.flags = 0.0f;
            sp_write_cmd(ck, &ccmd);
            sp_write_cmd(mk, &mcmd);
            sp_step(ck, err, sizeof(err));
            sp_step(mk, err, sizeof(err));
            ccmd.flags = 0.0f;
            sp_write_cmd(ck, &ccmd);
            for (int t = 0; t < 10; t++) {
                sp_step(ck, err, sizeof(err));
                sp_step(mk, err, sizeof(err));
            }
            uint64_t locks_link = sp_get_cpu_state_lock_count();
            sp_read_state_f32(mk, mst, STATE_ELEMS);
            float linked_px = st_get(mst, 0, 0);

            init_motion_state(mst);
            init_combat_state(cst);
            sp_write_state_f32(mk, mst, STATE_ELEMS);
            sp_write_state_f32(ck, cst, STATE_ELEMS);
            memset(&ccmd, 0, sizeof(ccmd));
            memset(&mcmd, 0, sizeof(mcmd));
            ccmd.dt_scale = 1.0f; ccmd.flags = 3.0f; ccmd.brake = 0.0f;
            ccmd.throttle = -1.0f; ccmd.blast_power = 6.0f; ccmd.blast_radius = 9.0f;
            mcmd.dt_scale = 1.0f; mcmd.flags = 0.0f;
            sp_write_cmd(ck, &ccmd);
            sp_write_cmd(mk, &mcmd);
            sp_reset_cpu_state_lock_count();
            sp_step(ck, err, sizeof(err));
            sp_step(mk, err, sizeof(err));
            ccmd.flags = 0.0f;
            sp_write_cmd(ck, &ccmd);
            float linked_max_vy = 0.0f, linked_apex_y = 0.0f;
            for (int t = 0; t < 75; t++) {
                sp_step(ck, err, sizeof(err));
                sp_step(mk, err, sizeof(err));
                if (t == 4 || t == 20 || t == 74) {
                    sp_read_state_f32(mk, mst, STATE_ELEMS);
                    float vy_m = st_get(mst, 4, 0), py_m = st_get(mst, 1, 0);
                    if (vy_m > linked_max_vy) linked_max_vy = vy_m;
                    if (py_m > linked_apex_y) linked_apex_y = py_m;
                }
            }
            float linked_land_y = st_get(mst, 1, 0);
            sp_bind_ext_input_surface(mk, NULL);

            printf("    Hitstop frozen 5 ticks: vx %.3f->%.3f vy %.3f->%.3f pos (%.4f,%.4f)->(%.4f,%.4f) | Resume pos (%.3f,%.3f) ts=%.2f\n",
                   vx_hs0, vx_hs4, vy_hs0, vy_hs4, px_hs0, py_hs0, px_hs4, py_hs4, px_res, py_res, eff_ts_res);
            printf("    NPU-to-NPU sp_link_kernels(combat -> motion): pushed actor0 x=%.3f m (locks=%llu) | linked launch max_vy=%.2f apex=%.2f land_y=%.3f\n",
                   linked_px, (unsigned long long)locks_link, linked_max_vy, linked_apex_y, linked_land_y);

            if (locks_hs != 0 || locks_link != 0 ||
                fabsf(vx_hs4 - vx_hs0) > 1e-3f || fabsf(vy_hs4 - vy_hs0) > 1e-3f ||
                fabsf(px_hs4 - px_hs0) > 1e-3f || fabsf(py_hs4 - py_hs0) > 1e-3f ||
                px_res >= px_hs4 - 0.08f || py_res <= py_hs4 + 0.10f || eff_ts_res < 0.95f ||
                linked_px > -0.50f ||
                linked_max_vy > 10.5f || linked_apex_y < 1.0f || linked_apex_y > 3.5f || fabsf(linked_land_y) > 0.05f) {
                fprintf(stderr, "FAIL [4]: Hitstop exact resume or NPU-to-NPU link failed!\n");
                fails++;
            } else {
                printf("    PASS [4]: Hitstop exact pause/resume & zero-lock NPU-to-NPU link verified!\n\n");
            }
        }
    }

    {
        printf("[5] 640-Tick Combined Stress + Pause Freeze + SPWorldBus (32 & 33) + Latency & Bounds Gate...\n");
        init_motion_state(mst);
        init_combat_state(cst);
        sp_write_state_f32(mk, mst, STATE_ELEMS);
        sp_write_state_f32(ck, cst, STATE_ELEMS);

        sp_reset_cpu_state_lock_count();
        double m_us = 0.0, c_us = 0.0;
        const int kTicks = 640;
        for (int t = 0; t < kTicks; t++) {
            float ang = (float)t * 0.07f;
            SPCommandPacket mcmd, ccmd;
            memset(&mcmd, 0, sizeof(mcmd));
            memset(&ccmd, 0, sizeof(ccmd));
            mcmd.dt_scale = 1.0f;
            mcmd.throttle = cosf(ang);
            mcmd.steer = sinf(ang);
            mcmd.wind_x = (t % 90 < 30) ? 1.55f : 1.0f;
            mcmd.wind_y = 0.0f;
            mcmd.quake_amp = (t % 120 == 0 || t % 120 == 14) ? 1.0f : 0.0f;
            mcmd.quake_phase = (t % 160 == 40) ? 1.0f : ((t % 160 == 100) ? 2.0f : 0.0f);
            mcmd.blast_radius = 1.0f;
            mcmd.blast_x = 0.0f;
            mcmd.blast_y = 0.25f * sinf(ang * 0.5f);
            mcmd.blast_z = 0.25f * cosf(ang * 0.5f);
            mcmd.blast_power = (t % 200 > 150) ? 0.6f : 0.0f;
            mcmd.flags = 1.0f;
            sp_write_cmd(mk, &mcmd);

            ccmd.dt_scale = 1.0f;
            ccmd.brake = (float)(t % 16);
            ccmd.throttle = cosf(ang);
            ccmd.steer = sinf(ang);
            if (t % 80 == 0) { ccmd.flags = 1.0f; ccmd.blast_power = 8.0f; }
            else if (t % 80 == 20) { ccmd.flags = 3.0f; ccmd.blast_power = 6.0f; ccmd.blast_radius = 9.0f; ccmd.quake_amp = 0.05f; ccmd.quake_phase = 0.04f; }
            else if (t % 80 == 40) { ccmd.flags = 4.0f; ccmd.blast_power = 7.0f; }
            else if (t % 80 == 60) { ccmd.flags = 5.0f; ccmd.blast_power = 10.0f; ccmd.blast_radius = 6.0f; }
            else { ccmd.flags = 0.0f; ccmd.wind_x = 2.0f * sinf(ang); ccmd.wind_z = 2.0f * cosf(ang); }
            sp_write_cmd(ck, &ccmd);

            double tm = sp_step(mk, err, sizeof(err));
            double tc = sp_step(ck, err, sizeof(err));
            if (tm < 0.0 || tc < 0.0) {
                fprintf(stderr, "FAIL [5]: stress step %d failed: %s\n", t, err);
                fails++;
                break;
            }
            if (t >= 20) { m_us += tm; c_us += tc; }
        }
        uint64_t locks_stress = sp_get_cpu_state_lock_count();
        sp_read_state_f32(mk, mst, STATE_ELEMS);
        sp_read_state_f32(ck, cst, STATE_ELEMS);
        sp_read_aux_output_f32(ck, aux, AUX_ELEMS);

        float m_px_pre = st_get(mst, 0, 0), c_px_pre = st_get(cst, 0, 0);
        SPCommandPacket pcmd;
        memset(&pcmd, 0, sizeof(pcmd));
        pcmd.dt_scale = 0.0f;
        sp_write_cmd(mk, &pcmd);
        sp_write_cmd(ck, &pcmd);
        for (int t = 0; t < 10; t++) {
            sp_step(mk, err, sizeof(err));
            sp_step(ck, err, sizeof(err));
        }
        sp_read_state_f32(mk, mst, STATE_ELEMS);
        sp_read_state_f32(ck, cst, STATE_ELEMS);
        float pause_drift = fabsf(st_get(mst, 0, 0) - m_px_pre) + fabsf(st_get(cst, 0, 0) - c_px_pre);

        double avg_m_us = m_us / (double)(kTicks - 20);
        double avg_c_us = c_us / (double)(kTicks - 20);

        SPSceneManifest man = sp_scene_manifest_default(0);
        SPWorldBus *bus = sp_bus_create(&man, err, sizeof(err));
        int bus_ok = 0;
        if (bus) {
            if (sp_bus_load_module(bus, SP_MOD_CHARACTER_MOTION_3D, err, sizeof(err)) &&
                sp_bus_load_module(bus, SP_MOD_COMBAT_DYNAMICS_3D, err, sizeof(err)) &&
                sp_bus_is_loaded(bus, SP_MOD_CHARACTER_MOTION_3D) &&
                sp_bus_is_loaded(bus, SP_MOD_COMBAT_DYNAMICS_3D) &&
                sp_bus_active_module_count(bus) == 2 &&
                sp_bus_get_kernel(bus, SP_MOD_CHARACTER_MOTION_3D) != NULL &&
                sp_bus_get_kernel(bus, SP_MOD_COMBAT_DYNAMICS_3D) != NULL) {
                bus_ok = 1;
            }
            sp_bus_destroy(bus);
        }

        SPCharacterMotionConfig badM = mcfg; badM.dt = 0.0f;
        SPCombatDynamicsConfig badC = ccfg; badC.ribbon_max_len = -1.0f;
        int reject_ok = (sp_create_character_motion_3d(0, 32, &mcfg, err, sizeof(err)) == NULL &&
                         sp_create_character_motion_3d(64, 64, &mcfg, err, sizeof(err)) == NULL &&
                         sp_create_character_motion_3d(16, 32, &badM, err, sizeof(err)) == NULL &&
                         sp_create_combat_dynamics_3d(16, 32, &badC, err, sizeof(err)) == NULL);

        SPKernel *defM = sp_create_character_motion_3d(8, 32, NULL, err, sizeof(err));
        SPKernel *defC = sp_create_combat_dynamics_3d(8, 32, NULL, err, sizeof(err));
        int null_def_ok = (defM != NULL && defC != NULL);
        sp_destroy_kernel(defM);
        sp_destroy_kernel(defC);

        printf("    640-tick stress: motion=%.1f us/dispatch | combat=%.1f us/dispatch (target <500 us) | locks=%llu\n",
               avg_m_us, avg_c_us, (unsigned long long)locks_stress);
        printf("    Pause drift=%.6f | SPWorldBus(32,33)=%d | RejectBad=%d | NullDefaultCfg=%d\n",
               pause_drift, bus_ok, reject_ok, null_def_ok);

        if (locks_stress != 0 || !check_all_finite(mst, STATE_ELEMS) ||
            !check_all_finite(cst, STATE_ELEMS) || !check_all_finite(aux, AUX_ELEMS) ||
            avg_m_us >= 500.0 || avg_c_us >= 500.0 ||
            pause_drift > 1e-4f || !bus_ok || !reject_ok || !null_def_ok) {
            fprintf(stderr, "FAIL [5]: 640-tick stress, latency, pause, bus, or bounds validation failed!\n");
            fails++;
        } else {
            printf("    PASS [5]: 640-tick finite stress, sub-0.5ms ANE latency, pause freeze, SPWorldBus & bounds verified!\n\n");
        }
    }

    sp_destroy_kernel(ck);
    sp_destroy_kernel(mk);
    free(mst);
    free(cst);
    free(aux);

    if (fails == 0) {
        printf("ALL CHARACTER MOTION 3D & COMBAT DYNAMICS 3D LIVE ANE CHECKS PASSED!\n");
        return 0;
    }
    fprintf(stderr, "CHARACTER MOTION & COMBAT DYNAMICS SUITE FAILED (%d failures)\n", fails);
    return 1;
}
