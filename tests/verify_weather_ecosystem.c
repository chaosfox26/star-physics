#include "../include/star_physics.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GRID_H 16
#define GRID_W 32
#define SLOTS (GRID_H * GRID_W)
#define CHANNELS 16
#define STATE_ELEMS (CHANNELS * SLOTS)
#define AUX_ELEMS (4 * SLOTS)

static float st_get(const float *buf, int ch, int slot) {
    return buf[(size_t)ch * SLOTS + (size_t)slot];
}

static void st_set(float *buf, int ch, int slot, float val) {
    buf[(size_t)ch * SLOTS + (size_t)slot] = val;
}

static int check_all_finite(const float *buf, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(buf[i])) return 0;
    }
    return 1;
}

static void init_weather_state(float *st, float dom_half_xz, float dom_h, float gnd_y) {
    memset(st, 0, STATE_ELEMS * sizeof(float));
    for (int i = 0; i < SLOTS; i++) {
        float fx = fmodf((float)(i + 1) * 0.61803399f, 1.0f) * 2.0f - 1.0f;
        float fz = fmodf((float)(i + 13) * 0.38196601f, 1.0f) * 2.0f - 1.0f;
        float fy = fmodf((float)(i + 7) * 0.75487767f, 1.0f);
        st_set(st, 0, i, fx * dom_half_xz * 0.85f);
        st_set(st, 1, i, gnd_y + (0.15f + 0.80f * fy) * dom_h);
        st_set(st, 2, i, fz * dom_half_xz * 0.85f);
        st_set(st, 11, i, 0.50f);
    }
}

static void init_ecosystem_state(float *st) {
    memset(st, 0, STATE_ELEMS * sizeof(float));
    for (int i = 0; i < SLOTS; i++) {
        int guild = i / 128;
        int local = i % 128;
        float ang = (float)local * (6.2831853f / 128.0f);
        float frac = 0.25f + 0.55f * fmodf((float)(local + 3) * 0.61803399f, 1.0f);
        float hx = 0.0f, hy = 0.0f, hz = 0.0f, hr = 12.0f, py = 1.0f;
        float noct = 0.0f, curio = 0.0f;
        if (guild == 0) {
            hx = 0.0f; hy = 0.0f; hz = 0.0f; hr = 16.0f;
            py = 11.0f + 5.0f * sinf(ang);
            noct = 0.0f;
        } else if (guild == 1) {
            hx = 40.0f; hy = 0.0f; hz = 0.0f; hr = 10.0f;
            py = -0.80f - 0.50f * fmodf((float)local * 0.37f, 1.0f);
            noct = 0.25f;
        } else if (guild == 2) {
            hx = 0.0f; hy = 0.0f; hz = 40.0f; hr = 9.0f;
            py = 1.20f + 1.20f * fmodf((float)local * 0.43f, 1.0f);
            noct = (local >= 64) ? 1.0f : 0.0f;
        } else {
            hx = -40.0f; hy = 0.0f; hz = 0.0f; hr = 14.0f;
            py = 0.05f;
            noct = (local >= 96) ? 1.0f : 0.0f;
            curio = (local >= 64 && local < 96) ? 1.0f : 0.0f;
        }
        st_set(st, 0, i, hx + cosf(ang) * hr * frac);
        st_set(st, 1, i, py);
        st_set(st, 2, i, hz + sinf(ang) * hr * frac);
        st_set(st, 3, i, -sinf(ang) * 1.5f);
        st_set(st, 4, i, 0.0f);
        st_set(st, 5, i, cosf(ang) * 1.5f);
        st_set(st, 6, i, (float)guild);
        st_set(st, 7, i, hx);
        st_set(st, 8, i, hy);
        st_set(st, 9, i, hz);
        st_set(st, 10, i, hr);
        st_set(st, 11, i, -sinf(ang));
        st_set(st, 12, i, cosf(ang));
        st_set(st, 13, i, noct);
        st_set(st, 14, i, curio);
        st_set(st, 15, i, fmodf(ang, 3.14159f));
    }
}

static float mean_guild_dist_home(const float *st, int guild) {
    int start = guild * 128;
    float sum = 0.0f;
    for (int i = start; i < start + 128; i++) {
        float dx = st_get(st, 0, i) - st_get(st, 7, i);
        float dz = st_get(st, 2, i) - st_get(st, 9, i);
        sum += hypotf(dx, dz);
    }
    return sum / 128.0f;
}

static float mean_guild_y(const float *st, int guild) {
    int start = guild * 128;
    float sum = 0.0f;
    for (int i = start; i < start + 128; i++) {
        sum += st_get(st, 1, i);
    }
    return sum / 128.0f;
}

static float mean_range_speed(const float *st, int start, int count) {
    float sum = 0.0f;
    for (int i = start; i < start + count; i++) {
        float vx = st_get(st, 3, i);
        float vy = st_get(st, 4, i);
        float vz = st_get(st, 5, i);
        sum += sqrtf(vx * vx + vy * vy + vz * vz);
    }
    return sum / (float)count;
}

int main(void) {
    if (!sp_init()) {
        fprintf(stderr, "FAIL: sp_init failed\n");
        return 1;
    }
    SPHardwareInfo hw = sp_get_hardware_info();
    printf("===========================================================================\n");
    printf("STAR PHYSICS WEATHER SIM 3D & ECOSYSTEM BOIDS 3D LIVE ANE SUITE (M9)\n");
    printf("ANE Engines: %d | Cores: %d | Grid: %dx%d (%d batched slots)\n",
           hw.num_anes, hw.num_ane_cores, GRID_H, GRID_W, SLOTS);
    printf("===========================================================================\n\n");

    char err[256] = {0};
    int fails = 0;

    SPWeatherSimConfig wcfg = sp_weather_sim_config_default();
    SPEcosystemBoidsConfig ecfg = sp_ecosystem_boids_config_default();

    SPKernel *wk = sp_create_weather_sim_3d(GRID_H, GRID_W, &wcfg, err, sizeof(err));
    if (!wk) {
        fprintf(stderr, "FAIL: sp_create_weather_sim_3d: %s\n", err);
        return 1;
    }
    SPKernel *ek = sp_create_ecosystem_boids_3d(GRID_H, GRID_W, &ecfg, err, sizeof(err));
    if (!ek) {
        fprintf(stderr, "FAIL: sp_create_ecosystem_boids_3d: %s\n", err);
        sp_destroy_kernel(wk);
        return 1;
    }

    float *wst = (float *)calloc(STATE_ELEMS, sizeof(float));
    float *waux = (float *)calloc(AUX_ELEMS, sizeof(float));
    float *est = (float *)calloc(STATE_ELEMS, sizeof(float));
    if (!wst || !waux || !est) {
        fprintf(stderr, "FAIL: out of memory\n");
        sp_destroy_kernel(ek);
        sp_destroy_kernel(wk);
        free(wst); free(waux); free(est);
        return 1;
    }

    {
        printf("[1] Weather Sim 3D: Rain, Storm, Snow, Hail Bounce, Blizzard, Tornado Vortex & Wraparound...\n");
        SPCommandPacket cmd;
        init_weather_state(wst, wcfg.domain_half_xz, wcfg.domain_height, wcfg.ground_y);
        sp_write_state_f32(wk, wst, STATE_ELEMS);

        sp_reset_cpu_state_lock_count();
        memset(&cmd, 0, sizeof(cmd));
        cmd.dt_scale = 1.0f;
        cmd.flags = 1.0f;
        cmd.blast_power = 0.85f;
        cmd.wind_x = 4.5f;
        sp_write_cmd(wk, &cmd);
        for (int t = 0; t < 60; t++) {
            if (sp_step(wk, err, sizeof(err)) < 0.0) { fails++; break; }
        }
        uint64_t locks_rain = sp_get_cpu_state_lock_count();
        sp_read_state_f32(wk, wst, STATE_ELEMS);
        sp_read_aux_output_f32(wk, waux, AUX_ELEMS);
        float rain_vx = 0.0f, rain_vy = 0.0f;
        for (int i = 0; i < SLOTS; i++) {
            rain_vx += st_get(wst, 3, i);
            rain_vy += st_get(wst, 4, i);
        }
        rain_vx /= (float)SLOTS;
        rain_vy /= (float)SLOTS;
        float rain_wet = st_get(wst, 12, 0);
        float rain_aux_diff = fabsf(waux[0] - rain_wet);

        cmd.flags = 2.0f;
        cmd.blast_power = 1.0f;
        cmd.wind_x = 12.0f;
        sp_write_cmd(wk, &cmd);
        sp_reset_cpu_state_lock_count();
        for (int t = 0; t < 60; t++) sp_step(wk, err, sizeof(err));
        uint64_t locks_storm = sp_get_cpu_state_lock_count();
        sp_read_state_f32(wk, wst, STATE_ELEMS);
        sp_read_aux_output_f32(wk, waux, AUX_ELEMS);
        float storm_vy = 0.0f;
        for (int i = 0; i < SLOTS; i++) storm_vy += st_get(wst, 4, i);
        storm_vy /= (float)SLOTS;
        float storm_chg = waux[3 * SLOTS + 0];

        init_weather_state(wst, wcfg.domain_half_xz, wcfg.domain_height, wcfg.ground_y);
        sp_write_state_f32(wk, wst, STATE_ELEMS);
        memset(&cmd, 0, sizeof(cmd));
        cmd.dt_scale = 1.0f;
        cmd.flags = 3.0f;
        cmd.blast_power = 1.0f;
        cmd.wind_x = 3.0f;
        sp_write_cmd(wk, &cmd);
        for (int t = 0; t < 60; t++) sp_step(wk, err, sizeof(err));
        sp_read_state_f32(wk, wst, STATE_ELEMS);
        float snow_vy = 0.0f;
        for (int i = 0; i < SLOTS; i++) snow_vy += st_get(wst, 4, i);
        snow_vy /= (float)SLOTS;
        float snow_accum = st_get(wst, 13, 0);

        init_weather_state(wst, wcfg.domain_half_xz, wcfg.domain_height, wcfg.ground_y);
        for (int i = 0; i < 32; i++) {
            st_set(wst, 1, i, 2.5f);
            st_set(wst, 4, i, -18.0f);
            st_set(wst, 7, i, 0.0f);
        }
        sp_write_state_f32(wk, wst, STATE_ELEMS);
        memset(&cmd, 0, sizeof(cmd));
        cmd.dt_scale = 1.0f;
        cmd.flags = 4.0f;
        cmd.blast_power = 1.0f;
        sp_write_cmd(wk, &cmd);
        int hail_bounced_seen = 0;
        int hail_respawned_seen = 0;
        float hail_max_up_vy = -100.0f;
        for (int t = 0; t < 110; t++) {
            sp_step(wk, err, sizeof(err));
            if (t == 12 || t == 14 || t == 16 || t == 18 || t == 80 || t == 109) {
                sp_read_state_f32(wk, wst, STATE_ELEMS);
                for (int i = 0; i < 32; i++) {
                    float vy = st_get(wst, 4, i);
                    float bnc = st_get(wst, 7, i);
                    float py = st_get(wst, 1, i);
                    if (vy > hail_max_up_vy) hail_max_up_vy = vy;
                    if (vy > 2.0f && bnc > 0.5f && py > wcfg.ground_y) hail_bounced_seen++;
                    if (t >= 80 && bnc < 0.1f && py > wcfg.ground_y + 8.0f) hail_respawned_seen++;
                }
            }
        }

        init_weather_state(wst, wcfg.domain_half_xz, wcfg.domain_height, wcfg.ground_y);
        sp_write_state_f32(wk, wst, STATE_ELEMS);
        memset(&cmd, 0, sizeof(cmd));
        cmd.dt_scale = 1.0f;
        cmd.flags = 5.0f;
        cmd.blast_power = 1.0f;
        cmd.wind_x = -16.0f;
        cmd.quake_amp = 2.0f;
        sp_write_cmd(wk, &cmd);
        for (int t = 0; t < 60; t++) sp_step(wk, err, sizeof(err));
        sp_read_state_f32(wk, wst, STATE_ELEMS);
        float blizz_vx = 0.0f;
        for (int i = 0; i < SLOTS; i++) blizz_vx += st_get(wst, 3, i);
        blizz_vx /= (float)SLOTS;
        float blizz_snow = st_get(wst, 13, 0);

        init_weather_state(wst, wcfg.domain_half_xz, wcfg.domain_height, wcfg.ground_y);
        for (int i = 0; i < SLOTS; i++) {
            float ang = (float)i * (6.2831853f / (float)SLOTS);
            float rad = 2.5f + 10.0f * fmodf((float)(i + 1) * 0.61803399f, 1.0f);
            st_set(wst, 0, i, cosf(ang) * rad);
            st_set(wst, 1, i, 2.0f + 8.0f * fmodf((float)(i + 5) * 0.38196601f, 1.0f));
            st_set(wst, 2, i, sinf(ang) * rad);
            st_set(wst, 3, i, 0.0f);
            st_set(wst, 4, i, 0.0f);
            st_set(wst, 5, i, 0.0f);
        }
        sp_write_state_f32(wk, wst, STATE_ELEMS);
        memset(&cmd, 0, sizeof(cmd));
        cmd.dt_scale = 1.0f;
        cmd.flags = 6.0f;
        cmd.blast_power = 1.0f;
        cmd.blast_radius = 10.0f;
        sp_write_cmd(wk, &cmd);
        sp_reset_cpu_state_lock_count();
        for (int t = 0; t < 45; t++) sp_step(wk, err, sizeof(err));
        uint64_t locks_torn = sp_get_cpu_state_lock_count();
        sp_read_state_f32(wk, wst, STATE_ELEMS);
        sp_read_aux_output_f32(wk, waux, AUX_ELEMS);
        float torn_ang_mom = 0.0f, torn_inner_vy = 0.0f;
        int inner_cnt = 0;
        for (int i = 0; i < SLOTS; i++) {
            float rx = st_get(wst, 0, i);
            float rz = st_get(wst, 2, i);
            float vx = st_get(wst, 3, i);
            float vy = st_get(wst, 4, i);
            float vz = st_get(wst, 5, i);
            torn_ang_mom += (rx * vz - rz * vx);
            if (hypotf(rx, rz) < 10.0f) {
                torn_inner_vy += vy;
                inner_cnt++;
            }
        }
        torn_ang_mom /= (float)SLOTS;
        torn_inner_vy = inner_cnt > 0 ? (torn_inner_vy / (float)inner_cnt) : 0.0f;
        int center_slot = (GRID_H / 2) * GRID_W + (GRID_W / 2);
        float torn_chg_center = waux[3 * SLOTS + center_slot];
        float torn_chg_corner = waux[3 * SLOTS + 0];

        cmd.blast_x = 120.0f;
        cmd.blast_z = -85.0f;
        sp_write_cmd(wk, &cmd);
        sp_step(wk, err, sizeof(err));
        sp_step(wk, err, sizeof(err));
        sp_read_state_f32(wk, wst, STATE_ELEMS);
        float max_dx_wrap = 0.0f, max_dz_wrap = 0.0f;
        for (int i = 0; i < SLOTS; i++) {
            float dx = fabsf(st_get(wst, 0, i) - 120.0f);
            float dz = fabsf(st_get(wst, 2, i) - (-85.0f));
            if (dx > max_dx_wrap) max_dx_wrap = dx;
            if (dz > max_dz_wrap) max_dz_wrap = dz;
        }

        printf("    Rain vx=%.2f vy=%.2f wet=%.3f (auxDiff=%.5f) | Storm vy=%.2f chg=%.3f\n",
               rain_vx, rain_vy, rain_wet, rain_aux_diff, storm_vy, storm_chg);
        printf("    Snow vy=%.2f accum=%.3f | Hail maxUpVy=%.2f bounces=%d respawns=%d\n",
               snow_vy, snow_accum, hail_max_up_vy, hail_bounced_seen, hail_respawned_seen);
        printf("    Blizzard vx=%.2f snow=%.3f | Tornado L_y=%.1f innerVy=%.2f chgCenter=%.3f>corner=%.3f\n",
               blizz_vx, blizz_snow, torn_ang_mom, torn_inner_vy, torn_chg_center, torn_chg_corner);
        printf("    Domain wraparound @ (120,-85): max|dx|=%.2f max|dz|=%.2f (bound=%.2f) | locks=%llu/%llu/%llu\n",
               max_dx_wrap, max_dz_wrap, wcfg.domain_half_xz + 0.5f,
               (unsigned long long)locks_rain, (unsigned long long)locks_storm, (unsigned long long)locks_torn);

        if (locks_rain != 0 || locks_storm != 0 || locks_torn != 0 ||
            !check_all_finite(wst, STATE_ELEMS) || !check_all_finite(waux, AUX_ELEMS) ||
            rain_vy > -8.0f || rain_vx < 2.0f || rain_wet < 0.05f || rain_aux_diff > 1e-3f ||
            storm_vy >= rain_vy - 1.5f || storm_chg < 0.15f ||
            snow_vy < -3.5f || snow_vy > -0.5f || snow_accum < 0.03f ||
            hail_max_up_vy < 3.0f || hail_bounced_seen < 10 || hail_respawned_seen < 5 ||
            blizz_vx > -8.0f || blizz_snow <= snow_accum ||
            torn_ang_mom < 15.0f || torn_inner_vy < 1.5f || torn_chg_center <= torn_chg_corner ||
            max_dx_wrap > wcfg.domain_half_xz + 0.5f || max_dz_wrap > wcfg.domain_half_xz + 0.5f) {
            fprintf(stderr, "FAIL [1]: Weather precipitation modes or wraparound invariant failed!\n");
            fails++;
        } else {
            printf("    PASS [1]: All 7 weather modes, hail bounce, tornado vortex & player wraparound verified!\n\n");
        }
    }

    {
        printf("[2] Weather Surface States: Smooth Blending, Wet/Dry Decay, Snow Melt, Drought, Pause & NaN Guard...\n");
        SPCommandPacket cmd;
        init_weather_state(wst, wcfg.domain_half_xz, wcfg.domain_height, wcfg.ground_y);
        sp_write_state_f32(wk, wst, STATE_ELEMS);

        memset(&cmd, 0, sizeof(cmd));
        cmd.dt_scale = 1.0f;
        cmd.flags = 1.0f;
        cmd.blast_power = 1.0f;
        sp_write_cmd(wk, &cmd);
        sp_reset_cpu_state_lock_count();
        sp_step(wk, err, sizeof(err));
        uint64_t locks_s1 = sp_get_cpu_state_lock_count();
        sp_read_state_f32(wk, wst, STATE_ELEMS);
        float int_tick1 = st_get(wst, 10, 0);

        for (int t = 0; t < 180; t++) sp_step(wk, err, sizeof(err));
        sp_read_state_f32(wk, wst, STATE_ELEMS);
        sp_read_aux_output_f32(wk, waux, AUX_ELEMS);
        float int_rain = st_get(wst, 10, 0);
        float wet_peak = waux[0 * SLOTS + 0];

        memset(&cmd, 0, sizeof(cmd));
        cmd.dt_scale = 1.0f;
        cmd.flags = 0.0f;
        cmd.throttle = 0.6f;
        cmd.steer = 0.8f;
        sp_write_cmd(wk, &cmd);
        sp_reset_cpu_state_lock_count();
        for (int t = 0; t < 180; t++) sp_step(wk, err, sizeof(err));
        uint64_t locks_dry_a = sp_get_cpu_state_lock_count();
        sp_read_aux_output_f32(wk, waux, AUX_ELEMS);
        float wet_mid = waux[0 * SLOTS + 0];
        sp_reset_cpu_state_lock_count();
        for (int t = 0; t < 360; t++) sp_step(wk, err, sizeof(err));
        uint64_t locks_dry_b = sp_get_cpu_state_lock_count();
        uint64_t locks_dry = locks_dry_a + locks_dry_b;
        sp_read_aux_output_f32(wk, waux, AUX_ELEMS);
        float wet_end = waux[0 * SLOTS + 0];
        float drought_peak = waux[2 * SLOTS + 0];

        cmd.flags = 2.0f;
        cmd.blast_power = 1.0f;
        cmd.throttle = 0.0f;
        cmd.steer = 0.0f;
        sp_write_cmd(wk, &cmd);
        for (int t = 0; t < 180; t++) sp_step(wk, err, sizeof(err));
        sp_read_aux_output_f32(wk, waux, AUX_ELEMS);
        float drought_quenched = waux[2 * SLOTS + 0];

        cmd.flags = 5.0f;
        cmd.blast_power = 1.0f;
        cmd.throttle = -0.5f;
        sp_write_cmd(wk, &cmd);
        for (int t = 0; t < 240; t++) sp_step(wk, err, sizeof(err));
        sp_read_aux_output_f32(wk, waux, AUX_ELEMS);
        float snow_peak = waux[1 * SLOTS + 0];

        cmd.flags = 0.0f;
        cmd.blast_power = 0.0f;
        cmd.throttle = 0.8f;
        sp_write_cmd(wk, &cmd);
        for (int t = 0; t < 240; t++) sp_step(wk, err, sizeof(err));
        sp_read_state_f32(wk, wst, STATE_ELEMS);
        sp_read_aux_output_f32(wk, waux, AUX_ELEMS);
        float snow_melted = waux[1 * SLOTS + 0];

        float pre_px = st_get(wst, 0, 0), pre_wet = st_get(wst, 12, 0), pre_snw = st_get(wst, 13, 0);
        memset(&cmd, 0, sizeof(cmd));
        cmd.dt_scale = 0.0f;
        cmd.flags = 6.0f;
        cmd.blast_power = 1.0f;
        cmd.wind_x = 30.0f;
        sp_write_cmd(wk, &cmd);
        sp_reset_cpu_state_lock_count();
        for (int t = 0; t < 15; t++) sp_step(wk, err, sizeof(err));
        uint64_t locks_pause = sp_get_cpu_state_lock_count();
        sp_read_state_f32(wk, wst, STATE_ELEMS);
        float pause_drift = fabsf(st_get(wst, 0, 0) - pre_px) +
                            fabsf(st_get(wst, 12, 0) - pre_wet) +
                            fabsf(st_get(wst, 13, 0) - pre_snw);

        SPCommandPacket hostile;
        hostile.gravity_y = NAN; hostile.dt_scale = INFINITY;
        hostile.blast_x = 1e9f; hostile.blast_y = -1e9f; hostile.blast_z = NAN;
        hostile.blast_power = INFINITY; hostile.blast_radius = -10.0f;
        hostile.quake_amp = 1e7f; hostile.quake_phase = -INFINITY;
        hostile.throttle = NAN; hostile.steer = INFINITY; hostile.brake = -5.0f;
        hostile.wind_x = 1e8f; hostile.wind_y = -1e8f; hostile.wind_z = NAN; hostile.flags = 99.0f;
        sp_write_cmd(wk, &hostile);
        sp_step(wk, err, sizeof(err));
        sp_read_state_f32(wk, wst, STATE_ELEMS);
        sp_read_aux_output_f32(wk, waux, AUX_ELEMS);
        int hostile_ok = check_all_finite(wst, STATE_ELEMS) && check_all_finite(waux, AUX_ELEMS);

        printf("    Smooth blend tick1=%.3f -> steady=%.3f | Wetness %.3f -> %.3f -> %.3f\n",
               int_tick1, int_rain, wet_peak, wet_mid, wet_end);
        printf("    Drought rise=%.3f -> storm quench=%.3f | Snow peak=%.3f -> warm melt=%.3f\n",
               drought_peak, drought_quenched, snow_peak, snow_melted);
        printf("    Pause drift=%.6f (locks=%llu) | Hostile NaN/Inf finite=%d | locks_s1=%llu\n",
               pause_drift, (unsigned long long)locks_pause, hostile_ok, (unsigned long long)locks_s1);

        if (locks_s1 != 0 || locks_dry != 0 || locks_pause != 0 ||
            int_tick1 <= 0.01f || int_tick1 >= 0.20f || int_rain < 0.85f ||
            wet_peak < 0.25f || wet_mid >= wet_peak || wet_end >= wet_mid ||
            drought_peak < 0.08f || drought_quenched >= drought_peak * 0.55f ||
            snow_peak < 0.25f || snow_melted >= snow_peak * 0.75f ||
            pause_drift > 1e-5f || !hostile_ok) {
            fprintf(stderr, "FAIL [2]: Weather surface states, smooth blending, pause, or NaN guard failed!\n");
            fails++;
        } else {
            printf("    PASS [2]: Smooth blending, wetness/dry decay, drought, snow melt, pause & NaN guard verified!\n\n");
        }
    }

    {
        printf("[3] Ecosystem Boids 3D: 4 Guilds (512 Creatures) Bounds, Diurnal Rest, Storm Shelter & Player Flee/Curiosity...\n");
        init_ecosystem_state(est);
        sp_write_state_f32(ek, est, STATE_ELEMS);

        SPCommandPacket cmd;
        memset(&cmd, 0, sizeof(cmd));
        cmd.dt_scale = 1.0f;
        cmd.quake_phase = 0.50f;
        cmd.flags = 1.0f;
        sp_write_cmd(ek, &cmd);
        sp_reset_cpu_state_lock_count();
        for (int t = 0; t < 120; t++) {
            if (sp_step(ek, err, sizeof(err)) < 0.0) { fails++; break; }
        }
        uint64_t locks_day = sp_get_cpu_state_lock_count();
        sp_read_state_f32(ek, est, STATE_ELEMS);

        int bounds_bad = 0, alt_bad = 0, head_bad = 0, phase_bad = 0;
        for (int i = 0; i < SLOTS; i++) {
            int g = i / 128;
            float px = st_get(est, 0, i), py = st_get(est, 1, i), pz = st_get(est, 2, i);
            float hx = st_get(est, 7, i), hy = st_get(est, 8, i), hz = st_get(est, 9, i), hr = st_get(est, 10, i);
            float dist_h = hypotf(px - hx, pz - hz);
            if (dist_h > hr * 1.25f + 0.15f) bounds_bad++;
            float loY = hy, hiY = hy;
            if (g == 0) { loY = hy + ecfg.aerial_min_y; hiY = hy + ecfg.aerial_max_y; }
            else if (g == 1) { loY = hy + ecfg.aquatic_min_y; hiY = hy + ecfg.aquatic_max_y; }
            else if (g == 2) { loY = hy + ecfg.insect_min_y; hiY = hy + ecfg.insect_max_y; }
            else { loY = hy; hiY = hy + ecfg.land_max_y; }
            if (py < loY - 0.05f || py > hiY + 0.05f) alt_bad++;
            float hl = hypotf(st_get(est, 11, i), st_get(est, 12, i));
            if (!isfinite(hl) || fabsf(hl - 1.0f) > 0.04f) head_bad++;
            float ph = st_get(est, 15, i);
            if (!isfinite(ph) || fabsf(ph) > 3.20f) phase_bad++;
        }

        float day_spd_butt = mean_range_speed(est, 256, 64);
        float day_spd_ffly = mean_range_speed(est, 320, 64);
        float day_spd_bird = mean_range_speed(est, 0, 128);
        float sun_dist[4], sun_y[4];
        for (int g = 0; g < 4; g++) {
            sun_dist[g] = mean_guild_dist_home(est, g);
            sun_y[g] = mean_guild_y(est, g);
        }

        cmd.quake_phase = 0.0f;
        cmd.flags = 1.0f;
        sp_write_cmd(ek, &cmd);
        for (int t = 0; t < 150; t++) sp_step(ek, err, sizeof(err));
        sp_read_state_f32(ek, est, STATE_ELEMS);
        float night_spd_butt = mean_range_speed(est, 256, 64);
        float night_spd_ffly = mean_range_speed(est, 320, 64);
        float night_spd_bird = mean_range_speed(est, 0, 128);

        cmd.quake_phase = 0.50f;
        cmd.quake_amp = 1.0f;
        sp_write_cmd(ek, &cmd);
        sp_reset_cpu_state_lock_count();
        for (int t = 0; t < 180; t++) sp_step(ek, err, sizeof(err));
        uint64_t locks_shelt = sp_get_cpu_state_lock_count();
        sp_read_state_f32(ek, est, STATE_ELEMS);
        float storm_dist[4], storm_y[4];
        for (int g = 0; g < 4; g++) {
            storm_dist[g] = mean_guild_dist_home(est, g);
            storm_y[g] = mean_guild_y(est, g);
        }

        init_ecosystem_state(est);
        st_set(est, 0, 384, -38.0f); st_set(est, 1, 384, 0.0f); st_set(est, 2, 384, 0.0f);
        st_set(est, 3, 384, 0.0f); st_set(est, 4, 384, 0.0f); st_set(est, 5, 384, 0.0f);
        st_set(est, 14, 384, 0.0f);
        st_set(est, 0, 448, -33.5f); st_set(est, 1, 448, 0.0f); st_set(est, 2, 448, 0.0f);
        st_set(est, 3, 448, 0.0f); st_set(est, 4, 448, 0.0f); st_set(est, 5, 448, 0.0f);
        st_set(est, 14, 448, 1.0f);
        sp_write_state_f32(ek, est, STATE_ELEMS);

        memset(&cmd, 0, sizeof(cmd));
        cmd.dt_scale = 1.0f;
        cmd.blast_x = -40.0f;
        cmd.blast_y = 0.0f;
        cmd.blast_z = 0.0f;
        cmd.blast_power = 1.5f;
        cmd.quake_phase = 0.50f;
        cmd.flags = 1.0f;
        sp_write_cmd(ek, &cmd);
        float prev_shy_x = -38.0f, prev_shy_z = 0.0f;
        float max_single_step_shy = 0.0f;
        for (int t = 0; t < 45; t++) {
            sp_step(ek, err, sizeof(err));
            sp_read_state_f32(ek, est, STATE_ELEMS);
            float sx = st_get(est, 0, 384), sz = st_get(est, 2, 384);
            float dstep = hypotf(sx - prev_shy_x, sz - prev_shy_z);
            if (dstep > max_single_step_shy) max_single_step_shy = dstep;
            prev_shy_x = sx;
            prev_shy_z = sz;
        }
        float shy_dist_after = hypotf(st_get(est, 0, 384) - (-40.0f), st_get(est, 2, 384));
        float curio_dist_after = hypotf(st_get(est, 0, 448) - (-40.0f), st_get(est, 2, 448));

        printf("    Bounds bad=%d altBad=%d headBad=%d phaseBad=%d | locks=%llu/%llu\n",
               bounds_bad, alt_bad, head_bad, phase_bad, (unsigned long long)locks_day, (unsigned long long)locks_shelt);
        printf("    Diurnal: Day(bird=%.2f butt=%.2f ffly=%.2f) -> Night(bird=%.2f butt=%.2f ffly=%.2f)\n",
               day_spd_bird, day_spd_butt, day_spd_ffly, night_spd_bird, night_spd_butt, night_spd_ffly);
        printf("    Storm shelter dist (sun->storm): Air %.1f->%.1f | Aqua %.1f->%.1f | Ins %.1f->%.1f | Land %.1f->%.1f\n",
               sun_dist[0], storm_dist[0], sun_dist[1], storm_dist[1], sun_dist[2], storm_dist[2], sun_dist[3], storm_dist[3]);
        printf("    Storm altitude (sun->storm): AirY %.2f->%.2f | AquaY %.2f->%.2f\n",
               sun_y[0], storm_y[0], sun_y[1], storm_y[1]);
        printf("    Player @ x=-40: Shy dist 2.00->%.2f m (maxStep=%.3f m <= %.3f m) | Curious dist 6.50->%.2f m\n",
               shy_dist_after, max_single_step_shy, ecfg.land_speed * 1.9f * ecfg.dt + 0.05f, curio_dist_after);

        if (locks_day != 0 || locks_shelt != 0 || !check_all_finite(est, STATE_ELEMS) ||
            bounds_bad != 0 || alt_bad != 0 || head_bad != 0 || phase_bad != 0 ||
            day_spd_butt <= day_spd_ffly * 1.8f ||
            night_spd_ffly <= day_spd_ffly * 1.8f ||
            night_spd_bird >= day_spd_bird * 0.55f ||
            storm_dist[0] >= sun_dist[0] * 0.70f ||
            storm_dist[1] >= sun_dist[1] * 0.75f ||
            storm_dist[2] >= sun_dist[2] * 0.75f ||
            storm_dist[3] >= sun_dist[3] * 0.75f ||
            storm_y[0] >= sun_y[0] - 1.5f ||
            storm_y[1] >= sun_y[1] - 0.15f ||
            shy_dist_after <= 4.0f ||
            max_single_step_shy > ecfg.land_speed * 1.9f * ecfg.dt + 0.05f ||
            curio_dist_after >= 5.9f) {
            fprintf(stderr, "FAIL [3]: Ecosystem boids guild bounds, diurnal, shelter, or flee/curiosity check failed!\n");
            fails++;
        } else {
            printf("    PASS [3]: All 4 wildlife guilds, diurnal/nocturnal rest, storm shelter & flee/curiosity verified!\n\n");
        }
    }

    {
        printf("[4] Zero-Lock NPU-to-NPU sp_link_kernels(weather -> ecosystem) Storm Shelter Coupling...\n");
        if (!sp_link_kernels(wk, ek)) {
            fprintf(stderr, "FAIL [4]: sp_link_kernels(wk, ek) returned false!\n");
            fails++;
        } else {
            init_weather_state(wst, wcfg.domain_half_xz, wcfg.domain_height, wcfg.ground_y);
            init_ecosystem_state(est);
            sp_write_state_f32(wk, wst, STATE_ELEMS);
            sp_write_state_f32(ek, est, STATE_ELEMS);

            SPCommandPacket wcmd, ecmd;
            memset(&wcmd, 0, sizeof(wcmd));
            memset(&ecmd, 0, sizeof(ecmd));
            wcmd.dt_scale = 1.0f;
            wcmd.flags = 2.0f;
            wcmd.blast_power = 1.0f;
            wcmd.wind_x = 14.0f;
            ecmd.dt_scale = 1.0f;
            ecmd.quake_amp = 0.0f;
            ecmd.quake_phase = 0.50f;
            ecmd.flags = 1.0f;
            sp_write_cmd(wk, &wcmd);
            sp_write_cmd(ek, &ecmd);

            sp_reset_cpu_state_lock_count();
            for (int t = 0; t < 180; t++) {
                if (sp_step(wk, err, sizeof(err)) < 0.0 || sp_step(ek, err, sizeof(err)) < 0.0) {
                    fails++;
                    break;
                }
            }
            uint64_t locks_link = sp_get_cpu_state_lock_count();
            sp_read_aux_output_f32(wk, waux, AUX_ELEMS);
            sp_read_state_f32(ek, est, STATE_ELEMS);
            float linked_chg = waux[3 * SLOTS + 0];
            float linked_air_dist = mean_guild_dist_home(est, 0);
            float linked_air_y = mean_guild_y(est, 0);
            sp_bind_ext_input_surface(ek, NULL);

            printf("    Linked storm charge=%.3f -> Aerial dist=%.2f m, altY=%.2f m (locks=%llu)\n",
                   linked_chg, linked_air_dist, linked_air_y, (unsigned long long)locks_link);

            if (locks_link != 0 || linked_chg < 0.40f || linked_air_dist > 5.5f || linked_air_y > 9.0f) {
                fprintf(stderr, "FAIL [4]: NPU-to-NPU weather->ecosystem coupling failed!\n");
                fails++;
            } else {
                printf("    PASS [4]: Zero-lock NPU-to-NPU weather->ecosystem storm shelter coupling verified!\n\n");
            }
        }
    }

    {
        printf("[5] 640-Tick Combined Stress + Pause Freeze + SPWorldBus(34, 35) + Latency (<0.5ms) & Bounds...\n");
        init_weather_state(wst, wcfg.domain_half_xz, wcfg.domain_height, wcfg.ground_y);
        init_ecosystem_state(est);
        sp_write_state_f32(wk, wst, STATE_ELEMS);
        sp_write_state_f32(ek, est, STATE_ELEMS);

        sp_reset_cpu_state_lock_count();
        double w_us = 0.0, e_us = 0.0;
        const int kTicks = 640;
        for (int t = 0; t < kTicks; t++) {
            float ang = (float)t * 0.05f;
            SPCommandPacket wcmd, ecmd;
            memset(&wcmd, 0, sizeof(wcmd));
            memset(&ecmd, 0, sizeof(ecmd));
            wcmd.dt_scale = 1.0f;
            wcmd.flags = (float)((t / 90) % 7);
            wcmd.blast_x = 12.0f * cosf(ang * 0.3f);
            wcmd.blast_z = 12.0f * sinf(ang * 0.3f);
            wcmd.blast_power = (wcmd.flags > 0.5f) ? 0.9f : 0.0f;
            wcmd.blast_radius = 9.0f;
            wcmd.wind_x = 8.0f * cosf(ang);
            wcmd.wind_z = 8.0f * sinf(ang);
            wcmd.quake_amp = 1.0f;
            wcmd.quake_phase = ang;
            sp_write_cmd(wk, &wcmd);

            ecmd.dt_scale = 1.0f;
            ecmd.blast_x = 25.0f * cosf(ang * 0.5f);
            ecmd.blast_y = 0.5f;
            ecmd.blast_z = 25.0f * sinf(ang * 0.5f);
            ecmd.blast_power = 1.0f;
            ecmd.quake_amp = (t % 240 > 180) ? 0.85f : 0.0f;
            ecmd.quake_phase = fmodf((float)t / 320.0f, 1.0f);
            ecmd.wind_x = wcmd.wind_x;
            ecmd.wind_z = wcmd.wind_z;
            ecmd.flags = 1.0f;
            sp_write_cmd(ek, &ecmd);

            double tw = sp_step(wk, err, sizeof(err));
            double te = sp_step(ek, err, sizeof(err));
            if (tw < 0.0 || te < 0.0) {
                fprintf(stderr, "FAIL [5]: stress step %d failed: %s\n", t, err);
                fails++;
                break;
            }
            if (t >= 20) {
                w_us += tw;
                e_us += te;
            }
        }
        uint64_t locks_stress = sp_get_cpu_state_lock_count();
        sp_read_state_f32(wk, wst, STATE_ELEMS);
        sp_read_aux_output_f32(wk, waux, AUX_ELEMS);
        sp_read_state_f32(ek, est, STATE_ELEMS);

        int eco_head_bad = 0;
        for (int i = 0; i < SLOTS; i++) {
            float hl = hypotf(st_get(est, 11, i), st_get(est, 12, i));
            if (!isfinite(hl) || fabsf(hl - 1.0f) > 0.05f) eco_head_bad++;
        }

        float e_px_pre = st_get(est, 0, 0), e_ph_pre = st_get(est, 15, 0);
        SPCommandPacket pcmd;
        memset(&pcmd, 0, sizeof(pcmd));
        pcmd.dt_scale = 0.0f;
        sp_write_cmd(ek, &pcmd);
        for (int t = 0; t < 10; t++) sp_step(ek, err, sizeof(err));
        sp_read_state_f32(ek, est, STATE_ELEMS);
        float eco_pause_drift = fabsf(st_get(est, 0, 0) - e_px_pre) + fabsf(st_get(est, 15, 0) - e_ph_pre);

        double avg_w_us = w_us / (double)(kTicks - 20);
        double avg_e_us = e_us / (double)(kTicks - 20);

        SPSceneManifest man = sp_scene_manifest_default(0);
        SPWorldBus *bus = sp_bus_create(&man, err, sizeof(err));
        int bus_ok = 0;
        if (bus) {
            if (sp_bus_load_module(bus, SP_MOD_WEATHER_SIM_3D, err, sizeof(err)) &&
                sp_bus_load_module(bus, SP_MOD_ECOSYSTEM_BOIDS_3D, err, sizeof(err)) &&
                sp_bus_is_loaded(bus, SP_MOD_WEATHER_SIM_3D) &&
                sp_bus_is_loaded(bus, SP_MOD_ECOSYSTEM_BOIDS_3D) &&
                sp_bus_active_module_count(bus) == 2 &&
                sp_bus_get_kernel(bus, SP_MOD_WEATHER_SIM_3D) != NULL &&
                sp_bus_get_kernel(bus, SP_MOD_ECOSYSTEM_BOIDS_3D) != NULL) {
                bus_ok = 1;
            }
            sp_bus_destroy(bus);
        }

        SPWeatherSimConfig badW = wcfg; badW.hail_bounce = 1.5f;
        SPEcosystemBoidsConfig badE = ecfg; badE.aerial_min_y = 25.0f;
        int reject_ok = (sp_create_weather_sim_3d(0, 32, &wcfg, err, sizeof(err)) == NULL &&
                         sp_create_weather_sim_3d(64, 64, &wcfg, err, sizeof(err)) == NULL &&
                         sp_create_weather_sim_3d(16, 32, &badW, err, sizeof(err)) == NULL &&
                         sp_create_ecosystem_boids_3d(16, 32, &badE, err, sizeof(err)) == NULL);

        SPKernel *defW = sp_create_weather_sim_3d(8, 32, NULL, err, sizeof(err));
        SPKernel *defE = sp_create_ecosystem_boids_3d(8, 32, NULL, err, sizeof(err));
        int null_def_ok = (defW != NULL && defE != NULL);
        sp_destroy_kernel(defW);
        sp_destroy_kernel(defE);

        printf("    640-tick stress: weather=%.1f us/dispatch | ecosystem=%.1f us/dispatch (target <500 us) | locks=%llu\n",
               avg_w_us, avg_e_us, (unsigned long long)locks_stress);
        printf("    EcoHeadBad=%d | EcoPauseDrift=%.6f | SPWorldBus(34,35)=%d | RejectBad=%d | NullDefault=%d\n",
               eco_head_bad, eco_pause_drift, bus_ok, reject_ok, null_def_ok);

        if (locks_stress != 0 || !check_all_finite(wst, STATE_ELEMS) ||
            !check_all_finite(waux, AUX_ELEMS) || !check_all_finite(est, STATE_ELEMS) ||
            eco_head_bad != 0 || eco_pause_drift > 1e-5f ||
            avg_w_us >= 500.0 || avg_e_us >= 500.0 ||
            !bus_ok || !reject_ok || !null_def_ok) {
            fprintf(stderr, "FAIL [5]: 640-tick stress, latency, pause, bus, or bounds validation failed!\n");
            fails++;
        } else {
            printf("    PASS [5]: 640-tick finite stress, sub-0.5ms ANE latency, pause freeze, SPWorldBus & bounds verified!\n\n");
        }
    }

    {
        printf("[6] FP16 Range Regression: Weather domain_half_xz=256 Corners (Clear & Tornado) + Ecosystem Player >220m...\n");
        SPWeatherSimConfig wcfg_max = sp_weather_sim_config_default();
        wcfg_max.domain_half_xz = 256.0f;
        SPKernel *wk_max = sp_create_weather_sim_3d(GRID_H, GRID_W, &wcfg_max, err, sizeof(err));
        if (!wk_max) {
            fprintf(stderr, "FAIL [6]: sp_create_weather_sim_3d(domain_half_xz=256) failed: %s\n", err);
            fails++;
        } else {
            static const float kCorners240[4][2] = {
                { 240.0f,  240.0f}, {-240.0f,  240.0f},
                { 240.0f, -240.0f}, {-240.0f, -240.0f}
            };
            static const float kCorners255[4][2] = {
                { 255.0f,  255.0f}, {-255.0f,  255.0f},
                { 255.0f, -255.0f}, {-255.0f, -255.0f}
            };

            init_weather_state(wst, wcfg_max.domain_half_xz, wcfg_max.domain_height, wcfg_max.ground_y);
            for (int i = 0; i < 32; i++) {
                st_set(wst, 0, i, kCorners240[i & 3][0]);
                st_set(wst, 1, i, 5.0f + (float)(i & 7));
                st_set(wst, 2, i, kCorners240[i & 3][1]);
                st_set(wst, 3, i, 0.0f); st_set(wst, 4, i, 0.0f); st_set(wst, 5, i, 0.0f);
            }
            for (int i = 32; i < 64; i++) {
                st_set(wst, 0, i, kCorners255[i & 3][0]);
                st_set(wst, 1, i, 6.0f + (float)(i & 7));
                st_set(wst, 2, i, kCorners255[i & 3][1]);
                st_set(wst, 3, i, 0.0f); st_set(wst, 4, i, 0.0f); st_set(wst, 5, i, 0.0f);
            }
            for (int i = 64; i < 128; i++) {
                float ang = (float)(i - 64) * (6.2831853f / 64.0f);
                float rad = 2.5f + 9.5f * fmodf((float)(i + 1) * 0.61803399f, 1.0f);
                st_set(wst, 0, i, cosf(ang) * rad);
                st_set(wst, 1, i, 2.0f + 8.0f * fmodf((float)(i + 5) * 0.38196601f, 1.0f));
                st_set(wst, 2, i, sinf(ang) * rad);
                st_set(wst, 3, i, 0.0f); st_set(wst, 4, i, 0.0f); st_set(wst, 5, i, 0.0f);
            }
            sp_write_state_f32(wk_max, wst, STATE_ELEMS);

            SPCommandPacket wcmd;
            memset(&wcmd, 0, sizeof(wcmd));
            wcmd.dt_scale = 1.0f;
            wcmd.flags = 0.0f;
            wcmd.blast_power = 0.0f;
            wcmd.wind_x = 3.0f;
            wcmd.wind_z = -2.0f;
            sp_write_cmd(wk_max, &wcmd);
            sp_reset_cpu_state_lock_count();
            int step_ok = 1;
            for (int t = 0; t < 30; t++) {
                if (sp_step(wk_max, err, sizeof(err)) < 0.0) { step_ok = 0; break; }
            }
            uint64_t locks_clear256 = sp_get_cpu_state_lock_count();
            sp_read_state_f32(wk_max, wst, STATE_ELEMS);
            sp_read_aux_output_f32(wk_max, waux, AUX_ELEMS);
            int clear256_finite = check_all_finite(wst, STATE_ELEMS) && check_all_finite(waux, AUX_ELEMS);

            init_weather_state(wst, wcfg_max.domain_half_xz, wcfg_max.domain_height, wcfg_max.ground_y);
            for (int i = 0; i < 32; i++) {
                st_set(wst, 0, i, kCorners240[i & 3][0]);
                st_set(wst, 1, i, 5.0f + (float)(i & 7));
                st_set(wst, 2, i, kCorners240[i & 3][1]);
                st_set(wst, 3, i, 0.0f); st_set(wst, 4, i, 0.0f); st_set(wst, 5, i, 0.0f);
            }
            for (int i = 32; i < 64; i++) {
                st_set(wst, 0, i, kCorners255[i & 3][0]);
                st_set(wst, 1, i, 6.0f + (float)(i & 7));
                st_set(wst, 2, i, kCorners255[i & 3][1]);
                st_set(wst, 3, i, 0.0f); st_set(wst, 4, i, 0.0f); st_set(wst, 5, i, 0.0f);
            }
            for (int i = 64; i < 128; i++) {
                float ang = (float)(i - 64) * (6.2831853f / 64.0f);
                float rad = 2.5f + 9.5f * fmodf((float)(i + 1) * 0.61803399f, 1.0f);
                st_set(wst, 0, i, cosf(ang) * rad);
                st_set(wst, 1, i, 2.0f + 8.0f * fmodf((float)(i + 5) * 0.38196601f, 1.0f));
                st_set(wst, 2, i, sinf(ang) * rad);
                st_set(wst, 3, i, 0.0f); st_set(wst, 4, i, 0.0f); st_set(wst, 5, i, 0.0f);
            }
            sp_write_state_f32(wk_max, wst, STATE_ELEMS);

            memset(&wcmd, 0, sizeof(wcmd));
            wcmd.dt_scale = 1.0f;
            wcmd.flags = 6.0f;
            wcmd.blast_power = 1.0f;
            wcmd.blast_radius = 12.0f;
            sp_write_cmd(wk_max, &wcmd);
            sp_reset_cpu_state_lock_count();
            for (int t = 0; t < 45; t++) {
                if (sp_step(wk_max, err, sizeof(err)) < 0.0) { step_ok = 0; break; }
            }
            uint64_t locks_torn256 = sp_get_cpu_state_lock_count();
            sp_read_state_f32(wk_max, wst, STATE_ELEMS);
            sp_read_aux_output_f32(wk_max, waux, AUX_ELEMS);
            int torn256_finite = check_all_finite(wst, STATE_ELEMS) && check_all_finite(waux, AUX_ELEMS);

            float torn256_ang_mom = 0.0f, torn256_inner_vy = 0.0f;
            int torn256_inner_cnt = 0;
            for (int i = 64; i < 128; i++) {
                float rx = st_get(wst, 0, i);
                float rz = st_get(wst, 2, i);
                float vx = st_get(wst, 3, i);
                float vy = st_get(wst, 4, i);
                float vz = st_get(wst, 5, i);
                torn256_ang_mom += (rx * vz - rz * vx);
                if (hypotf(rx, rz) < 12.0f) {
                    torn256_inner_vy += vy;
                    torn256_inner_cnt++;
                }
            }
            torn256_ang_mom /= 64.0f;
            torn256_inner_vy = torn256_inner_cnt > 0 ? (torn256_inner_vy / (float)torn256_inner_cnt) : 0.0f;
            sp_destroy_kernel(wk_max);

            init_ecosystem_state(est);
            st_set(est, 0, SLOTS - 1, -240.0f);
            st_set(est, 1, SLOTS - 1, 0.05f);
            st_set(est, 2, SLOTS - 1, -240.0f);
            float min_pl_dist = 1e9f;
            const float far_px = 240.0f, far_py = 120.0f, far_pz = 240.0f;
            for (int i = 0; i < SLOTS; i++) {
                float dx = st_get(est, 0, i) - far_px;
                float dy = st_get(est, 1, i) - far_py;
                float dz = st_get(est, 2, i) - far_pz;
                float d = sqrtf(dx * dx + dy * dy + dz * dz);
                if (d < min_pl_dist) min_pl_dist = d;
            }
            sp_write_state_f32(ek, est, STATE_ELEMS);

            SPCommandPacket ecmd;
            memset(&ecmd, 0, sizeof(ecmd));
            ecmd.dt_scale = 1.0f;
            ecmd.blast_x = far_px;
            ecmd.blast_y = far_py;
            ecmd.blast_z = far_pz;
            ecmd.blast_power = 1.5f;
            ecmd.blast_radius = 64.0f;
            ecmd.quake_phase = 0.50f;
            ecmd.flags = 1.0f;
            sp_write_cmd(ek, &ecmd);
            sp_reset_cpu_state_lock_count();
            for (int t = 0; t < 60; t++) {
                if (sp_step(ek, err, sizeof(err)) < 0.0) { step_ok = 0; break; }
            }
            uint64_t locks_eco_far = sp_get_cpu_state_lock_count();
            sp_read_state_f32(ek, est, STATE_ELEMS);
            int eco_far_finite = check_all_finite(est, STATE_ELEMS);
            int eco_far_bounds_bad = 0, eco_far_head_bad = 0;
            for (int i = 0; i < SLOTS; i++) {
                float px = st_get(est, 0, i), pz = st_get(est, 2, i);
                float hx = st_get(est, 7, i), hz = st_get(est, 9, i), hr = st_get(est, 10, i);
                if (hypotf(px - hx, pz - hz) > hr * 1.25f + 0.15f) eco_far_bounds_bad++;
                float hl = hypotf(st_get(est, 11, i), st_get(est, 12, i));
                if (!isfinite(hl) || fabsf(hl - 1.0f) > 0.05f) eco_far_head_bad++;
            }

            printf("    Weather dom=256 Clear finite=%d (locks=%llu) | Tornado finite=%d L_y=%.1f innerVy=%.2f (locks=%llu)\n",
                   clear256_finite, (unsigned long long)locks_clear256,
                   torn256_finite, torn256_ang_mom, torn256_inner_vy, (unsigned long long)locks_torn256);
            printf("    Ecosystem player@(240,120,240) minDist=%.1fm>220m: finite=%d boundsBad=%d headBad=%d (locks=%llu)\n",
                   min_pl_dist, eco_far_finite, eco_far_bounds_bad, eco_far_head_bad, (unsigned long long)locks_eco_far);

            if (!step_ok || locks_clear256 != 0 || locks_torn256 != 0 || locks_eco_far != 0 ||
                !clear256_finite || !torn256_finite || !eco_far_finite ||
                torn256_ang_mom < 10.0f || torn256_inner_vy < 1.0f ||
                min_pl_dist <= 220.0f || eco_far_bounds_bad != 0 || eco_far_head_bad != 0) {
                fprintf(stderr, "FAIL [6]: FP16 range regression (dom=256 weather or >220m ecosystem) failed!\n");
                fails++;
            } else {
                printf("    PASS [6]: Weather dom=256 corners (Clear & Tornado) & Ecosystem >220m player distance 100%% finite (0 locks)!\n\n");
            }
        }
    }

    sp_destroy_kernel(ek);
    sp_destroy_kernel(wk);
    free(wst);
    free(waux);
    free(est);

    if (fails == 0) {
        printf("ALL WEATHER SIM 3D & ECOSYSTEM BOIDS 3D LIVE ANE CHECKS PASSED!\n");
        return 0;
    }
    fprintf(stderr, "WEATHER SIM & ECOSYSTEM BOIDS SUITE FAILED (%d failures)\n", fails);
    return 1;
}
