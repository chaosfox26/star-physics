#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import "../include/star_physics.h"
#import <stdio.h>
#import <math.h>
#import <string.h>
#import <vector>
#import <mach/mach_time.h>

static void initPoissonProblem(__fp16 *p, int S, float scale) {
    const size_t pl = (size_t)S * S;
    memset(p, 0, 4 * pl * sizeof(__fp16));
    for (int y = 0; y < S; y++) {
        for (int x = 0; x < S; x++) {
            bool isWall = (x == 0 || y == 0 || x == S - 1 || y == S - 1 ||
                           (x >= 56 && x <= 70 && y >= 50 && y <= 76));
            p[2 * pl + y * S + x] = (__fp16)(isWall ? 1.0f : 0.0f);
            if (!isWall) {
                float fx = (float)x / (float)S;
                float fy = (float)y / (float)S;
                float low = sinf(2.0f * (float)M_PI * fx) * sinf(2.0f * (float)M_PI * fy);
                float mid = 0.5f * sinf(6.0f * (float)M_PI * fx) * sinf(4.0f * (float)M_PI * fy);
                float dx = (float)x - 32.0f, dy = (float)y - 64.0f;
                float pulse = 2.0f * expf(-(dx * dx + dy * dy) / 25.0f);
                p[1 * pl + y * S + x] = (__fp16)(scale * (low + mid + pulse));
            }
        }
    }
}

static float measurePoissonRes(SPKernel *k, int S, bool *hasNanOut) {
    const __fp16 *p = (const __fp16 *)sp_lock_state_fp16(k, true);
    const size_t pl = (size_t)S * S;
    double sum2 = 0.0;
    bool nanFlag = false;
    for (size_t i = 0; i < pl; i++) {
        float pv = (float)p[i];
        float r = (float)p[3 * pl + i];
        if (!isfinite(pv) || !isfinite(r)) nanFlag = true;
        sum2 += (double)r * (double)r;
    }
    sp_unlock_state_fp16(k, true);
    if (hasNanOut) *hasNanOut = nanFlag;
    return (float)sqrt(sum2 / (double)pl);
}

int main() {
    @autoreleasepool {
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        if (!sp_init()) { printf("FAIL: ANE runtime unavailable\n"); return 1; }
        SPHardwareInfo hw = sp_get_hardware_info();
        printf("===========================================================================\n");
        printf("STAR PHYSICS M5 THEORETICAL MOONSHOT LAB (T3, T4, T5, T6 ON DUAL ANE)\n");
        printf("Hardware: %s | %d ANEs | %d Cores\n", hw.architecture, hw.num_anes, hw.num_ane_cores);
        printf("===========================================================================\n\n");

        char err[256] = {0};

        printf("[G3] T3: Neural/Chebyshev Multigrid V-Cycle vs 40-Iter Plain Jacobi (128x128)...\n");
        const int MS = 128;
        SPKernel *kMG  = sp_create_neural_multigrid_2d(MS, 1, 4, err, sizeof(err));
        if (!kMG)  { printf("FAIL compile T3 Multigrid: %s\n", err); return 1; }
        SPKernel *kJac = sp_create_neural_multigrid_2d(MS, 0, 40, err, sizeof(err));
        if (!kJac) { printf("FAIL compile T3 Jacobi40: %s\n", err); sp_destroy_kernel(kMG); return 1; }

        double mgUs = 0.0, jacUs = 0.0;
        for (int w = 0; w < 12; w++) {
            __fp16 *pm = (__fp16 *)sp_lock_state_fp16(kMG, false);
            initPoissonProblem(pm, MS, 1.0f);
            sp_unlock_state_fp16(kMG, false);
            double u = sp_step(kMG, err, sizeof(err));
            if (w >= 2) mgUs += u;
        }
        mgUs /= 10.0;
        bool mgNan = false;
        float mgRes1 = measurePoissonRes(kMG, MS, &mgNan);

        for (int w = 0; w < 12; w++) {
            __fp16 *pj = (__fp16 *)sp_lock_state_fp16(kJac, false);
            initPoissonProblem(pj, MS, 1.0f);
            sp_unlock_state_fp16(kJac, false);
            double u = sp_step(kJac, err, sizeof(err));
            if (w >= 2) jacUs += u;
        }
        jacUs /= 10.0;
        bool jacNan = false;
        float jacRes40 = measurePoissonRes(kJac, MS, &jacNan);

        int jacCallsToMatch = 1;
        float jacResMulti = jacRes40;
        while (jacResMulti > mgRes1 && jacCallsToMatch < 20) {
            sp_step(kJac, err, sizeof(err));
            jacCallsToMatch++;
            jacResMulti = measurePoissonRes(kJac, MS, &jacNan);
        }
        double jacTimeToMatch = jacUs * (double)jacCallsToMatch;
        double effectiveSpeedup = jacTimeToMatch / fmax(1.0, mgUs);

        __fp16 *pShock = (__fp16 *)sp_lock_state_fp16(kMG, false);
        initPoissonProblem(pShock, MS, 10.0f);
        sp_unlock_state_fp16(kMG, false);
        sp_step(kMG, err, sizeof(err));
        bool shockNan = false;
        float shockRes1 = measurePoissonRes(kMG, MS, &shockNan);
        sp_step(kMG, err, sizeof(err));
        float shockRes2 = measurePoissonRes(kMG, MS, &shockNan);

        printf("    1-pass V-Cycle + 4 polish: %.1f us | RMS residual=%.5f\n", mgUs, mgRes1);
        printf("    40-iter Plain Jacobi:      %.1f us | RMS residual=%.5f\n", jacUs, jacRes40);
        printf("    Jacobi iters to match 1 V-Cycle: %d iters (%.1f us) -> Effective Speedup = %.2fx!\n",
               jacCallsToMatch * 40, jacTimeToMatch, effectiveSpeedup);
        printf("    Unseen 10x Shockwave stability: pass1=%.4f -> pass2=%.4f (NaN=%d)\n",
               shockRes1, shockRes2, shockNan ? 1 : 0);
        sp_destroy_kernel(kMG);
        sp_destroy_kernel(kJac);
        if (mgNan || shockNan || mgRes1 >= jacRes40 || mgUs > 350.0 || effectiveSpeedup < 4.0 || shockRes2 >= shockRes1) {
            printf("FAIL G3: Multigrid V-Cycle gate failed!\n");
            return 1;
        }
        printf("    PASS G3: Neural/Chebyshev Multigrid beats 40-iter Jacobi by %.2fx with 0 blow-up on 10x shock!\n\n", effectiveSpeedup);

        printf("[G4] T4: QTT Compressed 128^3 (2,097,152 voxels) 3D Diffusion + Newton-Schulz Orthogonalization...\n");
        const int QR = 16, QN = 128, QSub = 8;
        const float qAlpha = 0.16f;
        SPKernel *kQTT = sp_create_qtt_diffusion_128(QR, QSub, qAlpha, 6, err, sizeof(err));
        if (!kQTT) { printf("FAIL compile T4 QTT: %s\n", err); return 1; }

        size_t qttBytes = sp_state_elem_count(kQTT) * sizeof(__fp16);
        size_t denseBytes = (size_t)QN * QN * QN * sizeof(__fp16);

        double srcUx[3][QN], srcUy[3][QN], srcUz[3][QN];
        const float cx[3] = {42.0f, 84.0f, 64.0f};
        const float cy[3] = {50.0f, 76.0f, 40.0f};
        const float cz[3] = {64.0f, 48.0f, 88.0f};
        const float sig[3] = {7.0f, 6.0f, 8.0f};
        const float amp[3] = {1.2f, 0.9f, 0.7f};
        for (int m = 0; m < 3; m++) {
            for (int i = 0; i < QN; i++) {
                float dx = (float)i - cx[m], dy = (float)i - cy[m], dz = (float)i - cz[m];
                srcUx[m][i] = exp(-0.5 * (dx * dx) / (sig[m] * sig[m]));
                srcUy[m][i] = exp(-0.5 * (dy * dy) / (sig[m] * sig[m]));
                srcUz[m][i] = exp(-0.5 * (dz * dz) / (sig[m] * sig[m]));
            }
        }
        {
            __fp16 *p = (__fp16 *)sp_lock_state_fp16(kQTT, false);
            memset(p, 0, qttBytes);
            const size_t pl = (size_t)QR * QN;
            for (int m = 0; m < 3; m++) {
                for (int i = 0; i < QN; i++) {
                    p[0 * pl + m * QN + i] = (__fp16)srcUx[m][i];
                    p[1 * pl + m * QN + i] = (__fp16)srcUy[m][i];
                    p[2 * pl + m * QN + i] = (__fp16)srcUz[m][i];
                }
                int bc = m * QR + m;
                if (bc < QN) p[3 * pl + m * QN + bc] = (__fp16)amp[m];
                else p[4 * pl + m * QN + (bc - QN)] = (__fp16)amp[m];
            }
            sp_unlock_state_fp16(kQTT, false);
        }

        double qttUsSum = 0.0;
        const int qDispatches = 4;
        for (int s = 0; s < qDispatches; s++) {
            double u = sp_step(kQTT, err, sizeof(err));
            if (u < 0.0) { printf("FAIL step T4: %s\n", err); sp_destroy_kernel(kQTT); return 1; }
            qttUsSum += u;
        }
        double qttAvgUs = qttUsSum / (double)qDispatches;

        double refUx[3][QN], refUy[3][QN], refUz[3][QN];
        memcpy(refUx, srcUx, sizeof(srcUx));
        memcpy(refUy, srcUy, sizeof(srcUy));
        memcpy(refUz, srcUz, sizeof(srcUz));
        auto diff1dRef = [&](double arr[QN]) {
            double tmp[QN];
            for (int st = 0; st < qDispatches * QSub; st++) {
                for (int i = 0; i < QN; i++) {
                    double l = (i > 0) ? arr[i - 1] : 0.0;
                    double r = (i + 1 < QN) ? arr[i + 1] : 0.0;
                    tmp[i] = (1.0 - 2.0 * qAlpha) * arr[i] + qAlpha * (l + r);
                }
                memcpy(arr, tmp, sizeof(tmp));
            }
        };
        for (int m = 0; m < 3; m++) { diff1dRef(refUx[m]); diff1dRef(refUy[m]); diff1dRef(refUz[m]); }

        double err2 = 0.0, ref2 = 0.0, orthoErr = 0.0;
        {
            const __fp16 *p = (const __fp16 *)sp_lock_state_fp16(kQTT, true);
            const size_t pl = (size_t)QR * QN;
            double uxA[QR][QN], uyA[QR][QN], uzA[QR][QN], gA[QR][QR * QR];
            for (int r = 0; r < QR; r++) {
                for (int i = 0; i < QN; i++) {
                    uxA[r][i] = (double)(float)p[0 * pl + r * QN + i];
                    uyA[r][i] = (double)(float)p[1 * pl + r * QN + i];
                    uzA[r][i] = (double)(float)p[2 * pl + r * QN + i];
                    gA[r][i] = (double)(float)p[3 * pl + r * QN + i];
                    gA[r][i + QN] = (double)(float)p[4 * pl + r * QN + i];
                }
            }
            sp_unlock_state_fp16(kQTT, true);

            for (int a = 0; a < 3; a++) {
                for (int b = 0; b < 3; b++) {
                    double dot = 0.0;
                    for (int i = 0; i < QN; i++) dot += uxA[a][i] * uxA[b][i];
                    double target = (a == b) ? 1.0 : 0.0;
                    orthoErr += (dot - target) * (dot - target);
                }
            }
            orthoErr = sqrt(orthoErr);

            for (int z = 0; z < QN; z += 4) {
                for (int y = 0; y < QN; y += 4) {
                    double gYZ[QR];
                    for (int a = 0; a < QR; a++) {
                        double s = 0.0;
                        for (int b = 0; b < 3; b++) {
                            double gy = uyA[b][y];
                            for (int c = 0; c < 3; c++) s += gA[a][b * QR + c] * gy * uzA[c][z];
                        }
                        gYZ[a] = s;
                    }
                    for (int x = 0; x < QN; x += 2) {
                        double valQTT = 0.0;
                        for (int a = 0; a < 3; a++) valQTT += gYZ[a] * uxA[a][x];
                        double valRef = 0.0;
                        for (int m = 0; m < 3; m++) valRef += amp[m] * refUx[m][x] * refUy[m][y] * refUz[m][z];
                        double d = valQTT - valRef;
                        err2 += d * d;
                        ref2 += valRef * valRef;
                    }
                }
            }
        }
        double relL2Pct = 100.0 * sqrt(err2 / fmax(1e-12, ref2));
        printf("    Compressed 128^3 state: %.1f KB vs Dense %.1f KB (%.1fx compression!)\n",
               qttBytes / 1024.0, denseBytes / 1024.0, (double)denseBytes / (double)qttBytes);
        printf("    ANE step (8 fused 3D substeps + 6 Newton-Schulz iters): %.1f us/dispatch\n", qttAvgUs);
        printf("    Newton-Schulz ||Q Q^T - I_3||_F = %.4f | 128^3 3D L2 Error = %.3f%% (gate < 3.0%%)\n",
               orthoErr, relL2Pct);
        sp_destroy_kernel(kQTT);
        if (qttBytes >= 256 * 1024 || qttAvgUs > 400.0 || relL2Pct >= 3.0 || orthoErr > 0.08) {
            printf("FAIL G4: QTT 128^3 compressed 3D PDE gate failed!\n");
            return 1;
        }
        printf("    PASS G4: QTT 128^3 compressed 3D PDE + Newton-Schulz verified on ANE!\n\n");

        printf("[G5] T5: 1x1 Deep Koopman Turbulence + Symplectic Port-Hamiltonian Coupler (10,000 Frames)...\n");
        const int PN = 128;
        SPKernel *kKP = sp_create_koopman_phnn_coupler(PN, 2, 1.0f / 120.0f, err, sizeof(err));
        if (!kKP) { printf("FAIL compile T5 Koopman+pHNN: %s\n", err); return 1; }
        {
            __fp16 *p = (__fp16 *)sp_lock_state_fp16(kKP, false);
            memset(p, 0, sp_state_elem_count(kKP) * sizeof(__fp16));
            for (int i = 0; i < PN; i++) {
                p[0 * PN + i] = (__fp16)2.0f;
                p[2 * PN + i] = (__fp16)2.0f;
                p[3 * PN + i] = (__fp16)1.0f;
                p[6 * PN + i] = (__fp16)2.0f;
                p[7 * PN + i] = (__fp16)1.0f;
                p[8 * PN + i] = (__fp16)0.8f;
                p[9 * PN + i] = (__fp16)-0.6f;
                p[12 * PN + i] = (__fp16)3.5f;
                p[13 * PN + i] = (__fp16)0.0f;
            }
            sp_unlock_state_fp16(kKP, false);
        }
        SPCommandPacket kCmd;
        memset(&kCmd, 0, sizeof(kCmd));
        sp_write_cmd(kKP, &kCmd);

        float hInit = 4.0f, maxFluidH = 0.0f, maxH = hInit, minH = hInit;
        for (int s = 0; s < 100; s++) {
            sp_step(kKP, err, sizeof(err));
            const __fp16 *r = (const __fp16 *)sp_lock_state_fp16(kKP, true);
            float hTot = (float)r[14 * PN + 0];
            float qf = (float)r[4 * PN + 0], pf = (float)r[5 * PN + 0];
            float hFld = 0.5f * (2.0f * qf * qf + pf * pf);
            if (hFld > maxFluidH) maxFluidH = hFld;
            if (hTot > maxH) maxH = hTot;
            if (hTot < minH) minH = hTot;
            sp_unlock_state_fp16(kKP, true);
        }
        float energyGainPct = 100.0f * fmaxf(0.0f, maxH - hInit) / hInit;
        float maxDriftPct = 100.0f * fmaxf(fabsf(maxH - hInit), fabsf(hInit - minH)) / hInit;

        {
            __fp16 *p = (__fp16 *)sp_lock_state_fp16(kKP, false);
            for (int i = 0; i < PN; i++) p[13 * PN + i] = (__fp16)0.85f;
            sp_unlock_state_fp16(kKP, false);
        }
        double kpUsSum = 0.0;
        float peakH10k = 0.0f, peakTurb10k = 0.0f;
        bool kpNan = false;
        const int kpDispatches = 5000;
        for (int s = 0; s < kpDispatches; s++) {
            kCmd.blast_z = 22.0f * sinf((float)s * 0.17f);
            sp_write_cmd(kKP, &kCmd);
            double u = sp_step(kKP, err, sizeof(err));
            if (s >= 20) kpUsSum += u;
            if ((s & 127) == 127) {
                const __fp16 *r = (const __fp16 *)sp_lock_state_fp16(kKP, true);
                float h = (float)r[14 * PN + 0];
                float et = (float)r[15 * PN + 0];
                if (!isfinite(h) || !isfinite(et)) kpNan = true;
                if (h > peakH10k) peakH10k = h;
                if (et > peakTurb10k) peakTurb10k = et;
                sp_unlock_state_fp16(kKP, true);
            }
        }
        double kpAvgUs = kpUsSum / (double)(kpDispatches - 20);
        printf("    Passive J=-J^T exchange: Fluid peak H=%.3f (from 0.0) | H range=[%.3f, %.3f] (gain=+%.2f%%, drift=%.2f%%)\n",
               maxFluidH, minH, maxH, energyGainPct, maxDriftPct);
        printf("    10,000-step violent blast torture test: %.1f us/dispatch (%.1f us/step) | peak H=%.2f | peak E_turb=%.3f | NaN=%d\n",
               kpAvgUs, kpAvgUs * 0.5, peakH10k, peakTurb10k, kpNan ? 1 : 0);
        sp_destroy_kernel(kKP);
        if (kpNan || maxFluidH < 0.8f || energyGainPct > 0.5f || maxDriftPct > 3.5f || (kpAvgUs * 0.5) > 90.0 || peakH10k > 500.0f || peakTurb10k > 100.0f) {
            printf("FAIL G5: Koopman + Port-Hamiltonian gate failed!\n");
            return 1;
        }
        printf("    PASS G5: Provably passive Port-Hamiltonian coupling & 10,000-frame Koopman stability verified!\n\n");

        printf("[G6] T6: Dual-ANE Parareal Time-Parallel (K=4 Slices) + Direct-ANE Radiative GI + 3-Frame HW Ring...\n");
        const int PS = 64, PK = 4, PFineSteps = 8;
        const float pAlphaF = 0.05f, pAlphaC = 0.18f;
        SPKernel *kCoarse = sp_create_parareal_coarse_2d(PS, pAlphaC, err, sizeof(err));
        SPKernel *kFineB  = sp_create_parareal_fine_batch_2d(PS, PK, PFineSteps, pAlphaF, err, sizeof(err));
        SPKernel *kGI     = sp_create_radiative_gi_2d(PS, 8, 0.985f, err, sizeof(err));
        if (!kCoarse || !kFineB || !kGI) { printf("FAIL compile T6: %s\n", err); return 1; }

        const size_t pPl = (size_t)PS * PS;
        std::vector<float> u0(pPl, 0.0f);
        for (int y = 0; y < PS; y++) for (int x = 0; x < PS; x++) {
            float dx = (float)x - 32.0f, dy = (float)y - 32.0f;
            u0[y * PS + x] = 4.0f * expf(-(dx * dx + dy * dy) / 36.0f);
        }

        auto runCoarse = [&](const std::vector<float> &in, std::vector<float> &out) {
            sp_write_state_f32(kCoarse, in.data(), pPl);
            sp_step(kCoarse, err, sizeof(err));
            out.resize(pPl);
            sp_read_state_f32(kCoarse, out.data(), pPl);
        };

        std::vector<std::vector<float>> U(PK + 1, std::vector<float>(pPl, 0.0f));
        std::vector<std::vector<float>> Gprev(PK, std::vector<float>(pPl, 0.0f));
        std::vector<std::vector<float>> Fcur(PK, std::vector<float>(pPl, 0.0f));
        U[0] = u0;
        for (int n = 0; n < PK; n++) {
            runCoarse(U[n], Gprev[n]);
            U[n + 1] = Gprev[n];
        }

        double paraFineBatchUs = 0.0;
        for (int iter = 0; iter < 3; iter++) {
            std::vector<float> batchIn(PK * pPl), batchOut(PK * pPl);
            for (int n = 0; n < PK; n++) memcpy(&batchIn[n * pPl], U[n].data(), pPl * sizeof(float));
            sp_write_state_f32(kFineB, batchIn.data(), PK * pPl);
            paraFineBatchUs = sp_step(kFineB, err, sizeof(err));
            sp_read_state_f32(kFineB, batchOut.data(), PK * pPl);
            for (int n = 0; n < PK; n++) memcpy(Fcur[n].data(), &batchOut[n * pPl], pPl * sizeof(float));

            std::vector<std::vector<float>> Unew(PK + 1, std::vector<float>(pPl, 0.0f));
            Unew[0] = u0;
            for (int n = 0; n < PK; n++) {
                std::vector<float> Gn;
                runCoarse(Unew[n], Gn);
                for (size_t i = 0; i < pPl; i++) Unew[n + 1][i] = Gn[i] + Fcur[n][i] - Gprev[n][i];
                Gprev[n] = Gn;
            }
            U = Unew;
        }

        std::vector<float> seqRef = u0;
        for (int step = 0; step < PK * PFineSteps; step++) {
            std::vector<float> nxt(pPl, 0.0f);
            for (int y = 0; y < PS; y++) for (int x = 0; x < PS; x++) {
                float c = seqRef[y * PS + x];
                float l = (x > 0) ? seqRef[y * PS + x - 1] : 0.0f;
                float r = (x + 1 < PS) ? seqRef[y * PS + x + 1] : 0.0f;
                float u = (y > 0) ? seqRef[(y - 1) * PS + x] : 0.0f;
                float d = (y + 1 < PS) ? seqRef[(y + 1) * PS + x] : 0.0f;
                nxt[y * PS + x] = (1.0f - 4.0f * pAlphaF) * c + pAlphaF * (l + r + u + d);
            }
            seqRef.swap(nxt);
        }
        double pErr2 = 0.0, pRef2 = 0.0;
        for (size_t i = 0; i < pPl; i++) {
            double d = (double)U[PK][i] - (double)seqRef[i];
            pErr2 += d * d; pRef2 += (double)seqRef[i] * (double)seqRef[i];
        }
        double paraErrPct = 100.0 * sqrt(pErr2 / fmax(1e-12, pRef2));

        {
            __fp16 *p = (__fp16 *)sp_lock_state_fp16(kGI, false);
            memset(p, 0, sp_state_elem_count(kGI) * sizeof(__fp16));
            for (int y = 0; y < PS; y++) for (int x = 0; x < PS; x++) {
                p[7 * pPl + y * PS + x] = (__fp16)1.0f;
                if (x >= 30 && x <= 32 && y >= 24 && y <= 40) p[6 * pPl + y * PS + x] = (__fp16)1.0f;
                if (x >= 20 && x <= 25 && y >= 28 && y <= 34) {
                    p[3 * pPl + y * PS + x] = (__fp16)8.0f;
                    p[4 * pPl + y * PS + x] = (__fp16)2.0f;
                    p[5 * pPl + y * PS + x] = (__fp16)0.5f;
                }
            }
            sp_unlock_state_fp16(kGI, false);
        }
        double giUsSum = 0.0;
        for (int s = 0; s < 16; s++) {
            double u = sp_step(kGI, err, sizeof(err));
            if (s >= 2) giUsSum += u;
        }
        float giShadowBounce = 0.0f, giWallLeak = 0.0f;
        {
            const __fp16 *r = (const __fp16 *)sp_lock_state_fp16(kGI, true);
            giShadowBounce = (float)r[0 * pPl + 26 * PS + 35];
            giWallLeak = (float)r[0 * pPl + 32 * PS + 31];
            sp_unlock_state_fp16(kGI, true);
        }

        sp_destroy_kernel(kCoarse);
        sp_destroy_kernel(kFineB);
        sp_destroy_kernel(kGI);

        uint32_t m5Mask = (1u << SP_MOD_NEURAL_MULTIGRID) | (1u << SP_MOD_QTT_DIFFUSION_128) |
                          (1u << SP_MOD_KOOPMAN_PHNN) | (1u << SP_MOD_PARAREAL_FINE) | (1u << SP_MOD_RADIATIVE_GI);
        SPSceneManifest man = sp_scene_manifest_default(m5Mask);
        SPWorldBus *bus = sp_bus_create(&man, err, sizeof(err));
        if (!bus) { printf("FAIL M5 SPWorldBus: %s\n", err); return 1; }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLSharedEvent> ev0 = [dev newSharedEvent], ev1 = [dev newSharedEvent], evGpu = [dev newSharedEvent];
        uint64_t s0 = 0, s1 = 0, gSeq = 0;
        sp_reset_cpu_state_lock_count();

        double subUs = 0.0, wallUs = 0.0;
        const int frames = 30;
        uint64_t tWall0 = mach_absolute_time();
        for (int f = 0; f < frames; f++) {
            uint64_t ts = mach_absolute_time();
            if (!sp_bus_step_async_metal(bus, SP_MOD_KOOPMAN_PHNN, 1, (__bridge void *)ev0, &s0,
                                         SP_MOD_PARAREAL_FINE, 1, (__bridge void *)ev1, &s1,
                                         (__bridge void *)evGpu, (f >= 3 ? gSeq - 2 : 0), err, sizeof(err))) {
                printf("FAIL ring step A: %s\n", err); sp_bus_destroy(bus); return 1;
            }
            if (!sp_bus_step_async_metal(bus, SP_MOD_QTT_DIFFUSION_128, 1, (__bridge void *)ev0, &s0,
                                         SP_MOD_RADIATIVE_GI, 1, (__bridge void *)ev1, &s1,
                                         NULL, 0, err, sizeof(err))) {
                printf("FAIL ring step B: %s\n", err); sp_bus_destroy(bus); return 1;
            }
            id<MTLCommandBuffer> cb = [q commandBuffer];
            [cb encodeWaitForEvent:ev0 value:s0];
            [cb encodeWaitForEvent:ev1 value:s1];
            [cb encodeSignalEvent:evGpu value:++gSeq];
            [cb commit];
            subUs += (double)(mach_absolute_time() - ts) * tb.numer / tb.denom / 1000.0;
        }
        id<MTLCommandBuffer> drain = [q commandBuffer];
        [drain encodeWaitForEvent:evGpu value:gSeq];
        [drain commit];
        [drain waitUntilCompleted];
        wallUs = (double)(mach_absolute_time() - tWall0) * tb.numer / tb.denom / 1000.0;
        uint64_t locks = sp_get_cpu_state_lock_count();
        sp_bus_destroy(bus);

        printf("    Parareal K=4 batched fine: %.1f us/batch | 3-iter Parareal vs 32-step exact L2 err=%.3f%%\n",
               paraFineBatchUs, paraErrPct);
        printf("    Direct-ANE Radiative GI (8 bounces): %.1f us | Shadow corner bounce=%.3f | Wall leak=%.4f\n",
               giUsSum / 14.0, giShadowBounce, giWallLeak);
        printf("    Autonomous 3-Frame Dual-ANE Ring (4 M5 cores): CPU submit=%.1f us | Wall=%.2f ms/frame (%.0f FPS!) | CPU locks=%llu\n",
               subUs / frames, (wallUs / frames) / 1000.0, 1e6 / (wallUs / frames), (unsigned long long)locks);

        if (paraErrPct > 2.0 || giShadowBounce < 0.01f || giWallLeak > 0.001f || locks != 0 || (wallUs / frames) > 2500.0) {
            printf("FAIL G6: Parareal / Radiative GI / Autonomous Ring gate failed!\n");
            return 1;
        }
        printf("    PASS G6: Dual-ANE Parareal, Radiative GI & Autonomous 3-Frame Ring verified!\n\n");
        printf("ALL MILESTONE M5 THEORETICAL MOONSHOT GATES (G3, G4, G5, G6) PASSED 100%% ON DIRECT ANE!\n");
        return 0;
    }
}
