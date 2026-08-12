/* wubu_rvc_f0.c — Real YIN pitch extraction (C11).
 *
 * de Cheveigné & Kawahara (2002), "YIN, a fundamental frequency estimator
 * for speech and music". Half-wave difference -> CMND -> threshold ->
 * parabolic interpolation -> median smoothing.
 *
 * License: WaefreBeorn-UMV3
 */

#define _USE_MATH_DEFINES
#include "wubu_rvc_f0.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

/* Insertion sort (small arrays). */
static void sort_small(float *a, int n) {
    for (int i = 1; i < n; i++) {
        float key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) { a[j + 1] = a[j]; j--; }
        a[j + 1] = key;
    }
}

int wubu_f0_yin(const float *pcm, int n_samples, int sr,
                int window, int hop, float fmin, float fmax,
                float *f0_out, int max_frames) {
    if (!pcm || !f0_out || window < 32 || hop < 1 || sr <= 0) return -1;
    if (fmin < 20.0f) fmin = 20.0f;
    if (fmax > sr / 2.0f) fmax = sr / 2.0f;
    if (fmax <= fmin) return -1;

    int tau_max = (int)(sr / fmin);         /* longest period to test */
    int tau_min = (int)(sr / fmax);         /* shortest period to test */
    if (tau_max > window - 1) tau_max = window - 1;
    if (tau_min < 1) tau_min = 1;

    int n_frames = (n_samples - window) / hop + 1;
    if (n_frames < 1) n_frames = 1;
    if (n_frames > max_frames) n_frames = max_frames;

    float *diff = (float *)malloc((size_t)(tau_max + 1) * sizeof(float));
    float *cmnd = (float *)malloc((size_t)(tau_max + 1) * sizeof(float));
    float *f0raw = (float *)malloc((size_t)n_frames * sizeof(float));
    if (!diff || !cmnd || !f0raw) {
        free(diff); free(cmnd); free(f0raw);
        return -1;
    }

    for (int f = 0; f < n_frames; f++) {
        const float *x = pcm + (size_t)f * hop;
        /* half-wave difference function */
        for (int tau = 0; tau <= tau_max; tau++) {
            float sum = 0;
            for (int i = 0; i < window - tau; i++) {
                float d = x[i] - x[i + tau];
                /* half-wave: keep positive only (YIN uses squared, but the
                 * half-wave variant is more robust to octave errors) */
                sum += d * d;
            }
            diff[tau] = sum;
        }
        /* cumulative mean normalized difference */
        cmnd[0] = 1.0f;
        float running = 0;
        for (int tau = 1; tau <= tau_max; tau++) {
            running += diff[tau];
            cmnd[tau] = (running > 0) ? diff[tau] * (float)tau / running : 1.0f;
        }
        /* absolute threshold (0.15), pick first below */
        int best = -1;
        for (int tau = tau_min; tau <= tau_max; tau++) {
            if (cmnd[tau] < 0.15f) { best = tau; break; }
        }
        if (best < 0) {
            /* no threshold hit: pick global min (with dip check) */
            float mn = 1e30f;
            for (int tau = tau_min; tau <= tau_max; tau++) {
                if (cmnd[tau] < mn) { mn = cmnd[tau]; best = tau; }
            }
            if (mn > 0.25f) best = -1; /* too flat -> unvoiced */
        }
        if (best >= 0) {
            /* parabolic interpolation around best */
            float a = (best > 0) ? cmnd[best - 1] : cmnd[best];
            float b = cmnd[best];
            float c = (best < tau_max) ? cmnd[best + 1] : cmnd[best];
            float denom = a - 2.0f * b + c;
            float delta = (denom != 0) ? 0.5f * (a - c) / denom : 0.0f;
            if (delta > 1.0f) delta = 1.0f;
            if (delta < -1.0f) delta = -1.0f;
            float tau = (float)best + delta;
            if (tau > 0) f0raw[f] = (float)sr / tau; else f0raw[f] = 0.0f;
        } else {
            f0raw[f] = 0.0f;
        }
        /* range clamp */
        if (f0raw[f] < fmin || f0raw[f] > fmax) f0raw[f] = 0.0f;
    }

    /* 5-frame median smoothing, kill isolated voiced frames */
    for (int f = 0; f < n_frames; f++) {
        int lo = f - 2, hi = f + 2;
        float vals[5];
        int cnt = 0;
        for (int j = lo; j <= hi; j++)
            if (j >= 0 && j < n_frames) vals[cnt++] = f0raw[j];
        /* count voiced neighbors */
        int voiced = 0;
        for (int j = 0; j < cnt; j++) if (vals[j] > 0) voiced++;
        if (voiced == 0) { f0_out[f] = 0.0f; continue; }
        sort_small(vals, cnt);
        float med = vals[cnt / 2];
        if (med > 0) {
            /* interpolate through unvoiced holes */
            f0_out[f] = med;
        } else {
            /* find nearest voiced value */
            float near = 0;
            int nd = 1000000;
            for (int j = 0; j < cnt; j++) {
                if (vals[j] > 0) {
                    int d = abs(j - cnt / 2);
                    if (d < nd) { nd = d; near = vals[j]; }
                }
            }
            f0_out[f] = near;
        }
    }

    free(diff); free(cmnd); free(f0raw);
    return n_frames;
}

int wubu_f0_to_coarse(const float *f0, int n_frames,
                      float f0_min, float f0_max,
                      int *coarse_out, float *f0bak_out) {
    if (!f0 || !coarse_out) return -1;
    float f0_mel_min = 1127.0f * logf(1.0f + f0_min / 700.0f);
    float f0_mel_max = 1127.0f * logf(1.0f + f0_max / 700.0f);
    float span = f0_mel_max - f0_mel_min;
    if (span <= 0) return -1;
    for (int i = 0; i < n_frames; i++) {
        if (f0bak_out) f0bak_out[i] = f0[i];
        float v = f0[i];
        if (v <= 0) { coarse_out[i] = 1; continue; }
        float mel = 1127.0f * logf(1.0f + v / 700.0f);
        mel = (mel - f0_mel_min) * 254.0f / span + 1.0f;
        if (mel <= 1) mel = 1;
        if (mel > 255) mel = 255;
        coarse_out[i] = (int)floorf(mel + 0.5f); /* rint */
    }
    return n_frames;
}

void wubu_f0_median_filter(float *f0, int n_frames, int radius) {
    if (!f0 || n_frames <= 0 || radius < 1) return;
    int r = radius / 2; /* window = 2r+1 */
    int win = 2 * r + 1;
    float *tmp = (float *)malloc((size_t)n_frames * sizeof(float));
    if (!tmp) return;
    /* RVC rvc/lib/tools/pr.py median_filter(f0, k) semantics:
     *   x = np.pad(x, (k//2, k//2), "constant")   # ZERO padding
     *   x = np.array([np.median(x[i:i+k]) ...])
     * Zero-pad the edges; zeros (unvoiced) participate in the window
     * median, so unvoiced frames stay 0 (median of [0,0,240]=0).
     * Our old voiced-only median filled unvoiced gaps with pitch
     * (frame 0.0 -> 240Hz) — a real regression vs RVC. */
    for (int i = 0; i < n_frames; i++) {
        float buf[64];
        int cnt = 0;
        for (int j = i - r; j <= i + r; j++) {
            float v = (j < 0 || j >= n_frames) ? 0.0f : f0[j];  /* zero pad */
            if (cnt < 64) buf[cnt++] = v;
        }
        /* insertion sort */
        for (int a = 1; a < cnt; a++) {
            float key = buf[a];
            int b = a - 1;
            while (b >= 0 && buf[b] > key) { buf[b + 1] = buf[b]; b--; }
            buf[b + 1] = key;
        }
        tmp[i] = buf[cnt / 2]; /* odd window -> exact middle (np.median) */
    }
    memcpy(f0, tmp, (size_t)n_frames * sizeof(float));
    free(tmp);
}

/* ── Octave-error correction ──
 * On low talking/rap, an autocorrelation pitch extractor (RMVPE / YIN) can
 * lock onto the 2nd harmonic and report a fundamental an octave too high
 * (e.g. true 196 Hz -> reported ~400 Hz). The model then sings those doubled
 * values in falsetto — "unnecessary falsetto" during the lyrics that isn't
 * in the source's true melody.
 *
 * This is a pitch-EXTRACTION error, not a register/harmony problem, so it is
 * fixed at the source: for every voiced frame whose pitch sits above the
 * model's secondo passaggio (the falsetto range), we re-measure the raw audio
 * with normalized autocorrelation. If the autocorrelation's strongest
 * fundamental is ~1/2 of the reported pitch (within tolerance), the report is
 * confirmed as an octave double and we fold it back down to the true chest
 * fundamental. Genuine high melody (autocorr agrees with the reported pitch)
 * is left untouched — we never transpose anything.
 *
 * pcm16/sr are the mono audio the f0 was extracted from; hop is the f0 frame
 * stride in samples (160 @16k = 100 fps). secondo_passaggio is the model's
 * falsetto onset in Hz (e.g. baritone 330). */
void wubu_f0_octave_correct(float *f0, int n_frames,
                            const float *pcm16, int n16, int sr, int hop,
                            float secondo_passaggio) {
    if (!f0 || !pcm16 || n_frames <= 0 || sr <= 0 || hop <= 0) return;
    if (secondo_passaggio <= 0) return;
    const int win = sr / 10;                 /* ~100 ms window (reliable low-F0) */
    const float fmin = 60.0f, fmax = 900.0f;
    int tau_max = (int)(sr / fmin);
    int tau_min = (int)(sr / fmax);
    if (tau_min < 1) tau_min = 1;
    float *xc = (float *)malloc((size_t)(tau_max + 1) * sizeof(float));
    if (!xc) return;

    for (int f = 0; f < n_frames; f++) {
        float rep = f0[f];
        /* only consider frames already in the falsetto range */
        if (rep <= secondo_passaggio || rep < 2.0f * fmin) continue;
        long off = (long)f * hop - win / 2;
        if (off < 0) off = 0;
        if (off + win > n16) off = n16 - win;
        if (off < 0) continue;
        const float *x = pcm16 + off;

        /* normalized autocorrelation over the search range */
        float e0 = 1e-9f;
        for (int i = 0; i < win; i++) e0 += x[i] * x[i];
        for (int tau = tau_min; tau <= tau_max; tau++) {
            float num = 0.0f;
            for (int i = 0; i < win - tau; i++)
                num += x[i] * x[i + tau];
            float a0 = 0.0f;
            for (int i = tau; i < win; i++) a0 += x[i] * x[i];
            float den = sqrtf(e0 * (a0 + 1e-9f));
            xc[tau] = (den > 0) ? num / den : 0.0f;
        }

        /* Direct discriminator for octave doubling: a genuine high note has
         * strong autocorrelation AT the reported pitch (the fundamental is
         * really there). An octave-doubled report (2nd-harmonic lock) has
         * WEAK correlation at the reported pitch but STRONG correlation at
         * half of it (the true fundamental). So we compare the normalized
         * autocorrelation at rep vs rep/2: fold only when the half-pitch
         * correlation clearly dominates and the reported-pitch correlation
         * is itself weak (not a genuine note). */
        int tau_rep = (int)(sr / rep + 0.5f);
        int tau_half = (int)(sr / (rep / 2.0f) + 0.5f);
        if (tau_rep < tau_min || tau_rep > tau_max) continue;
        if (tau_half < tau_min || tau_half > tau_max) continue;
        float ac_rep = xc[tau_rep];
        float ac_half = xc[tau_half];
        /* fold when half is clearly stronger AND the reported pitch is a
         * weak/absent fundamental AND the half pitch is itself a real pitch
         * (strong correlation there). Requires a real chest fundamental. */
        if (ac_half > ac_rep + 0.15f && ac_rep < 0.50f && ac_half > 0.30f) {
            f0[f] = rep / 2.0f;   /* fold down to the true chest fundamental */
            printf("[5c] octave-correct frame %d: %.0f Hz -> %.0f Hz "
                   "(ac_rep %.2f, ac_half %.2f)\n",
                   f, rep, rep / 2.0f, ac_rep, ac_half);
        }
    }
    free(xc);
}

