/* wubu_octave.c — music-theory octave/register planner for RVC.
 * See wubu_octave.h and knowledge/OCTAVE_REGISTER_MUSIC_THEORY.md. */
#include "wubu_octave.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ── Register profiles (Hz) — from vocal pedagogy research ──
 * modal_lo: bottom of comfortable register.
 * modal_hi: top of the full comfortable range (the model will belt here,
 *           NOT falsetto — everything below secondo_passaggio is modal).
 * secondo_passaggio: the falsetto/head onset — above this is extreme.
 * tessitura_center: the voice's preferred octave (most natural singing pitch).
 *
 * Baritone comfortable range F2–G4; its natural/central octave ~G3 (196 Hz).
 * Soprano central octave ~A4 (440 Hz). Bass ~C3 (131). Tenor ~D4 (294).
 * Alto ~E4 (330). */
static const WuBuVoiceProfile PROFILES[] = {
    { WUBU_VOICE_BASS,       87.0f, 262.0f, 294.0f, 131.0f },
    { WUBU_VOICE_BARITONE,  110.0f, 330.0f, 330.0f, 196.0f },
    { WUBU_VOICE_TENOR,     131.0f, 392.0f, 440.0f, 294.0f },
    { WUBU_VOICE_ALTO,      165.0f, 440.0f, 622.0f, 330.0f },
    { WUBU_VOICE_SOPRANO,   262.0f, 622.0f, 740.0f, 440.0f },
};

WuBuVoiceProfile wubu_voice_profile(WuBuVoiceType type) {
    if (type < WUBU_VOICE_BASS || type > WUBU_VOICE_SOPRANO)
        type = WUBU_VOICE_BARITONE;
    return PROFILES[(int)type - 1];
}

WuBuVoiceType wubu_voice_infer_from_mean(float mean_hz) {
    if (mean_hz <= 0) return WUBU_VOICE_BARITONE;
    if (mean_hz < 150) return WUBU_VOICE_BASS;
    if (mean_hz < 200) return WUBU_VOICE_BARITONE;
    if (mean_hz < 280) return WUBU_VOICE_TENOR;
    if (mean_hz < 400) return WUBU_VOICE_ALTO;
    return WUBU_VOICE_SOPRANO;
}

/* ── Krumhansl–Kessler key profiles ── */
static const double KK_MAJ[12] = {
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88
};
static const double KK_MIN[12] = {
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17
};

static const char *PITCH_NAMES[12] = {
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
};

int wubu_key_detect(const float *f0, int n, int *major) {
    double chroma[12] = {0};
    int voiced = 0;
    for (int i = 0; i < n; i++) {
        float f = f0[i];
        if (f <= 0) continue;
        double midi = 69.0 + 12.0 * log2(f / 440.0);
        int pc = (int)floor(midi + 0.5) % 12;
        if (pc < 0) pc += 12;
        chroma[pc] += 1.0;
        voiced++;
    }
    if (voiced < 8) { if (major) *major = 1; return 0; }

    int best_pc = 0, best_maj = 1;
    double best_corr = -1e30;
    for (int maj = 0; maj < 2; maj++) {
        const double *base = maj ? KK_MAJ : KK_MIN;
        for (int tonic = 0; tonic < 12; tonic++) {
            double dot = 0, na = 0, nb = 0;
            for (int pc = 0; pc < 12; pc++) {
                double w = base[(pc - tonic + 12) % 12];
                dot += chroma[pc] * w;
                na += chroma[pc] * chroma[pc];
                nb += w * w;
            }
            double denom = sqrt(na * nb);
            double corr = denom > 0 ? dot / denom : 0;
            if (corr > best_corr) { best_corr = corr; best_pc = tonic; best_maj = maj; }
        }
    }
    if (major) *major = best_maj;
    return best_pc;
}

static int count_voiced(const float *f0, int n) {
    int c = 0;
    for (int i = 0; i < n; i++) if (f0[i] > 0) c++;
    return c;
}

static double voiced_geomean(const float *f0, int n) {
    double s = 0; int c = 0;
    for (int i = 0; i < n; i++) if (f0[i] > 0) { s += log(f0[i]); c++; }
    return c ? exp(s / c) : 0.0;
}

static float frac_in_window(const float *f0, int n, float gain, float lo, float hi) {
    int in = 0, v = 0;
    for (int i = 0; i < n; i++) {
        float f = f0[i];
        if (f <= 0) continue;
        v++;
        float fs = f * gain;
        if (fs >= lo && fs <= hi) in++;
    }
    return v ? (float)in / v : 0.0f;
}

static int count_above(const float *f0, int n, float gain, float threshold) {
    int c = 0;
    for (int i = 0; i < n; i++) {
        float f = f0[i];
        if (f <= 0) continue;
        if (f * gain > threshold) c++;
    }
    return c;
}

static int count_in_window(const float *f0, int n, float gain, float lo, float hi) {
    int c = 0;
    for (int i = 0; i < n; i++) {
        float f = f0[i];
        if (f <= 0) continue;
        float fs = f * gain;
        if (fs >= lo && fs <= hi) c++;
    }
    return c;
}

int wubu_octave_plan(const WuBuVoiceProfile *profile,
                     const float *f0, int n, WuBuOctaveResult *res) {
    if (!profile || !f0 || !res) return 0;
    memset(res, 0, sizeof(*res));

    int nv = count_voiced(f0, n);
    if (nv < 8) return 0;

    res->tonic = wubu_key_detect(f0, n, &res->major);
    if (res->major)
        snprintf(res->key_name, sizeof(res->key_name), "%s", PITCH_NAMES[res->tonic]);
    else
        snprintf(res->key_name, sizeof(res->key_name), "%sm", PITCH_NAMES[res->tonic]);

    double in_center = voiced_geomean(f0, n);
    const int cands[5] = { -24, -12, 0, 12, 24 };
    int best_shift = 0;
    double best_score = -1e30;

    for (int ci = 0; ci < 5; ci++) {
        int s = cands[ci];
        float gain = powf(2.0f, s / 12.0f);

        /* Non-falsetto fraction: everything ≤ secondo passaggio is modal
         * (chest/mix) — INCLUDING sub-modal (deep baritone) notes, which are
         * acceptable. The boss's rule: falsetto is the sin; singing low is
         * fine. So the dominant term is NO-FALSETTO, and falsetto is
         * punished hard. */
        float nofals = frac_in_window(f0, n, gain, 1e-3f,
                                      profile->secondo_passaggio);
        /* Falsetto: strictly above secondo passaggio. */
        float fals = frac_in_window(f0, n, gain,
                                    profile->secondo_passaggio + 1.0f, 1e9f);
        /* Sub-modal (deep): below modal_lo — mild penalty only, a baritone
         * singing low is far better than falsetto. */
        float sub = frac_in_window(f0, n, gain, 1e-3f, profile->modal_lo - 1.0f);

        /* Distance (in octaves) from the shifted center to the voice's
         * preferred octave (tessitura_center) — tiebreak among the
         * non-falsetto candidates toward the natural register. */
        double shifted_center = in_center * gain;
        double oct_dist = fabs(log2(shifted_center / profile->tessitura_center));

        /* Score: no-falsetto is the primary objective; falsetto is punished
         * far harder than sub-modal. Sub-modal only matters when it would
         * take us more than ~1 octave below the preferred register. */
        double score = nofals * 5.0 - fals * 12.0 - sub * 0.5 - oct_dist * 0.5;

        fprintf(stderr, "[octave] s=%+d: nofals %.0f%% fals %.0f%% sub %.0f%% "
                        "oct_dist %.2f (score %.3f)\n",
                s, nofals * 100, fals * 100, sub * 100, oct_dist, score);

        if (score > best_score) { best_score = score; best_shift = s; }
    }

    res->shift_semitones = best_shift;
    float gain = powf(2.0f, best_shift / 12.0f);
    res->modal_frac = frac_in_window(f0, n, gain,
                                     profile->modal_lo, profile->secondo_passaggio);
    res->falsetto_frac = frac_in_window(f0, n, gain,
                                        profile->secondo_passaggio + 1.0f, 1e9f);
    res->n_modal_frames = count_in_window(f0, n, gain,
                                          profile->modal_lo, profile->secondo_passaggio);
    res->n_falsetto_frames = count_above(f0, n, gain, profile->secondo_passaggio);
    return best_shift;
}
