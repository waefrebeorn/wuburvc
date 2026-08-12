/* tt_octave.c — probe/verify the octave-register music-theory planner.
 *
 * Scenarios (the boss's dilemma):
 *  1. Baritone model + an alto (female) track fed ~1 octave too high
 *     -> should shift DOWN to put the melody in the baritone's modal window.
 *  2. Baritone model + a track already in its modal window
 *     -> should NOT shift (shift = 0).
 *  3. Soprano model + a baritone track fed ~1 octave too low
 *     -> should shift UP into the soprano's modal window.
 *  4. Key detection: a C-major melody should report tonic=0, major=1.
 *
 * Build: gcc -O2 -I src src/wubu_octave.c tt_octave.c -o build/tt_octave -lm
 */
#include "wubu_octave.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

static void fill_melody(float *f0, int n, double base_hz, double semitone_offsets[],
                        int n_notes, int reps, double bend_frac) {
    int k = 0;
    for (int r = 0; r < reps; r++) {
        for (int i = 0; i < n_notes && k < n; i++) {
            double hz = base_hz * pow(2.0, semitone_offsets[i] / 12.0);
            int len = n / (n_notes * reps);
            for (int j = 0; j < len && k < n; j++, k++) {
                f0[k] = (float)hz;
                if (bend_frac > 0 && (j % 7) == 0)
                    f0[k] *= (float)(1.0 + bend_frac);
            }
        }
    }
    for (; k < n; k++) f0[k] = 0.0f;
}

static int failures = 0;
static void check(const char *name, int got, int expect, float gotf, float expectf) {
    int ok = (got == expect) && (fabsf(gotf - expectf) < 0.01f);
    printf("%-34s got shift=%+d expect=%+d  (%s)\n", name, got, expect,
           ok ? "PASS" : "FAIL");
    if (!ok) failures++;
}

int main(void) {
    const int N = 4000;
    float *f0 = (float *)malloc((size_t)N * sizeof(float));
    WuBuOctaveResult res;
    WuBuVoiceProfile baritone = wubu_voice_profile(WUBU_VOICE_BARITONE);
    WuBuVoiceProfile soprano = wubu_voice_profile(WUBU_VOICE_SOPRANO);

    /* Scenario 1: baritone model, alto track ~ an octave too high.
     * A melodic phrase around A3 (220 Hz) fed at A4 (440 Hz) -> shift DOWN -12. */
    double alto_phrase[] = { 0, 3, 5, 7, 5, 3 };  /* A C D E D C  (A major-ish) */
    fill_melody(f0, N, 440.0, alto_phrase, 6, 8, 0.0);   /* fed at A4 */
    int s1 = wubu_octave_plan(&baritone, f0, N, &res);
    printf("\nSCENARIO 1 (alto too high -> baritone): key %s  shift %+d\n",
           res.key_name, s1);
    check("altotohigh->baritone", s1, -12, res.falsetto_frac, 0.0f);

    /* Scenario 2: baritone model, track already in modal window (A3) -> shift 0. */
    fill_melody(f0, N, 220.0, alto_phrase, 6, 8, 0.0);
    int s2 = wubu_octave_plan(&baritone, f0, N, &res);
    printf("\nSCENARIO 2 (already in baritone modal): key %s  shift %+d\n",
           res.key_name, s2);
    check("inmodal->no shift", s2, 0, res.modal_frac, 1.0f);

    /* Scenario 3: soprano model, baritone track ~ an octave too low.
     * Phrase around A3 (220) fed at A2 (110). The soprano's preferred octave
     * is A4 (440), so the melody should be raised TWO octaves (+24) to land
     * nearest her natural register. */
    fill_melody(f0, N, 110.0, alto_phrase, 6, 8, 0.0);
    int s3 = wubu_octave_plan(&soprano, f0, N, &res);
    printf("\nSCENARIO 3 (too low -> soprano): key %s  shift %+d\n",
           res.key_name, s3);
    check("toolow->soprano", s3, 24, res.falsetto_frac, 0.0f);

    /* Scenario 4: key detection — a pure C-major melody -> tonic C(0), major. */
    double c_maj[] = { 0, 4, 7, 5, 4, 7, 0, 2 };  /* C E G F E G C D */
    fill_melody(f0, N, 261.6, c_maj, 8, 6, 0.0);
    int maj = 0;
    int tonic = wubu_key_detect(f0, N, &maj);
    printf("\nSCENARIO 4 (C major): tonic=%d (%s) major=%d\n", tonic,
           tonic == 0 ? "C" : "?", maj);
    if (tonic != 0 || maj != 1) { printf("  -> FAIL (expected C major)\n"); failures++; }
    else printf("  -> PASS\n");

    free(f0);
    printf("\n%s (%d failures)\n", failures ? "FAILED" : "ALL PASS", failures);
    return failures ? 1 : 0;
}
