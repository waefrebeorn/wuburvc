/* tt_rmvpe_diag.c — measure the ACTUAL pitch of a WAV with RMVPE and report
 * the register distribution against a voice profile. This is the real read:
 * no planner assumptions — what RMVPE actually finds in the audio.
 *
 * Build (MSYS2):
 *   gcc -std=c11 -O2 -I src tt_rmvpe_diag.c src/wubu_rmvpe.c \
 *       src/wubu_stft.c src/wubu_gru.c src/wubu_audioio.c src/wubu_octave.c \
 *       -fopenmp -lm -o build/tt_rmvpe_diag
 *
 * Usage:
 *   tt_rmvpe_diag <wav> <rmvpe_weights.bin> [voice_type]
 */
#include "wubu_rmvpe.h"
#include "wubu_audioio.h"
#include "wubu_octave.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <wav> <rmvpe_weights.bin> [voice_type]\n", argv[0]);
        return 1;
    }
    WuBuAudio *a = wubu_audio_read(argv[1]);
    if (!a) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }

    WuBuRmvpe *r = wubu_rmvpe_load(argv[2]);
    if (!r) { fprintf(stderr, "cannot load %s\n", argv[2]); return 1; }

    /* resample to 16k mono for RMVPE */
    int n16 = (int)((double)a->n * 16000.0 / a->sr);
    float *p16 = (float *)malloc((size_t)(n16 + 64) * sizeof(float));
    wubu_audio_resample_sinc(a->data, a->n, a->sr, 16000, p16);

    int max_frames = n16 / 160 + 16;
    float *f0 = (float *)calloc((size_t)max_frames, sizeof(float));
    int nf = wubu_rmvpe_f0(r, p16, n16, f0, max_frames);
    if (nf <= 0) { fprintf(stderr, "RMVPE failed\n"); return 1; }

    WuBuVoiceType vt = WUBU_VOICE_BARITONE;
    if (argc > 3) {
        if (!strcmp(argv[3], "bass")) vt = WUBU_VOICE_BASS;
        else if (!strcmp(argv[3], "baritone")) vt = WUBU_VOICE_BARITONE;
        else if (!strcmp(argv[3], "tenor")) vt = WUBU_VOICE_TENOR;
        else if (!strcmp(argv[3], "alto")) vt = WUBU_VOICE_ALTO;
        else if (!strcmp(argv[3], "soprano")) vt = WUBU_VOICE_SOPRANO;
    }
    WuBuVoiceProfile vp = wubu_voice_profile(vt);

    /* statistics */
    int nv = 0;
    double sum = 0, logsum = 0;
    int n_modal = 0, n_fals = 0, n_sub = 0;
    int *hist = (int *)calloc(1000, sizeof(int)); /* Hz buckets */
    for (int i = 0; i < nf; i++) {
        float f = f0[i];
        if (f <= 0) continue;
        nv++; sum += f; logsum += log(f);
        if (f >= vp.modal_lo && f <= vp.secondo_passaggio) n_modal++;
        else if (f > vp.secondo_passaggio) n_fals++;
        else n_sub++;
        int b = (int)(f + 0.5f);
        if (b >= 0 && b < 1000) hist[b]++;
    }
    double mean = nv ? sum / nv : 0;
    double gmean = nv ? exp(logsum / nv) : 0;

    /* percentile 10/50/90 of voiced */
    float *vals = (float *)malloc((size_t)nv * sizeof(float));
    int vi = 0;
    for (int i = 0; i < nf; i++) if (f0[i] > 0) vals[vi++] = f0[i];
    for (int a = 1; a < vi; a++) { float k = vals[a]; int b = a - 1;
        while (b >= 0 && vals[b] > k) { vals[b+1] = vals[b]; b--; } vals[b+1] = k; }
    float p10 = vi ? vals[vi/10] : 0, p50 = vi ? vals[vi/2] : 0, p90 = vi ? vals[vi*9/10] : 0;

    printf("=== RMVPE register diagnosis ===\n");
    printf("file     : %s\n", argv[1]);
    printf("voice    : %s  modal [%.0f..%.0f]  secondo %.0f Hz (falsetto above)\n",
           vt == WUBU_VOICE_BARITONE ? "baritone" :
           vt == WUBU_VOICE_BASS ? "bass" :
           vt == WUBU_VOICE_TENOR ? "tenor" :
           vt == WUBU_VOICE_ALTO ? "alto" : "soprano",
           vp.modal_lo, vp.secondo_passaggio, vp.secondo_passaggio);
    printf("voiced   : %d / %d frames (%.0f%%)\n", nv, nf, 100.0 * nv / nf);
    printf("mean     : %.1f Hz   geomean %.1f Hz   P10 %.1f  P50 %.1f  P90 %.1f\n",
           mean, gmean, p10, p50, p90);
    printf("register : modal %.0f%%  falsetto %.0f%%  sub-modal %.0f%%\n",
           100.0 * n_modal / (nv ? nv : 1),
           100.0 * n_fals / (nv ? nv : 1),
           100.0 * n_sub / (nv ? nv : 1));

    /* histogram of where the mass sits, 50 Hz buckets */
    printf("hist(Hz : %%):\n");
    for (int lo = 0; lo < 1000; lo += 50) {
        int c = 0;
        for (int f = lo; f < lo + 50 && f < 1000; f++) c += hist[f];
        if (c > 0) printf("  %3d-%3d : %5.1f%%%s\n", lo, lo + 50,
                          100.0 * c / (nv ? nv : 1),
                          lo >= (int)vp.secondo_passaggio ? "  <-- FALSETTO" : "");
    }

    /* time distribution: what % of each 5s window is falsetto? */
    printf("falsetto by 5s window (%% of voiced frames in window):\n");
    int win = 500;  /* 5s = 500 frames at 100fps */
    for (int w = 0; w < nf; w += win) {
        int wv = 0, wf = 0;
        for (int i = w; i < w + win && i < nf; i++) {
            if (f0[i] <= 0) continue;
            wv++;
            if (f0[i] > vp.secondo_passaggio) wf++;
        }
        if (wv > 0)
            printf("  %4.1f-%4.1fs : %5.1f%% falsetto\n",
                   w / 100.0, (w + win < nf ? w + win : nf) / 100.0,
                   100.0 * wf / wv);
    }

    free(vals); free(hist); free(f0); free(p16);
    wubu_audio_free(a); wubu_rmvpe_free(r);
    return 0;
}
