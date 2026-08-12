#ifndef WUBU_OCTAVE_H
#define WUBU_OCTAVE_H

/* wubu_octave.h — music-theory octave/register planner for RVC.
 *
 * The dilemma: an RVC model has a preferred (comfortable, well-trained)
 * register/tessitura, and the input track has its own register. If we feed
 * the model an f0 far outside its modal window it strains, cracks, or drops
 * into falsetto. We need to octave-shift the input into the model's modal
 * register — but WITHOUT changing the key or melodic contour.
 *
 * Key math: octave transposition (±12·n semitones) preserves pitch class
 * (mod 12), so the key and all intervals are preserved no matter the octave.
 * The octave choice is therefore purely a REGISTER decision.
 *
 * See knowledge/OCTAVE_REGISTER_MUSIC_THEORY.md for the research.
 *
 * C11, opaque, minimal includes. License: WaefreBeorn-UMV3
 */

#ifdef __cplusplus
extern "C" {
#endif

/* Voice type — maps to a modal register window + secondo passaggio. */
typedef enum {
    WUBU_VOICE_AUTO = 0,   /* infer from model's trained pitch mean */
    WUBU_VOICE_BASS,       /* low male  */
    WUBU_VOICE_BARITONE,   /* mid male  */
    WUBU_VOICE_TENOR,      /* high male */
    WUBU_VOICE_ALTO,       /* low female*/
    WUBU_VOICE_SOPRANO     /* high female*/
} WuBuVoiceType;

/* A voice's register profile, in Hz. */
typedef struct {
    WuBuVoiceType type;
    float modal_lo;          /* bottom of comfortable modal (chest) register */
    float modal_hi;          /* top of comfortable modal register (≈primo pass.) */
    float secondo_passaggio; /* above this = falsetto/head (extreme register) */
    float tessitura_center;  /* where the voice sounds most natural */
} WuBuVoiceProfile;

/* The chosen octave register + a falsetto justification report. */
typedef struct {
    int shift_semitones;     /* integer multiple of 12 (the register chosen) */
    float modal_frac;        /* fraction of voiced frames in the modal window */
    float falsetto_frac;     /* fraction of voiced frames above secondo passaggio */
    int n_falsetto_frames;   /* voiced frames that need falsetto (melodic peaks) */
    int n_modal_frames;      /* voiced frames in modal register */
    int tonic;               /* detected tonic pitch class 0..11 */
    int major;               /* 1 = major, 0 = minor */
    char key_name[8];        /* e.g. "C", "F#m" */
} WuBuOctaveResult;

/* Get the register profile for a voice type. */
WuBuVoiceProfile wubu_voice_profile(WuBuVoiceType type);

/* Detect key (Krumhansl–Kessler) from voiced f0 samples.
 * Returns tonic pitch class (0=C .. 11=B); sets *major. */
int wubu_key_detect(const float *f0, int n, int *major);

/* Infer a voice type from a model's trained pitch mean (Hz). This is what
 * --voice-type auto uses. */
WuBuVoiceType wubu_voice_infer_from_mean(float mean_hz);

/* Plan the best octave register for `f0` (voiced Hz samples) against the
 * model's profile. Fills *res. Returns the shift in semitones (mult of 12). */
int wubu_octave_plan(const WuBuVoiceProfile *profile,
                     const float *f0, int n, WuBuOctaveResult *res);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OCTAVE_H */
