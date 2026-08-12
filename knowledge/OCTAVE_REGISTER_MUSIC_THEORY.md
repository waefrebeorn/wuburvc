# OCTAVE-REGISTER MUSIC THEORY FOR RVC

Author: WuBuDesk · Repo: wuburvc · License: WaefreBeorn-UMV3
Date: 2026-08-11 · Status: design → implemented in `src/wubu_octave.c`

## The Dilemma (the boss's words)
> Sometimes a voice has a preferred octave, and sometimes the input audio
> has a preferred octave. We need to octave-shift them properly so the voice
> is NOT singing falsetto — OR if falsetto is there, it's there for an
> EXTREME reason, because the music theory makes sense.

Two independently-preferred octaves:
1. **Model octave** — the RVC model's *tessitura* (comfortable, well-trained
   register). Feeding it an f0 far outside this range makes it strain, crack,
   or drop into falsetto.
2. **Input octave** — the source track's register (e.g. a female alto track
   at 200–500 Hz fed to a baritone model).

## The Key Mathematical Insight
**Octave transposition (±12·n semitones) preserves pitch class (mod 12).**
That means:
- The **key is preserved** (C-major stays C-major under ±12).
- All **melodic intervals are preserved** (the contour is identical).
- Only the *register* (absolute pitch) changes.

So the octave decision is PURELY a *register* decision, not a *key* decision.
We never "change key" — we place the SAME melody in the register where the
model sounds most natural.

## Domain Data (research, 2026-08-11)

### Vocal registers & passaggi (SingWise / Kayla Collingwood)
| Voice   | Chest (modal) top | Primo passaggio | Secondo passaggio | Full range |
|---------|-------------------|-----------------|--------------------|------------|
| Bass    | G3 (~196 Hz)      | G3–A3           | C4–D4 (~262–294)   | F2–E4     |
| Baritone| B3 (~247 Hz)      | Bb3–B3          | Eb4–E4 (~311–330)  | F2–G4     |
| Tenor   | D4 (~294 Hz)      | C#4–E4          | F#4–A4 (~370–440)  | C3–G4     |
| Alto    | Eb4–E4            | Eb4–E4          | Eb5–E5 (~622–659)  | E3–E5     |
| Soprano | G4 (~392 Hz)      | F#4–G4          | F#5–G5 (~740–784)  | C4–A5     |

Frequency bands (approx): Bass 75–300, Baritone 100–400, Tenor 135–500,
Alto 180–700, Soprano 250–1100 Hz.

**Falsetto = male head register above the secondo passaggio.** Below the
secondo passaggio the voice is modal (chest/mix). A baritone that sits its
melody above ~E4 (~330 Hz) is in falsetto.

### Key detection: Krumhansl–Kessler
12-bin pitch-class distribution vs. 24 key profiles (12 major + 12 minor).
C-major profile weights: C=6.35 C#=2.23 D=3.48 D#=2.33 E=4.38 F=4.09
F#=2.52 G=5.19 G#=2.39 A=3.66 A#=2.29 B=2.88. Minor profile has the
characteristic b3/b6 bumps. Rotate the profile to all 12 tonics; take the
best-correlated key. C-minor: C=6.33 C#=2.68 D=3.52 D#=5.38 E=2.60 F=3.53
F#=2.54 G=4.75 G#=3.98 A=2.69 A#=3.34 B=3.17.

## The Algorithm (`wubu_octave_plan`)

### Inputs
- `model`: a `WuBuVoiceProfile` — modal_lo, modal_hi, secondo_passaggio,
  tessitura_center (Hz). Derived from voice type or measured.
- `input`: voiced f0 samples (Hz).

### Steps
1. **Key detect** (Krumhansl–Kessler on the pitch-class histogram) → gives
   tonic + mode, reported but not used to change pitch (pitch-class is
   octave-invariant anyway). Lets us *name* what we're hearing.
2. **Measure input range** → voiced mean, and the 10–90 percentile span.
3. **Candidate octave registers** → for shift in {-24, -12, 0, +12, +24}:
   apply 2^(shift/12), then compute how much voiced content lands in the
   model's modal window `[modal_lo, modal_hi]` (the "good" register).
4. **Score each candidate** = fraction of voiced frames in modal window,
   minus a penalty for the melody poking above `secondo_passaggio`
   (falsetto) when a lower register would have avoided it.
5. **Pick the shift with the best score.** The chosen shift is an integer
   multiple of 12 → key + contour preserved exactly.
6. **Falsetto report**: after choosing the best register, flag any voiced
   frame still above `secondo_passaggio`. Those are the *melodic climaxes*
   that genuinely need falsetto (an extreme-high musical moment) — the
   "extreme reason" the boss allows. Everything else now sits in modal.

### Why this fixes the dilemma
- **Model octave respected**: the melody is placed in the model's modal
  window, so it never sings falsetto *from a wrong register*.
- **Input octave respected**: the pitch-class/key/contour are untouched, so
  the song still sounds like itself.
- **Falsetto only for extreme reason**: the only frames that cross the
  secondo passaggio are the true melodic peaks (top ~percentile) that would
  be falsetto in *any* register — a musical choice, not a conversion bug.

## Files
- `src/wubu_octave.h` — API + `WuBuVoiceProfile` + voice-type table
- `src/wubu_octave.c` — key detect + octave plan implementation
- CLI: `--voice-type bass|baritone|tenor|alto|soprano|auto`
  (default `auto`: infer from the model's trained pitch mean)
