#!/usr/bin/env python3
"""remix_album.py — re-mix + re-master the album WITHOUT re-running the engine.

The RVC conversion (engine work) is DONE — the <track>_vocal.wav files are
correct. This script ONLY re-assembles each track correctly:
  - converts the already-sliced stems dir into a mix
  - mixes the converted vocal (+8.01 dB Ardour ACE makeup) with the INSTRUMENT
    stems ONLY — every original vocal stem (lead, backing vocals, alternate
    takes -2/-3) is EXCLUDED so the original dry singer never bleeds through
  - masters to -18 dBFS extended-LTS, -1 dBTP

Usage: python tools/remix_album.py
"""
import os, sys, glob, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = r"C:\Users\eman5\WuBuMedia\out\album"
MIX = os.path.join(ROOT, "build", "wubu_mixmaster.exe")
PY = r"C:\Users\eman5\WuBuMedia\.venv_win\Scripts\python.exe"
MASTER = os.path.join(ROOT, "tools", "master.py")

VOCAL_GAIN = 2.512  # +8.01 dB (Ardour ACE Expander makeup on the lead vocal)

TRACKS = ["track1_gold", "track2_driving", "track3_sings_golden",
          "track4_seths_lament", "track5_slumbers", "track6_bringback",
          "track7_is_golden", "track8_24k", "track9_quahog_hour"]


def is_vocal_stem(path):
    low = os.path.basename(path).lower()
    return "vocal" in low or "vox" in low or "voice" in low


def run(cmd):
    env = dict(os.environ)
    mingw = r"C:\msys64\mingw64\bin"
    env["PATH"] = mingw + os.pathsep + env.get("PATH", "")
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-1500:] if r.stderr else "")
        return False
    return True


def main():
    ok = 0
    for t in TRACKS:
        vocal = os.path.join(OUT, f"{t}_vocal.wav")
        stems_dir = os.path.join(OUT, f"{t}_stems")
        if not os.path.isfile(vocal):
            print(f"!! {t}: no converted vocal {vocal}, skipping"); continue
        if not os.path.isdir(stems_dir):
            print(f"!! {t}: no stems dir, skipping"); continue

        # instrument stems ONLY — drop every original vocal stem
        instr = [s for s in sorted(glob.glob(os.path.join(stems_dir, "*.wav")))
                 if not is_vocal_stem(s)]
        n_vocal_excluded = len(glob.glob(os.path.join(stems_dir, "*.wav"))) - len(instr)

        mix = os.path.join(OUT, f"{t}_mix.wav")
        cmd = [MIX, mix, "48000", f"{vocal}:{VOCAL_GAIN}:0"]
        for s in instr:
            base = os.path.basename(s)
            pan = "-1" if base.endswith("_L.wav") else "1"
            cmd.append(f"{s}:1.0:{pan}")
        if not run(cmd):
            print(f"!! {t}: mix failed"); continue

        mastered = os.path.join(OUT, f"{t}_mastered.wav")
        if not run([PY, MASTER, mix, mastered, "-18", "-1"]):
            print(f"!! {t}: master failed"); continue

        print(f"{t}: mixed {len(instr)} instrument stems "
              f"(excluded {n_vocal_excluded} vocal stems), mastered -> rc=0")
        ok += 1
    print(f"\nREMIX SUMMARY: {ok}/{len(TRACKS)} tracks re-mastered (vocal stems excluded)")
    return 0 if ok == len(TRACKS) else 1


if __name__ == "__main__":
    sys.exit(main())
