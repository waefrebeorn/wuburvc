#!/usr/bin/env python3
"""build_track4.py — rebuild Seth's Lament CORRECTLY.

The Aug 8 reference master (track4_seths_lament.wav) is the ground truth:
  lead = seth-2.wav  (Seth MacFarlane's REAL voice, NO RVC conversion —
                      matches the album_build.py docstring rule)
  instruments = the -2 takes (2 Drums-2, 3 Bass-2, 4 Guitar-2, 5 Keyboard-2,
               6 Percussion-2) — these correlate with the reference; the base
               takes, -3 takes, and the 7 Synth/7 Other/8 Other cluster do NOT
               (they are stale takes / wrong inserts).

Usage: python tools/build_track4.py
"""
import os, sys, subprocess, glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = r"C:\Users\eman5\WuBuMedia\out\album"
AF = r"C:\Users\eman5\Documents\sethslament\interchange\sethslament\audiofiles"
MIX = os.path.join(ROOT, "build", "wubu_mixmaster.exe")
PY = r"C:\Users\eman5\WuBuMedia\.venv_win\Scripts\python.exe"
MASTER = os.path.join(ROOT, "tools", "master.py")
SLICE = os.path.join(ROOT, "tools", "slice_stems.py")
STAGING = os.path.join(OUT, "track4_staging")
VOCAL_GAIN = 2.512  # +8.01 dB Ardour ACE makeup


def run(cmd):
    env = dict(os.environ)
    env["PATH"] = r"C:\msys64\mingw64\bin" + os.pathsep + env.get("PATH", "")
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-1200:] if r.stderr else "")
        return False
    return True


def main():
    import shutil
    if os.path.isdir(STAGING): shutil.rmtree(STAGING)
    os.makedirs(STAGING, exist_ok=True)

    # 1. slice the FULL project stems (gives us every take, clean names)
    if not run([sys.executable, SLICE, AF, STAGING, "0", "99999"]):
        print("!! slice failed"); return 1
    stems = sorted(glob.glob(os.path.join(STAGING, "*.wav")))
    print(f"[1] sliced {len(stems)} stems")

    # 2. copy Seth's REAL voice as the lead (mono; mixmaster pans)
    def pcm16(out_name):
        src = os.path.join(AF, out_name)
        dst = os.path.join(STAGING, out_name.replace(" ", "_").replace("%", "_"))
        if not run([PY, "-c",
                    f"import sys;sys.path.insert(0,{os.path.join(ROOT,'tools')!r});"
                    f"from slice_stems import read_float_wav,write_pcm16;"
                    f"f,c,sr,b,d=read_float_wav({src!r});"
                    f"import numpy as np;d=d.mean(axis=1) if d.ndim>1 else d;"
                    f"write_pcm16({dst!r},d,sr)"]):
            return None
        return dst

    lead = pcm16("seth-2.wav")
    if not lead:
        print("!! could not stage seth-2.wav"); return 1
    print(f"[2] lead = Seth's real voice (seth-2.wav): {lead}")

    # 3. instruments = the -2 takes only (base/-3 and 7/8 cluster dropped)
    want = {"2_Drums-2", "3_Bass-2", "4_Guitar-2", "5_Keyboard-2", "6_Percussion-2"}
    instr = []
    for f in stems:
        base = os.path.basename(f)
        stem = base.rsplit("_", 1)[0]  # strip _L/_R
        if stem in want:
            instr.append(f)
    instr.sort()
    print(f"[3] {len(instr)} instrument stems (-2 takes):")
    for i in instr: print(f"      {os.path.basename(i)}")

    # 4. mix (Ardour recipe) + master
    mix = os.path.join(OUT, "track4_seths_lament_mix.wav")
    cmd = [MIX, mix, "48000", f"{lead}:{VOCAL_GAIN}:0"]
    for f in instr:
        base = os.path.basename(f)
        pan = "-1" if base.endswith("_L.wav") else "1"
        cmd.append(f"{f}:1.0:{pan}")
    if not run(cmd):
        print("!! mix failed"); return 1
    mastered = os.path.join(OUT, "track4_seths_lament_mastered.wav")
    if not run([PY, MASTER, mix, mastered, "-18", "-1"]):
        print("!! master failed"); return 1
    print(f"[4] MASTERED: {mastered}")
    shutil.rmtree(STAGING, ignore_errors=True)
    print("[5] done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
