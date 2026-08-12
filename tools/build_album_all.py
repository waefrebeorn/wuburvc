#!/usr/bin/env python3
"""build_album_all.py — build ALL 9 Quahog Golden Album tracks (1-9) on VULKAN.

Rebuilds every track through album_build.py, which now passes --vk so the
GeneratorNSF runs on the Vulkan path (verified mel-spec parity vs CPU). All
tracks use the octave-error-corrected engine (no falsetto during talking/rap)
and NO stem transposition (backing stays at the original key).

Track -> project -> model mapping (verified from stems + build logs):
  1  track1_gold          = cleveGOLDhope       (Cleveland)
  2  track2_driving       = clevespooner        (Cleveland)
  3  track3_sings_golden  = clevegoldenkpop     (Cleveland)
  4  track4_seths_lament  = sethslament         (Seth — real voice)
  5  track5_slumbers      = cleveslumbergold    (Cleveland)
  6  track6_bringback     = bringclevelandback  (Peter Griffin)
  7  track7_is_golden     = clevelandisgolden   (Cleveland)
  8  track8_24k           = 20kcleeveland       (Cleveland)
  9  track9_quahog_hour   = clevelandquohoghour (Cleveland)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

MEDIA = r"C:\Users\eman5\WuBuMedia"
DOCS = r"C:\Users\eman5\Documents"
CLEVELAND_MODEL = os.path.join(MEDIA, "models", "rvc", "cleveland",
                               "Cleveland_Brown_220e_7920s.pth")
SETH_MODEL = os.path.join(MEDIA, "models", "rvc", "seth", "sethmacfarlene.pth")
PETER_MODEL = os.path.join(MEDIA, "models", "rvc", "peter",
                           "Peter_Griffin_Fake_e220_s2200.pth")

# (project_dir_name, lead_pattern, out_name, model)
TRACKS = [
    ("cleveGOLDhope",       "cleveland has hope", "track1_gold",         CLEVELAND_MODEL),
    ("clevespooner",        "vocals",             "track2_driving",      CLEVELAND_MODEL),
    ("clevegoldenkpop",     "vocals",             "track3_sings_golden", CLEVELAND_MODEL),
    ("sethslament",         "vocals",             "track4_seths_lament", SETH_MODEL),
    ("cleveslumbergold",    "vocals",             "track5_slumbers",     CLEVELAND_MODEL),
    ("bringclevelandback",  "vocals",             "track6_bringback",    PETER_MODEL),
    ("clevelandisgolden",   "vocals",             "track7_is_golden",    CLEVELAND_MODEL),
    ("20kcleeveland",       "vocals",             "track8_24k",          CLEVELAND_MODEL),
    ("clevelandquohoghour", "vocals",             "track9_quahog_hour",  CLEVELAND_MODEL),
]

from album_build import build


def main():
    ok = 0
    for proj, lead, out_name, voice in TRACKS:
        proj_dir = os.path.join(DOCS, proj)
        print(f"\n{'=' * 60}\n=== {out_name} ({proj}, {os.path.basename(voice)}) ===\n", flush=True)
        rc = build(proj_dir, lead, out_name, voice)
        print(f"=== {out_name} -> rc={rc} ===\n", flush=True)
        ok += (rc == 0)
    print("\n" + "=" * 60)
    print(f"ALBUM BUILD SUMMARY: {ok}/{len(TRACKS)} tracks OK (VULKAN)")
    print("=" * 60)
    return 0 if ok == len(TRACKS) else 1


if __name__ == "__main__":
    sys.exit(main())
