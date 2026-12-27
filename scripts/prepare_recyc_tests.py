#!/usr/bin/env python3
"""
prepare_recyc_tests.py - set up the RECYC test runs on Unity.

  Preview (changes nothing):  python3 prepare_recyc_tests.py
  Only some runs:             python3 prepare_recyc_tests.py CHECK RIV
  Write the files:            python3 prepare_recyc_tests.py CHECK RIV --write

Run it in ~/roms4.2_cosine/project_short. It never submits a job, overwrites a
file or deletes anything.

How it works
------------
Every test starts as an exact copy of the three files that made
D13C6_RECYC_2006 (the .in, bio and submit files). Only the lines a test needs
are changed, and the preview prints every changed line. So any difference from
RECYC_2006 is one you can see.

The 2006 tests start from RECYC's 2005 restart, which is read where it is.
ROMS also needs the last 2005 history and diagnostic files in each run's own
folder. The 2006 run may have added to the copies in RECYC's folder, so this
script copies clean ones from SEED_FOLDER, and stops if they contain 2006 data
(judged by size).
"""
import argparse
import difflib
import glob
import os
import re
import shutil
import sys

# ---------------------------------------------------------------- settings ---

BASE = "D13C6_RECYC"

# One entry per test. Leave a setting out to keep RECYC_2006's value.
#   river     True = use the new river file (added N 115, runoff organic N as detritus)
#   advection scheme for ALL tracers, horizontal and vertical (now U3 and C4)
#   sediment  name of a different sediment parameter file
#   days      shorter run length
#   year      2007 = continue RECYC itself for another year
TESTS = {
    "CHECK":  {"days": 5},                      # new executable, old settings
    "RIV":    {"river": True},
    "BNIT":   {"sediment": "bio_UMAINE15_sedmodel_D13C6_RECYC_BNIT.in"},
    "A4":     {"advection": "A4"},
    "A4RIV":  {"advection": "A4", "river": True},
    "2007":   {"year": 2007},
}

PROJECT = os.path.expanduser("~/roms4.2_cosine/project_short")
WORKSPACES = "/scratch*/workspace/abaskind_uri_edu-"    # + run name
SEED_FOLDER = os.path.expanduser("~/ROMS_forcing_files/RECYC_2005_end")

# Clean year-end files and their exact sizes in bytes, from MoreBaskind.
SEEDS = {"ocean_his_0036.nc": 294104753, "ocean_dia_0036.nc": 111241148}

NEW_RIVER_FOLDER = "/home/abaskind_uri_edu/ROMS_forcing_files/river/AddedNLoad"
OLD_RIVER_END = "_updatedDICTAendmember_riveralk.nc"
NEW_RIVER_END = "_updatedDICTAendmember_riveralk_addedN115_detritus.nc"
STEPS_PER_DAY = 2880                                    # DT = 30 s


class Problem(Exception):
    pass


# --------------------------------------------------------- edit input files ---

def find(text, key):
    """Return the match for the one active 'KEY == value' line."""
    pattern = r"^([ \t]*%s[ \t]*==?[ \t]*)([^\s!]+)([^\n]*)$" % re.escape(key)
    hits = list(re.finditer(pattern, text, re.M))
    if len(hits) != 1:
        raise Problem("found %d active %s lines, expected 1" % (len(hits), key))
    return hits[0]


def get(text, key):
    return find(text, key).group(2)


def put(text, key, value):
    m = find(text, key)
    return text[:m.start(2)] + str(value) + text[m.end(2):]


def put_advection(text, key, scheme, tracers):
    """Set every line of a Hadvection or Vadvection block to one scheme."""
    lines = text.split("\n")
    starts = [i for i, line in enumerate(lines)
              if re.match(r"[ \t]*%s[ \t]*==" % key, line)]
    if len(starts) != 1:
        raise Problem("found %d %s blocks, expected 1" % (len(starts), key))
    i, count = starts[0], 0
    while True:
        value, mark, comment = lines[i].partition("!")
        continues = value.rstrip().endswith("\\")
        # The scheme is the last word before the "\" that continues the block.
        value, changed = re.subn(r"\b(U3|C4|A4)\b", scheme, value)
        if changed != 1:
            raise Problem("cannot read this %s line: %s" % (key, lines[i]))
        lines[i] = value + mark + comment
        count += 1
        if not continues:
            break
        i += 1
    if count != tracers:
        raise Problem("%s has %d tracers, expected %d" % (key, count, tracers))
    return "\n".join(lines)


# --------------------------------------------------------- plan one test ---

def workspace(run):
    found = glob.glob(WORKSPACES + run)
    if len(found) != 1:
        raise Problem("found %d workspaces for %s, expected 1. Create it with:\n"
                      "         ws_allocate %s 30" % (len(found), run, run))
    return found[0]


def read(path):
    if not os.path.isfile(path):
        raise Problem("file not found: " + path)
    with open(path) as f:
        return f.read()


def plan(name):
    """Work out every new file for one test, without writing anything."""
    test = TESTS[name]
    year = test.get("year", 2006)
    run = BASE if year == 2007 else BASE + "_" + name
    old_tag, new_tag = BASE + "_2006", "%s_%d" % (run, year)

    paths = {k: os.path.join(PROJECT, p) for k, p in {
        "roms": "roms_%s.in", "bio": "bio_%s.in", "sub": "submit_%s.bash"}.items()}
    old = {k: read(p % old_tag) for k, p in paths.items()}
    roms, bio, sub = old["roms"], old["bio"], old["sub"]

    if get(roms, "NTIMES") != str(365 * STEPS_PER_DAY) or get(roms, "NRREC") != "-1":
        raise Problem("roms_%s.in is not the full-year restart I expected" % old_tag)

    # Where this run reads its start from and writes its output
    folder = workspace(run)
    if year == 2007:
        # Move the river, tide, boundary and weather files on a year too.
        roms = "\n".join(line if line.lstrip().startswith("!")
                         else line.replace("_2006", "_2007")
                         for line in roms.split("\n"))
        start = get(old["roms"], "RSTNAME")
        needed = [os.path.join(folder, f) for f in ("ocean_his_0071.nc", "ocean_dia_0071.nc")]
        seeds = []
    else:
        start = get(old["roms"], "ININAME")
        needed = []
        seeds = [(os.path.join(SEED_FOLDER, f), os.path.join(folder, f), size)
                 for f, size in SEEDS.items()]
    roms = put(roms, "ININAME", start)
    roms = put(roms, "BPARNAM", paths["bio"] % new_tag)
    roms = put(roms, "RSTNAME", folder + "/ocean_rst_%s.nc" % new_tag)
    roms = put(roms, "STANAME", folder + "/ocean_sta_%s.nc" % new_tag)
    for key, f in (("HISNAME", "his"), ("AVGNAME", "avg"), ("DIANAME", "dia")):
        roms = put(roms, key, folder + "/ocean_%s.nc" % f)
    sub = sub.replace(old_tag, new_tag).replace(
        BASE + "-ROMS-CoSiNE-2006", "%s-ROMS-CoSiNE-%d" % (run, year))
    if "roms_%s.in" % new_tag not in sub or "roms_%s.out" % new_tag not in sub:
        raise Problem("cannot find the input and log names in the submit file")

    # The change being tested
    if test.get("river"):
        river = get(roms, "SSFNAME")
        if not river.endswith(OLD_RIVER_END):
            raise Problem("unexpected river file: " + river)
        new_name = os.path.basename(river)[:-len(OLD_RIVER_END)] + NEW_RIVER_END
        roms = put(roms, "SSFNAME", NEW_RIVER_FOLDER + "/" + new_name)
    if test.get("advection"):
        for key in ("Hadvection", "Vadvection"):
            roms = put_advection(roms, key, test["advection"], 2)
            bio = put_advection(bio, key, test["advection"], 15)
    if test.get("sediment"):
        folder_sed = os.path.dirname(get(bio, "BSEDPARNAM"))
        bio = put(bio, "BSEDPARNAM", folder_sed + "/" + test["sediment"])
    if test.get("days"):
        roms = put(roms, "NTIMES", test["days"] * STEPS_PER_DAY)
        sub = re.sub(r"(#SBATCH --time=)\S+", r"\g<1>02:00:00", sub)

    # Every input this run will open
    needed += [get(roms, k) for k in ("GRDNAME", "ININAME", "BRYNAME", "SSFNAME",
                                      "TIDENAME", "SPOSNAM", "VARNAME")]
    needed += re.findall(r"/\S*/met/\S+\.nc", "\n".join(
        line.split("!")[0] for line in roms.split("\n")))
    needed += [get(bio, "BSEDPARNAM"), os.path.join(PROJECT, "romsM")]
    missing = [p for p in needed if not os.path.isfile(p)]
    for source, target, size in seeds:
        if not os.path.isfile(source):
            missing.append(source)
        elif os.path.getsize(source) != size:
            raise Problem("%s is not the clean copy from MoreBaskind" % source)

    new = {"roms": roms, "bio": bio, "sub": sub}
    outputs = [p % new_tag for p in paths.values()]
    outputs += [get(roms, "RSTNAME"), get(roms, "STANAME")] + [t for _, t, _ in seeds]
    existing = [p for p in outputs if os.path.exists(p)]
    return {"files": [(paths[k] % old_tag, paths[k] % new_tag, old[k], new[k]) for k in paths],
            "seeds": seeds, "missing": missing, "existing": existing,
            "submit": os.path.basename(paths["sub"] % new_tag)}


# -------------------------------------------------------------------- main ---

def main():
    parser = argparse.ArgumentParser(description="Set up the RECYC test runs.")
    parser.add_argument("tests", nargs="*", help="any of: " + " ".join(TESTS))
    parser.add_argument("--write", action="store_true", help="write the files")
    options = parser.parse_args()
    unknown = set(options.tests) - set(TESTS)
    if unknown:
        parser.error("unknown test: " + ", ".join(sorted(unknown)))

    ready, stopped = [], []
    for name in options.tests or TESTS:
        print("\n" + "=" * 70 + "\n" + name + "\n" + "=" * 70)
        try:
            p = plan(name)
            for source, target, old, new in p["files"]:
                print("\n" + os.path.basename(source) + " -> " + os.path.basename(target))
                changes = [d for d in difflib.unified_diff(
                    old.split("\n"), new.split("\n"), n=0, lineterm="")
                    if d[:1] in "+-" and d[:3] not in ("+++", "---")]
                print("\n".join("  " + d for d in changes) or "  (identical)")
            for source, target, _ in p["seeds"]:
                print("\ncopy " + source + "\n  to " + target)
            for path in p["missing"]:
                print("\nMISSING: " + path)
            for path in p["existing"]:
                print("\nALREADY EXISTS: " + path)
            if p["missing"] or p["existing"]:
                raise Problem("fix the files listed above first")
            if options.write:
                for source, target, _ in p["seeds"]:
                    shutil.copyfile(source, target)
                for source, target, _, new in p["files"]:
                    with open(target, "x") as f:
                        f.write(new)
                print("\nWritten.")
            ready.append(p["submit"])
        except (Problem, OSError) as error:
            stopped.append(name)
            print("\nSTOPPED: %s" % error)

    print("\n" + "=" * 70)
    if stopped:
        print("Not ready: " + ", ".join(stopped))
    if ready and options.write:
        print("Nothing was submitted. When you're ready:\n")
        print("\n".join("  sbatch " + s for s in ready))
    elif ready:
        print("PREVIEW ONLY: nothing was written. Add --write to write the files.")
    return 1 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())
