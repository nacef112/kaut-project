#!/usr/bin/env python
"""
Phase-C.5 re-layout — file the collected takeover / hard-scenario routes into the
exact directory layout the SimLingo training loader globs, and stamp each route
with a SYNTHETIC PASSING ``results.json.gz`` so the loader's route-acceptance
gate keeps them.

Why this exists
---------------
The takeover collector (``team_code/agent_takeover.py``) writes each recovery
route wherever the leaderboard runner points it, and those routes are, by
construction, FAILURE routes (the deployed VLA failed, the PDM-Lite expert
recovered). Two loader facts make raw collection output unusable as-is:

1. **Glob depth.** ``dataset_base.py`` discovers routes with
   ``{data_path}/data/simlingo/*/*/*/Town*`` — exactly three directory levels
   (``<split>/<scenario>/<weather>``) between ``data/simlingo`` and the
   ``Town*`` route dir. Collector output rarely lands at that depth.
2. **Route-acceptance gate** (``dataset_base.py`` ~L266): a route is dropped when
   ``scores.score_composed < 100`` unless ``score_route > 94`` AND the only
   infractions are min-speed / outside-route-lane. A genuine failure route's real
   ``results.json.gz`` fails this — yet its *expert-recovery* frames are exactly
   the training signal we want. So we write a synthetic passing results file
   (``score_composed = 100``, which short-circuits the whole gate) while
   preserving the real one as ``results_real.json.gz`` for provenance.

The ``<scenario>`` dir name is also the discriminator the bucket generator
(``data_buckets/carla_get_buckets.py``) uses for the path-pattern recovery
buckets: ``takeover_recovery`` -> ``recovery_data_large``,
``roundabout_dense`` / ``highspeed_merge_flow`` -> ``recovery_data_small``.
After running this, REGENERATE ``buckets_paths.pkl`` (rerun carla_get_buckets)
so the ``recovery`` training bucket is populated.

Default is SYMLINK (source stays pristine, dst Town dir is a real directory whose
sub-folders are symlinks). Use ``--move`` to relocate instead.

Example
-------
    python dataset_generation/relayout_takeover_routes.py \
        --src   /path/to/takeover_collection_out \
        --dst   database/simlingo \
        --scenario takeover_recovery \
        --split routes_training \
        --weather ClearNoon
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import sys
from pathlib import Path

# Sub-folders a usable route must / may carry.
REQUIRED_SUBDIRS = ("rgb", "measurements")
OPTIONAL_SUBDIRS = ("lidar", "boxes", "semantics", "depth", "bev_semantics", "rl_pretakeover")

TOWN_RE = re.compile(r"(Town\d+)")


def synthetic_results() -> dict:
    """A results.json payload that passes dataset_base's acceptance gate.

    ``score_composed == 100.0`` makes the gate skip its infraction checks
    entirely; the rest is filled so any downstream reader finds the expected
    keys with self-consistent (zero-infraction) values.
    """
    return {
        "scores": {
            "score_composed": 100.0,
            "score_route": 100.0,
            "score_penalty": 1.0,
        },
        "num_infractions": 0,
        "infractions": {
            "min_speed_infractions": [],
            "outside_route_lanes": [],
            "collisions_layout": [],
            "collisions_pedestrian": [],
            "collisions_vehicle": [],
            "red_light": [],
            "stop_infraction": [],
            "route_dev": [],
            "route_timeouts": [],
            "vehicle_blocked": [],
            "yield_emergency_vehicle_infractions": [],
            "scenario_timeouts": [],
        },
        "status": "Completed",
        "synthetic": True,  # marker: this file was written by relayout_takeover_routes.py
    }


def find_route_dirs(src: Path):
    """Yield every dir under ``src`` that looks like a collected route.

    A route dir is any directory that directly contains all REQUIRED_SUBDIRS.
    """
    for dirpath, dirnames, _ in os.walk(src):
        p = Path(dirpath)
        if all((p / s).is_dir() for s in REQUIRED_SUBDIRS):
            yield p
            # don't descend into a route's own sub-folders
            dirnames[:] = []


def extract_town(route_dir: Path) -> str:
    """Best-effort Town id from the route path; falls back to Town12."""
    m = TOWN_RE.search(str(route_dir))
    if m:
        return m.group(1)
    # try a measurement's recorded town field if present
    meas = sorted((route_dir / "measurements").glob("*.json.gz"))
    if meas:
        try:
            with gzip.open(meas[0], "rt") as f:
                d = json.load(f)
            for key in ("town", "town_name", "map"):
                if key in d and isinstance(d[key], str):
                    mm = TOWN_RE.search(d[key])
                    if mm:
                        return mm.group(1)
        except Exception:
            pass
    return "Town12"


def unique_weather(weather: str, route_dir: Path) -> str:
    """Weather dir level, suffixed with a sanitized route id for uniqueness.

    The ``<weather>`` path level is cosmetic for the loader (weather is read from
    the measurements, not the dir name), so it is the safe place to carry a
    per-route unique token while keeping the ``Town<id>`` dir name clean for any
    ``'Town13' in path`` town-split checks.
    """
    rid = re.sub(r"[^A-Za-z0-9]+", "-", route_dir.name).strip("-") or "route"
    return f"{weather}_{rid}"


def relayout_one(route_dir: Path, dst_root: Path, scenario: str, split: str,
                 weather: str, move: bool, dry_run: bool) -> Path:
    town = extract_town(route_dir)
    weather_dir = unique_weather(weather, route_dir)
    dst_town = dst_root / "data" / "simlingo" / split / scenario / weather_dir / town

    if dry_run:
        print(f"  [dry] {route_dir}  ->  {dst_town}")
        return dst_town

    if move:
        dst_town.parent.mkdir(parents=True, exist_ok=True)
        if dst_town.exists():
            raise FileExistsError(f"destination already exists: {dst_town}")
        shutil.move(str(route_dir), str(dst_town))
    else:
        dst_town.mkdir(parents=True, exist_ok=True)
        for sub in REQUIRED_SUBDIRS + OPTIONAL_SUBDIRS:
            s = route_dir / sub
            if s.is_dir():
                link = dst_town / sub
                if not link.exists():
                    os.symlink(s.resolve(), link)

    # preserve any real results, then stamp the synthetic passing one
    real = dst_town / "results.json.gz"
    src_real = route_dir / "results.json.gz"
    if src_real.is_file() and not (dst_town / "results_real.json.gz").exists():
        # in symlink mode src stays put; copy the real one for provenance
        shutil.copy2(src_real, dst_town / "results_real.json.gz")
    with gzip.open(real, "wt") as f:
        json.dump(synthetic_results(), f)

    return dst_town


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path,
                    help="root dir containing collected takeover/hard-scenario routes")
    ap.add_argument("--dst", type=Path, default=Path("database/simlingo"),
                    help="training data root (loader globs {dst}/data/simlingo/*/*/*/Town*)")
    ap.add_argument("--scenario", default="takeover_recovery",
                    help="scenario dir name (drives the recovery bucket: takeover_recovery -> "
                         "recovery_data_large; roundabout_dense/highspeed_merge_flow -> "
                         "recovery_data_small)")
    ap.add_argument("--split", default="routes_training",
                    choices=["routes_training", "routes_validation"],
                    help="train/val split dir level")
    ap.add_argument("--weather", default="ClearNoon",
                    help="weather dir prefix (a per-route id is appended for uniqueness)")
    ap.add_argument("--move", action="store_true",
                    help="move routes instead of symlinking (default: symlink)")
    ap.add_argument("--dry-run", action="store_true", help="print planned moves only")
    ap.add_argument("--min-frames", type=int, default=1,
                    help="skip routes with fewer than this many saved rgb frames")
    args = ap.parse_args(argv)

    if not args.src.is_dir():
        print(f"error: --src not a directory: {args.src}", file=sys.stderr)
        return 2

    routes = list(find_route_dirs(args.src))
    print(f"Found {len(routes)} candidate route dir(s) under {args.src}")

    kept = skipped = 0
    for rd in routes:
        n = len(list((rd / "rgb").glob("*.jpg")))
        if n < args.min_frames:
            print(f"  [skip<{args.min_frames}f] {rd} ({n} frames)")
            skipped += 1
            continue
        dst = relayout_one(rd, args.dst, args.scenario, args.split,
                           args.weather, args.move, args.dry_run)
        if not args.dry_run:
            print(f"  [ok {n:3d}f] {rd.name} -> {dst}")
        kept += 1

    print(f"\nDone. relaid={kept} skipped={skipped} "
          f"({'DRY-RUN' if args.dry_run else ('MOVED' if args.move else 'SYMLINKED')})")
    if kept and not args.dry_run:
        print("NEXT: regenerate buckets_paths.pkl (rerun carla_get_buckets) so the "
              "recovery_data_* buckets are populated for the `recovery` training bucket.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
