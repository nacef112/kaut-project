"""
Counterfactual Scene-Graph Reasoning (CSR) label generator.

Builds on SimLingo's Commentary + TakeVLA's takeover labels. Two facets, both
distilled from the privileged expert scene graph the collector already logs:

  CSR-B (relational scene-graph CoT): on interaction scenes (junctions, merges,
    enter-flow) name the 1-3 agents that matter, their gap + closing-rate/TTC and
    approach direction, then an EXPERT-ANCHORED yield/go conclusion + route action.

  CSR-A (counterfactual model-vs-expert): contrast the model's logged wrong action
    against the expert's recovery + the causal 'why'. Needs takeover data
    (rl_pretakeover/ + co-located recovery boxes/measurements); a synthetic-
    divergence prototype path lets it be unit-tested on base data now.

Design principles (kept deliberately simple + reliable):
  * EXPERT-ANCHORED: the yield/go conclusion is taken from the privileged expert's
    revealed decision (who it slowed for / its future target-speed), never asserted
    from a hand-rolled geometry rule -> labels cannot state something the expert did
    not do. This is also the CoT-faithfulness mechanism.
  * ENRICH-ONLY: CSR-B only fires on frames that are interaction scenes; on all other
    frames it returns None and the base commentary stands -> no distribution shift.
  * REUSE: agent selection, junction-approach, visibility and appearance all reuse
    dataset_generation/language_labels/utils.py helpers.

This is a standalone module (own label stream / own dataloader branch), NOT threaded
through generate_commentary (avoids the fragile single-method + the dataloader's
existing yield-scenario commentary override).
"""

import os
import gzip
import json
import random

import numpy as np

from dataset_generation.language_labels.utils import (
    is_pointing_towards_junction,
    get_vehicle_appearance_string,
)


# ----------------------------------------------------------------------------
# geometry / kinematics helpers (ego frame: +x forward, +y = right; yaw ego-rel)
# ----------------------------------------------------------------------------
def _closing_rate_ttc(agent, ego_speed):
    """Closing rate (m/s, +ve = closing) and TTC (s) from scalar speed + ego-relative yaw.
    TTC is NOT logged; we compute it here (review note 3)."""
    r = np.asarray(agent["position"][:2], dtype=float)
    dist = float(np.linalg.norm(r))
    if dist < 1e-3:
        return 0.0, None
    v_ag = float(agent.get("speed", 0.0)) * np.array(
        [np.cos(agent["yaw"]), np.sin(agent["yaw"])], dtype=float
    )
    v_ego = np.array([float(ego_speed), 0.0], dtype=float)
    v_rel = v_ag - v_ego
    closing = -float(np.dot(r, v_rel) / dist)
    ttc = dist / closing if closing > 0.1 else None
    return closing, ttc


def _motion_phrase(agent, ego_speed):
    closing, ttc = _closing_rate_ttc(agent, ego_speed)
    if closing > 0.3:
        if ttc is not None and ttc < 30.0:
            return f"closing at {closing:.1f} m/s, ~{ttc:.1f} s to reach me", closing, ttc
        return f"closing at {closing:.1f} m/s", closing, ttc
    if closing < -0.3:
        return "moving away", closing, ttc
    return "nearly stationary", closing, ttc


def _side(agent):
    y = agent["position"][1]
    if y > 2:
        return "on the right"
    if y < -2:
        return "on the left"
    return "ahead"


def _approach_phrase(ego_info_box, agent):
    pointing, text = is_pointing_towards_junction(ego_info_box, agent)
    side = _side(agent)
    if text:  # "is pointing towards/away from the junction"
        verb = "approaching the junction" if pointing else "leaving the junction"
        return f"{verb} {side}", bool(pointing)
    return f"{side}", False


def _relevant(agent, min_points=8):
    """Lightweight relevance filter (mirrors should_consider_vehicle minus the image
    projection, so it runs without a camera matrix). Camera-visibility can be layered
    on top by the caller when a projection matrix is available."""
    if agent.get("class") != "car":
        return False
    if agent["position"][0] < -1.5:  # behind ego
        return False
    if agent.get("lane_type_str") == "Parking" and not agent.get("vehicle_cuts_in", False):
        return False
    npts = agent.get("num_points", 0)
    if "scenario" in str(agent.get("role_name", "")):
        return npts >= 6
    if agent.get("base_type") == "bicycle":
        return True
    return npts >= min_points


# ----------------------------------------------------------------------------
# scene parsing
# ----------------------------------------------------------------------------
def _parse(current_boxes):
    boxes_by_id, ego_info_box, dynamic = {}, None, []
    for b in current_boxes:
        if b.get("class") == "ego_info":
            ego_info_box = b
        if "id" in b:
            b["id"] = int(b["id"])
            boxes_by_id[b["id"]] = b
        if b.get("class") == "car":
            dynamic.append(b)
    return boxes_by_id, ego_info_box, dynamic


def _at_junction(ego_info_box):
    if ego_info_box is None:
        return False
    d2j = ego_info_box.get("distance_to_junction")
    return bool(
        ego_info_box.get("is_in_junction")
        or ego_info_box.get("is_intersection")
        or (d2j is not None and d2j < 15)
    )


def _route_action(cur_meas, templates, rng):
    """Route action clause from the command (reuses commentary's command mapping)."""
    cmd = cur_meas.get("command")
    tp = cur_meas.get("target_point", [99, 99])
    d = float(np.hypot(tp[0], tp[1]))
    if cmd == 1 and d < 20:
        return rng.choice(templates["b_action_turn_left"])
    if cmd == 2 and d < 20:
        return rng.choice(templates["b_action_turn_right"])
    if cmd in (5, 6) and d < 25:
        return rng.choice(templates["b_action_merge"])
    return rng.choice(templates["b_action_go"])


# ----------------------------------------------------------------------------
# CSR-B
# ----------------------------------------------------------------------------
def generate_csr_b(current_boxes, last_measurements_oldest_first, future_measurements,
                   scenario_name, templates, seed=0, max_agents=3):
    """Return a CSR-B dict for an interaction frame, else None.

    dict keys: csr (str), decision ('yield'|'go'), priority_id, expert_slowed,
               geometry_yield (bool, geometry-only guess for the agreement audit),
               agents (list of {id, gap, closing, ttc}), scenario_name."""
    rng = random.Random(seed)
    boxes_by_id, ego_info_box, dynamic = _parse(current_boxes)
    if ego_info_box is None:
        return None
    cur = last_measurements_oldest_first[-1]
    ego_speed = float(cur.get("speed", 0.0))

    # decisive agent = who the expert responded to (measurement-anchored, review note 1)
    dec_id = None
    if cur.get("vehicle_hazard"):
        dec_id = cur.get("vehicle_affecting_id")
    if dec_id is None:
        srid = cur.get("speed_reduced_by_obj_id")
        if srid is not None and srid in boxes_by_id and boxes_by_id[srid].get("class") == "car":
            dec_id = srid
    dec_box = boxes_by_id.get(dec_id) if dec_id is not None else None
    if dec_box is not None and dec_box.get("class") != "car":
        dec_box, dec_id = None, None

    at_j = _at_junction(ego_info_box)
    # ENRICH-ONLY: only fire on interaction scenes
    if not at_j and dec_box is None:
        return None

    # ---- select up to max_agents relevant agents (decisive first, then nearest) ----
    cands = []
    if dec_box is not None and _relevant(dec_box):
        cands.append(dec_box)
    others = [
        b for b in dynamic
        if b.get("id") != dec_id and _relevant(b)
        and (not at_j or is_pointing_towards_junction(ego_info_box, b)[0])
    ]
    others.sort(key=lambda b: b.get("distance", 1e9))
    cands.extend(others[: max(0, max_agents - len(cands))])
    if not cands:
        return None

    # ---- expert-anchored decision (review note 4) ----
    fut = [future_measurements[i].get("target_speed", 0.0)
           for i in range(min(5, len(future_measurements)))]
    fut_speed = float(np.mean(fut)) if fut else 0.0
    if ego_speed < 0.3 and fut_speed > 1.0:
        decision, expert_slowed = "go", False            # freeze -> go
    elif fut_speed < 0.3 or (dec_box is not None and fut_speed < ego_speed - 0.5):
        decision, expert_slowed = "yield", True          # expert slows/stops for someone
    elif dec_box is not None and fut_speed < ego_speed:
        decision, expert_slowed = "yield", True
    else:
        decision, expert_slowed = "go", False

    # geometry-only guess, kept ONLY for the pre-training agreement audit (not emitted)
    geometry_yield = bool(
        dec_box is not None and at_j
        and not dec_box.get("same_road_as_ego", True)
        and not dec_box.get("same_direction_as_ego", True)
    )

    # ---- compose the CoT ----
    agent_phrases, agent_meta = [], []
    for b in cands:
        motion, closing, ttc = _motion_phrase(b, ego_speed)
        approach, _ = _approach_phrase(ego_info_box, b)
        appearance = get_vehicle_appearance_string(b)
        phrase = (rng.choice(templates["b_agent_phrase"])
                  .replace("<AGENT>", appearance)
                  .replace("<GAP>", f"{b.get('distance', 0.0):.0f} m")
                  .replace("<APPROACH>", approach)
                  .replace("<MOTION>", motion))
        agent_phrases.append(phrase)
        agent_meta.append({"id": b.get("id"), "gap": round(float(b.get("distance", 0.0)), 1),
                           "closing": round(closing, 2), "ttc": (round(ttc, 1) if ttc else None)})

    agents_str = agent_phrases[0] if len(agent_phrases) == 1 else (
        ", ".join(agent_phrases[:-1]) + ", and " + agent_phrases[-1])
    observe = rng.choice(templates["b_observe"]).replace("<AGENTS>", agents_str)

    if decision == "yield" and dec_box is not None:
        priority_appearance = get_vehicle_appearance_string(dec_box)
        decision_clause = rng.choice(templates["b_decision_yield"]).replace(
            "<PRIORITY_AGENT>", priority_appearance)
        action_clause = rng.choice(templates["b_action_yield_stop"])
    elif decision == "yield":
        decision_clause = rng.choice(templates["b_decision_yield"]).replace(
            "<PRIORITY_AGENT>", "vehicle ahead")
        action_clause = rng.choice(templates["b_action_follow"])
    else:
        decision_clause = rng.choice(templates["b_decision_go"])
        action_clause = _route_action(cur, templates, rng)

    csr = f"{observe} {decision_clause} {action_clause}"
    csr = " ".join(csr.split())
    return {
        "csr": csr,
        "decision": decision,
        "priority_id": dec_id if decision == "yield" else None,
        "expert_slowed": expert_slowed,
        "geometry_yield": geometry_yield,
        "agents": agent_meta,
        "scenario_name": scenario_name,
    }


# ----------------------------------------------------------------------------
# CSR-A (counterfactual). Real path joins rl_pretakeover meta + recovery frame;
# here we expose the pure label builder so it can be unit-tested on synthetic
# model-vs-expert divergence now, and wired to real takeover data after Phase-C.
# ----------------------------------------------------------------------------
def generate_csr_a(model_action, expert_action, consequence, templates, agent_str=None,
                   gap_str=None, motion_str=None, priority_str=None, seed=0):
    """model_action in {stopped,braking,going,drifting}; expert_action in
    {go,yield,brake,steer_back}; consequence in {timeout,collision,off_route}."""
    rng = random.Random(seed)

    def _sub(s):
        for k, v in (("<AGENT>", agent_str), ("<GAP>", gap_str),
                     ("<MOTION>", motion_str), ("<PRIORITY_AGENT>", priority_str)):
            if v is not None:
                s = s.replace(k, v)
        return s

    ma = rng.choice(templates["a_model_action"][model_action])
    ea = _sub(rng.choice(templates["a_expert_action"][expert_action]))
    cons = _sub(rng.choice(templates["a_consequence_text"][consequence]))
    cause_key = "clear" if expert_action == "go" else ("priority" if priority_str else "closing")
    cause = _sub(rng.choice(templates["a_cause_text"][cause_key]))

    prefix = _sub(rng.choice(templates["a_prefix"]).replace("<MODEL_ACTION>", ma).replace("<CAUSE>", cause))
    conseq = rng.choice(templates["a_consequence"]).replace("<CONSEQUENCE>", cons)
    correct = rng.choice(templates["a_correct"]).replace("<EXPERT_ACTION>", ea)
    return " ".join(f"{prefix} {conseq} {correct}".split())


def load_templates(repo_root="."):
    with open(os.path.join(repo_root, "data/augmented_templates/csr.json")) as f:
        return json.load(f)


def _load_frame(route_dir, frame_idx, history=5, future=10):
    """Load one frame's boxes + measurement history/future, mirroring the commentary loader."""
    def _rd(kind, idx):
        p = os.path.join(route_dir, kind, f"{idx:04d}.json.gz")
        if not os.path.exists(p):
            return None
        with gzip.open(p, "rt") as fh:
            return json.load(fh)

    boxes = _rd("boxes", frame_idx)
    if boxes is None:
        return None
    last = []
    for i in range(history - 1, -1, -1):
        m = _rd("measurements", frame_idx - i)
        if m is None:
            return None
        last.append(m)
    fut = [last[-1]]
    for i in range(1, future):
        m = _rd("measurements", frame_idx + i)
        if m is None:
            break
        fut.append(m)
    return boxes, last, fut


def save_csr_for_route(route_dir, templates, history=5, future=10):
    """Generate CSR-B labels for every interaction frame of a route and write them to the
    `csr/` layout the dataloader expects (mirrors the commentary layout exactly):
    the per-frame path is `measurement_path.replace('measurements','csr').replace('data/','csr/')`."""
    n = len(os.listdir(os.path.join(route_dir, "boxes")))
    written = 0
    for idx in range(history, n):
        loaded = _load_frame(route_dir, idx, history, future)
        if loaded is None:
            continue
        boxes, last, fut = loaded
        try:
            out = generate_csr_b(boxes, last, fut, scenario_name=None, templates=templates, seed=idx)
        except Exception:
            continue
        if out is None:
            continue
        meas_path = os.path.join(route_dir, "measurements", f"{idx:04d}.json.gz")
        csr_path = meas_path.replace("measurements", "csr").replace("data/", "csr/")
        os.makedirs(os.path.dirname(csr_path), exist_ok=True)
        with gzip.open(csr_path, "wt") as fh:
            json.dump(out, fh)
        written += 1
    return written


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "save":
        repo = os.environ.get("SIMLINGO_REPO", os.getcwd())  # set SIMLINGO_REPO if invoking from elsewhere
        os.chdir(repo)
        route = sys.argv[2] if len(sys.argv) > 2 else open("/tmp/csr_sample_route.txt").read().strip()
        tpl = load_templates(repo)
        w = save_csr_for_route(route, tpl)
        print(f"[csr-save] wrote {w} CSR labels for {route.split('/')[-1]}")
        sys.exit(0)
    repo = os.environ.get("SIMLINGO_REPO", os.getcwd())  # set SIMLINGO_REPO if invoking from elsewhere
    os.chdir(repo)
    route = sys.argv[1] if len(sys.argv) > 1 else open("/tmp/csr_sample_route.txt").read().strip()
    tpl = load_templates(repo)

    n_frames = len(os.listdir(os.path.join(route, "boxes")))
    fired, examples = 0, []
    agree = miss = 0
    for idx in range(10, n_frames):
        loaded = _load_frame(route, idx)
        if loaded is None:
            continue
        boxes, last, fut = loaded
        try:
            out = generate_csr_b(boxes, last, fut, scenario_name=None, templates=tpl, seed=idx)
        except Exception as e:
            print(f"[frame {idx}] ERROR {e}")
            continue
        if out is None:
            continue
        fired += 1
        # audit: does the geometry-only guess agree with the expert-anchored decision?
        if out["geometry_yield"] == (out["decision"] == "yield"):
            agree += 1
        else:
            miss += 1
        if len(examples) < 10:
            examples.append((idx, out))

    print(f"\n=== CSR-B smoke on {route.split('/')[-1]} ===")
    print(f"frames total={n_frames}  CSR-B fired={fired}")
    print(f"geometry-vs-expert agreement: {agree}/{agree+miss}"
          f" ({100*agree/max(1,agree+miss):.0f}%)  [expert-anchored is authoritative]")
    print("\n--- sample CSR-B labels ---")
    for idx, out in examples:
        ag = "; ".join(f"#{a['id']} gap={a['gap']}m clos={a['closing']} ttc={a['ttc']}" for a in out["agents"])
        print(f"\n[frame {idx}] decision={out['decision']} priority_id={out['priority_id']}")
        print(f"  agents: {ag}")
        print(f"  CSR-B: {out['csr']}")

    print("\n--- CSR-A synthetic-divergence samples (template check) ---")
    print("  ", generate_csr_a("stopped", "go", "timeout", tpl,
                                agent_str="navy car to the front left", gap_str="14 m",
                                motion_str="moving away", seed=1))
    print("  ", generate_csr_a("going", "brake", "collision", tpl,
                                agent_str="white car to the front", gap_str="8 m",
                                motion_str="closing at 5.0 m/s, ~1.6 s to reach me", seed=2))
