"""
MindDrive-inspired discrete linguistic meta-action space for SimLingo (P1).

MindDrive (arXiv 2512.13636) does online RL over a FINITE set of discrete linguistic driving
decisions ("language as action"): 7 speed + 6 path meta-actions
(mmcv/models/detectors/minddrive.py:79-96, constants.py:44-58). SimLingo instead emits free-form
commentary, so to adopt MindDrive's recipe we (a) adopt the same 13-token vocabulary and (b) DERIVE
the meta-action from SimLingo's existing speed-profile + command, reusing SimLingo's own commentary
action-bin thresholds (carla_commentary_generator.py:656-691). This derivation is the meta-action
LABELER — it produces the imitation targets that teach SimLingo's Decision head to emit these tokens,
and is the deterministic baseline decision for the rollout.

NOTE: PPO optimizes the 7 SPEED meta-actions (MindDrive CategoricalDistribution(action_dim=7)); the
path meta-action is taken from the navigation command.
"""

# ---- vocabulary (adopted verbatim from MindDrive) --------------------------------------------
SPEED_META_ACTIONS = [
    "<maintain_moderate_speed>",  # 0
    "<stop>",                     # 1
    "<maintain_slow_speed>",      # 2
    "<speed_up>",                 # 3
    "<slow_down>",                # 4
    "<maintain_fast_speed>",      # 5
    "<slow_down_rapidly>",        # 6
]
PATH_META_ACTIONS = [
    "<turn_left>",                # 0
    "<turn_right>",               # 1
    "<straight>",                 # 2
    "<lanefollow>",               # 3
    "<change_lane_left>",         # 4
    "<change_lane_right>",        # 5
]
SPEED_IDX = {t: i for i, t in enumerate(SPEED_META_ACTIONS)}
PATH_IDX = {t: i for i, t in enumerate(PATH_META_ACTIONS)}
ALL_META_ACTION_TOKENS = SPEED_META_ACTIONS + PATH_META_ACTIONS  # 13 special tokens

# SimLingo nav command ints (measurements['command']) -> path meta-action.
# 1=left,2=right,3=straight,4=follow,5=lane-left,6=lane-right (carla_commentary_generator.py:555-565)
_COMMAND_TO_PATH = {
    1: "<turn_left>", 2: "<turn_right>", 3: "<straight>",
    4: "<lanefollow>", 5: "<change_lane_left>", 6: "<change_lane_right>",
}


def derive_speed_meta_action(current_speed, avg_future_target_speed, speed_limit):
    """Map the speed profile to one of the 7 speed meta-actions, reusing SimLingo's commentary
    action-bin thresholds. current_speed / avg_future_target_speed / speed_limit in m/s."""
    sl = max(float(speed_limit), 1e-3)
    delta = float(avg_future_target_speed) - float(current_speed)
    # maintain regime: |delta| small (SimLingo uses 0.5 m/s)
    if abs(delta) < 0.5:
        if avg_future_target_speed < 0.2 and current_speed < 0.2:
            return "<stop>"
        if avg_future_target_speed < 0.2:
            return "<stop>"
        frac = avg_future_target_speed / sl
        if frac > 0.71:
            return "<maintain_fast_speed>"
        if frac > 0.4:
            return "<maintain_moderate_speed>"
        return "<maintain_slow_speed>"
    # accelerating
    if delta >= 0.5:
        return "<speed_up>"
    # decelerating: rapid if a big drop or heading to a stop
    if avg_future_target_speed < 0.2 or delta <= -3.0:
        return "<slow_down_rapidly>" if delta <= -3.0 else "<stop>"
    return "<slow_down>"


def derive_path_meta_action(command):
    return _COMMAND_TO_PATH.get(int(command), "<lanefollow>")


def derive_meta_action(current_speed, avg_future_target_speed, speed_limit, command):
    """-> (speed_token, path_token, speed_idx, path_idx). The RL policy acts over speed_idx (0-6)."""
    st = derive_speed_meta_action(current_speed, avg_future_target_speed, speed_limit)
    pt = derive_path_meta_action(command)
    return st, pt, SPEED_IDX[st], PATH_IDX[pt]


if __name__ == "__main__":
    # Offline smoke: derive meta-actions for a real Town12 route's frames.
    import gzip, json, os, sys
    from collections import Counter
    route = sys.argv[1] if len(sys.argv) > 1 else open("/tmp/csr_sample_route.txt").read().strip()
    mdir = os.path.join(route, "measurements")
    frames = sorted(os.listdir(mdir))
    FUT = 5
    speed_hist, path_hist, examples = Counter(), Counter(), []
    for i, f in enumerate(frames):
        with gzip.open(os.path.join(mdir, f), "rt") as fh:
            m = json.load(fh)
        # avg of the next FUT frames' target_speed (like the commentary generator)
        fut = []
        for j in range(1, FUT + 1):
            if i + j < len(frames):
                with gzip.open(os.path.join(mdir, frames[i + j]), "rt") as fh2:
                    fut.append(json.load(fh2).get("target_speed", 0.0))
        avg_fut = sum(fut) / len(fut) if fut else m.get("target_speed", 0.0)
        st, pt, si, pi = derive_meta_action(
            m.get("speed", 0.0), avg_fut, m.get("speed_limit", 10.0), m.get("command", 4))
        speed_hist[st] += 1; path_hist[pt] += 1
        if len(examples) < 6 and i > 10:
            examples.append((f, round(m.get("speed", 0), 1), round(avg_fut, 1), m.get("command"), st, pt))
    print(f"=== meta-action derivation on {route.split('/')[-1]} ({len(frames)} frames) ===")
    print("speed meta-action histogram:", dict(speed_hist))
    print("path  meta-action histogram:", dict(path_hist))
    print("vocab size:", len(ALL_META_ACTION_TOKENS), "(7 speed + 6 path)")
    print("--- examples (frame, cur_spd, avg_fut_spd, cmd -> speed, path) ---")
    for e in examples:
        print("  ", e)
