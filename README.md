# SimLingo — Predictive Fusion

Training, modeling, config, and evaluation code for the **predictive-fusion** variant of SimLingo:
an InternVL2-1B (InternViT-300M + Qwen2-0.5B, LoRA r=32 α=64) camera-VLA policy where InternViT
vision tokens are the **query** of a two-stage cross-attention —

* **Stage 1** — KV = 360° LiDAR → BEV occupancy histogram (current scene).
* **Stage 2** — KV = DeltaTok-forecast future embedding (frozen DINOv3 ViT-B/16 tokenizer + a
  trained Predictor that forecasts the next delta token **without seeing the future frame**).

Enriched tokens replace `<IMG_CONTEXT>` in place. Base recipe: `fusion_dropout_prob: 0.3`
(withholds BEV **and** forecast together, per sample, train-only — forces the target-point/command
path to carry gradient too), `route_as: target_point_command`, single-horizon forecast,
`num_context_frames: 4`, `delta_frame_gap: 1`.

Built on [carla_garage](https://github.com/autonomousvision/carla_garage) and the original
[SimLingo](https://github.com/RenzKa/simlingo) codebase, with the PDM-Lite expert (from
[DriveLM](https://arxiv.org/abs/2312.14150)) for data collection and this repo's own predictive
fusion architecture, config, and training loop.

## Layout

```
simlingo_training/          training/eval code
  models/                    the model itself (driving.py, encoder/predictive_fusion_encoder.py,
                              adaptors/, language_model/, robustness/ (AWP + corruption aug), utils/)
  dataloader/                dataset construction, bucket-weighted sampling, VQA/commentary/CoT
                              prompt assembly (dataset_base.py, dataset_driving.py, datamodule.py)
  config/                    Hydra configs
    experiment/               debug.yaml (default), simlingo_predictive_fusion.yaml (the recipe
                               above — every predictive-fusion checkpoint in this project line
                               warm-started from this)
    data_module/               bucket-weighted vs. unweighted sampling variants
  config.py                  the structured config schema (every field, with defaults)
  train.py                   entrypoint
  eval.py / eval_metrics.py  offline eval

team_code/                  closed-loop CARLA agent + the PDM-Lite expert used for data collection
  agent_simlingo.py           closed-loop inference agent (loads a trained checkpoint, drives)
  autopilot.py / data_agent.py   PDM-Lite expert + the DriveLM data_agent that records the
                               auxiliary privileged state needed to generate VQA/commentary labels
  birds_eye_view/             BEV rendering used by the expert during collection (includes map assets)

dataset_generation/         post-collection processing
  data_buckets/carla_get_buckets.py   builds buckets_paths.pkl: rule-tags every collected frame
                              (acceleration/lateral-offset/target-speed bins, junction/light/sign
                              proximity, hazard flags + approach geometry) into 46 overlapping
                              buckets, later drawn from with per-bucket sampling weights so rare
                              situations (e.g. 90 hard-braking frames) aren't drowned out by common
                              ones (e.g. 2.27M near-straight frames) during training.
  language_labels/            VQA (DriveLM) and commentary label generators
  split_route_files.sh        regenerates this repo's route files from vanilla CARLA routes

leaderboard_autopilot/      PDM-Lite's modified CARLA leaderboard (exposes privileged scenario
scenario_runner_autopilot/  state the expert and data_agent need; not the closed-loop eval leaderboard)

data/                       prompt templates (augmented_templates/), eval sample lists, route zip
collect_dataset_slurm.py    SLURM-parallelized data collection launcher
0_run_collect_dataset_slurm.sh
environment.yaml            conda environment
```

## Set these before training

`simlingo_training/config/experiment/simlingo_predictive_fusion.yaml` has two paths that must
point at *your* files, not mine:

```yaml
model:
  deltatok_ckpt: "<path to your trained DeltaTok tokenizer checkpoint>"
  # ...
checkpoint: "<path to warm-start from, or delete this key to train from scratch>"
```

DeltaTok (the DINOv3-based forecast tokenizer) is trained separately, before predictive fusion —
its own training code isn't part of this push. `checkpoint:` is this recipe's own warm-start
convention: every downstream predictive-fusion checkpoint continued from an earlier predictive-
fusion run at a specific step; point it at whatever base you're building on, or remove the key to
train from random init (InternVL2-1B pretrained weights + LoRA still apply either way).

`simlingo_training/config.py`'s `vlm_cot_path` default is inert unless you set `use_vlm_cot: True`
in your experiment config — the predictive-fusion base recipe above doesn't use it.

## Collect data

```bash
# adjust paths (lines 213-230), then:
sbatch 0_run_collect_dataset_slurm.sh    # SLURM-parallelized, see partition.txt / max_num_jobs.txt
```
Uses `team_code/autopilot.py` (PDM-Lite expert) + `team_code/data_agent.py` (records the
auxiliary state VQA/commentary generation needs) through `leaderboard_autopilot/`. Route files:
unzip `data/simlingo.zip`, or regenerate from vanilla CARLA routes with
`bash dataset_generation/split_route_files.sh`.

After collection: `dataset_generation/data_buckets/carla_get_buckets.py` builds
`buckets_paths.pkl`. `dataset_generation/language_labels/drivelm/` and
`dataset_generation/language_labels/commentary/` generate the VQA and commentary label sidecars
the dataloader consumes (`dataset_base.py`/`dataset_driving.py`).

## Train

```bash
python simlingo_training/train.py experiment=simlingo_predictive_fusion gpus=<N>
```

## Evaluate

Offline waypoint regression: `simlingo_training/eval.py`. Closed-loop CARLA: run
`team_code/agent_simlingo.py` as a `leaderboard`-family `--agent` (Bench2Drive, Fail2Drive, or the
CARLA leaderboard itself all work — none of those benchmark harnesses are included here, only the
agent that plugs into one).

## Not included (out of scope for this push)

RL/GRPO variants (dreamer safety-reward training, pseudo-simulation GRPO, takeover-recovery RL),
the multi-horizon forecast variant, trimodal fusion, LoRA-only SFT recipes, and CoT/adaptive-CoT
training — these are separate research lines built on top of this same architecture, not part of
the base predictive-fusion recipe.
