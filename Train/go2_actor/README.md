# Go2 actor fine-tuning

The training tag `steady980` is deployed as `Deployment/models/nav_policy_recovery.onnx` with SHA-256
`607dc4c42b47864e287b60d04abb4fbcb0b1127f1be80f7648dec3f700ff2b6b`.
It uses the existing VAE and recurrent core. All three affine layers of the
512 → 256 → 128 → 3 actor are trained. A shared 64 → 32 → 16 network processes
each of 40 depth patches. A 656 → 160 → 256 network combines them with the
16 state inputs and adds its result before the first actor activation.
The original forward and yaw calibration for the Go2 variant still applies.
The exported graph uses no obstacle labels, contact signals or controller switches.

## Offline training

Use a CUDA training host with Python 3.10+, PyTorch with the legacy ONNX
exporter (`dynamo=False`), ONNX, ONNX Runtime and NumPy. Use the matching
nav_system checkout for the camera calibration. From this directory run

```bash
export PYTHONPATH="$NAV_SYSTEM/nav_sim:$NAV_SYSTEM/nav_sim_isaac:${PYTHONPATH:-}"
export GO2_RUN_DIR=/path/to/a/new/run
python neurbank.py dset brake5 post4 up2 trapbrake5 lessonsF lessonsH tunednew tunednewhill candidate refhill
python student.py
python reinforce.py
python onpolicy.py learn36 pupil bchill ppohill up2 lessonsH
python hilllearn.py
python retainnet.py
python netaudit.py steady980
```

Prepare the run directory first. The original training run used external
artifacts that are **not included** in Git.

* `rev24.pt` is the flat actor state dict from mixrev24. The audit also
  requires `mixrev24.onnx`. To audit an existing run, point GO2_RUN_DIR at
  the directory containing these two files plus steady980.pt and steady980.onnx
  and run only the last command.
* Each named rollout folder contains `*-0/cases.json` and one matching
  NPZ file with state, active, raw, depth (mm), cmd, metrics and after_stop.
  Assisted demonstrations include mode. Ascent logs also include climb,
  pos, rot and goal. The logs come from external Isaac Sim runs. Additional
  feedback datasets are puphill for pupil1300 and nhill for navi6.
* The six sample groups cover normal motion, avoidance, ascent, obstructed
  landings, recovery and stopping. An existing `dset.pt` can replace the
  first command. Each row contains 512 hidden features, 2576 observations,
  three action targets and one group ID.

The published run used 2,600 supervised steps and 36 PPO updates with replay.
PPO uses a depth ray caster and simplified motion model. The selection in
that run was learn36. Check the selected snapshot before continuing a new
run. The remaining stages fit actions on visited ascent states, add synthetic
approaches and rehearse clear paths. Geometry is used only to generate targets.
All outputs use exclusive creation. Keep the original run separate.

## Validation limits of Recovery

Isaac Sim evaluation used new layouts with the standard command scaling.
Relative to mixrev24, low obstacle passes increased from 12/28 to 26/28.
For forced contacts, 69/95 recovered against 56/95. Both policies had 28
routes with repeated contact. On obstructed landings only 3/60 completed,
with 11 contacts against 5 for mixrev24. Real walking remains unverified.
The contact and landing counts above predate the friction fix described below.

## Continuing from Recovery with the locomotion policy in the loop

These scripts continue `steady980` with all its weights. A privileged planner
labels visited states and the frozen locomotion policy executes every command
in Isaac Sim. The deployed network interface does not change.

| File | Purpose |
|---|---|
| `continue_cases.py` | training, development and blind layouts with duplicate checks |
| `locomotion_teacher.py` | shortest-time planner used for labels only |
| `isaac_rollout.py` | closed-loop collection and evaluation of teacher, original and candidates |
| `continue_recovery.py` | supervised continuation with replay and a frozen Recovery constraint |
| `isaac_ppo.py` | short PPO refinement in Isaac Sim |
| `legacy_eval.py`, `physics_fix.py` | earlier matched tests with corrected contact friction |

`FixedCuboid` in Isaac Sim authors a torsional patch radius of 1 m, which
almost blocks turning on steps and landings. `physics_fix.py` sets it to zero.
Earlier ascent, landing and contact results were measured without this fix.
The rollout scripts need the external Isaac workspace that provides `hillrig`,
`hill_scene` and `odin`. Usage lines are at the top of each file.

### Landing weights

`nav_policy_landing.onnx` has SHA-256
`3e8696c69d95d6cf281370acbb653548e49f5755aee0ec85f7a78ae914d16b51`.
It uses the same graph as Recovery. Starting from `steady980`, both the depth
branch and the actor were trained in these stages.

1. Three rounds of closed-loop collection and supervised updates with 3,000,
   4,000 and 5,000 steps. Learning rates were 7e-4 for the depth branch and
   7e-5 for the actor.
2. PPO for 24 iterations with learning rates 5e-5 and 1e-5, contact penalty 7,
   clearance margin 0.07 m with weight 0.35, replay weight 6 and KL limit 0.02.
3. PPO on new layouts with the values now in `isaac_ppo.py`. The snapshot
   after 16 iterations had the fewest landing contacts on the development sets.

A replay loss against the frozen Recovery actions limits forgetting. No flat,
clear-ascent or landing route passed by Recovery was lost in the matched tests.
The supervised stage was repeated with a second seed. PPO was not. Rollouts,
layouts and checkpoints are external artifacts and are not included in Git.

### Known limits

* 8 of 60 blocked landings still end in contact. In most of them the obstacle
  is already beside or behind the trunk.
* The robot does not turn back to its initial heading after a detour.
* Hardware was not tested.

## Landing v2: random scenes and memory fine-tuning

`nav_policy_landing_v2.onnx` has SHA-256
`21c17a7f0c7313e7d536de36907029fd15feffa43c6a7fcd064ccfb210c893eb`.
The network interface and latency do not change.

| File | Purpose |
|---|---|
| `general_cases.py` | random clutter, rooms, platforms and moving obstacles |
| `disturb.py` | depth faults, delays and moving obstacles |
| `ood_cases.py`, `ood_eval.py` | 31 held-out scene types and their evaluation |
| `sequence_fit.py` | supervised training over whole sequences, with the memory included |
| `seq_check.py` | compares the PyTorch model with the exported ONNX file |
| `suite_table.py`, `average.py` | result tables, weight averaging |
| `tunedpolicy.py` | runs the earlier matched tests on a policy with fine-tuned memory |

1. A privileged planner labels the states that the current policy visits. Each
   round uses new layouts. The final run mixes 18 data sets: 17 with random
   scenes and one from the earlier scene types.
2. The loss combines action imitation with the planner cost of the chosen
   velocity (`--plan 0.3`). The cost keeps left and right detours from being
   averaged into a collision.
3. Recovery actions constrain simple scenes to limit forgetting.
4. Two stages follow the first random-scene model: 4,000 steps with seed 41 and
   3,500 steps with seed 51. Their selection scores (0.809 and 0.811–0.823)
   differ by about the run-to-run noise, so training stopped there.

Training, selection and final scenes were checked for duplicate layouts. The
weights were fixed before the first run on the final scenes.

### Known limits of Landing v2

* Corridor junctions 1/16 and right-angle corners 6/24. The robot mostly
  reverses back and forth until the time limit.
* It stands still when 20–40% of the depth image is missing in blocks (0/16).
* It falls short of Landing in the matched tests with missing or delayed depth
  (22/28 against 28/28) and on open ground (2.41° against 0.75° heading error).
* Obstacles that approach from the side are not visible and are usually touched.

## Landing v3: 1.5 m/s

`nav_policy_landing_v3.onnx` has SHA-256
`db307b7f6adcc496985257b889acd0464667cdde66301810e9b6a71bf68ec6c6`.
The network interface and latency do not change. The deployed forward command
is `min(1.10 * 1.5 * tanh(raw), 1.5)`.

[DESIGN_LANDING_V3.md](DESIGN_LANDING_V3.md) (in Chinese) explains each design
choice, the result of every round, what did not help and where to continue.

| File | Purpose |
|---|---|
| `speed_probe.py` | measures how fast the locomotion policy walks, stops and climbs |
| `fast_ood.py` | eight high-speed scene types that are not used in training |
| `general_cases.py` | adds long halls, walking down stairs and moving obstacles met at full speed |

1. `speed_probe.py` showed that the frozen locomotion policy reaches 1.50 m/s on
   flat ground, stops within about 0.3 m on a straight line (up to 0.92 m while also
   moving sideways), and climbs
   10–13 cm stairs at 1.5 m/s without falling.
2. The planner that writes the labels now limits speed by clearance, stairs and
   goal distance. It prefers 0.10 m extra clearance to walls and 0.40 m to the
   predicted path of moving obstacles.
3. Seven rounds of collect, relabel and train start from Landing v2. The last
   round ran 4,500 steps with seed 77 on 18 data sets
   (`--plan 0.3 --rate 0.8`). The old slow-speed anchor to Recovery is removed.
4. Selection used 540 scenes. Averaging the last two or three rounds was not
   better (474 and 473 against 478 solved).

### Known limits of Landing v3

* Stairs and ramps 1.0–1.35 m wide with open sides: 20/32 over two tests, against
  32/32 for Landing v2. The robot often walks around them and stops at the
  side. The narrowest training platform was 1.34 m.
* People crossing in front at full speed: 14/16 in the final test and 6/16 in
  an earlier one.
* It stands still when 20–40% of the depth image is missing in blocks (0/16).
* With the limit lowered to 0.8 m/s it solves fewer scenes than Landing v2
  (352 against 396 of 508).
* Hardware was not tested.

## Landing v4: narrow stairs

`nav_policy_landing_v4.onnx` has SHA-256
`2f38c4a62e3b0414767bf1cd206f61070a323a4ea91e9e21d59596b1dec7d3b9`.
It is the Go2 default and walks at up to 1.5 m/s. `SRU_GO2_POLICY=landing_v3`
selects the previous default.
[DESIGN_LANDING_V4.md](DESIGN_LANDING_V4.md) (in Chinese) gives the cause of the
narrow-stair failure, the changes, every round and what is still open.

1. The planner now treats the floor beside a platform as free ground next to a
   wall, so it can label the way back to the foot of the stairs. The route
   cache moved to version 4 and reuses version 3 for scenes without terrain.
2. `general_cases.py` puts 60% of the stairs at 0.95–1.35 m width, many of them
   in rooms 4.5–8.0 m wide, and starts some runs with a forced drift to the
   side of the platform (`Drift` in `disturb.py`). The drift steps are not trained on.
3. Three rounds from Landing v3 used 18, 18 and 26 data sets
   (4,500 steps, seeds 78–80, `--plan 0.3 --rate 0.8`).
4. The released weights are `average.py` of Landing v3 and the third round. The
   rule was fixed before the scores were read: both straight narrow-stair tests
   at least 28/32, no scene type more than two scenes below Landing v3 (three
   for types of 40 or more), then the most narrow stairs solved. One of ten
   candidates passed.

### Known limits of Landing v4

* Corridor junctions 12/16 and zigzag corridors 8/16 in the final test, against
  16/16 and 10/16 for Landing v3.
* Narrow stairs from beside the platform: 25/32. The seven misses stopped or
  ran out of time without contact.
* People crossing at full speed and large holes in the depth image are as in
  Landing v3.
* Hardware was not tested.
