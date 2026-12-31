# SRU × Odin: Mapless Navigation with Spatially-Enhanced Recurrent Memory

<p align="center">
  <img src="./Img/logo.png" alt="SRU × Odin1 Logo" width="20%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT">
  <img src="https://img.shields.io/badge/Isaac%20Sim-4.5.0-76B900.svg" alt="Isaac Sim 4.5.0">
  <img src="https://img.shields.io/badge/ROS-Noetic-22314E.svg" alt="ROS Noetic">
  <img src="https://img.shields.io/badge/Sensor-Odin1-FF6F00.svg" alt="Sensor: Odin1">
  <a href="https://www.bilibili.com/video/BV1LaNq6yEpX"><img src="https://img.shields.io/badge/Video-bilibili-pink" alt="bilibili"></a>
</p>

<p align="center">
  <b>Deploy cutting-edge paper within half a day using Odin1.</b>
</p>

<p align="center">
  <img src="./Img/SRU_ODIN1.gif" alt="SRU Navigation Demo" width="800"/>
</p>

---

### Go2 deployment

Go2 uses `nav_policy_go2_scratch_v1.onnx` by default in simulation and on hardware.
It walks at up to 1.5 m/s, and so do Landing v3 and v4. All other weights are
limited to 0.8 m/s. The default has its own encoder, `vae_encoder_go2_scratch_v1.onnx`,
and three more inputs for a goal heading, which the node leaves at "not given". The
seven other weights share `vae_encoder.onnx`. All run at 5 Hz.

#### Go2 policy weights

| Policy | File in `Deployment/models/` | Select with | What was trained |
|---|---|---|---|
| **Original** | `nav_policy.onnx` (7.1 MB) | `original_policy:=true` | Upstream SRU weights, unchanged |
| **R65** | `nav_policy_r65.onnx` (21.6 MB) | `SRU_GO2_POLICY=r65` | Original kept inside, plus a network that conditionally corrects its actions |
| **Recovery** | `nav_policy_recovery.onnx` (7.7 MB) | `SRU_GO2_POLICY=recovery` | All three actor layers and a new depth branch. Encoder and memory stay frozen |
| **Landing** | `nav_policy_landing.onnx` (7.7 MB) | `SRU_GO2_POLICY=landing` | Same network as Recovery, trained further in Isaac Sim with the locomotion policy in the loop |
| **Landing v2** | `nav_policy_landing_v2.onnx` (7.7 MB) | `SRU_GO2_POLICY=landing_v2` | Same network, continued from Recovery on 19 sets of random scenes. The memory is fine-tuned too |
| **Landing v3** | `nav_policy_landing_v3.onnx` (7.7 MB) | `SRU_GO2_POLICY=landing_v3` | Same network, continued from Landing v2 at 1.5 m/s with long runs, walking down stairs and moving obstacles |
| **Landing v4** | `nav_policy_landing_v4.onnx` (7.7 MB) | `SRU_GO2_POLICY=landing_v4` | Equal-weight average of Landing v3 and one more round on narrow stairs in small rooms. 1.5 m/s |
| **Go2 Scratch v1** (default) | `nav_policy_go2_scratch_v1.onnx` (7.1 MB) with `vae_encoder_go2_scratch_v1.onnx` (21 MB) | nothing to set | Trained from scratch on Odin1 depth images and the measured Go2 response. Own depth encoder, no command gains, no ceiling replacement. 1.5 m/s. Code in `Train/go2_scratch/` |

| Policy | Good at | Weak at |
|---|---|---|
| **Original** | Climbs clear stairs. Leaves about half of the dead ends | Hits most obstacles. Often arrives turned about 30° away from the straight course |
| **R65** | Straightest walking. Climbs all clear stairs. No contact on blocked landings | Poor avoidance of low boxes. Waits below the stairs when the landing is blocked. About 3× the inference time |
| **Recovery** | Reliable avoidance on flat ground. Fair recovery after contact | Stays in dead ends or touches their walls. Rarely passes an obstacle on a landing |
| **Landing** | Backs out of dead ends and detours. Recovers after contact. Passes most obstacles on landings | Stops in front of long walls and in cluttered layouts. Still touches some landing obstacles (8/60) |
| **Landing v2** | Best choice at 0.8 m/s. Climbs narrow stairs and ramps (32/32) | Reverses back and forth in narrow corridors with a turn. Stands still when 20–40% of the depth image is missing in blocks |
| **Landing v3** | Fastest and fewest contacts. Brakes before obstacles and the goal | Often walks around stairs and ramps 1.0–1.35 m wide with open sides and stops beside them (20/32 passed). People who cross in front at full speed. Large holes in the depth image |
| **Landing v4** | Landing v3 plus narrow stairs and ramps: 30/32 straight on, 25/32 when it starts beside the platform, no contact or fall | Corridor junctions (12/16, Landing v3 16/16) and zigzag corridors (8/16, Landing v3 10/16). About 20% slower than Landing v3 on an indoor patrol. Crossing people and depth holes as Landing v3 |
| **Go2 Scratch v1** | Best on held-out scenes: narrow stairs 64/64 (v4 55), other scenes 819/880 (v4 795). Large holes in the depth image 15/16 (v4 0/16). Never idles on open floor in replayed robot recordings (v4 16% of frames) | Keeps moving on a landing with no way through (stops in 13/26, v4 24/26). Stays still after 6 of 40 contacts. Not yet walked on the robot |

**Which one to use.** Go2 Scratch v1 is the default. Switch to Landing v4 for routes
with platforms that may be blocked.
Switch to Landing v2 to walk at 0.8 m/s. Do not lower the speed limit of
Landing v3 instead: at 0.8 m/s it solved only 352/508 scenes. Use R65 or Original for comparison and rollback. None of the learned policies
crouches. Low boxes are passed by walking around them. People who approach from
the side are outside the camera view and are usually touched. **Walking on
hardware is unverified for Recovery, Landing, Landing v2, Landing v3, Landing v4 and Go2 Scratch v1.**

All weights except Original and Go2 Scratch v1 apply a capped 1.10× forward gain and a 0.85× yaw
gain. `original_policy:=true` also restores the original gains. The
[training pipeline](Train/go2_actor/README.md) describes all training stages.
The [Landing v3 design notes](Train/go2_actor/DESIGN_LANDING_V3.md) (in Chinese)
explain how the 1.5 m/s policy was trained, and the
[Landing v4 design notes](Train/go2_actor/DESIGN_LANDING_V4.md) (in Chinese)
how narrow stairs were added.
The forward limit is `policy_scale` (0.80 m/s) in `Deployment/config/sru_nav.yaml`.
`policy_max_vx` in the same file raises it to 1.5 m/s for Landing v3, Landing v4 and Go2 Scratch v1 only.

#### Landing v3 at 1.5 m/s in Isaac Sim

[![Go2 replay of Original, Recovery and Landing v3](./Img/go2_policy_landing_v3.gif)](./Img/go2_policy_landing_v3.mp4?raw=true)

[Download the 18-scene comparison (MP4)](./Img/go2_policy_landing_v3.mp4?raw=true)

The video replays recorded joint motion at 1.5× speed. It shows the first scene
of every listed type, not a selection of good runs.

These scenes were new to all policies and were run once, after the Landing v3
weights were fixed. Landing v3 ran at 1.5 m/s, all others at 0.8 m/s.

| Final test, scenes solved | Original | R65 | Recovery | Landing | Landing v2 | Landing v3 |
|---|---:|---:|---:|---:|---:|---:|
| In distribution, 16 scene types | 260/508 | 271/508 | 268/508 | 355/508 | 396/508 | **462/508** |
| High speed, 8 types not used in training | 109/128 | 111/128 | 93/128 | 100/128 | 117/128 | **126/128** |
| Out of distribution, 15 scene types | 141/240 | 126/240 | 141/240 | 158/240 | 183/240 | **193/240** |
| Contacts, all three tests | 337 | 233 | 288 | 181 | 133 | **51** |
| Falls, all three tests | 4 | 10 | 6 | 4 | 4 | **1** |
| Mean speed, high-speed test (m/s) | 0.74 | 0.74 | 0.51 | 0.58 | 0.69 | **0.95** |

Contacts exclude the 40 scenes that start with a forced contact.

| Selected scene types | Original | R65 | Recovery | Landing | Landing v2 | Landing v3 |
|---|---:|---:|---:|---:|---:|---:|
| Random obstacles | 21/60 | 19/60 | 19/60 | 27/60 | 38/60 | **51/60** |
| Long halls | 53/80 | 49/80 | 41/80 | 44/80 | 61/80 | **77/80** |
| Walking down stairs | 31/40 | 28/40 | 18/40 | 26/40 | 31/40 | **36/40** |
| Corridor junction | 5/16 | 5/16 | 10/16 | 12/16 | 6/16 | **13/16** |
| Two moving people | 7/16 | 6/16 | 2/16 | 3/16 | 4/16 | **16/16** |
| Person crossing in front | 12/16 | 12/16 | **16/16** | **16/16** | **16/16** | 14/16 |
| Pocket of walls | 10/16 | 12/16 | 0/16 | 3/16 | **16/16** | 12/16 |
| Narrow stairs and ramps, 1.0–1.35 m | 15/16 | **16/16** | **16/16** | **16/16** | **16/16** | 5/16 |
| 20–40% of the depth image missing in blocks | **10/16** | 8/16 | 1/16 | 0/16 | 1/16 | 0/16 |

* An earlier set of 16 crossing scenes was harder: Landing v3 solved 6/16 there.
  Treat crossing people as unsolved at 1.5 m/s.
* An earlier version of these tests exposed the crossing weakness, and more
  moving-obstacle scenes were added to training. The test types are therefore
  not fully independent. The scenes themselves are new.
* The robot reaches about 1.48 m/s only on open stretches of several metres.
  Jetson latency is unchanged: median 5.18 ms, p95 5.31 ms.

#### Landing v4 on narrow stairs

[![Go2 replay of Original, Landing v3 and Landing v4](./Img/go2_policy_landing_v4.jpg)](./Img/go2_policy_landing_v4.mp4?raw=true)

[Download the 15-scene comparison (MP4)](./Img/go2_policy_landing_v4.mp4?raw=true)

The clip list was fixed before the results were read: the first scene of each
listed type.

Landing v3 walked around narrow stairs because all stairs in its training data
stood in halls whose walls were beyond the 8 m depth range, while boxes stood in
small rooms. With the walls moved out of range and nothing else changed it
climbed 18/18 instead of 7/18. Landing v4 adds stairs in small rooms and starts
beside the platform.

All scenes below were new to every policy and were run once, after the Landing v4
weights were fixed. Narrow stairs are 1.0–1.35 m wide, at least 0.3 m high, with
walls inside the depth range. The three earlier-ability tests are a third set
that no earlier round had used, so the numbers differ from the table above.
Landing v3 and Landing v4 ran at 1.5 m/s, Original and Landing v2 at 0.8 m/s.
The reference planner knows every obstacle and is used only in training.

| Final test, scenes solved | Original | Landing v2 | Landing v3 | Landing v4 | Reference planner |
|---|---:|---:|---:|---:|---:|
| Narrow stairs, straight on | 29/32 | 28/32 | 20/32 | **30/32** | 32/32 |
| Narrow stairs, start beside the platform | 4/32 | 0/32 | 7/32 | **25/32** | 32/32 |
| Contacts / falls on the 64 narrow-stair scenes | 4 / 3 | 3 / 3 | 6 / 0 | **0 / 0** | 0 / 0 |
| In distribution, 16 scene types | 282/512 | 420/512 | 474/512 | **476/512** | 500/512 |
| High speed, 8 types | 103/128 | **118/128** | **118/128** | **118/128** | 128/128 |
| Out of distribution, 15 scene types | 133/240 | 187/240 | **204/240** | 201/240 | 238/240 |
| Contacts, three earlier-ability tests | 333 | 116 | **51** | **51** | 1 |
| Falls, three earlier-ability tests | 6 | 3 | 2 | **1** | 0 |
| Corridor junction | 5/16 | 8/16 | **16/16** | 12/16 | 16/16 |
| Zigzag corridor | 2/16 | **10/16** | **10/16** | 8/16 | 16/16 |
| Moving people | 20/40 | 21/40 | 32/40 | **36/40** | 36/40 |

* Landing v4 missed two of its own acceptance limits: 55/64 on narrow stairs
  against a target of 58, and four scenes lost at corridor junctions against a
  limit of two per type. All other types stayed within the limit.
* Landing v4 is not a trained round. Three rounds each solved the narrow stairs
  (32/32 in selection) and each got worse in corridors with a right-angle turn
  and with oncoming people. The cause was not found. Averaging with Landing v3
  kept most of both.
* On a three-point patrol in the Go2 simulation Landing v4 reached all four
  goals within 0.18 m in 100 s. Landing v3 took 81.5 s.
* Jetson latency is unchanged: median 5.21 ms, p95 5.35 ms.

#### Earlier comparison at 0.6 m/s

[![Go2 replay of Original, Recovery and Landing v2 on a blocked landing, a pocket and a corridor junction](./Img/go2_policy_landing_v2.gif)](./Img/go2_policy_landing_v2.mp4?raw=true)

[Download the 16-scene comparison (MP4, 5 min, 6.2 MB)](./Img/go2_policy_landing_v2.mp4?raw=true)

The video replays recorded joint motion at 1.5× speed and marks each scene as
in or out of distribution. It shows the first scene of every listed type,
including types that Landing v2 fails. The number in each column header is the
result over all scenes of that type.

These scenes were run once, after the Landing v2 weights were fixed. A scene is
solved when the robot arrives without contact, or stops without contact when no
route exists. After a forced contact only arrival counts.

| Final test | Original | R65 | Recovery | Landing | Landing v2 |
|---|---:|---:|---:|---:|---:|
| In distribution, earlier scene types, new layouts | 100/220 | 115/220 | 127/220 | 212/220 | **215/220** |
| In distribution, new random clutter, rooms and platforms | 55/136 | 53/136 | 64/136 | 67/136 | **101/136** |
| Out of distribution, 15 new scene types | 111/240 | 89/240 | 140/240 | **168/240** | 167/240 |
| Out of distribution, first 16 scene types | 131/384 | 133/384 | 210/384 | 207/384 | **291/384** |

The first 16 types are not a strict out-of-distribution test for Landing v2.
Their earlier results guided the design of its training scenes, and new layouts
of these types were used to choose the weights. The random clutter row is new to
all policies except Landing v2. Landing v2 solves 74% of random clutter scenes
seen in training and 74% of unseen ones, so the test shows no overfitting to
individual layouts.

| Selected new scene types | Original | R65 | Recovery | Landing | Landing v2 |
|---|---:|---:|---:|---:|---:|
| Pocket of walls | 10/16 | 8/16 | 3/16 | 4/16 | **15/16** |
| Hanging shelf | 15/16 | 11/16 | 4/16 | 13/16 | **16/16** |
| Pillars on a landing | 10/16 | 0/16 | 11/16 | **16/16** | **16/16** |
| Corridor junction | 4/16 | 3/16 | 7/16 | **9/16** | 1/16 |
| Two moving people | 0/16 | 0/16 | **4/16** | 3/16 | 1/16 |
| 20–40% of the depth image missing in blocks | **5/16** | 4/16 | **5/16** | **5/16** | 0/16 |

The older matched tests below were viewed during development.

| Matched evaluation | Original | R65 | Recovery | Landing | Landing v2 |
|---|---:|---:|---:|---:|---:|
| Flat routes completed | 113/196 | 131/196 | 185/196 | **195/196** | 188/196 |
| Low boxes passed (flat subset) | 2/28 | 2/28 | 26/28 | **28/28** | **28/28** |
| Missing or delayed depth passed (flat subset) | 5/28 | 16/28 | 27/28 | **28/28** | 22/28 |
| Staggered panels passed (flat subset) | 10/28 | 9/28 | 20/28 | **27/28** | **27/28** |
| Open-ground absolute heading error | 32.65° | **0.62°** | 2.11° | 0.75° | 2.41° |
| Dead ends left, goal reached without contact | 14/28 | 4/28 | 0/28 | **28/28** | **28/28** |
| Dead ends with contact | 11/28 | 6/28 | 13/28 | **0/28** | **0/28** |
| Recovered after forced contact | 60/95 | 60/95 | 70/95 | **95/95** | **95/95** |
| Clear ascents completed | 93/96 | **96/96** | 93/96 | 95/96 | 95/96 |
| Blocked landings completed | 1/60 | 0/60 | 2/60 | **37/60** | 31/60 |
| Blocked landings with contact | 54/60 | **0/60** | 13/60 | 8/60 | 4/60 |
| Jetson latency median / p95 (ms) | 4.98 / 5.15 | 15.01 / 15.22 | 5.30 / 5.37 | 5.30 / 5.37 | 5.32 / 5.68 |

A separate set of 232 layouts was run once after the Landing weights were
fixed. R65 and Landing v2 are not listed there.

| Unseen layouts | Original | Recovery | Landing |
|---|---:|---:|---:|
| Passable landings completed without contact | 8/76 | 16/76 | **61/76** |
| All blocked landings with contact | 81/120 | 32/120 | **6/120** |
| Dead ends left without contact | 16/24 | 0/24 | **24/24** |

All networks used the same layouts and Go2 command gains. Completion requires
settling within 0.25 m at ≤0.10 m/s without a collision or posture failure.
Heading error is measured against the straight goal bearing. The contact test
counts 95 of 96 perturbations with matched first-contact times. R65 stayed
below the stairs on all 60 blocked landings.

**Earlier numbers changed.** Isaac Sim's `FixedCuboid` sets a 1 m torsional
contact patch, which almost stopped the robot from turning on steps. Ascent,
landing and contact results published here before were measured with that
error. For example, Original completed 64/96 clear ascents then and 93/96 now.
Flat-ground results were not affected.

Latency covers one warmed prediction including resizing a 640×480 depth frame,
VAE encoding, policy inference and output scaling. It excludes ROS and robot
response. Jetson AGX Orin used ONNX Runtime 1.17.3 on CPU, four threads,
batch one, 1,500 timed calls per network across five rotated rounds. Run
`PYTHONPATH=Deployment/src python Deployment/scripts/benchmark_policy.py`.

- **Deployment** — Run `roslaunch sru_nav_go2_ros1 sru_nav_go2.launch` after building this checkout. Add `sim:=true` for simulation with body-frame twist. Add `original_policy:=true` in either mode to use the unchanged `nav_policy.onnx` and original gains.
- **Training** — From `Train/`, run `bash scripts/train_go2_scratch.sh --original-policy` to use the original Go2 PPO configuration. The same flag works in `train.py`. Without it, Go2 PPO uses nominal scales [0.60, 0.27, 0.90] and the deployment gains. Scratch training starts with new weights and does not recreate the fine-tuning stages for recovery.

## 1. Introduction

**SRU × Odin** brings the ETH RSL **SRU** (*Spatially-Enhanced Recurrent Memory for
Long-Range Mapless Navigation via End-to-End Reinforcement Learning*) policy to a real
quadruped using a single **Odin1** spatial-memory sensor. The original work relies on a
**ZED-X** stereo camera for depth mapping and a **DLIO** LIO stack for high-precision
odometry tracking; this project collapses both of those subsystems into one compact sensor.

> **Highlight — one sensor replaces two subsystems.** The **Odin1 spatial memory
> module completely replaces BOTH the depth-mapping functionality of the original ZED
> camera AND the high-precision odometry tracking from the DLIO LIO stack** used in the
> upstream paper. Odin1 publishes a depth stream (`sensor_msgs/Image`, meters,
> ~10 Hz) together with a high-frequency odometry topic, so a single device covers both
> exteroception and state estimation.

> **Highlight — Code Generation.** You do not have to hand-write the deployment stack. A
> structured LLM prompt (`Prompt/PORTING_GUIDE.md`) lets an AI agent **automatically
> generate ready-to-use navigation deployment code for physical robots** — from ONNX I/O
> specification through the ROS node down to the launch scripts.

**Paper:** *Spatially-Enhanced Recurrent Memory for Long-Range Mapless Navigation via
End-to-End Reinforcement Learning* — DOI: <https://doi.org/10.1177/02783649251401926> ·
Project page: <https://michaelfyang.github.io/sru-project-website/>

### Related Work

- **[ManifoldTech Real2Sim Tutorial](https://github.com/ManifoldTechLtd/MT-Real2Sim-Tutorial)** — Transform the real world into a simulated environment using Q9000.
- **[Odin-Nav-Stack](https://github.com/ManifoldTechLtd/Odin-Nav-Stack)** — A full-stack navigation framework based on Odin, integrating end-to-end navigation (NeuPAN), classical navigation, modular navigation, VLM, YOLO object detection, and VLN (Vision-and-Language Navigation) into a unified system.

---

## 2. Key Features

- **End-to-end mapless navigation** — depth image + goal vector → velocity command
  (`/cmd_vel`), with no occupancy grid, no SLAM map, and no global planner.
- **Spatially-enhanced recurrent memory** — a VAE depth encoder feeds an LSTM-SRU actor
  (`rnn_hidden_size=512`, `num_layers=1`) that remembers where obstacles were.
- **One sensor, two subsystems replaced** — the Odin1 spatial memory module supplies BOTH
  the depth mapping that upstream took from the ZED-X camera AND the high-precision
  odometry that upstream took from the DLIO LIO stack.
- **Sensor-agnostic depth pipeline** — any depth image works; Odin1 is the
  reference sensor, ZED-X the upstream original.
- **Robot-agnostic output** — publishes a body-frame `geometry_msgs/Twist`; any robot with
  a `/cmd_vel` bridge can be driven.
- **ONNX Runtime inference** — no PyTorch at deployment time; single-file models, easy
  CPU/GPU EP switching, ready-made aarch64 wheels for Jetson.
- **Reproducible Docker training** — Isaac Sim 4.5.0 + IsaacLab v2.1.1 image, one-click
  training scripts, VRAM-aware environment scaling.
- **Prompt-driven deployment** — a physically tested ROS1 Noetic package plus a
  prompt-driven workflow to regenerate it from scratch.

---

## 3. System Architecture

```
   ┌──────────────────────────── TRAINING (Isaac Sim 4.5 / Docker) ────────────────────────────┐
   │                                                                                            │
   │   IsaacLab v2.1.1  +  sru-navigation-sim task  +  rsl_rl (ActorCriticSRU: VAE + LSTM-SRU)  │
   │   parallel envs ──► PPO/MDPO ──► checkpoints (outputs/logs/.../model_*.pt)                 │
   │                                                                                            │
   └───────────────────────────────────────────┬────────────────────────────────────────────┘
                                                │  scripts/export_onnx.py
                                                ▼
   ┌──────────────────────────────── POLICY EXPORT ────────────────────────────────┐
   │   model_best.pt  ──►  policy.onnx   (obs[1,2576] + h/c[1,1,512] → act[1,3])     │
   │   (deployment split: vae_encoder.onnx  +  nav_policy_landing_v2.onnx)                    │
   └───────────────────────────────────────────┬──────────────────────────────────┘
                                                │  copy into Deployment/models/
                                                ▼
   ┌──────────────────────── DEPLOYMENT (Go2 + Odin1 + ROS1 Noetic) ─────────────────────┐
   │                                                                                        │
   │   Odin1 driver ──► /odin1/depth_img_competetion (depth)                                │
   │                └─► /odin1/odometry_highfreq (odom)                                     │
   │                              │                                                         │
   │                              ▼                                                         │
   │   sru_nav_node:  depth ─► VAE encoder ─► latent ─┐                                     │
   │                  odom + goal + prev_action ──────┼─► LSTM-SRU actor ─► /cmd_vel        │
   │                  LSTM (h,c) held across frames ──┘        (Twist, body frame)          │
   │                              │                                                         │
   │                              ▼                                                         │
   │   cmd_vel bridge (unitree_legged_sdk) ──► sport-mode joint commands                    │
   └────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Repository Structure

```
SRU_GO2_ODIN1/
├── Prompt/
│   └── PORTING_GUIDE.md        # Source-of-truth prompt for LLM-based code generation
├── Deployment/                 # Tested, working ROS1 deployment package (reference)
│   ├── src/sru_nav_go2/        #   ONNX inference node + helpers (Odin1)
│   ├── config/sru_nav.yaml     #   The ONLY file users normally edit
│   ├── launch/sru_nav_go2.launch
│   ├── scripts/                #   setup_conda_env.sh, launch_sru_nav.sh, verify_port.sh
│   ├── models/                 #   vae_encoder.onnx + five Go2 policies (Landing v2 is the default)
│   └── docs/                   #   DEPLOY_GO2_NX.md, PORTING_GUIDE(_EN).md
├── Train/                      # Isaac Sim 4.5 Docker training environment
│   ├── Dockerfile              #   Base: nvcr.io/nvidia/isaac-sim:4.5.0
│   ├── docker-compose.yml      #   shm_size 16gb, NVIDIA runtime, cache volumes
│   ├── scripts/                #   train_go2_scratch.sh, export_onnx.py
│   ├── mount/                  #   IsaacLab / rsl_rl / sru-navigation-sim (live-mounted)
│   └── outputs/logs/           #   Checkpoints + TensorBoard logs
└── referee_readme/             # Style/structure reference READMEs
```

The three top-level directories map to the three phases of the project:

| Directory      | Role                                                                 |
| -------------- | ------------------------------------------------------------------- |
| `Prompt/`      | The porting prompt — regenerate the deployment package from scratch |
| `Deployment/`  | Physically validated deployment code, a practical debugging reference |
| `Train/`       | Reproducible Docker environment to (re)train the policy             |

---

## 5. Prompt-Based Code Generation & Deployment

`Prompt/PORTING_GUIDE.md` is a **three-in-one document**: a porting decision log, an
AI-agent replication prompt, and an automated acceptance script. Its purpose is to let an
LLM agent (Cascade, Claude Code, Cursor, etc.) **regenerate the entire `sru_nav_go2_ros1`
deployment package** starting only from the SRU paper and the five upstream repositories.

### 5.1 The Prompt

Modern LLMs cannot reliably one-shot ~1500 lines of ROS porting code, so
`Prompt/PORTING_GUIDE.md` cuts the task into a **6-step phased workflow**: reconnaissance,
IO specification, catkin skeleton, node logic, deploy scripts, and docs & verify. Each step
ends with grep-able validation points, so any diverging step is rolled back and retried
before moving on. The prompt is plain Markdown and works with any LLM coding agent.

### 5.2 `Deployment/` as a practical reference

The `Deployment/` package is **not generated on the fly** — it is the physically tested,
real-hardware-validated code. Think of it as a highly practical reference rather than a
strict rulebook: if you hit problems while replicating the code through the prompt workflow,
diff your generated package against `Deployment/` to debug and troubleshoot the divergence.

```bash
diff -r --exclude=__pycache__ --exclude=.git \
     ./generated_sru_nav_go2_ros1/ \
     ./Deployment/
```

> **Tip:** Structure should be broadly similar; comments and literal ordering may differ.
> When something misbehaves, focus your comparison on the critical parameters
> (`policy_scale`, control frequency, topic names, ONNX tensor shapes) — those are the ones
> that must match for correct behavior.

> The quality of code generated via the prompt workflow may vary depending on
> the capability of the LLM used. In some cases, the generated code may require further
> iteration and refinement with the LLM to achieve full functionality. Always validate
> against the `Deployment/` reference and run the acceptance checks before deploying to
> real hardware.

---

## 6. Training Guide

This is the core focus of the repository. Training is fully containerized around
**Isaac Sim 4.5.0 + IsaacLab v2.1.1** and the `sru-navigation-sim` task extension.

### 6.1 Adaptation Notes

**Sensor adaptation — ZED-X + DLIO → Odin1.**
The policy consumes a normalized single-channel depth image encoded by a VAE into a
`64×5×8` latent (2560 features). Upstream produced depth from a ZED-X stereo stream and
odometry from a DLIO LIO stack; here a single Odin1 sensor supplies both. The node ingests
Odin1's depth image, applies `nan_to_num`, clips to `[0.25, 10.0] m`, and
resizes to the training resolution `(40, 64)` before encoding — the network sees the same
tensor regardless of the physical sensor.

**Robot kinematics — B2W → Unitree Go2.**
The upstream B2W is a wheeled-legged platform; the target here is the Unitree Go2. Because the
policy only emits a body-frame velocity command, the kinematic difference is absorbed by
the actuator bridge and by a conservative action scale. The deployment `policy_scale`
defaults to `[0.6, 0.3, 0.6]` (vs. the training `[1.5, 1.0, 1.0]`), leaving safety margin;
training randomized the action scale by `Uniform(0.6, 1.2)`, so the network is robust to
runtime rescaling.

### 6.2 Quick Start — Docker Training

#### Step 1 — Docker setup, NGC login, and build

```bash
# NVIDIA NGC login is required to pull the Isaac Sim base image.
docker login nvcr.io
#   Username: $oauthtoken
#   Password: <YOUR_NGC_API_KEY>

cd Train/
cp .env.example .env          # optional: add WANDB_API_KEY
docker compose build          # first build > 20 min (network dependent)
```

The build pulls `nvcr.io/nvidia/isaac-sim:4.5.0`, installs IsaacLab `v2.1.1`, replaces the
bundled `rsl_rl` with the SRU-enhanced fork (`ActorCriticSRU` + MDPO/PPO), and installs the
`sru-navigation-sim` task extension.

> **Warning — Shared memory is mandatory:** Isaac Sim's OmniGraph pipeline crashes (often as
> a silent segfault) if the container's shared memory is too small. Always run with at least
> **`--shm-size=4gb`** for `docker run`, or **`shm_size: '4gb'`** under the service in
> `docker-compose.yml`. This repository's `docker-compose.yml` and `train_go2_scratch.sh`
> already set `16gb` — do **not** lower this below `4gb`.

#### Step 2 — Launch the container and verify

```bash
docker compose up -d
docker compose exec sru-nav bash          # working dir: /workspace/IsaacLab

# Inside the container: confirm the task extension + registered tasks
./isaaclab.sh -p -m pip show isaaclab_nav_task
./isaaclab.sh -p source/isaaclab_nav_task/scripts/train.py --help
```

You should see task IDs such as `Isaac-Nav-PPO-Go2-Dev-v0` and `Isaac-Nav-PPO-Go2-v0`.

#### Step 3 — One-click training with environment variables

From the host, `scripts/train_go2_scratch.sh` launches a cold-start training run inside a
disposable container (headless, 24 envs, 1000 iterations, `Isaac-Nav-PPO-Go2-Dev-v0` by
default). All knobs are overridable via environment variables:

```bash
# Default: 24 envs, 1000 iter, headless (safe on a 12 GB card)
./scripts/train_go2_scratch.sh

# Scale the parallel environment count to your GPU
NUM_ENVS=64 MAX_ITER=2000 ./scripts/train_go2_scratch.sh

# GUI debugging with a handful of envs
GUI=1 NUM_ENVS=4 MAX_ITER=200 ./scripts/train_go2_scratch.sh

# Pin a specific GPU and run the full PPO task
GPU=0 TASK=Isaac-Nav-PPO-Go2-v0 RUN_NAME=scratch_full ./scripts/train_go2_scratch.sh
```

> **VRAM Hardware Scaling Table** — pick `NUM_ENVS` to match your GPU:

| GPU                 | VRAM  | Recommended `NUM_ENVS` |
| ------------------- | ----- | ---------------------- |
| RTX 4090            | 24 GB | 64–128                 |
| RTX 4070 / 5070     | 12 GB | 24 (default)           |
| 8 GB Laptop GPU     | 8 GB  | 8–12                   |

> **Note:** On a 12 GB card, `GUI=1` combined with a large `NUM_ENVS` will OOM — keep GUI
> runs to ≤ 4 envs and use `--headless` (the default) for real training.

Outputs land in `outputs/logs/rsl_rl/<experiment>/<timestamp>_<RUN_NAME>/` on the host
(bind-mounted into the container).

#### Step 4 — Monitor and export

**Monitor** live metrics with TensorBoard:

```bash
# TensorBoard (inside container)
docker compose exec sru-nav \
    ./isaaclab.sh -p -m tensorboard.main --logdir logs --bind_all
#   then open http://<host>:6006
```

**Export** the trained checkpoint to ONNX. The exporter reconstructs `ActorCriticSRU` from
the checkpoint weight shapes (no Isaac Sim needed) and writes `policy.onnx`:

```bash
python scripts/export_onnx.py \
    --checkpoint outputs/logs/scratch_reward_fix_v1/model_best.pt \
    --output-dir mount/
```

Useful flags (from `scripts/export_onnx.py`):

| Flag           | Default        | Description                              |
| -------------- | -------------- | ---------------------------------------- |
| `--checkpoint` | *(required)*   | Path to the `.pt` checkpoint             |
| `--output-dir` | `<ckpt>/export`| Output directory                         |
| `--filename`   | `policy.onnx`  | Output filename                          |
| `--jit`        | off            | Also export a TorchScript `policy.pt`    |
| `--verbose`    | off            | Print inferred config + architecture     |

Keep new exports separate from the bundled weights. Check the I/O contract below before deployment. The ROS node applies `tanh` to raw actions.

---

## 7. ONNX I/O Contract

The training-side export (`export_onnx.py`) produces a **single combined actor** ONNX that
already ingests the fused observation vector:

| Model         | Tensor    | Shape             | Notes                                  |
| ------------- | --------- | ----------------- | -------------------------------------- |
| `policy.onnx` | `obs`     | `(1, 2576)`       | 16 proprio + 2560 image latent (64×5×8)|
| (input)       | `h_in`    | `(1, 1, 512)`     | LSTM hidden; zeros at episode start    |
| (input)       | `c_in`    | `(1, 1, 512)`     | LSTM cell; zeros at episode start      |
| `policy.onnx` | `actions` | `(1, 3)`          | `tanh` output in `(-1, 1)`             |
| (output)      | `h_out`   | `(1, 1, 512)`     | updated hidden state                   |
| (output)      | `c_out`   | `(1, 1, 512)`     | updated cell state                     |

The **deployment** package splits inference into two ONNX files so the depth encoder and the
recurrent actor can be validated independently:

| Model              | Inputs                                   | Outputs                            |
| ------------------ | ---------------------------------------- | ---------------------------------- |
| `vae_encoder.onnx` | `input` `(B, 1, 40, 64)`                 | `mu` `(B, 64, 5, 8)`               |
| any `nav_policy*.onnx` | `obs` `(B, 2576)`, `h` `(1, B, 512)`, `c` `(1, B, 512)` | `actions` `(B, 3)`, `h_new`, `c_new` |

> **Note:** The node discovers tensor names via `session.get_inputs()[i].name` **and**
> asserts them against this contract at startup — a shape mismatch raises immediately rather
> than silently producing garbage commands. Final velocity =
> `tanh_output × policy_scale`, with `policy_scale = [0.6, 0.3, 0.6]` → `[vx, vy, ωz]`.

---

## 8. Real-Hardware Deployment

### 8.1 Hardware & Software Requirements

| Component        | Requirement                                                          |
| ---------------- | -------------------------------------------------------------------- |
| Robot            | Unitree Go2 (or any `/cmd_vel` consumer quadruped)                  |
| Depth sensor     | Odin1 (depth ~10 Hz + high-freq odometry); see launch file for physical mounting offsets |
| Compute          | Jetson Orin NX (aarch64) or any Linux x86_64                         |
| OS               | Ubuntu 20.04 (native ROS Noetic) or `osrf/ros:noetic-desktop` docker |
| Middleware       | ROS1 Noetic                                                          |
| Python env       | conda `sru_go2`, Python **3.8** (bound to Noetic ABI — do not change)|
| Inference        | `onnxruntime` (CPU) or `onnxruntime-gpu` (JetPack-matched wheel)     |
| Operator input   | Unitree remote control                                               |

### 8.2 ROS1 Interface

| Topic                          | Type                       | Direction | Description                          |
| ------------------------------ | -------------------------- | --------- | ------------------------------------ |
| `/odin1/depth_img_competetion` | `sensor_msgs/Image`        | in        | dense float32 depth, meters, ~10 Hz  |
| `/odin1/odometry_highfreq`     | `nav_msgs/Odometry`        | in        | odom frame, ~400 Hz (IMU rate)       |
| `/goal_pose`                   | `geometry_msgs/PoseStamped`| in / out  | goal; `frame_id` must equal odom frame|
| `/cmd_vel`                     | `geometry_msgs/Twist`      | out       | body-frame velocity command          |

> **Note:** `/goal_pose.header.frame_id` **must** match the odom `frame_id` (default
> `odom`); otherwise the node rejects the goal to prevent body-frame coordinates being
> published as odom-frame goals.

### 8.3 Build & Environment Setup

Because conda and system ROS coexist, the launch wrapper handles several ABI hazards
automatically (notably the conda/system `libffi` mismatch that otherwise triggers
`libp11-kit.so.0: undefined symbol: ffi_type_pointer`). You do not need to configure
anything by hand — `launch_sru_nav.sh` takes care of it.

One-time setup then build inside the conda env at the workspace root:

```bash
# 1) Create the conda env (installs onnxruntime, opencv, netifaces, defusedxml, ...)
bash scripts/setup_conda_env.sh
bash scripts/setup_conda_env.sh --check       # ROS dist-packages may [FAIL] outside a container

# 2) Build in the ACTIVATED conda env, at the workspace root
conda activate sru_go2
cd $CATKIN_WS                                  # folder containing src/
catkin_make -DPYTHON_EXECUTABLE=$(which python)

# 3) Self-check
cd $CATKIN_WS/src/sru_nav_go2_ros1
bash scripts/verify_port.sh                    # all PASS when ONNX present
```

### 8.4 Three-Terminal Launch

The first process to start brings up `roscore`.

**Terminal 1 — Odin1 driver**

```bash
conda activate neupan
roslaunch odin_ros_driver odin1_ros1.launch
#   Ensure config/control_command.yaml has  senddepth: 1  and  sendodom: 1
```

**Terminal 2 — `/cmd_vel` actuator bridge**

```bash
conda activate sru_go2
cd $CATKIN_WS && source devel/setup.bash
rosrun unitree_control unitree_vel_controller __name:=vel_to_sdk
```

**Terminal 3 — SRU navigation node**

```bash
cd $CATKIN_WS/src/sru_nav_go2_ros1
bash scripts/launch_sru_nav.sh
```

The node does not handle a joystick. Joystick teleop (release-to-stop deadman) lives in the
robohike repo's `go2_joy_teleop` package (quadruped_workbench/go2_software/ros1/go2_joy_teleop).

Send a goal (in the odom frame) and watch `/cmd_vel`:

```bash
rostopic pub -1 /goal_pose geometry_msgs/PoseStamped \
  '{header: {frame_id: "odom"}, pose: {position: {x: 1.0, y: 0.0, z: 0.0}, orientation: {w: 1.0}}}'
rostopic echo /cmd_vel     # expect a non-zero Twist stream
```

### 8.5 Configuration Notes

Edit `Deployment/config/sru_nav.yaml` — the only file you normally touch:

| Parameter           | Default              | Meaning                                             |
| ------------------- | -------------------- | --------------------------------------------------- |
| `depth_topic`       | `/odin1/depth_img_competetion` | depth image (meters)                      |
| `odom_topic`        | `/odin1/odometry_highfreq`     | world-frame odometry                      |
| `cmd_vel_topic`     | `/cmd_vel`           | output body-frame velocity                          |
| `control_frequency` | `5.0`                | Hz — keep aligned with training                     |
| `policy_scale`      | `[0.6, 0.3, 0.6]`    | `[vx_max, vy_max, ωz_max]`; raise gradually         |
| `min_depth`/`max_depth` | `0.25` / `10.0`  | depth clip range (meters)                           |
| `use_sim`           | `false`              | `true` = odom twist already in base frame           |

### 8.6 Camera Mounting

Camera mounting is set in the launch file, which publishes a static TF
`base_link → odin1_base_link` (adjust to the real measured mount). Offsets are xyz in
meters (forward, left, up) and rpy in radians; defaults are `odin1_x=0.258`, `odin1_y=0.0`,
`odin1_z=0.154`, `odin1_roll=0.0`, `odin1_pitch=0.0` (0° downward), `odin1_yaw=0.0`:

```bash
roslaunch sru_nav_go2 sru_nav_go2.launch odin1_x:=0.28 odin1_z:=0.154 odin1_pitch:=0.0
```

---

## 9. Troubleshooting / Common Pitfalls

| # | Problem | Solution |
| - | ------- | -------- |
| 1 | **`/cmd_vel` is all zeros.** Node logs "ready" but the robot never moves. | No goal received, or the goal was rejected: check that a goal is published on `goal_topic` and its `frame_id` equals the odom frame. (This node no longer handles a joystick; see `go2_joy_teleop` in the robohike repo.) |
| 2 | **`ModuleNotFoundError: netifaces` / crash on first subscriber.** Node reaches "ready" then dies the moment a topic connects. | `netifaces` / `defusedxml` are missing in the conda env. `pip install netifaces defusedxml` (already built into `setup_conda_env.sh`). |
| 3 | **`libp11-kit.so.0: undefined symbol: ffi_type_pointer`.** | Conda's libffi clashes with system `cv_bridge`. Launch via `launch_sru_nav.sh` — the launch script handles this automatically. |
| 4 | **Node shebang points to `/usr/bin/python3`; ONNX import fails.** | `catkin_make` was run outside the conda env. `conda activate sru_go2 && cd $CATKIN_WS && catkin_make clean && catkin_make -DPYTHON_EXECUTABLE=$(which python)`. |
| 5 | **`zsh` terminal: `setup.zsh: line 7: cd: -q: invalid option`, script dies silently.** | `ZSH_VERSION` leaks into the bash subprocess. `launch_sru_nav.sh` fixes this by exporting `CATKIN_SHELL=bash` and unsetting `ZSH_VERSION`/`ZSH_NAME` before sourcing. |

> **Note (bonus):** Isaac Sim training crashes with an OmniGraph shared-memory error →
> increase `shm_size` (≥ 4 GB, repo default 16 GB). Jetson pip TLS handshake failures →
> the RTC drained; run `sudo ntpdate -u ntp.aliyun.com && sudo hwclock --systohc`.

---

## 10. Citation

If you use this work, please cite the SRU paper:

```bibtex
@article{yang2025sru,
  author = {Yang, Fan and Frivik, Per and Hoeller, David and Wang, Chen and Cadena, Cesar and Hutter, Marco},
  title = {Spatially-enhanced recurrent memory for long-range mapless navigation via end-to-end reinforcement learning},
  journal = {The International Journal of Robotics Research},
  year = {2025},
  doi = {10.1177/02783649251401926},
  url = {https://doi.org/10.1177/02783649251401926}
}
```

Paper: <https://doi.org/10.1177/02783649251401926> ·
Project page: <https://michaelfyang.github.io/sru-project-website/>

---

## 11. Acknowledgments

This project builds upon: <https://github.com/sallu-786/Go2_Isaac_ros2>

---

## 12. License

- **Algorithm & training code** — copyright of the original SRU author team (ETH RSL);
  follows their upstream LICENSE. Files containing upstream-derived code retain their
  original headers.
- **This deployment port** (`Deployment/`) — released under an **MIT-style** license.
- **Upstream sources:** `sru-navigation-learning`, `sru-navigation-sim`,
  `sru-robot-deployment`, `sru-pytorch-spatial-learning`, `sru-depth-pretraining`
  (see <https://michaelfyang.github.io/sru-project-website/>).
- **Simulation stack:** NVIDIA Isaac Sim 4.5.0 + IsaacLab v2.1.1.
- **Odin1 driver:** <https://github.com/manifoldsdk/odin_ros_driver>.

Issues and PRs — especially one-click support for additional robots or cameras — are welcome.
