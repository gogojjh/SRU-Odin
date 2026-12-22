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

## Validation limits

Isaac Sim evaluation used new layouts with the standard command scaling.
Relative to mixrev24, low obstacle passes increased from 12/28 to 26/28.
For forced contacts, 69/95 recovered against 56/95. Both policies had 28
routes with repeated contact. On obstructed landings only 3/60 completed,
with 11 contacts against 5 for mixrev24. Real walking remains unverified.
