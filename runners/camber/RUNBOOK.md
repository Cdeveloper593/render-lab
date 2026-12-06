# Camber runbook — Blender on a Camber web node

Verified 2026-12-06 on the Student plan (GitHub Honor Roll): includes GPU
usage, single L4. The CLI/API refuses job creation on this plan
(error 1005) — everything goes through the WEB APP.

## Start the GPU

1. Sign in at app.cambercloud.com (Log in with GitHub).
2. Left sidebar, bottom **Node** panel → resource dropdown → **GPU Xsmall**
   (8 CPU, 32 GB RAM, 1× L4 — the only GPU size on Student; GPU Medium is Pro).
3. Press **START**. ~3 minutes: Starting… → Connecting → **Connected**.
4. Remember to **STOP** the node when done — a connected node may burn the
   Student GPU-hour allowance even idle.

## Run a build (via Nova chat in a project notebook)

Ask Nova to run shell steps on the node, one stage at a time:

```bash
git clone https://github.com/Cdeveloper593/render-lab
# or the project repo, if the builder hasn't moved here yet
curl -LO https://download.blender.org/release/Blender5.2/blender-5.2.4-linux-x64.tar.xz
tar -xf blender-5.2.4-linux-x64.tar.xz
```

Apply the GPU patch from `gpu/cycles_gpu_patch.py` to a COPY of the builder
(string patch), or pass the live `force_gpu` via `--python-expr` before
`--python <builder>`. Then:

```bash
ALSOFT_DRIVERS=null ./blender-5.2.4-linux-x64/blender -b -noaudio --python <builder>
```

## Proof of GPU (mandatory)

While the render/bake runs, sample in parallel:

```bash
nvidia-smi dmon -s pucvmet -d 1   # or plain nvidia-smi every few seconds
```

Expect utilization > 0% and VRAM well above 0 MiB (idle baseline is
0 MiB / 0% / ~12 W). Blender's log should also print the GPU device line
from the patch: `[render-lab] Cycles device set to GPU`.

If the GPU stays at 0% while Blender works — STOP. It's a CPU render.
Fix the device setup; don't let it finish "successfully".

## Get outputs out

Save outputs into the project/stash from the notebook so they persist,
and note exact paths + sizes in the run report. (CLI `camber stash cp`
can pull from stash when the API key is available.)
