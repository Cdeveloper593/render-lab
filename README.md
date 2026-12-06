# render-lab

One home for every Blender render pipeline — the builders, the GPU-forcing
patch, and the per-platform runners — so Kaggle, Camber, or any future node
all start from the same small clone instead of a whole website repo.

## The standing rules

1. **GPU or it didn't happen.** Every run applies `gpu/cycles_gpu_patch.py`
   (OptiX → CUDA, devices enabled, `cycles.device = "GPU"`) and captures
   `nvidia-smi` samples DURING the run. A render that leaves the GPU at
   0% / 0 MiB is a failed run, even if PNGs come out.
2. **Code and config only.** No `.blend`, `.glb`, or render PNGs in git
   (see `.gitignore`). Outputs live where they're produced (Kaggle outputs,
   Camber stash) and in the site repos that consume them.
3. **Project scripts stay pristine here.** Platform patches (GPU forcing,
   scope changes like "build flavours 4–6") live in the runner wrappers,
   never as silent edits to `projects/<name>/` sources.

## Layout

- `projects/lumara/` — LUMARA can builders, copied pristine from the site repo:
  - `build_assets.py` — renders the six can poster PNGs (1000×1400)
  - `build_models.py` — builds the 3D models (`.blend` + baked label + `.glb`);
    `main()` loops `PRODUCTS[:3]` by an old scope cut — wrappers patch the slice
- `gpu/cycles_gpu_patch.py` — the standard GPU-forcing patch (string + live variants)
- `runners/kaggle/` — proven Kaggle kernel folders (push with the Kaggle helper):
  - `lumara-shaders-c/` — the Dec 5 shader-upgrade poster re-render (succeeded)
  - `lumara-models-rest/` — flavours 4–6 model build (slice + GPU patches in the wrapper)
- `runners/camber/RUNBOOK.md` — how to run on a Camber web node (Student plan L4)

## Platforms at a glance

| Platform | GPU | Cost | Notes |
|---|---|---|---|
| Kaggle (`aksdfhkja4`) | 2× Tesla T4 | Free | Queue can stall for hours; max 2 GPU sessions; delete stuck kernels via the WEB UI (API cannot), then push fresh |
| Camber (Student plan) | 1× NVIDIA L4 23 GB | Free allowance (~5 GPU hrs/mo) | Web app only — CLI job create is blocked on this plan; GPU via the sidebar Node panel; work through Nova/notebooks |
