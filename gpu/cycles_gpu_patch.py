"""Force Cycles onto the GPU — the render-lab standard patch.

WHY THIS EXISTS: the stock LUMARA build scripts set `scene.cycles.device = "CPU"`.
A render node can then spend an hour producing PNGs while its GPU sits at 0%.
Every render-lab run MUST apply this patch (or the equivalent --python-expr
setup) and MUST capture nvidia-smi proof during the run.

WHAT IT DOES (same logic as the proven Kaggle wrapper patch):
replaces the line

    scene.cycles.device = "CPU"

with a block that tries OPTIX, then CUDA: sets compute_device_type, calls
get_devices(), enables every device, and sets scene.cycles.device = "GPU".
If GPU setup raises, it prints the error and falls back to CPU — loudly,
so a silent CPU render is impossible to miss in the log.

USAGE (string patch, as used by the Kaggle wrappers):

    from cycles_gpu_patch import patch_source
    src = patch_source(Path("build_models.py").read_text())

USAGE (live bpy, e.g. a --python-expr before the build script):

    from cycles_gpu_patch import force_gpu
    force_gpu(bpy.context.scene)
"""

GPU_BLOCK = '''\
    try:
        _prefs = bpy.context.preferences.addons["cycles"].preferences
        for _backend in ("OPTIX", "CUDA"):
            try:
                _prefs.compute_device_type = _backend
                _prefs.get_devices()
                for _dev in _prefs.devices:
                    _dev.use = True
                break
            except Exception:
                continue
        scene.cycles.device = "GPU"
        print("[render-lab] Cycles device set to GPU", flush=True)
    except Exception as _err:
        scene.cycles.device = "CPU"
        print(f"[render-lab] GPU setup failed ({_err}), falling back to CPU", flush=True)
'''

CPU_LINE = '    scene.cycles.device = "CPU"'


def patch_source(src: str) -> str:
    """Apply the GPU patch to a build script's source text."""
    assert CPU_LINE in src, "device line not found — script shape changed, patch by hand"
    return src.replace(CPU_LINE, GPU_BLOCK, 1)


def force_gpu(scene) -> None:
    """Live-bpy variant for --python-expr / interactive sessions."""
    import bpy

    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                for dev in prefs.devices:
                    dev.use = True
                break
            except Exception:
                continue
        scene.cycles.device = "GPU"
        print("[render-lab] Cycles device set to GPU", flush=True)
    except Exception as err:
        scene.cycles.device = "CPU"
        print(f"[render-lab] GPU setup failed ({err}), falling back to CPU", flush=True)
