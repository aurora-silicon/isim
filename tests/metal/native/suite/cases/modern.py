"""Modern Metal features: programmable blending, tile memory, indirect command buffers, tessellation, mesh and
object shaders, function pointers, ray tracing, sparse textures, 64-bit atomics, SIMD-group matrices, bfloat,
rasterization rate maps, vertex amplification, bindless resources and the Metal 4 API.

Every case has exact expected pixels or values. A case whose API has no wire op yet records the Metal calls that
belong there with Case.requires() and fails loudly at that point; every pipeline a case uses is also declared
with Case.apple() so apple_precheck.py compiles it with Apple's backend for each chip. The cases live in
cases/modern_*.py (MODERN_CASES); this module collects them."""
import importlib

CASES = []
for _m in ("modern_seed", "modern_render", "modern_compute", "modern_sparse", "modern_geometry", "modern_icb", "modern_rt", "modern_argbuf",
           "modern_residency", "modern_address", "modern_mtl4", "modern_mtl4_cost", "modern_tile",
           "modern_imageblock", "modern_mesh_cull", "modern_tensor", "modern_tensor_ops", "modern_metalfx",
           "modern_metalfx_fsr2", "modern_family", "modern_tile_dispatch"):
    try:
        _new = importlib.import_module(f"cases.{_m}").MODERN_CASES
    except ModuleNotFoundError as _e:
        if _e.name != f"cases.{_m}":
            raise
        continue
    # a later module replaces an earlier case of the same name (modern_icb carries the implemented ICB cases)
    _names = {f.__name__ for f in _new}
    CASES = [f for f in CASES if f.__name__ not in _names] + _new
