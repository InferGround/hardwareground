# vendor/DeepJIT (the DeepGEMM pin)

- Upstream: https://github.com/deepseek-ai/DeepJIT, commit `2efdab421e1cfb17fe8bc20e11ca72aa6d0e6c43`
  (see `PIN`).
- Source: DeepGEMM's `third-party/deep_jit` submodule at DeepGEMM
  `1fc9c66975ee322d628b3288534ca0e9ce12a64d`.
- Contents: `include/`, `csrc/python_api.cpp` and `CMakeLists.txt`; the Python package and the
  tests were removed.
- Modification (one local patch): `include/deep_jit/utils/gil.hpp` gains a
  `D41F_NO_PYBIND` guard. With the macro defined (`ds41f-shim/build.rs` defines it), the header
  does not include `pybind11/pybind11.h` and `deep_jit::GilScopedRelease` is an empty class
  (without Python there is no GIL to release), so the vendor shim links without libpython.
  Without the macro the header is upstream's, byte for byte. No other file is changed.
- License: MIT, `LICENSE` as shipped upstream (Copyright (c) 2026 DeepSeek).
- Used by: the DeepGEMM build (it needs this pin's `lazy_cuMem*` driver wrappers).

There is a second, header-only copy of DeepJIT at a different commit in `../DeepJIT-deepep`
(DeepEP's own pin `cba802df`), used only by `ds41f-engram-abi`. Do not merge the two: four
headers differ.
