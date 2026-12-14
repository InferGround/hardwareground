#pragma once

#include <optional>

#ifndef D41F_NO_PYBIND
#include <pybind11/pybind11.h>
#endif

#ifdef D41F_NO_PYBIND
namespace deep_jit {
// No GIL without Python: nothing to release.
class GilScopedRelease {
public:
    GilScopedRelease() = default;
    GilScopedRelease(const GilScopedRelease&) = delete;
    GilScopedRelease& operator=(const GilScopedRelease&) = delete;
    GilScopedRelease(GilScopedRelease&&) = delete;
    GilScopedRelease& operator=(GilScopedRelease&&) = delete;
};
}  // namespace deep_jit
#else
namespace deep_jit {

class GilScopedRelease {
public:
    std::optional<pybind11::gil_scoped_release> release;

    GilScopedRelease() {
        if (Py_IsInitialized() and PyGILState_Check())
            release.emplace();
    }

    GilScopedRelease(const GilScopedRelease&) = delete;
    GilScopedRelease& operator=(const GilScopedRelease&) = delete;
    GilScopedRelease(GilScopedRelease&&) = delete;
    GilScopedRelease& operator=(GilScopedRelease&&) = delete;
};

}  // namespace deep_jit
#endif  // D41F_NO_PYBIND
