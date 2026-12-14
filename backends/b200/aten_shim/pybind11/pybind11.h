#pragma once

#include <string>
#include <utility>

static inline int Py_IsInitialized() { return 0; }

namespace pybind11 {

struct object {
    object() = default;
    template <typename T>
    object(const T&) {}
};

struct bytes {
    std::string data;
    bytes() = default;
    bytes(const char* p, size_t n) : data(p ? p : "", n) {}
    explicit bytes(std::string s) : data(std::move(s)) {}
    operator std::string() const { return data; }
};

struct arg {
    const char* name = nullptr;
    arg(const char* n = nullptr) : name(n) {}
    template <typename T>
    arg& operator=(const T&) { return *this; }
};

struct gil_scoped_release {
    gil_scoped_release() = default;
    ~gil_scoped_release() = default;
};

template <typename... Args>
struct init {};

struct module_ {
    template <typename Fn, typename... Extra>
    module_& def(const char*, Fn&&, Extra&&...) {
        return *this;
    }
    module_ def_submodule(const char*, const char* = nullptr) { return {}; }
    template <typename T>
    module_& attr(const char*, const T&) {
        return *this;
    }
};

template <typename T>
struct class_ {
    explicit class_(module_&, const char*) {}
    template <typename... Extra>
    class_& def(const char*, Extra&&...) {
        return *this;
    }
    template <typename Ctor, typename... Extra>
    class_& def(Ctor&&, Extra&&...) {
        return *this;
    }
    template <typename Fn, typename... Extra>
    class_& def_static(const char*, Fn&&, Extra&&...) {
        return *this;
    }
};

}  // namespace pybind11

namespace py = pybind11;
