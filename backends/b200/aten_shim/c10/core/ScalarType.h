#pragma once

#include <cstddef>
#include <cstdint>

namespace c10 {

enum class ScalarType : int8_t {
    Byte = 0,
    Char = 1,
    Short = 2,
    Int = 3,
    Long = 4,
    Half = 5,
    Float = 6,
    Double = 7,
    Bool = 11,
    BFloat16 = 15,
    Float8_e5m2 = 23,
    Float8_e4m3fn = 24,
    Float4_e2m1fn_x2 = 45,
    UInt32 = 46,
    Undefined = -1
};

inline size_t elementSize(ScalarType st) {
    switch (st) {
        case ScalarType::Byte:
        case ScalarType::Char:
        case ScalarType::Bool:
        case ScalarType::Float8_e5m2:
        case ScalarType::Float8_e4m3fn:
        case ScalarType::Float4_e2m1fn_x2:
            return 1;
        case ScalarType::Short:
        case ScalarType::Half:
        case ScalarType::BFloat16:
            return 2;
        case ScalarType::Int:
        case ScalarType::Float:
        case ScalarType::UInt32:
            return 4;
        case ScalarType::Long:
        case ScalarType::Double:
            return 8;
        default:
            return 1;
    }
}

inline const char* toString(ScalarType st) {
    switch (st) {
        case ScalarType::Byte: return "Byte";
        case ScalarType::Char: return "Char";
        case ScalarType::Short: return "Short";
        case ScalarType::Int: return "Int";
        case ScalarType::Long: return "Long";
        case ScalarType::Half: return "Half";
        case ScalarType::Float: return "Float";
        case ScalarType::Double: return "Double";
        case ScalarType::Bool: return "Bool";
        case ScalarType::BFloat16: return "BFloat16";
        case ScalarType::Float8_e5m2: return "Float8_e5m2";
        case ScalarType::Float8_e4m3fn: return "Float8_e4m3fn";
        case ScalarType::Float4_e2m1fn_x2: return "Float4_e2m1fn_x2";
        case ScalarType::UInt32: return "UInt32";
        default: return "Undefined";
    }
}

}  // namespace c10

namespace at {
using c10::ScalarType;
using c10::elementSize;
using c10::toString;
}  // namespace at
