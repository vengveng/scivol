#pragma once

#include <cstddef>

namespace scivolapi::detail {

// Sorts the first count breakpoints and drops repeats; returns the new count.
// Insertion sort: a handful of points, and no introsort paths for GCC's
// bounds analysis to misread on a short std::array.
inline std::size_t sort_unique(double* points, std::size_t count) noexcept
{
    for (std::size_t i = 1; i < count; ++i) {
        const double x = points[i];
        std::size_t j = i;
        for (; j > 0 && x < points[j - 1]; --j) points[j] = points[j - 1];
        points[j] = x;
    }
    std::size_t kept = 0;
    for (std::size_t i = 0; i < count; ++i)
        if (kept == 0 || points[i] != points[kept - 1]) points[kept++] = points[i];
    return kept;
}

}  // namespace scivolapi::detail
