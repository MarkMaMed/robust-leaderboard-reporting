// Exact active-support verification for at most four rows and six metrics.
#include <algorithm>
#include <cassert>
#include <cstdint>

namespace {
using Wide = __int128_t;
using Int = std::int64_t;
constexpr int max_rows = 4;
constexpr int max_size = 5;

Wide determinant(const Int matrix[max_rows][max_rows], int size) {
    if (size == 0) return 1;
    Wide total = 0;
    for (int pivot = 0; pivot < size; ++pivot) {
        if (!matrix[0][pivot]) continue;
        Int minor[max_rows][max_rows];
        for (int i = 1; i < size; ++i) {
            for (int j = 0, k = 0; j < size; ++j) {
                if (j != pivot) minor[i - 1][k++] = matrix[i][j];
            }
        }
        const Wide sign = pivot % 2 ? -1 : 1;
        total += sign * matrix[0][pivot] * determinant(minor, size - 1);
    }
    return total;
}

void cofactor_vector(const Int rows[max_rows][max_size], int size, Wide vector[max_size]) {
    for (int pivot = 0; pivot < size; ++pivot) {
        Int minor[max_rows][max_rows];
        for (int i = 0; i < size - 1; ++i) {
            for (int j = 0, k = 0; j < size; ++j) {
                if (j != pivot) minor[i][k++] = rows[i][j];
            }
        }
        vector[pivot] = (pivot % 2 ? -1 : 1) * determinant(minor, size - 1);
    }
}

void accept(const Wide slacks[max_rows], int rows, int& missing, bool& weak) {
    if (std::any_of(slacks, slacks + rows, [](Wide x) { return x < 0; })) return;
    weak = true;
    for (int i = 0; i < rows; ++i) {
        if (slacks[i] > 0) missing &= ~(1 << i);
    }
}
}

// Return 0 for infeasible, 1 for weak-only, 2 when all indicated rows can
// be simultaneously strict. Every input coefficient is bounded by 10^7.
// The largest products in the cofactor and feasibility checks have five
// factors and at most 5! summands, which fit in signed 128-bit integers.
extern "C" int weight_feasibility(const Int* data, int columns, int rows, int missing) {
    assert(1 <= columns && columns <= 6 && 1 <= rows && rows <= max_rows);
    for (int i = 0; i < rows; ++i) {
        bool nonnegative = false;
        for (int j = 0; j < columns; ++j) {
            const auto x = data[i * columns + j];
            assert(-10000000 <= x && x <= 10000000);
            nonnegative |= x >= 0;
        }
        if (!nonnegative) return 0;
    }

    bool weak = false;
    for (int j = 0; j < columns; ++j) {
        Wide slacks[max_rows] = {};
        for (int i = 0; i < rows; ++i) slacks[i] = data[i * columns + j];
        accept(slacks, rows, missing, weak);
        if (weak && !missing) return 2;
    }

    for (int support = 1; support < (1 << columns); ++support) {
        const int size = __builtin_popcount(static_cast<unsigned>(support));
        if (size <= 1 || size > rows + 1) continue;
        Int restricted[max_rows][max_size];
        int crossing = 0;
        for (int i = 0; i < rows; ++i) {
            bool positive = false;
            bool negative = false;
            for (int j = 0, k = 0; j < columns; ++j) {
                if (!(support & (1 << j))) continue;
                const auto x = data[i * columns + j];
                restricted[i][k++] = x;
                positive |= x > 0;
                negative |= x < 0;
            }
            if (positive && negative) crossing |= 1 << i;
        }
        for (int tight = crossing; tight; tight = (tight - 1) & crossing) {
            if (__builtin_popcount(static_cast<unsigned>(tight)) != size - 1) continue;
            Int active[max_rows][max_size];
            for (int i = 0, k = 0; i < rows; ++i) {
                if (tight & (1 << i)) std::copy_n(restricted[i], size, active[k++]);
            }
            Wide vector[max_size];
            cofactor_vector(active, size, vector);
            const Wide sign = vector[0] >= 0 ? 1 : -1;
            if (std::any_of(vector, vector + size, [sign](Wide x) { return sign * x <= 0; })) continue;
            Wide slacks[max_rows] = {};
            for (int i = 0; i < rows; ++i) {
                for (int j = 0; j < size; ++j) slacks[i] += restricted[i][j] * vector[j] * sign;
            }
            accept(slacks, rows, missing, weak);
            if (weak && !missing) return 2;
        }
    }
    return weak ? 1 : 0;
}
