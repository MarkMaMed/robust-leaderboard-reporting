#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>

using Exact = __int128_t;

// Bareiss fraction-free elimination gives exact signed minors.
static Exact determinant(Exact a[5][5], int n) {
    Exact sign = 1, prior = 1;
    for (int j = 0; j + 1 < n; ++j) {
        int pivot = j;
        while (pivot < n && a[pivot][j] == 0) ++pivot;
        if (pivot == n) return 0;
        if (pivot != j) {
            sign = -sign;
            for (int k = j; k < n; ++k) std::swap(a[j][k], a[pivot][k]);
        }
        for (int r = j + 1; r < n; ++r) {
            for (int c = j + 1; c < n; ++c) {
                a[r][c] = (a[j][j] * a[r][c] - a[r][j] * a[j][c]) / prior;
            }
        }
        prior = a[j][j];
    }
    return sign * a[n - 1][n - 1];
}

// On a support of s positive coordinates a vertex has s-1 independent
// inequality boundaries tight on that support. Test its cofactor vector.
extern "C" bool feasible(int g, int m, const int* a, int strict) {
    assert(g >= 1 && g <= 6 && m >= 0 && m <= 5);
    for (int j = 0; j < g; ++j) {
        bool fits = true;
        int slack=0;
        for (int r = 0; r < m; ++r) {
            fits &= a[r * g + j] >= 0;
            if(a[r * g + j]>0)slack |= 1<<r;
        }
        if(fits) {strict &= ~slack; if(!strict)return true;}
    }
    for (int mask = 1; mask < 1 << g; ++mask) {
        const int s = std::popcount(unsigned(mask));
        if (s < 2 || s > m + 1) continue;
        int col[6], nc = 0;
        for (int j = 0; j < g; ++j) if (mask >> j & 1) col[nc++] = j;
        bool worth = true;
        for (int r = 0; r < m; ++r) {
            int high = a[r * g + col[0]], low = high;
            for (int j = 1; j < s; ++j) {
                high = std::max(high, a[r * g + col[j]]);
                low = std::min(low, a[r * g + col[j]]);
            }
            if (high < 0 || (high == 0 && low < 0)) { worth = false; break; }
        }
        if (!worth) continue;
        for (int active = 1; active < 1 << m; ++active) {
            if (std::popcount(unsigned(active)) != s - 1) continue;
            int row[5], nr = 0;
            for (int r = 0; r < m; ++r) if (active >> r & 1) row[nr++] = r;
            Exact cofactor[6];
            bool same_sign = true;
            for (int j = 0; j < s; ++j) {
                Exact sub[5][5];
                for (int r = 0; r < s - 1; ++r) {
                    for (int k = 0; k < s - 1; ++k) {
                        sub[r][k] = a[row[r] * g + col[k + (k >= j)]];
                    }
                }
                cofactor[j] = determinant(sub, s - 1) * ((j & 1) ? -1 : 1);
                if (cofactor[j] == 0 || ((cofactor[j] > 0) != (cofactor[0] > 0))) {
                    same_sign = false;
                    break;
                }
            }
            if (!same_sign) continue;
            bool fits = true;
            int slack=0;
            for (int r = 0; r < m; ++r) {
                Exact z = 0;
                for (int j = 0; j < s; ++j) z += cofactor[j] * a[r * g + col[j]];
                if(z!=0)slack |= 1<<r;
                if (z != 0 && ((z > 0) != (cofactor[0] > 0))) { fits = false; break; }
            }
            if (fits) {strict &= ~slack; if(!strict)return true;}
        }
    }
    return false;
}

