#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <vector>

using Int = __int128_t;
using Row = std::array<int64_t, 6>;
using Point = std::array<Int, 6>;
using Cofactors = std::array<Int, 64>;

struct Direction {
    Row before;
    Row after;
    int index;
};

bool IndividuallyFeasible(const Direction& direction, int q) {
    const Row& f = direction.before;
    const Row& h = direction.after;
    for (int i = 0; i < q; ++i) {
        if (f[i] < 0) continue;
        if (h[i] >= 0) return true;
        if (f[i] == 0) continue;
        for (int j = 0; j < q; ++j) {
            if (f[j] < 0 && Int(f[i]) * h[j] - Int(f[j]) * h[i] >= 0) {
                return true;
            }
        }
    }
    return false;
}

Row PrimitiveBoundary(Row row, int q) {
    int64_t divisor = 0;
    for (int j = 0; j < q; ++j) divisor = std::gcd(divisor, row[j]);
    if (divisor == 0) return row;
    for (int j = 0; j < q; ++j) {
        if (row[j] == 0) continue;
        if (row[j] < 0) divisor = -divisor;
        break;
    }
    for (int j = 0; j < q; ++j) row[j] /= divisor;
    return row;
}

struct Enumeration {
    int dimension;
    std::vector<Direction> directions;
    std::vector<Row> boundaries;
    std::array<int, 6> support;
    std::array<std::vector<unsigned>, 7> masks;
    int support_size = 0;
    int best = 0;
    uint64_t tuples = 0;
    uint64_t feasible_points = 0;

    void Score(const Point& weight) {
        ++feasible_points;
        int count = 0;
        for (const auto& direction : directions) {
            Int f = 0;
            Int h = 0;
            for (int j = 0; j < support_size; ++j) {
                const auto metric = support[j];
                f += direction.before[metric] * weight[j];
                h += direction.after[metric] * weight[j];
            }
            if (f >= 0 && h >= 0) ++count;
        }
        best = std::max(best, count);
    }

    void Boundaries(int next, int rank, const Cofactors& determinants) {
        if (best == int(directions.size()) || rank >= 6) return;
        if (rank == support_size - 1) {
            ++tuples;
            Point barycentric{};
            const unsigned mask = (1u << support_size) - 1;
            bool all_positive = true;
            bool all_negative = true;
            for (int j = 0; j < support_size; ++j) {
                const auto cofactor = determinants[mask ^ (1u << j)];
                barycentric[j] = j % 2 ? -cofactor : cofactor;
                all_positive &= barycentric[j] > 0;
                all_negative &= barycentric[j] < 0;
            }
            // Zero coordinates are explored in the corresponding smaller support.
            if (all_negative) {
                for (int j = 0; j < support_size; ++j) barycentric[j] = -barycentric[j];
            }
            if (all_positive || all_negative) Score(barycentric);
            return;
        }
        const int required = support_size - rank - 1;
        const int last = int(boundaries.size()) - required;
        for (int k = next; k <= last && best < int(directions.size()); ++k) {
            const Row& row = boundaries[k];
            Cofactors expanded;
            bool independent = false;
            for (unsigned mask : masks[rank + 1]) {
                Int value = 0;
                bool negative = rank % 2;
                for (unsigned bits = mask; bits; bits &= bits - 1) {
                    const unsigned bit = bits & -bits;
                    const int position = __builtin_ctz(bit);
                    const Int term = determinants[mask ^ bit] * row[support[position]];
                    value += negative ? -term : term;
                    negative = !negative;
                }
                expanded[mask] = value;
                independent |= value != 0;
            }
            if (independent) Boundaries(k + 1, rank + 1, expanded);
        }
    }

    void Run() {
        std::set<Row> distinct;
        const auto first = directions.begin();
        const auto last = std::remove_if(first, directions.end(), [&](const auto& pair) {
            return !IndividuallyFeasible(pair, dimension);
        });
        directions.erase(last, directions.end());
        for (const auto& dir : directions) {
            for (const Row& row : {dir.before, dir.after}) {
                const auto [min, max] = std::minmax_element(row.begin(), row.begin() + dimension);
                if (*min < 0 && *max > 0) distinct.insert(PrimitiveBoundary(row, dimension));
            }
        }
        boundaries.assign(distinct.begin(), distinct.end());
        Int largest_constraint = 1;
        Int largest_boundary = 1;
        for (const auto& dir : directions) {
            for (const Row& row : {dir.before, dir.after}) {
                for (const auto value : row) largest_constraint = std::max(largest_constraint, Int(std::abs(value)));
            }
        }
        for (const auto& row : boundaries) {
            for (const auto value : row) largest_boundary = std::max(largest_boundary, Int(std::abs(value)));
        }
        // Bound all partial cofactors and score sums by q! B^(q-1) C.
        Int bound = largest_constraint;
        for (int k = 2; k <= dimension; ++k) {
            const Int factor = k * largest_boundary;
            if (bound > (Int(1) << 125) / factor) throw std::runtime_error("arithmetic bound exceeded");
            bound *= factor;
        }
        for (int size = 1; size <= dimension && best < int(directions.size()); ++size) {
            support_size = size;
            for (auto& group : masks) group.clear();
            for (unsigned mask = 0; mask < (1u << size); ++mask) {
                masks[__builtin_popcount(mask)].push_back(mask);
            }
            for (unsigned subset = 1; subset < (1u << dimension); ++subset) {
                if (__builtin_popcount(subset) != size) continue;
                int j = 0;
                for (unsigned bits = subset; bits; bits &= bits - 1) {
                    support[j++] = __builtin_ctz(bits);
                }
                Cofactors determinants;
                determinants[0] = 1;
                Boundaries(0, 0, determinants);
            }
        }
    }
};

int main() {
    std::ios::sync_with_stdio(false);
    int id, q, count;
    while (std::cin >> id >> q >> count) {
        if (q < 1 || q > 6 || count < 0) throw std::runtime_error("invalid scenario");
        Enumeration test{};
        test.dimension = q;
        for (int i = 0; i < count; ++i) {
            Direction dir{};
            dir.index = i;
            for (int j = 0; j < q; ++j) std::cin >> dir.before[j];
            for (int j = 0; j < q; ++j) std::cin >> dir.after[j];
            test.directions.push_back(dir);
        }
        test.Run();
        std::cout << id << '\t' << test.directions.size() << '\t' << test.best << '\t'
                  << test.boundaries.size() << '\t' << test.tuples << '\t'
                  << test.feasible_points;
        for (const auto& dir : test.directions) std::cout << '\t' << dir.index;
        std::cout << std::endl;
    }
}

