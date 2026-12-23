#include <array>
#include <cassert>
#include <iostream>
#include <vector>

using Integer = __int128;
using Row = std::array<long long, 6>;
using Active = std::array<int, 5>;
using Matrix = std::array<Row, 4>;

using Minor = std::array<std::array<Integer, 4>, 4>;

Integer determinant(const Minor& a, int n) {
    if (n == 1) {
        return a[0][0];
    }
    if (n == 2) {
        return a[0][0] * a[1][1] - a[0][1] * a[1][0];
    }
    if (n == 3) {
        return a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
             - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
             + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    }
    Integer result = 0;
    for (int omit = 0; omit < n; ++omit) {
        Minor submatrix{};
        for (int i = 1; i < n; ++i) {
            for (int j = 0, k = 0; j < n; ++j) {
                if (j != omit) {
                    submatrix[i - 1][k++] = a[i][j];
                }
            }
        }
        result += (omit % 2 == 0 ? 1 : -1) * a[0][omit] * determinant(submatrix, n - 1);
    }
    return result;
}

bool vertex(const Matrix& rows, int count, const Active& support,
            const Active& tight, int size) {
    std::array<Integer, 5> value{};
    for (int omit = 0; omit < size; ++omit) {
        std::array<std::array<Integer, 4>, 4> a{};
        for (int i = 0; i < size - 1; ++i) {
            for (int j = 0, col = 0; j < size; ++j) {
                if (j != omit) {
                    a[i][col++] = rows[tight[i]][support[j]];
                }
            }
        }
        value[omit] = (omit % 2 == 0 ? 1 : -1) * determinant(a, size - 1);
    }
    if (value[0] < 0) {
        for (int j = 0; j < size; ++j) {
            value[j] = -value[j];
        }
    }
    for (int j = 0; j < size; ++j) {
        if (value[j] <= 0) {
            return false;
        }
    }
    for (int i = 0; i < count; ++i) {
        Integer dot = 0;
        for (int j = 0; j < size; ++j) {
            dot += rows[i][support[j]] * value[j];
        }
        if (dot < 0) {
            return false;
        }
    }
    return true;
}

template<typename Visit>
bool combinations(int begin, int upper, int left, Active& item, int index, Visit& visit) {
    if (left == 0) {
        return visit(item);
    }
    for (int i = begin; i <= upper - left; ++i) {
        item.at(index) = i;
        if (combinations(i + 1, upper, left - 1, item, index + 1, visit)) {
            return true;
        }
    }
    return false;
}

bool feasible(const Matrix& rows, int count, int dimension) {
    for (int j = 0; j < dimension; ++j) {
        bool good = true;
        for (int i = 0; i < count; ++i) {
            good &= rows[i][j] >= 0;
        }
        if (good) {
            return true;
        }
    }
    for (int size = 2; size <= dimension && size <= count + 1; ++size) {
        Active support{}, tight{};
        auto visit_support = [&](const Active& columns) {
            auto visit_tight = [&](const Active& constraints) {
                return vertex(rows, count, columns, constraints, size);
            };
            return combinations(0, count, size - 1, tight, 0, visit_tight);
        };
        if (combinations(0, dimension, size, support, 0, visit_support)) {
            return true;
        }
    }
    return false;
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int id, g, candidates;
    while (std::cin >> id >> g >> candidates) {
        if (g < 1 || g > 6 || candidates < 0) return 2;
        std::vector<int> labels;
        std::vector<std::array<Row, 2>> forms;
        for (int i = 0; i < candidates; ++i) {
            int label;
            Matrix rows{};
            std::cin >> label;
            for (int r = 0; r < 2; ++r) {
                for (int j = 0; j < g; ++j) {
                    std::cin >> rows[r][j];
                    // Bounds all cofactor and dot-product arithmetic.
                    if (!std::cin || rows[r][j] < -10000000 || rows[r][j] > 10000000) return 2;
                }
            }
            if (feasible(rows, 2, g)) {
                labels.push_back(label);
                forms.push_back({rows[0], rows[1]});
            }
        }
        std::cout << id << ' ' << labels.size();
        for (int label : labels) {
            std::cout << ' ' << label;
        }
        for (std::size_t i = 0; i < forms.size(); ++i) {
            for (std::size_t j = i + 1; j < forms.size(); ++j) {
                Matrix rows{forms[i][0], forms[i][1], forms[j][0], forms[j][1]};
                if (feasible(rows, 4, g)) {
                    std::cout << ' ' << labels[i] << ' ' << labels[j];
                }
            }
        }
        std::cout << '\n';
    }
    return 0;
}
