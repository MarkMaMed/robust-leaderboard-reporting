// Active-boundary enumeration adapted from the bundled independent verifier.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main archived_boundary_program
#include "boundaries.cpp"
#undef main
#pragma GCC diagnostic pop

struct Feasibility {
    bool closure = false;
    int positive = 0;

    bool visit(const Matrix& rows, int row_count, const Active& support,
               const std::array<Integer, 5>& value, int size) {
        for (int j = 0; j < size; ++j) {
            if (value[j] <= 0) {
                return false;
            }
        }
        int signs = 0;
        for (int i = 0; i < row_count; ++i) {
            Integer dot = 0;
            for (int j = 0; j < size; ++j) {
                dot += rows[i][support[j]] * value[j];
            }
            if (dot < 0) {
                return false;
            }
            if (dot > 0 && i % 2 == 1) {
                signs |= 1 << i;
            }
        }
        closure = true;
        positive |= signs;
        return strict(row_count);
    }

    bool strict(int row_count) const {
        int required = row_count == 2 ? 2 : 10;
        return (positive & required) == required;
    }

    int status(int row_count) const {
        return strict(row_count) ? 3 : int(closure);
    }
};

std::array<Integer, 5> ray(const Matrix& rows, const Active& support,
                           const Active& tight, int size) {
    std::array<Integer, 5> values{};
    for (int omit = 0; omit < size; ++omit) {
        Minor minor{};
        for (int i = 0; i < size - 1; ++i) {
            for (int j = 0, col = 0; j < size; ++j) {
                if (j != omit) {
                    minor[i][col++] = rows[tight[i]][support[j]];
                }
            }
        }
        values[omit] = (omit % 2 == 0 ? 1 : -1) * determinant(minor, size - 1);
    }
    if (values[0] < 0) {
        for (int j = 0; j < size; ++j) {
            values[j] = -values[j];
        }
    }
    return values;
}

int classify(const Matrix& rows, int count, int dimension) {
    Feasibility feasibility;
    for (int j = 0; j < dimension; ++j) {
        if (feasibility.visit(rows, count, Active{j}, {1}, 1)) {
            return 3;
        }
    }
    for (int size = 2; size <= dimension && size <= count + 1; ++size) {
        Active support{}, tight{};
        auto visit_support = [&](const Active& columns) {
            auto visit_tight = [&](const Active& constraints) {
                return feasibility.visit(rows, count, columns,
                                         ray(rows, columns, constraints, size), size);
            };
            return combinations(0, count, size - 1, tight, 0, visit_tight);
        };
        if (combinations(0, dimension, size, support, 0, visit_support)) {
            return 3;
        }
    }
    return feasibility.status(count);
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int id, dimension, count;
    while (std::cin >> id >> dimension >> count) {
        if (dimension < 1 || dimension > 6 || count < 0) return 2;
        std::vector<int> ids, statuses;
        std::vector<std::array<Row, 2>> forms;
        for (int j = 0; j < count; ++j) {
            int label;
            Matrix rows{};
            std::cin >> label;
            for (int i = 0; i < 2; ++i) {
                for (int k = 0; k < dimension; ++k) {
                    std::cin >> rows[i][k];
                    // |cofactor| <= 4!*(10^7)^4 and each dot has at most five terms.
                    if (!std::cin || rows[i][k] < -10000000 || rows[i][k] > 10000000) return 2;
                }
            }
            const int status = classify(rows, 2, dimension);
            if (status != 0) {
                ids.push_back(label);
                statuses.push_back(status);
                forms.push_back({rows[0], rows[1]});
            }
        }
        std::cout << id << ' ' << ids.size();
        for (std::size_t i = 0; i < ids.size(); ++i) {
            std::cout << ' ' << ids[i] << ' ' << statuses[i];
        }
        for (std::size_t i = 0; i < ids.size(); ++i) {
            for (std::size_t j = i + 1; j < ids.size(); ++j) {
                Matrix rows{forms[i][0], forms[i][1], forms[j][0], forms[j][1]};
                const int status = classify(rows, 4, dimension);
                if (status != 0) {
                    std::cout << ' ' << ids[i] << ' ' << ids[j] << ' ' << status;
                }
            }
        }
        std::cout << '\n';
    }
    return 0;
}
