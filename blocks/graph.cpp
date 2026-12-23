// Exactly test every prescribed edge under the entire finite profile family.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int max_metrics = 6;
using Int = std::int64_t;
using Wide = __int128_t;
using Weight = std::array<Int, max_metrics>;
using WideWeight = std::array<Wide, max_metrics>;
struct Vertex { Weight weight; unsigned active; };
struct Edge { int a, b; bool expected; std::vector<Vertex> domain; };

Wide abs_wide(Wide n) { return n < 0 ? -n : n; }

Wide gcd_wide(Wide a, Wide b) {
    if (b == 0) return abs_wide(a);
    return gcd_wide(b, a % b);
}

Wide scalar(const Weight& a, const Weight& b) {
    Wide result = 0;
    for (int k = 0; k < max_metrics; ++k) result += Wide(a[k]) * b[k];
    return result;
}

void normalize_vertex(Weight& answer, const WideWeight& weight) {
    Wide divisor = 0;
    for (auto value: weight) divisor = gcd_wide(divisor, value);
    assert(divisor > 0);
    for (int k = 0; k < max_metrics; ++k) {
        Wide entry = weight[k] / divisor;
        assert(entry >= 0 && entry <= INT64_MAX);
        answer[k] = Int(entry);
    }
}

std::vector<Vertex> clip(const std::vector<Vertex>& vertices, const Weight& form, unsigned bit) {
    std::vector<Vertex> result;
    std::vector<Wide> values;
    for (auto vertex: vertices) {
        const auto value = scalar(vertex.weight, form);
        values.push_back(value);
        if (value == 0) vertex.active |= bit;
        if (value >= 0) result.push_back(vertex);
    }
    for (unsigned i = 0; i < vertices.size(); ++i) {
        if (values[i] <= 0) continue;
        for (unsigned j = 0; j < vertices.size(); ++j) {
            if (values[j] >= 0) continue;
            const unsigned face = vertices[i].active & vertices[j].active;
            bool adjacent = true;
            for (unsigned h = 0; h < vertices.size(); ++h) {
                if (h != i && h != j && (vertices[h].active & face) == face) {
                    adjacent = false;
                    break;
                }
            }
            if (!adjacent) continue;
            WideWeight weight{};
            for (int k = 0; k < max_metrics; ++k) {
                weight[k] = values[i] * vertices[j].weight[k] - values[j] * vertices[i].weight[k];
            }
            Vertex vertex{{}, face | bit};
            normalize_vertex(vertex.weight, weight);
            result.push_back(vertex);
        }
    }
    return result;
}

std::vector<Vertex> enumerated_domain(int g, const Weight& x, const Weight& y) {
    // Every vertex of the old legal domain has at most three supported weights.
    // Enumerate its possible active old constraints and solve by cross products.
    std::vector<Vertex> result;
    auto add = [&](const WideWeight& candidate) {
        if (std::all_of(candidate.begin(), candidate.end(), [](Wide v){return v == 0;})) return;
        if (std::any_of(candidate.begin(), candidate.end(), [](Wide v){return v < 0;})) return;
        Vertex vertex{};
        normalize_vertex(vertex.weight, candidate);
        if (scalar(vertex.weight, x) < 0 || scalar(vertex.weight, y) < 0) return;
        if (std::none_of(result.begin(), result.end(),
                         [&](const Vertex& other){return vertex.weight == other.weight;})) {
            result.push_back(vertex);
        }
    };
    for (int i = 0; i < g; ++i) {
        WideWeight unit{};
        unit[i] = 1;
        add(unit);
        for (int j = i + 1; j < g; ++j) {
            for (auto form: {x, y}) {
                if ((form[i] < 0 && form[j] > 0) || (form[i] > 0 && form[j] < 0)) {
                    WideWeight v{};
                    v[i] = abs_wide(form[j]);
                    v[j] = abs_wide(form[i]);
                    add(v);
                }
            }
            for (int k = j + 1; k < g; ++k) {
                WideWeight v{};
                v[i] = Wide(x[j]) * y[k] - Wide(x[k]) * y[j];
                v[j] = Wide(x[k]) * y[i] - Wide(x[i]) * y[k];
                v[k] = Wide(x[i]) * y[j] - Wide(x[j]) * y[i];
                if ((v[i] ? v[i] : v[j] ? v[j] : v[k]) < 0) for (auto& value: v) value = -value;
                add(v);
            }
        }
    }
    return result;
}

bool possible(const std::vector<Vertex>& domain, const Weight& x) {
    for (const auto& v: domain) if (scalar(v.weight, x) <= 0) return true;
    return false;
}

bool intersect(const Edge& e, const Weight& x, const Weight& y, WideWeight& witness) {
    // Clip the old feasible domain by x <= 0. For feasibility on the result,
    // testing y at old vertices and all crossing chords suffices.
    std::vector<Wide> firsts, seconds;
    firsts.reserve(e.domain.size());
    seconds.reserve(e.domain.size());
    for (const auto& v: e.domain) {
        const Wide first = scalar(v.weight, x);
        const Wide second = scalar(v.weight, y);
        if (first <= 0 && second <= 0) {
            std::copy(v.weight.begin(), v.weight.end(), witness.begin());
            return true;
        }
        firsts.push_back(first);
        seconds.push_back(second);
    }
    for (unsigned i = 0; i < e.domain.size(); ++i) {
        const Wide a = firsts[i];
        const Wide b = seconds[i];
        if (a >= 0) continue;
        for (unsigned j = 0; j < e.domain.size(); ++j) {
            const Wide c = firsts[j];
            const Wide d = seconds[j];
            if (c <= 0 || d >= 0 || c * b - a * d > 0) continue;
            WideWeight point{};
            for (int k = 0; k < max_metrics; ++k) {
                point[k] = c * e.domain[i].weight[k] - a * e.domain[j].weight[k];
            }
            Wide divisor = 0;
            for (Wide value: point) divisor = gcd_wide(divisor, value);
            for (int k = 0; k < max_metrics; ++k) witness[k] = point[k] / divisor;
            return true;
        }
    }
    return false;
}

struct Ratio { Wide numerator, denominator; };

bool product_test(const Edge& e, const Weight& x, const Weight& y) {
    // Independent criterion: each vertex lies strictly outside the southwest
    // quadrant unless an axis candidate succeeds. Mixing two opposite sign
    // types succeeds exactly when the two ratio minima multiply to <= 1.
    Ratio first{0, 0}, second{0, 0};
    auto lower = [](Ratio& best, Wide a, Wide b) {
        if (best.denominator == 0 || a * best.denominator < b * best.numerator) best = {a, b};
    };
    for (const auto& v: e.domain) {
        const Wide a = scalar(v.weight, x);
        const Wide b = scalar(v.weight, y);
        if (a <= 0 && b <= 0) return true;
        if (a < 0 && b > 0) lower(first, b, -a);
        if (a > 0 && b < 0) lower(second, a, -b);
    }
    return first.denominator && second.denominator &&
           first.numerator * second.numerator <= first.denominator * second.denominator;
}

std::string decimal(Wide value) {
    assert(value >= 0);
    std::string digits;
    do {
        digits.push_back(char('0' + value % 10));
        value /= 10;
    } while (value);
    std::reverse(digits.begin(), digits.end());
    return digits;
}

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    const bool verify = argc == 2 && std::string(argv[1]) == "--verify";
    if (argc > 1 && !verify) throw std::runtime_error("Unsupported mode");
    int g, p, edge_count, scenario_count;
    if (!(std::cin >> g >> p >> edge_count >> scenario_count) || g < 1 || g > max_metrics) {
        throw std::runtime_error("Bad dimensions");
    }
    std::vector<Vertex> simplex;
    for (int i = 0; i < g; ++i) {
        Vertex unit{{}, ((1u << g) - 1u) ^ (1u << i)};
        unit.weight[i] = 1;
        simplex.push_back(unit);
    }
    std::vector<Weight> qualified(p);
    for (auto& row: qualified) for (int k = 0; k < g; ++k) std::cin >> row[k];
    std::vector<std::vector<Vertex>> single;
    for (const auto& row: qualified) single.push_back(clip(simplex, row, 1u << g));
    std::vector<Edge> edges;
    for (int k = 0; k < edge_count; ++k) {
        int a, b, expected;
        std::cin >> a >> b >> expected;
        auto domain = verify ? enumerated_domain(g, qualified[a], qualified[b])
                             : clip(single[a], qualified[b], 2u << g);
        edges.push_back({a, b, bool(expected), std::move(domain)});
    }
    std::vector<Weight> post(p);
    std::vector<bool> found(edge_count, false), active(p);
    std::vector<unsigned> axes(p);
    std::size_t tests = 0;
    for (int profile = 0; profile < scenario_count; ++profile) {
        for (auto& row: post) for (int k = 0; k < g; ++k) std::cin >> row[k];
        if (!std::cin) throw std::runtime_error("Truncated profiles");
        if (!verify) {
            for (int i = 0; i < p; ++i) {
                active[i] = possible(single[i], post[i]);
                axes[i] = 0;
                for (int k = 0; k < g; ++k) {
                    if (qualified[i][k] >= 0 && post[i][k] <= 0) axes[i] |= 1u << k;
                }
            }
        }
        for (int k = 0; k < edge_count; ++k) {
            if (found[k]) continue;
            const Edge& e = edges[k];
            WideWeight witness{};
            bool hit = false;
            if (verify) {
                hit = product_test(e, post[e.a], post[e.b]);
                ++tests;
            } else if (active[e.a] && active[e.b]) {
                const unsigned mask = axes[e.a] & axes[e.b];
                if (mask) {
                    witness[__builtin_ctz(mask)] = 1;
                    hit = true;
                } else {
                    hit = intersect(e, post[e.a], post[e.b], witness);
                    ++tests;
                }
            }
            if (!hit) continue;
            found[k] = true;
            if (!verify) {
                std::cout << e.a << ' ' << e.b << ' ' << profile;
                for (int i = 0; i < g; ++i) std::cout << ' ' << decimal(witness[i]);
                std::cout << '\n';
            }
        }
    }
    if (verify) {
        for (int i = 0; i < edge_count; ++i) {
            if (edges[i].expected != found[i]) {
                std::cerr << "Mismatch at pair " << edges[i].a << ' ' << edges[i].b << '\n';
                return 1;
            }
        }
    }
    std::cerr << "pairs=" << edge_count << " profiles=" << scenario_count
              << " feasible=" << std::count(found.begin(), found.end(), true)
              << " joint_checks=" << tests << '\n';
}

