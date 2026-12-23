#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using Int = std::int64_t;
using Wide = __int128_t;
using Vec = std::array<Int, 4>;

struct Rat {
    Int num, den;
};

bool less(Rat a, Rat b) {
    return static_cast<Wide>(a.num) * b.den < static_cast<Wide>(b.num) * a.den;
}

struct Span {
    Rat low{0, 1}, high{1, 1};
};

struct Line {
    Vec p{}, q{};
    Int det;
};

Int dot(const Vec& a, const Vec& b) {
    Int value = 0;
    for (int i = 0; i < 4; ++i) value += a[i] * b[i];
    return value;
}

bool clip(Span& span, const Line& line, const Vec& row) {
    const Int p = dot(line.p, row), q = dot(line.q, row);
    if (q == 0) return p >= 0;
    if (q > 0) {
        const Rat bound{-p, q};
        if (less(span.low, bound)) span.low = bound;
    } else {
        const Rat bound{p, -q};
        if (less(bound, span.high)) span.high = bound;
    }
    return !less(span.high, span.low);
}

bool intersect(const Vec& a, const Vec& b, Line& line) {
    for (int free = 0; free < 4; ++free) {
        const int i = (free + 1) % 4, j = (free + 2) % 4, k = (free + 3) % 4;
        const Int c0 = a[j] * b[k] - a[k] * b[j];
        const Int c1 = a[k] * b[i] - a[i] * b[k];
        const Int c2 = a[i] * b[j] - a[j] * b[i];
        const Int det = c0 + c1 + c2;
        if (!det) continue;
        const Int sign = det > 0 ? 1 : -1;
        line.det = sign * det;
        line.p[free] = 0;
        line.q[free] = line.det;
        line.p[i] = sign * c0;
        line.p[j] = sign * c1;
        line.p[k] = sign * c2;
        line.q[i] = sign * (-c0 - a[free] * (b[j] - b[k]) - b[free] * (a[k] - a[j]));
        line.q[j] = sign * (-c1 - a[free] * (b[k] - b[i]) - b[free] * (a[i] - a[k]));
        line.q[k] = sign * (-c2 - a[free] * (b[i] - b[j]) - b[free] * (a[j] - a[i]));
        assert(dot(a, line.p) == 0 && dot(a, line.q) == 0);
        assert(dot(b, line.p) == 0 && dot(b, line.q) == 0);
        return true;
    }
    return false;
}

Wide gcd(Wide a, Wide b) {
    while (b) {
        const Wide remainder = a % b;
        a = b;
        b = remainder;
    }
    return a;
}

std::string str(Wide x) {
    assert(x >= 0);
    if (x == 0) return "0";
    std::string out;
    while (x) {
        out.push_back('0' + static_cast<int>(x % 10));
        x /= 10;
    }
    std::reverse(out.begin(), out.end());
    return out;
}

struct Endpoint {
    Rat t;
    bool entering;
};

struct Depth {
    int best = 0;
    std::array<Wide, 4> w{1, 0, 0, 0};

    void update(int count, const Line& line, Rat t) {
        if (count <= best) return;
        best = count;
        Wide divisor = 0;
        for (int i = 0; i < 4; ++i) {
            w[i] = static_cast<Wide>(line.p[i]) * t.den + static_cast<Wide>(line.q[i]) * t.num;
            assert(w[i] >= 0);
            divisor = gcd(divisor, w[i]);
        }
        assert(divisor > 0);
        for (auto& x : w) x /= divisor;
    }
};

Depth solve(std::vector<Vec>& rows, int regions) {
    const int n = 2 * regions;
    const int planes = n + 4;
    Depth result;
    std::vector<Endpoint> events;
    events.reserve(n);
    // Each vertex of any maximum-depth intersection lies on at least three
    // independent planes. Every candidate line is restricted to the regions
    // whose defining boundaries were selected.
    for (int i = 0; i < planes; ++i) {
        for (int j = i + 1; j < planes; ++j) {
            Line line;
            if (!intersect(rows[i], rows[j], line)) continue;
            Span domain;
            bool nonempty = true;
            for (int h = n; h < planes; ++h) {
                if (!clip(domain, line, rows[h])) {
                    nonempty = false;
                    break;
                }
            }
            if (!nonempty) continue;
            if (i < n && !clip(domain, line, rows[i ^ 1])) continue;
            if (j < n && !clip(domain, line, rows[j ^ 1])) continue;
            int base = 0;
            events.clear();
            for (int k = 0; k < n; k += 2) {
                Span s = domain;
                if (!clip(s, line, rows[k]) || !clip(s, line, rows[k + 1])) continue;
                if (!less(domain.low, s.low) && !less(s.high, domain.high)) {
                    ++base;
                    continue;
                }
                events.push_back({s.low, true});
                events.push_back({s.high, false});
            }
            if (base + static_cast<int>(events.size()) / 2 <= result.best) continue;
            result.update(base, line, domain.low);
            std::sort(events.begin(), events.end(), [](const Endpoint& a, const Endpoint& b) {
                if (less(a.t, b.t)) return true;
                if (less(b.t, a.t)) return false;
                return a.entering > b.entering;
            });
            int count = base;
            for (const auto& event : events) {
                if (event.entering) {
                    result.update(++count, line, event.t);
                } else {
                    --count;
                }
            }
        }
    }
    return result;
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int regions;
    while (std::cin >> regions) {
        if (regions <= 0 || regions > 1000000) return 2;
        std::vector<Vec> rows(2 * regions + 4);
        for (int i = 0; i < 2 * regions; ++i) {
            for (auto& x : rows[i]) {
                std::cin >> x;
                // This implies |p|,|q| <= 6e10 and |dot| <= 2.4e16.
                if (!std::cin || x < -100000 || x > 100000) return 3;
            }
        }
        for (int j = 0; j < 4; ++j) rows[2 * regions + j][j] = 1;
        const Depth answer = solve(rows, regions);
        if (answer.best == 0) return 4; // Upstream sends only proven nonempty regions.
        std::cout << answer.best;
        for (Wide w : answer.w) std::cout << ' ' << str(w);
        std::cout << std::endl;
    }
}
