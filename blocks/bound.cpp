// Independent maximum-clique search on the complement of the conflict graph.
#include <algorithm>
#include <bitset>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

constexpr unsigned capacity = 256;
using Set = std::bitset<capacity>;

class CliqueBound {
  public:
    explicit CliqueBound(std::vector<Set> compatible, unsigned lower)
        : adjacent(std::move(compatible)), best(lower) {}

    unsigned compute(Set candidates) {
        expand(candidates, 0);
        return best;
    }

    std::uint64_t visits = 0;

  private:
    const std::vector<Set> adjacent;
    unsigned best;

    void coloring(Set candidates, std::vector<unsigned>& order, std::vector<unsigned>& bounds) const {
        // Vertices in each color class are mutually incompatible for a clique.
        // A prefix ending in color k admits at most k compatible vertices.
        for (unsigned color = 1; candidates.any(); ++color) {
            Set available = candidates;
            while (available.any()) {
                unsigned chosen = available._Find_first();
                available.reset(chosen);
                candidates.reset(chosen);
                available &= ~adjacent[chosen];
                order.push_back(chosen);
                bounds.push_back(color);
            }
        }
    }

    void expand(Set candidates, unsigned fixed) {
        ++visits;
        bool changed;
        do {
            changed = false;
            for (unsigned v = candidates._Find_first(); v < capacity; v = candidates._Find_next(v)) {
                Set conflicts = candidates & ~adjacent[v];
                conflicts.reset(v);
                bool clique = true;
                for (unsigned u = conflicts._Find_first(); u < capacity; u = conflicts._Find_next(u)) {
                    if ((adjacent[u] & conflicts).any()) {
                        clique = false;
                        break;
                    }
                }
                // A conflict clique around v means a feasible clique in the
                // complement uses at most one of its conflicts. Exchange that
                // vertex for v to obtain a maximum solution containing v.
                if (!clique) continue;
                candidates &= adjacent[v];
                ++fixed;
                changed = true;
            }
        } while (changed);
        if (fixed > best) best = fixed;
        if (fixed + candidates.count() <= best) return;
        std::vector<unsigned> order, bounds;
        order.reserve(candidates.count());
        bounds.reserve(candidates.count());
        coloring(candidates, order, bounds);
        for (unsigned i = order.size(); i-- > 0;) {
            if (fixed + bounds[i] <= best) return;
            const unsigned v = order[i];
            const Set reduced = candidates & adjacent[v];
            if (reduced.none()) best = std::max(fixed + 1, best);
            else expand(reduced, fixed + 1);
            candidates.reset(v);
        }
    }
};

int main() {
    unsigned n, m, lower;
    if (!(std::cin >> n >> m >> lower) || n > capacity || lower > n) {
        throw std::runtime_error("Invalid graph");
    }
    Set all;
    for (unsigned v = 0; v < n; ++v) all.set(v);
    std::vector<Set> graph(n);
    for (unsigned j = 0; j < m; ++j) {
        unsigned u, v;
        if (!(std::cin >> u >> v) || !(u < v && v < n) || graph[u][v]) {
            throw std::runtime_error("Invalid conflict edge");
        }
        graph[u].set(v);
        graph[v].set(u);
    }
    Set claimed;
    for (unsigned j = 0; j < lower; ++j) {
        unsigned v;
        if (!(std::cin >> v) || v >= n || claimed[v] || (claimed & graph[v]).any()) {
            throw std::runtime_error("Invalid independent-set lower bound");
        }
        claimed.set(v);
    }
    // Order the complement by increasing degree to improve the color bound.
    std::vector<unsigned> order;
    for (unsigned v = 0; v < n; ++v) order.push_back(v);
    std::stable_sort(order.begin(), order.end(),
                     [&](unsigned u, unsigned v) { return graph[u].count() > graph[v].count(); });
    std::vector<Set> compatible(n);
    for (unsigned u = 0; u < n; ++u) {
        for (unsigned v = 0; v < n; ++v) {
            if (u != v && !graph[order[u]][order[v]]) compatible[u].set(v);
        }
    }
    CliqueBound search(std::move(compatible), lower);
    const unsigned optimum = search.compute(all);
    std::cout << optimum << ' ' << search.visits << '\n';
    if (optimum != lower) return 1;
}

