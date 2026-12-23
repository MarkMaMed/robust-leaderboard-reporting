// Exact independent-set search with an integer upper bound at a node limit.
#include <algorithm>
#include <bitset>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

constexpr std::size_t capacity = 256;
using Vertices = std::bitset<capacity>;

class Search {
  public:
    Search(int size, std::uint64_t limit) : neighbors(size), node_limit(limit) {
        for (int i = 0; i < size; ++i) all.set(i);
    }

    void add_edge(int a, int b) {
        neighbors.at(a).set(b);
        neighbors.at(b).set(a);
    }

    void run() {
        std::mt19937 rng(11);
        for (int i = 0; i < 160; ++i) {
            Vertices left = all;
            Vertices chosen;
            while (left.any()) {
                std::vector<int> minimum;
                std::size_t degree = capacity;
                for (std::size_t u = left._Find_first(); u < capacity; u = left._Find_next(u)) {
                    const auto current = (left & neighbors[u]).count();
                    if (current < degree) {
                        degree = current;
                        minimum.clear();
                    }
                    if (current == degree) minimum.push_back(u);
                }
                const int u = minimum[i == 0 ? 0 : rng() % minimum.size()];
                chosen.set(u);
                left.reset(u);
                left &= ~neighbors[u];
            }
            if (chosen.count() > best.count()) best = chosen;
        }
        greedy = best.count();
        visit(all, Vertices{});
    }

    void write() const {
        std::cout << best.count() << ' ' << std::max(best.count(), unresolved) << ' '
                  << greedy << ' ' << nodes << '\n';
        for (std::size_t u = best._Find_first(); u < capacity; u = best._Find_next(u)) {
            std::cout << u << ' ';
        }
        std::cout << '\n';
    }

  private:
    std::vector<Vertices> neighbors;
    std::uint64_t node_limit;
    Vertices all;
    Vertices best;
    std::size_t unresolved = 0;
    std::size_t greedy = 0;
    std::uint64_t nodes = 0;

    void reduce(Vertices& left, Vertices& chosen) const {
        while (left.any()) {
            bool changed = false;
            for (std::size_t u = left._Find_first(); u < capacity; u = left._Find_next(u)) {
                const Vertices adjacent = neighbors[u] & left;
                const auto degree = adjacent.count();
                const bool triangle = degree == 2 &&
                    (adjacent & neighbors[adjacent._Find_first()]).any();
                // A vertex whose neighbors form a clique can be in an optimum.
                if (degree <= 1 || triangle) {
                    left.reset(u);
                    left &= ~adjacent;
                    chosen.set(u);
                    changed = true;
                }
            }
            if (changed) continue;
            for (std::size_t u = left._Find_first(); u < capacity; u = left._Find_next(u)) {
                const Vertices adjacent = neighbors[u] & left;
                for (std::size_t v = adjacent._Find_first(); v < capacity; v = adjacent._Find_next(v)) {
                    // Any solution using v may instead use u if u has no
                    // other neighbors absent from the neighborhood of v.
                    Vertices others = adjacent;
                    others.reset(v);
                    if ((others & ~neighbors[v]).none()) {
                        left.reset(v);
                        changed = true;
                        break;
                    }
                }
                if (changed) break;
            }
            if (!changed) return;
        }
    }

    std::size_t clique_cover(Vertices left, std::size_t cutoff) const {
        std::size_t count = 0;
        while (left.any()) {
            if (++count >= cutoff) return count + left.count() - 1;
            Vertices pool = left;
            while (pool.any()) {
                std::size_t u = pool._Find_first();
                std::size_t degree = 0;
                for (std::size_t v = u; v < capacity; v = pool._Find_next(v)) {
                    const auto current = (pool & neighbors[v]).count();
                    if (current > degree) {
                        u = v;
                        degree = current;
                    }
                }
                left.reset(u);
                pool &= neighbors[u];
            }
        }
        return count;
    }

    void visit(Vertices left, Vertices chosen) {
        reduce(left, chosen);
        const auto fixed = chosen.count();
        if (fixed > best.count()) best = chosen;
        if (fixed + left.count() <= best.count()) return;
        const bool at_limit = nodes >= node_limit;
        const auto bound = fixed + clique_cover(
            left, at_limit ? capacity + 1 : best.count() - fixed + 1
        );
        if (bound <= best.count()) return;
        if (at_limit) {
            unresolved = std::max(unresolved, bound);
            return;
        }
        ++nodes;
        std::size_t vertex = left._Find_first();
        std::size_t degree = 0;
        for (std::size_t u = vertex; u < capacity; u = left._Find_next(u)) {
            const auto current = (left & neighbors[u]).count();
            if (current > degree) {
                vertex = u;
                degree = current;
            }
        }
        left.reset(vertex);
        chosen.set(vertex);
        visit(left & ~neighbors[vertex], chosen);
        chosen.reset(vertex);
        visit(left, chosen);
    }
};

int main() {
    int vertices, edges;
    std::uint64_t limit;
    if (!(std::cin >> vertices >> edges >> limit) || vertices < 0 || vertices > int(capacity) || edges < 0) {
        throw std::runtime_error("Invalid graph dimensions");
    }
    Search search(vertices, limit);
    for (int i = 0; i < edges; ++i) {
        int a, b;
        if (!(std::cin >> a >> b) || a < 0 || a >= b || b >= vertices) {
            throw std::runtime_error("Invalid conflict edge");
        }
        search.add_edge(a, b);
    }
    search.run();
    search.write();
}
