#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

using Clock = std::chrono::steady_clock;
using Count = std::uint64_t;
using Label = std::array<int, 12>;
using State = std::array<int, 10>;

struct StateHash {
    std::size_t operator()(const State& value) const {
        std::size_t hash = 0;
        for (int x : value) {
            hash ^= std::hash<int>{}(x) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        }
        return hash;
    }
};
using StateSet = std::unordered_set<State, StateHash>;

State add(State left, const State& right) {
    for (std::size_t i = 0; i < left.size(); ++i) {
        left[i] += right[i];
    }
    return left;
}

struct Arc {
    int target;
    State label;
};
struct Graph {
    std::vector<std::vector<std::vector<Arc>>> layers;
    std::vector<std::size_t> widths{1};
    Count arcs = 0;
};
using BlockLabels = std::vector<std::vector<State>>;
using Node = std::pair<int, int>; // Default template, exceptions used.

Graph make_graph(const BlockLabels& labels, int methods, int budget) {
    Graph graph;
    std::vector<Node> previous{{-1, 0}};
    if (budget >= 0) {
        graph.layers.emplace_back(1);
        for (int base = 0; base < methods; ++base) {
            graph.layers.back()[0].push_back({base, {}});
        }
        graph.arcs += methods;
        graph.widths.push_back(methods);
        previous.clear();
        for (int base = 0; base < methods; ++base) {
            previous.emplace_back(base, 0);
        }
    }
    for (std::size_t block = 0; block < labels.size(); ++block) {
        graph.layers.emplace_back(previous.size());
        auto& layer = graph.layers.back();
        std::vector<Node> next;
        std::map<Node, int> indices;
        for (std::size_t source = 0; source < previous.size(); ++source) {
            const auto [base, used] = previous[source];
            for (int chosen = 0; chosen < methods; ++chosen) {
                int changed = used + (base >= 0 && chosen != base);
                if (budget >= 0 && changed > budget) {
                    continue;
                }
                Node key = block + 1 == labels.size() ? Node{-1, 0} : Node{base, changed};
                const auto [found, added] = indices.try_emplace(key, next.size());
                if (added) {
                    next.push_back(key);
                }
                layer[source].push_back({found->second, labels[block][chosen]});
                ++graph.arcs;
            }
        }
        graph.widths.push_back(next.size());
        previous = std::move(next);
    }
    return graph;
}

struct Run {
    bool complete = false;
    Count completed_layers = 0;
    Count records = 1;
    Count transitions = 0;
    Count peak_node = 1;
    Count peak_layer = 1;
    Count current_layer = 0;
    std::vector<Count> widths{1};
    StateSet sink;
};

Run propagate(const Graph& graph, Count record_limit, Count transition_limit) {
    Run run;
    std::vector<StateSet> previous(1);
    previous[0].insert(State{});
    for (std::size_t layer = 0; layer < graph.layers.size(); ++layer) {
        std::vector<StateSet> next(graph.widths[layer + 1]);
        run.current_layer = 0;
        for (std::size_t source = 0; source < previous.size(); ++source) {
            for (const Arc& arc : graph.layers[layer][source]) {
                StateSet& target = next[arc.target];
                for (const State& value : previous[source]) {
                    if (run.transitions == transition_limit) {
                        return run;
                    }
                    ++run.transitions;
                    if (target.insert(add(value, arc.label)).second) {
                        ++run.records;
                        ++run.current_layer;
                        run.peak_node = std::max<Count>(run.peak_node, target.size());
                        if (run.records == record_limit) {
                            return run;
                        }
                    }
                }
            }
        }
        run.peak_layer = std::max(run.peak_layer, run.current_layer);
        run.widths.push_back(run.current_layer);
        ++run.completed_layers;
        previous = std::move(next);
    }
    run.complete = true;
    run.sink = std::move(previous.at(0));
    return run;
}

struct Enumeration {
    Count visited = 0;
    StateSet sink;
};

void replacements(const BlockLabels& labels, int base, std::size_t start, int budget,
                  const State& total, Enumeration& result) {
    ++result.visited;
    result.sink.insert(total);
    if (budget == 0) {
        return;
    }
    for (std::size_t block = start; block < labels.size(); ++block) {
        State retained = total;
        for (std::size_t i = 0; i < retained.size(); ++i) {
            retained[i] -= labels[block][base][i];
        }
        for (std::size_t chosen = 0; chosen < labels[block].size(); ++chosen) {
            if (static_cast<int>(chosen) != base) {
                replacements(labels, base, block + 1, budget - 1,
                             add(retained, labels[block][chosen]), result);
            }
        }
    }
}

Enumeration enumerate(const BlockLabels& labels, int methods, int budget) {
    Enumeration result;
    for (int base = 0; base < methods; ++base) {
        State total{};
        for (const auto& block : labels) {
            total = add(total, block[base]);
        }
        replacements(labels, base, 0, budget, total, result);
    }
    return result;
}

double millis(Clock::time_point started) {
    return std::chrono::duration<double, std::milli>(Clock::now() - started).count();
}

double median(std::vector<double> sample) {
    if (sample.empty()) {
        return -1;
    }
    std::sort(sample.begin(), sample.end());
    return sample[sample.size() / 2];
}

int main() {
    int blocks, methods, criteria, budget, mask, keep_outside, repeats;
    Count record_limit, transition_limit, expected_enumeration;
    if (!(std::cin >> blocks >> methods >> criteria >> budget >> mask >> keep_outside
          >> repeats >> record_limit >> transition_limit >> expected_enumeration)) {
        throw std::runtime_error("Missing benchmark configuration");
    }
    std::vector<std::vector<Label>> input(blocks, std::vector<Label>(methods));
    for (auto& block : input) {
        for (auto& label : block) {
            for (int i = 0; i < 2 * criteria; ++i) {
                if (!(std::cin >> label[i])) {
                    throw std::runtime_error("Missing block label");
                }
            }
        }
    }
    BlockLabels projected(blocks, std::vector<State>(methods));
    for (int b = 0; b < blocks; ++b) {
        for (int m = 0; m < methods; ++m) {
            State& state = projected[b][m];
            int offset = 0;
            int outside[2]{};
            for (int j = 0; j < criteria; ++j) {
                if (mask & (1 << j)) {
                    state[offset++] = input[b][m][2 * j];
                    state[offset++] = input[b][m][2 * j + 1];
                } else {
                    outside[0] += input[b][m][2 * j];
                    outside[1] += input[b][m][2 * j + 1];
                }
            }
            if (keep_outside) {
                state.at(offset) = outside[0];
                state.at(offset + 1) = outside[1];
            }
        }
    }
    const Graph graph = make_graph(projected, methods, budget);
    Count vertices = 0;
    for (auto width : graph.widths) {
        vertices += width;
    }

    Run run;
    std::vector<double> samples, direct_samples;
    for (int repeat = 0; repeat < repeats; ++repeat) {
        const auto start = Clock::now();
        Run measured = propagate(graph, record_limit, transition_limit);
        samples.push_back(millis(start));
        run = std::move(measured);
        if (!run.complete) {
            break;
        }
    }
    if (run.complete && expected_enumeration) {
        for (int repeat = 0; repeat < repeats; ++repeat) {
            const auto start = Clock::now();
            const Enumeration direct = enumerate(projected, methods, budget);
            direct_samples.push_back(millis(start));
            if (direct.visited != expected_enumeration || direct.sink != run.sink) {
                throw std::runtime_error("Independent profile enumeration disagrees");
            }
        }
    }

    std::cout << run.complete << ' ' << vertices << ' ' << graph.arcs << ' '
              << run.completed_layers << ' ' << run.records << ' ' << run.transitions << ' '
              << run.peak_node << ' ' << run.peak_layer << ' ' << run.current_layer << ' '
              << (run.complete ? static_cast<Count>(run.sink.size()) : 0) << ' '
              << median(samples) << ' ' << median(direct_samples) << '\n';
    for (Count width : run.widths) {
        std::cout << width << ' ';
    }
    std::cout << '\n';
}
