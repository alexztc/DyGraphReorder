#include <algorithm>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <amd.h>
#include <metis.h>
#include "patoh.h"
#define BOOST_ATOMIC_NO_CLEAR_PADDING
#define BOOST_ATOMIC_DETAIL_NO_HAS_UNIQUE_OBJECT_REPRESENTATIONS
#include <boost/atomic.hpp>
// Rabbit's legacy packed aggregate predates Boost's copyability check.
// Its existing atomix wrapper stores and exchanges the entire 8-byte value.
namespace rabbit_order::aux { struct atom; }
template <>
struct boost::atomics::detail::is_trivially_copyable<rabbit_order::aux::atom>
    : std::true_type {};
#include "rabbit_order.hpp"
#include "sparsebase/reorder/gray_reorder.h"
#include "sparsebase/reorder/slashburn_reorder.h"

struct Csr {
    int rows, cols;
    std::vector<int> ptr, col;

    explicit Csr(std::istream& stream) {
        int header[3];
        if (!stream.read(reinterpret_cast<char*>(header), sizeof(header)))
            throw std::runtime_error("missing CSR header");
        rows = header[0];
        cols = header[1];
        ptr.resize(rows + 1);
        col.resize(header[2]);
        if (!stream.read(reinterpret_cast<char*>(ptr.data()), ptr.size() * sizeof(int)) ||
            !stream.read(reinterpret_cast<char*>(col.data()), col.size() * sizeof(int)))
            throw std::runtime_error("truncated CSR");
    }
};

int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::runtime_error("usage: review_reorders method csr output");
        std::string method = argv[1];
        std::ifstream input(argv[2], std::ios::binary);
        Csr csr(input);
        int n = csr.rows;
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        const int partitions = 64;
        if (method == "amd") {
            if (amd_order(n, csr.ptr.data(), csr.col.data(), order.data(), nullptr, nullptr) < 0)
                throw std::runtime_error("AMD failed");
        } else if (method == "nd" || method == "gp") {
            idx_t options[METIS_NOPTIONS];
            METIS_SetDefaultOptions(options);
            options[METIS_OPTION_SEED] = 1;
            std::vector<idx_t> result(n);
            int status;
            if (method == "nd") {
                status = METIS_NodeND(&n, csr.ptr.data(), csr.col.data(), nullptr,
                                      options, order.data(), result.data());
            } else {
                idx_t constraints = 1, parts = partitions, cut = 0;
                status = METIS_PartGraphKway(&n, &constraints, csr.ptr.data(), csr.col.data(),
                                            nullptr, nullptr, nullptr, &parts, nullptr,
                                            nullptr, options, &cut, result.data());
                std::stable_sort(order.begin(), order.end(),
                                 [&](int a, int b) { return result[a] < result[b]; });
            }
            if (status != METIS_OK) throw std::runtime_error("METIS failed");
        } else if (method == "hp") {
            // The transpose CSR describes one hyperedge per item.
            int cells = csr.cols, nets = csr.rows, cut = 0;
            order.resize(cells);
            std::iota(order.begin(), order.end(), 0);
            std::vector<int> part(cells), cell_weights(cells, 1), net_weights(nets, 1);
            std::vector<int> part_weights(partitions);
            PaToH_Parameters params;
            PaToH_Initialize_Parameters(&params, PATOH_CUTPART, PATOH_SUGPARAM_QUALITY);
            params._k = partitions;
            params.seed = 1;
            if (PaToH_Alloc(&params, cells, nets, 1, cell_weights.data(), net_weights.data(),
                            csr.ptr.data(), csr.col.data()) != 0)
                throw std::runtime_error("PaToH allocation failed");
            int status = PaToH_Part(&params, cells, nets, 1, 0, cell_weights.data(), net_weights.data(),
                                    csr.ptr.data(), csr.col.data(), nullptr, part.data(),
                                    part_weights.data(), &cut);
            PaToH_Free();
            if (status != 0) throw std::runtime_error("PaToH partition failed");
            std::stable_sort(order.begin(), order.end(),
                             [&](int a, int b) { return part[a] < part[b]; });
        } else if (method == "rabbit") {
            using rabbit_order::vint;
            std::vector<std::vector<std::pair<vint, float>>> graph(n);
            for (int node = 0; node < n; ++node) {
                graph[node].reserve(csr.ptr[node + 1] - csr.ptr[node]);
                for (int k = csr.ptr[node]; k < csr.ptr[node + 1]; ++k)
                    graph[node].emplace_back(csr.col[k], 1.0f);
            }
            auto communities = rabbit_order::aggregate(std::move(graph));
            auto inverse = rabbit_order::compute_perm(communities, "", "");
            for (int node = 0; node < n; ++node) order.at(inverse[node]) = node;
        } else {
            namespace sb = sparsebase;
            sb::format::CSR<int, int, int> matrix(n, csr.cols, csr.ptr.data(), csr.col.data(), nullptr);
            sb::context::CPUContext context;
            std::unique_ptr<int[]> inverse;
            if (method == "gray") {
                sb::reorder::GrayReorder<int, int, int> gray(
                    sb::reorder::BitSize16, 20, std::max(1, csr.ptr.back() / n / 16));
                inverse.reset(gray.GetReorder(&matrix, {&context}, false));
            } else if (method == "slashburn") {
                sb::reorder::SlashburnReorder<int, int, int> slashburn(
                    sb::reorder::SlashburnReorderParams(std::max(1, n / 50), false, true));
                inverse.reset(slashburn.GetReorder(&matrix, {&context}, false));
            } else {
                throw std::runtime_error("unknown method");
            }
            for (int node = 0; node < n; ++node) order.at(inverse[node]) = node;
        }
        std::ofstream output(argv[3], std::ios::binary);
        if (!output.write(reinterpret_cast<const char*>(order.data()), order.size() * sizeof(int)))
            throw std::runtime_error("could not write order");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
