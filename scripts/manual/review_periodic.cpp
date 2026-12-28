#define REVIEW_ABLATION_NO_MAIN
#include "review_ablation.cpp"

static Mat read_snapshot(const char* path, Mat& transpose) {
    ifstream input(path, ios::binary);
    uint32_t header[3];
    if (!input.read(reinterpret_cast<char*>(header), sizeof(header)) ||
        header[0] == 0 || header[1] == 0 || header[2] == 0)
        throw runtime_error("invalid weighted snapshot header");
    const bool real_values = string(path).substr(string(path).find_last_of('.') + 1) == "f64";
    vector<Triple<int64_t, double>> entries, transposed;
    entries.reserve(header[2]);
    transposed.reserve(header[2]);
    for (uint32_t i = 0; i < header[2]; ++i) {
        uint32_t edge[2];
        if (!input.read(reinterpret_cast<char*>(edge), sizeof(edge)) ||
            edge[0] >= header[0] || edge[1] >= header[1])
            throw runtime_error("invalid weighted snapshot entry");
        double value;
        if (real_values) {
            if (!input.read(reinterpret_cast<char*>(&value), sizeof(value)) || !isfinite(value))
                throw runtime_error("invalid double value");
        } else {
            uint32_t rating;
            if (!input.read(reinterpret_cast<char*>(&rating), sizeof(rating)) || rating < 1 || rating > 5)
                throw runtime_error("invalid rating");
            value = rating;
        }
        entries.emplace_back(edge[0], edge[1], value);
        transposed.emplace_back(edge[1], edge[0], value);
    }
    transpose = Mat(transposed.data(), transposed.size(), header[1], header[0]);
    return Mat(entries.data(), entries.size(), header[0], header[1]);
}

static vector<int64_t> read_order(const char* path, int64_t rows) {
    ifstream input(path);
    vector<int64_t> order(rows);
    vector<bool> seen(rows);
    for (auto& row : order) {
        if (!(input >> row) || row < 0 || row >= rows || seen[row])
            throw runtime_error("invalid saved permutation");
        seen[row] = true;
    }
    return order;
}

static void compare_orders(int argc, char** argv) {
    if (argc < 5 || (argc - 5) % 2)
        throw runtime_error("usage: review_periodic --compare snapshot threads index [name order ...]");
    omp_set_num_threads(stoi(argv[3]));
    Mat rhs;
    auto lhs = read_snapshot(argv[2], rhs);
    const int methods = 1 + (argc - 5) / 2;
    Mat reference;
    for (int slot = 0; slot < methods; ++slot) {
        const int method = (slot + stoi(argv[4])) % methods;
        Mat input, result;
        vector<int64_t> order;
        string name = "original";
        if (method) {
            name = argv[3 + 2 * method];
            order = read_order(argv[4 + 2 * method], lhs.rows);
            double start = omp_get_wtime();
            input = permute(lhs, order);
            metric(name + "_apply_ms", (omp_get_wtime() - start) * 1000);
        }
        double start = omp_get_wtime();
        RowSpGEMM<false, false>(method ? input : lhs, rhs, result,
                               multiplies<double>(), plus<double>(), "");
        metric(name + "_ms", (omp_get_wtime() - start) * 1000);
        // Histograms and checksums cannot replace exact comparison. Before the
        // original run, keep one reordered output as the reference.
        static vector<int64_t> reference_order;
        if (slot == 0) {
            std::swap(reference.rows, result.rows);
            std::swap(reference.cols, result.cols);
            std::swap(reference.nnz, result.nnz);
            reference.rowptr = result.rowptr;
            reference.colids = result.colids;
            reference.values = result.values;
            reference_order.resize(lhs.rows);
            for (int64_t row = 0; row < lhs.rows; ++row)
                reference_order[method ? order[row] : row] = row;
            continue;
        }
        if (result.nnz != reference.nnz) throw runtime_error("output nnz mismatch");
        int mismatch = 0;
        #pragma omp parallel for reduction(|:mismatch)
        for (int64_t row = 0; row < lhs.rows; ++row) {
            auto r = reference_order[method ? order[row] : row];
            auto a = result.rowptr[row], b = reference.rowptr[r];
            auto count = result.rowptr[row + 1] - a;
            if (count != reference.rowptr[r + 1] - b ||
                memcmp(result.colids + a, reference.colids + b, count * sizeof(int64_t)) ||
                memcmp(result.values + a, reference.values + b, count * sizeof(double)))
                mismatch = 1;
        }
        if (mismatch) throw runtime_error("output coordinate/value mismatch for " + name);
    }
    metric("nnz_C", reference.nnz);
    cout << "VALIDATION,PASS" << endl;
}

#ifndef REVIEW_PERIODIC_NO_MAIN
int main(int argc, char** argv) {
    try {
        if (argc >= 2 && string(argv[1]) == "--compare") {
            omp_set_dynamic(0);
            compare_orders(argc, argv);
            return 0;
        }
        if (argc == 5 && string(argv[1]) == "--make-order") {
            omp_set_num_threads(1);
            Mat rhs;
            auto lhs = read_snapshot(argv[2], rhs);
            auto order = flatten(groups(lhs, argv[3], "fresh"));
            ofstream output(argv[4]);
            for (auto row : order) output << row << '\n';
            output.close();
            if (!output) throw runtime_error("could not save permutation");
            return 0;
        }
        if (argc != 6)
            throw runtime_error("usage: review_periodic snapshot order pairs-or-dash checkpoint threads");
        omp_set_dynamic(0);
        const int threads = stoi(argv[5]);
        omp_set_num_threads(threads);
        Mat rhs;
        auto lhs = read_snapshot(argv[1], rhs);

        const string order_path = argv[2];
        if (string(argv[3]) != "-") {
            omp_set_num_threads(1);
            auto order = flatten(groups(lhs, argv[3], "fresh"));
            ofstream output(order_path + ".tmp");
            for (auto row : order) output << row << '\n';
            output.close();
            if (!output || rename((order_path + ".tmp").c_str(), order_path.c_str()))
                throw runtime_error("could not save permutation");
            omp_set_num_threads(threads);
        }

        Mat original, reordered, permuted;
        vector<int64_t> order;
        if (order_path != "-") {
            order = read_order(argv[2], lhs.rows);
            const double start = omp_get_wtime();
            permuted = permute(lhs, order);
            metric("apply_order_ms", (omp_get_wtime() - start) * 1000);
        }
        auto multiply = [&](const Mat& a, Mat& c, const char* label) {
            const double start = omp_get_wtime();
            RowSpGEMM<false, false>(a, rhs, c, multiplies<double>(), plus<double>(), "");
            metric(label, (omp_get_wtime() - start) * 1000);
        };
        const bool reordered_first = !order.empty() && stoi(argv[4]) % 2 != 0;
        if (reordered_first) multiply(permuted, reordered, "reordered_ms");
        multiply(lhs, original, "original_ms");
        if (!order.empty()) {
            if (!reordered_first) multiply(permuted, reordered, "reordered_ms");
            // Identical input order within each row yields identical hash output order.
            exact(reordered, original, order);
        }
        metric("nnz_C", original.nnz);
        cout << "VALIDATION,PASS" << endl;
        return 0;
    } catch (const exception& error) {
        cerr << "FAILED: " << error.what() << endl;
        return 1;
    }
}
#endif
