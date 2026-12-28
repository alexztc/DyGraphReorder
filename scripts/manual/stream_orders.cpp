#define REVIEW_PERIODIC_NO_MAIN
#include "review_periodic.cpp"
#include <random>

using Order = vector<int64_t>;

static double elapsed(double start) {
    return (omp_get_wtime() - start) * 1000;
}

// Preserve the order inside each input row so hash probing is reproducible.
static void gather(const Mat& a, const Order& p, Mat& out) {
    out.rowptr[0] = 0;
    for (int64_t i = 0; i < a.rows; ++i)
        out.rowptr[i+1] = out.rowptr[i] + a.rowptr[p[i]+1] - a.rowptr[p[i]];
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < a.rows; ++i) {
        auto begin = a.rowptr[p[i]], end = a.rowptr[p[i]+1];
        copy(a.colids + begin, a.colids + end, out.colids + out.rowptr[i]);
        copy(a.values + begin, a.values + end, out.values + out.rowptr[i]);
    }
}

// Choose the longest RHS row touched by each LHS row. A local update
// deliberately keeps old choices for rows with unchanged column sets.
static Order group_rows(const Mat& a, const Mat& b, const Order& changed,
                        const Order& tie_order, Order& keys) {
    #pragma omp parallel for schedule(static)
    for (size_t k = 0; k < changed.size(); ++k) {
        auto i = changed[k];
        int64_t longest = -1;
        keys[i] = b.rows;
        for (auto j = a.rowptr[i]; j < a.rowptr[i+1]; ++j) {
            auto v = a.colids[j];
            auto length = b.rowptr[v+1] - b.rowptr[v];
            if (length > longest) {
                longest = length;
                keys[i] = v;
            }
        }
    }
    Order offsets(b.rows + 2), result(a.rows);
    for (auto v : keys) ++offsets[v+1];
    partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    for (auto row : tie_order) result[offsets[keys[row]]++] = row;
    return result;
}

static void check(const Mat& result, const Mat& ref, const Order& order, const Order& inverse) {
    if (result.nnz != ref.nnz || result.rows != ref.rows || result.cols != ref.cols)
        throw runtime_error("product dimensions differ");
    int bad = 0;
    #pragma omp parallel for reduction(|:bad)
    for (int64_t i = 0; i < result.rows; ++i) {
        auto r = inverse[order[i]];
        auto x = result.rowptr[i], y = ref.rowptr[r];
        auto n = result.rowptr[i+1] - x;
        if (n != ref.rowptr[r+1] - y ||
            memcmp(result.colids + x, ref.colids + y, n * sizeof(int64_t)) ||
            memcmp(result.values + x, ref.values + y, n * sizeof(double))) bad = 1;
    }
    if (bad) throw runtime_error("product differs after row mapping");
}

struct OnlinePolicy {
    Order ties;
    int choice = 0;
    double scores[3] = {};

    void run(int policy, int step, unsigned seed, Mat& a, Mat& rhs,
             const Order& identity, const Mat& reference) {
        const double start = omp_get_wtime();
        int phase = step % 32;
        bool probe = policy == 3 && phase < 3;
        if (probe && phase == 0) fill(scores, scores+3, 0.);
        double validation = 0;
        int used = probe ? 3 : (policy == 3 ? choice : policy);
        Order full;
        unique_ptr<Mat> reordered;
        for (int call = 0; call < 4; ++call) {
            int mode = probe ? (call == 3 ? 0 : (call+phase)%3) : used;
            double setup = omp_get_wtime();
            if (mode && (probe || call == 0)) {
                if (ties.empty()) {
                    ties = identity;
                    mt19937 rng(seed);
                    shuffle(ties.begin(), ties.end(), rng);
                }
                if (mode == 2) {
                    Order keys(a.rows);
                    full = group_rows(a, rhs, identity, ties, keys);
                }
                reordered = make_unique<Mat>(a.nnz, a.rows, a.cols);
                gather(a, mode == 1 ? ties : full, *reordered);
            }
            double prep = elapsed(setup);
            Mat c;
            double t = omp_get_wtime();
            RowSpGEMM<false,false>(mode ? *reordered : a, rhs, c,
                                   multiplies<double>(), plus<double>(), "");
            double kernel = elapsed(t);
            if (probe && call < 3) scores[mode] += prep + 4*kernel;
            t = omp_get_wtime();
            check(c, reference, mode == 0 ? identity : (mode == 1 ? ties : full), identity);
            validation += elapsed(t);
        }
        if (probe && phase == 2) {
            choice = min_element(scores, scores+3) - scores;
            if (scores[0] <= 1.03*scores[choice]) choice = 0;
        }
        reordered.reset();
        double duration = elapsed(start) - validation;
        cout << setprecision(15) << "ONLINE," << policy << ',' << used << ',' << duration
             << ',' << reference.nnz << '\n';
    }
};

#ifndef STREAM_NO_MAIN
int main(int argc, char** argv) {
    try {
        if (argc != 4 && argc != 5) throw runtime_error("usage: stream_orders threads repeats seed [fast]");
        bool fast = argc == 5 && string(argv[4]) == "fast";
        omp_set_dynamic(0);
        omp_set_num_threads(stoi(argv[1]));
        int repeats = stoi(argv[2]);
        mt19937 rng(stoul(argv[3]));
        string folder;
        Order identity, random_order, local_keys, frozen, frozen_gp, periodic;
        int step = 0;
        OnlinePolicy policies[4];
        while (getline(cin, folder)) {
            Mat rhs;
            auto a = read_snapshot((folder + "/matrix.f64").c_str(), rhs);
            if (argc == 5 && string(argv[4]) == "online") {
                if (!step) {
                    identity.resize(a.rows);
                    std::iota(identity.begin(), identity.end(), 0);
                }
                if (int64_t(identity.size()) != a.rows) throw runtime_error("row count changed");
                Mat ref;
                RowSpGEMM<false,false>(a, rhs, ref, multiplies<double>(), plus<double>(), "");
                for (int slot = 0; slot < 4; ++slot) {
                    int policy = (slot + step) % 4;
                    policies[policy].run(policy, step, stoul(argv[3]), a, rhs, identity, ref);
                }
                cout << "PASS," << ++step << endl;
                continue;
            }
            ifstream delta(folder + "/changed.bin", ios::binary | ios::ate);
            if (!delta || delta.tellg() % sizeof(int64_t)) throw runtime_error("invalid delta");
            Order changed(delta.tellg() / sizeof(int64_t));
            delta.seekg(0);
            delta.read(reinterpret_cast<char*>(changed.data()), changed.size() * sizeof(int64_t));
            if (!delta || any_of(changed.begin(), changed.end(), [&](auto r){return r<0 || r>=a.rows;}))
                throw runtime_error("invalid changed row");
            map<string, double> setup;
            if (step == 0) {
                identity.resize(a.rows);
                std::iota(identity.begin(), identity.end(), 0);
                double t = omp_get_wtime();
                random_order = identity;
                shuffle(random_order.begin(), random_order.end(), rng);
                setup["random"] = elapsed(t);
                local_keys.resize(a.rows);
                if (changed != identity) throw runtime_error("first snapshot requires all keys");
            }
            if (a.rows != int64_t(identity.size())) throw runtime_error("row universe changed");
            double t = omp_get_wtime();
            auto local = group_rows(a, rhs, changed, random_order, local_keys);
            setup["local"] = elapsed(t) + setup["random"];
            t = omp_get_wtime();
            Order keys(a.rows);
            auto full = group_rows(a, rhs, identity, random_order, keys);
            setup["full"] = elapsed(t) + setup["random"];
            if (step == 0) {
                if (local != full) throw runtime_error("initial groups differ");
                frozen = full;
                setup["frozen"] = setup["full"];
            }
            if (step % 8 == 0) {
                periodic = full;
                setup["period8"] = setup["full"];
            }
            auto gp = fast ? Order{} : read_order((folder + "/gp.txt").c_str(), a.rows);
            if (step == 0) frozen_gp = gp;
            vector<pair<string, const Order*>> methods = {
                {"original", &identity}, {"random", &random_order}, {"frozen", &frozen},
                {"local", &local}, {"full", &full}, {"gp", &gp}, {"frozen_gp", &frozen_gp},
                {"period8", &periodic}};
            if (fast) methods = {{"original", &identity}, {"random", &random_order}, {"full", &full}};
            for (int rep = -1; rep < repeats; ++rep) {
                unique_ptr<Mat> ref;
                Order inverse(a.rows);
                for (size_t slot = 0; slot < methods.size(); ++slot) {
                    auto [name, p] = methods[(slot + step + rep + methods.size()) % methods.size()];
                    unique_ptr<Mat> permuted;
                    double apply = 0;
                    if (name != "original") {
                        t = omp_get_wtime();
                        permuted = make_unique<Mat>(a.nnz, a.rows, a.cols);
                        gather(a, *p, *permuted);
                        apply = elapsed(t);
                    }
                    auto c = make_unique<Mat>();
                    t = omp_get_wtime();
                    RowSpGEMM<false,false>(permuted ? *permuted : a, rhs, *c,
                                           multiplies<double>(), plus<double>(), "");
                    double kernel = elapsed(t);
                    cout << setprecision(15) << "SAMPLE," << rep << ',' << name << ','
                         << setup[name] << ',' << apply << ',' << kernel << ',' << c->nnz << '\n';
                    if (ref) check(*c, *ref, *p, inverse);
                    else {
                        ref = move(c);
                        for (int64_t i = 0; i < a.rows; ++i) inverse[(*p)[i]] = i;
                    }
                }
            }
            cout << "PASS," << ++step << endl;
        }
    } catch (const exception& e) {
        cerr << e.what() << endl;
        return 1;
    }
}
#endif
