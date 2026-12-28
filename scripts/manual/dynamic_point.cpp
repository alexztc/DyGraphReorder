// Reuse the original clustering and kernels without editing upstream sources.
#define main upstream_hierarchical_main
#include "../../clusterwise-spgemm/sample/HierarchicalClusterSpGEMM.cpp"
#undef main
#include <iomanip>
#include <stdexcept>

using Mat = CSR<int64_t, double>;
using Layout = CSR_VlengthCluster<int64_t, double>;
using Groups = map<int64_t, vector<int64_t>>;

static void metric(const string& key, double value) {
  cout << "METRIC," << key << ',' << setprecision(17) << value << endl;
}

static Groups groups(Mat& a, const char* path, const string& tag) {
  double t = omp_get_wtime();
  ifstream f(path);
  if (!f) throw runtime_error("cannot read candidates");
  map<pair<int64_t,int64_t>,double> pairs;
  int64_t u,v; double s;
  while (f >> u >> v >> s) {
    if (u<0 || v<0 || u>=a.rows || v>=a.rows || u==v || !isfinite(s))
      throw runtime_error("invalid candidate");
    pairs.emplace(make_pair(u,v),s);
  }
  if (!f.eof() || pairs.empty()) throw runtime_error("malformed/empty candidates");
  metric(tag+"_pairs_read_ms", (omp_get_wtime()-t)*1000);
  if (!sims.empty()) throw runtime_error("unexpected residual priority queue");
  t = omp_get_wtime();
  auto g = hierachical_clustering_v0(a,pairs,8);
  metric(tag+"_clustering_ms",(omp_get_wtime()-t)*1000);
  vector<int> seen(a.rows,0);
  for (auto& c:g) for (auto r:c.second) {
    if (r<0 || r>=a.rows || ++seen[r]!=1) throw runtime_error("invalid partition");
  }
  for (auto x:seen) if (x!=1) throw runtime_error("partition misses row");
  metric(tag+"_clusters",g.size());
  return g;
}

// Full entrywise check in original vertex IDs. Conversion alone leaves rows
// in cluster order, so explicitly apply the cluster-to-original-row mapping.
static void validate(Layout& a, Mat& b, const Groups& g, const Mat& reference) {
  Layout c;
  HashSpGEMMVLCluster<false>(a,b,c,multiplies<double>(),plus<double>());
  Mat actual;
  csr_vlength_cluster2csr(actual,c);
  actual.sortIds();
  if(actual.rows!=reference.rows || actual.cols!=reference.cols || actual.nnz!=reference.nnz) {
    cerr << "actual rows/cols/nnz: " << actual.rows << '/' << actual.cols << '/' << actual.nnz
         << "; reference: " << reference.rows << '/' << reference.cols << '/' << reference.nnz << endl;
    throw runtime_error("output shape/nnz mismatch");
  }
  int64_t r=0;
  for(const auto& cluster:g) for(auto original:cluster.second) {
    auto x=actual.rowptr[r], xe=actual.rowptr[r+1];
    auto y=reference.rowptr[original], ye=reference.rowptr[original+1];
    if(xe-x!=ye-y) throw runtime_error("output row nnz mismatch");
    for(;x<xe;++x,++y)
      if(actual.colids[x]!=reference.colids[y] || actual.values[x]!=reference.values[y])
        throw runtime_error("output coordinate/value mismatch");
    ++r;
  }
}

#ifndef DYNAMIC_POINT_NO_MAIN
int main(int argc,char** argv) {
  try {
    if(argc!=6 && argc!=7) throw runtime_error("usage: dynamic_point A0 At pairs0 pairst repetition_id [threads]");
    int threads=argc==7?stoi(argv[6]):64;
    if(threads<1) throw runtime_error("threads must be positive");
    omp_set_dynamic(0); omp_set_num_threads(threads);
    metric("threads",threads);
    Mat a0,at;
    char text[]="text";
    char* input[]={argv[0],text,argv[1],argv[2],nullptr};
    SetInputMatricesAsCSR(a0,at,input);
    a0.sortIds(); at.sortIds();
    if(a0.rows!=at.rows || at.rows!=at.cols) throw runtime_error("fixed square vertex universe required");
    auto old=groups(a0,argv[3],"old");
    auto fresh=groups(at,argv[4],"fresh");
    if(string(argv[1])==string(argv[2]) && string(argv[3])==string(argv[4])) {
      if(old!=fresh) throw runtime_error("zero-update partition mismatch");
      cout << "ZERO_UPDATE_CONTROL,PASS,identical_partitions" << endl;
    }
    double t=omp_get_wtime();
    Layout stale_a(at,old);
    metric("stale_layout_refresh_ms",(omp_get_wtime()-t)*1000);
    t=omp_get_wtime();
    Layout fresh_a(at,fresh);
    metric("fresh_layout_build_ms",(omp_get_wtime()-t)*1000);
    metric("stale_fill",stale_a.calculate_average_fill_factor());
    metric("fresh_fill",fresh_a.calculate_average_fill_factor());
    metric("nnz_A0",a0.nnz); metric("nnz_At",at.nnz);
    {
      Mat ref;
      RowSpGEMM<false,false>(at,at,ref,multiplies<double>(),plus<double>(),"");
      ref.sortIds();
      if(string(argv[1]).find("regression.mtx")!=string::npos) {
        if(ref.rows!=4 || ref.cols!=4 || ref.nnz!=16) throw runtime_error("dense oracle shape failure");
        for(int r=0;r<4;++r) {
          if(ref.rowptr[r]!=r*4 || ref.rowptr[r+1]!=(r+1)*4) throw runtime_error("dense oracle row failure");
          for(int j=0;j<4;++j)
            if(ref.colids[r*4+j]!=j || ref.values[r*4+j]!=4.0) throw runtime_error("dense oracle value failure");
        }
        cout << "DENSE_ORACLE,PASS" << endl;
      }
      validate(stale_a,at,old,ref);
      validate(fresh_a,at,fresh,ref);
      metric("nnz_C",ref.nnz);
      cout << "VALIDATION,PASS,full_entrywise_after_row_mapping" << endl;
    }
    // One warmup each, then ten interleaved measured kernels; rotate order
    // across iterations and outer processes. Allocation is timed; freeing and
    // validation are not, matching the upstream timed loop's boundary.
    const char* names[]={"row","stale","fresh"};
    double totals[3]={0,0,0};
    int rep=stoi(argv[5]);
    for(int iteration=-1;iteration<10;++iteration) {
      for(int slot=0;slot<3;++slot) {
        int method=(slot+iteration+1+rep)%3;
        double elapsed;
        if(method==0) {
          Mat c; t=omp_get_wtime();
          RowSpGEMM<false,false>(at,at,c,multiplies<double>(),plus<double>(),"");
          elapsed=(omp_get_wtime()-t)*1000;
        } else {
          Layout c; t=omp_get_wtime();
          auto& layout=method==1?stale_a:fresh_a;
          HashSpGEMMVLCluster<false>(layout,at,c,multiplies<double>(),plus<double>());
          elapsed=(omp_get_wtime()-t)*1000;
        }
        if(iteration>=0) {
          totals[method]+=elapsed;
          cout << "SAMPLE," << names[method] << ',' << iteration << ','
               << setprecision(17) << elapsed << endl;
        }
      }
    }
    for(int i=0;i<3;++i) metric(string(names[i])+"_mean_ms",totals[i]/10);
    return 0;
  } catch(const exception& e) { cerr << "FAILED: " << e.what() << endl; return 1; }
}
#endif
