// Shared upstream clustering and the helpers; kernel is patched only in a copy.
#define DYNAMIC_POINT_NO_MAIN
#include "dynamic_point.cpp"

// Compare union of coordinates, treating missing/explicit zeros identically.
// CSR conversion suppresses |value| < 1e-6, hence the explicit absolute tolerance.
static void compare(const Mat& actual, const Mat& ref, const vector<int64_t>& order) {
  if(actual.rows!=ref.rows || actual.cols!=ref.cols || order.size()!=size_t(ref.rows))
    throw runtime_error("comparison dimensions");
  double worst=0;
  for(int64_t r=0;r<actual.rows;++r) {
    auto i=actual.rowptr[r], ie=actual.rowptr[r+1];
    auto j=ref.rowptr[order[r]], je=ref.rowptr[order[r]+1];
    while(i<ie || j<je) {
      double a=0,b=0;
      if(j==je || (i<ie && actual.colids[i]<ref.colids[j])) a=actual.values[i++];
      else if(i==ie || ref.colids[j]<actual.colids[i]) b=ref.values[j++];
      else { a=actual.values[i++]; b=ref.values[j++]; }
      double normalized=abs(a-b)/(1e-6+1e-10*abs(b));
      if(!isfinite(a) || !isfinite(b) || normalized>1) {
        cerr << setprecision(17) << "row " << order[r] << " actual " << a << " ref " << b
             << " absolute_error " << abs(a-b) << " normalized_error " << normalized << endl;
        throw runtime_error("numeric mismatch");
      }
      worst=max(worst,normalized);
    }
  }
  metric("max_normalized_error",worst);
}

static void check_layout(Layout& a, Mat& b, const Groups& g, const Mat& ref) {
  Layout c;
  HashSpGEMMVLCluster<false>(a,b,c,multiplies<double>(),plus<double>());
  Mat actual; csr_vlength_cluster2csr(actual,c); actual.sortIds();
  vector<int64_t> order;
  for(auto& kv:g) order.insert(order.end(),kv.second.begin(),kv.second.end());
  compare(actual,ref,order);
}

static void selftest() {
  // Signed dyadic fractions, empty rows, noncontiguous rows and varied cluster
  // sizes (including >8) against independent dense arithmetic, at 1 and 64t.
  const int n=32;
  vector<Triple<int64_t,double>> ta,tb,tc;
  vector<double> a(n*n,0),b(n*n,0),c(n*n,0);
  for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
    if(i%7!=0 && (i*13+j*7)%11<3) {
      a[i*n+j]=((i+j)%2?-0.5:0.75); ta.emplace_back(i,j,a[i*n+j]);
    }
    if((i*3+j*5)%7<3) {
      b[i*n+j]=((i+j)%3?-0.25:1.0); tb.emplace_back(i,j,b[i*n+j]);
    }
  }
  for(int i=0;i<n;++i) for(int j=0;j<n;++j) for(int k=0;k<n;++k)
    c[i*n+j]+=a[i*n+k]*b[k*n+j];
  for(int i=0;i<n;++i) for(int j=0;j<n;++j) if(c[i*n+j]!=0) tc.emplace_back(i,j,c[i*n+j]);
  Mat ma(ta.data(),ta.size(),n,n),mb(tb.data(),tb.size(),n,n),ref(tc.data(),tc.size(),n,n);
  Groups g; int cursor=0;
  for(int size:{1,2,3,8,15,3}) { int key=cursor; for(int k=0;k<size;++k) g[key].push_back((cursor++*13)%32); }
  Layout la(ma,g);
  vector<int64_t> identity(n); std::iota(identity.begin(),identity.end(),0);
  for(int threads:{1,64}) {
    omp_set_num_threads(threads);
    Mat row; RowSpGEMM<false,false>(ma,mb,row,multiplies<double>(),plus<double>(),""); row.sortIds();
    compare(row,ref,identity); check_layout(la,mb,g,ref);
  }
  cout << "SELFTEST,PASS,dense_oracle_signed_empty_rows_variable_noncontiguous_clusters" << endl;
}

static void small_value_test() {
  // A=[[1,5e-7],[1,1]], B=[[1e6,0],[1e6,0]]. The tiny input
  // contributes 0.5 to C[0,0] and must not be treated as padding zero.
  vector<Triple<int64_t,double>> ta={{0,0,1},{0,1,5e-7},{1,0,1},{1,1,1}};
  vector<Triple<int64_t,double>> tb={{0,0,1e6},{1,0,1e6}};
  vector<Triple<int64_t,double>> tc={{0,0,1000000.5},{1,0,2000000}};
  Mat a(ta.data(),4,2,2),b(tb.data(),2,2,2),ref(tc.data(),2,2,2);
  Groups g={{0,{0,1}}}; Layout l(a,g);
  for(int threads:{1,64}) {
    omp_set_num_threads(threads);
    Mat row; RowSpGEMM<false,false>(a,b,row,multiplies<double>(),plus<double>(),""); row.sortIds();
    compare(row,ref,{0,1}); check_layout(l,b,g,ref);
  }
  cout << "SMALL_VALUE_TEST,PASS,independent_expected_1000000.5" << endl;
}

int main(int argc,char** argv) {
  try {
    omp_set_dynamic(0);
    if(argc==2 && string(argv[1])=="--selftest") { omp_set_num_threads(1); selftest(); return 0; }
    if(argc==2 && string(argv[1])=="--small-value-test") { omp_set_num_threads(1); small_value_test(); return 0; }
    if(argc!=5) throw runtime_error("usage: static_corrected matrix pairs threads repetition");
    int threads=stoi(argv[3]),rep=stoi(argv[4]);
    omp_set_num_threads(threads);
    char text[]="text"; char* input[]={argv[0],text,argv[1],argv[1],nullptr};
    Mat a,b; SetInputMatricesAsCSR(a,b,input); a.sortIds(); b.sortIds();
    auto g=groups(a,argv[2],"static");
    double start=omp_get_wtime(); Layout layout(a,g);
    metric("layout_ms",(omp_get_wtime()-start)*1000);
    metric("fill",layout.calculate_average_fill_factor()); metric("nnz_A",a.nnz);
    {
      Mat ref; RowSpGEMM<false,false>(a,b,ref,multiplies<double>(),plus<double>(),""); ref.sortIds();
      check_layout(layout,b,g,ref); metric("nnz_C",ref.nnz);
      cout << "VALIDATION,PASS,full_entrywise_atol_1e-6_rtol_1e-10" << endl;
    }
    double sums[2]={0,0};
    for(int it=-1;it<10;++it) for(int slot=0;slot<2;++slot) {
      int method=(it+1+slot+rep)%2; double elapsed;
      if(method==0) {
        Mat c; start=omp_get_wtime();
        RowSpGEMM<false,false>(a,b,c,multiplies<double>(),plus<double>(),"");
        elapsed=(omp_get_wtime()-start)*1000;
      } else {
        Layout c; start=omp_get_wtime();
        HashSpGEMMVLCluster<false>(layout,b,c,multiplies<double>(),plus<double>());
        elapsed=(omp_get_wtime()-start)*1000;
      }
      if(it>=0) {
        sums[method]+=elapsed;
        cout << "SAMPLE," << (method==0?"row":"hier") << ',' << it << ',' << setprecision(17) << elapsed << endl;
      }
    }
    metric("row_mean_ms",sums[0]/10); metric("hier_mean_ms",sums[1]/10);
    return 0;
  } catch(const exception& e) { cerr << "FAILED: " << e.what() << endl; return 1; }
}
