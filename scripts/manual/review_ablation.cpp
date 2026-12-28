#define DYNAMIC_POINT_NO_MAIN
#include "dynamic_point.cpp"

static vector<int64_t> flatten(const Groups& g) {
  vector<int64_t> p; for(auto& kv:g) p.insert(p.end(),kv.second.begin(),kv.second.end()); return p;
}
static void exact(const Mat& actual,const Mat& reference,const vector<int64_t>& order) {
  if(actual.rows!=reference.rows||actual.cols!=reference.cols||actual.nnz!=reference.nnz)
    throw runtime_error("exact shape/nnz mismatch");
  for(int64_t r=0;r<actual.rows;++r) {
    auto x=actual.rowptr[r],end=actual.rowptr[r+1],y=reference.rowptr[order[r]];
    if(end-x!=reference.rowptr[order[r]+1]-y) throw runtime_error("exact row size mismatch");
    for(;x<end;++x,++y) if(actual.colids[x]!=reference.colids[y]||actual.values[x]!=reference.values[y])
      throw runtime_error("exact value mismatch");
  }
}
static Mat permute(const Mat& a,const vector<int64_t>& p) {
  vector<Triple<int64_t,double>> t; t.reserve(a.nnz);
  for(int64_t r=0;r<a.rows;++r) for(auto j=a.rowptr[p[r]];j<a.rowptr[p[r]+1];++j)
    t.emplace_back(r,a.colids[j],a.values[j]);
  Mat result(t.data(),t.size(),a.rows,a.cols); result.sortIds(); return result;
}
static void oracle() {
  vector<Triple<int64_t,double>> ta={{0,0,1},{0,2,1},{2,0,1},{2,1,1}};
  vector<Triple<int64_t,double>> tb={{0,0,1},{0,2,1},{1,2,1},{2,0,1}};
  vector<Triple<int64_t,double>> tc={{0,0,2},{0,2,1},{2,0,1},{2,2,2}};
  Mat a(ta.data(),ta.size(),3,4),b(tb.data(),tb.size(),4,3),ref(tc.data(),tc.size(),3,3);
  Groups g={{0,{2,0}},{1,{1}}};auto p=flatten(g);Mat ap=permute(a,p);
  {Mat c;RowSpGEMM<false,false>(ap,b,c,multiplies<double>(),plus<double>(),"");c.sortIds();exact(c,ref,p);}
  Layout l(a,g);validate(l,b,g,ref);
  cout<<"RECTANGULAR_ORACLE,PASS"<<endl;
}
static void locality(const Mat& a,const Mat& b,const vector<int64_t>& p,const string& tag) {
  double total=0,unique=0,jaccard=0;int windows=0,pairs=0;
  const int stride=max<int64_t>(1,(a.rows+8*4096-1)/(8*4096));
  for(int64_t start=0;start<a.rows;start+=8*stride) {
    unordered_set<int64_t> seen;
    for(auto r=start;r<min<int64_t>(start+8,a.rows);++r)
      for(auto j=a.rowptr[p[r]];j<a.rowptr[p[r]+1];++j) {
        auto k=a.colids[j];double bytes=16.0*(b.rowptr[k+1]-b.rowptr[k])+8;
        total+=bytes;if(seen.insert(k).second)unique+=bytes;
      }
    ++windows;
    if(start+1<a.rows) {
      auto x=a.rowptr[p[start]],xe=a.rowptr[p[start]+1],y=a.rowptr[p[start+1]],ye=a.rowptr[p[start+1]+1];
      int64_t inter=0,den=(xe-x)+(ye-y);
      while(x<xe&&y<ye) {if(a.colids[x]==a.colids[y]) {++inter;++x;++y;}else if(a.colids[x]<b.rows&&a.colids[x]<a.colids[y])++x;else ++y;}
      jaccard+=den-inter?double(inter)/(den-inter):0; ++pairs;
    }
  }
  metric(tag+"_window8_unique_B_bytes",unique/windows);
  metric(tag+"_window8_B_byte_reuse",unique?total/unique:0);
  metric(tag+"_adjacent_Jaccard",pairs?jaccard/pairs:0);
  metric(tag+"_sampled_windows",windows);
}
#ifndef REVIEW_ABLATION_NO_MAIN
int main(int argc,char** argv) {try {
  omp_set_dynamic(0);omp_set_num_threads(1);
  if(argc==2&&string(argv[1])=="--selftest") {oracle();return 0;}
  const bool row_only=argc==6&&string(argv[5])=="--row-only";
  if(argc!=5&&!row_only)throw runtime_error("usage: review_ablation A B pairs rep [--row-only]");
  int rep=stoi(argv[4]);char text[]="text";char* input[]={argv[0],text,argv[1],argv[2],nullptr};
  Mat a,b;SetInputMatricesAsCSR(a,b,input);a.sortIds();b.sortIds();
  if(a.cols!=b.rows||a.rows!=b.cols||a.nnz!=b.nnz)throw runtime_error("A/B transpose shape");
  // Verify that B is exactly the transpose of A, including values.
  for(int64_t r=0;r<a.rows;++r)for(auto j=a.rowptr[r];j<a.rowptr[r+1];++j){
    auto k=a.colids[j];auto lo=b.colids+b.rowptr[k],hi=b.colids+b.rowptr[k+1];auto hit=lower_bound(lo,hi,r);
    if(hit==hi||*hit!=r||b.values[hit-b.colids]!=a.values[j]||a.values[j]!=1.0)throw runtime_error("transpose/unit-value mismatch");
  }
  auto g=groups(a,argv[3],"fresh");auto order=flatten(g);
  vector<int64_t> identity(a.rows);std::iota(identity.begin(),identity.end(),0);
  double t=omp_get_wtime();Mat ap=permute(a,order);metric("permute_ms",1000*(omp_get_wtime()-t));
  std::unique_ptr<Layout> layout;
  if(!row_only) {
    t=omp_get_wtime();layout=std::make_unique<Layout>(a,g);metric("layout_ms",1000*(omp_get_wtime()-t));
    metric("fill",layout->calculate_average_fill_factor());
  }
  metric("LHS_rows",a.rows);metric("LHS_cols",a.cols);metric("nnz_A",a.nnz);
  metric("RHS_CSR_bytes",8.0*(b.rows+1)+16.0*b.nnz);
  metric("threads",omp_get_max_threads());locality(a,b,identity,"original");locality(a,b,order,"reordered");
  {Mat ref;RowSpGEMM<false,false>(a,b,ref,multiplies<double>(),plus<double>(),"");ref.sortIds();metric("nnz_C",ref.nnz);
   {Mat c;RowSpGEMM<false,false>(ap,b,c,multiplies<double>(),plus<double>(),"");c.sortIds();exact(c,ref,order);}
   if(layout)validate(*layout,b,g,ref);}
  cout<<(row_only?"VALIDATION,PASS,exact_row_reordered":"VALIDATION,PASS,exact_row_reordered_and_cluster")<<endl;
  const char* names[]={"row","reordered_row","cluster"};double sums[3]={0,0,0};
  const int methods=row_only?2:3;
  for(int it=-1;it<10;++it)for(int slot=0;slot<methods;++slot){int method=(it+1+rep+slot)%methods;double elapsed;
    if(method==2){Layout c;t=omp_get_wtime();HashSpGEMMVLCluster<false>(*layout,b,c,multiplies<double>(),plus<double>());elapsed=1000*(omp_get_wtime()-t);}
    else {Mat c;t=omp_get_wtime();RowSpGEMM<false,false>(method==0?a:ap,b,c,multiplies<double>(),plus<double>(),"");elapsed=1000*(omp_get_wtime()-t);}
    if(it>=0){sums[method]+=elapsed;cout<<"SAMPLE,"<<names[method]<<','<<it<<','<<setprecision(17)<<elapsed<<endl;}
  }
  for(int k=0;k<methods;++k)metric(string(names[k])+"_mean_ms",sums[k]/10);
  return 0;
}catch(const exception&e){cerr<<"FAILED: "<<e.what()<<endl;return 1;}}
#endif
