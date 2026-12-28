#include <algorithm>
#include <omp.h>
#include <vector>

extern "C" double measure(int k,int n,int threads,const int* ptr,const int* col,
                          const int* ids,const int* cuts,double* out) {
    std::vector<double> tmp(n);
    double t=omp_get_wtime();
    for(int i=0;i<n;i++) out[i]=k==0 ? 1./n : ids[i];
    int change=0;
    double sink=0;
    #pragma omp parallel num_threads(threads)
    {
        int tid=omp_get_thread_num();
        int lo=cuts[tid],hi=cuts[tid+1];
        if(omp_get_num_threads()!=threads) __builtin_trap();
        for(int it=0;;++it) {
            if(k==0) {
                #pragma omp single
                sink=0;
                #pragma omp for reduction(+:sink) schedule(static)
                for(int u=0;u<n;u++) {
                    int d=ptr[u+1]-ptr[u];
                    if(d) tmp[u]=out[u]/d;
                    else sink+=out[u];
                }
                for(int u=lo;u<hi;u++) {
                    double sum=0;
                    for(int j=ptr[u];j<ptr[u+1];j++) sum+=tmp[col[j]];
                    out[u]=(.15+.85*sink)/n+.85*sum;
                }
                #pragma omp barrier
                if(it==19) break;
            } else if(k==1) {
                #pragma omp single
                change=0;
                int local=0;
                for(int u=lo;u<hi;u++) {
                    double x=out[u];
                    for(int j=ptr[u];j<ptr[u+1];j++) x=std::min(x,out[col[j]]);
                    tmp[u]=x;
                    local|=x!=out[u];
                }
                #pragma omp atomic update
                change|=local;
                #pragma omp barrier
                if(!change) break;
                std::copy(tmp.begin()+lo,tmp.begin()+hi,out+lo);
                #pragma omp barrier
            } else {
                for(int u=lo;u<hi;u++) {
                    double sum=0;
                    for(int j=ptr[u];j<ptr[u+1];j++) sum+=ids[col[j]];
                    out[u]=sum;
                }
                break;
            }
        }
    }
    return 1000*(omp_get_wtime()-t);
}
