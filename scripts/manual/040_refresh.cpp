#include "039_cpu.cpp"

extern "C" double order(int n,const int* ptr,int* ids,int* inv) {
    double start=omp_get_wtime();
    std::vector<int> offsets(n+1);
    for(int i=0;i<n;i++) ++offsets[n-(ptr[i+1]-ptr[i])];
    for(int i=1;i<=n;i++) offsets[i]+=offsets[i-1];
    for(int i=0;i<n;i++) {
        int j=offsets[n-1-(ptr[i+1]-ptr[i])]++;
        ids[j]=i;
        inv[i]=j;
    }
    return 1000*(omp_get_wtime()-start);
}

extern "C" double relocate(int n,int threads,const int* ptr,const int* col,
                           const int* ids,const int* inv,int* dest,int* adj) {
    double start=omp_get_wtime();
    dest[0]=0;
    for(int i=0;i<n;i++) dest[i+1]=dest[i]+ptr[ids[i]+1]-ptr[ids[i]];
    #pragma omp parallel for schedule(static,64) num_threads(threads)
    for(int i=0;i<n;i++) {
        int u=ids[i];
        for(int j=ptr[u];j<ptr[u+1];j++) adj[dest[i]+(j-ptr[u])]=inv[col[j]];
    }
    return 1000*(omp_get_wtime()-start);
}
