#include <algorithm>
#include <numeric>
#include <vector>
#include <omp.h>
using namespace std;

struct Store {
    vector<vector<int>> rows;
    vector<int> id, pos;
};

extern "C" Store* create_store() { return new Store(); }
extern "C" void free_store(Store* g) { delete g; }

// Modes: original, rebuilt degree, frozen degree, local degree repair.
extern "C" long long update(Store* g,int mode,int n,int* p,int* e,int* dirty,int count,int step) {
    auto& rows=g->rows;
    auto& id=g->id;
    auto& pos=g->pos;
    auto degree=[&](int v){return p[v+1]-p[v];};
    vector<int> work(dirty,dirty+count);
    if(step==0 || mode==1) {
        rows.resize(n);
        id.resize(n);
        pos.resize(n);
        iota(id.begin(),id.end(),0);
        if(mode) stable_sort(id.begin(),id.end(),[&](int x,int y){return degree(x)>degree(y);});
        for(int i=0;i<n;i++) pos[id[i]]=i;
        work=id;
    } else if(mode==3) {
        vector<int> moved;
        for(int k=0;k<count;k++) {
            int v=dirty[k], j=pos[v];
            int dst=j;
            if(j && degree(v)>degree(id[j-1])) dst=j-1;
            else if(j+1<n && degree(v)<degree(id[j+1])) dst=j+1;
            if(dst==j) continue;
            moved.push_back(v);
            moved.push_back(id[dst]);
            swap(id[j],id[dst]);
            pos[id[j]]=j;
            pos[id[dst]]=dst;
        }
        // Every current neighbor also stores a physical ID of the moved vertex.
        for(int v:moved) {
            work.push_back(v);
            work.insert(work.end(),e+p[v],e+p[v+1]);
        }
        sort(work.begin(),work.end());
        work.erase(unique(work.begin(),work.end()),work.end());
    }
    long long written=0;
    for(int v:work) {
        auto& r=rows[pos[v]];
        r.resize(degree(v));
        for(int j=p[v];j<p[v+1];j++) r[j-p[v]]=pos[e[j]];
        written+=r.size();
    }
    return written;
}

extern "C" int audit(Store* g,int n,int* p,int* e) {
    for(int v=0;v<n;v++) {
        auto& r=g->rows[g->pos[v]];
        if(g->id[g->pos[v]]!=v || int(r.size())!=p[v+1]-p[v]) return 0;
        for(int j=p[v];j<p[v+1];j++)
            if(g->id[r[j-p[v]]]!=e[j]) return 0;
    }
    return 1;
}

extern "C" void mixed(Store* g,int src,int threads,int mix,double* result) {
    auto& rows=g->rows;
    auto& pos=g->pos;
    int n=rows.size();
    vector<int> q(n),seen(n+1,-1);
    vector<double> share(n);
    // Each mix includes BFS, CC, PageRank, MIS and greedy coloring.
    for(int k=0;k<5;k++) {
        if(mix>=3 && k!=mix-3) continue;
        double* out=result+n*k;
        int reps=(mix==1 && k==2) || (mix==2 && k==0) ? 6 : 1;
        for(int repeat=0;repeat<reps;repeat++) {
            fill(out,out+n,-1.);
            if(k<2) {
                for(int t=0;t<(k?n:1);t++) {
                    int root=pos[k?t:src];
                    if(out[root]>=0) continue;
                    out[root]=t;
                    q[0]=root;
                    int tail=1;
                    for(int j=0;j<tail;j++) {
                        int u=q[j];
                        for(int v:rows[u]) if(out[v]<0) {
                            out[v]=k?t:out[u]+1;
                            q[tail++]=v;
                        }
                    }
                }
            } else if(k==2) {
                fill(out,out+n,1./n);
                for(int it=0;it<20;it++) {
                    double sink=0;
                    #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:sink)
                    for(int u=0;u<n;u++) {
                        if(rows[u].empty()) sink+=out[u];
                        else share[u]=out[u]/rows[u].size();
                    }
                    #ifdef PR_CHUNK
                    #pragma omp parallel for num_threads(threads) schedule(static, PR_CHUNK)
                    #else
                    #pragma omp parallel for num_threads(threads) schedule(static)
                    #endif
                    for(int u=0;u<n;u++) {
                        double sum=0;
                        for(int v:rows[u]) sum+=share[v];
                        out[u]=(.15+.85*sink)/n+.85*sum;
                    }
                }
            } else for(int t=0;t<n;t++) {
                int u=pos[t];
                if(k==3) {
                    if(out[u]>=0) continue;
                    out[u]=1;
                    for(int v:rows[u]) out[v]=0;
                } else {
                    for(int v:rows[u]) if(out[v]>=0) seen[int(out[v])]=t;
                    int c=0;
                    while(seen[c]==t) c++;
                    out[u]=c;
                }
            }
        }
    }
}

extern "C" void positions(Store* g,int* p) {copy(g->pos.begin(),g->pos.end(),p);}
