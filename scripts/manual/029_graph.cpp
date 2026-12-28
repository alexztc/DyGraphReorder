#include <algorithm>
#include <vector>
#include <queue>
using namespace std;

extern "C" void graph(int mode,int n,const int* ptr,const int* col,
                      const int* order,int* out) {
    if (mode==0) {
        // Peel vertices in increasing residual degree.
        using Pair=pair<int,int>;
        priority_queue<Pair,vector<Pair>,greater<Pair>> heap;
        vector<int> deg(n);
        for(int i=0;i<n;i++) {
            deg[i]=ptr[i+1]-ptr[i];
            heap.emplace(deg[i],i);
        }
        int core=0;
        while(!heap.empty()) {
            auto [d,u]=heap.top();
            heap.pop();
            if(deg[u]!=d) continue;
            out[u]=core=max(core,d);
            deg[u]=-1;
            for(int j=ptr[u];j<ptr[u+1];j++) {
                int v=col[j];
                if(deg[v]>0) heap.emplace(--deg[v],v);
            }
        }
        return;
    }
    fill(out,out+n,-1);
    vector<int> seen(n+1,-1);
    for(int i=0;i<n;i++) {
        int u=order[i];
        if(mode==1) {
            if(out[u]!=-1) continue;
            out[u]=1;
            for(int j=ptr[u];j<ptr[u+1];j++) out[col[j]]=0;
        } else {
            for(int j=ptr[u];j<ptr[u+1];j++) {
                int color=out[col[j]];
                if(color>=0) seen[color]=i;
            }
            int c=0;
            while(seen[c]==i) ++c;
            out[u]=c;
        }
    }
}
