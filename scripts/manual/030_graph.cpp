#include "029_graph.cpp"
#include <cmath>
#include <numeric>

extern "C" void run_graph(int mode,int n,const int* p,const int* e,
                          const int* inv,int src,double* out) {
    fill(out,out+n,0.);
    if(mode<3) {
        vector<int> result(n);
        graph(mode,n,p,e,inv,result.data());
        copy(result.begin(),result.end(),out);
    } else if(mode==3 || mode==4) {
        vector<int> q(n),level(n,-1);
        vector<double> paths(n);
        q[0]=src; level[src]=0; paths[src]=1;
        int tail=1;
        for(int i=0;i<tail;i++) {
            int u=q[i];
            for(int j=p[u];j<p[u+1];j++) {
                int v=e[j];
                if(level[v]<0) {level[v]=level[u]+1; q[tail++]=v;}
                if(mode==4 && level[v]==level[u]+1) paths[v]+=paths[u];
            }
        }
        if(mode==3) copy(level.begin(),level.end(),out);
        else for(int i=tail-1;i>0;--i) {
            int u=q[i];
            for(int j=p[u];j<p[u+1];j++) {
                int v=e[j];
                if(level[v]==level[u]+1) out[u]+=paths[u]/paths[v]*(1+out[v]);
            }
        }
    } else if(mode==5) {
        vector<int> q(n);
        fill(out,out+n,-1);
        for(int k=0;k<n;k++) {
            int root=inv[k];
            if(out[root]>=0) continue;
            q[0]=root; out[root]=k;
            int tail=1;
            for(int i=0;i<tail;i++)
                for(int j=p[q[i]];j<p[q[i]+1];j++) {
                    int v=e[j];
                    if(out[v]<0) {out[v]=k; q[tail++]=v;}
                }
        }
    } else if(mode==6) {
        vector<double> share(n);
        fill(out,out+n,1./n);
        for(int it=0;it<20;it++) {
            double sink=0;
            for(int i=0;i<n;i++) {
                int deg=p[i+1]-p[i];
                if(deg) share[i]=out[i]/deg;
                else sink+=out[i];
            }
            for(int i=0;i<n;i++) {
                double sum=0;
                for(int j=p[i];j<p[i+1];j++) sum+=share[e[j]];
                out[i]=(.15+.85*sink)/n+.85*sum;
            }
        }
    } else {
        // Scan the smaller neighbor list once per edge, then divide by three.
        vector<int> marks(n,-1);
        for(int i=0;i<n;i++) {
            int u=inv[i];
            for(int j=p[u];j<p[u+1];j++) marks[e[j]]=i;
            for(int j=p[u];j<p[u+1];j++) {
                int v=e[j];
                if(p[v+1]-p[v]>p[u+1]-p[u] ||
                   (p[v+1]-p[v]==p[u+1]-p[u] && v>u)) continue;
                for(int k=p[v];k<p[v+1];k++)
                    if(marks[e[k]]==i) out[0]++;
            }
        }
        out[0]/=3;
    }
}
