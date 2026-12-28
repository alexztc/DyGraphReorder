#include "040_refresh.cpp"

// Stable bins in descending degree. HubSort preserves cold vertex order.
extern "C" void layout(int mode,int n,const int* p,int* ids,int* inv) {
    double mean=double(p[n])/n;
    std::vector<int> bucket(n),offset(mode==2?n+2:9);
    for(int u=0;u<n;u++) {
        int d=p[u+1]-p[u],b=0;
        if(mode==1) {
            for(double f: {32.,16.,8.,4.,2.,1.,.5}) b+=d<f*mean;
        } else if(mode==2) b=d>=mean?n-d:n+1;
        else b=d<mean;
        bucket[u]=b;
        ++offset[b];
    }
    int sum=0;
    for(auto& x:offset) {int count=x;x=sum;sum+=count;}
    for(int u=0;u<n;u++) {
        int j=offset[bucket[u]]++;
        ids[j]=u;
        inv[u]=j;
    }
}

extern "C" void split(int n,int nt,const int* p,int* cuts,int weight) {
    cuts[0]=0;
    cuts[nt]=n;
    for(int t=1;t<nt;t++) {
        long long goal=(p[n]+1LL*weight*n)*t/nt;
        int lo=0,hi=n;
        while(lo<hi) {
            int mid=lo+(hi-lo)/2;
            if(p[mid]+1LL*weight*mid<goal) lo=mid+1;
            else hi=mid;
        }
        cuts[t]=lo;
    }
}
