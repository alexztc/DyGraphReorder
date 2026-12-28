#include "040_refresh.cpp"
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <sys/ioctl.h>
#include <unistd.h>

struct Counters {
    int fd[4];
    Counters() {
        for(int i=0;i<4;i++) {
            perf_event_attr a{};
            a.size=sizeof(a);
            a.type=PERF_TYPE_HARDWARE;
            // Linux generic hardware IDs 0..3 are cycles, instructions,
            // cache references and cache misses.
            a.config=i;
            a.disabled=1;
            a.exclude_kernel=1;
            a.exclude_hv=1;
            a.read_format=PERF_FORMAT_TOTAL_TIME_ENABLED|PERF_FORMAT_TOTAL_TIME_RUNNING;
            fd[i]=syscall(SYS_perf_event_open,&a,0,-1,-1,0);
        }
    }
    ~Counters(){ for(int f:fd) if(f>=0) close(f); }
};
static thread_local Counters counters;

extern "C" int profile(int kernel,int n,int nt,const int* p,const int* e,
                       const int* ids,const int* cuts,double* out,double* counts) {
    int bad=0;
    #pragma omp parallel num_threads(nt) reduction(|:bad)
    {
        for(int f:counters.fd)
            if(f<0 || ioctl(f,PERF_EVENT_IOC_RESET,0) || ioctl(f,PERF_EVENT_IOC_ENABLE,0)) bad=1;
    }
    for(int j=0;j<3;j++) measure(kernel,n,nt,p,e,ids,cuts,out);
    #pragma omp parallel num_threads(nt) reduction(|:bad)
    {
        for(int i=0;i<4;i++) {
            int f=counters.fd[i];
            unsigned long long v[3]={};
            if(ioctl(f,PERF_EVENT_IOC_DISABLE,0) || read(f,v,sizeof(v))!=sizeof(v) ||
               !v[2] || v[2]<v[1]*0.95) bad=1;
            else counts[4*omp_get_thread_num()+i]=double(v[0])*v[1]/v[2];
        }
    }
    return bad;
}
