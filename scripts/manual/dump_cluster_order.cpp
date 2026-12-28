#define DYNAMIC_POINT_NO_MAIN
#include "dynamic_point.cpp"
int main(int argc,char**argv){if(argc!=4)return 2; Mat a; char text[]="text"; char* in[]={argv[0],text,argv[1],argv[1],nullptr}; SetInputMatricesAsCSR(a,a,in); a.sortIds(); auto g=groups(a,argv[2],"order"); std::ofstream out(argv[3]); for(auto &x:g) for(auto r:x.second) out<<r<<"\n";}
