#define INC_NO_MAIN
#include "base_inc.cpp"

int main(int argc,char** argv) {
    omp_set_dynamic(0);
    omp_set_num_threads(stoi(argv[1]));
    const int uses=stoi(argv[2]);
    double threshold=stod(getenv("DRIFT_FRACTION"));
    Order id,ties,frozen,period,marks,changed,keys,adaptive,local_keys;
    Incremental inc;
    int step=0;
    int64_t debt=0;
    string folder;
    const char* names[]={"original","random","frozen","full","swap","period16","cached","drift"};
    while(getline(cin,folder)) {
        Mat b;
        auto a=read_snapshot((folder+"/matrix.f64").c_str(),b);
        ifstream f(folder+"/changed.bin",ios::binary|ios::ate);
        if(!f || f.tellg()%8) throw runtime_error("delta");
        Order raw(f.tellg()/8);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(raw.data()),raw.size()*8);
        if(!f || any_of(raw.begin(),raw.end(),[&](auto i){return i<0||i>=a.rows;}))
            throw runtime_error("invalid delta");
        double setup[8]={};
        int64_t moves[8]={};
        int refresh[8]={};
        double t=omp_get_wtime();
        if(!step) {
            marks.resize(a.rows);
            changed.reserve(a.rows);
        }
        changed.clear();
        for(auto r:raw) if(marks[r]!=step+1) {
            marks[r]=step+1;
            changed.push_back(r);
        }
        double scan=elapsed(t);
        if(!step) {
            id.resize(a.rows);
            std::iota(id.begin(),id.end(),0);
            if(changed!=id) throw runtime_error("initial delta");
            t=omp_get_wtime();
            ties=id;
            mt19937 rng(stoul(argv[3]));
            shuffle(ties.begin(),ties.end(),rng);
            setup[1]=elapsed(t);
        }
        if(int64_t(id.size())!=a.rows || (step && int64_t(inc.anchor.size())!=b.rows+1))
            throw runtime_error("shape");
        Mat ref;
        RowSpGEMM<false,false>(a,b,ref,multiplies<double>(),plus<double>(),"");
        t=omp_get_wtime();
        moves[4]=inc.update(a,b,changed,ties);
        setup[4]=elapsed(t)+setup[1];
        t=omp_get_wtime();
        Order fullkeys(a.rows);
        auto full=group_rows(a,b,id,ties,fullkeys);
        setup[3]=elapsed(t)+setup[1];
        refresh[3]=1;
        if(!step) {
            frozen=full;
            setup[2]=setup[3];
            refresh[2]=1;
        }
        if(step%16==0) {
            period=full;
            setup[5]=setup[3];
            refresh[5]=1;
        }
        t=omp_get_wtime();
        if(!step) keys.resize(a.rows);
        int64_t count=0;
        #pragma omp parallel for reduction(+:count) schedule(static)
        for(size_t k=0;k<changed.size();++k) {
            auto r=changed[k];
            int64_t best=b.rows,len=-1;
            for(auto j=a.rowptr[r];j<a.rowptr[r+1];++j) {
                auto v=a.colids[j], n=b.rowptr[v+1]-b.rowptr[v];
                if(n>len) {len=n;best=v;}
            }
            count+=keys[r]!=best;
            keys[r]=best;
        }
        debt+=count;
        moves[7]=count;
        setup[7]=elapsed(t)+setup[1];
        t=omp_get_wtime();
        if(!step) local_keys.resize(a.rows);
        auto cached=group_rows(a,b,changed,ties,local_keys);
        setup[6]=elapsed(t)+setup[1];
        if(!step || debt>=threshold*a.rows) {
            adaptive=full;
            setup[7]+=setup[3]-setup[1];
            t=omp_get_wtime();
            keys=fullkeys;
            setup[7]+=elapsed(t);
            debt=0;
            refresh[7]=1;
        }
        if(!step && (cached!=full || inc.order!=full)) throw runtime_error("initial order");
        for(auto r:id) if(inc.order[inc.pos[r]]!=r) throw runtime_error("bijection");
        const Order* orders[]={&id,&ties,&frozen,&full,&inc.order,&period,&cached,&adaptive};
        for(int slot=0;slot<8;++slot) {
            int m=(step+slot)%8;
            auto& p=*orders[m];
            mapped_rows=m?p.data():nullptr;
            double kernel=0;
            for(int k=0;k<uses;++k) {
                Mat c;
                t=omp_get_wtime();
                RowSpGEMM<false,false>(a,b,c,multiplies<double>(),plus<double>(),"");
                kernel+=elapsed(t);
                check(c,ref,p,id);
            }
            mapped_rows=nullptr;
            cout<<setprecision(15)<<"DRIFT,"<<names[m]<<','<<setup[m]<<','<<kernel
                <<','<<changed.size()<<','<<scan<<','<<refresh[m]<<','<<moves[m]<<'\n';
        }
        cout<<"PASS,"<<++step<<endl;
    }
}
