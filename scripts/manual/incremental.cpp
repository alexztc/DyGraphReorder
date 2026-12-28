#define STREAM_NO_MAIN
#include "stream_orders.cpp"

struct Incremental {
    Order order, pos, key, anchor;
    int64_t update(const Mat& a, const Mat& b, const Order& changed, const Order& ties) {
        if (order.empty()) {
            key.resize(a.rows);
            order = group_rows(a,b,changed,ties,key);
            pos.resize(a.rows);
            anchor.assign(b.rows+1,-1);
            for (int64_t i=0; i<a.rows; ++i) {
                pos[order[i]]=i;
                anchor[key[order[i]]]=order[i];
            }
            return 0;
        }
        int64_t swaps=0;
        for(auto r:changed) {
            int64_t best=b.rows, length=-1;
            for(auto j=a.rowptr[r]; j<a.rowptr[r+1]; ++j) {
                auto v=a.colids[j], n=b.rowptr[v+1]-b.rowptr[v];
                if(n>length) {best=v; length=n;}
            }
            if(best==key[r]) continue;
            if(anchor[key[r]]==r) anchor[key[r]]=-1;
            key[r]=best;
            if(best==b.rows) continue;
            auto pivot=anchor[best];
            anchor[best]=r;
            if(pivot<0 || abs(pos[pivot]-pos[r])<=8) continue;
            // A bounded search keeps the update independent of the total row count.
            int64_t candidate=-1;
            for(int d=1; d<=16; ++d) {
                auto slot=pos[pivot]+(d%2 ? (d+1)/2 : -d/2);
                if(slot<0 || slot>=a.rows) continue;
                auto other=order[slot];
                if(key[other]==best) continue;
                if(candidate<0 || key[other]==b.rows) candidate=slot;
                if(key[other]==b.rows) break;
            }
            if(candidate>=0) {
                auto other=order[candidate];
                swap(order[candidate],order[pos[r]]);
                swap(pos[other],pos[r]);
                ++swaps;
            }
        }
        return swaps;
    }
};

#ifndef INC_NO_MAIN
int main(int argc,char** argv) {
    omp_set_dynamic(0);
    omp_set_num_threads(stoi(argv[1]));
    Incremental inc;
    Order id, ties, frozen;
    string folder;
    int step=0;
    while(getline(cin,folder)) {
        Mat b;
        auto a=read_snapshot((folder+"/matrix.f64").c_str(),b);
        ifstream f(folder+"/changed.bin",ios::binary|ios::ate);
        if(!f || f.tellg()%8) throw runtime_error("delta");
        Order changed(f.tellg()/8);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(changed.data()),changed.size()*8);
        if(!f || any_of(changed.begin(),changed.end(),[&](auto i){return i<0||i>=a.rows;}))
            throw runtime_error("invalid delta");
        double init=0;
        if(!step) {
            id.resize(a.rows);
            std::iota(id.begin(),id.end(),0);
            if(changed!=id) throw runtime_error("missing rows");
            double t=omp_get_wtime();
            ties=id;
            mt19937 rng(stoul(argv[3]));
            shuffle(ties.begin(),ties.end(),rng);
            init=elapsed(t);
        }
        if(a.rows!=int64_t(id.size()) || (step && b.rows+1!=int64_t(inc.anchor.size())))
            throw runtime_error("shape changed");
        Mat ref;
        RowSpGEMM<false,false>(a,b,ref,multiplies<double>(),plus<double>(),"");
        double t=omp_get_wtime();
        auto swaps=inc.update(a,b,changed,ties);
        double update=elapsed(t)+init;
        t=omp_get_wtime();
        Order keys(a.rows);
        auto full=group_rows(a,b,id,ties,keys);
        double rebuild=elapsed(t)+init;
        if(!step) {
            if(inc.order!=full) throw runtime_error("initial order");
            frozen=full;
        }
        for(auto r:id) if(inc.order[inc.pos[r]]!=r) throw runtime_error("permutation");
        const Order* orders[]={&id,&ties,&frozen,&full,&inc.order};
        double setup[]={0,init,step?0:rebuild,rebuild,update};
        for(int slot=0;slot<5;++slot) {
            int m=(step+slot)%5;
            auto& p=*orders[m];
            mapped_rows=m?p.data():nullptr;
            double kernel=0;
            for(int k=0;k<stoi(argv[2]);++k) {
                Mat c;
                t=omp_get_wtime();
                RowSpGEMM<false,false>(a,b,c,multiplies<double>(),plus<double>(),"");
                kernel+=elapsed(t);
                check(c,ref,p,id);
            }
            mapped_rows=nullptr;
            cout<<setprecision(15)<<"ONLINE,"<<m<<','<<swaps<<','<<setup[m]<<','<<kernel<<'\n';
        }
        cout<<"PASS,"<<++step<<endl;
    }
}
#endif
