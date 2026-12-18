// Enabled only for two verified read-only shards.
#include "pa-pins.h"
#include "pa-reuse.inc"
struct Budget {
    static constexpr size_t limit=Reuse::initial;
    using Mask=std::bitset<256>;
    Reuse reuse;
    std::array<Mask,40> seen{};
    struct Row {size_t begin,stride;};
    std::array<std::array<Row,3>,40> table{};
    int pending=-1, file=-1;
    char *pages=nullptr;
    size_t dropped=0, calls=0, peak=0, held=0;
    bool enabled=false;
    bool valid() const {return file>=0 && pa_file_matches(file,1);}
    static bool requested(){const char *v=getenv("PA_CAP");return v && !strcmp(v,"1");}
    bool attach(int fd,uintptr_t base_addr,const llama_model &m) {
        // A missing or zero flag is always off.
        enabled=requested();
        if(!enabled)return true;
        file=fd;
        const int mode=fcntl(fd,F_GETFL);
        if(getpagesize()!=4096 || mode<0 || (mode&O_ACCMODE)!=O_RDONLY || !valid())return false;
        for(int il=0;il<40;il++){
            auto &layer=m.layers[il];
            int slot=0;
            if(layer.ffn_gate_up_exps)return false;
            for(auto *t:{layer.ffn_gate_exps,layer.ffn_up_exps,layer.ffn_down_exps}){
                if(!t || !t->data || uintptr_t(t->data)<base_addr || t->ne[2]!=256 ||
                  t->ne[3]!=1 || !ggml_is_contiguous(t))return false;
                size_t begin=uintptr_t(t->data)-base_addr, stride=t->nb[2];
                if(begin<359859296ULL || begin>=13630637152ULL || !stride || stride%4096 ||
                   stride>(13630637152ULL-begin)/256 || ggml_nbytes(t)!=256*stride)return false;
                bool known=false;
                for(const auto &span:experts)
                    if(span[0]==(begin+4095)/4096 && span[1]==(begin+256*stride)/4096)known=true;
                if(!known)return false;
                table[il][slot++]={begin,stride};
                reuse.pages[il]+=int(stride/4096);
            }
        }
        if(!reuse.init())return false;
        auto *v=mmap(nullptr,size_t(16161538144ULL),PROT_READ,MAP_SHARED,fd,0);
        if(v==MAP_FAILED)return false;
        pages=static_cast<char*>(v);
        LLAMA_LOG_INFO("pa_cap: 120 expert tensors validated, limit %zu\n",limit);
        return true;
    }
    // Only whole clean pages internal to consecutively selected rows.
    bool release(Row row,int lo,int hi){
        const auto a=(row.begin+lo*row.stride+4095)&~size_t(4095);
        const auto b=(row.begin+hi*row.stride)&~size_t(4095);
        if(a>=b || b>size_t(size_t(16161538144ULL)) || !pages)return false;
        char flags[4096];
        for(size_t off=a;off<b;){
            size_t size=std::min(b-off,sizeof(flags)*4096);
            if(mincore(pages+off,size,flags))return false;
            bool resident=false;
            for(size_t j=0;j<size/4096;j++){
                if(flags[j]&(MINCORE_MODIFIED|MINCORE_MODIFIED_OTHER|MINCORE_COPIED|MINCORE_ANONYMOUS))return false;
                resident|=bool(flags[j]&MINCORE_INCORE);
            }
            if(resident){
                if(!valid() || msync(pages+off,size,MS_SYNC|MS_INVALIDATE))return false;
                dropped+=size;calls++;
            }
            off+=size;
        }
        return true;
    }
    // Call only at a CPU barrier after the corresponding expert operations.
    bool finish_layer(){
        int il=pending;pending=-1;
        if(il<0)return true;
        auto &mask=seen[il];
        const int allowed=reuse.allowed(il,int(mask.count()));
        if(allowed<0 || allowed>256)return false;
        const auto limit=size_t(allowed);
        if(mask.count()>limit){
            std::array<int,256> order{};
            size_t n=0;
            for(int k=0;k<256;++k)if(mask[k])order[n++]=k;
            const auto &f=reuse.priority[il];
            std::nth_element(order.begin(),order.begin()+limit,order.begin()+n,
                [&](int a,int b){return f[a]>f[b] || (f[a]==f[b] && a<b);});
            Mask discard;
            for(size_t k=limit;k<n;k++)discard.set(order[k]);
            for(int i=0;i<256;){
                if(!discard[i]){i++;continue;}
                int j=i+1;
                while(j<256 && discard[j])j++;
                for(const auto &row:table[il])if(!release(row,i,j))return false;
                i=j;
            }
            mask&=~discard;
            held-=discard.count();
            reuse.charged-=int(discard.count())*reuse.pages[il];
        }
        if(reuse.charged<0 || reuse.charged>reuse.budget)return false;
        reuse.peak=std::max(reuse.peak,reuse.charged);
        if(il==39)LLAMA_LOG_INFO("pa_cap: held=%zu peak_rows=%zu requested_span=%zu MiB calls=%zu\n",held,peak,dropped>>20,calls);
        return true;
    }
    void detach(){
        if(!pages)return;
        // At context teardown (incl. sleep) no previous cache can escape accounting.
        int audit=0;
        for(int il=0;il<40;++il)audit+=int(seen[il].count())*reuse.pages[il];
        LLAMA_LOG_INFO("pa_similarity: repeated_layers=%d\n",reuse.repeated);
        LLAMA_LOG_INFO("pa_reuse: changes=%d peak_pages=%d budget=%d balance_ok=%d\n",reuse.updates,reuse.peak,reuse.budget,int(audit==reuse.charged));
        bool ok=valid();
        for(auto &layer:table)for(auto row:layer)if(ok)ok=release(row,0,256);
        LLAMA_LOG_INFO("pa_cap: teardown checked=%d\n",int(ok));
        munmap(pages,size_t(16161538144ULL));
        pages=nullptr;
    }
};
