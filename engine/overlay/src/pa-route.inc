// Single CPU context, optional read-only prefetch. Does not change tensors or expert routing.
#include <dispatch/dispatch.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <algorithm>
#include <cmath>
#include <fcntl.h>
#include <atomic>
#include <array>
#include <bitset>
#include <cerrno>
#include <memory>
namespace pa_route {
constexpr int nworkers=6;
constexpr size_t step=512*1024;
struct Span {off_t pos;size_t bytes;};
struct Batch {
    int fd=-1;
    std::vector<Span> spans;
    std::atomic<size_t> head{0};
    std::atomic<bool> error{false};
    unsigned char *scratch=nullptr;
};
static void read_worker(void *ptr,size_t slot) {
    auto &b=*static_cast<Batch*>(ptr);
    for(;;){
        const size_t n=b.head.fetch_add(1,std::memory_order_relaxed);
        if(n>=b.spans.size()||b.error.load(std::memory_order_relaxed))return;
        auto region=b.spans[n];
        while(region.bytes){
            const ssize_t got=pread(b.fd,b.scratch+slot*step,std::min(step,region.bytes),region.pos);
            if(got<0 && errno==EINTR)continue;
            if(got<=0){b.error=true;return;}
            region.pos+=got;region.bytes-=got;
        }
    }
}
#include "pa-cap.inc"
struct Engine : Budget {
    std::unique_ptr<unsigned char[]> scratch;
    const llama_model * model=nullptr;
    int fd=-1;
    uintptr_t base=0;
    size_t len=0;

    bool disabled=false;
    size_t bytes=0;
    ~Engine(){detach();if(fd>=0)close(fd);}
    void off(int line){
        if(requested()){
            LLAMA_LOG_ERROR("pa_cap: safety stop at %d\n",line);
            _exit(78);
        }
        if(!disabled)LLAMA_LOG_WARN("pa_route: fallback to demand paging at %d\n",line);
        disabled=true;
    }
    bool bind(const llama_model &m){
        if(fd>=0){detach();close(fd);fd=-1;static_cast<Budget &>(*this)=Budget{};}
        seen={};bytes=0;model=&m;
        for(const auto &map:m.get_mappings()){
            if(map.size!=16161538144ULL || !map.addr)continue;
            const int file=open(map.path.c_str(),O_RDONLY|O_EXLOCK|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
            struct stat st{};
            if(file<0)return false;
            if(fstat(file,&st)||!S_ISREG(st.st_mode)||st.st_uid!=getuid()||
                size_t(st.st_size)!=map.size||fcntl(file,F_RDAHEAD,0)<0){close(file);return false;}
            base=(uintptr_t)map.addr;len=map.size;fd=file;
            if(!attach(file,base,m))return false;
            if(!scratch)scratch.reset(new unsigned char[nworkers*step]);
            LLAMA_LOG_INFO("pa_route: independent read-only descriptor, %d workers\n",nworkers);
            return true;
        }
        return false;
    }
    void run(const llama_model &m,ggml_tensor *t,int il){
        if(disabled)return;
        if(!finish_layer()){off(__LINE__);return;}
        const ggml_tensor *ids=t->src[1];
        const int routed = int(m.hparams.n_expert_used(il));
        if (routed != 4 && routed != 5 && routed != 6 && routed != 8) {off(__LINE__);return;}
        // A chunk without requested output rows can have an empty last FFN.
        if(ggml_is_empty(t) || (ids && ggml_is_empty(ids))) {
            LLAMA_LOG_INFO("pa_route: no output rows in layer %d\n",il);
            return;
        }
        if(ids && ids->ne[1]>384){if(requested())off(__LINE__);return;} // fail closed beyond the tested shape
        if(t->op!=GGML_OP_GET_ROWS || !ids || !ids->data || ids->type!=GGML_TYPE_I32 ||
           ids->ne[0]!=routed || ids->ne[1]<1 || ids->ne[2]!=1 || ids->ne[3]!=1 ||
           (ids->buffer && !ggml_backend_buffer_is_host(ids->buffer))) {off(__LINE__);return;}
        const auto &layer=m.layers[il];
        const ggml_tensor *first=layer.ffn_down_exps;
        if(!first || !first->data) {off(__LINE__);return;}
        if(model!=&m || fd<0 || (uintptr_t)first->data<base || (uintptr_t)first->data-base>=len){
            if(!bind(m)){off(__LINE__);return;}
        }
        if (il == 0) LLAMA_LOG_INFO("pa83 route: active=%d rows=%lld\n",routed,(long long)ids->ne[1]);
        std::bitset<256> want;
        uint16_t freq[256]={};
        for(int64_t row=0;row<ids->ne[1];row++){
            for(int i=0;i<routed;i++){
                int32_t id;
                memcpy(&id,(char*)ids->data+ids->nb[1]*row+i*ids->nb[0],sizeof(id));
                if(id<0 || id>=256){off(__LINE__);return;}
                want.set(id);
                ++freq[id];
            }
        }
        if(enabled)reuse.observe(il,int(ids->ne[1]),freq);
        want &= ~seen[il];
        if(want.none())return;
        Batch batch;
        batch.fd=fd;batch.scratch=scratch.get();
        for(const auto *tens:{layer.ffn_gate_exps,layer.ffn_up_exps,layer.ffn_gate_up_exps,layer.ffn_down_exps}){
            if(!tens)continue;
            const uintptr_t start=(uintptr_t)tens->data;
            const size_t stride=tens->nb[2];
            if(tens->ne[2]!=256 || tens->ne[3]!=1 || !ggml_is_contiguous(tens) || start<base ||
               start-base>=len || !stride || stride>(len-(start-base))/256 || ggml_nbytes(tens)!=256*stride){off(__LINE__);return;}
            for(int i=0;i<256;){
                if(!want.test(i)){++i;continue;}
                int j=i+1;
                while(j<256 && want.test(j) && (j-i)*stride<2*step)++j;
                size_t pos=start-base+i*stride,end=start-base+j*stride;
                pos&=~size_t(4095);end=std::min(len,(end+4095)&~size_t(4095));
                batch.spans.push_back({(off_t)pos,end-pos});
                bytes+=end-pos;
                i=j;
            }
        }
        const size_t workers=std::min(size_t(nworkers),batch.spans.size());
        dispatch_apply_f(workers,dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT,0),&batch,read_worker);
        if(batch.error){off(__LINE__);return;}
        seen[il]|=want;
        if(enabled){
            pending=il;held+=want.count();peak=std::max(held,peak);
            reuse.charged+=int(want.count())*reuse.pages[il];
        }
        if(il==39)LLAMA_LOG_INFO("pa_route: cumulative read %zu MiB\n",bytes>>20);
    }
};
struct Session {
    const llama_model & owner;
    bool enabled;
    Engine engine;
    explicit Session(const llama_model &m):owner(m) {
        const char * value=getenv("PA_ACTIVE");
        enabled=value && !strcmp(value,"1");
    }
    ~Session(){
        if(enabled)LLAMA_LOG_INFO("pa_route: session released\n");
    }
};
static bool handle(Session &s,ggml_tensor *t,bool ask) {
    const char *suffix=t->name+sizeof("ffn_moe_weights-")-1;
    char *end=nullptr;
    const long layer=strtol(suffix,&end,10);
    if(!*suffix || *end || layer<0 || layer>=40)return !ask;
    if(ask)return true;
    auto &state=s.engine;
    try{state.run(s.owner,t,int(layer));}catch(...){state.off(__LINE__);}
    return true;
}
}
