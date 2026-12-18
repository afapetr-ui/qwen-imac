#include "pa-portable.h"
#include <libproc.h>
#include <unistd.h>
#include <sys/resource.h>
#include "pa-route.inc"
static size_t pa_rss_mib() {
    rusage_info_v4 st{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *) &st)) { _exit(76); }
    return st.ri_resident_size >> 20;
}
static bool pa_eval(ggml_tensor * t, bool ask, void * data) {
    auto &session=*static_cast<pa_route::Session *>(data);
    const auto &m=session.owner;
    if (!strncmp(t->name,"ffn_moe_weights-",sizeof("ffn_moe_weights-")-1) && session.enabled)
        return pa_route::handle(session,t,ask);
    if (strncmp(t->name, "ffn_out-", 8)) { return !ask; }
    char * tail = nullptr;
    const long il = strtol(t->name + 8, &tail, 10);
    if (tail == t->name + 8 || *tail || il < 0 || il >= 40) { return !ask; }
    // A prompt may touch most of an expert matrix in one layer. For one-token
    // decode the 40 layers together touch only ~400 MiB of routed weights.
    if (t->ne[1] == 1 && il != 19 && il != 39) { return !ask; }
    if (ask) { return true; } // ggml synchronizes its CPU workers first
    if(session.enabled && session.engine.pending==il && !session.engine.finish_layer()){
        session.engine.off(__LINE__);
    }
    const size_t start = pa_rss_mib();
    static thread_local bool first = true;
    if (first) {
        first = false;
        LLAMA_LOG_INFO("pa_window: barrier %ld rss=%zu MiB\n", il, start);
    }
    if (start < 3020) { return true; }
    size_t rss = start;
    int count = 0;
    // Cycle across the layers during generation so a stale prefix cannot occupy
    // the whole budget. During long prompts, start at the just-computed layer.
    static thread_local int cursor = 39;
    const bool decode = t->ne[1] == 1;
    const int last = decode ? cursor : (int) il;
    while (count < 40 && rss > 2760) {
        const auto & layer = m.layers[(last + 40 - count) % 40];
        for (const auto * tensor : {layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_gate_up_exps, layer.ffn_down_exps}) {
            if (tensor && !m.refresh_lazy(tensor)) {
                LLAMA_LOG_ERROR("pa_window: invalid expert range: %s\n", tensor->name);
                _exit(77);
            }
        }
        ++count;
        if (!(count % 2)) { rss = pa_rss_mib(); }
    }
    if (decode) { cursor = (last + 40 - count) % 40; }
    LLAMA_LOG_INFO("pa_window: layer=%ld layers=%d rss=%zu -> %zu MiB\n", il, count, start, rss);
    return true;
}
