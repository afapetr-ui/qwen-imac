#include "hybrid.h"
extern "C" bool pa_slice(const ggml_compute_params *params, ggml_tensor *dst,
    int expert, int count, const int32_t *ids, char *scratch, int slot){
    const ggml_tensor *w=dst->src[0], *a=dst->src[1];
    if(!ggml_tiled_supported(w,a) || params->use_ref) return false;
    if(a->type==GGML_TYPE_Q8_K && a->nb[1]!=ggml_row_size(GGML_TYPE_Q8_K,a->ne[0]))return false;
    const int width=int(w->ne[1])/PA_SLICES;
    const int start=width*slot;
    if(ggml_tiled_min_batch(count)){
        switch(w->type) {
            case GGML_TYPE_IQ3_XXS:
                ggml_compute_forward_mul_mat_id_tiled_one_expert<block_iq3_xxs,32,false,128,true>(params,dst,expert,count,ids,scratch,slot);return true;
            case GGML_TYPE_IQ3_S:
                ggml_compute_forward_mul_mat_id_tiled_one_expert<block_iq3_s,32,false,128,true>(params,dst,expert,count,ids,scratch,slot);return true;
            case GGML_TYPE_IQ4_XS:
                ggml_compute_forward_mul_mat_id_tiled_one_expert<block_iq4_xs,32,false,128,false>(params,dst,expert,count,ids,scratch,slot);return true;
            default:return false;
        }
    }
    if(count<2 || count>7 || (w->type!=GGML_TYPE_IQ3_XXS && w->type!=GGML_TYPE_IQ3_S))return false;
    static std::once_flag seen[2];
    std::call_once(seen[w->type==GGML_TYPE_IQ3_S],[=]{
        std::fprintf(stderr,"pa_group: %s, hybrid 2..4 + 5..7\n",w->type==GGML_TYPE_IQ3_S?"IQ3_S":"IQ3_XXS");
    });
    const bool q8=a->type==GGML_TYPE_Q8_K;
    const char *activations=static_cast<const char *>(q8?a->data:params->wdata);
    const size_t stride=q8?a->nb[1]:ggml_row_size(GGML_TYPE_Q8_K,a->ne[0]);
    const char *base=static_cast<const char *>(w->data)+expert*w->nb[2];
    const block_q8_K *ys[7];float *dest[7];
    for(int j=0;j<count;j++){
        const int64_t id=ids[2*j],tok=ids[2*j+1];
        ys[j]=reinterpret_cast<const block_q8_K*>(activations+(id%a->ne[1]+tok*a->ne[1])*stride);
        dest[j]=reinterpret_cast<float*>(static_cast<char*>(dst->data)+id*dst->nb[1]+tok*dst->nb[2]);
    }
    const int nb=int(w->ne[0]/QK_K);
    if(w->type==GGML_TYPE_IQ3_XXS)pa_hybrid<block_iq3_xxs>(base,w->nb[1],start,start+width,nb,ys,dest,count);
    else pa_hybrid<block_iq3_s>(base,w->nb[1],start,start+width,nb,ys,dest,count);
    return true;
}
