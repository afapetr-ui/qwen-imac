#pragma once
#include <cstring>
#include <immintrin.h>
#if !defined(__AVX2__) || !defined(__FMA__) || !defined(__F16C__)
#error "Grouped dot is for this Intel AVX2 CPU."
#endif
// One 64-bit vector of +/-1 bytes per sign pattern. Use the sign on the
// activation, preserving the stock AVX2 behaviour for -128 as well.
struct pa_sign_table {
    alignas(64) long long value[256], compact_signs[128];
    pa_sign_table(){
        for(int i=0;i<256;i++){
            int8_t tmp[8];
            for(int b=0;b<8;b++) tmp[b]=(i&(1<<b))?-1:1;
            std::memcpy(&value[i],tmp,8);
        }
        for(int i=0;i<128;i++)compact_signs[i]=value[ksigns_iq2xs[i]];
    }
};
static const pa_sign_table pa_codes;
static inline float pa_reduce(__m256 v) {
    __m128 x=_mm_add_ps(_mm256_extractf128_ps(v,1),_mm256_castps256_ps128(v));
    x=_mm_add_ps(x,_mm_movehl_ps(x,x));
    return _mm_cvtss_f32(_mm_add_ss(x,_mm_movehdup_ps(x)));
}
static inline void pa_decode(const block_iq3_xxs &x,int s,__m256i &w,__m256i &sign,__m256i &scale){
    uint32_t code;
    std::memcpy(&code,x.qs+64+s*4,4);
    const uint8_t *q=x.qs+s*8;
    const auto *g=iq3xxs_grid;
    w=_mm256_setr_epi32(g[q[0]],g[q[1]],g[q[2]],g[q[3]],g[q[4]],g[q[5]],g[q[6]],g[q[7]]);
    const auto *t=pa_codes.compact_signs;
    sign=_mm256_set_epi64x(t[(code>>21)&127],t[(code>>14)&127],
                           t[(code>>7)&127], t[code&127]);
    scale=_mm256_set1_epi16(2*(code>>28)+1);
}
static inline void pa_decode(const block_iq3_s &x,int s,__m256i &w,__m256i &sign,__m256i &scale){
    const uint8_t *q=x.qs+s*8;
    const __m256i ix=_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)q));
    const __m256i hi=_mm256_sllv_epi32(_mm256_set1_epi32(x.qh[s]),_mm256_setr_epi32(8,7,6,5,4,3,2,1));
    w=_mm256_i32gather_epi32(reinterpret_cast<const int*>(iq3s_grid),
        _mm256_or_si256(ix,_mm256_and_si256(hi,_mm256_set1_epi32(256))),4);
    const auto *b=x.signs+4*s;
    const auto *t=pa_codes.value;
    sign=_mm256_set_epi64x(t[b[3]],t[b[2]],t[b[1]],t[b[0]]);
    scale=_mm256_set1_epi16(2*((x.scales[s/2]>>(4*(s&1)))&15)+1);
}
static inline float pa_factor(const block_iq3_xxs *){return 0.25f;}
static inline float pa_factor(const block_iq3_s *){return 1.f;}

// The additions within a block are integer lane-wise, as in quants.c.
// Apply precisely one FMA per block per lane, in order. Never share float sums.
template<class B,int N> static inline void pa_dot(const B *x,int nb,const block_q8_K *const *ys,float *const *dest,int r) {
    __m256 f[N]={};
    for(int i=0;i<nb;i++) {
        __m256i sums[N]={};
        const float dx=_cvtsh_ss(x[i].d);
        for(int s=0;s<8;s++) {
            __m256i w,sign,scale;
            pa_decode(x[i],s,w,sign,scale);
            #pragma clang loop unroll(full)
            for(int j=0;j<N;j++) {
                const auto a=_mm256_loadu_si256((const __m256i*)(ys[j][i].qs+32*s));
                const auto z=_mm256_maddubs_epi16(w,_mm256_sign_epi8(a,sign));
                sums[j]=_mm256_add_epi32(sums[j],_mm256_madd_epi16(z,scale));
            }
        }
        #pragma clang loop unroll(full)
        for(int j=0;j<N;j++) {
            const auto d=_mm256_set1_ps(dx*ys[j][i].d);
            f[j]=_mm256_fmadd_ps(d,_mm256_cvtepi32_ps(sums[j]),f[j]);
        }
    }
    for(int j=0;j<N;j++) dest[j][r]=pa_reduce(f[j])*pa_factor(x);
}
template<class B,int N> static void pa_matrix(const char *base,size_t stride,int start,int end,int nb,const block_q8_K *const *ys,float *const *dest) {
    for(int r=start;r<end;r++) {
        const B *x=reinterpret_cast<const B*>(base+r*stride);
        pa_dot<B,N>(x,nb,ys,dest,r);
    }
}
template<class B> static void pa_many(const char *base,size_t stride,int start,int end,int nb,const block_q8_K *const *ys,float *const *dest,int n) {
    switch(n){
        case 2: return pa_matrix<B,2>(base,stride,start,end,nb,ys,dest);
        case 3: return pa_matrix<B,3>(base,stride,start,end,nb,ys,dest);
        case 4: return pa_matrix<B,4>(base,stride,start,end,nb,ys,dest);
        case 5: return pa_matrix<B,5>(base,stride,start,end,nb,ys,dest);
        case 6: return pa_matrix<B,6>(base,stride,start,end,nb,ys,dest);
        case 7: return pa_matrix<B,7>(base,stride,start,end,nb,ys,dest);
        default: GGML_ABORT("invalid IQ3 group");
    }
}
