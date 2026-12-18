#pragma once
#include <immintrin.h>
#include <cmath>
#include <algorithm>
#include "vec.h"
#if !defined(__F16C__) || !defined(__AVX2__) || !defined(__FMA__)
#error This experiment expects the x86-64 F16C / FMA reduction in vec.cpp
#endif
namespace pa62 {
using half=ggml_fp16_t;
// A shared row list may contain holes. Only skip a proved-empty suffix.
static inline int64_t last(const int32_t* rows,int64_t a,int64_t b){
    const __m256i zero=_mm256_setzero_si256();
    while(b-a>=32){
        const __m256i* p=(const __m256i*)(rows+b-32);
        const auto u=_mm256_max_epi32(_mm256_loadu_si256(p),_mm256_loadu_si256(p+1));
        const auto v=_mm256_max_epi32(_mm256_loadu_si256(p+2),_mm256_loadu_si256(p+3));
        if(_mm256_movemask_epi8(_mm256_cmpgt_epi32(zero,_mm256_max_epi32(u,v)))!=-1)break;
        b-=32;
    }
    while(b>a && rows[b-1]<0)--b;
    return b;
}
static inline float collapse(const __m256 *s){
    const auto sum=_mm256_add_ps(_mm256_add_ps(s[0],s[1]),_mm256_add_ps(s[2],s[3]));
    auto r=_mm_add_ps(_mm256_castps256_ps128(sum),_mm256_extractf128_ps(sum,1));
    r=_mm_add_ps(r,_mm_movehl_ps(r,r));
    return _mm_cvtss_f32(_mm_add_ss(r,_mm_movehdup_ps(r)));
}
static inline __m256 expand(const half* p){
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)p));
}
template<int N> static inline void dot(const half *k,const float **q,float *d) {
    __m256 a[N][4]={};
    for(int z=0;z<256;z+=32)for(int j=0;j<4;j++){
        const auto x=expand(k+z+8*j);
        for(int r=0;r<N;r++)a[r][j]=_mm256_fmadd_ps(x,_mm256_loadu_ps(q[r]+z+8*j),a[r][j]);
    }
    for(int r=0;r<N;r++)d[r]=collapse(a[r]);
}
struct Row{const float* q; const half* m; float* y; float M,S;};
static inline float weight(Row &r,float d,float scale,float add){
    float s=d*scale;
    s+=add;
    float ms=1.f,vs=1.f;
    if(s>r.M){
        const float old=r.M;
        r.M=s;ms=expf(old-s);ggml_vec_scale_f32(256,r.y,ms);
    }else vs=expf(s-r.M);
    r.S=r.S*ms+vs;
    return vs;
}
static inline void single(Row &r,const half *k,const half *v,float scale,float add) {
    const float *q=r.q;
    float d;
    dot<1>(k,&q,&d);
    ggml_vec_mad_f16_f32(256,r.y,v,weight(r,d,scale,add));
}
// The two queries keep independent normalisations and visit keys in list order.
static inline void pair(Row &x,Row &y,const int32_t* rows,int64_t first,int64_t end,
                       const char* k0,size_t ks,const char* v0,size_t vs,float scale){
    const float *q[2]={x.q,y.q};
    for(int64_t i=first;i<end;i++){
        if(rows[i]<0)continue;
        const float mx=GGML_CPU_FP16_TO_FP32(x.m[i]),my=GGML_CPU_FP16_TO_FP32(y.m[i]);
        if(mx==-INFINITY && my==-INFINITY)continue;
        const auto *k=(const half*)(k0+rows[i]*ks);
        const auto *v=(const half*)(v0+rows[i]*vs);
        if(mx==-INFINITY){single(y,k,v,scale,my);continue;}
        if(my==-INFINITY){single(x,k,v,scale,mx);continue;}
        float d[2];dot<2>(k,q,d);
        const auto a=_mm256_set1_ps(weight(x,d[0],scale,mx));
        const auto b=_mm256_set1_ps(weight(y,d[1],scale,my));
        for(int j=0;j<256;j+=8){
            const auto z=expand(v+j);
            _mm256_storeu_ps(x.y+j,_mm256_fmadd_ps(z,a,_mm256_loadu_ps(x.y+j)));
            _mm256_storeu_ps(y.y+j,_mm256_fmadd_ps(z,b,_mm256_loadu_ps(y.y+j)));
        }
    }
}
static inline void norm(Row &r){
    ggml_vec_scale_f32(256,r.y,r.S==0.f?0.f:1.f/r.S);
}
static inline void clear_mask(char* dst,size_t step,int64_t from,int64_t width){
    const half inf=GGML_CPU_FP32_TO_FP16(-INFINITY);
    for(int j=0;j<8;j++){
        auto *row=(half*)(dst+j*step);
        std::fill(row+from,row+width,inf);
    }
}
}
namespace pa65 {
using namespace pa62;
template<int N> static inline void shared(Row *r,const int32_t* rows,int64_t first,int64_t end,
                       const char* k0,size_t ks,const char* v0,size_t vs,float scale){
    const float* q[N];
    for(int a=0;a<N;a++)q[a]=r[a].q;
    for(int64_t i=first;i<end;i++){
        if(rows[i]<0)continue;
        float m[N]={};int active=N;
        unsigned mask=0;
        for(int a=0;a<N;a++)mask|=r[a].m[i];
        if(mask!=0){
        active=0;
        for(int a=0;a<N;a++){
            m[a]=GGML_CPU_FP16_TO_FP32(r[a].m[i]);
            active+=m[a]!=-INFINITY;
        }
        if(!active)continue;
        }
        const auto *k=(const half*)(k0+rows[i]*ks);
        const auto *v=(const half*)(v0+rows[i]*vs);
        for(int offset=0;offset<256;offset+=32)_mm_prefetch((const char*)(v+offset),_MM_HINT_T0);
        if(active<N){
            for(int a=0;a<N;a++)if(m[a]!=-INFINITY)single(r[a],k,v,scale,m[a]);
            continue;
        }
        float d[N];
        dot<N>(k,q,d);
        __m256 w[N];
        for(int a=0;a<N;a++)w[a]=_mm256_set1_ps(weight(r[a],d[a],scale,m[a]));
        for(int j=0;j<256;j+=8){
            const auto z=expand(v+j);
            for(int a=0;a<N;a++)_mm256_storeu_ps(r[a].y+j,_mm256_fmadd_ps(z,w[a],_mm256_loadu_ps(r[a].y+j)));
        }
    }
}
}

namespace pa70 {
// Independent of question number, text, answer or the maximum padded mask size.
static constexpr bool wide(int64_t groups,int64_t span){
    return groups>=16 && span>=1024;
}
}
