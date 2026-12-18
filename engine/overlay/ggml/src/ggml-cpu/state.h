#pragma once
#include "vec.h"
#include <cmath>
#include <immintrin.h>
#include <algorithm>
#if !defined(__AVX2__) || !defined(__FMA__) || GGML_F32_STEP != 32 || GGML_F32_EPR != 8
#error "Match this AVX2 host and the four-accumulator dot in vec.cpp"
#endif
struct pa_step {
    const float *q,*k,*v;
    float *out;
    float decay,beta;
};
// Mirror the reduction for 4 parallel FMA streams exactly. No contraction
// across the state scaling multiply and the first dot product.
static inline float pa_sum4(__m256 *v){
    const auto total=_mm256_add_ps(_mm256_add_ps(v[0],v[2]),_mm256_add_ps(v[1],v[3]));
    const auto h=_mm_add_ps(_mm256_castps256_ps128(total),_mm256_extractf128_ps(total,1));
    const auto a=_mm_hadd_ps(h,h);
    return _mm_cvtss_f32(_mm_hadd_ps(a,a));
}
template<bool Update>
static inline void pa_two_rows(float *s,const float *k,const float *q,float a,float b,float &sa,float &sb) {
    const __m256 va=_mm256_set1_ps(a), vb=_mm256_set1_ps(b);
    __m256 x[4]={},y[4]={};
    #pragma clang loop unroll(full)
    for(int j=0;j<16;j++){
        const __m256 key=_mm256_loadu_ps(k+8*j);
        const __m256 p=_mm256_loadu_ps(s+8*j);
        const __m256 r=_mm256_loadu_ps(s+128+8*j);
        const __m256 left=Update?_mm256_fmadd_ps(key,va,p):_mm256_mul_ps(p,va);
        const __m256 right=Update?_mm256_fmadd_ps(key,vb,r):_mm256_mul_ps(r,vb);
        _mm256_storeu_ps(s+8*j,left);
        _mm256_storeu_ps(s+128+8*j,right);
        const __m256 other=Update?_mm256_loadu_ps(q+8*j):key;
        x[j%4]=_mm256_fmadd_ps(left,other,x[j%4]);
        y[j%4]=_mm256_fmadd_ps(right,other,y[j%4]);
    }
    sa=pa_sum4(x);sb=pa_sum4(y);
}
// Each state row is independent. Consume time in order within a tile, routing
// the result to the original destination with its separate head/token stride.
template<bool Fused> static void pa_state(float *s, const pa_step *steps,int count,float scale){
    for(int base=0;base<128;base+=16)for(int t=0;t<count;t++){
        const auto &x=steps[t];
        if constexpr(Fused){
            for(int j=base;j<base+16;j+=2){
                float a,b;
                pa_two_rows<false>(s+128*j,x.k,x.q,x.decay,x.decay,a,b);
                float ca=(x.v[j]-a)*x.beta, cb=(x.v[j+1]-b)*x.beta;
                pa_two_rows<true>(s+128*j,x.k,x.q,ca,cb,a,b);
                x.out[j]=a*scale;x.out[j+1]=b*scale;
            }
        }else{
            ggml_vec_scale_f32(16*128,s+base*128,x.decay);
            float delta[16];
            for(int j=base;j<base+16;j++){
                float a=0;
                ggml_vec_dot_f32(128,&a,0,s+j*128,0,x.k,0,1);
                delta[j-base]=(x.v[j]-a)*x.beta;
            }
            for(int j=base;j<base+16;j++)ggml_vec_mad_f32(128,s+j*128,x.k,delta[j-base]);
            for(int j=base;j<base+16;j++){
                float a=0;
                ggml_vec_dot_f32(128,&a,0,s+j*128,0,x.q,0,1);
                x.out[j]=a*scale;
            }
        }
    }
}
