#pragma once
#include "group.h"
#define pa_decode previous_decode
#define pa_factor previous_factor
#define pa_many previous_many
#define pa_dot previous_dot
#define pa_matrix previous_matrix
#define pa_reduce previous_reduce
#define pa_sign_table previous_sign_table
#define pa_codes previous_codes
#include "group49.h"
#undef pa_decode
#undef pa_factor
#undef pa_many
#undef pa_dot
#undef pa_matrix
#undef pa_reduce
#undef pa_sign_table
#undef pa_codes

// The 2..4 path is the same function as the original baseline. Only route
// 5..7 to the larger single-pass templates. Validated caller checks 2<=n<=7.
template<class B> static inline void pa_hybrid(const char *base,size_t stride,int start,int end,int nb,
        const block_q8_K *const *ys,float *const *dest,int n){
    if (n<=4) return previous_many<B>(base,stride,start,end,nb,ys,dest,n);
    return pa_many<B>(base,stride,start,end,nb,ys,dest,n);
}
