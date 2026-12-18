#pragma once
#include <stdint.h>
// One route in the unused per-expert cache lines. Never share mutable state across graphs.
struct pa71_route {
    int n;
    uint8_t expert[256];
};
static inline void pa71_plan(struct pa71_route *route, const int64_t *counts){
    int n=0;
    for(int lo=32,hi=0;lo>0;hi=lo,lo=(lo==32?8:lo==8?1:0)){
        for(int e=0;e<256;e++){
            int64_t size=counts[e];
            if(size>=lo && (!hi || size<hi))route->expert[n++]=(uint8_t)e;
        }
    }
    route->n=n;
}
static inline int64_t pa71_start(int64_t rows,int ith,int nth){
    return rows*ith/nth;
}
