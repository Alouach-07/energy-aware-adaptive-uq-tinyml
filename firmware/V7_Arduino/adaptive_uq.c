#include "adaptive_uq.h"
#include "cs_stop_table.h"
#ifdef __AVR__
#include <avr/pgmspace.h>
#define READ_STOP(p) pgm_read_byte(p)
#else
#define READ_STOP(p) (*(p))
#endif

uint8_t uq_certified(uint16_t passes,uint16_t disagreements) {
    if (passes<8 || passes>256 || passes%8 || disagreements>passes/2) return 0;
    uint8_t row=(uint8_t)(passes/8-1);
    return (uint8_t)((READ_STOP(&STOP_BITS[row][disagreements>>3])>>(disagreements&7))&1U);
}
void uq_run(const int8_t *x,uint16_t cap,uint8_t adaptive,uint32_t seed,UQResult *result) {
    result->passes=0;result->disagreements=0;result->certified=0;result->prediction=0;
    if (cap<8 || cap>4096 || cap%8 || (adaptive&&cap>256)) return;
    uint8_t h[HIDDEN_DIM];
    uint16_t votes[NCLASS]={0};
    model_prefix(x,h);
    uint16_t s=0;
    for (uint16_t t=0;t<cap;t+=2) {
        uint8_t a=model_class(h,&seed,1), b=model_class(h,&seed,1);
        votes[a]++;votes[b]++;
        s+=(a!=b);
        result->passes=t+2;
        if (result->passes%8==0) {
            result->certified=uq_certified(result->passes,s);
            if (adaptive&&result->certified) break;
        }
    }
    result->disagreements=s;
    for(uint8_t k=1;k<NCLASS;k++)
        if(votes[k]>votes[result->prediction]) result->prediction=k;
}
