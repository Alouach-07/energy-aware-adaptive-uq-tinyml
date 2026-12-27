#include "model_inference.h"
#include "model_weights.h"
#ifdef __AVR__
#include <avr/pgmspace.h>
#define RD8(p) ((int8_t)pgm_read_byte(p))
#define RD32(p) ((int32_t)pgm_read_dword(p))
#else
#define RD8(p) (*(p))
#define RD32(p) (*(p))
#endif

void model_prefix(const int8_t *x, uint8_t *h) {
    for (uint8_t j=0; j<HIDDEN_DIM; j++) {
        int32_t acc=RD32(&B1[j]);
        for (uint16_t i=0; i<INPUT_DIM; i++)
            acc+=(int32_t)RD8(&W1[j][i])*(int32_t)x[i];
        if (acc<=0) { h[j]=0; continue; }
        int64_t q=((int64_t)acc*(int64_t)REQUANT_MULT+(1L<<(REQUANT_SHIFT-1)))>>REQUANT_SHIFT;
        h[j]=(uint8_t)(q>127?127:q);
    }
}

static uint32_t next_u32(uint32_t *state) {
    uint32_t x=*state;
    if (!x) x=UINT32_C(0x6d2b79f5);
    x^=x<<13; x^=x>>17; x^=x<<5;
    *state=x;
    return x;
}

uint8_t model_class(const uint8_t *h, uint32_t *rng, uint8_t stochastic) {
    uint8_t masked[HIDDEN_DIM];
    for (uint8_t j=0;j<HIDDEN_DIM;j++) {
        masked[j]=h[j];
        if (stochastic && next_u32(rng)<UINT32_C(1288490189)) masked[j]=0;
    }
    uint8_t best=0;
    int32_t best_logit=INT32_MIN;
    for (uint8_t k=0;k<NCLASS;k++) {
        int32_t dot=0;
        for (uint8_t j=0;j<HIDDEN_DIM;j++)
            dot+=(int32_t)RD8(&W2[k][j])*(int32_t)masked[j];
        // Inverted dropout at p=0.30. Multiply all logits by 7 to avoid division.
        int32_t logit=stochastic?10L*dot+7L*RD32(&B2[k]):dot+RD32(&B2[k]);
        if (logit>best_logit) { best_logit=logit;best=k; }
    }
    return best;
}

uint8_t model_predict(const int8_t *x) {
    uint8_t h[HIDDEN_DIM];
    uint32_t rng=1;
    model_prefix(x,h);
    return model_class(h,&rng,0);
}
