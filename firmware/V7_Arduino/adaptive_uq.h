#ifndef ADAPTIVE_UQ_H
#define ADAPTIVE_UQ_H
#include <stdint.h>
#include "model_inference.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    uint16_t passes;
    uint16_t disagreements;
    uint8_t certified;
    uint8_t prediction;
} UQResult;
uint8_t uq_certified(uint16_t passes,uint16_t disagreements);
void uq_run(const int8_t *x,uint16_t cap,uint8_t adaptive,uint32_t seed,UQResult *result);
#ifdef __cplusplus
}
#endif
#endif
