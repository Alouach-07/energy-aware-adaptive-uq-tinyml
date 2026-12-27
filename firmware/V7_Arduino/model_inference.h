#ifndef MODEL_INFERENCE_H
#define MODEL_INFERENCE_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define INPUT_DIM 144
#define HIDDEN_DIM 24
#define NCLASS 6
void model_prefix(const int8_t *x, uint8_t *h);
uint8_t model_class(const uint8_t *h, uint32_t *rng, uint8_t stochastic);
uint8_t model_predict(const int8_t *x);
#ifdef __cplusplus
}
#endif
#endif
