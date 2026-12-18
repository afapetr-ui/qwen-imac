#pragma once
#ifdef __cplusplus
extern "C" {
#endif
// Each queue item is a quarter of a single expert. Both widths are multiples of 128.
enum { PA_SLICES = 4 };
bool pa_slice(const struct ggml_compute_params *, struct ggml_tensor *, int, int, const int32_t *, char *, int);
#ifdef __cplusplus
}
#endif
