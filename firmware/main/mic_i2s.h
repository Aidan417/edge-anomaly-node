// INMP441 I2S MEMS microphone (mono, left channel: wire L/R to GND).
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

esp_err_t mic_init(uint32_t sample_rate_hz, int bclk_gpio, int ws_gpio, int din_gpio);
// Blocks until `n` samples are read. Samples are 24-bit, sign-extended to int32.
esp_err_t mic_read(int32_t *samples, size_t n);

#ifdef __cplusplus
}
#endif
