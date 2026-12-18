// Binary sample stream over the native USB port, read by tools/record_serial.py.
// Frame: "EAN1" | uint16 little-endian sample count | int16 samples.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

esp_err_t stream_init(void);
void stream_frame(const int16_t *samples, uint16_t n);

#ifdef __cplusplus
}
#endif
