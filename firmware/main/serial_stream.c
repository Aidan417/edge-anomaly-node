#include "serial_stream.h"

#include "driver/usb_serial_jtag.h"
#include "freertos/FreeRTOS.h"

esp_err_t stream_init(void) {
    usb_serial_jtag_driver_config_t cfg = {.tx_buffer_size = 8192, .rx_buffer_size = 256};
    return usb_serial_jtag_driver_install(&cfg);
}

void stream_frame(const int16_t *samples, uint16_t n) {
    const uint8_t header[6] = {'E', 'A', 'N', '1', (uint8_t)(n & 0xff), (uint8_t)(n >> 8)};
    usb_serial_jtag_write_bytes(header, sizeof(header), portMAX_DELAY);
    usb_serial_jtag_write_bytes(samples, n * sizeof(int16_t), portMAX_DELAY);
}
