#include "mic_i2s.h"

#include "driver/i2s_std.h"
#include "freertos/FreeRTOS.h"

static i2s_chan_handle_t s_rx;

esp_err_t mic_init(uint32_t sample_rate_hz, int bclk_gpio, int ws_gpio, int din_gpio) {
    i2s_chan_config_t chan = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_AUTO, I2S_ROLE_MASTER);
    esp_err_t err = i2s_new_channel(&chan, NULL, &s_rx);
    if (err != ESP_OK) return err;

    // The INMP441 sends 24-bit samples MSB-first in a 32-bit Philips slot.
    i2s_std_config_t cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(sample_rate_hz),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = bclk_gpio,
            .ws = ws_gpio,
            .dout = I2S_GPIO_UNUSED,
            .din = din_gpio,
            .invert_flags = {.mclk_inv = false, .bclk_inv = false, .ws_inv = false},
        },
    };
    cfg.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;
    err = i2s_channel_init_std_mode(s_rx, &cfg);
    if (err != ESP_OK) return err;
    return i2s_channel_enable(s_rx);
}

esp_err_t mic_read(int32_t *samples, size_t n) {
    size_t want = n * sizeof(int32_t), got = 0;
    while (got < want) {
        size_t chunk = 0;
        esp_err_t err = i2s_channel_read(s_rx, (uint8_t *)samples + got, want - got, &chunk, portMAX_DELAY);
        if (err != ESP_OK) return err;
        got += chunk;
    }
    for (size_t i = 0; i < n; ++i) samples[i] >>= 8;  // 24-bit value in the top bits
    return ESP_OK;
}
