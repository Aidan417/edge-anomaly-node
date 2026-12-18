// Edge Anomaly Node firmware (ESP32-S3). Mode is chosen in menuconfig:
//   SELFTEST  score the exported CWRU test vectors, check them, benchmark
//   CAPTURE   stream INMP441 samples to the PC (tools/record_serial.py)
//   LIVE      score the microphone continuously and drive the alarm LED
#include <cinttypes>
#include <cmath>
#include <cstdio>

#include "anomaly_detector.h"
#include "driver/gpio.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "mic_i2s.h"
#include "model_config.h"  // MODEL_THRESHOLD, MODEL_SAMPLE_RATE_HZ for the model in use
#include "sdkconfig.h"
#include "serial_stream.h"

#if CONFIG_EAN_MODE_SELFTEST
#include "test_vectors.h"
#endif

static const char *TAG = "ean";

namespace {

alignas(16) uint8_t g_arena[anomaly::kArenaSize];
anomaly::Detector g_detector;

bool InitDetector() {
  const char *err = nullptr;
  if (!g_detector.Init(g_arena, sizeof(g_arena), &err)) {
    ESP_LOGE(TAG, "detector init failed: %s", err);
    return false;
  }
  ESP_LOGI(TAG, "model: %s, tensor arena used %u / %u bytes", MODEL_NAME,
           (unsigned)g_detector.ArenaUsed(), (unsigned)anomaly::kArenaSize);
  return true;
}

#if CONFIG_EAN_MODE_SELFTEST
void RunSelfTest() {
#if !MODEL_IS_CWRU
  ESP_LOGW(TAG, "self-test vectors belong to the CWRU model; scores will not match a custom model");
#endif
  // Same tolerance as firmware/host_test: reference and ESP-NN kernels may
  // round a requantisation step differently.
  constexpr float kRelTol = 0.02f;
  int failures = 0;
  float worst = 0.f;
  for (int i = 0; i < TV_COUNT; ++i) {
    const float got = g_detector.Score(tv_windows[i]);
    const float want = tv_expected_score[i];
    const float rel = fabsf(got - want) / want;
    if (rel > worst) worst = rel;
    const bool alarm = got > TV_THRESHOLD, want_alarm = want > TV_THRESHOLD;
    const bool decision_ok = alarm == want_alarm || fabsf(want - TV_THRESHOLD) <= kRelTol * TV_THRESHOLD;
    const bool ok = got >= 0.f && rel <= kRelTol && decision_ok;
    failures += !ok;
    printf("%2d %-10s score %.5f expected %.5f %s %s\n", i, tv_labels[i], got, want,
           alarm ? "ALARM" : "ok   ", ok ? "PASS" : "FAIL");
  }
  printf("worst relative score difference: %.4f%%\n", worst * 100.f);
  printf("SELFTEST %s: %d/%d vectors passed\n", failures ? "FAILED" : "PASSED", TV_COUNT - failures, TV_COUNT);

  // Benchmark: full Score() (normalise + quantise + invoke + error) per window.
  constexpr int kRuns = 200;
  const int64_t t0 = esp_timer_get_time();
  for (int r = 0; r < kRuns; ++r) g_detector.Score(tv_windows[r % TV_COUNT]);
  const int64_t us = esp_timer_get_time() - t0;
  const float per_window_ms = us / 1000.f / kRuns;
  const float window_ms = 1000.f * anomaly::kWindow / MODEL_SAMPLE_RATE_HZ;
  printf("BENCH latency per window: %.3f ms (window spans %.1f ms of signal, %.1f%% duty)\n",
         per_window_ms, window_ms, 100.f * per_window_ms / window_ms);
  printf("BENCH tensor arena used: %u bytes\n", (unsigned)g_detector.ArenaUsed());
  printf("BENCH free internal heap: %u bytes, min ever %u bytes\n",
         (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
         (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL));
}
#endif

#if CONFIG_EAN_MODE_CAPTURE || CONFIG_EAN_MODE_LIVE
bool InitMic() {
  esp_err_t err = mic_init(MODEL_SAMPLE_RATE_HZ, CONFIG_EAN_I2S_BCLK_GPIO, CONFIG_EAN_I2S_WS_GPIO,
                           CONFIG_EAN_I2S_DIN_GPIO);
  if (err != ESP_OK) {
    ESP_LOGE(TAG, "microphone init failed: %s", esp_err_to_name(err));
    return false;
  }
  ESP_LOGI(TAG, "microphone at %d Hz", MODEL_SAMPLE_RATE_HZ);
  return true;
}
#endif

#if CONFIG_EAN_MODE_CAPTURE
void RunCapture() {
  if (!InitMic() || stream_init() != ESP_OK) return;
  ESP_LOGI(TAG, "streaming; run tools/record_serial.py on the PC");
  esp_log_level_set("*", ESP_LOG_NONE);  // keep the binary stream clean from here on
  static int32_t raw[anomaly::kWindow];
  static int16_t out[anomaly::kWindow];
  for (;;) {
    if (mic_read(raw, anomaly::kWindow) != ESP_OK) continue;
    for (int i = 0; i < anomaly::kWindow; ++i) out[i] = static_cast<int16_t>(raw[i] >> 8);
    stream_frame(out, anomaly::kWindow);
  }
}
#endif

#if CONFIG_EAN_MODE_LIVE
void RunLive() {
  if (!InitMic()) return;
  gpio_reset_pin(static_cast<gpio_num_t>(CONFIG_EAN_LED_GPIO));
  gpio_set_direction(static_cast<gpio_num_t>(CONFIG_EAN_LED_GPIO), GPIO_MODE_OUTPUT);
  anomaly::MajorityVote vote(CONFIG_EAN_VOTE_HISTORY, CONFIG_EAN_VOTE_NEEDED);
  static int32_t raw[anomaly::kWindow];
  static float window[anomaly::kWindow];
  uint32_t n = 0;
  for (;;) {
    if (mic_read(raw, anomaly::kWindow) != ESP_OK) continue;
    for (int i = 0; i < anomaly::kWindow; ++i) window[i] = static_cast<float>(raw[i]);
    const int64_t t0 = esp_timer_get_time();
    const float score = g_detector.Score(window);
    const int64_t us = esp_timer_get_time() - t0;
    const bool alarm = vote.Push(score > MODEL_THRESHOLD);
    gpio_set_level(static_cast<gpio_num_t>(CONFIG_EAN_LED_GPIO), alarm);
    if (++n % 16 == 0 || alarm) {
      printf("window %" PRIu32 " score %.4f threshold %.4f %s (%lld us)\n", n, score, MODEL_THRESHOLD,
             alarm ? "ALARM" : "ok", static_cast<long long>(us));
    }
  }
}
#endif

}  // namespace

extern "C" void app_main(void) {
#if CONFIG_EAN_MODE_CAPTURE
  RunCapture();  // the stream needs no model
#else
  if (!InitDetector()) return;
#if CONFIG_EAN_MODE_SELFTEST
  RunSelfTest();
#elif CONFIG_EAN_MODE_LIVE
  RunLive();
#endif
#endif
  for (;;) vTaskDelay(pdMS_TO_TICKS(1000));
}
