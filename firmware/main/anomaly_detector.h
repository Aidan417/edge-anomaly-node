// Platform-independent anomaly detector: TFLite Micro + the int8 autoencoder.
//
// The same code builds for the ESP32 (firmware/main) and for the host
// (firmware/host_test), so the host test checks exactly what runs on the chip.
#pragma once

#include <cstddef>
#include <cstdint>

namespace anomaly {

constexpr int kWindow = 256;              // samples per window, as in training
constexpr size_t kArenaSize = 48 * 1024;  // tensor arena; Detector::ArenaUsed() reports real use

class Detector {
 public:
  // Loads the model and allocates tensors in `arena` (kArenaSize bytes,
  // 16-byte aligned). Returns false and fills `error` if anything fails.
  bool Init(uint8_t* arena, size_t arena_size, const char** error);

  // Anomaly score of one raw window of kWindow samples: the window is
  // normalised to zero mean / unit variance, quantised to int8, run through
  // the autoencoder, dequantised, and the mean squared reconstruction error
  // is returned. Mirrors tools/export_test_vectors.py::int8_scores.
  // Returns a negative value if inference fails.
  float Score(const float* raw_window);

  size_t ArenaUsed() const;

 private:
  void* interpreter_ = nullptr;  // tflite::MicroInterpreter*, kept opaque here
  float in_scale_ = 0.f, out_scale_ = 0.f;
  int in_zero_ = 0, out_zero_ = 0;
  float normalised_[kWindow];
};

// Alarm when `votes_needed` of the last `history` window decisions are
// anomalous, so one noisy window does not trigger it.
class MajorityVote {
 public:
  MajorityVote(int history, int votes_needed);  // history is capped at 32
  bool Push(bool anomalous);

 private:
  static constexpr int kMax = 32;
  int history_, needed_;
  bool ring_[kMax] = {};
  int head_ = 0, filled_ = 0;
};

}  // namespace anomaly
