// Host test: runs the firmware's anomaly detector (firmware/main/anomaly_detector.cc)
// against the exported test vectors with TFLite Micro built for the PC, and
// checks every score against the host int8 interpreter's.
//
//   make -C firmware/host_test TFLM_DIR=/path/to/tflite-micro run
#include <cmath>
#include <cstdio>

#include "anomaly_detector.h"
#include "test_vectors.h"

namespace {
// Reference kernels in TFLite Micro and in the host interpreter can round a
// requantisation step differently, so allow a small relative difference.
constexpr float kRelTol = 0.02f;
alignas(16) uint8_t arena[anomaly::kArenaSize];
}  // namespace

// Majority vote: alarm only once `needed` of the last `history` windows are anomalous.
bool VoteWorks() {
  anomaly::MajorityVote v(4, 3);
  const bool seq[] = {true, true, true, false, false, true, false, false};
  const bool want[] = {false, false, true, true, false, false, false, false};
  for (int i = 0; i < 8; ++i)
    if (v.Push(seq[i]) != want[i]) return false;
  return true;
}

int main() {
  if (!VoteWorks()) {
    std::printf("FAILED: majority vote\n");
    return 1;
  }
  std::printf("majority vote: PASS\n");
  anomaly::Detector det;
  const char* err = nullptr;
  if (!det.Init(arena, sizeof(arena), &err)) {
    std::printf("init failed: %s\n", err);
    return 1;
  }
  std::printf("tensor arena used: %zu of %zu bytes\n", det.ArenaUsed(), anomaly::kArenaSize);

  int failures = 0;
  float worst = 0.f;
  for (int i = 0; i < TV_COUNT; ++i) {
    const float got = det.Score(tv_windows[i]);
    const float want = tv_expected_score[i];
    const float rel = std::fabs(got - want) / want;
    if (rel > worst) worst = rel;
    const bool alarm = got > TV_THRESHOLD, want_alarm = want > TV_THRESHOLD;
    // A decision may only differ when the expected score sits within tolerance of the threshold.
    const bool decision_ok =
        alarm == want_alarm || std::fabs(want - TV_THRESHOLD) <= kRelTol * TV_THRESHOLD;
    const bool ok = got >= 0.f && rel <= kRelTol && decision_ok;
    if (!ok) ++failures;
    std::printf("%2d %-10s score %.5f expected %.5f %s %s\n", i, tv_labels[i], got, want,
                alarm ? "ALARM" : "ok   ", ok ? "PASS" : "FAIL");
  }
  std::printf("worst relative score difference: %.4f%%\n", worst * 100.f);
  std::printf("%s: %d/%d vectors passed\n", failures ? "FAILED" : "PASSED", TV_COUNT - failures,
              TV_COUNT);
  return failures ? 1 : 0;
}
