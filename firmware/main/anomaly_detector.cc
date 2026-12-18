#include "anomaly_detector.h"

#include <cmath>
#include <new>

#include "model_data.h"  // g_model: models/model_data.h, written by ml/export_tflite.py
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
// The schema header moved in newer TFLite Micro; accept either location.
#if __has_include("tensorflow/lite/micro/schema/schema_generated.h")
#include "tensorflow/lite/micro/schema/schema_generated.h"
#else
#include "tensorflow/lite/schema/schema_generated.h"
#endif

namespace anomaly {
namespace {

// Exactly the ops in autoencoder_norm_int8.tflite. Conv1D and Conv1DTranspose
// are lowered by the converter to EXPAND_DIMS + CONV_2D / TRANSPOSE_CONV + RESHAPE;
// the dynamic output shape of TRANSPOSE_CONV brings SHAPE, STRIDED_SLICE and
// CONCATENATION; ADD is the bias.
using OpResolver = tflite::MicroMutableOpResolver<8>;

OpResolver& Resolver() {
  static OpResolver resolver;
  static bool ready = false;
  if (!ready) {
    resolver.AddAdd();
    resolver.AddConcatenation();
    resolver.AddConv2D();
    resolver.AddExpandDims();
    resolver.AddReshape();
    resolver.AddShape();
    resolver.AddStridedSlice();
    resolver.AddTransposeConv();
    ready = true;
  }
  return resolver;
}

alignas(tflite::MicroInterpreter) uint8_t interpreter_storage[sizeof(tflite::MicroInterpreter)];

tflite::MicroInterpreter* As(void* p) { return static_cast<tflite::MicroInterpreter*>(p); }

}  // namespace

bool Detector::Init(uint8_t* arena, size_t arena_size, const char** error) {
  const tflite::Model* model = tflite::GetModel(g_model);
#ifdef TFLITE_SCHEMA_VERSION
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    *error = "model schema version does not match TFLite Micro";
    return false;
  }
#endif
  auto* interp = new (interpreter_storage) tflite::MicroInterpreter(model, Resolver(), arena, arena_size);
  interpreter_ = interp;
  if (interp->AllocateTensors() != kTfLiteOk) {
    *error = "AllocateTensors failed (tensor arena too small?)";
    return false;
  }
  TfLiteTensor* in = interp->input(0);
  TfLiteTensor* out = interp->output(0);
  if (in->type != kTfLiteInt8 || out->type != kTfLiteInt8 || in->bytes != kWindow ||
      out->bytes != kWindow) {
    *error = "unexpected input/output tensor type or size";
    return false;
  }
  in_scale_ = in->params.scale;
  in_zero_ = in->params.zero_point;
  out_scale_ = out->params.scale;
  out_zero_ = out->params.zero_point;
  return true;
}

float Detector::Score(const float* raw) {
  auto* interp = As(interpreter_);

  // Per-window zero mean / unit variance, accumulated in double to match numpy.
  double mean = 0.0;
  for (int i = 0; i < kWindow; ++i) mean += raw[i];
  mean /= kWindow;
  double var = 0.0;
  for (int i = 0; i < kWindow; ++i) {
    const double c = raw[i] - mean;
    var += c * c;
  }
  double sd = std::sqrt(var / kWindow);
  if (sd < 1e-6) sd = 1e-6;

  // Quantise. nearbyint rounds half to even, as numpy.round does.
  int8_t* q = interp->input(0)->data.int8;
  for (int i = 0; i < kWindow; ++i) {
    normalised_[i] = static_cast<float>((raw[i] - mean) / sd);
    float v = std::nearbyint(normalised_[i] / in_scale_ + in_zero_);
    if (v < -128.f) v = -128.f;
    if (v > 127.f) v = 127.f;
    q[i] = static_cast<int8_t>(v);
  }

  if (interp->Invoke() != kTfLiteOk) return -1.f;

  // Dequantise the reconstruction and compare it with the float input.
  const int8_t* r = interp->output(0)->data.int8;
  double se = 0.0;
  for (int i = 0; i < kWindow; ++i) {
    const double d = (r[i] - out_zero_) * static_cast<double>(out_scale_) - normalised_[i];
    se += d * d;
  }
  return static_cast<float>(se / kWindow);
}

size_t Detector::ArenaUsed() const { return As(interpreter_)->arena_used_bytes(); }

MajorityVote::MajorityVote(int history, int votes_needed)
    : history_(history < 1 ? 1 : (history > kMax ? kMax : history)), needed_(votes_needed) {}

bool MajorityVote::Push(bool anomalous) {
  ring_[head_] = anomalous;
  head_ = (head_ + 1) % history_;
  if (filled_ < history_) ++filled_;
  int votes = 0;
  for (int i = 0; i < filled_; ++i) votes += ring_[i];
  return votes >= needed_;
}

}  // namespace anomaly
