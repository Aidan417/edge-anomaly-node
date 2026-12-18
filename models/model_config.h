// Settings that belong with models/model_data.h (the CWRU bearing model).
// ml/custom.py writes the same file for a model trained on your own recordings.
#pragma once

#define MODEL_SAMPLE_RATE_HZ 12000
// Alarm threshold: 99th percentile of the int8 model's score on healthy
// validation windows (models/export_report_norm.json, "int8.threshold").
#define MODEL_THRESHOLD 0.576796710f
#define MODEL_NAME "CWRU bearing autoencoder (int8)"
#define MODEL_IS_CWRU 1
