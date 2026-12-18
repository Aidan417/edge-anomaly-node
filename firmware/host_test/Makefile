# Builds the firmware's detector for the PC against a host build of TFLite Micro.
#
#   git clone https://github.com/tensorflow/tflite-micro.git
#   make -C tflite-micro -f tensorflow/lite/micro/tools/make/Makefile microlite
#   make -C firmware/host_test TFLM_DIR=$(pwd)/tflite-micro run

TFLM_DIR ?= ../../../tflite-micro
TFLM_LIB := $(firstword $(wildcard $(TFLM_DIR)/gen/*/lib/libtensorflow-microlite.a))
DL := $(TFLM_DIR)/tensorflow/lite/micro/tools/make/downloads

CXX ?= g++
CXXFLAGS := -std=c++17 -O2 -fno-rtti -fno-exceptions -fno-threadsafe-statics \
  -DTFLM_REMOVE_VIRTUAL_DELETE -DTF_LITE_DISABLE_X86_NEON -DTF_LITE_USE_CTIME \
  -DFLATBUFFERS_LOCALE_INDEPENDENT=0 -DFLATBUFFERS_PREFER_PRINTF=1 -DTFLITE_SINGLE_ROUNDING=1 \
  -I../main -I../../models -I$(TFLM_DIR) -I$(DL)/flatbuffers/include

SRCS := host_test.cc ../main/anomaly_detector.cc

host_test: $(SRCS) ../main/anomaly_detector.h ../main/test_vectors.h ../../models/model_data.h
	@test -n "$(TFLM_LIB)" || { echo "libtensorflow-microlite.a not found under $(TFLM_DIR)/gen; build TFLite Micro first"; exit 1; }
	$(CXX) $(CXXFLAGS) $(SRCS) $(TFLM_LIB) -lm -o $@

run: host_test
	./host_test

clean:
	rm -f host_test

.PHONY: run clean
