# Firmware (phase 2)

ESP-IDF firmware for an **ESP32-S3** that runs the int8 autoencoder with TensorFlow Lite Micro
(Espressif's `esp-tflite-micro`, which uses ESP-NN optimised kernels). One code base, three modes,
picked in `idf.py menuconfig` → *Edge Anomaly Node* → *Firmware mode*:

| Mode | Needs a sensor | What it does |
| --- | --- | --- |
| **SELFTEST** (default) | no | Scores 35 held-out CWRU windows, checks each against the host int8 result, then measures latency per window, tensor-arena use and free heap |
| **CAPTURE** | INMP441 | Streams raw microphone samples to the PC over USB, recorded with `tools/record_serial.py` |
| **LIVE** | INMP441 + LED | Scores every 256-sample window, raises the LED when 5 of the last 8 windows are anomalous |

The detector itself (`main/anomaly_detector.cc`: normalise → quantise → invoke → dequantise →
reconstruction MSE) has no ESP-specific code, and `host_test/` builds the same file for the PC.

## Hardware

| Part | Notes |
| --- | --- |
| ESP32-S3 dev board (e.g. ESP32-S3-DevKitC-1 N8R8) | Use the port labelled **USB** (native USB), not **UART**: capture mode needs its speed |
| INMP441 I2S MEMS microphone | 24-bit, mono; the firmware reads the left slot |
| LED + 330 Ω resistor | Alarm output. The DevKitC's on-board RGB LED is addressable, so use a plain LED |
| A small fan or DC motor | Test rig; a bit of tape or a small weight on one blade makes an unbalance fault |

Wiring (GPIOs are the menuconfig defaults):

| INMP441 | ESP32-S3 |
| --- | --- |
| VDD | 3V3 |
| GND | GND |
| L/R | GND (left channel) |
| SCK | GPIO 4 |
| WS | GPIO 5 |
| SD | GPIO 6 |

LED: GPIO 2 → 330 Ω → LED anode, LED cathode → GND.

## Build and flash

Install [ESP-IDF v5.4](https://docs.espressif.com/projects/esp-idf/en/v5.4/esp32s3/get-started/), then:

```bash
cd firmware
idf.py set-target esp32s3
idf.py build flash monitor        # SELFTEST by default; idf.py menuconfig to change mode
```

The first build downloads `esp-tflite-micro` through the component manager.

Self-test output looks like this (scores from the host run; on the chip the `BENCH` lines are
the numbers to put in the main README):

```
 0 normal     score 0.35261 expected 0.35335 ok    PASS
 ...
34 outer_021  score 0.83884 expected 0.84128 ALARM PASS
SELFTEST PASSED: 35/35 vectors passed
BENCH latency per window: ... ms (window spans 21.3 ms of signal, ...% duty)
BENCH tensor arena used: ... bytes
```

## Record your own machine and train for it

The CWRU model was trained on one lab rig, so for a real machine the model is retrained on
that machine's own healthy sound. Everything runs at the model's 12 kHz.

1. Flash in **CAPTURE** mode, then record (`pip install pyserial`):
   ```bash
   python -m tools.record_serial --port COM5 --seconds 60 data/custom/healthy/fan_01.wav
   python -m tools.record_serial --port COM5 --seconds 30 data/custom/fault/fan_tape_01.wav
   ```
   Record healthy audio in a few sessions (several minutes in total); fault audio is only used
   to test the model.
2. Train, evaluate and export: `python -m ml.custom` writes `models/custom/model_data.h`,
   `model_config.h` (sample rate, alarm threshold) and `report.json`.
3. In menuconfig turn on *Use the model trained on your own recordings*, select **LIVE** and flash.

## Host test

Checks the firmware's detector without a board:

```bash
git clone https://github.com/tensorflow/tflite-micro.git
make -C tflite-micro -f tensorflow/lite/micro/tools/make/Makefile microlite
make -C firmware/host_test TFLM_DIR=$(pwd)/tflite-micro run
```

Result: 35/35 vectors pass, worst score difference 0.64 % against the host int8 interpreter,
tensor arena 19.5 KB. CI runs this and builds all three firmware modes on every pull request
(ESP-IDF v5.4, esp-tflite-micro 1.4.4): images are 220 KB (capture), 366 KB (live) and 374 KB
(self-test, which carries the test vectors).

To regenerate the vectors after re-exporting the model: `python -m tools.export_test_vectors`
(needs the CWRU files in `data/raw/`).
