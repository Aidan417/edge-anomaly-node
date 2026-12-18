# The CWRU model (models/) is the default; menuconfig can switch to a model you
# trained on your own recordings with ml/custom.py (models/custom/).
set(model_dir "../../models")
if(CONFIG_EAN_CUSTOM_MODEL)
    set(model_dir "../../models/custom")
endif()

idf_component_register(
    SRCS "main.cc" "anomaly_detector.cc" "mic_i2s.c" "serial_stream.c"
    INCLUDE_DIRS "." "${model_dir}"
    PRIV_REQUIRES driver esp_timer)
