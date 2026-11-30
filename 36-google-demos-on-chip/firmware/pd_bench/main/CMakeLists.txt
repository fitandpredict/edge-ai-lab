idf_component_register(
    SRCS "app_main.cc" "model_settings.cc" "person_detect_model_data.cc"
    PRIV_REQUIRES esp_driver_usb_serial_jtag esp_timer
    INCLUDE_DIRS "")
