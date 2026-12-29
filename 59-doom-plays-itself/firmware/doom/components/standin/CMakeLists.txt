idf_component_register(SRCS standin.c INCLUDE_DIRS include REQUIRES esp-nn esp_partition esp_timer)
target_compile_options(${COMPONENT_LIB} PRIVATE -O2)
