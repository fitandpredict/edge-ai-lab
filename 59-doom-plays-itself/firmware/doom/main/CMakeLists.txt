idf_component_register(SRCS app_main.c REQUIRES prboom prboom-esp32-compat standin arena)
if(RISK_CHECK)
  target_compile_definitions(${COMPONENT_LIB} PRIVATE RISK_CHECK=1)
endif()
