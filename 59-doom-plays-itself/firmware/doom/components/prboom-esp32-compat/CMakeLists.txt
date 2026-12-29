set(srcs i_main.c i_network.c i_system.c i_video.c
         buzzer.c
         oled.c picture.c)
set(requires esp_driver_i2c esp_driver_usb_serial_jtag esp_driver_ledc esp_driver_gpio vfs esp_partition esp_timer prboom standin)

idf_component_register(SRCS ${srcs}
                       INCLUDE_DIRS include
                       REQUIRES ${requires})

# These headers are part of the component's source set for CMake-aware IDEs.
file(GLOB component_headers CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_LIST_DIR}/*.h"
     "${CMAKE_CURRENT_LIST_DIR}/include/*.h"
     "${CMAKE_CURRENT_LIST_DIR}/dbopl/*.h")
target_sources(${COMPONENT_LIB} PRIVATE ${component_headers})

# Conversion, synthesis and PCM mixing share the release speed settings.
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -fwrapv -fno-strict-aliasing)

# The code uses C23 true/false; ESP-IDF 5.4 defaults to gnu17 (6.x does not).
target_compile_options(${COMPONENT_LIB} PRIVATE -std=gnu23)
