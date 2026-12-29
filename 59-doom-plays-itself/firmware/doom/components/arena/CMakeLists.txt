idf_component_register(SRCS arena.c dice.c worm.c fly.c insider.c look.c eyes.c INCLUDE_DIRS include REQUIRES prboom esp-nn)
target_include_directories(${COMPONENT_LIB} PRIVATE ../prboom-esp32-compat/include)
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -ffp-contract=off -fwrapv -fno-strict-aliasing -std=gnu23)
