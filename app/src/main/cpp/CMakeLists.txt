cmake_minimum_required(VERSION 3.22)
project(titan CXX)

# Shaders are compiled here and end up in shaders.inc as {"name", {words}}, one version for each number of tokens.
find_program(GLSLC glslc PATHS ${ANDROID_NDK}/shader-tools/${ANDROID_HOST_TAG} NO_DEFAULT_PATH REQUIRED)
set(GEN ${CMAKE_CURRENT_BINARY_DIR}/gen)
file(MAKE_DIRECTORY ${GEN})
set(table "")
set(outputs "")
macro(shader name source)
  add_custom_command(OUTPUT ${GEN}/${name}.inc
    COMMAND ${GLSLC} --target-env=vulkan1.3 -O -mfmt=c ${ARGN} -o ${GEN}/${name}.inc ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${source}.comp
    DEPENDS shaders/${source}.comp shaders/common.glsl VERBATIM)
  string(APPEND table "{\"${name}\",\n#include \"${name}.inc\"\n},\n")
  list(APPEND outputs ${GEN}/${name}.inc)
endmacro()
foreach(name add keep query soft start ple final first)
  shader(${name} ${name})
endforeach()
foreach(T 8 12 16)
  foreach(name rows4 rows8 gates scores values)
    shader(${name}_${T} ${name} -DT=${T})
  endforeach()
  shader(gated_${T} rows8 -DT=${T} -DGATED)
endforeach()
file(GENERATE OUTPUT ${GEN}/shaders.inc CONTENT "${table}")
set_source_files_properties(gpu.cc PROPERTIES OBJECT_DEPENDS "${outputs}")

add_library(titan SHARED jni.cc engine.cc gpu.cc)
target_include_directories(titan PRIVATE ${GEN})
target_link_libraries(titan PRIVATE vulkan)
target_compile_features(titan PRIVATE cxx_std_20)
# Always optimised: a debug build of the kernels would be useless. i8mm is checked at run time before any of this runs.
target_compile_options(titan PRIVATE -O3 -Wall -Wextra -Wno-missing-field-initializers -march=armv8.2-a+dotprod+i8mm+fp16)
