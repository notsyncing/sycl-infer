if(NOT EXISTS "${IN}")
  message(FATAL_ERROR "embed_zebin: input ${IN} missing")
endif()
file(READ "${IN}" HEX HEX)
if("${HEX}" STREQUAL "")
  message(FATAL_ERROR "embed_zebin: input ${IN} is empty")
endif()
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," BYTES "${HEX}")
if(NOT DEFINED NS)
  set(NS moe_dpas_ocl_zebin)
endif()
file(WRITE "${OUT}"
"#pragma once\n"
"#include <cstddef>\n"
"namespace si { namespace ${NS} {\n"
"static const unsigned char kZebin[] = {${BYTES}};\n"
"static const size_t kZebinSize = sizeof(kZebin);\n"
"} }\n")
