// Stands in for the real kernels.h, which needs an ARM compiler, when gpu.cc is built for this PC.
#pragma once
#define INLINE inline
asm(".macro wfe\n pause\n .endm");   // gpu.cc waits with this ARM instruction
