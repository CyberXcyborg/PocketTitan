// Tells Samsung's brake from heat. Both hold the GPU at 500 MHz, where a pass over 8 tokens takes 160 ms. The brake comes at
// once and goes away when the GPU works without pauses and the CPU is quiet. Heat comes in steps (999, 711, 605, 500 MHz),
// up to 137 ms before the last one, and only cooling helps. The brake can fall in the middle of a pass, which then takes any time
// between fast and 160 ms. So one of the last two passes has to be fast, not just the last one.
#pragma once
#include <algorithm>

struct Brake {
  bool on = false;
  int rounds = 0;     // with filler since it came on
  double last = 0, before = 0;   // seconds of the last two passes that counted, 0 = none yet

  // Call after every pass. alone: the screen did not draw in between. work: the CPU has its turn now.
  // True: the GPU should get filler work for that time.
  bool pass(double seconds, int T, bool alone, bool work) {
    if (T > 8 || !alone) return false;   // its time does not tell how fast the GPU is
    if (seconds <= 0.140) on = false, rounds = 0;
    else if (std::min(last, before) < 0.105) on = true;
    before = last, last = seconds;
    if (!on || !work) return false;
    if (++rounds == 100) on = false;     // so long, it must be heat after all; stays off until a pass is fast again
    return true;
  }
};
