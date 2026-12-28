// brake.h on series of passes as the phone gives them: does it hold the CPU back and ask for filler only while it is the brake?
#include <cstdio>
#include <string>
#include "brake.h"

int failures = 0;
void check(bool good, const std::string& what) { printf("%s  %s\n", good ? "  ok" : "FAIL", what.c_str()), failures += !good; }

struct Phone {
  Brake b;
  int filled = 0;     // rounds with filler
  bool ever = false;  // the brake was on after some pass
  void pass(double seconds, int times = 1, int T = 8, bool alone = true, bool work = true) {
    for (; times--; ever |= b.on) filled += b.pass(seconds, T, alone, work);
  }
};

int main() {
  {
    Phone p;
    p.pass(.063, 20), check(!p.b.on && !p.filled, "cool: off, no filler");
    p.pass(.160), check(p.b.on && p.filled == 1, "a jump from 63 to 160 ms: on, filler at once");
    p.pass(.160, 9), check(p.b.on && p.filled == 10, "still 160 ms: on, filler in each round");
    p.pass(.063), check(!p.b.on && p.filled == 10, "63 ms again: off");
    p.pass(.160), check(p.b.on && p.filled == 11, "it can come back");
    p.pass(.120), check(!p.b.on && p.filled == 11, "120 ms is not slow: off");
    p.pass(.160, 9), check(!p.b.on && p.filled == 11, "160 ms after 120: heat, off");
  }
  for (double hit : {.070, .106, .120, .139, .150}) {
    Phone p;
    p.pass(.063, 20), p.pass(hit), p.pass(.160, 10);
    check(p.b.on && p.filled >= 10, "the brake falls inside a pass of " + std::to_string(int(hit * 1e3 + .5)) + " ms: on");
  }
  {
    Phone p;
    for (double s : {.063, .082, .112, .132, .160}) p.pass(s, 30);
    check(!p.ever && !p.filled, "heat in steps up to 160 ms: never on");
    for (double s : {.050, .132, .160, .280, .400}) for (int T : {9, 12, 16}) p.pass(s, 3, T, true, false), p.pass(s, 1, T);
    p.pass(.160, 30), check(!p.ever && !p.filled, "then a prompt of 12 and 16 tokens at a time, then 160 ms: never on");
    for (double s : {.063, .160, .200}) p.pass(s, 5, 8, false);
    p.pass(.160, 30), check(!p.ever && !p.filled, "then passes while the screen moves, then 160 ms: never on");
  }
  {
    Phone p;
    p.pass(.063), p.pass(.160, 10);
    const Brake before = p.b;
    p.pass(.063, 3, 8, false), p.pass(.180, 3, 8, false), p.pass(.132, 2, 16);
    check(p.b.on && p.b.rounds == before.rounds && p.b.last == before.last && p.filled == 10, "a moving screen and a prompt during the brake: no change, no filler");
    p.pass(.160, 200), check(p.filled == 100, "and the 100 rounds do not start again after them");
  }
  {
    Phone p;
    p.pass(.160), check(p.b.on && p.filled == 1, "the very first pass is slow: on");
    p.pass(.160, 98), check(p.b.on && p.filled == 99, "99 rounds: still on");
    p.pass(.160, 500), check(!p.b.on && p.filled == 100, "100 rounds of filler, then none");
    p.pass(.132, 5), p.pass(.160, 50), check(!p.b.on && p.filled == 100, "also not after 132 ms");
    p.pass(.063), p.pass(.160, 500), check(p.filled == 200, "a fast pass, then slow: 100 more");
  }
  {
    Phone p;
    p.pass(.063, 5, 1, true, false), p.pass(.160, 300, 1, true, false);
    check(p.b.on && !p.b.rounds && !p.filled, "warm-up: on, but no filler and nothing counted");
    p.pass(.160, 200), check(p.filled == 100, "the answer after it: 100 rounds of filler");
    p.pass(.063, 1, 1, true, false), p.pass(.160), check(p.b.on && p.filled == 101, "a fast warm-up pass counts as fast");
  }
  printf(failures ? "brake: %d FAILED\n" : "brake: all passed\n", failures);
  return failures > 0;
}
