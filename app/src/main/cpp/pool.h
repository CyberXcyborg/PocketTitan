// Fork-join pool for one caller and its helpers, each pinned to a core.
// A forward pass makes hundreds of tiny jobs, so helpers wait in WFE (wakes in well under a microsecond)
// and only go to sleep in the kernel when no job came for a while.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <thread>
#include <unistd.h>
#include <vector>

// The workers' cores with their relative speeds, and cores where a thread only stays awake while there is work.
struct Cores {
  std::vector<int> cpus;
  std::vector<float> speeds;
  std::vector<int> awake;
  Cores big() const {   // only the fast ones
    Cores b;
    for (size_t i = 0; i < cpus.size(); i++) if (speeds[i] == 1) b.cpus.push_back(cpus[i]), b.speeds.push_back(1);
    return b;
  }
};

// The big cores, fastest first, then up to `small` of the small ones. Small cores share their vector unit in pairs, so
// only every second one is worth using; that also leaves some for the rest of the phone. Those are kept awake: the phone
// sets one clock for all small cores by how busy the whole group is, and RAM access gets slower along with it. On the
// S22 Ultra a pass takes 105 ms if half of the group sleeps, 92 to 96 ms if it does not.
inline Cores pickCores(int small) {
  std::vector<std::pair<long, int>> c;
  for (int i = 0;; i++) {
    char path[80];
    long khz = 0;
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
    FILE* f = fopen(path, "r");
    if (!f) break;
    if (fscanf(f, "%ld", &khz) != 1) khz = 0;
    fclose(f);
    c.push_back({-khz, i});
  }
  if (c.empty()) return {{0}, {1}, {}};
  std::sort(c.begin(), c.end());
  Cores out;
  for (auto& [khz, cpu] : c) {
    const bool big = khz * 10 <= c[0].first * 7;   // at least 70% of the fastest clock
    if (!big && (cpu % 2 == 0 || small-- <= 0)) out.awake.push_back(cpu);
    else out.cpus.push_back(cpu), out.speeds.push_back(big ? 1.f : 0.4f);
  }
  return out;
}

class Pool {
 public:
  explicit Pool(const Cores& c) : cpus_(c.cpus), share_(c.speeds) {   // the speeds are used to size the workers' steps
    cpus_.insert(cpus_.end(), c.awake.begin(), c.awake.end());
    float sum = 0;
    for (float s : share_) sum += s;
    for (float& s : share_) s /= 2 * sum;
    for (int i = 1; i < (int)cpus_.size(); i++) threads_.emplace_back([this, i] { if (i < size()) help(i); else stayAwake(); });
  }
  ~Pool() {
    fn_ = nullptr;
    post();
    for (auto& t : threads_) t.join();
  }
  static constexpr int LONG = 1500, SHORT = 5;
  std::atomic<int> patience{LONG};   // rounds of WFE, up to 0.1 ms each, before a helper without work goes to sleep
  void wake() { patience = LONG, run(size(), 1, [](int, int, int) {}); }   // so that the next job finds all helpers awake
  int size() const { return (int)share_.size(); }   // workers, the caller included

  // Ties the caller and every thread to its core. Call it often: Android forgets this when the app leaves the screen.
  void pin() {
    for (size_t i = 0; i < cpus_.size(); i++) {
      cpu_set_t s;
      CPU_ZERO(&s);
      CPU_SET(cpus_[i], &s);   // best effort: an unpinned thread still computes the right thing
      sched_setaffinity(i ? pthread_gettid_np(threads_[i - 1].native_handle()) : 0, sizeof s, &s);
    }
  }

  // f(begin, end, worker) over [0, n), in steps of at most `grain`. Steps shrink towards the end, and slow cores take
  // smaller ones, so that all workers finish together. bigOnly: a few short pieces that a slow core would only delay.
  template <class F>
  void run(int n, int grain, F&& f, bool bigOnly = false) {
    if (n <= grain || size() == 1) {
      for (int a = 0; a < n; a += grain) f(a, std::min(a + grain, n), 0);   // callers size buffers for one grain
      return;
    }
    n_ = n;
    grain_ = grain;
    least_ = bigOnly ? share_[0] * 0.7f : 0;
    ctx_ = (void*)&f;
    fn_ = [](void* c, int a, int b, int w) { (*(std::remove_reference_t<F>*)c)(a, b, w); };
    next_.store(0, std::memory_order_relaxed);
    done_.store(0, std::memory_order_relaxed);
    post();
    work(0);
    waitFor(done_, [this](uint32_t v) { return v + 1 == share_.size(); }, false);
  }

 private:
  using Fn = void (*)(void*, int, int, int);

  void post() {
    gen_.fetch_add(1);
    if (sleepers_.load()) gen_.notify_all();
  }
  void work(int w) {
    if (share_[w] < least_) return;
    for (int a = next_.load(std::memory_order_relaxed); a < n_;) {
      const int step = std::clamp((int)((n_ - a) * share_[w]), 1, grain_);
      if (next_.compare_exchange_weak(a, a + step, std::memory_order_relaxed)) {
        fn_.load(std::memory_order_relaxed)(ctx_, a, a + step, w);
        a = next_.load(std::memory_order_relaxed);
      }
    }
  }
  // Spins in WFE on the exclusive monitor of `v`. Returns early after a while if maySleep.
  template <class P>
  uint32_t waitFor(std::atomic<uint32_t>& v, P ready, bool maySleep) {
    uint32_t x = v.load(std::memory_order_acquire);
    for (int i = 0; !ready(x); i++) {
      if (maySleep && i > patience) return x;
      asm volatile("ldaxr %w0, [%1]" : "=&r"(x) : "r"(&v) : "memory");
      if (ready(x)) break;
      asm volatile("wfe" ::: "memory");
      x = v.load(std::memory_order_acquire);
    }
    return x;
  }
  // Waits for a job after number `seen`: awake at first, asleep if none comes for a while. Returns the latest number.
  uint32_t await(uint32_t seen) {
    for (;;) {
      if (const uint32_t v = waitFor(gen_, [&](uint32_t v) { return v != seen; }, true); v != seen) return v;
      sleepers_.fetch_add(1);
      gen_.wait(seen);
      sleepers_.fetch_sub(1);
    }
  }
  void help(int w) {
    for (uint32_t job = 1;; job++) {
      await(job - 1);
      if (!fn_) return;
      work(w);
      done_.fetch_add(1, std::memory_order_release);
    }
  }
  void stayAwake() {
    setpriority(PRIO_PROCESS, gettid(), 19);   // anything else that wants this core goes first
    for (uint32_t seen = 0; fn_ || !seen;) seen = await(seen);
  }

  std::vector<int> cpus_;
  std::vector<float> share_;
  alignas(128) std::atomic<uint32_t> gen_{0};
  std::atomic<int> sleepers_{0};
  std::atomic<Fn> fn_{nullptr};
  void* ctx_ = nullptr;
  int n_ = 0, grain_ = 1;
  float least_ = 0;
  alignas(128) std::atomic<int> next_{0};
  alignas(128) std::atomic<uint32_t> done_{0};
  std::vector<std::thread> threads_;   // thread i belongs to cpus_[i + 1]: first the helpers, then those that stay awake
};
