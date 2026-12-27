// A block of the line kernels with a thread for every one of a card's, that meet
// where the card's synchronise: included in front of fold.cu by test_fold_on_host.py.
#pragma once
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

struct Meet {
  std::mutex mutex;
  std::condition_variable all;
  unsigned count = 1, left = 1;
  unsigned long rounds = 0;

  void wait() {
    std::unique_lock<std::mutex> lock(mutex);
    const unsigned long round = rounds;
    if (--left == 0) {
      left = count, ++rounds;
      all.notify_all();
    } else {
      all.wait(lock, [&] { return rounds != round; });
    }
  }
};

// Each library's own: one that is `inline` would be shared by all of a process.
static Meet meeting;

template <class F> void lanes(unsigned count, F run) {
  meeting.count = meeting.left = count;
  std::vector<std::thread> threads;
  for (unsigned i = 0; i < count; ++i)
    threads.emplace_back([&, i] { run(i, count); });
  for (auto &t : threads)
    t.join();
  meeting.count = meeting.left = 1; // the passes of lines.cuh have one thread here
}

#define MRLANG_SYNC() meeting.wait()
#define MRLANG_FOLD_BLOCK(places, run) lanes(places, run)
