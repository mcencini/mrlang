// How a network runs over the patches of an image: how many go through
// together, from a recorded launch or not, with which order of the axes.  Part
// of the planner: plain C++ on sizes in bytes and patches a second.  Python
// times the passes (src/mrlang/_denoiser.py); what is tried next, and what is
// kept, is decided here.
//
// Low memory comes first: what takes more must be clearly faster and stay below
// what needs no asking (`room`), and what takes less may be a little slower.

#ifndef MRLANG_COMMON_PATCHES_H
#define MRLANG_COMMON_PATCHES_H

#include <algorithm>
#include <cstdint>
#include <vector>

namespace mrlang::patches {

/// "auto" goes no further: docs/design/denoisers.md has what was measured.
constexpr int64_t MOST = 16;
/// A CUDA graph with no more memory than this is kept between calls.
constexpr int64_t KEPT = 64 << 20;
/// What may be taken for speed, about what is there on any card.
constexpr int64_t COMFORTABLE = 256 << 20;
/// Or this part of what the program holds on the card at that time: a program
/// of 6 GB is not the one for which 0.6 are many, and the denoiser is a third
/// faster for it.
constexpr double BESIDE = 0.1;
/// A graph has a pool of its own, in whole blocks (measured on an A40).
constexpr int64_t POOL = 20 << 20;
constexpr double GRAPH = 1.25;
/// What recording one again adds to a call, in times of the recording itself: its
/// memory is given back and asked for again too.  Measured on an A40 with 8
/// patches of 32^3 through a UNet: 13 ms, and calls of 224 patches 42 ms longer
/// than their passes.
constexpr double AGAIN = 3;
/// Passes that pay for recording one that is not kept.
constexpr int64_t WORTH_RECORDING = 8;
/// Passes in a call from which they are timed together, as they overlap.
constexpr int64_t LONG = 6;
/// How many times as fast a change must be that takes less memory, the same or
/// more.
constexpr double LESS = 0.95, SAME = 1.02, MORE = 1.1;
/// The network's copy leaves the card after a call if moving it back takes less
/// than this part of the call, at so many bytes a second (half of what PCIe 3
/// gives).
constexpr double MOVING = 0.02, LANE = 6e9;

struct Way {
  int64_t batch = 1;                // patches in one pass
  bool graph = false, last = false; // from a CUDA graph; channels last
  bool operator==(const Way &o) const {
    return batch == o.batch && graph == o.graph && last == o.last;
  }
};

/// Bytes that a pass may take for speed alone, beside `held` of the program,
/// which has had `highest` there already (the encoding of a reconstruction,
/// usually).
inline int64_t room(int64_t held, int64_t highest) {
  return std::max(
      {COMFORTABLE, int64_t(BESIDE * double(held)), highest - held});
}

/// Whether a graph of `batch` patches of `each` bytes (0: not known) may stay
/// between calls.
inline bool small(int64_t each, int64_t batch) {
  return (each ? each : KEPT + 1) * batch <= KEPT;
}

/// Whether recording a graph pays, over so many `patches`.
inline bool recording(int64_t each, int64_t batch, int64_t patches) {
  return small(each, batch) || patches >= WORTH_RECORDING * batch;
}

/// Whether a network of `size` bytes leaves the card after a call of `took`
/// seconds.
inline bool parked(int64_t size, double took) {
  return size > KEPT && double(size) <= MOVING * LANE * took;
}

/// Patches in one pass, as far as they fit in `budget`: those of the way found,
/// or as `asked` (0: not).  `limit`: what a card that was too full has left of
/// them; `each`: bytes of one, 0 before it was measured.
inline int64_t together(int64_t asked, int64_t found, int64_t limit,
                        int64_t each, int64_t budget) {
  if (asked)
    return std::min(asked, limit);
  if (!each)
    return 1;
  return std::clamp<int64_t>(budget / each, 1,
                             std::max<int64_t>(std::min(found, limit), 1));
}

/// Patches in one pass and its gradient: one takes `first` bytes, each of the
/// others `more`.
inline int64_t recorded(int64_t asked, int64_t limit, int64_t first,
                        int64_t more, int64_t room, int64_t budget) {
  limit = std::min(limit, MOST);
  if (asked)
    return std::min(asked, limit);
  const int64_t left = std::min(room, budget) - first;
  const int64_t others = left < 0 ? -1 : left / std::max<int64_t>(more, 1);
  return std::max<int64_t>(1, std::min(limit, 1 + others));
}

/// Planes of `area` voxels that go through a stack of filters together (WCRR):
/// enough for launches not to matter on a card, there (`card`) as many more as
/// need no asking, since each launch has less to do at its ends (A40, 256^2:
/// a gradient takes 209 ms with 4 planes, 162 with 10, 123 with 32; 32 planes of
/// 464^2: 105 ms with 2 together, 88 with 4, which hold 50 MiB more, 78 with 8;
/// the gradient of the weights, 12 images of 256^3: 8.1 s with 7, 6.8 with 16),
/// and no more than fit in `budget` bytes of float32 (negative: any).
/// `widths`: the channels before every filter, there and back, of which
/// `waiting` planes stay for the next; `images` run side by side up to the
/// middle.
inline int64_t planes(int64_t area, int64_t budget, int64_t images,
                      int64_t waiting, const std::vector<int64_t> &widths,
                      bool card) {
  constexpr int64_t TOGETHER = 1 << 18; // voxels
  int64_t count = std::clamp<int64_t>((TOGETHER + area - 1) / area,
                                     card ? 4 : 2, 32);
  int64_t all = 0, forth = 0, one = 0;
  for (std::size_t i = 0; i < widths.size(); ++i) {
    all += widths[i];
    forth += 2 * i < widths.size() ? widths[i] : 0;
    one = std::max(one, i ? widths[i - 1] + widths[i] : 0);
  }
  const int64_t kept = waiting * (all + (images - 1) * forth);
  one = images * one + (images + 1) * widths[0] +
        1; // the images, the gradient, the energy
  auto within = [&](int64_t bytes) {
    return int64_t(double(bytes) / double(4 * area) - double(kept)) / one;
  };
  // The gradient of the weights has four images: twice as much a plane.
  const int64_t easy = images > 2 ? 2 * COMFORTABLE : COMFORTABLE;
  if (card)
    count = std::max(count, std::min<int64_t>(within(easy), 32));
  if (budget >= 0)
    count = std::min(count, within(budget));
  return std::max<int64_t>(count, 1);
}

/// What a patch takes in a pass and what there is.
struct Load {
  int64_t flat = 0, last = 0;  // bytes of a patch, by the order; 0: not known
  int64_t patches = 1;         // of this call
  bool timed_together = false; // LONG passes or more
  int64_t limit = MOST;        // patches a pass, after one that did not fit
  int64_t budget = 0,
          room = 0; // bytes there are, and those that need no asking
  double recording_took = 0; // seconds, of the way that was timed

  int64_t each(const Way &w) const { return w.last ? last : flat; }
  int64_t takes(const Way &w) const {
    const int64_t one = each(w) ? each(w) : flat;
    return int64_t(double(one) * double(w.batch) * (w.graph ? GRAPH : 1.0)) +
           w.graph * POOL;
  }
  bool possible(const Way &w) const {
    if (w.graph && !recording(each(w), w.batch, patches))
      return false;
    if (w.batch > std::min(MOST, limit))
      return false;
    // Enough passes to time them.
    if (w.batch > 1 && patches < w.batch * (timed_together ? LONG : 1))
      return false;
    return takes(w) <= budget;
  }
  /// Patches a second over a whole call, of passes that ran at `rate`: a graph
  /// that does not stay is recorded again in every one.
  double over_a_call(const Way &w, double rate) const {
    if (rate <= 0 || !w.graph || small(each(w), w.batch))
      return rate;
    return double(patches) / (double(patches) / rate + AGAIN * recording_took);
  }
  /// The most patches in a pass without a graph that take no more than `most`.
  Way plain(Way w, int64_t most) const {
    w.graph = false;
    for (Way more = w; more.batch *= 2, takes(more) <= most && possible(more);)
      w = more;
    return w;
  }
};

/// What can be changed: the order of the axes, a graph or none again, patches
/// in a pass.
enum class Change { Last, Graph, Batch, Plain };

/// The changes still to be tried, one at a time; what runs now and the best so
/// far, with its patches a second (negative: not known).
struct Search {
  std::vector<Change> left;
  Way now, best;
  double rate = -1;
};

/// The next way to be tried: that of the first change that is possible, and the
/// best one if there is none.
inline Search following(Search s, const Load &load) {
  for (; !s.left.empty(); s.left.erase(s.left.begin())) {
    const Change change = s.left[0];
    std::vector<Way> ways(1, s.best);
    if (change == Change::Last) {
      ways[0].last = true;
    } else if (change == Change::Batch) {
      ways[0].batch *= 2;
      ways.push_back(ways[0]); // a graph takes a quarter more: without, where
                               // that is too much
      ways[1].graph = false;
    } else {
      ways[0].graph = change == Change::Graph;
    }
    const int64_t most = std::max(load.room, load.takes(s.best));
    bool fits = false;
    for (const Way &w : ways) {
      s.now = w;
      if ((fits = load.takes(w) <= most && load.possible(w)))
        break;
    }
    if (fits && !(s.now == s.best))
      return s;
  }
  s.now = s.best;
  return s;
}

/// At the start of a call, after a search that has ended: more patches in a pass
/// than were `tried` are, if there is room for them by now.  The first call of a
/// program does not know yet what the rest of it takes.
inline Search resumed(Search s, int64_t tried, const Load &load) {
  if (!s.left.empty() || s.rate <= 0 || 2 * s.best.batch <= tried)
    return s;
  s.left = {Change::Batch};
  return following(std::move(s), load);
}

/// After a way ran at `rate`, 0 if it cannot be run at all: it is kept or not,
/// and the next is chosen.
inline Search judged(Search s, double rate, const Load &load) {
  const double running = rate;
  rate = load.over_a_call(s.now, rate);
  auto next = [&] { s.left.erase(s.left.begin()); };
  auto needed = [&] {
    const double now = double(load.takes(s.now)),
                 best = double(load.takes(s.best));
    return now < 0.95 * best ? LESS : now <= 1.05 * best ? SAME : MORE;
  };
  if (s.rate < 0) {
    s.best = s.now, s.rate = rate;
  } else if (rate > needed() * s.rate) {
    s.best = s.now, s.rate = rate;
    if (!s.left.empty() && s.left[0] != Change::Batch)
      next();
  } else if (!s.left.empty()) {
    if (s.left[0] == Change::Batch && running > needed() * s.rate) {
      // Only recording it was too much.  Launches one by one cost less the
      // more patches each is for: not step by step, since two may be slower
      // where eight are faster.
      const Way w = load.plain(s.now, std::max(load.room, load.takes(s.best)));
      if (load.takes(w) <= load.budget) {
        s.now = w;
        return s;
      }
    }
    next();
  }
  return following(std::move(s), load);
}

} // namespace mrlang::patches

#endif
