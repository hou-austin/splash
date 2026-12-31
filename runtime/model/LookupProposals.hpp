#pragma once

// Prompt lookup: what followed an earlier occurrence of a request's latest tokens is proposed beside the draft's.
#include "AwakeClock.hpp"
#include "model/Model.hpp"
#include "ops/LaneRows.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace splash::model {

// The latest earlier occurrence of the tokens' longest suffix, in a compressed trie of the reversed last tokens.
class LookupIndex final {
public:
  static constexpr uint32_t kMinimumMatch = 3;
  // Bounds the trie's depth even on a run of one token.
  static constexpr uint32_t kLongestMatch = 64;

  struct Match final {
    // 0 without a match.
    uint32_t length = 0;
    // The index of the earlier occurrence's last token.
    uint32_t end = 0;

    bool operator==(const Match &) const = default;
  };

  LookupIndex();

  void append(std::span<const uint32_t> tokens);
  [[nodiscard]] std::span<const uint32_t> tokens() const noexcept { return tokens_; }
  [[nodiscard]] Match match() const noexcept { return match_; }
  // Up to `count` tokens that followed the match's occurrence; empty without a match.
  [[nodiscard]] std::span<const uint32_t> proposals(uint32_t count) const noexcept;

private:
  // Bit 31 of a child marks a leaf, which is a token position; append refuses 2^31 tokens.
  static constexpr uint32_t kLeaf = uint32_t{1} << 31;
  struct Branch final {
    uint32_t token, child;
  };
  struct Node final {
    uint32_t depth, end;
    Branch first, second;
  };
  struct Edge final {
    uint32_t parent, child;
  };
  // Only a node's branches past its two and the root's 3-token keys go in the table.
  [[nodiscard]] uint32_t latest(uint32_t child) const noexcept {
    return child & kLeaf ? child ^ kLeaf : nodes_[child].end;
  }
  [[nodiscard]] size_t locate(uint32_t parent, uint32_t pos) const noexcept;
  void grow();
  void extend(uint32_t pos);

  std::vector<uint32_t> tokens_;
  std::vector<Node> nodes_;
  std::vector<Edge> table_;
  size_t occupied_ = 0;
  Match match_;
};

// Engine-wide flat circular ring + multi-scale direct-mapped hash tables (4-way 5-gram + 2-way 12-gram)
// for cross-session prompt lookup. Fixed 44 B/token + bounded overhead ceiling, lazy-allocated on first append.
class GlobalLookupIndex final {
public:
  // Reserved token value separating requests and non-contiguous spans; never matched or bridged across.
  static constexpr uint32_t kBoundarySentinel = std::numeric_limits<uint32_t>::max();
  static constexpr uint32_t kCrossMinimumMatch = 5;
  static constexpr uint32_t kLongestMatch = LookupIndex::kLongestMatch;
  static constexpr uint32_t kWays5 = 4;
  static constexpr uint32_t kWays12 = 2;
  // Mirror tail at the end of `ring_` so proposals() returns a zero-copy contiguous span across wraparound.
  static constexpr uint32_t kMirrorTail = 64;
  // Caps exact per-span salt attribution (~96 KiB) so alternating tenants cannot grow host RAM unboundedly.
  static constexpr size_t kMaxSaltSpans = 4096;
  // After host-pressure reclamation, hold off reallocation for 60 s to avoid per-step page-fault thrash.
  static constexpr AwakeClock::duration kDefaultReclaimCooldown = std::chrono::seconds(60);

  struct CrossMatch final {
    // 0 without a match.
    uint32_t length = 0;
    // Monotonic absolute ring position of the earlier occurrence's last token (0 without a match).
    uint32_t end = 0;

    bool operator==(const CrossMatch &) const = default;
  };

  explicit GlobalLookupIndex(uint32_t capacity = 0, uint32_t minimumMatch = kCrossMinimumMatch);

  // Appends tokens belonging to `requestId` under tenant `salt`. Emits `kBoundarySentinel` whenever
  // `requestId` or `salt` changes or `contiguous` is false. No-op while in post-reclaim cooldown.
  void append(uint64_t requestId, ModelCacheSalt salt, std::span<const uint32_t> tokens, bool contiguous = true,
              AwakeClock::time_point now = AwakeClock::now());

  // Approximate current allocated host RAM across ring, hash tables and salt spans (0 before first append or after
  // reclaim); always at most CrossLookupConfig::hostBytesFor(capacity()).
  [[nodiscard]] uint64_t approximateHostBytes() const noexcept;
  // Releases backing memory under host memory pressure and starts the anti-thrash cooldown; returns bytes freed.
  uint64_t reclaimMemory(AwakeClock::time_point now = AwakeClock::now()) noexcept;
  void setReclaimCooldown(AwakeClock::duration cooldown) noexcept { reclaimCooldown_ = cooldown; }
  [[nodiscard]] bool inReclaimCooldown(AwakeClock::time_point now = AwakeClock::now()) const noexcept {
    return reclaimCooldownUntil_.has_value() && now < *reclaimCooldownUntil_;
  }

  // Read-only O(1) multi-scale probe (12-gram then 5-gram) scoped to `salt`, skipping positions owned by
  // `excludeRequestId` (pass 0 to allow any request). Requires at least `minimumMatch_` matching tokens.
  [[nodiscard]] CrossMatch matchTail(std::span<const uint32_t> tail, uint64_t excludeRequestId = 0,
                                     ModelCacheSalt salt = {}) const noexcept;
  // O(1) continuation cursor check: advances `prevEnd` by `newlyCommitted` without hash probes when the ring
  // still holds those exact tokens under `salt` with a valid continuation and matching `expectedGeneration`.
  [[nodiscard]] CrossMatch advanceCursor(uint32_t prevEnd, uint32_t prevLength,
                                         std::span<const uint32_t> newlyCommitted, ModelCacheSalt salt,
                                         uint64_t expectedGeneration) const noexcept;
  // Up to `count` tokens that followed `match`, truncated before `kBoundarySentinel` or live ring head.
  [[nodiscard]] std::span<const uint32_t> proposals(CrossMatch match, uint32_t count) const noexcept;

  [[nodiscard]] uint32_t capacity() const noexcept { return cap_; }
  [[nodiscard]] uint32_t minimumMatch() const noexcept { return minimumMatch_; }
  [[nodiscard]] uint64_t generation() const noexcept { return generation_; }
  [[nodiscard]] uint64_t liveTokens() const noexcept {
    const uint64_t oldest = oldestLivePos();
    return ring_.empty() || head_ <= oldest ? 0 : head_ - oldest;
  }

private:
  struct Slot final {
    uint32_t absPos = 0;     // 0 = empty; live positions start at 1
    uint16_t sessionTag = 0; // non-zero 16-bit hash of requestId for O(1) self-exclusion
    uint16_t tagHash = 0;    // 16-bit n-gram hash fingerprint to reject bucket collisions before reading ring
  };
  static_assert(sizeof(Slot) == 8);
  static_assert(sizeof(uint32_t) + kWays5 * sizeof(Slot) + (kWays12 * sizeof(Slot)) / 2 == kGlobalLookupTokenBytes,
                "kGlobalLookupTokenBytes must equal the exact per-token ring and hash table footprint");

  struct SaltSpan final {
    uint32_t startPos = 0;
    ModelCacheSalt salt{};
  };
  static_assert(sizeof(SaltSpan) == 24);
  static_assert(kMirrorTail * sizeof(uint32_t) + kMaxSaltSpans * sizeof(SaltSpan) == kGlobalLookupOverheadBytes,
                "kGlobalLookupOverheadBytes must equal the exact mirror tail and salt-span cap footprint");

  [[nodiscard]] uint64_t oldestLivePos() const noexcept {
    const uint64_t ringOldest = head_ > cap_ ? head_ - cap_ : 1;
    return std::max<uint64_t>(minLivePos_, ringOldest);
  }
  void ensureAllocated();
  void resetContents() noexcept;
  void pruneSaltSpans() noexcept;
  [[nodiscard]] ModelCacheSalt saltOf(uint32_t absPos) const noexcept;
  void writeRing(uint32_t idx, uint32_t tok) noexcept {
    ring_[idx] = tok;
    if (idx < mirror_)
      ring_[cap_ + idx] = tok;
  }
  template <uint32_t Ways>
  void insertSlot(Slot *bucket, uint32_t pos, uint16_t sTag, uint16_t tHash) noexcept;

  uint32_t cap_ = 0;
  uint32_t mask_ = 0;
  uint32_t mirror_ = 0;
  uint32_t buckets12_ = 0;
  uint32_t mask12_ = 0;
  uint32_t minimumMatch_ = kCrossMinimumMatch;
  std::vector<uint32_t> ring_;
  std::vector<Slot> table5_;
  std::vector<Slot> table12_;
  std::deque<SaltSpan> saltSpans_;
  // 0 is reserved for empty slots; live positions start at 1.
  uint64_t head_ = 1;
  // Monotonic liveness floor advanced if evicted salt spans expire positions before ring wraparound.
  uint32_t minLivePos_ = 1;
  // Bumped on reclaim/rebase so per-lane continuation cursors invalidate in O(1).
  uint64_t generation_ = 1;
  uint32_t runLength_ = 0;
  uint64_t lastRequestId_ = 0;
  ModelCacheSalt lastSalt_{};
  AwakeClock::duration reclaimCooldown_ = kDefaultReclaimCooldown;
  std::optional<AwakeClock::time_point> reclaimCooldownUntil_;
};

// Zero-allocation passive filter that skips thinking-block tokens when ingesting into the shared ring,
// keeping non-thinking output and tool-call openings (`alsoEnds`) intact without bridging across skips.
struct ThinkingFilter final {
  bool open = false;
  bool broke = false;
  uint8_t startMatched = 0;

  void seedFromPromptTail(const ThinkingTags &tags, std::span<const uint32_t> promptTail) noexcept {
    open = false;
    broke = false;
    startMatched = 0;
    if (!tags.enabled())
      return;
    for (const uint32_t tok : promptTail) {
      if (open) {
        if (tok == tags.end || (tags.alsoEnds != ThinkingTags::kNoToken && tok == tags.alsoEnds))
          open = false;
      } else if (tok == tags.start[startMatched]) {
        if (++startMatched == tags.startCount) {
          open = true;
          startMatched = 0;
        }
      } else {
        startMatched = (tok == tags.start[0]) ? 1 : 0;
      }
    }
  }

  template <class EmitSpan>
  uint64_t filter(const ThinkingTags &tags, std::span<const uint32_t> tokens, EmitSpan &&emitSpan) {
    if (tokens.empty())
      return 0;
    if (!tags.enabled()) {
      emitSpan(tokens, false);
      return 0;
    }
    uint64_t skipped = 0;
    size_t runStart = 0;
    size_t runLen = 0;
    const auto flush = [&] {
      if (!runLen)
        return;
      emitSpan(tokens.subspan(runStart, runLen), broke);
      broke = false;
      runLen = 0;
    };
    for (size_t i = 0; i < tokens.size(); ++i) {
      const uint32_t tok = tokens[i];
      if (open) {
        if (tok == tags.end) {
          open = false;
          ++skipped;
          broke = true;
        } else if (tags.alsoEnds != ThinkingTags::kNoToken && tok == tags.alsoEnds) {
          open = false;
          broke = true;
          runStart = i;
          runLen = 1;
        } else {
          ++skipped;
          broke = true;
        }
        continue;
      }
      if (tok == tags.start[startMatched]) {
        if (++startMatched == tags.startCount) {
          flush();
          open = true;
          startMatched = 0;
          ++skipped;
          broke = true;
          continue;
        }
      } else {
        startMatched = (tok == tags.start[0]) ? 1 : 0;
      }
      if (!runLen)
        runStart = i;
      ++runLen;
    }
    flush();
    return skipped;
  }
};

// How a lookup token compares with the draft's candidates at its depth.
enum class LookupAgreement : uint8_t {
  Top,
  Candidate,
  Absent,
  // The draft proposes no token at that depth, or did not run.
  Unknown,
};

// The probability that the target accepts a lookup token whose parent it accepted: a fitted table,
// then decayed counts of the engine's own cycles, greedy and sampled lanes' apart.
class LookupAcceptance final {
public:
  // Lengths 3, 4-7, 8-15, 16-31, 32-63 and 64; depths 0, 1, 2-3, 4-7, 8-15 and 16 or more.
  static constexpr uint32_t kLengthBuckets = 6;
  static constexpr uint32_t kDepthBuckets = 6;
  static constexpr uint32_t kAgreements = 4;
  using Table = std::array<std::array<std::array<float, kAgreements>, kDepthBuckets>, kLengthBuckets>;

  // [length][depth][agreement], fitted on greedy decode traces; known agreements past depth 6 are extrapolated.
  static constexpr Table kPrior{{
      {{{0.966F, 0.214F, 0.125F, 0.648F},
        {0.973F, 0.307F, 0.232F, 0.709F},
        {0.980F, 0.516F, 0.559F, 0.787F},
        {0.979F, 0.652F, 0.732F, 0.830F},
        {0.973F, 0.569F, 0.551F, 0.856F},
        {0.979F, 0.634F, 0.617F, 0.911F}}},
      {{{0.975F, 0.249F, 0.153F, 0.749F},
        {0.980F, 0.349F, 0.276F, 0.798F},
        {0.985F, 0.564F, 0.614F, 0.857F},
        {0.984F, 0.694F, 0.775F, 0.888F},
        {0.980F, 0.616F, 0.607F, 0.906F},
        {0.984F, 0.678F, 0.670F, 0.943F}}},
      {{{0.981F, 0.307F, 0.163F, 0.812F},
        {0.985F, 0.419F, 0.292F, 0.851F},
        {0.989F, 0.634F, 0.633F, 0.897F},
        {0.988F, 0.753F, 0.789F, 0.920F},
        {0.985F, 0.682F, 0.626F, 0.933F},
        {0.989F, 0.738F, 0.688F, 0.960F}}},
      {{{0.987F, 0.327F, 0.220F, 0.867F},
        {0.990F, 0.441F, 0.374F, 0.896F},
        {0.992F, 0.655F, 0.714F, 0.929F},
        {0.992F, 0.770F, 0.844F, 0.946F},
        {0.990F, 0.702F, 0.708F, 0.955F},
        {0.992F, 0.756F, 0.761F, 0.973F}}},
      {{{0.995F, 0.648F, 0.439F, 0.935F},
        {0.996F, 0.750F, 0.624F, 0.950F},
        {0.997F, 0.878F, 0.874F, 0.967F},
        {0.997F, 0.927F, 0.937F, 0.975F},
        {0.996F, 0.899F, 0.871F, 0.979F},
        {0.997F, 0.921F, 0.898F, 0.988F}}},
      {{{0.999F, 0.955F, 0.859F, 0.993F},
        {1.000F, 0.972F, 0.928F, 0.995F},
        {1.000F, 0.988F, 0.982F, 0.997F},
        {1.000F, 0.993F, 0.992F, 0.997F},
        {1.000F, 0.990F, 0.981F, 0.998F},
        {1.000F, 0.993F, 0.986F, 0.999F}}},
  }};
  // Derived from kPrior by dampening short cross-session matches (lengths 3-15) so spurious collisions
  // never skip drafting, while converging to kPrior at lengths 32-64.
  static constexpr Table kCrossPrior = []() constexpr noexcept {
    constexpr std::array<float, kLengthBuckets> kLengthScale{0.40F, 0.55F, 0.78F, 0.92F, 0.98F, 1.00F};
    Table table = kPrior;
    for (uint32_t l = 0; l < kLengthBuckets; ++l) {
      const float scale = kLengthScale[l];
      const float topScale = 0.93F + 0.07F * scale;
      for (uint32_t d = 0; d < kDepthBuckets; ++d) {
        table[l][d][0] *= topScale;
        for (uint32_t a = 1; a < kAgreements; ++a)
          table[l][d][a] *= scale;
      }
    }
    return table;
  }();
  // In labels: the table's weight per cell, and the age at which a label weighs half.
  static constexpr double kPriorLabels = 4.0;
  static constexpr double kHalfLife = 4096.0;
  // A copy that fills a cycle at this chance runs without the draft, whose step costs more than it adds.
  static constexpr float kSure = 0.9F;
  // Minimum sampled labels before a cross-session copy may skip running the draft model.
  static constexpr uint64_t kSampledWarmupLabels = 16;

  explicit LookupAcceptance(const Table &prior = kPrior) noexcept : prior_(&prior) {}

  [[nodiscard]] static uint32_t lengthBucket(uint32_t length);
  [[nodiscard]] static uint32_t depthBucket(uint32_t depth) noexcept;

  // For a token `depth` past the anchor, copied from a match of `length` tokens.
  [[nodiscard]] float rate(bool samples, uint32_t length, uint32_t depth, LookupAgreement agreement) const;
  // That it accepts each of such a copy's first `tokens` tokens and those before it, before the draft ran.
  [[nodiscard]] std::vector<float> chances(bool samples, uint32_t length, uint32_t tokens) const;
  // Whether a lane that may retain `rows` rows needs the draft beside a chain of `chances`. Its anchor alone needs it
  // too, unless a sure token follows: the draft's chances size the next step.
  [[nodiscard]] static bool needsDraft(std::span<const float> chances, uint32_t rows);
  // Total verified labels observed on greedy (`false`) or sampled (`true`) lanes.
  [[nodiscard]] uint64_t observedLabels(bool samples) const noexcept { return observed_[samples]; }
  // `verified` in depth order; `accepted`: how many before the first rejection, past which tokens are no labels.
  void observe(bool samples, uint32_t length, std::span<const LookupAgreement> verified, uint32_t accepted);

private:
  struct Count final {
    double accepted = 0.0;
    double labels = 0.0;
  };
  using Counts = std::array<std::array<std::array<Count, kAgreements>, kDepthBuckets>, kLengthBuckets>;
  const Table *prior_ = &kPrior;
  // The greedy lanes', then the sampled lanes', with lazy per-polarity decay scales.
  std::array<Counts, 2> counts_{};
  std::array<double, 2> scale_{1.0, 1.0};
  std::array<uint64_t, 2> observed_{};
};

// `candidates` holds SPLASH_DRAFT_CANDIDATES per proposal position, most likely first.
[[nodiscard]] LookupAgreement lookupAgreement(uint32_t token, uint32_t depth, std::span<const uint32_t> candidates);

// The agreements of a chain's verified tokens, in depth order, and how many were accepted.
struct LookupOutcome final {
  std::vector<LookupAgreement> verified;
  uint32_t accepted = 0;
};

// The tree's first verifyRows rows were verified; `retained` holds the target's selections along its accepted path.
[[nodiscard]] LookupOutcome lookupOutcome(std::span<const uint32_t> chain, std::span<const uint32_t> treeTokens,
                                          std::span<const ops::TreeRow> tree, uint32_t verifyRows,
                                          std::span<const uint32_t> retained, std::span<const uint32_t> candidates);

} // namespace splash::model
