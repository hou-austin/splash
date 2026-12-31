#include "model/LookupProposals.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace splash::model {
namespace {

// Slots, 2 KB a request.
constexpr size_t kInitialSlots = 256;

// Rebase the circular ring before 32-bit `absPos` can ever wrap past UINT32_MAX.
constexpr uint64_t kRingRebaseHead = 0xFFFF'0000ULL;

constexpr std::array<uint64_t, 12> kNgramMults = {
    0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL, 0x94d049bb133111ebULL, 0xd6e8feb86659fd93ULL,
    0xa0761d6478bd642fULL, 0xe7037ed1a0b428dbULL, 0x8ebc6af09c88c6e3ULL, 0x589965cc75374cc3ULL,
    0x1d8e4e27c47d124fULL, 0xeb44accab455d165ULL, 0xf1357aea2e62a9c5ULL, 0xc4ceb9fe1a85ec53ULL,
};

[[nodiscard]] inline uint64_t mix64(uint64_t x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

[[nodiscard]] inline uint64_t hash5(uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint32_t t4) noexcept {
  uint64_t h = uint64_t{t0} * kNgramMults[0];
  h ^= uint64_t{t1} * kNgramMults[1];
  h ^= uint64_t{t2} * kNgramMults[2];
  h ^= uint64_t{t3} * kNgramMults[3];
  h ^= uint64_t{t4} * kNgramMults[4];
  return mix64(h);
}

[[nodiscard]] inline uint16_t makeSessionTag(uint64_t requestId) noexcept {
  if (!requestId)
    return 0;
  const uint64_t h = mix64(requestId);
  const auto tag = static_cast<uint16_t>((h ^ (h >> 16) ^ (h >> 32)) & 0xFFFFU);
  return tag ? tag : uint16_t{1};
}

[[nodiscard]] inline uint64_t saltHash(ModelCacheSalt salt) noexcept {
  if (!salt.lo && !salt.hi)
    return 0;
  return mix64(salt.lo ^ mix64(salt.hi));
}

} // namespace

LookupIndex::LookupIndex() : nodes_(1), table_(kInitialSlots) {}

// The root takes the minimum match in one step. Every token of the key is verified, as hashes collide.
size_t LookupIndex::locate(uint32_t parent, uint32_t pos) const noexcept {
  static_assert(kMinimumMatch == 3);
  const auto depth = nodes_[parent].depth;
  const uint32_t token = tokens_[pos - depth];
  uint64_t key = (uint64_t{parent} << 32) | token;
  if (!parent) {
    key ^= uint64_t{tokens_[pos - 1]} * 0xbf58476d1ce4e5b9ULL;
    key ^= uint64_t{tokens_[pos - 2]} * 0x94d049bb133111ebULL;
  }
  key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
  key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
  const size_t mask = table_.size() - 1;
  for (size_t at = (key ^ (key >> 31)) & mask;; at = (at + 1) & mask) {
    const Edge e = table_[at];
    if (!e.child)
      return at;
    if (e.parent != parent)
      continue;
    const uint32_t prev = latest(e.child);
    if (tokens_[prev - depth] == token &&
        (parent || (tokens_[prev - 1] == tokens_[pos - 1] && tokens_[prev - 2] == tokens_[pos - 2])))
      return at;
  }
}

void LookupIndex::grow() {
  std::vector<Edge> old(table_.size() * 2);
  table_.swap(old);
  for (auto e : old)
    if (e.child)
      table_[locate(e.parent, latest(e.child))] = e;
}

void LookupIndex::extend(uint32_t pos) {
  // A token adds at most one table entry.
  if ((occupied_ + 1) * 4 > table_.size() * 3)
    grow();
  match_ = {};
  uint32_t parent = 0;
  for (;;) {
    auto &node = nodes_[parent];
    const uint32_t token = tokens_[pos - node.depth];
    uint32_t *link = nullptr;
    if (parent && node.first.token == token)
      link = &node.first.child;
    else if (parent && node.second.token == token)
      link = &node.second.child;
    else {
      auto &edge = table_[locate(parent, pos)];
      if (!edge.child) {
        edge = {parent, kLeaf | pos};
        ++occupied_;
        return;
      }
      link = &edge.child;
    }
    const uint32_t child = *link;
    const uint32_t old = latest(child);
    const uint32_t depth = child & kLeaf ? std::min(kLongestMatch, old + 1) : nodes_[child].depth;
    uint32_t common = parent ? node.depth + 1 : kMinimumMatch;
    while (common < depth && tokens_[pos - common] == tokens_[old - common])
      ++common;
    // The latest end under this edge wins a tie; descending can only improve the match.
    match_ = {common, old};
    if ((child & kLeaf) && common == depth) {
      // The newer leaf wins every match the old one could.
      *link = kLeaf | pos;
      return;
    }
    if (common < depth) {
      // Replace the link before push_back can invalidate it.
      *link = static_cast<uint32_t>(nodes_.size());
      nodes_.push_back({common, pos, {tokens_[old - common], child}, {tokens_[pos - common], kLeaf | pos}});
      return;
    }
    nodes_[child].end = pos;
    parent = child;
  }
}

void LookupIndex::append(std::span<const uint32_t> tokens) {
  if (tokens.size() > kLeaf - tokens_.size())
    throw std::length_error("a lookup index holds at most 2^31 tokens");
  const auto begin = static_cast<uint32_t>(tokens_.size());
  tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
  for (uint32_t pos = std::max(begin, kMinimumMatch - 1); pos < tokens_.size(); ++pos)
    extend(pos);
}

std::span<const uint32_t> LookupIndex::proposals(uint32_t count) const noexcept {
  if (!match_.length)
    return {};
  const size_t begin = size_t{match_.end} + 1;
  return std::span(tokens_).subspan(begin, std::min<size_t>(count, tokens_.size() - begin));
}

GlobalLookupIndex::GlobalLookupIndex(uint32_t totalTokens, uint32_t minimumMatch)
    : cap_(totalTokens >= 2 ? std::bit_floor(totalTokens) : 0),
      mask_(cap_ ? cap_ - 1 : 0),
      mirror_(std::min<uint32_t>(cap_, kMirrorTail)),
      buckets5_(cap_),
      mask5_(buckets5_ ? buckets5_ - 1 : 0),
      buckets12_(cap_ / 2),
      mask12_(buckets12_ ? buckets12_ - 1 : 0),
      minimumMatch_(std::clamp(minimumMatch, kCrossMinimumMatch, kLongestMatch)) {}

void GlobalLookupIndex::ensureAllocated() {
  if (!ring_.empty() || !cap_)
    return;
  ring_.assign(size_t{cap_} + mirror_, kBoundarySentinel);
  table5_.assign(size_t{buckets5_} * kWays5, Slot{});
  table12_.assign(size_t{buckets12_} * kWays12, Slot{});
}

void GlobalLookupIndex::resetContents() noexcept {
  std::ranges::fill(ring_, kBoundarySentinel);
  std::ranges::fill(table5_, Slot{});
  std::ranges::fill(table12_, Slot{});
  saltSpans_.clear();
  head_ = 1;
  ++generation_;
  runLength_ = 0;
  lastRequestId_ = 0;
  lastSalt_ = {};
}

void GlobalLookupIndex::pruneSaltSpans() noexcept {
  if (saltSpans_.size() <= 64 || head_ <= cap_)
    return;
  const uint64_t oldestLive = head_ - cap_;
  size_t drop = 0;
  while (drop + 1 < saltSpans_.size() && uint64_t{saltSpans_[drop + 1].startPos} <= oldestLive)
    ++drop;
  if (drop)
    saltSpans_.erase(saltSpans_.begin(), saltSpans_.begin() + static_cast<std::ptrdiff_t>(drop));
}

ModelCacheSalt GlobalLookupIndex::saltOf(uint32_t absPos) const noexcept {
  if (saltSpans_.empty())
    return {};
  if (saltSpans_.size() == 1)
    return saltSpans_.front().salt;
  const auto it = std::upper_bound(saltSpans_.begin(), saltSpans_.end(), absPos,
                                   [](uint32_t p, const SaltSpan &s) { return p < s.startPos; });
  return it == saltSpans_.begin() ? ModelCacheSalt{} : std::prev(it)->salt;
}

template <uint32_t Ways>
void GlobalLookupIndex::insertSlot(Slot *bucket, uint32_t pos, uint16_t sTag, uint16_t tHash) noexcept {
  uint32_t oldestAll = 0;
  uint32_t oldestAllPos = std::numeric_limits<uint32_t>::max();
  uint32_t oldestSame = 0;
  uint32_t oldestSamePos = std::numeric_limits<uint32_t>::max();
  uint32_t sameCount = 0;

  for (uint32_t w = 0; w < Ways; ++w) {
    const Slot &s = bucket[w];
    // Update same-session + same-ngram in place so repetitive loops cannot crowd out sibling sessions.
    if (s.absPos && s.tagHash == tHash && s.sessionTag == sTag) {
      bucket[w] = {pos, sTag, tHash};
      return;
    }
    // Prefer empty or expired slot immediately.
    if (!s.absPos || (head_ - uint64_t{s.absPos} > cap_)) {
      bucket[w] = {pos, sTag, tHash};
      return;
    }
    if (s.absPos < oldestAllPos) {
      oldestAllPos = s.absPos;
      oldestAll = w;
    }
    if (sTag && s.sessionTag == sTag) {
      ++sameCount;
      if (s.absPos < oldestSamePos) {
        oldestSamePos = s.absPos;
        oldestSame = w;
      }
    }
  }
  // Cap any single session to at most half the ways in a full bucket so sibling sessions stay resident.
  constexpr uint32_t kMaxWaysPerSession = (Ways + 1) / 2;
  const uint32_t victim = sameCount >= kMaxWaysPerSession ? oldestSame : oldestAll;
  bucket[victim] = {pos, sTag, tHash};
}

void GlobalLookupIndex::append(uint64_t requestId, ModelCacheSalt salt, std::span<const uint32_t> tokens,
                               bool contiguous) {
  if (!cap_ || tokens.empty())
    return;
  ensureAllocated();
  if (tokens.size() > cap_) {
    tokens = tokens.last(cap_);
    contiguous = false;
  }
  if (head_ + tokens.size() + 2 >= kRingRebaseHead) {
    resetContents();
    contiguous = false;
  }
  if (head_ > 1 && (!contiguous || lastRequestId_ != requestId || lastSalt_ != salt) &&
      ring_[static_cast<uint32_t>(head_ - 1) & mask_] != kBoundarySentinel) {
    writeRing(static_cast<uint32_t>(head_) & mask_, kBoundarySentinel);
    ++head_;
    runLength_ = 0;
  }
  if (saltSpans_.empty() || saltSpans_.back().salt != salt) {
    saltSpans_.push_back({static_cast<uint32_t>(head_), salt});
    pruneSaltSpans();
  }

  const uint16_t sTag = makeSessionTag(requestId);
  const uint64_t sHash = saltHash(salt);
  for (const uint32_t tok : tokens) {
    const auto pos = static_cast<uint32_t>(head_);
    writeRing(pos & mask_, tok);
    ++head_;

    if (tok == kBoundarySentinel) {
      runLength_ = 0;
      continue;
    }
    ++runLength_;
    if (runLength_ >= 5) {
      const uint32_t t0 = tok;
      const uint32_t t1 = ring_[(pos - 1) & mask_];
      const uint32_t t2 = ring_[(pos - 2) & mask_];
      const uint32_t t3 = ring_[(pos - 3) & mask_];
      const uint32_t t4 = ring_[(pos - 4) & mask_];
      const uint64_t h5 = mix64(hash5(t0, t1, t2, t3, t4) ^ sHash);
      insertSlot<kWays5>(table5_.data() + ((h5 & mask5_) * kWays5), pos, sTag,
                         static_cast<uint16_t>(h5 >> 48));

      if (runLength_ >= 12) {
        uint64_t h12 = (uint64_t{t0} * kNgramMults[0]) ^ (uint64_t{t1} * kNgramMults[1]) ^
                       (uint64_t{t2} * kNgramMults[2]) ^ (uint64_t{t3} * kNgramMults[3]) ^
                       (uint64_t{t4} * kNgramMults[4]);
        for (uint32_t k = 5; k < 12; ++k)
          h12 ^= uint64_t{ring_[(pos - k) & mask_]} * kNgramMults[k];
        h12 = mix64(h12 ^ sHash);
        insertSlot<kWays12>(table12_.data() + ((h12 & mask12_) * kWays12), pos, sTag,
                            static_cast<uint16_t>(h12 >> 48));
      }
    }
  }
  lastRequestId_ = requestId;
  lastSalt_ = salt;
}

void GlobalLookupIndex::appendBoundary() {
  if (!cap_ || ring_.empty())
    return;
  if (head_ + 2 >= kRingRebaseHead) {
    resetContents();
    return;
  }
  if (head_ > 1 && ring_[static_cast<uint32_t>(head_ - 1) & mask_] != kBoundarySentinel) {
    writeRing(static_cast<uint32_t>(head_) & mask_, kBoundarySentinel);
    ++head_;
  }
  runLength_ = 0;
  lastRequestId_ = 0;
}

void GlobalLookupIndex::clear() noexcept {
  static_cast<void>(reclaimMemory());
}

uint64_t GlobalLookupIndex::approximateHostBytes() const noexcept {
  if (ring_.empty())
    return 0;
  return uint64_t{ring_.size()} * sizeof(uint32_t) + uint64_t{table5_.size()} * sizeof(Slot) +
         uint64_t{table12_.size()} * sizeof(Slot);
}

uint64_t GlobalLookupIndex::reclaimMemory() noexcept {
  const uint64_t freed = approximateHostBytes();
  if (!freed)
    return 0;
  std::vector<uint32_t>().swap(ring_);
  std::vector<Slot>().swap(table5_);
  std::vector<Slot>().swap(table12_);
  std::vector<SaltSpan>().swap(saltSpans_);
  head_ = 1;
  ++generation_;
  runLength_ = 0;
  lastRequestId_ = 0;
  lastSalt_ = {};
  return freed;
}

GlobalLookupIndex::CrossMatch GlobalLookupIndex::matchTail(std::span<const uint32_t> tail,
                                                           uint64_t excludeRequestId,
                                                           ModelCacheSalt salt) const noexcept {
  if (!cap_ || ring_.empty() || head_ <= minimumMatch_ || tail.size() < minimumMatch_)
    return {};
  const size_t n = tail.size();
  const uint32_t maxTail = static_cast<uint32_t>(std::min<size_t>(n, kLongestMatch));
  uint32_t tailRun = 0;
  while (tailRun < maxTail && tail[n - 1 - tailRun] != kBoundarySentinel)
    ++tailRun;
  if (tailRun < minimumMatch_)
    return {};

  const uint16_t excludeTag = makeSessionTag(excludeRequestId);
  const uint64_t sHash = saltHash(salt);
  CrossMatch best{};
  bool bestHasCont = false;

  const auto evalBucket = [&](const Slot *bucket, uint32_t ways, uint16_t qTagHash) noexcept {
    for (uint32_t w = 0; w < ways; ++w) {
      const Slot s = bucket[w];
      if (!s.absPos || s.tagHash != qTagHash)
        continue;
      if (excludeTag && s.sessionTag == excludeTag)
        continue;
      const uint64_t age = head_ - uint64_t{s.absPos};
      if (age == 0 || age > cap_)
        continue;
      if (saltOf(s.absPos) != salt)
        continue;
      const uint64_t maxValidBack = std::min<uint64_t>(uint64_t{cap_} - age + 1, uint64_t{s.absPos});
      const uint32_t maxBack = static_cast<uint32_t>(std::min<uint64_t>(tailRun, maxValidBack));
      if (maxBack < minimumMatch_ || maxBack < best.length)
        continue;

      uint32_t common = 0;
      while (common < maxBack) {
        const uint32_t rtok = ring_[(s.absPos - common) & mask_];
        if (rtok == kBoundarySentinel || rtok != tail[n - 1 - common])
          break;
        ++common;
      }
      if (common < minimumMatch_)
        continue;

      const bool hasCont =
          (uint64_t{s.absPos} + 1 < head_) && (ring_[(s.absPos + 1) & mask_] != kBoundarySentinel);
      if (common > best.length ||
          (common == best.length && ((hasCont && !bestHasCont) || (hasCont == bestHasCont && s.absPos > best.end)))) {
        best = {common, s.absPos};
        bestHasCont = hasCont;
      }
    }
  };

  // Probe 12-gram table first for long matches.
  if (tailRun >= 12) {
    uint64_t h12 = 0;
    for (uint32_t k = 0; k < 12; ++k)
      h12 ^= uint64_t{tail[n - 1 - k]} * kNgramMults[k];
    h12 = mix64(h12 ^ sHash);
    evalBucket(table12_.data() + ((h12 & mask12_) * kWays12), kWays12, static_cast<uint16_t>(h12 >> 48));
    if (best.length == tailRun && bestHasCont)
      return best;
  }

  // Probe 5-gram table.
  const uint64_t h5 = mix64(hash5(tail[n - 1], tail[n - 2], tail[n - 3], tail[n - 4], tail[n - 5]) ^ sHash);
  evalBucket(table5_.data() + ((h5 & mask5_) * kWays5), kWays5, static_cast<uint16_t>(h5 >> 48));
  return best;
}

GlobalLookupIndex::CrossMatch GlobalLookupIndex::advanceCursor(uint32_t prevEnd, uint32_t prevLength,
                                                               std::span<const uint32_t> newlyCommitted,
                                                               ModelCacheSalt salt,
                                                               uint64_t expectedGeneration) const noexcept {
  if (!cap_ || ring_.empty() || !prevEnd || !prevLength || newlyCommitted.empty() ||
      expectedGeneration != generation_) {
    return {};
  }
  const uint64_t newEnd = uint64_t{prevEnd} + newlyCommitted.size();
  // Require both prevEnd and newEnd (plus at least one continuation token past newEnd) to remain live.
  if (newEnd + 1 >= head_ || head_ - uint64_t{prevEnd} > cap_)
    return {};
  if (saltOf(prevEnd) != salt || saltOf(static_cast<uint32_t>(newEnd)) != salt)
    return {};
  for (size_t i = 0; i < newlyCommitted.size(); ++i) {
    const uint32_t ringTok = ring_[(prevEnd + 1 + static_cast<uint32_t>(i)) & mask_];
    if (ringTok == kBoundarySentinel || ringTok != newlyCommitted[i])
      return {};
  }
  if (ring_[(static_cast<uint32_t>(newEnd) + 1) & mask_] == kBoundarySentinel)
    return {};
  const auto newLength = static_cast<uint32_t>(std::min<uint64_t>(uint64_t{prevLength} + newlyCommitted.size(),
                                                                  kLongestMatch));
  return {newLength, static_cast<uint32_t>(newEnd)};
}

std::span<const uint32_t> GlobalLookupIndex::proposals(CrossMatch match, uint32_t count) const noexcept {
  if (!match.length || !count || ring_.empty())
    return {};
  const uint64_t age = head_ - uint64_t{match.end};
  if (age == 0 || age > cap_)
    return {};
  const uint64_t startPos = uint64_t{match.end} + 1;
  const uint64_t available = head_ > startPos ? head_ - startPos : 0;
  const uint32_t startIdx = static_cast<uint32_t>(startPos) & mask_;
  const size_t maxSpan = ring_.size() - startIdx;
  const size_t limit = std::min<size_t>({count, static_cast<size_t>(available), maxSpan});
  size_t len = 0;
  while (len < limit && ring_[startIdx + len] != kBoundarySentinel)
    ++len;
  return std::span(ring_).subspan(startIdx, len);
}

uint32_t LookupAcceptance::lengthBucket(uint32_t length) {
  if (length < LookupIndex::kMinimumMatch)
    throw std::invalid_argument("invalid lookup match length");
  return std::min(static_cast<uint32_t>(std::bit_width(length)) - 2, kLengthBuckets - 1);
}

uint32_t LookupAcceptance::depthBucket(uint32_t depth) noexcept {
  return std::min(static_cast<uint32_t>(std::bit_width(depth)), kDepthBuckets - 1);
}

float LookupAcceptance::rate(bool samples, uint32_t length, uint32_t depth, LookupAgreement agreement) const {
  const uint32_t l = lengthBucket(length), d = depthBucket(depth);
  const auto a = static_cast<uint32_t>(agreement);
  const Count &count = counts_[samples][l][d][a];
  const double s = scale_[samples];
  return static_cast<float>((count.accepted * s + kPriorLabels * (*prior_)[l][d][a]) /
                            (count.labels * s + kPriorLabels));
}

std::vector<float> LookupAcceptance::chances(bool samples, uint32_t length, uint32_t tokens) const {
  std::vector<float> chances;
  float chance = 1.0F;
  for (uint32_t depth = 0; depth < tokens; ++depth)
    chances.push_back(chance *= rate(samples, length, depth, LookupAgreement::Unknown));
  return chances;
}

bool LookupAcceptance::needsDraft(std::span<const float> chances, uint32_t rows) {
  const uint32_t tokens = std::max(rows, 2U) - 1;
  return chances.size() < tokens || chances[tokens - 1] < kSure;
}

void LookupAcceptance::observe(bool samples, uint32_t length, std::span<const LookupAgreement> verified,
                               uint32_t accepted) {
  const uint32_t l = lengthBucket(length);
  if (accepted > verified.size())
    throw std::invalid_argument("invalid lookup outcome");
  const size_t labels = std::min<size_t>(accepted + 1, verified.size());
  if (!labels)
    return;
  observed_[samples] += labels;
  const double decay = std::exp2(-static_cast<double>(labels) / kHalfLife);
  double &s = scale_[samples];
  s *= decay;
  if (s < 1e-6) [[unlikely]] {
    Counts &counts = counts_[samples];
    for (auto &depths : counts)
      for (auto &agreements : depths)
        for (Count &count : agreements) {
          count.accepted *= s;
          count.labels *= s;
        }
    s = 1.0;
  }
  const double invS = 1.0 / s;
  Counts &counts = counts_[samples];
  for (uint32_t depth = 0; depth < labels; ++depth) {
    auto &cells = counts[l][depthBucket(depth)];
    const double label = depth < accepted ? invS : 0.0;
    const auto add = [&](LookupAgreement agreement) {
      Count &count = cells[static_cast<uint32_t>(agreement)];
      count.accepted += label;
      count.labels += invS;
    };
    add(verified[depth]);
    if (verified[depth] != LookupAgreement::Unknown)
      add(LookupAgreement::Unknown);
  }
}

LookupAgreement lookupAgreement(uint32_t token, uint32_t depth, std::span<const uint32_t> candidates) {
  constexpr uint32_t kCandidates = SPLASH_DRAFT_CANDIDATES;
  if ((uint64_t{depth} + 1) * kCandidates > candidates.size())
    return LookupAgreement::Unknown;
  const std::span<const uint32_t> at = candidates.subspan(uint64_t{depth} * kCandidates, kCandidates);
  if (at.front() == token)
    return LookupAgreement::Top;
  return std::ranges::find(at, token) != at.end() ? LookupAgreement::Candidate : LookupAgreement::Absent;
}

LookupOutcome lookupOutcome(std::span<const uint32_t> chain, std::span<const uint32_t> treeTokens,
                            std::span<const ops::TreeRow> tree, uint32_t verifyRows, std::span<const uint32_t> retained,
                            std::span<const uint32_t> candidates) {
  if (verifyRows > treeTokens.size() || verifyRows > tree.size())
    throw std::invalid_argument("invalid lookup outcome tree");
  LookupOutcome outcome;
  uint32_t row = 0;
  for (uint32_t depth = 0; depth < chain.size() && depth < retained.size(); ++depth) {
    uint32_t child = 0;
    for (uint32_t at = row + 1; at < verifyRows && !child; ++at)
      child = tree[at].parent == row && treeTokens[at] == chain[depth] ? at : 0;
    if (!child)
      break;
    outcome.verified.push_back(lookupAgreement(chain[depth], depth, candidates));
    if (retained[depth] != chain[depth])
      break;
    ++outcome.accepted;
    row = child;
  }
  return outcome;
}

} // namespace splash::model
