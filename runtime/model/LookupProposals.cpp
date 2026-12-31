#include "model/LookupProposals.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace splash::model {
namespace {

// Slots, 2 KB a request.
constexpr size_t kInitialSlots = 256;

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

void GlobalLookupIndex::Epoch::reset() noexcept {
  std::vector<uint32_t>().swap(tokens_);
  std::vector<Node>().swap(nodes_);
  std::vector<Edge>().swap(table_);
  std::vector<Span>().swap(spans_);
  occupied_ = 0;
  runLength_ = 0;
  lastRequestId_ = 0;
}

uint64_t GlobalLookupIndex::Epoch::approximateHostBytes() const noexcept {
  if (tokens_.empty())
    return 0;
  return uint64_t{tokens_.size()} * sizeof(uint32_t) +
         uint64_t{nodes_.size()} * sizeof(Node) +
         uint64_t{table_.size()} * sizeof(Edge) +
         uint64_t{spans_.size()} * sizeof(Span);
}

uint64_t GlobalLookupIndex::Epoch::ownerOf(uint32_t pos) const noexcept {
  const auto it = std::upper_bound(spans_.begin(), spans_.end(), pos,
                                   [](uint32_t p, const Span &s) { return p < s.startPos; });
  return it == spans_.begin() ? 0 : std::prev(it)->requestId;
}

uint32_t GlobalLookupIndex::Epoch::bestPosIn(uint32_t child, uint64_t excludeRequestId) const noexcept {
  if (child & kLeaf) {
    const uint32_t pos = child ^ kLeaf;
    return (!excludeRequestId || ownerOf(pos) != excludeRequestId) ? pos : kNoPos;
  }
  const Node &node = nodes_[child];
  if (!excludeRequestId || ownerOf(node.end) != excludeRequestId)
    return node.end;
  return node.altEnd;
}

void GlobalLookupIndex::Epoch::updateNodeEnd(Node &node, uint32_t pos, uint64_t requestId) const noexcept {
  if (node.end == kNoPos) {
    node.end = pos;
    return;
  }
  if (ownerOf(node.end) != requestId)
    node.altEnd = node.end;
  node.end = pos;
}

size_t GlobalLookupIndex::Epoch::locate(uint32_t parent, uint32_t pos) const noexcept {
  static_assert(LookupIndex::kMinimumMatch == 3);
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

uint32_t GlobalLookupIndex::Epoch::locateTail(uint32_t parent, std::span<const uint32_t> tail) const noexcept {
  static_assert(LookupIndex::kMinimumMatch == 3);
  const auto depth = nodes_[parent].depth;
  const size_t last = tail.size() - 1;
  const uint32_t token = tail[last - depth];
  uint64_t key = (uint64_t{parent} << 32) | token;
  if (!parent) {
    key ^= uint64_t{tail[last - 1]} * 0xbf58476d1ce4e5b9ULL;
    key ^= uint64_t{tail[last - 2]} * 0x94d049bb133111ebULL;
  }
  key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
  key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
  const size_t mask = table_.size() - 1;
  for (size_t at = (key ^ (key >> 31)) & mask;; at = (at + 1) & mask) {
    const Edge e = table_[at];
    if (!e.child)
      return 0;
    if (e.parent != parent)
      continue;
    const uint32_t prev = latest(e.child);
    if (tokens_[prev - depth] == token &&
        (parent || (tokens_[prev - 1] == tail[last - 1] && tokens_[prev - 2] == tail[last - 2])))
      return e.child;
  }
}

void GlobalLookupIndex::Epoch::grow() {
  std::vector<Edge> old(table_.size() * 2);
  table_.swap(old);
  for (auto e : old)
    if (e.child)
      table_[locate(e.parent, latest(e.child))] = e;
}

void GlobalLookupIndex::Epoch::extend(uint32_t pos, uint32_t posRun, uint64_t requestId) {
  if ((occupied_ + 1) * 4 > table_.size() * 3)
    grow();
  uint32_t parent = 0;
  for (;;) {
    Node &node = nodes_[parent];
    const uint32_t token = tokens_[pos - node.depth];
    uint32_t *link = nullptr;
    if (parent && node.first.child && node.first.token == token) {
      link = &node.first.child;
    } else if (parent && node.second.child && node.second.token == token) {
      link = &node.second.child;
    } else if (parent && !node.first.child) {
      node.first = {token, kLeaf | pos};
      return;
    } else if (parent && !node.second.child) {
      node.second = {token, kLeaf | pos};
      return;
    } else {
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
    uint32_t common = parent ? node.depth + 1 : LookupIndex::kMinimumMatch;
    if (child & kLeaf) {
      const uint32_t maxCommon = std::min(posRun, old + 1);
      while (common < maxCommon && tokens_[old - common] != kBoundarySentinel &&
             tokens_[pos - common] == tokens_[old - common]) {
        ++common;
      }
      const bool oldEnded =
          common == kLongestMatch || common > old || tokens_[old - common] == kBoundarySentinel;
      const bool posEnded = common == posRun;
      const uint32_t altEnd = ownerOf(old) != requestId ? old : kNoPos;
      if (oldEnded && posEnded) {
        if (altEnd == kNoPos) {
          *link = kLeaf | pos;
          return;
        }
        *link = static_cast<uint32_t>(nodes_.size());
        nodes_.push_back({common, pos, altEnd, {}, {}});
        return;
      }
      Branch first{}, second{};
      if (oldEnded) {
        first = {tokens_[pos - common], kLeaf | pos};
      } else if (posEnded) {
        first = {tokens_[old - common], child};
      } else {
        first = {tokens_[old - common], child};
        second = {tokens_[pos - common], kLeaf | pos};
      }
      *link = static_cast<uint32_t>(nodes_.size());
      nodes_.push_back({common, pos, altEnd, first, second});
      return;
    }
    const uint32_t targetDepth = nodes_[child].depth;
    const uint32_t maxCommon = std::min(targetDepth, posRun);
    while (common < maxCommon && tokens_[pos - common] == tokens_[old - common])
      ++common;
    if (common < targetDepth) {
      const uint32_t altEnd = ownerOf(old) != requestId ? old : nodes_[child].altEnd;
      const Branch first{tokens_[old - common], child};
      const Branch second = common < posRun ? Branch{tokens_[pos - common], kLeaf | pos} : Branch{};
      *link = static_cast<uint32_t>(nodes_.size());
      nodes_.push_back({common, pos, altEnd, first, second});
      return;
    }
    updateNodeEnd(nodes_[child], pos, requestId);
    if (common == posRun)
      return;
    parent = child;
  }
}

void GlobalLookupIndex::Epoch::appendSentinel() {
  tokens_.push_back(kBoundarySentinel);
  runLength_ = 0;
}

void GlobalLookupIndex::Epoch::append(uint64_t requestId, std::span<const uint32_t> tokens) {
  if (tokens.empty())
    return;
  if (tokens.size() > kLeaf - tokens_.size())
    throw std::length_error("a global lookup epoch holds at most 2^31 tokens");
  if (nodes_.empty()) {
    nodes_.resize(1);
    table_.resize(kInitialSlots);
  }
  if (spans_.empty() || spans_.back().requestId != requestId)
    spans_.push_back({static_cast<uint32_t>(tokens_.size()), requestId});
  tokens_.reserve(tokens_.size() + tokens.size());
  for (const uint32_t token : tokens) {
    const auto pos = static_cast<uint32_t>(tokens_.size());
    tokens_.push_back(token);
    if (token == kBoundarySentinel) {
      runLength_ = 0;
      continue;
    }
    ++runLength_;
    if (runLength_ >= LookupIndex::kMinimumMatch)
      extend(pos, std::min(runLength_, kLongestMatch), requestId);
  }
  lastRequestId_ = requestId;
}

LookupIndex::Match GlobalLookupIndex::Epoch::matchTail(std::span<const uint32_t> tail, uint64_t excludeRequestId,
                                                       uint32_t minimumMatch) const noexcept {
  if (tokens_.size() < LookupIndex::kMinimumMatch || tail.size() < minimumMatch)
    return {};
  const size_t n = tail.size();
  const uint32_t maxTail = static_cast<uint32_t>(std::min<size_t>(n, kLongestMatch));
  uint32_t tailRun = 0;
  while (tailRun < maxTail && tail[n - 1 - tailRun] != kBoundarySentinel)
    ++tailRun;
  if (tailRun < minimumMatch)
    return {};
  LookupIndex::Match best{};
  uint32_t parent = 0;
  for (;;) {
    const Node &node = nodes_[parent];
    if (node.depth >= tailRun)
      break;
    const uint32_t token = tail[n - 1 - node.depth];
    uint32_t child = 0;
    if (parent && node.first.child && node.first.token == token)
      child = node.first.child;
    else if (parent && node.second.child && node.second.token == token)
      child = node.second.child;
    else
      child = locateTail(parent, tail);
    if (!child)
      break;
    const uint32_t candidate = bestPosIn(child, excludeRequestId);
    if (candidate == kNoPos)
      break;
    uint32_t common = parent ? node.depth + 1 : LookupIndex::kMinimumMatch;
    if (child & kLeaf) {
      const uint32_t maxCommon = std::min(tailRun, candidate + 1);
      while (common < maxCommon && tokens_[candidate - common] != kBoundarySentinel &&
             tail[n - 1 - common] == tokens_[candidate - common]) {
        ++common;
      }
      if (common >= minimumMatch)
        best = {common, candidate};
      break;
    }
    const uint32_t targetDepth = nodes_[child].depth;
    const uint32_t maxCommon = std::min(targetDepth, tailRun);
    while (common < maxCommon && tail[n - 1 - common] == tokens_[candidate - common])
      ++common;
    if (common >= minimumMatch)
      best = {common, candidate};
    if (common < targetDepth)
      break;
    parent = child;
  }
  return best;
}

bool GlobalLookupIndex::Epoch::hasContinuation(uint32_t end) const noexcept {
  const size_t next = size_t{end} + 1;
  return next < tokens_.size() && tokens_[next] != kBoundarySentinel;
}

std::span<const uint32_t> GlobalLookupIndex::Epoch::proposals(uint32_t end, uint32_t count) const noexcept {
  const size_t begin = size_t{end} + 1;
  if (begin >= tokens_.size() || !count)
    return {};
  const size_t limit = std::min<size_t>(count, tokens_.size() - begin);
  size_t len = 0;
  while (len < limit && tokens_[begin + len] != kBoundarySentinel)
    ++len;
  return std::span(tokens_).subspan(begin, len);
}

GlobalLookupIndex::GlobalLookupIndex(uint32_t totalTokens, uint32_t minimumMatch)
    : epochCap_(totalTokens ? std::max<uint32_t>(1, totalTokens / 2) : 0),
      minimumMatch_(std::clamp(minimumMatch, LookupIndex::kMinimumMatch, kLongestMatch)) {}

void GlobalLookupIndex::append(uint64_t requestId, std::span<const uint32_t> tokens, bool contiguous) {
  if (!epochCap_ || tokens.empty())
    return;
  if (tokens.size() > epochCap_) {
    tokens = tokens.last(epochCap_);
    contiguous = false;
  }
  const auto activeTokens = active_.tokens();
  bool needSentinel = !activeTokens.empty() && (!contiguous || active_.lastRequestId() != requestId) &&
                      activeTokens.back() != kBoundarySentinel;
  if (activeTokens.size() + tokens.size() + (needSentinel ? 1 : 0) > epochCap_) {
    previous_ = std::move(active_);
    active_ = Epoch();
    needSentinel = false;
  }
  if (needSentinel)
    active_.appendSentinel();
  active_.append(requestId, tokens);
}

void GlobalLookupIndex::appendBoundary() {
  if (!epochCap_)
    return;
  const auto activeTokens = active_.tokens();
  if (!activeTokens.empty() && activeTokens.back() != kBoundarySentinel && activeTokens.size() < epochCap_)
    active_.appendSentinel();
  active_.setLastRequestId(0);
}

void GlobalLookupIndex::clear() noexcept {
  active_.reset();
  previous_.reset();
}

uint64_t GlobalLookupIndex::approximateHostBytes() const noexcept {
  return active_.approximateHostBytes() + previous_.approximateHostBytes();
}

uint64_t GlobalLookupIndex::previousEpochBytes() const noexcept {
  return previous_.approximateHostBytes();
}

uint64_t GlobalLookupIndex::reclaimPreviousEpoch() noexcept {
  const uint64_t freed = previous_.approximateHostBytes();
  if (!freed)
    return 0;
  previous_.reset();
  return freed;
}

GlobalLookupIndex::CrossMatch GlobalLookupIndex::matchTail(std::span<const uint32_t> tail,
                                                           uint64_t excludeRequestId) const noexcept {
  if (!epochCap_)
    return {};
  const LookupIndex::Match activeMatch = active_.matchTail(tail, excludeRequestId, minimumMatch_);
  const LookupIndex::Match previousMatch = previous_.matchTail(tail, excludeRequestId, minimumMatch_);
  if (!activeMatch.length && !previousMatch.length)
    return {};
  if (activeMatch.length > previousMatch.length)
    return {activeMatch.length, 0, activeMatch.end};
  if (previousMatch.length > activeMatch.length)
    return {previousMatch.length, 1, previousMatch.end};
  // Tie on match length: prefer active_ (more recent) unless active_ has no continuation and previous_ does.
  if (!active_.hasContinuation(activeMatch.end) && previous_.hasContinuation(previousMatch.end))
    return {previousMatch.length, 1, previousMatch.end};
  return {activeMatch.length, 0, activeMatch.end};
}

std::span<const uint32_t> GlobalLookupIndex::proposals(CrossMatch match, uint32_t count) const noexcept {
  if (!match.length)
    return {};
  if (match.epoch == 0)
    return active_.proposals(match.end, count);
  if (match.epoch == 1)
    return previous_.proposals(match.end, count);
  return {};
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
  return static_cast<float>((count.accepted + kPriorLabels * (*prior_)[l][d][a]) / (count.labels + kPriorLabels));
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
  const double decay = std::exp2(-static_cast<double>(labels) / kHalfLife);
  Counts &counts = counts_[samples];
  for (auto &depths : counts)
    for (auto &agreements : depths)
      for (Count &count : agreements) {
        count.accepted *= decay;
        count.labels *= decay;
      }
  for (uint32_t depth = 0; depth < labels; ++depth) {
    auto &cells = counts[l][depthBucket(depth)];
    const double label = depth < accepted ? 1.0 : 0.0;
    const auto add = [&](LookupAgreement agreement) {
      Count &count = cells[static_cast<uint32_t>(agreement)];
      count.accepted += label;
      count.labels += 1.0;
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
