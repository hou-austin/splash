// The lookup proposals' index and acceptance estimate (model::LookupIndex, LookupAcceptance), against a direct search
// and a replayed decode trace.
#include "TestChecks.hpp"
#include "model/LookupProposals.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using splash::model::GlobalLookupIndex;
using splash::model::LookupAcceptance;
using splash::model::LookupAgreement;
using splash::model::LookupIndex;
using splash::test::rejects;
using splash::test::require;

namespace {

using Match = LookupIndex::Match;
// The replay's chains: a 32-row lane less its anchor.
constexpr uint32_t kChain = 31;
constexpr bool kGreedy = false, kSampled = true;

std::string describe(const Match &match) {
  return "(" + std::to_string(match.length) + ", " + std::to_string(match.end) + ")";
}

// Each earlier end, most recent first, compared backwards up to kLongestMatch tokens.
Match searched(std::span<const uint32_t> tokens) {
  Match best;
  const size_t last = tokens.size() - 1;
  for (size_t end = last; end-- > 0;) {
    uint32_t length = 0;
    while (length < LookupIndex::kLongestMatch && length <= end && tokens[end - length] == tokens[last - length])
      ++length;
    if (length >= LookupIndex::kMinimumMatch && length > best.length)
      best = {length, static_cast<uint32_t>(end)};
  }
  return best;
}

LookupIndex indexOf(const std::vector<uint32_t> &tokens) {
  LookupIndex index;
  index.append(tokens);
  return index;
}

std::vector<uint32_t> proposalsOf(const LookupIndex &index, uint32_t count) {
  const std::span<const uint32_t> proposals = index.proposals(count);
  return {proposals.begin(), proposals.end()};
}

// Appending one token at a time, the match after each equals the search's.
void matchesTheSearch(const std::vector<uint32_t> &tokens, const std::string &name) {
  LookupIndex index;
  for (size_t size = 1; size <= tokens.size(); ++size) {
    index.append(std::span(tokens).subspan(size - 1, 1));
    const Match expected = searched(std::span(tokens).first(size));
    if (index.match() != expected)
      throw std::runtime_error(name + ": after " + std::to_string(size) + " tokens the match was " +
                               describe(index.match()) + ", not " + describe(expected));
  }
  require(indexOf(tokens).match() == index.match(), name + ": tokens appended at once matched otherwise");
  require(std::ranges::equal(index.tokens(), tokens), name + ": the index lost its tokens");
}

void searchedSequences() {
  std::mt19937 random(1114);
  matchesTheSearch(std::vector<uint32_t>(300, 7), "a run of one token");
  // The run's tokens first share a class with the token before it, then move to a class of their own.
  std::vector<uint32_t> afterAnother(300, 7);
  afterAnother[0] = 5;
  matchesTheSearch(afterAnother, "a run after another token");
  std::vector<uint32_t> runs;
  while (runs.size() < 3000)
    runs.insert(runs.end(), 1 + random() % 150, static_cast<uint32_t>(random() % 3));
  matchesTheSearch(runs, "runs of random lengths");
  for (const uint32_t period : {2U, 3U, 7U, 63U, 64U, 65U}) {
    std::vector<uint32_t> tokens;
    for (uint32_t i = 0; i < 400; ++i)
      tokens.push_back(i % period);
    matchesTheSearch(tokens, "period " + std::to_string(period));
    // A token changed every 50, so matches break and resume.
    for (size_t i = 25; i < tokens.size(); i += 50)
      tokens[i] = 1000;
    matchesTheSearch(tokens, "period " + std::to_string(period) + " with breaks");
  }
  for (const uint32_t alphabet : {2U, 3U, 4U, 8U, 50U, 150000U}) {
    for (int round = 0; round < 3; ++round) {
      std::uniform_int_distribution<uint32_t> token(0, alphabet - 1);
      std::vector<uint32_t> tokens(1500);
      for (uint32_t &value : tokens)
        value = token(random);
      // Copies of earlier stretches, as a file rewrite makes.
      for (size_t at = 500; at + 200 < tokens.size(); at += 400) {
        const size_t from = random() % (at - 200);
        std::copy_n(tokens.begin() + static_cast<std::ptrdiff_t>(from), 150 + random() % 50,
                    tokens.begin() + static_cast<std::ptrdiff_t>(at));
      }
      matchesTheSearch(tokens, std::to_string(alphabet) + " tokens, round " + std::to_string(round));
    }
  }
}

// Many continuations of one suffix, revisited in reverse; the first three tokens and the largest possible id among
// them.
void revisitsEarlierBranches() {
  std::vector<uint32_t> tokens = {7, 8, 9};
  for (uint32_t i = 0; i < 512; ++i)
    tokens.insert(tokens.end(), {1, UINT32_MAX - i, 7, 8, 9});
  for (uint32_t i = 512; i > 0; --i)
    tokens.insert(tokens.end(), {2, UINT32_MAX - (i - 1), 7, 8, 9});
  matchesTheSearch(tokens, "revisited branches");
}

void longestThenMostRecent() {
  // "2 3 4 5" ended at 4; "3 4 5" ended at 8 too: the longer wins.
  const LookupIndex longest = indexOf({1, 2, 3, 4, 5, 9, 3, 4, 5, 2, 3, 4, 5});
  require(longest.match() == Match{4, 4}, "the longest match did not win over a more recent shorter one");
  require(proposalsOf(longest, kChain) == std::vector<uint32_t>{9, 3, 4, 5, 2, 3, 4, 5},
          "the proposals did not run from the match to the latest token");
  require(proposalsOf(longest, 3) == std::vector<uint32_t>{9, 3, 4}, "the proposals ran past their count");
  // "1 2 3" ended at 3 and at 8, after different tokens: the latest wins.
  const LookupIndex recent = indexOf({5, 1, 2, 3, 7, 6, 1, 2, 3, 8, 4, 1, 2, 3});
  require(recent.match() == Match{3, 8}, "the most recent of equal matches did not win");
  require(proposalsOf(recent, kChain) == std::vector<uint32_t>{8, 4, 1, 2, 3}, "the recent match's proposals");
  // Two tokens are too few to match.
  const LookupIndex two = indexOf({1, 2, 9, 1, 2});
  require(two.match() == Match{} && two.proposals(kChain).empty(), "a 2-token match proposed");
  require(indexOf({1, 2, 3, 9, 1, 2, 3}).match() == Match{3, 2}, "a 3-token match did not count");
  require(indexOf({4}).match() == Match{} && LookupIndex().proposals(kChain).empty(),
          "a sequence too short to repeat matched");
}

void countedUpToTheLongest() {
  // A 100-token stretch after 5 6 (at 2-101), again after 7 (103-202).
  const auto stretch = [](std::vector<uint32_t> &tokens) {
    for (uint32_t i = 0; i < 100; ++i)
      tokens.push_back(10 + i);
  };
  std::vector<uint32_t> tokens{5, 6};
  stretch(tokens);
  tokens.push_back(7);
  stretch(tokens);
  require(indexOf(tokens).match() == Match{LookupIndex::kLongestMatch, 101},
          "a 100-token match did not count as 64 tokens");
  // Again after 5 6: matches of 102 and 100 both count as 64, so the latest wins.
  tokens.push_back(5);
  tokens.push_back(6);
  stretch(tokens);
  require(indexOf(tokens).match() == Match{LookupIndex::kLongestMatch, 202},
          "of two matches past 64 tokens, the latest did not win");
  // 42 tokens into the third copy, the first copy matches all of them (5 6 included) and the second 40.
  tokens.resize(245);
  require(indexOf(tokens).match() == Match{42, 41}, "a 42-token match was not exact");
}

void acrossThePromptsEnd() {
  // A continuation runs from the prompt into the output.
  LookupIndex index = indexOf({10, 11, 12, 13, 14, 15});
  index.append(std::vector<uint32_t>{12, 13});
  require(index.match() == Match{}, "two output tokens matched");
  index.append(std::vector<uint32_t>{14});
  require(index.match() == Match{3, 4}, "the output did not match the prompt");
  require(proposalsOf(index, kChain) == std::vector<uint32_t>{15, 12, 13, 14},
          "the proposals did not run on into the output");
  // An occurrence that spans the prompt's end.
  LookupIndex spanning = indexOf({20, 21, 22, 23});
  spanning.append(std::vector<uint32_t>{24, 25, 9, 22, 23});
  require(spanning.match() == Match{}, "a 2-token match counted");
  spanning.append(std::vector<uint32_t>{24});
  require(spanning.match() == Match{3, 4} && proposalsOf(spanning, 2) == std::vector<uint32_t>{25, 9},
          "a match ending at the output's first token was not found");
}

void appendsAtOnceOrApart() {
  std::mt19937 random(7);
  std::uniform_int_distribution<uint32_t> token(0, 5);
  std::vector<uint32_t> tokens(2000);
  for (uint32_t &value : tokens)
    value = token(random);
  LookupIndex apart;
  size_t at = 0;
  // Chunks of 1 to 40 tokens, as prefill chunks and decode cycles commit.
  while (at < tokens.size()) {
    const size_t count = std::min<size_t>(1 + random() % 40, tokens.size() - at);
    apart.append(std::span(tokens).subspan(at, count));
    at += count;
    require(apart.match() == searched(std::span(tokens).first(at)), "a chunked append matched otherwise");
  }
  const LookupIndex once = indexOf(tokens);
  require(once.match() == apart.match() && proposalsOf(once, kChain) == proposalsOf(apart, kChain),
          "appending at once and in chunks disagreed");
}

// The fixture's header says how the trace was made.
void replaysTheTrace(const std::string &path) {
  std::ifstream file(path);
  if (!file)
    throw std::runtime_error("cannot open " + path);
  std::stringstream words;
  for (std::string line; std::getline(file, line);)
    if (!line.starts_with("#"))
      words << line << '\n';
  std::string word;
  uint32_t requests = 0, cycles = 0, matched = 0;
  LookupIndex index;
  std::vector<uint32_t> tokens;
  size_t appended = 0;
  while (words >> word) {
    if (word == "request") {
      size_t promptLength = 0, size = 0;
      words >> promptLength >> size;
      tokens.assign(size, 0);
      for (uint32_t &token : tokens)
        words >> token;
      index = LookupIndex();
      index.append(std::span(tokens).first(promptLength));
      appended = promptLength;
      ++requests;
      continue;
    }
    if (word != "cycle")
      throw std::runtime_error("unexpected fixture word " + word);
    size_t position = 0;
    uint32_t length = 0, end = 0, count = 0;
    words >> position >> length >> end >> count;
    std::vector<uint32_t> chain(count);
    for (uint32_t &token : chain)
      words >> token;
    if (!words || position >= tokens.size() || position < appended)
      throw std::runtime_error("malformed fixture cycle at " + std::to_string(position));
    index.append(std::span(tokens).subspan(appended, position + 1 - appended));
    appended = position + 1;
    const Match expected = length ? Match{std::min(length, LookupIndex::kLongestMatch), end} : Match{};
    if (index.match() != expected || proposalsOf(index, kChain) != chain)
      throw std::runtime_error("request " + std::to_string(requests) + ", cycle at " + std::to_string(position) +
                               ": the match was " + describe(index.match()) + ", the replay's " +
                               describe(expected));
    ++cycles;
    matched += length != 0;
  }
  require(requests == 2 && cycles == 239 && matched == 147, "the fixture did not hold the traced cycles");
}

void priorTable() {
  const LookupAcceptance acceptance;
  using Buckets = std::vector<std::pair<uint32_t, uint32_t>>;
  for (const auto &[length, bucket] : Buckets{{3, 0}, {4, 1}, {7, 1}, {8, 2}, {15, 2}, {16, 3}, {31, 3}, {32, 4},
                                              {63, 4}, {64, 5}, {1000000, 5}})
    require(LookupAcceptance::lengthBucket(length) == bucket, "length " + std::to_string(length) + "'s bucket");
  for (const auto &[depth, bucket] :
       Buckets{{0, 0}, {1, 1}, {2, 2}, {3, 2}, {4, 3}, {7, 3}, {8, 4}, {15, 4}, {16, 5}, {1000, 5}})
    require(LookupAcceptance::depthBucket(depth) == bucket, "depth " + std::to_string(depth) + "'s bucket");
  const auto &table = LookupAcceptance::kPrior;
  for (const uint32_t length : {3U, 5U, 12U, 20U, 40U, 64U, 5000U})
    for (const uint32_t depth : {0U, 1U, 3U, 6U, 9U, 30U})
      for (uint32_t a = 0; a < LookupAcceptance::kAgreements; ++a)
        require(acceptance.rate(kGreedy, length, depth, static_cast<LookupAgreement>(a)) ==
                    table[LookupAcceptance::lengthBucket(length)][LookupAcceptance::depthBucket(depth)][a],
                "an estimate before any observation was not the table's");
  // The draft's top candidate is accepted most; without the draft's view, a longer match or a deeper token is no less
  // likely.
  const auto top = static_cast<uint32_t>(LookupAgreement::Top);
  const auto candidate = static_cast<uint32_t>(LookupAgreement::Candidate);
  const auto absent = static_cast<uint32_t>(LookupAgreement::Absent);
  const auto unknown = static_cast<uint32_t>(LookupAgreement::Unknown);
  for (uint32_t l = 0; l < LookupAcceptance::kLengthBuckets; ++l)
    for (uint32_t d = 0; d < LookupAcceptance::kDepthBuckets; ++d) {
      const auto &cell = table[l][d];
      require(cell[top] >= 0.96F && cell[top] > cell[candidate] && cell[top] > cell[absent],
              "the draft's top candidate was not the likeliest");
      require((l == 0 || cell[unknown] >= table[l - 1][d][unknown]) &&
                  (d == 0 || cell[unknown] >= table[l][d - 1][unknown]),
              "an unknown agreement's estimate fell with length or depth");
    }
}

void learnsFromOutcomes() {
  const auto &table = LookupAcceptance::kPrior;
  const double w = LookupAcceptance::kPriorLabels;
  const auto near = [](double a, double b) { return std::fabs(a - b) < 1e-6; };
  const auto cell = [&](uint32_t length, uint32_t depth, LookupAgreement agreement) {
    return double{table[LookupAcceptance::lengthBucket(length)][LookupAcceptance::depthBucket(depth)]
                       [static_cast<uint32_t>(agreement)]};
  };
  LookupAcceptance acceptance;
  // Depths 0 and 1 accepted, depth 2 rejected, depths 3 and 4 no label.
  const std::array verified{LookupAgreement::Top, LookupAgreement::Absent, LookupAgreement::Candidate,
                            LookupAgreement::Absent, LookupAgreement::Unknown};
  acceptance.observe(kGreedy, 10, verified, 2);
  const auto expect = [&](uint32_t depth, LookupAgreement agreement, double accepted, double labels,
                          const std::string &what) {
    const double expected = (accepted + w * cell(10, depth, agreement)) / (labels + w);
    require(near(acceptance.rate(kGreedy, 10, depth, agreement), expected), what);
  };
  expect(0, LookupAgreement::Top, 1, 1, "an accepted token was not a label");
  expect(1, LookupAgreement::Absent, 1, 1, "an accepted absent token was not a label");
  expect(2, LookupAgreement::Candidate, 0, 1, "the rejected token was not a label");
  expect(3, LookupAgreement::Absent, 0, 0, "a token past the rejection was a label");
  expect(4, LookupAgreement::Unknown, 0, 0, "a token past the rejection taught Unknown");
  // Depths 2 and 3 share a bucket: one label, the rejection.
  expect(2, LookupAgreement::Unknown, 0, 1, "a known agreement's rejection did not teach Unknown");
  expect(0, LookupAgreement::Unknown, 1, 1, "a known agreement's acceptance did not teach Unknown");
  require(near(acceptance.rate(kGreedy, 20, 0, LookupAgreement::Top), cell(20, 0, LookupAgreement::Top)),
          "a label taught another length's estimate");

  LookupAcceptance all;
  all.observe(kGreedy, 3, std::array{LookupAgreement::Unknown, LookupAgreement::Unknown}, 2);
  require(near(all.rate(kGreedy, 3, 1, LookupAgreement::Unknown),
               (1 + w * cell(3, 1, LookupAgreement::Unknown)) / (1 + w)),
          "a chain accepted whole lost a label");
  all.observe(kGreedy, 3, std::span<const LookupAgreement>{}, 0);
  require(near(all.rate(kGreedy, 3, 1, LookupAgreement::Unknown),
               (1 + w * cell(3, 1, LookupAgreement::Unknown)) / (1 + w)),
          "an empty outcome changed the counts");

  // kHalfLife labels later one weighs half: the depth 0 label of length 10 halves.
  LookupAcceptance decaying;
  decaying.observe(kGreedy, 10, std::array{LookupAgreement::Top}, 1);
  std::vector<LookupAgreement> elsewhere(64, LookupAgreement::Unknown);
  const auto rounds = static_cast<uint32_t>(LookupAcceptance::kHalfLife) / 64;
  for (uint32_t round = 0; round < rounds; ++round)
    decaying.observe(kGreedy, 64, elsewhere, 64);
  require(near(decaying.rate(kGreedy, 10, 0, LookupAgreement::Top),
               (0.5 + w * cell(10, 0, LookupAgreement::Top)) / (0.5 + w)),
          "a label did not weigh half kHalfLife labels later");
  const auto needs = &LookupAcceptance::needsDraft;
  LookupAcceptance copies;
  const auto copyNeeds = [&](uint32_t length) { return needs(copies.chances(kGreedy, length, 15), 16); };
  require(!copyNeeds(64) && copyNeeds(63) &&
              near(copies.chances(kGreedy, 64, 2)[1],
                   cell(64, 0, LookupAgreement::Unknown) * cell(64, 1, LookupAgreement::Unknown)),
          "the wrong copies are sure");
  copies.observe(kGreedy, 64, std::array{LookupAgreement::Unknown}, 0);
  require(copyNeeds(64), "a copy was sure right after one failed");
  const std::vector<float> sure(15, 1.0F), unsure{1.0F, LookupAcceptance::kSure, 0.89F};
  require(needs({}, 1) && !needs(sure, 1) && !needs(sure, 16) && needs(std::span(sure).first(14), 16) &&
              !needs(unsure, 3) && needs(unsure, 4),
          "the wrong steps run without the draft");
  // Many rejections pull an estimate toward none.
  LookupAcceptance rejected;
  for (int round = 0; round < 1000; ++round)
    rejected.observe(kGreedy, 5, std::array{LookupAgreement::Top}, 0);
  require(rejected.rate(kGreedy, 5, 0, LookupAgreement::Top) < 0.01F, "rejections did not lower the estimate");

  rejects([&] { acceptance.observe(kGreedy, 2, verified, 0); }, "invalid lookup match length",
          "a 2-token match was observed");
  rejects([&] { acceptance.observe(kGreedy, 10, std::span(verified).first(2), 3); }, "invalid lookup outcome",
          "more tokens accepted than verified");
  rejects([&] { static_cast<void>(acceptance.rate(kGreedy, 2, 0, LookupAgreement::Top)); },
          "invalid lookup match length",
          "a 2-token match had an estimate");
}

// The outcomes of greedy lanes leave the estimates of lanes that sample at the table, and the other way about.
void greedyAndSampledLanesCountApart() {
  using enum LookupAgreement;
  const auto prior = [](uint32_t length, uint32_t depth, LookupAgreement agreement) {
    return LookupAcceptance::kPrior[LookupAcceptance::lengthBucket(length)][LookupAcceptance::depthBucket(depth)]
                                   [static_cast<uint32_t>(agreement)];
  };
  LookupAcceptance acceptance;
  for (int round = 0; round < 100; ++round)
    acceptance.observe(kSampled, 10, std::array{Top}, 0);
  require(acceptance.rate(kSampled, 10, 0, Top) < 0.1F, "a sampled lane's rejections did not lower its estimate");
  require(acceptance.rate(kGreedy, 10, 0, Top) == prior(10, 0, Top) &&
              acceptance.rate(kGreedy, 10, 0, Unknown) == prior(10, 0, Unknown),
          "a sampled lane's outcomes moved a greedy lane's estimates");
  const float sampled = acceptance.rate(kSampled, 10, 0, Top);
  for (int round = 0; round < 100; ++round)
    acceptance.observe(kGreedy, 10, std::array{Absent}, 1);
  require(acceptance.rate(kGreedy, 10, 0, Absent) > 0.9F, "a greedy lane's acceptances did not raise its estimate");
  require(acceptance.rate(kSampled, 10, 0, Top) == sampled &&
              acceptance.rate(kSampled, 10, 0, Absent) == prior(10, 0, Absent),
          "a greedy lane's labels moved or decayed a sampled lane's counts");
}

} // namespace

// The lookup chain 10, 21, 22, 23, 24 joins the draft's first row and branches after it: rows 1 (10), 3 (21), 5 (22)
// and 6 (23).
void outcomesOfCycles() {
  using splash::model::lookupAgreement;
  using splash::model::lookupOutcome;
  using splash::ops::TreeRow;
  constexpr uint32_t kCandidates = SPLASH_DRAFT_CANDIDATES;
  const std::vector<uint32_t> tokens{1, 10, 11, 21, 12, 22, 23};
  const std::vector<uint16_t> parents{SPLASH_TREE_ROOT, 0, 1, 1, 2, 3, 5};
  std::vector<TreeRow> tree(tokens.size());
  for (uint32_t row = 0; row < tree.size(); ++row)
    tree[row] = {row ? tree[parents[row]].ancestors | (1U << row) : 1U, parents[row],
                 static_cast<uint16_t>(row ? tree[parents[row]].depth + 1 : 0)};
  std::vector<uint32_t> candidates(SPLASH_DRAFT_PROPOSAL_TOKENS * kCandidates);
  for (uint32_t position = 0; position < SPLASH_DRAFT_PROPOSAL_TOKENS; ++position)
    for (uint32_t i = 0; i < kCandidates; ++i)
      candidates[position * kCandidates + i] = 1000 + position * kCandidates + i;
  candidates[0] = 10;
  candidates[1 * kCandidates] = 11;
  candidates[1 * kCandidates + 5] = 21;
  candidates[2 * kCandidates] = 12;
  candidates[3 * kCandidates + 15] = 23;
  require(lookupAgreement(10, 0, candidates) == LookupAgreement::Top &&
              lookupAgreement(21, 1, candidates) == LookupAgreement::Candidate &&
              lookupAgreement(22, 2, candidates) == LookupAgreement::Absent &&
              lookupAgreement(23, 3, candidates) == LookupAgreement::Candidate &&
              lookupAgreement(1000 + 7 * kCandidates, SPLASH_DRAFT_PROPOSAL_TOKENS, candidates) ==
                  LookupAgreement::Unknown,
          "a lookup token's agreement is not its draft candidates'");
  const std::vector<uint32_t> chain{10, 21, 22, 23, 24};
  const auto outcome = [&](uint32_t verifyRows, const std::vector<uint32_t> &retained) {
    return lookupOutcome(chain, tokens, tree, verifyRows, retained, candidates);
  };
  using enum LookupAgreement;
  const auto is = [](const splash::model::LookupOutcome &o, std::vector<LookupAgreement> verified,
                     uint32_t accepted) { return o.verified == verified && o.accepted == accepted; };
  // The target follows the chain three tokens, then takes another.
  require(is(outcome(7, {10, 21, 22, 99}), {Top, Candidate, Absent, Candidate}, 3),
          "a chain the target left at its fourth token");
  // Rows 5 and 6, the chain's third and fourth tokens, were not verified.
  require(is(outcome(5, {10, 21, 22}), {Top, Candidate}, 2), "a chain past the verified rows");
  // A limit cut the lane's tokens after two.
  require(is(outcome(7, {10, 21}), {Top, Candidate}, 2), "a chain past the retained tokens");
  // The target took the draft's second token, then its own.
  require(is(outcome(7, {10, 11, 12}), {Top, Candidate}, 1), "a chain the target left for the draft's");
  require(is(outcome(7, {11}), {Top}, 0), "a chain rejected at its first token");
  require(lookupOutcome(std::vector<uint32_t>{30, 31}, tokens, tree, 7, std::vector<uint32_t>{30, 31}, candidates)
              .verified.empty(),
          "a chain the tree does not hold was verified");
  rejects([&] { static_cast<void>(outcome(8, {10})); }, "invalid lookup outcome tree",
          "verify rows past the tree were accepted");
}

namespace {

using CrossMatch = GlobalLookupIndex::CrossMatch;

std::vector<uint32_t> crossProposalsOf(const GlobalLookupIndex &index, CrossMatch match, uint32_t count) {
  const std::span<const uint32_t> proposals = index.proposals(match, count);
  return {proposals.begin(), proposals.end()};
}

// Brute-force reference for GlobalLookupIndex across two tagged epochs.
struct ReferenceEpoch final {
  std::vector<uint32_t> tokens;
  std::vector<uint64_t> owners;
  uint64_t lastRequestId = 0;

  [[nodiscard]] bool hasContinuation(uint32_t end) const noexcept {
    const size_t next = size_t{end} + 1;
    return next < tokens.size() && tokens[next] != GlobalLookupIndex::kBoundarySentinel;
  }

  [[nodiscard]] LookupIndex::Match matchTail(std::span<const uint32_t> tail, uint64_t excludeRequestId,
                                               uint32_t minimumMatch) const noexcept {
    const size_t n = tail.size();
    uint32_t tailRun = 0;
    const uint32_t maxTail = static_cast<uint32_t>(std::min<size_t>(n, GlobalLookupIndex::kLongestMatch));
    while (tailRun < maxTail && tail[n - 1 - tailRun] != GlobalLookupIndex::kBoundarySentinel)
      ++tailRun;
    if (tailRun < minimumMatch)
      return {};
    LookupIndex::Match best{};
    for (size_t end = tokens.size(); end-- > 0;) {
      if (tokens[end] == GlobalLookupIndex::kBoundarySentinel)
        continue;
      if (excludeRequestId && owners[end] == excludeRequestId)
        continue;
      uint32_t length = 0;
      while (length < tailRun && length <= end && tokens[end - length] != GlobalLookupIndex::kBoundarySentinel &&
             tokens[end - length] == tail[n - 1 - length]) {
        ++length;
      }
      if (length >= minimumMatch && length > best.length)
        best = {length, static_cast<uint32_t>(end)};
    }
    return best;
  }
};

struct ReferenceGlobalIndex final {
  uint32_t epochCap;
  uint32_t minimumMatch;
  ReferenceEpoch active;
  ReferenceEpoch previous;

  void append(uint64_t requestId, std::span<const uint32_t> tokens, bool contiguous = true) {
    if (!epochCap || tokens.empty())
      return;
    if (tokens.size() > epochCap) {
      tokens = tokens.last(epochCap);
      contiguous = false;
    }
    bool needSentinel = !active.tokens.empty() && (!contiguous || active.lastRequestId != requestId) &&
                        active.tokens.back() != GlobalLookupIndex::kBoundarySentinel;
    if (active.tokens.size() + tokens.size() + (needSentinel ? 1 : 0) > epochCap) {
      previous = std::move(active);
      active = {};
      needSentinel = false;
    }
    if (needSentinel) {
      active.tokens.push_back(GlobalLookupIndex::kBoundarySentinel);
      active.owners.push_back(0);
    }
    for (const uint32_t token : tokens) {
      active.tokens.push_back(token);
      active.owners.push_back(token == GlobalLookupIndex::kBoundarySentinel ? 0 : requestId);
    }
    active.lastRequestId = requestId;
  }

  [[nodiscard]] CrossMatch matchTail(std::span<const uint32_t> tail, uint64_t excludeRequestId) const noexcept {
    const LookupIndex::Match a = active.matchTail(tail, excludeRequestId, minimumMatch);
    const LookupIndex::Match p = previous.matchTail(tail, excludeRequestId, minimumMatch);
    if (!a.length && !p.length)
      return {};
    if (a.length > p.length)
      return {a.length, 0, a.end};
    if (p.length > a.length)
      return {p.length, 1, p.end};
    if (!active.hasContinuation(a.end) && previous.hasContinuation(p.end))
      return {p.length, 1, p.end};
    return {a.length, 0, a.end};
  }
};

void globalLookupSentinelAndMinimumMatch() {
  require(GlobalLookupIndex::maxHostBytes(524288) == 524288ULL * splash::model::kLookupIndexTokenBytes,
          "maxHostBytes did not match kLookupIndexTokenBytes");

  GlobalLookupIndex index(128, GlobalLookupIndex::kCrossMinimumMatch);
  require(index.epochCap() == 64 && index.minimumMatch() == 5, "default epochCap or minimumMatch mismatch");

  // Session 1 appends 10..17; Session 2 appends 20..27. Sentinel must stand between them.
  index.append(1, std::vector<uint32_t>{10, 11, 12, 13, 14, 15, 16, 17});
  index.append(2, std::vector<uint32_t>{20, 21, 22, 23, 24, 25, 26, 27});

  // 4-token match is below kCrossMinimumMatch (5) and must not match.
  require(index.matchTail(std::vector<uint32_t>{10, 11, 12, 13}, 3) == CrossMatch{},
          "a 4-token suffix matched with kCrossMinimumMatch == 5");
  // 5-token match from Session 1 succeeds for Session 3 and truncates before sentinel!
  const CrossMatch m1 = index.matchTail(std::vector<uint32_t>{10, 11, 12, 13, 14}, 3);
  require(m1 == CrossMatch{5, 0, 4}, "5-token cross match did not find Session 1");
  require(crossProposalsOf(index, m1, 16) == std::vector<uint32_t>{15, 16, 17},
          "cross proposals leaked past kBoundarySentinel into Session 2");

  // A query bridging the end of Session 1 and start of Session 2 must NOT match across the sentinel.
  require(index.matchTail(std::vector<uint32_t>{15, 16, 17, 20, 21, 22}, 3) == CrossMatch{},
          "matchTail bridged across kBoundarySentinel");
  // A query matching the very end of Session 1 yields empty proposals (truncated at sentinel).
  const CrossMatch atEnd = index.matchTail(std::vector<uint32_t>{13, 14, 15, 16, 17}, 3);
  require(atEnd == CrossMatch{5, 0, 7} && index.proposals(atEnd, 8).empty(),
          "proposals at session boundary did not truncate before sentinel");

  // Non-contiguous append within the same session also inserts a sentinel and never bridges.
  index.append(2, std::vector<uint32_t>{30, 31, 32, 33, 34}, /*contiguous=*/false);
  require(index.matchTail(std::vector<uint32_t>{25, 26, 27, 30, 31}, 3) == CrossMatch{},
          "non-contiguous append bridged across sentinel");
  const CrossMatch endOfFirst = index.matchTail(std::vector<uint32_t>{23, 24, 25, 26, 27}, 3);
  require(endOfFirst.length == 5 && index.proposals(endOfFirst, 8).empty(),
          "non-contiguous append proposals leaked across sentinel");
}

void globalLookupSelfExclusionAndAltEnd() {
  GlobalLookupIndex index(512, 5);
  // Session 1 writes suffix [100..105] followed by [901, 902].
  index.append(1, std::vector<uint32_t>{100, 101, 102, 103, 104, 105, 901, 902});
  // Session 2 writes the EXACT SAME suffix [100..105] MORE RECENTLY followed by [801, 802].
  index.append(2, std::vector<uint32_t>{100, 101, 102, 103, 104, 105, 801, 802});

  // Session 2 queries with excludeRequestId == 2: MUST skip its own occurrence and find Session 1's!
  const std::vector<uint32_t> query{100, 101, 102, 103, 104, 105};
  const CrossMatch forTwo = index.matchTail(query, 2);
  require(forTwo.length == 6 && crossProposalsOf(index, forTwo, 4) == std::vector<uint32_t>{901, 902},
          "excludeRequestId did not fall back to another session's earlier occurrence");

  // Session 1 queries with excludeRequestId == 1: MUST find Session 2's occurrence!
  const CrossMatch forOne = index.matchTail(query, 1);
  require(forOne.length == 6 && crossProposalsOf(index, forOne, 4) == std::vector<uint32_t>{801, 802},
          "excludeRequestId == 1 did not find Session 2");

  // Session 3 (excludeRequestId == 3) or excludeRequestId == 0 gets the latest (Session 2).
  const CrossMatch forThree = index.matchTail(query, 3);
  const CrossMatch forAny = index.matchTail(query, 0);
  require(forThree == forOne && forAny == forOne, "most recent occurrence did not win for another session");

  // Identical 64-token full-depth suffix across two sessions (tests terminal leaf-pair promotion).
  std::vector<uint32_t> longSuffix(64);
  for (uint32_t i = 0; i < 64; ++i)
    longSuffix[i] = 500 + i;
  std::vector<uint32_t> s1 = longSuffix;
  s1.push_back(777);
  std::vector<uint32_t> s2 = longSuffix;
  s2.push_back(888);
  index.append(1, s1, false);
  index.append(2, s2, false);
  const CrossMatch longForTwo = index.matchTail(longSuffix, 2);
  require(longForTwo.length == 64 && crossProposalsOf(index, longForTwo, 4) == std::vector<uint32_t>{777},
          "64-token terminal leaf-pair did not preserve Session 1 for Session 2");
  const CrossMatch longForOne = index.matchTail(longSuffix, 1);
  require(longForOne.length == 64 && crossProposalsOf(index, longForOne, 4) == std::vector<uint32_t>{888},
          "64-token terminal leaf-pair did not return Session 2 for Session 1");
}

void globalLookupEpochRotationAndWarmOverlap() {
  // epochCap = 20 tokens (totalTokens = 40).
  GlobalLookupIndex index(40, 5);
  require(index.epochCap() == 20, "epochCap was not totalTokens / 2");

  // Epoch 1: Session 1 appends 12 tokens.
  std::vector<uint32_t> s1{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
  index.append(1, s1);
  require(index.activeTokens().size() == 12 && index.previousTokens().empty(), "unexpected initial epoch sizes");

  // Session 2 appends 12 tokens -> 12 + 1 (sentinel) + 12 = 25 > 20 -> rotates Session 1 into previous_!
  std::vector<uint32_t> s2{30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41};
  index.append(2, s2);
  require(index.activeTokens().size() == 12 && index.previousTokens().size() == 12, "rotation did not move active to previous");

  // Session 3 can match BOTH Session 2 (active_, epoch 0) and Session 1 (previous_, epoch 1)!
  const CrossMatch fromPrev = index.matchTail(std::vector<uint32_t>{10, 11, 12, 13, 14}, 3);
  require(fromPrev == CrossMatch{5, 1, 4} &&
              crossProposalsOf(index, fromPrev, 3) == std::vector<uint32_t>{15, 16, 17},
          "previous_ epoch was not searchable after first rotation");
  const CrossMatch fromAct = index.matchTail(std::vector<uint32_t>{30, 31, 32, 33, 34}, 3);
  require(fromAct == CrossMatch{5, 0, 4} &&
              crossProposalsOf(index, fromAct, 3) == std::vector<uint32_t>{35, 36, 37},
          "active_ epoch was not searchable after first rotation");

  // Session 4 appends 15 tokens -> rotates again: Session 2 moves to previous_, Session 1 is evicted!
  std::vector<uint32_t> s4{50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64};
  index.append(4, s4);
  require(index.matchTail(std::vector<uint32_t>{10, 11, 12, 13, 14}, 3) == CrossMatch{},
          "evicted epoch was still matched");
  require(index.matchTail(std::vector<uint32_t>{30, 31, 32, 33, 34}, 3).epoch == 1,
          "Session 2 did not rotate into previous_");

  // Warm restoredTokens overlap: simulate a prompt with 100 cached tokens + 10 new tokens where only
  // [restoredTokens - kLongestMatch .. end) is ingested.
  GlobalLookupIndex warmIndex(512, 5);
  std::vector<uint32_t> prompt(110);
  for (uint32_t i = 0; i < 110; ++i)
    prompt[i] = 1000 + i;
  const uint32_t restoredTokens = 100;
  const uint32_t overlapStart = restoredTokens - GlobalLookupIndex::kLongestMatch;
  warmIndex.append(10, std::span(prompt).subspan(overlapStart), /*contiguous=*/false);
  // A suffix crossing the restoredTokens boundary (tokens 97..102) MUST match for Session 11!
  const CrossMatch crossing = warmIndex.matchTail(std::vector<uint32_t>{1097, 1098, 1099, 1100, 1101, 1102}, 11);
  require(crossing.length == 6 && crossProposalsOf(warmIndex, crossing, 4) == std::vector<uint32_t>{1103, 1104, 1105, 1106},
          "warm restoredTokens overlap did not preserve boundary continuity");
  // Tokens strictly before the overlap window were skipped (deduplicated).
  require(warmIndex.matchTail(std::vector<uint32_t>{1000, 1001, 1002, 1003, 1004}, 11) == CrossMatch{},
          "cached prefix before overlap window was unexpectedly ingested");
}

void globalLookupMatchesBruteForceRandom() {
  std::mt19937 rng(2026);
  for (const uint32_t totalTokens : {60U, 200U}) {
    for (const uint32_t alphabet : {2U, 4U, 12U}) {
      GlobalLookupIndex index(totalTokens, 5);
      ReferenceGlobalIndex ref{index.epochCap(), 5, {}, {}};
      std::uniform_int_distribution<uint32_t> tok(0, alphabet - 1);
      std::uniform_int_distribution<uint64_t> req(1, 4);
      std::vector<uint32_t> pool(300);
      for (uint32_t &v : pool)
        v = tok(rng);

      for (int step = 0; step < 120; ++step) {
        const uint64_t r = req(rng);
        const size_t len = 1 + rng() % 18;
        std::vector<uint32_t> chunk(len);
        if (rng() % 2 == 0) {
          const size_t from = rng() % (pool.size() - len);
          std::copy_n(pool.begin() + static_cast<std::ptrdiff_t>(from), len, chunk.begin());
        } else {
          for (uint32_t &v : chunk)
            v = tok(rng);
        }
        const bool contiguous = (rng() % 4 != 0);
        index.append(r, chunk, contiguous);
        ref.append(r, chunk, contiguous);

        // Verify queries against brute-force reference for every requestId and 0.
        for (int q = 0; q < 4; ++q) {
          const size_t qlen = 5 + rng() % 20;
          const size_t from = rng() % (pool.size() - qlen);
          const std::span<const uint32_t> tail(pool.data() + from, qlen);
          for (const uint64_t excl : {uint64_t{0}, uint64_t{1}, uint64_t{2}, uint64_t{3}, uint64_t{4}}) {
            const CrossMatch got = index.matchTail(tail, excl);
            const CrossMatch expected = ref.matchTail(tail, excl);
            if (got != expected) {
              throw std::runtime_error("globalLookup brute-force mismatch at step " + std::to_string(step) +
                                       ": got (" + std::to_string(got.length) + "," + std::to_string(got.epoch) +
                                       "," + std::to_string(got.end) + ") expected (" +
                                       std::to_string(expected.length) + "," + std::to_string(expected.epoch) + "," +
                                       std::to_string(expected.end) + ")");
            }
          }
        }
      }
    }
  }
}

void crossPriorAndOnlineConvergence() {
  const auto &localTable = LookupAcceptance::kPrior;
  const auto &crossTable = LookupAcceptance::kCrossPrior;
  const auto unknown = static_cast<uint32_t>(LookupAgreement::Unknown);
  const auto top = static_cast<uint32_t>(LookupAgreement::Top);
  const auto candidate = static_cast<uint32_t>(LookupAgreement::Candidate);
  const auto absent = static_cast<uint32_t>(LookupAgreement::Absent);

  for (uint32_t l = 0; l < LookupAcceptance::kLengthBuckets; ++l) {
    for (uint32_t d = 0; d < LookupAcceptance::kDepthBuckets; ++d) {
      const auto &cell = crossTable[l][d];
      require(cell[top] > cell[candidate] && cell[top] > cell[absent],
              "kCrossPrior top candidate was not highest");
      require((l == 0 || cell[unknown] >= crossTable[l - 1][d][unknown]) &&
                  (d == 0 || cell[unknown] >= crossTable[l][d - 1][unknown]),
              "kCrossPrior unknown rate fell with length or depth");
      for (uint32_t a = 0; a < LookupAcceptance::kAgreements; ++a)
        require(cell[a] <= localTable[l][d][a], "kCrossPrior exceeded kPrior");
    }
  }
  // Strictly more conservative at short lengths (3 and 4-7), converging at 64.
  require(crossTable[0][0][unknown] < localTable[0][0][unknown] - 0.30F &&
              crossTable[1][0][unknown] < localTable[1][0][unknown] - 0.30F &&
              std::fabs(crossTable[5][0][unknown] - localTable[5][0][unknown]) < 0.01F,
          "kCrossPrior did not exhibit expected short-conservative / long-convergent profile");

  LookupAcceptance local;
  LookupAcceptance cross(LookupAcceptance::kCrossPrior);
  require(cross.rate(kGreedy, 5, 0, LookupAgreement::Unknown) == crossTable[1][0][unknown] &&
              local.rate(kGreedy, 5, 0, LookupAgreement::Unknown) == localTable[1][0][unknown],
          "LookupAcceptance constructor did not select requested prior");

  // Online observations converge upward on repeated acceptances and stay independent of local.
  const std::array<LookupAgreement, 4> acceptedChain{LookupAgreement::Top, LookupAgreement::Top,
                                                     LookupAgreement::Candidate, LookupAgreement::Unknown};
  for (int i = 0; i < 80; ++i)
    cross.observe(kGreedy, 6, acceptedChain, 4);
  require(cross.rate(kGreedy, 6, 0, LookupAgreement::Unknown) > 0.90F &&
              local.rate(kGreedy, 6, 0, LookupAgreement::Unknown) == localTable[1][0][unknown],
          "crossLookupAcceptance did not converge online independently of local");
}

void globalLookupReclamationAndAutoSizing() {
  // 1. Dynamic memory-pressure reclamation of previous_ epoch.
  GlobalLookupIndex index(40, 5);
  require(index.approximateHostBytes() == 0 && index.previousEpochBytes() == 0 &&
              index.reclaimPreviousEpoch() == 0,
          "empty GlobalLookupIndex reported nonzero bytes or reclaimed nothing");

  std::vector<uint32_t> s1{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
  index.append(1, s1);
  const uint64_t activeOnlyBytes = index.approximateHostBytes();
  require(activeOnlyBytes > 0 && index.previousEpochBytes() == 0 && index.reclaimPreviousEpoch() == 0,
          "single-epoch index had unexpected previous epoch bytes");

  // Rotate s1 into previous_ by appending s2 (12 + 1 + 12 = 25 > 20).
  std::vector<uint32_t> s2{30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41};
  index.append(2, s2);
  const uint64_t prevBytes = index.previousEpochBytes();
  const uint64_t bothBytes = index.approximateHostBytes();
  require(prevBytes == activeOnlyBytes && bothBytes > prevBytes,
          "rotated index did not report both active and previous epoch bytes");
  require(index.matchTail(std::vector<uint32_t>{10, 11, 12, 13, 14}, 3).epoch == 1,
          "previous epoch did not match before reclamation");

  const uint64_t freed = index.reclaimPreviousEpoch();
  require(freed == prevBytes && index.previousEpochBytes() == 0 && index.previousTokens().empty() &&
              index.approximateHostBytes() == bothBytes - freed && index.reclaimPreviousEpoch() == 0,
          "reclaimPreviousEpoch did not free previous epoch cleanly and idempotently");
  // Previous epoch match is gone, active epoch match stays intact.
  require(index.matchTail(std::vector<uint32_t>{10, 11, 12, 13, 14}, 3) == CrossMatch{},
          "reclaimed previous epoch still matched");
  require(index.matchTail(std::vector<uint32_t>{30, 31, 32, 33, 34}, 3).epoch == 0,
          "reclaiming previous epoch disturbed active epoch");

  // 2. CrossLookupConfig::resolveTokens across device/concurrency profiles.
  using Config = splash::model::CrossLookupConfig;
  constexpr uint64_t kGiB = 1024ULL * 1024 * 1024;
  const Config autoCfg{.mode = Config::Mode::Auto};
  const Config offCfg{.mode = Config::Mode::Off, .totalTokens = 524288};

  require(offCfg.resolveTokens(4, 262144, 34 * kGiB) == 0, "Mode::Off did not resolve to 0");
  // 34 GiB / 4 lanes / 262K context -> 2 * 4 * 262144 = 2,097,152 tokens (~178.0 MiB, < 2% of 34 GiB).
  require(autoCfg.resolveTokens(4, 262144, 34 * kGiB) == 2'097'152U,
          "34GB/4-lane/262K auto derivation did not produce 2M tokens");
  // 16 GiB / 1 lane / 32K context -> 2 * 1 * 32768 = 65,536 tokens.
  require(autoCfg.resolveTokens(1, 32768, 16 * kGiB) == 65'536U,
          "16GB/1-lane/32K auto derivation did not produce 65536 tokens");
  // 16 GiB / 1 lane / 8K context -> clamped up to auto floor 65,536 (since 2% of 16 GiB fits it easily).
  require(autoCfg.resolveTokens(1, 8192, 16 * kGiB) == 65'536U,
          "16GB/1-lane/8K auto derivation did not clamp to 65536 floor");
  // 128 GiB / 16 lanes / 262K context -> clamped to 4,194,304 ceiling.
  require(autoCfg.resolveTokens(16, 262144, 128 * kGiB) == 4'194'304U,
          "128GB/16-lane/262K auto derivation did not clamp to 4M ceiling");
  // Tight 256 MiB budget -> 2% / 89B = 60,322 < 65,536 -> auto-disables (0).
  require(autoCfg.resolveTokens(4, 262144, 256ULL * 1024 * 1024) == 0,
          "ultra-tight memory budget did not auto-disable cross-lookup");
  // Medium 2 GiB budget / 4 lanes / 262K -> capped by 2% of 2 GiB (~482,580 tokens, rounded down to even).
  const uint32_t twoGigTokens = autoCfg.resolveTokens(4, 262144, 2 * kGiB);
  const uint64_t expectedTwoGig = ((2 * kGiB / 50ULL) / splash::model::kLookupIndexTokenBytes) & ~uint64_t{1};
  require(twoGigTokens == expectedTwoGig && (twoGigTokens & 1U) == 0,
          "2GB budget did not cap auto tokens at 2% of memory");
  // Explicit Mode::Tokens clamps and rounds down to even.
  require(Config{.mode = Config::Mode::Tokens, .totalTokens = 1001}.resolveTokens(1, 4096, 1 * kGiB) == 1000 &&
              Config{.mode = Config::Mode::Tokens, .totalTokens = 524288}.resolveTokens(1, 4096, 1 * kGiB) == 524288 &&
              Config{.mode = Config::Mode::Tokens, .totalTokens = 20'000'000}.resolveTokens(1, 4096, 1 * kGiB) ==
                  Config::kMaximumTokens,
          "explicit Mode::Tokens clamping/even rounding failed");
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2)
      throw std::runtime_error("usage: lookup-proposals FIXTURE");
    searchedSequences();
    revisitsEarlierBranches();
    longestThenMostRecent();
    countedUpToTheLongest();
    acrossThePromptsEnd();
    appendsAtOnceOrApart();
    replaysTheTrace(argv[1]);
    priorTable();
    learnsFromOutcomes();
    greedyAndSampledLanesCountApart();
    outcomesOfCycles();
    globalLookupSentinelAndMinimumMatch();
    globalLookupSelfExclusionAndAltEnd();
    globalLookupEpochRotationAndWarmOverlap();
    globalLookupMatchesBruteForceRandom();
    crossPriorAndOnlineConvergence();
    globalLookupReclamationAndAutoSizing();
  } catch (const std::exception &error) {
    std::cerr << "lookup_proposals_test: FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "lookup_proposals_test: PASS\n";
  return 0;
}
