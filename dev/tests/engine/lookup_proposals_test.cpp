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
using splash::model::ModelCacheSalt;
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
constexpr ModelCacheSalt kDefaultSalt{};

std::vector<uint32_t> crossProposalsOf(const GlobalLookupIndex &index, CrossMatch match, uint32_t count) {
  const std::span<const uint32_t> proposals = index.proposals(match, count);
  return {proposals.begin(), proposals.end()};
}

void globalLookupSentinelAndMinimumMatch() {
  require(splash::model::CrossLookupConfig::hostBytesFor(524288) ==
                  524288ULL * splash::model::kGlobalLookupTokenBytes + splash::model::kGlobalLookupOverheadBytes &&
              splash::model::kGlobalLookupTokenBytes == 44,
          "hostBytesFor did not match kGlobalLookupTokenBytes (44 B/tok) + overhead");

  GlobalLookupIndex index(128, GlobalLookupIndex::kCrossMinimumMatch);
  require(index.capacity() == 128 && index.minimumMatch() == 5, "capacity or minimumMatch mismatch");

  // Session 1 appends 10..17; Session 2 appends 20..27. Sentinel must stand between them.
  index.append(1, kDefaultSalt, std::vector<uint32_t>{10, 11, 12, 13, 14, 15, 16, 17});
  index.append(2, kDefaultSalt, std::vector<uint32_t>{20, 21, 22, 23, 24, 25, 26, 27});

  // 4-token match is below kCrossMinimumMatch (5) and must not match.
  require(index.matchTail(std::vector<uint32_t>{10, 11, 12, 13}, 3, kDefaultSalt) == CrossMatch{},
          "a 4-token suffix matched with kCrossMinimumMatch == 5");
  // 5-token match from Session 1 succeeds for Session 3 and truncates before sentinel.
  const CrossMatch m1 = index.matchTail(std::vector<uint32_t>{10, 11, 12, 13, 14}, 3, kDefaultSalt);
  require(m1.length == 5 && crossProposalsOf(index, m1, 16) == std::vector<uint32_t>{15, 16, 17},
          "5-token cross match did not find Session 1 or leaked past kBoundarySentinel");

  // A query bridging the end of Session 1 and start of Session 2 must not match across the sentinel.
  require(index.matchTail(std::vector<uint32_t>{15, 16, 17, 20, 21, 22}, 3, kDefaultSalt) == CrossMatch{},
          "matchTail bridged across kBoundarySentinel");
  // A query matching the very end of Session 1 yields empty proposals (truncated at sentinel).
  const CrossMatch atEnd = index.matchTail(std::vector<uint32_t>{13, 14, 15, 16, 17}, 3, kDefaultSalt);
  require(atEnd.length == 5 && index.proposals(atEnd, 8).empty(),
          "proposals at session boundary did not truncate before sentinel");

  // Non-contiguous append within the same session also inserts a sentinel and never bridges.
  index.append(2, kDefaultSalt, std::vector<uint32_t>{30, 31, 32, 33, 34}, /*contiguous=*/false);
  require(index.matchTail(std::vector<uint32_t>{25, 26, 27, 30, 31}, 3, kDefaultSalt) == CrossMatch{},
          "non-contiguous append bridged across sentinel");
  const CrossMatch endOfFirst = index.matchTail(std::vector<uint32_t>{23, 24, 25, 26, 27}, 3, kDefaultSalt);
  require(endOfFirst.length == 5 && index.proposals(endOfFirst, 8).empty(),
          "non-contiguous append proposals leaked across sentinel");
}

void globalLookupTenantSaltIsolation() {
  GlobalLookupIndex index(4096, 5);
  constexpr ModelCacheSalt kTenantA{0x1111222233334444ULL, 0x5555666677778888ULL};
  constexpr ModelCacheSalt kTenantB{0xaaaa1111bbbb2222ULL, 0xcccc3333dddd4444ULL};
  constexpr ModelCacheSalt kPrivateOptOut{0xdeadbeefcafebabeULL, 0x0123456789abcdefULL};

  // Default salt and Tenant A ingest overlapping prefixes with distinct continuations.
  index.append(1, kDefaultSalt, std::vector<uint32_t>{10, 11, 12, 13, 14, 15, 1001, 1002});
  index.append(2, kTenantA, std::vector<uint32_t>{10, 11, 12, 13, 14, 15, 2001, 2002});
  // Same requestId switching from Tenant A to Tenant B must still insert a boundary sentinel.
  index.append(2, kTenantB, std::vector<uint32_t>{30, 31, 32, 33, 34, 35, 3001, 3002});
  // Private opt-out salt ingests its own tokens.
  index.append(3, kPrivateOptOut, std::vector<uint32_t>{40, 41, 42, 43, 44, 45, 4001, 4002});

  const std::vector<uint32_t> sharedTail{10, 11, 12, 13, 14, 15};
  // Default salt only sees default salt's continuation.
  const CrossMatch mDef = index.matchTail(sharedTail, 99, kDefaultSalt);
  require(mDef.length == 6 && crossProposalsOf(index, mDef, 4) == std::vector<uint32_t>{1001, 1002},
          "default salt did not stay isolated from Tenant A");
  // Tenant A only sees Tenant A's continuation (and truncates before Tenant B's sentinel).
  const CrossMatch mA = index.matchTail(sharedTail, 99, kTenantA);
  require(mA.length == 6 && crossProposalsOf(index, mA, 8) == std::vector<uint32_t>{2001, 2002},
          "Tenant A did not see its own continuation or leaked into Tenant B");
  // Tenant B and private opt-out salt cannot match default or Tenant A tokens.
  require(index.matchTail(sharedTail, 99, kTenantB) == CrossMatch{} &&
              index.matchTail(sharedTail, 99, kPrivateOptOut) == CrossMatch{},
          "unrelated salt matched another tenant's tokens");
  // Default salt and Tenant A cannot see private opt-out tokens.
  const std::vector<uint32_t> privateTail{40, 41, 42, 43, 44, 45};
  require(index.matchTail(privateTail, 99, kDefaultSalt) == CrossMatch{} &&
              index.matchTail(privateTail, 99, kTenantA) == CrossMatch{},
          "private salt tokens leaked to another tenant");
  // Two requests on the same salt share freely.
  const CrossMatch mPrivSibling = index.matchTail(privateTail, 4, kPrivateOptOut);
  require(mPrivSibling.length == 6 && crossProposalsOf(index, mPrivSibling, 4) == std::vector<uint32_t>{4001, 4002},
          "sibling request on the same salt did not match");
}

void globalLookupSelfExclusionAndMultiScale() {
  GlobalLookupIndex index(4096, 5);
  // Session 1 writes suffix [100..105] followed by [901, 902].
  index.append(1, kDefaultSalt, std::vector<uint32_t>{100, 101, 102, 103, 104, 105, 901, 902});
  // Session 2 writes the exact same suffix [100..105] more recently followed by [801, 802].
  index.append(2, kDefaultSalt, std::vector<uint32_t>{100, 101, 102, 103, 104, 105, 801, 802});

  // Session 2 queries with excludeRequestId == 2: must skip its own occurrence and find Session 1's.
  const std::vector<uint32_t> query{100, 101, 102, 103, 104, 105};
  const CrossMatch forTwo = index.matchTail(query, 2, kDefaultSalt);
  require(forTwo.length == 6 && crossProposalsOf(index, forTwo, 4) == std::vector<uint32_t>{901, 902},
          "excludeRequestId did not fall back to another session's earlier occurrence");

  // Session 1 queries with excludeRequestId == 1: must find Session 2's occurrence.
  const CrossMatch forOne = index.matchTail(query, 1, kDefaultSalt);
  require(forOne.length == 6 && crossProposalsOf(index, forOne, 4) == std::vector<uint32_t>{801, 802},
          "excludeRequestId == 1 did not find Session 2");

  // Session 3 (excludeRequestId == 3) or excludeRequestId == 0 gets the latest (Session 2).
  const CrossMatch forThree = index.matchTail(query, 3, kDefaultSalt);
  const CrossMatch forAny = index.matchTail(query, 0, kDefaultSalt);
  require(forThree == forOne && forAny == forOne, "most recent occurrence did not win for another session");

  // 4-way distinct-session preservation: Session 2 repeats the same 5-gram 20 times; Session 1 stays resident.
  for (int i = 0; i < 20; ++i)
    index.append(2, kDefaultSalt,
                 std::vector<uint32_t>{100, 101, 102, 103, 104, 105, static_cast<uint32_t>(810 + i)}, false);
  const CrossMatch stillSession1 = index.matchTail(query, 2, kDefaultSalt);
  require(stillSession1.length == 6 && crossProposalsOf(index, stillSession1, 4) == std::vector<uint32_t>{901, 902},
          "repetitive session evicted sibling session from 4-way bucket");

  // 12-gram preservation: Session 1 writes a 16-token sequence; 8 distinct other sessions then overwrite
  // its trailing 5-gram in the 5-gram table. Session 99 querying the 16-token sequence still recovers it.
  std::vector<uint32_t> longSeq{500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515};
  std::vector<uint32_t> longWithCont = longSeq;
  longWithCont.insert(longWithCont.end(), {777, 778, 779});
  index.append(1, kDefaultSalt, longWithCont, false);
  for (uint64_t r = 10; r < 18; ++r) {
    index.append(r, kDefaultSalt,
                 std::vector<uint32_t>{static_cast<uint32_t>(9000 + r), 511, 512, 513, 514, 515, 666}, false);
  }
  const CrossMatch via12g = index.matchTail(longSeq, 99, kDefaultSalt);
  require(via12g.length == 16 && crossProposalsOf(index, via12g, 4) == std::vector<uint32_t>{777, 778, 779},
          "12-gram table did not preserve long match after 5-gram bucket saturation");
}

void globalLookupContinuationCursor() {
  GlobalLookupIndex index(512, 5);
  constexpr ModelCacheSalt kSalt{7, 11};
  std::vector<uint32_t> block(30);
  for (uint32_t i = 0; i < 30; ++i)
    block[i] = 2000 + i;
  index.append(1, kSalt, block);
  const uint64_t gen = index.generation();

  // Initial 6-token match via matchTail arms the cursor at block[5].
  const CrossMatch m0 = index.matchTail(std::span(block).first(6), 2, kSalt);
  require(m0.length == 6 && crossProposalsOf(index, m0, 4) == std::vector<uint32_t>{2006, 2007, 2008, 2009},
          "initial match before cursor advancement failed");

  // Saturate downstream 5-gram and 12-gram buckets with 10 other sessions.
  for (uint64_t r = 10; r < 20; ++r) {
    std::vector<uint32_t> noise(block.begin(), block.begin() + 18);
    noise.push_back(static_cast<uint32_t>(9000 + r));
    index.append(r, kSalt, noise, false);
  }

  // Cursor advances O(1) directly in the ring without relying on hash tables.
  const CrossMatch m1 = index.advanceCursor(m0.end, m0.length, std::span(block).subspan(6, 5), kSalt, gen);
  require(m1.length == 11 && m1.end == m0.end + 5 &&
              crossProposalsOf(index, m1, 4) == std::vector<uint32_t>{2011, 2012, 2013, 2014},
          "cursor did not advance cleanly across accepted continuation");
  const CrossMatch m2 = index.advanceCursor(m1.end, m1.length, std::span(block).subspan(11, 10), kSalt, gen);
  require(m2.length == 21 && m2.end == m1.end + 10 &&
              crossProposalsOf(index, m2, 4) == std::vector<uint32_t>{2021, 2022, 2023, 2024},
          "cursor did not chain a second consecutive step");

  // Divergence, wrong salt, reaching boundary sentinel, or wrong generation all invalidate the cursor.
  require(index.advanceCursor(m2.end, m2.length, std::vector<uint32_t>{2021, 9999}, kSalt, gen) == CrossMatch{},
          "cursor did not invalidate on diverged token");
  require(index.advanceCursor(m2.end, m2.length, std::span(block).subspan(21, 3), kDefaultSalt, gen) == CrossMatch{},
          "cursor did not enforce tenant salt");
  require(index.advanceCursor(m2.end, m2.length, std::span(block).subspan(21, 9), kSalt, gen) == CrossMatch{},
          "cursor did not stop when reaching session sentinel with no continuation");
  require(index.advanceCursor(m2.end, m2.length, std::span(block).subspan(21, 3), kSalt, gen + 1) == CrossMatch{},
          "cursor did not reject stale generation");

  // Reclaiming memory bumps generation and invalidates live cursors.
  require(index.reclaimMemory() > 0 && index.generation() > gen, "reclaimMemory did not advance generation");
  require(index.advanceCursor(m2.end, m2.length, std::span(block).subspan(21, 3), kSalt, gen) == CrossMatch{},
          "cursor stayed valid after reclaimMemory");
}

void globalLookupRingWrapAndWarmOverlap() {
  // Small ring of capacity 32 to test mirror-tail zero-copy proposals across wraparound boundary.
  GlobalLookupIndex index(32, 5);
  require(index.capacity() == 32, "capacity was not 32");

  // Write 24 padding tokens (positions 1..24 -> indices 1..24).
  std::vector<uint32_t> pad(24);
  for (uint32_t i = 0; i < 24; ++i)
    pad[i] = 100 + i;
  index.append(1, kDefaultSalt, pad);

  // Write Session 2's 12 tokens starting at pos 26 (sentinel at 25):
  // tokens 200..205 sit at indices 26..31, continuation 206..211 wraps around to indices 0..5.
  std::vector<uint32_t> wrapping{200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211};
  index.append(2, kDefaultSalt, wrapping);
  const CrossMatch wrapped = index.matchTail(std::vector<uint32_t>{200, 201, 202, 203, 204, 205}, 3, kDefaultSalt);
  require(wrapped.length == 6 &&
              crossProposalsOf(index, wrapped, 10) == std::vector<uint32_t>{206, 207, 208, 209, 210, 211},
          "mirror tail did not deliver contiguous proposals across ring wraparound");

  // Overwrite the entire ring with Session 4's tokens: Session 2's old entries must expire cleanly.
  std::vector<uint32_t> flush(32);
  for (uint32_t i = 0; i < 32; ++i)
    flush[i] = 400 + i;
  index.append(4, kDefaultSalt, flush);
  require(index.matchTail(std::vector<uint32_t>{200, 201, 202, 203, 204, 205}, 3, kDefaultSalt) == CrossMatch{},
          "overwritten ring entry still matched after wraparound eviction");
  require(index.proposals(wrapped, 8).empty(), "stale CrossMatch still returned proposals after eviction");

  // Warm restoredTokens overlap: simulate a prompt with 100 cached tokens + 10 new tokens where only
  // [restoredTokens - kLongestMatch .. end) is ingested.
  GlobalLookupIndex warmIndex(512, 5);
  std::vector<uint32_t> prompt(110);
  for (uint32_t i = 0; i < 110; ++i)
    prompt[i] = 1000 + i;
  const uint32_t restoredTokens = 100;
  const uint32_t overlapStart = restoredTokens - GlobalLookupIndex::kLongestMatch;
  warmIndex.append(10, kDefaultSalt, std::span(prompt).subspan(overlapStart), /*contiguous=*/false);
  const CrossMatch crossing =
      warmIndex.matchTail(std::vector<uint32_t>{1097, 1098, 1099, 1100, 1101, 1102}, 11, kDefaultSalt);
  require(crossing.length == 6 &&
              crossProposalsOf(warmIndex, crossing, 4) == std::vector<uint32_t>{1103, 1104, 1105, 1106},
          "warm restoredTokens overlap did not preserve boundary continuity");
  require(warmIndex.matchTail(std::vector<uint32_t>{1000, 1001, 1002, 1003, 1004}, 11, kDefaultSalt) == CrossMatch{},
          "cached prefix before overlap window was unexpectedly ingested");
}

void crossPriorLazyDecayAndSampledWarmup() {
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
  require(crossTable[0][0][unknown] < localTable[0][0][unknown] - 0.30F &&
              crossTable[1][0][unknown] < localTable[1][0][unknown] - 0.30F &&
              std::fabs(crossTable[5][0][unknown] - localTable[5][0][unknown]) < 0.01F,
          "kCrossPrior did not exhibit expected short-conservative / long-convergent profile");

  LookupAcceptance local;
  LookupAcceptance cross(LookupAcceptance::kCrossPrior);
  require(cross.rate(kGreedy, 5, 0, LookupAgreement::Unknown) == crossTable[1][0][unknown] &&
              local.rate(kGreedy, 5, 0, LookupAgreement::Unknown) == localTable[1][0][unknown],
          "LookupAcceptance constructor did not select requested prior");

  // Sampled warmup guard tracks observed labels separately for greedy vs. sampled lanes.
  require(cross.observedLabels(kGreedy) == 0 && cross.observedLabels(kSampled) == 0,
          "fresh LookupAcceptance reported nonzero observed labels");
  const std::array<LookupAgreement, 4> acceptedChain{LookupAgreement::Top, LookupAgreement::Top,
                                                     LookupAgreement::Candidate, LookupAgreement::Unknown};
  for (int i = 0; i < 80; ++i)
    cross.observe(kGreedy, 6, acceptedChain, 4);
  require(cross.observedLabels(kGreedy) == 320 && cross.observedLabels(kSampled) == 0,
          "greedy observations leaked into sampled warmup label count");
  require(cross.rate(kGreedy, 6, 0, LookupAgreement::Unknown) > 0.90F &&
              local.rate(kGreedy, 6, 0, LookupAgreement::Unknown) == localTable[1][0][unknown],
          "crossLookupAcceptance did not converge online independently of local");
  // Three 4-label sampled cycles (12 < 16) stay below warmup; fourth cycle (16) clears it.
  for (int i = 0; i < 3; ++i)
    cross.observe(kSampled, 6, acceptedChain, 4);
  require(cross.observedLabels(kSampled) < LookupAcceptance::kSampledWarmupLabels,
          "sampled warmup threshold cleared too early");
  cross.observe(kSampled, 6, acceptedChain, 4);
  require(cross.observedLabels(kSampled) == LookupAcceptance::kSampledWarmupLabels,
          "sampled warmup threshold did not clear at 16 labels");

  // Verify lazy scalar decay matches eager 144-cell decay to < 1e-6 across 100,000 updates.
  struct EagerCount final {
    double accepted = 0.0;
    double labels = 0.0;
  };
  using EagerCounts =
      std::array<std::array<std::array<EagerCount, LookupAcceptance::kAgreements>, LookupAcceptance::kDepthBuckets>,
                 LookupAcceptance::kLengthBuckets>;
  std::array<EagerCounts, 2> eager{};
  LookupAcceptance lazy;
  std::mt19937 rng(4242);
  constexpr std::array<uint32_t, 6> sampleLengths{3, 5, 10, 20, 40, 64};
  for (int step = 0; step < 100'000; ++step) {
    const bool samples = (rng() & 1U) != 0;
    const uint32_t length = sampleLengths[rng() % sampleLengths.size()];
    const uint32_t vlen = 1 + (rng() % 8);
    std::vector<LookupAgreement> verified(vlen);
    for (uint32_t i = 0; i < vlen; ++i)
      verified[i] = static_cast<LookupAgreement>(rng() % 4);
    const uint32_t accepted = rng() % (vlen + 1);

    lazy.observe(samples, length, verified, accepted);

    const uint32_t l = LookupAcceptance::lengthBucket(length);
    const size_t labels = std::min<size_t>(accepted + 1, verified.size());
    const double decay = std::exp2(-static_cast<double>(labels) / LookupAcceptance::kHalfLife);
    for (auto &depths : eager[samples])
      for (auto &agreements : depths)
        for (EagerCount &c : agreements) {
          c.accepted *= decay;
          c.labels *= decay;
        }
    for (uint32_t depth = 0; depth < labels; ++depth) {
      auto &cells = eager[samples][l][LookupAcceptance::depthBucket(depth)];
      const double label = depth < accepted ? 1.0 : 0.0;
      const auto add = [&](LookupAgreement ag) {
        auto &c = cells[static_cast<uint32_t>(ag)];
        c.accepted += label;
        c.labels += 1.0;
      };
      add(verified[depth]);
      if (verified[depth] != LookupAgreement::Unknown)
        add(LookupAgreement::Unknown);
    }
  }
  double maxDiff = 0.0;
  for (const bool samples : {false, true})
    for (const uint32_t length : sampleLengths)
      for (const uint32_t depth : {0U, 1U, 2U, 4U, 8U, 16U})
        for (uint32_t a = 0; a < LookupAcceptance::kAgreements; ++a) {
          const uint32_t l = LookupAcceptance::lengthBucket(length);
          const uint32_t d = LookupAcceptance::depthBucket(depth);
          const EagerCount &ec = eager[samples][l][d][a];
          const float expected = static_cast<float>(
              (ec.accepted + LookupAcceptance::kPriorLabels * LookupAcceptance::kPrior[l][d][a]) /
              (ec.labels + LookupAcceptance::kPriorLabels));
          const float actual = lazy.rate(samples, length, depth, static_cast<LookupAgreement>(a));
          maxDiff = std::max(maxDiff, std::fabs(static_cast<double>(actual) - static_cast<double>(expected)));
        }
  require(maxDiff < 1e-6, "lazy scalar decay diverged from eager decay: maxDiff=" + std::to_string(maxDiff));
}

void globalLookupReclamationAndAutoSizing() {
  using Config = splash::model::CrossLookupConfig;
  // 1. Lazy allocation + host-pressure reclamation + anti-thrash cooldown.
  GlobalLookupIndex index(1024, 5);
  index.setReclaimCooldown(std::chrono::seconds(60));
  require(index.approximateHostBytes() == 0 && index.liveTokens() == 0 && index.reclaimMemory() == 0,
          "empty GlobalLookupIndex allocated eagerly or reclaimed nonzero bytes");

  const splash::AwakeClock::time_point t0 = splash::AwakeClock::now();
  std::vector<uint32_t> s1{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
  index.append(1, kDefaultSalt, s1, true, t0);
  const uint64_t allocatedBytes = index.approximateHostBytes();
  require(allocatedBytes > 0 && allocatedBytes <= Config::hostBytesFor(index.capacity()) && index.liveTokens() == 12,
          "allocated host bytes exceeded Config::hostBytesFor or liveTokens mismatch");
  require(index.matchTail(std::vector<uint32_t>{10, 11, 12, 13, 14}, 2, kDefaultSalt).length == 5,
          "match failed before reclamation");

  const uint64_t freed = index.reclaimMemory(t0);
  require(freed == allocatedBytes && index.approximateHostBytes() == 0 && index.liveTokens() == 0 &&
              index.inReclaimCooldown(t0) && index.reclaimMemory(t0) == 0,
          "reclaimMemory did not release backing buffers cleanly and enter cooldown");
  require(index.matchTail(std::vector<uint32_t>{10, 11, 12, 13, 14}, 2, kDefaultSalt) == CrossMatch{},
          "reclaimed index still returned a match");

  // Appends during cooldown must be fast no-ops without reallocating.
  index.append(1, kDefaultSalt, s1, true, t0 + std::chrono::seconds(10));
  index.append(1, kDefaultSalt, s1, true, t0 + std::chrono::seconds(59));
  require(index.approximateHostBytes() == 0 && index.liveTokens() == 0 &&
              index.inReclaimCooldown(t0 + std::chrono::seconds(59)),
          "index reallocated during post-reclaim cooldown");

  // Once cooldown expires, appending lazily reallocates and resumes matching cleanly.
  index.append(1, kDefaultSalt, s1, true, t0 + std::chrono::seconds(60));
  require(!index.inReclaimCooldown(t0 + std::chrono::seconds(60)) &&
              index.approximateHostBytes() == allocatedBytes &&
              index.matchTail(std::vector<uint32_t>{10, 11, 12, 13, 14}, 2, kDefaultSalt).length == 5,
          "index did not recover cleanly after reclaim cooldown expired");

  // 2. Bounded salt-span table under heavy multi-tenant alternation: strictly within hostBytesFor, zero cross-salt leak.
  GlobalLookupIndex multiTenant(65536, 5);
  const std::vector<uint32_t> pattern{500, 501, 502, 503, 504, 505, 506, 507};
  for (uint64_t tenant = 1; tenant <= 5000; ++tenant) {
    std::vector<uint32_t> tokens = pattern;
    tokens.push_back(static_cast<uint32_t>(10'000 + tenant));
    multiTenant.append(tenant, ModelCacheSalt{tenant, tenant * 17}, tokens, true, t0);
  }
  require(multiTenant.approximateHostBytes() <= Config::hostBytesFor(multiTenant.capacity()),
          "multi-tenant salt spans pushed approximateHostBytes past CrossLookupConfig::hostBytesFor");
  // Earliest tenant was evicted by kMaxSaltSpans cap and must no longer match.
  require(multiTenant.matchTail(std::vector<uint32_t>{500, 501, 502, 503, 504}, 99999, ModelCacheSalt{1, 17}) ==
              CrossMatch{},
          "evicted salt span still matched after salt-span cap eviction");
  // Recent tenant matches under its own salt and never under a sibling salt.
  const CrossMatch recent =
      multiTenant.matchTail(std::vector<uint32_t>{500, 501, 502, 503, 504}, 99999, ModelCacheSalt{5000, 5000 * 17});
  require(recent.length == 5 &&
              crossProposalsOf(multiTenant, recent, 8) == std::vector<uint32_t>{505, 506, 507, 15000},
          "recent tenant lost match under bounded salt-span eviction");
  require(multiTenant.matchTail(std::vector<uint32_t>{500, 501, 502, 503, 504}, 99999, ModelCacheSalt{9999, 1}) ==
              CrossMatch{},
          "unknown tenant salt matched another tenant's tokens");

  // 3. CrossLookupConfig::resolveTokens derived from planned context + elastic headroom (1/32 cap).
  constexpr uint64_t kGiB = 1024ULL * 1024 * 1024;
  const Config autoCfg{.mode = Config::Mode::Auto};
  const Config offCfg{.mode = Config::Mode::Off, .totalTokens = 524288};

  require(Config::kMinimumTokens == 2048, "kMinimumTokens did not equal prefillTokenBudget (2048)");
  require(offCfg.resolveTokens(4, 262144, 12 * kGiB) == 0, "Mode::Off did not resolve to 0");
  // 12 GiB elastic headroom / 4 lanes / 262K planned context -> 2,097,152 tokens.
  const uint32_t auto2M = autoCfg.resolveTokens(4, 262144, 12 * kGiB);
  require(auto2M == 2'097'152U && Config::hostBytesFor(auto2M) <= (12 * kGiB) / Config::kAutoHeadroomPart,
          "4-lane/262K auto derivation did not produce 2M tokens within 1/32 headroom");
  // 2 GiB headroom / 1 lane / 32K planned context -> 65,536 tokens.
  require(autoCfg.resolveTokens(1, 32768, 2 * kGiB) == 65'536U,
          "1-lane/32K auto derivation did not produce 65536 tokens");
  // 1 GiB headroom / 4 lanes / 262K context -> capped by 1/32 headroom (524,288).
  const uint32_t auto1G = autoCfg.resolveTokens(4, 262144, 1 * kGiB);
  require(auto1G == 524'288U && Config::hostBytesFor(auto1G) <= (1 * kGiB) / Config::kAutoHeadroomPart,
          "1 GiB headroom did not cap auto tokens to 1/32 elastic headroom");
  // 80 GiB headroom / 16 lanes / 262K context -> 8,388,608 tokens.
  require(autoCfg.resolveTokens(16, 262144, 80 * kGiB) == 8'388'608U,
          "16-lane/262K auto derivation did not scale to 8M tokens");
  // 128 GiB headroom / 64 lanes / 262K context -> clamped to kMaximumTokens (16M).
  require(autoCfg.resolveTokens(64, 262144, 128 * kGiB) == Config::kMaximumTokens,
          "64-lane auto derivation did not clamp to kMaximumTokens");
  // Ultra-tight 1 MiB headroom -> auto-disables (0).
  require(autoCfg.resolveTokens(4, 262144, 1ULL * 1024 * 1024) == 0,
          "ultra-tight elastic headroom did not auto-disable cross-lookup");
  // Explicit Mode::Tokens rejects below kMinimumTokens (2048), clamps and rounds down to power of two.
  require(Config{.mode = Config::Mode::Tokens, .totalTokens = 2047}.resolveTokens(1, 4096, 1 * kGiB) == 0 &&
              Config{.mode = Config::Mode::Tokens, .totalTokens = 2048}.resolveTokens(1, 4096, 1 * kGiB) == 2048 &&
              Config{.mode = Config::Mode::Tokens, .totalTokens = 524288}.resolveTokens(1, 4096, 1 * kGiB) == 524288 &&
              Config{.mode = Config::Mode::Tokens, .totalTokens = 2'097'152}.resolveTokens(1, 4096, 1 * kGiB) ==
                  2'097'152U &&
              Config{.mode = Config::Mode::Tokens, .totalTokens = 20'000'000}.resolveTokens(1, 4096, 1 * kGiB) ==
                  Config::kMaximumTokens,
          "explicit Mode::Tokens power-of-two clamping failed");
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
    globalLookupTenantSaltIsolation();
    globalLookupSelfExclusionAndMultiScale();
    globalLookupContinuationCursor();
    globalLookupRingWrapAndWarmOverlap();
    crossPriorLazyDecayAndSampledWarmup();
    globalLookupReclamationAndAutoSizing();
  } catch (const std::exception &error) {
    std::cerr << "lookup_proposals_test: FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "lookup_proposals_test: PASS\n";
  return 0;
}
