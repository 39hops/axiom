#include "ax/core/marc.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <istream>
#include <optional>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>

namespace ax::marc {
namespace {

constexpr std::size_t kMaxU32 = 0xFFFFFFFFULL;
constexpr std::size_t kMaxStaticO0RawLen = static_cast<std::size_t>(kQuarter - 257ULL);
constexpr std::uint8_t kMaxOrder = 8;
constexpr std::size_t kMaxDictAtoms = 512;
constexpr std::size_t kMaxVocab = 256 + kMaxDictAtoms;

inline void append_u16_le(std::vector<std::uint8_t>& out, std::uint16_t v) {
  out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFU));
}

inline void append_u32_le(std::vector<std::uint8_t>& out, std::uint32_t v) {
  out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFU));
}

inline std::uint16_t read_u16_le(std::span<const std::uint8_t> buf, std::size_t off) {
  if (off + 2 > buf.size()) {
    throw std::invalid_argument("MARC: truncated uint16 field");
  }
  return static_cast<std::uint16_t>(
      static_cast<std::uint16_t>(buf[off]) |
      (static_cast<std::uint16_t>(buf[off + 1]) << 8));
}

inline std::uint32_t read_u32_le(std::span<const std::uint8_t> buf, std::size_t off) {
  if (off + 4 > buf.size()) {
    throw std::invalid_argument("MARC: truncated uint32 field");
  }
  return static_cast<std::uint32_t>(buf[off]) |
         (static_cast<std::uint32_t>(buf[off + 1]) << 8) |
         (static_cast<std::uint32_t>(buf[off + 2]) << 16) |
         (static_cast<std::uint32_t>(buf[off + 3]) << 24);
}

inline void append_u64_le(std::vector<std::uint8_t>& out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    out.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xFFU));
  }
}

inline std::uint64_t read_u64_le(std::span<const std::uint8_t> buf, std::size_t off) {
  if (off + 8 > buf.size()) {
    throw std::invalid_argument("MARC: truncated uint64 field");
  }
  std::uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<std::uint64_t>(buf[off + static_cast<std::size_t>(i)]) << (i * 8);
  }
  return v;
}

inline bool is_alpha_us(std::uint8_t c) noexcept {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

inline bool is_digit(std::uint8_t c) noexcept {
  return c >= '0' && c <= '9';
}

inline bool is_ident_cont(std::uint8_t c) noexcept {
  return is_alpha_us(c) || is_digit(c);
}

// Exact match of Python `_CANDIDATE_ATOM_RE` at position `i`.
// Returns match end offset (> i) if matched, else 0.
std::size_t match_candidate_atom(std::span<const std::uint8_t> s,
                                 std::size_t i,
                                 bool allow_mode5_escapes = false,
                                 bool allow_shared_escapes = false) noexcept {
  const std::size_t n = s.size();
  const std::uint8_t b = s[i];

  // Branch 1: [A-Za-z_][A-Za-z0-9_]*\(
  if (is_alpha_us(b)) {
    std::size_t j = i + 1;
    while (j < n && is_ident_cont(s[j])) ++j;
    if (j < n && s[j] == '(') return j + 1;
    return 0;
  }

  // Branch 2: \*\*[0-9]+
  if (b == '*') {
    if (i + 2 < n && s[i + 1] == '*' && is_digit(s[i + 2])) {
      std::size_t j = i + 3;
      while (j < n && is_digit(s[j])) ++j;
      return j;
    }
    return 0;
  }

  // Branch 3: \^[0-9]+
  if (b == '^') {
    if (i + 1 < n && is_digit(s[i + 1])) {
      std::size_t j = i + 2;
      while (j < n && is_digit(s[j])) ++j;
      return j;
    }
    return 0;
  }

  // Branch 4 (" := by [A-Za-z_]+") and Branch 9 (" + " | " - " | " = ")
  if (b == ' ') {
    if (i + 7 < n && std::memcmp(&s[i], " := by ", 7) == 0 && is_alpha_us(s[i + 7])) {
      std::size_t j = i + 8;
      while (j < n && is_alpha_us(s[j])) ++j;
      return j;
    }
    if (i + 3 <= n &&
        (std::memcmp(&s[i], " + ", 3) == 0 ||
         std::memcmp(&s[i], " - ", 3) == 0 ||
         std::memcmp(&s[i], " = ", 3) == 0)) {
      return i + 3;
    }
    return 0;
  }

  // Branch 5 ("\"[A-Za-z_][A-Za-z0-9_-]*\": ?") and Branch 6 ("\"[A-Za-z_][A-Za-z0-9_-]*\"")
  if (b == '"') {
    if (i + 1 < n && is_alpha_us(s[i + 1])) {
      std::size_t j = i + 2;
      while (j < n && (is_ident_cont(s[j]) || s[j] == '-')) ++j;
      if (j < n && s[j] == '"') {
        if (j + 1 < n && s[j + 1] == ':') {
          if (j + 2 < n && s[j + 2] == ' ') return j + 3;
          return j + 2;
        }
        return j + 1;
      }
    }
    return 0;
  }

  // Branch 7: \x00[\x80-\x8f] | \x00[\x10-\x1f] (plus \x00[\x03-\x06] in Mode 5, \x07-\x08 in MRCS)
  if (b == 0x00) {
    if (i + 1 < n) {
      const std::uint8_t t = s[i + 1];
      if ((t >= 0x80 && t <= 0x8F) || (t >= 0x10 && t <= 0x1F) ||
          (allow_mode5_escapes && t >= 0x03 && t <= 0x06) ||
          (allow_shared_escapes && (t == 0x07 || t == 0x08))) {
        return i + 2;
      }
    }
    return 0;
  }

  // Branch 8: \r\n | ,  | \)\*
  if (i + 2 <= n) {
    if ((b == '\r' && s[i + 1] == '\n') ||
        (b == ',' && s[i + 1] == ' ') ||
        (b == ')' && s[i + 1] == '*')) {
      return i + 2;
    }
  }
  return 0;
}

struct ByteVecHash {
  std::size_t operator()(const std::vector<std::uint8_t>& v) const noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (std::uint8_t b : v) {
      h ^= b;
      h *= 1099511628211ULL;
    }
    return static_cast<std::size_t>(h);
  }
};

struct ByteSpanHash {
  std::size_t operator()(std::string_view sv) const noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (unsigned char b : sv) {
      h ^= b;
      h *= 1099511628211ULL;
    }
    return static_cast<std::size_t>(h);
  }
};

// ------------------------------ Exact-integer PPM-C with Suffix Context Trie

struct PPMTrieNode {
  struct SymCount {
    std::uint16_t sym;
    std::uint32_t count;
  };
  struct Edge {
    std::uint16_t sym;
    std::int32_t child;
  };

  std::vector<SymCount> counts;
  std::uint32_t total = 0;
  std::vector<Edge> children;

  std::int32_t find_child(std::uint16_t sym) const noexcept {
    auto it = std::lower_bound(
        children.begin(), children.end(), sym,
        [](const Edge& e, std::uint16_t s) { return e.sym < s; });
    if (it != children.end() && it->sym == sym) return it->child;
    return -1;
  }

  void bump(std::uint16_t sym) {
    auto it = std::lower_bound(
        counts.begin(), counts.end(), sym,
        [](const SymCount& sc, std::uint16_t s) { return sc.sym < s; });
    if (it != counts.end() && it->sym == sym) {
      ++it->count;
    } else {
      counts.insert(it, SymCount{sym, 1U});
    }
    ++total;
    if (total + counts.size() >= kMaxTotalFreq) {
      std::uint32_t new_total = 0;
      for (auto& sc : counts) {
        sc.count = std::max<std::uint32_t>(1U, sc.count >> 1);
        new_total += sc.count;
      }
      total = new_total;
    }
  }
};

std::int32_t get_or_create_child(std::vector<PPMTrieNode>& arena,
                                 std::int32_t parent_idx,
                                 std::uint16_t sym,
                                 std::size_t max_trie_nodes = 0) {
  const std::int32_t existing = arena[parent_idx].find_child(sym);
  if (existing >= 0) return existing;
  if (max_trie_nodes > 0 && arena.size() >= max_trie_nodes) return -1;
  const auto child_idx = static_cast<std::int32_t>(arena.size());
  arena.emplace_back();
  auto& ch = arena[parent_idx].children;
  auto it = std::lower_bound(
      ch.begin(), ch.end(), sym,
      [](const PPMTrieNode::Edge& e, std::uint16_t s) { return e.sym < s; });
  ch.insert(it, PPMTrieNode::Edge{sym, child_idx});
  return child_idx;
}

struct ExcludeSet {
  std::array<std::uint64_t, (kMaxVocab + 63) / 64> words{};
  std::uint32_t count = 0;

  void test_and_set(std::uint16_t sym) noexcept {
    const std::uint64_t mask = 1ULL << (sym & 63U);
    std::uint64_t& w = words[sym >> 6U];
    if ((w & mask) == 0) {
      w |= mask;
      ++count;
    }
  }

  bool contains(std::uint16_t sym) const noexcept {
    return (words[sym >> 6U] & (1ULL << (sym & 63U))) != 0;
  }

  std::uint32_t rank_unexcluded(std::uint16_t s) const noexcept {
    std::uint32_t excluded_below = 0;
    const std::size_t full_words = s >> 6U;
    for (std::size_t w = 0; w < full_words; ++w) {
      excluded_below += static_cast<std::uint32_t>(std::popcount(words[w]));
    }
    const unsigned rem_bits = s & 63U;
    if (rem_bits > 0) {
      const std::uint64_t mask = (1ULL << rem_bits) - 1ULL;
      excluded_below += static_cast<std::uint32_t>(std::popcount(words[full_words] & mask));
    }
    return static_cast<std::uint32_t>(s) - excluded_below;
  }

  std::uint16_t select_unexcluded(std::uint32_t target_rank, std::uint16_t vocab) const {
    std::uint32_t seen = 0;
    const std::size_t n_words = (static_cast<std::size_t>(vocab) + 63U) >> 6U;
    for (std::size_t w = 0; w < n_words; ++w) {
      std::uint64_t avail = ~words[w];
      if ((w + 1) * 64 > vocab) {
        const unsigned valid_bits = vocab & 63U;
        if (valid_bits > 0) avail &= (1ULL << valid_bits) - 1ULL;
      }
      const auto avail_cnt = static_cast<std::uint32_t>(std::popcount(avail));
      if (seen + avail_cnt > target_rank) {
        while (avail != 0) {
          const unsigned bit = static_cast<unsigned>(std::countr_zero(avail));
          if (seen == target_rank) {
            return static_cast<std::uint16_t>(w * 64 + bit);
          }
          ++seen;
          avail &= avail - 1ULL;
        }
      }
      seen += avail_cnt;
    }
    throw std::runtime_error("MARC: PPM-C order -1 select failed");
  }
};

std::vector<PPMTrieNode> build_warm_ppmc_arena(
    std::span<const std::uint16_t> tokens,
    std::uint8_t max_order,
    std::size_t max_trie_nodes = 8192) {
  std::vector<PPMTrieNode> arena;
  arena.reserve(std::min<std::size_t>(max_trie_nodes, tokens.size() * 2 + 16));
  arena.emplace_back();
  std::array<std::uint16_t, kMaxOrder> ctx_ring{};
  std::size_t ctx_len = 0;
  for (const std::uint16_t s : tokens) {
    const std::size_t max_k = std::min<std::size_t>(max_order, ctx_len);
    std::int32_t cur_nid = 0;
    for (std::size_t d = 0; d <= max_k && cur_nid >= 0; ++d) {
      arena[cur_nid].bump(s);
      if (d < max_k) {
        cur_nid = get_or_create_child(arena, cur_nid, ctx_ring[d], max_trie_nodes);
      }
    }
    if (max_order > 0) {
      const std::size_t shift_lim = std::min<std::size_t>(ctx_len, max_order - 1U);
      for (std::size_t j = shift_lim; j > 0; --j) {
        ctx_ring[j] = ctx_ring[j - 1];
      }
      ctx_ring[0] = s;
      if (ctx_len < max_order) ++ctx_len;
    }
  }
  return arena;
}

std::pair<std::vector<std::uint8_t>, double> encode_ppmc_tokens(
    std::span<const std::uint16_t> tokens,
    std::uint16_t vocab,
    std::uint8_t max_order,
    std::size_t max_trie_nodes = 0,
    const std::vector<PPMTrieNode>* init_arena = nullptr) {
  IntArithEncoder enc(tokens.size() / 2 + 16);
  double ideal_bits = 0.0;

  std::vector<PPMTrieNode> arena;
  const std::size_t cap_hint =
      max_trie_nodes > 0 ? std::min<std::size_t>(max_trie_nodes, tokens.size() * 2 + 16)
                         : std::min<std::size_t>(tokens.size() * 2 + 16, 262144);
  if (init_arena != nullptr && !init_arena->empty()) {
    arena = *init_arena;
    if (cap_hint > arena.size()) arena.reserve(cap_hint);
  } else {
    arena.reserve(cap_hint);
    arena.emplace_back();  // root = order 0
  }

  std::array<std::uint16_t, kMaxOrder> ctx_ring{};
  std::size_t ctx_len = 0;

  std::array<std::uint16_t, kMaxVocab> active_syms{};
  std::array<std::uint32_t, kMaxVocab> active_cnts{};

  for (const std::uint16_t s : tokens) {
    const std::size_t max_k = std::min<std::size_t>(max_order, ctx_len);
    std::array<std::int32_t, kMaxOrder + 1> path_nodes{};
    path_nodes[0] = 0;
    for (std::size_t d = 1; d <= max_k; ++d) {
      const std::int32_t prev = path_nodes[d - 1];
      path_nodes[d] = (prev >= 0) ? arena[prev].find_child(ctx_ring[d - 1]) : -1;
    }

    ExcludeSet excluded;
    bool encoded = false;
    std::size_t matched_k = 0;

    for (int k = static_cast<int>(max_k); k >= 0; --k) {
      const std::int32_t nid = path_nodes[static_cast<std::size_t>(k)];
      if (nid < 0 || arena[nid].counts.empty()) continue;

      std::size_t n_active = 0;
      std::uint32_t act_sum = 0;
      for (const auto& sc : arena[nid].counts) {
        if (!excluded.contains(sc.sym)) {
          active_syms[n_active] = sc.sym;
          active_cnts[n_active] = sc.count;
          ++n_active;
          act_sum += sc.count;
        }
      }
      if (n_active == 0) continue;

      const auto esc = static_cast<std::uint32_t>(n_active);
      const std::uint32_t total = act_sum + esc;

      int hit_idx = -1;
      std::uint32_t cum = 0;
      for (std::size_t idx = 0; idx < n_active; ++idx) {
        if (active_syms[idx] == s) {
          hit_idx = static_cast<int>(idx);
          break;
        }
        cum += active_cnts[idx];
      }

      if (hit_idx >= 0) {
        const std::uint32_t cnt = active_cnts[static_cast<std::size_t>(hit_idx)];
        enc.encode_symbol(cum, cum + cnt, total);
        ideal_bits += -std::log2(static_cast<double>(cnt) / static_cast<double>(total));
        encoded = true;
        matched_k = static_cast<std::size_t>(k);
        break;
      }

      enc.encode_symbol(act_sum, total, total);
      ideal_bits += -std::log2(static_cast<double>(esc) / static_cast<double>(total));
      for (std::size_t idx = 0; idx < n_active; ++idx) {
        excluded.test_and_set(active_syms[idx]);
      }
    }

    if (!encoded) {
      const std::uint32_t rem_count = static_cast<std::uint32_t>(vocab) - excluded.count;
      const std::uint32_t rank = excluded.rank_unexcluded(s);
      enc.encode_symbol(rank, rank + 1U, rem_count);
      ideal_bits += std::log2(static_cast<double>(rem_count));
      matched_k = 0;
    }

    // Update visited contexts: depths matched_k .. max_k.
    std::int32_t cur_nid = 0;
    for (std::size_t d = 0; d <= max_k && cur_nid >= 0; ++d) {
      if (d >= matched_k) {
        arena[cur_nid].bump(s);
      }
      if (d < max_k) {
        cur_nid = get_or_create_child(arena, cur_nid, ctx_ring[d], max_trie_nodes);
      }
    }

    if (max_order > 0) {
      const std::size_t shift_lim = std::min<std::size_t>(ctx_len, max_order - 1U);
      for (std::size_t j = shift_lim; j > 0; --j) {
        ctx_ring[j] = ctx_ring[j - 1];
      }
      ctx_ring[0] = s;
      if (ctx_len < max_order) ++ctx_len;
    }
  }

  return {enc.finish(), ideal_bits};
}

std::vector<std::uint16_t> decode_ppmc_tokens(
    std::span<const std::uint8_t> payload,
    std::size_t n_tokens,
    std::uint16_t vocab,
    std::uint8_t max_order,
    std::size_t max_trie_nodes = 0,
    const std::vector<PPMTrieNode>* init_arena = nullptr) {
  IntArithDecoder dec(payload);
  std::vector<PPMTrieNode> arena;
  const std::size_t cap_hint =
      max_trie_nodes > 0 ? std::min<std::size_t>(max_trie_nodes, n_tokens * 2 + 16)
                         : std::min<std::size_t>(n_tokens * 2 + 16, 262144);
  if (init_arena != nullptr && !init_arena->empty()) {
    arena = *init_arena;
    if (cap_hint > arena.size()) arena.reserve(cap_hint);
  } else {
    arena.reserve(cap_hint);
    arena.emplace_back();
  }

  std::array<std::uint16_t, kMaxOrder> ctx_ring{};
  std::size_t ctx_len = 0;

  std::array<std::uint16_t, kMaxVocab> active_syms{};
  std::array<std::uint32_t, kMaxVocab> active_cnts{};

  std::vector<std::uint16_t> out;
  out.reserve(n_tokens);

  for (std::size_t step = 0; step < n_tokens; ++step) {
    const std::size_t max_k = std::min<std::size_t>(max_order, ctx_len);
    std::array<std::int32_t, kMaxOrder + 1> path_nodes{};
    path_nodes[0] = 0;
    for (std::size_t d = 1; d <= max_k; ++d) {
      const std::int32_t prev = path_nodes[d - 1];
      path_nodes[d] = (prev >= 0) ? arena[prev].find_child(ctx_ring[d - 1]) : -1;
    }

    ExcludeSet excluded;
    int decoded_sym = -1;
    std::size_t matched_k = 0;

    for (int k = static_cast<int>(max_k); k >= 0; --k) {
      const std::int32_t nid = path_nodes[static_cast<std::size_t>(k)];
      if (nid < 0 || arena[nid].counts.empty()) continue;

      std::size_t n_active = 0;
      std::uint32_t act_sum = 0;
      for (const auto& sc : arena[nid].counts) {
        if (!excluded.contains(sc.sym)) {
          active_syms[n_active] = sc.sym;
          active_cnts[n_active] = sc.count;
          ++n_active;
          act_sum += sc.count;
        }
      }
      if (n_active == 0) continue;

      const auto esc = static_cast<std::uint32_t>(n_active);
      const std::uint32_t total = act_sum + esc;
      const std::uint32_t target = dec.decode_target(total);
      if (target < act_sum) {
        std::uint32_t cum = 0;
        for (std::size_t idx = 0; idx < n_active; ++idx) {
          if (cum + active_cnts[idx] > target) {
            dec.consume_interval(cum, cum + active_cnts[idx], total);
            decoded_sym = static_cast<int>(active_syms[idx]);
            matched_k = static_cast<std::size_t>(k);
            break;
          }
          cum += active_cnts[idx];
        }
        break;
      }
      dec.consume_interval(act_sum, total, total);
      for (std::size_t idx = 0; idx < n_active; ++idx) {
        excluded.test_and_set(active_syms[idx]);
      }
    }

    if (decoded_sym < 0) {
      const std::uint32_t rem_count = static_cast<std::uint32_t>(vocab) - excluded.count;
      if (rem_count == 0) {
        throw std::invalid_argument("MARC: PPM-C order -1 zero remaining alphabet");
      }
      const std::uint32_t rank = dec.decode_target(rem_count);
      dec.consume_interval(rank, rank + 1U, rem_count);
      decoded_sym = static_cast<int>(excluded.select_unexcluded(rank, vocab));
      matched_k = 0;
    }

    const auto sym_u16 = static_cast<std::uint16_t>(decoded_sym);
    out.push_back(sym_u16);

    std::int32_t cur_nid = 0;
    for (std::size_t d = 0; d <= max_k && cur_nid >= 0; ++d) {
      if (d >= matched_k) {
        arena[cur_nid].bump(sym_u16);
      }
      if (d < max_k) {
        cur_nid = get_or_create_child(arena, cur_nid, ctx_ring[d], max_trie_nodes);
      }
    }

    if (max_order > 0) {
      const std::size_t shift_lim = std::min<std::size_t>(ctx_len, max_order - 1U);
      for (std::size_t j = shift_lim; j > 0; --j) {
        ctx_ring[j] = ctx_ring[j - 1];
      }
      ctx_ring[0] = sym_u16;
      if (ctx_len < max_order) ++ctx_len;
    }
  }

  return out;
}

// ------------------------- Mode 2 context key for prequential Laplace tables

struct LaplaceKey {
  std::uint8_t len = 0;
  std::array<std::uint16_t, kMaxOrder> syms{};
  friend bool operator==(const LaplaceKey&, const LaplaceKey&) = default;
};

struct LaplaceKeyHash {
  std::size_t operator()(const LaplaceKey& k) const noexcept {
    std::uint64_t h = 14695981039346656037ULL ^ k.len;
    for (std::uint8_t i = 0; i < k.len; ++i) {
      h ^= k.syms[i];
      h *= 1099511628211ULL;
    }
    return static_cast<std::size_t>(h);
  }
};

// ------------------ Mode 4 Structured JSONL & Rewrite-Conservation Transform

std::int64_t scan_json_value_end(std::span<const std::uint8_t> line, std::size_t pos) noexcept {
  const std::size_t n = line.size();
  if (pos >= n) return -1;
  const std::uint8_t b = line[pos];
  if (b == '"') {
    std::size_t i = pos + 1;
    while (i < n) {
      const std::uint8_t c = line[i];
      if (c == '\\') {
        i += 2;
        continue;
      }
      if (c == '"') return static_cast<std::int64_t>(i + 1);
      ++i;
    }
    return -1;
  }
  if (b == '[' || b == '{') {
    const std::uint8_t open_b = b;
    const std::uint8_t close_b = (b == '[') ? ']' : '}';
    int depth = 0;
    bool in_str = false;
    std::size_t i = pos;
    while (i < n) {
      const std::uint8_t c = line[i];
      if (in_str) {
        if (c == '\\') {
          i += 2;
          continue;
        }
        if (c == '"') in_str = false;
      } else {
        if (c == '"') {
          in_str = true;
        } else if (c == open_b) {
          ++depth;
        } else if (c == close_b) {
          --depth;
          if (depth == 0) return static_cast<std::int64_t>(i + 1);
        }
      }
      ++i;
    }
    return -1;
  }
  std::size_t i = pos;
  while (i < n && std::memchr(",}\r\n ", line[i], 5) == nullptr) {
    ++i;
  }
  return (i > pos) ? static_cast<std::int64_t>(i) : -1;
}

struct ParsedRow {
  std::vector<std::string_view> seps;
  std::vector<std::string_view> vals;
};

std::optional<ParsedRow> parse_jsonl_row_spans(std::span<const std::uint8_t> line) {
  const std::size_t n = line.size();
  const auto as_sv = [&](std::size_t a, std::size_t b) {
    return std::string_view(reinterpret_cast<const char*>(line.data() + a), b - a);
  };

  std::size_t i = 0;
  while (i < n && (line[i] == ' ' || line[i] == '\t')) ++i;
  if (i >= n || line[i] != '{') return std::nullopt;
  ++i;

  ParsedRow out;
  std::size_t last_end = 0;

  while (i < n) {
    while (i < n && (line[i] == ' ' || line[i] == '\t')) ++i;
    if (i < n && line[i] == '}') break;
    if (i >= n || line[i] != '"') return std::nullopt;
    const std::int64_t key_end = scan_json_value_end(line, i);
    if (key_end < 0) return std::nullopt;
    i = static_cast<std::size_t>(key_end);
    while (i < n && (line[i] == ' ' || line[i] == '\t')) ++i;
    if (i >= n || line[i] != ':') return std::nullopt;
    ++i;
    while (i < n && (line[i] == ' ' || line[i] == '\t')) ++i;
    const std::size_t val_start = i;
    const std::int64_t val_end_i = scan_json_value_end(line, val_start);
    if (val_end_i < 0) return std::nullopt;
    const auto val_end = static_cast<std::size_t>(val_end_i);
    out.seps.push_back(as_sv(last_end, val_start));
    out.vals.push_back(as_sv(val_start, val_end));
    last_end = val_end;
    i = val_end;
    while (i < n && (line[i] == ' ' || line[i] == '\t')) ++i;
    if (i < n && line[i] == ',') {
      ++i;
    } else if (i < n && line[i] == '}') {
      break;
    } else {
      return std::nullopt;
    }
  }

  if (out.vals.empty()) return std::nullopt;
  out.seps.push_back(as_sv(last_end, n));

  // Verify exact byte conservation.
  std::size_t total_len = out.seps[0].size();
  for (std::size_t c = 0; c < out.vals.size(); ++c) {
    total_len += out.vals[c].size() + out.seps[c + 1].size();
  }
  if (total_len != n) return std::nullopt;
  return out;
}

struct AnchorTable {
  static constexpr std::size_t kCap = 8192;  // > 2x max possible 15 * 232 = 3,480 grams
  static constexpr std::size_t kMaskSlots = kCap - 1;

  struct Slot {
    std::uint32_t gen = 0;
    std::uint64_t lo8 = 0;
    std::uint32_t hi4 = 0;
    std::uint8_t ref_idx = 0;
    std::uint8_t off = 0;
  };

  std::vector<Slot> slots = std::vector<Slot>(kCap);
  std::uint32_t cur_gen = 1;
  bool has_any = false;

  void reset() noexcept {
    has_any = false;
    if (++cur_gen == 0) {
      for (auto& s : slots) s.gen = 0;
      cur_gen = 1;
    }
  }

  static void unpack12(const char* p, std::uint64_t& lo8, std::uint32_t& hi4) noexcept {
    std::memcpy(&lo8, p, 8);
    std::memcpy(&hi4, p + 8, 4);
  }

  static std::size_t hash12(std::uint64_t lo8, std::uint32_t hi4) noexcept {
    std::uint64_t h = lo8 ^ (static_cast<std::uint64_t>(hi4) * 0x9e3779b97f4a7c15ULL);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return static_cast<std::size_t>(h) & kMaskSlots;
  }

  void try_insert(const char* p12, std::uint8_t ref_idx, std::uint8_t off) noexcept {
    std::uint64_t lo8 = 0;
    std::uint32_t hi4 = 0;
    unpack12(p12, lo8, hi4);
    std::size_t idx = hash12(lo8, hi4);
    for (;;) {
      Slot& s = slots[idx];
      if (s.gen != cur_gen) {
        s.gen = cur_gen;
        s.lo8 = lo8;
        s.hi4 = hi4;
        s.ref_idx = ref_idx;
        s.off = off;
        has_any = true;
        return;
      }
      if (s.lo8 == lo8 && s.hi4 == hi4) {
        return;  // Keep first-seen (k, off)
      }
      idx = (idx + 1) & kMaskSlots;
    }
  }

  bool find(const char* p12, std::uint8_t& out_k, std::uint8_t& out_off) const noexcept {
    if (!has_any) return false;
    std::uint64_t lo8 = 0;
    std::uint32_t hi4 = 0;
    unpack12(p12, lo8, hi4);
    std::size_t idx = hash12(lo8, hi4);
    for (;;) {
      const Slot& s = slots[idx];
      if (s.gen != cur_gen) return false;
      if (s.lo8 == lo8 && s.hi4 == hi4) {
        out_k = s.ref_idx;
        out_off = s.off;
        return true;
      }
      idx = (idx + 1) & kMaskSlots;
    }
  }
};

void encode_cell_with_refs(std::string_view val,
                           std::span<const std::string_view> refs,
                           AnchorTable& anchors,
                           std::vector<std::uint8_t>& col_stream,
                           std::vector<std::uint8_t>& copy_params) {
  if (val.size() >= 2) {
    for (std::size_t k = 0; k < refs.size(); ++k) {
      if (val == refs[k]) {
        col_stream.push_back(0x00);
        col_stream.push_back(static_cast<std::uint8_t>(0x80U | k));
        return;
      }
    }
  }

  anchors.reset();
  if (val.size() >= 24) {
    for (std::size_t k = 0; k < refs.size(); ++k) {
      const std::string_view ref = refs[k];
      const std::size_t lim = std::min<std::size_t>(ref.size(), 255U);
      if (lim >= 24) {
        for (std::size_t off = 0; off + 23 < lim; ++off) {
          anchors.try_insert(ref.data() + off,
                             static_cast<std::uint8_t>(k),
                             static_cast<std::uint8_t>(off));
        }
      }
    }
  }

  const std::size_t n = val.size();
  std::size_t i = 0;
  while (i < n) {
    std::uint8_t k = 0;
    std::uint8_t off = 0;
    if (anchors.has_any && i + 24 <= n && anchors.find(val.data() + i, k, off)) {
      const std::string_view ref = refs[k];
      const std::size_t max_ln =
          std::min<std::size_t>({255U, n - i, ref.size() - off});
      std::size_t ln = 12;
      while (ln < max_ln && val[i + ln] == ref[off + ln]) ++ln;
      if (ln >= 24) {
        col_stream.push_back(0x00);
        col_stream.push_back(static_cast<std::uint8_t>(0x10U | k));
        copy_params.push_back(off);
        copy_params.push_back(static_cast<std::uint8_t>(ln));
        i += ln;
        continue;
      }
    }
    const auto b = static_cast<std::uint8_t>(val[i]);
    if (b <= 0x02U) {
      col_stream.push_back(0x00);
      col_stream.push_back(b);
    } else {
      col_stream.push_back(b);
    }
    ++i;
  }
}

std::optional<std::pair<std::vector<std::uint8_t>, std::vector<std::uint8_t>>>
try_pack_structured_jsonl(std::span<const std::uint8_t> raw) {
  if (raw.empty()) return std::nullopt;

  // Match Python `bytes.splitlines(keepends=True)`: splits on \r\n, \n, \r.
  std::vector<std::span<const std::uint8_t>> lines;
  for (std::size_t i = 0; i < raw.size();) {
    std::size_t j = i;
    while (j < raw.size() && raw[j] != '\n' && raw[j] != '\r') ++j;
    if (j < raw.size()) {
      if (raw[j] == '\r' && j + 1 < raw.size() && raw[j + 1] == '\n') {
        j += 2;
      } else {
        j += 1;
      }
    }
    lines.push_back(raw.subspan(i, j - i));
    i = j;
  }
  if (lines.size() < 4) return std::nullopt;

  auto first = parse_jsonl_row_spans(lines[0]);
  if (!first) return std::nullopt;
  const std::size_t n_cols = first->vals.size();
  if (n_cols == 0 || n_cols > 64) return std::nullopt;

  const std::vector<std::string_view> seps = std::move(first->seps);
  std::vector<std::vector<std::string_view>> grid;
  grid.reserve(lines.size());
  grid.push_back(std::move(first->vals));

  std::optional<std::string_view> last_sep_override;
  for (std::size_t idx = 1; idx < lines.size(); ++idx) {
    auto parsed = parse_jsonl_row_spans(lines[idx]);
    if (!parsed || parsed->vals.size() != n_cols) return std::nullopt;
    for (std::size_t c = 0; c < n_cols; ++c) {
      if (parsed->seps[c] != seps[c]) return std::nullopt;
    }
    if (parsed->seps[n_cols] != seps[n_cols]) {
      if (idx == lines.size() - 1) {
        last_sep_override = parsed->seps[n_cols];
      } else {
        return std::nullopt;
      }
    }
    grid.push_back(std::move(parsed->vals));
  }

  for (const auto& s : seps) {
    if (s.size() > 65535U) return std::nullopt;
  }
  if (last_sep_override && last_sep_override->size() > 65535U) return std::nullopt;

  const std::size_t n_rows = grid.size();
  std::vector<std::uint8_t> col_stream;
  col_stream.reserve(raw.size() / 2 + 64);
  std::vector<std::uint8_t> copy_params;

  auto push_unique_ref = [](std::vector<std::string_view>& refs, std::string_view v) {
    if (v.empty() || refs.size() >= 15) return;
    if (std::find(refs.begin(), refs.end(), v) == refs.end()) {
      refs.push_back(v);
    }
  };

  AnchorTable anchors;
  std::vector<std::string_view> refs;
  refs.reserve(15);
  for (std::size_t c = 0; c < n_cols; ++c) {
    for (std::size_t r = 0; r < n_rows; ++r) {
      refs.clear();
      if (r + 1 < n_rows) {
        for (std::size_t prev_c = 0; prev_c < c; ++prev_c) {
          push_unique_ref(refs, grid[r + 1][prev_c]);
        }
      }
      for (std::size_t prev_c = c; prev_c > 0; --prev_c) {
        push_unique_ref(refs, grid[r][prev_c - 1]);
      }
      if (r > 0) {
        push_unique_ref(refs, grid[r - 1][c]);
      }
      encode_cell_with_refs(grid[r][c], refs, anchors, col_stream, copy_params);
      col_stream.push_back(0x01);
    }
    col_stream.push_back(0x02);
  }

  std::vector<std::uint8_t> schema;
  schema.reserve(64 + copy_params.size());
  append_u32_le(schema, static_cast<std::uint32_t>(n_rows));
  schema.push_back(static_cast<std::uint8_t>(n_cols));
  for (const auto& s : seps) {
    append_u16_le(schema, static_cast<std::uint16_t>(s.size()));
    schema.insert(schema.end(),
                  reinterpret_cast<const std::uint8_t*>(s.data()),
                  reinterpret_cast<const std::uint8_t*>(s.data()) + s.size());
  }
  if (last_sep_override) {
    schema.push_back(1);
    append_u16_le(schema, static_cast<std::uint16_t>(last_sep_override->size()));
    schema.insert(schema.end(),
                  reinterpret_cast<const std::uint8_t*>(last_sep_override->data()),
                  reinterpret_cast<const std::uint8_t*>(last_sep_override->data()) +
                      last_sep_override->size());
  } else {
    schema.push_back(0);
  }
  append_u32_le(schema, static_cast<std::uint32_t>(copy_params.size()));
  schema.insert(schema.end(), copy_params.begin(), copy_params.end());

  return std::pair{std::move(schema), std::move(col_stream)};
}

struct ParsedSchema {
  std::uint32_t n_rows = 0;
  std::uint8_t n_cols = 0;
  std::vector<std::span<const std::uint8_t>> seps;
  std::optional<std::span<const std::uint8_t>> last_sep_override;
  std::span<const std::uint8_t> copy_params;
  std::size_t next_offset = 0;
};

ParsedSchema parse_schema_header(std::span<const std::uint8_t> buf,
                                 std::size_t offset,
                                 std::size_t raw_len,
                                 bool allow_odd_cp = false) {
  if (offset + 5 > buf.size()) {
    throw std::invalid_argument("MARC: truncated structured schema header");
  }
  ParsedSchema s;
  s.n_rows = read_u32_le(buf, offset);
  s.n_cols = buf[offset + 4];
  offset += 5;

  if (s.n_rows < 4 || s.n_rows > raw_len) {
    throw std::invalid_argument("MARC: invalid structured row count");
  }
  if (s.n_cols < 1 || s.n_cols > 64) {
    throw std::invalid_argument("MARC: invalid structured column count");
  }

  s.seps.reserve(static_cast<std::size_t>(s.n_cols) + 1U);
  std::uint64_t sep_row_min = 0;
  for (std::size_t i = 0; i <= s.n_cols; ++i) {
    const std::uint16_t slen = read_u16_le(buf, offset);
    offset += 2;
    if (offset + slen > buf.size()) {
      throw std::invalid_argument("MARC: truncated separator bytes in schema");
    }
    s.seps.push_back(buf.subspan(offset, slen));
    if (i < s.n_cols) sep_row_min += slen;
    offset += slen;
  }
  if (sep_row_min == 0 ||
      static_cast<std::uint64_t>(s.n_rows - 1U) * sep_row_min > raw_len ||
      static_cast<std::uint64_t>(s.n_rows) * s.n_cols >
          static_cast<std::uint64_t>(raw_len) + 64ULL) {
    throw std::invalid_argument("MARC: structured schema dimensions exceed raw_len");
  }

  if (offset >= buf.size()) {
    throw std::invalid_argument("MARC: truncated override flag in schema");
  }
  const std::uint8_t has_ov = buf[offset++];
  if (has_ov > 1) {
    throw std::invalid_argument("MARC: invalid has_override flag");
  }
  if (has_ov == 1) {
    const std::uint16_t olen = read_u16_le(buf, offset);
    offset += 2;
    if (offset + olen > buf.size()) {
      throw std::invalid_argument("MARC: truncated override bytes in schema");
    }
    s.last_sep_override = buf.subspan(offset, olen);
    offset += olen;
  }

  const std::uint32_t cp_len = read_u32_le(buf, offset);
  offset += 4;
  const std::size_t max_cp = allow_odd_cp ? (3 * raw_len) : (2 * raw_len);
  if ((!allow_odd_cp && (cp_len & 1U) != 0) || cp_len > max_cp) {
    throw std::invalid_argument("MARC: invalid copy_params length");
  }
  if (offset + cp_len > buf.size()) {
    throw std::invalid_argument("MARC: truncated copy_params bytes");
  }
  s.copy_params = buf.subspan(offset, cp_len);
  s.next_offset = offset + cp_len;
  return s;
}

std::vector<std::uint8_t> unpack_structured_jsonl(
    const ParsedSchema& schema,
    std::span<const std::uint8_t> col_stream,
    std::size_t raw_len) {
  const std::size_t n_rows = schema.n_rows;
  const std::size_t n_cols = schema.n_cols;
  struct CellSpan {
    std::size_t off = 0;
    std::size_t len = 0;
  };
  std::vector<CellSpan> grid(n_rows * n_cols);
  std::vector<std::uint8_t> cell_arena;
  cell_arena.reserve(raw_len);

  auto push_unique_ref = [&](std::vector<CellSpan>& refs, CellSpan v) {
    if (v.len == 0 || refs.size() >= 15) return;
    for (const auto& r : refs) {
      if (r.len == v.len &&
          std::memcmp(cell_arena.data() + r.off, cell_arena.data() + v.off, v.len) == 0) {
        return;
      }
    }
    refs.push_back(v);
  };

  std::size_t idx = 0;
  std::size_t cp_idx = 0;
  const std::size_t n_stream = col_stream.size();
  std::vector<CellSpan> refs;
  refs.reserve(15);

  for (std::size_t c = 0; c < n_cols; ++c) {
    for (std::size_t r = 0; r < n_rows; ++r) {
      refs.clear();
      if (r + 1 < n_rows) {
        for (std::size_t prev_c = 0; prev_c < c; ++prev_c) {
          push_unique_ref(refs, grid[(r + 1) * n_cols + prev_c]);
        }
      }
      for (std::size_t prev_c = c; prev_c > 0; --prev_c) {
        push_unique_ref(refs, grid[r * n_cols + (prev_c - 1)]);
      }
      if (r > 0) {
        push_unique_ref(refs, grid[(r - 1) * n_cols + c]);
      }

      const std::size_t cell_start = cell_arena.size();
      bool terminated = false;
      while (idx < n_stream) {
        const std::uint8_t b = col_stream[idx++];
        if (b == 0x01) {
          terminated = true;
          break;
        }
        if (b == 0x00) {
          if (idx >= n_stream) {
            throw std::invalid_argument("MARC: truncated escape tag in structured stream");
          }
          const std::uint8_t tag = col_stream[idx++];
          if (tag <= 0x02U) {
            if (cell_arena.size() + 1 > raw_len) {
              throw std::invalid_argument("MARC: decoded cell bytes exceed raw_len");
            }
            cell_arena.push_back(tag);
          } else if (tag >= 0x80U && tag <= 0x8FU) {
            const std::size_t ref_idx = tag & 0x0FU;
            if (ref_idx >= refs.size()) {
              throw std::invalid_argument("MARC: full-cell ref index out of bounds");
            }
            const CellSpan ref = refs[ref_idx];
            if (cell_arena.size() + ref.len > raw_len) {
              throw std::invalid_argument("MARC: decoded cell bytes exceed raw_len");
            }
            cell_arena.insert(cell_arena.end(),
                              cell_arena.begin() + static_cast<std::ptrdiff_t>(ref.off),
                              cell_arena.begin() + static_cast<std::ptrdiff_t>(ref.off + ref.len));
          } else if (tag >= 0x10U && tag <= 0x1FU) {
            const std::size_t ref_idx = tag & 0x0FU;
            if (ref_idx >= refs.size()) {
              throw std::invalid_argument("MARC: span-copy ref index out of bounds");
            }
            if (cp_idx + 2 > schema.copy_params.size()) {
              throw std::invalid_argument("MARC: copy_params underflow");
            }
            const std::size_t off = schema.copy_params[cp_idx];
            const std::size_t ln = schema.copy_params[cp_idx + 1];
            cp_idx += 2;
            const CellSpan ref = refs[ref_idx];
            if (ln == 0 || off + ln > ref.len) {
              throw std::invalid_argument("MARC: out-of-bounds span copy");
            }
            if (cell_arena.size() + ln > raw_len) {
              throw std::invalid_argument("MARC: decoded cell bytes exceed raw_len");
            }
            cell_arena.insert(
                cell_arena.end(),
                cell_arena.begin() + static_cast<std::ptrdiff_t>(ref.off + off),
                cell_arena.begin() + static_cast<std::ptrdiff_t>(ref.off + off + ln));
          } else {
            throw std::invalid_argument("MARC: unknown escape tag in structured stream");
          }
        } else {
          if (b == 0x02) {
            throw std::invalid_argument("MARC: unexpected column terminator inside cell");
          }
          if (cell_arena.size() + 1 > raw_len) {
            throw std::invalid_argument("MARC: decoded cell bytes exceed raw_len");
          }
          cell_arena.push_back(b);
        }
      }
      if (!terminated) {
        throw std::invalid_argument("MARC: unterminated cell in structured stream");
      }
      grid[r * n_cols + c] = CellSpan{cell_start, cell_arena.size() - cell_start};
    }
    if (idx >= n_stream || col_stream[idx] != 0x02) {
      throw std::invalid_argument("MARC: missing column terminator in structured stream");
    }
    ++idx;
  }

  if (idx != n_stream) {
    throw std::invalid_argument("MARC: unconsumed trailing bytes in structured stream");
  }
  if (cp_idx != schema.copy_params.size()) {
    throw std::invalid_argument("MARC: unconsumed copy_params bytes");
  }

  std::vector<std::uint8_t> out;
  out.reserve(raw_len);
  for (std::size_t r = 0; r < n_rows; ++r) {
    out.insert(out.end(), schema.seps[0].begin(), schema.seps[0].end());
    for (std::size_t c = 0; c + 1 < n_cols; ++c) {
      const CellSpan sp = grid[r * n_cols + c];
      out.insert(out.end(), cell_arena.begin() + static_cast<std::ptrdiff_t>(sp.off),
                 cell_arena.begin() + static_cast<std::ptrdiff_t>(sp.off + sp.len));
      out.insert(out.end(), schema.seps[c + 1].begin(), schema.seps[c + 1].end());
    }
    const CellSpan sp_last = grid[r * n_cols + (n_cols - 1)];
    out.insert(out.end(),
               cell_arena.begin() + static_cast<std::ptrdiff_t>(sp_last.off),
               cell_arena.begin() + static_cast<std::ptrdiff_t>(sp_last.off + sp_last.len));
    if (r + 1 == n_rows && schema.last_sep_override.has_value()) {
      const auto ov = *schema.last_sep_override;
      out.insert(out.end(), ov.begin(), ov.end());
    } else {
      out.insert(out.end(), schema.seps[n_cols].begin(), schema.seps[n_cols].end());
    }
    if (out.size() > raw_len) {
      throw std::invalid_argument("MARC: reconstructed structured output exceeds raw_len");
    }
  }
  return out;
}

// ------------- High-entropy O(N) pre-screen & Mode 5 Syntax/Subtree Transform

bool should_bypass_incompressible(std::span<const std::uint8_t> raw) noexcept {
  if (raw.size() < 2048) return false;
  std::array<std::uint32_t, 256> hist{};
  for (std::uint8_t b : raw) ++hist[b];
  const double inv_n = 1.0 / static_cast<double>(raw.size());
  double h0 = 0.0;
  for (std::uint32_t c : hist) {
    if (c > 0) {
      const double p = static_cast<double>(c) * inv_n;
      h0 -= p * std::log2(p);
    }
  }
  if (h0 < 7.88) return false;

  // Check first 4 KiB for JSONL structure or candidate math atoms.
  const std::size_t probe_n = std::min<std::size_t>(raw.size(), 4096U);
  const auto probe = raw.subspan(0, probe_n);
  std::size_t nl = 0;
  while (nl < probe_n && probe[nl] != '\n' && probe[nl] != '\r') ++nl;
  if (nl > 2 && parse_jsonl_row_spans(probe.subspan(0, nl)).has_value()) {
    return false;
  }
  std::size_t atom_bytes = 0;
  for (std::size_t i = 0; i < probe_n;) {
    const std::size_t end = match_candidate_atom(probe, i, false);
    if (end > i) {
      atom_bytes += (end - i);
      i = end;
    } else {
      ++i;
    }
  }
  return (atom_bytes * 100U) < probe_n;
}

std::vector<std::string> extract_schema_keys(
    std::span<const std::span<const std::uint8_t>> seps) {
  std::vector<std::string> keys;
  if (seps.empty()) return keys;
  keys.reserve(seps.size() - 1U);
  for (std::size_t idx = 0; idx + 1 < seps.size(); ++idx) {
    const auto s = seps[idx];
    std::size_t end = s.size();
    while (end > 0 && (s[end - 1] == ' ' || s[end - 1] == '\t')) --end;
    if (end == 0 || s[end - 1] != ':') {
      keys.emplace_back();
      continue;
    }
    --end;
    while (end > 0 && (s[end - 1] == ' ' || s[end - 1] == '\t')) --end;
    if (end < 2 || s[end - 1] != '"') {
      keys.emplace_back();
      continue;
    }
    const std::size_t q_close = end - 1;
    std::size_t q_open = q_close;
    bool found = false;
    while (q_open > 0) {
      --q_open;
      if (s[q_open] == '"') {
        found = true;
        break;
      }
      if (s[q_open] == '\\') break;
    }
    if (!found) {
      keys.emplace_back();
    } else {
      keys.emplace_back(reinterpret_cast<const char*>(s.data() + q_open + 1),
                        q_close - q_open - 1);
    }
  }
  return keys;
}

std::vector<std::size_t> syntax_col_order(const std::vector<std::string>& keys) {
  const std::size_t n = keys.size();
  std::vector<std::size_t> order;
  order.reserve(n);
  auto it = std::find(keys.begin(), keys.end(), "lean");
  if (it != keys.end()) {
    const auto c_lean = static_cast<std::size_t>(it - keys.begin());
    for (std::size_t c = 0; c < n; ++c) {
      if (c != c_lean) order.push_back(c);
    }
    order.push_back(c_lean);
  } else {
    for (std::size_t c = 0; c < n; ++c) order.push_back(c);
  }
  return order;
}

void append_utf8_codepoint(std::string& out, std::uint32_t cp) {
  if (cp <= 0x7FU) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFU) {
    out.push_back(static_cast<char>(0xC0U | ((cp >> 6) & 0x1FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else if (cp <= 0xFFFFU) {
    out.push_back(static_cast<char>(0xE0U | ((cp >> 12) & 0x0FU)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  }
}

std::optional<std::string> json_decode_string(std::string_view raw) {
  if (raw.size() < 2 || raw.front() != '"' || raw.back() != '"') return std::nullopt;
  std::string out;
  out.reserve(raw.size() - 2);
  for (std::size_t i = 1; i + 1 < raw.size(); ++i) {
    const char c = raw[i];
    if (c != '\\') {
      out.push_back(c);
      continue;
    }
    if (i + 2 >= raw.size()) return std::nullopt;
    const char esc = raw[++i];
    switch (esc) {
      case '"':
      case '\\':
      case '/':
        out.push_back(esc);
        break;
      case 'b':
        out.push_back('\b');
        break;
      case 'f':
        out.push_back('\f');
        break;
      case 'n':
        out.push_back('\n');
        break;
      case 'r':
        out.push_back('\r');
        break;
      case 't':
        out.push_back('\t');
        break;
      case 'u': {
        if (i + 5 >= raw.size()) return std::nullopt;
        std::uint32_t cp = 0;
        for (int k = 1; k <= 4; ++k) {
          const char hc = raw[i + static_cast<std::size_t>(k)];
          cp <<= 4;
          if (hc >= '0' && hc <= '9') {
            cp |= static_cast<std::uint32_t>(hc - '0');
          } else if (hc >= 'a' && hc <= 'f') {
            cp |= static_cast<std::uint32_t>(hc - 'a' + 10);
          } else if (hc >= 'A' && hc <= 'F') {
            cp |= static_cast<std::uint32_t>(hc - 'A' + 10);
          } else {
            return std::nullopt;
          }
        }
        if (cp >= 0xD800U && cp <= 0xDFFFU) return std::nullopt;
        append_utf8_codepoint(out, cp);
        i += 4;
        break;
      }
      default:
        return std::nullopt;
    }
  }
  return out;
}

std::string json_encode_utf8(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 4);
  out.push_back('"');
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(static_cast<char>(c));
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else if (c < 0x20U) {
      static constexpr char kHex[] = "0123456789abcdef";
      out += "\\u00";
      out.push_back(kHex[(c >> 4) & 0xFU]);
      out.push_back(kHex[c & 0xFU]);
    } else {
      out.push_back(static_cast<char>(c));
    }
  }
  out.push_back('"');
  return out;
}

std::optional<std::vector<std::pair<std::string, std::string>>>
json_decode_string_dict(std::string_view raw) {
  std::size_t i = 0;
  const std::size_t n = raw.size();
  while (i < n && (raw[i] == ' ' || raw[i] == '\t')) ++i;
  if (i >= n || raw[i] != '{') return std::nullopt;
  ++i;
  std::vector<std::pair<std::string, std::string>> items;
  const std::span<const std::uint8_t> sp(
      reinterpret_cast<const std::uint8_t*>(raw.data()), raw.size());
  while (i < n) {
    while (i < n && (raw[i] == ' ' || raw[i] == '\t')) ++i;
    if (i < n && raw[i] == '}') {
      ++i;
      while (i < n && (raw[i] == ' ' || raw[i] == '\t')) ++i;
      return (i == n) ? std::optional{std::move(items)} : std::nullopt;
    }
    if (i >= n || raw[i] != '"') return std::nullopt;
    const std::int64_t kend = scan_json_value_end(sp, i);
    if (kend < 0) return std::nullopt;
    auto k_str = json_decode_string(raw.substr(i, static_cast<std::size_t>(kend) - i));
    if (!k_str) return std::nullopt;
    i = static_cast<std::size_t>(kend);
    while (i < n && (raw[i] == ' ' || raw[i] == '\t')) ++i;
    if (i >= n || raw[i] != ':') return std::nullopt;
    ++i;
    while (i < n && (raw[i] == ' ' || raw[i] == '\t')) ++i;
    if (i >= n || raw[i] != '"') return std::nullopt;
    const std::int64_t vend = scan_json_value_end(sp, i);
    if (vend < 0) return std::nullopt;
    auto v_str = json_decode_string(raw.substr(i, static_cast<std::size_t>(vend) - i));
    if (!v_str) return std::nullopt;
    items.emplace_back(std::move(*k_str), std::move(*v_str));
    i = static_cast<std::size_t>(vend);
    while (i < n && (raw[i] == ' ' || raw[i] == '\t')) ++i;
    if (i < n && raw[i] == ',') {
      ++i;
    } else if (i < n && raw[i] == '}') {
      continue;
    } else {
      return std::nullopt;
    }
  }
  return std::nullopt;
}

void replace_all_inplace(std::string& s, std::string_view from, std::string_view to) {
  if (from.empty()) return;
  std::size_t pos = 0;
  while ((pos = s.find(from, pos)) != std::string::npos) {
    s.replace(pos, from.size(), to);
    pos += to.size();
  }
}

std::string translate_to_lean_expr(
    std::string_view expr_s,
    const std::vector<std::pair<std::string, std::string>>& atom_items_longest) {
  std::string s(expr_s);
  for (const auto& [aname, aexpr] : atom_items_longest) {
    replace_all_inplace(s, aexpr, aname);
  }
  replace_all_inplace(s, "**", "^");

  // Rewrite ([A-Za-z0-9_]+|\([^()]+\))^-([0-9]+) -> 1/<base> or 1/<base>^<exp>
  std::string out;
  out.reserve(s.size() + 8);
  std::size_t i = 0;
  while (i < s.size()) {
    std::size_t base_end = i;
    if (s[i] == '(') {
      std::size_t j = i + 1;
      while (j < s.size() && s[j] != '(' && s[j] != ')') ++j;
      if (j < s.size() && s[j] == ')') base_end = j + 1;
    } else if (is_ident_cont(static_cast<std::uint8_t>(s[i]))) {
      std::size_t j = i + 1;
      while (j < s.size() && is_ident_cont(static_cast<std::uint8_t>(s[j]))) ++j;
      base_end = j;
    }
    if (base_end > i && base_end + 2 < s.size() && s[base_end] == '^' &&
        s[base_end + 1] == '-' && is_digit(static_cast<std::uint8_t>(s[base_end + 2]))) {
      std::size_t d_end = base_end + 3;
      while (d_end < s.size() && is_digit(static_cast<std::uint8_t>(s[d_end]))) ++d_end;
      const std::string_view base(s.data() + i, base_end - i);
      const std::string_view digits(s.data() + base_end + 2, d_end - (base_end + 2));
      out += "1/";
      out += base;
      if (digits != "1") {
        out.push_back('^');
        out += digits;
      }
      i = d_end;
      continue;
    }
    out.push_back(s[i++]);
  }
  return out;
}

std::string canon_poly_expr(std::string_view expr_s) {
  // 1) Distribute \b(\d+)\*\(([A-Za-z_0-9]+)\s*([+-])\s*(\d+)\)
  std::string s;
  s.reserve(expr_s.size() + 8);
  for (std::size_t i = 0; i < expr_s.size();) {
    const bool word_start =
        (i == 0 || !is_ident_cont(static_cast<std::uint8_t>(expr_s[i - 1])));
    if (word_start && is_digit(static_cast<std::uint8_t>(expr_s[i]))) {
      std::size_t d1_end = i + 1;
      while (d1_end < expr_s.size() && is_digit(static_cast<std::uint8_t>(expr_s[d1_end]))) {
        ++d1_end;
      }
      if (d1_end + 2 < expr_s.size() && expr_s[d1_end] == '*' && expr_s[d1_end + 1] == '(') {
        std::size_t v_start = d1_end + 2;
        std::size_t v_end = v_start;
        while (v_end < expr_s.size() &&
               is_ident_cont(static_cast<std::uint8_t>(expr_s[v_end]))) {
          ++v_end;
        }
        std::size_t p = v_end;
        while (p < expr_s.size() && expr_s[p] == ' ') ++p;
        if (v_end > v_start && p < expr_s.size() && (expr_s[p] == '+' || expr_s[p] == '-')) {
          const char op = expr_s[p++];
          while (p < expr_s.size() && expr_s[p] == ' ') ++p;
          std::size_t d2_start = p;
          while (p < expr_s.size() && is_digit(static_cast<std::uint8_t>(expr_s[p]))) ++p;
          if (p > d2_start && p < expr_s.size() && expr_s[p] == ')' &&
              d1_end - i <= 9 && p - d2_start <= 9) {
            const std::uint64_t k1 =
                std::stoull(std::string(expr_s.substr(i, d1_end - i)));
            const std::uint64_t k2 =
                std::stoull(std::string(expr_s.substr(d2_start, p - d2_start)));
            s.push_back('(');
            s.append(expr_s.substr(i, d1_end - i));
            s.push_back('*');
            s.append(expr_s.substr(v_start, v_end - v_start));
            s.push_back(' ');
            s.push_back(op);
            s.push_back(' ');
            s += std::to_string(k1 * k2);
            s.push_back(')');
            i = p + 1;
            continue;
          }
        }
      }
    }
    s.push_back(expr_s[i++]);
  }

  // 2) Sort top-level " + " summands when zero top-level " - " exists.
  std::vector<std::string> parts;
  int depth = 0;
  std::size_t start = 0;
  for (std::size_t i = 0; i < s.size();) {
    if (s[i] == '(') {
      ++depth;
      ++i;
    } else if (s[i] == ')') {
      depth = std::max(0, depth - 1);
      ++i;
    } else if (depth == 0 && i + 3 <= s.size() && s.compare(i, 3, " + ") == 0) {
      parts.push_back(s.substr(start, i - start));
      start = i + 3;
      i += 3;
    } else if (depth == 0 && i + 3 <= s.size() && s.compare(i, 3, " - ") == 0) {
      return s;
    } else {
      ++i;
    }
  }
  parts.push_back(s.substr(start));
  if (parts.size() <= 1) return s;

  auto is_int_tok = [](std::string_view t) {
    if (!t.empty() && t.front() == '-') t.remove_prefix(1);
    if (t.empty()) return false;
    for (char ch : t) {
      if (!is_digit(static_cast<std::uint8_t>(ch))) return false;
    }
    return true;
  };
  std::sort(parts.begin(), parts.end(), [&](const std::string& a, const std::string& b) {
    const bool ia = is_int_tok(a);
    const bool ib = is_int_tok(b);
    if (ia != ib) return ia < ib;
    return a < b;
  });
  std::string joined;
  joined.reserve(s.size());
  for (std::size_t k = 0; k < parts.size(); ++k) {
    if (k > 0) joined += " + ";
    joined += parts[k];
  }
  return joined;
}

std::optional<std::pair<std::string, std::string>> predict_lean_json_cells(
    std::string_view lhs_b,
    std::string_view rhs_b,
    std::string_view tactic_b,
    std::string_view atoms_b) {
  auto lhs = json_decode_string(lhs_b);
  auto rhs = json_decode_string(rhs_b);
  auto tactic = json_decode_string(tactic_b);
  auto atom_items = json_decode_string_dict(atoms_b);
  if (!lhs || !rhs || !tactic || !atom_items) return std::nullopt;

  std::vector<std::string> atom_names;
  atom_names.reserve(atom_items->size());
  for (const auto& [k, _] : *atom_items) atom_names.push_back(k);

  auto atom_longest = *atom_items;
  std::stable_sort(atom_longest.begin(), atom_longest.end(),
                   [](const auto& a, const auto& b) {
                     return a.second.size() > b.second.size();
                   });

  const std::string lhs_p = translate_to_lean_expr(*lhs, atom_longest);
  const std::string rhs_p = translate_to_lean_expr(*rhs, atom_longest);

  auto scan_idents = [&](std::string_view text, std::vector<std::string>& syms) {
    for (std::size_t i = 0; i < text.size();) {
      if (is_alpha_us(static_cast<std::uint8_t>(text[i]))) {
        std::size_t j = i + 1;
        while (j < text.size() && is_ident_cont(static_cast<std::uint8_t>(text[j]))) ++j;
        if (!(j < text.size() && text[j] == '(')) {
          std::string id(text.substr(i, j - i));
          if (std::find(atom_names.begin(), atom_names.end(), id) == atom_names.end() &&
              std::find(syms.begin(), syms.end(), id) == syms.end()) {
            syms.push_back(std::move(id));
          }
        }
        i = j;
      } else {
        ++i;
      }
    }
  };

  std::vector<std::string> free_syms;
  scan_idents(lhs_p, free_syms);
  scan_idents(rhs_p, free_syms);
  for (const auto& [_, aexpr] : *atom_items) scan_idents(aexpr, free_syms);
  std::sort(free_syms.begin(), free_syms.end());

  std::vector<std::string> vars_list = atom_names;
  vars_list.insert(vars_list.end(), free_syms.begin(), free_syms.end());
  if (vars_list.empty()) vars_list.push_back("x");

  std::string vars_str;
  for (std::size_t i = 0; i < vars_list.size(); ++i) {
    if (i > 0) vars_str.push_back(' ');
    vars_str += vars_list[i];
  }

  std::string hyps;
  if (tactic->find("field_simp") != std::string::npos ||
      tactic->find("ring_nf at *") != std::string::npos ||
      tactic->find("div_eq_div_iff") != std::string::npos) {
    std::vector<std::string> dens;
    auto collect_dens = [&](std::string_view expr_s) {
      for (std::size_t i = 0; i < expr_s.size(); ++i) {
        if (expr_s[i] != '/' || i + 1 >= expr_s.size()) continue;
        std::string d;
        if (expr_s[i + 1] == '(') {
          std::size_t j = i + 2;
          while (j < expr_s.size() && expr_s[j] != '(' && expr_s[j] != ')') ++j;
          if (j < expr_s.size() && expr_s[j] == ')') {
            d = std::string(expr_s.substr(i + 2, j - (i + 2)));
          }
        } else if (is_alpha_us(static_cast<std::uint8_t>(expr_s[i + 1]))) {
          std::size_t j = i + 2;
          while (j < expr_s.size() && is_ident_cont(static_cast<std::uint8_t>(expr_s[j]))) {
            ++j;
          }
          if (j + 1 < expr_s.size() && expr_s[j] == '^' &&
              is_digit(static_cast<std::uint8_t>(expr_s[j + 1]))) {
            ++j;
            while (j < expr_s.size() && is_digit(static_cast<std::uint8_t>(expr_s[j]))) ++j;
          }
          d = std::string(expr_s.substr(i + 1, j - (i + 1)));
        }
        if (!d.empty()) {
          bool all_dig = true;
          for (char ch : d) {
            if (!is_digit(static_cast<std::uint8_t>(ch))) all_dig = false;
          }
          if (!all_dig && std::find(dens.begin(), dens.end(), d) == dens.end()) {
            dens.push_back(std::move(d));
          }
        }
      }
    };
    collect_dens(lhs_p);
    collect_dens(rhs_p);
    for (std::size_t k = 0; k < dens.size(); ++k) {
      hyps += " (h" + std::to_string(k + 1) + " : " + dens[k] + " \xe2\x89\xa0 0)";
    }
  }

  const std::string prefix = "example (" + vars_str + " : \xe2\x84\x9d)" + hyps + " : ";
  const std::string suffix = " := by " + *tactic;
  const std::string raw_stmt = prefix + lhs_p + " = " + rhs_p + suffix;
  const std::string canon_stmt =
      prefix + canon_poly_expr(lhs_p) + " = " + canon_poly_expr(rhs_p) + suffix;
  return std::pair{json_encode_utf8(raw_stmt), json_encode_utf8(canon_stmt)};
}

consteval std::array<std::uint64_t, 256> make_gear_table() noexcept {
  std::array<std::uint64_t, 256> tbl{};
  std::uint64_t s = 0x243F6A8885A308D3ULL;
  for (std::size_t i = 0; i < 256U; ++i) {
    s += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    tbl[i] = z ^ (z >> 31);
  }
  return tbl;
}

constexpr std::array<std::uint64_t, 256> kGearTable = make_gear_table();

inline bool is_math_subtree_delim(char c) noexcept {
  return c == ' ' || c == '(' || c == '+' || c == '-' || c == ',' ||
         c == ';' || c == ':' || c == '[';
}

/** Slice a mathematical JSON cell into sub-block content-defined subtrees
    ([28, 192] B) using 64-bit Gear rolling-hash cutpoints snapped locally
    (<= 16 B) to mathematical token delimiters so shifted derivations share
    identical sub-block subtree spans. */
void extract_cdc_subtrees(std::string_view val,
                          std::vector<std::string_view>& out) {
  out.clear();
  if (val.size() < 38U) return;
  if (val.size() <= 96U) {
    out.push_back(val);
    return;
  }
  constexpr std::size_t kMinSub = 38U;
  constexpr std::size_t kMaxSub = 192U;
  constexpr std::uint64_t kSubGearMask = (~0ULL) << 59U;  // ~32 B expected post-min scan
  std::size_t start = 0;
  while (start + kMinSub <= val.size()) {
    const std::size_t rem = val.size() - start;
    if (rem <= 64U) {
      out.push_back(val.substr(start));
      break;
    }
    const std::size_t scan_end = std::min<std::size_t>(val.size(), start + kMaxSub);
    std::uint64_t h = 0;
    const std::size_t warm_beg = (start + kMinSub >= 16U) ? (start + kMinSub - 16U) : start;
    for (std::size_t p = warm_beg; p < start + kMinSub; ++p) {
      h = (h << 1) + kGearTable[static_cast<std::uint8_t>(val[p])];
    }
    std::size_t cut = scan_end;
    for (std::size_t p = start + kMinSub; p < scan_end; ++p) {
      h = (h << 1) + kGearTable[static_cast<std::uint8_t>(val[p])];
      if ((h & kSubGearMask) == 0ULL) {
        cut = p + 1U;
        const std::size_t snap_lim = std::min<std::size_t>(scan_end, cut + 16U);
        for (std::size_t s = cut - 1U; s < snap_lim; ++s) {
          if (is_math_subtree_delim(val[s])) {
            cut = (val[s] == '(' || val[s] == '[') ? s : (s + 1U);
            if (cut < start + kMinSub) cut = p + 1U;
            break;
          }
        }
        break;
      }
    }
    if (cut == scan_end && scan_end < val.size()) {
      const std::size_t back_lim = start + kMinSub;
      for (std::size_t s = scan_end; s > back_lim && scan_end - s <= 24U; --s) {
        if (is_math_subtree_delim(val[s - 1U])) {
          cut = s;
          break;
        }
      }
    }
    out.push_back(val.substr(start, cut - start));
    start = cut;
  }
}

struct LongSubtreeTable {
  static constexpr std::size_t kSets = 4096;
  static constexpr std::size_t kWays = 2;
  static constexpr std::size_t kMaskSets = kSets - 1;
  static constexpr std::size_t kMinMatch = 28;

  struct Slot {
    std::uint32_t gen = 0;
    std::uint64_t lo8 = 0;
    std::uint32_t hi4 = 0;
    std::uint32_t pos = 0;
  };

  std::vector<Slot> slots = std::vector<Slot>(kSets * kWays);
  std::vector<std::uint8_t> hand = std::vector<std::uint8_t>(kSets, 0U);
  std::uint32_t cur_gen = 1;

  void reset() noexcept {
    if (++cur_gen == 0) {
      for (auto& s : slots) s.gen = 0;
      cur_gen = 1;
    }
  }

  void insert_cell(const std::vector<std::uint8_t>& arena,
                   std::size_t cell_off,
                   std::size_t cell_len) noexcept {
    if (cell_len < kMinMatch) return;
    std::uint64_t gear_h = 0;
    for (std::size_t off = 0; off + kMinMatch <= cell_len; ++off) {
      const std::uint8_t b = arena[cell_off + off];
      gear_h = (gear_h << 1) + kGearTable[b];
      // Index all even offsets plus sub-block Gear-hash anchors and AST delimiters
      if ((off & 1U) != 0U && (gear_h & ((~0ULL) << 61U)) != 0ULL &&
          !is_math_subtree_delim(static_cast<char>(b))) {
        continue;
      }
      const char* p = reinterpret_cast<const char*>(arena.data() + cell_off + off);
      std::uint64_t lo8 = 0;
      std::uint32_t hi4 = 0;
      AnchorTable::unpack12(p, lo8, hi4);
      const std::size_t sidx = AnchorTable::hash12(lo8, hi4) & kMaskSets;
      Slot& s0 = slots[sidx * kWays];
      if (s0.gen == cur_gen && s0.lo8 == lo8 && s0.hi4 == hi4) {
        s0.pos = static_cast<std::uint32_t>(cell_off + off);
        continue;
      }
      Slot& s1 = slots[sidx * kWays + 1U];
      if (s1.gen == cur_gen && s1.lo8 == lo8 && s1.hi4 == hi4) {
        s1.pos = static_cast<std::uint32_t>(cell_off + off);
        continue;
      }
      const std::uint8_t way = hand[sidx] & 1U;
      hand[sidx] = static_cast<std::uint8_t>(way ^ 1U);
      slots[sidx * kWays + way] =
          Slot{cur_gen, lo8, hi4, static_cast<std::uint32_t>(cell_off + off)};
    }
  }

  bool find_match(const std::vector<std::uint8_t>& arena,
                  std::size_t committed_len,
                  const char* p,
                  std::size_t rem_len,
                  std::uint16_t& out_back_dist,
                  std::uint8_t& out_ln) const noexcept {
    if (rem_len < kMinMatch || committed_len < kMinMatch) return false;
    std::uint64_t lo8 = 0;
    std::uint32_t hi4 = 0;
    AnchorTable::unpack12(p, lo8, hi4);
    const std::size_t sidx = AnchorTable::hash12(lo8, hi4) & kMaskSets;
    std::size_t best_ln = 0;
    std::size_t best_dist = 0;
    for (std::size_t w = 0; w < kWays; ++w) {
      const Slot& s = slots[sidx * kWays + w];
      if (s.gen != cur_gen || s.lo8 != lo8 || s.hi4 != hi4) continue;
      if (s.pos >= committed_len) continue;
      const std::size_t dist = committed_len - static_cast<std::size_t>(s.pos);
      if (dist == 0 || dist > 65535U) continue;
      const std::size_t max_ln = std::min<std::size_t>({255U, rem_len, dist});
      if (max_ln < kMinMatch || max_ln <= best_ln) continue;
      const char* ref = reinterpret_cast<const char*>(arena.data() + s.pos);
      std::size_t ln = 12;
      while (ln < max_ln && p[ln] == ref[ln]) ++ln;
      if (ln >= kMinMatch && ln > best_ln) {
        best_ln = ln;
        best_dist = dist;
      }
    }
    if (best_ln < kMinMatch) return false;
    out_back_dist = static_cast<std::uint16_t>(best_dist);
    out_ln = static_cast<std::uint8_t>(best_ln);
    return true;
  }
};

std::pair<std::size_t, std::size_t> lcp_lcs_pair(std::string_view val,
                                                 std::string_view pred) noexcept {
  const std::size_t max_p = std::min<std::size_t>({255U, val.size(), pred.size()});
  std::size_t lcp = 0;
  while (lcp < max_p && val[lcp] == pred[lcp]) ++lcp;
  const std::size_t max_s =
      std::min<std::size_t>({255U, val.size() - lcp, pred.size() - lcp});
  std::size_t lcs = 0;
  while (lcs < max_s &&
         val[val.size() - 1U - lcs] == pred[pred.size() - 1U - lcs]) {
    ++lcs;
  }
  return {lcp, lcs};
}

void escape_literal_bytes(std::string_view sv, std::vector<std::uint8_t>& out) {
  for (unsigned char b : sv) {
    if (b <= 0x02U) {
      out.push_back(0x00);
      out.push_back(b);
    } else {
      out.push_back(b);
    }
  }
}

struct SharedSubtreeTable {
  static constexpr std::size_t kSets = 8192;
  static constexpr std::size_t kWays = 4;
  static constexpr std::size_t kMaskSets = kSets - 1;
  static constexpr std::size_t kMinMatch = 38;

  struct Entry {
    bool valid = false;
    std::uint16_t pos = 0;
    std::uint64_t lo8 = 0;
    std::uint32_t hi4 = 0;
  };

  std::vector<Entry> table;
  std::vector<std::uint8_t> hand;
  bool has_any = false;

  void build(std::span<const std::uint8_t> arena) {
    table.assign(kSets * kWays, Entry{});
    hand.assign(kSets, 0U);
    has_any = false;
    const std::size_t lim = std::min<std::size_t>(arena.size(), 65535U);
    if (lim < kMinMatch) return;
    for (std::size_t off = 0; off + kMinMatch <= lim; ++off) {
      const char* p = reinterpret_cast<const char*>(arena.data() + off);
      std::uint64_t lo8 = 0;
      std::uint32_t hi4 = 0;
      AnchorTable::unpack12(p, lo8, hi4);
      const std::size_t sidx = AnchorTable::hash12(lo8, hi4) & kMaskSets;
      bool dup = false;
      for (std::size_t w = 0; w < kWays; ++w) {
        const Entry& e = table[sidx * kWays + w];
        if (e.valid && e.lo8 == lo8 && e.hi4 == hi4) {
          dup = true;
          break;
        }
      }
      if (!dup) {
        const std::uint8_t way = hand[sidx] & (kWays - 1U);
        hand[sidx] = static_cast<std::uint8_t>((way + 1U) & (kWays - 1U));
        table[sidx * kWays + way] =
            Entry{true, static_cast<std::uint16_t>(off), lo8, hi4};
        has_any = true;
      }
    }
  }

  bool find_best(std::span<const std::uint8_t> arena,
                 const char* p,
                 std::size_t rem_len,
                 std::uint16_t& out_off,
                 std::uint8_t& out_ln) const noexcept {
    if (!has_any || rem_len < kMinMatch || arena.size() < kMinMatch) return false;
    std::uint64_t lo8 = 0;
    std::uint32_t hi4 = 0;
    AnchorTable::unpack12(p, lo8, hi4);
    const std::size_t sidx = AnchorTable::hash12(lo8, hi4) & kMaskSets;
    const std::size_t lim = std::min<std::size_t>(arena.size(), 65535U);
    std::size_t best_ln = 0;
    std::uint16_t best_pos = 0;
    for (std::size_t w = 0; w < kWays; ++w) {
      const Entry& e = table[sidx * kWays + w];
      if (!e.valid || e.lo8 != lo8 || e.hi4 != hi4 || e.pos >= lim) continue;
      const std::size_t max_ln =
          std::min<std::size_t>({255U, rem_len, lim - static_cast<std::size_t>(e.pos)});
      if (max_ln < kMinMatch || max_ln <= best_ln) continue;
      const char* ref = reinterpret_cast<const char*>(arena.data() + e.pos);
      std::size_t ln = 12;
      while (ln < max_ln && p[ln] == ref[ln]) ++ln;
      if (ln >= kMinMatch && ln > best_ln) {
        best_ln = ln;
        best_pos = e.pos;
      }
    }
    if (best_ln < kMinMatch) return false;
    out_off = best_pos;
    out_ln = static_cast<std::uint8_t>(best_ln);
    return true;
  }
};

struct SharedDict {
  struct RowTemplate {
    std::string lhs;
    std::string rhs;
    std::string atoms;
  };

  BijectiveMathTokenizer tok;
  std::vector<std::string> cells;  // <= 4096 frequent cross-block cells (u16 index)
  std::unordered_map<std::string_view, std::uint16_t, ByteSpanHash> cell_to_idx;
  std::vector<RowTemplate> templates;  // <= 3072 cross-block (lhs -> rhs, atoms) templates
  std::unordered_map<std::string_view, int, ByteSpanHash> tpl_by_lhs;
  std::vector<std::uint8_t> subtree_arena;  // <= 65,535 bytes
  SharedSubtreeTable subtree_idx;
  std::vector<std::uint8_t> warm_col_sample;  // in-memory only for Block0Seed
  std::vector<PPMTrieNode> base_ppmc_arena;
  std::uint8_t order = 3;
  bool warm_ppmc = false;

  void rebuild_indices(std::size_t stream_max_trie_nodes = 0) {
    cell_to_idx.clear();
    for (std::size_t i = 0; i < cells.size() && i < 65535U; ++i) {
      cell_to_idx.emplace(std::string_view(cells[i]), static_cast<std::uint16_t>(i));
    }
    tpl_by_lhs.clear();
    for (std::size_t i = 0; i < templates.size(); ++i) {
      tpl_by_lhs.emplace(std::string_view(templates[i].lhs), static_cast<int>(i));
    }
    subtree_idx.build(subtree_arena);
    base_ppmc_arena.clear();
    if (!warm_ppmc) return;

    const std::size_t warm_cap =
        (stream_max_trie_nodes > 0)
            ? std::max<std::size_t>(256U, std::min<std::size_t>(24576U, stream_max_trie_nodes / 2U))
            : 24576U;

    if (!warm_col_sample.empty()) {
      const auto toks = tok.encode(warm_col_sample);
      base_ppmc_arena = build_warm_ppmc_arena(toks, order, warm_cap);
      return;
    }

    // Zero-wire-byte deterministic synthesis from already-shared dictionary material!
    std::vector<std::uint8_t> synth;
    synth.reserve(32768U);
    for (const auto& tp : templates) {
      if (synth.size() >= 24576U) break;
      synth.insert(synth.end(), tp.lhs.begin(), tp.lhs.end());
      synth.push_back(0x01U);
      synth.push_back(0x00U);
      synth.push_back(0x80U);
      synth.push_back(0x01U);
      if (!tp.atoms.empty()) {
        synth.insert(synth.end(), tp.atoms.begin(), tp.atoms.end());
        synth.push_back(0x01U);
      }
    }
    for (const auto& cl : cells) {
      if (synth.size() >= 28672U) break;
      synth.insert(synth.end(), cl.begin(), cl.end());
      synth.push_back(0x01U);
    }
    if (synth.size() < 28672U && !subtree_arena.empty()) {
      const std::size_t take = std::min<std::size_t>(subtree_arena.size(), 28672U - synth.size());
      synth.insert(synth.end(), subtree_arena.begin(),
                   subtree_arena.begin() + static_cast<std::ptrdiff_t>(take));
    }
    if (synth.empty()) {
      for (const auto& a : tok.atoms()) {
        synth.insert(synth.end(), a.begin(), a.end());
      }
    }
    if (!synth.empty()) {
      const auto toks = tok.encode(synth);
      base_ppmc_arena = build_warm_ppmc_arena(toks, order, warm_cap);
    }
  }
};

void encode_cell_mode5(std::string_view val,
                       std::span<const std::string_view> refs,
                       const std::unordered_map<std::string_view, std::uint8_t, ByteSpanHash>& col_hist_idx,
                       const std::optional<std::pair<std::string, std::string>>& pred_pair,
                       AnchorTable& anchors,
                       const LongSubtreeTable& long_subtrees,
                       const std::vector<std::uint8_t>& col_arena,
                       const SharedDict* shared,
                       std::vector<std::uint8_t>& col_stream,
                       std::vector<std::uint8_t>& copy_params) {
  // 1) Exact full-cell match in local refs (0 side-channel bytes)
  if (val.size() >= 2) {
    for (std::size_t k = 0; k < refs.size(); ++k) {
      if (val == refs[k]) {
        col_stream.push_back(0x00);
        col_stream.push_back(static_cast<std::uint8_t>(0x80U | k));
        return;
      }
    }
  }

  // 2) Multi-row exact cell history match (1 side-channel byte) or shared cell (2 side-channel bytes)
  if (val.size() >= 3) {
    auto it = col_hist_idx.find(val);
    if (it != col_hist_idx.end()) {
      col_stream.push_back(0x00);
      col_stream.push_back(0x03);
      copy_params.push_back(it->second);
      return;
    }
    if (val.size() >= 10 && shared != nullptr && !shared->cell_to_idx.empty()) {
      auto sit = shared->cell_to_idx.find(val);
      if (sit != shared->cell_to_idx.end()) {
        col_stream.push_back(0x00);
        col_stream.push_back(0x07);
        append_u16_le(copy_params, sit->second);
        return;
      }
    }
  }

  // 3) Cross-grammar LCP+LCS surround patch on predicted Lean statement (2 side-channel bytes)
  if (pred_pair.has_value() && val.size() >= 20) {
    const auto [lcp0, lcs0] = lcp_lcs_pair(val, pred_pair->first);
    const auto [lcp1, lcs1] = lcp_lcs_pair(val, pred_pair->second);
    if (std::max(lcp0 + lcs0, lcp1 + lcs1) >= 24) {
      const bool use1 = (lcp1 + lcs1 > lcp0 + lcs0);
      const std::uint8_t tag = use1 ? 0x05U : 0x04U;
      const std::size_t lcp = use1 ? lcp1 : lcp0;
      const std::size_t lcs = use1 ? lcs1 : lcs0;
      col_stream.push_back(0x00);
      col_stream.push_back(tag);
      copy_params.push_back(static_cast<std::uint8_t>(lcp));
      copy_params.push_back(static_cast<std::uint8_t>(lcs));
      const std::size_t mid_end = val.size() - lcs;
      escape_literal_bytes(val.substr(lcp, mid_end - lcp), col_stream);
      return;
    }
  }

  // 4) Local subtree refs (0x10|k) + long-distance 64 KiB columnar/shared subtree refs + literals
  anchors.reset();
  if (val.size() >= 24) {
    for (std::size_t k = 0; k < refs.size(); ++k) {
      const std::string_view ref = refs[k];
      const std::size_t lim = std::min<std::size_t>(ref.size(), 255U);
      if (lim >= 24) {
        for (std::size_t off = 0; off + 23 < lim; ++off) {
          anchors.try_insert(ref.data() + off,
                             static_cast<std::uint8_t>(k),
                             static_cast<std::uint8_t>(off));
        }
      }
    }
  }

  const std::size_t committed_len = col_arena.size();
  const std::size_t n = val.size();
  std::size_t i = 0;
  while (i < n) {
    std::uint8_t k = 0;
    std::uint8_t off = 0;
    if (anchors.has_any && i + 24 <= n && anchors.find(val.data() + i, k, off)) {
      const std::string_view ref = refs[k];
      const std::size_t max_ln =
          std::min<std::size_t>({255U, n - i, ref.size() - off});
      std::size_t ln = 12;
      while (ln < max_ln && val[i + ln] == ref[off + ln]) ++ln;
      if (ln >= 24) {
        col_stream.push_back(0x00);
        col_stream.push_back(static_cast<std::uint8_t>(0x10U | k));
        copy_params.push_back(off);
        copy_params.push_back(static_cast<std::uint8_t>(ln));
        i += ln;
        continue;
      }
    }

    std::uint16_t back_dist = 0;
    std::uint8_t long_ln = 0;
    const bool has_local_long =
        (i + LongSubtreeTable::kMinMatch <= n &&
         long_subtrees.find_match(col_arena, committed_len, val.data() + i, n - i,
                                  back_dist, long_ln));

    std::uint16_t shared_off = 0;
    std::uint8_t shared_ln = 0;
    const bool has_shared_long =
        (shared != nullptr && i + SharedSubtreeTable::kMinMatch <= n &&
         shared->subtree_idx.find_best(shared->subtree_arena, val.data() + i, n - i,
                                       shared_off, shared_ln));

    if (has_local_long && (!has_shared_long || long_ln >= shared_ln)) {
      col_stream.push_back(0x00);
      col_stream.push_back(0x06);
      append_u16_le(copy_params, back_dist);
      copy_params.push_back(long_ln);
      i += long_ln;
      continue;
    }
    if (has_shared_long) {
      col_stream.push_back(0x00);
      col_stream.push_back(0x08);
      append_u16_le(copy_params, shared_off);
      copy_params.push_back(shared_ln);
      i += shared_ln;
      continue;
    }

    const auto b = static_cast<std::uint8_t>(val[i]);
    if (b <= 0x02U) {
      col_stream.push_back(0x00);
      col_stream.push_back(b);
    } else {
      col_stream.push_back(b);
    }
    ++i;
  }
}

std::optional<std::pair<std::vector<std::uint8_t>, std::vector<std::uint8_t>>>
try_pack_syntax_jsonl(std::span<const std::uint8_t> raw,
                      const SharedDict* shared = nullptr) {
  if (raw.empty()) return std::nullopt;

  std::vector<std::span<const std::uint8_t>> lines;
  for (std::size_t i = 0; i < raw.size();) {
    std::size_t j = i;
    while (j < raw.size() && raw[j] != '\n' && raw[j] != '\r') ++j;
    if (j < raw.size()) {
      if (raw[j] == '\r' && j + 1 < raw.size() && raw[j + 1] == '\n') {
        j += 2;
      } else {
        j += 1;
      }
    }
    lines.push_back(raw.subspan(i, j - i));
    i = j;
  }
  if (lines.size() < 4) return std::nullopt;

  auto first = parse_jsonl_row_spans(lines[0]);
  if (!first) return std::nullopt;
  const std::size_t n_cols = first->vals.size();
  if (n_cols == 0 || n_cols > 64) return std::nullopt;

  const std::vector<std::string_view> seps = std::move(first->seps);
  std::vector<std::vector<std::string_view>> grid;
  grid.reserve(lines.size());
  grid.push_back(std::move(first->vals));

  std::optional<std::string_view> last_sep_override;
  for (std::size_t idx = 1; idx < lines.size(); ++idx) {
    auto parsed = parse_jsonl_row_spans(lines[idx]);
    if (!parsed || parsed->vals.size() != n_cols) return std::nullopt;
    for (std::size_t c = 0; c < n_cols; ++c) {
      if (parsed->seps[c] != seps[c]) return std::nullopt;
    }
    if (parsed->seps[n_cols] != seps[n_cols]) {
      if (idx == lines.size() - 1) {
        last_sep_override = parsed->seps[n_cols];
      } else {
        return std::nullopt;
      }
    }
    grid.push_back(std::move(parsed->vals));
  }

  for (const auto& s : seps) {
    if (s.size() > 65535U) return std::nullopt;
  }
  if (last_sep_override && last_sep_override->size() > 65535U) return std::nullopt;

  std::vector<std::span<const std::uint8_t>> sep_spans;
  sep_spans.reserve(seps.size());
  for (const auto& s : seps) {
    sep_spans.emplace_back(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
  }
  const auto keys = extract_schema_keys(sep_spans);
  const auto col_order = syntax_col_order(keys);

  auto find_key = [&](std::string_view name) -> int {
    auto it = std::find(keys.begin(), keys.end(), name);
    return (it != keys.end()) ? static_cast<int>(it - keys.begin()) : -1;
  };
  const int idx_lhs_raw = find_key("lhs");
  const int idx_rhs = find_key("rhs");
  const int idx_lean = find_key("lean");
  const int idx_tactic = find_key("tactic");
  const int idx_atoms = find_key("atoms");
  const bool has_lean_proj =
      (idx_lhs_raw >= 0 && idx_rhs >= 0 && idx_lean >= 0 && idx_tactic >= 0 && idx_atoms >= 0);
  const std::size_t idx_lhs =
      (idx_lhs_raw >= 0) ? static_cast<std::size_t>(idx_lhs_raw) : (n_cols > 1 ? 1U : 0U);

  const std::size_t n_rows = grid.size();
  std::vector<std::uint8_t> col_stream;
  col_stream.reserve(raw.size() / 2 + 64);
  std::vector<std::uint8_t> copy_params;

  std::vector<std::size_t> decoded_cols;
  decoded_cols.reserve(n_cols);
  std::vector<int> matched_row_by_r(n_rows, -1);
  std::vector<int> shared_tpl_by_r(n_rows, -1);

  AnchorTable anchors;
  LongSubtreeTable long_subtrees;
  std::vector<std::uint8_t> col_arena;
  std::vector<std::string_view> refs;
  refs.reserve(15);

  auto push_unique_ref = [](std::vector<std::string_view>& rs, std::string_view v) {
    if (v.empty() || rs.size() >= 15) return;
    if (std::find(rs.begin(), rs.end(), v) == rs.end()) rs.push_back(v);
  };

  for (const std::size_t c : col_order) {
    std::unordered_map<std::string_view, std::uint8_t, ByteSpanHash> col_hist_idx;
    std::unordered_map<std::string_view, int, ByteSpanHash> seen_row_for_cell;
    col_arena.clear();
    col_arena.reserve(raw.size() / std::max<std::size_t>(n_cols, 1U));
    long_subtrees.reset();

    for (std::size_t r = 0; r < n_rows; ++r) {
      std::optional<std::pair<std::string, std::string>> pred_pair;
      if (has_lean_proj && static_cast<int>(c) == idx_lean) {
        pred_pair = predict_lean_json_cells(
            grid[r][static_cast<std::size_t>(idx_lhs_raw)],
            grid[r][static_cast<std::size_t>(idx_rhs)],
            grid[r][static_cast<std::size_t>(idx_tactic)],
            grid[r][static_cast<std::size_t>(idx_atoms)]);
      }

      refs.clear();
      if (pred_pair.has_value()) {
        push_unique_ref(refs, pred_pair->first);
        push_unique_ref(refs, pred_pair->second);
      }
      if (matched_row_by_r[r] >= 0) {
        push_unique_ref(refs, grid[static_cast<std::size_t>(matched_row_by_r[r])][c]);
      } else if (shared != nullptr && shared_tpl_by_r[r] >= 0) {
        const auto& tp = shared->templates[static_cast<std::size_t>(shared_tpl_by_r[r])];
        if (static_cast<int>(c) == idx_rhs) push_unique_ref(refs, tp.rhs);
        else if (static_cast<int>(c) == idx_atoms) push_unique_ref(refs, tp.atoms);
      }
      if (r + 1 < n_rows) {
        for (const std::size_t prev_c : decoded_cols) {
          push_unique_ref(refs, grid[r + 1][prev_c]);
        }
      }
      for (auto it = decoded_cols.rbegin(); it != decoded_cols.rend(); ++it) {
        push_unique_ref(refs, grid[r][*it]);
      }
      if (r > 0) {
        push_unique_ref(refs, grid[r - 1][c]);
      }

      const std::string_view val = grid[r][c];
      encode_cell_mode5(val, refs, col_hist_idx, pred_pair, anchors,
                        long_subtrees, col_arena, shared, col_stream, copy_params);
      col_stream.push_back(0x01);

      const std::size_t cell_off = col_arena.size();
      col_arena.insert(col_arena.end(),
                       reinterpret_cast<const std::uint8_t*>(val.data()),
                       reinterpret_cast<const std::uint8_t*>(val.data()) + val.size());
      long_subtrees.insert_cell(col_arena, cell_off, val.size());

      if (!val.empty() && col_hist_idx.size() < 255U) {
        col_hist_idx.try_emplace(val, static_cast<std::uint8_t>(col_hist_idx.size()));
      }
      if (c == idx_lhs) {
        auto [it, inserted] = seen_row_for_cell.try_emplace(val, static_cast<int>(r));
        if (!inserted) {
          matched_row_by_r[r] = it->second;
          it->second = static_cast<int>(r);
        } else if (shared != nullptr && !shared->tpl_by_lhs.empty()) {
          auto tit = shared->tpl_by_lhs.find(val);
          if (tit != shared->tpl_by_lhs.end()) {
            shared_tpl_by_r[r] = tit->second;
          }
        }
      }
    }
    col_stream.push_back(0x02);
    decoded_cols.push_back(c);
  }

  std::vector<std::uint8_t> schema;
  schema.reserve(64 + copy_params.size());
  append_u32_le(schema, static_cast<std::uint32_t>(n_rows));
  schema.push_back(static_cast<std::uint8_t>(n_cols));
  for (const auto& s : seps) {
    append_u16_le(schema, static_cast<std::uint16_t>(s.size()));
    schema.insert(schema.end(),
                  reinterpret_cast<const std::uint8_t*>(s.data()),
                  reinterpret_cast<const std::uint8_t*>(s.data()) + s.size());
  }
  if (last_sep_override) {
    schema.push_back(1);
    append_u16_le(schema, static_cast<std::uint16_t>(last_sep_override->size()));
    schema.insert(schema.end(),
                  reinterpret_cast<const std::uint8_t*>(last_sep_override->data()),
                  reinterpret_cast<const std::uint8_t*>(last_sep_override->data()) +
                      last_sep_override->size());
  } else {
    schema.push_back(0);
  }
  append_u32_le(schema, static_cast<std::uint32_t>(copy_params.size()));
  schema.insert(schema.end(), copy_params.begin(), copy_params.end());
  return std::pair{std::move(schema), std::move(col_stream)};
}

std::vector<std::uint8_t> unpack_syntax_jsonl(
    const ParsedSchema& schema,
    std::span<const std::uint8_t> col_stream,
    std::size_t raw_len,
    const SharedDict* shared = nullptr) {
  const std::size_t n_rows = schema.n_rows;
  const std::size_t n_cols = schema.n_cols;
  const auto keys = extract_schema_keys(schema.seps);
  const auto col_order = syntax_col_order(keys);

  auto find_key = [&](std::string_view name) -> int {
    auto it = std::find(keys.begin(), keys.end(), name);
    return (it != keys.end()) ? static_cast<int>(it - keys.begin()) : -1;
  };
  const int idx_lhs_raw = find_key("lhs");
  const int idx_rhs = find_key("rhs");
  const int idx_lean = find_key("lean");
  const int idx_tactic = find_key("tactic");
  const int idx_atoms = find_key("atoms");
  const bool has_lean_proj =
      (idx_lhs_raw >= 0 && idx_rhs >= 0 && idx_lean >= 0 && idx_tactic >= 0 && idx_atoms >= 0);
  const std::size_t idx_lhs =
      (idx_lhs_raw >= 0) ? static_cast<std::size_t>(idx_lhs_raw) : (n_cols > 1 ? 1U : 0U);

  std::vector<std::string> grid(n_rows * n_cols);
  std::vector<std::size_t> decoded_cols;
  decoded_cols.reserve(n_cols);
  std::vector<int> matched_row_by_r(n_rows, -1);
  std::vector<int> shared_tpl_by_r(n_rows, -1);

  std::size_t idx = 0;
  std::size_t cp_idx = 0;
  const std::size_t n_stream = col_stream.size();
  std::size_t total_cell_bytes = 0;

  auto push_unique_ref = [](std::vector<std::string_view>& rs, std::string_view v) {
    if (v.empty() || rs.size() >= 15) return;
    if (std::find(rs.begin(), rs.end(), v) == rs.end()) rs.push_back(v);
  };

  std::vector<std::string_view> refs;
  refs.reserve(15);
  std::vector<std::uint8_t> col_arena;

  for (const std::size_t c : col_order) {
    std::vector<std::string_view> col_hist;
    col_hist.reserve(255);
    std::unordered_map<std::string_view, bool, ByteSpanHash> col_hist_set;
    std::unordered_map<std::string_view, int, ByteSpanHash> seen_row_for_cell;
    col_arena.clear();
    col_arena.reserve(raw_len / std::max<std::size_t>(n_cols, 1U));

    for (std::size_t r = 0; r < n_rows; ++r) {
      std::optional<std::pair<std::string, std::string>> pred_pair;
      if (has_lean_proj && static_cast<int>(c) == idx_lean) {
        pred_pair = predict_lean_json_cells(
            grid[r * n_cols + static_cast<std::size_t>(idx_lhs_raw)],
            grid[r * n_cols + static_cast<std::size_t>(idx_rhs)],
            grid[r * n_cols + static_cast<std::size_t>(idx_tactic)],
            grid[r * n_cols + static_cast<std::size_t>(idx_atoms)]);
      }

      refs.clear();
      if (pred_pair.has_value()) {
        push_unique_ref(refs, pred_pair->first);
        push_unique_ref(refs, pred_pair->second);
      }
      if (matched_row_by_r[r] >= 0) {
        push_unique_ref(refs, grid[static_cast<std::size_t>(matched_row_by_r[r]) * n_cols + c]);
      } else if (shared != nullptr && shared_tpl_by_r[r] >= 0) {
        const auto& tp = shared->templates[static_cast<std::size_t>(shared_tpl_by_r[r])];
        if (static_cast<int>(c) == idx_rhs) push_unique_ref(refs, tp.rhs);
        else if (static_cast<int>(c) == idx_atoms) push_unique_ref(refs, tp.atoms);
      }
      if (r + 1 < n_rows) {
        for (const std::size_t prev_c : decoded_cols) {
          push_unique_ref(refs, grid[(r + 1) * n_cols + prev_c]);
        }
      }
      for (auto it = decoded_cols.rbegin(); it != decoded_cols.rend(); ++it) {
        push_unique_ref(refs, grid[r * n_cols + (*it)]);
      }
      if (r > 0) {
        push_unique_ref(refs, grid[(r - 1) * n_cols + c]);
      }

      std::string cell;
      bool terminated = false;
      std::optional<std::tuple<std::string_view, std::size_t, std::size_t>> surround;
      const std::size_t committed_len = col_arena.size();

      while (idx < n_stream) {
        const std::uint8_t b = col_stream[idx++];
        if (b == 0x01) {
          terminated = true;
          break;
        }
        if (b == 0x00) {
          if (idx >= n_stream) {
            throw std::invalid_argument("MARC: truncated escape tag in Mode 5 stream");
          }
          const std::uint8_t tag = col_stream[idx++];
          if (tag <= 0x02U) {
            cell.push_back(static_cast<char>(tag));
          } else if (tag == 0x03U) {
            if (cp_idx >= schema.copy_params.size()) {
              throw std::invalid_argument("MARC: copy_params underflow on Mode 5 history ref");
            }
            const std::uint8_t h_idx = schema.copy_params[cp_idx++];
            if (h_idx >= col_hist.size()) {
              throw std::invalid_argument("MARC: Mode 5 history ref out of bounds");
            }
            cell.append(col_hist[h_idx]);
          } else if (tag == 0x04U || tag == 0x05U) {
            if (!pred_pair.has_value() || !cell.empty() || surround.has_value()) {
              throw std::invalid_argument("MARC: invalid Mode 5 surround patch placement");
            }
            if (cp_idx + 2 > schema.copy_params.size()) {
              throw std::invalid_argument("MARC: copy_params underflow on Mode 5 surround patch");
            }
            const std::size_t lcp = schema.copy_params[cp_idx];
            const std::size_t lcs = schema.copy_params[cp_idx + 1];
            cp_idx += 2;
            const std::string_view pred_b =
                (tag == 0x04U) ? std::string_view(pred_pair->first)
                               : std::string_view(pred_pair->second);
            if (lcp + lcs > pred_b.size()) {
              throw std::invalid_argument("MARC: Mode 5 surround (lcp + lcs) exceeds predictor");
            }
            surround.emplace(pred_b, lcp, lcs);
          } else if (tag == 0x06U) {
            if (cp_idx + 3 > schema.copy_params.size()) {
              throw std::invalid_argument("MARC: copy_params underflow on Mode 5 long subtree");
            }
            const std::size_t back_dist = read_u16_le(schema.copy_params, cp_idx);
            const std::size_t ln = schema.copy_params[cp_idx + 2];
            cp_idx += 3;
            if (ln == 0 || back_dist == 0 || back_dist > committed_len || back_dist < ln) {
              throw std::invalid_argument("MARC: out-of-bounds Mode 5 long subtree copy");
            }
            const std::size_t src_off = committed_len - back_dist;
            cell.append(reinterpret_cast<const char*>(col_arena.data() + src_off), ln);
          } else if (tag == 0x07U) {
            if (shared == nullptr) {
              throw std::invalid_argument("MARC: Mode 5 shared-cell ref without shared dictionary");
            }
            if (cp_idx + 2 > schema.copy_params.size()) {
              throw std::invalid_argument("MARC: copy_params underflow on Mode 5 shared-cell ref");
            }
            const std::uint16_t s_idx = read_u16_le(schema.copy_params, cp_idx);
            cp_idx += 2;
            if (s_idx >= shared->cells.size()) {
              throw std::invalid_argument("MARC: Mode 5 shared-cell ref out of bounds");
            }
            cell.append(shared->cells[s_idx]);
          } else if (tag == 0x08U) {
            if (shared == nullptr) {
              throw std::invalid_argument("MARC: Mode 5 shared-subtree ref without shared dictionary");
            }
            if (cp_idx + 3 > schema.copy_params.size()) {
              throw std::invalid_argument("MARC: copy_params underflow on Mode 5 shared-subtree ref");
            }
            const std::size_t s_off = read_u16_le(schema.copy_params, cp_idx);
            const std::size_t ln = schema.copy_params[cp_idx + 2];
            cp_idx += 3;
            if (ln == 0 || s_off + ln > shared->subtree_arena.size()) {
              throw std::invalid_argument("MARC: out-of-bounds Mode 5 shared-subtree copy");
            }
            cell.append(reinterpret_cast<const char*>(shared->subtree_arena.data() + s_off), ln);
          } else if (tag >= 0x80U && tag <= 0x8FU) {
            const std::size_t ref_idx = tag & 0x0FU;
            if (ref_idx >= refs.size()) {
              throw std::invalid_argument("MARC: Mode 5 full-cell ref out of bounds");
            }
            cell.append(refs[ref_idx]);
          } else if (tag >= 0x10U && tag <= 0x1FU) {
            const std::size_t ref_idx = tag & 0x0FU;
            if (ref_idx >= refs.size()) {
              throw std::invalid_argument("MARC: Mode 5 span-copy ref out of bounds");
            }
            if (cp_idx + 2 > schema.copy_params.size()) {
              throw std::invalid_argument("MARC: copy_params underflow on Mode 5 span copy");
            }
            const std::size_t off = schema.copy_params[cp_idx];
            const std::size_t ln = schema.copy_params[cp_idx + 1];
            cp_idx += 2;
            const std::string_view ref = refs[ref_idx];
            if (ln == 0 || off + ln > ref.size()) {
              throw std::invalid_argument("MARC: out-of-bounds Mode 5 span copy");
            }
            cell.append(ref.substr(off, ln));
          } else {
            throw std::invalid_argument("MARC: unknown Mode 5 escape tag");
          }
        } else {
          if (b == 0x02U) {
            throw std::invalid_argument("MARC: unexpected column terminator inside Mode 5 cell");
          }
          cell.push_back(static_cast<char>(b));
        }
        if (total_cell_bytes + cell.size() > raw_len) {
          throw std::invalid_argument("MARC: decoded Mode 5 cell bytes exceed raw_len");
        }
      }

      if (!terminated) {
        throw std::invalid_argument("MARC: unterminated Mode 5 cell");
      }

      std::string final_val;
      if (surround.has_value()) {
        const auto [pred_b, lcp, lcs] = *surround;
        final_val.reserve(lcp + cell.size() + lcs);
        final_val.append(pred_b.substr(0, lcp));
        final_val.append(cell);
        if (lcs > 0) final_val.append(pred_b.substr(pred_b.size() - lcs));
      } else {
        final_val = std::move(cell);
      }

      if (total_cell_bytes + final_val.size() > raw_len) {
        throw std::invalid_argument("MARC: decoded Mode 5 cell exceeds raw_len");
      }
      total_cell_bytes += final_val.size();
      col_arena.insert(col_arena.end(),
                       reinterpret_cast<const std::uint8_t*>(final_val.data()),
                       reinterpret_cast<const std::uint8_t*>(final_val.data()) + final_val.size());

      std::string& slot = grid[r * n_cols + c];
      slot = std::move(final_val);
      const std::string_view sv(slot);
      if (!sv.empty() && col_hist.size() < 255U && col_hist_set.emplace(sv, true).second) {
        col_hist.push_back(sv);
      }
      if (c == idx_lhs) {
        auto [it, inserted] = seen_row_for_cell.try_emplace(sv, static_cast<int>(r));
        if (!inserted) {
          matched_row_by_r[r] = it->second;
          it->second = static_cast<int>(r);
        } else if (shared != nullptr && !shared->tpl_by_lhs.empty()) {
          auto tit = shared->tpl_by_lhs.find(sv);
          if (tit != shared->tpl_by_lhs.end()) {
            shared_tpl_by_r[r] = tit->second;
          }
        }
      }
    }

    if (idx >= n_stream || col_stream[idx] != 0x02U) {
      throw std::invalid_argument("MARC: missing column terminator in Mode 5 stream");
    }
    ++idx;
    decoded_cols.push_back(c);
  }

  if (idx != n_stream) {
    throw std::invalid_argument("MARC: unconsumed trailing bytes in Mode 5 stream");
  }
  if (cp_idx != schema.copy_params.size()) {
    throw std::invalid_argument("MARC: unconsumed copy_params bytes in Mode 5 stream");
  }

  std::vector<std::uint8_t> out;
  out.reserve(raw_len);
  for (std::size_t r = 0; r < n_rows; ++r) {
    out.insert(out.end(), schema.seps[0].begin(), schema.seps[0].end());
    for (std::size_t c = 0; c + 1 < n_cols; ++c) {
      const std::string& cell_s = grid[r * n_cols + c];
      out.insert(out.end(),
                 reinterpret_cast<const std::uint8_t*>(cell_s.data()),
                 reinterpret_cast<const std::uint8_t*>(cell_s.data()) + cell_s.size());
      out.insert(out.end(), schema.seps[c + 1].begin(), schema.seps[c + 1].end());
    }
    const std::string& last_s = grid[r * n_cols + (n_cols - 1)];
    out.insert(out.end(),
               reinterpret_cast<const std::uint8_t*>(last_s.data()),
               reinterpret_cast<const std::uint8_t*>(last_s.data()) + last_s.size());
    if (r + 1 == n_rows && schema.last_sep_override.has_value()) {
      const auto ov = *schema.last_sep_override;
      out.insert(out.end(), ov.begin(), ov.end());
    } else {
      out.insert(out.end(), schema.seps[n_cols].begin(), schema.seps[n_cols].end());
    }
    if (out.size() > raw_len) {
      throw std::invalid_argument("MARC: reconstructed Mode 5 output exceeds raw_len");
    }
  }
  return out;
}

}  // namespace

// ------------------------------------------------------ Arithmetic Coder Impl

void IntArithEncoder::encode_symbol(std::uint32_t cum_lo,
                                    std::uint32_t cum_hi,
                                    std::uint32_t total) {
  if (!(cum_lo < cum_hi && cum_hi <= total && total < kQuarter)) {
    throw std::invalid_argument("MARC: invalid arithmetic encoder interval");
  }
  const std::uint64_t rng = high_ - low_ + 1ULL;
  high_ = low_ + (rng * cum_hi) / total - 1ULL;
  low_ = low_ + (rng * cum_lo) / total;
  for (;;) {
    if (high_ < kHalf) {
      emit(0);
    } else if (low_ >= kHalf) {
      emit(1);
      low_ -= kHalf;
      high_ -= kHalf;
    } else if (low_ >= kQuarter && high_ < kThreeQuarter) {
      ++pending_;
      low_ -= kQuarter;
      high_ -= kQuarter;
    } else {
      break;
    }
    low_ = (low_ << 1) & kMask;
    high_ = ((high_ << 1) | 1ULL) & kMask;
  }
}

std::vector<std::uint8_t> IntArithEncoder::finish() {
  ++pending_;
  emit(low_ < kQuarter ? 0 : 1);
  return bw_.finish();
}

IntArithDecoder::IntArithDecoder(std::span<const std::uint8_t> data) : br_(data) {
  for (std::uint32_t i = 0; i < kPrecision; ++i) {
    value_ = (value_ << 1) | static_cast<std::uint64_t>(br_.read_bit());
  }
}

std::uint32_t IntArithDecoder::decode_target(std::uint32_t total) const {
  if (total == 0 || total >= kQuarter) {
    throw std::invalid_argument("MARC: invalid arithmetic decoder total");
  }
  const std::uint64_t rng = high_ - low_ + 1ULL;
  return static_cast<std::uint32_t>(((value_ - low_ + 1ULL) * total - 1ULL) / rng);
}

void IntArithDecoder::consume_interval(std::uint32_t cum_lo,
                                       std::uint32_t cum_hi,
                                       std::uint32_t total) {
  const std::uint64_t rng = high_ - low_ + 1ULL;
  high_ = low_ + (rng * cum_hi) / total - 1ULL;
  low_ = low_ + (rng * cum_lo) / total;
  for (;;) {
    if (high_ < kHalf) {
      // E1
    } else if (low_ >= kHalf) {
      value_ -= kHalf;
      low_ -= kHalf;
      high_ -= kHalf;
    } else if (low_ >= kQuarter && high_ < kThreeQuarter) {
      value_ -= kQuarter;
      low_ -= kQuarter;
      high_ -= kQuarter;
    } else {
      break;
    }
    low_ = (low_ << 1) & kMask;
    high_ = ((high_ << 1) | 1ULL) & kMask;
    value_ = ((value_ << 1) | static_cast<std::uint64_t>(br_.read_bit())) & kMask;
  }
}

std::uint16_t IntArithDecoder::decode_symbol(std::span<const std::uint32_t> cum_freqs) {
  if (cum_freqs.size() < 2) {
    throw std::invalid_argument("MARC: empty cumulative frequency table");
  }
  const std::uint32_t total = cum_freqs.back();
  const std::uint32_t target = decode_target(total);
  std::size_t lo = 0;
  std::size_t hi = cum_freqs.size() - 2;
  while (lo < hi) {
    const std::size_t mid = (lo + hi + 1) / 2;
    if (cum_freqs[mid] <= target) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  consume_interval(cum_freqs[lo], cum_freqs[lo + 1], total);
  return static_cast<std::uint16_t>(lo);
}

// ------------------------------------------------- BijectiveMathTokenizer Impl

BijectiveMathTokenizer::BijectiveMathTokenizer(
    std::vector<std::vector<std::uint8_t>> atoms)
    : atoms_(std::move(atoms)) {
  if (atoms_.size() > kMaxDictAtoms) {
    throw std::invalid_argument("MARC: atom dictionary exceeds maximum size");
  }
  for (const auto& a : atoms_) {
    if (a.size() < 2 || a.size() > 64) {
      throw std::invalid_argument("MARC: atom length outside [2, 64]");
    }
  }
  vocab_size_ = static_cast<std::uint16_t>(256U + atoms_.size());
  for (std::size_t idx = 0; idx < atoms_.size(); ++idx) {
    const auto& atom = atoms_[idx];
    by_first_[atom[0]].push_back(
        BucketEntry{atom, static_cast<std::uint16_t>(256U + idx)});
  }
  for (auto& bucket : by_first_) {
    std::stable_sort(bucket.begin(), bucket.end(),
                     [](const BucketEntry& x, const BucketEntry& y) {
                       return x.atom.size() > y.atom.size();
                     });
  }
}

BijectiveMathTokenizer BijectiveMathTokenizer::mine(
    std::span<const std::uint8_t> stream,
    std::size_t max_atoms,
    bool allow_mode5_escapes,
    bool allow_shared_escapes) {
  std::unordered_map<std::vector<std::uint8_t>, std::uint32_t, ByteVecHash> counts;
  for (std::size_t i = 0; i < stream.size();) {
    const std::size_t end =
        match_candidate_atom(stream, i, allow_mode5_escapes, allow_shared_escapes);
    if (end > i) {
      const std::size_t len = end - i;
      if (len >= 2 && len <= 64) {
        std::vector<std::uint8_t> tok(stream.begin() + static_cast<std::ptrdiff_t>(i),
                                      stream.begin() + static_cast<std::ptrdiff_t>(end));
        ++counts[std::move(tok)];
      }
      i = end;
    } else {
      ++i;
    }
  }

  struct ScoredAtom {
    std::int64_t savings;
    std::vector<std::uint8_t> tok;
  };
  std::vector<ScoredAtom> scored;
  for (auto& [tok, freq] : counts) {
    const auto len = static_cast<std::int64_t>(tok.size());
    const std::int64_t savings =
        static_cast<std::int64_t>(freq) * (len - 1) - (len + 3) * 2;
    if (freq >= 4 && savings > 16) {
      scored.push_back(ScoredAtom{savings, tok});
    }
  }
  std::sort(scored.begin(), scored.end(),
            [](const ScoredAtom& a, const ScoredAtom& b) {
              if (a.savings != b.savings) return a.savings > b.savings;
              return a.tok < b.tok;
            });

  const std::size_t keep = std::min(scored.size(), max_atoms);
  std::vector<std::vector<std::uint8_t>> chosen;
  chosen.reserve(keep);
  for (std::size_t i = 0; i < keep; ++i) {
    chosen.push_back(std::move(scored[i].tok));
  }
  return BijectiveMathTokenizer(std::move(chosen));
}

std::vector<std::uint8_t> BijectiveMathTokenizer::serialize_dict() const {
  std::vector<std::uint8_t> out;
  out.reserve(2 + atoms_.size() * 8);
  append_u16_le(out, static_cast<std::uint16_t>(atoms_.size()));
  for (const auto& a : atoms_) {
    out.push_back(static_cast<std::uint8_t>(a.size()));
    out.insert(out.end(), a.begin(), a.end());
  }
  return out;
}

std::pair<BijectiveMathTokenizer, std::size_t>
BijectiveMathTokenizer::deserialize_dict(std::span<const std::uint8_t> buf,
                                         std::size_t offset) {
  const std::uint16_t n_atoms = read_u16_le(buf, offset);
  if (n_atoms > kMaxDictAtoms) {
    throw std::invalid_argument("MARC: dictionary atom count exceeds cap");
  }
  offset += 2;
  std::vector<std::vector<std::uint8_t>> atoms;
  atoms.reserve(n_atoms);
  std::unordered_map<std::vector<std::uint8_t>, bool, ByteVecHash> seen;
  for (std::uint16_t i = 0; i < n_atoms; ++i) {
    if (offset >= buf.size()) {
      throw std::invalid_argument("MARC: truncated atom length");
    }
    const std::uint8_t ln = buf[offset++];
    if (offset + ln > buf.size()) {
      throw std::invalid_argument("MARC: truncated atom bytes");
    }
    std::vector<std::uint8_t> atom(buf.begin() + static_cast<std::ptrdiff_t>(offset),
                                   buf.begin() + static_cast<std::ptrdiff_t>(offset + ln));
    if (!seen.emplace(atom, true).second) {
      throw std::invalid_argument("MARC: duplicate atom in dictionary");
    }
    atoms.push_back(std::move(atom));
    offset += ln;
  }
  return {BijectiveMathTokenizer(std::move(atoms)), offset};
}

std::vector<std::uint16_t> BijectiveMathTokenizer::encode(
    std::span<const std::uint8_t> data) const {
  std::vector<std::uint16_t> out;
  out.reserve(data.size());
  const std::size_t n = data.size();
  for (std::size_t i = 0; i < n;) {
    const std::uint8_t b = data[i];
    bool matched = false;
    for (const auto& entry : by_first_[b]) {
      const std::size_t al = entry.atom.size();
      if (i + al <= n &&
          std::memcmp(&data[i], entry.atom.data(), al) == 0) {
        out.push_back(entry.tid);
        i += al;
        matched = true;
        break;
      }
    }
    if (!matched) {
      out.push_back(static_cast<std::uint16_t>(b));
      ++i;
    }
  }
  return out;
}

std::vector<std::uint8_t> BijectiveMathTokenizer::decode(
    std::span<const std::uint16_t> tokens, std::size_t max_output_bytes) const {
  std::vector<std::uint8_t> out;
  out.reserve(std::min(tokens.size() * 2, max_output_bytes));
  for (const std::uint16_t t : tokens) {
    if (t >= vocab_size_) {
      throw std::invalid_argument("MARC: token ID out of range");
    }
    if (t < 256U) {
      if (out.size() + 1 > max_output_bytes) {
        throw std::invalid_argument("MARC: decoded stream exceeds max_output_bytes");
      }
      out.push_back(static_cast<std::uint8_t>(t));
    } else {
      const auto& atom = atoms_[t - 256U];
      if (out.size() + atom.size() > max_output_bytes) {
        throw std::invalid_argument("MARC: decoded stream exceeds max_output_bytes");
      }
      out.insert(out.end(), atom.begin(), atom.end());
    }
  }
  return out;
}

// --------------------------------------------------- Public MARC v1 Functions

std::pair<std::vector<std::uint8_t>, MarcMeta> compress_marc(
    std::span<const std::uint8_t> raw,
    Mode mode,
    std::uint8_t order,
    bool allow_passthrough,
    std::size_t max_trie_nodes,
    bool high_entropy_bailout) {
  const auto t0 = std::chrono::steady_clock::now();
  const std::size_t raw_len = raw.size();
  if (raw_len > kMaxU32) {
    throw std::invalid_argument("MARC: raw input exceeds uint32 wire limit");
  }
  if (order > kMaxOrder) {
    throw std::invalid_argument("MARC: context order exceeds kMaxOrder");
  }

  std::vector<std::uint8_t> archive;
  MarcMeta meta;
  meta.raw_bytes = raw_len;

  auto write_outer_hdr = [&](Mode m) {
    archive.insert(archive.end(), kMagic.begin(), kMagic.end());
    archive.push_back(static_cast<std::uint8_t>(m));
    append_u32_le(archive, static_cast<std::uint32_t>(raw_len));
  };

  if (mode == Mode::kRawPassthrough ||
      (allow_passthrough && high_entropy_bailout && should_bypass_incompressible(raw))) {
    archive.reserve(9U + raw_len);
    write_outer_hdr(Mode::kRawPassthrough);
    archive.insert(archive.end(), raw.begin(), raw.end());
    meta.mode = (mode == Mode::kRawPassthrough) ? "marc_raw_passthrough"
                                                : "marc_high_entropy_passthrough";
    meta.header_bytes = 9;
    meta.payload_bytes = raw_len;
    meta.n_tokens = raw_len;
    meta.vocab = 256;
    meta.theoretical_bits = static_cast<double>(raw_len) * 8.0;
    meta.total_archive_bytes = archive.size();
    const double denom = static_cast<double>(std::max<std::size_t>(raw_len, 1U));
    meta.bpb_payload = (static_cast<double>(meta.payload_bytes) * 8.0) / denom;
    meta.bpb_total = (static_cast<double>(meta.total_archive_bytes) * 8.0) / denom;
    meta.ratio_vs_raw = static_cast<double>(raw_len) /
                        static_cast<double>(std::max<std::size_t>(meta.total_archive_bytes, 1U));
    const auto t1 = std::chrono::steady_clock::now();
    meta.encode_s = std::chrono::duration<double>(t1 - t0).count();
    return {std::move(archive), std::move(meta)};
  }

  if (mode == Mode::kStaticByteO0) {
    if (raw_len > kMaxStaticO0RawLen) {
      throw std::invalid_argument("MARC: Mode 1 raw_len exceeds static coder limit");
    }
    std::array<std::uint32_t, 256> counts{};
    counts.fill(1U);
    for (std::uint8_t b : raw) ++counts[b];

    std::array<std::uint32_t, 257> cum{};
    for (std::size_t i = 0; i < 256; ++i) cum[i + 1] = cum[i] + counts[i];
    const std::uint32_t total = cum[256];

    IntArithEncoder enc(raw_len / 2 + 16);
    double ideal_bits = 0.0;
    for (std::uint8_t b : raw) {
      enc.encode_symbol(cum[b], cum[b + 1], total);
      ideal_bits += -std::log2(static_cast<double>(counts[b]) / static_cast<double>(total));
    }
    auto payload = enc.finish();

    archive.reserve(9 + 1024 + payload.size());
    write_outer_hdr(Mode::kStaticByteO0);
    for (std::uint32_t c : counts) append_u32_le(archive, c);
    archive.insert(archive.end(), payload.begin(), payload.end());

    meta.mode = "marc_static_byte_o0";
    meta.header_bytes = 9;
    meta.predictor_bytes = 1024;
    meta.payload_bytes = payload.size();
    meta.n_tokens = raw_len;
    meta.vocab = 256;
    meta.theoretical_bits = ideal_bits;
  } else if (mode == Mode::kMathAtomLaplace) {
    auto tok = BijectiveMathTokenizer::mine(raw);
    auto tokens = tok.encode(raw);
    const std::uint16_t vocab = tok.vocab_size();

    std::unordered_map<LaplaceKey, std::vector<std::uint32_t>, LaplaceKeyHash> tables;
    std::vector<std::uint16_t> ctx;
    std::vector<std::uint32_t> cum(static_cast<std::size_t>(vocab) + 1U, 0U);
    IntArithEncoder enc(tokens.size() / 2 + 16);
    double ideal_bits = 0.0;

    for (std::uint16_t s : tokens) {
      LaplaceKey key;
      if (order > 0) {
        const std::size_t take = std::min<std::size_t>(order, ctx.size());
        key.len = static_cast<std::uint8_t>(take);
        for (std::size_t i = 0; i < take; ++i) {
          key.syms[i] = ctx[ctx.size() - take + i];
        }
      }
      auto [it, inserted] = tables.try_emplace(key);
      if (inserted) it->second.assign(vocab, 1U);
      auto& cnts = it->second;

      cum[0] = 0;
      for (std::uint16_t i = 0; i < vocab; ++i) cum[i + 1] = cum[i] + cnts[i];
      const std::uint32_t tot = cum[vocab];
      enc.encode_symbol(cum[s], cum[s + 1], tot);
      ideal_bits += -std::log2(static_cast<double>(cnts[s]) / static_cast<double>(tot));
      ++cnts[s];
      if (tot + 1U >= kMaxTotalFreq) {
        for (std::uint16_t i = 0; i < vocab; ++i) {
          cnts[i] = std::max<std::uint32_t>(1U, cnts[i] >> 1);
        }
      }
      if (order > 0) ctx.push_back(s);
    }

    auto payload = enc.finish();
    auto dict_bytes = tok.serialize_dict();
    archive.reserve(14 + dict_bytes.size() + payload.size());
    write_outer_hdr(Mode::kMathAtomLaplace);
    archive.push_back(order);
    append_u32_le(archive, static_cast<std::uint32_t>(tokens.size()));
    archive.insert(archive.end(), dict_bytes.begin(), dict_bytes.end());
    archive.insert(archive.end(), payload.begin(), payload.end());

    meta.mode = "marc_atom_laplace_o" + std::to_string(order);
    meta.header_bytes = 14;
    meta.dictionary_bytes = dict_bytes.size();
    meta.payload_bytes = payload.size();
    meta.n_tokens = tokens.size();
    meta.vocab = vocab;
    meta.theoretical_bits = ideal_bits;
  } else if (mode == Mode::kMathAtomPpmc) {
    auto tok = BijectiveMathTokenizer::mine(raw);
    auto tokens = tok.encode(raw);
    auto [payload, ideal_bits] =
        encode_ppmc_tokens(tokens, tok.vocab_size(), order, max_trie_nodes);
    auto dict_bytes = tok.serialize_dict();

    archive.reserve(14 + dict_bytes.size() + payload.size());
    write_outer_hdr(Mode::kMathAtomPpmc);
    archive.push_back(order);
    append_u32_le(archive, static_cast<std::uint32_t>(tokens.size()));
    archive.insert(archive.end(), dict_bytes.begin(), dict_bytes.end());
    archive.insert(archive.end(), payload.begin(), payload.end());

    meta.mode = "marc_atom_ppmc_o" + std::to_string(order);
    meta.header_bytes = 14;
    meta.dictionary_bytes = dict_bytes.size();
    meta.payload_bytes = payload.size();
    meta.n_tokens = tokens.size();
    meta.vocab = tok.vocab_size();
    meta.theoretical_bits = ideal_bits;
  } else if (mode == Mode::kStructRewritePpmc) {
    auto packed = try_pack_structured_jsonl(raw);
    if (!packed) {
      return compress_marc(raw, Mode::kMathAtomPpmc, order, allow_passthrough,
                           max_trie_nodes, high_entropy_bailout);
    }
    const auto& [schema_bytes, col_stream] = *packed;
    auto tok = BijectiveMathTokenizer::mine(col_stream);
    auto tokens = tok.encode(col_stream);
    auto [payload, ideal_bits] =
        encode_ppmc_tokens(tokens, tok.vocab_size(), order, max_trie_nodes);
    auto dict_bytes = tok.serialize_dict();

    archive.reserve(14 + schema_bytes.size() + dict_bytes.size() + payload.size());
    write_outer_hdr(Mode::kStructRewritePpmc);
    archive.push_back(order);
    append_u32_le(archive, static_cast<std::uint32_t>(tokens.size()));
    archive.insert(archive.end(), schema_bytes.begin(), schema_bytes.end());
    archive.insert(archive.end(), dict_bytes.begin(), dict_bytes.end());
    archive.insert(archive.end(), payload.begin(), payload.end());

    meta.mode = "marc_struct_ppmc_o" + std::to_string(order);
    meta.header_bytes = 14;
    meta.schema_bytes = schema_bytes.size();
    meta.dictionary_bytes = dict_bytes.size();
    meta.payload_bytes = payload.size();
    meta.n_tokens = tokens.size();
    meta.vocab = tok.vocab_size();
    meta.theoretical_bits = ideal_bits;
  } else if (mode == Mode::kSyntaxRewritePpmc) {
    auto packed5 = try_pack_syntax_jsonl(raw);
    if (!packed5) {
      return compress_marc(raw, Mode::kMathAtomPpmc, order, allow_passthrough,
                           max_trie_nodes, high_entropy_bailout);
    }
    const auto& [schema_bytes, col_stream] = *packed5;
    auto tok = BijectiveMathTokenizer::mine(col_stream, 96, true);
    auto tokens = tok.encode(col_stream);
    auto [payload, ideal_bits] =
        encode_ppmc_tokens(tokens, tok.vocab_size(), order, max_trie_nodes);
    auto dict_bytes = tok.serialize_dict();

    archive.reserve(14 + schema_bytes.size() + dict_bytes.size() + payload.size());
    write_outer_hdr(Mode::kSyntaxRewritePpmc);
    archive.push_back(order);
    append_u32_le(archive, static_cast<std::uint32_t>(tokens.size()));
    archive.insert(archive.end(), schema_bytes.begin(), schema_bytes.end());
    archive.insert(archive.end(), dict_bytes.begin(), dict_bytes.end());
    archive.insert(archive.end(), payload.begin(), payload.end());

    meta.mode = "marc_syntax_ppmc_o" + std::to_string(order);
    meta.header_bytes = 14;
    meta.schema_bytes = schema_bytes.size();
    meta.dictionary_bytes = dict_bytes.size();
    meta.payload_bytes = payload.size();
    meta.n_tokens = tokens.size();
    meta.vocab = tok.vocab_size();
    meta.theoretical_bits = ideal_bits;
  } else {
    throw std::invalid_argument("MARC: unsupported mode for compression");
  }

  if (allow_passthrough && archive.size() >= raw_len + 9U) {
    meta.unguarded_archive_bytes = archive.size();
    archive.clear();
    archive.reserve(9U + raw_len);
    write_outer_hdr(Mode::kRawPassthrough);
    archive.insert(archive.end(), raw.begin(), raw.end());
    meta.mode += "+passthrough_guard";
    meta.header_bytes = 9;
    meta.dictionary_bytes = 0;
    meta.schema_bytes = 0;
    meta.predictor_bytes = 0;
    meta.payload_bytes = raw_len;
    meta.n_tokens = raw_len;
    meta.vocab = 256;
    meta.theoretical_bits = static_cast<double>(raw_len) * 8.0;
  }

  meta.total_archive_bytes = archive.size();
  const double denom = static_cast<double>(std::max<std::size_t>(raw_len, 1U));
  meta.bpb_payload = (static_cast<double>(meta.payload_bytes) * 8.0) / denom;
  meta.bpb_total = (static_cast<double>(meta.total_archive_bytes) * 8.0) / denom;
  meta.ratio_vs_raw = static_cast<double>(raw_len) /
                      static_cast<double>(std::max<std::size_t>(meta.total_archive_bytes, 1U));
  const auto t1 = std::chrono::steady_clock::now();
  meta.encode_s = std::chrono::duration<double>(t1 - t0).count();
  return {std::move(archive), std::move(meta)};
}

namespace {

std::vector<std::uint8_t> decompress_marc_frame(
    std::span<const std::uint8_t> archive,
    std::size_t max_output_bytes,
    std::size_t max_trie_nodes) {
  if (archive.size() < 9) {
    throw std::invalid_argument("MARC: truncated outer header");
  }
  if (std::memcmp(archive.data(), kMagic.data(), 4) != 0) {
    throw std::invalid_argument("MARC: bad magic bytes");
  }
  const std::uint8_t mode_u8 = archive[4];
  const std::size_t raw_len = read_u32_le(archive, 5);
  if (raw_len > max_output_bytes) {
    throw std::invalid_argument("MARC: raw_len exceeds max_output_bytes");
  }
  std::size_t offset = 9;

  if (mode_u8 == static_cast<std::uint8_t>(Mode::kRawPassthrough)) {
    if (archive.size() != offset + raw_len) {
      throw std::invalid_argument("MARC: invalid passthrough archive length");
    }
    return std::vector<std::uint8_t>(
        archive.begin() + static_cast<std::ptrdiff_t>(offset), archive.end());
  }

  if (mode_u8 == static_cast<std::uint8_t>(Mode::kStaticByteO0)) {
    if (raw_len > kMaxStaticO0RawLen) {
      throw std::invalid_argument("MARC: Mode 1 raw_len exceeds static coder limit");
    }
    if (archive.size() < offset + 1024 + 1) {
      throw std::invalid_argument("MARC: truncated static-byte header or payload");
    }
    std::array<std::uint32_t, 257> cum{};
    for (std::size_t i = 0; i < 256; ++i) {
      const std::uint32_t c = read_u32_le(archive, offset);
      offset += 4;
      if (c == 0 || c >= kQuarter) {
        throw std::invalid_argument("MARC: invalid static byte count");
      }
      if (cum[i] + c >= kQuarter) {
        throw std::invalid_argument("MARC: static total frequency overflow");
      }
      cum[i + 1] = cum[i] + c;
    }
    IntArithDecoder dec(archive.subspan(offset));
    std::vector<std::uint8_t> out(raw_len);
    for (std::size_t i = 0; i < raw_len; ++i) {
      out[i] = static_cast<std::uint8_t>(dec.decode_symbol(cum));
    }
    return out;
  }

  if (mode_u8 == static_cast<std::uint8_t>(Mode::kMathAtomLaplace)) {
    if (archive.size() < offset + 5) {
      throw std::invalid_argument("MARC: truncated atom-laplace header");
    }
    const std::uint8_t order = archive[offset];
    const std::size_t n_tokens = read_u32_le(archive, offset + 1);
    offset += 5;
    if (order > kMaxOrder) {
      throw std::invalid_argument("MARC: context order exceeds cap");
    }
    if (n_tokens > raw_len || (raw_len == 0) != (n_tokens == 0)) {
      throw std::invalid_argument("MARC: invalid token count for raw_len");
    }
    auto [tok, payload_off] = BijectiveMathTokenizer::deserialize_dict(archive, offset);
    if (payload_off >= archive.size()) {
      throw std::invalid_argument("MARC: missing arithmetic payload");
    }
    const std::uint16_t vocab = tok.vocab_size();
    IntArithDecoder dec(archive.subspan(payload_off));
    std::unordered_map<LaplaceKey, std::vector<std::uint32_t>, LaplaceKeyHash> tables;
    std::vector<std::uint16_t> ctx;
    std::vector<std::uint32_t> cum(static_cast<std::size_t>(vocab) + 1U, 0U);
    std::vector<std::uint16_t> tokens;
    tokens.reserve(n_tokens);

    for (std::size_t step = 0; step < n_tokens; ++step) {
      LaplaceKey key;
      if (order > 0) {
        const std::size_t take = std::min<std::size_t>(order, ctx.size());
        key.len = static_cast<std::uint8_t>(take);
        for (std::size_t i = 0; i < take; ++i) {
          key.syms[i] = ctx[ctx.size() - take + i];
        }
      }
      auto [it, inserted] = tables.try_emplace(key);
      if (inserted) it->second.assign(vocab, 1U);
      auto& cnts = it->second;

      cum[0] = 0;
      for (std::uint16_t i = 0; i < vocab; ++i) cum[i + 1] = cum[i] + cnts[i];
      const std::uint32_t tot = cum[vocab];
      const std::uint16_t s = dec.decode_symbol(cum);
      tokens.push_back(s);
      ++cnts[s];
      if (tot + 1U >= kMaxTotalFreq) {
        for (std::uint16_t i = 0; i < vocab; ++i) {
          cnts[i] = std::max<std::uint32_t>(1U, cnts[i] >> 1);
        }
      }
      if (order > 0) ctx.push_back(s);
    }
    auto out = tok.decode(tokens, raw_len);
    if (out.size() != raw_len) {
      throw std::invalid_argument("MARC: decoded length mismatch");
    }
    return out;
  }

  if (mode_u8 == static_cast<std::uint8_t>(Mode::kMathAtomPpmc)) {
    if (archive.size() < offset + 5) {
      throw std::invalid_argument("MARC: truncated atom-ppmc header");
    }
    const std::uint8_t order = archive[offset];
    const std::size_t n_tokens = read_u32_le(archive, offset + 1);
    offset += 5;
    if (order > kMaxOrder) {
      throw std::invalid_argument("MARC: context order exceeds cap");
    }
    if (n_tokens > raw_len || (raw_len == 0) != (n_tokens == 0)) {
      throw std::invalid_argument("MARC: invalid token count for raw_len");
    }
    auto [tok, payload_off] = BijectiveMathTokenizer::deserialize_dict(archive, offset);
    if (payload_off >= archive.size()) {
      throw std::invalid_argument("MARC: missing arithmetic payload");
    }
    auto tokens = decode_ppmc_tokens(archive.subspan(payload_off), n_tokens,
                                     tok.vocab_size(), order, max_trie_nodes);
    auto out = tok.decode(tokens, raw_len);
    if (out.size() != raw_len) {
      throw std::invalid_argument("MARC: decoded length mismatch");
    }
    return out;
  }

  if (mode_u8 == static_cast<std::uint8_t>(Mode::kStructRewritePpmc) ||
      mode_u8 == static_cast<std::uint8_t>(Mode::kSyntaxRewritePpmc)) {
    const bool is_mode5 = (mode_u8 == static_cast<std::uint8_t>(Mode::kSyntaxRewritePpmc));
    if (archive.size() < offset + 5) {
      throw std::invalid_argument("MARC: truncated struct/syntax-ppmc header");
    }
    const std::uint8_t order = archive[offset];
    const std::size_t n_tokens = read_u32_le(archive, offset + 1);
    offset += 5;
    if (order > kMaxOrder) {
      throw std::invalid_argument("MARC: context order exceeds cap");
    }
    if (raw_len == 0) {
      throw std::invalid_argument("MARC: Mode 4/5 invalid for empty input");
    }
    const ParsedSchema schema = parse_schema_header(archive, offset, raw_len, is_mode5);
    const std::size_t max_col_bytes =
        2 * raw_len + static_cast<std::size_t>(schema.n_rows) * schema.n_cols +
        schema.n_cols + 64U;
    if (n_tokens == 0 || n_tokens > max_col_bytes) {
      throw std::invalid_argument("MARC: invalid structured token count");
    }
    auto [tok, payload_off] =
        BijectiveMathTokenizer::deserialize_dict(archive, schema.next_offset);
    if (payload_off >= archive.size()) {
      throw std::invalid_argument("MARC: missing arithmetic payload");
    }
    auto tokens = decode_ppmc_tokens(archive.subspan(payload_off), n_tokens,
                                     tok.vocab_size(), order, max_trie_nodes);
    auto col_stream = tok.decode(tokens, max_col_bytes);
    auto out = is_mode5 ? unpack_syntax_jsonl(schema, col_stream, raw_len)
                        : unpack_structured_jsonl(schema, col_stream, raw_len);
    if (out.size() != raw_len) {
      throw std::invalid_argument("MARC: decoded length mismatch");
    }
    return out;
  }

  throw std::invalid_argument("MARC: unknown archive mode");
}

}  // namespace

std::vector<std::uint8_t> decompress_marc(std::span<const std::uint8_t> archive,
                                          std::size_t max_output_bytes) {
  if (archive.size() >= 4 && std::memcmp(archive.data(), kStreamMagic.data(), 4) == 0) {
    std::string arc_str(reinterpret_cast<const char*>(archive.data()), archive.size());
    std::istringstream iss(arc_str, std::ios::binary);
    std::ostringstream oss(std::ios::binary);
    decompress_marc_stream(iss, oss, 1, static_cast<std::uint64_t>(max_output_bytes));
    const std::string res = oss.str();
    return std::vector<std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(res.data()),
        reinterpret_cast<const std::uint8_t*>(res.data()) + res.size());
  }
  return decompress_marc_frame(archive, max_output_bytes, 0);
}

// ------------------------------------------------ Standalone FIPS 180-4 SHA256

std::string sha256_hex(std::span<const std::uint8_t> data) {
  static constexpr std::array<std::uint32_t, 64> kK = {
      0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U,
      0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
      0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U,
      0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
      0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
      0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
      0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
      0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
      0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU,
      0x5b9cca4fU, 0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
      0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};

  std::array<std::uint32_t, 8> h = {0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                                    0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};

  auto compress_block = [&](const std::uint8_t* blk) {
    std::array<std::uint32_t, 64> w{};
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<std::uint32_t>(blk[i * 4]) << 24) |
             (static_cast<std::uint32_t>(blk[i * 4 + 1]) << 16) |
             (static_cast<std::uint32_t>(blk[i * 4 + 2]) << 8) |
             static_cast<std::uint32_t>(blk[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 =
          std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 =
          std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    auto [a, b, c, d, e, f, g, hh] = h;
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t S1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
      const std::uint32_t ch = (e & f) ^ ((~e) & g);
      const std::uint32_t temp1 = hh + S1 + ch + kK[i] + w[i];
      const std::uint32_t S0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t temp2 = S0 + maj;
      hh = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
  };

  const std::size_t full_blocks = data.size() / 64;
  for (std::size_t b = 0; b < full_blocks; ++b) {
    compress_block(data.data() + b * 64);
  }

  std::array<std::uint8_t, 128> tail{};
  const std::size_t rem = data.size() - full_blocks * 64;
  if (rem > 0) std::memcpy(tail.data(), data.data() + full_blocks * 64, rem);
  tail[rem] = 0x80U;
  const std::size_t pad_blocks = (rem < 56) ? 1U : 2U;
  const std::uint64_t bit_len = static_cast<std::uint64_t>(data.size()) * 8ULL;
  for (int i = 0; i < 8; ++i) {
    tail[pad_blocks * 64 - 1 - i] = static_cast<std::uint8_t>((bit_len >> (i * 8)) & 0xFFU);
  }
  for (std::size_t b = 0; b < pad_blocks; ++b) {
    compress_block(tail.data() + b * 64);
  }

  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(64, '0');
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) {
      out[i * 8 + j] = kHex[(h[i] >> ((7 - j) * 4)) & 0xFU];
    }
  }
  return out;
}

// ----------------------------------------- IEEE 802.3 CRC-32 & GF(2) Combine

namespace {

constexpr std::array<std::uint32_t, 256> make_crc32_table() noexcept {
  std::array<std::uint32_t, 256> tbl{};
  for (std::uint32_t i = 0; i < 256; ++i) {
    std::uint32_t c = i;
    for (int k = 0; k < 8; ++k) {
      c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
    }
    tbl[i] = c;
  }
  return tbl;
}

constexpr auto kCrc32Table = make_crc32_table();

std::uint32_t gf2_matrix_times(const std::array<std::uint32_t, 32>& mat,
                               std::uint32_t vec) noexcept {
  std::uint32_t sum = 0;
  std::size_t idx = 0;
  while (vec != 0) {
    if ((vec & 1U) != 0) sum ^= mat[idx];
    vec >>= 1;
    ++idx;
  }
  return sum;
}

void gf2_matrix_square(std::array<std::uint32_t, 32>& square,
                       const std::array<std::uint32_t, 32>& mat) noexcept {
  for (std::size_t n = 0; n < 32; ++n) {
    square[n] = gf2_matrix_times(mat, mat[n]);
  }
}

constexpr std::uint32_t kMinStreamBlockBytes = 256U;
constexpr std::uint32_t kMaxStreamBlockBytes = 64U * 1024U * 1024U;
constexpr std::uint8_t kStreamFlagKnownTotal = 0x01U;
constexpr std::uint8_t kStreamFlagNewlineAlign = 0x02U;
constexpr std::uint8_t kStreamFlagHighEntropy = 0x04U;
constexpr std::uint8_t kStreamFlagWarmPpmc = 0x08U;
constexpr std::uint8_t kStreamFlagHasHeaderDict = 0x10U;
constexpr std::uint32_t kCompFlagDedupRef = 0x80000000U;
constexpr std::uint32_t kDedupPayloadBytes = 4U;
constexpr std::size_t kMaxSharedDictRawBytes = 512U * 1024U;
constexpr std::size_t kMaxDedupMemoryBytes = 16ULL * 1024ULL * 1024ULL;
constexpr std::string_view kSharedDictMagic = "MSHD";

void write_exact(std::ostream& out, const void* p, std::size_t n) {
  if (n == 0) return;
  if (!out.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n))) {
    throw std::runtime_error("MARB: stream write failed");
  }
}

bool read_exact_or_eof(std::istream& in, std::uint8_t* dst, std::size_t n) {
  if (n == 0) return true;
  in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n));
  const auto got = static_cast<std::size_t>(in.gcount());
  if (got == 0) return false;
  if (got != n) {
    throw std::invalid_argument("MARB: truncated stream header or block");
  }
  return true;
}

void read_exact(std::istream& in, std::uint8_t* dst, std::size_t n) {
  if (n == 0) return;
  in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n));
  if (static_cast<std::size_t>(in.gcount()) != n) {
    throw std::invalid_argument("MARB: truncated stream payload");
  }
}

std::string mode_label_base(Mode m, std::uint8_t order) {
  switch (m) {
    case Mode::kRawPassthrough:
      return "marb_passthrough";
    case Mode::kStaticByteO0:
      return "marb_static_byte_o0";
    case Mode::kMathAtomLaplace:
      return "marb_atom_laplace_o" + std::to_string(order);
    case Mode::kMathAtomPpmc:
      return "marb_atom_ppmc_o" + std::to_string(order);
    case Mode::kStructRewritePpmc:
      return "marb_struct_ppmc_o" + std::to_string(order);
    case Mode::kSyntaxRewritePpmc:
      return "marb_syntax_ppmc_o" + std::to_string(order);
  }
  return "marb_unknown";
}

std::string dict_mode_suffix(DictMode dm, bool warm_ppmc) {
  std::string s;
  switch (dm) {
    case DictMode::kNone:
      return "+dict_none";
    case DictMode::kAtomsOnly:
      s = "+dict_atoms";
      break;
    case DictMode::kPrefixHeaderDict:
      s = "+dict_prefix";
      break;
    case DictMode::kBlock0Seed:
      s = "+dict_block0";
      break;
    case DictMode::kGlobalHeaderDict:
      s = "+dict_global";
      break;
    case DictMode::kAuto:
      s = "+dict_auto";
      break;
  }
  if (warm_ppmc) s += "_warm";
  return s;
}

std::size_t max_dedup_slots_for_block(std::uint32_t block_bytes) noexcept {
  const std::size_t denom = std::max<std::size_t>(block_bytes, 256U);
  const std::size_t slots = kMaxDedupMemoryBytes / denom;
  return std::max<std::size_t>(1U, std::min<std::size_t>(slots, 64U));
}

constexpr std::size_t kCdcNewlineSnapBytes = 2048U;

/** Normalized two-mask Gear rolling-hash Content-Defined Chunking (FastCDC)
    with optional strictly local forward newline-snapping (<= 2048 B) so JSONL
    rows remain intact while cutpoints depend purely on local content bytes. */
std::size_t find_cdc_split(std::span<const std::uint8_t> buf,
                           std::size_t target_block_bytes,
                           std::size_t max_chunk,
                           bool newline_align) noexcept {
  const std::size_t min_chunk = std::max<std::size_t>(64U, target_block_bytes / 4U);
  if (buf.size() <= min_chunk) return buf.size();

  const std::size_t normal_chunk = target_block_bytes;
  const unsigned bits =
      std::max<unsigned>(6U, std::bit_width(target_block_bytes) - 1U);
  const unsigned bits_strict = std::min<unsigned>(62U, bits + 1U);
  const unsigned bits_loose = std::max<unsigned>(5U, bits - 1U);
  const std::uint64_t mask_strict = (~0ULL) << (64U - bits_strict);
  const std::uint64_t mask_loose = (~0ULL) << (64U - bits_loose);

  const std::size_t scan_end = std::min<std::size_t>(buf.size(), max_chunk);
  const std::size_t start_hash = (min_chunk >= 64U) ? (min_chunk - 64U) : 0U;
  std::uint64_t h = 0;
  for (std::size_t pos = start_hash; pos < min_chunk; ++pos) {
    h = (h << 1) + kGearTable[buf[pos]];
  }
  for (std::size_t pos = min_chunk; pos < scan_end; ++pos) {
    h = (h << 1) + kGearTable[buf[pos]];
    const std::uint64_t mask = (pos < normal_chunk) ? mask_strict : mask_loose;
    if ((h & mask) == 0ULL) {
      const std::size_t cut = pos + 1U;
      if (newline_align) {
        const std::size_t snap_end =
            std::min<std::size_t>({buf.size(), max_chunk, cut + kCdcNewlineSnapBytes});
        for (std::size_t j = cut - 1U; j < snap_end; ++j) {
          if (buf[j] == '\n') return j + 1U;
        }
      }
      return cut;
    }
  }

  if (buf.size() < max_chunk) return buf.size();
  if (newline_align) {
    const std::size_t back_min = max_chunk - (max_chunk / 8U);
    for (std::size_t pos = max_chunk; pos > back_min; --pos) {
      if (buf[pos - 1U] == '\n') return pos;
    }
  }
  return max_chunk;
}

class SpanInputStreamBuf final : public std::streambuf {
 public:
  explicit SpanInputStreamBuf(std::span<const std::uint8_t> data) noexcept {
    char* begin = const_cast<char*>(reinterpret_cast<const char*>(data.data()));
    setg(begin, begin, begin + static_cast<std::ptrdiff_t>(data.size()));
  }

 protected:
  pos_type seekoff(off_type off,
                   std::ios_base::seekdir dir,
                   std::ios_base::openmode which) override {
    if ((which & std::ios_base::in) == 0) return pos_type(off_type(-1));
    const off_type len = egptr() - eback();
    off_type new_pos = 0;
    if (dir == std::ios_base::beg) {
      new_pos = off;
    } else if (dir == std::ios_base::cur) {
      new_pos = (gptr() - eback()) + off;
    } else if (dir == std::ios_base::end) {
      new_pos = len + off;
    } else {
      return pos_type(off_type(-1));
    }
    if (new_pos < 0 || new_pos > len) return pos_type(off_type(-1));
    setg(eback(), eback() + new_pos, egptr());
    return pos_type(new_pos);
  }

  pos_type seekpos(pos_type pos, std::ios_base::openmode which) override {
    return seekoff(off_type(pos), std::ios_base::beg, which);
  }
};

std::optional<SharedDict> mine_shared_dict(std::span<const std::uint8_t> sample,
                                           Mode mode,
                                           std::uint8_t order,
                                           DictMode dmode,
                                           bool warm_ppmc,
                                           std::uint32_t shared_subtree_cap,
                                           std::size_t stream_max_trie_nodes,
                                           bool high_entropy_bailout) {
  if (dmode == DictMode::kNone || sample.empty() ||
      mode == Mode::kRawPassthrough || mode == Mode::kStaticByteO0) {
    return std::nullopt;
  }
  const std::size_t probe_len = std::min<std::size_t>(sample.size(), 65536U);
  if (high_entropy_bailout && should_bypass_incompressible(sample.subspan(0, probe_len))) {
    return std::nullopt;
  }

  SharedDict d;
  d.order = order;
  d.warm_ppmc = warm_ppmc;

  const bool collect_struct =
      (dmode != DictMode::kAtomsOnly && mode == Mode::kSyntaxRewritePpmc);
  const bool is_global = (dmode == DictMode::kGlobalHeaderDict);
  const bool is_block0 = (dmode == DictMode::kBlock0Seed);

  if (collect_struct) {
    struct CellStat {
      std::uint32_t freq = 0;
      std::uint32_t last_region = 0xFFFFFFFFU;
      std::uint32_t regions = 0;
    };
    struct TplStat {
      std::uint32_t freq = 0;
      std::uint32_t last_region = 0xFFFFFFFFU;
      std::uint32_t regions = 0;
      std::string rhs;
      std::string atoms;
    };

    std::unordered_map<std::string, CellStat> cell_stats;
    std::unordered_map<std::string, TplStat> tpl_stats;
    std::unordered_map<std::string, CellStat> cdc_sub_stats;
    std::vector<std::string> expr_candidates;
    std::vector<std::string_view> cdc_spans;

    std::vector<std::string_view> cur_seps;
    int col_lhs = -1;
    int col_rhs = -1;
    int col_atoms = -1;

    for (std::size_t i = 0; i < sample.size();) {
      const auto region = static_cast<std::uint32_t>(i / 65536U);
      std::size_t j = i;
      while (j < sample.size() && sample[j] != '\n' && sample[j] != '\r') ++j;
      const bool had_eol = (j < sample.size());
      if (j < sample.size()) {
        if (sample[j] == '\r' && j + 1 < sample.size() && sample[j + 1] == '\n') {
          j += 2;
        } else {
          j += 1;
        }
      }
      if (had_eol || i == 0) {
        auto parsed = parse_jsonl_row_spans(sample.subspan(i, j - i));
        if (parsed && !parsed->vals.empty() && parsed->vals.size() <= 64U) {
          if (parsed->seps.size() != cur_seps.size() || parsed->seps[0] != cur_seps[0]) {
            cur_seps = parsed->seps;
            std::vector<std::span<const std::uint8_t>> ssp;
            ssp.reserve(cur_seps.size());
            for (const auto& s : cur_seps) {
              ssp.emplace_back(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
            }
            const auto keys = extract_schema_keys(ssp);
            auto fk = [&](std::string_view nm) -> int {
              auto it = std::find(keys.begin(), keys.end(), nm);
              return (it != keys.end()) ? static_cast<int>(it - keys.begin()) : -1;
            };
            col_lhs = fk("lhs");
            col_rhs = fk("rhs");
            col_atoms = fk("atoms");
            if (col_lhs < 0 && parsed->vals.size() >= 3U) {
              col_lhs = 1;
              col_rhs = 2;
            }
          }

          if (col_lhs >= 0 && col_rhs >= 0 &&
              static_cast<std::size_t>(col_lhs) < parsed->vals.size() &&
              static_cast<std::size_t>(col_rhs) < parsed->vals.size()) {
            const std::string_view lv = parsed->vals[static_cast<std::size_t>(col_lhs)];
            const std::string_view rv = parsed->vals[static_cast<std::size_t>(col_rhs)];
            const std::string_view av =
                (col_atoms >= 0 && static_cast<std::size_t>(col_atoms) < parsed->vals.size())
                    ? parsed->vals[static_cast<std::size_t>(col_atoms)]
                    : std::string_view{};
            if (lv.size() >= 3U && lv.size() <= 1024U && rv.size() <= 1024U && av.size() <= 1024U) {
              auto& ts = tpl_stats[std::string(lv)];
              if (ts.freq == 0U) {
                ts.rhs = std::string(rv);
                ts.atoms = std::string(av);
              }
              ++ts.freq;
              if (ts.last_region != region) {
                ts.last_region = region;
                ++ts.regions;
              }
            }
          }

          for (const std::string_view val : parsed->vals) {
            if (val.starts_with("\"example (")) continue;
            if (val.size() >= 10U && val.size() <= 1024U) {
              auto& cs = cell_stats[std::string(val)];
              ++cs.freq;
              if (cs.last_region != region) {
                cs.last_region = region;
                ++cs.regions;
              }
            }
            if (val.size() >= 28U && val.size() <= 16384U &&
                cdc_sub_stats.size() < 24576U) {
              extract_cdc_subtrees(val, cdc_spans);
              for (const std::string_view sp : cdc_spans) {
                if (sp.size() < 28U || sp.size() > 255U) continue;
                auto it = cdc_sub_stats.find(std::string(sp));
                if (it != cdc_sub_stats.end()) {
                  ++it->second.freq;
                  if (it->second.last_region != region) {
                    it->second.last_region = region;
                    ++it->second.regions;
                  }
                } else if (cdc_sub_stats.size() < 24576U) {
                  cdc_sub_stats.emplace(std::string(sp), CellStat{1U, region, 1U});
                }
              }
            }
            if (val.size() >= 28U && val.size() <= 1024U && expr_candidates.size() < 4096U) {
              expr_candidates.emplace_back(val);
            }
          }
        }
      }
      i = j;
    }

    struct ScoredTpl {
      std::int64_t gain;
      std::string lhs;
      std::string rhs;
      std::string atoms;
    };
    std::vector<ScoredTpl> scored_tpls;
    const std::uint32_t min_tpl_freq = is_global ? 6U : (is_block0 ? 2U : 4U);
    const std::uint32_t min_tpl_regs = (is_global && sample.size() >= 131072U) ? 3U : 1U;
    for (auto& [lhs, ts] : tpl_stats) {
      if (ts.freq < min_tpl_freq || ts.regions < min_tpl_regs) continue;
      const auto row_saved = static_cast<std::int64_t>(ts.rhs.size() + ts.atoms.size() / 2U);
      const auto dict_cost =
          is_block0 ? 0LL
                    : static_cast<std::int64_t>(lhs.size() + (ts.rhs == lhs ? 2U : ts.rhs.size()) +
                                                ts.atoms.size() / 2U + 6U);
      const std::int64_t gain = static_cast<std::int64_t>(ts.freq - 1U) * row_saved - dict_cost;
      if (gain >= (is_block0 ? 8 : 80)) {
        scored_tpls.push_back(ScoredTpl{gain, lhs, std::move(ts.rhs), std::move(ts.atoms)});
      }
    }
    std::sort(scored_tpls.begin(), scored_tpls.end(),
              [](const ScoredTpl& a, const ScoredTpl& b) {
                if (a.gain != b.gain) return a.gain > b.gain;
                return a.lhs < b.lhs;
              });
    const std::size_t max_tpls = is_global ? 640U : (is_block0 ? 1024U : 128U);
    const std::size_t keep_tpls = std::min<std::size_t>(scored_tpls.size(), max_tpls);
    d.templates.reserve(keep_tpls);
    for (std::size_t idx = 0; idx < keep_tpls; ++idx) {
      d.templates.push_back(SharedDict::RowTemplate{
          std::move(scored_tpls[idx].lhs),
          std::move(scored_tpls[idx].rhs),
          std::move(scored_tpls[idx].atoms)});
    }

    struct ScoredCell {
      std::int64_t gain;
      std::string val;
    };
    std::vector<ScoredCell> scored_cells;
    const std::uint32_t min_cell_freq = is_global ? 6U : (is_block0 ? 2U : 4U);
    const std::uint32_t min_cell_regs = (is_global && sample.size() >= 131072U) ? 3U : 1U;
    for (auto& [val, cs] : cell_stats) {
      if (cs.freq < min_cell_freq || cs.regions < min_cell_regs) continue;
      const auto ln = static_cast<std::int64_t>(val.size());
      const std::int64_t dict_cost = is_block0 ? 0LL : (ln + 4LL);
      const std::int64_t gain = static_cast<std::int64_t>(cs.freq - 1U) * (ln - 4LL) - dict_cost;
      if (gain >= (is_block0 ? 8 : 70)) {
        scored_cells.push_back(ScoredCell{gain, val});
      }
    }
    std::sort(scored_cells.begin(), scored_cells.end(),
              [](const ScoredCell& a, const ScoredCell& b) {
                if (a.gain != b.gain) return a.gain > b.gain;
                return a.val < b.val;
              });
    const std::size_t max_cells = is_global ? 640U : (is_block0 ? 1024U : 128U);
    std::unordered_map<std::string, bool> cell_seen;
    for (const auto& tp : d.templates) {
      if (tp.lhs.size() >= 10U && d.cells.size() < max_cells && cell_seen.emplace(tp.lhs, true).second) {
        d.cells.push_back(tp.lhs);
      }
    }
    for (auto& sc : scored_cells) {
      if (d.cells.size() >= max_cells) break;
      if (cell_seen.emplace(sc.val, true).second) {
        d.cells.push_back(std::move(sc.val));
      }
    }

    const std::size_t cap =
        is_block0 ? std::min<std::size_t>(shared_subtree_cap, 49152U)
                  : std::min<std::size_t>(shared_subtree_cap, is_global ? 12288U : 6144U);
    if (cap >= SharedSubtreeTable::kMinMatch) {
      d.subtree_arena.reserve(cap);
      d.subtree_idx.table.assign(
          SharedSubtreeTable::kSets * SharedSubtreeTable::kWays,
          SharedSubtreeTable::Entry{});

      struct ScoredSubtree {
        std::int64_t gain;
        std::string span;
      };
      std::vector<ScoredSubtree> scored_subs;
      const std::uint32_t min_sub_freq = is_global ? 4U : (is_block0 ? 2U : 3U);
      const std::uint32_t min_sub_regs = (is_global && sample.size() >= 131072U) ? 2U : 1U;
      for (auto& [sp, st] : cdc_sub_stats) {
        if (st.freq < min_sub_freq || st.regions < min_sub_regs) continue;
        if (cell_seen.find(sp) != cell_seen.end()) continue;
        const auto ln = static_cast<std::int64_t>(sp.size());
        const std::int64_t dict_cost = is_block0 ? 0LL : ln;
        const std::int64_t gain =
            static_cast<std::int64_t>(st.freq - 1U) * (ln - 5LL) - dict_cost;
        if (gain >= (is_block0 ? 14 : 36)) {
          scored_subs.push_back(ScoredSubtree{gain, sp});
        }
      }
      std::sort(scored_subs.begin(), scored_subs.end(),
                [](const ScoredSubtree& a, const ScoredSubtree& b) {
                  if (a.gain != b.gain) return a.gain > b.gain;
                  return a.span < b.span;
                });
      std::vector<std::string> ranked_cands;
      ranked_cands.reserve(scored_subs.size());
      for (auto& ss : scored_subs) ranked_cands.push_back(std::move(ss.span));

      auto append_dedup_candidates = [&](const std::vector<std::string>& cands) {
        for (const std::string& cv : cands) {
          if (d.subtree_arena.size() + SharedSubtreeTable::kMinMatch > cap) break;
          std::uint16_t dummy_off = 0;
          std::uint8_t hit_ln = 0;
          if (d.subtree_idx.find_best(d.subtree_arena, cv.data(), cv.size(),
                                      dummy_off, hit_ln) &&
              hit_ln >= std::min<std::size_t>(cv.size(), 48U)) {
            continue;
          }
          const std::size_t take = std::min<std::size_t>(cv.size(), cap - d.subtree_arena.size());
          if (take < SharedSubtreeTable::kMinMatch) break;
          const std::size_t prev_sz = d.subtree_arena.size();
          d.subtree_arena.insert(
              d.subtree_arena.end(),
              reinterpret_cast<const std::uint8_t*>(cv.data()),
              reinterpret_cast<const std::uint8_t*>(cv.data()) + take);
          const std::size_t lim = std::min<std::size_t>(d.subtree_arena.size(), 65535U);
          const std::size_t start_pos =
              (prev_sz >= SharedSubtreeTable::kMinMatch - 1U)
                  ? (prev_sz - (SharedSubtreeTable::kMinMatch - 1U))
                  : 0U;
          for (std::size_t pos = start_pos; pos + SharedSubtreeTable::kMinMatch <= lim; ++pos) {
            std::uint64_t lo8 = 0;
            std::uint32_t hi4 = 0;
            AnchorTable::unpack12(
                reinterpret_cast<const char*>(d.subtree_arena.data() + pos), lo8, hi4);
            const std::size_t sidx = AnchorTable::hash12(lo8, hi4) & SharedSubtreeTable::kMaskSets;
            std::size_t slot = SharedSubtreeTable::kWays;
            for (std::size_t w = 0; w < SharedSubtreeTable::kWays; ++w) {
              const auto& e = d.subtree_idx.table[sidx * SharedSubtreeTable::kWays + w];
              if (!e.valid) {
                slot = w;
                break;
              }
              if (e.lo8 == lo8 && e.hi4 == hi4) {
                slot = SharedSubtreeTable::kWays + 1U;
                break;
              }
            }
            if (slot < SharedSubtreeTable::kWays) {
              d.subtree_idx.table[sidx * SharedSubtreeTable::kWays + slot] =
                  SharedSubtreeTable::Entry{true, static_cast<std::uint16_t>(pos), lo8, hi4};
              d.subtree_idx.has_any = true;
            }
          }
        }
      };
      append_dedup_candidates(ranked_cands);
      // Fill remaining half-arena with high-value prefix expressions when CDC subtrees are sparse.
      if (is_block0 || d.subtree_arena.size() < cap / 2U) {
        append_dedup_candidates(expr_candidates);
      }
    }

    for (std::size_t idx = 0; idx < d.cells.size() && idx < 65535U; ++idx) {
      d.cell_to_idx.emplace(std::string_view(d.cells[idx]), static_cast<std::uint16_t>(idx));
    }
    for (std::size_t idx = 0; idx < d.templates.size(); ++idx) {
      d.tpl_by_lhs.emplace(std::string_view(d.templates[idx].lhs), static_cast<int>(idx));
    }
  }

  // Build representative packed column/raw stream to mine shared atoms & warm PPM-C sample.
  std::vector<std::uint8_t> packed_rep;
  const std::size_t max_rep_raw = std::min<std::size_t>(sample.size(), 262144U);
  packed_rep.reserve(max_rep_raw);

  if (mode == Mode::kSyntaxRewritePpmc || mode == Mode::kStructRewritePpmc) {
    std::size_t pos = 0;
    while (pos < max_rep_raw) {
      std::size_t end = std::min<std::size_t>(pos + 65536U, max_rep_raw);
      if (end < max_rep_raw) {
        std::size_t nl = end;
        while (nl > pos + 16384U && sample[nl - 1] != '\n') --nl;
        if (sample[nl - 1] == '\n') end = nl;
      }
      const auto chunk = sample.subspan(pos, end - pos);
      if (mode == Mode::kSyntaxRewritePpmc) {
        auto p5 = try_pack_syntax_jsonl(chunk, collect_struct ? &d : nullptr);
        if (p5) {
          packed_rep.insert(packed_rep.end(), p5->second.begin(), p5->second.end());
        } else {
          packed_rep.insert(packed_rep.end(), chunk.begin(), chunk.end());
        }
      } else {
        auto p4 = try_pack_structured_jsonl(chunk);
        if (p4) {
          packed_rep.insert(packed_rep.end(), p4->second.begin(), p4->second.end());
        } else {
          packed_rep.insert(packed_rep.end(), chunk.begin(), chunk.end());
        }
      }
      pos = end;
    }
  } else {
    packed_rep.assign(sample.begin(),
                      sample.begin() + static_cast<std::ptrdiff_t>(max_rep_raw));
  }

  const bool allow_m5 = (mode == Mode::kSyntaxRewritePpmc);
  d.tok = BijectiveMathTokenizer::mine(packed_rep, 192U, allow_m5, collect_struct);

  if (warm_ppmc && is_block0 && !packed_rep.empty()) {
    std::size_t start_col = 0;
    auto it_c0 = std::find(packed_rep.begin(), packed_rep.end(), static_cast<std::uint8_t>(0x02U));
    if (it_c0 != packed_rep.end() &&
        static_cast<std::size_t>(packed_rep.end() - it_c0) > 4096U) {
      start_col = static_cast<std::size_t>(it_c0 - packed_rep.begin()) + 1U;
    }
    const std::size_t rem = packed_rep.size() - start_col;
    const std::size_t take = std::min<std::size_t>(rem, 65536U);
    d.warm_col_sample.assign(packed_rep.begin() + static_cast<std::ptrdiff_t>(start_col),
                             packed_rep.begin() + static_cast<std::ptrdiff_t>(start_col + take));
  }

  if (d.tok.atoms().empty() && d.cells.empty() &&
      d.templates.empty() && d.subtree_arena.empty() && d.warm_col_sample.empty()) {
    return std::nullopt;
  }

  d.rebuild_indices(stream_max_trie_nodes);
  return d;
}

std::vector<std::uint8_t> serialize_shared_dict(const SharedDict& d) {
  std::vector<std::uint8_t> out;
  const auto tok_bytes = d.tok.serialize_dict();
  out.reserve(64 + tok_bytes.size() + d.subtree_arena.size());

  out.insert(out.end(), kSharedDictMagic.begin(), kSharedDictMagic.end());
  out.push_back(1U);  // dict_version = 1
  std::uint8_t dflags = 0;
  if (!d.cells.empty()) dflags |= 0x01U;
  if (!d.subtree_arena.empty()) dflags |= 0x02U;
  if (!d.templates.empty()) dflags |= 0x04U;
  out.push_back(dflags);

  out.insert(out.end(), tok_bytes.begin(), tok_bytes.end());

  if (d.cells.size() > 8192U) {
    throw std::invalid_argument("MARB: shared cell count exceeds 8192");
  }
  append_u16_le(out, static_cast<std::uint16_t>(d.cells.size()));
  for (const auto& cell : d.cells) {
    if (cell.size() > 16384U) {
      throw std::invalid_argument("MARB: shared cell length exceeds 16384");
    }
    append_u16_le(out, static_cast<std::uint16_t>(cell.size()));
    out.insert(out.end(),
               reinterpret_cast<const std::uint8_t*>(cell.data()),
               reinterpret_cast<const std::uint8_t*>(cell.data()) + cell.size());
  }

  if (d.templates.size() > 8192U) {
    throw std::invalid_argument("MARB: shared template count exceeds 8192");
  }
  append_u16_le(out, static_cast<std::uint16_t>(d.templates.size()));
  for (const auto& tp : d.templates) {
    if (tp.lhs.empty() || tp.lhs.size() > 16384U) {
      throw std::invalid_argument("MARB: invalid template lhs length");
    }
    append_u16_le(out, static_cast<std::uint16_t>(tp.lhs.size()));
    out.insert(out.end(),
               reinterpret_cast<const std::uint8_t*>(tp.lhs.data()),
               reinterpret_cast<const std::uint8_t*>(tp.lhs.data()) + tp.lhs.size());
  }
  for (const auto& tp : d.templates) {
    if (tp.rhs == tp.lhs) {
      append_u16_le(out, 0xFFFFU);
    } else {
      if (tp.rhs.size() > 16384U) {
        throw std::invalid_argument("MARB: invalid template rhs length");
      }
      append_u16_le(out, static_cast<std::uint16_t>(tp.rhs.size()));
      out.insert(out.end(),
                 reinterpret_cast<const std::uint8_t*>(tp.rhs.data()),
                 reinterpret_cast<const std::uint8_t*>(tp.rhs.data()) + tp.rhs.size());
    }
  }
  for (const auto& tp : d.templates) {
    if (tp.atoms.size() > 16384U) {
      throw std::invalid_argument("MARB: invalid template atoms length");
    }
    append_u16_le(out, static_cast<std::uint16_t>(tp.atoms.size()));
    out.insert(out.end(),
               reinterpret_cast<const std::uint8_t*>(tp.atoms.data()),
               reinterpret_cast<const std::uint8_t*>(tp.atoms.data()) + tp.atoms.size());
  }

  if (d.subtree_arena.size() > 65535U) {
    throw std::invalid_argument("MARB: shared subtree arena exceeds 65535");
  }
  append_u32_le(out, static_cast<std::uint32_t>(d.subtree_arena.size()));
  out.insert(out.end(), d.subtree_arena.begin(), d.subtree_arena.end());

  if (out.size() > kMaxSharedDictRawBytes) {
    throw std::invalid_argument("MARB: serialized shared dictionary exceeds cap");
  }
  return out;
}

SharedDict deserialize_shared_dict(std::span<const std::uint8_t> raw,
                                   std::uint8_t order,
                                   bool warm_ppmc,
                                   std::size_t stream_max_trie_nodes) {
  if (raw.size() < 14U || raw.size() > kMaxSharedDictRawBytes) {
    throw std::invalid_argument("MARB: invalid shared dictionary length");
  }
  if (std::memcmp(raw.data(), kSharedDictMagic.data(), 4) != 0) {
    throw std::invalid_argument("MARB: bad shared dictionary magic");
  }
  if (raw[4] != 1U || (raw[5] & ~0x07U) != 0) {
    throw std::invalid_argument("MARB: unsupported shared dictionary version or flags");
  }

  SharedDict d;
  d.order = order;
  d.warm_ppmc = warm_ppmc;

  auto [tok, off] = BijectiveMathTokenizer::deserialize_dict(raw, 6U);
  d.tok = std::move(tok);

  const std::uint16_t n_cells = read_u16_le(raw, off);
  off += 2U;
  if (n_cells > 8192U) {
    throw std::invalid_argument("MARB: shared dictionary cell count > 8192");
  }
  d.cells.reserve(n_cells);
  for (std::uint16_t i = 0; i < n_cells; ++i) {
    const std::uint16_t clen = read_u16_le(raw, off);
    off += 2U;
    if (clen == 0U || clen > 16384U || off + clen > raw.size()) {
      throw std::invalid_argument("MARB: invalid shared dictionary cell entry");
    }
    d.cells.emplace_back(reinterpret_cast<const char*>(raw.data() + off), clen);
    off += clen;
  }

  const std::uint16_t n_tpls = read_u16_le(raw, off);
  off += 2U;
  if (n_tpls > 8192U) {
    throw std::invalid_argument("MARB: shared dictionary template count > 8192");
  }
  d.templates.resize(n_tpls);
  for (std::uint16_t i = 0; i < n_tpls; ++i) {
    const std::uint16_t llen = read_u16_le(raw, off);
    off += 2U;
    if (llen == 0U || llen > 16384U || off + llen > raw.size()) {
      throw std::invalid_argument("MARB: invalid shared dictionary template lhs");
    }
    d.templates[i].lhs.assign(reinterpret_cast<const char*>(raw.data() + off), llen);
    off += llen;
  }
  for (std::uint16_t i = 0; i < n_tpls; ++i) {
    const std::uint16_t rlen = read_u16_le(raw, off);
    off += 2U;
    if (rlen == 0xFFFFU) {
      d.templates[i].rhs = d.templates[i].lhs;
    } else {
      if (rlen > 16384U || off + rlen > raw.size()) {
        throw std::invalid_argument("MARB: invalid shared dictionary template rhs");
      }
      d.templates[i].rhs.assign(reinterpret_cast<const char*>(raw.data() + off), rlen);
      off += rlen;
    }
  }
  for (std::uint16_t i = 0; i < n_tpls; ++i) {
    const std::uint16_t alen = read_u16_le(raw, off);
    off += 2U;
    if (alen > 16384U || off + alen > raw.size()) {
      throw std::invalid_argument("MARB: invalid shared dictionary template atoms");
    }
    d.templates[i].atoms.assign(reinterpret_cast<const char*>(raw.data() + off), alen);
    off += alen;
  }

  const std::uint32_t sub_len = read_u32_le(raw, off);
  off += 4U;
  if (sub_len > 65535U || off + sub_len != raw.size()) {
    throw std::invalid_argument("MARB: invalid shared dictionary subtree arena or trailing bytes");
  }
  d.subtree_arena.assign(raw.begin() + static_cast<std::ptrdiff_t>(off),
                         raw.begin() + static_cast<std::ptrdiff_t>(off + sub_len));

  d.rebuild_indices(stream_max_trie_nodes);
  return d;
}

SharedDict read_header_shared_dict(std::istream& in,
                                   std::uint8_t order,
                                   bool warm_ppmc,
                                   std::size_t stream_max_trie_nodes,
                                   std::size_t& out_io_bytes) {
  std::array<std::uint8_t, 12> dhdr{};
  read_exact(in, dhdr.data(), dhdr.size());
  const std::uint32_t dict_comp_len = read_u32_le(dhdr, 0);
  const std::uint32_t dict_raw_len = read_u32_le(dhdr, 4);
  const std::uint32_t dict_raw_crc = read_u32_le(dhdr, 8);
  if (dict_raw_len < 14U || dict_raw_len > kMaxSharedDictRawBytes) {
    throw std::invalid_argument("MARB: shared dictionary raw_len out of bounds");
  }
  if (dict_comp_len < 9U || dict_comp_len > dict_raw_len + 4096U) {
    throw std::invalid_argument("MARB: shared dictionary comp_len out of bounds");
  }
  std::vector<std::uint8_t> dcomp(dict_comp_len);
  read_exact(in, dcomp.data(), dict_comp_len);
  out_io_bytes = 12U + dict_comp_len;

  const auto draw = decompress_marc_frame(dcomp, dict_raw_len, 32768U);
  if (draw.size() != dict_raw_len || crc32_ieee(draw) != dict_raw_crc) {
    throw std::invalid_argument("MARB: shared dictionary CRC-32 or size mismatch");
  }
  return deserialize_shared_dict(draw, order, warm_ppmc, stream_max_trie_nodes);
}

std::vector<std::uint8_t> compress_marc_block_shared(
    std::span<const std::uint8_t> raw,
    Mode mode,
    std::uint8_t order,
    bool allow_passthrough,
    std::size_t max_trie_nodes,
    bool high_entropy_bailout,
    const SharedDict* shared) {
  if (shared == nullptr || mode == Mode::kRawPassthrough || mode == Mode::kStaticByteO0) {
    return compress_marc(raw, mode, order, allow_passthrough,
                         max_trie_nodes, high_entropy_bailout).first;
  }
  const std::size_t raw_len = raw.size();
  if (raw_len > kMaxU32) {
    throw std::invalid_argument("MARC: block raw_len exceeds uint32");
  }
  if (allow_passthrough && high_entropy_bailout && should_bypass_incompressible(raw)) {
    std::vector<std::uint8_t> passthrough;
    passthrough.reserve(9U + raw_len);
    passthrough.insert(passthrough.end(), kMagic.begin(), kMagic.end());
    passthrough.push_back(static_cast<std::uint8_t>(Mode::kRawPassthrough));
    append_u32_le(passthrough, static_cast<std::uint32_t>(raw_len));
    passthrough.insert(passthrough.end(), raw.begin(), raw.end());
    return passthrough;
  }

  const std::vector<PPMTrieNode>* init_arena =
      (shared->warm_ppmc && !shared->base_ppmc_arena.empty())
          ? &shared->base_ppmc_arena
          : nullptr;

  std::vector<std::uint8_t> archive;
  auto write_shared_hdr = [&](Mode m) {
    archive.insert(archive.end(), kSharedBlockMagic.begin(), kSharedBlockMagic.end());
    archive.push_back(static_cast<std::uint8_t>(m));
    append_u32_le(archive, static_cast<std::uint32_t>(raw_len));
  };

  if (mode == Mode::kMathAtomLaplace) {
    const auto tokens = shared->tok.encode(raw);
    const std::uint16_t vocab = shared->tok.vocab_size();
    std::unordered_map<LaplaceKey, std::vector<std::uint32_t>, LaplaceKeyHash> tables;
    std::vector<std::uint16_t> ctx;
    std::vector<std::uint32_t> cum(static_cast<std::size_t>(vocab) + 1U, 0U);
    IntArithEncoder enc(tokens.size() / 2U + 16U);

    for (std::uint16_t s : tokens) {
      LaplaceKey key;
      if (order > 0) {
        const std::size_t take = std::min<std::size_t>(order, ctx.size());
        key.len = static_cast<std::uint8_t>(take);
        for (std::size_t i = 0; i < take; ++i) {
          key.syms[i] = ctx[ctx.size() - take + i];
        }
      }
      auto [it, inserted] = tables.try_emplace(key);
      if (inserted) it->second.assign(vocab, 1U);
      auto& cnts = it->second;

      cum[0] = 0;
      for (std::uint16_t i = 0; i < vocab; ++i) cum[i + 1] = cum[i] + cnts[i];
      const std::uint32_t tot = cum[vocab];
      enc.encode_symbol(cum[s], cum[s + 1], tot);
      ++cnts[s];
      if (tot + 1U >= kMaxTotalFreq) {
        for (std::uint16_t i = 0; i < vocab; ++i) {
          cnts[i] = std::max<std::uint32_t>(1U, cnts[i] >> 1);
        }
      }
      if (order > 0) ctx.push_back(s);
    }
    const auto payload = enc.finish();
    archive.reserve(14U + payload.size());
    write_shared_hdr(Mode::kMathAtomLaplace);
    archive.push_back(order);
    append_u32_le(archive, static_cast<std::uint32_t>(tokens.size()));
    archive.insert(archive.end(), payload.begin(), payload.end());
  } else if (mode == Mode::kMathAtomPpmc) {
    const auto tokens = shared->tok.encode(raw);
    const auto [payload, _] =
        encode_ppmc_tokens(tokens, shared->tok.vocab_size(), order, max_trie_nodes, init_arena);
    archive.reserve(14U + payload.size());
    write_shared_hdr(Mode::kMathAtomPpmc);
    archive.push_back(order);
    append_u32_le(archive, static_cast<std::uint32_t>(tokens.size()));
    archive.insert(archive.end(), payload.begin(), payload.end());
  } else if (mode == Mode::kStructRewritePpmc) {
    auto packed = try_pack_structured_jsonl(raw);
    if (!packed) {
      return compress_marc_block_shared(raw, Mode::kMathAtomPpmc, order, allow_passthrough,
                                        max_trie_nodes, high_entropy_bailout, shared);
    }
    const auto& [schema_bytes, col_stream] = *packed;
    const ParsedSchema ps = parse_schema_header(schema_bytes, 0, raw_len, false);
    const std::size_t cp_off = schema_bytes.size() - ps.copy_params.size() - 4U;
    std::vector<std::uint8_t> comp_schema(schema_bytes.begin(),
                                          schema_bytes.begin() + static_cast<std::ptrdiff_t>(cp_off));
    if (ps.copy_params.size() >= 32U) {
      std::vector<std::uint16_t> cp_toks(ps.copy_params.begin(), ps.copy_params.end());
      const auto [cp_pay, _cpb] = encode_ppmc_tokens(cp_toks, 256U, 1U, 4096U);
      if (cp_pay.size() + 4U < ps.copy_params.size()) {
        append_u32_le(comp_schema, static_cast<std::uint32_t>(ps.copy_params.size()) | 0x80000000U);
        append_u32_le(comp_schema, static_cast<std::uint32_t>(cp_pay.size()));
        comp_schema.insert(comp_schema.end(), cp_pay.begin(), cp_pay.end());
      } else {
        comp_schema = schema_bytes;
      }
    } else {
      comp_schema = schema_bytes;
    }
    const auto tokens = shared->tok.encode(col_stream);
    const auto [payload, _] =
        encode_ppmc_tokens(tokens, shared->tok.vocab_size(), order, max_trie_nodes, init_arena);
    archive.reserve(14U + comp_schema.size() + payload.size());
    write_shared_hdr(Mode::kStructRewritePpmc);
    archive.push_back(order);
    append_u32_le(archive, static_cast<std::uint32_t>(tokens.size()));
    archive.insert(archive.end(), comp_schema.begin(), comp_schema.end());
    archive.insert(archive.end(), payload.begin(), payload.end());
  } else if (mode == Mode::kSyntaxRewritePpmc) {
    auto packed5 = try_pack_syntax_jsonl(raw, shared);
    if (!packed5) {
      return compress_marc_block_shared(raw, Mode::kMathAtomPpmc, order, allow_passthrough,
                                        max_trie_nodes, high_entropy_bailout, shared);
    }
    const auto& [schema_bytes, col_stream] = *packed5;
    const ParsedSchema ps = parse_schema_header(schema_bytes, 0, raw_len, true);
    const std::size_t cp_off = schema_bytes.size() - ps.copy_params.size() - 4U;
    std::vector<std::uint8_t> comp_schema(schema_bytes.begin(),
                                          schema_bytes.begin() + static_cast<std::ptrdiff_t>(cp_off));
    if (ps.copy_params.size() >= 32U) {
      std::vector<std::uint16_t> cp_toks(ps.copy_params.begin(), ps.copy_params.end());
      const auto [cp_pay, _cpb] = encode_ppmc_tokens(cp_toks, 256U, 1U, 4096U);
      if (cp_pay.size() + 4U < ps.copy_params.size()) {
        append_u32_le(comp_schema, static_cast<std::uint32_t>(ps.copy_params.size()) | 0x80000000U);
        append_u32_le(comp_schema, static_cast<std::uint32_t>(cp_pay.size()));
        comp_schema.insert(comp_schema.end(), cp_pay.begin(), cp_pay.end());
      } else {
        comp_schema = schema_bytes;
      }
    } else {
      comp_schema = schema_bytes;
    }
    const auto tokens = shared->tok.encode(col_stream);
    const auto [payload, _] =
        encode_ppmc_tokens(tokens, shared->tok.vocab_size(), order, max_trie_nodes, init_arena);
    archive.reserve(14U + comp_schema.size() + payload.size());
    write_shared_hdr(Mode::kSyntaxRewritePpmc);
    archive.push_back(order);
    append_u32_le(archive, static_cast<std::uint32_t>(tokens.size()));
    archive.insert(archive.end(), comp_schema.begin(), comp_schema.end());
    archive.insert(archive.end(), payload.begin(), payload.end());
  } else {
    throw std::invalid_argument("MARC: unsupported mode for shared block compression");
  }

  if (allow_passthrough && archive.size() >= raw_len + 9U) {
    archive.clear();
    archive.reserve(9U + raw_len);
    archive.insert(archive.end(), kMagic.begin(), kMagic.end());
    archive.push_back(static_cast<std::uint8_t>(Mode::kRawPassthrough));
    append_u32_le(archive, static_cast<std::uint32_t>(raw_len));
    archive.insert(archive.end(), raw.begin(), raw.end());
  }
  return archive;
}

std::vector<std::uint8_t> decompress_marc_block_shared(
    std::span<const std::uint8_t> archive,
    std::size_t max_output_bytes,
    std::size_t max_trie_nodes,
    const SharedDict* shared) {
  if (shared == nullptr) {
    throw std::invalid_argument("MARB: shared block encountered without shared dictionary");
  }
  if (archive.size() < 14U) {
    throw std::invalid_argument("MARB: truncated shared block header");
  }
  if (std::memcmp(archive.data(), kSharedBlockMagic.data(), 4) != 0) {
    throw std::invalid_argument("MARB: bad shared block magic");
  }
  const std::uint8_t mode_u8 = archive[4];
  const std::size_t raw_len = read_u32_le(archive, 5);
  if (raw_len > max_output_bytes) {
    throw std::invalid_argument("MARB: shared block raw_len exceeds max_output_bytes");
  }
  const std::uint8_t order = archive[9];
  const std::size_t n_tokens = read_u32_le(archive, 10);
  if (order > kMaxOrder) {
    throw std::invalid_argument("MARB: shared block order exceeds cap");
  }
  std::size_t offset = 14U;

  const std::vector<PPMTrieNode>* init_arena =
      (shared->warm_ppmc && !shared->base_ppmc_arena.empty())
          ? &shared->base_ppmc_arena
          : nullptr;

  if (mode_u8 == static_cast<std::uint8_t>(Mode::kMathAtomLaplace)) {
    if (n_tokens > raw_len || (raw_len == 0) != (n_tokens == 0) || offset >= archive.size()) {
      throw std::invalid_argument("MARB: invalid shared atom-laplace block");
    }
    const std::uint16_t vocab = shared->tok.vocab_size();
    IntArithDecoder dec(archive.subspan(offset));
    std::unordered_map<LaplaceKey, std::vector<std::uint32_t>, LaplaceKeyHash> tables;
    std::vector<std::uint16_t> ctx;
    std::vector<std::uint32_t> cum(static_cast<std::size_t>(vocab) + 1U, 0U);
    std::vector<std::uint16_t> tokens;
    tokens.reserve(n_tokens);

    for (std::size_t step = 0; step < n_tokens; ++step) {
      LaplaceKey key;
      if (order > 0) {
        const std::size_t take = std::min<std::size_t>(order, ctx.size());
        key.len = static_cast<std::uint8_t>(take);
        for (std::size_t i = 0; i < take; ++i) {
          key.syms[i] = ctx[ctx.size() - take + i];
        }
      }
      auto [it, inserted] = tables.try_emplace(key);
      if (inserted) it->second.assign(vocab, 1U);
      auto& cnts = it->second;

      cum[0] = 0;
      for (std::uint16_t i = 0; i < vocab; ++i) cum[i + 1] = cum[i] + cnts[i];
      const std::uint32_t tot = cum[vocab];
      const std::uint16_t s = dec.decode_symbol(cum);
      tokens.push_back(s);
      ++cnts[s];
      if (tot + 1U >= kMaxTotalFreq) {
        for (std::uint16_t i = 0; i < vocab; ++i) {
          cnts[i] = std::max<std::uint32_t>(1U, cnts[i] >> 1);
        }
      }
      if (order > 0) ctx.push_back(s);
    }
    auto out = shared->tok.decode(tokens, raw_len);
    if (out.size() != raw_len) {
      throw std::invalid_argument("MARB: shared block decoded length mismatch");
    }
    return out;
  }

  if (mode_u8 == static_cast<std::uint8_t>(Mode::kMathAtomPpmc)) {
    if (n_tokens > raw_len || (raw_len == 0) != (n_tokens == 0) || offset >= archive.size()) {
      throw std::invalid_argument("MARB: invalid shared atom-ppmc block");
    }
    const auto tokens = decode_ppmc_tokens(
        archive.subspan(offset), n_tokens, shared->tok.vocab_size(),
        order, max_trie_nodes, init_arena);
    auto out = shared->tok.decode(tokens, raw_len);
    if (out.size() != raw_len) {
      throw std::invalid_argument("MARB: shared block decoded length mismatch");
    }
    return out;
  }

  if (mode_u8 == static_cast<std::uint8_t>(Mode::kStructRewritePpmc) ||
      mode_u8 == static_cast<std::uint8_t>(Mode::kSyntaxRewritePpmc)) {
    const bool is_mode5 = (mode_u8 == static_cast<std::uint8_t>(Mode::kSyntaxRewritePpmc));
    if (raw_len == 0) {
      throw std::invalid_argument("MARB: Mode 4/5 invalid for empty block");
    }
    // Inspect schema prefix up to copy_params length field to detect compressed copy_params.
    if (offset + 6U > archive.size()) {
      throw std::invalid_argument("MARB: truncated shared schema header");
    }
    const std::size_t n_cols_peek = archive[offset + 4U];
    if (n_cols_peek == 0U || n_cols_peek > 64U) {
      throw std::invalid_argument("MARB: invalid column count in shared schema");
    }
    std::size_t scan = offset + 5U;
    for (std::size_t c = 0; c <= n_cols_peek; ++c) {
      const std::uint16_t sl = read_u16_le(archive, scan);
      scan += 2U + sl;
      if (scan > archive.size()) {
        throw std::invalid_argument("MARB: truncated separator in shared schema");
      }
    }
    if (scan >= archive.size()) {
      throw std::invalid_argument("MARB: truncated override flag in shared schema");
    }
    const std::uint8_t has_ov = archive[scan++];
    if (has_ov == 1U) {
      const std::uint16_t ol = read_u16_le(archive, scan);
      scan += 2U + ol;
    } else if (has_ov != 0U) {
      throw std::invalid_argument("MARB: invalid override flag in shared schema");
    }
    const std::uint32_t cp_hdr = read_u32_le(archive, scan);
    std::vector<std::uint8_t> expanded_schema_buf;
    std::size_t payload_start_off = 0;
    ParsedSchema schema;
    if ((cp_hdr & 0x80000000U) != 0) {
      const std::size_t cp_raw_len = cp_hdr & 0x7FFFFFFFU;
      const std::size_t cp_comp_len = read_u32_le(archive, scan + 4U);
      const std::size_t cp_pay_off = scan + 8U;
      const std::size_t max_cp = (is_mode5 ? 3ULL : 2ULL) * raw_len + 64ULL;
      if (cp_raw_len == 0U || cp_raw_len > max_cp || cp_comp_len == 0U ||
          cp_pay_off + cp_comp_len >= archive.size()) {
        throw std::invalid_argument("MARB: invalid compressed copy_params bounds");
      }
      const auto cp_toks = decode_ppmc_tokens(
          archive.subspan(cp_pay_off, cp_comp_len), cp_raw_len, 256U, 1U, 4096U);
      expanded_schema_buf.assign(archive.begin() + static_cast<std::ptrdiff_t>(offset),
                                 archive.begin() + static_cast<std::ptrdiff_t>(scan));
      append_u32_le(expanded_schema_buf, static_cast<std::uint32_t>(cp_raw_len));
      expanded_schema_buf.reserve(expanded_schema_buf.size() + cp_raw_len);
      for (const std::uint16_t t : cp_toks) {
        expanded_schema_buf.push_back(static_cast<std::uint8_t>(t));
      }
      schema = parse_schema_header(expanded_schema_buf, 0U, raw_len, is_mode5);
      payload_start_off = cp_pay_off + cp_comp_len;
    } else {
      schema = parse_schema_header(archive, offset, raw_len, is_mode5);
      payload_start_off = schema.next_offset;
    }

    const std::size_t max_col_bytes =
        2 * raw_len + static_cast<std::size_t>(schema.n_rows) * schema.n_cols +
        schema.n_cols + 64U;
    if (n_tokens == 0 || n_tokens > max_col_bytes || payload_start_off >= archive.size()) {
      throw std::invalid_argument("MARB: invalid shared structured block");
    }
    const auto tokens = decode_ppmc_tokens(
        archive.subspan(payload_start_off), n_tokens, shared->tok.vocab_size(),
        order, max_trie_nodes, init_arena);
    const auto col_stream = shared->tok.decode(tokens, max_col_bytes);
    auto out = is_mode5 ? unpack_syntax_jsonl(schema, col_stream, raw_len, shared)
                        : unpack_structured_jsonl(schema, col_stream, raw_len);
    if (out.size() != raw_len) {
      throw std::invalid_argument("MARB: shared block decoded length mismatch");
    }
    return out;
  }

  throw std::invalid_argument("MARB: unknown shared block inner mode");
}

std::vector<std::uint8_t> decompress_marc_block_any(
    std::span<const std::uint8_t> comp,
    std::size_t max_output_bytes,
    std::size_t max_trie_nodes,
    const SharedDict* shared) {
  if (comp.size() < 9U) {
    throw std::invalid_argument("MARB: truncated inner block");
  }
  if (std::memcmp(comp.data(), kMagic.data(), 4) == 0) {
    return decompress_marc_frame(comp, max_output_bytes, max_trie_nodes);
  }
  if (std::memcmp(comp.data(), kSharedBlockMagic.data(), 4) == 0) {
    return decompress_marc_block_shared(comp, max_output_bytes, max_trie_nodes, shared);
  }
  throw std::invalid_argument("MARB: unknown inner block magic");
}

}  // namespace

std::uint32_t crc32_ieee(std::span<const std::uint8_t> data,
                         std::uint32_t seed_crc) noexcept {
  std::uint32_t c = ~seed_crc;
  for (std::uint8_t b : data) {
    c = kCrc32Table[(c ^ b) & 0xFFU] ^ (c >> 8);
  }
  return ~c;
}

std::uint32_t crc32_combine(std::uint32_t crc1,
                            std::uint32_t crc2,
                            std::uint64_t len2) noexcept {
  if (len2 == 0) return crc1;

  // odd = single-bit zero-append operator T over GF(2)^32
  std::array<std::uint32_t, 32> even{};
  std::array<std::uint32_t, 32> odd{};
  odd[0] = 0xEDB88320U;
  std::uint32_t row = 1U;
  for (std::size_t n = 1; n < 32; ++n) {
    odd[n] = row;
    row <<= 1;
  }

  // even = T^2; then square to T^4; then T^8 (one full zero byte).
  gf2_matrix_square(even, odd);
  gf2_matrix_square(odd, even);

  do {
    gf2_matrix_square(even, odd);
    if ((len2 & 1ULL) != 0) crc1 = gf2_matrix_times(even, crc1);
    len2 >>= 1;
    if (len2 == 0) break;

    gf2_matrix_square(odd, even);
    if ((len2 & 1ULL) != 0) crc1 = gf2_matrix_times(odd, crc1);
    len2 >>= 1;
  } while (len2 != 0);

  return crc1 ^ crc2;
}

// ---------------- MARB v1 & v2.1 Multi-Block Streaming & Random-Access Reader

StreamMeta compress_marc_stream(std::istream& in,
                                std::ostream& out,
                                const StreamOptions& opts,
                                std::uint64_t declared_raw_bytes) {
  const auto t0 = std::chrono::steady_clock::now();
  if (opts.stream_version != kStreamVersionV1 && opts.stream_version != kStreamVersion) {
    throw std::invalid_argument("MARB: unsupported stream_version");
  }
  if (opts.order > kMaxOrder) {
    throw std::invalid_argument("MARB: context order exceeds kMaxOrder");
  }
  if (opts.block_bytes < kMinStreamBlockBytes || opts.block_bytes > kMaxStreamBlockBytes) {
    throw std::invalid_argument("MARB: block_bytes outside [256, 64 MiB]");
  }
  if (opts.max_trie_nodes > 0 && opts.max_trie_nodes < 512U) {
    throw std::invalid_argument("MARB: max_trie_nodes must be 0 or >= 512");
  }
  if (opts.max_trie_nodes > kMaxU32) {
    throw std::invalid_argument("MARB: max_trie_nodes exceeds uint32");
  }

  const bool is_v2 = (opts.stream_version == kStreamVersion);
  if (!is_v2 && opts.content_defined_chunking) {
    throw std::invalid_argument("MARB: content_defined_chunking requires stream_version == 2");
  }
  const bool use_cdc = is_v2 && opts.content_defined_chunking;
  const std::size_t cdc_max_chunk =
      std::min<std::size_t>(static_cast<std::size_t>(kMaxStreamBlockBytes),
                            2ULL * static_cast<std::size_t>(opts.block_bytes));
  const std::uint32_t hdr_block_bytes =
      use_cdc ? static_cast<std::uint32_t>(cdc_max_chunk) : opts.block_bytes;
  const std::size_t refill_target =
      use_cdc ? (cdc_max_chunk + kCdcNewlineSnapBytes)
              : static_cast<std::size_t>(opts.block_bytes);
  const bool has_known = (declared_raw_bytes != kUnknownStreamSize);

  std::vector<std::uint8_t> carry;
  carry.reserve(refill_target + 4096U);
  std::vector<std::uint8_t> io_buf(std::min<std::size_t>(refill_target, 65536U));
  bool hit_eof = false;

  auto read_next_from_in = [&]() -> std::vector<std::uint8_t> {
    while (!hit_eof && carry.size() < refill_target) {
      const std::size_t want =
          std::min<std::size_t>(io_buf.size(), refill_target - carry.size());
      in.read(reinterpret_cast<char*>(io_buf.data()), static_cast<std::streamsize>(want));
      const auto got = static_cast<std::size_t>(in.gcount());
      if (got == 0) {
        hit_eof = true;
        break;
      }
      carry.insert(carry.end(), io_buf.begin(), io_buf.begin() + static_cast<std::ptrdiff_t>(got));
    }
    if (carry.empty()) return {};

    if (!hit_eof && carry.size() == refill_target &&
        in.peek() == std::char_traits<char>::eof()) {
      hit_eof = true;
    }

    std::size_t split_len = 0;
    if (use_cdc) {
      split_len = find_cdc_split(carry, opts.block_bytes, cdc_max_chunk, opts.newline_align);
    } else {
      split_len = std::min<std::size_t>(carry.size(), opts.block_bytes);
      if (opts.newline_align && (!hit_eof || carry.size() > opts.block_bytes)) {
        const std::size_t min_split = (split_len * 3U) / 4U;
        for (std::size_t pos = split_len; pos > min_split; --pos) {
          if (carry[pos - 1] == '\n') {
            split_len = pos;
            break;
          }
        }
      }
    }

    std::vector<std::uint8_t> blk(carry.begin(),
                                  carry.begin() + static_cast<std::ptrdiff_t>(split_len));
    carry.erase(carry.begin(), carry.begin() + static_cast<std::ptrdiff_t>(split_len));
    return blk;
  };

  std::vector<std::vector<std::uint8_t>> prefetched_blocks;
  std::size_t prefetched_cursor = 0;
  auto next_raw_block = [&]() -> std::vector<std::uint8_t> {
    if (prefetched_cursor < prefetched_blocks.size()) {
      auto blk = std::move(prefetched_blocks[prefetched_cursor++]);
      return blk;
    }
    return read_next_from_in();
  };

  DictMode eff_dict_mode = is_v2 ? opts.dict_mode : DictMode::kNone;
  std::optional<SharedDict> shared_dict;
  std::vector<std::uint8_t> serialized_dict_hdr;
  std::size_t shared_dict_raw_len = 0;

  if (is_v2 && eff_dict_mode != DictMode::kNone) {
    if (eff_dict_mode == DictMode::kBlock0Seed) {
      auto blk0 = read_next_from_in();
      if (!blk0.empty()) {
        prefetched_blocks.push_back(std::move(blk0));
      } else {
        eff_dict_mode = DictMode::kNone;
      }
    } else if (eff_dict_mode == DictMode::kGlobalHeaderDict) {
      std::vector<std::uint8_t> strided_sample;
      bool seek_ok = false;
      const auto start_pos = in.tellg();
      if (start_pos != std::streampos(-1)) {
        in.clear();
        if (in.seekg(0, std::ios::end)) {
          const auto end_pos = in.tellg();
          if (end_pos != std::streampos(-1) && end_pos >= start_pos) {
            const auto span_len = static_cast<std::uint64_t>(end_pos - start_pos);
            in.seekg(start_pos);
            seek_ok = static_cast<bool>(in);
            if (seek_ok && span_len > 0) {
              constexpr std::uint64_t kFullScanCap = 8ULL * 1024ULL * 1024ULL;
              constexpr std::uint64_t kWin = 524288ULL;
              constexpr std::size_t kMaxWins = 8U;
              if (span_len <= kFullScanCap) {
                strided_sample.resize(static_cast<std::size_t>(span_len));
                read_exact(in, strided_sample.data(), strided_sample.size());
              } else {
                strided_sample.reserve(static_cast<std::size_t>(kWin * kMaxWins));
                std::vector<std::uint8_t> wbuf(static_cast<std::size_t>(kWin));
                for (std::size_t w = 0; w < kMaxWins; ++w) {
                  const std::uint64_t off = ((span_len - kWin) * w) / (kMaxWins - 1U);
                  in.seekg(start_pos + static_cast<std::streamoff>(off));
                  read_exact(in, wbuf.data(), wbuf.size());
                  std::size_t trim = 0;
                  if (w > 0) {
                    while (trim < 2048U && trim < wbuf.size() && wbuf[trim] != '\n') ++trim;
                    if (trim < wbuf.size() && wbuf[trim] == '\n') ++trim;
                    else trim = 0;
                  }
                  strided_sample.insert(strided_sample.end(),
                                        wbuf.begin() + static_cast<std::ptrdiff_t>(trim),
                                        wbuf.end());
                }
              }
              in.clear();
              in.seekg(start_pos);
            }
          } else {
            in.clear();
            in.seekg(start_pos);
          }
        } else {
          in.clear();
        }
      }

      if (!seek_ok) {
        // Non-seekable pipe fallback: buffer up to 4 blocks (~1 MiB) and sample across them.
        const std::size_t max_lookahead =
            std::max<std::size_t>(1U, (1024U * 1024U) / std::max<std::size_t>(opts.block_bytes, 1U));
        for (std::size_t k = 0; k < max_lookahead; ++k) {
          auto blk = read_next_from_in();
          if (blk.empty()) break;
          prefetched_blocks.push_back(std::move(blk));
        }
        for (const auto& b : prefetched_blocks) {
          if (strided_sample.size() >= 524288U) break;
          const std::size_t take = std::min<std::size_t>(b.size(), 524288U - strided_sample.size());
          strided_sample.insert(strided_sample.end(),
                                b.begin(), b.begin() + static_cast<std::ptrdiff_t>(take));
        }
      }

      shared_dict = mine_shared_dict(
          strided_sample, opts.mode, opts.order, eff_dict_mode,
          opts.warm_ppmc_from_dict, opts.shared_subtree_cap,
          opts.max_trie_nodes, opts.high_entropy_bailout);
      if (!shared_dict.has_value()) {
        eff_dict_mode = DictMode::kNone;
      }
    } else if (eff_dict_mode == DictMode::kAuto) {
      // Adaptive v2.4 selection with bounded 2-block lookahead (zero wire-format bump):
      for (std::size_t k = 0; k < 2U; ++k) {
        auto blk = read_next_from_in();
        if (blk.empty()) break;
        prefetched_blocks.push_back(std::move(blk));
      }
      if (prefetched_blocks.size() <= 1U &&
          in.peek() == std::char_traits<char>::eof()) {
        eff_dict_mode = DictMode::kNone;
      } else {
        auto first_line_schema = [](std::span<const std::uint8_t> buf)
            -> std::optional<std::vector<std::string_view>> {
          std::size_t eol = 0;
          while (eol < buf.size() && buf[eol] != '\n') ++eol;
          if (eol == 0 || eol >= buf.size()) return std::nullopt;
          auto sp = parse_jsonl_row_spans(buf.subspan(0, eol + 1U));
          if (!sp.has_value() || sp->seps.size() < 2U) return std::nullopt;
          return sp->seps;
        };
        auto last_line_schema = [](std::span<const std::uint8_t> buf)
            -> std::optional<std::vector<std::string_view>> {
          if (buf.empty()) return std::nullopt;
          std::size_t end = buf.size();
          if (buf[end - 1U] == '\n') --end;
          std::size_t beg = end;
          while (beg > 0 && buf[beg - 1U] != '\n') --beg;
          if (beg >= buf.size()) return std::nullopt;
          const std::size_t ln = std::min<std::size_t>(buf.size() - beg, end - beg + 1U);
          auto sp = parse_jsonl_row_spans(buf.subspan(beg, ln));
          if (!sp.has_value() || sp->seps.size() < 2U) return std::nullopt;
          return sp->seps;
        };
        const auto s0 = first_line_schema(prefetched_blocks.front());
        const auto s1 = last_line_schema(prefetched_blocks.back());
        bool same_schema = (s0.has_value() && s1.has_value() && s0->size() == s1->size());
        if (same_schema) {
          for (std::size_t c = 0; c + 1U < s0->size(); ++c) {
            if ((*s0)[c] != (*s1)[c]) {
              same_schema = false;
              break;
            }
          }
        }
        if (same_schema) {
          eff_dict_mode = DictMode::kBlock0Seed;
        } else {
          eff_dict_mode = DictMode::kPrefixHeaderDict;
          const std::size_t target_sample = 262144U;
          std::vector<std::uint8_t> prefix_sample;
          prefix_sample.reserve(target_sample);
          for (const auto& b : prefetched_blocks) {
            const std::size_t take =
                std::min<std::size_t>(b.size(), target_sample - prefix_sample.size());
            prefix_sample.insert(prefix_sample.end(),
                                 b.begin(), b.begin() + static_cast<std::ptrdiff_t>(take));
            if (prefix_sample.size() >= target_sample) break;
          }
          shared_dict = mine_shared_dict(
              prefix_sample, opts.mode, opts.order, eff_dict_mode,
              opts.warm_ppmc_from_dict, opts.shared_subtree_cap,
              opts.max_trie_nodes, opts.high_entropy_bailout);
          if (!shared_dict.has_value()) eff_dict_mode = DictMode::kNone;
        }
      }
    } else {
      // Single-pass bounded lookahead (kAtomsOnly or kPrefixHeaderDict): read Block 0 (+ Block 1 if small).
      const std::size_t target_sample = 262144U;
      std::size_t buffered_bytes = 0;
      while (buffered_bytes < target_sample && prefetched_blocks.size() < 4U) {
        auto blk = read_next_from_in();
        if (blk.empty()) break;
        buffered_bytes += blk.size();
        prefetched_blocks.push_back(std::move(blk));
        if (opts.block_bytes >= target_sample) break;
      }
      if (prefetched_blocks.size() <= 1U &&
          in.peek() == std::char_traits<char>::eof()) {
        // Single-block stream: omit redundant MSHD header dictionary completely!
        eff_dict_mode = DictMode::kNone;
      } else {
        std::vector<std::uint8_t> prefix_sample;
        prefix_sample.reserve(std::min<std::size_t>(buffered_bytes, target_sample));
        for (const auto& b : prefetched_blocks) {
          const std::size_t take =
              std::min<std::size_t>(b.size(), target_sample - prefix_sample.size());
          prefix_sample.insert(prefix_sample.end(),
                               b.begin(), b.begin() + static_cast<std::ptrdiff_t>(take));
          if (prefix_sample.size() >= target_sample) break;
        }
        shared_dict = mine_shared_dict(
            prefix_sample, opts.mode, opts.order, eff_dict_mode,
            opts.warm_ppmc_from_dict, opts.shared_subtree_cap,
            opts.max_trie_nodes, opts.high_entropy_bailout);
        if (!shared_dict.has_value()) {
          eff_dict_mode = DictMode::kNone;
        }
      }
    }

    if (shared_dict.has_value() && eff_dict_mode != DictMode::kBlock0Seed) {
      const auto raw_dict = serialize_shared_dict(*shared_dict);
      shared_dict_raw_len = raw_dict.size();
      const std::uint32_t dict_crc = crc32_ieee(raw_dict);
      const auto [dict_comp, _dmeta] =
          compress_marc(raw_dict, Mode::kMathAtomPpmc, 3, true, 32768U, false);
      serialized_dict_hdr.reserve(12U + dict_comp.size());
      append_u32_le(serialized_dict_hdr, static_cast<std::uint32_t>(dict_comp.size()));
      append_u32_le(serialized_dict_hdr, static_cast<std::uint32_t>(raw_dict.size()));
      append_u32_le(serialized_dict_hdr, dict_crc);
      serialized_dict_hdr.insert(serialized_dict_hdr.end(), dict_comp.begin(), dict_comp.end());
    }
  }

  std::uint8_t flags = 0;
  if (has_known) flags |= kStreamFlagKnownTotal;
  if (opts.newline_align) flags |= kStreamFlagNewlineAlign;
  if (opts.high_entropy_bailout) flags |= kStreamFlagHighEntropy;
  if (is_v2) {
    if (opts.warm_ppmc_from_dict && eff_dict_mode != DictMode::kNone) {
      flags |= kStreamFlagWarmPpmc;
    }
    if (!serialized_dict_hdr.empty()) {
      flags |= kStreamFlagHasHeaderDict;
    }
    flags |= static_cast<std::uint8_t>((static_cast<std::uint8_t>(eff_dict_mode) & 0x07U) << 5);
  }

  std::vector<std::uint8_t> hdr;
  hdr.reserve(24U + serialized_dict_hdr.size());
  hdr.insert(hdr.end(), kStreamMagic.begin(), kStreamMagic.end());
  hdr.push_back(opts.stream_version);
  hdr.push_back(static_cast<std::uint8_t>(opts.mode));
  hdr.push_back(opts.order);
  hdr.push_back(flags);
  append_u32_le(hdr, hdr_block_bytes);
  append_u32_le(hdr, static_cast<std::uint32_t>(opts.max_trie_nodes));
  append_u64_le(hdr, declared_raw_bytes);
  hdr.insert(hdr.end(), serialized_dict_hdr.begin(), serialized_dict_hdr.end());
  write_exact(out, hdr.data(), hdr.size());

  std::uint64_t archive_bytes = hdr.size();
  std::uint64_t total_raw = 0;
  std::uint32_t stream_crc = 0;
  std::size_t total_blocks = 0;
  std::size_t passthrough_blocks = 0;
  std::size_t dedup_blocks = 0;

  const std::size_t n_workers = std::max<std::size_t>(1U, std::min<std::size_t>(opts.threads, 32U));
  const std::size_t batch_cap = (n_workers == 1U) ? 1U : (n_workers * 2U);

  // Bounded write-once canonical block table for depth-1 exact deduplication.
  const std::size_t max_dedup_slots =
      (is_v2 && opts.dedup_identical_blocks) ? max_dedup_slots_for_block(hdr_block_bytes) : 0U;
  struct CanonicalEntry {
    std::uint32_t block_index = 0;
    std::uint32_t raw_crc = 0;
    std::vector<std::uint8_t> raw;
  };
  std::vector<CanonicalEntry> canon_slots;
  canon_slots.reserve(max_dedup_slots);

  struct IndexRecord {
    std::uint64_t raw_offset = 0;
    std::uint64_t archive_payload_offset = 0;
    std::uint32_t raw_len = 0;
    std::uint32_t comp_len_and_flag = 0;
    std::uint32_t raw_crc = 0;
    std::uint32_t aux_info = 0;
  };
  std::vector<IndexRecord> index_records;
  bool index_overflowed = (opts.max_index_entries == 0U);

  struct EncodedBlock {
    std::uint32_t raw_len = 0;
    std::uint32_t raw_crc = 0;
    std::vector<std::uint8_t> comp;
    bool was_passthrough = false;
    bool is_dedup = false;
    std::uint32_t ref_block_index = 0;
    std::uint8_t inner_mode = 0;
    std::exception_ptr err;
  };

  for (;;) {
    std::vector<std::vector<std::uint8_t>> raw_batch;
    raw_batch.reserve(batch_cap);
    for (std::size_t i = 0; i < batch_cap; ++i) {
      auto blk = next_raw_block();
      if (blk.empty()) break;
      raw_batch.push_back(std::move(blk));
    }
    if (raw_batch.empty()) break;

    // If Block0Seed and this is the very first batch, derive shared_dict from raw_batch[0] BEFORE
    // launching parallel workers so blocks 1..batch-1 in the same batch already use it!
    const bool batch_has_global_block0 = (total_blocks == 0U);
    if (is_v2 && eff_dict_mode == DictMode::kBlock0Seed && batch_has_global_block0) {
      shared_dict = mine_shared_dict(
          raw_batch[0], opts.mode, opts.order, DictMode::kBlock0Seed,
          opts.warm_ppmc_from_dict, opts.shared_subtree_cap,
          opts.max_trie_nodes, opts.high_entropy_bailout);
    }

    std::vector<EncodedBlock> enc_batch(raw_batch.size());

    // Pre-pass (deterministic sequential): assign canonical dedup slots & mark exact matches.
    for (std::size_t s = 0; s < raw_batch.size(); ++s) {
      const auto& rblk = raw_batch[s];
      const auto global_bidx = static_cast<std::uint32_t>(total_blocks + s);
      const std::uint32_t rcrc = crc32_ieee(rblk);
      enc_batch[s].raw_len = static_cast<std::uint32_t>(rblk.size());
      enc_batch[s].raw_crc = rcrc;

      if (max_dedup_slots > 0U) {
        bool matched = false;
        for (const auto& ce : canon_slots) {
          if (ce.raw_crc == rcrc && ce.raw.size() == rblk.size() &&
              std::memcmp(ce.raw.data(), rblk.data(), rblk.size()) == 0) {
            enc_batch[s].is_dedup = true;
            enc_batch[s].ref_block_index = ce.block_index;
            enc_batch[s].comp.clear();
            append_u32_le(enc_batch[s].comp, ce.block_index);
            matched = true;
            break;
          }
        }
        if (!matched && canon_slots.size() < max_dedup_slots) {
          canon_slots.push_back(CanonicalEntry{global_bidx, rcrc, rblk});
        }
      }
    }

    auto encode_one = [&](std::size_t slot) {
      if (enc_batch[slot].is_dedup) return;
      try {
        const auto& rblk = raw_batch[slot];
        const bool is_block0_seed_self =
            (eff_dict_mode == DictMode::kBlock0Seed && batch_has_global_block0 && slot == 0U);
        const SharedDict* sd =
            (!is_block0_seed_self && shared_dict.has_value()) ? &(*shared_dict) : nullptr;
        auto comp = compress_marc_block_shared(
            rblk, opts.mode, opts.order, opts.allow_passthrough,
            opts.max_trie_nodes, opts.high_entropy_bailout, sd);
        enc_batch[slot].inner_mode = (comp.size() >= 5U) ? comp[4] : 0U;
        enc_batch[slot].was_passthrough =
            (comp.size() >= 5U && std::memcmp(comp.data(), kMagic.data(), 4) == 0 && comp[4] == 0U);
        enc_batch[slot].comp = std::move(comp);
      } catch (...) {
        enc_batch[slot].err = std::current_exception();
      }
    };

    if (n_workers == 1U || raw_batch.size() == 1U) {
      for (std::size_t s = 0; s < raw_batch.size(); ++s) encode_one(s);
    } else {
      std::atomic<std::size_t> next_slot{0};
      const std::size_t spawn = std::min(n_workers, raw_batch.size());
      std::vector<std::jthread> pool;
      pool.reserve(spawn);
      for (std::size_t w = 0; w < spawn; ++w) {
        pool.emplace_back([&]() {
          for (;;) {
            const std::size_t s = next_slot.fetch_add(1U, std::memory_order_relaxed);
            if (s >= raw_batch.size()) break;
            encode_one(s);
          }
        });
      }
    }

    for (auto& eb : enc_batch) {
      if (eb.err) std::rethrow_exception(eb.err);
      const std::uint32_t comp_field =
          eb.is_dedup ? (kCompFlagDedupRef | kDedupPayloadBytes)
                      : static_cast<std::uint32_t>(eb.comp.size());
      std::array<std::uint8_t, 12> bhdr{};
      bhdr[0] = static_cast<std::uint8_t>(eb.raw_len & 0xFFU);
      bhdr[1] = static_cast<std::uint8_t>((eb.raw_len >> 8) & 0xFFU);
      bhdr[2] = static_cast<std::uint8_t>((eb.raw_len >> 16) & 0xFFU);
      bhdr[3] = static_cast<std::uint8_t>((eb.raw_len >> 24) & 0xFFU);
      bhdr[4] = static_cast<std::uint8_t>(comp_field & 0xFFU);
      bhdr[5] = static_cast<std::uint8_t>((comp_field >> 8) & 0xFFU);
      bhdr[6] = static_cast<std::uint8_t>((comp_field >> 16) & 0xFFU);
      bhdr[7] = static_cast<std::uint8_t>((comp_field >> 24) & 0xFFU);
      bhdr[8] = static_cast<std::uint8_t>(eb.raw_crc & 0xFFU);
      bhdr[9] = static_cast<std::uint8_t>((eb.raw_crc >> 8) & 0xFFU);
      bhdr[10] = static_cast<std::uint8_t>((eb.raw_crc >> 16) & 0xFFU);
      bhdr[11] = static_cast<std::uint8_t>((eb.raw_crc >> 24) & 0xFFU);

      write_exact(out, bhdr.data(), bhdr.size());
      write_exact(out, eb.comp.data(), eb.comp.size());

      if (is_v2 && !index_overflowed) {
        if (index_records.size() < opts.max_index_entries) {
          index_records.push_back(IndexRecord{
              total_raw,
              archive_bytes + 12ULL,
              eb.raw_len,
              comp_field,
              eb.raw_crc,
              eb.is_dedup ? eb.ref_block_index : static_cast<std::uint32_t>(eb.inner_mode)});
        } else {
          index_overflowed = true;
          std::vector<IndexRecord>().swap(index_records);
        }
      }

      archive_bytes += 12ULL + eb.comp.size();
      total_raw += eb.raw_len;
      stream_crc = crc32_combine(stream_crc, eb.raw_crc, eb.raw_len);
      ++total_blocks;
      if (eb.was_passthrough) ++passthrough_blocks;
      if (eb.is_dedup) ++dedup_blocks;
    }
  }

  if (has_known && total_raw != declared_raw_bytes) {
    throw std::invalid_argument("MARB: actual input length differed from declared_raw_bytes");
  }

  std::size_t index_bytes = 0;
  bool wrote_footer_index = false;
  if (!is_v2) {
    std::vector<std::uint8_t> footer;
    footer.reserve(16U);
    append_u32_le(footer, 0U);
    append_u64_le(footer, total_raw);
    append_u32_le(footer, stream_crc);
    write_exact(out, footer.data(), footer.size());
    archive_bytes += footer.size();
  } else {
    // 4-byte EOF block sentinel (raw_len == 0)
    std::array<std::uint8_t, 4> eof_sentinel{0, 0, 0, 0};
    write_exact(out, eof_sentinel.data(), eof_sentinel.size());
    archive_bytes += 4ULL;

    std::uint64_t index_offset = 0;
    std::uint32_t index_crc = 0;
    if (!index_overflowed && total_blocks <= kMaxU32) {
      wrote_footer_index = true;
      index_offset = archive_bytes;
      std::vector<std::uint8_t> ibuf;
      ibuf.reserve(index_records.size() * 32U);
      for (const auto& ir : index_records) {
        append_u64_le(ibuf, ir.raw_offset);
        append_u64_le(ibuf, ir.archive_payload_offset);
        append_u32_le(ibuf, ir.raw_len);
        append_u32_le(ibuf, ir.comp_len_and_flag);
        append_u32_le(ibuf, ir.raw_crc);
        append_u32_le(ibuf, ir.aux_info);
      }
      index_crc = crc32_ieee(ibuf);
      write_exact(out, ibuf.data(), ibuf.size());
      index_bytes = ibuf.size();
      archive_bytes += ibuf.size();
    }

    // 32-byte MARB v2 trailer ending with "BMF2"
    std::vector<std::uint8_t> trailer;
    trailer.reserve(32U);
    append_u64_le(trailer, total_raw);
    append_u32_le(trailer, stream_crc);
    append_u32_le(trailer, total_blocks <= kMaxU32 ? static_cast<std::uint32_t>(total_blocks)
                                                   : 0xFFFFFFFFU);
    append_u64_le(trailer, index_offset);
    append_u32_le(trailer, index_crc);
    trailer.insert(trailer.end(), kStreamFooterMagic.begin(), kStreamFooterMagic.end());
    write_exact(out, trailer.data(), trailer.size());
    archive_bytes += trailer.size();
  }

  StreamMeta meta;
  meta.mode = mode_label_base(opts.mode, opts.order) +
              (is_v2 ? dict_mode_suffix(eff_dict_mode,
                                        opts.warm_ppmc_from_dict && eff_dict_mode != DictMode::kNone) +
                           (use_cdc ? "+cdc" : "")
                     : "+v1");
  meta.raw_bytes = total_raw;
  meta.archive_bytes = archive_bytes;
  meta.blocks = total_blocks;
  meta.passthrough_blocks = passthrough_blocks;
  meta.dedup_blocks = dedup_blocks;
  meta.shared_dict_bytes = serialized_dict_hdr.size();
  meta.shared_dict_raw_bytes = shared_dict_raw_len;
  meta.index_bytes = index_bytes;
  meta.has_footer_index = wrote_footer_index;
  meta.stream_crc32 = stream_crc;
  const double denom = static_cast<double>(std::max<std::uint64_t>(total_raw, 1ULL));
  meta.bpb_total = (static_cast<double>(archive_bytes) * 8.0) / denom;
  meta.ratio_vs_raw = static_cast<double>(total_raw) /
                      static_cast<double>(std::max<std::uint64_t>(archive_bytes, 1ULL));
  const auto t1 = std::chrono::steady_clock::now();
  meta.encode_s = std::chrono::duration<double>(t1 - t0).count();
  return meta;
}

std::uint64_t decompress_marc_stream(std::istream& in,
                                     std::ostream& out,
                                     std::size_t threads,
                                     std::uint64_t max_output_bytes) {
  std::array<std::uint8_t, 24> hdr{};
  read_exact(in, hdr.data(), hdr.size());
  if (std::memcmp(hdr.data(), kStreamMagic.data(), 4) != 0) {
    throw std::invalid_argument("MARB: bad stream magic bytes");
  }
  const std::uint8_t ver = hdr[4];
  const std::uint8_t mode_u8 = hdr[5];
  const std::uint8_t order = hdr[6];
  const std::uint8_t flags = hdr[7];
  if (ver != kStreamVersionV1 && ver != kStreamVersion) {
    throw std::invalid_argument("MARB: unsupported stream version");
  }
  if (mode_u8 > static_cast<std::uint8_t>(Mode::kSyntaxRewritePpmc) || order > kMaxOrder) {
    throw std::invalid_argument("MARB: invalid mode or order in stream header");
  }
  if (ver == kStreamVersionV1 && (flags & ~0x07U) != 0) {
    throw std::invalid_argument("MARB: unknown flags in v1 stream header");
  }
  const std::uint8_t dict_mode_u8 = (ver == kStreamVersion) ? ((flags >> 5) & 0x07U) : 0U;
  if (dict_mode_u8 > static_cast<std::uint8_t>(DictMode::kGlobalHeaderDict)) {
    throw std::invalid_argument("MARB: unknown DictMode in v2 stream header");
  }
  const auto dmode = static_cast<DictMode>(dict_mode_u8);
  const bool warm_ppmc = (ver == kStreamVersion) && ((flags & kStreamFlagWarmPpmc) != 0);
  const bool has_hdr_dict = (ver == kStreamVersion) && ((flags & kStreamFlagHasHeaderDict) != 0);
  const bool high_entropy = ((flags & kStreamFlagHighEntropy) != 0);

  const std::uint32_t block_bytes = read_u32_le(hdr, 8);
  const std::uint32_t max_trie_nodes = read_u32_le(hdr, 12);
  const std::uint64_t declared_total = read_u64_le(hdr, 16);
  if (block_bytes < kMinStreamBlockBytes || block_bytes > kMaxStreamBlockBytes) {
    throw std::invalid_argument("MARB: invalid block_bytes in stream header");
  }
  if (max_trie_nodes > 0 && max_trie_nodes < 512U) {
    throw std::invalid_argument("MARB: invalid max_trie_nodes in stream header");
  }
  const bool has_known = ((flags & kStreamFlagKnownTotal) != 0);
  if (has_known && declared_total > max_output_bytes) {
    throw std::invalid_argument("MARB: declared stream length exceeds max_output_bytes");
  }

  std::optional<SharedDict> shared_dict;
  std::uint64_t running_archive_pos = 24ULL;
  if (has_hdr_dict) {
    if (dmode == DictMode::kNone || dmode == DictMode::kBlock0Seed) {
      throw std::invalid_argument("MARB: unexpected header dictionary for DictMode");
    }
    std::size_t dict_io = 0;
    shared_dict = read_header_shared_dict(in, order, warm_ppmc, max_trie_nodes, dict_io);
    running_archive_pos += dict_io;
  }

  const std::size_t n_workers = std::max<std::size_t>(1U, std::min<std::size_t>(threads, 32U));
  const std::size_t batch_cap = (n_workers == 1U) ? 1U : (n_workers * 2U);
  const std::size_t max_dedup_slots = (ver == kStreamVersion) ? max_dedup_slots_for_block(block_bytes) : 0U;

  struct RetainedBlock {
    std::uint32_t block_index = 0;
    std::uint32_t raw_crc = 0;
    std::vector<std::uint8_t> raw;
  };
  std::vector<RetainedBlock> canon_slots;
  canon_slots.reserve(max_dedup_slots);

  struct CompBlock {
    std::size_t global_index = 0;
    std::uint32_t raw_len = 0;
    std::uint32_t expected_crc = 0;
    bool is_dedup = false;
    std::uint32_t ref_block_index = 0;
    std::vector<std::uint8_t> comp;
  };
  struct DecBlock {
    std::vector<std::uint8_t> raw;
    std::exception_ptr err;
  };

  std::uint64_t running_raw = 0;
  std::uint32_t running_crc = 0;
  std::size_t next_block_idx = 0;
  bool saw_eof_sentinel = false;

  while (!saw_eof_sentinel) {
    std::vector<CompBlock> batch;
    batch.reserve(batch_cap);

    // If Block0Seed and block 0 has not been decoded yet, read ONLY block 0 in batch 0 so
    // shared_dict is derived before decoding blocks 1..N-1 in parallel.
    const std::size_t cur_cap =
        (dmode == DictMode::kBlock0Seed && next_block_idx == 0U) ? 1U : batch_cap;

    for (std::size_t i = 0; i < cur_cap; ++i) {
      std::array<std::uint8_t, 4> len_buf{};
      if (!read_exact_or_eof(in, len_buf.data(), 4)) {
        throw std::invalid_argument("MARB: truncated stream before EOF footer");
      }
      running_archive_pos += 4ULL;
      const std::uint32_t raw_len = read_u32_le(len_buf, 0);
      if (raw_len == 0U) {
        saw_eof_sentinel = true;
        break;
      }
      if (raw_len > block_bytes) {
        throw std::invalid_argument("MARB: block raw_len exceeds stream block_bytes");
      }
      if (running_raw > max_output_bytes ||
          raw_len > max_output_bytes - running_raw) {
        throw std::invalid_argument("MARB: decoded stream exceeds max_output_bytes");
      }

      std::array<std::uint8_t, 8> rest_hdr{};
      read_exact(in, rest_hdr.data(), 8);
      running_archive_pos += 8ULL;
      const std::uint32_t comp_field = read_u32_le(rest_hdr, 0);
      const std::uint32_t raw_crc = read_u32_le(rest_hdr, 4);

      if ((comp_field & kCompFlagDedupRef) != 0) {
        if (ver != kStreamVersion || comp_field != (kCompFlagDedupRef | kDedupPayloadBytes)) {
          throw std::invalid_argument("MARB: invalid dedup block descriptor");
        }
        std::array<std::uint8_t, 4> ref_buf{};
        read_exact(in, ref_buf.data(), 4);
        running_archive_pos += 4ULL;
        const std::uint32_t ref_idx = read_u32_le(ref_buf, 0);
        if (ref_idx >= next_block_idx) {
          throw std::invalid_argument("MARB: forward or self dedup block reference");
        }
        running_raw += raw_len;
        batch.push_back(CompBlock{next_block_idx++, raw_len, raw_crc, true, ref_idx, {}});
      } else {
        const std::uint32_t comp_len = comp_field;
        if (comp_len < 9U || comp_len > static_cast<std::uint64_t>(raw_len) + 65536ULL) {
          throw std::invalid_argument("MARB: invalid compressed block length");
        }
        std::vector<std::uint8_t> comp(comp_len);
        read_exact(in, comp.data(), comp_len);
        running_archive_pos += comp_len;
        running_raw += raw_len;
        batch.push_back(CompBlock{next_block_idx++, raw_len, raw_crc, false, 0, std::move(comp)});
      }
    }

    if (!batch.empty()) {
      std::vector<DecBlock> dec_batch(batch.size());
      auto decode_one = [&](std::size_t slot) {
        try {
          const auto& cb = batch[slot];
          if (cb.is_dedup) return;
          const SharedDict* sd =
              (cb.global_index == 0U && dmode == DictMode::kBlock0Seed)
                  ? nullptr
                  : (shared_dict.has_value() ? &(*shared_dict) : nullptr);
          auto raw = decompress_marc_block_any(cb.comp, cb.raw_len, max_trie_nodes, sd);
          if (raw.size() != cb.raw_len) {
            throw std::invalid_argument("MARB: block decoded length mismatch");
          }
          const std::uint32_t got_crc = crc32_ieee(raw);
          if (got_crc != cb.expected_crc) {
            throw std::invalid_argument("MARB: block CRC-32 checksum mismatch");
          }
          dec_batch[slot].raw = std::move(raw);
        } catch (...) {
          dec_batch[slot].err = std::current_exception();
        }
      };

      if (n_workers == 1U || batch.size() == 1U) {
        for (std::size_t s = 0; s < batch.size(); ++s) decode_one(s);
      } else {
        std::atomic<std::size_t> next_slot{0};
        const std::size_t spawn = std::min(n_workers, batch.size());
        std::vector<std::jthread> pool;
        pool.reserve(spawn);
        for (std::size_t w = 0; w < spawn; ++w) {
          pool.emplace_back([&]() {
            for (;;) {
              const std::size_t s = next_slot.fetch_add(1U, std::memory_order_relaxed);
              if (s >= batch.size()) break;
              decode_one(s);
            }
          });
        }
      }

      for (std::size_t s = 0; s < batch.size(); ++s) {
        if (dec_batch[s].err) std::rethrow_exception(dec_batch[s].err);
        const auto& cb = batch[s];
        if (cb.is_dedup) {
          const RetainedBlock* hit = nullptr;
          for (const auto& ce : canon_slots) {
            if (ce.block_index == cb.ref_block_index) {
              hit = &ce;
              break;
            }
          }
          if (hit == nullptr || hit->raw.size() != cb.raw_len ||
              hit->raw_crc != cb.expected_crc) {
            throw std::invalid_argument("MARB: invalid or uncached canonical dedup target");
          }
          dec_batch[s].raw = hit->raw;
        } else {
          if (cb.global_index == 0U && dmode == DictMode::kBlock0Seed) {
            shared_dict = mine_shared_dict(
                dec_batch[s].raw, static_cast<Mode>(mode_u8), order,
                DictMode::kBlock0Seed, warm_ppmc, kDefaultSharedSubtreeCap,
                max_trie_nodes, high_entropy);
          }
          if (canon_slots.size() < max_dedup_slots) {
            bool dup = false;
            for (const auto& ce : canon_slots) {
              if (ce.raw_crc == cb.expected_crc && ce.raw == dec_batch[s].raw) {
                dup = true;
                break;
              }
            }
            if (!dup) {
              canon_slots.push_back(
                  RetainedBlock{static_cast<std::uint32_t>(cb.global_index),
                                cb.expected_crc,
                                dec_batch[s].raw});
            }
          }
        }
        write_exact(out, dec_batch[s].raw.data(), dec_batch[s].raw.size());
        running_crc = crc32_combine(running_crc, cb.expected_crc, cb.raw_len);
      }
    }
  }

  if (ver == kStreamVersionV1) {
    std::array<std::uint8_t, 12> foot{};
    read_exact(in, foot.data(), 12);
    const std::uint64_t final_total = read_u64_le(foot, 0);
    const std::uint32_t expected_stream_crc = read_u32_le(foot, 8);
    if (final_total != running_raw) {
      throw std::invalid_argument("MARB: footer total_raw_bytes mismatch");
    }
    if (has_known && declared_total != running_raw) {
      throw std::invalid_argument("MARB: header declared_raw_bytes mismatch");
    }
    if (expected_stream_crc != running_crc) {
      throw std::invalid_argument("MARB: stream CRC-32 checksum mismatch");
    }
  } else {
    // Remaining tail is either 32 bytes (no footer index) or (next_block_idx * 32 + 32) bytes.
    // Streaming reader consumes it sequentially in bounded chunks without seeking!
    std::array<std::uint8_t, 32> first_chunk{};
    read_exact(in, first_chunk.data(), 32);
    if (in.peek() == std::char_traits<char>::eof()) {
      if (std::memcmp(first_chunk.data() + 28, kStreamFooterMagic.data(), 4) != 0) {
        throw std::invalid_argument("MARB: bad v2 footer magic");
      }
      const std::uint64_t final_total = read_u64_le(first_chunk, 0);
      const std::uint32_t expected_stream_crc = read_u32_le(first_chunk, 8);
      const std::uint64_t idx_off = read_u64_le(first_chunk, 16);
      if (idx_off != 0ULL) {
        throw std::invalid_argument("MARB: truncated v2 footer index");
      }
      if (final_total != running_raw || expected_stream_crc != running_crc) {
        throw std::invalid_argument("MARB: v2 footer integrity mismatch");
      }
    } else {
      // Stream has a footer index of next_block_idx * 32 bytes followed by 32-byte trailer.
      if (next_block_idx == 0U) {
        throw std::invalid_argument("MARB: unexpected bytes after empty v2 trailer");
      }
      std::uint32_t idx_crc = crc32_ieee(first_chunk);
      std::array<std::uint8_t, 32> rec{};
      for (std::size_t b = 1; b < next_block_idx; ++b) {
        read_exact(in, rec.data(), 32);
        idx_crc = crc32_ieee(rec, idx_crc);
      }
      std::array<std::uint8_t, 32> trailer{};
      read_exact(in, trailer.data(), 32);
      if (std::memcmp(trailer.data() + 28, kStreamFooterMagic.data(), 4) != 0) {
        throw std::invalid_argument("MARB: bad v2 footer magic");
      }
      const std::uint64_t final_total = read_u64_le(trailer, 0);
      const std::uint32_t expected_stream_crc = read_u32_le(trailer, 8);
      const std::uint32_t expected_blocks = read_u32_le(trailer, 12);
      const std::uint64_t expected_idx_off = read_u64_le(trailer, 16);
      const std::uint32_t expected_idx_crc = read_u32_le(trailer, 24);
      if (final_total != running_raw || expected_stream_crc != running_crc ||
          expected_blocks != next_block_idx || expected_idx_off != running_archive_pos ||
          expected_idx_crc != idx_crc) {
        throw std::invalid_argument("MARB: v2 footer index or stream CRC mismatch");
      }
    }
    if (has_known && declared_total != running_raw) {
      throw std::invalid_argument("MARB: header declared_raw_bytes mismatch");
    }
  }

  if (in.peek() != std::char_traits<char>::eof()) {
    throw std::invalid_argument("MARB: unconsumed trailing bytes after stream footer");
  }
  return running_raw;
}

std::pair<std::vector<std::uint8_t>, StreamMeta> compress_marc_framed(
    std::span<const std::uint8_t> raw,
    const StreamOptions& opts) {
  SpanInputStreamBuf sbuf(raw);
  std::istream iss(&sbuf);
  std::ostringstream oss(std::ios::binary);
  auto meta = compress_marc_stream(iss, oss, opts, static_cast<std::uint64_t>(raw.size()));
  const std::string arc_s = oss.str();
  std::vector<std::uint8_t> arc(reinterpret_cast<const std::uint8_t*>(arc_s.data()),
                                reinterpret_cast<const std::uint8_t*>(arc_s.data()) + arc_s.size());
  return {std::move(arc), std::move(meta)};
}

// ------------------------------------------------------------ MarbRandomReader

struct MarbRandomReader::Impl {
  std::istream* in = nullptr;
  std::uint64_t max_stream_output = kDefaultMaxStreamOutputBytes;
  std::uint8_t version = kStreamVersion;
  Mode mode = Mode::kSyntaxRewritePpmc;
  std::uint8_t order = 3;
  DictMode dict_mode = DictMode::kNone;
  bool warm_ppmc = false;
  bool high_entropy = false;
  std::uint32_t block_bytes = kDefaultStreamBlockBytes;
  std::uint32_t max_trie_nodes = 0;
  std::uint64_t total_raw_bytes = 0;
  std::uint32_t stream_crc32 = 0;
  std::optional<SharedDict> shared_dict;
  std::vector<StreamBlockInfo> blocks;
  std::size_t metadata_bytes = 0;
  std::size_t last_io_bytes = 0;
  bool block0_seed_ready = false;
};

MarbRandomReader::MarbRandomReader(std::istream& in,
                                   std::uint64_t max_stream_output_bytes)
    : impl_(std::make_unique<Impl>()) {
  impl_->in = &in;
  impl_->max_stream_output = max_stream_output_bytes;

  in.clear();
  if (!in.seekg(0, std::ios::end)) {
    throw std::invalid_argument("MARB: MarbRandomReader requires a seekable std::istream");
  }
  const auto end_pos = in.tellg();
  if (end_pos == std::streampos(-1) || static_cast<std::uint64_t>(end_pos) < 40ULL) {
    throw std::invalid_argument("MARB: truncated stream archive");
  }
  const auto file_size = static_cast<std::uint64_t>(end_pos);
  in.seekg(0, std::ios::beg);

  std::array<std::uint8_t, 24> hdr{};
  read_exact(in, hdr.data(), 24);
  impl_->metadata_bytes = 24U;
  if (std::memcmp(hdr.data(), kStreamMagic.data(), 4) != 0) {
    throw std::invalid_argument("MARB: bad stream magic bytes");
  }
  impl_->version = hdr[4];
  const std::uint8_t mode_u8 = hdr[5];
  impl_->order = hdr[6];
  const std::uint8_t flags = hdr[7];
  if (impl_->version != kStreamVersionV1 && impl_->version != kStreamVersion) {
    throw std::invalid_argument("MARB: unsupported stream version");
  }
  if (mode_u8 > static_cast<std::uint8_t>(Mode::kSyntaxRewritePpmc) || impl_->order > kMaxOrder) {
    throw std::invalid_argument("MARB: invalid mode or order");
  }
  impl_->mode = static_cast<Mode>(mode_u8);
  if (impl_->version == kStreamVersionV1 && (flags & ~0x07U) != 0) {
    throw std::invalid_argument("MARB: unknown flags in v1 stream header");
  }
  const std::uint8_t dmode_u8 = (impl_->version == kStreamVersion) ? ((flags >> 5) & 0x07U) : 0U;
  if (dmode_u8 > static_cast<std::uint8_t>(DictMode::kGlobalHeaderDict)) {
    throw std::invalid_argument("MARB: unknown DictMode");
  }
  impl_->dict_mode = static_cast<DictMode>(dmode_u8);
  impl_->warm_ppmc = (impl_->version == kStreamVersion) && ((flags & kStreamFlagWarmPpmc) != 0);
  impl_->high_entropy = ((flags & kStreamFlagHighEntropy) != 0);
  const bool has_hdr_dict =
      (impl_->version == kStreamVersion) && ((flags & kStreamFlagHasHeaderDict) != 0);
  const bool has_known = ((flags & kStreamFlagKnownTotal) != 0);

  impl_->block_bytes = read_u32_le(hdr, 8);
  impl_->max_trie_nodes = read_u32_le(hdr, 12);
  const std::uint64_t declared_total = read_u64_le(hdr, 16);
  if (impl_->block_bytes < kMinStreamBlockBytes || impl_->block_bytes > kMaxStreamBlockBytes) {
    throw std::invalid_argument("MARB: invalid block_bytes");
  }
  if (impl_->max_trie_nodes > 0 && impl_->max_trie_nodes < 512U) {
    throw std::invalid_argument("MARB: invalid max_trie_nodes");
  }
  if (has_known && declared_total > max_stream_output_bytes) {
    throw std::invalid_argument("MARB: declared stream length exceeds max_output_bytes");
  }

  std::uint64_t first_block_off = 24ULL;
  if (has_hdr_dict) {
    if (impl_->dict_mode == DictMode::kNone || impl_->dict_mode == DictMode::kBlock0Seed) {
      throw std::invalid_argument("MARB: unexpected header dictionary");
    }
    std::size_t dict_io = 0;
    impl_->shared_dict = read_header_shared_dict(
        in, impl_->order, impl_->warm_ppmc, impl_->max_trie_nodes, dict_io);
    impl_->metadata_bytes += dict_io;
    first_block_off += dict_io;
  }

  // Fast O(1)-seek footer index load for MARB v2 when footer index is present.
  bool loaded_from_footer = false;
  if (impl_->version == kStreamVersion) {
    if (file_size < first_block_off + 36ULL) {
      throw std::invalid_argument("MARB: truncated v2 archive");
    }
    in.seekg(static_cast<std::streamoff>(file_size - 32ULL), std::ios::beg);
    std::array<std::uint8_t, 32> trailer{};
    read_exact(in, trailer.data(), 32);
    impl_->metadata_bytes += 32U;
    if (std::memcmp(trailer.data() + 28, kStreamFooterMagic.data(), 4) != 0) {
      throw std::invalid_argument("MARB: bad v2 footer magic");
    }
    impl_->total_raw_bytes = read_u64_le(trailer, 0);
    impl_->stream_crc32 = read_u32_le(trailer, 8);
    const std::uint32_t block_count = read_u32_le(trailer, 12);
    const std::uint64_t idx_off = read_u64_le(trailer, 16);
    const std::uint32_t expected_idx_crc = read_u32_le(trailer, 24);

    if (impl_->total_raw_bytes > max_stream_output_bytes) {
      throw std::invalid_argument("MARB: footer total_raw_bytes exceeds max_output_bytes");
    }
    if (has_known && declared_total != impl_->total_raw_bytes) {
      throw std::invalid_argument("MARB: header vs footer total_raw_bytes mismatch");
    }

    if (idx_off != 0ULL || block_count == 0U) {
      const std::uint64_t idx_bytes = static_cast<std::uint64_t>(block_count) * 32ULL;
      if (block_count == 0U) {
        if (idx_off != 0ULL && idx_off + 32ULL != file_size) {
          throw std::invalid_argument("MARB: invalid empty v2 footer index offset");
        }
        if (impl_->total_raw_bytes != 0ULL || impl_->stream_crc32 != 0U) {
          throw std::invalid_argument("MARB: non-zero CRC or length on 0-block stream");
        }
        loaded_from_footer = true;
      } else {
        if (idx_bytes > 64ULL * 1024ULL * 1024ULL ||
            idx_off < first_block_off + 4ULL ||
            idx_off + idx_bytes + 32ULL != file_size) {
          throw std::invalid_argument("MARB: invalid v2 footer index bounds");
        }
        in.seekg(static_cast<std::streamoff>(idx_off), std::ios::beg);
        std::vector<std::uint8_t> ibuf(static_cast<std::size_t>(idx_bytes));
        read_exact(in, ibuf.data(), ibuf.size());
        impl_->metadata_bytes += ibuf.size();
        if (crc32_ieee(ibuf) != expected_idx_crc) {
          throw std::invalid_argument("MARB: v2 footer index CRC-32 mismatch");
        }
        impl_->blocks.reserve(block_count);
        std::uint64_t running_raw = 0;
        std::uint32_t running_crc = 0;
        for (std::size_t b = 0; b < block_count; ++b) {
          const std::size_t base = b * 32U;
          const std::uint64_t r_off = read_u64_le(ibuf, base);
          const std::uint64_t a_off = read_u64_le(ibuf, base + 8U);
          const std::uint32_t r_len = read_u32_le(ibuf, base + 16U);
          const std::uint32_t c_fld = read_u32_le(ibuf, base + 20U);
          const std::uint32_t r_crc = read_u32_le(ibuf, base + 24U);
          const std::uint32_t aux = read_u32_le(ibuf, base + 28U);
          if (r_off != running_raw || r_len == 0U || r_len > impl_->block_bytes) {
            throw std::invalid_argument("MARB: corrupted block offset/length in footer index");
          }
          const bool is_dedup = ((c_fld & kCompFlagDedupRef) != 0);
          const std::uint32_t c_len = is_dedup ? kDedupPayloadBytes : c_fld;
          if (!is_dedup && (c_len < 9U || c_len > static_cast<std::uint64_t>(r_len) + 65536ULL)) {
            throw std::invalid_argument("MARB: corrupted comp_len in footer index");
          }
          if (a_off < first_block_off + 12ULL || a_off + c_len + 4ULL > idx_off) {
            throw std::invalid_argument("MARB: corrupted archive_payload_offset in footer index");
          }
          if (is_dedup && (aux >= b || impl_->blocks[aux].is_dedup_ref ||
                           impl_->blocks[aux].raw_len != r_len ||
                           impl_->blocks[aux].raw_crc32 != r_crc)) {
            throw std::invalid_argument("MARB: invalid dedup reference in footer index");
          }
          impl_->blocks.push_back(StreamBlockInfo{
              b,
              r_off,
              a_off,
              r_len,
              c_len,
              r_crc,
              is_dedup ? impl_->blocks[aux].inner_mode : static_cast<std::uint8_t>(aux & 0xFFU),
              is_dedup,
              is_dedup ? aux : 0U});
          running_raw += r_len;
          running_crc = crc32_combine(running_crc, r_crc, r_len);
        }
        if (running_raw != impl_->total_raw_bytes || running_crc != impl_->stream_crc32) {
          throw std::invalid_argument("MARB: footer index disagrees with stream trailer");
        }
        loaded_from_footer = true;
      }
    }
  }

  // Fallback header-skip scan (for MARB v1 or MARB v2 when max_index_entries omitted footer index).
  if (!loaded_from_footer) {
    in.clear();
    in.seekg(static_cast<std::streamoff>(first_block_off), std::ios::beg);
    std::uint64_t off = first_block_off;
    std::uint64_t raw_off = 0;
    std::uint32_t running_crc = 0;

    for (std::size_t bidx = 0;; ++bidx) {
      if (off + 4ULL > file_size) {
        throw std::invalid_argument("MARB: truncated block header");
      }
      std::array<std::uint8_t, 4> lbuf{};
      read_exact(in, lbuf.data(), 4);
      impl_->metadata_bytes += 4U;
      const std::uint32_t raw_len = read_u32_le(lbuf, 0);
      if (raw_len == 0U) {
        if (impl_->version == kStreamVersionV1) {
          if (off + 16ULL != file_size) {
            throw std::invalid_argument("MARB: invalid v1 EOF footer size or trailing bytes");
          }
          std::array<std::uint8_t, 12> foot{};
          read_exact(in, foot.data(), 12);
          impl_->metadata_bytes += 12U;
          impl_->total_raw_bytes = read_u64_le(foot, 0);
          impl_->stream_crc32 = read_u32_le(foot, 8);
          if (impl_->total_raw_bytes != raw_off || impl_->stream_crc32 != running_crc ||
              impl_->total_raw_bytes > max_stream_output_bytes ||
              (has_known && declared_total != raw_off)) {
            throw std::invalid_argument("MARB: v1 footer integrity mismatch");
          }
        } else {
          if (off + 36ULL != file_size) {
            throw std::invalid_argument("MARB: unexpected trailing bytes on unindexed v2 stream");
          }
          if (impl_->total_raw_bytes != raw_off || impl_->stream_crc32 != running_crc) {
            throw std::invalid_argument("MARB: unindexed v2 footer integrity mismatch");
          }
        }
        break;
      }

      if (raw_len > impl_->block_bytes || off + 12ULL > file_size) {
        throw std::invalid_argument("MARB: invalid block header");
      }
      std::array<std::uint8_t, 8> rbuf{};
      read_exact(in, rbuf.data(), 8);
      impl_->metadata_bytes += 8U;
      const std::uint32_t c_fld = read_u32_le(rbuf, 0);
      const std::uint32_t raw_crc = read_u32_le(rbuf, 4);
      const bool is_dedup = ((c_fld & kCompFlagDedupRef) != 0);
      if (is_dedup) {
        if (impl_->version != kStreamVersion || c_fld != (kCompFlagDedupRef | kDedupPayloadBytes) ||
            off + 16ULL > file_size) {
          throw std::invalid_argument("MARB: invalid dedup block header");
        }
        std::array<std::uint8_t, 4> ref_b{};
        read_exact(in, ref_b.data(), 4);
        impl_->metadata_bytes += 4U;
        const std::uint32_t ref_idx = read_u32_le(ref_b, 0);
        if (ref_idx >= bidx || impl_->blocks[ref_idx].is_dedup_ref ||
            impl_->blocks[ref_idx].raw_len != raw_len ||
            impl_->blocks[ref_idx].raw_crc32 != raw_crc) {
          throw std::invalid_argument("MARB: invalid dedup target in scan");
        }
        impl_->blocks.push_back(StreamBlockInfo{
            bidx, raw_off, off + 12ULL, raw_len, kDedupPayloadBytes, raw_crc,
            impl_->blocks[ref_idx].inner_mode, true, ref_idx});
        off += 16ULL;
      } else {
        const std::uint32_t comp_len = c_fld;
        if (comp_len < 9U || comp_len > static_cast<std::uint64_t>(raw_len) + 65536ULL ||
            off + 12ULL + comp_len > file_size) {
          throw std::invalid_argument("MARB: invalid block payload bounds");
        }
        std::array<std::uint8_t, 5> peek5{};
        read_exact(in, peek5.data(), 5);
        impl_->metadata_bytes += 5U;
        in.seekg(static_cast<std::streamoff>(off + 12ULL + comp_len), std::ios::beg);
        impl_->blocks.push_back(StreamBlockInfo{
            bidx, raw_off, off + 12ULL, raw_len, comp_len, raw_crc, peek5[4], false, 0U});
        off += 12ULL + comp_len;
      }
      raw_off += raw_len;
      running_crc = crc32_combine(running_crc, raw_crc, raw_len);
    }
  }
}

MarbRandomReader::~MarbRandomReader() = default;
MarbRandomReader::MarbRandomReader(MarbRandomReader&&) noexcept = default;
MarbRandomReader& MarbRandomReader::operator=(MarbRandomReader&&) noexcept = default;

std::size_t MarbRandomReader::block_count() const noexcept { return impl_->blocks.size(); }
std::uint64_t MarbRandomReader::total_raw_bytes() const noexcept { return impl_->total_raw_bytes; }
std::uint8_t MarbRandomReader::stream_version() const noexcept { return impl_->version; }
DictMode MarbRandomReader::dict_mode() const noexcept { return impl_->dict_mode; }
const std::vector<StreamBlockInfo>& MarbRandomReader::blocks() const noexcept {
  return impl_->blocks;
}
std::size_t MarbRandomReader::metadata_bytes_loaded() const noexcept {
  return impl_->metadata_bytes;
}
std::size_t MarbRandomReader::last_read_io_bytes() const noexcept {
  return impl_->last_io_bytes;
}
bool MarbRandomReader::seed_cached() const noexcept { return impl_->block0_seed_ready; }

std::vector<std::uint8_t> MarbRandomReader::read_block(
    std::size_t block_index,
    std::size_t max_block_output_bytes) {
  impl_->last_io_bytes = 0;
  if (block_index >= impl_->blocks.size()) {
    throw std::out_of_range("MARB: block_index out of range");
  }
  const auto& req = impl_->blocks[block_index];
  if (req.raw_len > max_block_output_bytes) {
    throw std::invalid_argument("MARB: block raw_len exceeds max_block_output_bytes");
  }
  const std::size_t target_idx = req.is_dedup_ref ? req.ref_block_index : block_index;
  const auto& target = impl_->blocks[target_idx];
  if (target.is_dedup_ref) {
    throw std::invalid_argument("MARB: chained dedup reference forbidden");
  }

  auto fetch_and_decode = [&](std::size_t idx, const SharedDict* sd) -> std::vector<std::uint8_t> {
    const auto& bi = impl_->blocks[idx];
    impl_->in->clear();
    if (!impl_->in->seekg(static_cast<std::streamoff>(bi.archive_payload_offset), std::ios::beg)) {
      throw std::runtime_error("MARB: seekg failed during random block read");
    }
    std::vector<std::uint8_t> comp(bi.comp_len);
    read_exact(*impl_->in, comp.data(), bi.comp_len);
    impl_->last_io_bytes += bi.comp_len;
    auto raw = decompress_marc_block_any(comp, bi.raw_len, impl_->max_trie_nodes, sd);
    if (raw.size() != bi.raw_len || crc32_ieee(raw) != bi.raw_crc32) {
      throw std::invalid_argument("MARB: random-access block CRC-32 mismatch");
    }
    return raw;
  };

  if (impl_->dict_mode == DictMode::kBlock0Seed) {
    if (target_idx == 0U) {
      auto raw0 = fetch_and_decode(0U, nullptr);
      if (!impl_->block0_seed_ready) {
        impl_->shared_dict = mine_shared_dict(
            raw0, impl_->mode, impl_->order, DictMode::kBlock0Seed,
            impl_->warm_ppmc, kDefaultSharedSubtreeCap,
            impl_->max_trie_nodes, impl_->high_entropy);
        impl_->block0_seed_ready = true;
      }
      return raw0;
    }
    if (!impl_->block0_seed_ready) {
      if (impl_->blocks[0].raw_len > max_block_output_bytes) {
        throw std::invalid_argument("MARB: Block0Seed raw_len exceeds max_block_output_bytes");
      }
      const auto raw0 = fetch_and_decode(0U, nullptr);
      impl_->shared_dict = mine_shared_dict(
          raw0, impl_->mode, impl_->order, DictMode::kBlock0Seed,
          impl_->warm_ppmc, kDefaultSharedSubtreeCap,
          impl_->max_trie_nodes, impl_->high_entropy);
      impl_->block0_seed_ready = true;
    }
  }

  const SharedDict* sd = impl_->shared_dict.has_value() ? &(*impl_->shared_dict) : nullptr;
  return fetch_and_decode(target_idx, sd);
}

std::vector<std::uint8_t> MarbRandomReader::read_raw_slice(std::uint64_t raw_offset,
                                                           std::size_t length) {
  impl_->last_io_bytes = 0;
  if (raw_offset > impl_->total_raw_bytes ||
      length > impl_->total_raw_bytes - raw_offset) {
    throw std::out_of_range("MARB: slice [raw_offset, raw_offset + length) out of bounds");
  }
  if (length == 0U) return {};

  auto it = std::upper_bound(
      impl_->blocks.begin(), impl_->blocks.end(), raw_offset,
      [](std::uint64_t pos, const StreamBlockInfo& b) { return pos < b.raw_offset; });
  std::size_t bidx = static_cast<std::size_t>((it - impl_->blocks.begin()) - 1);

  std::vector<std::uint8_t> out;
  out.reserve(length);
  std::size_t total_io = 0;
  std::uint64_t cur_off = raw_offset;
  std::size_t rem = length;

  while (rem > 0U && bidx < impl_->blocks.size()) {
    const auto blk = read_block(bidx);
    total_io += impl_->last_io_bytes;
    const auto& bi = impl_->blocks[bidx];
    const auto local_off = static_cast<std::size_t>(cur_off - bi.raw_offset);
    const std::size_t take = std::min<std::size_t>(rem, blk.size() - local_off);
    out.insert(out.end(),
               blk.begin() + static_cast<std::ptrdiff_t>(local_off),
               blk.begin() + static_cast<std::ptrdiff_t>(local_off + take));
    cur_off += take;
    rem -= take;
    ++bidx;
  }
  impl_->last_io_bytes = total_io;
  return out;
}

std::vector<StreamBlockInfo> inspect_marc_stream_blocks(
    std::span<const std::uint8_t> archive) {
  SpanInputStreamBuf sbuf(archive);
  std::istream iss(&sbuf);
  MarbRandomReader reader(iss);
  return reader.blocks();
}

std::vector<std::uint8_t> decompress_marc_stream_block(
    std::span<const std::uint8_t> archive,
    std::size_t block_index) {
  SpanInputStreamBuf sbuf(archive);
  std::istream iss(&sbuf);
  MarbRandomReader reader(iss);
  return reader.read_block(block_index);
}

}  // namespace ax::marc
