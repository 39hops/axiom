#include "ax/core/marc.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string_view>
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
std::size_t match_candidate_atom(std::span<const std::uint8_t> s, std::size_t i) noexcept {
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

  // Branch 7: \x00[\x80-\x8f] | \x00[\x10-\x1f]
  if (b == 0x00) {
    if (i + 1 < n) {
      const std::uint8_t t = s[i + 1];
      if ((t >= 0x80 && t <= 0x8F) || (t >= 0x10 && t <= 0x1F)) {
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
                                 std::uint16_t sym) {
  const std::int32_t existing = arena[parent_idx].find_child(sym);
  if (existing >= 0) return existing;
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

std::pair<std::vector<std::uint8_t>, double> encode_ppmc_tokens(
    std::span<const std::uint16_t> tokens,
    std::uint16_t vocab,
    std::uint8_t max_order) {
  IntArithEncoder enc(tokens.size() / 2 + 16);
  double ideal_bits = 0.0;

  std::vector<PPMTrieNode> arena;
  arena.reserve(std::min<std::size_t>(tokens.size() * 2 + 16, 262144));
  arena.emplace_back();  // root = order 0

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
    for (std::size_t d = 0; d <= max_k; ++d) {
      if (d >= matched_k) {
        arena[cur_nid].bump(s);
      }
      if (d < max_k) {
        cur_nid = get_or_create_child(arena, cur_nid, ctx_ring[d]);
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
    std::uint8_t max_order) {
  IntArithDecoder dec(payload);
  std::vector<PPMTrieNode> arena;
  arena.reserve(std::min<std::size_t>(n_tokens * 2 + 16, 262144));
  arena.emplace_back();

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
    for (std::size_t d = 0; d <= max_k; ++d) {
      if (d >= matched_k) {
        arena[cur_nid].bump(sym_u16);
      }
      if (d < max_k) {
        cur_nid = get_or_create_child(arena, cur_nid, ctx_ring[d]);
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
                                 std::size_t raw_len) {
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
  for (std::size_t i = 0; i <= s.n_cols; ++i) {
    const std::uint16_t slen = read_u16_le(buf, offset);
    offset += 2;
    if (offset + slen > buf.size()) {
      throw std::invalid_argument("MARC: truncated separator bytes in schema");
    }
    s.seps.push_back(buf.subspan(offset, slen));
    offset += slen;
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
  if ((cp_len & 1U) != 0 || cp_len > 2 * raw_len) {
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
    std::span<const std::uint8_t> stream, std::size_t max_atoms) {
  std::unordered_map<std::vector<std::uint8_t>, std::uint32_t, ByteVecHash> counts;
  for (std::size_t i = 0; i < stream.size();) {
    const std::size_t end = match_candidate_atom(stream, i);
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
    bool allow_passthrough) {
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
    auto [payload, ideal_bits] = encode_ppmc_tokens(tokens, tok.vocab_size(), order);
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
      return compress_marc(raw, Mode::kMathAtomPpmc, order, allow_passthrough);
    }
    const auto& [schema_bytes, col_stream] = *packed;
    auto tok = BijectiveMathTokenizer::mine(col_stream);
    auto tokens = tok.encode(col_stream);
    auto [payload, ideal_bits] = encode_ppmc_tokens(tokens, tok.vocab_size(), order);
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

std::vector<std::uint8_t> decompress_marc(std::span<const std::uint8_t> archive,
                                          std::size_t max_output_bytes) {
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
                                     tok.vocab_size(), order);
    auto out = tok.decode(tokens, raw_len);
    if (out.size() != raw_len) {
      throw std::invalid_argument("MARC: decoded length mismatch");
    }
    return out;
  }

  if (mode_u8 == static_cast<std::uint8_t>(Mode::kStructRewritePpmc)) {
    if (archive.size() < offset + 5) {
      throw std::invalid_argument("MARC: truncated struct-ppmc header");
    }
    const std::uint8_t order = archive[offset];
    const std::size_t n_tokens = read_u32_le(archive, offset + 1);
    offset += 5;
    if (order > kMaxOrder) {
      throw std::invalid_argument("MARC: context order exceeds cap");
    }
    if (raw_len == 0) {
      throw std::invalid_argument("MARC: Mode 4 invalid for empty input");
    }
    const ParsedSchema schema = parse_schema_header(archive, offset, raw_len);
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
                                     tok.vocab_size(), order);
    auto col_stream = tok.decode(tokens, max_col_bytes);
    auto out = unpack_structured_jsonl(schema, col_stream, raw_len);
    if (out.size() != raw_len) {
      throw std::invalid_argument("MARC: decoded length mismatch");
    }
    return out;
  }

  throw std::invalid_argument("MARC: unknown archive mode");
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

}  // namespace ax::marc
