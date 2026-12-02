#pragma once
/** @file marc.hpp Standalone STL-only MARC v1 lossless mathematical archive codec.
 *
 * Implements the exact MARC v1 binary format and 32-bit integer Witten-Neal-Cleary
 * arithmetic coding primitives (Modes 0..4), with zero floating-point operations
 * in the entropy coder and byte-for-byte cross-language encoded parity with
 * `llmopt/archive.py`.
 */
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ax::marc {

inline constexpr std::string_view kMagic = "MARC";
inline constexpr std::uint32_t kPrecision = 32;
inline constexpr std::uint64_t kFull = 1ULL << kPrecision;
inline constexpr std::uint64_t kHalf = kFull >> 1;
inline constexpr std::uint64_t kQuarter = kHalf >> 1;
inline constexpr std::uint64_t kThreeQuarter = kHalf + kQuarter;
inline constexpr std::uint64_t kMask = kFull - 1;
inline constexpr std::uint32_t kMaxTotalFreq = 1U << 20;
inline constexpr std::size_t kDefaultMaxOutputBytes = 256ULL * 1024 * 1024;

enum class Mode : std::uint8_t {
  kRawPassthrough = 0,
  kStaticByteO0 = 1,
  kMathAtomLaplace = 2,
  kMathAtomPpmc = 3,
  kStructRewritePpmc = 4,
};

// ------------------------------ MSB-first bit stream & 32-bit arithmetic coder

class BitWriter {
 public:
  void reserve_bytes(std::size_t n) { buf_.reserve(n); }
  void write_bit(int bit) noexcept {
    cur_ = static_cast<std::uint8_t>((cur_ << 1) | (bit & 1));
    if (++nbits_ == 8) {
      buf_.push_back(cur_);
      cur_ = 0;
      nbits_ = 0;
    }
  }
  std::vector<std::uint8_t> finish() {
    if (nbits_ > 0) {
      buf_.push_back(static_cast<std::uint8_t>(cur_ << (8 - nbits_)));
      cur_ = 0;
      nbits_ = 0;
    }
    return std::move(buf_);
  }

 private:
  std::vector<std::uint8_t> buf_;
  std::uint8_t cur_ = 0;
  int nbits_ = 0;
};

class BitReader {
 public:
  explicit BitReader(std::span<const std::uint8_t> data) noexcept : data_(data) {}

  int read_bit() noexcept {
    if (nbits_ == 0) {
      if (idx_ < data_.size()) {
        cur_ = data_[idx_++];
      } else {
        cur_ = 0;
      }
      nbits_ = 8;
    }
    --nbits_;
    return (cur_ >> nbits_) & 1;
  }

 private:
  std::span<const std::uint8_t> data_;
  std::size_t idx_ = 0;
  int nbits_ = 0;
  std::uint8_t cur_ = 0;
};

class IntArithEncoder {
 public:
  explicit IntArithEncoder(std::size_t reserve_hint = 0) {
    if (reserve_hint > 0) bw_.reserve_bytes(reserve_hint);
  }

  void encode_symbol(std::uint32_t cum_lo, std::uint32_t cum_hi, std::uint32_t total);
  std::vector<std::uint8_t> finish();

 private:
  void emit(int bit) {
    bw_.write_bit(bit);
    const int inv = 1 - bit;
    while (pending_ > 0) {
      bw_.write_bit(inv);
      --pending_;
    }
  }

  std::uint64_t low_ = 0;
  std::uint64_t high_ = kMask;
  std::uint64_t pending_ = 0;
  BitWriter bw_;
};

class IntArithDecoder {
 public:
  explicit IntArithDecoder(std::span<const std::uint8_t> data);

  std::uint32_t decode_target(std::uint32_t total) const;
  void consume_interval(std::uint32_t cum_lo, std::uint32_t cum_hi, std::uint32_t total);
  std::uint16_t decode_symbol(std::span<const std::uint32_t> cum_freqs);

 private:
  std::uint64_t low_ = 0;
  std::uint64_t high_ = kMask;
  std::uint64_t value_ = 0;
  BitReader br_;
};

// ----------------------------------------- Bijective mathematical atom lexicon

class BijectiveMathTokenizer {
 public:
  BijectiveMathTokenizer() : BijectiveMathTokenizer(std::vector<std::vector<std::uint8_t>>{}) {}
  explicit BijectiveMathTokenizer(std::vector<std::vector<std::uint8_t>> atoms);

  static BijectiveMathTokenizer mine(std::span<const std::uint8_t> stream,
                                     std::size_t max_atoms = 96);

  std::vector<std::uint8_t> serialize_dict() const;
  static std::pair<BijectiveMathTokenizer, std::size_t> deserialize_dict(
      std::span<const std::uint8_t> buf, std::size_t offset = 0);

  std::vector<std::uint16_t> encode(std::span<const std::uint8_t> data) const;
  std::vector<std::uint8_t> decode(std::span<const std::uint16_t> tokens,
                                   std::size_t max_output_bytes = kDefaultMaxOutputBytes) const;

  std::uint16_t vocab_size() const noexcept { return vocab_size_; }
  const std::vector<std::vector<std::uint8_t>>& atoms() const noexcept { return atoms_; }

 private:
  struct BucketEntry {
    std::vector<std::uint8_t> atom;
    std::uint16_t tid;
  };
  std::vector<std::vector<std::uint8_t>> atoms_;
  std::uint16_t vocab_size_ = 256;
  std::vector<BucketEntry> by_first_[256];
};

// -------------------------------------------------------- Public MARC v1 API

struct MarcMeta {
  std::string mode;
  std::size_t raw_bytes = 0;
  std::size_t header_bytes = 0;
  std::size_t dictionary_bytes = 0;
  std::size_t schema_bytes = 0;
  std::size_t predictor_bytes = 0;
  std::size_t payload_bytes = 0;
  std::size_t total_archive_bytes = 0;
  std::size_t unguarded_archive_bytes = 0;
  std::size_t n_tokens = 0;
  std::uint16_t vocab = 256;
  double theoretical_bits = 0.0;
  double bpb_payload = 0.0;
  double bpb_total = 0.0;
  double ratio_vs_raw = 0.0;
  double encode_s = 0.0;
};

std::pair<std::vector<std::uint8_t>, MarcMeta> compress_marc(
    std::span<const std::uint8_t> raw,
    Mode mode = Mode::kStructRewritePpmc,
    std::uint8_t order = 3,
    bool allow_passthrough = true);

std::vector<std::uint8_t> decompress_marc(
    std::span<const std::uint8_t> archive,
    std::size_t max_output_bytes = kDefaultMaxOutputBytes);

std::string sha256_hex(std::span<const std::uint8_t> data);

}  // namespace ax::marc
