#pragma once
/** @file marc.hpp Standalone STL-only MARC lossless mathematical archive codec.
 *
 * Implements:
 *  - MARC v1 single-frame binary format and 32-bit integer Witten-Neal-Cleary
 *    arithmetic coding primitives (Modes 0..4, 100% byte-identical with
 *    `llmopt/archive.py` golden fixtures),
 *  - Mode 5 (`kSyntaxRewritePpmc`): cross-grammar AST/Lean homomorphism
 *    projection, 255-entry multi-row cell history, and 64 KiB long-distance
 *    columnar subtree dictionary (`0x06`),
 *  - MARB v1 (`kStreamMagic = "MARB"`): bounded-memory streaming multi-block
 *    container supporting `uint64_t` (`> 4 GiB`) inputs, per-block & full-stream
 *    IEEE 802.3 CRC-32 integrity checks, O(N) high-entropy incompressible bailout,
 *    independent random-access block decoding, and deterministic multi-threaded
 *    parallel block compression/decompression (`std::jthread`).
 */
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ax::marc {

inline constexpr std::string_view kMagic = "MARC";
inline constexpr std::string_view kSharedBlockMagic = "MRCS";
inline constexpr std::string_view kStreamMagic = "MARB";
inline constexpr std::string_view kStreamFooterMagic = "BMF2";
inline constexpr std::uint8_t kStreamVersionV1 = 1;
inline constexpr std::uint8_t kStreamVersion = 2;
inline constexpr std::uint32_t kPrecision = 32;
inline constexpr std::uint64_t kFull = 1ULL << kPrecision;
inline constexpr std::uint64_t kHalf = kFull >> 1;
inline constexpr std::uint64_t kQuarter = kHalf >> 1;
inline constexpr std::uint64_t kThreeQuarter = kHalf + kQuarter;
inline constexpr std::uint64_t kMask = kFull - 1;
inline constexpr std::uint32_t kMaxTotalFreq = 1U << 20;
inline constexpr std::size_t kDefaultMaxOutputBytes = 256ULL * 1024 * 1024;
inline constexpr std::uint64_t kDefaultMaxStreamOutputBytes = 16ULL * 1024 * 1024 * 1024;
inline constexpr std::uint32_t kDefaultStreamBlockBytes = 256U * 1024U;
inline constexpr std::uint32_t kDefaultSharedSubtreeCap = 49152U;
inline constexpr std::size_t kDefaultMaxIndexEntries = 262144U;
inline constexpr std::uint64_t kUnknownStreamSize = 0xFFFFFFFFFFFFFFFFULL;

enum class Mode : std::uint8_t {
  kRawPassthrough = 0,
  kStaticByteO0 = 1,
  kMathAtomLaplace = 2,
  kMathAtomPpmc = 3,
  kStructRewritePpmc = 4,
  kSyntaxRewritePpmc = 5,
};

enum class DictMode : std::uint8_t {
  kNone = 0,              // Independent blocks (no shared dictionary)
  kAtomsOnly = 1,         // Frozen shared atom lexicon in MARB v2 header
  kPrefixHeaderDict = 2,  // Single-pass streaming: shared atoms+cells+subtrees in header
  kBlock0Seed = 3,        // Zero header dict bytes: derived deterministically from Block 0
  kGlobalHeaderDict = 4,  // Strided multi-region shared dictionary in header
  kAuto = 5,              // Adaptive: kNone if 1 block, kBlock0Seed if homogeneous JSONL, else kPrefixHeaderDict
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
                                     std::size_t max_atoms = 96,
                                     bool allow_mode5_escapes = false,
                                     bool allow_shared_escapes = false);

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

// -------------------------------------------- Public Single-Frame & Stream API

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

struct StreamOptions {
  Mode mode = Mode::kSyntaxRewritePpmc;
  std::uint8_t order = 3;
  std::uint32_t block_bytes = kDefaultStreamBlockBytes;
  std::size_t threads = 1;
  bool allow_passthrough = true;
  bool newline_align = true;
  bool high_entropy_bailout = true;
  std::size_t max_trie_nodes = 65536;
  std::uint8_t stream_version = kStreamVersion;
  DictMode dict_mode = DictMode::kPrefixHeaderDict;
  bool warm_ppmc_from_dict = true;
  bool dedup_identical_blocks = true;
  bool content_defined_chunking = false;
  std::uint32_t shared_subtree_cap = kDefaultSharedSubtreeCap;
  std::size_t max_index_entries = kDefaultMaxIndexEntries;
};

struct StreamBlockInfo {
  std::size_t index = 0;
  std::uint64_t raw_offset = 0;
  std::uint64_t archive_payload_offset = 0;
  std::uint32_t raw_len = 0;
  std::uint32_t comp_len = 0;
  std::uint32_t raw_crc32 = 0;
  std::uint8_t inner_mode = 0;
  bool is_dedup_ref = false;
  std::uint32_t ref_block_index = 0;
};

struct StreamMeta {
  std::string mode;
  std::uint64_t raw_bytes = 0;
  std::uint64_t archive_bytes = 0;
  std::size_t blocks = 0;
  std::size_t passthrough_blocks = 0;
  std::size_t dedup_blocks = 0;
  std::size_t shared_dict_bytes = 0;
  std::size_t shared_dict_raw_bytes = 0;
  std::size_t index_bytes = 0;
  bool has_footer_index = false;
  std::uint32_t stream_crc32 = 0;
  double bpb_total = 0.0;
  double ratio_vs_raw = 0.0;
  double encode_s = 0.0;
};

/** O(1) seekable stream-backed random-access MARB v1/v2 reader.
 *  Loads only the outer header, optional immutable shared dictionary, and
 *  compact footer block index (never materializing the whole archive in RAM).
 */
class MarbRandomReader {
 public:
  explicit MarbRandomReader(std::istream& in,
                            std::uint64_t max_stream_output_bytes = kDefaultMaxStreamOutputBytes);
  ~MarbRandomReader();
  MarbRandomReader(MarbRandomReader&&) noexcept;
  MarbRandomReader& operator=(MarbRandomReader&&) noexcept;

  std::size_t block_count() const noexcept;
  std::uint64_t total_raw_bytes() const noexcept;
  std::uint8_t stream_version() const noexcept;
  DictMode dict_mode() const noexcept;
  const std::vector<StreamBlockInfo>& blocks() const noexcept;
  std::size_t metadata_bytes_loaded() const noexcept;
  std::size_t last_read_io_bytes() const noexcept;
  bool seed_cached() const noexcept;

  std::vector<std::uint8_t> read_block(
      std::size_t block_index,
      std::size_t max_block_output_bytes = kDefaultMaxOutputBytes);

  std::vector<std::uint8_t> read_raw_slice(std::uint64_t raw_offset, std::size_t length);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

std::pair<std::vector<std::uint8_t>, MarcMeta> compress_marc(
    std::span<const std::uint8_t> raw,
    Mode mode = Mode::kStructRewritePpmc,
    std::uint8_t order = 3,
    bool allow_passthrough = true,
    std::size_t max_trie_nodes = 0,
    bool high_entropy_bailout = false);

std::vector<std::uint8_t> decompress_marc(
    std::span<const std::uint8_t> archive,
    std::size_t max_output_bytes = kDefaultMaxOutputBytes);

StreamMeta compress_marc_stream(
    std::istream& in,
    std::ostream& out,
    const StreamOptions& opts = {},
    std::uint64_t declared_raw_bytes = kUnknownStreamSize);

std::uint64_t decompress_marc_stream(
    std::istream& in,
    std::ostream& out,
    std::size_t threads = 1,
    std::uint64_t max_output_bytes = kDefaultMaxStreamOutputBytes);

std::pair<std::vector<std::uint8_t>, StreamMeta> compress_marc_framed(
    std::span<const std::uint8_t> raw,
    const StreamOptions& opts = {});

std::vector<StreamBlockInfo> inspect_marc_stream_blocks(
    std::span<const std::uint8_t> archive);

std::vector<std::uint8_t> decompress_marc_stream_block(
    std::span<const std::uint8_t> archive,
    std::size_t block_index);

std::uint32_t crc32_ieee(std::span<const std::uint8_t> data,
                         std::uint32_t seed_crc = 0) noexcept;
std::uint32_t crc32_combine(std::uint32_t crc1,
                            std::uint32_t crc2,
                            std::uint64_t len2) noexcept;
std::string sha256_hex(std::span<const std::uint8_t> data);

}  // namespace ax::marc
