#include "ax/core/marc.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <gtest/gtest.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<std::uint8_t> to_bytes(std::string_view sv) {
  return std::vector<std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(sv.data()),
      reinterpret_cast<const std::uint8_t*>(sv.data()) + sv.size());
}

void append_u16_le(std::vector<std::uint8_t>& out, std::uint16_t v) {
  out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFU));
}

void append_u32_le(std::vector<std::uint8_t>& out, std::uint32_t v) {
  out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFU));
}

TEST(MarcTest, Sha256NistVectors) {
  EXPECT_EQ(ax::marc::sha256_hex({}),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  const auto abc = to_bytes("abc");
  EXPECT_EQ(ax::marc::sha256_hex(abc),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  const auto blk56 =
      to_bytes("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
  EXPECT_EQ(ax::marc::sha256_hex(blk56),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

TEST(MarcTest, ArithCoderLargeTotalAndIntervalGuards) {
  // Verify 64-bit rng * cum_hi does not overflow near kQuarter - 1.
  const std::uint32_t total = static_cast<std::uint32_t>(ax::marc::kQuarter - 1);
  ax::marc::IntArithEncoder enc;
  enc.encode_symbol(0, 1, total);
  enc.encode_symbol(total - 2, total, total);
  enc.encode_symbol(1000, 500000, total);
  auto bits = enc.finish();

  ax::marc::IntArithDecoder dec(bits);
  const std::uint32_t t0 = dec.decode_target(total);
  EXPECT_EQ(t0, 0U);
  dec.consume_interval(0, 1, total);

  const std::uint32_t t1 = dec.decode_target(total);
  EXPECT_GE(t1, total - 2);
  EXPECT_LT(t1, total);
  dec.consume_interval(total - 2, total, total);

  const std::uint32_t t2 = dec.decode_target(total);
  EXPECT_GE(t2, 1000U);
  EXPECT_LT(t2, 500000U);
  dec.consume_interval(1000, 500000, total);

  // Reject invalid intervals / totals >= kQuarter.
  EXPECT_THROW(enc.encode_symbol(5, 5, 10), std::invalid_argument);
  EXPECT_THROW(enc.encode_symbol(0, 1, static_cast<std::uint32_t>(ax::marc::kQuarter)),
               std::invalid_argument);
}

TEST(MarcTest, EmptySingleByteAllBytesAndRescalingAcrossModes) {
  const ax::marc::Mode modes[] = {
      ax::marc::Mode::kStaticByteO0,
      ax::marc::Mode::kMathAtomLaplace,
      ax::marc::Mode::kMathAtomPpmc,
      ax::marc::Mode::kStructRewritePpmc,
  };

  std::vector<std::uint8_t> all_bytes(256 * 4);
  for (std::size_t i = 0; i < all_bytes.size(); ++i) {
    all_bytes[i] = static_cast<std::uint8_t>(i & 0xFFU);
  }
  const std::vector<std::uint8_t> rep(50000, 'A');

  for (auto mode : modes) {
    for (bool pt : {true, false}) {
      for (const auto& sample : {std::vector<std::uint8_t>{},
                                 std::vector<std::uint8_t>{0x00},
                                 to_bytes("x")}) {
        auto [arc, meta] = ax::marc::compress_marc(sample, mode, 3, pt);
        EXPECT_EQ(ax::marc::decompress_marc(arc), sample);
        if (pt && sample.empty()) {
          EXPECT_EQ(arc.size(), 9U);
        }
      }
    }

    auto [arc_all, _m1] = ax::marc::compress_marc(all_bytes, mode, 2, false);
    EXPECT_EQ(ax::marc::decompress_marc(arc_all), all_bytes);

    auto [arc_rep, _m2] = ax::marc::compress_marc(rep, mode, 3, true);
    EXPECT_EQ(ax::marc::decompress_marc(arc_rep), rep);
    EXPECT_LT(arc_rep.size(), 1200U);
  }
}

TEST(MarcTest, StructuredJsonlRewriteConservationAndEscapes) {
  std::string corpus;
  for (int i = 0; i < 40; ++i) {
    const std::string cur =
        "Integral(cos(x**2 + 3*x + 1)**2 + " + std::to_string(i) + "*sin(x), x)";
    const std::string nxt =
        "Integral(cos(x**2 + 3*x + 1)**2 + " + std::to_string(i + 1) + "*sin(x), x)";
    corpus += "{\"step\": " + std::to_string(i) + ", \"cur\": \"" + cur +
              "\", \"nxt\": \"" + nxt + "\", \"note\": \"\\u2200x\\in\\u211d\"}\r\n";
  }
  // Remove final \r\n to exercise last_sep_override + embed raw \x00\x01\x02 bytes.
  corpus.pop_back();
  corpus.pop_back();
  auto raw = to_bytes(corpus);
  // Inject literal 0x00, 0x01, 0x02 inside row 0's note value.
  for (std::size_t i = 0; i + 4 < raw.size(); ++i) {
    if (raw[i] == '\\' && raw[i + 1] == 'u') {
      raw[i] = 0x00;
      raw[i + 1] = 0x01;
      raw[i + 2] = 0x02;
      break;
    }
  }

  auto [arc_flat, _mf] =
      ax::marc::compress_marc(raw, ax::marc::Mode::kMathAtomPpmc, 3, false);
  auto [arc_struct, meta_s] =
      ax::marc::compress_marc(raw, ax::marc::Mode::kStructRewritePpmc, 3, false);
  EXPECT_EQ(meta_s.mode, "marc_struct_ppmc_o3");
  EXPECT_GT(meta_s.schema_bytes, 0U);
  EXPECT_LT(arc_struct.size(), arc_flat.size());
  EXPECT_EQ(ax::marc::decompress_marc(arc_flat), raw);
  EXPECT_EQ(ax::marc::decompress_marc(arc_struct), raw);
}

TEST(MarcTest, RejectsMalformedTruncatedAndAmplificationInputs) {
  // Truncated header & bad magic
  EXPECT_THROW(ax::marc::decompress_marc(to_bytes("MARC")), std::invalid_argument);
  EXPECT_THROW(ax::marc::decompress_marc(to_bytes("NOPE\x00\x00\x00\x00\x00")),
               std::invalid_argument);

  // Unknown mode
  std::vector<std::uint8_t> bad_mode = to_bytes("MARC");
  bad_mode.push_back(77);
  append_u32_le(bad_mode, 0);
  EXPECT_THROW(ax::marc::decompress_marc(bad_mode), std::invalid_argument);

  // max_output_bytes guard triggers BEFORE allocation
  std::vector<std::uint8_t> huge_claim = to_bytes("MARC");
  huge_claim.push_back(0);
  append_u32_le(huge_claim, 1000000);
  EXPECT_THROW(ax::marc::decompress_marc(huge_claim, 1024), std::invalid_argument);

  // Passthrough trailing/truncated mismatch
  std::vector<std::uint8_t> bad_pt = to_bytes("MARC");
  bad_pt.push_back(0);
  append_u32_le(bad_pt, 5);
  bad_pt.push_back('a');
  EXPECT_THROW(ax::marc::decompress_marc(bad_pt), std::invalid_argument);

  // Mode 1 zero count & overflow count
  std::vector<std::uint8_t> zero_o0 = to_bytes("MARC");
  zero_o0.push_back(1);
  append_u32_le(zero_o0, 1);
  for (int i = 0; i < 256; ++i) append_u32_le(zero_o0, i == 42 ? 0U : 1U);
  zero_o0.push_back(0x80);
  EXPECT_THROW(ax::marc::decompress_marc(zero_o0), std::invalid_argument);

  // Mode 3 token-count amplification bomb (n_tokens=1,000,000 for raw_len=8)
  std::vector<std::uint8_t> bomb = to_bytes("MARC");
  bomb.push_back(3);
  append_u32_le(bomb, 8);
  bomb.push_back(3);  // order=3
  append_u32_le(bomb, 1000000);
  append_u16_le(bomb, 0);
  bomb.push_back(0x80);
  EXPECT_THROW(ax::marc::decompress_marc(bomb), std::invalid_argument);

  // Duplicate atom in dictionary
  std::vector<std::uint8_t> dup_dict;
  append_u16_le(dup_dict, 2);
  dup_dict.insert(dup_dict.end(), {2, 'a', 'b', 2, 'a', 'b'});
  EXPECT_THROW(ax::marc::BijectiveMathTokenizer::deserialize_dict(dup_dict, 0),
               std::invalid_argument);
}

TEST(MarcTest, CrossLanguagePythonGoldenFixturesExactParity) {
  struct GoldenSpec {
    const char* name;
    ax::marc::Mode mode;
    std::uint8_t order;
    bool allow_passthrough;
  };
  const GoldenSpec specs[] = {
      {"mode0_passthrough_rnd256", ax::marc::Mode::kStructRewritePpmc, 3, true},
      {"mode1_static_o0", ax::marc::Mode::kStaticByteO0, 0, false},
      {"mode2_atom_laplace_o2", ax::marc::Mode::kMathAtomLaplace, 2, false},
      {"mode3_atom_ppmc_o3", ax::marc::Mode::kMathAtomPpmc, 3, false},
      {"mode4_struct_ppmc_o3", ax::marc::Mode::kStructRewritePpmc, 3, false},
  };

  auto read_bin = [](const std::string& p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    EXPECT_TRUE(ifs.good()) << "missing fixture: " << p;
    const auto sz = ifs.tellg();
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0) ifs.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
  };

  const std::string base = std::string(AX_SOURCE_DIR) + "/tests/fixtures/marc_v1/";
  for (const auto& sp : specs) {
    const auto raw = read_bin(base + sp.name + ".raw");
    const auto py_marc = read_bin(base + sp.name + ".marc");
    // 1. Python -> C++ decode
    const auto dec = ax::marc::decompress_marc(py_marc);
    EXPECT_EQ(dec, raw) << "Python->C++ decode mismatch on " << sp.name;
    // 2. Exact byte-for-byte encoded equality (C++ == Python)
    const auto [cpp_marc, meta] =
        ax::marc::compress_marc(raw, sp.mode, sp.order, sp.allow_passthrough);
    EXPECT_EQ(cpp_marc, py_marc) << "Encoded byte parity mismatch on " << sp.name;
  }
}

TEST(MarcTest, Crc32IeeeVectorsAndAlgebraicCombine) {
  EXPECT_EQ(ax::marc::crc32_ieee({}), 0U);
  const auto check_vec = to_bytes("123456789");
  EXPECT_EQ(ax::marc::crc32_ieee(check_vec), 0xCBF43926U);

  std::vector<std::uint8_t> buf(70000);
  for (std::size_t i = 0; i < buf.size(); ++i) {
    buf[i] = static_cast<std::uint8_t>((i * 131U + 17U) & 0xFFU);
  }
  const std::uint32_t full_crc = ax::marc::crc32_ieee(buf);
  for (std::size_t split : {std::size_t{0}, std::size_t{1}, std::size_t{7},
                            std::size_t{1024}, std::size_t{65537}, buf.size()}) {
    const auto a = std::span<const std::uint8_t>(buf).subspan(0, split);
    const auto b = std::span<const std::uint8_t>(buf).subspan(split);
    const std::uint32_t c1 = ax::marc::crc32_ieee(a);
    const std::uint32_t c2 = ax::marc::crc32_ieee(b);
    EXPECT_EQ(ax::marc::crc32_combine(c1, c2, b.size()), full_crc)
        << "CRC combine mismatch at split=" << split;
    EXPECT_EQ(ax::marc::crc32_ieee(b, c1), full_crc);
  }
}

TEST(MarcTest, Mode5CrossGrammarHomomorphismAndLongDistanceSubtrees) {
  std::string corpus;
  const std::string shared_long_subtree =
      "Integral((4*x**3 - 7*x**2 + 11*x - 5)*cos(log(3*x**2 + 2*x + 9)), x)";
  for (int i = 0; i < 60; ++i) {
    // Rows 0 and 45 share a 69-byte subtree separated by 44 non-matching rows,
    // exercising the 0x06 long-distance 64 KiB columnar subtree dictionary.
    const std::string extra =
        (i == 0 || i == 45) ? (" + " + shared_long_subtree) : "";
    const std::string lhs =
        "sin(x)*(" + std::to_string(i + 2) + "*x + cos(x))" + extra;
    const std::string rhs =
        std::to_string(i + 2) + "*x*sin(x) + sin(x)*cos(x)" + extra;
    const std::string lean =
        "example (a1 a2 x : \xe2\x84\x9d) : a1*(" + std::to_string(i + 2) +
        "*x + a2) = " + std::to_string(i + 2) + "*x*a1 + a1*a2 := by ring";
    corpus += "{\"id\":\"c" + std::to_string(i) + "\",\"lhs\":\"" + lhs +
              "\",\"rhs\":\"" + rhs + "\",\"lean\":\"" + lean +
              "\",\"tactic\":\"ring\",\"reflexive\":false,"
              "\"atoms\":{\"a1\":\"sin(x)\",\"a2\":\"cos(x)\"}}\n";
  }
  const auto raw = to_bytes(corpus);
  auto [arc4, m4] =
      ax::marc::compress_marc(raw, ax::marc::Mode::kStructRewritePpmc, 3, false);
  auto [arc5, m5] =
      ax::marc::compress_marc(raw, ax::marc::Mode::kSyntaxRewritePpmc, 3, false);
  EXPECT_EQ(m5.mode, "marc_syntax_ppmc_o3");
  EXPECT_LT(arc5.size(), arc4.size());
  EXPECT_EQ(ax::marc::decompress_marc(arc5), raw);
}

TEST(MarcTest, MarbStreamingParallelRandomAccessAndCorruptionChecks) {
  std::string corpus;
  for (int i = 0; i < 180; ++i) {
    corpus += "{\"row\":" + std::to_string(i) +
              ",\"lhs\":\"(x + " + std::to_string(i % 19) + ")**2\""
              ",\"rhs\":\"x**2 + " + std::to_string(2 * (i % 19)) + "*x + " +
              std::to_string((i % 19) * (i % 19)) + "\"}\n";
  }
  const auto raw = to_bytes(corpus);

  ax::marc::StreamOptions opts1;
  opts1.mode = ax::marc::Mode::kSyntaxRewritePpmc;
  opts1.order = 3;
  opts1.block_bytes = 2048;
  opts1.threads = 1;
  opts1.max_trie_nodes = 4096;

  ax::marc::StreamOptions opts4 = opts1;
  opts4.threads = 4;

  auto [arc1, meta1] = ax::marc::compress_marc_framed(raw, opts1);
  auto [arc4, meta4] = ax::marc::compress_marc_framed(raw, opts4);
  EXPECT_GT(meta1.blocks, 4U);
  // Deterministic parallel framing: threads=1 and threads=4 produce identical bytes!
  EXPECT_EQ(arc1, arc4);
  EXPECT_EQ(meta1.stream_crc32, ax::marc::crc32_ieee(raw));

  // Transparent decode via decompress_marc AND multi-threaded stream decode.
  EXPECT_EQ(ax::marc::decompress_marc(arc1), raw);
  {
    std::string s(reinterpret_cast<const char*>(arc4.data()), arc4.size());
    std::istringstream iss(s, std::ios::binary);
    std::ostringstream oss(std::ios::binary);
    const auto n = ax::marc::decompress_marc_stream(iss, oss, 4);
    EXPECT_EQ(n, raw.size());
    EXPECT_EQ(to_bytes(oss.str()), raw);
  }

  // Unknown-size streaming pipe round-trip (declared_raw_bytes = kUnknownStreamSize).
  {
    std::istringstream iss(corpus, std::ios::binary);
    std::ostringstream oss(std::ios::binary);
    const auto pm = ax::marc::compress_marc_stream(iss, oss, opts4);
    EXPECT_EQ(pm.raw_bytes, raw.size());
    std::istringstream dec_in(oss.str(), std::ios::binary);
    std::ostringstream dec_out(std::ios::binary);
    EXPECT_EQ(ax::marc::decompress_marc_stream(dec_in, dec_out, 2), raw.size());
    EXPECT_EQ(dec_out.str(), corpus);
  }

  // Independent O(1) random-access block decode without decoding earlier blocks.
  const auto infos = ax::marc::inspect_marc_stream_blocks(arc1);
  ASSERT_EQ(infos.size(), meta1.blocks);
  for (std::size_t b = 0; b < infos.size(); ++b) {
    const auto blk = ax::marc::decompress_marc_stream_block(arc1, b);
    const std::vector<std::uint8_t> expected(
        raw.begin() + static_cast<std::ptrdiff_t>(infos[b].raw_offset),
        raw.begin() + static_cast<std::ptrdiff_t>(infos[b].raw_offset + infos[b].raw_len));
    EXPECT_EQ(blk, expected);
  }
  EXPECT_THROW(ax::marc::decompress_marc_stream_block(arc1, infos.size()),
               std::out_of_range);

  // High-entropy fast bailout + single-bit CRC-32 corruption detection on passthrough block.
  std::vector<std::uint8_t> prng(8192);
  std::uint64_t st = 0x123456789ABCDEF0ULL;
  for (auto& b : prng) {
    st ^= st << 13;
    st ^= st >> 7;
    st ^= st << 17;
    b = static_cast<std::uint8_t>(st & 0xFFU);
  }
  auto [arc_rnd, meta_rnd] = ax::marc::compress_marc_framed(prng, opts1);
  EXPECT_EQ(meta_rnd.passthrough_blocks, meta_rnd.blocks);
  EXPECT_EQ(ax::marc::decompress_marc(arc_rnd), prng);

  // Flip 1 bit inside block 0 payload -> must throw on CRC-32 check.
  auto corrupted_blk = arc_rnd;
  corrupted_blk[24 + 12 + 15] ^= 0x04U;
  EXPECT_THROW(ax::marc::decompress_marc(corrupted_blk), std::invalid_argument);

  // Flip 1 bit in stream_crc32 footer -> must throw.
  auto corrupted_footer = arc1;
  corrupted_footer.back() ^= 0x01U;
  EXPECT_THROW(ax::marc::decompress_marc(corrupted_footer), std::invalid_argument);

  // Truncated before footer -> must throw.
  std::vector<std::uint8_t> truncated(arc1.begin(), arc1.end() - 10);
  EXPECT_THROW(ax::marc::decompress_marc(truncated), std::invalid_argument);

  // > 4 GiB uint64_t declared length check (5,000,000,000 bytes > 2^32) rejected before alloc.
  auto over_4g = arc1;
  const std::uint64_t five_gb = 5000000000ULL;
  for (int i = 0; i < 8; ++i) {
    over_4g[16 + i] = static_cast<std::uint8_t>((five_gb >> (i * 8)) & 0xFFU);
  }
  std::string over_s(reinterpret_cast<const char*>(over_4g.data()), over_4g.size());
  std::istringstream over_in(over_s, std::ios::binary);
  std::ostringstream over_out(std::ios::binary);
  EXPECT_THROW(ax::marc::decompress_marc_stream(over_in, over_out, 1, 64ULL * 1024 * 1024),
               std::invalid_argument);
}

class NonSeekableStreamBuf final : public std::streambuf {
 public:
  explicit NonSeekableStreamBuf(std::span<const std::uint8_t> src, std::size_t chunk = 1024)
      : src_(src), chunk_(chunk) {}

 protected:
  int_type underflow() override {
    if (gptr() < egptr()) return traits_type::to_int_type(*gptr());
    if (pos_ >= src_.size()) return traits_type::eof();
    const std::size_t n = std::min<std::size_t>(chunk_, src_.size() - pos_);
    buf_.assign(reinterpret_cast<const char*>(src_.data() + pos_), n);
    pos_ += n;
    char* p = buf_.data();
    setg(p, p, p + static_cast<std::ptrdiff_t>(n));
    return traits_type::to_int_type(*gptr());
  }

  pos_type seekoff(off_type, std::ios_base::seekdir, std::ios_base::openmode) override {
    return pos_type(off_type(-1));
  }
  pos_type seekpos(pos_type, std::ios_base::openmode) override {
    return pos_type(off_type(-1));
  }

 private:
  std::span<const std::uint8_t> src_;
  std::size_t chunk_ = 1024;
  std::size_t pos_ = 0;
  std::string buf_;
};

TEST(MarcTest, MarbV21SharedDictionariesBackwardCompatAndRandomReader) {
  static_assert(sizeof(ax::marc::StreamBlockInfo::raw_offset) == 8);
  static_assert(sizeof(ax::marc::StreamBlockInfo::archive_payload_offset) == 8);

  std::string corpus;
  const std::string shared_sub =
      "Integral((7*x**4 - 3*x**3 + 5*x - 11)*sin(log(9*x**2 + 4*x + 1)), x)";
  for (int i = 0; i < 320; ++i) {
    const int k = (i % 23) + 2;
    const std::string lhs =
        "cos(x)*(" + std::to_string(k) + "*x + sin(x)) + " + shared_sub;
    const std::string rhs =
        std::to_string(k) + "*x*cos(x) + cos(x)*sin(x) + " + shared_sub;
    const std::string lean =
        "example (a1 a2 a3 x : \xe2\x84\x9d) : a1*(" + std::to_string(k) +
        "*x + a2) + a3 = " + std::to_string(k) + "*x*a1 + a1*a2 + a3 := by ring";
    corpus += "{\"id\":\"r" + std::to_string(i) + "\",\"lhs\":\"" + lhs +
              "\",\"rhs\":\"" + rhs + "\",\"lean\":\"" + lean +
              "\",\"tactic\":\"ring\",\"reflexive\":false,"
              "\"atoms\":{\"a1\":\"cos(x)\",\"a2\":\"sin(x)\"}}\n";
  }
  const auto raw = to_bytes(corpus);

  // MARB v1 backward compatibility
  ax::marc::StreamOptions v1_opts;
  v1_opts.stream_version = ax::marc::kStreamVersionV1;
  v1_opts.block_bytes = 4096;
  v1_opts.threads = 2;
  auto [arc_v1, meta_v1] = ax::marc::compress_marc_framed(raw, v1_opts);
  EXPECT_EQ(arc_v1[4], ax::marc::kStreamVersionV1);
  EXPECT_EQ(ax::marc::decompress_marc(arc_v1), raw);

  // Sweep all 5 DictModes + warm_ppmc false/true + deterministic t=1 vs t=4
  std::size_t none_bytes = 0;
  std::size_t prefix_warm_bytes = 0;
  std::vector<std::uint8_t> block0_arc;
  std::vector<std::uint8_t> prefix_arc;

  for (const auto dmode : {ax::marc::DictMode::kNone,
                           ax::marc::DictMode::kAtomsOnly,
                           ax::marc::DictMode::kPrefixHeaderDict,
                           ax::marc::DictMode::kBlock0Seed,
                           ax::marc::DictMode::kGlobalHeaderDict}) {
    for (const bool warm : {false, true}) {
      ax::marc::StreamOptions o1;
      o1.block_bytes = 4096;
      o1.threads = 1;
      o1.dict_mode = dmode;
      o1.warm_ppmc_from_dict = warm;
      o1.dedup_identical_blocks = false;

      ax::marc::StreamOptions o4 = o1;
      o4.threads = 4;

      auto [a1, m1] = ax::marc::compress_marc_framed(raw, o1);
      auto [a4, m4] = ax::marc::compress_marc_framed(raw, o4);
      EXPECT_EQ(a1, a4);
      EXPECT_GT(m1.blocks, 8U);
      EXPECT_EQ(ax::marc::decompress_marc(a1), raw);

      if (dmode == ax::marc::DictMode::kNone && !warm) none_bytes = a1.size();
      if (dmode == ax::marc::DictMode::kPrefixHeaderDict && warm) {
        prefix_warm_bytes = a1.size();
        prefix_arc = a1;
      }
      if (dmode == ax::marc::DictMode::kBlock0Seed && warm) {
        block0_arc = a1;
      }
    }
  }
  EXPECT_LT(prefix_warm_bytes, none_bytes);
  EXPECT_LT(block0_arc.size(), none_bytes);

  // MarbRandomReader: PrefixHeaderDict reads ONLY target block on cold read,
  // whereas Block0Seed reads Block 0 + target block on cold read and ONLY target block when warm.
  {
    std::string ps(reinterpret_cast<const char*>(prefix_arc.data()), prefix_arc.size());
    std::istringstream piss(ps, std::ios::binary);
    ax::marc::MarbRandomReader prdr(piss);
    EXPECT_LT(prdr.metadata_bytes_loaded(), prefix_arc.size());
    const std::size_t mid = prdr.block_count() / 2U;
    const auto b_mid = prdr.read_block(mid);
    EXPECT_EQ(prdr.last_read_io_bytes(), prdr.blocks()[mid].comp_len);

    // Cross-block slice lookup
    const std::uint64_t sl_off = prdr.blocks()[1].raw_offset - 37ULL;
    const auto sl = prdr.read_raw_slice(sl_off, 250U);
    const std::vector<std::uint8_t> expected_sl(
        raw.begin() + static_cast<std::ptrdiff_t>(sl_off),
        raw.begin() + static_cast<std::ptrdiff_t>(sl_off + 250U));
    EXPECT_EQ(sl, expected_sl);
  }
  {
    std::string bs(reinterpret_cast<const char*>(block0_arc.data()), block0_arc.size());
    std::istringstream biss(bs, std::ios::binary);
    ax::marc::MarbRandomReader brdr(biss);
    EXPECT_FALSE(brdr.seed_cached());
    const std::size_t mid = brdr.block_count() / 2U;
    const auto b_cold = brdr.read_block(mid);
    EXPECT_TRUE(brdr.seed_cached());
    EXPECT_EQ(brdr.last_read_io_bytes(),
              brdr.blocks()[0].comp_len + brdr.blocks()[mid].comp_len);
    const auto b_warm = brdr.read_block(mid);
    EXPECT_EQ(b_cold, b_warm);
    EXPECT_EQ(brdr.last_read_io_bytes(), brdr.blocks()[mid].comp_len);
  }
}

TEST(MarcTest, MarbV21OversizedSingleLineNonSeekableDedupAndMalformedDict) {
  // 1) > 1 MiB (1.2 MiB) single-line JSONL record across 256 KiB blocks.
  std::string huge_expr = "x";
  huge_expr.reserve(1250000);
  while (huge_expr.size() < 1220000) {
    huge_expr += " + sin(3*x**2 + 7*x + 11)*cos(5*x - 2)";
  }
  const std::string mega_line =
      "{\"id\":\"mega0\",\"lhs\":\"" + huge_expr + "\",\"rhs\":\"" + huge_expr + "\"}\n";
  const auto mega_raw = to_bytes(mega_line);
  ASSERT_GT(mega_raw.size(), 1024U * 1024U);

  ax::marc::StreamOptions mopts;
  mopts.block_bytes = 256U * 1024U;
  mopts.threads = 4;
  mopts.dict_mode = ax::marc::DictMode::kPrefixHeaderDict;
  auto [mega_arc, mega_meta] = ax::marc::compress_marc_framed(mega_raw, mopts);
  EXPECT_GE(mega_meta.blocks, 4U);
  EXPECT_LT(mega_arc.size(), mega_raw.size() / 4U);
  EXPECT_EQ(ax::marc::decompress_marc(mega_arc), mega_raw);

  // 2) Exact depth-1 block deduplication + non-seekable pipe round-trip + max_index_entries cap.
  std::string rep_block;
  for (int i = 0; i < 60; ++i) {
    rep_block += "{\"id\":\"d" + std::to_string(i) +
                 "\",\"lhs\":\"(x + 3)**2\",\"rhs\":\"x**2 + 6*x + 9\"}\n";
  }
  std::string dup_stream = rep_block + rep_block + rep_block + rep_block;
  const auto dup_raw = to_bytes(dup_stream);

  ax::marc::StreamOptions dopts;
  dopts.newline_align = false;
  dopts.block_bytes = static_cast<std::uint32_t>(rep_block.size());
  dopts.threads = 2;
  dopts.dict_mode = ax::marc::DictMode::kGlobalHeaderDict;
  dopts.dedup_identical_blocks = true;
  dopts.max_index_entries = 2;  // force index overflow -> unindexed footer fallback

  NonSeekableStreamBuf ns_in_buf(dup_raw, 512);
  std::istream ns_in(&ns_in_buf);
  std::ostringstream ns_arc_out(std::ios::binary);
  const auto dmeta = ax::marc::compress_marc_stream(ns_in, ns_arc_out, dopts);
  EXPECT_EQ(dmeta.blocks, 4U);
  EXPECT_EQ(dmeta.dedup_blocks, 3U);
  EXPECT_FALSE(dmeta.has_footer_index);
  EXPECT_EQ(dmeta.index_bytes, 0U);

  const auto dup_arc = to_bytes(ns_arc_out.str());
  NonSeekableStreamBuf ns_dec_buf(dup_arc, 333);
  std::istream ns_dec_in(&ns_dec_buf);
  std::ostringstream ns_dec_out(std::ios::binary);
  EXPECT_EQ(ax::marc::decompress_marc_stream(ns_dec_in, ns_dec_out, 3), dup_raw.size());
  EXPECT_EQ(to_bytes(ns_dec_out.str()), dup_raw);

  // MarbRandomReader header-skip fallback on unindexed stream + depth-1 dedup block read
  {
    std::istringstream riss(ns_arc_out.str(), std::ios::binary);
    ax::marc::MarbRandomReader rdr(riss);
    ASSERT_EQ(rdr.block_count(), 4U);
    EXPECT_TRUE(rdr.blocks()[3].is_dedup_ref);
    EXPECT_EQ(rdr.blocks()[3].ref_block_index, 0U);
    const auto b3 = rdr.read_block(3);
    EXPECT_EQ(b3, to_bytes(rep_block));
  }

  // 3) Corrupted/truncated shared dictionary & schema decompression-bomb checks.
  auto bad_dict = mega_arc;
  bad_dict[24 + 12 + 6] ^= 0x55U;  // flip bits inside compressed shared dictionary
  EXPECT_THROW(ax::marc::decompress_marc(bad_dict), std::invalid_argument);

  std::vector<std::uint8_t> trunc_dict(mega_arc.begin(), mega_arc.begin() + 34);
  EXPECT_THROW(ax::marc::decompress_marc(trunc_dict), std::invalid_argument);

  // > 4 GiB GF(2) crc32_combine associativity check via split composition
  const std::uint32_t c_part = ax::marc::crc32_ieee(dup_raw);
  const std::uint32_t c_4g_a = ax::marc::crc32_combine(c_part, c_part, 3000000000ULL);
  const std::uint32_t c_4g_b = ax::marc::crc32_combine(c_4g_a, c_part, 2500000000ULL);
  const std::uint32_t c_sub = ax::marc::crc32_combine(c_part, c_part, 2500000000ULL);
  const std::uint32_t c_4g_direct = ax::marc::crc32_combine(c_part, c_sub, 5500000000ULL);
  EXPECT_EQ(c_4g_b, c_4g_direct);
}

TEST(MARCTest, MarbV22ContentDefinedChunkingShiftInvariantDedupAndDeterminism) {
  // Build a realistic 1.2 MB structured mathematical JSONL region A, a 290 KB
  // intermediate region B (non-block-aligned!), and append A again after an
  // arbitrary unaligned prefix (+137 B and +19,997 B). Fixed chunking gets 0
  // dedup hits; Gear CDC (--cdc) re-synchronizes cutpoints inside the second A!
  std::string region_a;
  region_a.reserve(1250000U);
  for (int i = 0; i < 9500; ++i) {
    const int k = (i % 89) + 2;
    const int m = ((i * 7) % 53) + 1;
    region_a += "{\"id\":\"a" + std::to_string(i) +
                "\",\"lhs\":\"(cos(" + std::to_string(k) + "*x) + " + std::to_string(m) +
                ")**2\",\"rhs\":\"cos(" + std::to_string(k) + "*x)**2 + " +
                std::to_string(2 * m) + "*cos(" + std::to_string(k) + "*x) + " +
                std::to_string(m * m) + "\",\"tactic\":\"ring\",\"atoms\":{\"a1\":\"cos(" +
                std::to_string(k) + "*x)\"}}\n";
  }

  std::string bridge_unaligned = "{\"id\":\"shift_hdr\",\"lhs\":\"x + 137\",\"rhs\":\"137 + x\",\"tactic\":\"ring\",\"atoms\":{}}\n";
  while (bridge_unaligned.size() < 19997U) {
    bridge_unaligned += "{\"id\":\"mid\",\"lhs\":\"sin(3*x)**2 + cos(3*x)**2\",\"rhs\":\"1\",\"tactic\":\"ring\",\"atoms\":{\"s\":\"sin(3*x)\",\"c\":\"cos(3*x)\"}}\n";
  }

  const std::string stream_str = region_a + bridge_unaligned + region_a;
  const auto raw = to_bytes(stream_str);

  // 1) Fixed 64 KiB chunking gets 0 dedup hits due to unaligned bridge offset.
  ax::marc::StreamOptions fixed_opts;
  fixed_opts.mode = ax::marc::Mode::kSyntaxRewritePpmc;
  fixed_opts.order = 3;
  fixed_opts.block_bytes = 64U * 1024U;
  fixed_opts.dict_mode = ax::marc::DictMode::kPrefixHeaderDict;
  fixed_opts.content_defined_chunking = false;
  fixed_opts.threads = 4;
  const auto [arc_fixed, meta_fixed] = ax::marc::compress_marc_framed(raw, fixed_opts);
  EXPECT_EQ(meta_fixed.dedup_blocks, 0U);

  // 2) Gear CDC (--cdc) at target 64 KiB recovers shift-invariant dedup hits and shrinks archive!
  ax::marc::StreamOptions cdc_t1 = fixed_opts;
  cdc_t1.content_defined_chunking = true;
  cdc_t1.threads = 1;
  const auto [arc_cdc1, meta_cdc1] = ax::marc::compress_marc_framed(raw, cdc_t1);

  ax::marc::StreamOptions cdc_t8 = cdc_t1;
  cdc_t8.threads = 8;
  const auto [arc_cdc8, meta_cdc8] = ax::marc::compress_marc_framed(raw, cdc_t8);

  // Bitwise multithreaded determinism (t=1 == t=8)
  EXPECT_EQ(arc_cdc1, arc_cdc8);
  EXPECT_EQ(meta_cdc1.blocks, meta_cdc8.blocks);
  EXPECT_GE(meta_cdc1.dedup_blocks, 10U);
  EXPECT_LT(arc_cdc1.size(), (arc_fixed.size() * 75U) / 100U);

  // Exact streaming round-trip + MarbRandomReader arbitrary cross-CDC-boundary slices
  {
    const std::string arc_s(reinterpret_cast<const char*>(arc_cdc8.data()), arc_cdc8.size());
    std::istringstream iss(arc_s, std::ios::binary);
    std::ostringstream oss(std::ios::binary);
    EXPECT_EQ(ax::marc::decompress_marc_stream(iss, oss, 8), raw.size());
    EXPECT_EQ(to_bytes(oss.str()), raw);

    std::istringstream riss(arc_s, std::ios::binary);
    ax::marc::MarbRandomReader rdr(riss);
    EXPECT_EQ(rdr.total_raw_bytes(), raw.size());
    // Read slice spanning into the deduplicated second copy of region_a
    const std::size_t off = region_a.size() + bridge_unaligned.size() + 123456U;
    const auto sl = rdr.read_raw_slice(off, 150000U);
    ASSERT_EQ(sl.size(), 150000U);
    EXPECT_EQ(std::memcmp(sl.data(), raw.data() + off, 150000U), 0);
  }

  // v1 + content_defined_chunking must throw invalid_argument cleanly
  ax::marc::StreamOptions bad_v1 = cdc_t1;
  bad_v1.stream_version = ax::marc::kStreamVersionV1;
  EXPECT_THROW((void)ax::marc::compress_marc_framed(raw, bad_v1), std::invalid_argument);
}

TEST(MarcStreamTest, MarbV23SubBlockCdcSubtreeAnchoringLongShiftedDerivations) {
  // Construct a multi-block derivation corpus with long (> 1200 B) cells whose
  // recurring algebraic subtrees appear at shifted interior offsets across rows
  // and blocks (exercising sub-block CDC subtree anchoring + 32K-way index).
  std::string stream_txt;
  stream_txt.reserve(280000);
  const std::string motif_a =
      "(sin(3*x**2 + 7*x - 5)**2 + cos(3*x**2 + 7*x - 5)**2 - 1)";
  const std::string motif_b =
      "Integral((15*x**4 + 6*x - 3)/(x**5 + x**2 - x + 3), x)";
  const std::string motif_c =
      "((x**3 + 2*x + 5)*(x**2 - 4*x + 7) - (x**5 - 4*x**4 + 9*x**3))";

  for (int r = 0; r < 220; ++r) {
    std::string steps = "\"[";
    // Vary prefix length per row so interior subtrees shift across odd/even offsets!
    steps += "step_" + std::to_string(r * 13 + 7) + " => ";
    for (int s = 0; s < 18; ++s) {
      if (s > 0) steps += " ; ";
      const int pick = (r + s) % 3;
      const std::string& m = (pick == 0) ? motif_a : ((pick == 1) ? motif_b : motif_c);
      steps += "c_" + std::to_string((r * 7 + s * 11) % 97) + "*" + m;
    }
    steps += "]\"";
    stream_txt += "{\"id\": " + std::to_string(r) +
                  ", \"lhs\": \"expr_" + std::to_string(r) +
                  "\", \"rhs\": \"ans_" + std::to_string(r % 19) +
                  "\", \"steps\": " + steps + "}\n";
  }
  const auto raw = to_bytes(stream_txt);
  ASSERT_GT(raw.size(), 250000U);

  for (auto dmode : {ax::marc::DictMode::kBlock0Seed,
                     ax::marc::DictMode::kPrefixHeaderDict,
                     ax::marc::DictMode::kGlobalHeaderDict}) {
    ax::marc::StreamOptions o1;
    o1.block_bytes = 32768;
    o1.dict_mode = dmode;
    o1.content_defined_chunking = true;
    o1.threads = 1;

    ax::marc::StreamOptions o4 = o1;
    o4.threads = 4;

    auto [arc1, meta1] = ax::marc::compress_marc_framed(raw, o1);
    auto [arc4, meta4] = ax::marc::compress_marc_framed(raw, o4);
    EXPECT_EQ(arc1, arc4) << "Deterministic parallel archive mismatch";
    EXPECT_LT(arc1.size(), raw.size() / 6U);

    const std::string arc_s(reinterpret_cast<const char*>(arc1.data()), arc1.size());
    std::istringstream iss(arc_s, std::ios::binary);
    std::ostringstream oss(std::ios::binary);
    EXPECT_EQ(ax::marc::decompress_marc_stream(iss, oss, 4), raw.size());
    EXPECT_EQ(to_bytes(oss.str()), raw);
  }
}

TEST(MarcStreamTest, MarbV24AdaptiveAutoDictModeAndSingleBlockBypass) {
  std::string small_rows;
  for (int i = 0; i < 40; ++i) {
    small_rows += "{\"id\":" + std::to_string(i) +
                  ",\"lhs\":\"(x + " + std::to_string(i + 1) + ")**2\""
                  ",\"rhs\":\"x**2 + " + std::to_string(2 * (i + 1)) + "*x + " +
                  std::to_string((i + 1) * (i + 1)) + "\"}\n";
  }
  const auto small_raw = to_bytes(small_rows);

  // 1) Single-block input under kAuto or kPrefixHeaderDict skips MSHD header overhead!
  ax::marc::StreamOptions single_opts;
  single_opts.block_bytes = 65536;
  single_opts.dict_mode = ax::marc::DictMode::kAuto;
  single_opts.content_defined_chunking = true;
  auto [s_arc, s_meta] = ax::marc::compress_marc_framed(small_raw, single_opts);
  EXPECT_EQ(s_meta.blocks, 1U);
  EXPECT_EQ(s_meta.shared_dict_bytes, 0U);
  EXPECT_EQ(ax::marc::decompress_marc(s_arc), small_raw);

  // 2) Multi-block homogeneous JSONL under kAuto selects zero-header Block0Seed!
  std::string multi_hom;
  for (int rep = 0; rep < 30; ++rep) multi_hom += small_rows;
  const auto hom_raw = to_bytes(multi_hom);
  ax::marc::StreamOptions hom_opts;
  hom_opts.block_bytes = 8192;
  hom_opts.dict_mode = ax::marc::DictMode::kAuto;
  hom_opts.content_defined_chunking = true;
  hom_opts.threads = 4;
  auto [h_arc, h_meta] = ax::marc::compress_marc_framed(hom_raw, hom_opts);
  EXPECT_GT(h_meta.blocks, 3U);
  EXPECT_EQ(h_meta.shared_dict_bytes, 0U);
  EXPECT_EQ(ax::marc::decompress_marc(h_arc), hom_raw);
  std::string h_str(reinterpret_cast<const char*>(h_arc.data()), h_arc.size());
  std::istringstream hiss(h_str, std::ios::binary);
  ax::marc::MarbRandomReader hrdr(hiss);
  EXPECT_EQ(hrdr.dict_mode(), ax::marc::DictMode::kBlock0Seed);
}

}  // namespace
