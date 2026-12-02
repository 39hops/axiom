#include "ax/core/marc.hpp"

#include <cstdint>
#include <fstream>
#include <gtest/gtest.h>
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

}  // namespace
