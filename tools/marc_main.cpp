#include "ax/core/marc.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace {

std::vector<std::uint8_t> read_file_bytes(const std::string& path) {
  if (path == "-") {
    std::ostringstream oss(std::ios::binary);
    oss << std::cin.rdbuf();
    const std::string s = oss.str();
    return std::vector<std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(s.data()),
        reinterpret_cast<const std::uint8_t*>(s.data()) + s.size());
  }
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    throw std::runtime_error("failed to open input file: " + path);
  }
  const auto sz = ifs.tellg();
  if (sz < 0) {
    throw std::runtime_error("failed to stat input file: " + path);
  }
  std::vector<std::uint8_t> buf(static_cast<std::size_t>(sz));
  ifs.seekg(0, std::ios::beg);
  if (sz > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
    throw std::runtime_error("failed to read input file: " + path);
  }
  return buf;
}

void write_file_bytes(const std::string& path, std::span<const std::uint8_t> data) {
  if (path == "-") {
    if (!data.empty() &&
        !std::cout.write(reinterpret_cast<const char*>(data.data()),
                         static_cast<std::streamsize>(data.size()))) {
      throw std::runtime_error("failed to write stdout");
    }
    return;
  }
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs) {
    throw std::runtime_error("failed to open output file: " + path);
  }
  if (!data.empty() &&
      !ofs.write(reinterpret_cast<const char*>(data.data()),
                 static_cast<std::streamsize>(data.size()))) {
    throw std::runtime_error("failed to write output file: " + path);
  }
}

double current_peak_rss_mib() {
#if defined(__APPLE__)
  struct rusage ru {};
  if (getrusage(RUSAGE_SELF, &ru) == 0) {
    return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
  }
#elif defined(__unix__)
  struct rusage ru {};
  if (getrusage(RUSAGE_SELF, &ru) == 0) {
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
  }
#endif
  return 0.0;
}

ax::marc::Mode parse_mode(int m) {
  switch (m) {
    case 0:
      return ax::marc::Mode::kRawPassthrough;
    case 1:
      return ax::marc::Mode::kStaticByteO0;
    case 2:
      return ax::marc::Mode::kMathAtomLaplace;
    case 3:
      return ax::marc::Mode::kMathAtomPpmc;
    case 4:
      return ax::marc::Mode::kStructRewritePpmc;
    case 5:
      return ax::marc::Mode::kSyntaxRewritePpmc;
    default:
      throw std::invalid_argument("unsupported MARC mode: " + std::to_string(m));
  }
}

ax::marc::DictMode parse_dict_mode(const std::string& s) {
  if (s == "none") return ax::marc::DictMode::kNone;
  if (s == "atoms") return ax::marc::DictMode::kAtomsOnly;
  if (s == "prefix") return ax::marc::DictMode::kPrefixHeaderDict;
  if (s == "block0") return ax::marc::DictMode::kBlock0Seed;
  if (s == "global") return ax::marc::DictMode::kGlobalHeaderDict;
  if (s == "auto") return ax::marc::DictMode::kAuto;
  throw std::invalid_argument("unknown --dict-mode: " + s);
}

// Procedural >4 GiB synthetic math JSONL input streambuf (zero RAM materialization).
class ProceduralMathStreamBuf final : public std::streambuf {
 public:
  explicit ProceduralMathStreamBuf(std::uint64_t target_bytes)
      : target_bytes_(target_bytes) {}

  std::uint32_t crc32() const noexcept { return crc_; }
  std::uint64_t produced() const noexcept { return emitted_; }

  static std::string make_row(std::uint64_t row_id) {
    const std::uint64_t k = (row_id % 97ULL) + 2ULL;
    const std::uint64_t m = (row_id % 53ULL) + 1ULL;
    return "{\"id\":\"g" + std::to_string(row_id % 4096ULL) +
           "\",\"lhs\":\"sin(" + std::to_string(k) + "*x)*(x + " + std::to_string(m) +
           ")**2\",\"rhs\":\"sin(" + std::to_string(k) + "*x)*(x**2 + " +
           std::to_string(2ULL * m) + "*x + " + std::to_string(m * m) + ")\"}\n";
  }

 protected:
  int_type underflow() override {
    if (gptr() < egptr()) return traits_type::to_int_type(*gptr());
    if (emitted_ >= target_bytes_) return traits_type::eof();

    chunk_.clear();
    chunk_.reserve(65536U);
    while (chunk_.size() < 65000U && emitted_ + chunk_.size() < target_bytes_) {
      std::string row = make_row(row_idx_++);
      const std::uint64_t rem = target_bytes_ - (emitted_ + chunk_.size());
      if (row.size() > rem) {
        row.resize(static_cast<std::size_t>(rem));
      }
      chunk_.append(row);
    }
    const std::span<const std::uint8_t> sp(
        reinterpret_cast<const std::uint8_t*>(chunk_.data()), chunk_.size());
    crc_ = ax::marc::crc32_ieee(sp, crc_);
    emitted_ += chunk_.size();
    char* p = chunk_.data();
    setg(p, p, p + static_cast<std::ptrdiff_t>(chunk_.size()));
    return traits_type::to_int_type(*gptr());
  }

 private:
  std::uint64_t target_bytes_ = 0;
  std::uint64_t emitted_ = 0;
  std::uint64_t row_idx_ = 0;
  std::uint32_t crc_ = 0;
  std::string chunk_;
};

class HashingSinkStreamBuf final : public std::streambuf {
 public:
  std::uint32_t crc32() const noexcept { return crc_; }
  std::uint64_t written() const noexcept { return written_; }

 protected:
  std::streamsize xsputn(const char* s, std::streamsize n) override {
    if (n > 0) {
      const std::span<const std::uint8_t> sp(
          reinterpret_cast<const std::uint8_t*>(s), static_cast<std::size_t>(n));
      crc_ = ax::marc::crc32_ieee(sp, crc_);
      written_ += static_cast<std::uint64_t>(n);
    }
    return n;
  }

  int_type overflow(int_type ch) override {
    if (ch != traits_type::eof()) {
      const auto b = static_cast<std::uint8_t>(ch);
      crc_ = ax::marc::crc32_ieee(std::span<const std::uint8_t>(&b, 1), crc_);
      ++written_;
    }
    return ch;
  }

 private:
  std::uint32_t crc_ = 0;
  std::uint64_t written_ = 0;
};

void print_usage() {
  std::cerr
      << "Usage:\n"
      << "  axiom-marc compress <in|-> <out|-> [--mode 0..5] [--order 0..8]"
      << " [--stream] [--stream-v1] [--dict-mode none|atoms|prefix|block0|global]"
      << " [--cdc] [--no-warm-ppmc] [--no-dedup] [--block-kib K] [--threads N]"
      << " [--max-trie-nodes N] [--max-index-entries N] [--no-passthrough]\n"
      << "  axiom-marc decompress <in|-> <out|-> [--threads N] [--max-bytes N]\n"
      << "  axiom-marc bench <in> [--mode 0..5] [--order 0..8] [--stream] [--stream-v1]"
      << " [--dict-mode none|atoms|prefix|block0|global] [--cdc] [--no-warm-ppmc] [--no-dedup]"
      << " [--block-kib K] [--threads N] [--iters N]\n"
      << "  axiom-marc read-block <marb-file> <block-idx> [--iters N]\n"
      << "  axiom-marc verify-gt4g <tmp-marb-path> [--bytes N] [--threads N]\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 3) {
      print_usage();
      return 2;
    }
    const std::string cmd = argv[1];

    if (cmd == "compress") {
      if (argc < 4) {
        print_usage();
        return 2;
      }
      const std::string in_path = argv[2];
      const std::string out_path = argv[3];
      int mode_int = 4;
      bool mode_explicit = false;
      int order_int = 3;
      bool use_stream = false;
      ax::marc::StreamOptions sopts;

      for (int i = 4; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) {
          mode_int = std::stoi(argv[++i]);
          mode_explicit = true;
        } else if (arg == "--order" && i + 1 < argc) {
          order_int = std::stoi(argv[++i]);
        } else if (arg == "--stream") {
          use_stream = true;
        } else if (arg == "--stream-v1") {
          use_stream = true;
          sopts.stream_version = ax::marc::kStreamVersionV1;
        } else if (arg == "--dict-mode" && i + 1 < argc) {
          sopts.dict_mode = parse_dict_mode(argv[++i]);
        } else if (arg == "--cdc") {
          use_stream = true;
          sopts.content_defined_chunking = true;
        } else if (arg == "--no-newline-align") {
          sopts.newline_align = false;
        } else if (arg == "--no-warm-ppmc") {
          sopts.warm_ppmc_from_dict = false;
        } else if (arg == "--no-dedup") {
          sopts.dedup_identical_blocks = false;
        } else if (arg == "--shared-subtree-kib" && i + 1 < argc) {
          sopts.shared_subtree_cap = static_cast<std::uint32_t>(std::stoul(argv[++i])) * 1024U;
        } else if (arg == "--max-index-entries" && i + 1 < argc) {
          sopts.max_index_entries = std::stoull(argv[++i]);
        } else if (arg == "--block-kib" && i + 1 < argc) {
          sopts.block_bytes = static_cast<std::uint32_t>(std::stoul(argv[++i])) * 1024U;
        } else if (arg == "--threads" && i + 1 < argc) {
          sopts.threads = std::max<std::size_t>(1U, std::stoull(argv[++i]));
        } else if (arg == "--max-trie-nodes" && i + 1 < argc) {
          sopts.max_trie_nodes = std::stoull(argv[++i]);
        } else if (arg == "--no-passthrough") {
          sopts.allow_passthrough = false;
        } else {
          throw std::invalid_argument("unknown argument: " + arg);
        }
      }

      if (use_stream) {
        if (!mode_explicit) mode_int = 5;
        sopts.mode = parse_mode(mode_int);
        sopts.order = static_cast<std::uint8_t>(order_int);

        std::ifstream fin;
        std::uint64_t declared = ax::marc::kUnknownStreamSize;
        if (in_path != "-") {
          fin.open(in_path, std::ios::binary | std::ios::ate);
          if (!fin) throw std::runtime_error("failed to open input file: " + in_path);
          const auto sz = fin.tellg();
          if (sz >= 0) declared = static_cast<std::uint64_t>(sz);
          fin.seekg(0, std::ios::beg);
        }
        std::ofstream fout;
        if (out_path != "-") {
          fout.open(out_path, std::ios::binary | std::ios::trunc);
          if (!fout) throw std::runtime_error("failed to open output file: " + out_path);
        }
        std::istream& in = (in_path == "-") ? std::cin : fin;
        std::ostream& out = (out_path == "-") ? std::cout : fout;
        const auto meta = ax::marc::compress_marc_stream(in, out, sopts, declared);
        if (out_path != "-") {
          std::cout << std::fixed << std::setprecision(4)
                    << "{\"container\":\"MARB\""
                    << ",\"stream_version\":" << static_cast<int>(sopts.stream_version)
                    << ",\"mode\":\"" << meta.mode << "\""
                    << ",\"raw_bytes\":" << meta.raw_bytes
                    << ",\"archive_bytes\":" << meta.archive_bytes
                    << ",\"shared_dict_bytes\":" << meta.shared_dict_bytes
                    << ",\"shared_dict_raw_bytes\":" << meta.shared_dict_raw_bytes
                    << ",\"index_bytes\":" << meta.index_bytes
                    << ",\"blocks\":" << meta.blocks
                    << ",\"passthrough_blocks\":" << meta.passthrough_blocks
                    << ",\"dedup_blocks\":" << meta.dedup_blocks
                    << ",\"bpb_total\":" << meta.bpb_total
                    << ",\"ratio_vs_raw\":" << meta.ratio_vs_raw
                    << ",\"encode_s\":" << meta.encode_s
                    << ",\"peak_rss_mib\":" << current_peak_rss_mib()
                    << ",\"stream_crc32\":" << meta.stream_crc32 << "}\n";
        }
        return 0;
      }

      const auto raw = read_file_bytes(in_path);
      const auto [arc, meta] = ax::marc::compress_marc(
          raw, parse_mode(mode_int), static_cast<std::uint8_t>(order_int),
          sopts.allow_passthrough);
      write_file_bytes(out_path, arc);
      if (out_path != "-") {
        std::cout << std::fixed << std::setprecision(4)
                  << "{\"mode\":\"" << meta.mode << "\""
                  << ",\"raw_bytes\":" << meta.raw_bytes
                  << ",\"archive_bytes\":" << meta.total_archive_bytes
                  << ",\"bpb_total\":" << meta.bpb_total
                  << ",\"ratio_vs_raw\":" << meta.ratio_vs_raw
                  << ",\"encode_s\":" << meta.encode_s
                  << ",\"raw_sha256\":\"" << ax::marc::sha256_hex(raw) << "\""
                  << ",\"archive_sha256\":\"" << ax::marc::sha256_hex(arc) << "\"}\n";
      }
      return 0;
    }

    if (cmd == "decompress") {
      if (argc < 4) {
        print_usage();
        return 2;
      }
      const std::string in_path = argv[2];
      const std::string out_path = argv[3];
      std::size_t threads = 1;
      std::uint64_t max_bytes = ax::marc::kDefaultMaxStreamOutputBytes;
      bool max_explicit = false;
      for (int i = 4; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--threads" && i + 1 < argc) {
          threads = std::max<std::size_t>(1U, std::stoull(argv[++i]));
        } else if (arg == "--max-bytes" && i + 1 < argc) {
          max_bytes = std::stoull(argv[++i]);
          max_explicit = true;
        } else {
          throw std::invalid_argument("unknown argument: " + arg);
        }
      }

      if (in_path != "-") {
        std::ifstream peek_in(in_path, std::ios::binary);
        if (!peek_in) throw std::runtime_error("failed to open input file: " + in_path);
        char magic[4]{};
        peek_in.read(magic, 4);
        if (peek_in.gcount() == 4 && std::memcmp(magic, "MARB", 4) == 0) {
          peek_in.seekg(0, std::ios::beg);
          std::ofstream fout;
          if (out_path != "-") {
            fout.open(out_path, std::ios::binary | std::ios::trunc);
            if (!fout) throw std::runtime_error("failed to open output file: " + out_path);
          }
          std::ostream& out = (out_path == "-") ? std::cout : fout;
          const auto t0 = std::chrono::steady_clock::now();
          const std::uint64_t raw_n =
              ax::marc::decompress_marc_stream(peek_in, out, threads, max_bytes);
          const auto t1 = std::chrono::steady_clock::now();
          const double dec_s = std::chrono::duration<double>(t1 - t0).count();
          if (out_path != "-") {
            std::cout << std::fixed << std::setprecision(4)
                      << "{\"container\":\"MARB\""
                      << ",\"raw_bytes\":" << raw_n
                      << ",\"decode_s\":" << dec_s
                      << ",\"peak_rss_mib\":" << current_peak_rss_mib() << "}\n";
          }
          return 0;
        }
      }

      const auto arc = read_file_bytes(in_path);
      const std::size_t max_v1 = max_explicit ? static_cast<std::size_t>(max_bytes)
                                              : ax::marc::kDefaultMaxOutputBytes;
      const auto t0 = std::chrono::steady_clock::now();
      const auto raw = ax::marc::decompress_marc(arc, max_v1);
      const auto t1 = std::chrono::steady_clock::now();
      const double dec_s = std::chrono::duration<double>(t1 - t0).count();
      write_file_bytes(out_path, raw);
      if (out_path != "-") {
        std::cout << std::fixed << std::setprecision(4)
                  << "{\"archive_bytes\":" << arc.size()
                  << ",\"raw_bytes\":" << raw.size()
                  << ",\"decode_s\":" << dec_s
                  << ",\"peak_rss_mib\":" << current_peak_rss_mib()
                  << ",\"raw_sha256\":\"" << ax::marc::sha256_hex(raw) << "\"}\n";
      }
      return 0;
    }

    if (cmd == "read-block") {
      if (argc < 4) {
        print_usage();
        return 2;
      }
      const std::string in_path = argv[2];
      const std::size_t bidx = std::stoull(argv[3]);
      int iters = 5;
      for (int i = 4; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--iters" && i + 1 < argc) {
          iters = std::max(1, std::stoi(argv[++i]));
        } else {
          throw std::invalid_argument("unknown argument: " + arg);
        }
      }

      // Cold open + single block read
      const auto tc0 = std::chrono::steady_clock::now();
      std::ifstream fin_cold(in_path, std::ios::binary);
      if (!fin_cold) throw std::runtime_error("failed to open: " + in_path);
      ax::marc::MarbRandomReader rdr(fin_cold);
      const auto blk = rdr.read_block(bidx);
      const auto tc1 = std::chrono::steady_clock::now();
      const double cold_us =
          std::chrono::duration<double, std::micro>(tc1 - tc0).count();
      const std::size_t meta_bytes = rdr.metadata_bytes_loaded();
      const std::size_t cold_io = rdr.last_read_io_bytes();

      // Warm block reads on already-open MarbRandomReader
      const auto tw0 = std::chrono::steady_clock::now();
      std::size_t warm_io = 0;
      for (int i = 0; i < iters; ++i) {
        const auto wb = rdr.read_block(bidx);
        warm_io = rdr.last_read_io_bytes();
        if (wb.size() != blk.size()) return 1;
      }
      const auto tw1 = std::chrono::steady_clock::now();
      const double warm_us =
          std::chrono::duration<double, std::micro>(tw1 - tw0).count() / iters;

      std::cout << std::fixed << std::setprecision(3)
                << "{\"block_index\":" << bidx
                << ",\"block_count\":" << rdr.block_count()
                << ",\"stream_version\":" << static_cast<int>(rdr.stream_version())
                << ",\"metadata_bytes_loaded\":" << meta_bytes
                << ",\"cold_payload_io_bytes\":" << cold_io
                << ",\"warm_payload_io_bytes\":" << warm_io
                << ",\"decoded_bytes\":" << blk.size()
                << ",\"cold_total_us\":" << cold_us
                << ",\"warm_read_us\":" << warm_us
                << ",\"crc32\":" << ax::marc::crc32_ieee(blk)
                << ",\"peak_rss_mib\":" << current_peak_rss_mib() << "}\n";
      return 0;
    }

    if (cmd == "verify-gt4g") {
      const std::string marb_path = argv[2];
      std::uint64_t target_bytes = 4563402752ULL;  // 4.25 GiB (> 2^32)
      std::size_t threads = 8;
      for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--bytes" && i + 1 < argc) {
          target_bytes = std::stoull(argv[++i]);
        } else if (arg == "--threads" && i + 1 < argc) {
          threads = std::max<std::size_t>(1U, std::stoull(argv[++i]));
        } else {
          throw std::invalid_argument("unknown argument: " + arg);
        }
      }

      ax::marc::StreamOptions sopts;
      sopts.mode = ax::marc::Mode::kSyntaxRewritePpmc;
      sopts.order = 3;
      sopts.block_bytes = 1024U * 1024U;
      sopts.threads = threads;
      sopts.dict_mode = ax::marc::DictMode::kPrefixHeaderDict;
      sopts.warm_ppmc_from_dict = true;
      sopts.dedup_identical_blocks = true;

      const auto t0 = std::chrono::steady_clock::now();
      ProceduralMathStreamBuf gen_buf(target_bytes);
      std::istream gen_in(&gen_buf);
      std::ofstream fout(marb_path, std::ios::binary | std::ios::trunc);
      if (!fout) throw std::runtime_error("failed to open temp marb: " + marb_path);
      const auto meta = ax::marc::compress_marc_stream(gen_in, fout, sopts, target_bytes);
      fout.close();
      const auto t1 = std::chrono::steady_clock::now();

      if (gen_buf.produced() != target_bytes || meta.raw_bytes != target_bytes ||
          meta.stream_crc32 != gen_buf.crc32()) {
        throw std::runtime_error("verify-gt4g: encode byte count or CRC mismatch");
      }

      // Random-access read past the 4 GiB (2^32 = 4,294,967,296) boundary!
      std::uint64_t last_blk_off = 0;
      std::size_t rdr_meta_bytes = 0;
      {
        std::ifstream rfin(marb_path, std::ios::binary);
        ax::marc::MarbRandomReader rdr(rfin, target_bytes + 1024ULL);
        rdr_meta_bytes = rdr.metadata_bytes_loaded();
        const std::size_t last_idx = rdr.block_count() - 1U;
        last_blk_off = rdr.blocks()[last_idx].raw_offset;
        const auto last_blk = rdr.read_block(last_idx);
        if (last_blk.size() != rdr.blocks()[last_idx].raw_len) {
          throw std::runtime_error("verify-gt4g: last block random-access size mismatch");
        }
        if (target_bytes > 4350000000ULL) {
          const auto sl = rdr.read_raw_slice(4320000000ULL, 4096U);
          if (sl.size() != 4096U) {
            throw std::runtime_error("verify-gt4g: >4GiB slice read failed");
          }
        }
      }

      // Full streaming decompression + CRC verification
      const auto t2 = std::chrono::steady_clock::now();
      std::ifstream dfin(marb_path, std::ios::binary);
      HashingSinkStreamBuf sink_buf;
      std::ostream dout(&sink_buf);
      const std::uint64_t dec_bytes =
          ax::marc::decompress_marc_stream(dfin, dout, threads, target_bytes + 1024ULL);
      dfin.close();
      const auto t3 = std::chrono::steady_clock::now();
      std::remove(marb_path.c_str());

      if (dec_bytes != target_bytes || sink_buf.written() != target_bytes ||
          sink_buf.crc32() != gen_buf.crc32()) {
        throw std::runtime_error("verify-gt4g: decoded stream byte count or CRC mismatch");
      }

      const double enc_s = std::chrono::duration<double>(t1 - t0).count();
      const double dec_s = std::chrono::duration<double>(t3 - t2).count();
      std::cout << std::fixed << std::setprecision(4)
                << "{\"verified_gt4g\":true"
                << ",\"raw_bytes\":" << target_bytes
                << ",\"archive_bytes\":" << meta.archive_bytes
                << ",\"blocks\":" << meta.blocks
                << ",\"dedup_blocks\":" << meta.dedup_blocks
                << ",\"last_block_raw_offset\":" << last_blk_off
                << ",\"reader_metadata_bytes\":" << rdr_meta_bytes
                << ",\"stream_crc32\":" << meta.stream_crc32
                << ",\"encode_s\":" << enc_s
                << ",\"decode_s\":" << dec_s
                << ",\"peak_rss_mib\":" << current_peak_rss_mib() << "}\n";
      return 0;
    }

    if (cmd == "bench") {
      const std::string in_path = argv[2];
      int mode_int = 4;
      bool mode_explicit = false;
      int order_int = 3;
      int iters = 3;
      bool use_stream = false;
      ax::marc::StreamOptions sopts;

      for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) {
          mode_int = std::stoi(argv[++i]);
          mode_explicit = true;
        } else if (arg == "--order" && i + 1 < argc) {
          order_int = std::stoi(argv[++i]);
        } else if (arg == "--stream") {
          use_stream = true;
        } else if (arg == "--stream-v1") {
          use_stream = true;
          sopts.stream_version = ax::marc::kStreamVersionV1;
        } else if (arg == "--dict-mode" && i + 1 < argc) {
          sopts.dict_mode = parse_dict_mode(argv[++i]);
        } else if (arg == "--cdc") {
          use_stream = true;
          sopts.content_defined_chunking = true;
        } else if (arg == "--no-newline-align") {
          sopts.newline_align = false;
        } else if (arg == "--no-warm-ppmc") {
          sopts.warm_ppmc_from_dict = false;
        } else if (arg == "--no-dedup") {
          sopts.dedup_identical_blocks = false;
        } else if (arg == "--shared-subtree-kib" && i + 1 < argc) {
          sopts.shared_subtree_cap = static_cast<std::uint32_t>(std::stoul(argv[++i])) * 1024U;
        } else if (arg == "--max-index-entries" && i + 1 < argc) {
          sopts.max_index_entries = std::stoull(argv[++i]);
        } else if (arg == "--block-kib" && i + 1 < argc) {
          sopts.block_bytes = static_cast<std::uint32_t>(std::stoul(argv[++i])) * 1024U;
        } else if (arg == "--threads" && i + 1 < argc) {
          sopts.threads = std::max<std::size_t>(1U, std::stoull(argv[++i]));
        } else if (arg == "--max-trie-nodes" && i + 1 < argc) {
          sopts.max_trie_nodes = std::stoull(argv[++i]);
        } else if (arg == "--no-fast-bailout") {
          sopts.high_entropy_bailout = false;
        } else if (arg == "--iters" && i + 1 < argc) {
          iters = std::max(1, std::stoi(argv[++i]));
        } else if (arg == "--no-passthrough") {
          sopts.allow_passthrough = false;
        } else {
          throw std::invalid_argument("unknown argument: " + arg);
        }
      }

      const auto raw = read_file_bytes(in_path);
      if (use_stream) {
        if (!mode_explicit) mode_int = 5;
        sopts.mode = parse_mode(mode_int);
        sopts.order = static_cast<std::uint8_t>(order_int);

        auto [arc, meta] = ax::marc::compress_marc_framed(raw, sopts);
        const std::string arc_str(reinterpret_cast<const char*>(arc.data()), arc.size());
        {
          std::istringstream iss(arc_str, std::ios::binary);
          std::ostringstream oss(std::ios::binary);
          ax::marc::decompress_marc_stream(iss, oss, sopts.threads);
          const std::string dec_s_str = oss.str();
          if (dec_s_str.size() != raw.size() ||
              (!raw.empty() && std::memcmp(dec_s_str.data(), raw.data(), raw.size()) != 0)) {
            std::cerr << "FATAL: MARB round-trip mismatch\n";
            return 1;
          }
        }

        const auto t_enc0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
          auto [a, m] = ax::marc::compress_marc_framed(raw, sopts);
          if (a.size() != arc.size()) return 1;
        }
        const auto t_enc1 = std::chrono::steady_clock::now();
        const double enc_s =
            std::chrono::duration<double>(t_enc1 - t_enc0).count() / iters;

        const auto t_dec0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
          std::istringstream iss(arc_str, std::ios::binary);
          std::ostringstream oss(std::ios::binary);
          const auto n = ax::marc::decompress_marc_stream(iss, oss, sopts.threads);
          if (n != raw.size()) return 1;
        }
        const auto t_dec1 = std::chrono::steady_clock::now();
        const double dec_s =
            std::chrono::duration<double>(t_dec1 - t_dec0).count() / iters;

        // Measure cold & warm random-access latency on interior block (blocks / 2)
        double cold_blk_us = 0.0;
        double warm_blk_us = 0.0;
        std::size_t cold_io = 0;
        std::size_t warm_io = 0;
        std::size_t rdr_meta = 0;
        if (meta.blocks > 0U) {
          const std::size_t mid_b = meta.blocks / 2U;
          const auto tc0 = std::chrono::steady_clock::now();
          std::istringstream riss(arc_str, std::ios::binary);
          ax::marc::MarbRandomReader rdr(riss);
          const auto b0 = rdr.read_block(mid_b);
          const auto tc1 = std::chrono::steady_clock::now();
          cold_blk_us = std::chrono::duration<double, std::micro>(tc1 - tc0).count();
          rdr_meta = rdr.metadata_bytes_loaded();
          cold_io = rdr.last_read_io_bytes();

          const auto tw0 = std::chrono::steady_clock::now();
          for (int i = 0; i < iters; ++i) {
            const auto bw = rdr.read_block(mid_b);
            warm_io = rdr.last_read_io_bytes();
            if (bw.size() != b0.size()) return 1;
          }
          const auto tw1 = std::chrono::steady_clock::now();
          warm_blk_us =
              std::chrono::duration<double, std::micro>(tw1 - tw0).count() / iters;
        }

        const double mib = static_cast<double>(raw.size()) / (1024.0 * 1024.0);
        const double enc_mb_s = (enc_s > 0.0) ? (mib / enc_s) : 0.0;
        const double dec_mb_s = (dec_s > 0.0) ? (mib / dec_s) : 0.0;
        std::cout << std::fixed << std::setprecision(6)
                  << "{\"container\":\"MARB\""
                  << ",\"stream_version\":" << static_cast<int>(sopts.stream_version)
                  << ",\"mode\":\"" << meta.mode << "\""
                  << ",\"threads\":" << sopts.threads
                  << ",\"block_bytes\":" << sopts.block_bytes
                  << ",\"blocks\":" << meta.blocks
                  << ",\"passthrough_blocks\":" << meta.passthrough_blocks
                  << ",\"dedup_blocks\":" << meta.dedup_blocks
                  << ",\"shared_dict_bytes\":" << meta.shared_dict_bytes
                  << ",\"shared_dict_raw_bytes\":" << meta.shared_dict_raw_bytes
                  << ",\"index_bytes\":" << meta.index_bytes
                  << ",\"reader_metadata_bytes\":" << rdr_meta
                  << ",\"cold_block_io_bytes\":" << cold_io
                  << ",\"warm_block_io_bytes\":" << warm_io
                  << ",\"cold_block_read_us\":" << cold_blk_us
                  << ",\"warm_block_read_us\":" << warm_blk_us
                  << ",\"raw_bytes\":" << raw.size()
                  << ",\"archive_bytes\":" << arc.size()
                  << ",\"bpb_total\":" << meta.bpb_total
                  << ",\"ratio_vs_raw\":" << meta.ratio_vs_raw
                  << ",\"iters\":" << iters
                  << ",\"encode_s\":" << enc_s
                  << ",\"decode_s\":" << dec_s
                  << ",\"encode_mb_s\":" << enc_mb_s
                  << ",\"decode_mb_s\":" << dec_mb_s
                  << ",\"peak_rss_mib\":" << current_peak_rss_mib()
                  << ",\"stream_crc32\":" << meta.stream_crc32
                  << ",\"raw_sha256\":\"" << ax::marc::sha256_hex(raw) << "\""
                  << ",\"archive_sha256\":\"" << ax::marc::sha256_hex(arc) << "\""
                  << ",\"sha256_verified\":true}\n";
        return 0;
      }

      const auto mode = parse_mode(mode_int);
      const auto order = static_cast<std::uint8_t>(order_int);

      auto [arc, meta] = ax::marc::compress_marc(raw, mode, order, sopts.allow_passthrough);
      auto dec = ax::marc::decompress_marc(arc);
      if (dec != raw) {
        std::cerr << "FATAL: round-trip mismatch\n";
        return 1;
      }

      const auto t_enc0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; ++i) {
        auto [a, m] = ax::marc::compress_marc(raw, mode, order, sopts.allow_passthrough);
        if (a.size() != arc.size()) return 1;
      }
      const auto t_enc1 = std::chrono::steady_clock::now();
      const double enc_s =
          std::chrono::duration<double>(t_enc1 - t_enc0).count() / iters;

      const auto t_dec0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; ++i) {
        auto d = ax::marc::decompress_marc(arc);
        if (d.size() != raw.size()) return 1;
      }
      const auto t_dec1 = std::chrono::steady_clock::now();
      const double dec_s =
          std::chrono::duration<double>(t_dec1 - t_dec0).count() / iters;

      const double mib = static_cast<double>(raw.size()) / (1024.0 * 1024.0);
      const double enc_mb_s = (enc_s > 0.0) ? (mib / enc_s) : 0.0;
      const double dec_mb_s = (dec_s > 0.0) ? (mib / dec_s) : 0.0;

      std::cout << std::fixed << std::setprecision(6)
                << "{\"container\":\"MARC\""
                << ",\"mode\":\"" << meta.mode << "\""
                << ",\"raw_bytes\":" << raw.size()
                << ",\"archive_bytes\":" << arc.size()
                << ",\"bpb_total\":" << meta.bpb_total
                << ",\"ratio_vs_raw\":" << meta.ratio_vs_raw
                << ",\"iters\":" << iters
                << ",\"encode_s\":" << enc_s
                << ",\"decode_s\":" << dec_s
                << ",\"encode_mb_s\":" << enc_mb_s
                << ",\"decode_mb_s\":" << dec_mb_s
                << ",\"peak_rss_mib\":" << current_peak_rss_mib()
                << ",\"raw_sha256\":\"" << ax::marc::sha256_hex(raw) << "\""
                << ",\"archive_sha256\":\"" << ax::marc::sha256_hex(arc) << "\""
                << ",\"sha256_verified\":true}\n";
      return 0;
    }

    print_usage();
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "axiom-marc error: " << e.what() << "\n";
    return 1;
  }
}
