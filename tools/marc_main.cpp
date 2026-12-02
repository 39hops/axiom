#include "ax/core/marc.hpp"

#include <chrono>
#include <cstdlib>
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
    default:
      throw std::invalid_argument("unsupported MARC mode: " + std::to_string(m));
  }
}

void print_usage() {
  std::cerr
      << "Usage:\n"
      << "  axiom-marc compress <in> <out> [--mode 1..4] [--order 0..8] [--no-passthrough]\n"
      << "  axiom-marc decompress <in> <out> [--max-bytes N]\n"
      << "  axiom-marc bench <in> [--mode 1..4] [--order 0..8] [--iters N]\n";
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
      int order_int = 3;
      bool allow_passthrough = true;
      for (int i = 4; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) {
          mode_int = std::stoi(argv[++i]);
        } else if (arg == "--order" && i + 1 < argc) {
          order_int = std::stoi(argv[++i]);
        } else if (arg == "--no-passthrough") {
          allow_passthrough = false;
        } else {
          throw std::invalid_argument("unknown argument: " + arg);
        }
      }
      const auto raw = read_file_bytes(in_path);
      const auto [arc, meta] = ax::marc::compress_marc(
          raw, parse_mode(mode_int), static_cast<std::uint8_t>(order_int),
          allow_passthrough);
      write_file_bytes(out_path, arc);
      std::cout << std::fixed << std::setprecision(4)
                << "{\"mode\":\"" << meta.mode << "\""
                << ",\"raw_bytes\":" << meta.raw_bytes
                << ",\"archive_bytes\":" << meta.total_archive_bytes
                << ",\"bpb_total\":" << meta.bpb_total
                << ",\"ratio_vs_raw\":" << meta.ratio_vs_raw
                << ",\"encode_s\":" << meta.encode_s
                << ",\"raw_sha256\":\"" << ax::marc::sha256_hex(raw) << "\""
                << ",\"archive_sha256\":\"" << ax::marc::sha256_hex(arc) << "\"}\n";
      return 0;
    }

    if (cmd == "decompress") {
      if (argc < 4) {
        print_usage();
        return 2;
      }
      const std::string in_path = argv[2];
      const std::string out_path = argv[3];
      std::size_t max_bytes = ax::marc::kDefaultMaxOutputBytes;
      for (int i = 4; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--max-bytes" && i + 1 < argc) {
          max_bytes = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else {
          throw std::invalid_argument("unknown argument: " + arg);
        }
      }
      const auto arc = read_file_bytes(in_path);
      const auto t0 = std::chrono::steady_clock::now();
      const auto raw = ax::marc::decompress_marc(arc, max_bytes);
      const auto t1 = std::chrono::steady_clock::now();
      const double dec_s = std::chrono::duration<double>(t1 - t0).count();
      write_file_bytes(out_path, raw);
      std::cout << std::fixed << std::setprecision(4)
                << "{\"archive_bytes\":" << arc.size()
                << ",\"raw_bytes\":" << raw.size()
                << ",\"decode_s\":" << dec_s
                << ",\"raw_sha256\":\"" << ax::marc::sha256_hex(raw) << "\"}\n";
      return 0;
    }

    if (cmd == "bench") {
      const std::string in_path = argv[2];
      int mode_int = 4;
      int order_int = 3;
      int iters = 5;
      bool allow_passthrough = true;
      for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) {
          mode_int = std::stoi(argv[++i]);
        } else if (arg == "--order" && i + 1 < argc) {
          order_int = std::stoi(argv[++i]);
        } else if (arg == "--iters" && i + 1 < argc) {
          iters = std::max(1, std::stoi(argv[++i]));
        } else if (arg == "--no-passthrough") {
          allow_passthrough = false;
        } else {
          throw std::invalid_argument("unknown argument: " + arg);
        }
      }
      const auto raw = read_file_bytes(in_path);
      const auto mode = parse_mode(mode_int);
      const auto order = static_cast<std::uint8_t>(order_int);

      // Warmup + exactness check
      auto [arc, meta] = ax::marc::compress_marc(raw, mode, order, allow_passthrough);
      auto dec = ax::marc::decompress_marc(arc);
      if (dec != raw) {
        std::cerr << "FATAL: round-trip mismatch\n";
        return 1;
      }

      const auto t_enc0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; ++i) {
        auto [a, m] = ax::marc::compress_marc(raw, mode, order, allow_passthrough);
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
                << "{\"mode\":\"" << meta.mode << "\""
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
