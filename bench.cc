// Compares the speed of markus.h to that of cmark. "make bench" builds and runs
// it.
//
// Usage: bench [FILE]... [--samples FILE...]
//
// Converts each file with cmark, with MarkdownToHtml(), and with Parse() and
// RenderHtml(). They take turns, and the fastest run of each counts. The files
// after --samples are short, so they are repeated 200 times; what counts for
// them is how much faster markus is on average.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "cmark.h"
#include "markus.h"

namespace {

constexpr int kRounds = 30;
constexpr int kSampleRepetitions = 200;

std::string CmarkHtml(const std::string& text) {
  char* const html =
      cmark_markdown_to_html(text.data(), text.size(), CMARK_OPT_UNSAFE);
  std::string result(html);
  std::free(html);
  return result;
}

// A part of each result goes here, so that the compiler cannot leave out what
// is measured.
volatile char sink;

void RunCmark(const std::string& text) {
  char* const html =
      cmark_markdown_to_html(text.data(), text.size(), CMARK_OPT_UNSAFE);
  sink = html[0];
  std::free(html);
}

void RunMarkdownToHtml(const std::string& text) {
  sink = markus::MarkdownToHtml(text)[0];
}

void RunParseAndRenderHtml(const std::string& text) {
  sink = markus::RenderHtml(markus::Parse(text))[0];
}

// Measures how long a conversion takes.
class Timer {
 public:
  using Conversion = void (*)(const std::string&);

  Timer(Conversion conversion, const std::string* text)
      : conversion_(conversion), text_(*text) {
    // A run should take at least 2 ms, or it cannot be measured precisely.
    Run();
    repetitions_ = 1 + static_cast<int>(0.002 / seconds_);
  }

  void Run() {
    using Clock = std::chrono::steady_clock;
    const Clock::time_point start = Clock::now();
    for (int i = 0; i < repetitions_; ++i) conversion_(text_);
    const std::chrono::duration<double> time = Clock::now() - start;
    seconds_ = std::min(seconds_, time.count() / repetitions_);
  }

  double megabytes_per_second() const {
    return static_cast<double>(text_.size()) / 1e6 / seconds_;
  }

 private:
  const Conversion conversion_;
  const std::string& text_;
  int repetitions_ = 1;
  double seconds_ = 1e9;  // Per conversion, in the fastest run.
};

// How many times as fast as cmark markus is.
struct Speedup {
  double html;
  double ast;
};

void PrintRow(const std::string& name, const std::string& size,
              const std::string& cmark, const std::string& html,
              const std::string& ast) {
  std::printf("| %-24s | %8s | %9s | %20s | %22s |\n", name.c_str(),
              size.c_str(), cmark.c_str(), html.c_str(), ast.c_str());
}

void PrintHeader() {
  PrintRow("Input", "Size", "cmark", "MarkdownToHtml", "Parse + RenderHtml");
  PrintRow(std::string(24, '-'), std::string(7, '-') + ":",
           std::string(8, '-') + ":", std::string(19, '-') + ":",
           std::string(21, '-') + ":");
}

template <typename... Args>
std::string Format(const char* format, Args... args) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), format, args...);
  return buffer;
}

// Measures one input and prints the results. The conversions take turns, so
// that all of them suffer alike when the machine is busy.
Speedup Measure(const std::string& name, const std::string& text) {
  Timer cmark(RunCmark, &text);
  Timer html(RunMarkdownToHtml, &text);
  Timer ast(RunParseAndRenderHtml, &text);
  for (int i = 0; i < kRounds; ++i) {
    cmark.Run();
    html.Run();
    ast.Run();
  }
  const double base = cmark.megabytes_per_second();
  const Speedup speedup = {html.megabytes_per_second() / base,
                           ast.megabytes_per_second() / base};
  PrintRow(
      name, Format("%.0f KB", static_cast<double>(text.size()) / 1e3),
      Format("%.0f MB/s", base),
      Format("%.0f MB/s (%.1fx)", html.megabytes_per_second(), speedup.html),
      Format("%.0f MB/s (%.1fx)", ast.megabytes_per_second(), speedup.ast));
  std::fflush(stdout);
  return speedup;
}

// Prints the average and the minimum of the samples.
void PrintSummary(const std::vector<Speedup>& speedups) {
  double html = 0;
  double ast = 0;
  Speedup slowest = speedups.front();
  for (const Speedup& speedup : speedups) {
    html += std::log(speedup.html);
    ast += std::log(speedup.ast);
    slowest.html = std::min(slowest.html, speedup.html);
    slowest.ast = std::min(slowest.ast, speedup.ast);
  }
  const double count = static_cast<double>(speedups.size());
  PrintRow("Average of the samples", "", "",
           Format("%.1fx", std::exp(html / count)),
           Format("%.1fx", std::exp(ast / count)));
  PrintRow("Slowest of the samples", "", "", Format("%.1fx", slowest.html),
           Format("%.1fx", slowest.ast));
}

}  // namespace

int main(int argc, char* argv[]) {
  bool is_sample = false;
  bool is_same = true;
  std::vector<Speedup> samples;
  PrintHeader();
  for (int i = 1; i < argc; ++i) {
    const std::string_view path = argv[i];
    if (path == "--samples") {
      is_sample = true;
      continue;
    }
    std::ifstream file(argv[i], std::ios::binary);
    const std::string content((std::istreambuf_iterator<char>(file)),
                              std::istreambuf_iterator<char>());
    if (content.empty()) {
      std::fprintf(stderr, "Cannot read %s.\n", argv[i]);
      return 2;
    }
    std::string text = content;
    for (int n = 1; is_sample && n < kSampleRepetitions; ++n) text += content;
    const std::string name(path.substr(path.rfind('/') + 1));
    const Speedup speedup = Measure(name, text);
    if (is_sample) samples.push_back(speedup);
    const std::string expected = CmarkHtml(text);
    if (markus::MarkdownToHtml(text) != expected.c_str() ||
        markus::RenderHtml(markus::Parse(text)) != expected.c_str()) {
      std::fprintf(stderr, "The output for %s differs from cmark's.\n",
                   argv[i]);
      is_same = false;
    }
  }
  if (!samples.empty()) PrintSummary(samples);
  return is_same ? 0 : 1;
}
