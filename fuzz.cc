// Fuzz test for markus.h. "make fuzz" builds and runs it.
//
// Makes up documents and checks for each of them that
//
// * MarkdownToHtml() returns the same HTML as cmark, after cmark.patch has
//   fixed what is wrong with cmark;
// * so does the portable code that is used on machines without SIMD;
// * RenderHtml() returns the same for the document that Parse() returns, and
//   for what InlineParser makes of a paragraph;
// * nothing crashes or takes much longer than usual, and the sanitizers have
//   nothing to report.
//
// A document that fails is made as short as possible and printed.
//
// Usage: fuzz SECONDS SEED [FILE]...
//
// The files are documents to make variations of. A run with the same seed makes
// up the same documents again. Seed 0 stands for a random one.

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

// The library without SIMD, in a namespace of its own.
#define MARKUS_NO_SIMD
#define markus markus_portable
#include "markus.h"
#undef markus
#undef MARKUS_NO_SIMD
#undef MARKUS_H_
#undef MARKUS_ALWAYS_INLINE_
#undef MARKUS_NOINLINE_
#include "markus.h"

// These belong to cmark.
#include "cmark.h"
#include "utf8.h"

namespace {

// This defines `cmark_entities` and `cmark_entity_text`.
#include "entities.inc"

using Clock = std::chrono::steady_clock;
using std::string_view_literals::operator""sv;

constexpr const char* kFailurePath = "out/failure.md";
constexpr size_t kMaxDocumentSize = 1 << 16;

// =============================================================================
// Documents
// =============================================================================

// Documents are made of these pieces. Some are listed more than once, so that
// they are used more often.
// clang-format off
constexpr std::string_view kBlockPieces[] = {
    "\n", "\n", "\n", "\n\n", "\n\n\n", "\n ", "\n  ", "\n   ", "\n    ",
    "\n\t", "\n- ", "\n> ", "\n1. ", " ", " ", "  ", "   ", "    ", "\t", ">",
    "> ", "-", "- ", "- ", "*", "* ", "+ ", "1.", "1. ", "2) ", "10. ", "0. ",
    "#", "# ", "## ", " #", "```", "````", "~~~", "``` x y\n", "~~~ `\n",
    "```a&#12;b\n", "```language-x\n", "~~~&#32;&auml;\\~\n", "---", "***",
    "* * *", "- - -", "___", "===", "=", "--", "<div>", "</div>", "<DIV", "</p",
    "<hr/>", "<pre/>", "<pre>", "</pre>", "<script>", "</script>", "<style",
    "</style>", "<textarea>", "<ARTICLE>", "<!--", "-->", "<?", "?>", "<!X",
    "<![CDATA[", "]]>", "<b>", "</b>", "<b", "</x >", "<x y='z'>", "<td\n",
    "<a@b.c>", "[foo]: /url", "[foo]: ", "[a]: /u", "[foo]", "[", "]", ":",
    "/u", "\"t\"", "'t'", "(t)", "\"", "\\", "\\\n", "  \n", "`", "a", "b",
    "foo", "bar baz"};

constexpr std::string_view kInlinePieces[] = {
    "*", "*", "**", "**", "***", "_", "_", "__", "___", "`", "``", "```", "[",
    "[", "]", "]", "(", ")", "!", "![", "](", "](/u", "](/u)", "](/u \"t\")",
    "](<u v>)", "](u 't\" \\' &amp;')", "](u\n(t))", "][", "[]", "[ ]", "[a]",
    "[foo]", "<", ">", "<a", "<a href=\"x\">", "</a>", "<b/>", "<b\n",
    "<http://a.b?c&amp;d>", "<http://a.b\\[>", "<ab:>", "<a:b>", "<x+y.z-1:",
    "<ab:c d>", "<ab:\x7F>", "<a@b.c>", "<!a@b.c>", "<?a@b>", "<a@b-c.d>",
    "<a@b-.c>", "<a@-b>", "<a@b..c>", "<.!#$%&'*+/=?^_`{|}~-@a>", "@", "a@b",
    "@b>", "a.b", "mailto:", "<!--", "-->", "--", "-", "<?", "?>", "<!", "<!A",
    "<![CDATA[", "]]>", "&", ";", "&amp;", "&copy;", "&nGt;", "&quot;", "&lt;",
    "&ouml;", "&bogus;", "&#65;", "&#x41;", "&#0;", "&#10;", "&#42;",
    "&#x1F600;", "&#x", "\\", "\\*", "\\<", "\\&", "\\\\", "\\\n", "\"", "'",
    "a", "b", "foo", "A", "Z", "0", "9", " ", " ", "\t", "\n", "\n ", "\n  ",
    " \n", "  \n", "   \n", "\t\n", "\xC2\xA0", "\xC2\xA3", "\xC3\xA9",
    "\xE2\x80\x9C", "\xE2\x82\xAC", "\xE4\xB8\xAD", "\xF0\x9F\x98\x80", ".",
    ",", "=", "/", "#", "%", "%20", "{"};

constexpr std::string_view kReferencePieces[] = {
    "[foo]: /url\n", "[foo]: /url 'title'\n", "[foo]:\n/url\n", "[foo]: <>\n",
    "[foo]: <a b>\n", "[foo]: /2 \"t\"\n", "[a]: u (t)\n", "[a]: u\n\"t\" x\n",
    "[a]: u\n'm\nn'\n", "[a\\]b]: /x\n", "[a  b]: /y\n", "[\xC3\x89]: /e\n",
    "[\xC3\x9F]: /s\n", "[foo]", "[foo][]", "[x][foo]", "[foo][a]", "[foo] [a]",
    "[foo][ ]", "[foo][a\\]", "[foo](/u)", "![foo]", "[A]", "![x *y* `z`][foo]",
    "[FOO]", "[\xC3\xA9]", "[SS]", "[\xE1\xBA\x9E]", "[a\nb]", "[a b]",
    "[a\\]b]", "[x](", "[", "]", ":", " ", "\n", "\n\n", "*", "**", "a", "`",
    "- ", "> ", "    ", "---\n", "===\n", "\\", "&amp;"};

constexpr std::string_view kOddPieces[] = {
    "\r", "\r\n", "\n\r", "\0"sv, "\xEF\xBB\xBF", "\xEF\xBF\xBD", "\x01", "\v",
    "\f", "\x7F", "\xC2\x85", "\xC2\xAD", "\xE2\x80\xA8", "\xC4\xB0",
    "\xEF\xAC\x83", "\xF3\xA0\x80\xA0",
    // These are not UTF-8.
    "\x80", "\xC3", "\xE2\x80", "\xED\xA0\x80", "\xF0\x9F\x98", "\xFF"};

constexpr std::string_view kCharacters =
    "\n\n\n  \t>-*+1.)#`~=_[]()!<>&;\\\"'ab:/\xC3\xA9";

// The parts of links and link reference definitions.
constexpr std::string_view kLinkStarts[] = {
    "](", "[a](", "[a](", "![a](", "[foo]:", "\n[a]:", "\n\n[foo]:"};
constexpr std::string_view kDestinations[] = {
    "u", "/u", "", "<>", "<u>", "<u v>", "<u\\>v>", "<u\\\nv>", "<u\\", "<u<v>",
    "<\tu >", "(u)", "((u)", "u)", "\\(u", "u\\)", "u\\", "\\\\", "'\"", "[u]",
    "#u", "%C3", "\xC3\xA9", "&ouml;", "&#32;", "\\&amp;", "u\tv", "u\x01",
    "\x7Fu"};
constexpr std::string_view kTitles[] = {
    "\"t\"", "'t'", "(t)", "\"\"", "''", "()", "\"\\\"\"", "'\\''", "(\\))",
    "\"t\\\"", "(t(", "((t))", "\"\\\\\"", "\"\\\\*\"", "\"&quot;\\&amp;\"",
    "\"t\nu\"", "'t\\\nu'", "(\n)", "\"t\n\nu\"", "\"t", "t", "\"t\"u",
    "\\\"t\""};
constexpr std::string_view kGaps[] = {
    " ", " ", " ", "", "  ", "\t", "\n", " \n ", "\n    ", "\n\n", "\xC2\xA0"};
constexpr std::string_view kLinkEnds[] = {")", ")", "\n", "\n", "", " x\n"};

// Whitespace, the first and the last code points of each length in UTF-8, and
// those around what is invalid.
constexpr uint32_t kCodePoints[] = {
    0x9, 0xA, 0xB, 0xC, 0xD, 0x20, 0xA0, 0x0, 0x1, 0x7F, 0x80, 0x7FF, 0x800,
    0xD7FF, 0xD800, 0xDFFF, 0xE000, 0xFFFF, 0x10000, 0x10FFFF, 0x110000,
    0x9999999};

// The parts of HTML tags.
constexpr std::string_view kTagStarts[] = {
    "<a", "<a", "</a", "<B1-c", "<1", "< a", "\n<a", "\n   <a", "\n<div",
    "\n</div", "\n<script", "\n<style", "\n<PRE", "\n<textarea"};
constexpr std::string_view kAttributes[] = {
    " b", " b=c", " b='c'", " b=\"c\"", " b=''", " b=\"\"", " b = c",
    "\nb\n=\n'c\nd'", "\tb", " :b_.1-=c", " 1b", " b=", " b='c", " b=c\"",
    " b='c'd", " b=`", " b=<", "=", "/", " *b*", " b='*'", " b=\">\"", "\n\n"};
constexpr std::string_view kTagEnds[] = {
    ">", ">", ">", "/>", " >", " />", "/ >", "\n>", "", "</a>", ">\n", "/>\n",
    "></script>", "\n</style>x\n", "\n</pre>\n"};

// What comes before and after something that contains other things.
constexpr std::string_view kWrappers[][2] = {
    {"[", "](u)"}, {"[", "](u)"}, {"[", "][a]"}, {"[", "]"}, {"![", "](u)"},
    {"![", "][foo]"}, {"![", "]"}, {"*", "*"}, {"**", "**"}, {"***", "***"},
    {"_", "_"}, {"__", "__"}, {"*", "**"}, {"`", "`"}, {"(", ")"}, {"\"", "\""},
    {"<b>", "</b>"}, {"<", ">"}, {" ", " "}, {"\n", "\n"}};

// Things that are only allowed up to a certain number of times in a row. A
// document consists of `start`, many times `first`, `middle`, many times
// `second`, and `end`.
struct Limit {
  size_t count;
  std::string_view start;
  std::string_view first;
  std::string_view middle;
  std::string_view second;
  std::string_view end;
};
constexpr Limit kLimits[] = {
    {999, "[", "a", "]: /u\n\n[", "a", "]"},
    {999, "[", "\xC3\xA9", "]: /u\n\n[", "\xC3\xA9", "]"},
    {499, "[", "\\]", "]: /u\n\n[", "\\]", "]"},
    {1000, "", "`", " a ", "`", ""},
    {999, "[a]: /u\n\n[a][", "b", "]", "", ""},
    {32, "[a](", "(", "u", ")", " 't')"},
    {32, "[a]: ", "(", "u", ")", "\n\n[a]"},
    {255, "", "`", "\na\n", "`", "\nb"},
    {63, "<a@", "b", ".", "b", ">"},
    {32, "<", "a", ":b>", "", ""},
    {9, "", "1", ". a", "", ""},
    {6, "", "#", " a ", "#", ""},
    {3, "", " ", "- a\n\n  ", " ", "b"},
    {3, "- a\n", " ", "  - b\n", " ", "    c"},
    {3, "", " ", "```\n", " ", "a\n   ```\n"},
    {4, "a\n", " ", "b\n\n", " ", "c"},
    {7, "&#", "0", "65;&#x", "0", "41;"},
    {6, "&#", "1", ";&#x", "F", ";"}};

// What turns a text into a block quote or a list item: what comes before the
// first line, and what comes before the others.
constexpr std::string_view kContainers[][2] = {
    {"> ", "> "}, {">", ">"}, {" > ", ""}, {">\t", "> \t"}, {"- ", "  "},
    {"* ", "  "}, {"-   ", "    "}, {"-\t", "\t"}, {"- ", "\t"},
    {"-\n  ", "  "}, {"1. ", "   "}, {"12) ", "    "}, {"  1.  ", "      "},
    {"- ", ""}, {"    ", "    "}, {"- > ", "  > "}, {"> - ", ">   "}};
// clang-format on

// Makes up documents.
class Generator {
 public:
  // The files must stay alive.
  Generator(uint64_t seed, const std::vector<std::string>* files)
      : random_(seed), files_(*files) {}

  std::string Next() {
    std::string text;
    // Checking a long document takes as much time as many short ones.
    switch (Pick(100)) {
      case 0:
        text = Joined();
        break;
      case 1:
        text = files_.empty() ? Joined() : Edited();
        break;
      case 2:
        text = Repeated();
        break;
      default:
        text = Short();
        while (Pick(4) == 0) text = Contained(text);
        if (Pick(16) == 0) ChangeCase(&text);
    }
    if (text.size() > kMaxDocumentSize) text.resize(kMaxDocumentSize);
    return text;
  }

 private:
  size_t Pick(size_t count) { return random_() % count; }

  template <typename Pieces>
  std::string PickFrom(const Pieces& pieces) {
    return std::string(pieces[Pick(std::size(pieces))]);
  }

  // One of the pieces above, or something more complex.
  std::string Piece() {
    switch (Pick(20)) {
      case 0:
        return Link();
      case 1:
        return Tag();
      case 2:
        return Wrapped(3);
      case 3:
        return Pick(2) == 0 ? Entity() : CaseFolded();
      case 4:
        return PickFrom(kReferencePieces);
      default:
        return Pick(2) == 0 ? PickFrom(kBlockPieces) : PickFrom(kInlinePieces);
    }
  }

  std::string OddPiece() {
    switch (Pick(12)) {
      case 0:
        return std::string(1, static_cast<char>(Pick(256)));
      case 1:
        return CodePoint();
      case 2:
        return PickFrom(kOddPieces);
      default:
        return Piece();
    }
  }

  std::string CodePoint() {
    char buffer[4];
    const size_t limit = Pick(4) == 0 ? 0x110000 : 0x3000;
    const uint32_t size =
        markus::detail::EncodeUtf8(static_cast<uint32_t>(Pick(limit)), buffer);
    return std::string(buffer, size);
  }

  std::string Link() {
    return PickFrom(kLinkStarts) + PickFrom(kGaps) + PickFrom(kDestinations) +
           PickFrom(kGaps) + PickFrom(kTitles) + PickFrom(kGaps) +
           PickFrom(kLinkEnds);
  }

  std::string Tag() {
    std::string text = PickFrom(kTagStarts);
    for (size_t count = Pick(4); count > 0; --count) {
      text += PickFrom(kAttributes);
    }
    return text + PickFrom(kTagEnds);
  }

  // Things in brackets, emphasis and the like.
  std::string Wrapped(int depth) {
    const auto& [before, after] = kWrappers[Pick(std::size(kWrappers))];
    std::string text(before);
    for (size_t count = Pick(4); count > 0; --count) {
      text += depth > 0 && Pick(2) == 0 ? Wrapped(depth - 1)
                                        : PickFrom(kInlinePieces);
    }
    return text.append(after);
  }

  std::string Entity() {
    if (Pick(4) == 0) {
      const uint32_t code_point = kCodePoints[Pick(std::size(kCodePoints))];
      return "&#" + std::to_string(code_point) + ";";
    }
    const uint32_t entity = cmark_entities[Pick(ENT_TABLE_SIZE)];
    const std::string name(
        reinterpret_cast<const char*>(cmark_entity_text) + ENT_TEXT_IDX(entity),
        ENT_NAME_SIZE(entity));
    return "&" + name + ";";
  }

  // A link reference definition, and a reference with other letters.
  std::string CaseFolded() {
    const std::string label = CodePoint() + CodePoint();
    cmark_strbuf folded;
    cmark_strbuf_init(cmark_get_default_mem_allocator(), &folded, 0);
    cmark_utf8proc_case_fold(&folded,
                             reinterpret_cast<const uint8_t*>(label.data()),
                             static_cast<bufsize_t>(label.size()));
    const std::string reference(folded.ptr, folded.ptr + folded.size);
    cmark_strbuf_free(&folded);
    return "\n\n[" + label + "]: /u\n\n[" + reference + "]";
  }

  std::string AtLimit() {
    const Limit& limit = kLimits[Pick(std::size(kLimits))];
    std::string text(limit.start);
    for (size_t n = limit.count - 2 + Pick(5); n > 0; --n) text += limit.first;
    text += limit.middle;
    for (size_t n = limit.count - 2 + Pick(5); n > 0; --n) text += limit.second;
    return text.append(limit.end);
  }

  // References to a long URL. They stop working when the total is 100 KB.
  std::string LongUrl() {
    std::string text = "[a]: ";
    const std::string_view unit = Pick(2) == 0 ? "/u" : "\xC3\xA9";
    for (size_t size = 990 + Pick(20); size > 1; size -= 2) text += unit;
    text += Pick(2) == 0 ? " 't'\n\n" : "&auml;\n\n";
    for (size_t count = 95 + Pick(10); count > 0; --count) text += "[a]";
    return text;
  }

  std::string Short() {
    const size_t kind = Pick(1000);
    size_t count = 1 + Pick(Pick(4) == 0 ? 60 : 16);
    std::string text;
    if (kind == 0) return LongUrl();
    if (kind < 10) return AtLimit();
    for (; count > 0; --count) {
      if (kind < 200) {
        text += PickFrom(kBlockPieces);
      } else if (kind < 400) {
        text += PickFrom(kInlinePieces);
      } else if (kind < 500) {
        text += PickFrom(kReferencePieces);
      } else if (kind < 600) {
        text += kCharacters[Pick(kCharacters.size())];
        text += kCharacters[Pick(kCharacters.size())];
      } else if (kind < 700) {
        text += OddPiece();
      } else {
        text += Piece();
      }
    }
    return text;
  }

  // Puts a text into a container, now and then with a mistake.
  std::string Contained(const std::string& text) {
    const auto& [first, others] = kContainers[Pick(std::size(kContainers))];
    std::string result(first);
    for (const char c : text) {
      result += c;
      if (c == '\n' && Pick(16) != 0) result += others;
    }
    return result;
  }

  // Turns some lowercase letters into capitals, and the other way around.
  void ChangeCase(std::string* text) {
    for (char& c : *text) {
      const char lowercase = markus::detail::ToLower(c);
      if (lowercase >= 'a' && lowercase <= 'z' && Pick(8) == 0) c ^= 0x20;
    }
  }

  // Many short documents.
  std::string Joined() {
    const size_t size = size_t{512} << Pick(8);
    std::string text;
    while (text.size() < size) {
      text += Short();
      // Ends what is open now and then, or it would go on forever.
      static constexpr std::string_view kEnds[] = {"",
                                                   " ",
                                                   "\n",
                                                   "\n\n",
                                                   "\n\n\n",
                                                   "\n\nx\n\n",
                                                   "\n```\n",
                                                   "\n~~~\n\n",
                                                   "\n-->\n?>\n]]>\n\n",
                                                   "\n</pre>\n</script>\n\n"};
      text += PickFrom(kEnds);
    }
    return text;
  }

  // A part of a file with a few changes.
  std::string Edited() {
    const std::string& file = files_[Pick(files_.size())];
    const size_t size = std::min(size_t{512} << Pick(8), file.size());
    std::string text = file.substr(Pick(file.size() - size + 1), size);
    for (size_t edits = Pick(1 + size / 256); edits > 0; --edits) {
      const size_t position = Pick(text.size() + 1);
      const size_t length = Pick(40);
      switch (Pick(4)) {
        case 0:
          text.erase(position, length);
          break;
        case 1:
          text.insert(position, text.substr(Pick(text.size() + 1), length));
          break;
        case 2:
          text.insert(position, OddPiece());
          break;
        default:
          text.insert(position, Piece());
      }
    }
    return text;
  }

  // Long runs of the same thing.
  std::string Repeated() {
    std::string text;
    for (size_t runs = 1 + Pick(4); runs > 0; --runs) {
      const std::string piece = Pick(3) == 0 ? Short() : Piece();
      const size_t size = size_t{1} << Pick(17);
      const size_t start = text.size();
      while (text.size() - start < size) text += piece;
      if (Pick(2) == 0) text += Piece();
    }
    return text;
  }

  std::mt19937_64 random_;
  const std::vector<std::string>& files_;
};

// =============================================================================
// Checks
// =============================================================================

// How the output for a document is wrong.
struct Failure {
  const char* message;
  std::string expected;
  std::string actual;
};

// A copy of a text without any spare bytes, so that AddressSanitizer notices
// when what is behind it gets read.
class ExactCopy {
 public:
  explicit ExactCopy(std::string_view text)
      : data_(new char[text.size()]), size_(text.size()) {
    if (size_ != 0) std::memcpy(data_.get(), text.data(), size_);
  }

  std::string_view view() const { return {data_.get(), size_}; }

 private:
  std::unique_ptr<char[]> data_;
  size_t size_;
};

// Whether the output for a text can be compared to that of cmark. It treats
// vertical tabs and form feeds as blanks, although the specification does not,
// and replaces bytes that are not UTF-8.
bool IsComparable(std::string_view text) {
  if (text.find_first_of("\v\f") != text.npos) return false;
  while (!text.empty()) {
    int32_t code_point;
    const int size = cmark_utf8proc_iterate(
        reinterpret_cast<const uint8_t*>(text.data()),
        static_cast<bufsize_t>(text.size()), &code_point);
    if (size < 1) return false;
    text.remove_prefix(static_cast<size_t>(size));
  }
  return true;
}

std::string CmarkHtml(std::string_view text) {
  char* const html =
      cmark_markdown_to_html(text.data(), text.size(), CMARK_OPT_UNSAFE);
  std::string result(html);
  std::free(html);
  return result;
}

std::string HtmlOfAst(std::string_view text) {
  markus::Document copy;
  {
    const ExactCopy source(text);
    const markus::Document document = markus::Parse(source.view());
    copy = document;
  }
  // By now, both the source and the original document are gone.
  std::string html(markus::RenderHtml(copy));
  // This indents the nodes, so deep nesting makes it huge.
  if (text.size() < 1000) markus::DebugAst(copy);
  return html;
}

// Turns a text into one that is a single paragraph for sure, because all of its
// lines begin with a letter.
std::string MakeParagraph(std::string_view text) {
  std::string paragraph = "x";
  for (char c : text) {
    // The inline parser never gets to see these.
    if (c == '\r' || c == '\0') continue;
    paragraph += c;
    if (c == '\n') paragraph += 'x';
  }
  paragraph.resize(paragraph.find_last_not_of(" \t") + 1);
  return paragraph;
}

// Converts a paragraph with an InlineParser.
std::string HtmlOfParagraph(std::string_view text, bool has_storage) {
  markus::LinkRefMap references;
  references.emplace("foo", std::pair("/u", "t"));
  references.emplace("a", std::pair("/v", ""));
  markus::Document document;
  const ExactCopy source(text);
  markus::InlineParser parser(&references,
                              has_storage ? &document.string_storage : nullptr,
                              &document.inline_nodes);
  markus::Paragraph paragraph;
  paragraph.children = parser.Parse(source.view());
  document.children.emplace_back(std::move(paragraph));
  return std::string(markus::RenderHtml(document));
}

// Checks a document. Returns what is wrong with the output, if anything.
std::optional<Failure> Check(const std::string& text) {
  const ExactCopy source(text);
  const std::string html(markus::MarkdownToHtml(source.view()));
  if (IsComparable(text)) {
    std::string expected = CmarkHtml(text);
    if (html != expected) {
      return Failure{"MarkdownToHtml() and cmark differ", expected, html};
    }
  }
  std::string portable_html(markus_portable::MarkdownToHtml(source.view()));
  if (portable_html != html) {
    return Failure{"The portable code and SIMD differ", html, portable_html};
  }
  std::string ast_html = HtmlOfAst(text);
  if (ast_html != html) {
    return Failure{"RenderHtml(Parse()) and MarkdownToHtml() differ", html,
                   ast_html};
  }
  const std::string paragraph = MakeParagraph(text);
  const std::string paragraph_html(
      markus::MarkdownToHtml("[foo]: /u 't'\n[a]: /v\n\n" + paragraph));
  for (const bool has_storage : {true, false}) {
    // Without storage, numeric character references are not replaced.
    if (!has_storage && paragraph.find("&#") != paragraph.npos) continue;
    std::string inline_html = HtmlOfParagraph(paragraph, has_storage);
    if (inline_html != paragraph_html) {
      return Failure{"InlineParser and MarkdownToHtml() differ", paragraph_html,
                     inline_html};
    }
  }
  // It has to cope with any other text as well.
  HtmlOfParagraph(text, true);
  return std::nullopt;
}

// =============================================================================
// Processes
// =============================================================================

// Documents are checked in child processes, because these may crash. This is
// memory that one of them shares with the main process.
struct Shared {
  std::atomic<uint64_t> documents;
  std::atomic<uint64_t> bytes;
  // The document that is being checked.
  std::atomic<size_t> size;
  char text[kMaxDocumentSize];
  // Whether all documents are checked. After that, a process can only fail
  // because memory has leaked.
  std::atomic<bool> is_done;
};

Shared* NewShared() {
  void* const memory = mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE,
                            MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (memory == MAP_FAILED) {
    std::perror("mmap");
    std::exit(2);
  }
  return new (memory) Shared();
}

// Calls a function in a child process. The status of the process is 0 if the
// function returns true.
template <typename Function>
pid_t StartProcess(const Function& function) {
  std::fflush(stdout);
  const pid_t pid = fork();
  if (pid == -1) {
    std::perror("fork");
    std::exit(2);
  }
  // At the end of the process, AddressSanitizer looks for memory leaks.
  if (pid == 0) std::exit(function() ? 0 : 1);
  return pid;
}

// Ends the process with SIGPROF when it has used this much processor time. That
// also limits how much memory it can use.
void LimitTime(int seconds) {
  itimerval limit = {};
  limit.it_value.tv_sec = seconds;
  setitimer(ITIMER_PROF, &limit, nullptr);
}

// Checks one document after the other. Returns false as soon as one fails.
bool CheckDocuments(uint64_t seed, const std::vector<std::string>& files,
                    Clock::time_point end, Shared* shared) {
  Generator generator(seed, &files);
  while (Clock::now() < end) {
    const std::string document = generator.Next();
    std::memcpy(shared->text, document.data(), document.size());
    shared->size = document.size();
    LimitTime(2);
    if (Check(document).has_value()) return false;
    ++shared->documents;
    shared->bytes += document.size();
  }
  shared->is_done = true;
  return true;
}

// Whether a document fails when it is checked again.
bool Fails(const std::string& document) {
  int status = 0;
  const pid_t pid = StartProcess([&document] {
    const int null = open("/dev/null", O_WRONLY);
    dup2(null, STDOUT_FILENO);
    dup2(null, STDERR_FILENO);
    close(null);
    LimitTime(2);
    return !Check(document).has_value();
  });
  waitpid(pid, &status, 0);
  return status != 0;
}

// Removes everything from a document that is not needed to make it fail.
std::string Reduce(std::string document) {
  const Clock::time_point end = Clock::now() + std::chrono::minutes(1);
  bool is_shorter = true;
  while (is_shorter) {
    is_shorter = false;
    for (size_t size = std::max<size_t>(document.size() / 2, 1); size > 0;
         size /= 2) {
      for (size_t i = 0; i + size <= document.size();) {
        if (Clock::now() > end) return document;
        const std::string rest =
            document.substr(0, i) + document.substr(i + size);
        if (Fails(rest)) {
          document = rest;
          is_shorter = true;
        } else {
          i += std::max<size_t>(size / 2, 1);
        }
      }
    }
  }
  return document;
}

// =============================================================================
// Main Program
// =============================================================================

// Prints a text as a C string literal, or only its beginning if it is long.
void PrintText(const char* name, std::string_view text) {
  std::printf("%-10s\"", name);
  for (const char c : text.substr(0, 2000)) {
    const unsigned byte = static_cast<unsigned char>(c);
    if (c == '\n') {
      std::fputs("\\n", stdout);
    } else if (c == '\t') {
      std::fputs("\\t", stdout);
    } else if (c == '"' || c == '\\') {
      std::printf("\\%c", c);
    } else if (byte < 0x20 || byte >= 0x7F) {
      std::printf("\\%03o", byte);
    } else {
      std::putchar(c);
    }
  }
  std::puts(text.size() > 2000 ? "\"..." : "\"");
}

// Prints a document that fails, and what is wrong.
void Report(const std::string& document) {
  std::ofstream file(kFailurePath, std::ios::binary);
  file.write(document.data(), static_cast<std::streamsize>(document.size()));
  file.close();
  std::puts("\nThis document fails:");
  PrintText("Document:", document);
  int status = 0;
  const pid_t pid = StartProcess([&document] {
    LimitTime(2);
    const std::optional<Failure> failure = Check(document);
    if (!failure.has_value()) return true;
    PrintText("Expected:", failure->expected);
    PrintText("Actual:", failure->actual);
    std::printf("%s.\n", failure->message);
    return false;
  });
  waitpid(pid, &status, 0);
  if (status == 0) {
    std::puts("It failed only once. Is there something random?");
  } else if (WIFSIGNALED(status) && WTERMSIG(status) == SIGPROF) {
    std::puts("It takes too long.");
  } else if (WIFSIGNALED(status)) {
    std::printf("It crashes with signal %d.\n", WTERMSIG(status));
  }
  if (file) std::printf("The document is in %s.\n", kFailurePath);
}

// Checks documents on all cores for some time. Returns true if none fails.
bool Run(int seconds, uint64_t seed, const std::vector<std::string>& files) {
  std::printf("Checking documents for %d seconds with seed %llu...\n", seconds,
              static_cast<unsigned long long>(seed));
  const Clock::time_point end = Clock::now() + std::chrono::seconds(seconds);
  std::vector<std::pair<pid_t, Shared*>> children;
  const unsigned count = std::max(1u, std::thread::hardware_concurrency());
  for (unsigned i = 0; i < count; ++i) {
    Shared* const shared = NewShared();
    // Every process gets a seed of its own.
    const uint64_t process_seed = seed + i * 0x9E3779B97F4A7C15;
    const pid_t pid = StartProcess(
        [&] { return CheckDocuments(process_seed, files, end, shared); });
    children.emplace_back(pid, shared);
  }

  const Shared* failed = nullptr;
  uint64_t documents = 0;
  uint64_t bytes = 0;
  while (!children.empty()) {
    int status = 0;
    const pid_t pid = wait(&status);
    const auto child = std::find_if(
        children.begin(), children.end(),
        [pid](const auto& candidate) { return candidate.first == pid; });
    const Shared* const shared = child->second;
    children.erase(child);
    documents += shared->documents;
    bytes += shared->bytes;
    if (status != 0 && failed == nullptr) {
      failed = shared;
      for (const auto& [other, unused] : children) kill(other, SIGKILL);
    }
  }
  std::printf("%llu documents, %llu MB: %s.\n",
              static_cast<unsigned long long>(documents),
              static_cast<unsigned long long>(bytes / 1000000),
              failed != nullptr ? "found a problem" : "no problems");
  if (failed == nullptr) return true;
  if (failed->is_done) {
    std::puts("Memory has leaked. It was allocated by what is shown above.");
    return false;
  }
  const std::string document(failed->text, failed->size);
  Report(Fails(document) ? Reduce(document) : document);
  return false;
}

}  // namespace

int main(int argc, char* argv[]) {
  if (argc < 3) {
    std::fprintf(stderr, "Usage: %s SECONDS SEED [FILE]...\n", argv[0]);
    return 2;
  }
  uint64_t seed = std::strtoull(argv[2], nullptr, 10);
  if (seed == 0) seed = std::random_device()();
  std::vector<std::string> files;
  for (int i = 3; i < argc; ++i) {
    std::ifstream file(argv[i], std::ios::binary);
    files.emplace_back(std::istreambuf_iterator<char>(file),
                       std::istreambuf_iterator<char>());
    if (files.back().empty()) {
      std::fprintf(stderr, "Cannot read %s.\n", argv[i]);
      return 2;
    }
  }
  return Run(std::atoi(argv[1]), seed, files) ? 0 : 1;
}
