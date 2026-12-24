#ifndef MARKUS_H_
#define MARKUS_H_

// markus: a CommonMark parser and HTML renderer in a single header.
//
// Public API (see the end of the file):
//
//   std::pmr::string MarkdownToHtml(std::string_view input);
//   Document         Parse(std::string_view input);
//   std::pmr::string RenderHtml(const Document& doc);
//   std::pmr::string DebugAst(const Document& doc, int indent = 0);
//
// The input should be UTF-8, and it must be smaller than 4 GB: longer input
// aborts the program.
//
// Design
// ------
// The implementation is data oriented. Text is never moved into nodes; each
// stage makes one linear pass over a flat array and appends to another:
//
//   source text --LineIndex---> line ends
//               --BlockPass---> block tape + source spans + link references
//               --InlinePass--> mark tape
//               --> HTML        (MarkdownToHtml: no AST is built)
//               --> Document    (Parse)
//
// * Records are small, trivially copyable and refer to text by 32-bit offset.
//   A block is 16 bytes, an inline mark is 16 bytes, a span of text 8 bytes.
// * Nesting is encoded as matching open/close records in document order, so
//   consumers iterate instead of chasing pointers, and nothing recurses:
//   hostile nesting cannot overflow the stack.
// * Plain text has no record at all. The mark tape only describes what differs
//   from the source; everything between two marks is copied verbatim.
// * Bytes are classified 16 or 64 at a time (SSE2, NEON, or portable code) and
//   only the interesting ones reach the state machines.
// * MarkdownToHtml() renders each leaf block right after marking it, so one
//   short mark tape is reused and stays in the cache. Parse() marks all blocks
//   first; the tapes then tell how many nodes to allocate at once.
// * Arrays start out inside their owner and keep their capacity, so converting
//   a small document only allocates the result.
//
// All functions are reentrant: there is no global mutable state. Results are
// allocated from std::pmr::get_default_resource().

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <memory_resource>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

// Define MARKUS_NO_SIMD to use only portable code.
#if !defined(MARKUS_NO_SIMD)
#if defined(__SSE2__) || defined(_M_X64) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#define MARKUS_SSE2_ 1
#include <emmintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#define MARKUS_NEON_ 1
#include <arm_neon.h>
#endif
#endif  // !defined(MARKUS_NO_SIMD)

#if defined(__GNUC__) || defined(__clang__)
#define MARKUS_ALWAYS_INLINE_ inline __attribute__((always_inline))
#define MARKUS_NOINLINE_ __attribute__((noinline))
#elif defined(_MSC_VER)
#define MARKUS_ALWAYS_INLINE_ __forceinline
#define MARKUS_NOINLINE_ __declspec(noinline)
#else
#define MARKUS_ALWAYS_INLINE_ inline
#define MARKUS_NOINLINE_
#endif

namespace markus {

// =============================================================================
// Forward Declarations
// =============================================================================

struct Document;
struct Paragraph;
struct Heading;
struct ThematicBreak;
struct CodeBlock;
struct HtmlBlock;
struct BlockQuote;
struct List;
struct ListItem;
struct Text;
struct SoftBreak;
struct HardBreak;
struct Code;
struct Emphasis;
struct Strong;
struct Link;
struct Image;
struct HtmlInline;

// =============================================================================
// AST Node Types
// =============================================================================

// Node type enumeration for debugging and introspection
enum class NodeType {
  kDocument,
  kParagraph,
  kHeading,
  kThematicBreak,
  kCodeBlock,
  kHtmlBlock,
  kBlockQuote,
  kList,
  kListItem,
  kText,
  kSoftBreak,
  kHardBreak,
  kCode,
  kEmphasis,
  kStrong,
  kLink,
  kImage,
  kHtmlInline,
};

// Convert NodeType to string for debugging
inline std::string_view NodeTypeToString(NodeType type) {
  switch (type) {
    case NodeType::kDocument:
      return "Document";
    case NodeType::kParagraph:
      return "Paragraph";
    case NodeType::kHeading:
      return "Heading";
    case NodeType::kThematicBreak:
      return "ThematicBreak";
    case NodeType::kCodeBlock:
      return "CodeBlock";
    case NodeType::kHtmlBlock:
      return "HtmlBlock";
    case NodeType::kBlockQuote:
      return "BlockQuote";
    case NodeType::kList:
      return "List";
    case NodeType::kListItem:
      return "ListItem";
    case NodeType::kText:
      return "Text";
    case NodeType::kSoftBreak:
      return "SoftBreak";
    case NodeType::kHardBreak:
      return "HardBreak";
    case NodeType::kCode:
      return "Code";
    case NodeType::kEmphasis:
      return "Emphasis";
    case NodeType::kStrong:
      return "Strong";
    case NodeType::kLink:
      return "Link";
    case NodeType::kImage:
      return "Image";
    case NodeType::kHtmlInline:
      return "HtmlInline";
  }
  return "Unknown";
}

// =============================================================================
// Node ID Types - indices into node pools for compact storage
// =============================================================================

using InlineNodeId = uint32_t;
using BlockNodeId = uint32_t;
constexpr InlineNodeId kInvalidInlineNodeId = ~uint32_t(0);
constexpr BlockNodeId kInvalidBlockNodeId = ~uint32_t(0);

// =============================================================================
// Inline Node Definitions
// =============================================================================

struct Text {
  static constexpr NodeType kType = NodeType::kText;
  std::string_view content;

  explicit Text(std::string_view c) : content(c) {}
  Text() = default;
};

struct SoftBreak {
  static constexpr NodeType kType = NodeType::kSoftBreak;
};

struct HardBreak {
  static constexpr NodeType kType = NodeType::kHardBreak;
};

struct Code {
  static constexpr NodeType kType = NodeType::kCode;
  std::pmr::string content;

  explicit Code(std::pmr::string c) : content(std::move(c)) {}
  Code() = default;
};

struct Emphasis {
  static constexpr NodeType kType = NodeType::kEmphasis;
  std::pmr::vector<InlineNodeId> children;
};

struct Strong {
  static constexpr NodeType kType = NodeType::kStrong;
  std::pmr::vector<InlineNodeId> children;
};

struct Link {
  static constexpr NodeType kType = NodeType::kLink;
  std::pmr::string destination;
  std::pmr::string title;
  std::pmr::vector<InlineNodeId> children;
};

struct Image {
  static constexpr NodeType kType = NodeType::kImage;
  std::pmr::string destination;
  std::pmr::string title;
  std::pmr::string alt_text;
};

struct HtmlInline {
  static constexpr NodeType kType = NodeType::kHtmlInline;
  std::string_view content;

  explicit HtmlInline(std::string_view c) : content(c) {}
  HtmlInline() = default;
};

// Variant type for inline content
using InlineNode = std::variant<Text, SoftBreak, HardBreak, Code, Emphasis,
                                Strong, Link, Image, HtmlInline>;

// =============================================================================
// Block Node Definitions
// =============================================================================

struct Paragraph {
  static constexpr NodeType kType = NodeType::kParagraph;
  std::pmr::vector<InlineNodeId> children;
  std::pmr::string raw_content;  // Temporary storage for inline parsing
};

struct Heading {
  static constexpr NodeType kType = NodeType::kHeading;
  int level = 1;  // 1-6
  std::pmr::vector<InlineNodeId> children;
  std::pmr::string raw_content;  // Temporary storage for inline parsing
};

struct ThematicBreak {
  static constexpr NodeType kType = NodeType::kThematicBreak;
};

struct CodeBlock {
  static constexpr NodeType kType = NodeType::kCodeBlock;
  std::pmr::string info_string;  // Language hint (e.g., "cpp", "python")
  std::pmr::string content;
  bool is_fenced = false;
};

struct HtmlBlock {
  static constexpr NodeType kType = NodeType::kHtmlBlock;
  std::pmr::string content;
  int block_type = 0;  // CommonMark HTML block type (1-7)
};

struct ListItem {
  static constexpr NodeType kType = NodeType::kListItem;
  std::pmr::vector<BlockNodeId> children;
  bool is_tight = true;
};

struct List {
  static constexpr NodeType kType = NodeType::kList;
  bool is_ordered = false;
  int start = 1;           // Starting number for ordered lists
  char delimiter = '.';    // '.' or ')' for ordered lists
  char bullet_char = '-';  // '-', '+', or '*' for unordered lists
  bool is_tight = true;
  std::pmr::vector<ListItem> items;
};

struct BlockQuote {
  static constexpr NodeType kType = NodeType::kBlockQuote;
  std::pmr::vector<BlockNodeId> children;
};

// Variant type for block content
using BlockNode = std::variant<Paragraph, Heading, ThematicBreak, CodeBlock,
                               HtmlBlock, BlockQuote, List, ListItem>;

// Type alias for link references map
using LinkRefMap =
    std::pmr::unordered_map<std::pmr::string,
                            std::pair<std::pmr::string, std::pmr::string>>;

struct Document {
  static constexpr NodeType kType = NodeType::kDocument;
  std::pmr::vector<BlockNode> children;

  // Link reference definitions (label -> (destination, title))
  LinkRefMap link_references;

  // Storage for strings that inline nodes of hand-built documents view into.
  // Using deque to avoid reference invalidation on growth
  std::deque<std::pmr::string> string_storage;

  // Node pools for compact storage - nodes are referenced by ID (index)
  std::pmr::vector<InlineNode> inline_nodes;
  std::pmr::vector<BlockNode> block_nodes;

  // Owns the text that the inline nodes made by Parse() view into. Copies of a
  // document share it, so they stay valid independently of each other.
  std::shared_ptr<const std::pmr::string> text;

  // Add a block to the pool and return its ID
  BlockNodeId AddBlock(BlockNode&& node) {
    BlockNodeId id = static_cast<BlockNodeId>(block_nodes.size());
    block_nodes.push_back(std::move(node));
    return id;
  }
};

namespace detail {

// =============================================================================
// Byte Vectors
// =============================================================================

// Sixteen bytes processed together. Comparisons yield 0xFF or 0x00 per byte.
class Vec16 {
 public:
#if defined(MARKUS_SSE2_)
  using Register = __m128i;
#elif defined(MARKUS_NEON_)
  using Register = uint8x16_t;
#else
  using Register = std::array<uint8_t, 16>;
#endif

  Vec16() = default;
  MARKUS_ALWAYS_INLINE_ explicit Vec16(Register r) : r_(r) {}

  static MARKUS_ALWAYS_INLINE_ Vec16 Load(const char* p) {
#if defined(MARKUS_SSE2_)
    return Vec16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
#elif defined(MARKUS_NEON_)
    return Vec16(vld1q_u8(reinterpret_cast<const uint8_t*>(p)));
#else
    Register r;
    std::memcpy(r.data(), p, 16);
    return Vec16(r);
#endif
  }

  static MARKUS_ALWAYS_INLINE_ Vec16 Splat(uint8_t byte) {
#if defined(MARKUS_SSE2_)
    return Vec16(_mm_set1_epi8(static_cast<char>(byte)));
#elif defined(MARKUS_NEON_)
    return Vec16(vdupq_n_u8(byte));
#else
    Register r;
    r.fill(byte);
    return Vec16(r);
#endif
  }

  // Loads `size` < 16 bytes. The others are zero.
  static MARKUS_ALWAYS_INLINE_ Vec16 LoadPartial(const char* p, size_t size) {
    char bytes[16] = {};
    if (size >= 8) {
      std::memcpy(bytes, p, 8);
      std::memcpy(bytes + size - 8, p + size - 8, 8);
    } else if (size >= 4) {
      std::memcpy(bytes, p, 4);
      std::memcpy(bytes + size - 4, p + size - 4, 4);
    } else if (size > 0) {
      bytes[0] = p[0];
      bytes[size / 2] = p[size / 2];
      bytes[size - 1] = p[size - 1];
    }
    return Load(bytes);
  }

  MARKUS_ALWAYS_INLINE_ void Store(char* p) const {
#if defined(MARKUS_SSE2_)
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), r_);
#elif defined(MARKUS_NEON_)
    vst1q_u8(reinterpret_cast<uint8_t*>(p), r_);
#else
    std::memcpy(p, r_.data(), 16);
#endif
  }

  friend MARKUS_ALWAYS_INLINE_ Vec16 operator|(Vec16 a, Vec16 b) {
#if defined(MARKUS_SSE2_)
    return Vec16(_mm_or_si128(a.r_, b.r_));
#elif defined(MARKUS_NEON_)
    return Vec16(vorrq_u8(a.r_, b.r_));
#else
    for (size_t i = 0; i < 16; ++i) a.r_[i] |= b.r_[i];
    return a;
#endif
  }

  friend MARKUS_ALWAYS_INLINE_ Vec16 operator&(Vec16 a, Vec16 b) {
#if defined(MARKUS_SSE2_)
    return Vec16(_mm_and_si128(a.r_, b.r_));
#elif defined(MARKUS_NEON_)
    return Vec16(vandq_u8(a.r_, b.r_));
#else
    for (size_t i = 0; i < 16; ++i) a.r_[i] &= b.r_[i];
    return a;
#endif
  }

  friend MARKUS_ALWAYS_INLINE_ Vec16 operator^(Vec16 a, Vec16 b) {
#if defined(MARKUS_SSE2_)
    return Vec16(_mm_xor_si128(a.r_, b.r_));
#elif defined(MARKUS_NEON_)
    return Vec16(veorq_u8(a.r_, b.r_));
#else
    for (size_t i = 0; i < 16; ++i) a.r_[i] ^= b.r_[i];
    return a;
#endif
  }

  MARKUS_ALWAYS_INLINE_ Vec16 Equals(uint8_t byte) const {
#if defined(MARKUS_SSE2_)
    return Vec16(_mm_cmpeq_epi8(r_, Splat(byte).r_));
#elif defined(MARKUS_NEON_)
    return Vec16(vceqq_u8(r_, Splat(byte).r_));
#else
    Vec16 result = *this;
    for (uint8_t& b : result.r_) b = b == byte ? 0xFF : 0;
    return result;
#endif
  }

  // Bytes in the inclusive range [low, high].
  MARKUS_ALWAYS_INLINE_ Vec16 InRange(uint8_t low, uint8_t high) const {
    const uint8_t width = static_cast<uint8_t>(high - low);
#if defined(MARKUS_SSE2_)
    const __m128i shifted = _mm_sub_epi8(r_, Splat(low).r_);
    return Vec16(
        _mm_cmpeq_epi8(_mm_min_epu8(shifted, Splat(width).r_), shifted));
#elif defined(MARKUS_NEON_)
    return Vec16(vcleq_u8(vsubq_u8(r_, Splat(low).r_), Splat(width).r_));
#else
    Vec16 result = *this;
    for (uint8_t& b : result.r_) {
      b = static_cast<uint8_t>(b - low) <= width ? 0xFF : 0;
    }
    return result;
#endif
  }

  // Bit i of the result is set if byte i of a comparison result is 0xFF.
  MARKUS_ALWAYS_INLINE_ uint32_t Mask() const {
#if defined(MARKUS_SSE2_)
    return static_cast<uint32_t>(_mm_movemask_epi8(r_));
#elif defined(MARKUS_NEON_)
    const uint8x16_t bits = vandq_u8(r_, BitOfLane());
    return vaddv_u8(vget_low_u8(bits)) |
           static_cast<uint32_t>(vaddv_u8(vget_high_u8(bits))) << 8;
#else
    uint32_t mask = 0;
    for (size_t i = 0; i < 16; ++i) mask |= (r_[i] & 1u) << i;
    return mask;
#endif
  }

  // Concatenates the masks of four vectors; `a` provides the low bits.
  static MARKUS_ALWAYS_INLINE_ uint64_t Mask64(Vec16 a, Vec16 b, Vec16 c,
                                               Vec16 d) {
#if defined(MARKUS_NEON_)
    const uint8x16_t lane = BitOfLane();
    const uint8x16_t ab = vpaddq_u8(vandq_u8(a.r_, lane), vandq_u8(b.r_, lane));
    const uint8x16_t cd = vpaddq_u8(vandq_u8(c.r_, lane), vandq_u8(d.r_, lane));
    const uint8x16_t abcd = vpaddq_u8(ab, cd);
    return vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(abcd, abcd)), 0);
#else
    return uint64_t{a.Mask()} | uint64_t{b.Mask()} << 16 |
           uint64_t{c.Mask()} << 32 | uint64_t{d.Mask()} << 48;
#endif
  }

 private:
#if defined(MARKUS_NEON_)
  static MARKUS_ALWAYS_INLINE_ uint8x16_t BitOfLane() {
    static constexpr uint8_t kBits[16] = {1, 2, 4, 8, 16, 32, 64, 128,
                                          1, 2, 4, 8, 16, 32, 64, 128};
    return vld1q_u8(kBits);
  }
#endif

  Register r_;
};

// Text handed to the inline scanner and the emitter is followed by at least
// this many readable bytes, so that they can work on whole vectors.
inline constexpr uint32_t kPadding = 64;

// The bytes that must be escaped in HTML text: " & < >
MARKUS_ALWAYS_INLINE_ Vec16 HtmlSpecials(Vec16 v) {
  return (v | Vec16::Splat('"' ^ '&')).Equals('&') |
         (v | Vec16::Splat('<' ^ '>')).Equals('>');
}

// The bytes that may matter to the inline scanner: any of " & * < > [ \ ] _ `
// (and ^, which is harmless), and newlines that follow a space. All other
// newlines are plain text. Reads p[-1] through p[15].
MARKUS_ALWAYS_INLINE_ Vec16 InlineSpecials(const char* p) {
  const Vec16 v = Vec16::Load(p);
  const Vec16 previous = Vec16::Load(p - 1);
  return HtmlSpecials(v) | v.Equals('*') | v.InRange('[', '`') |
         (v.Equals('\n') & previous.Equals(' '));
}

// The same for p[0] through p[63], as a bit mask.
MARKUS_ALWAYS_INLINE_ uint64_t InlineSpecials64(const char* p) {
  return Vec16::Mask64(InlineSpecials(p), InlineSpecials(p + 16),
                       InlineSpecials(p + 32), InlineSpecials(p + 48));
}

// =============================================================================
// Character Classes
// =============================================================================

enum CharClass : uint16_t {
  kBlank = 1 << 0,         // Space and tab.
  kWhitespace = 1 << 1,    // Space, tab and newline.
  kPunctuation = 1 << 2,   // ASCII punctuation; what a backslash can escape.
  kDigit = 1 << 3,         // 0-9.
  kLetter = 1 << 4,        // A-Z and a-z.
  kTagName = 1 << 5,       // Letters, digits and "-".
  kAttribute = 1 << 6,     // Letters, digits and "_.:-".
  kUnquoted = 1 << 7,      // Allowed in an unquoted attribute value.
  kScheme = 1 << 8,        // Letters, digits and "+.-".
  kEmail = 1 << 9,         // Allowed before the "@" of an email autolink.
  kUrlSafe = 1 << 10,      // Not percent-encoded in link destinations.
  kDestination = 1 << 11,  // Needs attention in a link destination.
  kPlainUrl = 1 << 12,     // Like kUrlSafe, and not special in HTML.
  kBlockStart = 1 << 13,   // Blank, or may begin a block besides a paragraph.
};

inline constexpr std::array<uint16_t, 256> kCharClasses = [] {
  std::array<uint16_t, 256> table{};
  const auto add = [&table](std::string_view chars, unsigned classes) {
    for (char c : chars) {
      uint16_t& entry = table[static_cast<unsigned char>(c)];
      entry = static_cast<uint16_t>(entry | classes);
    }
  };
  table.fill(kUnquoted);
  for (char c : std::string_view(" \t\n\"'=<>`")) {
    table[static_cast<unsigned char>(c)] = 0;
  }
  constexpr unsigned kAlnum =
      kTagName | kAttribute | kScheme | kEmail | kUrlSafe | kPlainUrl;
  add("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", kLetter | kAlnum);
  add("0123456789", kDigit | kAlnum | kBlockStart);
  add(" \t", kBlank);
  add(" \t\n", kWhitespace);
  add("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~", kPunctuation);
  add("-", kTagName);
  add("_.:-", kAttribute);
  add("+.-", kScheme);
  add(".!#$%&'*+/=?^_`{|}~-", kEmail);
  add("-_.~/:?#@!$&'()*+,;=%", kUrlSafe);
  add("-_.~/:?#@!$'()*+,;=%", kPlainUrl);
  add(" ()\\\x7F", kDestination);
  for (size_t control = 0; control < ' '; ++control) {
    table[control] |= kDestination;
  }
  add(" \t>#`~<=-*_+", kBlockStart);
  return table;
}();

MARKUS_ALWAYS_INLINE_ bool Is(char c, unsigned classes) {
  return (kCharClasses[static_cast<unsigned char>(c)] & classes) != 0;
}

// Lower-cases ASCII letters; other bytes are unchanged.
MARKUS_ALWAYS_INLINE_ constexpr char ToLower(char c) {
  return c >= 'A' && c <= 'Z' ? static_cast<char>(c + ('a' - 'A')) : c;
}

// =============================================================================
// Flat Arrays
// =============================================================================

// A growable array of trivially copyable records. The first `kInline` elements
// live inside the object. Elements are not initialized until they are written.
template <typename T, uint32_t kInline>
class FlatArray {
  static_assert(std::is_trivially_copyable_v<T> &&
                std::is_trivially_default_constructible_v<T>);

 public:
  FlatArray() : data_(inline_), size_(0), capacity_(kInline) {}
  FlatArray(const FlatArray&) = delete;
  FlatArray& operator=(const FlatArray&) = delete;
  ~FlatArray() {
    if (data_ != inline_) std::allocator<T>().deallocate(data_, capacity_);
  }

  uint32_t size() const { return size_; }
  bool empty() const { return size_ == 0; }
  T* data() { return data_; }
  const T* data() const { return data_; }
  T* begin() { return data_; }
  T* end() { return data_ + size_; }
  const T* begin() const { return data_; }
  const T* end() const { return data_ + size_; }
  T& operator[](uint32_t i) { return data_[i]; }
  const T& operator[](uint32_t i) const { return data_[i]; }
  T& back() { return data_[size_ - 1]; }
  const T& back() const { return data_[size_ - 1]; }

  MARKUS_ALWAYS_INLINE_ void Push(const T& value) {
    if (size_ == capacity_) [[unlikely]] {
      const T copy = value;  // `value` may be an element of this array.
      Grow(1);
      data_[size_++] = copy;
      return;
    }
    data_[size_++] = value;
  }

  // Appends `count` uninitialized elements and returns the first one.
  MARKUS_ALWAYS_INLINE_ T* Extend(uint32_t count) {
    if (capacity_ - size_ < count) [[unlikely]] {
      Grow(count);
    }
    T* result = data_ + size_;
    size_ += count;
    return result;
  }

  void Pop() { --size_; }
  void Truncate(uint32_t size) { size_ = size; }
  void Clear() { size_ = 0; }

 private:
  MARKUS_NOINLINE_ void Grow(uint32_t count) {
    const uint64_t wanted =
        std::max(uint64_t{capacity_} * 2, uint64_t{size_} + count);
    const uint32_t capacity =
        static_cast<uint32_t>(std::min(wanted, uint64_t{UINT32_MAX}));
    if (capacity - size_ < count) std::abort();
    T* data = std::allocator<T>().allocate(capacity);
    std::memcpy(static_cast<void*>(data), data_, size_ * sizeof(T));
    if (data_ != inline_) std::allocator<T>().deallocate(data_, capacity_);
    data_ = data;
    capacity_ = capacity;
  }

  T* data_;
  uint32_t size_;
  uint32_t capacity_;
  T inline_[kInline];
};

// Scratch space for text that has to be assembled or rewritten.
using TextBuffer = FlatArray<char, 1024>;

inline void AppendText(std::string_view text, TextBuffer* out) {
  if (text.empty()) return;
  std::memcpy(out->Extend(static_cast<uint32_t>(text.size())), text.data(),
              text.size());
}

inline std::string_view ViewOf(const TextBuffer& buffer) {
  return {buffer.data(), buffer.size()};
}

// =============================================================================
// UTF-8 and Unicode
// =============================================================================

inline constexpr uint32_t kReplacementCharacter = 0xFFFD;

// Decodes the code point that starts at `p`, which must be before `end`.
// Returns its length, or 0 if the bytes are not valid UTF-8.
inline uint32_t DecodeUtf8(const char* p, const char* end, uint32_t* code) {
  const auto byte = [p](int i) {
    return uint32_t{static_cast<unsigned char>(p[i])};
  };
  const auto follows = [&byte](int i) { return (byte(i) & 0xC0) == 0x80; };
  const ptrdiff_t left = end - p;
  const uint32_t lead = byte(0);
  if (lead < 0x80) {
    *code = lead;
    return 1;
  }
  if (lead < 0xE0) {
    if (lead < 0xC2 || left < 2 || !follows(1)) return 0;
    *code = (lead & 0x1F) << 6 | (byte(1) & 0x3F);
    return 2;
  }
  if (lead < 0xF0) {
    if (left < 3 || !follows(1) || !follows(2)) return 0;
    *code = (lead & 0x0F) << 12 | (byte(1) & 0x3F) << 6 | (byte(2) & 0x3F);
    return *code >= 0x800 && (*code < 0xD800 || *code > 0xDFFF) ? 3 : 0;
  }
  if (left < 4 || !follows(1) || !follows(2) || !follows(3)) return 0;
  *code = (lead & 0x07) << 18 | (byte(1) & 0x3F) << 12 | (byte(2) & 0x3F) << 6 |
          (byte(3) & 0x3F);
  return lead < 0xF8 && *code >= 0x10000 && *code <= 0x10FFFF ? 4 : 0;
}

// Encodes `code` into `out`, which has room for 4 bytes. Returns the length.
constexpr uint32_t EncodeUtf8(uint32_t code, char* out) {
  const auto trail = [code](int shift) {
    return static_cast<char>(0x80 | ((code >> shift) & 0x3F));
  };
  if (code < 0x80) {
    out[0] = static_cast<char>(code);
    return 1;
  }
  if (code < 0x800) {
    out[0] = static_cast<char>(0xC0 | code >> 6);
    out[1] = trail(0);
    return 2;
  }
  if (code < 0x10000) {
    out[0] = static_cast<char>(0xE0 | code >> 12);
    out[1] = trail(6);
    out[2] = trail(0);
    return 3;
  }
  out[0] = static_cast<char>(0xF0 | code >> 18);
  out[1] = trail(12);
  out[2] = trail(6);
  out[3] = trail(0);
  return 4;
}

// The functions below are defined at the end of the file, next to their tables.

// True for code points outside ASCII with general category P or S.
bool IsUnicodePunctuation(uint32_t code);

// Appends the full case folding of a code point outside ASCII.
void AppendCaseFolded(uint32_t code, TextBuffer* out);

// Finds a named HTML5 entity ("amp", not "&amp;"). Returns its index or -1.
int FindEntity(std::string_view name);

// The UTF-8 text a named entity stands for. The view never expires.
std::string_view EntityText(int index);

inline bool IsUnicodeWhitespace(uint32_t code) {
  return code == 0xA0 || code == 0x1680 || (code >= 0x2000 && code <= 0x200A) ||
         code == 0x202F || code == 0x205F || code == 0x3000;
}

// =============================================================================
// Entities, Escapes and URLs
// =============================================================================

// A decoded character reference such as "&copy;", "&#169;" or "&#xA9;".
struct Entity {
  uint32_t length = 0;  // Source bytes including & and ;, or 0 if invalid.
  // Index of a named entity, or kNumeric | code point.
  uint32_t value = 0;

  static constexpr uint32_t kNumeric = uint32_t{1} << 31;
};

// Parses the character reference that starts at `p`, which points at "&".
inline Entity ParseEntity(const char* p, const char* end) {
  const char* const begin = p++;
  uint32_t value = 0;
  if (p < end && *p == '#') {
    ++p;
    const bool hex = p < end && (*p == 'x' || *p == 'X');
    if (hex) ++p;
    const char* const digits = p;
    const int max_digits = hex ? 6 : 7;
    for (; p < end && p - digits <= max_digits; ++p) {
      if (Is(*p, kDigit)) {
        value = value * (hex ? 16 : 10) + static_cast<uint32_t>(*p - '0');
      } else if (hex && ToLower(*p) >= 'a' && ToLower(*p) <= 'f') {
        value = value * 16 + static_cast<uint32_t>(ToLower(*p) - 'a' + 10);
      } else {
        break;
      }
    }
    if (p == digits || p - digits > max_digits) return {};
    if (value == 0 || value > 0x10FFFF || (value >= 0xD800 && value < 0xE000)) {
      value = kReplacementCharacter;
    }
    value |= Entity::kNumeric;
  } else {
    const char* const name = p;
    while (p < end && Is(*p, kLetter | kDigit) && p - name < 32) ++p;
    if (p == end || *p != ';') return {};
    const int index =
        FindEntity(std::string_view(name, static_cast<size_t>(p - name)));
    if (index < 0) return {};
    value = static_cast<uint32_t>(index);
  }
  if (p == end || *p != ';') return {};
  return {static_cast<uint32_t>(p + 1 - begin), value};
}

// Returns the text of an entity, using `buffer` if it is a numeric one.
inline std::string_view DecodeEntity(uint32_t value, char (&buffer)[4]) {
  if ((value & Entity::kNumeric) == 0) {
    return EntityText(static_cast<int>(value));
  }
  return {buffer, EncodeUtf8(value & ~Entity::kNumeric, buffer)};
}

// True if `text` contains a backslash or an ampersand.
inline bool HasEscapes(std::string_view text) {
  size_t i = 0;
  for (; i + 16 <= text.size(); i += 16) {
    const Vec16 v = Vec16::Load(text.data() + i);
    if ((v.Equals('\\') | v.Equals('&')).Mask() != 0) return true;
  }
  for (; i < text.size(); ++i) {
    if (text[i] == '\\' || text[i] == '&') return true;
  }
  return false;
}

// Appends `text` with character references resolved, and backslash escapes too
// unless the text comes from an autolink.
inline void AppendUnescaped(std::string_view text, TextBuffer* out,
                            bool is_autolink = false) {
  if (!HasEscapes(text)) return AppendText(text, out);
  const char* p = text.data();
  const char* const end = p + text.size();
  while (p < end) {
    if (*p == '\\' && p + 1 < end && Is(p[1], kPunctuation) && !is_autolink) {
      out->Push(p[1]);
      p += 2;
      continue;
    }
    if (*p == '&') {
      const Entity entity = ParseEntity(p, end);
      if (entity.length != 0) {
        char buffer[4];
        AppendText(DecodeEntity(entity.value, buffer), out);
        p += entity.length;
        continue;
      }
    }
    out->Push(*p++);
  }
}

// True if a link destination needs neither unescaping, percent-encoding nor
// HTML escaping. May return false for text that does not need them either.
inline bool IsPlainUrl(std::string_view url) {
  for (char c : url) {
    if (!Is(c, kPlainUrl)) return false;
  }
  return true;
}

// Appends a link destination like AppendUnescaped(), and percent-encodes the
// characters that are not allowed in URLs. Returns its size before encoding.
inline uint32_t AppendUrl(std::string_view url, TextBuffer* out,
                          bool is_autolink = false) {
  const uint32_t start = out->size();
  AppendUnescaped(url, out, is_autolink);
  const uint32_t size = out->size() - start;
  uint32_t unsafe = 0;
  for (uint32_t i = start; i < out->size(); ++i) {
    unsafe += Is((*out)[i], kUrlSafe) ? 0u : 1u;
  }
  if (unsafe == 0) return size;
  // Expand in place, from the back.
  uint32_t from = out->size();
  out->Extend(unsafe * 2);
  uint32_t to = out->size();
  char* const text = out->data();
  while (from != to) {
    const unsigned char c = static_cast<unsigned char>(text[--from]);
    if (Is(static_cast<char>(c), kUrlSafe)) {
      text[--to] = static_cast<char>(c);
    } else {
      text[--to] = "0123456789ABCDEF"[c & 15];
      text[--to] = "0123456789ABCDEF"[c >> 4];
      text[--to] = '%';
    }
  }
  return size;
}

// =============================================================================
// Shared Syntax
// =============================================================================
//
// Scanners take the text as [p, end) and return the position after what they
// matched, or null if there is no match.

inline const char* SkipBlanks(const char* p, const char* end) {
  while (p < end && Is(*p, kBlank)) ++p;
  return p;
}

inline const char* SkipWhitespace(const char* p, const char* end) {
  while (p < end && Is(*p, kWhitespace)) ++p;
  return p;
}

// Skips blanks and at most one newline.
inline const char* SkipToNextToken(const char* p, const char* end) {
  p = SkipBlanks(p, end);
  return p < end && *p == '\n' ? SkipBlanks(p + 1, end) : p;
}

inline std::string_view TextBetween(const char* begin, const char* end) {
  return {begin, static_cast<size_t>(end - begin)};
}

// Whether a text without brackets is a link label. It must have at most 999
// characters, and not only whitespace.
inline bool IsLabel(std::string_view text) {
  const char* const end = text.data() + text.size();
  if (SkipWhitespace(text.data(), end) == end) return false;
  if (text.size() <= 999) return true;
  if (text.size() > 999 * 4) return false;
  size_t characters = 0;
  for (char c : text) characters += (c & 0xC0) != 0x80 ? 1 : 0;
  return characters <= 999;
}

// Scans the text of a link label up to its closing bracket and returns the
// position of that bracket. `p` is after the opening one.
inline const char* ScanLabel(const char* p, const char* end) {
  constexpr ptrdiff_t kMaxBytes = 999 * 4;
  if (end - p > kMaxBytes) end = p + kMaxBytes + 1;
  while (p < end) {
    if (*p == ']') return p;
    if (*p == '[') return nullptr;
    if (*p == '\\' && p + 1 < end && Is(p[1], kPunctuation)) ++p;
    ++p;
  }
  return nullptr;
}

// Scans a link destination and stores it without its angle brackets, if any.
inline const char* ScanDestination(const char* p, const char* end,
                                   std::string_view* destination) {
  const char* const begin = p;
  if (p < end && *p == '<') {
    ++p;
    while (p < end && *p != '\n' && *p != '<') {
      if (*p == '>') {
        *destination = TextBetween(begin + 1, p);
        return p + 1;
      }
      if (*p == '\\' && p + 1 < end && Is(p[1], kPunctuation)) ++p;
      ++p;
    }
    return nullptr;
  }
  constexpr int kMaxNesting = 32;
  int nesting = 0;
  while (p < end) {
    if (Is(*p, kDestination)) {
      if (*p == '\\') {
        if (p + 1 < end && Is(p[1], kPunctuation)) ++p;
      } else if (*p == '(') {
        if (++nesting > kMaxNesting) return nullptr;
      } else if (*p == ')' && nesting > 0) {
        --nesting;
      } else {
        break;  // A space, a control character, or the end of an inline link.
      }
    }
    ++p;
  }
  // Only an inline link may have an empty destination: "[a]()".
  if (nesting != 0 || (p == begin && (p == end || *p != ')'))) return nullptr;
  *destination = TextBetween(begin, p);
  return p;
}

// Scans a link title and stores it without its quotes.
inline const char* ScanTitle(const char* p, const char* end,
                             std::string_view* title) {
  if (p == end) return nullptr;
  const char open = *p;
  if (open != '"' && open != '\'' && open != '(') return nullptr;
  const char close = open == '(' ? ')' : open;
  const char* const begin = ++p;
  while (p < end) {
    if (*p == close) {
      *title = TextBetween(begin, p);
      return p + 1;
    }
    if (*p == '(' && open == '(') return nullptr;
    if (*p == '\\' && p + 1 < end) ++p;
    ++p;
  }
  return nullptr;
}

// Scans an open or closing HTML tag. `p` is after the "<".
inline const char* ScanTag(const char* p, const char* end) {
  const bool closing = p < end && *p == '/';
  if (closing) ++p;
  if (p == end || !Is(*p, kLetter)) return nullptr;
  while (p < end && Is(*p, kTagName)) ++p;
  if (closing) {
    p = SkipWhitespace(p, end);
    return p < end && *p == '>' ? p + 1 : nullptr;
  }
  while (true) {
    const char* const name = SkipWhitespace(p, end);
    if (name == end) return nullptr;
    if (*name == '>') return name + 1;
    if (*name == '/') {
      return name + 1 < end && name[1] == '>' ? name + 2 : nullptr;
    }
    // Attributes must be separated from what is before them.
    if (name == p) return nullptr;
    if (!Is(*name, kLetter) && *name != '_' && *name != ':') return nullptr;
    p = name + 1;
    while (p < end && Is(*p, kAttribute)) ++p;
    const char* value = SkipWhitespace(p, end);
    if (value == end || *value != '=') continue;
    value = SkipWhitespace(value + 1, end);
    if (value == end) return nullptr;
    if (*value == '"' || *value == '\'') {
      p = static_cast<const char*>(
          std::memchr(value + 1, *value, static_cast<size_t>(end - value - 1)));
      if (p == nullptr) return nullptr;
      ++p;
    } else {
      p = value;
      while (p < end && Is(*p, kUnquoted)) ++p;
      if (p == value) return nullptr;
    }
  }
}

// =============================================================================
// Link References
// =============================================================================

// The document's link reference definitions. Definitions are appended while
// blocks are parsed; Freeze() then sorts them by hash for lookup.
class ReferenceTable {
 public:
  static constexpr uint32_t kNotFound = UINT32_MAX;

  // Makes this table look up its entries in `map`, instead of having its own.
  void UseMap(const LinkRefMap* map) { map_ = map; }

  bool empty() const { return entries_.empty() && map_ == nullptr; }
  uint32_t size() const { return keys_.size(); }

  void Clear() {
    entries_.Clear();
    keys_.Clear();
    index_.Clear();
    text_.Clear();
  }

  std::string_view label(uint32_t i) const { return View(Get(i).label); }
  std::string_view destination(uint32_t i) const {
    return View(Get(i).destination);
  }
  std::string_view title(uint32_t i) const { return View(Get(i).title); }

  // Adds a definition, given the source text of its parts.
  void Add(std::string_view label, std::string_view destination,
           std::string_view title) {
    Entry entry;
    entry.label.begin = text_.size();
    AppendNormalizedLabel(label, &text_);
    entry.label.end = entry.destination.begin = text_.size();
    entry.cost = AppendUrl(destination, &text_);
    entry.destination.end = entry.title.begin = text_.size();
    AppendUnescaped(title, &text_);
    entry.title.end = text_.size();
    entry.cost += entry.title.end - entry.title.begin;
    keys_.Push({Hash(View(entry.label)), entries_.size()});
    entries_.Push(entry);
  }

  // Ends the definitions. If a label was defined repeatedly, the first one
  // counts. Limits the size of the text that Find() will hand out.
  void Freeze(uint32_t source_size) {
    if (entries_.empty()) return;
    std::sort(keys_.begin(), keys_.end(), [this](const Key& a, const Key& b) {
      const int order = Compare(a, b.hash, View(entries_[b.entry].label));
      return order != 0 ? order < 0 : a.entry < b.entry;
    });
    const auto same_label = [this](const Key& a, const Key& b) {
      return Compare(a, b.hash, View(entries_[b.entry].label)) == 0;
    };
    keys_.Truncate(static_cast<uint32_t>(
        std::unique(keys_.begin(), keys_.end(), same_label) - keys_.begin()));
    // Index the sorted keys by the leading bits of their hash.
    index_bits_ = static_cast<int>(std::bit_width(keys_.size()));
    const uint32_t buckets = uint32_t{1} << index_bits_;
    uint32_t* const index = index_.Extend(buckets + 1);
    uint32_t key = 0;
    for (uint32_t bucket = 0; bucket < buckets; ++bucket) {
      while (key < keys_.size() && Bucket(keys_[key].hash) < bucket) ++key;
      index[bucket] = key;
    }
    index[buckets] = keys_.size();
    budget_ = std::max(kMinBudget, source_size);
  }

  // Finds the definition for a label, given its source text.
  uint32_t Find(std::string_view label) {
    if (empty() || !IsLabel(label)) return kNotFound;
    query_.Clear();
    AppendNormalizedLabel(label, &query_);
    if (map_ != nullptr) return FindInMap();
    const uint32_t hash = Hash(ViewOf(query_));
    uint32_t low = index_[Bucket(hash)];
    uint32_t high = index_[Bucket(hash) + 1];
    while (low < high) {
      const uint32_t middle = low + (high - low) / 2;
      const int order = Compare(keys_[middle], hash, ViewOf(query_));
      if (order == 0) return Spend(middle) ? middle : kNotFound;
      if (order < 0) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    return kNotFound;
  }

 private:
  struct Range {
    uint32_t begin;
    uint32_t end;
  };
  struct Entry {
    Range label;
    Range destination;
    Range title;
    uint32_t cost;  // What a reference takes from the budget.
  };
  struct Key {
    uint32_t hash;
    uint32_t entry;
  };

  // A short document that uses a long definition many times could produce
  // output of quadratic size. Like cmark, stop resolving references once their
  // destinations and titles are larger than the document, or 100 KB. URLs count
  // without percent-encoding.
  static constexpr uint32_t kMinBudget = 100000;

  // Collapses whitespace, strips it from both ends, and folds case.
  static void AppendNormalizedLabel(std::string_view label, TextBuffer* out) {
    const uint32_t start = out->size();
    const char* p = label.data();
    const char* const end = p + label.size();
    bool space = false;
    while (p < end) {
      if (Is(*p, kWhitespace)) {
        space = true;
        ++p;
        continue;
      }
      if (space && out->size() > start) out->Push(' ');
      space = false;
      if (static_cast<uint8_t>(*p) < 0x80) {
        out->Push(ToLower(*p++));
        continue;
      }
      uint32_t code;
      uint32_t length = DecodeUtf8(p, end, &code);
      if (length == 0) {
        code = kReplacementCharacter;
        length = 1;
      }
      AppendCaseFolded(code, out);
      p += length;
    }
  }

  static uint32_t Hash(std::string_view text) {
    constexpr uint64_t kMultiplier = 0x9E3779B97F4A7C15;
    uint64_t hash = text.size();
    const char* p = text.data();
    size_t left = text.size();
    for (; left >= 8; left -= 8, p += 8) {
      uint64_t word;
      std::memcpy(&word, p, 8);
      hash = (hash ^ word) * kMultiplier;
      hash ^= hash >> 32;
    }
    uint64_t word = 0;
    std::memcpy(&word, p, left);
    return static_cast<uint32_t>(((hash ^ word) * kMultiplier) >> 32);
  }

  // Orders keys by hash, then label.
  int Compare(const Key& key, uint32_t hash, std::string_view label) const {
    if (key.hash != hash) return key.hash < hash ? -1 : 1;
    return View(entries_[key.entry].label).compare(label);
  }

  uint32_t Bucket(uint32_t hash) const { return hash >> (32 - index_bits_); }

  // Looks for `query_` in the map, and copies the result to this table.
  uint32_t FindInMap() {
    const auto it = map_->find(std::pmr::string(ViewOf(query_)));
    if (it == map_->end()) return kNotFound;
    Entry entry;
    entry.label.begin = entry.label.end = entry.destination.begin =
        text_.size();
    AppendText(it->second.first, &text_);
    entry.destination.end = entry.title.begin = text_.size();
    AppendText(it->second.second, &text_);
    entry.title.end = text_.size();
    entry.cost = 0;
    keys_.Push({0, entries_.size()});
    entries_.Push(entry);
    return keys_.size() - 1;
  }

  bool Spend(uint32_t i) {
    const uint32_t cost = Get(i).cost;
    if (cost > budget_) return false;
    budget_ -= cost;
    return true;
  }

  const Entry& Get(uint32_t i) const { return entries_[keys_[i].entry]; }
  std::string_view View(Range range) const {
    return {text_.data() + range.begin, range.end - range.begin};
  }

  FlatArray<Entry, 8> entries_;    // In document order.
  FlatArray<Key, 8> keys_;         // Sorted once frozen.
  FlatArray<uint32_t, 17> index_;  // First key of each bucket.
  TextBuffer text_;                // What the entries refer to.
  TextBuffer query_;               // The normalized label being looked up.
  const LinkRefMap* map_ = nullptr;
  int index_bits_ = 0;
  uint32_t budget_ = 0;
};

// =============================================================================
// Block Pass
// =============================================================================

// A range of source text. If `begin` is greater than `end`, the span stands for
// `begin - end` spaces instead: what is left of a tab that was used in part as
// indentation.
struct Span {
  uint32_t begin;
  uint32_t end;
};

enum class BlockKind : uint8_t {
  kParagraph,
  kHeading,
  kThematicBreak,
  kIndentedCode,
  kFencedCode,  // The first span is the info string.
  kHtml,
  kQuoteOpen,
  kQuoteClose,
  kListOpen,
  kListClose,
  kItemOpen,
  kItemClose,
};

// An entry of the block tape. Containers have an open and a close record;
// blocks with content refer to a range of spans.
struct Block {
  BlockKind kind;
  uint8_t level;  // Heading level (1-6) or HTML block type (1-7).
  char marker;    // List: "-", "+" or "*"; "." or ")" if ordered.
  bool tight;     // List: not separated by blank lines.
  uint32_t first_span;
  uint32_t count;   // How many spans it has. List: how many items.
  uint32_t number;  // List: number of the first item, if ordered. Paragraph
                    // or heading: how many lines it has at most.
};
static_assert(sizeof(Block) == 16);

inline bool IsOpen(BlockKind kind) {
  return kind == BlockKind::kQuoteOpen || kind == BlockKind::kListOpen ||
         kind == BlockKind::kItemOpen;
}

inline bool IsClose(BlockKind kind) {
  return kind == BlockKind::kQuoteClose || kind == BlockKind::kListClose ||
         kind == BlockKind::kItemClose;
}

inline bool IsOrdered(const Block& list) {
  return list.marker == '.' || list.marker == ')';
}

// Finds the ends of lines, a few kilobytes ahead of the block parser. Also
// checks for bytes that NormalizeSource() has to replace.
class LineIndex {
 public:
  LineIndex(const char* source, uint32_t size) : source_(source), size_(size) {}

  // Moves to the next line. `*end` is the position of its newline, or the end
  // of the source. Returns false after the last line, or if is_normalized() is
  // false.
  MARKUS_ALWAYS_INLINE_ bool Next(uint32_t* begin, uint32_t* end) {
    if (next_ == count_ && !Refill()) return false;
    *begin = line_begin_;
    *end = ends_[next_++];
    line_begin_ = *end + 1;
    return true;
  }

  bool is_normalized() const { return is_normalized_; }

 private:
  static constexpr uint32_t kCapacity = 1024;
  static constexpr uint32_t kLookahead = 16 * 1024;

  MARKUS_NOINLINE_ bool Refill() {
    next_ = count_ = 0;
    if (is_done_) return false;
    const uint32_t start = scanned_;
    while (count_ < kCapacity - 64 &&
           (count_ == 0 || scanned_ - start < kLookahead)) {
      if (size_ - scanned_ < 64) return FinishRefill();
      if (!Scan(source_ + scanned_)) return false;
    }
    return true;
  }

  // Scans the last bytes of the source. The last line may lack a newline.
  bool FinishRefill() {
    char tail[64];
    std::memset(tail, ' ', sizeof(tail));
    const uint32_t left = size_ - scanned_;
    if (left != 0) std::memcpy(tail, source_ + scanned_, left);
    if (!Scan(tail)) return false;
    is_done_ = true;
    if (size_ != 0 && source_[size_ - 1] != '\n') ends_[count_++] = size_;
    return count_ != 0;
  }

  // Scans 64 bytes, which are the ones at `scanned_`.
  MARKUS_ALWAYS_INLINE_ bool Scan(const char* p) {
    const Vec16 v[4] = {Vec16::Load(p), Vec16::Load(p + 16),
                        Vec16::Load(p + 32), Vec16::Load(p + 48)};
    const Vec16 bad = v[0].Equals('\r') | v[1].Equals('\r') |
                      v[2].Equals('\r') | v[3].Equals('\r') | v[0].Equals(0) |
                      v[1].Equals(0) | v[2].Equals(0) | v[3].Equals(0);
    if (bad.Mask() != 0) [[unlikely]] {
      is_normalized_ = false;
      is_done_ = true;
      count_ = 0;
      return false;
    }
    uint64_t newlines = Vec16::Mask64(v[0].Equals('\n'), v[1].Equals('\n'),
                                      v[2].Equals('\n'), v[3].Equals('\n'));
    for (; newlines != 0; newlines &= newlines - 1) {
      ends_[count_++] =
          scanned_ + static_cast<uint32_t>(std::countr_zero(newlines));
    }
    scanned_ += 64;
    return true;
  }

  const char* source_;
  uint32_t size_;
  uint32_t scanned_ = 0;     // Source bytes before this one were scanned.
  uint32_t line_begin_ = 0;  // Start of the line that Next() returns.
  uint32_t next_ = 0;
  uint32_t count_ = 0;
  bool is_normalized_ = true;
  bool is_done_ = false;
  uint32_t ends_[kCapacity];
};

// Offsets have 32 bits, with some room for arithmetic.
inline constexpr size_t kMaxSourceSize = UINT32_MAX - (1 << 16);

// A byte order mark is not part of the text.
inline std::string_view SkipByteOrderMark(std::string_view source) {
  return source.substr(source.substr(0, 3) == "\xEF\xBB\xBF" ? 3 : 0);
}

// Appends the source with all line endings changed to "\n" and NUL characters
// to U+FFFD.
inline void NormalizeSource(std::string_view source, std::string* out) {
  size_t copied = 0;
  size_t i = 0;
  while (i < source.size()) {
    if (source[i] == '\r' || source[i] == '\0') {
      out->append(source.data() + copied, i - copied);
      if (source[i] == '\0') {
        out->append("\xEF\xBF\xBD");
      } else {
        out->append("\n");
        if (i + 1 < source.size() && source[i + 1] == '\n') ++i;
      }
      copied = i + 1;
    }
    ++i;
  }
  out->append(source.data() + copied, source.size() - copied);
}

// Names of the tags that begin an HTML block of type 6.
inline constexpr std::string_view kBlockTags[] = {
    "address",  "article",    "aside",   "base",     "basefont", "blockquote",
    "body",     "caption",    "center",  "col",      "colgroup", "dd",
    "details",  "dialog",     "dir",     "div",      "dl",       "dt",
    "fieldset", "figcaption", "figure",  "footer",   "form",     "frame",
    "frameset", "h1",         "h2",      "h3",       "h4",       "h5",
    "h6",       "head",       "header",  "hr",       "html",     "iframe",
    "legend",   "li",         "link",    "main",     "menu",     "menuitem",
    "nav",      "noframes",   "ol",      "optgroup", "option",   "p",
    "param",    "search",     "section", "summary",  "table",    "tbody",
    "td",       "tfoot",      "th",      "thead",    "title",    "tr",
    "track",    "ul"};

// Packs a tag name of up to 10 letters and digits, ignoring case, into an
// integer. Returns 0 for longer names.
constexpr uint64_t PackTagName(std::string_view name) {
  if (name.size() > 10) return 0;
  uint64_t packed = 0;
  for (char c : name) {
    packed = packed << 6 | static_cast<uint64_t>(
                               c <= '9' ? c - '0' + 27 : ToLower(c) - 'a' + 1);
  }
  return packed;
}

// Hash set of the packed names of kBlockTags, with linear probing.
inline constexpr std::array<uint64_t, 256> kBlockTagSet = [] {
  std::array<uint64_t, 256> set{};
  for (std::string_view name : kBlockTags) {
    const uint64_t packed = PackTagName(name);
    size_t i = static_cast<size_t>(packed % 251);
    while (set[i] != 0) i = (i + 1) % set.size();
    set[i] = packed;
  }
  return set;
}();

constexpr bool IsBlockTag(std::string_view name) {
  const uint64_t packed = PackTagName(name);
  if (packed == 0) return false;
  size_t i = static_cast<size_t>(packed % 251);
  while (kBlockTagSet[i] != 0 && kBlockTagSet[i] != packed) {
    i = (i + 1) % kBlockTagSet.size();
  }
  return kBlockTagSet[i] == packed;
}

// Parses the block structure of a document into a flat tape.
//
// Every line goes through the steps that the CommonMark specification
// suggests: match the open containers, open new blocks, and treat the rest as
// text of the innermost block. At any time only one leaf block is open. Its
// text is recorded as spans of the source, and adjoining lines are merged, so
// most leaf blocks end up with a single span.
class BlockPass {
 public:
  // Parses `source`, which must stay alive while the results are used. Returns
  // false if the source has to go through NormalizeSource() first.
  bool Run(std::string_view source) {
    if (source.size() > kMaxSourceSize) std::abort();
    source_ = source.data();
    size_ = static_cast<uint32_t>(source.size());
    blocks_.Clear();
    spans_.Clear();
    containers_.Clear();
    references_.Clear();
    leaf_ = Leaf::kNone;
    blank_level_ = blank_from_ = kNoBlankLine;

    LineIndex lines(source_, size_);
    uint32_t begin;
    uint32_t end;
    while (lines.Next(&begin, &end)) {
      // Most lines are the text of a top-level paragraph.
      if (containers_.empty() && leaf_ <= Leaf::kParagraph && begin < end &&
          !Is(source_[begin], kBlockStart)) {
        if (leaf_ == Leaf::kNone) OpenLeaf(Leaf::kParagraph);
        AddParagraphLine(begin, end);
        continue;
      }
      ProcessLine(begin, end);
    }
    if (!lines.is_normalized()) return false;
    CloseLeaf();
    CloseContainers(0);
    references_.Freeze(size_);
    return true;
  }

  const char* source() const { return source_; }
  uint32_t source_size() const { return size_; }
  const FlatArray<Block, 64>& blocks() const { return blocks_; }
  const FlatArray<Span, 64>& spans() const { return spans_; }
  ReferenceTable& references() { return references_; }

 private:
  // The kinds of leaf blocks that can stay open from one line to the next.
  enum class Leaf : uint8_t {
    kNone,
    kParagraph,
    kIndentedCode,
    kFencedCode,
    kHtml,
  };

  struct Container {
    BlockKind kind;     // kQuoteOpen, kListOpen or kItemOpen.
    bool has_children;  // For items.
    uint32_t block;     // Index of the open record.
    uint32_t indent;    // Item: columns before its content.
    // Position after the innermost block quote, including this container.
    uint32_t quote_level;
  };

  // Reading position in the current line. Indentation is measured in columns,
  // because a tab extends to the next multiple of four.
  struct Line {
    uint32_t pos;          // Next unread byte.
    uint32_t end;          // End of the line, without the newline.
    uint32_t column;       // Column of `pos`.
    uint32_t text;         // First byte after `pos` that is not blank.
    uint32_t text_column;  // Column of `text`.
    bool in_tab;           // `pos` is at a tab, but not at its first column.

    uint32_t indent() const { return text_column - column; }
    bool blank() const { return text == end; }
  };

  static constexpr uint32_t kNoBlankLine = UINT32_MAX;
  static constexpr uint32_t kCodeIndent = 4;

  static constexpr uint32_t NextTabStop(uint32_t column) {
    return (column | 3) + 1;
  }

  // Sets `text` and `text_column` from `pos` and `column`.
  MARKUS_ALWAYS_INLINE_ void FindText(Line* line) const {
    uint32_t pos = line->pos;
    uint32_t column = line->column;
    if (size_ - pos >= 16 && std::memcmp(source_ + pos, "    ", 4) == 0) {
      // Usually there are only spaces. They cannot go beyond the end.
      const uint32_t others = ~Vec16::Load(source_ + pos).Equals(' ').Mask();
      const uint32_t spaces = static_cast<uint32_t>(std::countr_zero(others));
      pos += spaces;
      column += spaces;
    }
    for (; pos < line->end; ++pos) {
      if (source_[pos] == ' ') {
        ++column;
      } else if (source_[pos] == '\t') {
        column = NextTabStop(column);
      } else {
        break;
      }
    }
    line->text = pos;
    line->text_column = column;
  }

  // Skips up to `count` columns of indentation.
  MARKUS_ALWAYS_INLINE_ void SkipColumns(Line* line, uint32_t count) const {
    if (line->text - line->pos == line->indent()) {
      // Every character is one column wide.
      count = std::min(count, line->indent());
      line->pos += count;
      line->column += count;
      if (count > 0) line->in_tab = false;
      return;
    }
    const uint32_t target = line->column + count;
    while (line->column < target && line->pos < line->text) {
      if (source_[line->pos] == '\t') {
        const uint32_t next = NextTabStop(line->column);
        if (next > target) {
          line->column = target;
          line->in_tab = true;
          return;
        }
        line->column = next;
      } else {
        ++line->column;
      }
      ++line->pos;
      line->in_tab = false;
    }
  }

  // Moves past `size` characters of a marker that starts at `text`.
  void SkipMarker(Line* line, uint32_t size) const {
    line->pos = line->text + size;
    line->column = line->text_column + size;
    line->in_tab = false;
    FindText(line);
  }

  void ProcessLine(uint32_t begin, uint32_t end) {
    Line line = {begin, end, 0, begin, 0, false};
    FindText(&line);
    previous_blank_level_ = std::exchange(blank_level_, kNoBlankLine);
    const uint32_t previous_blank_from =
        std::exchange(blank_from_, kNoBlankLine);

    // Step 1: match the prefixes of the open containers.
    const uint32_t depth = containers_.size();
    uint32_t matched = 0;
    while (matched < depth) {
      const Container& container = containers_[matched];
      if (container.kind == BlockKind::kItemOpen) {
        if (line.blank()) {
          if (line.pos == line.end) {
            // The rest is as blank as it was on the line before: everything
            // that is still open accepts blank lines.
            blank_from_ = std::min(blank_from_, matched);
            if (matched >= previous_blank_from) {
              matched = depth;
              break;
            }
          }
          // An item can begin with at most one blank line.
          if (!container.has_children) break;
        } else if (line.indent() < container.indent) {
          break;
        }
        SkipColumns(&line, container.indent);
      } else if (container.kind == BlockKind::kQuoteOpen) {
        if (!AtQuote(line)) break;
        SkipQuoteMarker(&line);
      }
      ++matched;
    }
    const bool all_matched = matched == depth;
    if (all_matched && leaf_ > Leaf::kParagraph && ContinueLeaf(&line)) return;

    // Step 2: open new blocks.
    const bool in_paragraph = leaf_ == Leaf::kParagraph;
    if (!line.blank() &&
        (line.indent() >= kCodeIndent || Is(source_[line.text], kBlockStart))) {
      if (OpenBlocks(&line, matched, in_paragraph,
                     in_paragraph && all_matched)) {
        return;
      }
    }

    // Step 3: what is left is text, or nothing.
    if (line.blank()) {
      CloseLeaf();
      CloseContainers(matched);
      NoteBlankLine();
      return;
    }
    if (!in_paragraph) {
      CloseLeaf();
      CloseContainers(matched);
      AddChild();
      OpenLeaf(Leaf::kParagraph);
    }
    AddParagraphLine(line.text, line.end);
  }

  // Handles a line that belongs to the open code or HTML block. Returns false
  // if the block ends before this line.
  bool ContinueLeaf(Line* line) {
    switch (leaf_) {
      case Leaf::kFencedCode:
        if (!line->blank() && line->indent() < kCodeIndent &&
            source_[line->text] == fence_ && EndsFencedCode(*line)) {
          CloseLeaf();
          return true;
        }
        SkipColumns(line, fence_indent_);
        AddLine(*line);
        return true;
      case Leaf::kIndentedCode:
        if (line->blank()) {
          SkipColumns(line, kCodeIndent);
          AddLine(*line);
          NoteBlankLine();
          return true;
        }
        if (line->indent() < kCodeIndent) return false;
        SkipColumns(line, kCodeIndent);
        AddLine(*line);
        KeepCode();
        return true;
      case Leaf::kHtml:
        if (line->blank()) {
          if (html_type_ >= 6) return false;
          NoteBlankLine();
        }
        AddLine(*line);
        if (EndsHtml(*line)) CloseLeaf();
        return true;
      default:
        return false;
    }
  }

  // Opens the blocks that start on this line. Returns true if they take up the
  // whole line, false if the rest is text. `in_paragraph` is true if a
  // paragraph is open, `at_paragraph` if the line continues its container.
  bool OpenBlocks(Line* line, uint32_t matched, bool in_paragraph,
                  bool at_paragraph) {
    bool opened = false;
    // Closes what the line did not match, before the first new block.
    const auto make_room = [&] {
      if (opened) return;
      CloseLeaf();
      CloseContainers(matched);
      opened = true;
    };
    uint32_t no_break_before = 0;
    for (; !line->blank(); in_paragraph = at_paragraph = false) {
      if (line->indent() >= kCodeIndent) {
        if (in_paragraph) return false;
        make_room();
        AddChild();
        OpenLeaf(Leaf::kIndentedCode);
        SkipColumns(line, kCodeIndent);
        AddLine(*line);
        KeepCode();
        return true;
      }
      const uint32_t text = line->text;
      const char c = source_[text];
      if (!Is(c, kBlockStart)) break;

      if (c == '>') {
        make_room();
        AddChild();
        OpenContainer(BlockKind::kQuoteOpen, 0, 0);
        SkipQuoteMarker(line);
        continue;
      }
      if (c == '#') {
        uint32_t level = 1;
        while (level < 7 && text + level < line->end &&
               source_[text + level] == '#') {
          ++level;
        }
        const uint32_t content = text + level;
        if (level == 7 || (content < line->end && !IsBlank(content))) break;
        make_room();
        AddChild();
        AddHeading(level, content, line->end);
        return true;
      }
      if (c == '`' || c == '~') {
        uint32_t info = text;
        while (info < line->end && source_[info] == c) ++info;
        if (info - text < 3) break;
        if (c == '`' && Contains(info, line->end, '`')) break;
        make_room();
        AddChild();
        OpenLeaf(Leaf::kFencedCode);
        fence_ = c;
        fence_size_ = info - text;
        fence_indent_ = line->indent();
        spans_.Push(Trim(info, line->end));
        return true;
      }
      if (c == '<') {
        const int type = HtmlType(text, line->end, in_paragraph);
        if (type == 0) break;
        make_room();
        AddChild();
        OpenLeaf(Leaf::kHtml);
        html_type_ = static_cast<uint8_t>(type);
        AddLine(*line);
        if (EndsHtml(*line)) CloseLeaf();
        return true;
      }
      if (at_paragraph && (c == '=' || c == '-')) {
        uint32_t end = text;
        while (end < line->end && source_[end] == c) ++end;
        if (Trim(end, line->end).end == end) {
          TakeDefinitions();
          if (spans_.size() > first_span_) {
            CloseParagraph(BlockKind::kHeading, c == '=' ? 1 : 2);
            return true;
          }
          // The paragraph had nothing but link reference definitions, which
          // cannot be a heading. The line may still be something else.
        }
      }
      if ((c == '*' || c == '-' || c == '_') && text >= no_break_before) {
        if (IsThematicBreak(text, line->end, &no_break_before)) {
          make_room();
          AddChild();
          Emit(BlockKind::kThematicBreak, 0, 0, spans_.size());
          return true;
        }
      }
      // List items.
      uint32_t number = 0;
      const uint32_t marker_size = ScanListMarker(text, line->end, &number);
      if (marker_size == 0) break;
      if (at_paragraph) {
        // To interrupt a paragraph, a list must start with 1 and must not
        // start with a blank line.
        if (Is(c, kDigit) && number != 1) break;
        const Span rest = Trim(text + marker_size, line->end);
        if (rest.begin == rest.end) break;
      }
      make_room();
      const uint32_t marker_indent = line->indent();
      SkipMarker(line, marker_size);
      // The content begins after one to four columns; if there are more, they
      // are the indentation of a code block.
      const uint32_t gap = line->indent();
      const uint32_t padding = line->blank() || gap > kCodeIndent ? 1 : gap;
      SkipColumns(line, padding);
      OpenItem(source_[text + marker_size - 1], number,
               marker_indent + marker_size + padding);
    }
    if (!opened) return false;
    if (line->blank()) return true;
    AddChild();
    OpenLeaf(Leaf::kParagraph);
    AddParagraphLine(line->text, line->end);
    return true;
  }

  // --- Containers ------------------------------------------------------------

  bool AtQuote(const Line& line) const {
    return !line.blank() && line.indent() < kCodeIndent &&
           source_[line.text] == '>';
  }

  void SkipQuoteMarker(Line* line) const {
    SkipMarker(line, 1);
    SkipColumns(line, 1);
  }

  void OpenContainer(BlockKind kind, char marker, uint32_t indent) {
    Container container;
    container.kind = kind;
    container.has_children = false;
    container.block = blocks_.size();
    container.indent = indent;
    container.quote_level =
        kind == BlockKind::kQuoteOpen ? containers_.size() + 1 : QuoteLevel();
    containers_.Push(container);
    Emit(kind, 0, marker, spans_.size());
  }

  uint32_t QuoteLevel() const {
    return containers_.empty() ? 0 : containers_.back().quote_level;
  }

  // Closes containers until `count` are left.
  void CloseContainers(uint32_t count) {
    while (containers_.size() > count) {
      const Block& open = blocks_[containers_.back().block];
      const auto close_kind =
          static_cast<BlockKind>(static_cast<int>(open.kind) + 1);
      Emit(close_kind, 0, open.marker, spans_.size());
      containers_.Pop();
    }
  }

  // Prepares the innermost container for a new block that is not a list item.
  void AddChild() {
    if (containers_.empty()) return;
    if (containers_.back().kind == BlockKind::kListOpen) {
      CloseContainers(containers_.size() - 1);
      if (containers_.empty()) return;
    }
    Container& parent = containers_.back();
    if (parent.has_children) MarkIfLoose(containers_.size() - 2);
    parent.has_children = parent.kind == BlockKind::kItemOpen;
  }

  // Opens a list item, in the innermost list if the marker fits.
  void OpenItem(char marker, uint32_t number, uint32_t indent) {
    if (!containers_.empty() &&
        containers_.back().kind == BlockKind::kListOpen &&
        blocks_[containers_.back().block].marker == marker) {
      MarkIfLoose(containers_.size() - 1);
    } else {
      AddChild();
      OpenContainer(BlockKind::kListOpen, marker, 0);
      blocks_.back().number = number;
    }
    ++blocks_[containers_.back().block].count;
    OpenContainer(BlockKind::kItemOpen, 0, indent);
  }

  // Called when something is added to the list at index `list`, or to one of
  // its items. The list is loose if that comes right after a blank line, unless
  // the blank line belongs to a block quote inside of the list.
  void MarkIfLoose(uint32_t list) {
    if (previous_blank_level_ <= list) {
      blocks_[containers_[list].block].tight = false;
    }
  }

  void NoteBlankLine() { blank_level_ = QuoteLevel(); }

  // --- Leaf blocks -----------------------------------------------------------

  void Emit(BlockKind kind, uint32_t level, char marker, uint32_t first_span) {
    Block block;
    block.kind = kind;
    block.level = static_cast<uint8_t>(level);
    block.marker = marker;
    block.tight = true;
    block.first_span = first_span;
    block.count = spans_.size() - first_span;
    block.number = 0;
    blocks_.Push(block);
  }

  void OpenLeaf(Leaf leaf) {
    leaf_ = leaf;
    first_span_ = spans_.size();
    line_count_ = 0;
  }

  void CloseLeaf() {
    switch (leaf_) {
      case Leaf::kNone:
        return;
      case Leaf::kParagraph:
        TakeDefinitions();
        CloseParagraph(BlockKind::kParagraph, 0);
        return;
      case Leaf::kIndentedCode:
        // Blank lines at the end are not part of the block.
        spans_.Truncate(kept_spans_);
        spans_.back().end = kept_end_;
        Emit(BlockKind::kIndentedCode, 0, 0, first_span_);
        break;
      case Leaf::kFencedCode:
        Emit(BlockKind::kFencedCode, 0, 0, first_span_);
        break;
      case Leaf::kHtml:
        Emit(BlockKind::kHtml, html_type_, 0, first_span_);
        break;
    }
    leaf_ = Leaf::kNone;
  }

  // Ends the open paragraph as a block of the given kind, unless nothing is
  // left of it.
  void CloseParagraph(BlockKind kind, uint32_t level) {
    leaf_ = Leaf::kNone;
    if (spans_.size() == first_span_) return;
    Span& last = spans_.back();
    while (IsBlank(last.end - 1) || source_[last.end - 1] == '\n') --last.end;
    Emit(kind, level, 0, first_span_);
    blocks_.back().number = line_count_;
  }

  void AddHeading(uint32_t level, uint32_t begin, uint32_t end) {
    Span content = Trim(begin, end);
    // Remove a closing sequence, if it is separated from the content.
    uint32_t closing = content.end;
    while (closing > content.begin && source_[closing - 1] == '#') --closing;
    if (closing == content.begin) {
      content.end = content.begin;
    } else if (closing < content.end && IsBlank(closing - 1)) {
      content = Trim(content.begin, closing);
    }
    const uint32_t first_span = spans_.size();
    spans_.Push(content);
    Emit(BlockKind::kHeading, level, 0, first_span);
    blocks_.back().number = 1;
  }

  MARKUS_ALWAYS_INLINE_ void AddSpan(uint32_t begin, uint32_t end) {
    if (spans_.size() > first_span_ && spans_.back().end == begin) {
      spans_.back().end = end;
    } else {
      spans_.Push({begin, end});
    }
  }

  // Adds a line without its indentation.
  MARKUS_ALWAYS_INLINE_ void AddParagraphLine(uint32_t text, uint32_t end) {
    AddSpan(text, std::min(end + 1, size_));
    ++line_count_;
  }

  // Adds the rest of a line of code or HTML, with all remaining indentation.
  void AddLine(const Line& line) {
    uint32_t begin = line.pos;
    if (line.in_tab) {
      spans_.Push({NextTabStop(line.column) - line.column, 0});
      ++begin;
    }
    AddSpan(begin, std::min(line.end + 1, size_));
  }

  // Remembers the end of the last line of indented code that is not blank.
  void KeepCode() {
    kept_spans_ = spans_.size();
    kept_end_ = spans_.back().end;
  }

  // Moves link reference definitions from the start of the open paragraph to
  // the reference table.
  void TakeDefinitions() {
    if (spans_.size() == first_span_ ||
        source_[spans_[first_span_].begin] != '[') {
      return;
    }
    std::string_view text = {
        source_ + spans_[first_span_].begin,
        spans_[first_span_].end - spans_[first_span_].begin};
    if (spans_.size() > first_span_ + 1) {
      gathered_.Clear();
      for (uint32_t i = first_span_; i < spans_.size(); ++i) {
        AppendText({source_ + spans_[i].begin, spans_[i].end - spans_[i].begin},
                   &gathered_);
      }
      text = ViewOf(gathered_);
    }
    uint32_t used = 0;
    while (used < text.size() && text[used] == '[') {
      const uint32_t size = ParseDefinition(text.substr(used));
      if (size == 0) break;
      used += size;
    }
    // Drop the definitions from the spans.
    while (used > 0) {
      Span& first = spans_[first_span_];
      const uint32_t size = first.end - first.begin;
      if (used < size) {
        first.begin += used;
        return;
      }
      used -= size;
      ++first_span_;
    }
  }

  // Parses the link reference definition at the start of `text`. Returns its
  // size, including the line ending, or 0 if there is none.
  uint32_t ParseDefinition(std::string_view text) {
    const char* const begin = text.data();
    const char* const end = begin + text.size();
    const char* const label_end = ScanLabel(begin + 1, end);
    if (label_end == nullptr || end - label_end < 2 || label_end[1] != ':') {
      return 0;
    }
    const std::string_view label = TextBetween(begin + 1, label_end);
    if (!IsLabel(label)) return 0;
    std::string_view destination;
    const char* const destination_end =
        ScanDestination(SkipToNextToken(label_end + 2, end), end, &destination);
    if (destination_end == nullptr) return 0;

    // Nothing else may follow the title, or the destination if there is none.
    const auto line_end = [end](const char* p) -> const char* {
      if (p != nullptr) p = SkipBlanks(p, end);
      return p != nullptr && (p == end || *p == '\n') ? p : nullptr;
    };
    std::string_view title;
    const char* p = SkipToNextToken(destination_end, end);
    p = p == destination_end ? nullptr : line_end(ScanTitle(p, end, &title));
    if (p == nullptr) {
      title = {};
      p = line_end(destination_end);
      if (p == nullptr) return 0;
    }
    references_.Add(label, destination, title);
    return static_cast<uint32_t>(p - begin) + (p < end ? 1 : 0);
  }

  // --- Recognizing block starts and ends -------------------------------------

  bool IsBlank(uint32_t pos) const { return Is(source_[pos], kBlank); }

  bool Contains(uint32_t begin, uint32_t end, char c) const {
    return begin < end &&
           std::memchr(source_ + begin, c, end - begin) != nullptr;
  }

  // Shortens a range to exclude blanks at both ends.
  Span Trim(uint32_t begin, uint32_t end) const {
    while (begin < end && IsBlank(end - 1)) --end;
    while (begin < end && IsBlank(begin)) ++begin;
    return {begin, end};
  }

  bool EndsFencedCode(const Line& line) const {
    uint32_t end = line.text;
    while (end < line.end && source_[end] == fence_) ++end;
    return end - line.text >= fence_size_ && Trim(end, line.end).end == end;
  }

  // Checks for a thematic break. If there is none, sets `*no_break_before` to
  // the position up to which there cannot be one on this line.
  bool IsThematicBreak(uint32_t begin, uint32_t end,
                       uint32_t* no_break_before) const {
    uint32_t count = 0;
    for (uint32_t pos = begin; pos < end; ++pos) {
      if (source_[pos] == source_[begin]) {
        ++count;
      } else if (!IsBlank(pos)) {
        *no_break_before = pos;
        return false;
      }
    }
    return count >= 3;
  }

  // Returns the size of the list marker at `pos`, or 0 if there is none.
  uint32_t ScanListMarker(uint32_t pos, uint32_t end, uint32_t* number) const {
    constexpr uint32_t kMaxDigits = 9;
    uint32_t size = 0;
    while (pos + size < end && size < kMaxDigits &&
           Is(source_[pos + size], kDigit)) {
      *number =
          *number * 10 + static_cast<uint32_t>(source_[pos + size++] - '0');
    }
    if (pos + size == end) return 0;
    const char c = source_[pos + size++];
    const bool is_marker =
        size == 1 ? c == '-' || c == '+' || c == '*' : c == '.' || c == ')';
    if (!is_marker) return 0;
    return pos + size == end || IsBlank(pos + size) ? size : 0;
  }

  // Returns the type of the HTML block that starts at `pos`, or 0.
  int HtmlType(uint32_t pos, uint32_t end, bool in_paragraph) const {
    const char* const line_end = source_ + end;
    const char* p = source_ + pos + 1;  // After the "<".
    if (p == line_end) return 0;
    const std::string_view rest = TextBetween(p, line_end);
    if (*p == '?') return 3;
    if (*p == '!') {
      if (rest.substr(0, 3) == "!--") return 2;
      if (rest.substr(0, 8) == "![CDATA[") return 5;
      return rest.size() > 1 && Is(rest[1], kLetter) ? 4 : 0;
    }
    const bool closing = *p == '/';
    if (closing) ++p;
    const char* const name = p;
    while (p < line_end && Is(*p, kLetter | kDigit)) ++p;
    if (p == name) return 0;
    if (p == line_end || Is(*p, kWhitespace) || *p == '>' ||
        (*p == '/' && p + 1 < line_end && p[1] == '>')) {
      const std::string_view tag = TextBetween(name, p);
      if (IsBlockTag(tag)) return 6;
      if (!closing && IsRawTextTag(tag)) {
        // "<pre/>" does not begin a block, unlike other tags.
        return p < line_end && *p == '/' ? 0 : 1;
      }
    }
    // Any other tag, if it is complete and alone on its line.
    if (in_paragraph) return 0;
    p = ScanTag(source_ + pos + 1, line_end);
    return p != nullptr && SkipBlanks(p, line_end) == line_end ? 7 : 0;
  }

  // Tags whose content is not Markdown, up to the closing tag.
  static bool IsRawTextTag(std::string_view name) {
    constexpr uint64_t kScript = PackTagName("script");
    constexpr uint64_t kPre = PackTagName("pre");
    constexpr uint64_t kStyle = PackTagName("style");
    constexpr uint64_t kTextArea = PackTagName("textarea");
    const uint64_t packed = PackTagName(name);
    return packed == kScript || packed == kPre || packed == kStyle ||
           packed == kTextArea;
  }

  // Checks if the line has what ends an HTML block of type 1-5.
  bool EndsHtml(const Line& line) const {
    std::string_view text = {source_ + line.text, line.end - line.text};
    switch (html_type_) {
      case 1:
        for (size_t i = text.find("</"); i != text.npos;
             i = text.find("</", i + 2)) {
          size_t end = i + 2;
          while (end < text.size() && Is(text[end], kLetter)) ++end;
          if (end < text.size() && text[end] == '>' &&
              IsRawTextTag(text.substr(i + 2, end - i - 2))) {
            return true;
          }
        }
        return false;
      case 2:
        return text.find("-->") != text.npos;
      case 3:
        return text.find("?>") != text.npos;
      case 4:
        return text.find('>') != text.npos;
      case 5:
        return text.find("]]>") != text.npos;
      default:
        return false;
    }
  }

  const char* source_ = nullptr;
  uint32_t size_ = 0;

  // Output.
  FlatArray<Block, 64> blocks_;
  FlatArray<Span, 64> spans_;
  ReferenceTable references_;

  FlatArray<Container, 32> containers_;  // Open containers, outermost first.

  // The open leaf block.
  Leaf leaf_ = Leaf::kNone;
  uint32_t first_span_ = 0;
  uint32_t line_count_ = 0;  // Of a paragraph.
  uint8_t html_type_ = 0;
  char fence_ = 0;
  uint32_t fence_size_ = 0;
  uint32_t fence_indent_ = 0;
  uint32_t kept_spans_ = 0;
  uint32_t kept_end_ = 0;

  // If the last line was blank: the number of containers up to and including
  // the innermost block quote that it matched. The blank line separates blocks
  // in deeper containers only. Otherwise kNoBlankLine.
  uint32_t blank_level_ = kNoBlankLine;
  uint32_t previous_blank_level_ = kNoBlankLine;  // The same, one line before.
  // Containers from this index on matched the last line because it was blank.
  uint32_t blank_from_ = kNoBlankLine;

  TextBuffer gathered_;
};

// =============================================================================
// Inline Pass
// =============================================================================

enum class MarkKind : uint8_t {
  // Marks that stand for a fixed string in HTML; see kMarkHtml.
  kNone,       // Nothing: a delimiter that turned out to be plain text.
  kBackslash,  // The backslash of an escape; the next character is plain.
  kRawHtml,    // Raw HTML that begins here and ends at `value`.
  kQuote,      // A character that HTML has to escape, whatever its source.
  kAmpersand,
  kLess,
  kGreater,
  kSoftBreak,  // Only where spaces have to be removed. All others are plain.
  kHardBreak,
  kEmphasisOpen,
  kEmphasisClose,
  kStrongOpen,
  kStrongClose,
  kLinkClose,
  // Marks that need more work.
  kLinkOpen,    // `value` is an index into links().
  kImageOpen,   // `value` is an index into links().
  kImageClose,  // `value` is the same as in the matching kImageOpen.
  kCode,        // `value` is the size of the content's border.
  kEntity,      // `value` is Entity::value.
  kUrlAutolink,
  kEmailAutolink,
};

// An entry of the mark tape: what to do with the source text from `begin` to
// `end`. Marks are in source order and do not overlap. Text between marks is
// plain and does not need escaping.
struct Mark {
  uint32_t begin;
  uint32_t end;
  uint32_t value;
  MarkKind kind;
};
static_assert(sizeof(Mark) == 16);

// The target of a link or image: either an entry of the reference table, or
// the text of its parts, which still has escapes in it.
struct LinkTarget {
  uint32_t reference;  // ReferenceTable::kNotFound if it is an inline link.
  Span destination;
  Span title;
};

constexpr bool IsSpaceOrControl(char c) {
  return static_cast<uint8_t>(c) <= ' ' || c == '\x7F';
}

// Scans a URL autolink and its closing bracket. `p` is after the "<".
inline const char* ScanUrlAutolink(const char* p, const char* end) {
  const char* const scheme = p;
  if (!Is(*p, kLetter)) return nullptr;
  while (p < end && Is(*p, kScheme)) ++p;
  if (p == end || *p != ':' || p - scheme < 2 || p - scheme > 32) {
    return nullptr;
  }
  for (++p; p < end && *p != '<' && !IsSpaceOrControl(*p); ++p) {
    if (*p == '>') return p + 1;
  }
  return nullptr;
}

// Scans an email autolink and its closing bracket. `p` is after the "<".
inline const char* ScanEmailAutolink(const char* p, const char* end) {
  const char* const name = p;
  while (p < end && Is(*p, kEmail)) ++p;
  if (p == name || p == end || *p != '@') return nullptr;
  do {
    const char* const label = ++p;
    while (p < end && Is(*p, kTagName)) ++p;
    if (p == label || p - label > 63 || *label == '-' || p[-1] == '-') {
      return nullptr;
    }
  } while (p < end && *p == '.');
  return p < end && *p == '>' ? p + 1 : nullptr;
}

// Parses the inline structure of one block of text into a flat tape of marks.
//
// Characters that could open something get a mark of kind kNone right away.
// When the matching closer is found the marks are changed in place, so nothing
// is ever inserted or moved, whatever the nesting.
class InlinePass {
 public:
  explicit InlinePass(ReferenceTable* references) : references_(references) {}

  // Drops all marks and links.
  void Clear() {
    marks_.Clear();
    links_.Clear();
  }

  // Parses `size` bytes at `text` and appends to marks() and links(). The text
  // must not begin or end with whitespace. text[-1] and kPadding bytes after
  // the end must be readable.
  void Run(const char* text, uint32_t size) {
    text_ = text;
    size_ = size;
    delimiters_.Clear();
    brackets_.Clear();
    inactive_brackets_ = 0;
    failures_ = 0;
    knows_last_ticks_ = false;

    // `window` is the position of 64 classified bytes, `bits` marks the special
    // ones that were not handled yet. Text before `resume` belongs to what was
    // parsed last.
    uint32_t window = 0;
    uint32_t resume = 0;
    uint64_t bits = InlineSpecials64(text);
    while (true) {
      while (bits == 0) {
        window += 64;
        if (window >= size) return ResolveEmphasis(0);
        bits = InlineSpecials64(text + window);
      }
      const uint32_t pos =
          window + static_cast<uint32_t>(std::countr_zero(bits));
      if (pos >= size) return ResolveEmphasis(0);
      bits &= bits - 1;

      uint32_t next = pos + 1;
      switch (text[pos]) {
        case '"':
          Add(MarkKind::kQuote, pos, next);
          continue;
        case '>':
          Add(MarkKind::kGreater, pos, next);
          continue;
        case '&':
          next = ParseAmpersand(pos);
          break;
        case '<':
          next = ParseAngle(pos);
          break;
        case '\\':
          next = ParseBackslash(pos);
          break;
        case '`':
          next = ParseCode(pos);
          break;
        case '*':
        case '_':
          next = ParseDelimiters(pos);
          break;
        case '[':
          OpenBracket(pos, pos > resume && text[pos - 1] == '!');
          continue;
        case ']':
          next = CloseBracket(pos);
          if (next == pos + 1) continue;
          break;
        case '\n':
          AddLineBreak(pos, resume);
          continue;
        default:
          continue;
      }
      resume = next;
      if (next - window < 64) {
        bits &= ~uint64_t{0} << (next - window);
      } else {
        window = next;
        bits = next < size ? InlineSpecials64(text + next) : 0;
      }
    }
  }

  const FlatArray<Mark, 128>& marks() const { return marks_; }
  const FlatArray<LinkTarget, 8>& links() const { return links_; }

 private:
  // A run of "*" or "_" that may open or close emphasis.
  struct Delimiters {
    uint32_t length;  // Size of the whole run.
    uint32_t left;    // Characters that are not used yet.
    uint32_t mark;    // The mark of the first one of them. Others follow.
    char character;
    bool can_open;
    bool can_close;
  };

  // A "[" or "![" that may begin a link or image.
  struct Bracket {
    uint32_t mark;
    uint32_t text;        // Position after the bracket.
    uint32_t delimiters;  // Number of delimiter runs before the bracket.
    bool is_image;
    bool has_bracket_inside;
  };

  // The small functions that Run() needs most often are always inlined. By
  // default, the size of the whole program can decide that, and calling them
  // costs up to 15% of the speed.
  MARKUS_ALWAYS_INLINE_ void Add(MarkKind kind, uint32_t begin, uint32_t end,
                                 uint32_t value = 0) {
    marks_.Push({begin, end, value, kind});
  }

  const char* At(uint32_t pos) const { return text_ + pos; }
  const char* End() const { return text_ + size_; }
  uint32_t PositionOf(const char* p) const {
    return static_cast<uint32_t>(p - text_);
  }
  Span SpanOf(std::string_view part) const {
    return {PositionOf(part.data()), PositionOf(part.data() + part.size())};
  }

  // The Parse functions handle the special character at `pos`. They return the
  // position after everything that they consumed.

  MARKUS_ALWAYS_INLINE_ uint32_t ParseBackslash(uint32_t pos) {
    if (pos + 1 == size_) return pos + 1;
    const char c = text_[pos + 1];
    if (c == '\n') {
      Add(MarkKind::kHardBreak, pos, pos + 2);
      return pos + 2;
    }
    if (!Is(c, kPunctuation)) return pos + 1;
    const MarkKind escape = EscapeKind(c);
    Add(escape == MarkKind::kNone ? MarkKind::kBackslash : escape, pos,
        escape == MarkKind::kNone ? pos + 1 : pos + 2);
    return pos + 2;
  }

  uint32_t ParseAmpersand(uint32_t pos) {
    const Entity entity = ParseEntity(At(pos), End());
    if (entity.length == 0) {
      Add(MarkKind::kAmpersand, pos, pos + 1);
      return pos + 1;
    }
    char buffer[4];
    const std::string_view text = DecodeEntity(entity.value, buffer);
    MarkKind kind = text.size() == 1 ? EscapeKind(text[0]) : MarkKind::kNone;
    if (kind == MarkKind::kNone) kind = MarkKind::kEntity;
    Add(kind, pos, pos + entity.length, entity.value);
    return pos + entity.length;
  }

  static MarkKind EscapeKind(char c) {
    switch (c) {
      case '"':
        return MarkKind::kQuote;
      case '&':
        return MarkKind::kAmpersand;
      case '<':
        return MarkKind::kLess;
      case '>':
        return MarkKind::kGreater;
      default:
        return MarkKind::kNone;
    }
  }

  // Handles a newline after a space. `floor` is where the plain text before it
  // begins.
  MARKUS_ALWAYS_INLINE_ void AddLineBreak(uint32_t pos, uint32_t floor) {
    uint32_t begin = pos;
    while (begin > floor && text_[begin - 1] == ' ') --begin;
    Add(pos - begin >= 2 ? MarkKind::kHardBreak : MarkKind::kSoftBreak, begin,
        pos + 1);
  }

  uint32_t ParseCode(uint32_t pos) {
    uint32_t content = pos + 1;
    while (content < size_ && text_[content] == '`') ++content;
    const uint32_t ticks = content - pos;
    const uint32_t end = FindClosingTicks(content, ticks);
    if (end == 0) return content;
    // If there is a space at both ends of the content, it is removed, unless
    // there is nothing else.
    const auto is_space = [this](uint32_t i) {
      return text_[i] == ' ' || text_[i] == '\n';
    };
    uint32_t border = ticks;
    if (is_space(content) && is_space(end - ticks - 1)) {
      uint32_t i = content;
      while (i < end - ticks && is_space(i)) ++i;
      if (i < end - ticks) ++border;
    }
    Add(MarkKind::kCode, pos, end, border);
    return end;
  }

  // Finds a run of exactly `ticks` backticks at or after `begin`. Returns its
  // end, or 0 if there is none.
  uint32_t FindClosingTicks(uint32_t begin, uint32_t ticks) {
    if (ticks > kMaxTicks) return 0;
    if (knows_last_ticks_ && last_ticks_[ticks] < begin) return 0;
    uint32_t run = begin;
    for (uint32_t end; (end = NextTicks(&run)) != 0; run = end) {
      if (end - run == ticks) return end;
    }
    if (!knows_last_ticks_) {
      // Remember where the last run of each size is, so that text without a
      // match is not searched again and again.
      knows_last_ticks_ = true;
      last_ticks_.fill(0);
      run = begin;
      for (uint32_t end; (end = NextTicks(&run)) != 0; run = end) {
        if (end - run <= kMaxTicks) last_ticks_[end - run] = run;
      }
    }
    return 0;
  }

  // Moves `*run` to the next run of backticks. Returns its end, or 0.
  uint32_t NextTicks(uint32_t* run) const {
    for (uint32_t pos = *run; pos < size_; pos += 16) {
      const uint32_t mask = Vec16::Load(At(pos)).Equals('`').Mask();
      if (mask == 0) continue;
      pos += static_cast<uint32_t>(std::countr_zero(mask));
      if (pos >= size_) return 0;
      *run = pos;
      while (pos < size_ && text_[pos] == '`') ++pos;
      return pos;
    }
    return 0;
  }

  uint32_t ParseAngle(uint32_t pos) {
    const char* const p = At(pos + 1);
    const char* match;
    // Autolinks come first: "<!a@b.c>" could also be a declaration.
    if ((match = ScanUrlAutolink(p, End())) != nullptr) {
      Add(MarkKind::kUrlAutolink, pos, PositionOf(match));
    } else if ((match = ScanEmailAutolink(p, End())) != nullptr) {
      Add(MarkKind::kEmailAutolink, pos, PositionOf(match));
    } else if ((match = ScanHtml(p)) != nullptr) {
      Add(MarkKind::kRawHtml, pos, pos, PositionOf(match));
    } else {
      Add(MarkKind::kLess, pos, pos + 1);
      return pos + 1;
    }
    return PositionOf(match);
  }

  // Scans a tag, comment, processing instruction, declaration or CDATA section.
  // `p` is after the "<".
  const char* ScanHtml(const char* p) {
    const std::string_view rest = TextBetween(p, End());
    if (rest.starts_with("?")) return FindEnd(p + 1, "?>", kNoInstructionEnd);
    if (!rest.starts_with("!")) return ScanTag(p, End());
    if (rest.starts_with("!--")) {
      if (rest.substr(3).starts_with(">")) return p + 4;
      if (rest.substr(3).starts_with("->")) return p + 5;
      return FindEnd(p + 3, "-->", kNoCommentEnd);
    }
    if (rest.starts_with("![CDATA[")) return FindEnd(p + 8, "]]>", kNoCdataEnd);
    if (rest.size() > 1 && Is(rest[1], kLetter)) {
      return FindEnd(p + 2, ">", kNoDeclarationEnd);
    }
    return nullptr;
  }

  // Finds the text that ends a construct. If there is none, sets `failure` to
  // avoid searching the same text again.
  const char* FindEnd(const char* p, std::string_view terminator,
                      uint32_t failure) {
    if ((failures_ & failure) != 0) return nullptr;
    const std::string_view text = TextBetween(p, End());
    const size_t i = text.find(terminator);
    if (i == text.npos) {
      failures_ |= failure;
      return nullptr;
    }
    return p + i + terminator.size();
  }

  // --- Emphasis --------------------------------------------------------------

  uint32_t ParseDelimiters(uint32_t pos) {
    const char c = text_[pos];
    uint32_t end = pos + 1;
    while (end < size_ && text_[end] == c) ++end;
    const uint8_t rules =
        kDelimiterRules[c == '_'][FlankBefore(pos)][FlankAfter(end)];
    // A run that can only close needs something before it that can open.
    if (rules == 0 || (rules == kCanClose && delimiters_.empty())) return end;
    Delimiters run;
    run.mark = marks_.size();
    run.length = run.left = end - pos;
    run.character = c;
    run.can_open = (rules & kCanOpen) != 0;
    run.can_close = (rules & kCanClose) != 0;
    delimiters_.Push(run);
    for (uint32_t i = pos; i < end; ++i) Add(MarkKind::kNone, i, i);
    return end;
  }

  // What is next to a run of delimiters, as far as the rules are concerned.
  enum Flank : uint8_t { kSpace, kSymbol, kWord, kNotAscii };

  static constexpr std::array<uint8_t, 256> kFlanks = [] {
    std::array<uint8_t, 256> flanks{};
    for (size_t c = 0; c < 256; ++c) {
      const bool is_symbol = (kCharClasses[c] & kPunctuation) != 0;
      flanks[c] = c >= 0x80 ? kNotAscii : is_symbol ? kSymbol : kWord;
    }
    for (char c : std::string_view(" \t\n\f\r")) {
      flanks[static_cast<unsigned char>(c)] = kSpace;
    }
    return flanks;
  }();

  uint8_t FlankBefore(uint32_t pos) const {
    if (pos == 0) return kSpace;
    const uint8_t flank = kFlanks[static_cast<uint8_t>(text_[--pos])];
    if (flank != kNotAscii) return flank;
    for (int i = 0; i < 3 && pos > 0 && (text_[pos] & 0xC0) == 0x80; ++i) --pos;
    return UnicodeFlank(pos);
  }

  uint8_t FlankAfter(uint32_t pos) const {
    if (pos == size_) return kSpace;
    const uint8_t flank = kFlanks[static_cast<uint8_t>(text_[pos])];
    return flank != kNotAscii ? flank : UnicodeFlank(pos);
  }

  uint8_t UnicodeFlank(uint32_t pos) const {
    uint32_t code;
    if (DecodeUtf8(At(pos), End(), &code) == 0) return kWord;
    if (IsUnicodeWhitespace(code)) return kSpace;
    return IsUnicodePunctuation(code) ? kSymbol : kWord;
  }

  static constexpr uint8_t kCanOpen = 1;
  static constexpr uint8_t kCanClose = 2;

  // What a run may do, by its character ("*" or "_") and what is around it.
  using DelimiterRules = std::array<std::array<std::array<uint8_t, 3>, 3>, 2>;
  static constexpr DelimiterRules kDelimiterRules = [] {
    DelimiterRules rules{};
    for (size_t before = 0; before < 3; ++before) {
      for (size_t after = 0; after < 3; ++after) {
        const bool left_flanking =
            after != kSpace && (after != kSymbol || before != kWord);
        const bool right_flanking =
            before != kSpace && (before != kSymbol || after != kWord);
        rules[0][before][after] = static_cast<uint8_t>(
            (left_flanking ? kCanOpen : 0) | (right_flanking ? kCanClose : 0));
        rules[1][before][after] = static_cast<uint8_t>(
            (left_flanking && (!right_flanking || before == kSymbol) ? kCanOpen
                                                                     : 0) |
            (right_flanking && (!left_flanking || after == kSymbol) ? kCanClose
                                                                    : 0));
      }
    }
    return rules;
  }();

  // Matches the delimiter runs from index `bottom` on and removes them.
  void ResolveEmphasis(uint32_t bottom) {
    if (delimiters_.size() == bottom) return;
    // Runs that may still open something, innermost last.
    openers_.Clear();
    // If no opener was found for some kind of closer, the runs before it need
    // not be searched again. This keeps the total work linear.
    std::array<uint32_t, 12> floors;
    floors.fill(bottom);
    for (uint32_t i = bottom; i < delimiters_.size(); ++i) {
      Delimiters& closer = delimiters_[i];
      if (closer.can_close) {
        uint32_t& floor =
            floors[(closer.character == '_' ? 6u : 0u) +
                   (closer.can_open ? 3u : 0u) + closer.length % 3];
        while (closer.left > 0) {
          uint32_t count = openers_.size();
          while (count > 0 && openers_[count - 1] >= floor &&
                 !CanMatch(delimiters_[openers_[count - 1]], closer)) {
            --count;
          }
          if (count == 0 || openers_[count - 1] < floor) {
            floor = i;
            break;
          }
          Delimiters& opener = delimiters_[openers_[count - 1]];
          const uint32_t used = opener.left >= 2 && closer.left >= 2 ? 2 : 1;
          // Both runs are used up from the inside.
          opener.left -= used;
          UseDelimiters(opener.mark + opener.left, used,
                        MarkKind::kEmphasisOpen, MarkKind::kStrongOpen);
          UseDelimiters(closer.mark, used, MarkKind::kEmphasisClose,
                        MarkKind::kStrongClose);
          closer.left -= used;
          closer.mark += used;
          openers_.Truncate(opener.left > 0 ? count : count - 1);
        }
      }
      if (closer.can_open && closer.left > 0) openers_.Push(i);
    }
    delimiters_.Truncate(bottom);
  }

  static bool CanMatch(const Delimiters& opener, const Delimiters& closer) {
    if (opener.character != closer.character) return false;
    // The "rule of three" of the specification.
    return (!opener.can_close && !closer.can_open) || closer.length % 3 == 0 ||
           (opener.length + closer.length) % 3 != 0;
  }

  // Turns the marks of one or two delimiters into a tag.
  void UseDelimiters(uint32_t mark, uint32_t used, MarkKind emphasis,
                     MarkKind strong) {
    Mark& first = marks_[mark];
    first.kind = used == 2 ? strong : emphasis;
    first.end = first.begin + used;
    if (used == 2) marks_[mark + 1].begin = marks_[mark + 1].end = first.end;
  }

  // --- Links and images ------------------------------------------------------

  MARKUS_ALWAYS_INLINE_ void OpenBracket(uint32_t pos, bool is_image) {
    if (!brackets_.empty()) brackets_.back().has_bracket_inside = true;
    Bracket bracket;
    bracket.mark = marks_.size();
    bracket.text = pos + 1;
    bracket.delimiters = delimiters_.size();
    bracket.is_image = is_image;
    bracket.has_bracket_inside = false;
    brackets_.Push(bracket);
    const uint32_t begin = is_image ? pos - 1 : pos;
    Add(MarkKind::kNone, begin, begin);
  }

  uint32_t CloseBracket(uint32_t pos) {
    if (brackets_.empty()) return pos + 1;
    const Bracket opener = brackets_.back();
    brackets_.Pop();
    // Links cannot contain links: once there is one, the brackets around it can
    // only be images.
    const bool is_inactive = brackets_.size() < inactive_brackets_;
    inactive_brackets_ = std::min(inactive_brackets_, brackets_.size());
    if (is_inactive && !opener.is_image) return pos + 1;

    LinkTarget target;
    uint32_t end = 0;
    if (pos + 1 < size_ && text_[pos + 1] == '(') {
      end = ParseInlineTarget(pos + 2, &target);
    }
    if (end == 0 && !references_->empty()) {
      end = ParseReference(opener, pos, &target);
    }
    if (end == 0) return pos + 1;

    Mark& open = marks_[opener.mark];
    open.kind = opener.is_image ? MarkKind::kImageOpen : MarkKind::kLinkOpen;
    open.end = opener.text;
    open.value = links_.size();
    ResolveEmphasis(opener.delimiters);
    Add(opener.is_image ? MarkKind::kImageClose : MarkKind::kLinkClose, pos,
        end, links_.size());
    links_.Push(target);
    if (!opener.is_image) inactive_brackets_ = brackets_.size();
    return end;
  }

  // Parses a destination and title in parentheses; `pos` is after the opening
  // one. Returns the end, or 0.
  uint32_t ParseInlineTarget(uint32_t pos, LinkTarget* target) const {
    const char* const end = End();
    std::string_view destination;
    std::string_view title = TextBetween(end, end);
    const char* p =
        ScanDestination(SkipWhitespace(At(pos), end), end, &destination);
    if (p == nullptr) return 0;
    const char* const title_begin = SkipWhitespace(p, end);
    if (title_begin != p) {
      p = ScanTitle(title_begin, end, &title);
      p = SkipWhitespace(p != nullptr ? p : title_begin, end);
    }
    if (p == end || *p != ')') return 0;
    target->reference = ReferenceTable::kNotFound;
    target->destination = SpanOf(destination);
    target->title = SpanOf(title);
    return PositionOf(p + 1);
  }

  // Looks up the label after the closing bracket at `pos`, or the link text if
  // there is none or just "[]". Returns the end of the link, or 0.
  uint32_t ParseReference(const Bracket& opener, uint32_t pos,
                          LinkTarget* target) {
    const char* const end = End();
    std::string_view label = TextBetween(At(opener.text), At(pos));
    const char* p = At(pos + 1);
    bool has_label = false;
    if (p < end && *p == '[') {
      const char* const label_end = ScanLabel(p + 1, end);
      if (label_end == p + 1) {
        p = label_end + 1;
      } else if (label_end != nullptr &&
                 IsLabel(TextBetween(p + 1, label_end))) {
        label = TextBetween(p + 1, label_end);
        has_label = true;
        p = label_end + 1;
      }
    }
    // Labels cannot contain brackets.
    if (!has_label && opener.has_bracket_inside) return 0;
    target->reference = references_->Find(label);
    return target->reference != ReferenceTable::kNotFound ? PositionOf(p) : 0;
  }

  static constexpr uint32_t kMaxTicks = 1000;

  // Bits of `failures_`.
  static constexpr uint32_t kNoCommentEnd = 1 << 0;
  static constexpr uint32_t kNoInstructionEnd = 1 << 1;
  static constexpr uint32_t kNoDeclarationEnd = 1 << 2;
  static constexpr uint32_t kNoCdataEnd = 1 << 3;

  ReferenceTable* references_;
  const char* text_ = nullptr;
  uint32_t size_ = 0;

  // Output.
  FlatArray<Mark, 128> marks_;
  FlatArray<LinkTarget, 8> links_;

  FlatArray<Delimiters, 32> delimiters_;  // Runs that are not resolved yet.
  FlatArray<uint32_t, 32> openers_;       // Used by ResolveEmphasis().
  FlatArray<Bracket, 32> brackets_;       // Open brackets, innermost last.
  uint32_t inactive_brackets_ = 0;  // The first ones, which contain a link.
  uint32_t failures_ = 0;
  bool knows_last_ticks_ = false;
  std::array<uint32_t, kMaxTicks + 1> last_ticks_;  // By size of the run.
};

// =============================================================================
// HTML Output
// =============================================================================

// A short piece of HTML. The size doubles as padding, so that it can be copied
// as 16 bytes.
struct MarkHtml {
  char text[15];
  uint8_t size;

  MARKUS_ALWAYS_INLINE_ Vec16 Load() const {
    return Vec16::Load(reinterpret_cast<const char*>(this));
  }
};
static_assert(sizeof(MarkHtml) == 16);

constexpr MarkHtml MakeMarkHtml(std::string_view text) {
  MarkHtml html{};
  for (size_t i = 0; i < text.size(); ++i) html.text[i] = text[i];
  html.size = static_cast<uint8_t>(text.size());
  return html;
}

// Builds the resulting string in place. Everything that is appended may write
// up to kSlack bytes more than it needs, which keeps short copies simple.
class HtmlWriter {
 public:
  static constexpr size_t kSlack = 64;

  explicit HtmlWriter(size_t expected_size) {
    html_.reserve(expected_size + 2 * kSlack);
    cursor_ = begin_ = html_.data();
    Grow(0);
  }

  std::pmr::string Finish() {
    html_.resize(static_cast<size_t>(cursor_ - begin_));
    return std::move(html_);
  }

  // Direct access for inner loops. At least kSlack bytes may be written if
  // cursor() <= limit(); Reserve() makes sure of that.
  char* cursor() const { return cursor_; }
  const char* limit() const { return limit_; }
  void set_cursor(char* cursor) { cursor_ = cursor; }

  // Makes room for `size` bytes and the slack.
  MARKUS_ALWAYS_INLINE_ void Reserve(size_t size = 0) {
    if (limit_ - cursor_ < static_cast<ptrdiff_t>(size)) [[unlikely]] {
      Grow(size);
    }
  }

  // Appends a string literal.
  template <size_t kSize>
  MARKUS_ALWAYS_INLINE_ void Put(const char (&text)[kSize]) {
    static_assert(kSize <= kSlack);
    Reserve();
    std::memcpy(cursor_, text, kSize - 1);
    cursor_ += kSize - 1;
  }

  void Put(char c) {
    Reserve();
    *cursor_++ = c;
  }

  // Starts a new line, unless the output is at the start of one.
  MARKUS_ALWAYS_INLINE_ void StartLine() {
    if (cursor_ != begin_ && cursor_[-1] != '\n') Put('\n');
  }

  // Appends text as it is.
  void Append(std::string_view text) {
    if (text.empty()) return;
    Reserve(text.size());
    std::memcpy(cursor_, text.data(), text.size());
    cursor_ += text.size();
  }

  // Appends text with " & < > escaped. If `kIsCode` is set, line endings turn
  // into spaces. If `kIsPadded` is set, there are 16 readable bytes after it.
  template <bool kIsCode = false, bool kIsPadded = false>
  void AppendEscaped(std::string_view text) {
    const char* p = text.data();
    const char* const end = p + text.size();
    const char* escaped_end = p;  // The end of the last escaped character.
    while (p != end) {
      Reserve();
      const size_t left = static_cast<size_t>(end - p);
      uint32_t specials;
      if (left >= 16) {
        specials = CopyVector<kIsCode>(Vec16::Load(p), cursor_);
        if (specials == 0) {
          p += 16;
          cursor_ += 16;
          continue;
        }
      } else {
        if constexpr (kIsPadded) {
          specials = CopyVector<kIsCode>(Vec16::Load(p), cursor_) &
                     ((uint32_t{1} << left) - 1);
        } else if (end - escaped_end >= 16) {
          // Copy the last 16 bytes, some of them for the second time.
          specials = CopyVector<kIsCode>(Vec16::Load(end - 16),
                                         cursor_ - (16 - left)) >>
                     (16 - left);
        } else {
          specials = CopyVector<kIsCode>(Vec16::LoadPartial(p, left), cursor_);
        }
        if (specials == 0) {
          cursor_ += left;
          return;
        }
      }
      const int plain = std::countr_zero(specials);
      p += plain;
      cursor_ += plain;
      const MarkHtml& html = kEscapes[(static_cast<uint8_t>(*p) >> 1) & 15];
      html.Load().Store(cursor_);
      cursor_ += html.size;
      escaped_end = ++p;
    }
  }

 private:
  static constexpr size_t kWindow = 32 * 1024;

  // The escapes of " & < >, by bits 1 to 4 of the character.
  static constexpr std::array<MarkHtml, 16> kEscapes = [] {
    std::array<MarkHtml, 16> table{};
    table[('"' >> 1) & 15] = MakeMarkHtml("&quot;");
    table[('&' >> 1) & 15] = MakeMarkHtml("&amp;");
    table[('<' >> 1) & 15] = MakeMarkHtml("&lt;");
    table[('>' >> 1) & 15] = MakeMarkHtml("&gt;");
    return table;
  }();

  // Writes 16 bytes and returns which of them have to be escaped.
  template <bool kIsCode>
  static MARKUS_ALWAYS_INLINE_ uint32_t CopyVector(Vec16 v, char* out) {
    if constexpr (kIsCode) {
      v = v ^ (v.Equals('\n') & Vec16::Splat('\n' ^ ' '));
    }
    v.Store(out);
    return HtmlSpecials(v).Mask();
  }

  // The string's size is always ahead of the cursor. It grows in small steps,
  // because every step clears the new bytes, and that is fast only as long as
  // they stay in the cache until they are overwritten.
  MARKUS_NOINLINE_ void Grow(size_t size) {
    const size_t used = static_cast<size_t>(cursor_ - begin_);
    const size_t needed = used + size + 2 * kSlack;
    if (needed > html_.capacity()) {
      html_.reserve(std::max(needed, 2 * html_.capacity()));
    }
    html_.resize(std::min(html_.capacity(), needed + kWindow));
    begin_ = html_.data();
    cursor_ = begin_ + used;
    limit_ = begin_ + html_.size() - kSlack;
  }

  std::pmr::string html_;
  char* begin_;
  char* cursor_;
  char* limit_ = nullptr;
};

// What simple marks stand for in HTML.
inline constexpr std::array<MarkHtml, 32> kMarkHtml = [] {
  std::array<MarkHtml, 32> table{};
  const auto set = [&table](MarkKind kind, std::string_view text) {
    table[static_cast<size_t>(kind)] = MakeMarkHtml(text);
  };
  set(MarkKind::kQuote, "&quot;");
  set(MarkKind::kAmpersand, "&amp;");
  set(MarkKind::kLess, "&lt;");
  set(MarkKind::kGreater, "&gt;");
  set(MarkKind::kSoftBreak, "\n");
  set(MarkKind::kHardBreak, "<br />\n");
  set(MarkKind::kEmphasisOpen, "<em>");
  set(MarkKind::kEmphasisClose, "</em>");
  set(MarkKind::kStrongOpen, "<strong>");
  set(MarkKind::kStrongClose, "</strong>");
  set(MarkKind::kLinkClose, "</a>");
  return table;
}();

// The character that kQuote, kAmpersand, kLess and kGreater stand for. Empty
// for other marks.
inline std::string_view SpecialCharacter(MarkKind kind) {
  switch (kind) {
    case MarkKind::kQuote:
      return "\"";
    case MarkKind::kAmpersand:
      return "&";
    case MarkKind::kLess:
      return "<";
    case MarkKind::kGreater:
      return ">";
    default:
      return {};
  }
}

// The text between the brackets of an autolink, given its mark.
inline std::string_view AutolinkText(const char* text, const Mark& mark) {
  return TextBetween(text + mark.begin + 1, text + mark.end - 1);
}

// The content of a code span, given its mark. Line endings stand for spaces.
inline std::string_view CodeText(const char* text, const Mark& mark) {
  return TextBetween(text + mark.begin + mark.value,
                     text + mark.end - mark.value);
}

// Appends the plain text of an image's description. `open` is the kImageOpen
// mark. Returns the matching kImageClose mark.
inline const Mark* AppendImageText(const char* text, const Mark* open,
                                   TextBuffer* out) {
  const auto append = [out](std::string_view plain) {
    for (char c : plain) out->Push(c == '\n' ? ' ' : c);
  };
  uint32_t pos = open->end;
  for (const Mark* mark = open + 1;; ++mark) {
    append(TextBetween(text + pos, text + mark->begin));
    pos = mark->end;
    switch (mark->kind) {
      case MarkKind::kRawHtml:
        pos = mark->value;
        break;
      case MarkKind::kQuote:
      case MarkKind::kAmpersand:
      case MarkKind::kLess:
      case MarkKind::kGreater:
        AppendText(SpecialCharacter(mark->kind), out);
        break;
      case MarkKind::kSoftBreak:
      case MarkKind::kHardBreak:
        out->Push(' ');
        break;
      case MarkKind::kCode:
        append(CodeText(text, *mark));
        break;
      case MarkKind::kEntity: {
        char buffer[4];
        AppendText(DecodeEntity(mark->value, buffer), out);
        break;
      }
      case MarkKind::kUrlAutolink:
      case MarkKind::kEmailAutolink:
        AppendUnescaped(AutolinkText(text, *mark), out, true);
        break;
      case MarkKind::kImageClose:
        if (mark->value == open->value) return mark;
        break;
      default:
        break;
    }
  }
}

// Calls `append` with consecutive pieces of the text of a block, starting at
// its span number `skip`. Pieces that are not in the source are followed by at
// least 16 readable bytes.
template <typename Append>
void ForEachPiece(const BlockPass& blocks, const Block& block, uint32_t skip,
                  Append append) {
  if (block.count <= skip) return;
  const Span* span = blocks.spans().begin() + block.first_span + skip;
  const Span* const end =
      blocks.spans().begin() + block.first_span + block.count;
  const char* const source = blocks.source();
  static constexpr char kSpaces[] = "                   ";
  for (; span != end; ++span) {
    if (span->begin <= span->end) {
      append(TextBetween(source + span->begin, source + span->end));
    } else {
      append(std::string_view(kSpaces, span->begin - span->end));
    }
  }
  // The last line of the source may lack its newline.
  if (span[-1].end == blocks.source_size() &&
      source[blocks.source_size() - 1] != '\n') {
    static constexpr char kNewline[] = "\n                ";
    append(std::string_view(kNewline, 1));
  }
}

// The pieces of HTML that do not depend on where the content comes from.

inline void AppendHeadingStart(int level, HtmlWriter* html) {
  html->StartLine();
  html->Put("<h");
  html->Put(static_cast<char>('0' + level));
  html->Put('>');
}

inline void AppendHeadingEnd(int level, HtmlWriter* html) {
  html->Put("</h");
  html->Put(static_cast<char>('0' + level));
  html->Put(">\n");
}

inline void AppendListStart(bool is_ordered, int start, HtmlWriter* html) {
  html->StartLine();
  if (!is_ordered) {
    html->Put("<ul>\n");
  } else if (start == 1) {
    html->Put("<ol>\n");
  } else {
    html->Put("<ol start=\"");
    html->Append(std::to_string(start));
    html->Put("\">\n");
  }
}

inline void AppendListEnd(bool is_ordered, HtmlWriter* html) {
  if (is_ordered) {
    html->Put("</ol>\n");
  } else {
    html->Put("</ul>\n");
  }
}

// `info` is the info string of a fenced code block, without escapes.
inline void AppendCodeBlockStart(std::string_view info, HtmlWriter* html) {
  html->StartLine();
  // The first word is the language.
  const std::string_view language =
      info.substr(0, info.find_first_of(" \t\n\v\f\r"));
  if (language.empty()) {
    html->Put("<pre><code>");
  } else {
    html->Put("<pre><code class=\"");
    if (!language.starts_with("language-")) html->Put("language-");
    html->AppendEscaped(language);
    html->Put("\">");
  }
}

inline void AppendTitle(std::string_view title, HtmlWriter* html) {
  if (title.empty()) return;
  html->Put(" title=\"");
  html->AppendEscaped(title);
  html->Put('"');
}

// Renders the block tape as HTML.
class TapeRenderer {
 public:
  explicit TapeRenderer(BlockPass* blocks)
      : blocks_(*blocks),
        inlines_(&blocks->references()),
        html_(size_t{blocks->source_size()} + blocks->source_size() / 8 +
              size_t{8} * blocks->blocks().size()) {}

  std::pmr::string Render() {
    for (const Block& block : blocks_.blocks()) RenderBlock(block);
    return html_.Finish();
  }

 private:
  void RenderBlock(const Block& block) {
    switch (block.kind) {
      case BlockKind::kParagraph:
        if (!is_tight_.empty() && is_tight_.back()) {
          RenderInlines(block);
        } else {
          html_.StartLine();
          html_.Put("<p>");
          RenderInlines(block);
          html_.Put("</p>\n");
        }
        break;
      case BlockKind::kHeading:
        AppendHeadingStart(block.level, &html_);
        RenderInlines(block);
        AppendHeadingEnd(block.level, &html_);
        break;
      case BlockKind::kThematicBreak:
        html_.StartLine();
        html_.Put("<hr />\n");
        break;
      case BlockKind::kIndentedCode:
        AppendCodeBlockStart({}, &html_);
        RenderCode(block, 0);
        break;
      case BlockKind::kFencedCode:
        AppendCodeBlockStart(Unescape(SpanText(block.first_span)), &html_);
        RenderCode(block, 1);
        break;
      case BlockKind::kHtml:
        html_.StartLine();
        ForEachPiece(blocks_, block, 0,
                     [this](std::string_view text) { html_.Append(text); });
        break;
      case BlockKind::kQuoteOpen:
        html_.StartLine();
        html_.Put("<blockquote>\n");
        is_tight_.Push(false);
        break;
      case BlockKind::kQuoteClose:
        html_.StartLine();
        html_.Put("</blockquote>\n");
        is_tight_.Pop();
        break;
      case BlockKind::kListOpen:
        AppendListStart(IsOrdered(block), static_cast<int>(block.number),
                        &html_);
        is_tight_.Push(block.tight);
        break;
      case BlockKind::kListClose:
        AppendListEnd(IsOrdered(block), &html_);
        is_tight_.Pop();
        break;
      case BlockKind::kItemOpen:
        html_.Put("<li>");
        break;
      case BlockKind::kItemClose:
        html_.Put("</li>\n");
        break;
    }
  }

  void RenderCode(const Block& block, uint32_t skip) {
    const Span last = blocks_.spans()[block.first_span + block.count - 1];
    if (blocks_.source_size() - last.end >= kPadding) {
      ForEachPiece(blocks_, block, skip, [this](std::string_view text) {
        html_.AppendEscaped<false, true>(text);
      });
    } else {
      ForEachPiece(blocks_, block, skip, [this](std::string_view text) {
        html_.AppendEscaped(text);
      });
    }
    html_.Put("</code></pre>\n");
  }

  void RenderInlines(const Block& block) {
    const std::string_view content = InlineText(block);
    if (content.empty()) return;
    const char* const text = content.data();
    inlines_.Clear();
    inlines_.Run(text, static_cast<uint32_t>(content.size()));

    // Between two marks there is plain text, which is usually short. Copy a
    // fixed amount and correct the cursor afterwards.
    uint32_t pos = 0;
    char* cursor = html_.cursor();
    const Mark* const end = inlines_.marks().end();
    const Mark* mark = inlines_.marks().begin();
    while (mark != end) {
      const uint32_t plain = mark->begin - pos;
      if (plain > 32 || cursor > html_.limit()) [[unlikely]] {
        html_.set_cursor(cursor);
        html_.Append({text + pos, plain});
        html_.Reserve();
        cursor = html_.cursor();
      } else {
        Vec16::Load(text + pos).Store(cursor);
        Vec16::Load(text + pos + 16).Store(cursor + 16);
        cursor += plain;
      }
      pos = mark->end;
      if (mark->kind < MarkKind::kLinkOpen) {
        const MarkHtml& html = kMarkHtml[static_cast<size_t>(mark->kind)];
        html.Load().Store(cursor);
        cursor += html.size;
      } else {
        html_.set_cursor(cursor);
        mark = RenderMark(text, mark);
        pos = mark->end;
        cursor = html_.cursor();
      }
      ++mark;
    }
    html_.set_cursor(cursor);
    html_.Append(content.substr(pos));
  }

  // Renders one of the marks that are not in kMarkHtml. Returns the last mark
  // that this includes.
  const Mark* RenderMark(const char* text, const Mark* mark) {
    switch (mark->kind) {
      case MarkKind::kLinkOpen: {
        const LinkTarget& target = inlines_.links()[mark->value];
        html_.Put("<a href=\"");
        RenderDestination(text, target);
        html_.Put('"');
        RenderTitle(text, target);
        html_.Put('>');
        break;
      }
      case MarkKind::kImageOpen: {
        const LinkTarget& target = inlines_.links()[mark->value];
        html_.Put("<img src=\"");
        RenderDestination(text, target);
        html_.Put("\" alt=\"");
        scratch_.Clear();
        mark = AppendImageText(text, mark, &scratch_);
        html_.AppendEscaped(ViewOf(scratch_));
        html_.Put('"');
        RenderTitle(text, target);
        html_.Put(" />");
        break;
      }
      case MarkKind::kCode:
        html_.Put("<code>");
        html_.AppendEscaped<true, true>(CodeText(text, *mark));
        html_.Put("</code>");
        break;
      case MarkKind::kEntity: {
        char buffer[4];
        html_.AppendEscaped(DecodeEntity(mark->value, buffer));
        break;
      }
      case MarkKind::kUrlAutolink:
      case MarkKind::kEmailAutolink: {
        const std::string_view link = AutolinkText(text, *mark);
        html_.Put("<a href=\"");
        if (mark->kind == MarkKind::kEmailAutolink) html_.Put("mailto:");
        RenderUrl(link, true);
        html_.Put("\">");
        html_.AppendEscaped(Unescape(link, true));
        html_.Put("</a>");
        break;
      }
      default:
        break;
    }
    return mark;
  }

  void RenderDestination(const char* text, const LinkTarget& target) {
    if (target.reference == ReferenceTable::kNotFound) {
      RenderUrl(TextBetween(text + target.destination.begin,
                            text + target.destination.end));
    } else {
      html_.AppendEscaped(blocks_.references().destination(target.reference));
    }
  }

  void RenderTitle(const char* text, const LinkTarget& target) {
    if (target.reference == ReferenceTable::kNotFound) {
      AppendTitle(Unescape(TextBetween(text + target.title.begin,
                                       text + target.title.end)),
                  &html_);
    } else {
      AppendTitle(blocks_.references().title(target.reference), &html_);
    }
  }

  void RenderUrl(std::string_view url, bool is_autolink = false) {
    if (IsPlainUrl(url)) return html_.Append(url);
    scratch_.Clear();
    AppendUrl(url, &scratch_, is_autolink);
    html_.AppendEscaped(ViewOf(scratch_));
  }

  // The result is valid until `scratch_` is used again.
  std::string_view Unescape(std::string_view text, bool is_autolink = false) {
    if (!HasEscapes(text)) return text;
    scratch_.Clear();
    AppendUnescaped(text, &scratch_, is_autolink);
    return ViewOf(scratch_);
  }

  std::string_view SpanText(uint32_t i) const {
    const Span span = blocks_.spans()[i];
    return {blocks_.source() + span.begin, span.end - span.begin};
  }

  // Returns the text of a paragraph or heading in the form that InlinePass
  // needs. The source is used in place if the text is in one piece.
  std::string_view InlineText(const Block& block) {
    const Span span = blocks_.spans()[block.first_span];
    if (block.count == 1 && span.begin > 0 &&
        blocks_.source_size() - span.end >= kPadding) {
      return SpanText(block.first_span);
    }
    gathered_.Clear();
    gathered_.Push(' ');
    for (uint32_t i = 0; i < block.count; ++i) {
      AppendText(SpanText(block.first_span + i), &gathered_);
    }
    const uint32_t size = gathered_.size() - 1;
    std::memset(gathered_.Extend(kPadding), ' ', kPadding);
    return {gathered_.data() + 1, size};
  }

  BlockPass& blocks_;
  InlinePass inlines_;
  HtmlWriter html_;
  FlatArray<bool, 32> is_tight_;  // For every open list or block quote.
  TextBuffer gathered_;
  TextBuffer scratch_;
};

// =============================================================================
// Document Construction
// =============================================================================

// Makes the inline nodes of paragraphs and headings. Goes over all texts to
// mark them, over all marks to count the nodes, and only then builds anything.
// That way the nodes can be allocated once and are never moved.
class InlineBuilder {
 public:
  // Adds nodes to `nodes`. They refer to the text that they are made from, or
  // to `kept` instead if it is not null. In that case there must only be one
  // text, and `kept` is a copy of it that lives longer.
  InlineBuilder(ReferenceTable* references, std::pmr::vector<InlineNode>* nodes,
                const char* kept = nullptr)
      : references_(*references),
        pass_(references),
        nodes_(*nodes),
        kept_(kept) {}

  // Adds a text of `size` bytes and at most `line_count` lines. See
  // InlinePass::Run() for what else it needs. Unless there is a copy, numeric
  // character references in the text are replaced by what they stand for.
  // Otherwise, they are not resolved.
  void AddText(char* text, uint32_t size, uint32_t line_count) {
    texts_.Push({text, size, line_count, 0});
  }

  // Finds the marks of all texts. Returns about how many nodes they need: often
  // the exact number, hardly ever less.
  size_t MarkTexts() {
    size_t count = 0;
    for (InlineText& text : texts_) {
      text.first_mark = pass_.marks().size();
      if (text.size == 0) continue;
      pass_.Run(text.data, text.size);
      // One node for the text of each line, and one for each line break.
      count += size_t{2} * text.line_count - 1;
    }
    for (const Mark& mark : pass_.marks()) {
      count += kNodeCounts[static_cast<size_t>(mark.kind)]
                          [mark.end - mark.begin == 1 ? 1 : 0];
    }
    return count;
  }

  // Makes the nodes for the next text, beginning with the one that was added
  // first. Returns the ids of the outermost nodes.
  std::pmr::vector<InlineNodeId> BuildNext() {
    const InlineText& text = texts_[next_text_++];
    const Mark* mark = pass_.marks().begin() + text.first_mark;
    const Mark* const end =
        next_text_ < texts_.size()
            ? pass_.marks().begin() + texts_[next_text_].first_mark
            : pass_.marks().end();
    text_ = text.data;
    has_line_breaks_ = text.line_count > 1;
    plain_begin_ = 0;
    ids_.Clear();
    while (mark != end) mark = AddMark(mark) + 1;
    EndText(text.size);
    return {ids_.begin(), ids_.end()};
  }

 private:
  struct InlineText {
    char* data;
    uint32_t size;
    uint32_t line_count;
    uint32_t first_mark;  // Index into InlinePass::marks().
  };

  // A node that is still missing its children.
  struct Parent {
    uint32_t first_child;  // Index into ids_.
    uint32_t link;         // Index into InlinePass::links().
  };

  // How many nodes a mark needs, including one for the text before it. The
  // second number is for marks of a single character. Line breaks are counted
  // together with the lines.
  static constexpr std::array<std::array<uint8_t, 2>, 32> kNodeCounts = [] {
    std::array<std::array<uint8_t, 2>, 32> table{};
    const auto set = [&table](MarkKind kind, uint8_t count, uint8_t single) {
      table[static_cast<size_t>(kind)] = {count, single};
    };
    set(MarkKind::kBackslash, 1, 1);
    set(MarkKind::kRawHtml, 2, 2);
    // A single special character is just text here.
    set(MarkKind::kQuote, 2, 0);
    set(MarkKind::kAmpersand, 2, 0);
    set(MarkKind::kLess, 2, 0);
    set(MarkKind::kGreater, 2, 0);
    set(MarkKind::kEmphasisOpen, 1, 1);
    set(MarkKind::kEmphasisClose, 2, 2);
    set(MarkKind::kStrongOpen, 1, 1);
    set(MarkKind::kStrongClose, 2, 2);
    set(MarkKind::kLinkOpen, 1, 1);
    set(MarkKind::kLinkClose, 2, 2);
    set(MarkKind::kImageOpen, 2, 2);
    set(MarkKind::kCode, 2, 2);
    set(MarkKind::kEntity, 2, 2);
    set(MarkKind::kUrlAutolink, 3, 3);
    set(MarkKind::kEmailAutolink, 3, 3);
    return table;
  }();

  // Adds the nodes for a mark, and for the text before it. Returns the last
  // mark that this includes.
  const Mark* AddMark(const Mark* mark) {
    if (mark->kind == MarkKind::kNone) return mark;
    const std::string_view special = SpecialCharacter(mark->kind);
    const bool is_escape = text_[mark->begin] == '\\';
    if (!special.empty() && !is_escape && mark->end - mark->begin == 1) {
      return mark;  // The character stands for itself.
    }
    EndText(mark->begin);
    plain_begin_ = mark->end;
    if (!special.empty()) {
      if (is_escape) {
        plain_begin_ = mark->begin + 1;
      } else {
        Add<Text>(special);
      }
      return mark;
    }
    switch (mark->kind) {
      case MarkKind::kRawHtml:
        Add<HtmlInline>(Kept(mark->begin, mark->value));
        plain_begin_ = mark->value;
        break;
      case MarkKind::kSoftBreak:
        Add<SoftBreak>();
        break;
      case MarkKind::kHardBreak:
        Add<HardBreak>();
        break;
      case MarkKind::kEmphasisOpen:
      case MarkKind::kStrongOpen:
      case MarkKind::kLinkOpen:
        parents_.Push({ids_.size(), mark->value});
        break;
      case MarkKind::kEmphasisClose:
        AddParent<Emphasis>();
        break;
      case MarkKind::kStrongClose:
        AddParent<Strong>();
        break;
      case MarkKind::kLinkClose: {
        const LinkTarget& target = pass_.links()[parents_.back().link];
        Link& link = AddParent<Link>();
        link.destination = Destination(target);
        link.title = Title(target);
        break;
      }
      case MarkKind::kImageOpen: {
        const LinkTarget& target = pass_.links()[mark->value];
        Image& image = Add<Image>();
        image.destination = Destination(target);
        image.title = Title(target);
        scratch_.Clear();
        mark = AppendImageText(text_, mark, &scratch_);
        image.alt_text = ViewOf(scratch_);
        plain_begin_ = mark->end;
        break;
      }
      case MarkKind::kCode: {
        std::pmr::string& content = Add<Code>().content;
        content = CodeText(text_, *mark);
        std::replace(content.begin(), content.end(), '\n', ' ');
        break;
      }
      case MarkKind::kEntity:
        AddEntity(mark->begin, {mark->end - mark->begin, mark->value});
        break;
      case MarkKind::kUrlAutolink:
      case MarkKind::kEmailAutolink:
        AddAutolink(*mark);
        break;
      default:
        break;
    }
    return mark;
  }

  // Adds nodes for the plain text from `plain_begin_` to `end`.
  void EndText(uint32_t end) {
    if (has_line_breaks_) {
      while (plain_begin_ < end) {
        const void* const newline =
            std::memchr(text_ + plain_begin_, '\n', end - plain_begin_);
        if (newline == nullptr) break;
        const uint32_t line_end =
            static_cast<uint32_t>(static_cast<const char*>(newline) - text_);
        if (line_end > plain_begin_) Add<Text>(Kept(plain_begin_, line_end));
        Add<SoftBreak>();
        plain_begin_ = line_end + 1;
      }
    }
    if (plain_begin_ < end) Add<Text>(Kept(plain_begin_, end));
  }

  void AddEntity(uint32_t begin, Entity entity) {
    if ((entity.value & Entity::kNumeric) == 0) {
      Add<Text>(EntityText(static_cast<int>(entity.value)));
    } else if (kept_ == nullptr) {
      // The shortest numeric reference is as long as the longest character.
      char buffer[4];
      const std::string_view character = DecodeEntity(entity.value, buffer);
      std::memcpy(text_ + begin, character.data(), character.size());
      Add<Text>(std::string_view(text_ + begin, character.size()));
    } else {
      Add<Text>(Kept(begin, begin + entity.length));
    }
  }

  void AddAutolink(const Mark& mark) {
    scratch_.Clear();
    AppendUrl(AutolinkText(text_, mark), &scratch_, true);
    std::pmr::string destination;
    if (mark.kind == MarkKind::kEmailAutolink) destination = "mailto:";
    destination += ViewOf(scratch_);

    parents_.Push({ids_.size(), 0});
    const uint32_t end = mark.end - 1;
    plain_begin_ = mark.begin + 1;
    // There is no second "&" in an entity, so it does not have to be skipped.
    for (uint32_t pos = plain_begin_; pos < end; ++pos) {
      if (text_[pos] != '&') continue;
      const Entity entity = ParseEntity(text_ + pos, text_ + end);
      if (entity.length == 0) continue;
      EndText(pos);
      AddEntity(pos, entity);
      plain_begin_ = pos + entity.length;
    }
    EndText(end);
    plain_begin_ = mark.end;
    AddParent<Link>().destination = std::move(destination);
  }

  template <typename Node, typename... Args>
  Node& Add(Args&&... args) {
    ids_.Push(static_cast<InlineNodeId>(nodes_.size()));
    return *std::get_if<Node>(&nodes_.emplace_back(
        std::in_place_type<Node>, std::forward<Args>(args)...));
  }

  // Adds the node for the innermost parent, with all nodes since it was opened
  // as its children.
  template <typename Node>
  Node& AddParent() {
    const uint32_t first = parents_.back().first_child;
    parents_.Pop();
    std::pmr::vector<InlineNodeId> children(ids_.begin() + first, ids_.end());
    ids_.Truncate(first);
    Node& node = Add<Node>();
    node.children = std::move(children);
    return node;
  }

  std::string_view Destination(const LinkTarget& target) {
    if (target.reference != ReferenceTable::kNotFound) {
      return references_.destination(target.reference);
    }
    scratch_.Clear();
    AppendUrl(TextBetween(text_ + target.destination.begin,
                          text_ + target.destination.end),
              &scratch_);
    return ViewOf(scratch_);
  }

  std::string_view Title(const LinkTarget& target) {
    if (target.reference != ReferenceTable::kNotFound) {
      return references_.title(target.reference);
    }
    scratch_.Clear();
    AppendUnescaped(
        TextBetween(text_ + target.title.begin, text_ + target.title.end),
        &scratch_);
    return ViewOf(scratch_);
  }

  // Returns a part of the text for a node to refer to.
  std::string_view Kept(uint32_t begin, uint32_t end) const {
    const char* const text = kept_ != nullptr ? kept_ : text_;
    return TextBetween(text + begin, text + end);
  }

  ReferenceTable& references_;
  InlinePass pass_;
  std::pmr::vector<InlineNode>& nodes_;
  const char* const kept_;
  FlatArray<InlineText, 32> texts_;
  uint32_t next_text_ = 0;

  // The text that nodes are being made for.
  char* text_ = nullptr;
  bool has_line_breaks_ = false;
  uint32_t plain_begin_ = 0;         // Start of what has no node yet.
  FlatArray<InlineNodeId, 64> ids_;  // Nodes that have no parent yet.
  FlatArray<Parent, 16> parents_;    // Innermost last.
  TextBuffer scratch_;
};

// Turns the block tape into a document.
class DocumentBuilder {
 public:
  explicit DocumentBuilder(BlockPass* blocks)
      : blocks_(*blocks), inlines_(&blocks->references(), &doc_.inline_nodes) {}

  Document Build() {
    KeepText();
    KeepReferences();
    ReserveBlocks();
    doc_.inline_nodes.reserve(inlines_.MarkTexts());
    for (const Block& block : blocks_.blocks()) AddBlock(block);
    return std::move(doc_);
  }

 private:
  // An open container.
  struct Parent {
    BlockNode* node;       // The block quote or list.
    uint32_t first_child;  // Index into ids_.
  };

  static bool HasInlines(const Block& block) {
    return block.kind == BlockKind::kParagraph ||
           block.kind == BlockKind::kHeading;
  }

  // Copies the source, because the document must not depend on it. Text that is
  // in several pieces is put together behind the copy.
  void KeepText() {
    size_t size = 1 + size_t{blocks_.source_size()} + kPadding;
    for (const Block& block : blocks_.blocks()) {
      if (block.count < 2 || !HasInlines(block)) continue;
      for (uint32_t i = 0; i < block.count; ++i) {
        size += SpanText(block.first_span + i).size();
      }
    }
    const auto text = std::make_shared<std::pmr::string>();
    text->reserve(size);  // From here on the text does not move.
    text->push_back(' ');
    text->append(blocks_.source(), blocks_.source_size());
    for (const Block& block : blocks_.blocks()) {
      if (!HasInlines(block)) continue;
      size_t begin = 1 + size_t{blocks_.spans()[block.first_span].begin};
      size_t end = begin + SpanText(block.first_span).size();
      if (block.count > 1) {
        begin = text->size();
        for (uint32_t i = 0; i < block.count; ++i) {
          text->append(SpanText(block.first_span + i));
        }
        end = text->size();
      }
      inlines_.AddText(text->data() + begin, static_cast<uint32_t>(end - begin),
                       block.number);
    }
    text->append(kPadding, ' ');
    doc_.text = text;
  }

  void KeepReferences() {
    const ReferenceTable& references = blocks_.references();
    doc_.link_references.reserve(references.size());
    for (uint32_t i = 0; i < references.size(); ++i) {
      doc_.link_references.emplace(
          std::pmr::string(references.label(i)),
          std::make_pair(std::pmr::string(references.destination(i)),
                         std::pmr::string(references.title(i))));
    }
  }

  // Allocates exactly as many block nodes as are needed. They will not move, so
  // Parent can refer to them.
  void ReserveBlocks() {
    size_t outermost = 0;
    size_t nested = 0;
    size_t depth = 0;
    for (const Block& block : blocks_.blocks()) {
      if (IsClose(block.kind)) {
        --depth;
        continue;
      }
      if (block.kind != BlockKind::kItemOpen) {
        ++(depth == 0 ? outermost : nested);
      }
      if (IsOpen(block.kind)) ++depth;
    }
    doc_.children.reserve(outermost);
    doc_.block_nodes.reserve(nested);
  }

  void AddBlock(const Block& block) {
    switch (block.kind) {
      case BlockKind::kParagraph:
        Add<Paragraph>().children = inlines_.BuildNext();
        break;
      case BlockKind::kHeading: {
        Heading& heading = Add<Heading>();
        heading.level = block.level;
        heading.children = inlines_.BuildNext();
        break;
      }
      case BlockKind::kThematicBreak:
        Add<ThematicBreak>();
        break;
      case BlockKind::kIndentedCode:
        AppendPieces(block, 0, &Add<CodeBlock>().content);
        break;
      case BlockKind::kFencedCode: {
        CodeBlock& code = Add<CodeBlock>();
        code.is_fenced = true;
        scratch_.Clear();
        AppendUnescaped(SpanText(block.first_span), &scratch_);
        code.info_string = ViewOf(scratch_);
        AppendPieces(block, 1, &code.content);
        break;
      }
      case BlockKind::kHtml: {
        HtmlBlock& html = Add<HtmlBlock>();
        html.block_type = block.level;
        AppendPieces(block, 0, &html.content);
        break;
      }
      case BlockKind::kQuoteOpen:
        Add<BlockQuote>();
        parents_.Push({added_, ids_.size()});
        break;
      case BlockKind::kQuoteClose: {
        BlockQuote& quote = *std::get_if<BlockQuote>(parents_.back().node);
        quote.children = TakeChildren();
        break;
      }
      case BlockKind::kListOpen: {
        List& list = Add<List>();
        list.items.reserve(block.count);
        list.is_ordered = IsOrdered(block);
        list.is_tight = block.tight;
        if (list.is_ordered) {
          list.start = static_cast<int>(block.number);
          list.delimiter = block.marker;
        } else {
          list.bullet_char = block.marker;
        }
        parents_.Push({added_, ids_.size()});
        break;
      }
      case BlockKind::kListClose:
        parents_.Pop();
        break;
      case BlockKind::kItemOpen:
        parents_.Push({parents_.back().node, ids_.size()});
        break;
      case BlockKind::kItemClose: {
        List& list = *std::get_if<List>(parents_.back().node);
        ListItem& item = list.items.emplace_back();
        item.is_tight = list.is_tight;
        item.children = TakeChildren();
        break;
      }
    }
  }

  // Adds a node to the innermost container, or to the document.
  template <typename Node>
  Node& Add() {
    if (!parents_.empty()) {
      ids_.Push(static_cast<BlockNodeId>(doc_.block_nodes.size()));
    }
    auto& nodes = parents_.empty() ? doc_.children : doc_.block_nodes;
    added_ = &nodes.emplace_back(std::in_place_type<Node>);
    return *std::get_if<Node>(added_);
  }

  // Closes the innermost container and returns its children.
  std::pmr::vector<BlockNodeId> TakeChildren() {
    const uint32_t first = parents_.back().first_child;
    parents_.Pop();
    std::pmr::vector<BlockNodeId> children(ids_.begin() + first, ids_.end());
    ids_.Truncate(first);
    return children;
  }

  void AppendPieces(const Block& block, uint32_t skip, std::pmr::string* out) {
    size_t size = 0;
    ForEachPiece(blocks_, block, skip,
                 [&size](std::string_view text) { size += text.size(); });
    out->reserve(size);
    ForEachPiece(blocks_, block, skip,
                 [out](std::string_view text) { out->append(text); });
  }

  std::string_view SpanText(uint32_t i) const {
    const Span span = blocks_.spans()[i];
    return {blocks_.source() + span.begin, span.end - span.begin};
  }

  BlockPass& blocks_;
  Document doc_;
  InlineBuilder inlines_;
  BlockNode* added_ = nullptr;      // The node that Add() returned last.
  FlatArray<BlockNodeId, 64> ids_;  // Nodes that have no parent yet.
  FlatArray<Parent, 32> parents_;   // Open containers, innermost last.
  TextBuffer scratch_;
};

// =============================================================================
// Document Traversal
// =============================================================================

// Shows the nodes of a document to a visitor, in order. Calls Enter() for each
// node. If the node can have children, Enter() returns whether to go on with
// them; if so, Leave() is called after the last one.
//
// The stack is explicit: how deep a document is must only depend on the memory.
template <typename Visitor>
class DocumentWalker {
 public:
  DocumentWalker(const Document& doc, Visitor* visitor)
      : doc_(doc), visitor_(*visitor) {}

  void Walk() {
    for (const BlockNode& block : doc_.children) {
      EnterBlock(block);
      while (!containers_.empty()) {
        const void* const node = containers_.back().node;
        switch (containers_.back().type) {
          case NodeType::kBlockQuote:
            Continue(*static_cast<const BlockQuote*>(node));
            break;
          case NodeType::kList:
            Continue(*static_cast<const List*>(node));
            break;
          default:
            Continue(*static_cast<const ListItem*>(node));
            break;
        }
      }
    }
  }

 private:
  struct Container {
    const void* node;
    NodeType type;
    uint32_t next;  // Index of the next child.
  };

  struct InlineParent {
    const InlineNode* node;  // Null for the block.
    const InlineNodeId* next;
    const InlineNodeId* end;
  };

  void EnterBlock(const BlockNode& block) {
    std::visit([this](const auto& node) { this->Enter(node); }, block);
  }

  template <typename Node>
  void Enter(const Node& node) {
    if constexpr (Node::kType == NodeType::kBlockQuote ||
                  Node::kType == NodeType::kList ||
                  Node::kType == NodeType::kListItem) {
      if (visitor_.Enter(node)) containers_.Push({&node, Node::kType, 0});
    } else if constexpr (Node::kType == NodeType::kParagraph ||
                         Node::kType == NodeType::kHeading) {
      if (!visitor_.Enter(node)) return;
      WalkInlines(node.children);
      visitor_.Leave(node);
    } else {
      visitor_.Enter(node);
    }
  }

  // Goes on with the next child of a container, or leaves it.
  template <typename Node>
  void Continue(const Node& node) {
    const uint32_t next = containers_.back().next++;
    if constexpr (Node::kType == NodeType::kList) {
      if (next < node.items.size()) return Enter(node.items[next]);
    } else {
      if (next < node.children.size()) {
        return EnterBlock(doc_.block_nodes[node.children[next]]);
      }
    }
    visitor_.Leave(node);
    containers_.Pop();
  }

  void WalkInlines(const std::pmr::vector<InlineNodeId>& ids) {
    InlineParent parent = {nullptr, ids.data(), ids.data() + ids.size()};
    while (true) {
      if (parent.next == parent.end) {
        if (parent.node == nullptr) return;
        std::visit(
            [this](const auto& node) {
              if constexpr (requires { node.children; }) visitor_.Leave(node);
            },
            *parent.node);
        parent = inline_parents_.back();
        inline_parents_.Pop();
        continue;
      }
      const InlineNode& child = doc_.inline_nodes[*parent.next++];
      std::visit(
          [this, &child, &parent](const auto& node) {
            if constexpr (requires { node.children; }) {
              if (!visitor_.Enter(node)) return;
              inline_parents_.Push(parent);
              const InlineNodeId* const children = node.children.data();
              parent = {&child, children, children + node.children.size()};
            } else {
              visitor_.Enter(node);
            }
          },
          child);
    }
  }

  const Document& doc_;
  Visitor& visitor_;
  FlatArray<Container, 32> containers_;
  FlatArray<InlineParent, 32> inline_parents_;
};

// Renders the nodes of a document as HTML.
class HtmlVisitor {
 public:
  explicit HtmlVisitor(HtmlWriter* html) : html_(*html) {}

  bool Enter(const Paragraph&) {
    if (IsIn(Context::kTightItem)) return true;
    html_.StartLine();
    html_.Put("<p>");
    return true;
  }
  void Leave(const Paragraph&) {
    if (!IsIn(Context::kTightItem)) html_.Put("</p>\n");
  }

  bool Enter(const Heading& node) {
    if (node.level < 1 || node.level > 6) return false;
    AppendHeadingStart(node.level, &html_);
    return true;
  }
  void Leave(const Heading& node) { AppendHeadingEnd(node.level, &html_); }

  void Enter(const ThematicBreak&) {
    html_.StartLine();
    html_.Put("<hr />\n");
  }

  void Enter(const CodeBlock& node) {
    AppendCodeBlockStart(node.info_string, &html_);
    html_.AppendEscaped(node.content);
    html_.Put("</code></pre>\n");
  }

  void Enter(const HtmlBlock& node) {
    html_.StartLine();
    html_.Append(node.content);
    html_.StartLine();
  }

  bool Enter(const BlockQuote&) {
    html_.StartLine();
    html_.Put("<blockquote>\n");
    context_.Push(Context::kQuote);
    return true;
  }
  void Leave(const BlockQuote&) {
    html_.StartLine();
    html_.Put("</blockquote>\n");
    context_.Pop();
  }

  bool Enter(const List& node) {
    AppendListStart(node.is_ordered, node.start, &html_);
    context_.Push(node.is_tight ? Context::kTightList : Context::kLooseList);
    return true;
  }
  void Leave(const List& node) {
    AppendListEnd(node.is_ordered, &html_);
    context_.Pop();
  }

  // Items that are not in a list are ignored.
  bool Enter(const ListItem&) {
    const bool is_tight = IsIn(Context::kTightList);
    if (!is_tight && !IsIn(Context::kLooseList)) return false;
    html_.Put("<li>");
    context_.Push(is_tight ? Context::kTightItem : Context::kLooseItem);
    return true;
  }
  void Leave(const ListItem&) {
    html_.Put("</li>\n");
    context_.Pop();
  }

  void Enter(const Text& node) { html_.AppendEscaped(node.content); }
  void Enter(const SoftBreak&) { html_.Put('\n'); }
  void Enter(const HardBreak&) { html_.Put("<br />\n"); }
  void Enter(const Code& node) {
    html_.Put("<code>");
    html_.AppendEscaped(node.content);
    html_.Put("</code>");
  }

  bool Enter(const Emphasis&) {
    html_.Put("<em>");
    return true;
  }
  void Leave(const Emphasis&) { html_.Put("</em>"); }

  bool Enter(const Strong&) {
    html_.Put("<strong>");
    return true;
  }
  void Leave(const Strong&) { html_.Put("</strong>"); }

  bool Enter(const Link& node) {
    html_.Put("<a href=\"");
    html_.AppendEscaped(node.destination);
    html_.Put('"');
    AppendTitle(node.title, &html_);
    html_.Put('>');
    return true;
  }
  void Leave(const Link&) { html_.Put("</a>"); }

  void Enter(const Image& node) {
    html_.Put("<img src=\"");
    html_.AppendEscaped(node.destination);
    html_.Put("\" alt=\"");
    html_.AppendEscaped(node.alt_text);
    html_.Put('"');
    AppendTitle(node.title, &html_);
    html_.Put(" />");
  }

  void Enter(const HtmlInline& node) { html_.Append(node.content); }

 private:
  enum class Context : uint8_t {
    kQuote,
    kTightList,
    kLooseList,
    kTightItem,
    kLooseItem,
  };

  bool IsIn(Context context) const {
    return !context_.empty() && context_.back() == context;
  }

  HtmlWriter& html_;
  FlatArray<Context, 32> context_;  // Open containers, innermost last.
};

// Prints one line for each node of a document.
class DebugVisitor {
 public:
  DebugVisitor(int depth, std::pmr::string* out) : depth_(depth), out_(*out) {}

  bool Enter(const Document&) { return Open("Document"); }
  bool Enter(const Paragraph&) { return Open("Paragraph"); }
  bool Enter(const Heading& node) {
    return Open("Heading (level ", std::to_string(node.level), ")");
  }
  void Enter(const ThematicBreak&) { Print("ThematicBreak"); }
  void Enter(const CodeBlock& node) {
    if (node.info_string.empty()) return Print("CodeBlock");
    Print("CodeBlock (", node.info_string, ")");
  }
  void Enter(const HtmlBlock& node) {
    Print("HtmlBlock (type ", std::to_string(node.block_type), ")");
  }
  bool Enter(const BlockQuote&) { return Open("BlockQuote"); }
  bool Enter(const List& node) {
    return Open("List (", node.is_ordered ? "ordered" : "unordered",
                node.is_tight ? ", tight)" : ", loose)");
  }
  bool Enter(const ListItem&) { return Open("ListItem"); }
  void Enter(const Text& node) { Print("Text: \"", node.content, "\""); }
  void Enter(const SoftBreak&) { Print("SoftBreak"); }
  void Enter(const HardBreak&) { Print("HardBreak"); }
  void Enter(const Code& node) { Print("Code: \"", node.content, "\""); }
  bool Enter(const Emphasis&) { return Open("Emphasis"); }
  bool Enter(const Strong&) { return Open("Strong"); }
  bool Enter(const Link& node) { return Open("Link: ", node.destination); }
  void Enter(const Image& node) { Print("Image: ", node.destination); }
  void Enter(const HtmlInline& node) { Print("HtmlInline: ", node.content); }

  template <typename Node>
  void Leave(const Node&) {
    --depth_;
  }

 private:
  template <typename... Parts>
  void Print(const Parts&... parts) {
    out_.append(depth_ > 0 ? 2 * static_cast<size_t>(depth_) : 0, ' ');
    (out_.append(std::string_view(parts)), ...);
    out_.push_back('\n');
  }

  template <typename... Parts>
  bool Open(const Parts&... parts) {
    Print(parts...);
    ++depth_;
    return true;
  }

  int depth_;
  std::pmr::string& out_;
};

// =============================================================================
// Data Tables
// =============================================================================

// The HTML5 named character references: "name=code point[+code point],".
inline constexpr int kEntityCount = 2125;
inline constexpr char kEntityText[] =
    "AElig=C6,AMP=26,Aacute=C1,Abreve=102,Acirc=C2,Acy=410,Afr=1D504,Agrave=C0,"
    "Alpha=391,Amacr=100,And=2A53,Aogon=104,Aopf=1D538,ApplyFunction=2061,"
    "Aring=C5,Ascr=1D49C,Assign=2254,Atilde=C3,Auml=C4,Backslash=2216,"
    "Barv=2AE7,Barwed=2306,Bcy=411,Because=2235,Bernoullis=212C,Beta=392,"
    "Bfr=1D505,Bopf=1D539,Breve=2D8,Bscr=212C,Bumpeq=224E,CHcy=427,COPY=A9,"
    "Cacute=106,Cap=22D2,CapitalDifferentialD=2145,Cayleys=212D,Ccaron=10C,"
    "Ccedil=C7,Ccirc=108,Cconint=2230,Cdot=10A,Cedilla=B8,CenterDot=B7,"
    "Cfr=212D,Chi=3A7,CircleDot=2299,CircleMinus=2296,CirclePlus=2295,"
    "CircleTimes=2297,ClockwiseContourIntegral=2232,CloseCurlyDoubleQuote=201D,"
    "CloseCurlyQuote=2019,Colon=2237,Colone=2A74,Congruent=2261,Conint=222F,"
    "ContourIntegral=222E,Copf=2102,Coproduct=2210,"
    "CounterClockwiseContourIntegral=2233,Cross=2A2F,Cscr=1D49E,Cup=22D3,"
    "CupCap=224D,DD=2145,DDotrahd=2911,DJcy=402,DScy=405,DZcy=40F,Dagger=2021,"
    "Darr=21A1,Dashv=2AE4,Dcaron=10E,Dcy=414,Del=2207,Delta=394,Dfr=1D507,"
    "DiacriticalAcute=B4,DiacriticalDot=2D9,DiacriticalDoubleAcute=2DD,"
    "DiacriticalGrave=60,DiacriticalTilde=2DC,Diamond=22C4,DifferentialD=2146,"
    "Dopf=1D53B,Dot=A8,DotDot=20DC,DotEqual=2250,DoubleContourIntegral=222F,"
    "DoubleDot=A8,DoubleDownArrow=21D3,DoubleLeftArrow=21D0,"
    "DoubleLeftRightArrow=21D4,DoubleLeftTee=2AE4,DoubleLongLeftArrow=27F8,"
    "DoubleLongLeftRightArrow=27FA,DoubleLongRightArrow=27F9,"
    "DoubleRightArrow=21D2,DoubleRightTee=22A8,DoubleUpArrow=21D1,"
    "DoubleUpDownArrow=21D5,DoubleVerticalBar=2225,DownArrow=2193,"
    "DownArrowBar=2913,DownArrowUpArrow=21F5,DownBreve=311,"
    "DownLeftRightVector=2950,DownLeftTeeVector=295E,DownLeftVector=21BD,"
    "DownLeftVectorBar=2956,DownRightTeeVector=295F,DownRightVector=21C1,"
    "DownRightVectorBar=2957,DownTee=22A4,DownTeeArrow=21A7,Downarrow=21D3,"
    "Dscr=1D49F,Dstrok=110,ENG=14A,ETH=D0,Eacute=C9,Ecaron=11A,Ecirc=CA,"
    "Ecy=42D,Edot=116,Efr=1D508,Egrave=C8,Element=2208,Emacr=112,"
    "EmptySmallSquare=25FB,EmptyVerySmallSquare=25AB,Eogon=118,Eopf=1D53C,"
    "Epsilon=395,Equal=2A75,EqualTilde=2242,Equilibrium=21CC,Escr=2130,"
    "Esim=2A73,Eta=397,Euml=CB,Exists=2203,ExponentialE=2147,Fcy=424,Ffr=1D509,"
    "FilledSmallSquare=25FC,FilledVerySmallSquare=25AA,Fopf=1D53D,ForAll=2200,"
    "Fouriertrf=2131,Fscr=2131,GJcy=403,GT=3E,Gamma=393,Gammad=3DC,Gbreve=11E,"
    "Gcedil=122,Gcirc=11C,Gcy=413,Gdot=120,Gfr=1D50A,Gg=22D9,Gopf=1D53E,"
    "GreaterEqual=2265,GreaterEqualLess=22DB,GreaterFullEqual=2267,"
    "GreaterGreater=2AA2,GreaterLess=2277,GreaterSlantEqual=2A7E,"
    "GreaterTilde=2273,Gscr=1D4A2,Gt=226B,HARDcy=42A,Hacek=2C7,Hat=5E,"
    "Hcirc=124,Hfr=210C,HilbertSpace=210B,Hopf=210D,HorizontalLine=2500,"
    "Hscr=210B,Hstrok=126,HumpDownHump=224E,HumpEqual=224F,IEcy=415,IJlig=132,"
    "IOcy=401,Iacute=CD,Icirc=CE,Icy=418,Idot=130,Ifr=2111,Igrave=CC,Im=2111,"
    "Imacr=12A,ImaginaryI=2148,Implies=21D2,Int=222C,Integral=222B,"
    "Intersection=22C2,InvisibleComma=2063,InvisibleTimes=2062,Iogon=12E,"
    "Iopf=1D540,Iota=399,Iscr=2110,Itilde=128,Iukcy=406,Iuml=CF,Jcirc=134,"
    "Jcy=419,Jfr=1D50D,Jopf=1D541,Jscr=1D4A5,Jsercy=408,Jukcy=404,KHcy=425,"
    "KJcy=40C,Kappa=39A,Kcedil=136,Kcy=41A,Kfr=1D50E,Kopf=1D542,Kscr=1D4A6,"
    "LJcy=409,LT=3C,Lacute=139,Lambda=39B,Lang=27EA,Laplacetrf=2112,Larr=219E,"
    "Lcaron=13D,Lcedil=13B,Lcy=41B,LeftAngleBracket=27E8,LeftArrow=2190,"
    "LeftArrowBar=21E4,LeftArrowRightArrow=21C6,LeftCeiling=2308,"
    "LeftDoubleBracket=27E6,LeftDownTeeVector=2961,LeftDownVector=21C3,"
    "LeftDownVectorBar=2959,LeftFloor=230A,LeftRightArrow=2194,"
    "LeftRightVector=294E,LeftTee=22A3,LeftTeeArrow=21A4,LeftTeeVector=295A,"
    "LeftTriangle=22B2,LeftTriangleBar=29CF,LeftTriangleEqual=22B4,"
    "LeftUpDownVector=2951,LeftUpTeeVector=2960,LeftUpVector=21BF,"
    "LeftUpVectorBar=2958,LeftVector=21BC,LeftVectorBar=2952,Leftarrow=21D0,"
    "Leftrightarrow=21D4,LessEqualGreater=22DA,LessFullEqual=2266,"
    "LessGreater=2276,LessLess=2AA1,LessSlantEqual=2A7D,LessTilde=2272,"
    "Lfr=1D50F,Ll=22D8,Lleftarrow=21DA,Lmidot=13F,LongLeftArrow=27F5,"
    "LongLeftRightArrow=27F7,LongRightArrow=27F6,Longleftarrow=27F8,"
    "Longleftrightarrow=27FA,Longrightarrow=27F9,Lopf=1D543,"
    "LowerLeftArrow=2199,LowerRightArrow=2198,Lscr=2112,Lsh=21B0,Lstrok=141,"
    "Lt=226A,Map=2905,Mcy=41C,MediumSpace=205F,Mellintrf=2133,Mfr=1D510,"
    "MinusPlus=2213,Mopf=1D544,Mscr=2133,Mu=39C,NJcy=40A,Nacute=143,Ncaron=147,"
    "Ncedil=145,Ncy=41D,NegativeMediumSpace=200B,NegativeThickSpace=200B,"
    "NegativeThinSpace=200B,NegativeVeryThinSpace=200B,"
    "NestedGreaterGreater=226B,NestedLessLess=226A,NewLine=A,Nfr=1D511,"
    "NoBreak=2060,NonBreakingSpace=A0,Nopf=2115,Not=2AEC,NotCongruent=2262,"
    "NotCupCap=226D,NotDoubleVerticalBar=2226,NotElement=2209,NotEqual=2260,"
    "NotEqualTilde=2242+338,NotExists=2204,NotGreater=226F,"
    "NotGreaterEqual=2271,NotGreaterFullEqual=2267+338,"
    "NotGreaterGreater=226B+338,NotGreaterLess=2279,"
    "NotGreaterSlantEqual=2A7E+338,NotGreaterTilde=2275,"
    "NotHumpDownHump=224E+338,NotHumpEqual=224F+338,NotLeftTriangle=22EA,"
    "NotLeftTriangleBar=29CF+338,NotLeftTriangleEqual=22EC,NotLess=226E,"
    "NotLessEqual=2270,NotLessGreater=2278,NotLessLess=226A+338,"
    "NotLessSlantEqual=2A7D+338,NotLessTilde=2274,"
    "NotNestedGreaterGreater=2AA2+338,NotNestedLessLess=2AA1+338,"
    "NotPrecedes=2280,NotPrecedesEqual=2AAF+338,NotPrecedesSlantEqual=22E0,"
    "NotReverseElement=220C,NotRightTriangle=22EB,NotRightTriangleBar=29D0+338,"
    "NotRightTriangleEqual=22ED,NotSquareSubset=228F+338,"
    "NotSquareSubsetEqual=22E2,NotSquareSuperset=2290+338,"
    "NotSquareSupersetEqual=22E3,NotSubset=2282+20D2,NotSubsetEqual=2288,"
    "NotSucceeds=2281,NotSucceedsEqual=2AB0+338,NotSucceedsSlantEqual=22E1,"
    "NotSucceedsTilde=227F+338,NotSuperset=2283+20D2,NotSupersetEqual=2289,"
    "NotTilde=2241,NotTildeEqual=2244,NotTildeFullEqual=2247,"
    "NotTildeTilde=2249,NotVerticalBar=2224,Nscr=1D4A9,Ntilde=D1,Nu=39D,"
    "OElig=152,Oacute=D3,Ocirc=D4,Ocy=41E,Odblac=150,Ofr=1D512,Ograve=D2,"
    "Omacr=14C,Omega=3A9,Omicron=39F,Oopf=1D546,OpenCurlyDoubleQuote=201C,"
    "OpenCurlyQuote=2018,Or=2A54,Oscr=1D4AA,Oslash=D8,Otilde=D5,Otimes=2A37,"
    "Ouml=D6,OverBar=203E,OverBrace=23DE,OverBracket=23B4,OverParenthesis=23DC,"
    "PartialD=2202,Pcy=41F,Pfr=1D513,Phi=3A6,Pi=3A0,PlusMinus=B1,"
    "Poincareplane=210C,Popf=2119,Pr=2ABB,Precedes=227A,PrecedesEqual=2AAF,"
    "PrecedesSlantEqual=227C,PrecedesTilde=227E,Prime=2033,Product=220F,"
    "Proportion=2237,Proportional=221D,Pscr=1D4AB,Psi=3A8,QUOT=22,Qfr=1D514,"
    "Qopf=211A,Qscr=1D4AC,RBarr=2910,REG=AE,Racute=154,Rang=27EB,Rarr=21A0,"
    "Rarrtl=2916,Rcaron=158,Rcedil=156,Rcy=420,Re=211C,ReverseElement=220B,"
    "ReverseEquilibrium=21CB,ReverseUpEquilibrium=296F,Rfr=211C,Rho=3A1,"
    "RightAngleBracket=27E9,RightArrow=2192,RightArrowBar=21E5,"
    "RightArrowLeftArrow=21C4,RightCeiling=2309,RightDoubleBracket=27E7,"
    "RightDownTeeVector=295D,RightDownVector=21C2,RightDownVectorBar=2955,"
    "RightFloor=230B,RightTee=22A2,RightTeeArrow=21A6,RightTeeVector=295B,"
    "RightTriangle=22B3,RightTriangleBar=29D0,RightTriangleEqual=22B5,"
    "RightUpDownVector=294F,RightUpTeeVector=295C,RightUpVector=21BE,"
    "RightUpVectorBar=2954,RightVector=21C0,RightVectorBar=2953,"
    "Rightarrow=21D2,Ropf=211D,RoundImplies=2970,Rrightarrow=21DB,Rscr=211B,"
    "Rsh=21B1,RuleDelayed=29F4,SHCHcy=429,SHcy=428,SOFTcy=42C,Sacute=15A,"
    "Sc=2ABC,Scaron=160,Scedil=15E,Scirc=15C,Scy=421,Sfr=1D516,"
    "ShortDownArrow=2193,ShortLeftArrow=2190,ShortRightArrow=2192,"
    "ShortUpArrow=2191,Sigma=3A3,SmallCircle=2218,Sopf=1D54A,Sqrt=221A,"
    "Square=25A1,SquareIntersection=2293,SquareSubset=228F,"
    "SquareSubsetEqual=2291,SquareSuperset=2290,SquareSupersetEqual=2292,"
    "SquareUnion=2294,Sscr=1D4AE,Star=22C6,Sub=22D0,Subset=22D0,"
    "SubsetEqual=2286,Succeeds=227B,SucceedsEqual=2AB0,SucceedsSlantEqual=227D,"
    "SucceedsTilde=227F,SuchThat=220B,Sum=2211,Sup=22D1,Superset=2283,"
    "SupersetEqual=2287,Supset=22D1,THORN=DE,TRADE=2122,TSHcy=40B,TScy=426,"
    "Tab=9,Tau=3A4,Tcaron=164,Tcedil=162,Tcy=422,Tfr=1D517,Therefore=2234,"
    "Theta=398,ThickSpace=205F+200A,ThinSpace=2009,Tilde=223C,TildeEqual=2243,"
    "TildeFullEqual=2245,TildeTilde=2248,Topf=1D54B,TripleDot=20DB,Tscr=1D4AF,"
    "Tstrok=166,Uacute=DA,Uarr=219F,Uarrocir=2949,Ubrcy=40E,Ubreve=16C,"
    "Ucirc=DB,Ucy=423,Udblac=170,Ufr=1D518,Ugrave=D9,Umacr=16A,UnderBar=5F,"
    "UnderBrace=23DF,UnderBracket=23B5,UnderParenthesis=23DD,Union=22C3,"
    "UnionPlus=228E,Uogon=172,Uopf=1D54C,UpArrow=2191,UpArrowBar=2912,"
    "UpArrowDownArrow=21C5,UpDownArrow=2195,UpEquilibrium=296E,UpTee=22A5,"
    "UpTeeArrow=21A5,Uparrow=21D1,Updownarrow=21D5,UpperLeftArrow=2196,"
    "UpperRightArrow=2197,Upsi=3D2,Upsilon=3A5,Uring=16E,Uscr=1D4B0,Utilde=168,"
    "Uuml=DC,VDash=22AB,Vbar=2AEB,Vcy=412,Vdash=22A9,Vdashl=2AE6,Vee=22C1,"
    "Verbar=2016,Vert=2016,VerticalBar=2223,VerticalLine=7C,"
    "VerticalSeparator=2758,VerticalTilde=2240,VeryThinSpace=200A,Vfr=1D519,"
    "Vopf=1D54D,Vscr=1D4B1,Vvdash=22AA,Wcirc=174,Wedge=22C0,Wfr=1D51A,"
    "Wopf=1D54E,Wscr=1D4B2,Xfr=1D51B,Xi=39E,Xopf=1D54F,Xscr=1D4B3,YAcy=42F,"
    "YIcy=407,YUcy=42E,Yacute=DD,Ycirc=176,Ycy=42B,Yfr=1D51C,Yopf=1D550,"
    "Yscr=1D4B4,Yuml=178,ZHcy=416,Zacute=179,Zcaron=17D,Zcy=417,Zdot=17B,"
    "ZeroWidthSpace=200B,Zeta=396,Zfr=2128,Zopf=2124,Zscr=1D4B5,aacute=E1,"
    "abreve=103,ac=223E,acE=223E+333,acd=223F,acirc=E2,acute=B4,acy=430,"
    "aelig=E6,af=2061,afr=1D51E,agrave=E0,alefsym=2135,aleph=2135,alpha=3B1,"
    "amacr=101,amalg=2A3F,amp=26,and=2227,andand=2A55,andd=2A5C,andslope=2A58,"
    "andv=2A5A,ang=2220,ange=29A4,angle=2220,angmsd=2221,angmsdaa=29A8,"
    "angmsdab=29A9,angmsdac=29AA,angmsdad=29AB,angmsdae=29AC,angmsdaf=29AD,"
    "angmsdag=29AE,angmsdah=29AF,angrt=221F,angrtvb=22BE,angrtvbd=299D,"
    "angsph=2222,angst=C5,angzarr=237C,aogon=105,aopf=1D552,ap=2248,apE=2A70,"
    "apacir=2A6F,ape=224A,apid=224B,apos=27,approx=2248,approxeq=224A,aring=E5,"
    "ascr=1D4B6,ast=2A,asymp=2248,asympeq=224D,atilde=E3,auml=E4,awconint=2233,"
    "awint=2A11,bNot=2AED,backcong=224C,backepsilon=3F6,backprime=2035,"
    "backsim=223D,backsimeq=22CD,barvee=22BD,barwed=2305,barwedge=2305,"
    "bbrk=23B5,bbrktbrk=23B6,bcong=224C,bcy=431,bdquo=201E,becaus=2235,"
    "because=2235,bemptyv=29B0,bepsi=3F6,bernou=212C,beta=3B2,beth=2136,"
    "between=226C,bfr=1D51F,bigcap=22C2,bigcirc=25EF,bigcup=22C3,bigodot=2A00,"
    "bigoplus=2A01,bigotimes=2A02,bigsqcup=2A06,bigstar=2605,"
    "bigtriangledown=25BD,bigtriangleup=25B3,biguplus=2A04,bigvee=22C1,"
    "bigwedge=22C0,bkarow=290D,blacklozenge=29EB,blacksquare=25AA,"
    "blacktriangle=25B4,blacktriangledown=25BE,blacktriangleleft=25C2,"
    "blacktriangleright=25B8,blank=2423,blk12=2592,blk14=2591,blk34=2593,"
    "block=2588,bne=3D+20E5,bnequiv=2261+20E5,bnot=2310,bopf=1D553,bot=22A5,"
    "bottom=22A5,bowtie=22C8,boxDL=2557,boxDR=2554,boxDl=2556,boxDr=2553,"
    "boxH=2550,boxHD=2566,boxHU=2569,boxHd=2564,boxHu=2567,boxUL=255D,"
    "boxUR=255A,boxUl=255C,boxUr=2559,boxV=2551,boxVH=256C,boxVL=2563,"
    "boxVR=2560,boxVh=256B,boxVl=2562,boxVr=255F,boxbox=29C9,boxdL=2555,"
    "boxdR=2552,boxdl=2510,boxdr=250C,boxh=2500,boxhD=2565,boxhU=2568,"
    "boxhd=252C,boxhu=2534,boxminus=229F,boxplus=229E,boxtimes=22A0,boxuL=255B,"
    "boxuR=2558,boxul=2518,boxur=2514,boxv=2502,boxvH=256A,boxvL=2561,"
    "boxvR=255E,boxvh=253C,boxvl=2524,boxvr=251C,bprime=2035,breve=2D8,"
    "brvbar=A6,bscr=1D4B7,bsemi=204F,bsim=223D,bsime=22CD,bsol=5C,bsolb=29C5,"
    "bsolhsub=27C8,bull=2022,bullet=2022,bump=224E,bumpE=2AAE,bumpe=224F,"
    "bumpeq=224F,cacute=107,cap=2229,capand=2A44,capbrcup=2A49,capcap=2A4B,"
    "capcup=2A47,capdot=2A40,caps=2229+FE00,caret=2041,caron=2C7,ccaps=2A4D,"
    "ccaron=10D,ccedil=E7,ccirc=109,ccups=2A4C,ccupssm=2A50,cdot=10B,cedil=B8,"
    "cemptyv=29B2,cent=A2,centerdot=B7,cfr=1D520,chcy=447,check=2713,"
    "checkmark=2713,chi=3C7,cir=25CB,cirE=29C3,circ=2C6,circeq=2257,"
    "circlearrowleft=21BA,circlearrowright=21BB,circledR=AE,circledS=24C8,"
    "circledast=229B,circledcirc=229A,circleddash=229D,cire=2257,cirfnint=2A10,"
    "cirmid=2AEF,cirscir=29C2,clubs=2663,clubsuit=2663,colon=3A,colone=2254,"
    "coloneq=2254,comma=2C,commat=40,comp=2201,compfn=2218,complement=2201,"
    "complexes=2102,cong=2245,congdot=2A6D,conint=222E,copf=1D554,coprod=2210,"
    "copy=A9,copysr=2117,crarr=21B5,cross=2717,cscr=1D4B8,csub=2ACF,csube=2AD1,"
    "csup=2AD0,csupe=2AD2,ctdot=22EF,cudarrl=2938,cudarrr=2935,cuepr=22DE,"
    "cuesc=22DF,cularr=21B6,cularrp=293D,cup=222A,cupbrcap=2A48,cupcap=2A46,"
    "cupcup=2A4A,cupdot=228D,cupor=2A45,cups=222A+FE00,curarr=21B7,"
    "curarrm=293C,curlyeqprec=22DE,curlyeqsucc=22DF,curlyvee=22CE,"
    "curlywedge=22CF,curren=A4,curvearrowleft=21B6,curvearrowright=21B7,"
    "cuvee=22CE,cuwed=22CF,cwconint=2232,cwint=2231,cylcty=232D,dArr=21D3,"
    "dHar=2965,dagger=2020,daleth=2138,darr=2193,dash=2010,dashv=22A3,"
    "dbkarow=290F,dblac=2DD,dcaron=10F,dcy=434,dd=2146,ddagger=2021,ddarr=21CA,"
    "ddotseq=2A77,deg=B0,delta=3B4,demptyv=29B1,dfisht=297F,dfr=1D521,"
    "dharl=21C3,dharr=21C2,diam=22C4,diamond=22C4,diamondsuit=2666,diams=2666,"
    "die=A8,digamma=3DD,disin=22F2,div=F7,divide=F7,divideontimes=22C7,"
    "divonx=22C7,djcy=452,dlcorn=231E,dlcrop=230D,dollar=24,dopf=1D555,dot=2D9,"
    "doteq=2250,doteqdot=2251,dotminus=2238,dotplus=2214,dotsquare=22A1,"
    "doublebarwedge=2306,downarrow=2193,downdownarrows=21CA,"
    "downharpoonleft=21C3,downharpoonright=21C2,drbkarow=2910,drcorn=231F,"
    "drcrop=230C,dscr=1D4B9,dscy=455,dsol=29F6,dstrok=111,dtdot=22F1,dtri=25BF,"
    "dtrif=25BE,duarr=21F5,duhar=296F,dwangle=29A6,dzcy=45F,dzigrarr=27FF,"
    "eDDot=2A77,eDot=2251,eacute=E9,easter=2A6E,ecaron=11B,ecir=2256,ecirc=EA,"
    "ecolon=2255,ecy=44D,edot=117,ee=2147,efDot=2252,efr=1D522,eg=2A9A,"
    "egrave=E8,egs=2A96,egsdot=2A98,el=2A99,elinters=23E7,ell=2113,els=2A95,"
    "elsdot=2A97,emacr=113,empty=2205,emptyset=2205,emptyv=2205,emsp=2003,"
    "emsp13=2004,emsp14=2005,eng=14B,ensp=2002,eogon=119,eopf=1D556,epar=22D5,"
    "eparsl=29E3,eplus=2A71,epsi=3B5,epsilon=3B5,epsiv=3F5,eqcirc=2256,"
    "eqcolon=2255,eqsim=2242,eqslantgtr=2A96,eqslantless=2A95,equals=3D,"
    "equest=225F,equiv=2261,equivDD=2A78,eqvparsl=29E5,erDot=2253,erarr=2971,"
    "escr=212F,esdot=2250,esim=2242,eta=3B7,eth=F0,euml=EB,euro=20AC,excl=21,"
    "exist=2203,expectation=2130,exponentiale=2147,fallingdotseq=2252,fcy=444,"
    "female=2640,ffilig=FB03,fflig=FB00,ffllig=FB04,ffr=1D523,filig=FB01,"
    "fjlig=66+6A,flat=266D,fllig=FB02,fltns=25B1,fnof=192,fopf=1D557,"
    "forall=2200,fork=22D4,forkv=2AD9,fpartint=2A0D,frac12=BD,frac13=2153,"
    "frac14=BC,frac15=2155,frac16=2159,frac18=215B,frac23=2154,frac25=2156,"
    "frac34=BE,frac35=2157,frac38=215C,frac45=2158,frac56=215A,frac58=215D,"
    "frac78=215E,frasl=2044,frown=2322,fscr=1D4BB,gE=2267,gEl=2A8C,gacute=1F5,"
    "gamma=3B3,gammad=3DD,gap=2A86,gbreve=11F,gcirc=11D,gcy=433,gdot=121,"
    "ge=2265,gel=22DB,geq=2265,geqq=2267,geqslant=2A7E,ges=2A7E,gescc=2AA9,"
    "gesdot=2A80,gesdoto=2A82,gesdotol=2A84,gesl=22DB+FE00,gesles=2A94,"
    "gfr=1D524,gg=226B,ggg=22D9,gimel=2137,gjcy=453,gl=2277,glE=2A92,gla=2AA5,"
    "glj=2AA4,gnE=2269,gnap=2A8A,gnapprox=2A8A,gne=2A88,gneq=2A88,gneqq=2269,"
    "gnsim=22E7,gopf=1D558,grave=60,gscr=210A,gsim=2273,gsime=2A8E,gsiml=2A90,"
    "gt=3E,gtcc=2AA7,gtcir=2A7A,gtdot=22D7,gtlPar=2995,gtquest=2A7C,"
    "gtrapprox=2A86,gtrarr=2978,gtrdot=22D7,gtreqless=22DB,gtreqqless=2A8C,"
    "gtrless=2277,gtrsim=2273,gvertneqq=2269+FE00,gvnE=2269+FE00,hArr=21D4,"
    "hairsp=200A,half=BD,hamilt=210B,hardcy=44A,harr=2194,harrcir=2948,"
    "harrw=21AD,hbar=210F,hcirc=125,hearts=2665,heartsuit=2665,hellip=2026,"
    "hercon=22B9,hfr=1D525,hksearow=2925,hkswarow=2926,hoarr=21FF,homtht=223B,"
    "hookleftarrow=21A9,hookrightarrow=21AA,hopf=1D559,horbar=2015,hscr=1D4BD,"
    "hslash=210F,hstrok=127,hybull=2043,hyphen=2010,iacute=ED,ic=2063,icirc=EE,"
    "icy=438,iecy=435,iexcl=A1,iff=21D4,ifr=1D526,igrave=EC,ii=2148,"
    "iiiint=2A0C,iiint=222D,iinfin=29DC,iiota=2129,ijlig=133,imacr=12B,"
    "image=2111,imagline=2110,imagpart=2111,imath=131,imof=22B7,imped=1B5,"
    "in=2208,incare=2105,infin=221E,infintie=29DD,inodot=131,int=222B,"
    "intcal=22BA,integers=2124,intercal=22BA,intlarhk=2A17,intprod=2A3C,"
    "iocy=451,iogon=12F,iopf=1D55A,iota=3B9,iprod=2A3C,iquest=BF,iscr=1D4BE,"
    "isin=2208,isinE=22F9,isindot=22F5,isins=22F4,isinsv=22F3,isinv=2208,"
    "it=2062,itilde=129,iukcy=456,iuml=EF,jcirc=135,jcy=439,jfr=1D527,"
    "jmath=237,jopf=1D55B,jscr=1D4BF,jsercy=458,jukcy=454,kappa=3BA,kappav=3F0,"
    "kcedil=137,kcy=43A,kfr=1D528,kgreen=138,khcy=445,kjcy=45C,kopf=1D55C,"
    "kscr=1D4C0,lAarr=21DA,lArr=21D0,lAtail=291B,lBarr=290E,lE=2266,lEg=2A8B,"
    "lHar=2962,lacute=13A,laemptyv=29B4,lagran=2112,lambda=3BB,lang=27E8,"
    "langd=2991,langle=27E8,lap=2A85,laquo=AB,larr=2190,larrb=21E4,"
    "larrbfs=291F,larrfs=291D,larrhk=21A9,larrlp=21AB,larrpl=2939,larrsim=2973,"
    "larrtl=21A2,lat=2AAB,latail=2919,late=2AAD,lates=2AAD+FE00,lbarr=290C,"
    "lbbrk=2772,lbrace=7B,lbrack=5B,lbrke=298B,lbrksld=298F,lbrkslu=298D,"
    "lcaron=13E,lcedil=13C,lceil=2308,lcub=7B,lcy=43B,ldca=2936,ldquo=201C,"
    "ldquor=201E,ldrdhar=2967,ldrushar=294B,ldsh=21B2,le=2264,leftarrow=2190,"
    "leftarrowtail=21A2,leftharpoondown=21BD,leftharpoonup=21BC,"
    "leftleftarrows=21C7,leftrightarrow=2194,leftrightarrows=21C6,"
    "leftrightharpoons=21CB,leftrightsquigarrow=21AD,leftthreetimes=22CB,"
    "leg=22DA,leq=2264,leqq=2266,leqslant=2A7D,les=2A7D,lescc=2AA8,lesdot=2A7F,"
    "lesdoto=2A81,lesdotor=2A83,lesg=22DA+FE00,lesges=2A93,lessapprox=2A85,"
    "lessdot=22D6,lesseqgtr=22DA,lesseqqgtr=2A8B,lessgtr=2276,lesssim=2272,"
    "lfisht=297C,lfloor=230A,lfr=1D529,lg=2276,lgE=2A91,lhard=21BD,lharu=21BC,"
    "lharul=296A,lhblk=2584,ljcy=459,ll=226A,llarr=21C7,llcorner=231E,"
    "llhard=296B,lltri=25FA,lmidot=140,lmoust=23B0,lmoustache=23B0,lnE=2268,"
    "lnap=2A89,lnapprox=2A89,lne=2A87,lneq=2A87,lneqq=2268,lnsim=22E6,"
    "loang=27EC,loarr=21FD,lobrk=27E6,longleftarrow=27F5,"
    "longleftrightarrow=27F7,longmapsto=27FC,longrightarrow=27F6,"
    "looparrowleft=21AB,looparrowright=21AC,lopar=2985,lopf=1D55D,loplus=2A2D,"
    "lotimes=2A34,lowast=2217,lowbar=5F,loz=25CA,lozenge=25CA,lozf=29EB,"
    "lpar=28,lparlt=2993,lrarr=21C6,lrcorner=231F,lrhar=21CB,lrhard=296D,"
    "lrm=200E,lrtri=22BF,lsaquo=2039,lscr=1D4C1,lsh=21B0,lsim=2272,lsime=2A8D,"
    "lsimg=2A8F,lsqb=5B,lsquo=2018,lsquor=201A,lstrok=142,lt=3C,ltcc=2AA6,"
    "ltcir=2A79,ltdot=22D6,lthree=22CB,ltimes=22C9,ltlarr=2976,ltquest=2A7B,"
    "ltrPar=2996,ltri=25C3,ltrie=22B4,ltrif=25C2,lurdshar=294A,luruhar=2966,"
    "lvertneqq=2268+FE00,lvnE=2268+FE00,mDDot=223A,macr=AF,male=2642,malt=2720,"
    "maltese=2720,map=21A6,mapsto=21A6,mapstodown=21A7,mapstoleft=21A4,"
    "mapstoup=21A5,marker=25AE,mcomma=2A29,mcy=43C,mdash=2014,"
    "measuredangle=2221,mfr=1D52A,mho=2127,micro=B5,mid=2223,midast=2A,"
    "midcir=2AF0,middot=B7,minus=2212,minusb=229F,minusd=2238,minusdu=2A2A,"
    "mlcp=2ADB,mldr=2026,mnplus=2213,models=22A7,mopf=1D55E,mp=2213,mscr=1D4C2,"
    "mstpos=223E,mu=3BC,multimap=22B8,mumap=22B8,nGg=22D9+338,nGt=226B+20D2,"
    "nGtv=226B+338,nLeftarrow=21CD,nLeftrightarrow=21CE,nLl=22D8+338,"
    "nLt=226A+20D2,nLtv=226A+338,nRightarrow=21CF,nVDash=22AF,nVdash=22AE,"
    "nabla=2207,nacute=144,nang=2220+20D2,nap=2249,napE=2A70+338,"
    "napid=224B+338,napos=149,napprox=2249,natur=266E,natural=266E,"
    "naturals=2115,nbsp=A0,nbump=224E+338,nbumpe=224F+338,ncap=2A43,ncaron=148,"
    "ncedil=146,ncong=2247,ncongdot=2A6D+338,ncup=2A42,ncy=43D,ndash=2013,"
    "ne=2260,neArr=21D7,nearhk=2924,nearr=2197,nearrow=2197,nedot=2250+338,"
    "nequiv=2262,nesear=2928,nesim=2242+338,nexist=2204,nexists=2204,nfr=1D52B,"
    "ngE=2267+338,nge=2271,ngeq=2271,ngeqq=2267+338,ngeqslant=2A7E+338,"
    "nges=2A7E+338,ngsim=2275,ngt=226F,ngtr=226F,nhArr=21CE,nharr=21AE,"
    "nhpar=2AF2,ni=220B,nis=22FC,nisd=22FA,niv=220B,njcy=45A,nlArr=21CD,"
    "nlE=2266+338,nlarr=219A,nldr=2025,nle=2270,nleftarrow=219A,"
    "nleftrightarrow=21AE,nleq=2270,nleqq=2266+338,nleqslant=2A7D+338,"
    "nles=2A7D+338,nless=226E,nlsim=2274,nlt=226E,nltri=22EA,nltrie=22EC,"
    "nmid=2224,nopf=1D55F,not=AC,notin=2209,notinE=22F9+338,notindot=22F5+338,"
    "notinva=2209,notinvb=22F7,notinvc=22F6,notni=220C,notniva=220C,"
    "notnivb=22FE,notnivc=22FD,npar=2226,nparallel=2226,nparsl=2AFD+20E5,"
    "npart=2202+338,npolint=2A14,npr=2280,nprcue=22E0,npre=2AAF+338,nprec=2280,"
    "npreceq=2AAF+338,nrArr=21CF,nrarr=219B,nrarrc=2933+338,nrarrw=219D+338,"
    "nrightarrow=219B,nrtri=22EB,nrtrie=22ED,nsc=2281,nsccue=22E1,"
    "nsce=2AB0+338,nscr=1D4C3,nshortmid=2224,nshortparallel=2226,nsim=2241,"
    "nsime=2244,nsimeq=2244,nsmid=2224,nspar=2226,nsqsube=22E2,nsqsupe=22E3,"
    "nsub=2284,nsubE=2AC5+338,nsube=2288,nsubset=2282+20D2,nsubseteq=2288,"
    "nsubseteqq=2AC5+338,nsucc=2281,nsucceq=2AB0+338,nsup=2285,nsupE=2AC6+338,"
    "nsupe=2289,nsupset=2283+20D2,nsupseteq=2289,nsupseteqq=2AC6+338,ntgl=2279,"
    "ntilde=F1,ntlg=2278,ntriangleleft=22EA,ntrianglelefteq=22EC,"
    "ntriangleright=22EB,ntrianglerighteq=22ED,nu=3BD,num=23,numero=2116,"
    "numsp=2007,nvDash=22AD,nvHarr=2904,nvap=224D+20D2,nvdash=22AC,"
    "nvge=2265+20D2,nvgt=3E+20D2,nvinfin=29DE,nvlArr=2902,nvle=2264+20D2,"
    "nvlt=3C+20D2,nvltrie=22B4+20D2,nvrArr=2903,nvrtrie=22B5+20D2,"
    "nvsim=223C+20D2,nwArr=21D6,nwarhk=2923,nwarr=2196,nwarrow=2196,"
    "nwnear=2927,oS=24C8,oacute=F3,oast=229B,ocir=229A,ocirc=F4,ocy=43E,"
    "odash=229D,odblac=151,odiv=2A38,odot=2299,odsold=29BC,oelig=153,"
    "ofcir=29BF,ofr=1D52C,ogon=2DB,ograve=F2,ogt=29C1,ohbar=29B5,ohm=3A9,"
    "oint=222E,olarr=21BA,olcir=29BE,olcross=29BB,oline=203E,olt=29C0,"
    "omacr=14D,omega=3C9,omicron=3BF,omid=29B6,ominus=2296,oopf=1D560,"
    "opar=29B7,operp=29B9,oplus=2295,or=2228,orarr=21BB,ord=2A5D,order=2134,"
    "orderof=2134,ordf=AA,ordm=BA,origof=22B6,oror=2A56,orslope=2A57,orv=2A5B,"
    "oscr=2134,oslash=F8,osol=2298,otilde=F5,otimes=2297,otimesas=2A36,ouml=F6,"
    "ovbar=233D,par=2225,para=B6,parallel=2225,parsim=2AF3,parsl=2AFD,"
    "part=2202,pcy=43F,percnt=25,period=2E,permil=2030,perp=22A5,pertenk=2031,"
    "pfr=1D52D,phi=3C6,phiv=3D5,phmmat=2133,phone=260E,pi=3C0,pitchfork=22D4,"
    "piv=3D6,planck=210F,planckh=210E,plankv=210F,plus=2B,plusacir=2A23,"
    "plusb=229E,pluscir=2A22,plusdo=2214,plusdu=2A25,pluse=2A72,plusmn=B1,"
    "plussim=2A26,plustwo=2A27,pm=B1,pointint=2A15,popf=1D561,pound=A3,pr=227A,"
    "prE=2AB3,prap=2AB7,prcue=227C,pre=2AAF,prec=227A,precapprox=2AB7,"
    "preccurlyeq=227C,preceq=2AAF,precnapprox=2AB9,precneqq=2AB5,precnsim=22E8,"
    "precsim=227E,prime=2032,primes=2119,prnE=2AB5,prnap=2AB9,prnsim=22E8,"
    "prod=220F,profalar=232E,profline=2312,profsurf=2313,prop=221D,propto=221D,"
    "prsim=227E,prurel=22B0,pscr=1D4C5,psi=3C8,puncsp=2008,qfr=1D52E,qint=2A0C,"
    "qopf=1D562,qprime=2057,qscr=1D4C6,quaternions=210D,quatint=2A16,quest=3F,"
    "questeq=225F,quot=22,rAarr=21DB,rArr=21D2,rAtail=291C,rBarr=290F,"
    "rHar=2964,race=223D+331,racute=155,radic=221A,raemptyv=29B3,rang=27E9,"
    "rangd=2992,range=29A5,rangle=27E9,raquo=BB,rarr=2192,rarrap=2975,"
    "rarrb=21E5,rarrbfs=2920,rarrc=2933,rarrfs=291E,rarrhk=21AA,rarrlp=21AC,"
    "rarrpl=2945,rarrsim=2974,rarrtl=21A3,rarrw=219D,ratail=291A,ratio=2236,"
    "rationals=211A,rbarr=290D,rbbrk=2773,rbrace=7D,rbrack=5D,rbrke=298C,"
    "rbrksld=298E,rbrkslu=2990,rcaron=159,rcedil=157,rceil=2309,rcub=7D,"
    "rcy=440,rdca=2937,rdldhar=2969,rdquo=201D,rdquor=201D,rdsh=21B3,real=211C,"
    "realine=211B,realpart=211C,reals=211D,rect=25AD,reg=AE,rfisht=297D,"
    "rfloor=230B,rfr=1D52F,rhard=21C1,rharu=21C0,rharul=296C,rho=3C1,rhov=3F1,"
    "rightarrow=2192,rightarrowtail=21A3,rightharpoondown=21C1,"
    "rightharpoonup=21C0,rightleftarrows=21C4,rightleftharpoons=21CC,"
    "rightrightarrows=21C9,rightsquigarrow=219D,rightthreetimes=22CC,ring=2DA,"
    "risingdotseq=2253,rlarr=21C4,rlhar=21CC,rlm=200F,rmoust=23B1,"
    "rmoustache=23B1,rnmid=2AEE,roang=27ED,roarr=21FE,robrk=27E7,ropar=2986,"
    "ropf=1D563,roplus=2A2E,rotimes=2A35,rpar=29,rpargt=2994,rppolint=2A12,"
    "rrarr=21C9,rsaquo=203A,rscr=1D4C7,rsh=21B1,rsqb=5D,rsquo=2019,rsquor=2019,"
    "rthree=22CC,rtimes=22CA,rtri=25B9,rtrie=22B5,rtrif=25B8,rtriltri=29CE,"
    "ruluhar=2968,rx=211E,sacute=15B,sbquo=201A,sc=227B,scE=2AB4,scap=2AB8,"
    "scaron=161,sccue=227D,sce=2AB0,scedil=15F,scirc=15D,scnE=2AB6,scnap=2ABA,"
    "scnsim=22E9,scpolint=2A13,scsim=227F,scy=441,sdot=22C5,sdotb=22A1,"
    "sdote=2A66,seArr=21D8,searhk=2925,searr=2198,searrow=2198,sect=A7,semi=3B,"
    "seswar=2929,setminus=2216,setmn=2216,sext=2736,sfr=1D530,sfrown=2322,"
    "sharp=266F,shchcy=449,shcy=448,shortmid=2223,shortparallel=2225,shy=AD,"
    "sigma=3C3,sigmaf=3C2,sigmav=3C2,sim=223C,simdot=2A6A,sime=2243,simeq=2243,"
    "simg=2A9E,simgE=2AA0,siml=2A9D,simlE=2A9F,simne=2246,simplus=2A24,"
    "simrarr=2972,slarr=2190,smallsetminus=2216,smashp=2A33,smeparsl=29E4,"
    "smid=2223,smile=2323,smt=2AAA,smte=2AAC,smtes=2AAC+FE00,softcy=44C,sol=2F,"
    "solb=29C4,solbar=233F,sopf=1D564,spades=2660,spadesuit=2660,spar=2225,"
    "sqcap=2293,sqcaps=2293+FE00,sqcup=2294,sqcups=2294+FE00,sqsub=228F,"
    "sqsube=2291,sqsubset=228F,sqsubseteq=2291,sqsup=2290,sqsupe=2292,"
    "sqsupset=2290,sqsupseteq=2292,squ=25A1,square=25A1,squarf=25AA,squf=25AA,"
    "srarr=2192,sscr=1D4C8,ssetmn=2216,ssmile=2323,sstarf=22C6,star=2606,"
    "starf=2605,straightepsilon=3F5,straightphi=3D5,strns=AF,sub=2282,"
    "subE=2AC5,subdot=2ABD,sube=2286,subedot=2AC3,submult=2AC1,subnE=2ACB,"
    "subne=228A,subplus=2ABF,subrarr=2979,subset=2282,subseteq=2286,"
    "subseteqq=2AC5,subsetneq=228A,subsetneqq=2ACB,subsim=2AC7,subsub=2AD5,"
    "subsup=2AD3,succ=227B,succapprox=2AB8,succcurlyeq=227D,succeq=2AB0,"
    "succnapprox=2ABA,succneqq=2AB6,succnsim=22E9,succsim=227F,sum=2211,"
    "sung=266A,sup=2283,sup1=B9,sup2=B2,sup3=B3,supE=2AC6,supdot=2ABE,"
    "supdsub=2AD8,supe=2287,supedot=2AC4,suphsol=27C9,suphsub=2AD7,"
    "suplarr=297B,supmult=2AC2,supnE=2ACC,supne=228B,supplus=2AC0,supset=2283,"
    "supseteq=2287,supseteqq=2AC6,supsetneq=228B,supsetneqq=2ACC,supsim=2AC8,"
    "supsub=2AD4,supsup=2AD6,swArr=21D9,swarhk=2926,swarr=2199,swarrow=2199,"
    "swnwar=292A,szlig=DF,target=2316,tau=3C4,tbrk=23B4,tcaron=165,tcedil=163,"
    "tcy=442,tdot=20DB,telrec=2315,tfr=1D531,there4=2234,therefore=2234,"
    "theta=3B8,thetasym=3D1,thetav=3D1,thickapprox=2248,thicksim=223C,"
    "thinsp=2009,thkap=2248,thksim=223C,thorn=FE,tilde=2DC,times=D7,"
    "timesb=22A0,timesbar=2A31,timesd=2A30,tint=222D,toea=2928,top=22A4,"
    "topbot=2336,topcir=2AF1,topf=1D565,topfork=2ADA,tosa=2929,tprime=2034,"
    "trade=2122,triangle=25B5,triangledown=25BF,triangleleft=25C3,"
    "trianglelefteq=22B4,triangleq=225C,triangleright=25B9,"
    "trianglerighteq=22B5,tridot=25EC,trie=225C,triminus=2A3A,triplus=2A39,"
    "trisb=29CD,tritime=2A3B,trpezium=23E2,tscr=1D4C9,tscy=446,tshcy=45B,"
    "tstrok=167,twixt=226C,twoheadleftarrow=219E,twoheadrightarrow=21A0,"
    "uArr=21D1,uHar=2963,uacute=FA,uarr=2191,ubrcy=45E,ubreve=16D,ucirc=FB,"
    "ucy=443,udarr=21C5,udblac=171,udhar=296E,ufisht=297E,ufr=1D532,ugrave=F9,"
    "uharl=21BF,uharr=21BE,uhblk=2580,ulcorn=231C,ulcorner=231C,ulcrop=230F,"
    "ultri=25F8,umacr=16B,uml=A8,uogon=173,uopf=1D566,uparrow=2191,"
    "updownarrow=2195,upharpoonleft=21BF,upharpoonright=21BE,uplus=228E,"
    "upsi=3C5,upsih=3D2,upsilon=3C5,upuparrows=21C8,urcorn=231D,urcorner=231D,"
    "urcrop=230E,uring=16F,urtri=25F9,uscr=1D4CA,utdot=22F0,utilde=169,"
    "utri=25B5,utrif=25B4,uuarr=21C8,uuml=FC,uwangle=29A7,vArr=21D5,vBar=2AE8,"
    "vBarv=2AE9,vDash=22A8,vangrt=299C,varepsilon=3F5,varkappa=3F0,"
    "varnothing=2205,varphi=3D5,varpi=3D6,varpropto=221D,varr=2195,varrho=3F1,"
    "varsigma=3C2,varsubsetneq=228A+FE00,varsubsetneqq=2ACB+FE00,"
    "varsupsetneq=228B+FE00,varsupsetneqq=2ACC+FE00,vartheta=3D1,"
    "vartriangleleft=22B2,vartriangleright=22B3,vcy=432,vdash=22A2,vee=2228,"
    "veebar=22BB,veeeq=225A,vellip=22EE,verbar=7C,vert=7C,vfr=1D533,vltri=22B2,"
    "vnsub=2282+20D2,vnsup=2283+20D2,vopf=1D567,vprop=221D,vrtri=22B3,"
    "vscr=1D4CB,vsubnE=2ACB+FE00,vsubne=228A+FE00,vsupnE=2ACC+FE00,"
    "vsupne=228B+FE00,vzigzag=299A,wcirc=175,wedbar=2A5F,wedge=2227,"
    "wedgeq=2259,weierp=2118,wfr=1D534,wopf=1D568,wp=2118,wr=2240,wreath=2240,"
    "wscr=1D4CC,xcap=22C2,xcirc=25EF,xcup=22C3,xdtri=25BD,xfr=1D535,xhArr=27FA,"
    "xharr=27F7,xi=3BE,xlArr=27F8,xlarr=27F5,xmap=27FC,xnis=22FB,xodot=2A00,"
    "xopf=1D569,xoplus=2A01,xotime=2A02,xrArr=27F9,xrarr=27F6,xscr=1D4CD,"
    "xsqcup=2A06,xuplus=2A04,xutri=25B3,xvee=22C1,xwedge=22C0,yacute=FD,"
    "yacy=44F,ycirc=177,ycy=44B,yen=A5,yfr=1D536,yicy=457,yopf=1D56A,"
    "yscr=1D4CE,yucy=44E,yuml=FF,zacute=17A,zcaron=17E,zcy=437,zdot=17C,"
    "zeetrf=2128,zeta=3B6,zfr=1D537,zhcy=436,zigrarr=21DD,zopf=1D56B,"
    "zscr=1D4CF,zwj=200D,zwnj=200C,";

// A named entity with its text in UTF-8.
struct EntityRecord {
  char text[7];
  uint8_t text_size;
  uint16_t name;  // Position in kEntityText.
  uint16_t name_size;
};

constexpr uint32_t HashEntityName(std::string_view name) {
  uint32_t hash = 0;
  for (char c : name) hash = (hash + static_cast<uint8_t>(c)) * 0x9E3779B1;
  return hash >> 20;
}

// The entities, and a hash table of their indices with linear probing.
struct EntityTable {
  static constexpr uint16_t kFree = UINT16_MAX;

  std::array<EntityRecord, kEntityCount> records;
  std::array<uint16_t, 4096> slots;
};

inline constexpr EntityTable kEntityTable = [] {
  EntityTable table{};
  for (uint16_t& slot : table.slots) slot = EntityTable::kFree;
  const char* p = kEntityText;
  for (uint16_t i = 0; i < kEntityCount; ++i) {
    EntityRecord& record = table.records[i];
    record.name = static_cast<uint16_t>(p - kEntityText);
    while (*p != '=') ++p;
    record.name_size = static_cast<uint16_t>(p - kEntityText - record.name);
    while (*p != ',') {
      uint32_t code = 0;
      for (++p; *p != ',' && *p != '+'; ++p) {
        code = code * 16 +
               static_cast<uint32_t>(*p <= '9' ? *p - '0' : *p - 'A' + 10);
      }
      char utf8[4] = {};
      const uint32_t size = EncodeUtf8(code, utf8);
      for (uint32_t k = 0; k < size; ++k) {
        record.text[record.text_size++] = utf8[k];
      }
    }
    ++p;
    uint32_t slot =
        HashEntityName({kEntityText + record.name, record.name_size});
    while (table.slots[slot] != EntityTable::kFree) {
      slot = (slot + 1) % table.slots.size();
    }
    table.slots[slot] = i;
  }
  return table;
}();

inline int FindEntity(std::string_view name) {
  uint32_t slot = HashEntityName(name);
  while (kEntityTable.slots[slot] != EntityTable::kFree) {
    const uint16_t i = kEntityTable.slots[slot];
    const EntityRecord& record = kEntityTable.records[i];
    if (name == std::string_view(kEntityText + record.name, record.name_size)) {
      return i;
    }
    slot = (slot + 1) % kEntityTable.slots.size();
  }
  return -1;
}

inline std::string_view EntityText(int index) {
  const EntityRecord& record = kEntityTable.records[static_cast<size_t>(index)];
  return {record.text, record.text_size};
}

// Returns the last entry of a sorted table that starts at or before `code`.
template <typename Entry, size_t kSize>
const Entry& FindLastEntry(const Entry (&table)[kSize], uint32_t code) {
  const Entry* const next = std::upper_bound(
      std::begin(table) + 1, std::end(table), code,
      [](uint32_t c, const Entry& entry) { return c < entry.first; });
  return next[-1];
}

struct CodePointRange {
  uint32_t first;
  uint32_t last;
};

// Code points outside ASCII with general category P or S (Unicode 15.1).
inline constexpr CodePointRange kPunctuationRanges[] = {
    {0xA1, 0xA9},       {0xAB, 0xAC},       {0xAE, 0xB1},
    {0xB4, 0xB4},       {0xB6, 0xB8},       {0xBB, 0xBB},
    {0xBF, 0xBF},       {0xD7, 0xD7},       {0xF7, 0xF7},
    {0x2C2, 0x2C5},     {0x2D2, 0x2DF},     {0x2E5, 0x2EB},
    {0x2ED, 0x2ED},     {0x2EF, 0x2FF},     {0x375, 0x375},
    {0x37E, 0x37E},     {0x384, 0x385},     {0x387, 0x387},
    {0x3F6, 0x3F6},     {0x482, 0x482},     {0x55A, 0x55F},
    {0x589, 0x58A},     {0x58D, 0x58F},     {0x5BE, 0x5BE},
    {0x5C0, 0x5C0},     {0x5C3, 0x5C3},     {0x5C6, 0x5C6},
    {0x5F3, 0x5F4},     {0x606, 0x60F},     {0x61B, 0x61B},
    {0x61D, 0x61F},     {0x66A, 0x66D},     {0x6D4, 0x6D4},
    {0x6DE, 0x6DE},     {0x6E9, 0x6E9},     {0x6FD, 0x6FE},
    {0x700, 0x70D},     {0x7F6, 0x7F9},     {0x7FE, 0x7FF},
    {0x830, 0x83E},     {0x85E, 0x85E},     {0x888, 0x888},
    {0x964, 0x965},     {0x970, 0x970},     {0x9F2, 0x9F3},
    {0x9FA, 0x9FB},     {0x9FD, 0x9FD},     {0xA76, 0xA76},
    {0xAF0, 0xAF1},     {0xB70, 0xB70},     {0xBF3, 0xBFA},
    {0xC77, 0xC77},     {0xC7F, 0xC7F},     {0xC84, 0xC84},
    {0xD4F, 0xD4F},     {0xD79, 0xD79},     {0xDF4, 0xDF4},
    {0xE3F, 0xE3F},     {0xE4F, 0xE4F},     {0xE5A, 0xE5B},
    {0xF01, 0xF17},     {0xF1A, 0xF1F},     {0xF34, 0xF34},
    {0xF36, 0xF36},     {0xF38, 0xF38},     {0xF3A, 0xF3D},
    {0xF85, 0xF85},     {0xFBE, 0xFC5},     {0xFC7, 0xFCC},
    {0xFCE, 0xFDA},     {0x104A, 0x104F},   {0x109E, 0x109F},
    {0x10FB, 0x10FB},   {0x1360, 0x1368},   {0x1390, 0x1399},
    {0x1400, 0x1400},   {0x166D, 0x166E},   {0x169B, 0x169C},
    {0x16EB, 0x16ED},   {0x1735, 0x1736},   {0x17D4, 0x17D6},
    {0x17D8, 0x17DB},   {0x1800, 0x180A},   {0x1940, 0x1940},
    {0x1944, 0x1945},   {0x19DE, 0x19FF},   {0x1A1E, 0x1A1F},
    {0x1AA0, 0x1AA6},   {0x1AA8, 0x1AAD},   {0x1B5A, 0x1B6A},
    {0x1B74, 0x1B7E},   {0x1BFC, 0x1BFF},   {0x1C3B, 0x1C3F},
    {0x1C7E, 0x1C7F},   {0x1CC0, 0x1CC7},   {0x1CD3, 0x1CD3},
    {0x1FBD, 0x1FBD},   {0x1FBF, 0x1FC1},   {0x1FCD, 0x1FCF},
    {0x1FDD, 0x1FDF},   {0x1FED, 0x1FEF},   {0x1FFD, 0x1FFE},
    {0x2010, 0x2027},   {0x2030, 0x205E},   {0x207A, 0x207E},
    {0x208A, 0x208E},   {0x20A0, 0x20C0},   {0x2100, 0x2101},
    {0x2103, 0x2106},   {0x2108, 0x2109},   {0x2114, 0x2114},
    {0x2116, 0x2118},   {0x211E, 0x2123},   {0x2125, 0x2125},
    {0x2127, 0x2127},   {0x2129, 0x2129},   {0x212E, 0x212E},
    {0x213A, 0x213B},   {0x2140, 0x2144},   {0x214A, 0x214D},
    {0x214F, 0x214F},   {0x218A, 0x218B},   {0x2190, 0x2426},
    {0x2440, 0x244A},   {0x249C, 0x24E9},   {0x2500, 0x2775},
    {0x2794, 0x2B73},   {0x2B76, 0x2B95},   {0x2B97, 0x2BFF},
    {0x2CE5, 0x2CEA},   {0x2CF9, 0x2CFC},   {0x2CFE, 0x2CFF},
    {0x2D70, 0x2D70},   {0x2E00, 0x2E2E},   {0x2E30, 0x2E5D},
    {0x2E80, 0x2E99},   {0x2E9B, 0x2EF3},   {0x2F00, 0x2FD5},
    {0x2FF0, 0x2FFF},   {0x3001, 0x3004},   {0x3008, 0x3020},
    {0x3030, 0x3030},   {0x3036, 0x3037},   {0x303D, 0x303F},
    {0x309B, 0x309C},   {0x30A0, 0x30A0},   {0x30FB, 0x30FB},
    {0x3190, 0x3191},   {0x3196, 0x319F},   {0x31C0, 0x31E3},
    {0x31EF, 0x31EF},   {0x3200, 0x321E},   {0x322A, 0x3247},
    {0x3250, 0x3250},   {0x3260, 0x327F},   {0x328A, 0x32B0},
    {0x32C0, 0x33FF},   {0x4DC0, 0x4DFF},   {0xA490, 0xA4C6},
    {0xA4FE, 0xA4FF},   {0xA60D, 0xA60F},   {0xA673, 0xA673},
    {0xA67E, 0xA67E},   {0xA6F2, 0xA6F7},   {0xA700, 0xA716},
    {0xA720, 0xA721},   {0xA789, 0xA78A},   {0xA828, 0xA82B},
    {0xA836, 0xA839},   {0xA874, 0xA877},   {0xA8CE, 0xA8CF},
    {0xA8F8, 0xA8FA},   {0xA8FC, 0xA8FC},   {0xA92E, 0xA92F},
    {0xA95F, 0xA95F},   {0xA9C1, 0xA9CD},   {0xA9DE, 0xA9DF},
    {0xAA5C, 0xAA5F},   {0xAA77, 0xAA79},   {0xAADE, 0xAADF},
    {0xAAF0, 0xAAF1},   {0xAB5B, 0xAB5B},   {0xAB6A, 0xAB6B},
    {0xABEB, 0xABEB},   {0xFB29, 0xFB29},   {0xFBB2, 0xFBC2},
    {0xFD3E, 0xFD4F},   {0xFDCF, 0xFDCF},   {0xFDFC, 0xFDFF},
    {0xFE10, 0xFE19},   {0xFE30, 0xFE52},   {0xFE54, 0xFE66},
    {0xFE68, 0xFE6B},   {0xFF01, 0xFF0F},   {0xFF1A, 0xFF20},
    {0xFF3B, 0xFF40},   {0xFF5B, 0xFF65},   {0xFFE0, 0xFFE6},
    {0xFFE8, 0xFFEE},   {0xFFFC, 0xFFFD},   {0x10100, 0x10102},
    {0x10137, 0x1013F}, {0x10179, 0x10189}, {0x1018C, 0x1018E},
    {0x10190, 0x1019C}, {0x101A0, 0x101A0}, {0x101D0, 0x101FC},
    {0x1039F, 0x1039F}, {0x103D0, 0x103D0}, {0x1056F, 0x1056F},
    {0x10857, 0x10857}, {0x10877, 0x10878}, {0x1091F, 0x1091F},
    {0x1093F, 0x1093F}, {0x10A50, 0x10A58}, {0x10A7F, 0x10A7F},
    {0x10AC8, 0x10AC8}, {0x10AF0, 0x10AF6}, {0x10B39, 0x10B3F},
    {0x10B99, 0x10B9C}, {0x10EAD, 0x10EAD}, {0x10F55, 0x10F59},
    {0x10F86, 0x10F89}, {0x11047, 0x1104D}, {0x110BB, 0x110BC},
    {0x110BE, 0x110C1}, {0x11140, 0x11143}, {0x11174, 0x11175},
    {0x111C5, 0x111C8}, {0x111CD, 0x111CD}, {0x111DB, 0x111DB},
    {0x111DD, 0x111DF}, {0x11238, 0x1123D}, {0x112A9, 0x112A9},
    {0x1144B, 0x1144F}, {0x1145A, 0x1145B}, {0x1145D, 0x1145D},
    {0x114C6, 0x114C6}, {0x115C1, 0x115D7}, {0x11641, 0x11643},
    {0x11660, 0x1166C}, {0x116B9, 0x116B9}, {0x1173C, 0x1173F},
    {0x1183B, 0x1183B}, {0x11944, 0x11946}, {0x119E2, 0x119E2},
    {0x11A3F, 0x11A46}, {0x11A9A, 0x11A9C}, {0x11A9E, 0x11AA2},
    {0x11B00, 0x11B09}, {0x11C41, 0x11C45}, {0x11C70, 0x11C71},
    {0x11EF7, 0x11EF8}, {0x11F43, 0x11F4F}, {0x11FD5, 0x11FF1},
    {0x11FFF, 0x11FFF}, {0x12470, 0x12474}, {0x12FF1, 0x12FF2},
    {0x16A6E, 0x16A6F}, {0x16AF5, 0x16AF5}, {0x16B37, 0x16B3F},
    {0x16B44, 0x16B45}, {0x16E97, 0x16E9A}, {0x16FE2, 0x16FE2},
    {0x1BC9C, 0x1BC9C}, {0x1BC9F, 0x1BC9F}, {0x1CF50, 0x1CFC3},
    {0x1D000, 0x1D0F5}, {0x1D100, 0x1D126}, {0x1D129, 0x1D164},
    {0x1D16A, 0x1D16C}, {0x1D183, 0x1D184}, {0x1D18C, 0x1D1A9},
    {0x1D1AE, 0x1D1EA}, {0x1D200, 0x1D241}, {0x1D245, 0x1D245},
    {0x1D300, 0x1D356}, {0x1D6C1, 0x1D6C1}, {0x1D6DB, 0x1D6DB},
    {0x1D6FB, 0x1D6FB}, {0x1D715, 0x1D715}, {0x1D735, 0x1D735},
    {0x1D74F, 0x1D74F}, {0x1D76F, 0x1D76F}, {0x1D789, 0x1D789},
    {0x1D7A9, 0x1D7A9}, {0x1D7C3, 0x1D7C3}, {0x1D800, 0x1D9FF},
    {0x1DA37, 0x1DA3A}, {0x1DA6D, 0x1DA74}, {0x1DA76, 0x1DA83},
    {0x1DA85, 0x1DA8B}, {0x1E14F, 0x1E14F}, {0x1E2FF, 0x1E2FF},
    {0x1E95E, 0x1E95F}, {0x1ECAC, 0x1ECAC}, {0x1ECB0, 0x1ECB0},
    {0x1ED2E, 0x1ED2E}, {0x1EEF0, 0x1EEF1}, {0x1F000, 0x1F02B},
    {0x1F030, 0x1F093}, {0x1F0A0, 0x1F0AE}, {0x1F0B1, 0x1F0BF},
    {0x1F0C1, 0x1F0CF}, {0x1F0D1, 0x1F0F5}, {0x1F10D, 0x1F1AD},
    {0x1F1E6, 0x1F202}, {0x1F210, 0x1F23B}, {0x1F240, 0x1F248},
    {0x1F250, 0x1F251}, {0x1F260, 0x1F265}, {0x1F300, 0x1F6D7},
    {0x1F6DC, 0x1F6EC}, {0x1F6F0, 0x1F6FC}, {0x1F700, 0x1F776},
    {0x1F77B, 0x1F7D9}, {0x1F7E0, 0x1F7EB}, {0x1F7F0, 0x1F7F0},
    {0x1F800, 0x1F80B}, {0x1F810, 0x1F847}, {0x1F850, 0x1F859},
    {0x1F860, 0x1F887}, {0x1F890, 0x1F8AD}, {0x1F8B0, 0x1F8B1},
    {0x1F900, 0x1FA53}, {0x1FA60, 0x1FA6D}, {0x1FA70, 0x1FA7C},
    {0x1FA80, 0x1FA88}, {0x1FA90, 0x1FABD}, {0x1FABF, 0x1FAC5},
    {0x1FACE, 0x1FADB}, {0x1FAE0, 0x1FAE8}, {0x1FAF0, 0x1FAF8},
    {0x1FB00, 0x1FB92}, {0x1FB94, 0x1FBCA},
};

inline bool IsUnicodePunctuation(uint32_t code) {
  const CodePointRange& range = FindLastEntry(kPunctuationRanges, code);
  return code >= range.first && code <= range.last;
}

// Every `stride`-th code point from `first` to `last` folds to itself plus
// `delta`.
struct CaseFoldRun {
  uint32_t first;
  uint32_t last;
  uint32_t stride;
  int32_t delta;
};

// Simple case foldings outside ASCII (Unicode 15.1).
inline constexpr CaseFoldRun kCaseFoldRuns[] = {
    {0xB5, 0xB5, 1, 775},        {0xC0, 0xD6, 1, 32},
    {0xD8, 0xDE, 1, 32},         {0x100, 0x12E, 2, 1},
    {0x132, 0x136, 2, 1},        {0x139, 0x147, 2, 1},
    {0x14A, 0x176, 2, 1},        {0x178, 0x178, 1, -121},
    {0x179, 0x17D, 2, 1},        {0x17F, 0x17F, 1, -268},
    {0x181, 0x181, 1, 210},      {0x182, 0x184, 2, 1},
    {0x186, 0x186, 1, 206},      {0x187, 0x187, 1, 1},
    {0x189, 0x18A, 1, 205},      {0x18B, 0x18B, 1, 1},
    {0x18E, 0x18E, 1, 79},       {0x18F, 0x18F, 1, 202},
    {0x190, 0x190, 1, 203},      {0x191, 0x191, 1, 1},
    {0x193, 0x193, 1, 205},      {0x194, 0x194, 1, 207},
    {0x196, 0x196, 1, 211},      {0x197, 0x197, 1, 209},
    {0x198, 0x198, 1, 1},        {0x19C, 0x19C, 1, 211},
    {0x19D, 0x19D, 1, 213},      {0x19F, 0x19F, 1, 214},
    {0x1A0, 0x1A4, 2, 1},        {0x1A6, 0x1A6, 1, 218},
    {0x1A7, 0x1A7, 1, 1},        {0x1A9, 0x1A9, 1, 218},
    {0x1AC, 0x1AC, 1, 1},        {0x1AE, 0x1AE, 1, 218},
    {0x1AF, 0x1AF, 1, 1},        {0x1B1, 0x1B2, 1, 217},
    {0x1B3, 0x1B5, 2, 1},        {0x1B7, 0x1B7, 1, 219},
    {0x1B8, 0x1B8, 1, 1},        {0x1BC, 0x1BC, 1, 1},
    {0x1C4, 0x1C4, 1, 2},        {0x1C5, 0x1C5, 1, 1},
    {0x1C7, 0x1C7, 1, 2},        {0x1C8, 0x1C8, 1, 1},
    {0x1CA, 0x1CA, 1, 2},        {0x1CB, 0x1DB, 2, 1},
    {0x1DE, 0x1EE, 2, 1},        {0x1F1, 0x1F1, 1, 2},
    {0x1F2, 0x1F4, 2, 1},        {0x1F6, 0x1F6, 1, -97},
    {0x1F7, 0x1F7, 1, -56},      {0x1F8, 0x21E, 2, 1},
    {0x220, 0x220, 1, -130},     {0x222, 0x232, 2, 1},
    {0x23A, 0x23A, 1, 10795},    {0x23B, 0x23B, 1, 1},
    {0x23D, 0x23D, 1, -163},     {0x23E, 0x23E, 1, 10792},
    {0x241, 0x241, 1, 1},        {0x243, 0x243, 1, -195},
    {0x244, 0x244, 1, 69},       {0x245, 0x245, 1, 71},
    {0x246, 0x24E, 2, 1},        {0x345, 0x345, 1, 116},
    {0x370, 0x372, 2, 1},        {0x376, 0x376, 1, 1},
    {0x37F, 0x37F, 1, 116},      {0x386, 0x386, 1, 38},
    {0x388, 0x38A, 1, 37},       {0x38C, 0x38C, 1, 64},
    {0x38E, 0x38F, 1, 63},       {0x391, 0x3A1, 1, 32},
    {0x3A3, 0x3AB, 1, 32},       {0x3C2, 0x3C2, 1, 1},
    {0x3CF, 0x3CF, 1, 8},        {0x3D0, 0x3D0, 1, -30},
    {0x3D1, 0x3D1, 1, -25},      {0x3D5, 0x3D5, 1, -15},
    {0x3D6, 0x3D6, 1, -22},      {0x3D8, 0x3EE, 2, 1},
    {0x3F0, 0x3F0, 1, -54},      {0x3F1, 0x3F1, 1, -48},
    {0x3F4, 0x3F4, 1, -60},      {0x3F5, 0x3F5, 1, -64},
    {0x3F7, 0x3F7, 1, 1},        {0x3F9, 0x3F9, 1, -7},
    {0x3FA, 0x3FA, 1, 1},        {0x3FD, 0x3FF, 1, -130},
    {0x400, 0x40F, 1, 80},       {0x410, 0x42F, 1, 32},
    {0x460, 0x480, 2, 1},        {0x48A, 0x4BE, 2, 1},
    {0x4C0, 0x4C0, 1, 15},       {0x4C1, 0x4CD, 2, 1},
    {0x4D0, 0x52E, 2, 1},        {0x531, 0x556, 1, 48},
    {0x10A0, 0x10C5, 1, 7264},   {0x10C7, 0x10C7, 1, 7264},
    {0x10CD, 0x10CD, 1, 7264},   {0x13F8, 0x13FD, 1, -8},
    {0x1C80, 0x1C80, 1, -6222},  {0x1C81, 0x1C81, 1, -6221},
    {0x1C82, 0x1C82, 1, -6212},  {0x1C83, 0x1C84, 1, -6210},
    {0x1C85, 0x1C85, 1, -6211},  {0x1C86, 0x1C86, 1, -6204},
    {0x1C87, 0x1C87, 1, -6180},  {0x1C88, 0x1C88, 1, 35267},
    {0x1C90, 0x1CBA, 1, -3008},  {0x1CBD, 0x1CBF, 1, -3008},
    {0x1E00, 0x1E94, 2, 1},      {0x1E9B, 0x1E9B, 1, -58},
    {0x1EA0, 0x1EFE, 2, 1},      {0x1F08, 0x1F0F, 1, -8},
    {0x1F18, 0x1F1D, 1, -8},     {0x1F28, 0x1F2F, 1, -8},
    {0x1F38, 0x1F3F, 1, -8},     {0x1F48, 0x1F4D, 1, -8},
    {0x1F59, 0x1F5F, 2, -8},     {0x1F68, 0x1F6F, 1, -8},
    {0x1FB8, 0x1FB9, 1, -8},     {0x1FBA, 0x1FBB, 1, -74},
    {0x1FBE, 0x1FBE, 1, -7173},  {0x1FC8, 0x1FCB, 1, -86},
    {0x1FD8, 0x1FD9, 1, -8},     {0x1FDA, 0x1FDB, 1, -100},
    {0x1FE8, 0x1FE9, 1, -8},     {0x1FEA, 0x1FEB, 1, -112},
    {0x1FEC, 0x1FEC, 1, -7},     {0x1FF8, 0x1FF9, 1, -128},
    {0x1FFA, 0x1FFB, 1, -126},   {0x2126, 0x2126, 1, -7517},
    {0x212A, 0x212A, 1, -8383},  {0x212B, 0x212B, 1, -8262},
    {0x2132, 0x2132, 1, 28},     {0x2160, 0x216F, 1, 16},
    {0x2183, 0x2183, 1, 1},      {0x24B6, 0x24CF, 1, 26},
    {0x2C00, 0x2C2F, 1, 48},     {0x2C60, 0x2C60, 1, 1},
    {0x2C62, 0x2C62, 1, -10743}, {0x2C63, 0x2C63, 1, -3814},
    {0x2C64, 0x2C64, 1, -10727}, {0x2C67, 0x2C6B, 2, 1},
    {0x2C6D, 0x2C6D, 1, -10780}, {0x2C6E, 0x2C6E, 1, -10749},
    {0x2C6F, 0x2C6F, 1, -10783}, {0x2C70, 0x2C70, 1, -10782},
    {0x2C72, 0x2C72, 1, 1},      {0x2C75, 0x2C75, 1, 1},
    {0x2C7E, 0x2C7F, 1, -10815}, {0x2C80, 0x2CE2, 2, 1},
    {0x2CEB, 0x2CED, 2, 1},      {0x2CF2, 0x2CF2, 1, 1},
    {0xA640, 0xA66C, 2, 1},      {0xA680, 0xA69A, 2, 1},
    {0xA722, 0xA72E, 2, 1},      {0xA732, 0xA76E, 2, 1},
    {0xA779, 0xA77B, 2, 1},      {0xA77D, 0xA77D, 1, -35332},
    {0xA77E, 0xA786, 2, 1},      {0xA78B, 0xA78B, 1, 1},
    {0xA78D, 0xA78D, 1, -42280}, {0xA790, 0xA792, 2, 1},
    {0xA796, 0xA7A8, 2, 1},      {0xA7AA, 0xA7AA, 1, -42308},
    {0xA7AB, 0xA7AB, 1, -42319}, {0xA7AC, 0xA7AC, 1, -42315},
    {0xA7AD, 0xA7AD, 1, -42305}, {0xA7AE, 0xA7AE, 1, -42308},
    {0xA7B0, 0xA7B0, 1, -42258}, {0xA7B1, 0xA7B1, 1, -42282},
    {0xA7B2, 0xA7B2, 1, -42261}, {0xA7B3, 0xA7B3, 1, 928},
    {0xA7B4, 0xA7C2, 2, 1},      {0xA7C4, 0xA7C4, 1, -48},
    {0xA7C5, 0xA7C5, 1, -42307}, {0xA7C6, 0xA7C6, 1, -35384},
    {0xA7C7, 0xA7C9, 2, 1},      {0xA7D0, 0xA7D0, 1, 1},
    {0xA7D6, 0xA7D8, 2, 1},      {0xA7F5, 0xA7F5, 1, 1},
    {0xAB70, 0xABBF, 1, -38864}, {0xFF21, 0xFF3A, 1, 32},
    {0x10400, 0x10427, 1, 40},   {0x104B0, 0x104D3, 1, 40},
    {0x10570, 0x1057A, 1, 39},   {0x1057C, 0x1058A, 1, 39},
    {0x1058C, 0x10592, 1, 39},   {0x10594, 0x10595, 1, 39},
    {0x10C80, 0x10CB2, 1, 64},   {0x118A0, 0x118BF, 1, 32},
    {0x16E40, 0x16E5F, 1, 32},   {0x1E900, 0x1E921, 1, 34},
};

// Code points that fold to more than one.
struct CaseFoldExpansion {
  uint32_t first;
  uint32_t folded[3];  // Padded with zeros.
};

inline constexpr CaseFoldExpansion kCaseFoldExpansions[] = {
    {0xDF, {0x73, 0x73, 0x0}},       {0x130, {0x69, 0x307, 0x0}},
    {0x149, {0x2BC, 0x6E, 0x0}},     {0x1F0, {0x6A, 0x30C, 0x0}},
    {0x390, {0x3B9, 0x308, 0x301}},  {0x3B0, {0x3C5, 0x308, 0x301}},
    {0x587, {0x565, 0x582, 0x0}},    {0x1E96, {0x68, 0x331, 0x0}},
    {0x1E97, {0x74, 0x308, 0x0}},    {0x1E98, {0x77, 0x30A, 0x0}},
    {0x1E99, {0x79, 0x30A, 0x0}},    {0x1E9A, {0x61, 0x2BE, 0x0}},
    {0x1E9E, {0x73, 0x73, 0x0}},     {0x1F50, {0x3C5, 0x313, 0x0}},
    {0x1F52, {0x3C5, 0x313, 0x300}}, {0x1F54, {0x3C5, 0x313, 0x301}},
    {0x1F56, {0x3C5, 0x313, 0x342}}, {0x1F80, {0x1F00, 0x3B9, 0x0}},
    {0x1F81, {0x1F01, 0x3B9, 0x0}},  {0x1F82, {0x1F02, 0x3B9, 0x0}},
    {0x1F83, {0x1F03, 0x3B9, 0x0}},  {0x1F84, {0x1F04, 0x3B9, 0x0}},
    {0x1F85, {0x1F05, 0x3B9, 0x0}},  {0x1F86, {0x1F06, 0x3B9, 0x0}},
    {0x1F87, {0x1F07, 0x3B9, 0x0}},  {0x1F88, {0x1F00, 0x3B9, 0x0}},
    {0x1F89, {0x1F01, 0x3B9, 0x0}},  {0x1F8A, {0x1F02, 0x3B9, 0x0}},
    {0x1F8B, {0x1F03, 0x3B9, 0x0}},  {0x1F8C, {0x1F04, 0x3B9, 0x0}},
    {0x1F8D, {0x1F05, 0x3B9, 0x0}},  {0x1F8E, {0x1F06, 0x3B9, 0x0}},
    {0x1F8F, {0x1F07, 0x3B9, 0x0}},  {0x1F90, {0x1F20, 0x3B9, 0x0}},
    {0x1F91, {0x1F21, 0x3B9, 0x0}},  {0x1F92, {0x1F22, 0x3B9, 0x0}},
    {0x1F93, {0x1F23, 0x3B9, 0x0}},  {0x1F94, {0x1F24, 0x3B9, 0x0}},
    {0x1F95, {0x1F25, 0x3B9, 0x0}},  {0x1F96, {0x1F26, 0x3B9, 0x0}},
    {0x1F97, {0x1F27, 0x3B9, 0x0}},  {0x1F98, {0x1F20, 0x3B9, 0x0}},
    {0x1F99, {0x1F21, 0x3B9, 0x0}},  {0x1F9A, {0x1F22, 0x3B9, 0x0}},
    {0x1F9B, {0x1F23, 0x3B9, 0x0}},  {0x1F9C, {0x1F24, 0x3B9, 0x0}},
    {0x1F9D, {0x1F25, 0x3B9, 0x0}},  {0x1F9E, {0x1F26, 0x3B9, 0x0}},
    {0x1F9F, {0x1F27, 0x3B9, 0x0}},  {0x1FA0, {0x1F60, 0x3B9, 0x0}},
    {0x1FA1, {0x1F61, 0x3B9, 0x0}},  {0x1FA2, {0x1F62, 0x3B9, 0x0}},
    {0x1FA3, {0x1F63, 0x3B9, 0x0}},  {0x1FA4, {0x1F64, 0x3B9, 0x0}},
    {0x1FA5, {0x1F65, 0x3B9, 0x0}},  {0x1FA6, {0x1F66, 0x3B9, 0x0}},
    {0x1FA7, {0x1F67, 0x3B9, 0x0}},  {0x1FA8, {0x1F60, 0x3B9, 0x0}},
    {0x1FA9, {0x1F61, 0x3B9, 0x0}},  {0x1FAA, {0x1F62, 0x3B9, 0x0}},
    {0x1FAB, {0x1F63, 0x3B9, 0x0}},  {0x1FAC, {0x1F64, 0x3B9, 0x0}},
    {0x1FAD, {0x1F65, 0x3B9, 0x0}},  {0x1FAE, {0x1F66, 0x3B9, 0x0}},
    {0x1FAF, {0x1F67, 0x3B9, 0x0}},  {0x1FB2, {0x1F70, 0x3B9, 0x0}},
    {0x1FB3, {0x3B1, 0x3B9, 0x0}},   {0x1FB4, {0x3AC, 0x3B9, 0x0}},
    {0x1FB6, {0x3B1, 0x342, 0x0}},   {0x1FB7, {0x3B1, 0x342, 0x3B9}},
    {0x1FBC, {0x3B1, 0x3B9, 0x0}},   {0x1FC2, {0x1F74, 0x3B9, 0x0}},
    {0x1FC3, {0x3B7, 0x3B9, 0x0}},   {0x1FC4, {0x3AE, 0x3B9, 0x0}},
    {0x1FC6, {0x3B7, 0x342, 0x0}},   {0x1FC7, {0x3B7, 0x342, 0x3B9}},
    {0x1FCC, {0x3B7, 0x3B9, 0x0}},   {0x1FD2, {0x3B9, 0x308, 0x300}},
    {0x1FD3, {0x3B9, 0x308, 0x301}}, {0x1FD6, {0x3B9, 0x342, 0x0}},
    {0x1FD7, {0x3B9, 0x308, 0x342}}, {0x1FE2, {0x3C5, 0x308, 0x300}},
    {0x1FE3, {0x3C5, 0x308, 0x301}}, {0x1FE4, {0x3C1, 0x313, 0x0}},
    {0x1FE6, {0x3C5, 0x342, 0x0}},   {0x1FE7, {0x3C5, 0x308, 0x342}},
    {0x1FF2, {0x1F7C, 0x3B9, 0x0}},  {0x1FF3, {0x3C9, 0x3B9, 0x0}},
    {0x1FF4, {0x3CE, 0x3B9, 0x0}},   {0x1FF6, {0x3C9, 0x342, 0x0}},
    {0x1FF7, {0x3C9, 0x342, 0x3B9}}, {0x1FFC, {0x3C9, 0x3B9, 0x0}},
    {0xFB00, {0x66, 0x66, 0x0}},     {0xFB01, {0x66, 0x69, 0x0}},
    {0xFB02, {0x66, 0x6C, 0x0}},     {0xFB03, {0x66, 0x66, 0x69}},
    {0xFB04, {0x66, 0x66, 0x6C}},    {0xFB05, {0x73, 0x74, 0x0}},
    {0xFB06, {0x73, 0x74, 0x0}},     {0xFB13, {0x574, 0x576, 0x0}},
    {0xFB14, {0x574, 0x565, 0x0}},   {0xFB15, {0x574, 0x56B, 0x0}},
    {0xFB16, {0x57E, 0x576, 0x0}},   {0xFB17, {0x574, 0x56D, 0x0}},
};

inline void AppendCaseFolded(uint32_t code, TextBuffer* out) {
  const auto append = [out](uint32_t folded) {
    char utf8[4];
    const uint32_t size = EncodeUtf8(folded, utf8);
    AppendText({utf8, size}, out);
  };
  const CaseFoldExpansion& expansion = FindLastEntry(kCaseFoldExpansions, code);
  if (expansion.first == code) {
    for (uint32_t folded : expansion.folded) {
      if (folded != 0) append(folded);
    }
    return;
  }
  const CaseFoldRun& run = FindLastEntry(kCaseFoldRuns, code);
  if (code >= run.first && code <= run.last &&
      (code - run.first) % run.stride == 0) {
    code += static_cast<uint32_t>(run.delta);
  }
  append(code);
}

// Runs the block pass over a source text. `normalized` has to outlive the
// results.
inline void RunBlockPass(std::string_view input, BlockPass* blocks,
                         std::string* normalized) {
  const std::string_view source = SkipByteOrderMark(input);
  if (blocks->Run(source)) return;
  NormalizeSource(source, normalized);
  blocks->Run(*normalized);
}

}  // namespace detail

// =============================================================================
// Parser and Renderer Classes
// =============================================================================

class BlockParser {
 public:
  Document Parse(std::string_view input) {
    detail::BlockPass blocks;
    std::string normalized;
    detail::RunBlockPass(input, &blocks, &normalized);
    return detail::DocumentBuilder(&blocks).Build();
  }
};

// Parses the text of a single paragraph or heading.
class InlineParser {
 public:
  // Nodes are added to `inline_pool`, without which nothing can be parsed. They
  // refer to a copy of the text in `string_storage`. If that is null, they
  // refer to the text itself, and numeric character references stay as they
  // are.
  explicit InlineParser(const LinkRefMap* link_refs = nullptr,
                        std::deque<std::pmr::string>* string_storage = nullptr,
                        std::pmr::vector<InlineNode>* inline_pool = nullptr)
      : string_storage_(string_storage), inline_pool_(inline_pool) {
    references_.UseMap(link_refs);
  }

  // Returns the ids of the outermost nodes.
  std::pmr::vector<InlineNodeId> Parse(std::string_view text) {
    if (inline_pool_ == nullptr || text.empty()) return {};
    if (text.size() > detail::kMaxSourceSize) std::abort();
    std::pmr::string padded;
    padded.reserve(1 + text.size() + detail::kPadding);
    padded.push_back(' ');
    padded.append(text);
    padded.append(detail::kPadding, ' ');
    std::pmr::string* copy = &padded;
    if (string_storage_ != nullptr) {
      copy = &string_storage_->emplace_back(std::move(padded));
    }
    detail::InlineBuilder builder(
        &references_, inline_pool_,
        string_storage_ != nullptr ? nullptr : text.data());
    const auto line_breaks = std::count(text.begin(), text.end(), '\n');
    builder.AddText(copy->data() + 1, static_cast<uint32_t>(text.size()),
                    static_cast<uint32_t>(line_breaks) + 1);
    builder.MarkTexts();
    return builder.BuildNext();
  }

 private:
  detail::ReferenceTable references_;
  std::deque<std::pmr::string>* string_storage_;
  std::pmr::vector<InlineNode>* inline_pool_;
};

class HtmlRenderer {
 public:
  std::pmr::string Render(const Document& doc) {
    const size_t text_size = doc.text != nullptr ? doc.text->size() : 0;
    const size_t node_count =
        doc.children.size() + doc.block_nodes.size() + doc.inline_nodes.size();
    detail::HtmlWriter html(text_size + 8 * node_count);
    detail::HtmlVisitor visitor(&html);
    detail::DocumentWalker<detail::HtmlVisitor>(doc, &visitor).Walk();
    return html.Finish();
  }
};

// =============================================================================
// Public API
// =============================================================================

// Parses Markdown and returns its AST, which does not refer to the input.
inline Document Parse(std::string_view input) {
  return BlockParser().Parse(input);
}

// Renders an AST as HTML.
inline std::pmr::string RenderHtml(const Document& doc) {
  return HtmlRenderer().Render(doc);
}

// Renders Markdown as HTML. The result is the same as RenderHtml(Parse(input)),
// but it is much faster because there is no AST.
inline std::pmr::string MarkdownToHtml(std::string_view input) {
  detail::BlockPass blocks;
  std::string normalized;
  detail::RunBlockPass(input, &blocks, &normalized);
  return detail::TapeRenderer(&blocks).Render();
}

// Returns a readable outline of an AST for debugging.
inline std::pmr::string DebugAst(const Document& doc, int indent = 0) {
  std::pmr::string result;
  detail::DebugVisitor visitor(indent, &result);
  visitor.Enter(doc);
  detail::DocumentWalker<detail::DebugVisitor>(doc, &visitor).Walk();
  return result;
}

}  // namespace markus

#endif  // MARKUS_H_
