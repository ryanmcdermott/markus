# markus

Vibe coded single-header C++20 Markdown parser that converts Markdown 
to HTML. Implements the [CommonMark specification](https://spec.commonmark.org/) 
with zero external dependencies.

_Vibe coded with Claude Opus 4.5_

> [!CAUTION]
> DO NOT USE IN PRODUCTION. This is completely vibe coded and has not undergone
any reviews for memory safety.

## Features

- **Single Header**: Just include `markus.h` - no linking required
- **Zero Dependencies**: Uses only the C++20 standard library
- **CommonMark Compliant**: Passes the full CommonMark spec test suite (655 tests)
- **High Performance**: Data-oriented design with SIMD scanning; faster than cmark ([numbers](#performance))
- **Full Unicode Support**: UTF-8 encoding/decoding, case folding, punctuation detection
- **AST Access**: Parse to an Abstract Syntax Tree for inspection or custom rendering
- **Google Style**: Clean, readable codebase following Google C++ Style Guide

## Quick Start

### Basic Usage

```cpp
#include <iostream>

#include "markus.h"

int main() {
    std::string markdown = "# Hello, World!\n\nThis is **bold** and *italic*.";
    std::cout << markus::MarkdownToHtml(markdown);
    return 0;
}
```

Output:
```html
<h1>Hello, World!</h1>
<p>This is <strong>bold</strong> and <em>italic</em>.</p>
```

### AST Access

```cpp
#include <iostream>

#include "markus.h"

int main() {
    std::string markdown = "# Title\n\nParagraph with [a link](https://example.com).";

    // Parse to AST
    markus::Document doc = markus::Parse(markdown);

    // Inspect the AST
    std::cout << markus::DebugAst(doc);

    // Render to HTML
    std::cout << markus::RenderHtml(doc);

    return 0;
}
```

## API Reference

### Core Functions

| Function | Description |
|----------|-------------|
| `markus::MarkdownToHtml(input)` | Convert Markdown string to HTML |
| `markus::Parse(input)` | Parse Markdown to AST (returns `Document`) |
| `markus::RenderHtml(doc)` | Render AST to HTML |
| `markus::DebugAst(doc)` | Get a debug string representation of the AST |

### AST Node Types

#### Block Nodes
| Type | Description |
|------|-------------|
| `Document` | Root node containing all blocks |
| `Paragraph` | Text paragraph |
| `Heading` | ATX heading (levels 1-6) |
| `ThematicBreak` | Horizontal rule (`---`, `***`, `___`) |
| `CodeBlock` | Fenced or indented code block |
| `HtmlBlock` | Raw HTML block |
| `BlockQuote` | Block quotation |
| `List` | Ordered or unordered list |
| `ListItem` | Item within a list |

#### Inline Nodes
| Type | Description |
|------|-------------|
| `Text` | Plain text content |
| `SoftBreak` | Line break within a paragraph |
| `HardBreak` | Explicit line break (`<br />`) |
| `Code` | Inline code span |
| `Emphasis` | Emphasized text (`*text*` or `_text_`) |
| `Strong` | Strong emphasis (`**text**` or `__text__`) |
| `Link` | Hyperlink |
| `Image` | Image |
| `HtmlInline` | Raw inline HTML |

## Building

### With Bazel

```bash
# Build the library and CLI tool
bazel build main

# Run the CLI tool
echo "# Hello" | bazel-bin/main
```

### With Other Build Systems

Since markus is a header-only library, simply add `markus.h` to your include 
path and ensure you're compiling with C++20 support:

```bash
# GCC/Clang
g++ -std=c++20 -O2 your_program.cc -o your_program

# MSVC
cl /std:c++20 /O2 your_program.cc
```

## Command-Line Tool

The included `main.cc` provides a simple CLI for converting Markdown:

```bash
# Convert Markdown from stdin to HTML
echo "**bold** text" | bazel-bin/main
# Output: <p><strong>bold</strong> text</p>

# Print the AST instead of HTML
echo "# Title" | bazel-bin/main --ast
# Output:
# Document
#   Heading (level 1)
#     Text: "Title"
```

## Testing

The test suite uses the official CommonMark spec tests:

```bash
# Run all 655 CommonMark spec tests
./run_tests.sh
```

## Supported Markdown Features

### Block Elements
- ATX headings (`# H1` through `###### H6`)
- Setext headings (underlined with `===` or `---`)
- Paragraphs
- Block quotes (`>`)
- Ordered lists (`1.`, `2)`, etc.)
- Unordered lists (`-`, `*`, `+`)
- Fenced code blocks (`` ``` `` or `~~~`)
- Indented code blocks
- Thematic breaks (`---`, `***`, `___`)
- Raw HTML blocks

### Inline Elements
- Emphasis (`*italic*` or `_italic_`)
- Strong emphasis (`**bold**` or `__bold__`)
- Code spans (`` `code` ``)
- Links (`[text](url)` and `[text][ref]`)
- Images (`![alt](url)`)
- Autolinks (`<https://example.com>`)
- Hard line breaks (trailing spaces or `\`)
- HTML entities (`&amp;`, `&#123;`, `&#x7B;`)
- Raw inline HTML
- Backslash escapes

### Link References

```markdown
[link text][ref]

[ref]: https://example.com "Optional Title"
```

## Performance

Throughput in MB/s, compared to cmark 0.31.1 (`cmark_markdown_to_html`), with
identical output:

| Input | Size | cmark | `MarkdownToHtml` | `Parse` + `RenderHtml` |
|-------|-----:|------:|-----------------:|-----------------------:|
| [Pro Git](https://github.com/progit/progit), all languages | 11 MB | 166 | 1075 (6.5x) | 366 (2.3x) |
| Pro Git, English | 502 KB | 208 | 1355 (6.5x) | 635 (2.9x) |
| CommonMark spec | 205 KB | 98 | 682 (7.0x) | 337 (3.3x) |
| cmark's changelog | 79 KB | 91 | 968 (10.6x) | 268 (2.8x) |

On cmark's 25 [benchmark samples](https://github.com/commonmark/cmark/tree/master/bench/samples),
each repeated 200 times, `MarkdownToHtml` is 3.1x to 24x as fast as cmark (9.2x
on average), and `Parse` + `RenderHtml` 2.0x to 11x (3.8x on average).

Both libraries were compiled with GCC 13 at `-O3` and timed in one process on a
2.3 GHz Xeon virtual machine; expect results to vary by several percent. The
command-line tool also has to start up and read its input, which takes longer
than converting a small file does.

The implementation is data oriented:

- **Flat Tapes**: Blocks and inline elements are 16-byte records in arrays, in document order, that refer to the source by 32-bit offsets
- **Linear Passes**: Lines, blocks, inlines and output are separate passes over these arrays; nothing is recursive
- **No AST Unless Asked**: `MarkdownToHtml` renders straight from the tapes, and `Parse` builds the AST from the same ones
- **SIMD Scanning**: Finds the interesting characters 16 or 64 at a time with SSE2 or NEON; define `MARKUS_NO_SIMD` for portable code
- **Few Allocations**: Working memory starts on the stack and is reused; results use `std::pmr::get_default_resource()`
- **Compact Node Storage**: AST nodes use 32-bit IDs instead of pointers

## Unicode Support

- Full UTF-8 encoding and decoding
- Unicode-aware case folding for link label matching
- Unicode punctuation detection (P and S categories)
- Unicode whitespace handling (Zs category)

## Requirements

- C++20 compiler (GCC 10+, Clang 10+, MSVC 2019+)
- Standard library with `<memory_resource>` support

## License

MIT License - see [LICENSE.md](LICENSE.md)

## Acknowledgments

- [CommonMark](https://commonmark.org/) for the Markdown specification
- [cmark](https://github.com/commonmark/cmark) for the reference implementation and test suite
