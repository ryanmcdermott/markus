# markus

Single-header C++20 Markdown parser that converts Markdown to HTML. Implements
the [CommonMark specification](https://spec.commonmark.org/) with zero external
dependencies, and is several times faster than
[cmark](https://github.com/commonmark/cmark), the C reference implementation.

## Features

- **Single Header**: Just include `markus.h` - no linking required
- **Zero Dependencies**: Uses only the C++20 standard library
- **CommonMark Compliant**: Passes the full CommonMark spec test suite (652 tests)
- **High Performance**: Data-oriented design with SIMD scanning ([comparison with cmark](#performance))
- **Full Unicode Support**: UTF-8 encoding/decoding, case folding, punctuation detection
- **AST Access**: Parse to an Abstract Syntax Tree for inspection or custom rendering
- **Google Style**: Clean, readable codebase following Google C++ Style Guide

## Performance

Throughput compared to cmark 0.31.1. The output is identical in all cases.

| Input | Size | cmark | `MarkdownToHtml` | `Parse` + `RenderHtml` |
|-------|-----:|------:|-----------------:|-----------------------:|
| [Pro Git](https://github.com/progit/progit), all languages | 11 MB | 169 MB/s | 1100 MB/s (**6.5x**) | 404 MB/s (**2.4x**) |
| Pro Git, English | 502 KB | 226 MB/s | 1346 MB/s (**6.0x**) | 647 MB/s (**2.9x**) |
| CommonMark spec | 205 KB | 103 MB/s | 694 MB/s (**6.8x**) | 339 MB/s (**3.3x**) |
| cmark's changelog | 79 KB | 95 MB/s | 901 MB/s (**9.5x**) | 267 MB/s (**2.8x**) |
| cmark's 25 [benchmark samples](https://github.com/commonmark/cmark/tree/master/bench/samples), average | | | **8.6x** | **3.8x** |
| The slowest of these samples | | | **2.8x** | **2.2x** |

Both libraries were compiled with GCC 13 at `-O3` and timed in one process on a
2.3 GHz Xeon virtual machine. Each number is the best of several runs; expect
yours to vary by several percent. The samples are repeated 200 times each, and
their average is the geometric mean.

`make bench` repeats this comparison on your machine. The first time, it
downloads Pro Git, which is also what cmark's own benchmark uses.

The command-line tool takes about 0.5 ms longer to start than cmark's. It is
slower for input below roughly 130 KB, and faster above that. Linking the C++
library statically avoids most of the delay (see [With Make](#with-make)).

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

### With Make

If you don't have Bazel, you can use the `Makefile` instead. It only needs a
C++20 compiler:

```bash
# Build the CLI tool
make

# Run the CLI tool
echo "# Hello" | ./main

# Rebuild it with another compiler or other flags
make clean
make CXX=clang++ CXXFLAGS=-O2

# With GCC: link the C++ library statically, so that the CLI tool starts faster
make clean
make LDFLAGS="-static-libstdc++ -static-libgcc"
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

The included `main.cc` provides a simple CLI for converting Markdown. If you
built it with Make, run `./main` instead of `bazel-bin/main`:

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

The test suite uses the official CommonMark spec tests, which are part of the
`commonmark-spec` submodule. Running them requires Python 3:

```bash
# With Make. This also builds the CLI tool and fetches the submodule if needed.
make test

# With Bazel
git submodule update --init
bazel build main
./run_tests.sh
```

There is also a fuzz test. It makes up documents and checks that markus converts
them like cmark does, with and without SIMD and by way of the AST, while
AddressSanitizer and UndefinedBehaviorSanitizer look for memory errors and the
like:

```bash
# Run for a minute
make fuzz

# Run longer, or repeat a run with the seed that it printed
make fuzz FUZZ_SECONDS=600
make fuzz FUZZ_SEED=1234567890
```

If a document fails, it is made as short as possible and printed. In some rare
cases cmark does not follow the specification. [`cmark.patch`](cmark.patch)
lists them, and fixes them in the copy of cmark that the test uses.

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

## Design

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
