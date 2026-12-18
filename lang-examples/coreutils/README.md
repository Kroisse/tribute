# Mini coreutils

Four command-line filters, each one source file that uses only public APIs:

| Tool | Usage | Exit code |
| ---- | ----- | --------- |
| [`grep.trb`](grep.trb) | `grep -F PATTERN` | 0 a line matched, 1 none did, 2 error |
| [`head.trb`](head.trb) | `head [-n COUNT]` | 0, or 1 on an error |
| [`wc.trb`](wc.trb) | `wc` | 0, or 1 on an error |
| [`uniq.trb`](uniq.trb) | `uniq -c` | 0, or 1 on an error |

They run on the native target only. Build the runtime sysroot once
(`cargo xtask runtime`), then compile and combine them like the tools they
are named after:

```bash
cargo run --locked -- compile lang-examples/coreutils/grep.trb -o target/grep
```

```bash
cargo run --locked -- compile lang-examples/coreutils/uniq.trb -o target/uniq
```

```bash
cargo run --locked -- compile lang-examples/coreutils/head.trb -o target/head
```

```bash
sort README.md | ./target/grep -F tribute | ./target/uniq -c | ./target/head -n 5
```

## How they are written

Each tool reads standard input as a stream of effects. `read_lines` performs
the operation `Lines::line` once for each line that `std::io::read_line`
returns, and the tool is a handler of `Lines`: `grep` prints the lines that
contain its pattern, `wc` adds each line to its counts, `uniq` compares each
line with the run before it, and `head` counts down. The handler carries its
state as parameters and installs itself again around the rest of the stream.

- **`become`.** There is no loop syntax. `read_lines`, the byte scans, and
  each handler arm continue with `become`, so a stream of any length runs in
  constant stack; the arm's `become` also keeps handlers from piling up, one
  per line.
- **Dropping the stream.** `head` stops by not resuming: once it has printed
  its last line, the rest of `read_lines` never runs and the tool exits
  without reading further input.
- **Arguments and exit code.** `std::env::args` returns the command line, and
  the `Int` that `main` returns is the exit code.

## What matches GNU

For the invocations in the table, standard output and the exit code are those
of GNU grep and GNU coreutils in the C locale, given input that
`std::io::read_line` passes through unchanged:

- The input is valid UTF-8, has no carriage return before a newline, and
  ends with a newline unless it is empty. `read_line` removes the line
  ending and rejects other encodings, so a tool cannot tell a final line
  without a newline from one with it. Input in another encoding is an input
  error: `grep` exits with 2 and the others with 1.
- For `grep`, the input holds no NUL byte either. GNU grep takes such input
  as binary and reports a match on standard error instead of printing the
  line; `grep.trb` prints it.
- `wc` prints the columns GNU prints when its input is a pipe. GNU chooses
  narrower columns for a regular file it can measure. A word is a run of
  bytes other than the ASCII space, tab, vertical tab, form feed, and
  carriage return; GNU decides this by the locale and its version, so
  counts of words that hold bytes other than printable ASCII can differ.
- Nothing is written to standard error. A usage or input error only sets the
  exit code.
- Options beyond the table are usage errors, including ones GNU accepts,
  such as `head -c`, `uniq` without `-c`, or `grep` without `-F`, whose
  pattern is a regular expression in GNU. `head` takes a `COUNT` of at most
  nine digits. Counts are `Nat` values.
- The argument after `grep -F` is always the pattern. GNU reads one that
  begins with `-` as an option. As in GNU, newlines in the pattern separate
  alternatives.

`tests/coreutils.rs` states the expected output of each case in GNU's format
and, where GNU grep and coreutils are installed, runs the same cases through
them, including inputs of a million lines. That comparison always runs on
Linux. Where another implementation holds the plain names, it looks for the
GNU tools under a `gnu` or `g` prefix, such as `gnuwc` or `gwc`.
