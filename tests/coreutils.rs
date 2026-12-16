//! Product-level coverage for the mini coreutils in `lang-examples/coreutils`.
//!
//! Every case states the standard output and exit code expected of the tool,
//! written in GNU's output format, and
//! `tools_match_the_installed_gnu_tools_slow` runs the same cases through
//! the GNU tools themselves. Only that test shows the expectations to be
//! GNU's. It needs GNU grep and coreutils: it fails without them on Linux,
//! and reports that it compared nothing elsewhere.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const TOOLS: [&str; 4] = ["grep", "head", "wc", "uniq"];

/// Compile `tools` with the `tribute` binary into a new directory.
fn compile_tools(tools: &[&str]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("create coreutils test directory");
    for tool in tools {
        compile(tool, &dir.path().join(tool), false);
    }
    dir
}

fn compile(tool: &str, output: &Path, sanitize_address: bool) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_tribute"));
    command.arg("compile");
    if sanitize_address {
        command.arg("--sanitize=address");
    }
    let compiled = command
        .arg(format!("lang-examples/coreutils/{tool}.trb"))
        .arg("-o")
        .arg(output)
        .output()
        .expect("invoke tribute compile");
    assert!(
        compiled.status.success(),
        "{tool} compilation failed: exit={:?}; stderr={}",
        compiled.status,
        String::from_utf8_lossy(&compiled.stderr).trim(),
    );
}

/// Run `binary`, writing `stdin` to it. The second result is whether the
/// binary took all of `stdin`.
fn execute(mut command: Command, stdin: &[u8]) -> (Output, bool) {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("run the tool");
    let mut child_stdin = child.stdin.take().expect("tool stdin");
    let input = stdin.to_vec();
    let writer = std::thread::spawn(move || child_stdin.write_all(&input));
    let output = child.wait_with_output().expect("wait for the tool");
    let took_all = writer.join().expect("stdin writer panicked").is_ok();
    (output, took_all)
}

struct Case {
    tool: &'static str,
    args: Vec<&'static str>,
    stdin: String,
    stdout: String,
    code: i32,
    /// Whether GNU accepts this invocation with the same meaning. The tools
    /// take fewer options than GNU, GNU wc counts words by the locale, and
    /// GNU grep takes input that holds a NUL byte as binary.
    gnu: bool,
}

impl Case {
    fn new(
        tool: &'static str,
        args: &[&'static str],
        stdin: &str,
        stdout: &str,
        code: i32,
    ) -> Self {
        Self {
            tool,
            args: args.to_vec(),
            stdin: stdin.to_owned(),
            stdout: stdout.to_owned(),
            code,
            gnu: true,
        }
    }

    fn tribute_only(mut self) -> Self {
        self.gnu = false;
        self
    }

    fn name(&self) -> String {
        format!(
            "{} {:?} on {} bytes",
            self.tool,
            self.args,
            self.stdin.len()
        )
    }
}

const TEXT: &str = "apple pie\nbanana\nbanana\n\n\n  가나다\tx  \nbanana\napple\napple\napple\n";
const ASCII_TEXT: &str = "apple pie\nbanana\n\n  tab\tseparated  words \n";
const MILLION: u32 = 1_000_000;

fn numbered_lines(count: u32, line: impl Fn(u32) -> String) -> String {
    (1..=count).map(|n| line(n) + "\n").collect()
}

fn cases() -> Vec<Case> {
    let twelve = numbered_lines(12, |n| n.to_string());
    let million = numbered_lines(MILLION, |n| n.to_string());
    let million_matches: String = million
        .lines()
        .filter(|line| line.contains("99"))
        .map(|line| format!("{line}\n"))
        .collect();
    let million_bytes = million.len();
    // A thousand runs of a thousand equal lines.
    let runs = numbered_lines(MILLION, |n| ((n - 1) / 1000).to_string());
    let run_counts = numbered_lines(1000, |n| format!("{:>7} {}", 1000, n - 1));

    vec![
        Case::new("grep", &["-F", "an"], TEXT, "banana\nbanana\nbanana\n", 0),
        Case::new("grep", &["-F", "가나"], TEXT, "  가나다\tx  \n", 0),
        Case::new("grep", &["-F", "e p"], TEXT, "apple pie\n", 0),
        Case::new("grep", &["-F", ""], TEXT, TEXT, 0),
        // A newline in the pattern separates alternatives, and an empty
        // alternative matches every line.
        Case::new(
            "grep",
            &["-F", "pie\nzz\n나다"],
            TEXT,
            "apple pie\n  가나다\tx  \n",
            0,
        ),
        Case::new("grep", &["-F", "zz\nyy"], TEXT, "", 1),
        Case::new("grep", &["-F", "zz\n"], TEXT, TEXT, 0),
        Case::new("grep", &["-F", "\n"], TEXT, TEXT, 0),
        Case::new("grep", &["-F", "a.p"], TEXT, "", 1),
        Case::new("grep", &["-F", "zz"], TEXT, "", 1),
        Case::new("grep", &["-F", "a"], "", "", 1),
        Case::new("grep", &[], TEXT, "", 2),
        Case::new("grep", &["-F"], TEXT, "", 2),
        Case::new("grep", &["an"], TEXT, "", 2).tribute_only(),
        Case::new("grep", &["-F", "an", "extra"], TEXT, "", 2).tribute_only(),
        Case::new("grep", &["-F", "a"], "a\0b\nc\n", "a\0b\n", 0).tribute_only(),
        Case::new("grep", &["-F", "99"], &million, &million_matches, 0),
        Case::new(
            "head",
            &[],
            &twelve,
            &numbered_lines(10, |n| n.to_string()),
            0,
        ),
        Case::new("head", &["-n", "3"], TEXT, "apple pie\nbanana\nbanana\n", 0),
        Case::new("head", &["-n", "0"], TEXT, "", 0),
        Case::new("head", &["-n", "100"], TEXT, TEXT, 0),
        Case::new("head", &[], "", "", 0),
        Case::new("head", &["-n", "x"], TEXT, "", 1),
        Case::new("head", &["-n"], TEXT, "", 1),
        Case::new("head", &["-c", "3"], TEXT, "", 1).tribute_only(),
        Case::new("head", &["-n", "5"], &million, "1\n2\n3\n4\n5\n", 0),
        Case::new("wc", &[], ASCII_TEXT, "      4       6      42\n", 0),
        Case::new("wc", &[], "", "      0       0       0\n", 0),
        Case::new("wc", &[], TEXT, "     10      10      67\n", 0).tribute_only(),
        Case::new("wc", &["-l"], ASCII_TEXT, "", 1).tribute_only(),
        Case::new(
            "wc",
            &[],
            &million,
            &format!("{MILLION} {MILLION} {million_bytes}\n"),
            0,
        ),
        Case::new(
            "uniq",
            &["-c"],
            TEXT,
            "      1 apple pie\n      2 banana\n      2 \n      1   가나다\tx  \n      1 banana\n      3 apple\n",
            0,
        ),
        Case::new("uniq", &["-c"], "", "", 0),
        Case::new(
            "uniq",
            &["-c"],
            "a\0b\na\0b\na\0c\n",
            "      2 a\0b\n      1 a\0c\n",
            0,
        ),
        Case::new("uniq", &[], TEXT, "", 1).tribute_only(),
        Case::new("uniq", &["-c"], &runs, &run_counts, 0),
        Case::new(
            "uniq",
            &["-c"],
            &million,
            &numbered_lines(MILLION, |n| format!("{:>7} {n}", 1)),
            0,
        ),
    ]
}

fn run_tool(binaries: &Path, case: &Case) -> Output {
    let mut command = Command::new(binaries.join(case.tool));
    command.args(&case.args);
    execute(command, case.stdin.as_bytes()).0
}

#[test]
fn tools_print_the_expected_output_slow() {
    let binaries = compile_tools(&TOOLS);
    for case in cases() {
        let output = run_tool(binaries.path(), &case);
        assert_eq!(output.status.code(), Some(case.code), "{}", case.name());
        assert_eq!(
            String::from_utf8_lossy(&output.stderr),
            "",
            "{}",
            case.name()
        );
        assert!(
            output.stdout == case.stdout.as_bytes(),
            "{} printed {:?}",
            case.name(),
            String::from_utf8_lossy(&output.stdout[..output.stdout.len().min(400)]),
        );
    }
}

/// The GNU implementation of `tool` on this machine: the tool itself where
/// GNU is the system's, or its prefixed name where it is installed beside
/// another one, `gnu` on Ubuntu and `g` elsewhere.
fn gnu_tool(tool: &str) -> Option<PathBuf> {
    [format!("gnu{tool}"), format!("g{tool}"), tool.to_owned()]
        .into_iter()
        .map(PathBuf::from)
        .find(|candidate| {
            Command::new(candidate)
                .arg("--version")
                .output()
                .is_ok_and(|version| String::from_utf8_lossy(&version.stdout).contains("(GNU "))
        })
}

#[test]
fn tools_match_the_installed_gnu_tools_slow() {
    let missing: Vec<&str> = TOOLS
        .into_iter()
        .filter(|tool| gnu_tool(tool).is_none())
        .collect();
    if !missing.is_empty() {
        if cfg!(target_os = "linux") {
            panic!("GNU {missing:?} not found; this comparison needs GNU grep and coreutils");
        }
        eprintln!("GNU {missing:?} not found: compared nothing with GNU");
        return;
    }

    let binaries = compile_tools(&TOOLS);
    for case in cases().into_iter().filter(|case| case.gnu) {
        let ours = run_tool(binaries.path(), &case);
        let mut command = Command::new(gnu_tool(case.tool).expect("checked above"));
        // The C locale compares and prints bytes.
        command.env("LC_ALL", "C").args(&case.args);
        let (gnu, _) = execute(command, case.stdin.as_bytes());
        assert_eq!(
            ours.status.code(),
            gnu.status.code(),
            "{}: exit code",
            case.name()
        );
        assert!(
            ours.stdout == gnu.stdout,
            "{}: GNU printed {:?}",
            case.name(),
            String::from_utf8_lossy(&gnu.stdout[..gnu.stdout.len().min(400)]),
        );
    }
}

/// `head` drops the rest of the line stream once it has printed its lines,
/// so it exits without reading the rest of a large input.
#[test]
fn head_stops_reading_after_its_last_line() {
    let input = numbered_lines(MILLION, |n| n.to_string());
    let binaries = compile_tools(&["head"]);
    let mut command = Command::new(binaries.path().join("head"));
    command.args(["-n", "2"]);
    let (output, took_all) = execute(command, input.as_bytes());

    assert_eq!(output.status.code(), Some(0));
    assert_eq!(output.stdout, b"1\n2\n");
    assert!(!took_all, "head read all {} bytes", input.len());
}

/// An input `read_line` rejects ends each tool with its error exit code.
#[test]
fn invalid_encoding_is_an_input_error() {
    let binaries = compile_tools(&TOOLS);
    for (tool, args, code) in [
        ("grep", vec!["-F", "a"], 2),
        ("head", vec![], 1),
        ("wc", vec![], 1),
        ("uniq", vec!["-c"], 1),
    ] {
        let mut command = Command::new(binaries.path().join(tool));
        command.args(args);
        let (output, _) = execute(command, b"a\n\xff\n");
        assert_eq!(output.status.code(), Some(code), "{tool}");
    }
}

#[test]
fn tools_use_only_public_source_apis() {
    for tool in TOOLS {
        let source = std::fs::read_to_string(format!("lang-examples/coreutils/{tool}.trb"))
            .expect("tool source");
        for marker in ["__tribute_", "extern "] {
            assert!(!source.contains(marker), "{tool} contains {marker:?}");
        }
    }
}

/// The handler loops and the dropped line stream of `head` release what they
/// allocate.
#[test]
fn tools_run_clean_under_address_sanitizer() {
    let dir = tempfile::tempdir().expect("create coreutils ASan test directory");
    for case in cases()
        .into_iter()
        .filter(|case| case.stdin.len() == TEXT.len() && case.code == 0)
    {
        let binary = dir.path().join(format!("{}-asan", case.tool));
        if !binary.exists() {
            compile(case.tool, &binary, true);
        }
        let mut command = Command::new(&binary);
        command.args(&case.args);
        let (output, _) = execute(command, case.stdin.as_bytes());
        assert_eq!(
            output.status.code(),
            Some(case.code),
            "{}: stderr={}",
            case.name(),
            String::from_utf8_lossy(&output.stderr).trim(),
        );
        assert_eq!(output.stdout, case.stdout.as_bytes(), "{}", case.name());
    }
}
