//! End-to-end tests for the native (Cranelift) compilation pipeline.
//!
//! These tests compile `.trb` source to native binaries, link them,
//! and run the resulting executables to verify the full pipeline works.
//!
//! Tests that overlap with other e2e test files (e2e_add, e2e_ability_core)
//! are kept there; this file contains native-specific tests for features
//! like tuples, enums, pattern matching, and recursion. Tests that check the
//! same program on the Wasm target as well use
//! `common::assert_output_on_both_targets`.

use crate::common;

#[cfg(unix)]
use common::compile_and_run_native_with_closed_stdin;
use common::{
    assert_native_output, assert_output_on_both_targets,
    assert_output_on_both_targets_with_native_asan, compile_and_run_native,
    compile_and_run_native_asan, compile_and_run_native_with_stdin,
};

fn std_io_read_line_program() -> &'static str {
    r#"
use std::abilities::Throw
use std::io::{Error, Io, print_line, read_line}

fn read_or_error() ->{Io} String {
    handle read_line() {
        do line { line }
        op Throw::throw(error) {
            case error {
                Error::EndOfFile -> "eof"
                Error::InvalidEncoding -> "invalid"
                Error::System(_) -> "system"
            }
        }
    }
}

fn main() ->{Io} Nil {
    print_line(read_or_error())
}
"#
}

#[test]
fn test_native_simple_literal() {
    let output = compile_and_run_native("simple_literal.trb", "fn main() -> Nil { }");
    assert!(
        output.status.success(),
        "Native binary exited with non-zero status: {:?}\nstderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn named_local_operator_prints_three() {
    let source = format!(
        r#"{}
fn apply(f: fn(Int, Int) ->{{e}} Int, x: Int, y: Int) ->{{e}} Int {{ f(x, y) }}
fn main() ->{{std::io::Io}} Nil {{
    let add = (Int::+)
    let alias = add
    std::io::print_line(apply(alias, +1, +2).to_string)
}}
"#,
        common::PRINT_EXTERNS,
    );
    let output = compile_and_run_native("named_local_operator.trb", &source);
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, b"3\n");
}

#[test]
fn local_lambdas_that_need_cps_control_strengthen_their_callers() {
    // Each lambda is called at a pure row, but its body calls a definition
    // whose worker is Cps: a row-polymorphic function, a pure function that
    // calls one, a field modifier, another such lambda, or a function
    // declared later that is strengthened for the same reason.
    let output = compile_and_run_native(
        "local_lambda_cps_callers.trb",
        r#"
use std::io::{Io, print_line}

struct Name { text: String }

fn app(x: a, f: fn(a) ->{e} a) ->{e} a { f(x) }
fn bang(s: String) -> String { app(s, fn(t) t <> "!") }
fn text_of(name: Name) -> String { name.text }

fn before() -> String {
    let call = fn(s: String) after(s)
    call("order")
}

fn after(s: String) -> String {
    let inner = fn(t: String) app(t, fn(u) u <> "!")
    inner(s)
}

fn main() ->{Io} Nil {
    print_line(before())
    let direct = fn(s: String) app(s, fn(t) t <> "!")
    print_line(direct("row"))
    let through_pure = fn(s: String) bang(s)
    print_line(through_pure("pure"))
    let nested = fn() direct("nested")
    print_line(nested())
    let modify = fn(n: Name) n.text::modify(fn(t) t <> "!")
    print_line(text_of(modify(Name { text: "field" })))
}
"#,
    );
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "order!\nrow!\npure!\nnested!\nfield!\n"
    );
}

#[test]
fn named_direct_both_reaches_native_execution() {
    let source = format!(
        r#"{}
fn apply(f: fn(Int, Int) ->{{e}} Int, x: Int, y: Int) ->{{e}} Int {{ f(x, y) }}
fn pure(f: fn(Int, Int) ->{{}} Int) ->{{}} Int {{ f(+3, +4) }}
fn main() ->{{std::io::Io}} Nil {{
    std::io::print_line(pure((Int::+)).to_string)
    std::io::print_line(apply((Int::+), +1, +2).to_string)
}}
"#,
        common::PRINT_EXTERNS,
    );
    let output = compile_and_run_native("named_direct_operator.trb", &source);
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, b"7\n3\n");
}

#[test]
fn test_native_arithmetic() {
    assert_native_output(
        "arithmetic.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    print_line({{ 10 + 20 + 3 }}.to_string)
}
"#,
        "33",
    );
}

#[test]
fn test_native_path_keywords() {
    assert_native_output(
        "path_keywords.trb",
        r#"
use std::io::{Io, print_line}

fn base() -> Nat { 1 }

mod outer {
    pub fn own() -> Nat { 10 }

    pub mod inner {
        use super::own
        pub fn sum() -> Nat { pkg::base() + own() + self::local() }
        fn local() -> Nat { 100 }
    }
}

fn main() ->{Io} Nil {
    print_line(self::outer::inner::sum().to_string)
}
"#,
        "111",
    );
}

#[test]
fn test_native_extern_c_in_module_links_by_declared_name() {
    let output = compile_and_run_native(
        "extern_c_in_module.trb",
        r#"
use std::io::{Io, print_line}

mod ffi {
    pub extern "C" fn __tribute_print_float(value: Float) -> Nil
}

fn main() ->{Io} Nil {
    ffi::__tribute_print_float(7.5)
}
"#,
    );
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "7.5");
}

#[test]
fn test_native_user_enum_shadows_prelude_type() {
    assert_native_output(
        "user_option.trb",
        r#"
use std::io::{Io, print_line}

enum Option(a) {
    None,
    Some(a)
}

fn wrap(x: Nat) -> Option(Nat) {
    .Some(x)
}

fn main() ->{Io} Nil {
    case wrap(5) {
        .Some(n) -> print_line(n.to_string)
        .None -> print_line(0.to_string)
    }
}
"#,
        "5",
    );
}

#[test]
fn test_native_shadowed_prelude_type_by_package_path() {
    assert_native_output(
        "shadowed_option_path.trb",
        r#"
use std::io::{Io, print_line}

enum Option(a) {
    None,
    Some(a)
}

fn mine(x: Nat) -> Option(Nat) { .Some(x) }

fn theirs(x: Nat) -> std::Option(Nat) { std::Option::Some(x) }

fn main() ->{Io} Nil {
    case theirs(1) {
        std::Option::Some(n) -> print_line(n.to_string)
        std::Option::None -> print_line(0.to_string)
    }
    case mine(2) {
        .Some(n) -> print_line(n.to_string)
        .None -> print_line(0.to_string)
    }
}
"#,
        "1\n2",
    );
}

#[test]
fn test_native_user_function_beside_prelude_function_of_the_same_path() {
    assert_native_output(
        "user_option_map.trb",
        r#"
use std::io::{Io, print_line}

pub mod Option {
    pub fn map(x: Nat) -> Nat { x + 1 }
}

fn main() ->{Io} Nil {
    print_line(Option::map(1).to_string)
    let doubled = .Some(3).std::Option::map(fn(n) { n * 2 })
    case doubled {
        .Some(n) -> print_line(n.to_string)
        .None -> print_line(0.to_string)
    }
}
"#,
        "2\n6",
    );
}

#[test]
fn test_native_function_call() {
    assert_native_output(
        "function_call.trb",
        r#"
use std::io::{Io, print_line}

fn add(a: Nat, b: Nat) -> Nat {
    a + b
}

fn main() ->{Io} Nil {
    print_line(add(10, 20).to_string)
}
"#,
        "30",
    );
}

#[test]
fn test_native_generic_specializations_distinguish_same_spelled_source_types() {
    assert_native_output(
        "generic_same_spelled_source_types.trb",
        r#"
use std::io::{Io, print_line}

pub mod A {
    pub struct Thing { pub value: Nat }
}

pub mod B {
    pub struct Thing { pub value: Nat }
}

fn keep(value: a) -> a {
    value
}

fn accept_a(_value: A::Thing) -> Nil {}
fn accept_b(_value: B::Thing) -> Nil {}

fn main() ->{Io} Nil {
    accept_a(keep(A::Thing { value: 1 }))
    accept_b(keep(B::Thing { value: 2 }))
    print_line(3.to_string)
}
"#,
        "3",
    );
}

#[test]
fn test_native_nested_generic_types_keep_declaration_identity() {
    assert_native_output(
        "nested_generic_nominal_identity.trb",
        r#"
use std::io::{Io, print_line}

pub mod A {
    pub struct Token(a) {}

    pub fn tag(_value: Token(Nat)) -> Nat {
        1
    }
}

pub mod B {
    pub struct Token(a) {}

    pub fn tag(_value: Token(Nat)) -> Nat {
        12
    }
}

fn main() ->{Io} Nil {
    let a = A::Token {}
    let b = B::Token {}
    print_line(a.tag().to_string)
    print_line(b.tag().to_string)
}
"#,
        "1\n12",
    );
}

#[test]
fn test_native_let_binding() {
    assert_native_output(
        "let_binding.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    let a = 10
    let b = 20
    print_line({ a + b }.to_string)
}
"#,
        "30",
    );
}

#[test]
fn test_native_list_literal_evaluates_left_to_right_once() {
    assert_native_output(
        "list_literal_order.trb",
        r#"
use std::io::{Io, print_line}

fn mark(value: Nat) ->{Io} Nat {
    print_line(value.to_string)
    value
}

fn main() ->{Io} Nil {
    let values = [mark(1), mark(2), mark(3)]
    case values {
        [] -> Nil
        [head, ..tail] -> print_line(head.to_string)
    }
}
"#,
        "1\n2\n3\n1",
    );
}

#[test]
fn test_native_list_empty_exact_and_rest_patterns() {
    assert_native_output(
        "list_patterns.trb",
        r#"
use std::io::{Io, print_line}

fn classify(values: List(Nat)) -> Nat {
    case values {
        [] -> 0
        [only] -> only
        [first, second] -> first + second
        [head, ..tail] -> head
    }
}

fn main() ->{Io} Nil {
    print_line(classify([]).to_string)
    print_line(classify([4]).to_string)
    print_line(classify([5, 6]).to_string)
    print_line(classify([7, 8, 9]).to_string)
}
"#,
        "0\n4\n11\n7",
    );
}

/// An exhaustive tuple case without a catch-all lowers its last arm without
/// a pattern test; that arm must still destructure its fields.
#[test]
fn test_native_tuple_case_without_catch_all() {
    assert_native_output(
        "tuple_case_without_catch_all.trb",
        r#"
use std::io::{Io, print_line}

enum Item {
    Number(Nat),
    Empty,
}

fn value(pair: #(Item, Bool)) -> Nat {
    case pair {
        #(.Empty, _) -> 0
        #(.Number(n), True) -> n
        #(.Number(n), False) -> n + 100
    }
}

fn main() ->{Io} Nil {
    print_line(value(#(.Empty, True)).to_string)
    print_line(value(#(.Number(4), True)).to_string)
    print_line(value(#(.Number(5), False)).to_string)
}
"#,
        "0\n4\n105",
    );
}

/// Each arm of a case over a nested variant runs only for its own values.
#[test]
fn test_native_nested_variant_case() {
    assert_native_output(
        "nested_variant_case.trb",
        r#"
use std::io::{Io, print_line}

fn pick(o: Option(Bool)) -> Nat {
    case o {
        .None -> 0
        .Some(True) -> 1
        .Some(False) -> 2
    }
}

fn main() ->{Io} Nil {
    print_line(pick(.None).to_string)
    print_line(pick(.Some(True)).to_string)
    print_line(pick(.Some(False)).to_string)
}
"#,
        "0\n1\n2",
    );
}

/// Brace-form struct patterns match fields by name, in any order and with
/// `..`, in `case` and in `let`; positional struct patterns read the same
/// fields.
#[test]
fn test_native_struct_patterns() {
    assert_native_output(
        "struct_patterns.trb",
        r#"
use std::io::{Io, print_line}

struct Point { x: Nat, y: Bool }

fn pick(p: Point) -> Nat {
    case p {
        Point { y: True, .. } -> 100
        Point { y: False, x } -> x
    }
}

fn first(p: Point) -> Nat {
    let Point { y: _, x } = p
    x
}

fn positional(p: Point) -> Nat {
    case p {
        Point(x, True) -> x + 1
        Point(x, False) -> x
    }
}

fn main() ->{Io} Nil {
    print_line(pick(Point { x: 1, y: True }).to_string)
    print_line(pick(Point { x: 2, y: False }).to_string)
    print_line(first(Point { x: 3, y: True }).to_string)
    print_line(positional(Point { x: 4, y: True }).to_string)
}
"#,
        "100\n2\n3\n5",
    );
}

/// Named-field variants are matched by name, and a nested literal field
/// selects the arm.
#[test]
fn test_native_named_variant_patterns() {
    assert_native_output(
        "named_variant_patterns.trb",
        r#"
use std::io::{Io, print_line}

enum Shape {
    Circle(Nat),
    Rect { width: Nat, tall: Bool },
}

fn size(shape: Shape) -> Nat {
    case shape {
        .Circle(radius) -> radius
        .Rect { tall: True, width } -> width + 10
        .Rect { width, tall: False } -> width
    }
}

fn main() ->{Io} Nil {
    print_line(size(.Circle(1)).to_string)
    print_line(size(.Rect(2, True)).to_string)
    print_line(size(.Rect(3, False)).to_string)
}
"#,
        "1\n12\n3",
    );
}

/// Generic struct patterns use the monomorphized layout.
#[test]
fn test_native_generic_struct_pattern() {
    assert_native_output(
        "generic_struct_pattern.trb",
        r#"
use std::io::{Io, print_line}

struct Pair(a, b) { left: a, right: b }

fn second(pair: Pair(Nat, Nat)) -> Nat {
    let Pair { right, .. } = pair
    right
}

fn main() ->{Io} Nil {
    print_line(second(Pair { left: 1, right: 2 }).to_string)
}
"#,
        "2",
    );
}

/// Generic named-field variants use the monomorphized enum layout, and a
/// brace-form pattern nests inside a positional one.
#[test]
fn test_native_generic_named_variant_pattern() {
    assert_native_output(
        "generic_named_variant_pattern.trb",
        r#"
use std::io::{Io, print_line}

struct Point { x: Nat, y: Nat }

enum Wrap(a) {
    Box { value: a, tagged: Bool },
    Empty,
}

fn get(w: Wrap(Nat)) -> Nat {
    case w {
        .Box { tagged: True, value } -> value + 10
        .Box { value, .. } -> value
        .Empty -> 0
    }
}

fn nested(o: Option(Point)) -> Nat {
    case o {
        .Some(Point { y, .. }) -> y
        .None -> 0
    }
}

fn main() ->{Io} Nil {
    print_line(get(.Box(1, True)).to_string)
    print_line(get(.Box(2, False)).to_string)
    print_line(get(.Empty).to_string)
    print_line(nested(.Some(Point { x: 3, y: 4 })).to_string)
}
"#,
        "11\n2\n0\n4",
    );
}

/// Record literals construct named-field variants with fields written in any
/// order, including generic variants, and patterns read them back by name.
#[test]
fn test_native_named_variant_records() {
    assert_native_output(
        "named_variant_records.trb",
        r#"
use std::io::{Io, print_line}

enum Shape {
    Dot(Nat),
    Rect { width: Nat, tall: Bool },
}

enum Wrap(a) {
    Box { value: a, tagged: Bool },
    Empty,
}

fn size(shape: Shape) -> Nat {
    case shape {
        .Dot(n) -> n
        .Rect { tall: True, width } -> width + 10
        .Rect { width, tall: False } -> width
    }
}

fn get(w: Wrap(Nat)) -> Nat {
    case w {
        .Box { tagged: True, value } -> value + 100
        .Box { value, .. } -> value
        .Empty -> 0
    }
}

fn main() ->{Io} Nil {
    print_line(size(.Rect { tall: True, width: 7 }).to_string)
    print_line(size(.Rect { width: 3, tall: False }).to_string)
    print_line(get(.Box { tagged: True, value: 1 }).to_string)
    print_line(get(.Box { value: 2, tagged: False }).to_string)
}
"#,
        "17\n3\n101\n2",
    );
}

/// Guarded arms after the last unguarded arm of an exhaustive case never
/// run; the case compiles with scalar and managed results. The native binary
/// runs under ASan.
#[test]
fn test_guarded_arms_after_coverage() {
    let code = r#"
fn count(flag: Bool, n: Nat) -> Nat {
    case flag {
        True -> 1
        False -> 2
        _ && n > 0 -> 3
    }
}

fn wrap(flag: Bool, n: Nat) -> Option(Nat) {
    case flag {
        True -> .Some(n)
        False -> .None
        _ && n > 0 -> .Some(0)
    }
}

fn show(value: Option(Nat)) ->{std::io::Io} Nil {
    case value {
        .Some(n) -> std::io::print_line(n.to_string)
        .None -> std::io::print_line(0.to_string)
    }
}

fn main() ->{std::io::Io} Nil {
    std::io::print_line(count(True, 1).to_string)
    std::io::print_line(count(False, 1).to_string)
    show(wrap(True, 7))
    show(wrap(False, 7))
}
"#;
    assert_output_on_both_targets_with_native_asan(
        "guarded_arms_after_coverage.trb",
        code,
        "1\n2\n7\n0",
    );
}

/// Literal patterns match what their type's `==` finds equal: String by
/// contents regardless of rope shape, Bytes by contents, Float by `oeq`
/// (`-0.0` matches `0.0`, NaN matches nothing), Rune by code point, and `Nil`
/// always.
#[test]
fn test_literal_patterns() {
    let code = r#"
fn s(x: String) -> Nat {
    case x {
        "abc" -> 1
        "" -> 2
        _ -> 0
    }
}
fn by(x: Bytes) -> Nat {
    case x {
        b"ab" -> 1
        b"" -> 2
        _ -> 0
    }
}
fn f(x: Float) -> Nat {
    case x {
        1.5 -> 1
        0.0 -> 2
        _ -> 0
    }
}
fn r(x: Rune) -> Nat {
    case x {
        ?a -> 1
        ?\n -> 2
        _ -> 0
    }
}
fn n(x: Nil) -> Nat {
    case x {
        Nil -> 7
    }
}
fn t(x: #(Nil, String)) -> Nat {
    case x {
        #(Nil, "a") -> 1
        #(Nil, _) -> 0
    }
}
fn main() ->{std::io::Io} Nil {
    std::io::print_line(s("abc").to_string)
    std::io::print_line(s("ab" <> "c").to_string)
    std::io::print_line(s("").to_string)
    std::io::print_line(s("x").to_string)
    std::io::print_line(by(b"a" <> b"b").to_string)
    std::io::print_line(by(b"").to_string)
    std::io::print_line(by(b"abc").to_string)
    std::io::print_line(f(1.5).to_string)
    std::io::print_line(f(-0.0).to_string)
    std::io::print_line(f(0.0 / 0.0).to_string)
    std::io::print_line(r(?a).to_string)
    std::io::print_line(r(?\n).to_string)
    std::io::print_line(r(?b).to_string)
    std::io::print_line(n(Nil).to_string)
    std::io::print_line(t(#(Nil, "a")).to_string)
    std::io::print_line(t(#(Nil, "b")).to_string)
}
"#;
    assert_output_on_both_targets(
        "literal_patterns.trb",
        code,
        "1\n1\n2\n0\n1\n2\n0\n1\n2\n0\n1\n2\n0\n7\n1\n0",
    );
}

/// A lone `..` matches a constructor whatever its fields hold, and a lone
/// list rest may take a trailing comma.
#[test]
fn test_native_lone_rest_patterns() {
    assert_native_output(
        "lone_rest_patterns.trb",
        r#"
use std::io::{Io, print_line}

enum Shape {
    Circle { radius: Nat },
    Rect { width: Nat, tall: Bool },
}

fn kind(shape: Shape) -> Nat {
    case shape {
        .Circle { .. } -> 1
        .Rect { .., } -> 2
    }
}

fn count(xs: List(Nat)) -> Nat {
    case xs {
        [] -> 0
        [..rest,] -> 1
    }
}

fn main() ->{Io} Nil {
    print_line(kind(.Circle { radius: 3 }).to_string)
    print_line(kind(.Rect { width: 1, tall: True }).to_string)
    print_line(count([4, 5]).to_string)
}
"#,
        "1\n2\n1",
    );
}

/// A case over an enum spelled through a `use` import or by its short name
/// inside its module lowers without a fallthrough.
#[test]
fn test_native_case_over_enum_spelled_by_another_name() {
    assert_native_output(
        "enum_spelled_by_another_name.trb",
        r#"
use std::io::{Io, print_line}

mod shapes {
    pub enum Shape { Dot(Nat), Other }

    pub fn inner(shape: Shape) -> Nat {
        case shape {
            .Dot(n) -> n
            .Other -> 0
        }
    }
}

use shapes::Shape

fn outer(shape: Shape) -> Nat {
    case shape {
        Shape::Dot(n) -> n + 10
        shapes::Shape::Other -> 1
    }
}

fn main() ->{Io} Nil {
    print_line(shapes::inner(Shape::Dot(7)).to_string)
    print_line(outer(.Dot(7)).to_string)
    print_line(outer(shapes::Shape::Other).to_string)
}
"#,
        "7\n17\n1",
    );
}

#[test]
fn test_native_short_lists_skip_nested_pattern_observation() {
    assert_native_output(
        "list_nested_pattern_safety.trb",
        r#"
use std::io::{Io, print_line}

enum Item {
    Number(Nat),
}

fn exact(values: List(Item)) -> Nat {
    case values {
        [.Number(first), .Number(second)] -> first + second
        _ -> 9
    }
}

fn prefix(values: List(Item)) -> Nat {
    case values {
        [.Number(first), .Number(second), ..tail] -> first + second
        _ -> 8
    }
}

fn main() ->{Io} Nil {
    print_line(exact([]).to_string)
    print_line(exact([.Number(1)]).to_string)
    print_line(prefix([]).to_string)
    print_line(prefix([.Number(1)]).to_string)
}
"#,
        "9\n9\n8\n8",
    );
}

#[test]
fn test_native_list_constructor_patterns_bind_payloads() {
    assert_native_output(
        "list_constructor_bindings.trb",
        r#"
use std::io::{Io, print_line}

enum Item { Number(Nat), Nested(Item), Other }

fn exact(values: List(Item)) -> Nat {
    case values {
        [.Number(first), .Number(second)] -> first + second
        _ -> 9
    }
}

fn prefix(values: List(Item)) -> Nat {
    case values {
        [.Number(first), .Number(second), ..tail] -> first + second + exact(tail)
        _ -> 8
    }
}

fn nested(values: List(List(Item))) -> Nat {
    case values {
        [[.Nested(.Number(value)), ..], ..] -> value
        _ -> 0
    }
}

fn main() ->{Io} Nil {
    print_line(exact([.Number(3), .Number(4)]).to_string)
    print_line(exact([.Number(3), .Number(4), .Number(5)]).to_string)
    print_line(exact([.Other, .Number(4)]).to_string)
    print_line(exact([.Number(3), .Other]).to_string)
    print_line(prefix([.Number(1), .Number(2), .Number(3), .Number(4)]).to_string)
    print_line(prefix([.Number(1), .Number(2)]).to_string)
    print_line(prefix([.Other, .Number(2)]).to_string)
    print_line(prefix([.Number(1), .Other]).to_string)
    print_line(nested([[.Nested(.Number(6))]]).to_string)
    print_line(nested([]).to_string)
    print_line(nested([[]]).to_string)
    print_line(nested([[.Nested(.Other)]]).to_string)
    print_line(nested([[.Other]]).to_string)
}
"#,
        "7\n9\n9\n9\n10\n12\n8\n8\n6\n0\n0\n0\n0",
    );
}

#[test]
fn test_native_list_generic_constructor_payloads_and_tails_survive_owners() {
    let output = compile_and_run_native_asan(
        "list_generic_constructor_ownership.trb",
        r#"
use std::io::{Io, print_line}

enum Boxed(a) { Box(a), EmptyBox }

fn first_or(values: List(Boxed(a)), fallback: a) -> a {
    case values {
        [.Box(value), ..] -> value
        _ -> fallback
    }
}

fn tail(values: List(Boxed(String))) -> List(Boxed(String)) {
    case values {
        [.Box(value), ..rest] -> rest
        _ -> []
    }
}

fn saved_tail(label: String) -> List(Boxed(String)) {
    tail([.Box(label), .Box(label <> "!")])
}

fn main() ->{Io} Nil {
    let original = [.Box("first"), .Box("second")]
    let rest = tail(original)
    print_line(first_or(rest, "missing"))
    print_line(first_or(original, "missing"))
    let saved = first_or([.Box("kept" <> "!")], "missing")
    print_line(saved)
    print_line(first_or(saved_tail("tail"), "missing"))
    print_line(first_or([.EmptyBox], "empty"))
    print_line(first_or([], "short"))
    case first_or([.Box(42)], 0) {
        42 -> print_line("generic")
        _ -> print_line("wrong")
    }
}
"#,
    );
    assert!(
        output.status.success(),
        "ASan constructor-pattern ownership run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).trim(),
        "second\nfirst\nkept!\ntail!\nempty\nshort\ngeneric"
    );
}

#[test]
fn test_native_list_tail_order_and_persistence() {
    assert_native_output(
        "list_tail_persistence.trb",
        r#"
use std::io::{Io, print_line}

fn tail(values: List(Nat)) -> List(Nat) {
    case values {
        [] -> []
        [head, ..tail] -> tail
    }
}

fn head_or_zero(values: List(Nat)) -> Nat {
    case values {
        [] -> 0
        [head, ..tail] -> head
    }
}

fn main() ->{Io} Nil {
    let original = [4, 5, 6]
    let rest = tail(original)
    let last = tail(rest)
    print_line(head_or_zero(original).to_string)
    print_line(head_or_zero(rest).to_string)
    print_line(head_or_zero(last).to_string)
}
"#,
        "4\n5\n6",
    );
}

#[test]
fn test_native_list_as_pattern_binds_the_whole_sequence() {
    assert_native_output(
        "list_as_pattern.trb",
        r#"
use std::io::{Io, print_line}

fn observe(values: List(Nat)) -> Nat {
    case values {
        [head, ..tail] as whole -> case whole {
            [first, second] -> head * 100 + first * 10 + second
            _ -> 0
        }
        [] -> 9
    }
}

fn main() ->{Io} Nil {
    print_line(observe([]).to_string)
    print_line(observe([2, 3]).to_string)
}
"#,
        "9\n223",
    );
}

#[test]
fn test_native_list_retains_reference_elements_and_shared_tails() {
    let output = compile_and_run_native_asan(
        "list_reference_ownership.trb",
        r#"
use std::io::{Io, print_line}

fn tail(values: List(String)) -> List(String) {
    case values {
        [] -> []
        [head, ..tail] -> tail
    }
}

fn head_or_empty(values: List(String)) -> String {
    case values {
        [] -> ""
        [head, ..tail] -> head
    }
}

fn main() ->{Io} Nil {
    let original = ["first", "second"]
    let rest = tail(original)
    print_line(head_or_empty(rest))
    print_line(head_or_empty(original))
}
"#,
    );
    assert!(
        output.status.success(),
        "ASan list ownership run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).trim(),
        "second\nfirst"
    );
}

#[test]
fn test_native_list_prepend_builds_dynamic_strings_recursively() {
    assert_native_output(
        "list_dynamic_string_prepend.trb",
        r#"
use std::io::{Io, print_line}

fn build(token: String, remaining: Nat) -> List(String) {
    case remaining {
        0 -> []
        _ -> List::prepend(token, build(token <> "!", remaining - 1))
    }
}

fn join(values: List(String)) -> String {
    case values {
        [] -> ""
        [head, ..tail] -> head <> join(tail)
    }
}

fn main() ->{Io} Nil {
    print_line(join(build("x", 3)))
}
"#,
        "xx!x!!",
    );
}

#[test]
fn test_native_list_float_exact_pattern_has_typed_empty_fallback() {
    assert_native_output(
        "list_float_pattern.trb",
        r#"
fn only_or_default(values: List(Float)) -> Float {
    case values {
        [value] -> value
        _ -> 9.5
    }
}

fn main() -> Nil {
    __tribute_print_float(only_or_default([]))
    __tribute_print_float(only_or_default([1.25]))
}
"#,
        "9.5\n1.25",
    );
}

#[test]
fn test_native_generic_specializations_distinguish_builtin_and_source_list() {
    assert_native_output(
        "generic_builtin_and_source_list.trb",
        r#"
use std::io::{Io, print_line}

enum List(a) {
    SourceList(a),
}

fn keep(value: a) -> a {
    value
}

fn builtin_value() -> Nat {
    case keep([1]) {
        [value] -> value
        _ -> 0
    }
}

fn source_value(value: List(Nat)) -> Nat {
    2
}

fn main() ->{Io} Nil {
    let source = source_value(keep(.SourceList(2)))
    print_line({ builtin_value() + source }.to_string)
}
"#,
        "3",
    );
}

#[test]
fn test_native_source_list_prepend_function_is_not_treated_as_intrinsic() {
    assert_native_output(
        "source_list_prepend_function.trb",
        r#"
use std::io::{Io, print_line}

pub mod List {
    pub fn prepend(value: Nat, tail: Nat) -> Nat {
        value + tail
    }
}

fn main() ->{Io} Nil {
    print_line(List::prepend(20, 22).to_string)
}
"#,
        "42",
    );
}

#[test]
fn test_native_list_namespace_aliases_and_source_shadowing() {
    assert_native_output(
        "list_namespace.trb",
        include_str!("../fixtures/list_namespace.trb"),
        "42\n3\n4\n7",
    );
}

// =============================================================================
// Intermediate Feature Tests
// =============================================================================

#[test]
fn test_native_case_expression() {
    assert_native_output(
        "case_expression.trb",
        r#"
use std::io::{Io, print_line}

fn classify(n: Nat) -> Nat {
    case n {
        0 -> 0
        1 -> 1
        _ -> 2
    }
}

fn main() ->{Io} Nil {
    print_line(classify(5).to_string)
}
"#,
        "2",
    );
}

#[test]
fn test_native_struct() {
    assert_native_output(
        "struct.trb",
        r#"
use std::io::{Io, print_line}

struct Point { x: Nat, y: Nat }

fn main() ->{Io} Nil {
    let p = Point { x: 10, y: 20 }
    print_line(p.x().to_string)
}
"#,
        "10",
    );
}

#[test]
fn test_native_closure() {
    assert_native_output(
        "closure.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    let a = 10
    let f = fn(x) { x + a }
    print_line(f(32).to_string)
}
"#,
        "42",
    );
}

#[test]
fn test_native_enum_case() {
    assert_native_output(
        "enum_case.trb",
        r#"
use std::io::{Io, print_line}

enum Shape {
    Circle(Nat),
    Square(Nat),
}

fn area(s: Shape) -> Nat {
    case s {
        .Circle(r) -> r * r
        .Square(side) -> side * side
    }
}

fn main() ->{Io} Nil {
    print_line(area(.Circle(5)).to_string)
}
"#,
        "25",
    );
}

/// Test enum with empty variants (no fields).
#[test]
fn test_native_enum_empty_variants() {
    assert_native_output(
        "enum_empty.trb",
        r#"
use std::io::{Io, print_line}

enum Color {
    Red,
    Green,
    Blue,
}

fn to_num(c: Color) -> Nat {
    case c {
        .Red -> 1
        .Green -> 2
        .Blue -> 3
    }
}

fn main() ->{Io} Nil {
    print_line(to_num(.Green).to_string)
}
"#,
        "2",
    );
}

/// Test enum with mixed variant arities (Option-like).
#[test]
fn test_native_enum_option_like() {
    assert_native_output(
        "enum_option.trb",
        r#"
use std::io::{Io, print_line}

enum Maybe {
    Just(Nat),
    Nothing,
}

fn maybe_unwrap(m: Maybe, default: Nat) -> Nat {
    case m {
        .Just(x) -> x
        .Nothing -> default
    }
}

fn main() ->{Io} Nil {
    print_line(maybe_unwrap(.Just(42), 0).to_string)
    print_line(maybe_unwrap(.Nothing, 99).to_string)
}
"#,
        "42\n99",
    );
}

#[test]
fn test_native_recursion() {
    assert_native_output(
        "recursion.trb",
        r#"
use std::io::{Io, print_line}

fn fibonacci(n: Nat) -> Nat {
    case n {
        0 -> 0
        1 -> 1
        _ -> fibonacci(n - 1) + fibonacci(n - 2)
    }
}

fn main() ->{Io} Nil {
    print_line(fibonacci(10).to_string)
}
"#,
        "55",
    );
}

#[test]
fn test_native_tuple_create_and_match() {
    assert_native_output(
        "tuple_create_match.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    let t = #(1, 2)
    let #(a, b) = t
    print_line({ a + b }.to_string)
}
"#,
        "3",
    );
}

/// Regression test for #980: a constructor pattern inside a tuple, directly
/// and nested in a list, projects the tuple field at its layout type.
#[test]
fn test_native_tuple_constructor_pattern() {
    assert_native_output(
        "tuple_constructor_pattern.trb",
        r#"
use std::io::{Io, print_line}

enum Item { Number(Nat), Empty }

fn first(p: #(Item, Nat)) -> Nat {
    case p {
        #(.Number(x), y) -> x + y
        _ -> 0
    }
}

fn sum(items: List(#(Item, Nat))) -> Nat {
    case items {
        [] -> 0
        [#(.Number(x), y), ..rest] -> x + y + sum(rest)
        [_, ..rest] -> 100 + sum(rest)
    }
}

fn main() ->{Io} Nil {
    print_line(first(#(.Number(1), 2)).to_string)
    print_line(first(#(.Empty, 5)).to_string)
    print_line(sum([#(.Number(10), 1), #(.Empty, 2), #(.Number(3), 4)]).to_string)
}
"#,
        "3\n0\n118",
    );
}

/// Regression test for #548: Bool case expression always took the first branch.
#[test]
fn test_native_bool_case() {
    assert_native_output(
        "bool_case.trb",
        r#"
use std::io::{Io, print_line}

fn pick(b: Bool) -> Nat {
    case b {
        True -> 10
        False -> 42
    }
}

fn main() ->{Io} Nil {
    print_line(pick(True).to_string)
    print_line(pick(False).to_string)
}
"#,
        "10\n42",
    );
}

/// Test short-circuit evaluation for &&.
#[test]
fn test_native_short_circuit_and() {
    assert_native_output(
        "short_circuit_and.trb",
        r#"
use std::io::{Io, print_line}

fn bool_to_nat(b: Bool) -> Nat {
    case b {
        True -> 1
        False -> 0
    }
}

fn main() ->{Io} Nil {
    print_line(bool_to_nat(False && True).to_string)
    print_line(bool_to_nat(True && True).to_string)
    print_line(bool_to_nat(True && False).to_string)
}
"#,
        "0\n1\n0",
    );
}

/// Test short-circuit evaluation for ||.
#[test]
fn test_native_short_circuit_or() {
    assert_native_output(
        "short_circuit_or.trb",
        r#"
use std::io::{Io, print_line}

fn bool_to_nat(b: Bool) -> Nat {
    case b {
        True -> 1
        False -> 0
    }
}

fn main() ->{Io} Nil {
    print_line(bool_to_nat(True || False).to_string)
    print_line(bool_to_nat(False || True).to_string)
    print_line(bool_to_nat(False || False).to_string)
}
"#,
        "1\n1\n0",
    );
}

/// Test that short-circuit && does not evaluate rhs when lhs is false.
/// If rhs were evaluated, the side effect would appear in the output.
#[test]
fn test_native_short_circuit_and_skips_rhs() {
    assert_native_output(
        "short_circuit_and_side_effect.trb",
        r#"
use std::io::{Io, print_line}

fn side_effect() ->{Io} Bool {
    print_line(99.to_string)
    True
}

fn main() ->{Io} Nil {
    case False && side_effect() {
        True -> print_line(1.to_string)
        False -> print_line(0.to_string)
    }
}
"#,
        "0",
    );
}

/// Test that short-circuit || does not evaluate rhs when lhs is true.
#[test]
fn test_native_short_circuit_or_skips_rhs() {
    assert_native_output(
        "short_circuit_or_side_effect.trb",
        r#"
use std::io::{Io, print_line}

fn side_effect() ->{Io} Bool {
    print_line(99.to_string)
    False
}

fn main() ->{Io} Nil {
    case True || side_effect() {
        True -> print_line(1.to_string)
        False -> print_line(0.to_string)
    }
}
"#,
        "1",
    );
}

/// Test enum destructuring with mixed-type fields.
/// Regression test: each pattern binding must get a fresh type variable.
#[test]
fn test_native_enum_mixed_type_fields() {
    assert_native_output(
        "enum_mixed_fields.trb",
        r#"
use std::io::{Io, print_line}

enum Tree {
    Leaf(Nat),
    Branch(Tree, Tree, Nat),
}

fn sum(t: Tree) -> Nat {
    case t {
        .Leaf(n) -> n
        .Branch(left, right, len) -> sum(left) + sum(right) + len
    }
}

fn main() ->{Io} Nil {
    let t = .Branch(.Leaf(1), .Branch(.Leaf(2), .Leaf(3), 0), 0)
    print_line(sum(t).to_string)
}
"#,
        "6",
    );
}

// =============================================================================
// String / print_line Tests
// =============================================================================

#[test]
fn test_native_print_line() {
    let output = compile_and_run_native(
        "print_line.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    print_line("Hello, World!")
}
"#,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "exit={:?}, stdout='{}', stderr='{}'",
        output.status,
        stdout,
        stderr,
    );
    assert_eq!(stdout.trim(), "Hello, World!");
}

#[test]
fn test_native_string_escape_sequences() {
    let output = compile_and_run_native(
        "string_escape.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    print_line("a\tb\nc")
}
"#,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "exit={:?}, stderr='{}'",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(stdout, "a\tb\nc\n");
}

#[test]
fn test_native_string_escape_hex() {
    // \x41 = 'A', \x42 = 'B'
    let output = compile_and_run_native(
        "string_escape_hex.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    print_line("\x41\x42\x43")
}
"#,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "exit={:?}, stderr='{}'",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(stdout.trim(), "ABC");
}

#[test]
fn test_native_block_string_literal_strips_indentation() {
    let output = compile_and_run_native(
        "block_string_literal.trb",
        r##"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    print_line(s#"
        SELECT *
          FROM t\tx
        "#)
}
"##,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "exit={:?}, stderr='{}'",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(stdout, "SELECT *\n  FROM t\tx\n");
}

#[test]
fn test_native_string_escape_unicode() {
    // \u{41} = 'A', \u{E9} = 'é', \u{1F600} = '😀' (outside the BMP)
    let output = compile_and_run_native(
        "string_escape_unicode.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    print_line("\u{41}\u{E9}\u{1F600}")
}
"#,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "exit={:?}, stderr='{}'",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(stdout.trim(), "Aé😀");
}

#[test]
fn test_native_numeric_literal_separators_exponents_and_suffixes() {
    let output = compile_and_run_native(
        "numeric_literal_forms.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    print_line(Int::to_string(1_000i + 2e3i + +0xFF))
    print_line(Int::to_string(-1e3 + +0b1010_1010))
}
"#,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "exit={:?}, stderr='{}'",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(stdout.trim(), "3255\n-830");
}

#[test]
fn test_native_print_line_empty() {
    let output = compile_and_run_native(
        "print_line_empty.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    print_line("")
}
"#,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "exit={:?}, stdout='{}', stderr='{}'",
        output.status,
        stdout,
        stderr,
    );
    // Empty string + newline
    assert_eq!(stdout, "\n");
}

#[test]
fn test_native_print_line_multiple() {
    let output = compile_and_run_native(
        "print_line_multi.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    print_line("Hello")
    print_line("World")
}
"#,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "exit={:?}, stdout='{}', stderr='{}'",
        output.status,
        stdout,
        stderr,
    );
    assert_eq!(stdout, "Hello\nWorld\n");
}

#[test]
fn test_native_std_io_prints_dynamic_strings() {
    let output = compile_and_run_native(
        "std_io_dynamic_print.trb",
        r#"
use std::io::{print, print_line}

fn message() -> String {
    "Hello" <> ", World"
}

fn main() ->{std::io::Io} Nil {
    print(message())
    print_line("!")
}
"#,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "exit={:?}, stdout='{}', stderr='{}'",
        output.status,
        stdout,
        stderr,
    );
    assert_eq!(stdout, "Hello, World!\n");
}

#[test]
fn test_string_equality() {
    assert_output_on_both_targets(
        "string_equality.trb",
        r#"
fn bool_text(value: Bool) -> String {
    case value {
        True -> "1"
        False -> "0"
    }
}

fn check(value: Bool) ->{std::io::Io} Nil {
    std::io::print_line(bool_text(value))
}

fn main() ->{std::io::Io} Nil {
    check("same" == "same")
    check("same" != "different")
    check("" == String::empty())
    check("" != "x")
    check("안녕🌍" == "안녕🌍")
    check("안녕🌍" != "안녕🌎")
    let ab = "a" <> "b"
    check("ab" == ab)

    let left_prefix = "a" <> "b"
    let left_shape = left_prefix <> "c"
    let right_suffix = "b" <> "c"
    let right_shape = "a" <> right_suffix
    check(left_shape == right_shape)

    let shared = "shared"
    let shared_twice = shared <> shared
    check(shared_twice == "sharedshared")

    let flat = "abcd"
    let two_leaves = "ab" <> "cd"
    let three_leaf_suffix = "bc" <> "d"
    let three_leaves = "a" <> three_leaf_suffix
    check(flat == two_leaves)
    check(flat == three_leaves)

    let boundaries_left = "ab" <> "cdef"
    let boundaries_prefix = "a" <> "bc"
    let boundaries_right = boundaries_prefix <> "def"
    check(boundaries_left == boundaries_right)

    let empty_end_suffix = "abcd" <> ""
    let empty_ends = "" <> empty_end_suffix
    let empty_middle_prefix = "ab" <> ""
    let empty_middle = empty_middle_prefix <> "cd"
    check(empty_ends == empty_middle)

    let shared_part = "xy"
    let repeated_suffix = shared_part <> shared_part
    let repeated_left = shared_part <> repeated_suffix
    let repeated_prefix = "x" <> "yxy"
    let repeated_right = repeated_prefix <> "xy"
    check(repeated_left == repeated_right)

    let unicode_suffix = "녕" <> "🌍"
    let unicode_rope = "안" <> unicode_suffix
    check("안녕🌍" == unicode_rope)

    check("short" != "shorter")
    check("xbc" != "abc")
    check("axc" != "abc")
    check("abx" != "abc")

    check("abc" != "axc")
    check("a" != "a")
    check("a" == "b")
    check(flat != flat)
}
"#,
        "1\n1\n1\n1\n1\n1\n1\n1\n1\n1\n1\n1\n1\n1\n1\n1\n1\n1\n1\n1\n0\n0\n0",
    );
}

#[test]
fn test_string_equality_prelude_uses_direct_leaf_and_cursor_spans() {
    let prelude = include_str!("../../lib/std/prelude.trb");
    let equality_start = prelude
        .find("fn cursors_equal")
        .expect("String equality cursor helper");
    let equality_end = prelude[equality_start..]
        .find("// =============================================================================")
        .map(|offset| equality_start + offset)
        .expect("end of String module");
    let equality = &prelude[equality_start..equality_end];

    assert!(equality.contains("Bytes::range_equal"));
    assert!(!equality.contains("bytes_equal_at"));
    assert!(!equality.contains(".get_or_panic("));
    assert!(!equality.contains(".to_bytes()"));

    let operator_start = equality
        .find("pub fn (==)")
        .expect("String equality operator");
    let operator_end = equality[operator_start..]
        .find("/// Return the logical complement")
        .map(|offset| operator_start + offset)
        .expect("end of String equality operator");
    let operator = &equality[operator_start..operator_end];
    assert!(operator.contains("Leaf(left_bytes)"));
    assert!(operator.contains("Leaf(right_bytes)"));
    let compact_operator: String = operator.chars().filter(|c| !c.is_whitespace()).collect();
    assert!(compact_operator.contains("Bytes::range_equal(left_bytes,0,right_bytes,0,len)"));
    assert_eq!(
        operator.matches("Bytes::range_equal").count(),
        1,
        "Leaf/Leaf should make exactly one full-span comparison"
    );
    assert!(
        !operator.contains("Cursor"),
        "Leaf/Leaf direct path must not construct cursors"
    );
    assert_eq!(
        operator.matches("rope_equal(left, right)").count(),
        2,
        "only Branch-containing cases should use the cursor fallback"
    );
}

#[test]
fn test_native_string_equality_does_not_collide_with_user_string_cursor() {
    assert_native_output(
        "string_cursor_name.trb",
        r#"
use std::io::{Io, print_line}

enum StringCursor {
    UserCursor(Nat),
    EmptyCursor,
}

fn bool_to_nat(value: Bool) -> Nat {
    case value {
        True -> 1
        False -> 0
    }
}

fn main() ->{Io} Nil {
    let cursor = .UserCursor(7)
    case cursor {
        .UserCursor(value) -> print_line(value.to_string)
        .EmptyCursor -> print_line(0.to_string)
    }
    print_line(bool_to_nat("leaf" == "leaf").to_string)
    let rope = "ro" <> "pe"
    print_line(bool_to_nat(rope == "rope").to_string)
}
"#,
        "7\n1\n1",
    );
}

#[test]
fn test_native_std_io_read_line_contract() {
    for (name, stdin, expected) in [
        ("empty", b"\n".as_slice(), "\n"),
        ("crlf", b"hello\r\n".as_slice(), "hello\n"),
        ("partial", b"partial".as_slice(), "partial\n"),
    ] {
        let output = compile_and_run_native_with_stdin(
            &format!("std_io_read_line_{name}.trb"),
            std_io_read_line_program(),
            stdin,
        );
        assert!(
            output.status.success(),
            "{name}: exit={:?}, stderr='{}'",
            output.status,
            String::from_utf8_lossy(&output.stderr),
        );
        assert_eq!(String::from_utf8_lossy(&output.stdout), expected, "{name}");
    }
}

#[test]
fn test_native_std_io_read_line_preserves_buffered_input() {
    let output = compile_and_run_native_with_stdin(
        "std_io_read_line_buffered.trb",
        r#"
use std::abilities::Throw
use std::io::{Error, Io, print_line, read_line}

fn read_or_error() ->{Io} String {
    handle read_line() {
        do line { line }
        op Throw::throw(error) {
            case error {
                Error::EndOfFile -> "eof"
                Error::InvalidEncoding -> "invalid"
                Error::System(_) -> "system"
            }
        }
    }
}

fn main() ->{Io} Nil {
    print_line(read_or_error())
    print_line(read_or_error())
}
"#,
        b"first\nsecond\n",
    );
    assert!(
        output.status.success(),
        "exit={:?}, stderr='{}'",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout), "first\nsecond\n");
}

#[test]
fn test_native_std_io_accepts_large_stdin() {
    let mut stdin = vec![b'x'; 256 * 1024];
    stdin.push(b'\n');
    let output = compile_and_run_native_with_stdin(
        "std_io_read_line_large.trb",
        std_io_read_line_program(),
        &stdin,
    );
    assert!(
        output.status.success(),
        "exit={:?}, stderr='{}'",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(output.stdout, stdin);
}

#[test]
fn test_native_std_io_read_line_errors() {
    for (name, stdin, expected) in [
        ("eof", b"".as_slice(), "eof\n"),
        ("invalid", b"\xff\n".as_slice(), "invalid\n"),
    ] {
        let output = compile_and_run_native_with_stdin(
            &format!("std_io_read_line_{name}.trb"),
            std_io_read_line_program(),
            stdin,
        );
        assert!(
            output.status.success(),
            "{name}: exit={:?}, stderr='{}'",
            output.status,
            String::from_utf8_lossy(&output.stderr),
        );
        assert_eq!(String::from_utf8_lossy(&output.stdout), expected, "{name}");
    }
}

#[cfg(unix)]
#[test]
fn test_native_std_io_read_line_system_error() {
    let output = compile_and_run_native_with_closed_stdin(
        "std_io_read_line_system.trb",
        std_io_read_line_program(),
    );
    assert!(
        output.status.success(),
        "exit={:?}, stderr='{}'",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout), "system\n");
}

#[test]
fn test_native_string_as_function_arg() {
    let output = compile_and_run_native(
        "string_arg.trb",
        r#"
use std::io::{Io, print_line}

fn greet(name: String) ->{Io} Nil {
    print_line(name)
}

fn main() ->{Io} Nil {
    greet("Tribute")
}
"#,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "exit={:?}, stdout='{}', stderr='{}'",
        output.status,
        stdout,
        stderr,
    );
    assert_eq!(stdout.trim(), "Tribute");
}

#[test]
fn test_native_string_dedup_rodata() {
    // Same string literal used twice should work (rodata deduplication)
    let output = compile_and_run_native(
        "string_dedup.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    print_line("echo")
    print_line("echo")
}
"#,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "exit={:?}, stdout='{}', stderr='{}'",
        output.status,
        stdout,
        stderr,
    );
    assert_eq!(stdout, "echo\necho\n");
}

// =============================================================================
// UFCS Tests — prelude module methods resolvable from user code (#577)
// =============================================================================

#[test]
fn test_native_ufcs_string_len() {
    // s.len() should resolve to String::len via TDNR
    let output = compile_and_run_native(
        "ufcs_string_len.trb",
        r#"
fn main() -> Nil {
    let s = "Hello"
    let _ = s.len()
}
"#,
    );
    assert!(
        output.status.success(),
        "s.len() UFCS should compile and run; exit={:?}\nstderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
fn test_native_ufcs_method_disambiguation() {
    // String::len and Bytes::len both register under "len" — receiver type disambiguates.
    // to_bytes is called via fully-qualified name to keep the test focused on len disambiguation.
    let output = compile_and_run_native(
        "ufcs_method_disambiguation.trb",
        r#"
fn main() -> Nil {
    let s = "hello"
    let bs = String::to_bytes(s)
    let _ = s.len()
    let _ = bs.len()
}
"#,
    );
    assert!(
        output.status.success(),
        "String::len and Bytes::len should disambiguate by receiver type; exit={:?}\nstderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
fn test_native_ufcs_chained() {
    // Chained UFCS: s.to_bytes().len() requires post-solve deferred method resolution
    // because to_bytes() return type is inferred after constraint solving
    let output = compile_and_run_native(
        "ufcs_chained.trb",
        r#"
fn main() -> Nil {
    let s = "hello"
    let _ = s.to_bytes().len()
}
"#,
    );
    assert!(
        output.status.success(),
        "chained UFCS s.to_bytes().len() should compile and run; exit={:?}\nstderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
fn test_native_ufcs_triple_chain() {
    // 3-level chained UFCS with user-defined types: each step's return type must be
    // inferred via post-solve deferred resolution before the next step can resolve.
    let output = compile_and_run_native(
        "ufcs_triple_chain.trb",
        r#"
struct Foo { value: Nat }
struct Bar { value: Nat }
struct Baz { value: Nat }

pub mod Foo {
    use super::Bar

    pub fn to_bar(f: Foo) -> Bar { Bar { value: f.value + 1 } }
}

pub mod Bar {
    use super::Baz

    pub fn to_baz(b: Bar) -> Baz { Baz { value: b.value + 1 } }
}

pub mod Baz {
    pub fn get_value(b: Baz) -> Nat { b.value }
}

fn main() -> Nil {
    let f = Foo { value: 10 }
    let _ = f.to_bar().to_baz().get_value()
}
"#,
    );
    assert!(
        output.status.success(),
        "3-level chained UFCS should compile and run; exit={:?}\nstderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
fn test_native_ufcs_chained_multi_arg() {
    // Chained UFCS where an intermediate method takes multiple arguments.
    // Regression test for #582: extra arguments were dropped during codegen.
    let output = compile_and_run_native(
        "ufcs_chained_multi_arg.trb",
        r#"
struct Pair { x: Nat, y: Nat }
struct Triple { x: Nat, y: Nat, z: Nat }

pub mod Pair {
    use super::Triple

    pub fn extend(p: Pair, z: Nat) -> Triple {
        Triple { x: p.x, y: p.y, z: z }
    }
}

pub mod Triple {
    pub fn sum(t: Triple) -> Nat { t.x + t.y + t.z }
    pub fn scale(t: Triple, factor: Nat) -> Triple {
        Triple { x: t.x * factor, y: t.y * factor, z: t.z * factor }
    }
}

fn main() -> Nil {
    let p = Pair { x: 1, y: 2 }
    let _ = p.extend(3).scale(10).sum()
}
"#,
    );
    assert!(
        output.status.success(),
        "chained UFCS with multi-arg method should compile and run; exit={:?}\nstderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
fn test_native_ufcs_chained_multi_arg_user_defined() {
    // Chained UFCS with user-defined types where intermediate methods have extra args.
    let output = compile_and_run_native(
        "ufcs_chained_multi_arg_user.trb",
        r#"
struct Pair { x: Nat, y: Nat }
struct Triple { x: Nat, y: Nat, z: Nat }

pub mod Pair {
    use super::Triple

    pub fn extend(p: Pair, z: Nat) -> Triple {
        Triple { x: p.x, y: p.y, z: z }
    }
}

pub mod Triple {
    pub fn sum(t: Triple) -> Nat { t.x + t.y + t.z }
}

fn main() -> Nil {
    let p = Pair { x: 1, y: 2 }
    let _ = p.extend(3).sum()
}
"#,
    );
    assert!(
        output.status.success(),
        "chained UFCS with multi-arg user-defined method should compile and run; exit={:?}\nstderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
}

// =========================================================================
// Bytes literal tests
// =========================================================================

#[test]
fn test_native_bytes_literal_basic() {
    let output = compile_and_run_native(
        "bytes_lit_basic.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    let bs = b"hello"
    print_line(String::from_bytes(bs))
}
"#,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "exit={:?}, stderr='{}'",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(stdout.trim(), "hello");
}

#[test]
fn test_native_bytes_literal_empty() {
    let output = compile_and_run_native(
        "bytes_lit_empty.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    let bs = b""
    print_line(String::from_bytes(bs))
}
"#,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "exit={:?}, stderr='{}'",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(stdout, "\n");
}

#[test]
fn test_native_bytes_literal_escape_sequences() {
    let output = compile_and_run_native(
        "bytes_lit_escape.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    let bs = b"a\tb\nc"
    print_line(String::from_bytes(bs))
}
"#,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "exit={:?}, stderr='{}'",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(stdout, "a\tb\nc\n");
}

#[test]
fn test_native_bytes_literal_raw() {
    // Raw bytes: backslash is literal, not an escape
    let output = compile_and_run_native(
        "bytes_lit_raw.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    let bs = rb"\n\t"
    print_line(String::from_bytes(bs))
}
"#,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "exit={:?}, stderr='{}'",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(stdout.trim(), r"\n\t");
}

#[test]
fn test_native_bytes_literal_len() {
    assert_native_output(
        "bytes_lit_len.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    let bs = b"hello"
    print_line(bs.len().to_string)
}
"#,
        "5",
    );
}

#[test]
fn test_native_bytes_literal_concat() {
    let output = compile_and_run_native(
        "bytes_lit_concat.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    let a = b"Hello, "
    let b = b"World!"
    print_line(String::from_bytes(a <> b))
}
"#,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "exit={:?}, stderr='{}'",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(stdout.trim(), "Hello, World!");
}

// =========================================================================
// Bytes operations tests
// =========================================================================

#[test]
fn test_native_bytes_get_or_panic() {
    assert_native_output(
        "bytes_get_or_panic.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    let bs = b"abc"
    print_line(bs.get_or_panic(0).to_string)
    print_line(bs.get_or_panic(1).to_string)
    print_line(bs.get_or_panic(2).to_string)
}
"#,
        "97\n98\n99",
    );
}

#[test]
fn test_bytes_get_or_panic_reads_high_bytes_unsigned() {
    let code = r#"
fn main() ->{std::io::Io} Nil {
    let bs = b"\xff\x80\x7f"
    std::io::print_line(bs.get_or_panic(0).to_string)
    std::io::print_line(bs.get_or_panic(1).to_string)
    std::io::print_line(bs.get_or_panic(2).to_string)
}
"#;
    assert_output_on_both_targets("bytes_get_or_panic_high.trb", code, "255\n128\n127");
}

#[test]
fn test_native_bytes_get_safe() {
    assert_native_output(
        "bytes_get_safe.trb",
        r#"
fn main() ->{std::io::Io} Nil {
    let bs = b"hi"
    let a = bs.get(0)
    let b = bs.get(2)
    case a {
        .Some(_) -> std::io::print_line("some")
        .None -> std::io::print_line("none")
    }
    case b {
        .Some(_) -> std::io::print_line("some")
        .None -> std::io::print_line("none")
    }
}
"#,
        "some\nnone",
    );
}

#[test]
fn test_native_bytes_slice_or_panic() {
    assert_native_output(
        "bytes_slice_or_panic.trb",
        r#"
use std::io::{Io, print, print_line}

fn main() ->{Io} Nil {
    let bs = b"hello world"
    let sl = bs.slice_or_panic(0, 5)
    print(String::from_bytes(sl))
}
"#,
        "hello",
    );
}

/// A byte literal is one static object for every evaluation: each takes a
/// unit of it and releases it, and the object is never freed. Its refcount
/// lives in writable data, so the retains do not fault.
#[test]
fn test_native_byte_literals_are_shared_static_objects() {
    let source = r#"
use std::io::{Io, print_line}

fn count(n: Nat, acc: Nat) -> Nat {
    case n == 0 {
        True -> acc
        False -> count(n - 1, acc + b"abc".slice(1, 3).len())
    }
}

fn keep(n: Nat, kept: Bytes) -> Bytes {
    case n == 0 {
        True -> kept
        False -> keep(n - 1, b"abc")
    }
}

fn main() ->{Io} Nil {
    print_line(count(20000, 0).to_string)
    print_line(String::from_bytes(keep(3, b"x") <> b"!"))
}
"#;
    for output in [
        compile_and_run_native("static_byte_literals.trb", source),
        compile_and_run_native_asan("static_byte_literals_asan.trb", source),
    ] {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "stderr: {stderr}");
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "40000\nabc!"
        );
    }
}

/// A read or slice past the end of a `Bytes`, or a reversed slice, ends the
/// execution instead of reading other memory.
#[test]
fn test_native_bytes_out_of_range_reads_trap() {
    for (name, body) in [
        ("get_past_end", "print_line(bs.get_or_panic(5).to_string)"),
        (
            "slice_past_end",
            "print_line(String::from_bytes(bs.slice_or_panic(1, 6)))",
        ),
        (
            "slice_reversed",
            "print_line(String::from_bytes(bs.slice_or_panic(3, 2)))",
        ),
    ] {
        let source = format!(
            r#"
use std::io::{{Io, print_line}}

fn main() ->{{Io}} Nil {{
    let bs = b"hello"
    {body}
}}
"#
        );
        for output in [
            compile_and_run_native(&format!("bytes_{name}.trb"), &source),
            compile_and_run_native_asan(&format!("bytes_{name}_asan.trb"), &source),
        ] {
            assert!(
                !output.status.success(),
                "{name} must trap, stdout: {}",
                String::from_utf8_lossy(&output.stdout)
            );
            assert!(output.stdout.is_empty(), "{name} printed a byte");
        }
    }
}

#[test]
fn test_native_bytes_slice_safe() {
    assert_native_output(
        "bytes_slice_safe.trb",
        r#"
use std::io::{Io, print, print_line}

fn main() ->{Io} Nil {
    let bs = b"hello world"
    let sl = bs.slice(6, 11)
    print(String::from_bytes(sl))
}
"#,
        "world",
    );
}

#[test]
fn test_nat_comparisons_and_bytes_slice_clamping() {
    let code = r#"
fn bit(value: Bool) -> String {
    case value {
        True -> "1"
        False -> "0"
    }
}

fn main() ->{std::io::Io} Nil {
    std::io::print_line(bit(3 > 2) <> bit(2 > 3) <> bit(2 >= 2) <> bit(1 >= 2))
    std::io::print_line(bit(1 < 2) <> bit(2 < 1) <> bit(2 <= 2) <> bit(3 <= 2))
    let bytes = b"<hello>"
    std::io::print_line(
        bit(bytes.slice(1, 6) == b"hello")
            <> bit(bytes.slice(1, 100) == b"hello>")
            <> bit(bytes.slice(9, 3) == b"")
    )
    let bs = b"hello"
    let sl = bs.slice(3, 100)
    std::io::print_line(sl.len().to_string)
}
"#;
    assert_output_on_both_targets("nat_comparisons.trb", code, "1010\n1010\n111\n2");
}

#[test]
fn test_native_bytes_as_function_arg() {
    assert_native_output(
        "bytes_fn_arg.trb",
        r#"
use std::io::{Io, print_line}

fn print_bytes_len(bs: Bytes) ->{Io} Nil {
    print_line(bs.len().to_string)
}

fn main() ->{Io} Nil {
    let bs = b"test"
    print_bytes_len(bs)
}
"#,
        "4",
    );
}

#[test]
fn test_native_variants_are_told_apart_by_descriptor() {
    assert_native_output(
        "variant_descriptor.trb",
        r#"
use std::io::{Io, print_line}

enum Shape {
    Circle(Nat),
    Square(Nat),
    Pair(Nat, Nat),
    Empty,
    Unused(Nat),
}

fn area(shape: Shape) -> Nat {
    case shape {
        .Circle(r) -> r * r * 3
        .Square(s) -> s * s
        .Pair(w, h) -> w * h
        .Empty -> 0
        .Unused(n) -> n + 1000
    }
}

fn main() ->{Io} Nil {
    print_line(area(.Circle(2)).to_string)
    print_line(area(.Square(3)).to_string)
    print_line(area(.Pair(4, 5)).to_string)
    print_line(area(.Empty).to_string)
}
"#,
        "12\n9\n20\n0",
    );
}

#[test]
fn test_native_fieldless_enum_objects_hold_only_their_header() {
    assert_native_output(
        "fieldless_enum.trb",
        r#"
use std::io::{Io, print_line}

enum Color {
    Red,
    Green,
    Blue,
}

fn code(color: Color) -> Nat {
    case color {
        .Red -> 1
        .Green -> 2
        .Blue -> 3
    }
}

fn main() ->{Io} Nil {
    print_line(code(.Red).to_string)
    print_line(code(.Green).to_string)
    print_line(code(.Blue).to_string)
}
"#,
        "1\n2\n3",
    );
}

#[test]
fn test_native_bytes_case_mixes_literal_and_parameter() {
    assert_native_output(
        "bytes_case_literal_and_parameter.trb",
        r#"
use std::io::{Io, print_line}

fn pick(x: Bytes, f: Bool) -> Bytes {
    case f {
        True -> x
        False -> b"no"
    }
}

fn main() ->{Io} Nil {
    print_line(String::from_bytes(pick(b"ab", True)))
    let picked = pick(b"ab", False)
    print_line(String::from_bytes(picked))
}
"#,
        "ab\nno",
    );
}

#[test]
fn test_native_case_result_shares_a_value_used_afterwards() {
    assert_native_output(
        "case_result_shares_live_value.trb",
        r#"
use std::io::{Io, print_line}

enum Inner {
    Value(Int)
    Empty
}

enum Flag {
    Yes
    No
}

fn read(inner: Inner) -> Int {
    case inner {
        .Value(value) -> value
        .Empty -> +0
    }
}

fn merged(flag: Flag, inner: Inner, other: Inner) -> Int {
    let picked = case flag {
        .Yes -> inner
        .No -> other
    }
    read(inner) + read(picked)
}

fn main() ->{Io} Nil {
    print_line(Int::to_string(merged(.Yes, .Value(+2), .Value(+3))))
    print_line(Int::to_string(merged(.No, .Value(+2), .Value(+3))))
}
"#,
        "4\n5",
    );
}

#[test]
fn test_native_value_unused_on_some_paths_is_released_once() {
    let source = r#"
use std::io::{Io, print_line}

enum Inner {
    Value(Int)
    Empty
}

enum Flag {
    Yes
    No
}

fn read(inner: Inner) -> Int {
    case inner {
        .Value(value) -> value
        .Empty -> +0
    }
}

fn one_arm(flag: Flag, inner: Inner) -> Int {
    case flag {
        .Yes -> read(inner)
        .No -> +0
    }
}

fn nested(outer: Flag, flag: Flag, inner: Inner) -> Int {
    case outer {
        .Yes -> case flag {
            .Yes -> read(inner)
            .No -> +1
        }
        .No -> +2
    }
}

fn main() ->{Io} Nil {
    print_line(Int::to_string(one_arm(.Yes, .Value(+7))))
    print_line(Int::to_string(one_arm(.No, .Value(+7))))
    print_line(Int::to_string(one_arm(.Yes, .Empty)))
    print_line(Int::to_string(nested(.Yes, .Yes, .Value(+5))))
    print_line(Int::to_string(nested(.Yes, .No, .Value(+5))))
    print_line(Int::to_string(nested(.No, .Yes, .Value(+5))))
}
"#;
    // The paths that do not read `inner` release it; the sanitizer run guards
    // the paths that do against a second release.
    for output in [
        compile_and_run_native("value_unused_on_some_paths.trb", source),
        compile_and_run_native_asan("value_unused_on_some_paths_asan.trb", source),
    ] {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "stderr: {stderr}");
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "7\n0\n0\n5\n1\n2"
        );
    }
}

#[test]
fn test_native_bytes_values_are_released_without_losing_shared_data() {
    let source = r#"
use std::io::{Io, print_line}

fn tail(bytes: Bytes) -> Bytes {
    bytes.slice_or_panic(1, 3)
}

fn shown(bytes: Bytes) -> String {
    String::from_bytes(bytes)
}

fn main() ->{Io} Nil {
    let whole = b"abc"
    print_line(shown(whole))
    print_line(shown(tail(whole)))
    let joined = Bytes::concat(b"ab", b"cd")
    print_line(shown(joined))
    print_line(shown(tail(joined)))
    print_line(shown(tail(Bytes::concat(b"x", b"yz"))))
}
"#;
    // Every `Bytes` object here is released; the sanitizer run reports a read
    // of one that was released while a slice or a string still used it.
    for output in [
        compile_and_run_native("bytes_values_released.trb", source),
        compile_and_run_native_asan("bytes_values_released_asan.trb", source),
    ] {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "stderr: {stderr}");
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "abc\nbc\nabcd\nbc\nyz"
        );
    }
}

#[test]
fn test_native_bytes_stay_readable_while_their_storing_value_is_shared() {
    let source = r#"
use std::io::{Io, print_line}

fn check(label: String, byte: Nat, expected: Nat) ->{Io} Nil {
    case byte == expected {
        True -> print_line(label)
        False -> print_line("wrong")
    }
}

fn inner(bytes: Bytes) -> Bytes {
    bytes.slice_or_panic(1, 5).slice_or_panic(1, 3)
}

fn main() ->{Io} Nil {
    check("temporary", Bytes::concat(b"ab", b"cd").get_or_panic(2), 99)
    let nested = inner(Bytes::concat(b"abc", b"def"))
    check("nested first", nested.get_or_panic(0), 99)
    check("nested last", nested.get_or_panic(1), 100)
    let again = Bytes::concat(nested, nested.slice_or_panic(1, 2))
    check("rejoined", again.get_or_panic(2), 100)
    check("literal", inner(b"uvwxyz").get_or_panic(1), 120)
}
"#;
    // A read of a temporary keeps it live for the read, and a slice keeps the
    // value that stores its bytes live after the slices in between are gone.
    for output in [
        compile_and_run_native("bytes_storing_value_shared.trb", source),
        compile_and_run_native_asan("bytes_storing_value_shared_asan.trb", source),
    ] {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "stderr: {stderr}");
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "temporary\nnested first\nnested last\nrejoined\nliteral"
        );
    }
}

// =========================================================================
// String::empty() and Bytes::empty() tests
// =========================================================================

#[test]
fn test_native_string_empty() {
    assert_native_output(
        "string_empty.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    let s = String::empty()
    print_line(s.len().to_string)
}
"#,
        "0",
    );
}

#[test]
fn test_native_bytes_empty() {
    assert_native_output(
        "bytes_empty.trb",
        r#"
use std::io::{Io, print_line}

fn main() ->{Io} Nil {
    let bs = Bytes::empty()
    print_line(bs.len().to_string)
}
"#,
        "0",
    );
}

#[test]
fn test_specialized_enum_payloads() {
    assert_output_on_both_targets(
        "specialized_enum_payloads.trb",
        include_str!("../specialized_enum_payloads.trb"),
        "43\n1",
    );
}

/// A lambda written where a pure callable is expected keeps the `Direct`
/// convention and calls a Cps worker under a value delimiter. Its `String`
/// answer crosses the delimiter's completion cell.
#[test]
fn a_lambda_at_a_pure_callable_type_calls_a_cps_worker() {
    common::assert_output_on_both_targets_with_native_asan(
        "pure_lambda_calls_cps_worker.trb",
        r#"
use std::io::{Io, print_line}

fn app(x: a, f: fn(a) ->{e} a) ->{e} a { f(x) }
fn twice(f: fn(String) ->{} String, s: String) -> String { f(f(s)) }

fn main() ->{Io} Nil {
    print_line(twice(fn(s) app(s, fn(t) t <> "!"), "io"))
}
"#,
        "io!!",
    );
}

/// A pure function that calls a row-polymorphic function selects that
/// function's `Direct` instance, so it stays a pure callable.
#[test]
fn a_pure_function_keeps_its_convention_across_a_row_polymorphic_call() {
    common::assert_output_on_both_targets_with_native_asan(
        "pure_function_calls_row_polymorphic.trb",
        r#"
use std::io::{Io, print_line}

fn app(x: a, f: fn(a) ->{e} a) ->{e} a { f(x) }
fn bang(s: String) -> String { app(s, fn(t) t <> "!") }
fn twice(f: fn(String) ->{} String, s: String) -> String { f(f(s)) }

fn main() ->{Io} Nil {
    print_line(twice(bang, "io"))
}
"#,
        "io!!",
    );
}

/// A field's modifier has an instance per convention class of its callback:
/// it is a pure callable where its callback is pure, both as a value and
/// called from a pure function.
#[test]
fn a_field_modifier_is_a_pure_callable_for_a_pure_callback() {
    common::assert_output_on_both_targets_with_native_asan(
        "pure_field_modifier.trb",
        r#"
use std::io::{Io, print_line}

struct Name { text: String }

fn apply(n: Name, m: fn(Name, fn(String) ->{} String) ->{} Name) -> Name {
    m(n, fn(t) t <> "!")
}
fn bump(n: Name) -> Name { Name::text::modify(n, fn(t) t <> "?") }
fn twice(f: fn(Name) ->{} Name, n: Name) -> Name { f(f(n)) }

fn main() ->{Io} Nil {
    let out = apply(Name { text: "io" }, Name::text::modify)
    print_line(Name::text(twice(bump, out)))
}
"#,
        "io!??",
    );
}

/// A `become` from a pure function into a row-polymorphic function is a
/// proper tail call into that function's `Direct` instance.
#[test]
fn a_pure_function_becomes_a_row_polymorphic_function() {
    common::assert_output_on_both_targets_with_native_asan(
        "pure_become_row_polymorphic.trb",
        r#"
use std::io::{Io, print_line}

fn go(f: fn(Int) ->{e} Int, n: Int, acc: Int) ->{e} Int {
    case n == +0 {
        True -> acc
        False -> become go(f, n - +1, f(acc))
    }
}

fn start(n: Int) ->{} Int { become go(fn(x) x + +2, n, +0) }

fn main() ->{Io} Nil {
    print_line(Int::to_string(start(+1000000)))
}
"#,
        "2000000",
    );
}

/// A row variable that only a lambda in the body carries is a class
/// variable: the returned lambda is a pure callable where its row is empty.
#[test]
fn a_returned_lambda_takes_the_class_of_its_row_variable() {
    common::assert_output_on_both_targets_with_native_asan(
        "returned_lambda_class.trb",
        r#"
use std::io::{Io, print_line}

fn mk() ->{} fn(Int) ->{r} Int { fn(n) { n + +2 } }
fn call(f: fn(Int) ->{} Int) ->{} Int { f(+1) }
fn pure() ->{} Int { call(mk()) }

fn main() ->{Io} Nil {
    print_line(Int::to_string(pure()))
}
"#,
        "3",
    );
}

/// Row-polymorphic calls that share one body each take the class of their
/// own callback: the rows they join into the closed row of the function do
/// not keep the callbacks open.
#[test]
fn row_polymorphic_calls_in_one_body_keep_their_own_class() {
    common::assert_output_on_both_targets_with_native_asan(
        "row_polymorphic_calls_in_one_body.trb",
        r#"
use std::io::{Io, print_line}

ability Ask {
    op ask() -> Int
}

fn asked(x: Option(Int)) ->{Ask, Io} Option(Int) {
    let y = Option::map(x, fn(n) n + +1)
    let z = Option::map(y, fn(n) { print_line("io") n })
    Option::map(z, fn(n) n + Ask::ask())
}

fn answer_ask(comp: fn() ->{e, Ask} Option(Int)) ->{e} Option(Int) {
    handle comp() {
        do value { value }
        op Ask::ask() { become answer_ask(fn() { resume +40 }) }
    }
}

fn main() ->{Io} Nil {
    let answer = answer_ask(fn() asked(.Some(+1)))
    case answer {
        .Some(n) -> print_line(Int::to_string(n))
        .None -> print_line("none")
    }
}
"#,
        "io\n42",
    );
}

/// A pure function that modifies a field through method syntax selects the
/// modifier's `Direct` instance and stays a pure callable.
#[test]
fn a_pure_function_modifies_a_field_through_method_syntax() {
    common::assert_output_on_both_targets_with_native_asan(
        "pure_method_field_modifier.trb",
        r#"
use std::io::{Io, print_line}

struct Name { text: String }

fn bump(n: Name) -> Name { n.text::modify(fn(t) t <> "!") }
fn twice(f: fn(Name) ->{} Name, n: Name) -> Name { f(f(n)) }

fn main() ->{Io} Nil {
    print_line(Name::text(twice(bump, Name { text: "io" })))
}
"#,
        "io!!",
    );
}

/// A definition whose omitted row ends in a class variable is `Cps` where
/// that variable is: used at a row with an `op` ability, its `become` into a
/// row-polymorphic function stays a proper tail call between Cps workers.
#[test]
fn an_unannotated_function_becomes_at_the_class_of_its_use() {
    common::assert_output_on_both_targets_with_native_asan(
        "unannotated_become_class.trb",
        r#"
use std::io::{Io, print_line}

ability Ask {
    op ask() -> Int
}

fn go(f: fn(Int) ->{e} Int, n: Int, acc: Int) ->{e} Int {
    case n == +0 {
        True -> acc
        False -> become go(f, n - +1, f(acc))
    }
}

fn start(n: Int) -> Int { become go(fn(x) x + +2, n, +0) }

fn asking(g: fn(Int) ->{Ask} Int) ->{Ask} Int { g(+5) }

fn answer_ask(comp: fn() ->{e, Ask} Int) ->{e} Int {
    handle comp() {
        do value { value }
        op Ask::ask() { become answer_ask(fn() { resume +0 }) }
    }
}

fn main() ->{Io} Nil {
    let answer = answer_ask(fn() asking(start))
    print_line(Int::to_string(answer))
    print_line(Int::to_string(start(+1000000)))
}
"#,
        "10\n2000000",
    );
}

/// A let-bound lambda takes the class its uses select: used as a pure
/// callable, it and the row-polymorphic call in its body are `Direct`.
#[test]
fn a_let_bound_lambda_takes_the_class_of_its_use() {
    common::assert_output_on_both_targets_with_native_asan(
        "let_bound_lambda_class.trb",
        r#"
use std::io::{Io, print_line}

fn app(x: a, f: fn(a) ->{e} a) ->{e} a { f(x) }
fn twice(f: fn(String) ->{} String, s: String) -> String { f(f(s)) }

fn main() ->{Io} Nil {
    let g = fn(s: String) app(s, fn(t) t <> "!")
    print_line(twice(g, "io"))
}
"#,
        "io!!",
    );
}

/// A function and the lambda it binds `become` each other: the lambda takes
/// the class of the function's row, so both transfers are proper tail calls.
#[test]
fn a_function_and_its_let_bound_lambda_become_each_other() {
    common::assert_output_on_both_targets_with_native_asan(
        "become_through_let_bound_lambda.trb",
        r#"
use std::io::{Io, print_line}

fn countdown(n: Int) -> Int {
    let step = fn(m: Int) -> Int {
        case m == +0 {
            True -> m
            False -> become countdown(m - +1)
        }
    }
    become step(n)
}

fn main() ->{Io} Nil {
    print_line(Int::to_string(countdown(+1000000)))
}
"#,
        "0",
    );
}

/// A let-bound lambda is emitted once per class in use: the same lambda is a
/// pure callable, a callable at a row with an `op` ability, and the callee of
/// another lambda, in a root function and in the instances of a
/// row-polymorphic one. Each copy shares the binding's capture.
#[test]
fn a_let_bound_lambda_is_emitted_per_class_in_use() {
    common::assert_output_on_both_targets_with_native_asan(
        "let_bound_lambda_per_class.trb",
        r#"
use std::io::{Io, print_line}

ability Ask {
    op ask() -> String
}

fn app(x: a, f: fn(a) ->{e} a) ->{e} a { f(x) }
fn twice(f: fn(String) ->{} String, s: String) -> String { f(f(s)) }
fn ask_once(f: fn(String) ->{Ask} String, s: String) ->{Ask} String { f(s) }

fn run(suffix: String, callback: fn(String) ->{r} String) ->{r} String {
    let g = fn(s: String) app(s, fn(t) t <> suffix)
    let alias = fn(s: String) g(s)
    callback(twice(g, "a")) <> g("b") <> alias("c")
}

fn answer_ask(comp: fn() ->{e, Ask} String) ->{e} String {
    handle comp() {
        do value { value }
        op Ask::ask() { become answer_ask(fn() { resume "+" }) }
    }
}

fn main() ->{Io} Nil {
    let suffix = "!"
    let g = fn(s: String) app(s, fn(t) t <> suffix)
    print_line(twice(g, "io"))
    let asked = answer_ask(fn() ask_once(g, "io") <> run("?", fn(s) s <> Ask::ask()))
    print_line(asked)
    print_line(run(".", fn(s) s))
    print_line(g("x"))
}
"#,
        "io!!\nio!a??+b?c?\na..b.c.\nx!",
    );
}

/// A copy of a let-bound lambda carries its own copies of the lambdas bound
/// in its body, each with the class of the copy that binds it.
#[test]
fn a_copied_let_bound_lambda_copies_the_lambdas_it_binds() {
    common::assert_output_on_both_targets_with_native_asan(
        "nested_let_bound_lambda_per_class.trb",
        r#"
use std::io::{Io, print_line}

ability Ask {
    op ask() -> String
}

fn app(x: a, f: fn(a) ->{e} a) ->{e} a { f(x) }
fn twice(f: fn(String) ->{} String, s: String) -> String { f(f(s)) }
fn ask_once(f: fn(String) ->{Ask} String, s: String) ->{Ask} String { f(s) }

fn run(suffix: String, callback: fn(String) ->{r} String) ->{r} String {
    let g = fn(s: String) {
        let h = fn(t: String) app(t, fn(u) u <> suffix)
        h(s)
    }
    callback(twice(g, "a")) <> g("b")
}

fn answer_ask(comp: fn() ->{e, Ask} String) ->{e} String {
    handle comp() {
        do value { value }
        op Ask::ask() { become answer_ask(fn() { resume "+" }) }
    }
}

fn main() ->{Io} Nil {
    let g = fn(s: String) {
        let h = fn(t: String) app(t, fn(u) u <> "!")
        h(s)
    }
    print_line(twice(g, "io"))
    let asked = answer_ask(fn() ask_once(g, "io") <> run("?", fn(s) s <> Ask::ask()))
    print_line(asked)
    print_line(run(".", fn(s) s))
}
"#,
        "io!!\nio!a??+b?\na..b.",
    );
}

/// A let-bound lambda copied inside a handler arm that resumes: the copy's
/// locals stay apart from the arm's continuation.
#[test]
fn a_let_bound_lambda_is_copied_inside_a_resuming_handler_arm() {
    common::assert_output_on_both_targets_with_native_asan(
        "let_bound_lambda_in_handler_arm.trb",
        r#"
use std::io::{Io, print_line}

ability Ask {
    op ask() -> String
}

fn app(x: a, f: fn(a) ->{e} a) ->{e} a { f(x) }
fn twice(f: fn(String) ->{} String, s: String) -> String { f(f(s)) }
fn ask_once(f: fn(String) ->{Ask} String, s: String) ->{Ask} String { f(s) }

fn plus(comp: fn() ->{e, Ask} String) ->{e} String {
    handle comp() {
        do value { value }
        op Ask::ask() { become plus(fn() { resume "+" }) }
    }
}

fn answer_ask(comp: fn() ->{e, Ask} String) ->{e} String {
    handle comp() {
        do value { value }
        op Ask::ask() {
            let g = fn(s: String) app(s, fn(t) t <> "!")
            let pure = twice(g, "x")
            let asked = plus(fn() ask_once(g, "y"))
            become answer_ask(fn() { resume pure <> asked })
        }
    }
}

fn main() ->{Io} Nil {
    let answer = answer_ask(fn() Ask::ask() <> ".")
    print_line(answer)
}
"#,
        "x!!y!.",
    );
}

/// A field read whose receiver type is known only after solving, such as a
/// call's result, selects the field's getter like a read of a local.
#[test]
fn a_field_is_read_from_a_receiver_typed_after_solving() {
    common::assert_output_on_both_targets_with_native_asan(
        "field_read_on_call_result.trb",
        r#"
use std::io::{Io, print_line}

struct Name { text: String }
struct Pair(a) { first: a, second: a }

fn id(x: a) -> a { x }
fn make() -> Name { Name { text: "io" } }

fn main() ->{Io} Nil {
    print_line(make().text)
    let name = id(Name { text: "io" }).text::modify(fn(text) text <> "!")
    print_line(name.text)
    print_line(id(Pair { first: "a", second: "b" }).second)
    print_line({ make() }.text <> "?")
}
"#,
        "io\nio!\nb\nio?",
    );
}

/// A name several `use`s give different functions calls the one that takes
/// the first argument, whichever syntax the call is written in.
#[test]
fn a_call_selects_among_imported_functions_by_its_first_argument() {
    common::assert_output_on_both_targets_with_native_asan(
        "imported_function_selection.trb",
        r#"
use std::io::{Io, print_line}

struct A { n: Int }
struct B { n: Int }

mod a {
    use super::A
    pub fn size(x: super::A) -> Int { x.n }
}

mod b {
    use super::B
    pub fn size(x: super::B) -> Int { x.n + +100 }
}

use a::size
use b::size

fn main() ->{Io} Nil {
    let late = fn(x) { size(x) }
    print_line(Int::to_string(size(A { n: +1 })))
    print_line(Int::to_string(size(B { n: +2 })))
    print_line(Int::to_string(A { n: +3 }.size))
    print_line(Int::to_string(late(B { n: +4 })))
}
"#,
        "1\n102\n3\n104",
    );
}

/// A call selects among imported functions by every argument and by the
/// type its result is used at.
#[test]
fn a_call_selects_a_function_by_all_its_arguments_and_its_result() {
    common::assert_output_on_both_targets_with_native_asan(
        "function_selection_by_signature.trb",
        r#"
use std::io::{Io, print_line}

struct A { n: Int }

mod a {
    use super::A
    pub fn pair(x: super::A, y: Int) -> Int { x.n + y }
    pub fn pick(x: Int) -> Int { x }
    pub fn make() -> Int { +9 }
}

mod b {
    use super::A
    pub fn pair(x: super::A, y: String) -> Int { x.n + +100 }
    pub fn pick(x: Int) -> String { "picked" }
    pub fn make() -> String { "made" }
}

use a::pair
use b::pair
use a::pick
use b::pick
use a::make
use b::make

fn text(s: String) -> String { s }
fn made() -> Int { make() }

fn main() ->{Io} Nil {
    let late = fn(x) { pair(x, +5) }
    print_line(Int::to_string(pair(A { n: +1 }, +2)))
    print_line(Int::to_string(pair(A { n: +1 }, "two")))
    print_line(Int::to_string(A { n: +1 }.pair("two")))
    print_line(Int::to_string(late(A { n: +1 })))
    print_line(text(pick(+1)))
    print_line(Int::to_string(pick(+7) + +1))
    print_line(make())
    print_line(Int::to_string(made()))
}
"#,
        "3\n101\n101\n6\npicked\n8\nmade\n9",
    );
}

/// A name several `use`s give different functions, used as a value, is the
/// function of the type the value is used at.
#[test]
fn a_function_value_is_selected_by_the_type_it_is_used_at() {
    common::assert_output_on_both_targets_with_native_asan(
        "function_value_selection.trb",
        r#"
use std::io::{Io, print_line}

struct A { n: Int }
struct B { n: Int }

mod a {
    use super::A
    pub fn size(x: A) -> Int { x.n }
}

mod b {
    use super::B
    pub fn size(x: B) -> Int { x.n + +100 }
}

use a::size
use b::size

fn apply(x: t, f: fn(t) ->{e} u) ->{e} u { f(x) }
fn on_b(f: fn(B) ->{e} Int) ->{e} Int { f(B { n: +2 }) }

fn main() ->{Io} Nil {
    let late = size
    print_line(Int::to_string(apply(A { n: +1 }, size)))
    print_line(Int::to_string(on_b(size)))
    print_line(Int::to_string(late(B { n: +4 })))
    let passed = size
    print_line(Int::to_string(apply(A { n: +5 }, passed)))
}
"#,
        "1\n102\n104\n5",
    );
}

/// A named function returned as a value is called and passed on like any
/// other function value, whatever the caller's own effects are.
#[test]
fn a_named_function_is_returned_as_a_value() {
    common::assert_output_on_both_targets_with_native_asan(
        "returned_function_value.trb",
        r#"
use std::io::{Io, print_line}

struct A { n: Int }
struct B { n: Int }

mod a {
    use super::A
    pub fn size(x: A) -> Int { x.n }
}

mod b {
    use super::B
    pub fn size(x: B) -> Int { x.n + +100 }
}

use a::size
use b::size

ability Ask { op ask() -> Int }

fn apply(x: t, f: fn(t) ->{e} u) ->{e} u { f(x) }
fn asking(x: A, f: fn(A) ->{Ask} Int) ->{Ask} Int { f(x) + Ask::ask() }
fn answer(comp: fn() ->{e, Ask} Int) ->{e} Int {
    handle comp() {
        do result { result }
        op Ask::ask() { become answer(fn() { resume +10 }) }
    }
}
fn named() -> fn(A) -> Int { a::size }
fn selected() -> fn(B) -> Int { size }
fn pure_call() -> Int {
    let f = named()
    f(A { n: +7 })
}

fn main() ->{Io} Nil {
    let f = named()
    print_line(Int::to_string(f(A { n: +1 })))
    print_line(Int::to_string(apply(A { n: +2 }, named())))
    let g = selected()
    print_line(Int::to_string(g(B { n: +3 })))
    print_line(Int::to_string(pure_call()))
    print_line(Int::to_string(answer(fn() { asking(A { n: +4 }, named()) })))
}
"#,
        "1\n2\n103\n7\n14",
    );
}

/// A receiver not typed yet is an argument like the others: the rest of a
/// method call selects the function, and the receiver's type follows.
#[test]
fn a_method_call_selects_without_its_receivers_type() {
    common::assert_output_on_both_targets_with_native_asan(
        "method_selection_without_receiver_type.trb",
        r#"
use std::io::{Io, print_line}

struct A { n: Int }
struct B { n: Int }

fn pair(x: A, y: Int) -> Int { x.n + y }

mod a {
    use super::A
    pub fn tag(x: super::A, s: String) -> Int { x.n + +10 }
}

mod b {
    use super::B
    pub fn tag(x: super::B, s: String) -> Int { x.n + +20 }
}

fn main() ->{Io} Nil {
    let method = fn(x) { x.pair(+5) }
    let call = fn(x) { pair(x, +7) }
    let waits = fn(x) { x.tag("t") }
    print_line(Int::to_string(method(A { n: +1 })))
    print_line(Int::to_string(call(A { n: +1 })))
    print_line(Int::to_string(waits(B { n: +1 })))
}
"#,
        "6\n8\n21",
    );
}

/// A field read is a call of the field's getter: it types a receiver that
/// one struct's field decides, and waits for one that two structs' fields
/// could take.
#[test]
fn a_field_read_is_a_call_of_its_getter() {
    common::assert_output_on_both_targets_with_native_asan(
        "field_read_as_call.trb",
        r#"
use std::io::{Io, print_line}

struct Name { text: String }
struct Label { text: String, size: Int }

fn shown(name: Name) -> String { name.text }

fn main() ->{Io} Nil {
    let size = fn(l) { l.size }
    let read = fn(n) { n.text }
    print_line(Int::to_string(size(Label { text: "wide", size: +4 })))
    print_line(read(Label { text: "label", size: +1 }))
    print_line(shown(Name { text: "name" }))
    print_line(Name { text: "field" }.text)
}
"#,
        "4\nlabel\nname\nfield",
    );
}

/// An ability instance whose argument is a function type is found by its
/// handler: its identity is the instance's symbol, which no later conversion
/// of value types rewrites.
#[test]
fn an_ability_instance_with_a_function_argument_reaches_its_handler() {
    common::assert_output_on_both_targets_with_native_asan(
        "function_typed_ability_argument.trb",
        r#"
use std::io::{Io, print_line}

ability Tag(t) {
    op tag() -> Int
    fn label() -> Int
}

fn tagged() ->{Tag(fn(Int) ->{} Int)} Int {
    Tag::tag() + Tag::label()
}

fn tag_handler(comp: fn() ->{e, Tag(fn(Int) ->{} Int)} Int) ->{e} Int {
    handle comp() {
        do result { result }
        op Tag::tag() { become tag_handler(fn() { resume +40 }) }
        fn Tag::label() { +2 }
    }
}

fn main() ->{Io} Nil {
    let value = tag_handler(tagged)
    print_line(Int::to_string(value))
}
"#,
        "42",
    );
}

/// A let-bound lambda of a function inside a module is emitted once per
/// class in use, as in a root function.
#[test]
fn a_let_bound_lambda_in_a_module_is_emitted_per_class_in_use() {
    common::assert_output_on_both_targets_with_native_asan(
        "let_bound_lambda_in_module.trb",
        r#"
use std::io::{Io, print_line}

mod m {
    use std::io::{Io, print_line}

    pub fn app(x: Int, f: fn(Int) ->{e} Int) ->{e} Int { f(x) }

    pub fn each(n: Int) -> Int {
        let step = fn(m: Int) -> Int { m + +1 }
        step(n)
    }

    pub fn run() ->{Io} Int {
        let both = fn(x: Int, f: fn(Int) ->{e} Int) app(x, f)
        let pure = both(+1, fn(n) n + +1)
        let effectful = both(+2, fn(n) { print_line("io") n })
        pure + effectful + each(+3)
    }
}

fn main() ->{Io} Nil {
    print_line(Int::to_string(m::run()))
}
"#,
        "io\n8",
    );
}

// =============================================================================
// Exit code and command-line arguments
// =============================================================================

/// `main` returns its `Int` result as the exit code, of which the system
/// keeps the low 8 bits, and `Nil` is 0.
#[cfg(unix)]
#[test]
fn test_native_main_result_is_the_exit_code() {
    for (name, result_ty, result, code) in [
        ("nil", "Nil", "Nil", 0),
        ("zero", "Int", "+0", 0),
        ("three", "Int", "+3", 3),
        ("negative", "Int", "-1", 255),
        ("wide", "Int", "+258", 2),
    ] {
        let source = format!(
            "fn main() ->{{std::io::Io}} {result_ty} {{\n    std::io::print_line(\"ran\")\n    {result}\n}}\n"
        );
        let output = compile_and_run_native(&format!("main_exit_{name}.trb"), &source);
        assert_eq!(output.status.code(), Some(code), "{name}");
        assert_eq!(String::from_utf8_lossy(&output.stdout), "ran\n", "{name}");
    }
}

/// The exit code of a `main` that handles a general effect comes back
/// through the root delimiter, and a pure `main` returns it directly.
#[test]
fn test_native_main_exit_code_in_each_root_convention() {
    let effectful = r#"
ability Ask {
    op ask() -> Int
}

fn answer() ->{Ask} Int {
    Ask::ask() + +1
}

fn answered(comp: fn() ->{e, Ask} Int, reply: Int) ->{e} Int {
    handle comp() {
        do value { value }
        op Ask::ask() { become answered(fn() { resume reply }, reply) }
    }
}

fn main() ->{std::io::Io} Int {
    std::io::print_line("asking")
    answered(answer, +6)
}
"#;
    let output = compile_and_run_native_asan("main_exit_handled.trb", effectful);
    assert_eq!(output.status.code(), Some(7), "handled");

    let output = compile_and_run_native("main_exit_pure.trb", "fn main() -> Int { +5 }\n");
    assert_eq!(output.status.code(), Some(5), "pure");
}

const ENV_ARGS_PROGRAM: &str = r#"
use std::env::args
use std::io::{Io, print_line}

fn show(items: List(String)) ->{Io} Int {
    case items {
        [] -> +0
        [first, ..rest] -> {
            print_line("[" <> first <> "]")
            +1 + show(rest)
        }
    }
}

fn main() ->{Io} Int {
    show(args())
}
"#;

/// `args` returns the program name and then each argument in order,
/// including empty ones and ones outside ASCII.
#[test]
fn test_native_env_args_are_the_command_line() {
    let binary = common::compile_native_test_binary(
        "env_args.trb",
        ENV_ARGS_PROGRAM,
        common::NativeTestProfile::Asan,
    );
    let output = binary.run_with_args(["one", "", "두 번째", "-n"]);
    assert_eq!(output.status.code(), Some(5));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let (program, rest) = stdout.split_once('\n').expect("the program name");
    assert!(program.ends_with("tribute_test_bin]"), "{program}");
    assert_eq!(rest, "[one]\n[]\n[두 번째]\n[-n]\n");

    let output = binary.run_with_args::<[&str; 0]>([]);
    assert_eq!(output.status.code(), Some(1));
}

/// `args` reads the command line inside a handled computation too.
#[test]
fn test_native_env_args_under_a_handler() {
    let source = r#"
ability Show {
    op show(text: String) -> Nil
}

fn show_all(items: List(String)) ->{Show} Int {
    case items {
        [] -> +0
        [first, ..rest] -> {
            Show::show(first)
            +1 + show_all(rest)
        }
    }
}

fn printed(comp: fn() ->{e, Show} Int) ->{e, std::io::Io} Int {
    handle comp() {
        do value { value }
        op Show::show(text) {
            std::io::print_line(text)
            become printed(fn() { resume Nil })
        }
    }
}

fn main() ->{std::io::Io} Int {
    printed(fn() { show_all(std::env::args()) })
}
"#;
    let binary = common::compile_native_test_binary(
        "env_args_handled.trb",
        source,
        common::NativeTestProfile::Asan,
    );
    let output = binary.run_with_args(["one", "two"]);
    assert_eq!(output.status.code(), Some(3));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.ends_with("\none\ntwo\n"), "{stdout}");
}

/// An argument that is not UTF-8 arrives with U+FFFD in place of each
/// invalid sequence.
#[cfg(unix)]
#[test]
fn test_native_env_args_replace_invalid_utf8() {
    use std::os::unix::ffi::OsStrExt;

    let binary = common::compile_native_test_binary(
        "env_args_invalid.trb",
        ENV_ARGS_PROGRAM,
        common::NativeTestProfile::Production,
    );
    let output = binary.run_with_args([std::ffi::OsStr::from_bytes(b"a\xffb")]);
    assert_eq!(output.status.code(), Some(2));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.ends_with("[a\u{FFFD}b]\n"), "{stdout}");
}
