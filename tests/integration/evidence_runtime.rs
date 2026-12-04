//! The evidence runtime written in Tribute source, `std::runtime::evidence`.
//!
//! A prelude extension calls the runtime directly, so these tests check its
//! marker stacks apart from the effect lowering that calls it, on both
//! targets with native under AddressSanitizer.

use super::common::{
    assert_output_in_std_on_both_targets_with_native_asan,
    run_in_std_on_both_targets_with_native_asan,
};

const EVIDENCE_TESTS: &str = r#"
pub mod evidence_tests {
    use super::{Int, Nat}
    use super::runtime::Slots
    use super::runtime::evidence::{Marker, extend, lookup, mask, dup, tail, with_tail, push}

    fn empty() ->{} Slots(Marker) {
        Slots::empty()
    }

    // A prompt below ten as an `Int`.
    fn small(prompt: Nat) ->{} Int {
        case prompt == 0 {
            True -> +0
            False -> small(prompt - 1) + +1
        }
    }

    fn digit(rest: Int, next: Nat) ->{} Int {
        rest * +10 + small(next)
    }

    // Ability 10 at prompt 7, shadowed by prompt 8; ability 5 at prompt 3
    // sorts before it.
    fn one() ->{} Slots(Marker) {
        empty().extend(+10, 7, .None, empty())
    }

    fn two() ->{} Slots(Marker) {
        one().extend(+10, 8, .None, one())
    }

    fn three() ->{} Slots(Marker) {
        two().extend(+5, 3, .None, two())
    }

    /// The prompts each operation leaves on top, one digit each.
    pub fn prompts() ->{} Int {
        let ev = three()
        let tailed = ev.with_tail(-1, one())
        let a = digit(small(ev.lookup(+10)), ev.lookup(+5))
        let b = digit(a, ev.mask(+10).lookup(+10))
        let c = digit(b, one().lookup(+10))
        let d = digit(c, one().dup(+10).mask(+10).lookup(+10))
        let e = digit(d, tailed.tail(-1).lookup(+10))
        let f = digit(e, tailed.lookup(+10))
        let g = digit(f, ev.tail(-1).lookup(+10))
        digit(g, one().push(ev, +5).lookup(+5))
    }

    pub fn missing() ->{} Int {
        small(one().lookup(+4))
    }

    pub fn masked_away() ->{} Int {
        small(one().mask(+10).lookup(+10))
    }
}
"#;

fn program(call: &str) -> String {
    format!(
        "fn main() ->{{std::io::Io}} Nil {{\n    std::io::print_line(Int::to_string({call}))\n}}\n"
    )
}

#[test]
fn markers_stack_per_ability() {
    // lookup 8 and 3; mask uncovers 7; the evidence before is unchanged; dup
    // then mask is the original; a tail slot holds its evidence, leaves ability 10
    // alone, and is absent from evidence without it; push copies the top.
    assert_output_in_std_on_both_targets_with_native_asan(
        "evidence_runtime.trb",
        EVIDENCE_TESTS,
        &program("std::evidence_tests::prompts()"),
        "837777883",
    );
}

#[test]
fn a_missing_ability_traps() {
    // Never installed, and masked off its last marker.
    for call in [
        "std::evidence_tests::missing()",
        "std::evidence_tests::masked_away()",
    ] {
        let (native, wasm) = run_in_std_on_both_targets_with_native_asan(
            "evidence_runtime.trb",
            EVIDENCE_TESTS,
            &program(call),
        );
        for (target, output) in [("native", native), ("wasm", wasm)] {
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(!output.status.success(), "{target}: {call}: {stderr}");
            assert!(output.stdout.is_empty(), "{target}: {call}");
            assert!(
                !stderr.contains("AddressSanitizer"),
                "{target}: {call}: {stderr}"
            );
        }
    }
}

/// The support of the selection tests. A base evidence is three levels of
/// tail slots `-1` and `-2`; each level stacks three markers of abilities 10
/// and 5 on a marker of prompt 0, which ends the comparison of a stack.
const SELECTION_SUPPORT: &str = r#"
    use super::{Int, Nat}
    use super::runtime::Slots
    use super::runtime::evidence::{Marker, Selection, Base, Stack, Attached}
    use super::runtime::evidence::{extend, lookup, mask, dup, tail, with_tail, push}
    use super::runtime::evidence::Selection::{mask, dup, tail, with_tail, push, instantiate}

    fn empty() ->{} Slots(Marker) {
        Slots::empty()
    }

    fn stacked(ev: Slots(Marker), id: Int, prompt: Nat) ->{} Slots(Marker) {
        ev.extend(id, 0, .None, empty())
            .extend(id, prompt, .None, empty())
            .extend(id, prompt + 1, .None, empty())
            .extend(id, prompt + 2, .None, empty())
    }

    fn leaf(prompt: Nat) ->{} Slots(Marker) {
        stacked(stacked(empty(), +10, prompt), +5, prompt + 3)
    }

    fn node(prompt: Nat, left: Slots(Marker), right: Slots(Marker)) ->{} Slots(Marker) {
        leaf(prompt).with_tail(-1, left).with_tail(-2, right)
    }

    fn middle(prompt: Nat) ->{} Slots(Marker) {
        node(prompt, leaf(prompt + 10), leaf(prompt + 20))
    }

    fn base(prompt: Nat) ->{} Slots(Marker) {
        node(prompt, node(prompt + 100, middle(prompt + 200), middle(prompt + 300)),
            node(prompt + 400, middle(prompt + 500), middle(prompt + 600)))
    }

    fn all(left: Bool, right: Bool) ->{} Bool {
        case left {
            True -> right
            False -> False
        }
    }

    // The stacks of ability `id` agree down to the marker of prompt 0.
    fn same_stack(left: Slots(Marker), right: Slots(Marker), id: Int) ->{} Bool {
        let prompt = left.lookup(id)
        case prompt == right.lookup(id) {
            True -> case prompt == 0 {
                True -> True
                False -> same_stack(left.mask(id), right.mask(id), id)
            }
            False -> False
        }
    }

    // The top `count` markers of ability `id` agree, for a stack without
    // the marker of prompt 0.
    fn same_tops(left: Slots(Marker), right: Slots(Marker), id: Int, count: Nat) ->{} Bool {
        case count == 0 {
            True -> True
            False -> case left.lookup(id) == right.lookup(id) {
                True -> case count == 1 {
                    True -> True
                    False -> same_tops(left.mask(id), right.mask(id), id, count - 1)
                }
                False -> False
            }
        }
    }

    // The stacks agree, and the tail slots `levels` deep.
    fn same(left: Slots(Marker), right: Slots(Marker), levels: Nat) ->{} Bool {
        let stacks = all(same_stack(left, right, +10), same_stack(left, right, +5))
        case levels == 0 {
            True -> stacks
            False -> all(stacks, all(
                same(left.tail(-1), right.tail(-1), levels - 1),
                same(left.tail(-2), right.tail(-2), levels - 1)
            ))
        }
    }

    fn stacks_size(sel: Selection, at: Nat) ->{} Nat {
        case at < sel.stacks.len {
            True -> 1 + sel.stacks.get(at).pushed.len + stacks_size(sel, at + 1)
            False -> 0
        }
    }

    fn tails_size(sel: Selection, at: Nat) ->{} Nat {
        case at < sel.tails.len {
            True -> 1 + size(sel.tails.get(at).selection) + tails_size(sel, at + 1)
            False -> 0
        }
    }

    // What `sel` holds: path components, stacks, pushed markers, and tails.
    fn size(sel: Selection) ->{} Nat {
        let path = case sel.base {
            .At(path) -> path.len
            .Empty -> 0
        }
        path + stacks_size(sel, 0) + tails_size(sel, 0)
    }

    fn bit(rest: Int, flag: Bool) ->{} Int {
        case flag {
            True -> rest * +10 + +1
            False -> rest * +10
        }
    }
"#;

/// Plans applied in order, and how to compare the evidence `l` they make of
/// a base evidence with `r`, the evidence their selection makes of it.
///
/// A plan is an expression over its start `x` that reads the same on an
/// evidence and on a selection; `FRESH` is the empty one of either.
struct Agreement {
    plans: &'static [&'static str],
    compare: &'static str,
}

const SWAP: &str = "x.with_tail(-1, x.tail(-2)).with_tail(-2, x.tail(-1))";
const MASKED_TAILS: &str = "x.with_tail(-1, x.mask(+10)).with_tail(-2, x.mask(+10))";

const AGREEMENTS: &[Agreement] = &[
    // A mask after a dup cancels, and one after another counts.
    Agreement {
        plans: &["x.dup(+10).mask(+10)", "x.mask(+10).mask(+10).dup(+10)"],
        compare: "same(l, r, 3)",
    },
    // References to markers below the top, pushed and dropped again.
    Agreement {
        plans: &[
            "x.mask(+10).dup(+10).dup(+10)",
            "x.mask(+10)",
            "x.dup(+5).mask(+10).mask(+10)",
        ],
        compare: "same(l, r, 3)",
    },
    // A tail of the base, with handlers of the evidence left behind.
    Agreement {
        plans: &["x.mask(+5)", "x.tail(-1).push(x, +10).push(x, +5)"],
        compare: "same(l, r, 2)",
    },
    Agreement {
        plans: &["x.tail(-2)", "x.dup(+10)", "x.tail(-1).push(x, +10)"],
        compare: "same(l, r, 1)",
    },
    // A handler of the evidence left behind is not the one the tail lost.
    Agreement {
        plans: &["x.tail(-1).mask(+10).push(x, +10)"],
        compare: "same(l, r, 2)",
    },
    // Attached tails replace one another, and a selected one is itself.
    Agreement {
        plans: &[SWAP],
        compare: "same(l, r, 3)",
    },
    Agreement {
        plans: &[SWAP, SWAP, "x.tail(-1)"],
        compare: "same(l, r, 2)",
    },
    Agreement {
        plans: &[
            "x.mask(+10).with_tail(-1, x.mask(+10).mask(+5)).with_tail(-2, x.dup(+5))",
            "x.tail(-2).push(x, +10)",
        ],
        compare: "same(l, r, 3)",
    },
    // The handler a tail lost is the one its selection puts back.
    Agreement {
        plans: &[MASKED_TAILS, "x.tail(-1).push(x, +10)"],
        compare: "same(l, r, 3)",
    },
    // A fresh evidence holds what is pushed on it and nothing else.
    Agreement {
        plans: &["x.dup(+10)", "FRESH.push(x, +10).push(x, +5).dup(+5)"],
        compare: "all(same_tops(l, r, +10, 1), same_tops(l, r, +5, 2))",
    },
    Agreement {
        plans: &[
            "x.with_tail(-1, FRESH.push(x, +5)).with_tail(-2, x.mask(+5))",
            "x.tail(-1).push(x, +10)",
        ],
        compare: "all(same_tops(l, r, +10, 1), same_tops(l, r, +5, 1))",
    },
    Agreement {
        plans: &["x.with_tail(-1, FRESH.push(x, +5)).with_tail(-2, x.mask(+5))"],
        compare: "all(same(l.tail(-2), r.tail(-2), 2), \
                  all(same(l, r, 0), same_tops(l.tail(-1), r.tail(-1), +5, 1)))",
    },
];

/// One trip around a cycle of calls, as one plan, and whether its
/// selection stops growing.
struct Cycle {
    plan: &'static str,
    bounded: bool,
}

const CYCLES: &[Cycle] = &[
    Cycle {
        plan: SWAP,
        bounded: true,
    },
    Cycle {
        plan: "x.mask(+10).dup(+10)",
        bounded: true,
    },
    Cycle {
        plan: "x.with_tail(-1, FRESH).with_tail(-2, FRESH).tail(-1)",
        bounded: true,
    },
    Cycle {
        plan: "{ let y = x.with_tail(-1, x.mask(+10)).with_tail(-2, x.mask(+10))\n            y.tail(-1).push(y, +10) }",
        bounded: true,
    },
    Cycle {
        plan: "{ let y = x.with_tail(-1, FRESH.push(x, +10)).with_tail(-2, FRESH)\n            y.tail(-1).push(y, +10) }",
        bounded: true,
    },
    // Each trip keeps one more handler: the instantiation grows.
    Cycle {
        plan: "x.dup(+10)",
        bounded: false,
    },
];

/// Selections of the empty evidence that read what it lacks.
const LACKING: &[(&str, &str)] = &[
    ("empty_masked", "Selection::empty().mask(+10)"),
    ("empty_tail", "Selection::empty().tail(-1)"),
];

/// `plan` as a function `name` of an evidence and a function `name_sel` of
/// a selection.
fn plan_functions(name: &str, plan: &str) -> String {
    let on_evidence = plan.replace("FRESH", "empty()");
    let on_selection = plan.replace("FRESH", "Selection::empty()");
    format!(
        "    fn {name}(x: Slots(Marker)) ->{{}} Slots(Marker) {{\n        {on_evidence}\n    }}\n\
         \x20   fn {name}_sel(x: Selection) ->{{}} Selection {{\n        {on_selection}\n    }}\n"
    )
}

fn selection_tests() -> String {
    let mut source = format!("pub mod selection_tests {{{SELECTION_SUPPORT}");
    for (index, agreement) in AGREEMENTS.iter().enumerate() {
        let mut evidence = String::from("s");
        let mut selection = String::from("Selection::unchanged()");
        for (step, plan) in agreement.plans.iter().enumerate() {
            let name = format!("plan_{index}_{step}");
            source += &plan_functions(&name, plan);
            evidence = format!("{name}({evidence})");
            selection = format!("{name}_sel({selection})");
        }
        let compare = agreement.compare;
        source += &format!(
            "    fn agrees_{index}(s: Slots(Marker)) ->{{}} Bool {{\n\
             \x20       let l = {evidence}\n\
             \x20       let r = {selection}.instantiate(s)\n\
             \x20       {compare}\n    }}\n"
        );
    }
    for (group, indices) in agreement_groups().enumerate() {
        let agree = indices.fold(String::from("+1"), |agree, index| {
            format!("bit({agree}, agrees_{index}(s))")
        });
        source += &format!(
            "    /// One digit for each agreement of the group, after a leading one.\n\
             \x20   pub fn agree_{group}(prompt: Nat) ->{{}} Int {{\n\
             \x20       let s = base(prompt)\n        {agree}\n    }}\n"
        );
    }
    let mut bounded = String::from("+1");
    for (index, cycle) in CYCLES.iter().enumerate() {
        let name = format!("cycle_{index}");
        source += &plan_functions(&name, cycle.plan);
        source += &format!(
            "    fn {name}_trips(sel: Selection, trips: Nat) ->{{}} Selection {{\n\
             \x20       case trips == 0 {{\n\
             \x20           True -> sel\n\
             \x20           False -> {name}_trips({name}_sel(sel), trips - 1)\n\
             \x20       }}\n    }}\n\
             \x20   fn {name}_bounded() ->{{}} Bool {{\n\
             \x20       size({name}_trips(Selection::unchanged(), 4)) == size({name}_trips(Selection::unchanged(), 40))\n\
             \x20   }}\n"
        );
        bounded = format!("bit({bounded}, {name}_bounded())");
    }
    source += &format!(
        "    /// One digit for each cycle whose selection is as large after 40\n\
         \x20   /// trips as after 4, after a leading one.\n\
         \x20   pub fn bounded() ->{{}} Int {{\n        {bounded}\n    }}\n"
    );
    for (name, selection) in LACKING {
        source += &format!(
            "    pub fn {name}() ->{{}} Int {{\n        bit(+1, size({selection}) == 0)\n    }}\n"
        );
    }
    source + "}\n"
}

/// The agreements in groups whose digits fit an `Int`.
fn agreement_groups() -> impl Iterator<Item = std::ops::Range<usize>> {
    const GROUP: usize = 6;
    (0..AGREEMENTS.len())
        .step_by(GROUP)
        .map(|start| start..AGREEMENTS.len().min(start + GROUP))
}

fn digits(flags: impl Iterator<Item = bool>) -> String {
    std::iter::once('1')
        .chain(flags.map(|flag| if flag { '1' } else { '0' }))
        .collect()
}

#[test]
fn a_selection_makes_the_evidence_its_steps_make() {
    // On two base evidences, as a resumption gives a selection another.
    let mut main = String::from("fn main() ->{std::io::Io} Nil {\n");
    let mut expected = Vec::new();
    for (group, indices) in agreement_groups().enumerate() {
        for prompt in [1, 40] {
            main += &format!(
                "    std::io::print_line(Int::to_string(std::selection_tests::agree_{group}({prompt})))\n"
            );
            expected.push(digits(indices.clone().map(|_| true)));
        }
    }
    main += "}\n";
    assert_output_in_std_on_both_targets_with_native_asan(
        "evidence_selection.trb",
        &selection_tests(),
        &main,
        &expected.join("\n"),
    );
}

#[test]
fn a_selection_of_the_empty_evidence_traps_for_what_it_lacks() {
    let tests = selection_tests();
    for (name, _) in LACKING {
        let call = format!("std::selection_tests::{name}()");
        let (native, wasm) = run_in_std_on_both_targets_with_native_asan(
            "evidence_selection_lacking.trb",
            &tests,
            &program(&call),
        );
        for (target, output) in [("native", native), ("wasm", wasm)] {
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(!output.status.success(), "{target}: {call}: {stderr}");
            assert!(output.stdout.is_empty(), "{target}: {call}");
            assert!(
                !stderr.contains("AddressSanitizer"),
                "{target}: {call}: {stderr}"
            );
        }
    }
}

#[test]
fn a_cycle_with_a_repeating_instantiation_keeps_its_selection_small() {
    assert_output_in_std_on_both_targets_with_native_asan(
        "evidence_selection_cycles.trb",
        &selection_tests(),
        &program("std::selection_tests::bounded()"),
        &digits(CYCLES.iter().map(|cycle| cycle.bounded)),
    );
}
