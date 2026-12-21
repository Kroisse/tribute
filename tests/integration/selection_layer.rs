//! A selection layer carries the selection of a transfer whose frame has no
//! suffix of its own (`design/cps-effects.md`, "Selection 층").
//!
//! No source construct builds one here, so these tests rewrite a compiled
//! program after CPS legalization: the selection of each suffix frame moves
//! to an `ability.selected_frame` around that frame. A suffix layer applies
//! its selection to the evidence it is resumed with; the selection layer
//! instantiates the same selection on that evidence, so the program must
//! print what it printed before, on the native target under the address
//! sanitizer and on the Wasm target.

use std::ops::ControlFlow;

use salsa::Database;
use tribute::pipeline::{
    compile_frontend_for_shared_route, emit_from_boundary_exit, emit_native_from_boundary_exit,
    run_shared_middle_end_from_cps_legalization, run_target_to_boundary_exit,
    run_to_cps_legalization,
};
use tribute::{SourceCst, TributeDatabaseImpl};
use tribute_ir::dialect::ability;
use tribute_ir::dialect::tribute_control::{EVIDENCE_PLAN_ATTR, EvidenceStep};
use tribute_passes::abi_boundary::TargetKind;
use trunk_ir::ops::DialectOp;
use trunk_ir::refs::{OpRef, ValueRef};
use trunk_ir::walk::{WalkAction, walk_op};
use trunk_ir::{IrContext, Module};

use crate::common::{NativeTestBinary, assert_target_outputs, run_wasm};

/// How many selection layers the rewrite built.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Layers {
    /// Layers around a suffix frame.
    pub(crate) first: usize,
    /// Layers around another layer.
    pub(crate) stacked: usize,
}

/// Build the selection layer of `plan` around `frame` after `after`.
fn push_layer(
    ctx: &mut IrContext,
    after: OpRef,
    frame: ValueRef,
    plan: Vec<EvidenceStep>,
) -> ability::SelectedFrame {
    let layer = ability::SelectedFrame::operands(frame)
        .evidence_plan(plan)
        .build(ctx, ctx.op(after).location);
    let block = after
        .parent_block(ctx)
        .expect("a frame is built in a block");
    ctx.insert_op_after(block, after, layer.op_ref());
    layer
}

/// Move the selection of every suffix frame of `module` to a selection
/// layer around it, and return how many layers that built.
///
/// A selection that names an ability instance at its top level goes on top
/// of two more layers, one that duplicates the handler of that instance and
/// one that masks the copy. Together they select the evidence itself, so
/// the three layers make the selection of the one.
fn move_suffix_selections_to_layers(ctx: &mut IrContext, module: Module) -> Layers {
    let mut selecting = Vec::new();
    let _ = walk_op::<()>(ctx, module.op(), &mut |op| {
        if let Ok(suffix) = ability::SuffixFrame::from_op(ctx, op)
            && ctx.op_attrs(op).contains_key(EVIDENCE_PLAN_ATTR)
        {
            selecting.push(suffix);
        }
        ControlFlow::Continue(WalkAction::Advance)
    });
    let mut layers = Layers::default();
    for suffix in &selecting {
        let op = suffix.op_ref();
        let plan: Vec<_> = suffix
            .evidence_plan(ctx)
            .expect("the suffix frame selects")
            .collect();
        ctx.op_attrs_mut(op).remove(EVIDENCE_PLAN_ATTR);
        let frame = suffix.result(ctx);
        let instance = plan.iter().find_map(EvidenceStep::instance).cloned();
        let mut built = Vec::new();
        if let Some(instance) = instance {
            built.push(vec![EvidenceStep::Dup(instance.clone())]);
            built.push(vec![EvidenceStep::Mask(instance)]);
        }
        built.push(plan);
        layers.first += 1;
        layers.stacked += built.len() - 1;

        // Build the layers on a stand-in for the frame, so that replacing
        // the frame's uses leaves the innermost layer's operand alone.
        let (mut after, mut selected) = (op, frame);
        let mut innermost = None;
        for plan in built {
            let layer = push_layer(ctx, after, selected, plan);
            innermost.get_or_insert(layer.op_ref());
            (after, selected) = (layer.op_ref(), layer.result(ctx));
        }
        ctx.replace_all_uses(frame, selected);
        ctx.set_op_operand(innermost.expect("one layer at least"), 0, frame);
    }
    layers
}

/// Compile `code` for `target` with every suffix selection moved to a
/// selection layer. Returns the binary and the layers built.
fn compile_with_selection_layers(name: &str, code: &str, target: TargetKind) -> (Vec<u8>, Layers) {
    let frontend = TributeDatabaseImpl::default().attach(|db| {
        let source = SourceCst::from_source_str(db, name, code);
        compile_frontend_for_shared_route(db, source).expect("the program compiles")
    });
    let (mut ctx, module) = run_to_cps_legalization(frontend).expect("CPS legalization");
    let layers = move_suffix_selections_to_layers(&mut ctx, module);
    run_shared_middle_end_from_cps_legalization(&mut ctx, module)
        .unwrap_or_else(|error| panic!("{name}: shared middle-end: {error}"));
    run_target_to_boundary_exit(&mut ctx, module, target)
        .unwrap_or_else(|error| panic!("{name}: {target:?} boundary: {error}"));
    let binary = match target {
        TargetKind::Native => emit_native_from_boundary_exit(&mut ctx, module, true),
        TargetKind::Wasm => emit_from_boundary_exit(&mut ctx, module, target),
    }
    .unwrap_or_else(|error| panic!("{name}: {target:?} emission: {error}"));
    (binary, layers)
}

/// Assert that `code` prints `expected_stdout` on both targets when its
/// suffix selections are selection layers. Returns the layers built.
pub(crate) fn assert_output_with_selection_layers(
    name: &str,
    code: &str,
    expected_stdout: &str,
) -> Layers {
    let (object, layers) = compile_with_selection_layers(name, code, TargetKind::Native);
    let (wasm, _) = compile_with_selection_layers(name, code, TargetKind::Wasm);
    assert_target_outputs(
        name,
        expected_stdout,
        NativeTestBinary::from_object_bytes(&object).run_with_stdin(b""),
        run_wasm(&wasm),
    );
    layers
}

/// A computation resumed through selection layers keeps its selection: the
/// callback's operations pass the internal handler both before and after
/// each resumption. The program builds layers around suffix frames and
/// around other layers.
#[test]
fn a_resumed_selection_layer_keeps_its_selection() {
    let code = r#"use std::io::{Io, print_line}

ability State(s) {
    op get() -> s
    op set(value: s) -> Nil
}

fn run_state(comp: fn() ->{e, State(s)} a, init: s) ->{e} a {
    handle comp() {
        do result { result }
        op State::get() { become run_state(fn() { resume init }, init) }
        op State::set(v) { become run_state(fn() { resume Nil }, v) }
    }
}

fn twice_counted(f: fn() ->{e} Nil) ->{e} Int {
    run_state(fn() {
        f()
        State::set(State::get() + +1)
        f()
        State::set(State::get() + +1)
        State::get()
    }, +0)
}

fn main() ->{Io} Nil {
    let outer = run_state(fn() {
        let calls = twice_counted(fn() { State::set(State::get() + +10) })
        calls * +100 + State::get()
    }, +0)
    print_line(Int::to_string(outer))
}
"#;
    let layers = assert_output_with_selection_layers("resumed_selection_layer.trb", code, "220");
    assert!(layers.first > 0, "the program builds no selection layer");
    assert!(layers.stacked > 0, "the program stacks no selection layer");
}
