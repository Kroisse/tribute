//! Structural tests for the active ability lowering pipeline.
//!
//! These tests assert source-logical CPS signatures, transfer structure, and
//! target-owned root and closure-storage contracts.

use itertools::Itertools;
use salsa_test_macros::salsa_test;
use tribute::Diagnostic;
use tribute::pipeline::{
    NativePipelineStage, OptimizationOptions, compile_ast, compile_with_diagnostics, dump_ir,
    dump_native_ir_at_stage,
};
use tribute_front::SourceCst;
use tribute_ir::calling_convention::DynConventionBearing;
use tribute_ir::continuation_frame;

fn assert_no_diagnostics(stage: &str, diagnostics: &[Diagnostic<'_>]) {
    assert!(
        diagnostics.is_empty(),
        "{stage} emitted diagnostics:\n{}",
        diagnostics.iter().format_with("\n", |diagnostic, f| {
            f(&format_args!(
                "  - [{}] {}",
                diagnostic.phase, diagnostic.message
            ))
        })
    );
}

fn shared_pipeline_ir(db: &dyn salsa::Database, name: &str, code: &str) -> String {
    let source = SourceCst::from_source_str(db, name, code);
    let result = compile_with_diagnostics(db, source);
    assert_no_diagnostics("shared pipeline", &result.diagnostics);

    let (ctx, module) = compile_ast(db, source)
        .expect("shared pipeline should succeed")
        .expect("shared pipeline should produce a module when diagnostics are empty");
    module.op().display(&ctx).to_string()
}

fn native_pipeline_ir<'db>(db: &'db dyn salsa::Database, name: &str, code: &str) -> &'db str {
    let source = SourceCst::from_source_str(db, name, code);
    let ir_text = dump_ir(db, source, true).expect("native pipeline dump should succeed");
    let diagnostics = tribute::pipeline::dump_ir_diagnostics(db, source, true);
    assert_no_diagnostics("native pipeline", &diagnostics);
    ir_text
}

fn assert_shared_cps_contract(ir_text: &str) {
    for required in [
        continuation_frame::NAME_PREFIX,
        "func.func private @\"pkg::main\"",
        "func.tail_call_indirect",
    ] {
        assert!(
            ir_text.contains(required),
            "shared source-logical route must contain `{required}`:\n{ir_text}"
        );
    }
    for forbidden in [
        "__tribute_cps_control",
        "ability.legacy_",
        "tribute_control.",
    ] {
        assert!(
            !ir_text.contains(forbidden),
            "shared source-logical route must not retain `{forbidden}`:\n{ir_text}"
        );
    }
}

/// The root worker is not Cps: each `handle` runs under a value delimiter
/// with its own terminal `Done` and `Dispatch`.
fn assert_native_delimiter_contract(ir_text: &str) {
    for required in [
        continuation_frame::NAME_PREFIX,
        "func.func private @__tribute_main",
        "func.func private @__tribute_delimit_done_0",
        "func.func private @__tribute_delimit_unhandled_0",
        "func.tail_call_indirect",
        "func.call @__tribute_main(",
    ] {
        assert!(
            ir_text.contains(required),
            "native source-logical route must contain `{required}`:\n{ir_text}"
        );
    }
    for forbidden in [
        "__tribute_cps_control",
        "ability.legacy_",
        "tribute_control.",
    ] {
        assert!(
            !ir_text.contains(forbidden),
            "native source-logical route must not retain `{forbidden}`:\n{ir_text}"
        );
    }
}

// Snapshot semantic signature shapes and transfer counts, without SSA IDs,
// generated symbol numbering, or unrelated allocation/layout operations.
fn pipeline_contract_summary(ir_text: &str, native: bool) -> String {
    use std::collections::BTreeMap;
    use std::ops::ControlFlow;
    use tribute_ir::calling_convention::CallingConvention;
    use trunk_ir::dialect::func;
    use trunk_ir::ops::{DialectOp, DialectType};
    use trunk_ir::walk::{WalkAction, walk_op};
    use trunk_ir::{IrContext, TypeRef};

    fn type_shape(ctx: &IrContext, ty: TypeRef) -> String {
        let data = ctx.get_type(ty);
        if let Some(result) = ctx.type_attrs(ty).get_type(continuation_frame::RESULT_ATTR) {
            return format!("Frame<{}>", type_shape(ctx, result));
        }
        // Physicalization consumes the frame answer type, and the generated
        // frame name only numbers it.
        if ctx
            .type_attrs(ty)
            .get_str("name")
            .is_some_and(|name| name.starts_with(continuation_frame::NAME_PREFIX))
        {
            return "Frame".to_owned();
        }
        let mut shape = format!("{}", data.name.display(ctx));
        // A literal layout is labeled by its runtime layout identifier.
        let attrs = ctx.type_attrs(ty);
        if let Some(name) = attrs.get_str("name").or_else(|| attrs.get_str("layout")) {
            shape.push_str(&format!("<{name}>"));
        }
        // A struct layout's parameters are its fields; its name is its shape.
        let is_struct = tribute_ir::dialect::adt::Struct::matches(ctx, ty);
        if !data.params.is_empty() && !is_struct {
            shape.push_str(&format!(
                "<{}>",
                data.params.iter().map(|&ty| type_shape(ctx, ty)).join(", ")
            ));
        }
        shape
    }

    let mut ctx = IrContext::new();
    let module = trunk_ir::parser::parse_module(&mut ctx, ir_text).expect("pipeline IR round trip");
    let mut summary = BTreeMap::new();
    let mut cps_functions = 0;
    let _ = walk_op::<()>(&ctx, module, &mut |op| {
        let Ok(function) = func::Func::from_op(&ctx, op) else {
            return ControlFlow::Continue(WalkAction::Advance);
        };
        let signature = func::FuncSig::from_type_ref(&ctx, function.r#type(&ctx))
            .expect("exact callable signature");
        let convention = DynConventionBearing::of(&ctx, op);
        if native {
            // The boundary consumes the semantic convention; a proper tail
            // transfer is what represents CPS past its exit.
            assert_eq!(convention, None, "convention crossed the boundary exit");
        } else if convention == Some(CallingConvention::Cps) {
            cps_functions += 1;
            let results = signature.results(&ctx);
            assert!(
                results.len() == 1 && type_shape(&ctx, results[0]) == "core.never",
                "CPS functions must have logical Never results"
            );
        }
        // The CPS code of a delimited handle is in the closures lifted out of
        // the named functions, so every function counts.
        if native {
            let _ = walk_op::<()>(&ctx, op, &mut |nested| {
                if func::TailCall::matches(&ctx, nested)
                    || func::TailCallIndirect::matches(&ctx, nested)
                {
                    cps_functions += 1;
                }
                ControlFlow::Continue(WalkAction::Advance)
            });
        }
        // A specialization's instance suffix numbers a generated instance.
        let name = function.sym_name(&ctx).to_string();
        let name = match name.split_once('$') {
            Some((base, instance)) if !instance.contains("::") => base.to_owned(),
            _ => name,
        };
        if !matches!(
            name.as_str(),
            "main"
                | "pkg::main"
                | "pkg::use_console"
                | "pkg::run"
                | "pkg::bump"
                | "pkg::handle_state"
                | "pkg::run_state"
                | "pkg::step"
                | "pkg::run_state_with_console"
                | "pkg::run_all"
                | "__tribute_main"
                | "__tribute_done_k"
                | "__tribute_unhandled"
                | "__tribute_delimit_done_0"
                | "__tribute_delimit_unhandled_0"
        ) {
            return ControlFlow::Continue(WalkAction::Skip);
        }
        let inputs = signature
            .inputs(&ctx)
            .iter()
            .map(|&ty| type_shape(&ctx, ty))
            .join(", ");
        let results = signature
            .results(&ctx)
            .iter()
            .map(|&ty| type_shape(&ctx, ty))
            .join(", ");
        let mut transfers = BTreeMap::<String, usize>::new();
        let _ = walk_op::<()>(&ctx, op, &mut |nested| {
            let data = ctx.op(nested);
            let tail = func::TailCall::matches(&ctx, nested)
                || func::TailCallIndirect::matches(&ctx, nested);
            if tail
                || func::Call::matches(&ctx, nested)
                || func::CallIndirect::matches(&ctx, nested)
                || func::Return::matches(&ctx, nested)
                || func::Unreachable::matches(&ctx, nested)
                || data.name.dialect(&ctx) == tribute_ir::dialect::effect::DIALECT_NAME
            {
                if tail {
                    assert!(
                        ctx.op_result_types(nested).is_empty(),
                        "tail transfer has SSA results"
                    );
                }
                let key = format!(
                    "{} operands={} results={}",
                    data.name.display(&ctx),
                    ctx.op_operands(nested).len(),
                    ctx.op_result_types(nested).len()
                );
                *transfers.entry(key).or_default() += 1;
            }
            ControlFlow::Continue(WalkAction::Advance)
        });
        let convention = if native {
            String::new()
        } else {
            format!("{convention:?} ")
        };
        summary.insert(
            name,
            format!(
                "{convention}({inputs}) -> ({results})\n{}",
                transfers
                    .iter()
                    .map(|(shape, count)| format!("  {shape}: {count}"))
                    .join("\n")
            ),
        );
        ControlFlow::Continue(WalkAction::Skip)
    });
    assert!(cps_functions > 0, "fixture must exercise CPS");
    summary
        .iter()
        .map(|(name, contract)| format!("{name}: {contract}"))
        .join("\n")
}

const DIRECT_FN_SOURCE: &str = r#"
ability Console {
    fn read() -> Int
    fn print(value: Int) -> Nil
}

fn use_console() ->{Console} Int {
    let n = Console::read()
    Console::print(n)
    n
}

fn run() -> Int {
    handle use_console() {
        do result { result }
        fn Console::read() { +41 }
        fn Console::print(value) { Nil }
    }
}

fn main() -> Nil {
    let _ = run()
}
"#;

const RESUMPTIVE_OP_SOURCE: &str = r#"
ability State(s) {
    op get() -> s
    op set(value: s) -> Nil
}

fn bump() ->{State(Int)} Int {
    let n = State::get()
    State::set(n + +1)
    n
}

fn handle_state(comp: fn() ->{e, State(Int)} Int) ->{e} Int {
    handle comp() {
        do result { result }
        op State::get() { become handle_state(fn() { resume +10 }) }
        op State::set(value) { become handle_state(fn() { resume Nil }) }
    }
}

fn run_state() ->{} Int {
    handle_state(bump)
}

fn main() -> Nil {
    let _ = run_state()
}
"#;

const MIXED_NESTED_SOURCE: &str = r#"
ability Console {
    fn read() -> Int
    fn print(value: Int) -> Nil
}

ability State(s) {
    op get() -> s
    op set(value: s) -> Nil
}

fn step() ->{Console, State(Int)} Int {
    let base = Console::read()
    let current = State::get()
    State::set(current + base)
    Console::print(current)
    current + base
}

fn handle_state(comp: fn() ->{e, State(Int)} Int) ->{e} Int {
    handle comp() {
        do result { result }
        op State::get() { become handle_state(fn() { resume +7 }) }
        op State::set(value) { become handle_state(fn() { resume Nil }) }
    }
}

fn run_state_with_console() ->{Console} Int {
    handle_state(step)
}

fn run_all() -> Int {
    handle run_state_with_console() {
        do result { result }
        fn Console::read() { +3 }
        fn Console::print(value) { Nil }
    }
}

fn main() -> Nil {
    let _ = run_all()
}
"#;

const FLOAT_COMPARISON_SOURCE: &str = r#"
fn main() -> Nil {
    let a = 1.0
    let b = 2.0
    let _ = #(a == b, a != b, a < b, a <= b, a > b, a >= b)
}
"#;

#[salsa_test]
fn shared_pipeline_direct_fn_ability_call(db: &salsa::DatabaseImpl) {
    let ir_text = shared_pipeline_ir(db, "direct_fn.trb", DIRECT_FN_SOURCE);
    assert_shared_cps_contract(&ir_text);
    insta::assert_snapshot!(pipeline_contract_summary(&ir_text, false));
    assert!(
        ir_text.contains("func.func private @\"pkg::run\""),
        "{ir_text}"
    );
}

#[salsa_test]
fn shared_pipeline_resumptive_op_continuation(db: &salsa::DatabaseImpl) {
    let ir_text = shared_pipeline_ir(db, "resumptive_op.trb", RESUMPTIVE_OP_SOURCE);
    assert_shared_cps_contract(&ir_text);
    insta::assert_snapshot!(pipeline_contract_summary(&ir_text, false));
    assert!(
        ir_text.contains("func.func private @\"pkg::run_state\""),
        "{ir_text}"
    );
    // The one-shot state is a cell holding its consumed flag.
    assert!(ir_text.contains("heap.cell<core.i1>"), "{ir_text}");
}

#[salsa_test]
fn shared_pipeline_mixed_nested_handler_boundary(db: &salsa::DatabaseImpl) {
    let ir_text = shared_pipeline_ir(db, "mixed_nested.trb", MIXED_NESTED_SOURCE);
    assert_shared_cps_contract(&ir_text);
    insta::assert_snapshot!(pipeline_contract_summary(&ir_text, false));
    assert!(
        ir_text.contains("func.func private @\"pkg::run_all\""),
        "{ir_text}"
    );
}

#[salsa_test]
fn shared_pipeline_float_comparison_predicates(db: &salsa::DatabaseImpl) {
    let ir_text = shared_pipeline_ir(db, "float_comparisons.trb", FLOAT_COMPARISON_SOURCE);
    assert_shared_cps_contract(&ir_text);
    insta::assert_snapshot!(pipeline_contract_summary(&ir_text, false));
    for predicate in [
        "cmpf oeq,",
        "cmpf une,",
        "cmpf olt,",
        "cmpf ole,",
        "cmpf ogt,",
        "cmpf oge,",
    ] {
        assert!(
            ir_text.contains(predicate),
            "missing {predicate}:\n{ir_text}"
        );
    }
}

#[salsa_test]
fn native_pipeline_direct_fn_ability_call_delimits_the_handle(db: &salsa::DatabaseImpl) {
    let ir_text = native_pipeline_ir(db, "direct_fn_native.trb", DIRECT_FN_SOURCE);
    assert_native_delimiter_contract(ir_text);
    insta::assert_snapshot!(pipeline_contract_summary(ir_text, true));
}

#[salsa_test]
fn native_pipeline_resumptive_op_continuation(db: &salsa::DatabaseImpl) {
    let ir_text = native_pipeline_ir(db, "resumptive_op_native.trb", RESUMPTIVE_OP_SOURCE);
    assert_native_delimiter_contract(ir_text);
    insta::assert_snapshot!(pipeline_contract_summary(ir_text, true));
    assert!(ir_text.contains("heap.cell<core.i1>"), "{ir_text}");
}

#[salsa_test]
fn native_pipeline_mixed_nested_handler_boundary(db: &salsa::DatabaseImpl) {
    let ir_text = native_pipeline_ir(db, "mixed_nested_native.trb", MIXED_NESTED_SOURCE);
    assert_native_delimiter_contract(ir_text);
    insta::assert_snapshot!(pipeline_contract_summary(ir_text, true));
}

#[salsa_test]
fn native_pre_backend_lowering_consumes_into_raw_without_call_provenance(db: &salsa::DatabaseImpl) {
    let source = SourceCst::from_source_str(db, "into_raw_boundary.trb", DIRECT_FN_SOURCE);
    let ir = dump_native_ir_at_stage(
        db,
        source,
        NativePipelineStage::AfterRcInsertion,
        OptimizationOptions::production(),
    )
    .expect("native pre-backend IR should be available");
    assert!(!ir.contains("tribute_rt.into_raw"), "{ir}");
    assert!(
        !ir.contains("native_evidence_closure_transfer_destinations"),
        "{ir}"
    );
}
