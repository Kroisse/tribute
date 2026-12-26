use super::*;
use crate::native::rc_materialization::materialize;
use crate::native::type_converter::native_type_converter;
use trunk_ir::op_interface::{
    Branch, BranchSuccessor, BranchSuccessors, ControlFlowInterfaceError,
};
use trunk_ir::parser::parse_test_module;
use trunk_ir::types::TypeDataBuilder;
use trunk_ir_cranelift_backend::passes::func_to_clif;

use crate::test_support::assert_unchanged_on_error;

/// Build the plan with the production ownership policy and a fresh cache.
fn production_plan(
    ctx: &IrContext,
    module: Module,
) -> Result<NativeOwnershipPlan, OwnershipPlanError> {
    build_native_ownership_plan(
        ctx,
        module,
        NativeOwnershipPlanOptions::production(),
        &mut Default::default(),
    )
}

// Branch terminators whose interface models are deliberately wrong.
#[trunk_ir::dialect]
mod test {
    #[implements(Branch)]
    fn incomplete_branch() {
        #[successor(exit)]
        {}
    }

    #[implements(Branch)]
    fn missing_edge_branch() {
        #[successor(exit)]
        {}
    }

    #[implements(Branch)]
    fn reversed_branch() {
        #[successor(left)]
        {}
        #[successor(right)]
        {}
    }

    #[implements(Branch)]
    fn multi_forwarding_branch(value: Value<_>) {
        #[successor(left)]
        {}
        #[successor(right)]
        {}
    }
}

impl Branch for IncompleteBranch {
    fn successors(&self, _ctx: &IrContext) -> Result<BranchSuccessors, ControlFlowInterfaceError> {
        Err(ControlFlowInterfaceError::new(
            "test branch interface is incomplete",
        ))
    }
}

impl Branch for MissingEdgeBranch {
    fn successors(&self, _ctx: &IrContext) -> Result<BranchSuccessors, ControlFlowInterfaceError> {
        Ok(BranchSuccessors::default())
    }
}

impl Branch for ReversedBranch {
    fn successors(&self, ctx: &IrContext) -> Result<BranchSuccessors, ControlFlowInterfaceError> {
        Ok(BranchSuccessors::new([
            BranchSuccessor::new(self.right(ctx), []),
            BranchSuccessor::new(self.left(ctx), []),
        ]))
    }
}

impl Branch for MultiForwardingBranch {
    fn successors(&self, ctx: &IrContext) -> Result<BranchSuccessors, ControlFlowInterfaceError> {
        let forwarded = self.value(ctx);
        Ok(BranchSuccessors::new([
            BranchSuccessor::new(self.left(ctx), [forwarded]),
            BranchSuccessor::new(self.right(ctx), [forwarded]),
        ]))
    }
}

/// Build the plan with the production policy except last-use moves, so every
/// owning destination acquires its own unit.
fn acquiring_plan(
    ctx: &IrContext,
    module: Module,
) -> Result<NativeOwnershipPlan, OwnershipPlanError> {
    build_native_ownership_plan(
        ctx,
        module,
        NativeOwnershipPlanOptions {
            move_units_at_last_use: false,
            move_fields_from_dying_owners: false,
            ..NativeOwnershipPlanOptions::production()
        },
        &mut Default::default(),
    )
}

/// Build the plan with the production policy except field moves, so a
/// projection keeps acquiring its unit when its owner dies.
fn build_without_field_moves(ir: &str) -> (IrContext, Module, NativeOwnershipPlan) {
    let mut ctx = IrContext::new();
    let module = parse_test_module(&mut ctx, ir);
    let plan = build_native_ownership_plan(
        &ctx,
        module,
        NativeOwnershipPlanOptions {
            move_fields_from_dying_owners: false,
            ..NativeOwnershipPlanOptions::production()
        },
        &mut Default::default(),
    )
    .expect("typed ownership plan");
    (ctx, module, plan)
}

fn build(ir: &str) -> (IrContext, Module, NativeOwnershipPlan) {
    let mut ctx = IrContext::new();
    let module = parse_test_module(&mut ctx, ir);
    let before = module.op().display(&ctx).to_string();
    let plan = production_plan(&ctx, module).expect("typed ownership plan");
    assert_eq!(module.op().display(&ctx).to_string(), before);
    (ctx, module, plan)
}

fn count(function: &FunctionOwnershipPlan, kind: ActionKind) -> usize {
    function
        .actions()
        .iter()
        .filter(|action| action.kind == kind)
        .count()
}

fn assert_plan_error_unchanged(ir: &str, expected: &str) {
    let mut ctx = IrContext::new();
    let module = parse_test_module(&mut ctx, ir);
    let error =
        assert_unchanged_on_error(&mut ctx, module, |ctx, module| production_plan(ctx, module));
    assert!(
        error.to_string().contains(expected),
        "unexpected error: {error}"
    );
}

#[test]
fn bodyless_scalar_declarations_need_no_target_binding_or_ownership_actions() {
    let (ctx, module, plan) = build(
        r#"core.module @test {
        func.func private @external(%value: core.i32) -> core.i32
        func.func private @caller(%value: core.i32) -> core.i32 {
            %result = func.call @external(%value) : (core.i32) -> core.i32
            func.return %result
        }
    }"#,
    );
    assert!(plan.function(&SymbolPath::new(["external"])).is_none());
    assert!(
        plan.function(&SymbolPath::new(["caller"]))
            .unwrap()
            .actions()
            .is_empty()
    );
    plan.validate_against(&ctx, module).unwrap();
    assert_plan_error_unchanged(
        r#"core.module @test {
            func.func private @external(%value: core.i32) -> core.i32
            func.func private @caller() -> core.i32 {
                %result = func.call @external() : () -> core.i32
                func.return %result
            }
        }"#,
        "call arguments differ from the exact callable signature",
    );
    assert_plan_error_unchanged(
        "core.module @test { func.func private @managed(%value: tribute_rt.anyref) -> tribute_rt.anyref }",
        "bodyless native declaration exposes a managed reference",
    );
}

#[test]
fn malformed_callable_bodies_fail_before_ownership_analysis_without_mutation() {
    assert_plan_error_unchanged(
        "core.module @test { \"func.func\"() ({}) {sym_name = \"empty\", sym_visibility = \"private\", type = func.func_sig<() -> ()>} }",
        "func.func @empty: body has no entry block",
    );
    let mut ctx = IrContext::new();
    let module = parse_test_module(
        &mut ctx,
        "core.module @test { func.func private @extra() { func.return } }",
    );
    let op = module.ops(&ctx)[0];
    let extra = ctx.create_region(ctx.op(op).location, []);
    ctx.push_op_region(op, extra);
    let before: trunk_ir::RegionList = ctx.op_regions(op).collect();
    let error = production_plan(&ctx, module).expect_err("multiple bodies");
    assert!(
        error
            .to_string()
            .contains("func.func @extra: has more than one body region"),
        "{error}"
    );
    assert!(ctx.op_regions(op).eq(before));
}

#[test]
fn revalidation_rejects_a_declaration_changed_to_an_empty_body() {
    let (mut ctx, module, plan) = build("core.module @test { func.func private @external() }");
    let op = module.ops(&ctx)[0];
    let body = ctx.create_region(ctx.op(op).location, []);
    ctx.push_op_region(op, body);
    let before = module.op().display(&ctx).to_string();
    let error = plan
        .validate_against(&ctx, module)
        .expect_err("malformed declaration must not be omitted");
    assert!(
        error
            .to_string()
            .contains("func.func @external: body has no entry block"),
        "{error}"
    );
    assert_eq!(module.op().display(&ctx).to_string(), before);
}

#[test]
fn ordinary_result_contract_requires_one_value_and_preserves_zero_width_results() {
    let mut ctx = IrContext::new();
    let module = parse_test_module(
        &mut ctx,
        r#"core.module @test {
        func.func private @values(%one: core.i32, %two: core.i32, %nil: core.nil, %never: core.never) { func.unreachable }
    }"#,
    );
    let function = func::Func::from_op(&ctx, module.ops(&ctx)[0]).unwrap();
    let entry = ctx.region(function.body(&ctx)).blocks[0];
    let values = ctx.block_args(entry);
    let managed = HashSet::default();
    let check = |values: &[ValueRef], expected: &[TypeRef]| {
        actions::validate_result_contract(&ctx, values, expected, &managed, "test result")
    };
    let scalar = ctx.value_ty(values[0]);
    assert!(check(&[], &[scalar]).is_err());
    assert!(check(&values[..1], &[scalar]).is_ok());
    assert!(check(&values[..2], &[scalar]).is_err());
    assert!(check(&[], &[]).is_ok());
    assert!(check(&values[..1], &[]).is_err());
    for &value in &values[2..] {
        let ty = ctx.value_ty(value);
        assert!(check(&[], &[ty]).is_ok());
        assert!(check(&[value], &[ty]).is_ok());
        assert!(check(&[value, value], &[ty]).is_err());
    }
}

#[test]
fn typed_plan_options_preserve_or_elide_only_proven_parameter_and_field_borrows() {
    let ir = r#"core.module @test {
  !Child = adt.struct<"Child",(core.i32)>
  !ChildRef = adt.struct<"Child">
  !Box = adt.struct<"Box",(!ChildRef)>
  !BoxRef = adt.struct<"Box">
  func.func private @observe(%child: !ChildRef) -> core.i32 {
    %value = adt.struct_get %child {field = 0, type = !Child} : core.i32
    func.return %value
  }
  func.func private @forward(%child: !ChildRef) -> core.i32 {
    %value = func.call @observe(%child) : (!ChildRef) -> core.i32
    func.return %value
  }
  func.func private @load(%owner: !BoxRef) -> core.i32 {
    %child = adt.struct_get %owner {field = 0, type = !Box} : !ChildRef
    %value = func.call @observe(%child) : (!ChildRef) -> core.i32
    func.return %value
  }
}"#;
    let mut ctx = IrContext::new();
    let module = parse_test_module(&mut ctx, ir);
    let preserved = build_native_ownership_plan(
        &ctx,
        module,
        NativeOwnershipPlanOptions {
            elide_proven_borrowed_parameters: false,
            elide_proven_field_borrows: false,
            move_units_at_last_use: false,
            move_fields_from_dying_owners: false,
        },
        &mut Default::default(),
    )
    .expect("preserved typed plan");
    let elided = production_plan(&ctx, module).expect("elided typed plan");

    let preserved_forward = preserved.function(&SymbolPath::new(["forward"])).unwrap();
    let elided_forward = elided.function(&SymbolPath::new(["forward"])).unwrap();
    assert_eq!(preserved_forward.entries(), [EntryOwnership::Retained]);
    assert_eq!(elided_forward.entries(), [EntryOwnership::Borrowed]);
    assert_eq!(count(preserved_forward, ActionKind::EntryAcquire), 1);
    assert_eq!(count(elided_forward, ActionKind::EntryAcquire), 0);

    let load_op = ctx
        .op_region(
            elided
                .function(&SymbolPath::new(["load"]))
                .unwrap()
                .operation(),
            0,
        )
        .unwrap();
    let load = ctx.op_result(ctx.block(ctx.region(load_op).blocks[0]).ops[0], 0);
    let projection = ctx.block(ctx.region(load_op).blocks[0]).ops[0];
    let preserved_load = preserved.function(&SymbolPath::new(["load"])).unwrap();
    let elided_load = elided.function(&SymbolPath::new(["load"])).unwrap();
    assert!(preserved_load.actions().iter().any(|action| {
        action.kind == ActionKind::CopyAcquire
            && action.value == load
            && action.anchor == ActionAnchor::After(projection)
    }));
    assert!(
        preserved_load
            .actions()
            .iter()
            .any(|action| action.kind == ActionKind::FinalRelease && action.value == load)
    );
    assert!(elided_load.actions().iter().any(|action| {
        action.kind == ActionKind::BorrowLoad
            && action.value == load
            && action.anchor == ActionAnchor::After(projection)
    }));
    assert!(
        !elided_load
            .actions()
            .iter()
            .any(|action| action.kind == ActionKind::FinalRelease && action.value == load)
    );
}

#[test]
fn continuation_frame_capture_has_entry_store_and_deep_release_plan() {
    let (_ctx, _module, plan) = build(
        r#"core.module @test {
  !Frame = adt.struct<"ContinuationFrame",(core.i32)>
  !FrameRef = adt.struct<"ContinuationFrame">
  !Env = adt.struct<"continuation_env",(!FrameRef, func.func_sig<() -> core.nil>)>
  func.func private @capture(%frame: !FrameRef, %code: func.func_sig<() -> core.nil>) -> core.nil {
    %env = adt.struct_new(%frame, %code) : (!FrameRef, func.func_sig<() -> core.nil>) -> !Env
    func.return
  }
}"#,
    );
    let function = plan.function(&SymbolPath::new(["capture"])).unwrap();
    assert_eq!(
        function.entries(),
        [EntryOwnership::Retained, EntryOwnership::Plain]
    );
    // The capture is the frame's last use, so the environment takes the
    // frame's entry unit.
    assert_eq!(count(function, ActionKind::EntryAcquire), 1);
    assert_eq!(count(function, ActionKind::StoreAcquire), 0);
    assert_eq!(count(function, ActionKind::StoreTransfer), 1);
    assert_eq!(count(function, ActionKind::FinalRelease), 1);
    assert_eq!(
        plan.rtti_types()[0].fields,
        [FieldKind::Managed, FieldKind::Raw]
    );
}

#[test]
fn continuation_frame_capture_materializes_the_typed_entry_and_store_actions() {
    let ir = r#"core.module @test {
  !Frame = adt.struct<"ContinuationFrame",(core.i32)>
  !FrameRef = adt.struct<"ContinuationFrame">
  !Env = adt.struct<"continuation_env",(!FrameRef, func.func_sig<() -> core.nil>)>
  func.func private @capture(%frame: !FrameRef, %code: func.func_sig<() -> core.nil>) -> core.nil {
    %env = adt.struct_new(%frame, %code) : (!FrameRef, func.func_sig<() -> core.nil>) -> !Env
    func.return
  }
}"#;
    let mut ctx = IrContext::new();
    let module = parse_test_module(&mut ctx, ir);
    let plan = acquiring_plan(&ctx, module).expect("typed ownership plan");
    let capture = plan.function(&SymbolPath::new(["capture"])).unwrap();
    assert_eq!(
        count(capture, ActionKind::EntryAcquire) + count(capture, ActionKind::StoreAcquire),
        2
    );

    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
    let materialized = module.op().display(&ctx).to_string();
    assert_eq!(
        materialized.matches("tribute_rt.retain").count(),
        2,
        "{materialized}"
    );
    assert!(materialized.contains("adt.struct_new"), "{materialized}");
    assert_eq!(
        materialized.matches("tribute_rt.release").count(),
        2,
        "{materialized}"
    );
    // Frame payload is i32 (4 bytes) and the environment payload is two
    // native pointers (16 bytes); each release carries the 8-byte RC header.
    assert!(materialized.contains("alloc_size = 12"), "{materialized}");
    assert!(materialized.contains("alloc_size = 24"), "{materialized}");
}

#[test]
fn a_box_releases_its_layout_object() {
    let mut ctx = IrContext::new();
    let module = parse_test_module(
        &mut ctx,
        r#"core.module @test {
  !Point = adt.struct<"Point", (core.i32)>
  !Ints = adt.array<core.i32>
  func.func private @point(%x: core.i32) -> heap.box<!Point> {
    %p = adt.struct_new(%x) : (core.i32) -> !Point
    %b = heap.box_value %p : heap.box<!Point>
    func.return %b
  }
  func.func private @ints(%x: core.i32) -> heap.box<!Ints> {
    %a = adt.array_of %x {type = !Ints} : !Ints
    %b = heap.box_value %a : heap.box<!Ints>
    func.return %b
  }
  func.func private @drop(%x: core.i32) -> core.nil {
    %point = func.call @point(%x) : (core.i32) -> heap.box<!Point>
    %ints = func.call @ints(%x) : (core.i32) -> heap.box<!Ints>
    func.return
  }
}"#,
    );
    let plan = acquiring_plan(&ctx, module).expect("typed ownership plan");
    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
    let materialized = module.op().display(&ctx).to_string();
    let drop = materialized
        .split("func.func private @drop")
        .nth(1)
        .expect("the caller is printed");
    // The struct box releases its i32 payload (4) and the header (8); the
    // array box's size depends on its length, so its header RTTI resolves it.
    assert_eq!(drop.matches("tribute_rt.release").count(), 2, "{drop}");
    assert!(drop.contains("alloc_size = 12"), "{drop}");
    assert!(drop.contains("alloc_size = 0"), "{drop}");
}

#[test]
fn nested_continuation_frame_closure_releases_use_exact_header_inclusive_sizes() {
    let mut ctx = IrContext::new();
    let module = parse_test_module(
        &mut ctx,
        r#"core.module @test {
  !Frame = adt.struct<"ContinuationFrame",(core.i32)>
  !FrameRef = adt.struct<"ContinuationFrame">
  !Base = adt.struct<(tribute_rt.convention_table_ref), {layout = "closure"}>
  !_closure = adt.struct<(tribute_rt.convention_table_ref, !FrameRef), {closure_base = !Base, layout = "closure_captures"}>
  func.func private @capture(%frame: !FrameRef) -> core.nil {
    %code = arith.constant 0 : core.i32
    %closure = adt.struct_new(%code, %frame) : (core.i32, !FrameRef) -> !_closure
    func.return
  }
}"#,
    );
    let plan = acquiring_plan(&ctx, module).expect("typed ownership plan");
    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
    let materialized = module.op().display(&ctx).to_string();
    // Frame: i32 payload (4) + header (8). The closure's size depends on its
    // native capture layout, so its header RTTI resolves it at release.
    assert!(materialized.contains("alloc_size = 12"), "{materialized}");
    assert!(materialized.contains("alloc_size = 0"), "{materialized}");
}

#[test]
fn native_evidence_hands_the_dispatcher_to_the_runtime_as_a_managed_value() {
    let mut ctx = IrContext::new();
    let module = parse_test_module(
        &mut ctx,
        r#"core.module @test {
  !_closure = adt.struct<(tribute_rt.convention_table_ref), {layout = "closure"}>
  !"std::runtime::evidence::Marker" = adt.struct<"std::runtime::evidence::Marker", (core.i32, core.i32)>
  !Evidence = adt.array<adt.struct<"std::runtime::evidence::Marker">>
  !"std::Option$std::runtime::Dispatch" = adt.enum<"std::Option$std::runtime::Dispatch", [(), (!_closure)]>
  !OptionRef = adt.enum<"std::Option$std::runtime::Dispatch">
  adt.enum_decl "std::Option$std::runtime::Dispatch" !"std::Option$std::runtime::Dispatch" ["None", "Some"]
  func.func private @"std::runtime::evidence::extend"(%ev: !Evidence, %id: core.i32, %prompt: core.i32, %tr: !OptionRef, %outer: !Evidence) -> !Evidence {
    func.return %ev
  }
  func.func private @install(%evidence: !Evidence, %prompt: core.i32) -> !Evidence {
    %code = arith.constant 0 : core.i32
    %closure = adt.struct_new(%code) : (core.i32) -> !_closure
    %extended = effect.extend @State %evidence, %prompt, %closure, %evidence : !Evidence
    func.return %extended
  }
}"#,
    );
    let runtime = crate::evidence_lowering::prepare_evidence_runtime(&ctx, module).unwrap();
    let install = module
        .ops(&ctx)
        .iter()
        .find_map(|&op| {
            func::Func::from_op(&ctx, op)
                .ok()
                .filter(|f| f.sym_name(&ctx) == "install")
        })
        .unwrap();
    crate::evidence_lowering::lower_evidence_func(&mut ctx, install, &runtime).unwrap();

    let lowered = module.op().display(&ctx).to_string();
    assert!(!lowered.contains("tribute_rt.into_raw"), "{lowered}");
    let plan = production_plan(&ctx, module).expect("typed ownership plan");
    let install = plan.function(&SymbolPath::new(["install"])).unwrap();
    assert_eq!(count(install, ActionKind::IntoRawTransfer), 0);
    // The closure's unit moves into the `Some` it is stored in.
    assert_eq!(count(install, ActionKind::StoreTransfer), 1, "{lowered}");
}

#[test]
fn internal_closure_raw_pointer_handoff_outside_native_evidence_fails_closed() {
    assert_plan_error_unchanged(
        r#"core.module @test {
  !_closure = adt.struct<(tribute_rt.convention_table_ref), {layout = "closure"}>
  func.func private @escape(%value: core.ptr) -> core.nil attributes {abi = "C"} {
    func.unreachable
  }
  func.func private @install() -> core.nil {
    %code = arith.constant 0 : core.i32
    %env = tribute_rt.null : tribute_rt.anyref
    %closure = adt.struct_new(%code) : (core.i32) -> !_closure
    %raw = core.unrealized_conversion_cast %closure : !_closure to core.ptr
    %result = func.call @escape(%raw) : (core.ptr) -> core.nil
    func.return
  }
}"#,
        "is viewed as a raw pointer; use tribute_rt.into_raw",
    );
}

#[test]
fn into_raw_transfers_one_exact_closure_unit_without_materializing_rc() {
    let (mut ctx, module, plan) = build(
        r#"core.module @test {
  !_closure = adt.struct<(tribute_rt.convention_table_ref), {layout = "closure"}>
  func.func private @install() -> core.nil {
    %code = arith.constant 0 : core.i32
    %env = tribute_rt.null : tribute_rt.anyref
    %closure = adt.struct_new(%code) : (core.i32) -> !_closure
    %raw = tribute_rt.into_raw %closure : core.ptr
    func.return
  }
}"#,
    );
    let install = plan.function(&SymbolPath::new(["install"])).unwrap();
    assert_eq!(count(install, ActionKind::IntoRawTransfer), 1);
    let transferred = install
        .actions()
        .iter()
        .find(|action| action.kind == ActionKind::IntoRawTransfer)
        .expect("into_raw transfer")
        .value;
    assert!(
        !install.actions().iter().any(|action| {
            action.kind == ActionKind::FinalRelease && action.value == transferred
        })
    );

    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
    let materialized = module.op().display(&ctx).to_string();
    assert!(
        materialized.contains("tribute_rt.into_raw"),
        "{materialized}"
    );
}

fn into_raw_fixture(transfers: &str) -> String {
    [
        r#"core.module @test {
  !_closure = adt.struct<(tribute_rt.convention_table_ref), {layout = "closure"}>
  func.func private @transfers() -> core.nil {
    %code = arith.constant 0 : core.i32
    %env = tribute_rt.null : tribute_rt.anyref
    %closure = adt.struct_new(%code) : (core.i32) -> !_closure
"#,
        transfers,
        r#"
    func.return
  }
}"#,
    ]
    .concat()
}

#[test]
fn nested_field_borrow_keeps_the_outer_owner_alive_through_the_last_use() {
    let (ctx, _module, plan) = build(
        r#"core.module @test {
  !Child = adt.struct<"Child",(core.i32)>
  !ChildRef = adt.struct<"Child">
  !Inner = adt.struct<"Inner",(!ChildRef)>
  !InnerRef = adt.struct<"Inner">
  !Box = adt.struct<"Box",(!InnerRef)>
  func.func private @observe(%child: !ChildRef) -> core.i32 {
    %value = adt.struct_get %child {field = 0, type = !Child} : core.i32
    func.return %value
  }
  func.func private @load(%child: !ChildRef) -> core.nil {
    %inner = adt.struct_new(%child) : (!ChildRef) -> !InnerRef
    %owner = adt.struct_new(%inner) : (!InnerRef) -> !Box
    %loaded = adt.struct_get %owner {field = 0, type = !Box} : !InnerRef
    %erased = core.unrealized_conversion_cast %loaded : !InnerRef to tribute_rt.anyref
    %restored = core.unrealized_conversion_cast %erased : tribute_rt.anyref to !InnerRef
    %nested = adt.struct_get %restored {field = 0, type = !Inner} : !ChildRef
    %value = func.call @observe(%nested) : (!ChildRef) -> core.i32
    func.return
  }
}"#,
    );
    let function = plan.function(&SymbolPath::new(["load"])).unwrap();
    let body = ctx.op_region(function.operation(), 0).unwrap();
    let block = ctx.region(body).blocks[0];
    let box_layout = ctx.type_alias_by_text("Box").unwrap();
    let mut owner = None;
    let mut call = None;
    for &op in &ctx.block(block).ops {
        if adt::StructNew::from_op(&ctx, op).is_ok_and(|new| new.layout(&ctx) == box_layout) {
            owner = Some(ctx.op_result(op, 0));
        }
        if func::Call::matches(&ctx, op) {
            call = Some(op);
        }
    }
    let owner = owner.expect("outer owner");
    let call = call.expect("nested borrowed field use");
    assert!(function.actions().iter().any(|action| {
        action.kind == ActionKind::FinalRelease
            && action.value == owner
            && action.anchor == ActionAnchor::After(call)
    }));
}

#[test]
fn into_raw_grouped_transfers_acquire_exact_extra_units_before_the_first_transfer() {
    for (count, transfers) in [
        (
            2,
            "    %first = tribute_rt.into_raw %closure : core.ptr\n    %second = tribute_rt.into_raw %closure : core.ptr",
        ),
        (
            3,
            "    %first = tribute_rt.into_raw %closure : core.ptr\n    %second = tribute_rt.into_raw %closure : core.ptr\n    %third = tribute_rt.into_raw %closure : core.ptr",
        ),
    ] {
        let (mut ctx, module, plan) = build(&into_raw_fixture(transfers));
        let function = plan.function(&SymbolPath::new(["transfers"])).unwrap();
        let transfer_actions = function
            .actions()
            .iter()
            .filter(|action| action.kind == ActionKind::IntoRawTransfer)
            .collect::<Vec<_>>();
        let source = transfer_actions[0].value;
        let ActionAnchor::Before(first) = transfer_actions[0].anchor else {
            panic!("first transfer must have a before anchor");
        };
        assert_eq!(transfer_actions.len(), count);
        assert!(transfer_actions.iter().all(|action| action.value == source));
        let copies = function
            .actions()
            .iter()
            .filter(|action| action.kind == ActionKind::CopyAcquire && action.value == source)
            .collect::<Vec<_>>();
        assert_eq!(copies.len(), count - 1);
        assert!(copies.iter().enumerate().all(|(index, action)| {
            action.anchor == ActionAnchor::Before(first) && action.destination == (index + 1) as u32
        }));
        assert!(
            !function.actions().iter().any(|action| {
                action.kind == ActionKind::FinalRelease && action.value == source
            })
        );

        materialize(&mut ctx, module, &plan).expect("typed RC materialization");
        let materialized = module.op().display(&ctx).to_string();
        let retain = materialized
            .find("tribute_rt.retain")
            .expect("grouped transfers require a retain");
        let transfer = materialized
            .find("tribute_rt.into_raw")
            .expect("fixture contains an into_raw transfer");
        assert!(retain < transfer, "{materialized}");
    }
}

#[test]
fn into_raw_group_validation_ignores_preserved_field_borrow_acquire() {
    let ir = r#"core.module @test {
  !_closure = adt.struct<(tribute_rt.convention_table_ref), {layout = "closure"}>
  !Owner = adt.struct<"Owner",(!_closure)>
  func.func private @transfers() -> core.nil {
    %code = arith.constant 0 : core.i32
    %env = tribute_rt.null : tribute_rt.anyref
    %stored = adt.struct_new(%code) : (core.i32) -> !_closure
    %owner = adt.struct_new(%stored) : (!_closure) -> !Owner
    %closure = adt.struct_get %owner {field = 0, type = !Owner} : !_closure
    %first = tribute_rt.into_raw %closure : core.ptr
    %second = tribute_rt.into_raw %closure : core.ptr
    func.return
  }
}"#;
    let mut ctx = IrContext::new();
    let module = parse_test_module(&mut ctx, ir);
    let plan = build_native_ownership_plan(
        &ctx,
        module,
        NativeOwnershipPlanOptions {
            elide_proven_borrowed_parameters: true,
            elide_proven_field_borrows: false,
            move_units_at_last_use: false,
            move_fields_from_dying_owners: false,
        },
        &mut Default::default(),
    )
    .expect("typed ownership plan with preserved field borrows");
    let function = plan.function(&SymbolPath::new(["transfers"])).unwrap();
    let transfers = function
        .actions()
        .iter()
        .filter(|action| action.kind == ActionKind::IntoRawTransfer)
        .collect::<Vec<_>>();
    let source = transfers[0].value;
    assert!(function.actions().iter().any(|action| {
        action.kind == ActionKind::CopyAcquire
            && action.value == source
            && matches!(action.anchor, ActionAnchor::After(_))
    }));

    materialize(&mut ctx, module, &plan)
        .expect("field-borrow acquisition is not a grouped-transfer acquisition");
}

#[test]
fn into_raw_rejects_non_transfer_and_cross_block_uses_before_mutation() {
    assert_plan_error_unchanged(
        r#"core.module @test {
  !_closure = adt.struct<(tribute_rt.convention_table_ref), {layout = "closure"}>
  func.func private @later_use() -> !_closure {
    %code = arith.constant 0 : core.i32
    %env = tribute_rt.null : tribute_rt.anyref
    %closure = adt.struct_new(%code) : (core.i32) -> !_closure
    %raw = tribute_rt.into_raw %closure : core.ptr
    func.return %closure
  }
}"#,
        "all direct closure uses to be exact same-block transfers",
    );
    assert_plan_error_unchanged(
        r#"core.module @test {
  !_closure = adt.struct<(tribute_rt.convention_table_ref), {layout = "closure"}>
  func.func private @cross_block() -> core.nil {
    ^entry:
      %code = arith.constant 0 : core.i32
      %env = tribute_rt.null : tribute_rt.anyref
      %closure = adt.struct_new(%code) : (core.i32) -> !_closure
      %first = tribute_rt.into_raw %closure : core.ptr
      cf.br [^next]
    ^next:
      %second = tribute_rt.into_raw %closure : core.ptr
      func.return
  }
}"#,
        "all direct closure uses to be exact same-block transfers",
    );
}

#[test]
fn stale_grouped_into_raw_plan_fails_before_materialization() {
    let (mut ctx, module, mut plan) = build(&into_raw_fixture(
        "    %first = tribute_rt.into_raw %closure : core.ptr\n    %second = tribute_rt.into_raw %closure : core.ptr",
    ));
    let actions = &mut plan
        .functions
        .iter_mut()
        .find(|function| function.symbol == ["transfers"])
        .unwrap()
        .actions;
    let second = actions
        .iter()
        .rposition(|action| action.kind == ActionKind::IntoRawTransfer)
        .unwrap();
    actions.remove(second);
    assert_unchanged_on_error(&mut ctx, module, |ctx, module| {
        materialize(ctx, module, &plan)
    });
}

#[test]
fn into_raw_rejects_non_closure_input_before_mutation() {
    assert_plan_error_unchanged(
        r#"core.module @test {
  func.func private @invalid(%raw: core.ptr) -> core.nil {
    %again = tribute_rt.into_raw %raw : core.ptr
    func.return
  }
}"#,
        "requires the exact managed closure layout and a core.ptr result",
    );
}

#[test]
fn materialization_releases_the_replaced_cell_value_and_fails_before_mutation() {
    let (mut ctx, module, plan) = build(
        r#"core.module @test {
  !NodeRef = adt.struct<"Node">
  !Node = adt.struct<"Node",(!NodeRef)>
  func.func private @replace(%cell: heap.cell<!NodeRef>, %old: !NodeRef, %new: !NodeRef) -> core.nil {
    heap.cell_set %cell, %new
    func.return
  }
}"#,
    );
    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
    let materialized = module.op().display(&ctx).to_string();
    let retain = materialized.rfind("tribute_rt.retain").unwrap();
    let get = materialized.find("heap.cell_get").unwrap();
    let release = materialized.find("tribute_rt.release %").unwrap();
    let set = materialized.find("heap.cell_set").unwrap();
    assert!(
        retain < get && get < release && release < set,
        "{materialized}"
    );
    assert!(materialized.contains("alloc_size = 16"), "{materialized}");

    let (mut ctx, module, mut stale) = build(
        r#"core.module @test {
  !NodeRef = adt.struct<"Node">
  !Node = adt.struct<"Node",(!NodeRef)>
  func.func private @replace(%cell: heap.cell<!NodeRef>, %new: !NodeRef) -> core.nil {
    heap.cell_set %cell, %new
    func.return
  }
}"#,
    );
    let action = stale.functions[0]
        .actions
        .iter_mut()
        .find(|action| action.kind == ActionKind::ReleaseReplacedField)
        .unwrap();
    action.destination = 1;
    assert_unchanged_on_error(&mut ctx, module, |ctx, module| {
        materialize(ctx, module, &stale)
    });
}

#[test]
fn duplicate_owning_destinations_and_null_are_explicit() {
    let (_ctx, _module, plan) = build(
        r#"core.module @test {
  !NodeRef = adt.struct<"Node">
  !Node = adt.struct<"Node",(!NodeRef, !NodeRef)>
  func.func private @duplicate(%value: !NodeRef) -> !NodeRef {
    %node = adt.struct_new(%value, %value) : (!NodeRef, !NodeRef) -> !NodeRef
    func.return %node
  }
  func.func private @null() -> heap.box<nullable !NodeRef> {
    %null = heap.null : heap.box<nullable !NodeRef>
    func.return %null
  }
  func.func private @replace(%cell: heap.cell<!NodeRef>, %value: !NodeRef) -> core.nil {
    heap.cell_set %cell, %value
    func.return
  }
}"#,
    );
    // The value's last use moves its unit into one field; the other field
    // acquires.
    let duplicate = plan.function(&SymbolPath::new(["duplicate"])).unwrap();
    assert_eq!(count(duplicate, ActionKind::StoreTransfer), 1);
    assert_eq!(count(duplicate, ActionKind::StoreAcquire), 1);
    assert_eq!(count(duplicate, ActionKind::ReturnTransfer), 1);
    let null = plan.function(&SymbolPath::new(["null"])).unwrap();
    assert_eq!(count(null, ActionKind::ReturnTransfer), 1);
    assert_eq!(count(null, ActionKind::EntryAcquire), 0);
    assert_eq!(count(null, ActionKind::FinalRelease), 0);
    let replace = plan.function(&SymbolPath::new(["replace"])).unwrap();
    assert_eq!(count(replace, ActionKind::StoreTransfer), 1);
    assert_eq!(count(replace, ActionKind::ReleaseReplacedField), 1);
}

const LAST_USE_MOVES: &str = r#"core.module @test {
  !Child = adt.struct<"Child",(core.i32)>
  !ChildRef = adt.struct<"Child">
  !Box = adt.struct<"Box",(!ChildRef)>
  !BoxRef = adt.struct<"Box">
  !Outer = adt.struct<"Outer",(!BoxRef)>
  !OuterRef = adt.struct<"Outer">
  func.func private @sink(%value: !ChildRef {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.unreachable
  }
  func.func private @sink_and_keep(%value: !ChildRef {tribute.ownership = "consumed"}, %kept: !ChildRef) {
    func.unreachable
  }
  func.func private @store_last(%child: !ChildRef) -> !BoxRef {
    %box = adt.struct_new(%child) : (!ChildRef) -> !BoxRef
    func.return %box
  }
  func.func private @store_then_call(%child: !ChildRef) -> !BoxRef {
    %box = adt.struct_new(%child) : (!ChildRef) -> !BoxRef
    func.call @sink(%child) : (!ChildRef) -> ()
    func.return %box
  }
  func.func private @store_owner_then_read(%child: !ChildRef) -> core.i32 {
    %owner = adt.struct_new(%child) : (!ChildRef) -> !BoxRef
    %loaded = adt.struct_get %owner {field = 0, type = !Box} : !ChildRef
    %outer = adt.struct_new(%owner) : (!BoxRef) -> !OuterRef
    %value = adt.struct_get %loaded {field = 0, type = !Child} : core.i32
    func.return %value
  }
  func.func private @consumed_and_kept(%child: !ChildRef) -> core.nil {
    func.call @sink_and_keep(%child, %child) : (!ChildRef, !ChildRef) -> ()
    func.return
  }
  func.func private @live_across(%condition: core.i1, %child: !ChildRef) -> !BoxRef {
    ^entry:
      %box = adt.struct_new(%child) : (!ChildRef) -> !BoxRef
      cf.cond_br %condition [^use, ^skip]
    ^use:
      func.call @sink(%child) : (!ChildRef) -> ()
      func.return %box
    ^skip:
      func.return %box
  }
}"#;

const BOX_CAST: &str = r#"core.module @test {
  !Point = adt.struct<"Point", (core.i32, tribute_rt.anyref)>
  func.func private @is_null(%point: heap.box<!Point>) -> core.i1 {
    %nullable = heap.cast %point : heap.box<!Point> to heap.box<nullable !Point>
    %null = heap.is_null %nullable : heap.box<nullable !Point>
    func.return %null
  }
}"#;

const BOX_ROUND_TRIP: &str = r#"core.module @test {
  !Ints = adt.array<core.i32>
  func.func private @len(%x: core.i32) -> core.index {
    %ints = adt.array_of %x {type = !Ints} : !Ints
    %boxed = heap.box_value %ints : heap.box<!Ints>
    %unboxed = heap.unbox_value %boxed : !Ints
    %len = adt.array_len %unboxed : core.index
    func.return %len
  }
}"#;

#[test]
fn boxing_and_unboxing_share_one_unit() {
    let (ctx, _module, plan) = build(BOX_ROUND_TRIP);
    let function = plan.function(&SymbolPath::new(["len"])).unwrap();
    let [ints, boxed, unboxed] =
        [0, 1, 2].map(|index| ctx.op_result(entry_op(&ctx, &plan, "len", index), 0));
    let read = entry_op(&ctx, &plan, "len", 3);

    // The array, its box, and the unboxed value are one root: only the
    // array is released, once, after the last read through the others.
    assert!(final_releases(function, boxed).is_empty());
    assert!(final_releases(function, unboxed).is_empty());
    assert_eq!(final_releases(function, ints), [ActionAnchor::After(read)]);
}

#[test]
fn a_box_cast_shares_its_source_unit() {
    let (ctx, _module, plan) = build(BOX_CAST);
    let function = plan.function(&SymbolPath::new(["is_null"])).unwrap();

    // The cast result is its source, so it is never released on its own.
    let cast = ctx.op_result(entry_op(&ctx, &plan, "is_null", 0), 0);
    assert!(final_releases(function, cast).is_empty());
}

/// The `index`th operation of a fixture function's entry block.
fn entry_op(
    ctx: &IrContext,
    plan: &NativeOwnershipPlan,
    name: &'static str,
    index: usize,
) -> OpRef {
    ctx.block(function_blocks(ctx, plan, name)[0]).ops[index]
}

fn entry_arg(
    ctx: &IrContext,
    plan: &NativeOwnershipPlan,
    name: &'static str,
    index: usize,
) -> ValueRef {
    ctx.block_args(function_blocks(ctx, plan, name)[0])[index]
}

#[test]
fn last_use_store_or_consumed_call_moves_the_value_unit() {
    let (mut ctx, module, plan) = build(LAST_USE_MOVES);
    let function = |name: &'static str| plan.function(&SymbolPath::new([name])).unwrap();

    // Storing a value at its last use moves its unit into the field.
    let child = entry_arg(&ctx, &plan, "store_last", 0);
    let new = entry_op(&ctx, &plan, "store_last", 0);
    let store_last = function("store_last");
    assert!(has_action(
        store_last,
        ActionKind::StoreTransfer,
        child,
        ActionAnchor::Before(new)
    ));
    assert_eq!(count(store_last, ActionKind::StoreAcquire), 0);
    assert!(final_releases(store_last, child).is_empty());

    // A store before a later use acquires; the later consumed call is the
    // last use and moves the unit.
    let child = entry_arg(&ctx, &plan, "store_then_call", 0);
    let new = entry_op(&ctx, &plan, "store_then_call", 0);
    let call = entry_op(&ctx, &plan, "store_then_call", 1);
    let store_then_call = function("store_then_call");
    assert!(has_action(
        store_then_call,
        ActionKind::StoreAcquire,
        child,
        ActionAnchor::Before(new)
    ));
    assert!(has_action(
        store_then_call,
        ActionKind::CallTransfer,
        child,
        ActionAnchor::Before(call)
    ));
    assert_eq!(count(store_then_call, ActionKind::CallAcquire), 0);
    assert!(final_releases(store_then_call, child).is_empty());

    // A value stored in one block but used in a successor acquires at the
    // store. Its last use in the successor moves the unit, and the other
    // successor releases it on entry.
    let blocks = function_blocks(&ctx, &plan, "live_across");
    let [_, used, skip] = blocks.as_slice() else {
        panic!("three-block fixture")
    };
    let child = entry_arg(&ctx, &plan, "live_across", 1);
    let new = entry_op(&ctx, &plan, "live_across", 0);
    let call = ctx.block(*used).ops[0];
    let live_across = function("live_across");
    assert!(has_action(
        live_across,
        ActionKind::StoreAcquire,
        child,
        ActionAnchor::Before(new)
    ));
    assert!(has_action(
        live_across,
        ActionKind::CallTransfer,
        child,
        ActionAnchor::Before(call)
    ));
    assert_eq!(
        final_releases(live_across, child),
        [ActionAnchor::BlockStart(*skip)]
    );

    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
}

#[test]
fn last_use_moves_need_every_use_at_the_operation_to_take_a_unit() {
    let (mut ctx, module, plan) = build(LAST_USE_MOVES);
    let function = |name: &'static str| plan.function(&SymbolPath::new([name])).unwrap();

    // A borrow derived from the owner is used after the owner is stored, so
    // the owner keeps its unit until then.
    let owner = ctx.op_result(entry_op(&ctx, &plan, "store_owner_then_read", 0), 0);
    let outer = entry_op(&ctx, &plan, "store_owner_then_read", 2);
    let read = entry_op(&ctx, &plan, "store_owner_then_read", 3);
    let store_owner = function("store_owner_then_read");
    assert!(has_action(
        store_owner,
        ActionKind::StoreAcquire,
        owner,
        ActionAnchor::Before(outer)
    ));
    assert_eq!(
        final_releases(store_owner, owner),
        [ActionAnchor::After(read)]
    );

    // The callee may release the consumed unit while it still reads the
    // same value through its other parameter.
    let child = entry_arg(&ctx, &plan, "consumed_and_kept", 0);
    let call = entry_op(&ctx, &plan, "consumed_and_kept", 0);
    let consumed_and_kept = function("consumed_and_kept");
    assert!(has_action(
        consumed_and_kept,
        ActionKind::CallAcquire,
        child,
        ActionAnchor::Before(call)
    ));
    assert_eq!(count(consumed_and_kept, ActionKind::CallTransfer), 0);
    assert_eq!(
        final_releases(consumed_and_kept, child),
        [ActionAnchor::After(call)]
    );

    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
}

#[test]
fn acquiring_policy_keeps_every_owning_destination_acquiring() {
    let mut ctx = IrContext::new();
    let module = parse_test_module(&mut ctx, LAST_USE_MOVES);
    let plan = acquiring_plan(&ctx, module).expect("typed ownership plan");
    for name in ["store_last", "store_then_call", "live_across"] {
        let function = plan.function(&SymbolPath::new([name])).unwrap();
        assert_eq!(count(function, ActionKind::StoreTransfer), 0, "{name}");
        assert_eq!(count(function, ActionKind::CallTransfer), 0, "{name}");
    }
    let store_last = plan.function(&SymbolPath::new(["store_last"])).unwrap();
    let child = entry_arg(&ctx, &plan, "store_last", 0);
    let new = entry_op(&ctx, &plan, "store_last", 0);
    assert!(has_action(
        store_last,
        ActionKind::StoreAcquire,
        child,
        ActionAnchor::Before(new)
    ));
    assert_eq!(
        final_releases(store_last, child),
        [ActionAnchor::After(new)]
    );
}

const FIELD_MOVES: &str = r#"core.module @test {
  !Env = adt.struct<"Env",(core.i32)>
  !EnvRef = adt.struct<"Env">
  !Inner = adt.struct<"Inner",(!EnvRef)>
  !InnerRef = adt.struct<"Inner">
  !Outer = adt.struct<"Outer",(!InnerRef, core.i32)>
  !OuterRef = adt.struct<"Outer">
  !Pair = adt.struct<"Pair",(!EnvRef, !EnvRef)>
  !PairRef = adt.struct<"Pair">
  !Wrapper = adt.struct<"Wrapper",(!EnvRef)>
  !WrapperRef = adt.struct<"Wrapper">
  func.func private @sink(%env: !EnvRef {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.unreachable
  }
  func.func private @nested(%outer: !OuterRef {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    %inner = adt.struct_get %outer {field = 0, type = !Outer} : !InnerRef
    %env = adt.struct_get %inner {field = 0, type = !Inner} : !EnvRef
    func.tail_call @sink(%env) : (!EnvRef) -> ()
  }
  func.func private @store_one(%pair: !PairRef {tribute.ownership = "consumed"}) -> !WrapperRef {
    %left = adt.struct_get %pair {field = 0, type = !Pair} : !EnvRef
    %wrapper = adt.struct_new(%left) : (!EnvRef) -> !WrapperRef
    func.return %wrapper
  }
  func.func private @owner_used_after(%outer: !OuterRef {tribute.ownership = "consumed"}) -> core.i32 {
    %inner = adt.struct_get %outer {field = 0, type = !Outer} : !InnerRef
    %env = adt.struct_get %inner {field = 0, type = !Inner} : !EnvRef
    %wrapper = adt.struct_new(%env) : (!EnvRef) -> !WrapperRef
    %count = adt.struct_get %outer {field = 1, type = !Outer} : core.i32
    func.return %count
  }
  func.func private @read_twice(%pair: !PairRef {tribute.ownership = "consumed"}) -> !WrapperRef {
    %left = adt.struct_get %pair {field = 0, type = !Pair} : !EnvRef
    %again = adt.struct_get %pair {field = 0, type = !Pair} : !EnvRef
    %value = adt.struct_get %again {field = 0, type = !Env} : core.i32
    %wrapper = adt.struct_new(%left) : (!EnvRef) -> !WrapperRef
    func.return %wrapper
  }
  func.func private @owner_live_across(%condition: core.i1, %pair: !PairRef {tribute.ownership = "consumed"}) -> !WrapperRef {
    ^entry:
      %left = adt.struct_get %pair {field = 0, type = !Pair} : !EnvRef
      %wrapper = adt.struct_new(%left) : (!EnvRef) -> !WrapperRef
      cf.cond_br %condition [^read, ^skip]
    ^read:
      %right = adt.struct_get %pair {field = 1, type = !Pair} : !EnvRef
      %value = adt.struct_get %right {field = 0, type = !Env} : core.i32
      func.return %wrapper
    ^skip:
      func.return %wrapper
  }
}"#;

fn has_kind(function: &FunctionOwnershipPlan, kind: ActionKind, value: ValueRef) -> bool {
    function
        .actions()
        .iter()
        .any(|action| action.kind == kind && action.value == value)
}

#[test]
fn a_dying_owner_moves_its_field_units_through_nested_projections() {
    let (mut ctx, module, plan) = build(FIELD_MOVES);

    // The frame moves the closure out, the closure moves the environment
    // out, and the environment's unit goes to the tail call: nothing is
    // acquired or released on its own.
    let nested = plan.function(&SymbolPath::new(["nested"])).unwrap();
    let outer = entry_arg(&ctx, &plan, "nested", 0);
    let inner = ctx.op_result(entry_op(&ctx, &plan, "nested", 0), 0);
    let env = ctx.op_result(entry_op(&ctx, &plan, "nested", 1), 0);
    assert!(has_kind(nested, ActionKind::ReleaseMoving, outer));
    assert!(has_kind(nested, ActionKind::FieldMove, inner));
    assert!(has_kind(nested, ActionKind::ReleaseMoving, inner));
    assert!(has_kind(nested, ActionKind::FieldMove, env));
    assert!(has_kind(nested, ActionKind::TailTransfer, env));
    assert_eq!(count(nested, ActionKind::CopyAcquire), 0);
    assert_eq!(count(nested, ActionKind::FinalRelease), 0);

    // A moved field becomes owned at the owner's release and its store is
    // its last use; the owner's other managed field is released by the
    // unique path.
    let store_one = plan.function(&SymbolPath::new(["store_one"])).unwrap();
    let left = ctx.op_result(entry_op(&ctx, &plan, "store_one", 0), 0);
    let new = entry_op(&ctx, &plan, "store_one", 1);
    assert!(has_kind(store_one, ActionKind::FieldMove, left));
    assert!(has_action(
        store_one,
        ActionKind::StoreTransfer,
        left,
        ActionAnchor::Before(new)
    ));
    assert_eq!(count(store_one, ActionKind::StoreAcquire), 0);

    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
    let materialized = module.op().display(&ctx).to_string();
    assert!(
        materialized.contains("release_offsets = [8]"),
        "{materialized}"
    );
    let (moving, _) = materialized
        .split_once("func.func private @owner_used_after")
        .unwrap();
    assert_eq!(moving.matches("tribute_rt.retain").count(), 0, "{moving}");
}

#[test]
fn a_moved_field_used_twice_acquires_once_and_moves_at_its_last_use() {
    let (ctx, _module, plan) = build(
        r#"core.module @test {
  !Env = adt.struct<"Env",(core.i32)>
  !EnvRef = adt.struct<"Env">
  !Pair = adt.struct<"Pair",(!EnvRef, !EnvRef)>
  !PairRef = adt.struct<"Pair">
  !Wrapper = adt.struct<"Wrapper",(!EnvRef)>
  !WrapperRef = adt.struct<"Wrapper">
  func.func private @twice(%pair: !PairRef {tribute.ownership = "consumed"}) -> !PairRef {
    %left = adt.struct_get %pair {field = 0, type = !Pair} : !EnvRef
    %first = adt.struct_new(%left) : (!EnvRef) -> !WrapperRef
    %second = adt.struct_new(%left, %left) : (!EnvRef, !EnvRef) -> !PairRef
    func.return %second
  }
}"#,
    );
    let twice = plan.function(&SymbolPath::new(["twice"])).unwrap();
    let left = ctx.op_result(entry_op(&ctx, &plan, "twice", 0), 0);
    let first = entry_op(&ctx, &plan, "twice", 1);
    let second = entry_op(&ctx, &plan, "twice", 2);
    assert!(has_kind(twice, ActionKind::FieldMove, left));
    assert!(has_action(
        twice,
        ActionKind::StoreAcquire,
        left,
        ActionAnchor::Before(first)
    ));
    assert!(has_action(
        twice,
        ActionKind::StoreTransfer,
        left,
        ActionAnchor::Before(second)
    ));
    assert!(final_releases(twice, left).is_empty());
}

#[test]
fn owners_released_after_the_same_operation_move_their_own_fields() {
    let (mut ctx, module, plan) = build(
        r#"core.module @test {
  !Env = adt.struct<"Env",(core.i32)>
  !EnvRef = adt.struct<"Env">
  !Pair = adt.struct<"Pair",(!EnvRef, !EnvRef)>
  !PairRef = adt.struct<"Pair">
  func.func private @peek(%first: !PairRef, %second: !PairRef) -> core.nil {
    func.return
  }
  func.func private @both(%first: !PairRef {tribute.ownership = "consumed"}, %second: !PairRef {tribute.ownership = "consumed"}) -> !PairRef {
    %left = adt.struct_get %first {field = 0, type = !Pair} : !EnvRef
    %right = adt.struct_get %second {field = 1, type = !Pair} : !EnvRef
    func.call @peek(%first, %second) : (!PairRef, !PairRef) -> ()
    %pair = adt.struct_new(%left, %right) : (!EnvRef, !EnvRef) -> !PairRef
    func.return %pair
  }
}"#,
    );
    let both = plan.function(&SymbolPath::new(["both"])).unwrap();
    let call = entry_op(&ctx, &plan, "both", 2);
    for index in 0..2 {
        let owner = entry_arg(&ctx, &plan, "both", index);
        let field = ctx.op_result(entry_op(&ctx, &plan, "both", index), 0);
        assert!(has_action(
            both,
            ActionKind::ReleaseMoving,
            owner,
            ActionAnchor::After(call)
        ));
        assert!(has_action(
            both,
            ActionKind::FieldMove,
            field,
            ActionAnchor::After(call)
        ));
    }

    // Each moving release takes only the field its owner was read from.
    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
    let materialized = module.op().display(&ctx).to_string();
    assert!(
        materialized
            .contains("tribute_rt.release_moving %0, %2 {alloc_size = 24, release_offsets = [8]}"),
        "{materialized}"
    );
    assert!(
        materialized
            .contains("tribute_rt.release_moving %1, %3 {alloc_size = 24, release_offsets = [0]}"),
        "{materialized}"
    );
}

#[test]
fn a_cell_read_keeps_its_own_unit_instead_of_moving() {
    let (ctx, _module, plan) = build(
        r#"core.module @test {
  !Env = adt.struct<"Env",(core.i32)>
  !EnvRef = adt.struct<"Env">
  !Wrapper = adt.struct<"Wrapper",(!EnvRef)>
  !WrapperRef = adt.struct<"Wrapper">
  func.func private @store_one(%cell: heap.cell<!EnvRef> {tribute.ownership = "consumed"}) -> !WrapperRef {
    %left = heap.cell_get %cell : !EnvRef
    %wrapper = adt.struct_new(%left) : (!EnvRef) -> !WrapperRef
    func.return %wrapper
  }
}"#,
    );
    let store_one = plan.function(&SymbolPath::new(["store_one"])).unwrap();
    let get = entry_op(&ctx, &plan, "store_one", 0);
    let left = ctx.op_result(get, 0);
    assert_eq!(count(store_one, ActionKind::ReleaseMoving), 0);
    assert_eq!(count(store_one, ActionKind::FieldMove), 0);
    assert!(has_action(
        store_one,
        ActionKind::CopyAcquire,
        left,
        ActionAnchor::After(get)
    ));
}

#[test]
fn a_field_move_needs_the_owner_to_end_before_the_moved_uses() {
    let (_ctx, _module, plan) = build(FIELD_MOVES);
    // The owner is read after the store, the field is read twice, or the
    // owner lives into another block: each keeps the acquire and the
    // ordinary release.
    for name in ["owner_used_after", "read_twice", "owner_live_across"] {
        let function = plan.function(&SymbolPath::new([name])).unwrap();
        assert_eq!(count(function, ActionKind::ReleaseMoving), 0, "{name}");
        assert_eq!(count(function, ActionKind::FieldMove), 0, "{name}");
        assert!(count(function, ActionKind::StoreAcquire) > 0, "{name}");
    }
    // Moving the closure out of the frame is still possible in
    // `owner_used_after`, but the frame is read after the closure's last
    // use, so neither level moves.
}

/// An owner whose field moves keeps its unit for the moving release, so its
/// last use, in a call or a store, acquires one instead of taking it.
#[test]
fn an_owner_whose_field_moves_keeps_its_unit_at_its_last_use() {
    let (ctx, _module, plan) = build(
        r#"core.module @test {
  !Name = adt.struct<"Name",(core.i32)>
  !NameRef = adt.struct<"Name">
  !Held = adt.struct<"Held",(!NameRef)>
  !HeldRef = adt.struct<"Held">
  !Pair = adt.struct<"Pair",(!HeldRef)>
  !PairRef = adt.struct<"Pair">
  func.func @consume(%held: !HeldRef {tribute.ownership = "consumed"}) -> !HeldRef {
    func.return %held
  }
  func.func @call_last(%held: !HeldRef {tribute.ownership = "consumed"}) -> !NameRef {
    %name = adt.struct_get %held {field = 0, type = !Held} : !NameRef
    %rest = func.call @consume(%held) : (!HeldRef) -> !HeldRef
    func.return %name
  }
  func.func @store_last(%held: !HeldRef {tribute.ownership = "consumed"}) -> !NameRef {
    %name = adt.struct_get %held {field = 0, type = !Held} : !NameRef
    %pair = adt.struct_new(%held) : (!HeldRef) -> !PairRef
    func.return %name
  }
}"#,
    );
    for (name, acquire, transfer) in [
        (
            "call_last",
            ActionKind::CallAcquire,
            ActionKind::CallTransfer,
        ),
        (
            "store_last",
            ActionKind::StoreAcquire,
            ActionKind::StoreTransfer,
        ),
    ] {
        let function = plan.function(&SymbolPath::new([name])).unwrap();
        let get = entry_op(&ctx, &plan, name, 0);
        let last_use = entry_op(&ctx, &plan, name, 1);
        let held = ctx.op_operands(get)[0];
        let field = ctx.op_result(get, 0);
        assert!(
            has_action(function, acquire, held, ActionAnchor::Before(last_use)),
            "{name}"
        );
        assert_eq!(count(function, transfer), 0, "{name}");
        for (kind, value) in [
            (ActionKind::ReleaseMoving, held),
            (ActionKind::FieldMove, field),
        ] {
            assert!(
                has_action(function, kind, value, ActionAnchor::After(last_use)),
                "{name}: {kind:?}"
            );
        }
    }
}

#[test]
fn an_owned_root_returned_twice_acquires_a_unit_per_extra_position() {
    let ir = r#"core.module @test {
  !Box = adt.struct<"Box",(core.i32)>
  !BoxRef = adt.struct<"Box">
  func.func private @twice(%value: core.i32) -> (!BoxRef, !BoxRef) {
    %box = adt.struct_new(%value) : (core.i32) -> !Box
    func.return %box, %box
  }
}"#;
    let (_ctx, _module, plan) = build(ir);
    let function = plan.function(&SymbolPath::new(["twice"])).unwrap();
    assert_eq!(count(function, ActionKind::ReturnTransfer), 2);
    assert_eq!(count(function, ActionKind::CopyAcquire), 1);
    assert_eq!(count(function, ActionKind::FinalRelease), 0);

    let mut ctx = IrContext::new();
    let module = parse_test_module(&mut ctx, ir);
    let plan = production_plan(&ctx, module).expect("typed ownership plan");
    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
    let materialized = module.op().display(&ctx).to_string();
    assert_eq!(
        materialized.matches("tribute_rt.retain").count(),
        1,
        "{materialized}"
    );
    assert_eq!(
        materialized.matches("tribute_rt.release").count(),
        0,
        "{materialized}"
    );
}

#[test]
fn borrowed_load_return_acquires_a_transfer_unit() {
    let (_ctx, _module, plan) = build(
        r#"core.module @test {
  !Child = adt.struct<"Child",(core.i32)>
  !ChildRef = adt.struct<"Child">
  !Box = adt.struct<"Box",(!ChildRef)>
  !BoxRef = adt.struct<"Box">
  func.func private @load(%owner: !BoxRef) -> !ChildRef {
    %child = adt.struct_get %owner {field = 0, type = !Box} : !ChildRef
    func.return %child
  }
}"#,
    );
    let function = plan.function(&SymbolPath::new(["load"])).unwrap();
    assert_eq!(function.entries(), [EntryOwnership::Borrowed]);
    assert_eq!(count(function, ActionKind::BorrowLoad), 1);
    assert_eq!(count(function, ActionKind::CopyAcquire), 1);
    assert_eq!(count(function, ActionKind::ReturnTransfer), 1);
    assert_eq!(count(function, ActionKind::FinalRelease), 0);
}

#[test]
fn a_public_definition_retains_a_parameter_its_private_twin_borrows() {
    let (_ctx, _module, plan) = build(
        r#"core.module @test {
  !Child = adt.struct<"Child",(core.i32)>
  !ChildRef = adt.struct<"Child">
  func.func @exported(%child: !ChildRef) -> core.i32 {
    %value = adt.struct_get %child {field = 0, type = !Child} : core.i32
    func.return %value
  }
  func.func private @internal(%child: !ChildRef) -> core.i32 {
    %value = adt.struct_get %child {field = 0, type = !Child} : core.i32
    func.return %value
  }
}"#,
    );
    let exported = plan.function(&SymbolPath::new(["exported"])).unwrap();
    let internal = plan.function(&SymbolPath::new(["internal"])).unwrap();
    assert_eq!(exported.entries(), [EntryOwnership::Retained]);
    assert_eq!(internal.entries(), [EntryOwnership::Borrowed]);
}

#[test]
fn reading_a_parameter_borrows_it_but_writing_into_its_object_retains_it() {
    let (_ctx, _module, plan) = build(
        r#"core.module @test {
  !Child = adt.struct<"Child",(core.i32)>
  !ChildRef = adt.struct<"Child">
  !Children = adt.array<!ChildRef>
  func.func private @length(%children: !Children) -> core.index {
    %len = adt.array_len %children : core.index
    func.return %len
  }
  func.func private @read(%cell: heap.cell<!ChildRef>) -> !ChildRef {
    %child = heap.cell_get %cell : !ChildRef
    func.return %child
  }
  func.func private @write(%cell: heap.cell<!ChildRef>, %child: !ChildRef) {
    heap.cell_set %cell, %child
    func.return
  }
}"#,
    );
    for name in ["length", "read"] {
        let function = plan.function(&SymbolPath::new([name])).unwrap();
        assert_eq!(function.entries(), [EntryOwnership::Borrowed], "{name}");
    }
    let write = plan.function(&SymbolPath::new(["write"])).unwrap();
    assert_eq!(
        write.entries(),
        [EntryOwnership::Retained, EntryOwnership::Retained]
    );
}

/// The value each `@read*` fixture function first reads.
fn first_read(
    ctx: &IrContext,
    plan: &NativeOwnershipPlan,
    name: &'static str,
) -> (OpRef, ValueRef) {
    let function = plan.function(&SymbolPath::new([name])).unwrap();
    let body = ctx.op_region(function.operation(), 0).unwrap();
    let entry = ctx.region(body).blocks[0];
    let get = ctx.block(entry).ops[0];
    (get, ctx.op_result(get, 0))
}

#[test]
fn a_cell_read_acquires_its_own_unit() {
    let (mut ctx, module, plan) = build(
        r#"core.module @test {
  !Child = adt.struct<"Child",(core.i32)>
  !ChildRef = adt.struct<"Child">
  !Pair = adt.struct<"Pair",(!ChildRef)>
  !PairRef = adt.struct<"Pair">
  func.func private @read_then_replace(%cell: heap.cell<!ChildRef>, %new: !ChildRef) -> !ChildRef {
    %old = heap.cell_get %cell : !ChildRef
    heap.cell_set %cell, %new
    func.return %old
  }
  func.func private @read_only(%cell: heap.cell<!ChildRef>) -> !ChildRef {
    %child = heap.cell_get %cell : !ChildRef
    func.return %child
  }
  func.func private @read_struct(%owner: !PairRef) -> !ChildRef {
    %child = adt.struct_get %owner {field = 0, type = !Pair} : !ChildRef
    func.return %child
  }
}"#,
    );
    // A write through this or another reference to the cell, or in a called
    // function, releases the value it replaces, so no cell read may borrow.
    // The type decides; no writer need be in sight.
    for name in ["read_then_replace", "read_only"] {
        let function = plan.function(&SymbolPath::new([name])).unwrap();
        let (get, child) = first_read(&ctx, &plan, name);
        assert_eq!(count(function, ActionKind::BorrowLoad), 0, "{name}");
        assert!(
            function.actions().iter().any(|action| {
                action.kind == ActionKind::CopyAcquire
                    && action.value == child
                    && action.anchor == ActionAnchor::After(get)
            }),
            "{name}"
        );
    }
    let read_struct = plan.function(&SymbolPath::new(["read_struct"])).unwrap();
    assert_eq!(count(read_struct, ActionKind::BorrowLoad), 1);

    let (get, old) = first_read(&ctx, &plan, "read_then_replace");
    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
    let block = get.parent_block(&ctx).unwrap();
    let ops = &ctx.block(block).ops;
    let position = |found: &dyn Fn(OpRef) -> bool| ops.iter().position(|&op| found(op)).unwrap();
    let acquire = position(&|op| {
        tribute_ir::dialect::tribute_rt::Retain::matches(&ctx, op) && ctx.op_operands(op) == [old]
    });
    let replaced_release =
        position(&|op| tribute_ir::dialect::tribute_rt::Release::matches(&ctx, op));
    assert!(position(&|op| op == get) < acquire && acquire < replaced_release);
}

/// The single managed `adt.struct_get` of a fixture function: the operation,
/// its borrowed result and the owner it reads.
fn borrowed_projection(
    ctx: &IrContext,
    plan: &NativeOwnershipPlan,
    name: &'static str,
) -> (OpRef, ValueRef, ValueRef) {
    let function = plan.function(&SymbolPath::new([name])).unwrap();
    let body = ctx.op_region(function.operation(), 0).unwrap();
    let mut gets = ctx.region(body).blocks.iter().flat_map(|&block| {
        ctx.block(block).ops.iter().copied().filter(|&op| {
            adt::StructGet::matches(ctx, op)
                && plan.is_managed_type(ctx, ctx.op_result_types(op)[0])
        })
    });
    let get = gets.next().expect("one managed projection");
    assert!(gets.next().is_none(), "one managed projection");
    assert!(
        function.actions().iter().any(|action| {
            action.kind == ActionKind::BorrowLoad && action.anchor == ActionAnchor::After(get)
        }),
        "{name} borrows its projection"
    );
    (get, ctx.op_result(get, 0), ctx.op_operands(get)[0])
}

fn has_action(
    function: &FunctionOwnershipPlan,
    kind: ActionKind,
    value: ValueRef,
    anchor: ActionAnchor,
) -> bool {
    function
        .actions()
        .iter()
        .any(|action| action.kind == kind && action.value == value && action.anchor == anchor)
}

/// Position in `block` of the materialized retain or release of `value`.
fn rc_position(ctx: &IrContext, block: BlockRef, retain: bool, value: ValueRef) -> usize {
    use tribute_ir::dialect::tribute_rt::{Release, Retain};
    ctx.block(block)
        .ops
        .iter()
        .position(|&op| {
            let matches = if retain {
                Retain::matches(ctx, op)
            } else {
                Release::matches(ctx, op)
            };
            matches && ctx.op_operands(op) == [value]
        })
        .expect("materialized RC operation")
}

fn op_position(ctx: &IrContext, op: OpRef) -> (BlockRef, usize) {
    let block = op.parent_block(ctx).unwrap();
    let position = ctx.block(block).ops.iter().position(|&other| other == op);
    (block, position.unwrap())
}

#[test]
fn borrowed_projection_proper_tail_transfer_acquires_before_the_owner_dies() {
    let (mut ctx, module, plan) = build_without_field_moves(
        r#"core.module @test {
  !Child = adt.struct<"Child",(core.i32)>
  !ChildRef = adt.struct<"Child">
  !Box = adt.struct<"Box",(!ChildRef)>
  !BoxRef = adt.struct<"Box">
  func.func private @sink(%value: !ChildRef {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.unreachable
  }
  func.func private @sink_both(%owner: !BoxRef {tribute.ownership = "consumed"}, %value: !ChildRef {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.unreachable
  }
  func.func private @owner_dies(%owner: !BoxRef {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    %child = adt.struct_get %owner {field = 0, type = !Box} : !ChildRef
    func.tail_call @sink(%child) : (!ChildRef) -> ()
  }
  func.func private @owner_moves(%owner: !BoxRef {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    %child = adt.struct_get %owner {field = 0, type = !Box} : !ChildRef
    func.tail_call @sink_both(%owner, %child) : (!BoxRef, !ChildRef) -> ()
  }
}"#,
    );
    let (get, child, owner) = borrowed_projection(&ctx, &plan, "owner_dies");
    let (block, _) = op_position(&ctx, get);
    let tail = *ctx.block(block).ops.last().unwrap();
    let dies = plan.function(&SymbolPath::new(["owner_dies"])).unwrap();
    assert!(has_action(
        dies,
        ActionKind::CopyAcquire,
        child,
        ActionAnchor::Before(tail)
    ));
    assert!(has_action(
        dies,
        ActionKind::TailTransfer,
        child,
        ActionAnchor::Before(tail)
    ));
    assert!(has_action(
        dies,
        ActionKind::FinalRelease,
        owner,
        ActionAnchor::Before(tail)
    ));

    let (moves_get, moves_child, moves_owner) = borrowed_projection(&ctx, &plan, "owner_moves");
    let (moves_block, _) = op_position(&ctx, moves_get);
    let moves_tail = *ctx.block(moves_block).ops.last().unwrap();
    let moves = plan.function(&SymbolPath::new(["owner_moves"])).unwrap();
    assert!(has_action(
        moves,
        ActionKind::CopyAcquire,
        moves_child,
        ActionAnchor::Before(moves_tail)
    ));
    assert!(has_action(
        moves,
        ActionKind::TailTransfer,
        moves_owner,
        ActionAnchor::Before(moves_tail)
    ));
    assert!(has_action(
        moves,
        ActionKind::TailTransfer,
        moves_child,
        ActionAnchor::Before(moves_tail)
    ));
    assert_eq!(count(moves, ActionKind::TailTransfer), 2);
    assert_eq!(count(moves, ActionKind::FinalRelease), 0);

    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
    // The projection's unit exists before the owner that kept it alive is
    // released, and nothing follows the proper-tail terminator.
    assert!(rc_position(&ctx, block, true, child) < rc_position(&ctx, block, false, owner));
    assert_eq!(ctx.block(block).ops.last(), Some(&tail));
    assert!(rc_position(&ctx, moves_block, true, moves_child) < op_position(&ctx, moves_tail).1);
    assert_eq!(ctx.block(moves_block).ops.last(), Some(&moves_tail));
}

#[test]
fn borrowed_projection_ordinary_call_to_a_consumed_parameter_acquires_its_unit() {
    let (mut ctx, module, plan) = build_without_field_moves(
        r#"core.module @test {
  !Child = adt.struct<"Child",(core.i32)>
  !ChildRef = adt.struct<"Child">
  !Box = adt.struct<"Box",(!ChildRef)>
  !BoxRef = adt.struct<"Box">
  func.func private @sink(%value: !ChildRef {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.unreachable
  }
  func.func private @load(%child: !ChildRef) -> core.nil {
    %owner = adt.struct_new(%child) : (!ChildRef) -> !BoxRef
    %loaded = adt.struct_get %owner {field = 0, type = !Box} : !ChildRef
    func.call @sink(%loaded) : (!ChildRef) -> ()
    func.return
  }
}"#,
    );
    let (get, loaded, owner) = borrowed_projection(&ctx, &plan, "load");
    let (block, get_position) = op_position(&ctx, get);
    let call = ctx.block(block).ops[get_position + 1];
    assert!(func::Call::matches(&ctx, call));
    let function = plan.function(&SymbolPath::new(["load"])).unwrap();
    assert!(has_action(
        function,
        ActionKind::CallAcquire,
        loaded,
        ActionAnchor::Before(call)
    ));
    assert!(has_action(
        function,
        ActionKind::FinalRelease,
        owner,
        ActionAnchor::After(call)
    ));
    assert!(
        !function
            .actions()
            .iter()
            .any(|action| action.kind == ActionKind::FinalRelease && action.value == loaded)
    );

    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
    // The callee consumes the acquired unit; the caller's owner outlives the call.
    let call_position = op_position(&ctx, call).1;
    assert!(rc_position(&ctx, block, true, loaded) < call_position);
    assert!(call_position < rc_position(&ctx, block, false, owner));
}

#[test]
fn borrowed_projection_stored_in_an_aggregate_acquires_the_field_unit() {
    let (mut ctx, module, plan) = build_without_field_moves(
        r#"core.module @test {
  !Child = adt.struct<"Child",(core.i32)>
  !ChildRef = adt.struct<"Child">
  !Box = adt.struct<"Box",(!ChildRef)>
  !BoxRef = adt.struct<"Box">
  !Capture = adt.struct<"Capture",(!ChildRef)>
  !CaptureRef = adt.struct<"Capture">
  func.func private @capture(%child: !ChildRef) -> !CaptureRef {
    %owner = adt.struct_new(%child) : (!ChildRef) -> !BoxRef
    %loaded = adt.struct_get %owner {field = 0, type = !Box} : !ChildRef
    %captured = adt.struct_new(%loaded) : (!ChildRef) -> !CaptureRef
    func.return %captured
  }
}"#,
    );
    let (get, loaded, owner) = borrowed_projection(&ctx, &plan, "capture");
    let (block, get_position) = op_position(&ctx, get);
    let store = ctx.block(block).ops[get_position + 1];
    assert!(adt::StructNew::matches(&ctx, store));
    let function = plan.function(&SymbolPath::new(["capture"])).unwrap();
    assert!(has_action(
        function,
        ActionKind::StoreAcquire,
        loaded,
        ActionAnchor::Before(store)
    ));
    assert!(has_action(
        function,
        ActionKind::FinalRelease,
        owner,
        ActionAnchor::After(store)
    ));

    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
    // The stored field owns its unit before the owner it was read from dies.
    let store_position = op_position(&ctx, store).1;
    assert!(rc_position(&ctx, block, true, loaded) < store_position);
    assert!(store_position < rc_position(&ctx, block, false, owner));
}

#[test]
fn loop_carried_borrowed_projection_acquires_before_the_previous_owner_dies() {
    let (mut ctx, module, plan) = build(
        r#"core.module @test {
  !NodeRef = adt.struct<"Node">
  !Node = adt.struct<"Node",(!NodeRef)>
  func.func private @walk(%condition: core.i1, %tail: !NodeRef) -> core.nil {
    ^entry:
      %head = adt.struct_new(%tail) : (!NodeRef) -> !NodeRef
      cf.br %head [^loop]
    ^loop(%current: !NodeRef):
      %next = adt.struct_get %current {field = 0, type = !Node} : !NodeRef
      cf.cond_br %condition [^latch, ^exit]
    ^latch:
      cf.br %next [^loop]
    ^exit:
      func.return
  }
}"#,
    );
    let (_, next, current) = borrowed_projection(&ctx, &plan, "walk");
    let function = plan.function(&SymbolPath::new(["walk"])).unwrap();
    let body = ctx.op_region(function.operation(), 0).unwrap();
    let latch = ctx.region(body).blocks[2];
    let back_edge = *ctx.block(latch).ops.last().unwrap();
    assert!(has_action(
        function,
        ActionKind::CopyAcquire,
        next,
        ActionAnchor::Before(back_edge)
    ));
    assert!(has_action(
        function,
        ActionKind::FinalRelease,
        current,
        ActionAnchor::Before(back_edge)
    ));
    // Leaving the loop drops the iteration's owner on the exit edge.
    let exit = ctx.region(body).blocks[3];
    assert!(has_action(
        function,
        ActionKind::FinalRelease,
        current,
        ActionAnchor::BlockStart(exit)
    ));

    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
    // The next iteration's owner holds its unit before this iteration's dies.
    assert!(rc_position(&ctx, latch, true, next) < rc_position(&ctx, latch, false, current));
}

#[test]
fn enum_release_leaves_the_size_to_the_descriptor() {
    let (mut ctx, module, plan) = build(
        r#"core.module @test {
  !Choice = adt.enum<"Choice",[(), (core.i64, core.i64)]>
  !ChoiceRef = adt.enum<"Choice">
  func.func private @drop() -> core.nil {
    %choice = adt.variant_new 0() : () -> !ChoiceRef
    func.return
  }
}"#,
    );
    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
    let materialized = module.op().display(&ctx).to_string();

    // Each variant has its own allocation size, so the release of an enum
    // value carries the dynamic-size signal instead of one static size.
    assert!(
        materialized.contains("tribute_rt.release %0 {alloc_size = 0}"),
        "{materialized}"
    );
}

#[test]
fn compatible_cast_and_enum_projection_preserve_borrowed_ownership() {
    let (mut ctx, module, plan) = build(
        r#"core.module @test {
  !Child = adt.struct<"Child",(core.i32)>
  !ChildRef = adt.struct<"Child">
  !Choice = adt.enum<"Choice",[(!ChildRef)]>
  !ChoiceRef = adt.enum<"Choice">
  func.func private @load(%choice: !ChoiceRef) -> !ChildRef {
    %erased = core.unrealized_conversion_cast %choice : !ChoiceRef to tribute_rt.anyref
    %restored = core.unrealized_conversion_cast %erased : tribute_rt.anyref to !ChoiceRef
    %child = adt.variant_get %restored {type = !Choice, tag = 0, field = 0} : !ChildRef
    func.return %child
  }
}"#,
    );
    let function = plan.function(&SymbolPath::new(["load"])).unwrap();
    assert_eq!(function.entries(), [EntryOwnership::Borrowed]);
    assert_eq!(count(function, ActionKind::BorrowLoad), 1);
    assert_eq!(count(function, ActionKind::CopyAcquire), 1);
    assert_eq!(count(function, ActionKind::ReturnTransfer), 1);
    assert_eq!(count(function, ActionKind::FinalRelease), 0);

    let mut projection = None;
    walk_module(&ctx, module, |op| {
        if adt::VariantGet::matches(&ctx, op) {
            projection = Some(op);
        }
    });
    let projection = projection.expect("variant projection");
    for (key, invalid) in [
        ("tag", trunk_ir::Attribute::Int(1)),
        ("field", trunk_ir::Attribute::Int(1)),
    ] {
        let original = ctx
            .op_attrs(projection)
            .get(key)
            .expect("projection attribute")
            .clone();
        ctx.op_attrs_mut(projection).insert(key, invalid);
        assert_unchanged_on_error(&mut ctx, module, |ctx, module| production_plan(ctx, module));
        ctx.op_attrs_mut(projection).insert(key, original);
    }
}

#[test]
fn mismatched_projection_managed_types_fail_before_mutation() {
    for (source_ty, result_ty) in [("!BoxRef", "!BoxRef"), ("!ChildRef", "!ChildRef")] {
        assert_plan_error_unchanged(
            &format!(
                r#"core.module @test {{
  !Child = adt.struct<"Child",(core.i32)>
  !ChildRef = adt.struct<"Child">
  !Box = adt.struct<"Box",(!ChildRef)>
  !BoxRef = adt.struct<"Box">
  func.func private @load(%owner: {source_ty}) -> {result_ty} {{
    %child = adt.struct_get %owner {{field = 0, type = !Box}} : {result_ty}
    func.return %child
  }}
}}"#
            ),
            "ADT projection managed type contract is malformed",
        );
    }
}

#[test]
fn early_native_terminators_and_successors_fail_before_mutation() {
    for ir in [
        r#"core.module @test {
  func.func private @f() -> core.nil {
    func.return
    func.return
  }
}"#,
        r#"core.module @test {
  func.func private @f() -> core.nil {
    ^entry:
      "test.jump"()[^exit]
      func.return
    ^exit:
      func.return
  }
}"#,
    ] {
        assert_plan_error_unchanged(
            ir,
            "control-flow operation precedes the final block operation",
        );
    }
}

#[test]
fn branch_interfaces_fail_closed_before_mutation() {
    for (ir, expected) in [
        (
            r#"core.module @test {
  func.func private @f() -> core.nil {
    ^entry:
      "test.incomplete_branch"()[^exit]
    ^exit:
      func.return
  }
}"#,
            "Branch interface is incomplete",
        ),
        (
            r#"core.module @test {
  func.func private @f() -> core.nil {
    ^entry:
      "test.unregistered_branch"()[^exit]
    ^exit:
      func.return
  }
}"#,
            "unsupported native CFG terminator",
        ),
        (
            r#"core.module @test {
  func.func private @f() -> core.nil {
    ^entry:
      "test.missing_edge_branch"()[^exit]
    ^exit:
      func.return
  }
}"#,
            "Branch successors leave the function or are incomplete",
        ),
        (
            r#"core.module @test {
  func.func private @f() -> core.nil {
    ^entry:
      "test.reversed_branch"()[^left, ^right]
    ^left:
      func.return
    ^right:
      func.return
  }
}"#,
            "Branch successors leave the function or are incomplete",
        ),
        (
            r#"core.module @test {
  !R = adt.struct<"R">
  !Layout = adt.struct<"R",(core.i32)>
  func.func private @f(%value: !R) -> core.nil {
    ^entry:
      "test.multi_forwarding_branch"(%value)[^left, ^right]
    ^left(%left: !R):
      func.return
    ^right(%right: !R):
      func.return
  }
}"#,
            "multi-successor Branch forwarding is unsupported",
        ),
    ] {
        assert_plan_error_unchanged(ir, expected);
    }
}

#[test]
fn physical_empty_results_reject_values_before_mutation() {
    for result in ["core.nil", "core.never"] {
        let ir = format!(
            r#"core.module @test {{
  func.func private @f() -> {result} {{
    %value = arith.constant 1 : core.i32
    func.return %value
  }}
}}"#
        );
        assert_plan_error_unchanged(
            &ir,
            "function return differs from the exact callable signature",
        );
    }
}

#[test]
fn cross_block_borrowed_load_keeps_owner_alive_without_releasing_the_load() {
    let (ctx, _module, plan) = build(
        r#"core.module @test {
  !Child = adt.struct<"Child",(core.i32)>
  !ChildRef = adt.struct<"Child">
  !Box = adt.struct<"Box",(!ChildRef)>
  !BoxRef = adt.struct<"Box">
  func.func private @observe(%child: !ChildRef) -> core.i32 {
    %value = adt.struct_get %child {field = 0, type = !Child} : core.i32
    func.return %value
  }
  func.func private @load(%child: !ChildRef) -> core.nil {
    ^entry:
      %owner = adt.struct_new(%child) : (!ChildRef) -> !BoxRef
      %loaded = adt.struct_get %owner {field = 0, type = !Box} : !ChildRef
      cf.br [^next]
    ^next:
      %seen = func.call @observe(%loaded) : (!ChildRef) -> core.i32
      func.return
  }
}"#,
    );
    let function = plan.function(&SymbolPath::new(["load"])).unwrap();
    let body = ctx.op_region(function.operation(), 0).unwrap();
    let [entry, next] = ctx.region(body).blocks.as_slice() else {
        panic!("two-block fixture")
    };
    let owner = ctx.op_result(ctx.block(*entry).ops[0], 0);
    let loaded = ctx.op_result(ctx.block(*entry).ops[1], 0);
    let observe = ctx.block(*next).ops[0];

    assert!(function.actions().iter().any(|action| {
        action.kind == ActionKind::BorrowLoad
            && action.value == loaded
            && action.anchor == ActionAnchor::After(ctx.block(*entry).ops[1])
    }));
    assert!(
        !function
            .actions()
            .iter()
            .any(|action| { action.kind == ActionKind::FinalRelease && action.value == loaded })
    );
    assert!(function.actions().iter().any(|action| {
        action.kind == ActionKind::FinalRelease
            && action.value == owner
            && action.anchor == ActionAnchor::After(observe)
    }));
}

#[test]
fn cfg_copy_and_tail_dying_value_actions_are_complete() {
    let (mut ctx, module, plan) = build(
        r#"core.module @test {
  !R = adt.struct<"R">
  !Layout = adt.struct<"R",(core.i32)>
  func.func private @branch(%value: !R {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    ^entry:
      cf.br %value, %value [^merge]
    ^merge(%left: !R, %right: !R):
      func.unreachable
  }
  func.func private @tail(%sent: !R {tribute.ownership = "consumed"}, %dying: !R {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.tail_call @sink(%sent) : (!R) -> ()
  }
  func.func private @sink(%value: !R {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.unreachable
  }
}"#,
    );
    let branch = plan.function(&SymbolPath::new(["branch"])).unwrap();
    assert_eq!(count(branch, ActionKind::CopyAcquire), 1);
    assert_eq!(count(branch, ActionKind::FinalRelease), 2);
    let tail = plan.function(&SymbolPath::new(["tail"])).unwrap();
    assert_eq!(count(tail, ActionKind::TailTransfer), 1);
    assert_eq!(count(tail, ActionKind::FinalRelease), 1);
    assert!(
        tail.actions()
            .iter()
            .all(|action| { !matches!(action.anchor, ActionAnchor::After(_)) })
    );

    let tail_index = plan
        .functions
        .iter()
        .position(|function| function.symbol == ["tail"])
        .unwrap();
    let body = ctx
        .op_region(plan.functions[tail_index].operation, 0)
        .unwrap();
    let block = ctx.region(body).blocks[0];
    let tail_op = *ctx.block(block).ops.last().unwrap();
    let action_index = plan.functions[tail_index]
        .actions
        .iter()
        .position(|action| action.kind == ActionKind::TailTransfer)
        .unwrap();
    let mut after_tail = plan.clone();
    after_tail.functions[tail_index].actions[action_index].anchor = ActionAnchor::After(tail_op);
    assert!(after_tail.validate_against(&ctx, module).is_err());

    materialize(&mut ctx, module, &plan).expect("branch ownership plan materializes");
    let materialized = module.op().display(&ctx).to_string();
    assert_eq!(materialized.matches("tribute_rt.retain").count(), 1);
    assert_eq!(materialized.matches("tribute_rt.release").count(), 4);
}

#[test]
fn branch_transfer_of_a_value_live_afterwards_acquires_the_destination_unit() {
    let (mut ctx, module, plan) = build(
        r#"core.module @test {
  !Child = adt.struct<"Child",(core.i32)>
  !ChildRef = adt.struct<"Child">
  !Box = adt.struct<"Box",(!ChildRef)>
  !BoxRef = adt.struct<"Box">
  func.func private @sink(%value: !BoxRef {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.unreachable
  }
  func.func private @observe(%child: !ChildRef) -> core.i32 {
    %value = adt.struct_get %child {field = 0, type = !Child} : core.i32
    func.return %value
  }
  func.func private @used_after(%child: !ChildRef) -> core.nil {
    ^entry:
      %value = adt.struct_new(%child) : (!ChildRef) -> !BoxRef
      cf.br %value [^next]
    ^next(%moved: !BoxRef):
      func.call @sink(%value) : (!BoxRef) -> ()
      func.return
  }
  func.func private @projection_used_after(%child: !ChildRef) -> core.nil {
    ^entry:
      %owner = adt.struct_new(%child) : (!ChildRef) -> !BoxRef
      %loaded = adt.struct_get %owner {field = 0, type = !Box} : !ChildRef
      cf.br %owner [^next]
    ^next(%moved: !BoxRef):
      %seen = func.call @observe(%loaded) : (!ChildRef) -> core.i32
      func.return
  }
  func.func private @moved(%child: !ChildRef) -> core.nil {
    ^entry:
      %value = adt.struct_new(%child) : (!ChildRef) -> !BoxRef
      cf.br %value [^next]
    ^next(%moved: !BoxRef):
      func.return
  }
}"#,
    );
    let branch_source = |name: &'static str| {
        let function = plan.function(&SymbolPath::new([name])).unwrap();
        let body = ctx.op_region(function.operation(), 0).unwrap();
        let entry = ctx.region(body).blocks[0];
        let branch = *ctx.block(entry).ops.last().unwrap();
        (function, branch, ctx.op_operands(branch)[0])
    };
    // The source keeps its unit for the later use, or for the projection
    // borrowed from it, so the block argument gets a unit of its own. The
    // later use releases the source's unit or, as the last use of the
    // source in a consumed call, moves it.
    for name in ["used_after", "projection_used_after"] {
        let (function, branch, source) = branch_source(name);
        assert!(
            function.actions().iter().any(|action| {
                action.kind == ActionKind::CopyAcquire
                    && action.value == source
                    && action.anchor == ActionAnchor::Before(branch)
            }),
            "{name}"
        );
        assert_eq!(
            function
                .actions()
                .iter()
                .filter(|action| {
                    matches!(
                        action.kind,
                        ActionKind::FinalRelease | ActionKind::CallTransfer
                    ) && action.value == source
                })
                .count(),
            1,
            "{name}"
        );
    }
    // A source that dies at the branch moves its only unit.
    let (moved, _, source) = branch_source("moved");
    assert_eq!(count(moved, ActionKind::CopyAcquire), 0);
    assert!(
        !moved
            .actions()
            .iter()
            .any(|action| action.kind == ActionKind::FinalRelease && action.value == source)
    );

    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
}

/// The blocks of a fixture function, in layout order.
fn function_blocks(
    ctx: &IrContext,
    plan: &NativeOwnershipPlan,
    name: &'static str,
) -> trunk_ir::BlockList {
    let function = plan.function(&SymbolPath::new([name])).unwrap();
    let body = ctx.op_region(function.operation(), 0).unwrap();
    ctx.region(body).blocks.clone()
}

fn final_releases(function: &FunctionOwnershipPlan, value: ValueRef) -> Vec<ActionAnchor> {
    function
        .actions()
        .iter()
        .filter(|action| action.kind == ActionKind::FinalRelease && action.value == value)
        .map(|action| action.anchor)
        .collect()
}

const EDGE_DEATHS: &str = r#"core.module @test {
  !Child = adt.struct<"Child",(core.i32)>
  !ChildRef = adt.struct<"Child">
  !Box = adt.struct<"Box",(!ChildRef)>
  !BoxRef = adt.struct<"Box">
  func.func private @sink(%value: !BoxRef {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.unreachable
  }
  func.func private @observe(%child: !ChildRef) -> core.i32 {
    %value = adt.struct_get %child {field = 0, type = !Child} : core.i32
    func.return %value
  }
  func.func private @one_arm(%condition: core.i1, %child: !ChildRef) -> core.nil {
    ^entry:
      %value = adt.struct_new(%child) : (!ChildRef) -> !BoxRef
      cf.cond_br %condition [^use, ^skip]
    ^use:
      func.call @sink(%value) : (!BoxRef) -> ()
      cf.br [^join]
    ^skip:
      cf.br [^join]
    ^join:
      func.return
  }
  func.func private @nested(%outer: core.i1, %inner: core.i1, %child: !ChildRef) -> core.nil {
    ^entry:
      %value = adt.struct_new(%child) : (!ChildRef) -> !BoxRef
      cf.cond_br %outer [^inside, ^outer_skip]
    ^inside:
      cf.cond_br %inner [^use, ^inner_skip]
    ^use:
      func.call @sink(%value) : (!BoxRef) -> ()
      cf.br [^join]
    ^inner_skip:
      cf.br [^join]
    ^outer_skip:
      cf.br [^join]
    ^join:
      func.return
  }
  func.func private @loop_exit(%condition: core.i1, %child: !ChildRef) -> core.nil {
    ^entry:
      %value = adt.struct_new(%child) : (!ChildRef) -> !BoxRef
      cf.br [^loop]
    ^loop:
      func.call @sink(%value) : (!BoxRef) -> ()
      cf.cond_br %condition [^loop, ^exit]
    ^exit:
      func.return
  }
  func.func private @projection_one_arm(%condition: core.i1, %child: !ChildRef) -> core.nil {
    ^entry:
      %owner = adt.struct_new(%child) : (!ChildRef) -> !BoxRef
      %loaded = adt.struct_get %owner {field = 0, type = !Box} : !ChildRef
      cf.cond_br %condition [^use, ^skip]
    ^use:
      %seen = func.call @observe(%loaded) : (!ChildRef) -> core.i32
      cf.br [^join]
    ^skip:
      cf.br [^join]
    ^join:
      func.return
  }
}"#;

#[test]
fn value_dying_on_an_edge_is_released_at_the_successor_start() {
    let (mut ctx, module, plan) = build(EDGE_DEATHS);
    let entry_value = |name: &'static str| {
        let entry = function_blocks(&ctx, &plan, name)[0];
        ctx.op_result(ctx.block(entry).ops[0], 0)
    };

    // One arm moves the value into the call; the other releases it on entry.
    let blocks = function_blocks(&ctx, &plan, "one_arm");
    let [_, used, skip, join] = blocks.as_slice() else {
        panic!("four-block fixture")
    };
    let value = entry_value("one_arm");
    let mut released_on_entry = vec![(*skip, value)];
    let call = ctx.block(*used).ops[0];
    let one_arm = plan.function(&SymbolPath::new(["one_arm"])).unwrap();
    assert!(has_action(
        one_arm,
        ActionKind::CallTransfer,
        value,
        ActionAnchor::Before(call)
    ));
    assert_eq!(
        final_releases(one_arm, value),
        [ActionAnchor::BlockStart(*skip)]
    );
    assert!(
        !one_arm
            .actions()
            .iter()
            .any(|action| action.anchor == ActionAnchor::BlockStart(*join))
    );

    // Each dead arm releases at its own start, at the depth where it diverges.
    let blocks = function_blocks(&ctx, &plan, "nested");
    let [_, _, used, inner_skip, outer_skip, _] = blocks.as_slice() else {
        panic!("six-block fixture")
    };
    let value = entry_value("nested");
    released_on_entry.extend([(*inner_skip, value), (*outer_skip, value)]);
    let call = ctx.block(*used).ops[0];
    let nested = plan.function(&SymbolPath::new(["nested"])).unwrap();
    assert!(has_action(
        nested,
        ActionKind::CallTransfer,
        value,
        ActionAnchor::Before(call)
    ));
    assert_eq!(
        final_releases(nested, value),
        [
            ActionAnchor::BlockStart(*inner_skip),
            ActionAnchor::BlockStart(*outer_skip)
        ]
    );

    // A value kept live around a loop is released where the loop is left.
    let blocks = function_blocks(&ctx, &plan, "loop_exit");
    let [_, _, exit] = blocks.as_slice() else {
        panic!("three-block fixture")
    };
    let value = entry_value("loop_exit");
    released_on_entry.push((*exit, value));
    let loop_exit = plan.function(&SymbolPath::new(["loop_exit"])).unwrap();
    assert_eq!(
        final_releases(loop_exit, value),
        [ActionAnchor::BlockStart(*exit)]
    );

    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
    for (block, value) in released_on_entry {
        assert_eq!(rc_position(&ctx, block, false, value), 0);
    }
}

#[test]
fn borrowed_projection_owner_dying_on_an_edge_follows_the_selected_liveness_view() {
    let mut ctx = IrContext::new();
    let module = parse_test_module(&mut ctx, EDGE_DEATHS);
    let preserved = build_native_ownership_plan(
        &ctx,
        module,
        NativeOwnershipPlanOptions {
            elide_proven_borrowed_parameters: false,
            elide_proven_field_borrows: false,
            move_units_at_last_use: false,
            move_fields_from_dying_owners: false,
        },
        &mut Default::default(),
    )
    .expect("preserved typed plan");
    let elided = production_plan(&ctx, module).expect("elided typed plan");

    let blocks = function_blocks(&ctx, &elided, "projection_one_arm");
    let [entry, used, skip, _] = blocks.as_slice() else {
        panic!("four-block fixture")
    };
    let owner = ctx.op_result(ctx.block(*entry).ops[0], 0);
    let get = ctx.block(*entry).ops[1];
    let loaded = ctx.op_result(get, 0);
    let call = ctx.block(*used).ops[0];

    // Borrowing keeps the owner live into the arm that reads the projection,
    // so the owner dies after that read or on the edge into the other arm.
    let elided = elided
        .function(&SymbolPath::new(["projection_one_arm"]))
        .unwrap();
    assert_eq!(
        final_releases(elided, owner),
        [ActionAnchor::After(call), ActionAnchor::BlockStart(*skip)]
    );
    assert!(final_releases(elided, loaded).is_empty());

    // Without the borrow the projection owns a unit, and that unit is the one
    // that dies on the edge.
    let preserved = preserved
        .function(&SymbolPath::new(["projection_one_arm"]))
        .unwrap();
    assert_eq!(final_releases(preserved, owner), [ActionAnchor::After(get)]);
    assert_eq!(
        final_releases(preserved, loaded),
        [ActionAnchor::After(call), ActionAnchor::BlockStart(*skip)]
    );
}

#[test]
fn value_dying_on_an_edge_into_a_shared_successor_is_rejected() {
    assert_plan_error_unchanged(
        r#"core.module @test {
  !Child = adt.struct<"Child",(core.i32)>
  !ChildRef = adt.struct<"Child">
  !Box = adt.struct<"Box",(!ChildRef)>
  !BoxRef = adt.struct<"Box">
  func.func private @sink(%value: !BoxRef {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.unreachable
  }
  func.func private @shared(%outer: core.i1, %inner: core.i1, %child: !ChildRef) -> core.nil {
    ^entry:
      %value = adt.struct_new(%child) : (!ChildRef) -> !BoxRef
      cf.cond_br %outer [^inside, ^other]
    ^inside:
      cf.cond_br %inner [^join, ^use]
    ^use:
      func.call @sink(%value) : (!BoxRef) -> ()
      cf.br [^join]
    ^other:
      cf.br [^join]
    ^join:
      func.return
  }
}"#,
        "dies on a control-flow edge whose successor has another predecessor",
    );
}

#[test]
fn value_dying_on_a_back_edge_to_the_entry_block_is_rejected() {
    // The function entry reaches `^entry` without the value, so a release at
    // its start would run before the first definition.
    assert_plan_error_unchanged(
        r#"core.module @test {
  !Child = adt.struct<"Child",(core.i32)>
  !ChildRef = adt.struct<"Child">
  !Box = adt.struct<"Box",(!ChildRef)>
  !BoxRef = adt.struct<"Box">
  func.func private @sink(%value: !BoxRef {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.unreachable
  }
  func.func private @child() -> !ChildRef {
    func.unreachable
  }
  func.func private @again() -> core.i1 {
    func.unreachable
  }
  func.func private @restart() -> core.nil {
    ^entry:
      %child = func.call @child() : () -> !ChildRef
      %value = adt.struct_new(%child) : (!ChildRef) -> !BoxRef
      %again = func.call @again() : () -> core.i1
      cf.cond_br %again [^back, ^use]
    ^back:
      cf.cond_br %again [^entry, ^use]
    ^use:
      func.call @sink(%value) : (!BoxRef) -> ()
      func.return
  }
}"#,
        "dies on a control-flow edge whose successor has another predecessor",
    );
}

#[test]
fn cfg_accepts_conditional_branch_with_duplicate_successors() {
    let (mut ctx, module, plan) = build(
        r#"core.module @test {
  !R = adt.struct<"R">
  !Layout = adt.struct<"R",(core.i32)>
  func.func private @duplicate_successor(%condition: core.i1 {tribute.ownership = "consumed"}, %value: !R {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    ^entry:
      cf.cond_br %condition [^exit, ^exit]
    ^exit:
      func.unreachable
  }
}"#,
    );
    let function = plan
        .function(&SymbolPath::new(["duplicate_successor"]))
        .unwrap();
    assert_eq!(count(function, ActionKind::EntryAcquire), 0);
    assert_eq!(count(function, ActionKind::FinalRelease), 1);

    materialize(&mut ctx, module, &plan).expect("duplicate-successor plan materializes");
    assert_eq!(
        module
            .op()
            .display(&ctx)
            .to_string()
            .matches("cf.cond_br")
            .count(),
        1
    );
}

#[test]
fn enum_rtti_uses_the_same_nested_managed_predicate() {
    let (ctx, _module, plan) = build(
        r#"core.module @test {
  !Child = adt.struct<"Child",(core.i32)>
  !ChildRef = adt.struct<"Child">
  !Choice = adt.enum<"Choice",[(), (!ChildRef, core.ptr), (adt.array<core.i8>)]>
  func.func private @some(%child: !ChildRef, %raw: core.ptr) -> !Choice {
    %choice = adt.variant_new 1(%child, %raw) : (!ChildRef, core.ptr) -> !Choice
    func.return %choice
  }
}"#,
    );
    let [entry] = plan.rtti_types() else {
        panic!("one RTTI descriptor per allocated variant")
    };
    assert_eq!(adt::nominal_name(&ctx, entry.ty), Some("Choice"));
    assert_eq!(entry.tag, Some(1));
    assert_eq!(entry.fields, [FieldKind::Managed, FieldKind::Raw]);
}

#[test]
fn unmanaged_physical_and_buffer_types_never_receive_actions() {
    let (ctx, _module, plan) = build(
        r#"core.module @test {
  func.func private @raw(%raw: core.ptr, %code: func.func_sig<() -> core.nil>) -> core.ptr {
    func.return %raw
  }
}"#,
    );
    let function = plan.function(&SymbolPath::new(["raw"])).unwrap();
    assert_eq!(function.entries(), [EntryOwnership::Plain; 2]);
    assert!(function.actions().is_empty());
    for ty in ctx
        .op_attrs(function.operation())
        .get_type("type")
        .and_then(|ty| func::FuncSig::from_type_ref(&ctx, ty))
        .unwrap()
        .inputs(&ctx)
    {
        assert!(!plan.is_managed_type(&ctx, *ty));
    }
}

#[test]
fn bytes_is_a_managed_reference_with_its_own_units() {
    let (ctx, _module, plan) = build(
        r#"core.module @test {
  !Leaf = adt.struct<"Leaf",(adt.array<core.i8>)>
  !LeafRef = adt.struct<"Leaf">
  func.func private @wrap(%raw: core.ptr) -> !LeafRef {
    %bytes = tribute_rt.from_raw %raw : adt.array<core.i8>
    %leaf = adt.struct_new(%bytes) : (adt.array<core.i8>) -> !LeafRef
    func.return %leaf
  }
}"#,
    );

    // `from_raw` yields a fresh owned value, and storing it is its last use:
    // the field takes the value's unit and nothing is released.
    let wrap = plan.function(&SymbolPath::new(["wrap"])).unwrap();
    let [from_raw, new, _] = ctx.block(function_blocks(&ctx, &plan, "wrap")[0]).ops[..] else {
        panic!("three-operation fixture")
    };
    let bytes = ctx.op_result(from_raw, 0);
    assert!(plan.is_managed_type(&ctx, ctx.value_ty(bytes)));
    assert!(has_action(
        wrap,
        ActionKind::StoreTransfer,
        bytes,
        ActionAnchor::Before(new)
    ));
    assert!(final_releases(wrap, bytes).is_empty());
    let leaf = plan
        .rtti_types()
        .iter()
        .find(|entry| entry.ty == ctx.type_alias_by_text("Leaf").unwrap())
        .unwrap();
    assert_eq!(leaf.fields, [FieldKind::Managed]);
}

#[test]
fn only_explicit_transfers_cross_between_raw_pointers_and_managed_references() {
    // A cast cannot say whether a unit moves, in either direction.
    assert_plan_error_unchanged(
        r#"core.module @test {
  func.func private @receive(%raw: core.ptr) -> adt.array<core.i8> {
    %bytes = core.unrealized_conversion_cast %raw : core.ptr to adt.array<core.i8>
    func.return %bytes
  }
}"#,
        "masquerades as a managed reference; use tribute_rt.from_raw",
    );
    assert_plan_error_unchanged(
        r#"core.module @test {
  func.func private @view(%bytes: adt.array<core.i8>) -> core.ptr {
    %raw = core.unrealized_conversion_cast %bytes : adt.array<core.i8> to core.ptr
    func.return %raw
  }
}"#,
        "is viewed as a raw pointer; use tribute_rt.into_raw",
    );
    // `from_raw` itself takes a raw pointer and produces a managed reference.
    assert_plan_error_unchanged(
        r#"core.module @test {
  func.func private @retype(%bytes: adt.array<core.i8>) -> adt.array<core.i8> {
    %again = tribute_rt.from_raw %bytes : adt.array<core.i8>
    func.return %again
  }
}"#,
        "tribute_rt.from_raw must take a core.ptr and produce a managed reference",
    );
    assert_plan_error_unchanged(
        r#"core.module @test {
  func.func private @copy(%raw: core.ptr) -> core.ptr {
    %same = tribute_rt.from_raw %raw : core.ptr
    func.return %same
  }
}"#,
        "tribute_rt.from_raw must take a core.ptr and produce a managed reference",
    );
}

#[test]
fn closure_release_uses_its_compiler_generated_allocation_layout() {
    let mut ctx = IrContext::new();
    let module = parse_test_module(
        &mut ctx,
        r#"core.module @test {
  !Closure = closure.closure<func.func_sig<() -> core.nil>>
  func.func private @target(%environment: !Closure) -> core.nil attributes {tribute.calling_convention = "direct"} {
    func.return
  }
  func.func private @trap_evidence_direct(%evidence: core.i32, %environment: !Closure) -> core.nil attributes {tribute.calling_convention = "evidence_direct"} {
    func.unreachable
  }
  func.func private @trap_cps(%evidence: core.i32, %environment: !Closure) -> core.never attributes {tribute.calling_convention = "cps"} {
    func.unreachable
  }
  func.func private @consume(%closure: !Closure) -> core.nil {
    func.return
  }
  func.func private @main() -> core.nil {
    %closure = closure.new [@target, @trap_evidence_direct, @trap_cps] : !Closure
    func.call @consume(%closure) : (!Closure) -> core.nil
    func.return
  }
}"#,
    );
    crate::closure_lower::lower_prepared_closures(&mut ctx, module).unwrap();
    crate::closure_lower::finalize_closure_storage_layout(&mut ctx, module);

    let plan = production_plan(&ctx, module).expect("typed ownership plan");
    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
    let materialized = module.op().display(&ctx).to_string();

    // A closure value's size depends on its capture layout, so its header
    // RTTI resolves it at release.
    assert!(materialized.contains("alloc_size = 0"), "{materialized}");
}

#[test]
fn direct_indirect_return_and_tail_contracts_are_typed() {
    let (_ctx, _module, plan) = build(
        r#"core.module @test {
  !R = adt.struct<"R">
  !Layout = adt.struct<"R",(core.i32)>
  func.func private @ordinary(%value: !R) -> !R {
    func.return %value
  }
  func.func private @observe(%value: !R) -> core.i32 {
    %seen = adt.struct_get %value {field = 0, type = !Layout} : core.i32
    func.return %seen
  }
  func.func private @caller(%value: !R, %callee: func.func_sig<(!R) -> !R>) -> !R {
    %seen = func.call @observe(%value) : (!R) -> core.i32
    %direct = func.call @ordinary(%value) : (!R) -> !R
    %indirect = func.call_indirect %callee(%direct) : (!R) -> !R
    func.return %indirect
  }
  func.func private @tail(%value: !R {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.tail_call @sink(%value) : (!R) -> ()
  }
  func.func private @sink(%value: !R {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.unreachable
  }
}"#,
    );
    let caller = plan.function(&SymbolPath::new(["caller"])).unwrap();
    assert_eq!(count(caller, ActionKind::CallBorrow), 1);
    assert_eq!(count(caller, ActionKind::CallRetain), 2);
    assert_eq!(count(caller, ActionKind::ReturnTransfer), 1);
    let tail = plan.function(&SymbolPath::new(["tail"])).unwrap();
    assert_eq!(count(tail, ActionKind::TailTransfer), 1);
    assert!(
        !tail
            .actions()
            .iter()
            .any(|action| matches!(action.anchor, ActionAnchor::After(_)))
    );
}

#[test]
fn retained_parameter_calls_balance_retains_and_releases() {
    // The callee of a retained parameter acquires its own unit at entry, so
    // neither a direct nor an indirect caller retains for the call.
    let (mut ctx, module, plan) = build(
        r#"core.module @test {
  !R = adt.struct<"R">
  !Layout = adt.struct<"R",(core.i32)>
  func.func private @keep(%value: !R) -> !R {
    func.return %value
  }
  func.func private @direct(%value: !R) -> core.i32 {
    %kept = func.call @keep(%value) : (!R) -> !R
    %seen = adt.struct_get %kept {field = 0, type = !Layout} : core.i32
    func.return %seen
  }
  func.func private @indirect(%value: !R, %callee: func.func_sig<(!R) -> !R>) -> core.i32 {
    %kept = func.call_indirect %callee(%value) : (!R) -> !R
    %seen = adt.struct_get %kept {field = 0, type = !Layout} : core.i32
    func.return %seen
  }
}"#,
    );
    assert_eq!(
        plan.function(&SymbolPath::new(["keep"])).unwrap().entries(),
        [EntryOwnership::Retained]
    );
    for caller in ["direct", "indirect"] {
        assert_eq!(
            count(
                plan.function(&SymbolPath::new([caller])).unwrap(),
                ActionKind::CallRetain
            ),
            1
        );
    }
    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
    let materialized = module.op().display(&ctx).to_string();
    // Each function retains only its own entry parameter. Each caller
    // releases that unit and the one the call returns.
    assert_eq!(
        materialized.matches("tribute_rt.retain").count(),
        3,
        "{materialized}"
    );
    assert_eq!(
        materialized.matches("tribute_rt.release").count(),
        4,
        "{materialized}"
    );
}

#[test]
fn signature_consumed_contracts_drive_entries_and_call_sites() {
    let (mut ctx, module, plan) = build(
        r#"core.module @test {
  !R = adt.struct<"R">
  !Layout = adt.struct<"R",(core.i32)>
  !Consuming = func.func_sig<(!R {tribute.ownership = "consumed"}, core.i32 {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"}>
  func.func private @sink(%value: !R {tribute.ownership = "consumed"}, %count: core.i32 {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.unreachable
  }
  func.func private @direct(%value: !R) -> core.i32 {
    func.call @pair(%value, %value) : (!R, !R) -> ()
    %seen = adt.struct_get %value {field = 0, type = !Layout} : core.i32
    func.return %seen
  }
  func.func private @pair(%left: !R {tribute.ownership = "consumed"}, %right: !R {tribute.ownership = "consumed"}) {
    func.return
  }
  func.func private @indirect(%value: !R, %callee: !Consuming, %count: core.i32) -> core.i32 {
    func.call_indirect %callee(%value, %count) : (!R {tribute.ownership = "consumed"}, core.i32 {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"}
    %seen = adt.struct_get %value {field = 0, type = !Layout} : core.i32
    func.return %seen
  }
  func.func private @tail(%value: !R {tribute.ownership = "consumed"}, %callee: !Consuming {tribute.ownership = "consumed"}, %count: core.i32 {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.tail_call_indirect %callee(%value, %count) : (!R {tribute.ownership = "consumed"}, core.i32 {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"}
  }
  func.func private @duplicate(%value: !R {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.tail_call @pair_tail(%value, %value) : (!R, !R) -> ()
  }
  func.func private @pair_tail(%left: !R {tribute.ownership = "consumed"}, %right: !R {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.unreachable
  }
}"#,
    );
    // A consumed managed input is Consumed; the marker on an unmanaged input
    // is inert.
    assert_eq!(
        plan.function(&SymbolPath::new(["sink"])).unwrap().entries(),
        [EntryOwnership::Consumed, EntryOwnership::Plain]
    );
    // An ordinary call acquires one unit per consumed destination, direct or
    // indirect, and leaves the caller's own unit live.
    assert_eq!(
        count(
            plan.function(&SymbolPath::new(["direct"])).unwrap(),
            ActionKind::CallAcquire
        ),
        2
    );
    assert_eq!(
        count(
            plan.function(&SymbolPath::new(["indirect"])).unwrap(),
            ActionKind::CallAcquire
        ),
        1
    );
    // A tail edge transfers its unit; supplying one value to two consumed
    // parameters transfers one unit and acquires the other.
    assert_eq!(
        count(
            plan.function(&SymbolPath::new(["tail"])).unwrap(),
            ActionKind::TailTransfer
        ),
        1
    );
    let duplicate = plan.function(&SymbolPath::new(["duplicate"])).unwrap();
    assert_eq!(count(duplicate, ActionKind::TailTransfer), 2);
    assert_eq!(count(duplicate, ActionKind::CopyAcquire), 1);
    materialize(&mut ctx, module, &plan).expect("typed RC materialization");
}

#[test]
fn proper_tail_edges_without_a_consumed_contract_are_rejected() {
    assert_plan_error_unchanged(
        r#"core.module @test {
  !R = adt.struct<"R">
  !Layout = adt.struct<"R",(core.i32)>
  func.func private @tail(%value: !R {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.tail_call @sink(%value) : (!R) -> ()
  }
  func.func private @sink(%value: !R) -> (), {call_conv = "tail"} {
    func.unreachable
  }
}"#,
        "proper-tail managed parameter is not consumed",
    );
    assert_plan_error_unchanged(
        r#"core.module @test {
  !R = adt.struct<"R">
  !Layout = adt.struct<"R",(core.i32)>
  !Unmarked = func.func_sig<(!R) -> (), {call_conv = "tail"}>
  func.func private @tail(%value: !R {tribute.ownership = "consumed"}, %callee: !Unmarked {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.tail_call_indirect %callee(%value) : (!R) -> (), {call_conv = "tail"}
  }
}"#,
        "proper-tail managed parameter is not consumed",
    );
}

#[test]
fn unknown_parameter_ownership_contracts_are_rejected() {
    assert_plan_error_unchanged(
        r#"core.module @test {
  !R = adt.struct<"R">
  !Layout = adt.struct<"R",(core.i32)>
  func.func private @run(%value: !R {tribute.ownership = "borrowed"}) {
    func.return
  }
}"#,
        "unknown tribute.ownership parameter contract",
    );
}

#[test]
fn bodyless_c_ffi_borrows_managed_arguments_and_transfers_managed_results() {
    let (_ctx, _module, plan) = build(
        r#"core.module @test {
  !R = adt.struct<"R">
  !Layout = adt.struct<"R",(core.i32)>
  func.func private @foreign(%value: !R) -> !R attributes {abi = "C"}
  func.func private @caller(%value: !R) -> !R {
    %result = func.call @foreign(%value) : (!R) -> !R
    func.return %result
  }
}"#,
    );
    let caller = plan.function(&SymbolPath::new(["caller"])).unwrap();
    assert_eq!(count(caller, ActionKind::CallBorrow), 1);
    assert_eq!(count(caller, ActionKind::CallRetain), 0);
    assert_eq!(count(caller, ActionKind::ReturnTransfer), 1);
}

#[test]
fn stale_identity_unsupported_regions_and_malformed_calls_fail_unchanged() {
    for ir in [
        r#"core.module @test {
  !R = adt.struct<"R">
  !Layout = adt.struct<"R",(core.i32)>
  func.func private @f(%value: !R, %cond: core.i1) -> !R {
    %x = scf.if %cond -> (!R) {
      scf.yield %value
    } else {
      scf.yield %value
    }
    func.return %x
  }
}"#,
        r#"core.module @test {
  !R = adt.struct<"R">
  !Layout = adt.struct<"R",(core.i32)>
  func.func private @f(%value: !R, %callee: func.func_sig<(!R) -> !R>) -> !R {
    %x = func.call_indirect %callee() : (!R) -> !R
    func.return %x
  }
}"#,
        r#"core.module @test {
  !R = adt.struct<"R">
  !Layout = adt.struct<"R",(core.i32)>
  func.func private @foreign(%value: !R) -> !R
}"#,
        r#"core.module @test {
  !R = adt.struct<"R">
  !Layout = adt.struct<"R",(core.i32)>
  func.func private @f(%raw: core.ptr) -> !R {
    %value = core.unrealized_conversion_cast %raw : core.ptr to !R
    func.return %value
  }
}"#,
        r#"core.module @test {
  !R = adt.struct<"R">
  !Layout = adt.struct<"R",(core.i32)>
  func.func private @f(%value: !R) -> !R {
    %result = func.call @missing(%value) : (!R) -> !R
    func.return %result
  }
}"#,
        r#"core.module @test {
  !ARef = adt.struct<"A">
  !A = adt.struct<"A",(core.i32)>
  !BRef = adt.struct<"B">
  !B = adt.struct<"B",(core.i32)>
  !Env = adt.struct<"Env",(!ARef)>
  func.func private @f(%value: !BRef) -> core.nil {
    %env = adt.struct_new(%value) : (!BRef) -> !Env
    func.return
  }
}"#,
        r#"core.module @test {
  !R = adt.struct<"R">
  !Layout = adt.struct<"R",(core.i32)>
  func.func private @f(%value: !R) -> !R {
    ^entry:
      cf.br [^next]
    ^next(%next: !R):
      func.return %next
  }
}"#,
        r#"core.module @test {
  !R = adt.struct<"R">
  !Layout = adt.struct<"R",(core.i32)>
  func.func private @f(%value: !R) -> !R {
    func.return
  }
}"#,
    ] {
        let mut ctx = IrContext::new();
        let module = parse_test_module(&mut ctx, ir);
        assert_unchanged_on_error(&mut ctx, module, |ctx, module| production_plan(ctx, module));
    }
}

#[test]
fn unused_frame_alias_with_missing_nominal_result_is_not_a_live_ownership_root() {
    let mut ctx = IrContext::new();
    let module = parse_test_module(
        &mut ctx,
        r#"core.module @test {
  !DeadFrame = adt.struct<"ContinuationFrame",(core.i32)>
  func.func private @live() -> core.nil { func.return }
}"#,
    );

    let plan = production_plan(&ctx, module)
        .expect("unused continuation-frame aliases must not affect ownership planning");
    let dead_frame = ctx
        .type_alias_by_text("DeadFrame")
        .expect("parsed dead frame alias");
    assert!(!plan.is_managed_type(&ctx, dead_frame));
    assert!(plan.rtti_types().is_empty());
}

#[test]
fn reachable_recursive_nominal_layout_is_validated_once() {
    let (_ctx, _module, plan) = build(
        r#"core.module @test {
  !CursorRef = adt.struct<"Cursor">
  !Cursor = adt.struct<"Cursor",(!CursorRef)>
  func.func private @make(%next: !CursorRef) -> !CursorRef {
    %cursor = adt.struct_new(%next) : (!CursorRef) -> !CursorRef
    func.return %cursor
  }
}"#,
    );

    assert_eq!(plan.rtti_types().len(), 1);
    assert_eq!(plan.rtti_types()[0].fields, [FieldKind::Managed]);
}

#[test]
fn nominal_layout_lookup_ignores_unreachable_interner_entries() {
    let mut ctx = IrContext::new();
    let module = parse_test_module(
        &mut ctx,
        r#"core.module @test {
  !R = adt.struct<"R">
  !Layout = adt.struct<"R",(core.i32)>
  func.func private @f(%value: !R) -> !R { func.return %value }
}"#,
    );
    // A layout of the same name under another key, such as one a layout
    // conversion left behind, does not shadow the one the key spells.
    let i64_ty = TypeDataBuilder::new("core.i64").intern(&mut ctx);
    let mut attrs = trunk_ir::types::AttributeMap::new();
    attrs
        .view_mut(&mut ctx)
        .insert("test.stale", trunk_ir::Attribute::Bool(true));
    let stale =
        tribute_ir::dialect::adt::Struct::from_fields(&mut ctx, "R", [i64_ty], attrs).as_type_ref();
    assert!(ctx.type_aliases().iter().all(|&(_, ty)| ty != stale));
    let plan = production_plan(&ctx, module)
        .expect("an unreachable stale layout must not shadow the module declaration");
    assert!(!plan.is_managed_type(&ctx, stale));

    // One key has one body: a second body for it is no layout at all.
    let mut ambiguous_ctx = IrContext::new();
    let error = trunk_ir::parser::parse_module(
        &mut ambiguous_ctx,
        r#"core.module @test {
  !First = adt.struct<"R",(core.i32)>
  !Second = adt.struct<"R",(core.i64)>
}"#,
    )
    .expect_err("a second body for one layout");
    assert!(error.message.contains("differs"), "{}", error.message);
}

#[test]
fn plan_order_is_deterministic_and_duplicate_actions_fail_validation() {
    let (ctx, module, plan) = build(
        r#"core.module @test {
  !R = adt.struct<"R">
  !Layout = adt.struct<"R",(core.i32)>
  func.func private @f(%value: !R) -> !R { func.return %value }
}"#,
    );
    let second = production_plan(&ctx, module).unwrap();
    assert_eq!(plan.functions(), second.functions());
    assert_eq!(plan.rtti_types(), second.rtti_types());
    let mut invalid = plan.clone();
    let action = invalid.functions[0].actions[0];
    invalid.functions[0].actions.push(action);
    assert!(invalid.validate_against(&ctx, module).is_err());

    let mut conflicting = plan.clone();
    let mut action = conflicting.functions[0].actions[0];
    action.kind = ActionKind::FinalRelease;
    conflicting.functions[0].actions[0] = action;
    conflicting.functions[0].actions.push(OwnershipAction {
        kind: ActionKind::ReturnTransfer,
        ..action
    });
    assert!(conflicting.validate_against(&ctx, module).is_err());

    let mut duplicate_function = plan.clone();
    duplicate_function.functions.push(plan.functions[0].clone());
    assert!(duplicate_function.validate_against(&ctx, module).is_err());
}

#[test]
fn stale_plan_and_ambiguous_rtti_rewrites_fail_without_mutation() {
    let (mut ctx, module, plan) = build(
        r#"core.module @test {
  !A = adt.struct<"A",(core.i32)>
  !B = adt.struct<"B",(core.i32)>
  !R = adt.struct<"A">
  func.func private @make(%x: core.i32, %value: !R, %raw: core.ptr) -> !R {
    %a = adt.struct_new(%x) : (core.i32) -> !R
    %b = adt.struct_new(%x) : (core.i32) -> !B
    func.return %a
  }
  func.func private @other(%value: !R) -> !R { func.return %value }
}"#,
    );
    let before = module.op().display(&ctx).to_string();
    plan.validate_against(&ctx, module)
        .expect("freshly built plan must validate");
    let [first, _second] = plan.rtti_types() else {
        panic!("two exact RTTI layouts")
    };

    let mut stale_module = plan.clone();
    let other = parse_test_module(&mut ctx, "core.module @other {}");
    stale_module.module = other.op();
    assert!(stale_module.validate_against(&ctx, module).is_err());

    let mut duplicate_rtti = plan.clone();
    duplicate_rtti.rtti_types.push(first.clone());
    assert!(duplicate_rtti.validate_against(&ctx, module).is_err());

    let mut stale_bitmap = plan.clone();
    stale_bitmap.rtti_types[0].fields = vec![FieldKind::Raw];
    assert!(stale_bitmap.validate_against(&ctx, module).is_err());

    let function = &plan.functions[0];
    let body = ctx.op_region(function.operation, 0).unwrap();
    let entry = ctx.region(body).blocks[0];
    let raw = ctx.block_args(entry)[2];
    let mut unmanaged_action = plan.clone();
    unmanaged_action.functions[0].actions[0].value = raw;
    assert!(unmanaged_action.validate_against(&ctx, module).is_err());

    let mut stale_function = plan.clone();
    stale_function.functions[0].operation = module.op();
    assert!(stale_function.validate_against(&ctx, module).is_err());

    let mut stale_entry = plan.clone();
    stale_entry.functions[0].entries[1] = EntryOwnership::Plain;
    assert!(stale_entry.validate_against(&ctx, module).is_err());

    let mut stale_anchor = plan.clone();
    stale_anchor.functions[0].actions[0].anchor = ActionAnchor::Before(module.op());
    assert!(stale_anchor.validate_against(&ctx, module).is_err());

    let other = plan.function(&SymbolPath::new(["other"])).unwrap();
    let other_body = ctx.op_region(other.operation, 0).unwrap();
    let other_entry = ctx.region(other_body).blocks[0];
    let mut stale_value = plan.clone();
    stale_value.functions[0].actions[0].value = ctx.block_args(other_entry)[0];
    assert!(stale_value.validate_against(&ctx, module).is_err());
    assert_eq!(module.op().display(&ctx).to_string(), before);
}

#[test]
fn plan_revalidation_requires_the_exact_reachable_function_set() {
    let (mut ctx, module, plan) = build(
        r#"core.module @test {
  func.func private @first() -> core.nil { func.return }
  func.func private @second() -> core.nil { func.return }
}"#,
    );

    let mut incomplete = plan.clone();
    incomplete.functions.pop();
    let before = module.op().display(&ctx).to_string();
    let error = incomplete
        .validate_against(&ctx, module)
        .expect_err("a plan may not omit a reachable function");
    assert!(error.to_string().contains("reachable function identities"));
    assert_eq!(module.op().display(&ctx).to_string(), before);

    let detached = plan.functions[1].operation;
    let parent = detached.parent_block(&ctx).expect("module block");
    ctx.remove_op_from_block(parent, detached);
    let before = module.op().display(&ctx).to_string();
    let error = plan
        .validate_against(&ctx, module)
        .expect_err("a plan may not retain a detached function");
    assert!(error.to_string().contains("reachable function identities"));
    assert_eq!(module.op().display(&ctx).to_string(), before);
}

#[test]
fn closure_rtti_declaration_follows_the_native_closure_layout() {
    let mut ctx = IrContext::new();
    let module = parse_test_module(
        &mut ctx,
        r#"core.module @test {
  !Base = adt.struct<(tribute_rt.convention_table_ref), {layout = "closure"}>
  !Closure = adt.struct<(tribute_rt.convention_table_ref, tribute_rt.anyref), {closure_base = !Base, layout = "closure_captures"}>
  func.func private @make(%code: core.i32, %env: tribute_rt.anyref) -> !Closure {
    %closure = adt.struct_new(%code, %env) : (core.i32, tribute_rt.anyref) -> !Closure
    func.return %closure
  }
}"#,
    );
    let plan = production_plan(&ctx, module).expect("typed ownership plan");
    let semantic = plan.rtti_types()[0].ty;
    // The code reference is a raw code pointer on native, not the semantic
    // table index.
    assert_eq!(
        plan.rtti_types()[0].fields,
        [FieldKind::Raw, FieldKind::Dynamic]
    );

    crate::native::rtti::declare_rtti_layouts(&mut ctx, module, plan.rtti_types());
    crate::native::adapt_closure_layout::lower(&mut ctx, module);
    let (type_converter, _) = native_type_converter(&mut ctx);
    func_to_clif::lower(&mut ctx, module, type_converter).expect("func_to_clif");

    let [layout] = tribute_ir::dialect::tribute_rtti::Layout::declared(&ctx, module)[..] else {
        panic!("one closure RTTI declaration")
    };
    assert_ne!(layout.r#type(&ctx), semantic);
    assert_eq!(layout.field_kinds(&ctx), plan.rtti_types()[0].fields);
    let (type_converter, _) = native_type_converter(&mut ctx);
    crate::native::rtti::generate_rtti(&mut ctx, module, &type_converter)
        .expect("the declaration names the adapted allocation layout");
}

#[test]
fn rtti_identity_never_falls_back_to_same_name_or_shape() {
    let mut ctx = IrContext::new();
    let module = parse_test_module(
        &mut ctx,
        r#"core.module @test {
  !Exact = adt.struct<"R",(core.i32)>
  !SameNameShape = adt.struct<"R",(core.i32), {test.identity = 1}>
  !Stale = adt.struct<"Stale",(core.i32)>
  func.func private @make(%x: core.i32) -> !Exact {
    %value = adt.struct_new(%x) : (core.i32) -> !Exact
    func.return %value
  }
}"#,
    );
    let plan = production_plan(&ctx, module).expect("typed ownership plan");
    crate::native::rtti::declare_rtti_layouts(&mut ctx, module, plan.rtti_types());
    let mut allocation = None;
    walk_module(&ctx, module, |op| {
        if adt::StructNew::matches(&ctx, op) {
            allocation = Some(op);
        }
    });
    let allocation = allocation.unwrap();
    let candidates = ctx
        .types()
        .iter()
        .filter_map(|(ty, data)| {
            (data.name.is(&ctx, "adt.struct")
                && trunk_ir::type_def::is_identified(&ctx, ty)
                && ty != plan.rtti_types()[0].ty)
                .then_some(ty)
        })
        .collect::<Vec<_>>();
    assert_eq!(candidates.len(), 2);

    let (type_converter, _) = native_type_converter(&mut ctx);
    for &candidate in &candidates {
        ctx.set_op_result_type(allocation, 0, candidate);
        assert!(plan.validate_against(&ctx, module).is_err());
        assert!(
            crate::native::rtti::generate_rtti(&mut ctx, module, &type_converter).is_err(),
            "a same-name or same-shape layout must not reuse the exact declaration"
        );
    }
}

#[test]
fn nested_same_named_functions_are_distinct_qualified_definitions() {
    let (_, _, plan) = build(
        r#"core.module @test {
  core.module @left {
    func.func private @helper(%value: core.i32) -> core.i32 {
      func.return %value
    }
  }
  core.module @right {
    func.func private @helper(%value: core.i32) -> core.i32 {
      func.return %value
    }
  }
  func.func private @main(%value: core.i32) -> core.i32 {
    %left = func.call @left::@helper(%value) : (core.i32) -> core.i32
    %right = func.call @right::@helper(%left) : (core.i32) -> core.i32
    func.return %right
  }
}"#,
    );
    assert_eq!(plan.functions().len(), 3);
}

#[test]
fn nested_callers_use_the_contract_of_the_callee_their_module_names() {
    let (_, _, plan) = build(
        r#"core.module @test {
  func.func private @observe(%value: adt.struct<"R">) -> core.i32 {
    %seen = adt.struct_get %value {field = 0, type = adt.struct<"R",(core.i32)>} : core.i32
    func.return %seen
  }
  core.module @inner {
    func.func private @observe(%value: adt.struct<"R">) -> adt.struct<"R"> {
      func.return %value
    }
    func.func private @caller(%value: adt.struct<"R">) -> adt.struct<"R"> {
      %kept = func.call @observe(%value) : (adt.struct<"R">) -> adt.struct<"R">
      func.return %kept
    }
  }
}"#,
    );
    assert_eq!(
        plan.function(&SymbolPath::new(["observe"]))
            .unwrap()
            .entries(),
        [EntryOwnership::Borrowed]
    );
    let caller = plan
        .function(&SymbolPath::new(["inner", "caller"]))
        .unwrap();
    assert_eq!(count(caller, ActionKind::CallBorrow), 0);
    assert_eq!(count(caller, ActionKind::CallRetain), 1);
}

const ARRAYS: &str = r#"core.module @test {
  !Node = adt.struct<"Node",(core.i32)>
  !NodeRef = adt.struct<"Node">
  !Nodes = adt.array<!NodeRef>
  !Ints = adt.array<core.i32>
  func.func private @pair(%a: !NodeRef, %b: !NodeRef) -> !Nodes {
    %pair = adt.array_of %a, %b {type = !Nodes} : !Nodes
    func.return %pair
  }
  func.func private @first(%nodes: !Nodes) -> core.i32 {
    %at = arith.constant 0 : core.index
    %node = adt.array_get %nodes, %at : !NodeRef
    %value = adt.struct_get %node {field = 0, type = !Node} : core.i32
    func.return %value
  }
  func.func private @insert(%nodes: !Nodes, %at: core.index, %node: !NodeRef) -> !Nodes {
    %inserted = adt.array_splice %nodes[%at, %at](%node) attributes {type = !Nodes} : !Nodes
    func.return %inserted
  }
  func.func private @fill(%node: !NodeRef, %count: core.index) -> !Nodes {
    %filled = adt.array_new %count, %node {type = !Nodes} : !Nodes
    func.return %filled
  }
  func.func private @ints(%value: core.i32) -> !Ints {
    %ints = adt.array_of %value {type = !Ints} : !Ints
    func.return %ints
  }
}"#;

fn stores(function: &FunctionOwnershipPlan) -> usize {
    count(function, ActionKind::StoreAcquire) + count(function, ActionKind::StoreTransfer)
}

#[test]
fn array_constructions_store_their_new_elements_and_borrow_the_rest() {
    let (_ctx, _module, plan) = build(ARRAYS);
    let function = |name| plan.function(&SymbolPath::new([name])).unwrap();

    assert_eq!(stores(function("pair")), 2);
    // `source` and `initial` are borrowed; the operation acquires the units
    // of the elements it copies or fills.
    assert_eq!(stores(function("insert")), 1);
    assert_eq!(stores(function("fill")), 0);
    assert_eq!(stores(function("ints")), 0);
    // An element read from an array no operation writes is a borrow.
    let first = function("first");
    assert_eq!(count(first, ActionKind::BorrowLoad), 1);
    assert_eq!(count(first, ActionKind::CopyAcquire), 0);
}

#[test]
fn each_array_type_is_one_descriptor() {
    let (ctx, _module, plan) = build(ARRAYS);
    let alias = |name: &str| {
        ctx.type_aliases()
            .iter()
            .find_map(|(alias, ty)| (*alias == name).then_some(*ty))
            .unwrap()
    };
    let i32_ty = tribute_ir::dialect::adt::Array::from_type_ref(&ctx, alias("Ints"))
        .unwrap()
        .element(&ctx);

    assert_eq!(
        plan.rtti_types(),
        [
            RttiTypePlan {
                ty: alias("Nodes"),
                tag: None,
                fields: vec![FieldKind::Managed],
            },
            RttiTypePlan {
                ty: alias("Ints"),
                tag: None,
                fields: vec![FieldKind::scalar(&ctx, i32_ty).unwrap()],
            },
        ]
    );
    assert!(plan.is_managed_type(&ctx, alias("Nodes")));
    assert!(plan.is_managed_type(&ctx, alias("Ints")));
}

#[test]
fn an_array_update_builds_a_new_array_and_leaves_reads_borrowed() {
    let ir = r#"core.module @test {
  !Node = adt.struct<"Node",(core.i32)>
  !NodeRef = adt.struct<"Node">
  !Nodes = adt.array<!NodeRef>
  func.func private @first(%nodes: !Nodes) -> core.i32 {
    %at = arith.constant 0 : core.index
    %node = adt.array_get %nodes, %at : !NodeRef
    %value = adt.struct_get %node {field = 0, type = !Node} : core.i32
    func.return %value
  }
  func.func private @replace(%nodes: !Nodes, %at: core.index, %node: !NodeRef) -> !Nodes {
    %replaced = adt.array_set %nodes[%at] = %node : !Nodes
    func.return %replaced
  }
}"#;
    let (_ctx, _module, plan) = build(ir);
    let function = |name| plan.function(&SymbolPath::new([name])).unwrap();

    // No operation writes an array, so a read borrows its element.
    let first = function("first");
    assert_eq!(count(first, ActionKind::BorrowLoad), 1);
    assert_eq!(count(first, ActionKind::CopyAcquire), 0);
    // The new element moves its unit into the new array; nothing is
    // replaced in place.
    let replace = function("replace");
    assert_eq!(stores(replace), 1);
    assert_eq!(count(replace, ActionKind::ReleaseReplacedField), 0);
}

#[test]
fn malformed_array_operations_are_rejected() {
    let module = |body: &str| {
        format!(
            r#"core.module @test {{
  !Node = adt.struct<"Node",(core.i32)>
  !NodeRef = adt.struct<"Node">
  !Other = adt.struct<"Other",(core.i32)>
  !OtherRef = adt.struct<"Other">
  !Nodes = adt.array<!NodeRef>
  !Others = adt.array<!OtherRef>
  func.func private @f(%nodes: !Nodes, %others: !Others, %other: !OtherRef, %at: core.index) -> core.nil {{
    {body}
    func.return
  }}
}}"#
        )
    };
    assert_plan_error_unchanged(
        &module("%nodes2 = adt.array_set %nodes[%at] = %other : !Nodes"),
        "aggregate managed field type is stale",
    );
    assert_plan_error_unchanged(
        &module("%nodes2 = adt.array_of %other {type = !Nodes} : !Nodes"),
        "aggregate managed field type is stale",
    );
}
