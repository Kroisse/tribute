//! Evidence-based dispatch resolution pass.
//!
//! Shared CPS legalization has already established callable signatures and
//! explicit evidence operands. This pass resolves handler prompt identities and
//! replaces each delimiter body evidence argument with its extended evidence.
//! It also turns each `evidence_plan` selection into `effect.mask`,
//! `effect.dup`, `effect.tail`, `effect.push`, or
//! `effect.with_tail` on the evidence the operation passes, and the plan of
//! each `effect.selection_after` into the same steps on its selection.

use itertools::Itertools;
use std::error::Error;
use std::fmt;
use tribute_ir::calling_convention::DynConventionBearing;

use tribute_ir::dialect::ability;
use tribute_ir::dialect::effect;
use tribute_ir::dialect::tribute_control::{EVIDENCE_PLAN_ATTR, EvidenceStep};
use trunk_ir::SymbolPath;
use trunk_ir::analysis::AnalysisCache;
use trunk_ir::context::IrContext;
use trunk_ir::dialect::core;
use trunk_ir::dialect::func;
use trunk_ir::ops::{DialectOp, VariadicResults};
use trunk_ir::pass::{Pass, PassRunResult};
use trunk_ir::refs::{BlockRef, OpRef, RegionRef, TypeRef, ValueDef, ValueRef};
use trunk_ir::rewrite::{Module, erase_op};
use trunk_ir::types::{Attribute, TypeDataBuilder};

use crate::extern_decl::build_extern_func;

// ============================================================================
// Helper type constructors
// ============================================================================

fn i32_type_ref(ctx: &mut IrContext) -> TypeRef {
    TypeDataBuilder::new("core.i32").intern(ctx)
}

#[derive(Debug)]
pub(crate) struct ResolveEvidenceError {
    op: OpRef,
    source_location: String,
    message: String,
}

impl ResolveEvidenceError {
    pub(crate) fn op(&self) -> OpRef {
        self.op
    }
}

impl fmt::Display for ResolveEvidenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} at {}: {}",
            self.op, self.source_location, self.message
        )
    }
}

impl Error for ResolveEvidenceError {}

struct FinalHandleDispatchShape {
    evidence: ValueRef,
    prompt_tag: ValueRef,
    dispatchers: Vec<(SymbolPath, ValueRef)>,
    body_evidence: ValueRef,
}

fn final_handle_dispatch_shape(
    ctx: &IrContext,
    module: Module,
    op: OpRef,
) -> Result<FinalHandleDispatchShape, ResolveEvidenceError> {
    let error = |message: String| resolve_error(ctx, op, message);
    // The operation's definition fixes its operands, result, and region.
    let dispatch = ability::HandleDispatch::from_op(ctx, op)
        .expect("final_handle_dispatch_shape reads an ability.handle_dispatch");
    let evidence = dispatch.evidence(ctx);
    let prompt_tag = dispatch.prompt_tag(ctx);
    let prompt_ty = ctx.get_type(ctx.value_ty(prompt_tag));
    if !prompt_ty.name.is(ctx, "core.i32") {
        return Err(error(
            "final ability.handle_dispatch prompt-tag operand must have type core.i32".into(),
        ));
    }
    let handled = dispatch
        .abilities(ctx)
        .zip(dispatch.dispatchers(ctx))
        .map(|(ability, &tr_dispatch)| (ability.clone(), tr_dispatch))
        .collect();
    let body = dispatch.body(ctx);
    let [body_block] = ctx.region(body).blocks.as_slice() else {
        return Err(error(
            "final ability.handle_dispatch body must have exactly one block".into(),
        ));
    };
    let [body_evidence] = ctx.block_args(*body_block) else {
        return Err(error(
            "final ability.handle_dispatch body must have one evidence argument".into(),
        ));
    };
    if ctx.value_ty(*body_evidence) != ctx.value_ty(evidence)
        || !ability::is_evidence_type(ctx, module, ctx.value_ty(evidence))
    {
        return Err(error(
            "final ability.handle_dispatch evidence operand and body argument must have the evidence type"
                .into(),
        ));
    }
    let Some(&terminator) = ctx.block(*body_block).ops.last() else {
        return Err(error(
            "final ability.handle_dispatch body must end in a proper tail transfer".into(),
        ));
    };
    if !trunk_ir::validation::is_proper_tail_terminator(ctx, terminator) {
        return Err(error(
            "final ability.handle_dispatch body must end in a proper tail transfer".into(),
        ));
    }
    Ok(FinalHandleDispatchShape {
        evidence,
        prompt_tag,
        dispatchers: handled,
        body_evidence: *body_evidence,
    })
}

pub(crate) fn validate_final_handle_dispatches(
    ctx: &IrContext,
    module: Module,
) -> Result<(), ResolveEvidenceError> {
    fn visit(ctx: &IrContext, module: Module, op: OpRef) -> Result<(), ResolveEvidenceError> {
        if ability::HandleDispatch::matches(ctx, op) {
            // The shape checks below assume the operation's definition.
            let violations = ability::HandleDispatch::DEF.verify(ctx, op);
            if !violations.is_empty() {
                return Err(resolve_error(
                    ctx,
                    op,
                    format!(
                        "final ability.handle_dispatch: {}",
                        violations.iter().format("; ")
                    ),
                ));
            }
            final_handle_dispatch_shape(ctx, module, op)?;
        }
        for region in ctx.op_regions(op) {
            for block in ctx.region(region).blocks.iter().copied() {
                for child in ctx.block(block).ops.iter().copied() {
                    visit(ctx, module, child)?;
                }
            }
        }
        Ok(())
    }
    visit(ctx, module, module.op())
}

// ============================================================================
// Analysis helpers
// ============================================================================

/// Ensure the runtime prompt allocator is declared.
fn ensure_prompt_tag_runtime(ctx: &mut IrContext, module: Module) {
    let has_next_tag = module.ops(ctx).iter().copied().any(|op| {
        func::Func::from_op(ctx, op)
            .is_ok_and(|function| function.sym_name(ctx) == "__tribute_next_tag")
    });
    let Some(module_block) = module.first_block(ctx) else {
        return;
    };
    let loc = ctx.op(module.op()).location;

    if !has_next_tag {
        let i32_ty = i32_type_ref(ctx);

        // fn __tribute_next_tag() -> i32
        let func_op = build_extern_func(ctx, loc, "__tribute_next_tag", &[], i32_ty);
        let first_op = ctx.block(module_block).ops.first().copied();
        if let Some(first) = first_op {
            ctx.insert_op_before(module_block, first, func_op);
        } else {
            ctx.push_op(module_block, func_op);
        }
    }
}

fn resolve_error(ctx: &IrContext, op: OpRef, message: impl Into<String>) -> ResolveEvidenceError {
    let location = ctx.op(op).location;
    ResolveEvidenceError {
        op,
        source_location: format!(
            "{}:{}:{}",
            ctx.paths().get(location.path),
            location.span.start,
            location.span.end
        ),
        message: message.into(),
    }
}

/// Take the `evidence_plan` of `op`, leaving it without the attribute.
fn take_evidence_plan(
    ctx: &mut IrContext,
    op: OpRef,
) -> Result<Vec<EvidenceStep>, ResolveEvidenceError> {
    let Some(plan) = ctx.op_attrs_mut(op).remove(EVIDENCE_PLAN_ATTR) else {
        return Ok(Vec::new());
    };
    let Attribute::List(items) = plan else {
        return Err(resolve_error(ctx, op, "evidence_plan must be a list"));
    };
    items
        .iter()
        .map(|item| {
            EvidenceStep::from_attribute(ctx, item).map_err(|error| resolve_error(ctx, op, error))
        })
        .collect()
}

/// Apply a selection to `evidence` before `op`, returning the selected evidence.
///
/// `push` and the plans of `tails` read the evidence the selection starts
/// from. `evidence` is an evidence or a selection, and every step is built
/// on the same kind.
fn apply_evidence_plan(
    ctx: &mut IrContext,
    block: BlockRef,
    op: OpRef,
    evidence: ValueRef,
    plan: &[EvidenceStep],
) -> ValueRef {
    let location = ctx.op(op).location;
    let mut selected = evidence;
    for step in plan {
        let stack_op = |ctx: &mut IrContext, built: (OpRef, ValueRef)| {
            ctx.insert_op_before(block, op, built.0);
            built.1
        };
        selected = match step {
            EvidenceStep::Mask(instance) => {
                let mask = effect::Mask::operands(selected)
                    .ability(instance.clone())
                    .build(ctx, location);
                stack_op(ctx, (mask.op_ref(), mask.result(ctx)))
            }
            EvidenceStep::Dup(instance) => {
                let dup = effect::Dup::operands(selected)
                    .ability(instance.clone())
                    .build(ctx, location);
                stack_op(ctx, (dup.op_ref(), dup.result(ctx)))
            }
            EvidenceStep::Select(index) => {
                let tail = effect::Tail::operands(selected)
                    .index(*index)
                    .build(ctx, location);
                stack_op(ctx, (tail.op_ref(), tail.result(ctx)))
            }
            EvidenceStep::Fresh => {
                let ty = ctx.value_ty(evidence);
                if ability::is_selection_shaped(ctx, ty) {
                    let fresh = effect::EmptySelection::operands()
                        .results(ty)
                        .build(ctx, location);
                    stack_op(ctx, (fresh.op_ref(), fresh.result(ctx)))
                } else {
                    let fresh = effect::InitialEvidence::operands()
                        .results(ty)
                        .build(ctx, location);
                    stack_op(ctx, (fresh.op_ref(), fresh.result(ctx)))
                }
            }
            EvidenceStep::Push(instance) => {
                let push = effect::Push::operands(selected, evidence)
                    .ability(instance.clone())
                    .build(ctx, location);
                stack_op(ctx, (push.op_ref(), push.result(ctx)))
            }
            EvidenceStep::Tails(plans) => {
                let mut attached = selected;
                for (index, plan) in plans.iter().enumerate() {
                    let tail = apply_evidence_plan(ctx, block, op, evidence, plan);
                    let with_tail = effect::WithTail::operands(attached, tail)
                        .index(index as u32)
                        .build(ctx, location);
                    ctx.insert_op_before(block, op, with_tail.op_ref());
                    attached = with_tail.result(ctx);
                }
                attached
            }
        };
    }
    selected
}

/// The operand index of the evidence a call passes to its callee.
fn call_evidence_operand(ctx: &IrContext, module: Module, op: OpRef) -> Option<u32> {
    let index = if func::Call::matches(ctx, op) || func::TailCall::matches(ctx, op) {
        0
    } else if func::CallIndirect::matches(ctx, op) || func::TailCallIndirect::matches(ctx, op) {
        1
    } else {
        return None;
    };
    let passes_evidence = DynConventionBearing::of(ctx, op)
        .is_some_and(|convention| convention.needs_evidence())
        && ctx
            .op_operands(op)
            .get(index as usize)
            .is_some_and(|&value| ability::is_evidence_type(ctx, module, ctx.value_ty(value)));
    passes_evidence.then_some(index)
}

/// Select the evidence a call passes according to its `evidence_plan`.
fn resolve_call_selection(
    ctx: &mut IrContext,
    module: Module,
    block: BlockRef,
    op: OpRef,
) -> Result<(), ResolveEvidenceError> {
    if !ctx.op_attrs(op).contains_key(EVIDENCE_PLAN_ATTR) {
        return Ok(());
    }
    let Some(index) = call_evidence_operand(ctx, module, op) else {
        return Err(resolve_error(
            ctx,
            op,
            "evidence_plan requires a call that passes evidence to its callee",
        ));
    };
    let plan = take_evidence_plan(ctx, op)?;
    let evidence = ctx.op_operands(op)[index as usize];
    let selected = apply_evidence_plan(ctx, block, op, evidence, &plan);
    ctx.set_op_operand(op, index, selected);
    Ok(())
}

/// Resolve each explicit delimiter and call selection without changing
/// callable signatures.
fn resolve_delimiters(
    ctx: &mut IrContext,
    module: Module,
    region: RegionRef,
) -> Result<(), ResolveEvidenceError> {
    let blocks = ctx.region(region).blocks.clone();
    for block in blocks {
        let ops = ctx.block(block).ops.clone();
        for op in ops {
            if ability::HandleDispatch::from_op(ctx, op).is_ok() {
                let location = ctx.op(op).location;
                let shape = final_handle_dispatch_shape(ctx, module, op)?;
                let plan = take_evidence_plan(ctx, op)?;
                let mut current_ev = apply_evidence_plan(ctx, block, op, shape.evidence, &plan);
                let mut prompt_tag = shape.prompt_tag;
                if let ValueDef::OpResult(prompt_op, _) = ctx.value_def(prompt_tag)
                    && effect::FreshPromptTag::from_op(ctx, prompt_op).is_ok()
                {
                    ensure_prompt_tag_runtime(ctx, module);
                    let i32_ty = i32_type_ref(ctx);
                    let prompt = func::Call::operands(std::iter::empty::<ValueRef>())
                        .callee(SymbolPath::new(["__tribute_next_tag"]))
                        .results([i32_ty])
                        .build(ctx, location);
                    let resolved = prompt.result(ctx);
                    ctx.insert_op_before(block, op, prompt.op_ref());
                    ctx.replace_all_uses(prompt_tag, resolved);
                    erase_op(ctx, prompt_op);
                    prompt_tag = resolved;
                }
                for (ability, tr_dispatch) in shape.dispatchers {
                    let extend = effect::Extend::operands(
                        current_ev,
                        prompt_tag,
                        tr_dispatch,
                        shape.evidence,
                    )
                    .ability(ability)
                    .build(ctx, location);
                    current_ev = extend.result(ctx);
                    ctx.insert_op_before(block, op, extend.op_ref());
                }

                ctx.replace_all_uses(shape.body_evidence, current_ev);
            } else if let Ok(after) = effect::SelectionAfter::from_op(ctx, op) {
                let (selection, result) = (after.selection(ctx), after.result(ctx));
                let plan = take_evidence_plan(ctx, op)?;
                let selected = apply_evidence_plan(ctx, block, op, selection, &plan);
                ctx.replace_all_uses(result, selected);
                erase_op(ctx, op);
                continue;
            } else {
                resolve_call_selection(ctx, module, block, op)?;
            }
            let regions = ctx.op_regions(op).collect::<trunk_ir::RegionList>();
            for region in regions {
                resolve_delimiters(ctx, module, region)?;
            }
        }
    }
    Ok(())
}

/// Resolve runtime prompt identities and explicit handler evidence extensions.
pub(crate) fn resolve_evidence_dispatch(
    ctx: &mut IrContext,
    module: Module,
) -> Result<(), ResolveEvidenceError> {
    validate_final_handle_dispatches(ctx, module)?;
    if let Some(body) = module.body(ctx) {
        resolve_delimiters(ctx, module, body)?;
    }
    Ok(())
}

/// Resolves handler prompt identities and turns evidence plans into explicit
/// `effect.*` evidence operations.
pub struct ResolveEvidenceDispatch;

impl Pass for ResolveEvidenceDispatch {
    type Target = core::Module;

    fn name(&self) -> &'static str {
        "resolve-evidence-dispatch"
    }

    fn run(
        &mut self,
        ctx: &mut IrContext,
        target: core::Module,
        _analyses: &mut AnalysisCache,
    ) -> PassRunResult {
        resolve_evidence_dispatch(ctx, target.into()).map_err(Into::into)
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::parse_with_evidence_marker;
    use std::ops::ControlFlow;
    use trunk_ir::walk::{WalkAction, walk_op};

    #[test]
    fn test_compute_ability_id() {
        let state = SymbolPath::new(["State"]);
        let console = SymbolPath::new(["Console"]);

        let state_id = ability::compute_ability_id(&state);
        assert_eq!(state_id, ability::compute_ability_id(&state));
        assert_ne!(state_id, ability::compute_ability_id(&console));
        // The id is positive: negative ids are the row tail slots.
        assert!(i32::try_from(state_id).is_ok());
    }

    fn final_dispatch_fixture(operation: &str) -> String {
        format!(
            r#"core.module @test {{
  !marker = adt.struct<"std::runtime::evidence::Marker">
  !evidence = adt.array<!marker>
  func.func @test(%ev: !evidence, %prompt: core.i32, %tr: core.ptr, %tr2: core.ptr) -> core.never {{
    {operation}
  }}
}}"#
        )
    }

    #[test]
    fn final_handle_dispatch_extends_each_ability_and_lowers_resultlessly() {
        let input = final_dispatch_fixture(
            r#"ability.handle_dispatch %ev, %prompt [@State: %tr, @Console: %tr2] {
      ^body(%inner: !evidence):
        func.unreachable
    }"#,
        );
        let mut ctx = IrContext::new();
        let module = parse_with_evidence_marker(&mut ctx, &input);
        resolve_evidence_dispatch(&mut ctx, module).unwrap();
        let resolved = module.op().display(&ctx).to_string();
        assert_eq!(resolved.matches("effect.extend").count(), 2);
        assert_eq!(resolved.matches("func.call").count(), 0);
        assert!(!resolved.contains("__tribute_next_tag"));
        assert!(resolved.contains("ability.handle_dispatch"));
        let mut extensions = Vec::new();
        let _ = walk_op::<()>(&ctx, module.op(), &mut |op| {
            if effect::Extend::from_op(&ctx, op).is_ok() {
                extensions.push(op);
            }
            ControlFlow::Continue(WalkAction::Advance)
        });
        assert_eq!(extensions.len(), 2);
        assert_eq!(
            ctx.op_operands(extensions[0])[1],
            ctx.op_operands(extensions[1])[1],
            "all abilities in one delimiter must share one runtime prompt tag"
        );
        crate::lower_handle_dispatch::lower_handle_dispatch(&mut ctx, module).unwrap();
        let lowered = module.op().display(&ctx).to_string();
        assert!(!lowered.contains("ability."));
        assert!(!lowered.contains("__tribute_cps_control"));
        assert!(lowered.contains("func.unreachable"));

        let mut reparsed = IrContext::new();
        parse_with_evidence_marker(&mut reparsed, &lowered);
    }

    /// The printed operations of `@test`, one per line. `%0`..`%3` are its
    /// parameters `%ev`, `%prompt`, `%tr`, `%tr2`.
    fn test_body(ctx: &IrContext, module: Module) -> Vec<String> {
        module
            .op()
            .display(ctx)
            .to_string()
            .lines()
            .map(str::trim)
            .skip_while(|line| !line.starts_with("func.func @test"))
            .skip(1)
            .take_while(|line| *line != "}")
            .map(str::to_owned)
            .collect()
    }

    #[test]
    fn handle_selection_masks_the_outer_evidence_before_extending() {
        let input = final_dispatch_fixture(
            r#"ability.handle_dispatch %ev, %prompt [@State: %tr] attributes {evidence_plan = [{mask = @State}]} {
      ^body(%inner: !evidence):
        func.unreachable
    }"#,
        );
        let mut ctx = IrContext::new();
        let module = parse_with_evidence_marker(&mut ctx, &input);

        resolve_evidence_dispatch(&mut ctx, module).unwrap();

        let body = test_body(&ctx, module);
        assert_eq!(
            body[..2],
            [
                r#"%4 = effect.mask @State %0 : !evidence"#,
                r#"%5 = effect.extend @State %4, %1, %2, %0 : !evidence"#,
            ],
            "{body:#?}"
        );
        assert!(!body.iter().any(|line| line.contains("evidence_plan")));
    }

    #[test]
    fn call_selections_apply_in_order_to_the_passed_evidence() {
        let input = final_dispatch_fixture(
            r#"%direct = func.call @callee(%ev, %prompt) attributes {tribute.calling_convention = "evidence_direct", evidence_plan = [{mask = @State}, {dup = @Console}]} : (!evidence, core.i32) -> core.i32
    func.tail_call_indirect %tr(%ev, %direct) attributes {tribute.calling_convention = "cps", evidence_plan = [{dup = @State}]} : (!evidence, core.i32) -> core.never"#,
        );
        let mut ctx = IrContext::new();
        let module = parse_with_evidence_marker(&mut ctx, &input);

        resolve_evidence_dispatch(&mut ctx, module).unwrap();

        let body = test_body(&ctx, module);
        assert_eq!(
            body,
            [
                r#"%4 = effect.mask @State %0 : !evidence"#,
                r#"%5 = effect.dup @Console %4 : !evidence"#,
                r#"%6 = func.call @callee(%5, %1) attributes {tribute.calling_convention = "evidence_direct"} : (!evidence, core.i32) -> core.i32"#,
                r#"%7 = effect.dup @State %0 : !evidence"#,
                r#"func.tail_call_indirect %2(%7, %6) attributes {tribute.calling_convention = "cps"} : (!evidence, core.i32) -> core.never"#,
            ],
            "{body:#?}"
        );
    }

    #[test]
    fn row_tail_selections_read_the_evidence_the_call_starts_from() {
        let input = final_dispatch_fixture(
            r#"%direct = func.call @callee(%ev, %prompt) attributes {tribute.calling_convention = "evidence_direct", evidence_plan = [{select = 1}, {push = @State}]} : (!evidence, core.i32) -> core.i32
    func.tail_call_indirect %tr(%ev, %direct) attributes {tribute.calling_convention = "cps", evidence_plan = [{dup = @State}, {tails = [[], [{mask = @State}]]}]} : (!evidence, core.i32) -> core.never"#,
        );
        let mut ctx = IrContext::new();
        let module = parse_with_evidence_marker(&mut ctx, &input);

        resolve_evidence_dispatch(&mut ctx, module).unwrap();

        let body = test_body(&ctx, module);
        assert_eq!(
            body,
            [
                r#"%4 = effect.tail %0 {index = 1} : !evidence"#,
                r#"%5 = effect.push @State %4, %0 : !evidence"#,
                r#"%6 = func.call @callee(%5, %1) attributes {tribute.calling_convention = "evidence_direct"} : (!evidence, core.i32) -> core.i32"#,
                r#"%7 = effect.dup @State %0 : !evidence"#,
                r#"%8 = effect.with_tail %7, %0 {index = 0} : !evidence"#,
                r#"%9 = effect.mask @State %0 : !evidence"#,
                r#"%10 = effect.with_tail %8, %9 {index = 1} : !evidence"#,
                r#"func.tail_call_indirect %2(%10, %6) attributes {tribute.calling_convention = "cps"} : (!evidence, core.i32) -> core.never"#,
            ],
            "{body:#?}"
        );
    }

    #[test]
    fn a_fresh_selection_starts_from_the_initial_evidence() {
        let input = final_dispatch_fixture(
            r#"%direct = func.call @callee(%ev, %prompt) attributes {tribute.calling_convention = "evidence_direct", evidence_plan = [{tails = [[{fresh = unit}, {push = @State}], [{fresh = unit}]]}]} : (!evidence, core.i32) -> core.i32
    func.tail_call_indirect %tr(%ev, %direct) attributes {tribute.calling_convention = "cps"} : (!evidence, core.i32) -> core.never"#,
        );
        let mut ctx = IrContext::new();
        let module = parse_with_evidence_marker(&mut ctx, &input);

        resolve_evidence_dispatch(&mut ctx, module).unwrap();

        let body = test_body(&ctx, module);
        assert_eq!(
            body,
            [
                r#"%4 = effect.initial_evidence : !evidence"#,
                r#"%5 = effect.push @State %4, %0 : !evidence"#,
                r#"%6 = effect.with_tail %0, %5 {index = 0} : !evidence"#,
                r#"%7 = effect.initial_evidence : !evidence"#,
                r#"%8 = effect.with_tail %6, %7 {index = 1} : !evidence"#,
                r#"%9 = func.call @callee(%8, %1) attributes {tribute.calling_convention = "evidence_direct"} : (!evidence, core.i32) -> core.i32"#,
                r#"func.tail_call_indirect %2(%0, %9) attributes {tribute.calling_convention = "cps"} : (!evidence, core.i32) -> core.never"#,
            ],
            "{body:#?}"
        );
    }

    #[test]
    fn a_plan_after_a_selection_becomes_steps_on_selections() {
        let input = final_dispatch_fixture(
            r#"%base = effect.base_selection : adt.struct<"std::runtime::evidence::Selection">
    %after = effect.selection_after %base {evidence_plan = [{select = 1}, {push = @State}, {tails = [[{fresh = unit}, {mask = @State}]]}]} : adt.struct<"std::runtime::evidence::Selection">
    %selected = effect.instantiate %after, %ev : !evidence
    func.tail_call_indirect %tr(%selected, %prompt) attributes {tribute.calling_convention = "cps"} : (!evidence, core.i32) -> core.never"#,
        );
        let mut ctx = IrContext::new();
        let module = parse_with_evidence_marker(&mut ctx, &input);

        resolve_evidence_dispatch(&mut ctx, module).unwrap();

        let body = test_body(&ctx, module);
        assert_eq!(
            body,
            [
                r#"%4 = effect.base_selection : !"std::runtime::evidence::Selection""#,
                r#"%5 = effect.tail %4 {index = 1} : !"std::runtime::evidence::Selection""#,
                r#"%6 = effect.push @State %5, %4 : !"std::runtime::evidence::Selection""#,
                r#"%7 = effect.empty_selection : !"std::runtime::evidence::Selection""#,
                r#"%8 = effect.mask @State %7 : !"std::runtime::evidence::Selection""#,
                r#"%9 = effect.with_tail %6, %8 {index = 0} : !"std::runtime::evidence::Selection""#,
                r#"%10 = effect.instantiate %9, %0 : !evidence"#,
                r#"func.tail_call_indirect %2(%10, %1) attributes {tribute.calling_convention = "cps"} : (!evidence, core.i32) -> core.never"#,
            ],
            "{body:#?}"
        );
    }

    #[test]
    fn selection_on_a_call_that_passes_no_evidence_is_rejected() {
        let input = final_dispatch_fixture(
            r#"%direct = func.call @callee(%prompt) attributes {tribute.calling_convention = "direct", evidence_plan = [{mask = @State}]} : (core.i32) -> core.i32
    func.unreachable"#,
        );
        let mut ctx = IrContext::new();
        let module = parse_with_evidence_marker(&mut ctx, &input);

        let error = resolve_evidence_dispatch(&mut ctx, module).unwrap_err();

        assert!(error.to_string().contains("passes evidence"), "{error}");
    }

    #[test]
    fn final_handle_dispatch_materializes_a_fresh_prompt_tag_once() {
        let input = final_dispatch_fixture(
            r#"%fresh = effect.fresh_prompt_tag : core.i32
    ability.handle_dispatch %ev, %fresh [@State: %tr] {
      ^body(%inner: !evidence):
        func.unreachable
    }"#,
        );
        let mut ctx = IrContext::new();
        let module = parse_with_evidence_marker(&mut ctx, &input);

        resolve_evidence_dispatch(&mut ctx, module).unwrap();

        let resolved = module.op().display(&ctx).to_string();
        assert!(!resolved.contains("effect.fresh_prompt_tag"), "{resolved}");
        assert_eq!(
            resolved
                .matches("func.call @__tribute_next_tag() : () -> core.i32")
                .count(),
            1,
            "{resolved}"
        );
        let next_tag = module
            .ops(&ctx)
            .iter()
            .copied()
            .find(|&op| ctx.op_attrs(op).get_str("sym_name") == Some("__tribute_next_tag"))
            .expect("runtime tag declaration");
        assert_eq!(
            trunk_ir::callable::classify_callable_body(&ctx, next_tag),
            Ok(trunk_ir::callable::CallableBody::Declaration)
        );
        assert_eq!(ctx.op_attrs(next_tag).get_str("abi"), Some("C"));
        assert_eq!(resolved.matches("func.call").count(), 1, "{resolved}");
    }

    #[test]
    fn malformed_final_handle_dispatches_fail_before_mutation() {
        let malformed = [
            (
                r#"ability.handle_dispatch %ev, %tr [] {
      ^body(%inner: !evidence):
        func.unreachable
    }"#,
                "prompt-tag operand must have type core.i32",
            ),
            (
                r#"ability.handle_dispatch %prompt, %prompt [] {
      ^body(%inner: core.i32):
        func.unreachable
    }"#,
                "must have the evidence type",
            ),
            (
                r#"ability.handle_dispatch %ev, %prompt [] {
    }"#,
                "exactly one block",
            ),
            (
                r#"ability.handle_dispatch %ev, %prompt [] {
      ^first(%inner: !evidence):
        func.unreachable
      ^second:
        func.unreachable
    }"#,
                "exactly one block",
            ),
            (
                r#"ability.handle_dispatch %ev, %prompt [] {
      ^body:
        func.unreachable
    }"#,
                "one evidence argument",
            ),
            (
                r#"ability.handle_dispatch %ev, %prompt [] {
      ^body(%inner: !evidence):
    }"#,
                "must end in a proper tail transfer",
            ),
            (
                r#"ability.handle_dispatch %ev, %prompt [] {
      ^body(%inner: !evidence):
        func.return
    }"#,
                "proper tail transfer",
            ),
        ];
        for (operation, expected) in malformed {
            let input = final_dispatch_fixture(operation);
            let mut ctx = IrContext::new();
            let module = parse_with_evidence_marker(&mut ctx, &input);
            let before = module.op().display(&ctx).to_string();
            let error = resolve_evidence_dispatch(&mut ctx, module).unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
            assert!(error.to_string().contains("textual-ir:0:0"), "{error}");
            assert_eq!(module.op().display(&ctx).to_string(), before);
        }
    }

    #[test]
    fn structured_final_delimiter_is_a_valid_proper_tail_body() {
        let input = final_dispatch_fixture(
            r#"ability.handle_dispatch %ev, %prompt [] {
      ^body(%inner: !evidence):
        %choice = arith.constant 0 : core.i32
        scf.index_switch %choice : (core.i32) -> ()
        default {
          func.unreachable
        }
        func.unreachable
    }"#,
        );
        let mut ctx = IrContext::new();
        let module = parse_with_evidence_marker(&mut ctx, &input);
        validate_final_handle_dispatches(&ctx, module).unwrap();
    }

    #[test]
    fn final_delimiter_accepts_resultless_effect_cps_dispatch() {
        let input = final_dispatch_fixture(
            r#"ability.handle_dispatch %ev, %prompt [] {
      ^body(%inner: !evidence):
        effect.dispatch_cps @State @get(%tr2) [%inner, %tr, %tr2] -> core.i32
    }"#,
        );
        let mut ctx = IrContext::new();
        let module = parse_with_evidence_marker(&mut ctx, &input);
        validate_final_handle_dispatches(&ctx, module).unwrap();
    }

    #[test]
    fn bodyless_declarations_are_preserved_during_evidence_resolution() {
        let input = r#"core.module @test {
  !marker = adt.struct<"std::runtime::evidence::Marker">
  !evidence = adt.array<!marker>
  func.func @plain_external() -> core.i32
  func.func @evidence_external(%ev: !evidence) -> !marker
  func.func @body(%ev: !evidence, %prompt: core.i32) -> core.never {
    ability.handle_dispatch %ev, %prompt [] {
      ^body(%inner: !evidence):
        func.tail_call @finish(%inner) : (!evidence) -> ()
    }
  }
}"#;
        let mut ctx = IrContext::new();
        let module = parse_with_evidence_marker(&mut ctx, input);

        resolve_evidence_dispatch(&mut ctx, module).unwrap();

        let resolved = module.op().display(&ctx).to_string();
        assert!(
            resolved.contains("func.func @plain_external() -> core.i32\n"),
            "plain external declaration changed or disappeared:\n{resolved}"
        );
        assert!(
            resolved.contains("func.func @evidence_external(%arg0: !evidence) -> !marker\n"),
            "evidence-bearing external declaration changed or disappeared:\n{resolved}"
        );
        let body = module
            .ops(&ctx)
            .iter()
            .copied()
            .find(|&op| ctx.op_attrs(op).get_str("sym_name") == Some("body"))
            .unwrap();
        let entry = ctx.region(ctx.op_region(body, 0).unwrap()).blocks[0];
        let outer_evidence = ctx.block_args(entry)[0];
        let delimiter = ctx.block(entry).ops[0];
        let inner = ctx.region(ctx.op_region(delimiter, 0).unwrap()).blocks[0];
        let tail = ctx.block(inner).ops[0];
        assert_eq!(ctx.op_operands(tail), &[outer_evidence]);
    }
}
