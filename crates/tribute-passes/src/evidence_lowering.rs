//! Target evidence lowering (arena-based).
//!
//! Evidence lowering runs inside the representation/ABI boundary on every
//! target. It lowers `effect.extend`, the evidence selection operations,
//! `effect.dispatch_tail`, and `effect.dispatch_cps` to calls of the evidence
//! runtime written in Tribute source, `std::runtime::evidence`
//! (`design/cps-effects.md`), which it finds by canonical path. The runtime
//! functions are compiled like any other source function; marker
//! construction and field access stay inside them. The lowering is the same
//! on every target.

use std::ops::ControlFlow;
use trunk_ir::OpName;

use tribute_ir::dialect::ability;
use tribute_ir::dialect::adt;
use tribute_ir::dialect::effect;
use tribute_ir::runtime_items::{RuntimeFunction, RuntimeFunctionError, evidence};
use trunk_ir::analysis::AnalysisCache;
use trunk_ir::context::IrContext;
use trunk_ir::dialect::{core, func};
use trunk_ir::ops::{DialectOp, DialectType, VariadicResults};
use trunk_ir::pass::{Pass, PassRunResult};
use trunk_ir::refs::{OpRef, RegionRef, TypeRef, ValueRef};
use trunk_ir::rewrite::{
    ConversionError, ConversionTarget, Module, OpRewritePattern, PatternApplicator,
    PatternRewriter, RewritePattern, TypeConverter,
};
use trunk_ir::types::{Attribute, Location};
use trunk_ir::walk::{WalkAction, walk_op};

use crate::effect_dispatch;

/// One entry for each step of an evidence plan.
#[derive(Clone, Copy, Debug, Default)]
struct Steps<T> {
    mask: T,
    dup: T,
    tail: T,
    with_tail: T,
    push: T,
}

/// What the steps of an evidence plan read: an evidence or a selection.
/// `T` is for the kind of the value `evidence` of a step operation.
#[derive(Clone, Copy, Debug, Default)]
struct StepKinds<T> {
    evidence: Steps<T>,
    selection: Steps<T>,
}

impl<T> StepKinds<T> {
    fn of_mut(&mut self, ctx: &IrContext, value: ValueRef) -> &mut Steps<T> {
        if ability::is_selection_shaped(ctx, ctx.value_ty(value)) {
            &mut self.selection
        } else {
            &mut self.evidence
        }
    }

    fn of(&self, ctx: &IrContext, value: ValueRef) -> &Steps<T> {
        if ability::is_selection_shaped(ctx, ctx.value_ty(value)) {
            &self.selection
        } else {
            &self.evidence
        }
    }
}

/// The evidence runtime functions the module's `effect.*` operations call.
#[derive(Clone, Copy, Debug, Default)]
pub struct EvidenceRuntime {
    lookup: Option<RuntimeFunction>,
    lookup_tr: Option<RuntimeFunction>,
    extend: Option<RuntimeFunction>,
    steps: StepKinds<Option<RuntimeFunction>>,
    base_selection: Option<RuntimeFunction>,
    empty_selection: Option<RuntimeFunction>,
    instantiate: Option<RuntimeFunction>,
    /// The position of `Some` in the `Option(Dispatch)` that `extend` takes.
    some: Option<u32>,
    /// The evidence marker the module publishes, if any.
    marker: Option<TypeRef>,
}

impl EvidenceRuntime {
    /// The module's evidence type, an array of its marker.
    fn evidence_type(&self, ctx: &mut IrContext) -> Option<TypeRef> {
        Some(adt::Array::params(self.marker?).intern(ctx).as_type_ref())
    }
}

/// Find the evidence runtime functions that the module's `effect.*`
/// operations will call.
///
/// Run once on the module before [`LowerEvidence`]. A function no operation
/// needs is not looked up, so a missing one fails only when used.
pub(crate) fn prepare_evidence_runtime(
    ctx: &IrContext,
    module: Module,
) -> Result<EvidenceRuntime, RuntimeFunctionError> {
    let needs = evidence_runtime_requirements(ctx, module);
    let find = |needed: bool, path: &'static [&'static str]| {
        needed
            .then(|| RuntimeFunction::lookup(ctx, module, path))
            .transpose()
    };
    let extend = find(needs.extend, evidence::EXTEND)?;
    let some = extend.map(|extend| {
        let option_ty = extend.signature(ctx).inputs(ctx)[3];
        let option = adt::layout_of(ctx, option_ty)
            .and_then(|layout| adt::Enum::from_type_ref(ctx, layout))
            .expect("the Option(Dispatch) layout is published");
        adt::NominalDecls::collect(ctx, module)
            .variant_position(ctx, option, "Some")
            .expect("the prelude declares Option's `Some`")
    });
    let steps = |needs: Steps<bool>, paths: Steps<&'static [&'static str]>| {
        Ok(Steps {
            mask: find(needs.mask, paths.mask)?,
            dup: find(needs.dup, paths.dup)?,
            tail: find(needs.tail, paths.tail)?,
            with_tail: find(needs.with_tail, paths.with_tail)?,
            push: find(needs.push, paths.push)?,
        })
    };
    Ok(EvidenceRuntime {
        lookup: find(needs.lookup, evidence::LOOKUP)?,
        lookup_tr: find(needs.lookup_tr, evidence::LOOKUP_TR)?,
        extend,
        steps: StepKinds {
            evidence: steps(
                needs.steps.evidence,
                Steps {
                    mask: evidence::MASK,
                    dup: evidence::DUP,
                    tail: evidence::TAIL,
                    with_tail: evidence::WITH_TAIL,
                    push: evidence::PUSH,
                },
            )?,
            selection: steps(
                needs.steps.selection,
                Steps {
                    mask: evidence::selection::MASK,
                    dup: evidence::selection::DUP,
                    tail: evidence::selection::TAIL,
                    with_tail: evidence::selection::WITH_TAIL,
                    push: evidence::selection::PUSH,
                },
            )?,
        },
        base_selection: find(needs.base_selection, evidence::selection::UNCHANGED)?,
        empty_selection: find(needs.empty_selection, evidence::selection::EMPTY)?,
        instantiate: find(needs.instantiate, evidence::selection::INSTANTIATE)?,
        some,
        marker: tribute_ir::runtime_items::runtime_type(ctx, module, evidence::MARKER),
    })
}

/// Lower evidence operations in one function body with the functions of
/// `runtime`, from [`prepare_evidence_runtime`] on the containing module.
pub(crate) fn lower_evidence_func(
    ctx: &mut IrContext,
    func_op: func::Func,
    runtime: &EvidenceRuntime,
) -> Result<(), ConversionError> {
    PatternApplicator::new(TypeConverter::new())
        .with_target(effect_abi_target())
        .add_pattern(LowerEffectExtend { runtime })
        .add_pattern(LowerEffectStackOp { runtime })
        .add_pattern(LowerEffectTailOp { runtime })
        .add_pattern(LowerEffectSelectionOp { runtime })
        .add_pattern(LowerEffectDispatchTail { runtime })
        .add_pattern(LowerEffectDispatchCps { runtime })
        .apply_partial_conversion(ctx, func_op, "evidence-effect-abi")?;
    Ok(())
}

/// Lower evidence operations in every function of the module with the
/// evidence runtime functions the module defines, then remove the ability
/// declarations, which nothing names afterwards.
pub struct LowerEvidence;

impl Pass for LowerEvidence {
    type Target = core::Module;

    fn name(&self) -> &'static str {
        "lower-evidence"
    }

    fn run(
        &mut self,
        ctx: &mut IrContext,
        target: core::Module,
        _analyses: &mut AnalysisCache,
    ) -> PassRunResult {
        let module = Module::from(target);
        let runtime = prepare_evidence_runtime(ctx, module)?;
        let mut functions = Vec::new();
        let _ = walk_op::<()>(ctx, module.op(), &mut |op| {
            if let Ok(function) = func::Func::from_op(ctx, op) {
                functions.push(function);
            }
            ControlFlow::Continue(WalkAction::Advance)
        });
        for function in functions {
            lower_evidence_func(ctx, function, &runtime)?;
        }
        ability::remove_declarations(ctx, module);
        Ok(())
    }
}

fn effect_abi_target() -> ConversionTarget {
    ConversionTarget::new()
        .legal_op("func.func")
        .recursive_legal_op("func.func")
        .illegal_op("effect.extend")
        .illegal_op("effect.mask")
        .illegal_op("effect.dup")
        .illegal_op("effect.tail")
        .illegal_op("effect.with_tail")
        .illegal_op("effect.push")
        .illegal_op("effect.base_selection")
        .illegal_op("effect.empty_selection")
        .illegal_op("effect.selection_after")
        .illegal_op("effect.instantiate")
        .illegal_op("effect.dispatch_tail")
        .illegal_op("effect.dispatch_cps")
}

/// The runtime functions the module's `effect.*` operations call.
#[derive(Default)]
struct RuntimeRequirements {
    lookup: bool,
    lookup_tr: bool,
    extend: bool,
    steps: StepKinds<bool>,
    base_selection: bool,
    empty_selection: bool,
    instantiate: bool,
}

fn evidence_runtime_requirements(ctx: &IrContext, module: Module) -> RuntimeRequirements {
    fn visit(ctx: &IrContext, region: RegionRef, needs: &mut RuntimeRequirements) {
        for &block in &ctx.region(region).blocks {
            for &op in &ctx.block(block).ops {
                needs.lookup |= effect::DispatchCps::matches(ctx, op);
                needs.lookup_tr |= effect::DispatchTail::matches(ctx, op);
                needs.extend |= effect::Extend::matches(ctx, op);
                if let Ok(mask) = effect::Mask::from_op(ctx, op) {
                    needs.steps.of_mut(ctx, mask.evidence(ctx)).mask = true;
                } else if let Ok(dup) = effect::Dup::from_op(ctx, op) {
                    needs.steps.of_mut(ctx, dup.evidence(ctx)).dup = true;
                } else if let Ok(tail) = effect::Tail::from_op(ctx, op) {
                    needs.steps.of_mut(ctx, tail.evidence(ctx)).tail = true;
                } else if let Ok(with_tail) = effect::WithTail::from_op(ctx, op) {
                    needs.steps.of_mut(ctx, with_tail.evidence(ctx)).with_tail = true;
                } else if let Ok(push) = effect::Push::from_op(ctx, op) {
                    needs.steps.of_mut(ctx, push.evidence(ctx)).push = true;
                }
                needs.base_selection |= effect::BaseSelection::matches(ctx, op);
                needs.empty_selection |= effect::EmptySelection::matches(ctx, op);
                needs.instantiate |= effect::Instantiate::matches(ctx, op);
                for nested in ctx.op_regions(op) {
                    visit(ctx, nested, needs);
                }
            }
        }
    }

    let mut needs = RuntimeRequirements::default();
    if let Some(body) = module.body(ctx) {
        visit(ctx, body, &mut needs);
    }
    needs
}

/// Call `function`, which [`prepare_evidence_runtime`] found because an
/// operation of this kind needs it, and replace `op` with the call's result.
fn replace_with_call(
    ctx: &mut IrContext,
    op: OpRef,
    function: Option<RuntimeFunction>,
    args: Vec<ValueRef>,
    rewriter: &mut PatternRewriter<'_>,
) {
    let function = function.expect("the evidence runtime was prepared for this operation");
    let location = ctx.op(op).location;
    let call = function.call(ctx, location, args);
    rewriter.insert_op(call.op_ref());
    rewriter.erase_op(vec![call.result(ctx)]);
}

/// `tr_dispatch_fn` as the `Some` of the runtime's `Option(Dispatch)`
/// parameter `option_ty`, whose `Some` is at position `some`.
fn some_dispatch(
    ctx: &mut IrContext,
    location: Location,
    tr_dispatch_fn: ValueRef,
    (option_ty, some): (TypeRef, u32),
    rewriter: &mut PatternRewriter<'_>,
) -> ValueRef {
    let closure_ty = crate::closure_lower::closure_struct_type_ref(ctx);
    let dispatch = if ctx.value_ty(tr_dispatch_fn) == closure_ty {
        tr_dispatch_fn
    } else {
        let cast = core::UnrealizedConversionCast::operands(tr_dispatch_fn)
            .results(closure_ty)
            .build(ctx, location);
        rewriter.insert_op(cast.op_ref());
        cast.result(ctx)
    };
    // The parameter is a reference to the published `Option` instance.
    let some = adt::VariantNew::operands([dispatch])
        .tag(u64::from(some))
        .results(option_ty)
        .build(ctx, location);
    rewriter.insert_op(some.op_ref());
    some.result(ctx)
}

/// `effect.extend` → `std::runtime::evidence::extend`.
struct LowerEffectExtend<'a> {
    runtime: &'a EvidenceRuntime,
}

impl OpRewritePattern for LowerEffectExtend<'_> {
    type Op = effect::Extend;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        extend_op: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = extend_op.op_ref();
        let function = self
            .runtime
            .extend
            .expect("the evidence runtime was prepared for effect.extend");
        let loc = ctx.op(op).location;
        let ability_id = {
            let ability = extend_op.ability(ctx).clone();
            effect_dispatch::insert_ability_id(ctx, loc, &ability, rewriter)
        };
        let option_ty = function.signature(ctx).inputs(ctx)[3];
        let some = self
            .runtime
            .some
            .expect("the evidence runtime was prepared for effect.extend");
        let tr_dispatch = some_dispatch(
            ctx,
            loc,
            extend_op.tr_dispatch_fn(ctx),
            (option_ty, some),
            rewriter,
        );
        let args = vec![
            extend_op.evidence(ctx),
            ability_id,
            extend_op.prompt_tag(ctx),
            tr_dispatch,
            extend_op.outer(ctx),
        ];
        replace_with_call(ctx, op, Some(function), args, rewriter);
        Some(())
    }
}

/// `effect.mask` / `effect.dup` → the runtime function of the same name.
struct LowerEffectStackOp<'a> {
    runtime: &'a EvidenceRuntime,
}

impl RewritePattern for LowerEffectStackOp<'_> {
    fn roots(&self) -> Option<&[OpName]> {
        Some(&[effect::Mask::NAME, effect::Dup::NAME])
    }

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        op: OpRef,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let runtime = self.runtime;
        let (function, ability, evidence) = if let Ok(mask) = effect::Mask::from_op(ctx, op) {
            let evidence = mask.evidence(ctx);
            let steps = runtime.steps.of(ctx, evidence);
            (steps.mask, mask.ability(ctx).clone(), evidence)
        } else if let Ok(dup) = effect::Dup::from_op(ctx, op) {
            let evidence = dup.evidence(ctx);
            let steps = runtime.steps.of(ctx, evidence);
            (steps.dup, dup.ability(ctx).clone(), evidence)
        } else {
            return None;
        };
        let loc = ctx.op(op).location;
        let ability_id = effect_dispatch::insert_ability_id(ctx, loc, &ability, rewriter);
        replace_with_call(ctx, op, function, vec![evidence, ability_id], rewriter);
        Some(())
    }
}

/// `effect.tail` / `effect.with_tail` / `effect.push` → the runtime
/// function of the same name.
struct LowerEffectTailOp<'a> {
    runtime: &'a EvidenceRuntime,
}

impl RewritePattern for LowerEffectTailOp<'_> {
    fn roots(&self) -> Option<&[OpName]> {
        Some(&[
            effect::Tail::NAME,
            effect::WithTail::NAME,
            effect::Push::NAME,
        ])
    }

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        op: OpRef,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let runtime = self.runtime;
        let loc = ctx.op(op).location;
        let i32_ty = effect_dispatch::i32_type(ctx);
        let mut slot = |ctx: &mut IrContext, index: u32| {
            let slot = trunk_ir::dialect::arith::Constant::operands()
                .value(Attribute::Int(i128::from(ability::tail_slot_id(index))))
                .results(i32_ty)
                .build(ctx, loc);
            rewriter.insert_op(slot.op_ref());
            slot.result(ctx)
        };
        let (function, args) = if let Ok(tail) = effect::Tail::from_op(ctx, op) {
            let slot = slot(ctx, tail.index(ctx));
            let evidence = tail.evidence(ctx);
            (runtime.steps.of(ctx, evidence).tail, vec![evidence, slot])
        } else if let Ok(with_tail) = effect::WithTail::from_op(ctx, op) {
            let slot = slot(ctx, with_tail.index(ctx));
            let evidence = with_tail.evidence(ctx);
            (
                runtime.steps.of(ctx, evidence).with_tail,
                vec![evidence, slot, with_tail.tail(ctx)],
            )
        } else if let Ok(push) = effect::Push::from_op(ctx, op) {
            let ability_id = {
                let ability = push.ability(ctx).clone();
                effect_dispatch::insert_ability_id(ctx, loc, &ability, rewriter)
            };
            let evidence = push.evidence(ctx);
            (
                runtime.steps.of(ctx, evidence).push,
                vec![evidence, push.source(ctx), ability_id],
            )
        } else {
            return None;
        };
        replace_with_call(ctx, op, function, args, rewriter);
        Some(())
    }
}

/// `effect.base_selection` / `effect.empty_selection` /
/// `effect.instantiate` → `unchanged`, `empty`, and `instantiate` of
/// `std::runtime::evidence::Selection`.
struct LowerEffectSelectionOp<'a> {
    runtime: &'a EvidenceRuntime,
}

impl RewritePattern for LowerEffectSelectionOp<'_> {
    fn roots(&self) -> Option<&[OpName]> {
        Some(&[
            effect::BaseSelection::NAME,
            effect::EmptySelection::NAME,
            effect::Instantiate::NAME,
        ])
    }

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        op: OpRef,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let runtime = self.runtime;
        let (function, args) = if effect::BaseSelection::matches(ctx, op) {
            (runtime.base_selection, vec![])
        } else if effect::EmptySelection::matches(ctx, op) {
            (runtime.empty_selection, vec![])
        } else if let Ok(instantiate) = effect::Instantiate::from_op(ctx, op) {
            (
                runtime.instantiate,
                vec![instantiate.selection(ctx), instantiate.evidence(ctx)],
            )
        } else {
            return None;
        };
        replace_with_call(ctx, op, function, args, rewriter);
        Some(())
    }
}

/// `effect.dispatch_tail` → `std::runtime::evidence::lookup_tr` + indirect
/// call.
struct LowerEffectDispatchTail<'a> {
    runtime: &'a EvidenceRuntime,
}

impl OpRewritePattern for LowerEffectDispatchTail<'_> {
    type Op = effect::DispatchTail;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        dispatch_op: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = dispatch_op.op_ref();
        let evidence_ty = rewriter.require(
            self.runtime.evidence_type(ctx),
            "the module publishes no evidence marker",
        )?;
        rewriter.ensure(
            effect_dispatch::is_valid_tail_dispatch(ctx, evidence_ty, op),
            "invalid tail dispatch",
        )?;

        let loc = ctx.op(op).location;
        let ability_id = {
            let ability = dispatch_op.ability(ctx).clone();
            effect_dispatch::insert_ability_id(ctx, loc, &ability, rewriter)
        };
        let lookup_tr = self
            .runtime
            .lookup_tr
            .expect("the evidence runtime was prepared for effect.dispatch_tail");
        let dispatch_closure = lookup_tr.call(ctx, loc, [dispatch_op.evidence(ctx), ability_id]);
        rewriter.insert_op(dispatch_closure.op_ref());
        effect_dispatch::lower_tail_dispatch(ctx, op, dispatch_closure.result(ctx), rewriter);
        Some(())
    }
}

/// `effect.dispatch_cps` → `std::runtime::evidence::lookup` + proper-tail
/// transfer.
struct LowerEffectDispatchCps<'a> {
    runtime: &'a EvidenceRuntime,
}

impl OpRewritePattern for LowerEffectDispatchCps<'_> {
    type Op = effect::DispatchCps;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        dispatch_op: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = dispatch_op.op_ref();
        let evidence_ty = rewriter.require(
            self.runtime.evidence_type(ctx),
            "the module publishes no evidence marker",
        )?;
        rewriter.ensure(
            effect_dispatch::is_valid_cps_dispatch(ctx, evidence_ty, op),
            "invalid CPS dispatch",
        )?;

        let loc = ctx.op(op).location;
        let ability_id = {
            let ability = dispatch_op.ability(ctx).clone();
            effect_dispatch::insert_ability_id(ctx, loc, &ability, rewriter)
        };
        let lookup = self
            .runtime
            .lookup
            .expect("the evidence runtime was prepared for effect.dispatch_cps");
        let prompt = lookup.call(ctx, loc, [dispatch_op.evidence(ctx), ability_id]);
        rewriter.insert_op(prompt.op_ref());
        effect_dispatch::lower_cps_dispatch(ctx, op, ability_id, prompt.result(ctx), rewriter);
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::parse_with_evidence_marker;
    use trunk_ir::SymbolPath;

    /// The evidence type and stand-ins for the runtime functions.
    const RUNTIME: &str = r#"  !Evidence = adt.array<adt.struct<"std::runtime::evidence::Marker">>
  !Closure = adt.struct<(tribute_rt.convention_table_ref), {layout = "closure"}>
  !"std::Option$std::runtime::Dispatch" = adt.enum<"std::Option$std::runtime::Dispatch", [(), (!Closure)]>
  !OptionRef = adt.enum<"std::Option$std::runtime::Dispatch">
  adt.enum_decl "std::Option$std::runtime::Dispatch" !"std::Option$std::runtime::Dispatch" ["None", "Some"]
  func.func @"std::runtime::evidence::lookup"(%ev: !Evidence, %id: core.i32) -> core.i32 {
    func.return %id
  }
  func.func @"std::runtime::evidence::lookup_tr"(%ev: !Evidence, %id: core.i32) -> !Closure {
    func.unreachable
  }
  func.func @"std::runtime::evidence::extend"(%ev: !Evidence, %id: core.i32, %prompt: core.i32, %tr: !OptionRef, %outer: !Evidence) -> !Evidence {
    func.return %ev
  }
  func.func @"std::runtime::evidence::mask"(%ev: !Evidence, %id: core.i32) -> !Evidence {
    func.return %ev
  }
  func.func @"std::runtime::evidence::dup"(%ev: !Evidence, %id: core.i32) -> !Evidence {
    func.return %ev
  }"#;

    fn module_text(body: &str) -> String {
        format!("core.module @test {{\n{RUNTIME}\n{body}\n}}")
    }

    fn lower(ctx: &mut IrContext, module: Module) -> Result<(), ConversionError> {
        let runtime = prepare_evidence_runtime(ctx, module).expect("evidence runtime");
        for op in module.ops_snapshot(ctx) {
            if let Ok(function) = func::Func::from_op(ctx, op)
                && !function.sym_name(ctx).starts_with("std::runtime::")
            {
                lower_evidence_func(ctx, function, &runtime)?;
            }
        }
        Ok(())
    }

    fn lower_text(body: &str) -> String {
        let mut ctx = IrContext::new();
        let module = parse_with_evidence_marker(&mut ctx, &module_text(body));
        lower(&mut ctx, module).expect("evidence lowering");
        module.op().display(&ctx).to_string()
    }

    fn calls(ctx: &IrContext, module: Module) -> Vec<(SymbolPath, usize)> {
        let mut calls = Vec::new();
        let _ = trunk_ir::walk::walk_op::<()>(ctx, module.op(), &mut |op| {
            if let Ok(call) = func::Call::from_op(ctx, op) {
                calls.push((call.callee(ctx).clone(), ctx.op_operands(op).len()));
            }
            std::ops::ControlFlow::Continue(trunk_ir::walk::WalkAction::Advance)
        });
        calls
    }

    fn assert_shared_dialect_only(printed: &str) {
        assert!(!printed.contains("effect."), "{printed}");
        assert!(!printed.contains("tribute.calling_convention"), "{printed}");
    }

    const TAIL: &str = r#"  func.func @tail(%ev: !Evidence, %payload: tribute_rt.anyref) -> tribute_rt.anyref {
    %result = effect.dispatch_tail @Console @read(%payload) [%ev] : tribute_rt.anyref
    func.return %result
  }"#;

    const CPS: &str = r#"  func.func @cps(%ev: !Evidence, %dispatch: !Closure, %resume: !Closure, %payload: tribute_rt.anyref) {
    effect.dispatch_cps @State @get(%payload) [%ev, %dispatch, %resume] -> core.i32
  }"#;

    const EXTEND: &str = r#"  func.func @install(%ev: !Evidence, %prompt: core.i32, %tr: !Closure) -> !Evidence {
    %extended = effect.extend @State %ev, %prompt, %tr, %ev : !Evidence
    func.return %extended
  }"#;

    const SELECT: &str = r#"  func.func @select(%ev: !Evidence) -> !Evidence {
    %masked = effect.mask @State %ev : !Evidence
    %dup = effect.dup @State %masked : !Evidence
    func.return %dup
  }"#;

    fn runtime_callee(name: &str) -> SymbolPath {
        SymbolPath::new([format!("std::runtime::evidence::{name}").as_str()])
    }

    #[test]
    fn mask_and_dup_call_the_runtime_with_the_ability_id() {
        let mut ctx = IrContext::new();
        let module = parse_with_evidence_marker(&mut ctx, &module_text(SELECT));
        lower(&mut ctx, module).unwrap();
        let printed = module.op().display(&ctx).to_string();

        assert_shared_dialect_only(&printed);
        assert_eq!(
            calls(&ctx, module),
            [(runtime_callee("mask"), 2), (runtime_callee("dup"), 2)],
            "{printed}"
        );
    }

    /// Stand-ins for the runtime's selection functions, with `!Selection`
    /// for the selection type.
    const SELECTION_RUNTIME: &str = r#"  func.func @"std::runtime::evidence::Selection::unchanged"() -> !Selection {
    func.unreachable
  }
  func.func @"std::runtime::evidence::Selection::empty"() -> !Selection {
    func.unreachable
  }
  func.func @"std::runtime::evidence::Selection::mask"(%sel: !Selection, %id: core.i32) -> !Selection {
    func.return %sel
  }
  func.func @"std::runtime::evidence::Selection::tail"(%sel: !Selection, %slot: core.i32) -> !Selection {
    func.return %sel
  }
  func.func @"std::runtime::evidence::Selection::with_tail"(%sel: !Selection, %slot: core.i32, %tail: !Selection) -> !Selection {
    func.return %sel
  }
  func.func @"std::runtime::evidence::Selection::push"(%sel: !Selection, %source: !Selection, %id: core.i32) -> !Selection {
    func.return %sel
  }
  func.func @"std::runtime::evidence::Selection::instantiate"(%sel: !Selection, %ev: !Evidence) -> !Evidence {
    func.return %ev
  }
  func.func @select(%ev: !Evidence) -> !Evidence {
    %base = effect.base_selection : !Selection
    %tail = effect.tail %base {index = 1} : !Selection
    %pushed = effect.push @State %tail, %base : !Selection
    %empty = effect.empty_selection : !Selection
    %masked = effect.mask @State %empty : !Selection
    %attached = effect.with_tail %pushed, %masked {index = 0} : !Selection
    %selected = effect.instantiate %attached, %ev : !Evidence
    %own = effect.mask @State %selected : !Evidence
    func.return %own
  }"#;

    #[test]
    fn steps_on_a_selection_call_the_selection_runtime() {
        let mut ctx = IrContext::new();
        let body = SELECTION_RUNTIME.replace(
            "!Selection",
            r#"adt.struct<"std::runtime::evidence::Selection">"#,
        );
        let module = parse_with_evidence_marker(&mut ctx, &module_text(&body));
        lower(&mut ctx, module).unwrap();
        let printed = module.op().display(&ctx).to_string();

        assert_shared_dialect_only(&printed);
        let selection = |name: &str| runtime_callee(&format!("Selection::{name}"));
        assert_eq!(
            calls(&ctx, module),
            [
                (selection("unchanged"), 0),
                (selection("tail"), 2),
                (selection("push"), 3),
                (selection("empty"), 0),
                (selection("mask"), 2),
                (selection("with_tail"), 3),
                (selection("instantiate"), 2),
                (runtime_callee("mask"), 2),
            ],
            "{printed}"
        );
    }

    #[test]
    fn tail_dispatch_calls_the_selected_closure_indirectly() {
        let mut ctx = IrContext::new();
        let module = parse_with_evidence_marker(&mut ctx, &module_text(TAIL));
        lower(&mut ctx, module).unwrap();
        let printed = module.op().display(&ctx).to_string();

        assert_shared_dialect_only(&printed);
        assert_eq!(
            calls(&ctx, module),
            [(runtime_callee("lookup_tr"), 2)],
            "{printed}"
        );
        assert!(printed.contains("func.call_indirect"), "{printed}");
    }

    #[test]
    fn cps_dispatch_transfers_through_a_tail_signature() {
        let printed = lower_text(CPS);

        assert_shared_dialect_only(&printed);
        assert!(
            printed.contains(r#"func.call @"std::runtime::evidence::lookup"("#),
            "{printed}"
        );
        assert!(printed.contains("func.tail_call_indirect"), "{printed}");
        assert!(printed.contains("call_conv = \"tail\""), "{printed}");
    }

    #[test]
    fn extend_passes_the_dispatch_closure_as_some() {
        let mut ctx = IrContext::new();
        let module = parse_with_evidence_marker(&mut ctx, &module_text(EXTEND));
        lower(&mut ctx, module).unwrap();
        let printed = module.op().display(&ctx).to_string();

        assert_shared_dialect_only(&printed);
        assert_eq!(
            calls(&ctx, module),
            [(runtime_callee("extend"), 5)],
            "{printed}"
        );
        assert!(printed.contains("adt.variant_new 1(%2) :"), "{printed}");
    }

    #[test]
    fn a_missing_runtime_function_fails_only_when_needed() {
        let mut ctx = IrContext::new();
        let module = parse_with_evidence_marker(
            &mut ctx,
            &module_text(
                r#"  func.func @tail_slot(%ev: !Evidence) -> !Evidence {
    %tail = effect.tail %ev {index = 0} : !Evidence
    func.return %tail
  }"#,
            ),
        );
        let error = prepare_evidence_runtime(&ctx, module).expect_err("tail is missing");
        assert_eq!(error.path, "std::runtime::evidence::tail");

        let mut ctx = IrContext::new();
        let module = parse_with_evidence_marker(&mut ctx, &module_text(SELECT));
        assert!(prepare_evidence_runtime(&ctx, module).is_ok());
    }
}
