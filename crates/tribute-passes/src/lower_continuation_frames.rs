//! Expansion of the abstract continuation frame surface that
//! `tribute_control_to_cps` emits.
//!
//! `ability.frame<R>` becomes the nominal frame reference of `R`, and
//! `ability.suffix_frame` and `ability.exit` expand into the done adapter,
//! dispatch adapter factory, and frame struct, or the transfer to the frame's
//! `Done<R>`. `ability.selected_frame` expands into the frame of a selection
//! layer and the factory of its dispatcher. `ability.handle` expands into the handle layer's factories and
//! its `ability.handle_dispatch` delimiter, and `ability.perform` and
//! `ability.abort` into `effect.dispatch_cps` through the frame's dispatcher.

use std::ops::ControlFlow;

use rustc_hash::FxHashMap as HashMap;
use rustc_hash::FxHashSet as HashSet;
use tribute_ir::calling_convention::{cps_dispatch_type, cps_done_type};
use tribute_ir::continuation_frame::{self, SelectedLayer};
use tribute_ir::dialect::{ability, effect, tribute_rt};
use trunk_ir::Symbol;
use trunk_ir::analysis::AnalysisCache;
use trunk_ir::context::IrContext;
use trunk_ir::dialect::core;
use trunk_ir::ops::{DialectOp, DialectType};
use trunk_ir::pass::{Pass, PassRunResult};
use trunk_ir::refs::{BlockRef, TypeRef};
use trunk_ir::rewrite::{
    Module, OpRewritePattern, PatternApplicator, PatternRewriter, TypeConverter,
};
use trunk_ir::types::TypeDataBuilder;
use trunk_ir::walk::{WalkAction, walk_op};

use crate::closure_lower::{TypeSubstitution, substitute_module_types_keeping_casts};
use crate::tribute_control_to_cps::TributeControlToCpsError;

mod handle_layer;
mod perform;
mod selection_layer;
mod suffix_layer;

use handle_layer::{ExpandHandles, number_handles};
use perform::ExpandDispatches;
use selection_layer::{ExpandSelectedFrames, build_selection_layers};
use suffix_layer::{ExpandExits, ExpandSuffixFrames, SuffixExpansion, build_dispatch_adapters};

/// Pass-manager wrapper of [`lower_continuation_frames`].
pub struct LowerContinuationFrames;

impl Pass for LowerContinuationFrames {
    type Target = core::Module;

    fn name(&self) -> &'static str {
        "lower-continuation-frames"
    }

    fn run(
        &mut self,
        ctx: &mut IrContext,
        target: core::Module,
        _analyses: &mut AnalysisCache,
    ) -> PassRunResult {
        lower_continuation_frames(ctx, target.into()).map_err(|error| Box::new(error) as _)
    }
}

/// Replace the abstract frame surface of `module` with nominal frame layouts
/// and the operations that build and read them.
pub fn lower_continuation_frames(
    ctx: &mut IrContext,
    module: Module,
) -> Result<(), TributeControlToCpsError> {
    let location = ctx.op(module.op()).location;
    let module_block = module
        .body(ctx)
        .and_then(|body| ctx.region(body).blocks.first().copied())
        .ok_or_else(|| TributeControlToCpsError::post_at(location, "module has no body block"))?;

    let has_frames = !frame_answers(ctx, module).is_empty();
    let runtime = has_frames.then(|| FrameRuntime::of(ctx, module));
    let layouts = runtime
        .map(|runtime| frame_layouts(ctx, module, runtime))
        .unwrap_or_default();
    let replacements: HashMap<_, _> = layouts
        .iter()
        .map(|(frame, types)| (*frame, types.reference))
        .collect();
    substitute_module_types_keeping_casts(ctx, module, "frame", |_, ty| {
        replacements.get(&ty).copied()
    });

    let frames = FrameLayouts(
        layouts
            .into_iter()
            .map(|(_, types)| (types.answer, types))
            .collect(),
    );
    let adapters = build_dispatch_adapters(ctx, module, module_block, &frames)?;
    let layers = build_selection_layers(ctx, module, module_block, &frames)?;
    let suffix_expansion = SuffixExpansion {
        frames: frames.clone(),
        adapters,
    };
    PatternApplicator::new(TypeConverter::new())
        .add_pattern(ExpandSuffixFrames(&suffix_expansion))
        .add_pattern(ExpandSelectedFrames {
            frames: &suffix_expansion.frames,
            layers: &layers,
        })
        .add_pattern(ExpandExits(&suffix_expansion))
        .add_pattern(ExpandHandles {
            frames: frames.clone(),
            handles: number_handles(ctx, module),
        })
        .add_pattern(ExpandDispatches { frames })
        .add_pattern(LowerDelimits)
        .apply_partial(ctx, module);
    reject_abstract_frames(ctx, module)
}

/// Lower `ability.delimit` to `effect.delimit`. The body closure's frame is
/// already a layout; building the delimiter is the target ABI boundary's.
struct LowerDelimits;

impl OpRewritePattern for LowerDelimits {
    type Op = ability::Delimit;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        delimit: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = delimit.op_ref();
        let lowered = effect::Delimit::operands(delimit.body(ctx), delimit.evidence(ctx))
            .build(ctx, ctx.op(op).location);
        rewriter.replace_op(lowered.op_ref());
        Some(())
    }
}

/// The frame layouts of the module by answer type. The expansions read them
/// and leave an operation they cannot expand for [`reject_abstract_frames`]
/// to report.
#[derive(Clone)]
struct FrameLayouts(HashMap<TypeRef, FrameTypes>);

impl FrameLayouts {
    fn of(&self, ctx: &IrContext, frame: TypeRef) -> Option<FrameTypes> {
        let answer = continuation_frame::result_type(ctx, frame)?;
        self.0.get(&answer).copied()
    }
}

/// Hand the operations built into `block` to the rewriter, to be inserted
/// where the replaced operation was.
fn detach_into(ctx: &mut IrContext, block: BlockRef, rewriter: &mut PatternRewriter<'_>) {
    for built in ctx.block(block).ops.clone() {
        ctx.remove_op_from_block(block, built);
        rewriter.insert_op(built);
    }
}

/// The types of the layout of one `ability.frame<R>`.
#[derive(Clone, Copy)]
struct FrameTypes {
    /// The answer type `R` after the frames it mentions became references.
    answer: TypeRef,
    reference: TypeRef,
    layout: TypeRef,
    done: TypeRef,
    dispatch: TypeRef,
    /// The `Selected<R>` of the frame's `selected` field.
    selected: SelectedLayer,
    /// The module's evidence type, which the dispatch takes first.
    evidence: TypeRef,
}

/// The runtime types every frame layout of a module is built over.
#[derive(Clone, Copy)]
pub(crate) struct FrameRuntime {
    pub(crate) evidence: TypeRef,
    /// The selection type, which only a module that lays out a frame has
    /// to publish.
    selection: Option<TypeRef>,
}

impl FrameRuntime {
    /// The evidence and selection types `module` publishes.
    pub(crate) fn of(ctx: &mut IrContext, module: Module) -> Self {
        Self {
            evidence: ability::evidence_type(ctx, module),
            selection: tribute_ir::runtime_items::runtime_type(
                ctx,
                module,
                tribute_ir::runtime_items::evidence::SELECTION,
            ),
        }
    }
}

/// Bind the layout of the frame `reference` of `answer`, numbered `index`
/// among the module's frame layouts, and register it under `name`.
fn bind_frame_layout(
    ctx: &mut IrContext,
    runtime: FrameRuntime,
    (name, index): (&str, usize),
    (reference, answer): (TypeRef, TypeRef),
) -> FrameTypes {
    let anyref = tribute_rt::Anyref::params().intern(ctx).as_type_ref();
    let i32_type = TypeDataBuilder::new("core.i32").intern(ctx);
    let done = cps_done_type(ctx, answer);
    let dispatch = cps_dispatch_type(ctx, runtime.evidence, reference, anyref, i32_type);
    let selected = SelectedLayer::new(
        ctx,
        format!("{}{index}", continuation_frame::SELECTED_NAME_PREFIX),
        runtime
            .selection
            .expect("the root module publishes the evidence selection in tribute.types"),
        dispatch,
    );
    let name_ref = ctx.intern_str(name);
    let layout =
        continuation_frame::layout_type(ctx, name_ref, answer, done, dispatch, selected.field);
    ctx.register_type_alias(Symbol::new(name), layout);
    FrameTypes {
        answer,
        reference,
        layout,
        done,
        dispatch,
        selected,
        evidence: runtime.evidence,
    }
}

/// Choose and register the layout of each `ability.frame<R>` of the module,
/// keyed by that abstract type. Layouts are numbered in the order a walk of
/// the module first meets their frames.
///
/// A layout holds the answer type after its own frames are converted, so an
/// answer that mentions frames resolves them first.
fn frame_layouts(
    ctx: &mut IrContext,
    module: Module,
    runtime: FrameRuntime,
) -> Vec<(TypeRef, FrameTypes)> {
    let answers = frame_answers(ctx, module);
    let names: HashMap<TypeRef, String> = answers
        .iter()
        .enumerate()
        .map(|(index, answer)| {
            let name = format!("{}{index}", continuation_frame::NAME_PREFIX);
            (*answer, name)
        })
        .collect();
    let mut resolved = HashMap::default();
    let mut layouts = Vec::with_capacity(answers.len());
    for (index, source_answer) in answers.into_iter().enumerate() {
        let reference = resolve_frame(ctx, source_answer, &names, &mut resolved)
            .expect("every collected answer has a name");
        let answer = continuation_frame::result_type(ctx, reference)
            .expect("a frame reference records its answer");
        let name = &names[&source_answer];
        let types = bind_frame_layout(ctx, runtime, (name, index), (reference, answer));
        layouts.push((
            ability::Frame::params(source_answer)
                .intern(ctx)
                .as_type_ref(),
            types,
        ));
    }
    layouts
}

/// The frame reference of `answer`, an answer whose own frames are already
/// references: the layout frame expansion registered for it, or one
/// registered now in the same numbering, over the types of `runtime`. A
/// pass after frame expansion that makes a `Cps` entry signature takes its
/// frame from here.
pub(crate) fn frame_reference(
    ctx: &mut IrContext,
    runtime: FrameRuntime,
    answer: TypeRef,
) -> TypeRef {
    let mut registered = 0;
    for (name, layout) in ctx.type_aliases().to_vec() {
        let name = name.to_string();
        if !name.starts_with(continuation_frame::NAME_PREFIX) {
            continue;
        }
        registered += 1;
        if continuation_frame::result_type(ctx, layout) == Some(answer) {
            return continuation_frame::ref_type(ctx, name, answer);
        }
    }
    let name = format!("{}{registered}", continuation_frame::NAME_PREFIX);
    let reference = continuation_frame::ref_type(ctx, name.clone(), answer);
    bind_frame_layout(ctx, runtime, (&name, registered), (reference, answer));
    reference
}

fn resolve_frame(
    ctx: &mut IrContext,
    answer: TypeRef,
    names: &HashMap<TypeRef, String>,
    resolved: &mut HashMap<TypeRef, TypeRef>,
) -> Option<TypeRef> {
    if let Some(&reference) = resolved.get(&answer) {
        return Some(reference);
    }
    let name = names.get(&answer)?;
    let converted = TypeSubstitution::new(ctx, |ctx, ty| {
        let inner = ability::Frame::from_type_ref(ctx, ty)?.result(ctx);
        resolve_frame(ctx, inner, names, &mut *resolved)
    })
    .convert_type(answer);
    let reference = continuation_frame::ref_type(ctx, name.clone(), converted);
    resolved.insert(answer, reference);
    Some(reference)
}

/// The answer types of the module's `ability.frame<R>` types, in the order a
/// walk of the module first meets them: each operation's results, attributes,
/// and block arguments, then the type aliases.
fn frame_answers(ctx: &IrContext, module: Module) -> Vec<TypeRef> {
    let mut seen = HashSet::default();
    let mut answers = Vec::new();
    for_each_module_type(ctx, module, &mut |ty| {
        collect_frame_answers(ctx, ty, &mut seen, &mut answers);
    });
    answers
}

fn collect_frame_answers(
    ctx: &IrContext,
    ty: TypeRef,
    seen: &mut HashSet<TypeRef>,
    answers: &mut Vec<TypeRef>,
) {
    if !seen.insert(ty) {
        return;
    }
    if let Some(frame) = ability::Frame::from_type_ref(ctx, ty) {
        answers.push(frame.result(ctx));
    }
    let data = ctx.get_type(ty);
    // A nominal layout's fields are in its body.
    for param in data.params.iter().copied().chain(ctx.type_body(ty)) {
        collect_frame_answers(ctx, param, seen, answers);
    }
    for (_, value) in data.attrs.iter() {
        value.visit_types(&mut |inner| collect_frame_answers(ctx, inner, seen, answers));
    }
}

/// Visit every type on a surface the type substitution rewrites: operation
/// results and attributes, block arguments with their attributes, and type
/// aliases.
fn for_each_module_type(ctx: &IrContext, module: Module, visit: &mut impl FnMut(TypeRef)) {
    let _ = walk_op::<()>(ctx, module.op(), &mut |op| {
        for ty in ctx.op_result_types(op) {
            visit(*ty);
        }
        for (_, value) in ctx.op(op).attributes.iter() {
            value.visit_types(visit);
        }
        for region in ctx.op_regions(op) {
            for block in ctx.region(region).blocks.iter() {
                for arg in &ctx.block(*block).args {
                    visit(arg.ty);
                    for (_, value) in arg.attrs.iter() {
                        value.visit_types(visit);
                    }
                }
            }
        }
        ControlFlow::Continue(WalkAction::Advance)
    });
    for (_, ty) in ctx.type_aliases() {
        visit(*ty);
    }
}

fn type_mentions_frame(ctx: &IrContext, ty: TypeRef, seen: &mut HashSet<TypeRef>) -> bool {
    if !seen.insert(ty) {
        return false;
    }
    if ability::Frame::matches(ctx, ty) {
        return true;
    }
    let data = ctx.get_type(ty);
    // A nominal layout's fields are in its body.
    let mut mentioned = data
        .params
        .iter()
        .copied()
        .chain(ctx.type_body(ty))
        .any(|param| type_mentions_frame(ctx, param, seen));
    for (_, value) in data.attrs.iter() {
        value.visit_types(&mut |inner| {
            mentioned = mentioned || type_mentions_frame(ctx, inner, seen);
        });
    }
    mentioned
}

/// Fail if an abstract frame operation or type survived the expansion, on any
/// surface the type substitution rewrites: aliases, operation attributes and
/// results, and block arguments with their attributes.
fn reject_abstract_frames(ctx: &IrContext, module: Module) -> Result<(), TributeControlToCpsError> {
    let mut seen = HashSet::default();
    let mut mentions_frame = |ctx: &IrContext, ty: TypeRef| type_mentions_frame(ctx, ty, &mut seen);
    let survived = |location| {
        TributeControlToCpsError::post_at(
            location,
            "an abstract continuation frame survived lower_continuation_frames",
        )
    };
    if ctx
        .type_aliases()
        .iter()
        .any(|(_, ty)| mentions_frame(ctx, *ty))
    {
        return Err(survived(ctx.op(module.op()).location));
    }
    let mut failure = None;
    let _ = walk_op::<()>(ctx, module.op(), &mut |op| {
        let mut mentions = ctx
            .op_result_types(op)
            .iter()
            .any(|ty| mentions_frame(ctx, *ty));
        for (_, value) in ctx.op(op).attributes.iter() {
            value.visit_types(&mut |ty| mentions = mentions || mentions_frame(ctx, ty));
        }
        for region in ctx.op_regions(op) {
            for block in ctx.region(region).blocks.iter() {
                for arg in &ctx.block(*block).args {
                    mentions = mentions || mentions_frame(ctx, arg.ty);
                    for (_, value) in arg.attrs.iter() {
                        value.visit_types(&mut |ty| mentions = mentions || mentions_frame(ctx, ty));
                    }
                }
            }
        }
        let operation = ability::SuffixFrame::matches(ctx, op)
            || ability::SelectedFrame::matches(ctx, op)
            || ability::Exit::matches(ctx, op)
            || ability::Handle::matches(ctx, op)
            || ability::Perform::matches(ctx, op)
            || ability::Delimit::matches(ctx, op)
            || ability::Abort::matches(ctx, op);
        if (operation || mentions) && failure.is_none() {
            failure = Some(survived(ctx.op(op).location));
        }
        ControlFlow::Continue(WalkAction::Advance)
    });
    failure.map_or(Ok(()), Err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::parse_with_evidence_marker;
    use tribute_ir::dialect::effect;
    use trunk_ir::dialect::func;
    use trunk_ir::types::Attribute;

    const MODULE: &str = "core.module @m {
  func.func @f(%x: core.i32) -> core.i32 { func.return %x }
}";

    fn parse(text: &str) -> (IrContext, Module) {
        let mut ctx = IrContext::new();
        let module = parse_with_evidence_marker(&mut ctx, text);
        (ctx, module)
    }

    fn frame_of_answer(ctx: &mut IrContext, answer: &'static str) -> TypeRef {
        let answer = TypeDataBuilder::new(answer).intern(ctx);
        ability::Frame::params(answer).intern(ctx).as_type_ref()
    }

    fn layout_names(ctx: &IrContext) -> Vec<String> {
        ctx.type_aliases()
            .iter()
            .map(|(name, _)| name.to_string())
            .filter(|name| name.starts_with(continuation_frame::NAME_PREFIX))
            .collect()
    }

    #[test]
    fn a_module_without_frames_lowers() {
        let (mut ctx, module) = parse(MODULE);
        assert!(lower_continuation_frames(&mut ctx, module).is_ok());
        assert!(layout_names(&ctx).is_empty());
    }

    #[test]
    fn a_frame_in_a_type_alias_gets_a_layout() {
        let (mut ctx, module) = parse(MODULE);
        let frame = frame_of_answer(&mut ctx, "core.i32");
        ctx.register_type_alias("orphan".into(), frame);
        lower_continuation_frames(&mut ctx, module).unwrap();
        let orphan = ctx.type_alias_by_text("orphan").unwrap();
        assert!(continuation_frame::result_type(&ctx, orphan).is_some());
        assert_eq!(layout_names(&ctx).len(), 1);
    }

    #[test]
    fn a_frame_in_a_block_argument_attribute_gets_a_layout() {
        let (mut ctx, module) = parse(MODULE);
        let frame = frame_of_answer(&mut ctx, "core.i32");
        let function = module.ops(&ctx)[0];
        let body = ctx.op_region(function, 0).expect("function body");
        let block = ctx.region(body).blocks[0];
        ctx.block_arg_attrs_mut(block, 0)
            .insert("frame", Attribute::Type(frame));
        lower_continuation_frames(&mut ctx, module).unwrap();
        let converted = ctx.block(block).args[0]
            .attrs
            .view(&ctx)
            .get_type("frame")
            .unwrap();
        assert!(continuation_frame::result_type(&ctx, converted).is_some());
    }

    #[test]
    fn layouts_are_numbered_in_module_walk_order() {
        // A `TypeRef` is an interner index, which changes with the types
        // interned before the pass and must not decide the numbering.
        let answers = |unrelated_types: usize, first: &'static str, second: &'static str| {
            let mut ctx = IrContext::new();
            for index in 0..unrelated_types {
                let name = ctx.string_attr(&format!("unrelated{index}"));
                TypeDataBuilder::new("test.unrelated")
                    .attr("name", name)
                    .intern(&mut ctx);
            }
            frame_of_answer(&mut ctx, second);
            let module = parse_with_evidence_marker(
                &mut ctx,
                &format!(
                    "core.module @m {{
  func.func @f(%a: ability.frame<{first}>, %b: ability.frame<{second}>) -> core.never {{
    func.unreachable
  }}
}}"
                ),
            );
            lower_continuation_frames(&mut ctx, module).unwrap();
            [0, 1].map(|index| {
                let name = format!("{}{index}", continuation_frame::NAME_PREFIX);
                let layout = ctx
                    .type_alias_by_text(&name)
                    .expect("the layout is registered");
                let answer = continuation_frame::result_type(&ctx, layout).unwrap();
                ctx.get_type(answer).name
            })
        };
        use trunk_ir::dialect::core::{I32, I64};
        let (i32, i64) = (I32::NAME, I64::NAME);
        assert_eq!(answers(0, "core.i32", "core.i64"), [i32, i64]);
        assert_eq!(answers(17, "core.i32", "core.i64"), [i32, i64]);
        assert_eq!(answers(0, "core.i64", "core.i32"), [i64, i32]);
    }

    const TYPES: &str = r#"  !marker = adt.struct<"std::runtime::evidence::Marker">
  !ev = adt.array<!marker>
  !frame = ability.frame<core.i32>
  !resume = closure.closure<func.func_sig<(!ev, !frame, core.i32) -> core.never>>
  !nested = ability.frame<!resume>"#;

    /// Parse a module over `TYPES` whose `@run` has `params` and `body`.
    fn frame_module(params: &str, body: &str) -> (IrContext, Module) {
        parse(&format!(
            "core.module @m {{\n{TYPES}\n  func.func @run(%ev: !ev{params}) -> core.never {{\n{body}\n  }}\n}}"
        ))
    }

    fn lowered(params: &str, body: &str) -> String {
        let (mut ctx, module) = frame_module(params, body);
        lower_continuation_frames(&mut ctx, module).expect("the frames lower");
        let printed = module.op().display(&ctx).to_string();
        assert!(!printed.contains("ability.frame"), "{printed}");
        printed
    }

    #[test]
    fn a_perform_dispatches_through_the_frame_with_a_one_shot_resumption() {
        let printed = lowered(
            ", %f: !frame, %k: !resume, %arg: core.i32",
            r#"    ability.perform @State @set(%arg) [%ev, %f, %k] : (core.i32) -> ()"#,
        );
        assert!(!printed.contains("ability.perform"), "{printed}");
        assert_eq!(
            printed.matches("effect.dispatch_cps").count(),
            1,
            "{printed}"
        );
        assert!(printed.contains("] -> core.i32"), "{printed}");
        // The one-shot state is a cell holding its consumed flag.
        assert!(printed.contains("heap.cell<core.i1>"), "{printed}");
        // The wrapper marks the state consumed before it enters the raw
        // resumption, and traps when it is already consumed. A second
        // `func.unreachable` ends the wrapper's block after its guard.
        assert_eq!(printed.matches("heap.cell_set").count(), 1, "{printed}");
        assert_eq!(printed.matches("func.unreachable").count(), 2, "{printed}");
        assert_eq!(
            printed.matches("func.tail_call_indirect").count(),
            1,
            "{printed}"
        );
    }

    #[test]
    fn an_abort_dispatches_with_a_resumption_that_captures_nothing() {
        let (mut ctx, module) = frame_module(
            ", %f: !frame, %arg: core.i32",
            r#"    ability.abort @State @fail(%arg) [%ev, %f] : (core.i32) -> ()"#,
        );
        lower_continuation_frames(&mut ctx, module).unwrap();
        let printed = module.op().display(&ctx).to_string();
        assert!(!printed.contains("ability.abort"), "{printed}");
        assert!(!printed.contains("heap.cell"), "{printed}");
        let mut dispatches = Vec::new();
        let _ = walk_op::<()>(&ctx, module.op(), &mut |op| {
            dispatches.extend(effect::DispatchCps::from_op(&ctx, op).ok());
            ControlFlow::Continue(WalkAction::Advance)
        });
        let [dispatch] = dispatches[..] else {
            panic!("expected one effect.dispatch_cps: {printed}");
        };
        let trunk_ir::ValueDef::OpResult(reject, _) = ctx.value_def(dispatch.resume(&ctx)) else {
            panic!("the resumption is built in place: {printed}");
        };
        assert!(ctx.op_operands(reject).is_empty(), "{printed}");
        let body = ctx.region(ctx.op_region(reject, 0).unwrap()).blocks[0];
        assert!(func::Unreachable::matches(&ctx, ctx.block(body).ops[0]));
    }

    #[test]
    fn a_frame_whose_answer_mentions_a_frame_lowers_both() {
        let printed = lowered(
            ", %outer: !nested, %k: !resume",
            "    ability.exit %outer, %k",
        );
        assert!(!printed.contains("ability.exit"), "{printed}");
        assert_eq!(
            printed.matches("func.tail_call_indirect").count(),
            1,
            "{printed}"
        );
        // Both frames get a layout, and `lowered` checked that the outer one
        // no longer mentions the inner frame as an abstract type.
        for index in 0..2 {
            let name = format!("!{}{index} = ", continuation_frame::NAME_PREFIX);
            assert!(printed.contains(&name), "{printed}");
        }
    }

    #[test]
    fn suffix_frames_of_one_shape_share_a_dispatch_adapter_factory() {
        let printed = lowered(
            ", %outer: !frame, %k: !resume",
            r#"    %a = ability.suffix_frame %ev, %outer, %k : !frame
    %b = ability.suffix_frame %ev, %outer, %k : !frame
    %c = ability.suffix_frame %ev, %outer, %k {evidence_plan = [{mask = @State}]} : !frame
    func.unreachable"#,
        );
        assert!(!printed.contains("ability.suffix_frame"), "{printed}");
        // One factory for the two frames without a selection, one for the
        // frame with it. A factory also calls itself to rebuild its layer.
        let factories = printed
            .matches("func.func private @__tribute_make_dispatch_adapter_")
            .count();
        assert_eq!(factories, 2, "{printed}");
        let calls = |index: usize| {
            printed
                .matches(&format!(
                    "func.call @__tribute_make_dispatch_adapter_{index}("
                ))
                .count()
        };
        assert_eq!((calls(0), calls(1)), (3, 2), "{printed}");
    }

    #[test]
    fn a_selected_frame_records_its_selection_over_the_dispatcher_beneath() {
        let printed = lowered(
            ", %outer: !frame",
            r#"    %a = ability.selected_frame %outer {evidence_plan = [{mask = @State}]} : !frame
    %b = ability.selected_frame %a {evidence_plan = [{dup = @State}]} : !frame
    func.unreachable"#,
        );
        insta::assert_snapshot!(printed);
    }

    #[test]
    fn a_perform_without_an_exact_resumption_is_rejected() {
        let (mut ctx, module) = frame_module(
            ", %f: !frame, %k: core.i32",
            r#"    ability.perform @State @get() [%ev, %f, %k] : () -> ()"#,
        );
        assert!(lower_continuation_frames(&mut ctx, module).is_err());
    }
}
