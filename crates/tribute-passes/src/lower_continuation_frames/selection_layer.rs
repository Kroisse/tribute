//! Builders of a selection layer of a continuation frame: the frame that
//! records a selection and the dispatcher beneath it, and the factory of
//! the dispatcher that rebuilds the layer when it is resumed.

use std::ops::ControlFlow;

use rustc_hash::FxHashMap as HashMap;
use tribute_ir::calling_convention::{CallingConvention, ConventionBearing, cps_resume_type};
use tribute_ir::continuation_frame::{self, SelectedLayer};
use tribute_ir::dialect::{ability, adt, effect, heap, tribute_rt};
use trunk_ir::Symbol;
use trunk_ir::context::IrContext;
use trunk_ir::dialect::{core, func, scf};
use trunk_ir::ops::{DialectOp, VariadicResults};
use trunk_ir::refs::{BlockRef, OpRef, TypeRef, ValueRef};
use trunk_ir::rewrite::{Module, OpRewritePattern, PatternRewriter};
use trunk_ir::types::{Location, TypeDataBuilder};
use trunk_ir::walk::{WalkAction, walk_op};

use super::suffix_layer::{frame_dispatch, frame_done, frame_field, pack_frame_fields};
use super::{FrameLayouts, FrameTypes, detach_into};
use crate::cps_builders::{
    closure_over, emit_cps_tail_call_indirect, helper_symbol, make_block, single_block_region,
};
use crate::tribute_control_to_cps::TributeControlToCpsError;

/// What a selection layer records: its selection and the dispatcher beneath
/// it.
#[derive(Clone, Copy)]
struct Selected {
    selection: ValueRef,
    beneath: ValueRef,
}

/// Call the factory `symbol` of `frame` for the dispatcher of the layer
/// `selected`.
fn selected_dispatch(
    ctx: &mut IrContext,
    block: BlockRef,
    location: Location,
    (frame, symbol): (&FrameTypes, Symbol),
    selected: Selected,
) -> ValueRef {
    let dispatch = func::Call::operands([selected.selection, selected.beneath])
        .callee(trunk_ir::SymbolPath::new([symbol]))
        .results([frame.dispatch])
        .build(ctx, location);
    dispatch.set_calling_convention(ctx, CallingConvention::Direct);
    ctx.push_op(block, dispatch.op_ref());
    dispatch.result(ctx)
}

/// Build the frame of the layer `selected`, which completes at `done` and
/// dispatches through `dispatch`.
fn pack_selected_frame(
    ctx: &mut IrContext,
    block: BlockRef,
    location: Location,
    frame: &FrameTypes,
    (done, dispatch, selected): (ValueRef, ValueRef, Selected),
) -> ValueRef {
    let record = adt::StructNew::operands([selected.selection, selected.beneath])
        .results(frame.selected.layout)
        .build(ctx, location);
    ctx.push_op(block, record.op_ref());
    // Representation selection puts the record in its box, and this cast
    // becomes the `heap.cast` to the nullable box.
    let boxed = core::UnrealizedConversionCast::operands(record.result(ctx))
        .results(frame.selected.field)
        .build(ctx, location);
    ctx.push_op(block, boxed.op_ref());
    pack_frame_fields(
        ctx,
        block,
        location,
        frame,
        [done, dispatch, boxed.result(ctx)],
    )
}

/// Build the function that makes the dispatcher of a selection layer from
/// its selection and the dispatcher beneath it.
///
/// The dispatcher hands the operation to the dispatcher beneath with a
/// resumption that rebuilds the layer over the frame it is resumed with,
/// and resumes the computation above with the evidence the selection makes
/// of the evidence it is resumed with.
fn build_selected_dispatch_factory(
    ctx: &mut IrContext,
    location: Location,
    symbol: Symbol,
    frame: &FrameTypes,
) -> Result<OpRef, TributeControlToCpsError> {
    let anyref = tribute_rt::Anyref::params().intern(ctx).as_type_ref();
    let i32_type = TypeDataBuilder::new("core.i32").intern(ctx);
    let resume_type = cps_resume_type(ctx, frame.evidence, frame.reference, anyref);
    let factory_block = make_block(ctx, location, &[frame.selected.selection, frame.dispatch]);
    let (selection, beneath) = (
        ctx.block_arg(factory_block, 0),
        ctx.block_arg(factory_block, 1),
    );
    let dispatch_block = make_block(
        ctx,
        location,
        &[
            frame.evidence,
            resume_type,
            i32_type,
            i32_type,
            i32_type,
            anyref,
        ],
    );
    let dispatch_args = ctx.block_args(dispatch_block).to_vec();

    let rebound_block = make_block(ctx, location, &[frame.evidence, frame.reference, anyref]);
    let rebound_args = ctx.block_args(rebound_block).to_vec();
    let done = frame_done(ctx, rebound_block, location, frame, rebound_args[1]);
    let selected = Selected {
        selection,
        beneath: frame_dispatch(ctx, rebound_block, location, frame, rebound_args[1]),
    };
    let dispatch = selected_dispatch(
        ctx,
        rebound_block,
        location,
        (frame, symbol.clone()),
        selected,
    );
    let rebuilt = pack_selected_frame(
        ctx,
        rebound_block,
        location,
        frame,
        (done, dispatch, selected),
    );
    let evidence = effect::Instantiate::operands(selection, rebound_args[0]).build(ctx, location);
    ctx.push_op(rebound_block, evidence.op_ref());
    emit_cps_tail_call_indirect(
        ctx,
        rebound_block,
        location,
        dispatch_args[1],
        [evidence.result(ctx), rebuilt, rebound_args[2]],
    )?;
    let rebound_region = single_block_region(ctx, location, rebound_block);
    let rebound = closure_over(
        ctx,
        location,
        rebound_region,
        resume_type,
        CallingConvention::Cps,
    );
    ctx.push_op(dispatch_block, rebound.op_ref());
    emit_cps_tail_call_indirect(
        ctx,
        dispatch_block,
        location,
        beneath,
        [
            dispatch_args[0],
            rebound.result(ctx),
            dispatch_args[2],
            dispatch_args[3],
            dispatch_args[4],
            dispatch_args[5],
        ],
    )?;
    let dispatch_region = single_block_region(ctx, location, dispatch_block);
    let dispatch = closure_over(
        ctx,
        location,
        dispatch_region,
        frame.dispatch,
        CallingConvention::Cps,
    );
    ctx.push_op(factory_block, dispatch.op_ref());
    let ret = func::Return::operands([dispatch.result(ctx)]).build(ctx, location);
    ctx.push_op(factory_block, ret.op_ref());
    let factory_type = func::func_sig(
        ctx,
        [frame.selected.selection, frame.dispatch],
        [frame.dispatch],
    )
    .as_type_ref();
    let factory_region = single_block_region(ctx, location, factory_block);
    let factory = func::Func::operands()
        .sym_name(ctx.intern_symbol_text(&symbol))
        .r#type(factory_type)
        .sym_visibility(trunk_ir::attr_kind::SymbolVisibility::Private)
        .regions(factory_region)
        .build(ctx, location);
    factory.set_calling_convention(ctx, CallingConvention::Direct);
    Ok(factory.op_ref())
}

/// The selected dispatch factory of each frame the module builds a
/// selection layer of, by frame reference. A layer keeps its selection as a
/// value, so one factory serves every plan.
#[derive(Default)]
pub(super) struct SelectionLayers(HashMap<TypeRef, Symbol>);

/// Build one selected dispatch factory for each frame type among the
/// module's `ability.selected_frame`s, and append the factories to
/// `module_block`.
pub(super) fn build_selection_layers(
    ctx: &mut IrContext,
    module: Module,
    module_block: BlockRef,
    frames: &FrameLayouts,
) -> Result<SelectionLayers, TributeControlToCpsError> {
    let mut needed = Vec::new();
    let _ = walk_op::<()>(ctx, module.op(), &mut |op| {
        if let Ok(selected) = ability::SelectedFrame::from_op(ctx, op) {
            needed.push((ctx.op(op).location, selected.result_ty(ctx)));
        }
        ControlFlow::Continue(WalkAction::Advance)
    });
    let mut layers = SelectionLayers::default();
    for (location, frame) in needed {
        let Some(frame) = frames.of(ctx, frame) else {
            continue;
        };
        if layers.0.contains_key(&frame.reference) {
            continue;
        }
        let symbol = helper_symbol("make_selected_dispatch", layers.0.len() as u32);
        let factory = build_selected_dispatch_factory(ctx, location, symbol.clone(), &frame)?;
        ctx.push_op(module_block, factory);
        layers.0.insert(frame.reference, symbol);
    }
    Ok(layers)
}

/// Replaces `ability.selected_frame` with the frame of the selection layer:
/// the selection and the dispatcher beneath the layer of its operand, the
/// plan after that selection, and the frame that records both.
pub(super) struct ExpandSelectedFrames<'a> {
    pub(super) frames: &'a FrameLayouts,
    pub(super) layers: &'a SelectionLayers,
}

impl OpRewritePattern for ExpandSelectedFrames<'_> {
    type Op = ability::SelectedFrame;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        selected_frame: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = selected_frame.op_ref();
        let location = ctx.op(op).location;
        let outer = selected_frame.frame(ctx);
        let frame = self.frames.of(ctx, ctx.value_ty(outer))?;
        let symbol = self.layers.0.get(&frame.reference)?.clone();
        let plan: Vec<_> = selected_frame.evidence_plan(ctx).collect();
        let SelectedLayer {
            layout,
            field,
            selection: selection_type,
        } = frame.selected;

        let block = make_block(ctx, location, &[]);
        let recorded = frame_field(
            ctx,
            block,
            location,
            (frame.layout, continuation_frame::field::SELECTED, field),
            outer,
        );
        let unselected = heap::IsNull::operands(recorded).build(ctx, location);
        ctx.push_op(block, unselected.op_ref());

        // A frame that is not a layer: the base evidence, over its own
        // dispatcher.
        let base_block = make_block(ctx, location, &[]);
        let base = effect::BaseSelection::operands()
            .results(selection_type)
            .build(ctx, location);
        ctx.push_op(base_block, base.op_ref());
        let own_dispatch = frame_dispatch(ctx, base_block, location, &frame, outer);
        let yield_base =
            scf::Yield::operands([base.result(ctx), own_dispatch]).build(ctx, location);
        ctx.push_op(base_block, yield_base.op_ref());

        // A layer: its selection, over the dispatcher beneath it.
        let layer_block = make_block(ctx, location, &[]);
        let record = core::UnrealizedConversionCast::operands(recorded)
            .results(layout)
            .build(ctx, location);
        ctx.push_op(layer_block, record.op_ref());
        let record = record.result(ctx);
        let selection = frame_field(
            ctx,
            layer_block,
            location,
            (layout, SelectedLayer::SELECTION, selection_type),
            record,
        );
        let beneath = frame_field(
            ctx,
            layer_block,
            location,
            (layout, SelectedLayer::BENEATH, frame.dispatch),
            record,
        );
        let yield_layer = scf::Yield::operands([selection, beneath]).build(ctx, location);
        ctx.push_op(layer_block, yield_layer.op_ref());

        let base_region = single_block_region(ctx, location, base_block);
        let layer_region = single_block_region(ctx, location, layer_block);
        let read = scf::If::operands(unselected.result(ctx))
            .results([selection_type, frame.dispatch])
            .regions(base_region, layer_region)
            .build(ctx, location);
        ctx.push_op(block, read.op_ref());
        let [selection, beneath] = *read.results(ctx) else {
            unreachable!("the read yields the selection and the dispatcher beneath");
        };

        let after = effect::SelectionAfter::operands(selection)
            .evidence_plan(plan)
            .build(ctx, location);
        ctx.push_op(block, after.op_ref());
        let selected = Selected {
            selection: after.result(ctx),
            beneath,
        };
        let done = frame_done(ctx, block, location, &frame, outer);
        let dispatch = selected_dispatch(ctx, block, location, (&frame, symbol), selected);
        let built = pack_selected_frame(ctx, block, location, &frame, (done, dispatch, selected));
        detach_into(ctx, block, rewriter);
        rewriter.erase_op(vec![built]);
        Some(())
    }
}
