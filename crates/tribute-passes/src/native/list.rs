//! Lower representation-independent `list.*` operations to private native nodes.

use std::ops::ControlFlow;

use tribute_ir::dialect::{adt, heap, list};
use trunk_ir::context::{BlockArgData, BlockData, IrContext};
use trunk_ir::dialect::{cf, core, func};
use trunk_ir::ops::DialectOp;
use trunk_ir::refs::{OpRef, TypeRef, ValueRef};
use trunk_ir::rewrite::helpers::split_block;
use trunk_ir::rewrite::{
    ConversionError, ConversionTarget, Module, OpRewritePattern, PatternApplicator,
    PatternRewriter, TypeConverter,
};
use trunk_ir::smallvec::smallvec;
use trunk_ir::types::{AttributeMap, Location};
use trunk_ir::walk::{WalkAction, walk_op};

fn lower(ctx: &mut IrContext, module: Module) -> Result<(), ConversionError> {
    lower_observations(ctx, module);
    PatternApplicator::new(TypeConverter::new())
        .add_pattern(EmptyPattern)
        .add_pattern(PrependPattern)
        .add_pattern(IsEmptyPattern)
        .with_target(ConversionTarget::new().illegal_dialect(list::DIALECT_NAME))
        .apply_partial_conversion(ctx, module, "list-to-native")?;
    Ok(())
}

fn node_type(ctx: &mut IrContext, element_ty: TypeRef) -> TypeRef {
    let list_ty = tribute_ir::dialect::tribute_rt::Anyref::params()
        .intern(ctx)
        .as_type_ref();
    adt::Struct::literal(ctx, [element_ty, list_ty], AttributeMap::new()).as_type_ref()
}

/// The box of a node holding `element_ty`. A list is a nullable one, whose
/// null is the empty list.
fn node_box(ctx: &mut IrContext, element_ty: TypeRef, nullable: bool) -> TypeRef {
    let node_ty = node_type(ctx, element_ty);
    heap::Box::params(node_ty)
        .nullable(nullable)
        .intern(ctx)
        .expect("a literal struct layout has a box")
        .as_type_ref()
}

/// `list` as the nullable box of its first node.
fn list_box(ctx: &mut IrContext, location: Location, list: ValueRef, element_ty: TypeRef) -> OpRef {
    let ty = node_box(ctx, element_ty, true);
    core::UnrealizedConversionCast::operands(list)
        .results(ty)
        .build(ctx, location)
        .op_ref()
}

fn lower_observations(ctx: &mut IrContext, module: Module) {
    let mut observations = Vec::new();
    let _ = walk_op::<()>(ctx, module.op(), &mut |op| {
        if let Ok(head) = list::Head::from_op(ctx, op) {
            observations.push((op, head.list(ctx), head.element_type(ctx), 0));
        } else if let Ok(tail) = list::Tail::from_op(ctx, op) {
            observations.push((op, tail.list(ctx), tail.element_type(ctx), 1));
        }
        ControlFlow::Continue(WalkAction::Advance)
    });

    // Lower from last to first so splitting a block never hides a later
    // observation from this pass.
    for (op, list, element_ty, field_index) in observations.into_iter().rev() {
        lower_observation(ctx, op, list, element_ty, field_index);
    }
}

fn lower_observation(
    ctx: &mut IrContext,
    op: OpRef,
    list: ValueRef,
    element_ty: TypeRef,
    field_index: u32,
) {
    let location = ctx.op(op).location;
    let result_ty = ctx.op_result_types(op)[0];
    let block = ctx
        .op(op)
        .parent_block
        .expect("list observation must belong to a block");
    let region = ctx
        .block(block)
        .parent_region
        .expect("list observation block must belong to a region");
    let continuation = split_block(ctx, block, op);
    let result = ctx.add_block_arg(
        continuation,
        BlockArgData {
            ty: result_ty,
            attrs: Default::default(),
        },
    );
    ctx.replace_all_uses(ctx.op_results(op)[0], result);
    ctx.detach_op(op);
    ctx.remove_op(op);

    let trap_block = ctx.create_block(BlockData {
        location,
        args: vec![],
        ops: smallvec![],
        parent_region: None,
    });
    let projection_block = ctx.create_block(BlockData {
        location,
        args: vec![],
        ops: smallvec![],
        parent_region: None,
    });
    let continuation_index = ctx
        .region(region)
        .blocks
        .iter()
        .position(|&candidate| candidate == continuation)
        .expect("continuation must belong to the observation region");
    ctx.region_mut(region)
        .blocks
        .insert(continuation_index, trap_block);
    ctx.region_mut(region)
        .blocks
        .insert(continuation_index + 1, projection_block);
    ctx.block_mut(trap_block).parent_region = Some(region);
    ctx.block_mut(projection_block).parent_region = Some(region);

    let nullable = list_box(ctx, location, list, element_ty);
    ctx.push_op(block, nullable);
    let nullable = ctx.op_result(nullable, 0);
    let empty = heap::IsNull::operands(nullable).build(ctx, location);
    let branch = cf::CondBr::operands(empty.result(ctx))
        .successors(trap_block, projection_block)
        .build(ctx, location);
    ctx.push_op(block, empty.op_ref());
    ctx.push_op(block, branch.op_ref());

    let trap = func::Unreachable::operands().build(ctx, location);
    ctx.push_op(trap_block, trap.op_ref());

    let node_ty = node_type(ctx, element_ty);
    let node_box_ty = node_box(ctx, element_ty, false);
    let node_box = heap::Cast::operands(nullable)
        .results(node_box_ty)
        .build(ctx, location);
    let node = heap::UnboxValue::operands(node_box.result(ctx)).build(ctx, location);
    let projection = adt::StructGet::operands(node.result(ctx))
        .r#type(node_ty)
        .field(field_index)
        .results(result_ty)
        .build(ctx, location);
    let continue_with = cf::Br::operands([projection.result(ctx)])
        .successors(continuation)
        .build(ctx, location);
    for op in [
        node_box.op_ref(),
        node.op_ref(),
        projection.op_ref(),
        continue_with.op_ref(),
    ] {
        ctx.push_op(projection_block, op);
    }
}

struct EmptyPattern;

impl OpRewritePattern for EmptyPattern {
    type Op = list::Empty;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        empty: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = empty.op_ref();
        let result_ty = ctx.op_result_types(op)[0];
        let list_ty = node_box(ctx, empty.element_type(ctx), true);
        let location = ctx.op(op).location;
        let null = heap::Null::operands().results(list_ty).build(ctx, location);
        rewriter.insert_op(null.op_ref());
        let list = core::UnrealizedConversionCast::operands(null.result(ctx))
            .results(result_ty)
            .build(ctx, location);
        rewriter.replace_op(list.op_ref());
        Some(())
    }
}

struct PrependPattern;

impl OpRewritePattern for PrependPattern {
    type Op = list::Prepend;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        prepend: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = prepend.op_ref();
        let result_ty = ctx.op_result_types(op)[0];
        let node_ty = node_type(ctx, prepend.element_type(ctx));
        let location = ctx.op(op).location;
        let node = adt::StructNew::operands([prepend.element(ctx), prepend.tail(ctx)])
            .results(node_ty)
            .build(ctx, location);
        rewriter.insert_op(node.op_ref());
        let node_box_ty = node_box(ctx, prepend.element_type(ctx), false);
        let boxed = heap::BoxValue::operands(node.result(ctx))
            .results(node_box_ty)
            .build(ctx, location);
        rewriter.insert_op(boxed.op_ref());
        let list = core::UnrealizedConversionCast::operands(boxed.result(ctx))
            .results(result_ty)
            .build(ctx, location);
        rewriter.replace_op(list.op_ref());
        Some(())
    }
}

struct IsEmptyPattern;

impl OpRewritePattern for IsEmptyPattern {
    type Op = list::IsEmpty;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        is_empty: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = is_empty.op_ref();
        let location = ctx.op(op).location;
        let list = list_box(
            ctx,
            location,
            is_empty.list(ctx),
            is_empty.element_type(ctx),
        );
        rewriter.insert_op(list);
        let check = heap::IsNull::operands(ctx.op_result(list, 0)).build(ctx, location);
        rewriter.replace_op(check.op_ref());
        Some(())
    }
}

/// Lowers `list.*` operations to private native list nodes.
pub struct ListToNative;

impl trunk_ir::pass::Pass for ListToNative {
    type Target = trunk_ir::dialect::core::Module;

    fn name(&self) -> &'static str {
        "list-to-native"
    }

    fn run(
        &mut self,
        ctx: &mut trunk_ir::context::IrContext,
        target: trunk_ir::dialect::core::Module,
        _analyses: &mut trunk_ir::analysis::AnalysisCache,
    ) -> trunk_ir::pass::PassRunResult {
        lower(ctx, target.into())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use trunk_ir::parser::parse_test_module;

    #[test]
    fn lowers_all_shared_list_ops_to_private_native_representation() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"
            core.module @test {
                func.func @scalar(%0: core.i32) -> tribute_rt.anyref {
                ^bb0:
                    %1 = list.empty {element_type = core.i32} : tribute_rt.anyref
                    %2 = list.prepend %0, %1 {element_type = core.i32} : tribute_rt.anyref
                    %3 = list.is_empty %2 {element_type = core.i32} : core.i1
                    %4 = list.head %2 {element_type = core.i32} : core.i32
                    %5 = list.tail %2 {element_type = core.i32} : tribute_rt.anyref
                    func.return %5
                }
                func.func @reference(%0: tribute_rt.anyref) -> tribute_rt.anyref {
                ^bb0:
                    %1 = list.empty {element_type = tribute_rt.anyref} : tribute_rt.anyref
                    %2 = list.prepend %0, %1 {element_type = tribute_rt.anyref} : tribute_rt.anyref
                    %3 = list.head %2 {element_type = tribute_rt.anyref} : tribute_rt.anyref
                    %4 = list.tail %2 {element_type = tribute_rt.anyref} : tribute_rt.anyref
                    func.return %4
                }
            }
            "#,
        );

        lower(&mut ctx, module).expect("native List lowering");

        let output = module.op().display(&ctx).to_string();
        assert!(!output.contains("list."), "{output}");
        assert!(output.contains("adt.struct_new"), "{output}");
        assert!(output.contains("heap.is_null"), "{output}");
        assert!(output.contains("adt.struct_get"), "{output}");
        assert!(output.contains("(core.i32, tribute_rt.anyref)"), "{output}");
        assert!(
            output.contains("(tribute_rt.anyref, tribute_rt.anyref)"),
            "{output}"
        );
        assert_eq!(output.matches("{field = 0,").count(), 2, "{output}");
        assert_eq!(output.matches("{field = 1,").count(), 2, "{output}");
        assert_eq!(output.matches("func.unreachable").count(), 4, "{output}");
        assert_eq!(output.matches("heap.null").count(), 2, "{output}");
        assert!(!output.contains("arith.constant 0"), "{output}");

        let validation = trunk_ir::validation::validate_all(&ctx, module, &mut Default::default());
        assert!(validation.is_ok(), "{:?}", validation.errors);
    }

    #[test]
    fn empty_head_and_tail_lower_to_traps_without_fallback_values() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"
            core.module @test {
                func.func @empty_scalar_head() -> core.i32 {
                ^bb0:
                    %0 = list.empty {element_type = core.i32} : tribute_rt.anyref
                    %1 = list.head %0 {element_type = core.i32} : core.i32
                    func.return %1
                }
                func.func @empty_reference_head() -> tribute_rt.anyref {
                ^bb0:
                    %0 = list.empty {element_type = tribute_rt.anyref} : tribute_rt.anyref
                    %1 = list.head %0 {element_type = tribute_rt.anyref} : tribute_rt.anyref
                    func.return %1
                }
                func.func @empty_scalar_tail() -> tribute_rt.anyref {
                ^bb0:
                    %0 = list.empty {element_type = core.i32} : tribute_rt.anyref
                    %1 = list.tail %0 {element_type = core.i32} : tribute_rt.anyref
                    func.return %1
                }
                func.func @empty_reference_tail() -> tribute_rt.anyref {
                ^bb0:
                    %0 = list.empty {element_type = tribute_rt.anyref} : tribute_rt.anyref
                    %1 = list.tail %0 {element_type = tribute_rt.anyref} : tribute_rt.anyref
                    func.return %1
                }
            }
            "#,
        );

        lower(&mut ctx, module).expect("native List lowering");

        let output = module.op().display(&ctx).to_string();
        assert!(!output.contains("list."), "{output}");
        assert_eq!(output.matches("func.unreachable").count(), 4, "{output}");
        assert_eq!(output.matches("cf.cond_br").count(), 4, "{output}");
        assert_eq!(output.matches("{field = 0,").count(), 2, "{output}");
        assert_eq!(output.matches("{field = 1,").count(), 2, "{output}");
        assert_eq!(output.matches("heap.null").count(), 4, "{output}");
        assert!(!output.contains("arith.constant"), "{output}");
        assert!(output.contains("(core.i32, tribute_rt.anyref)"), "{output}");
        assert!(
            output.contains("(tribute_rt.anyref, tribute_rt.anyref)"),
            "{output}"
        );

        let validation = trunk_ir::validation::validate_all(&ctx, module, &mut Default::default());
        assert!(validation.is_ok(), "{:?}", validation.errors);
    }
}
