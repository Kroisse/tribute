//! Recursive operation traversal utilities for arena IR.
//!
//! Provides `walk_*` functions for traversing nested operations in the arena,
//! analogous to the Salsa-based `walk.rs` but operating on `IrContext` + refs.

use std::ops::ControlFlow;

use rustc_hash::FxHashSet as HashSet;
use smallvec::SmallVec;

use super::context::{IrContext, RegionList};
use super::ops::DialectOp;
use super::refs::{BlockRef, OpRef, RegionRef, TypeRef};

/// Controls whether to descend into children during a walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkAction {
    /// Continue walking and descend into nested regions.
    Advance,
    /// Skip the nested regions of the current operation.
    Skip,
}

/// Walk all operations in a region recursively.
pub fn walk_region<B>(
    ctx: &IrContext,
    region: RegionRef,
    f: &mut dyn FnMut(OpRef) -> ControlFlow<B, WalkAction>,
) -> ControlFlow<B, ()> {
    for &block in &ctx.region(region).blocks {
        walk_block(ctx, block, f)?;
    }
    ControlFlow::Continue(())
}

/// Walk all operations in a block recursively.
pub fn walk_block<B>(
    ctx: &IrContext,
    block: BlockRef,
    f: &mut dyn FnMut(OpRef) -> ControlFlow<B, WalkAction>,
) -> ControlFlow<B, ()> {
    for &op in &ctx.block(block).ops {
        walk_op(ctx, op, f)?;
    }
    ControlFlow::Continue(())
}

/// Walk an operation and its nested regions recursively.
pub fn walk_op<B>(
    ctx: &IrContext,
    op: OpRef,
    f: &mut dyn FnMut(OpRef) -> ControlFlow<B, WalkAction>,
) -> ControlFlow<B, ()> {
    match f(op) {
        ControlFlow::Break(b) => return ControlFlow::Break(b),
        ControlFlow::Continue(WalkAction::Skip) => return ControlFlow::Continue(()),
        ControlFlow::Continue(WalkAction::Advance) => {}
    }
    for region in ctx.op_regions(op) {
        walk_region(ctx, region, f)?;
    }
    ControlFlow::Continue(())
}

/// Call `f` on each operation [`preorder_region`] yields.
pub fn for_each_op(ctx: &IrContext, region: RegionRef, f: &mut impl FnMut(OpRef)) {
    preorder_region(ctx, region).for_each(f);
}

/// `op` and the operations nested in it, each before its nested operations,
/// in the order [`walk_op`] visits them.
///
/// The iterator borrows the context; collect it first to change the IR
/// while going through the operations.
pub fn preorder(ctx: &IrContext, op: OpRef) -> Preorder<'_> {
    Preorder {
        ctx,
        stack: smallvec::smallvec![op],
    }
}

/// The operations in `region` and in the regions nested in them, each
/// before its nested operations, in the order [`walk_region`] visits them.
pub fn preorder_region(ctx: &IrContext, region: RegionRef) -> Preorder<'_> {
    let mut preorder = Preorder {
        ctx,
        stack: SmallVec::new(),
    };
    preorder.push_region(region);
    preorder
}

/// The iterator [`preorder`] returns.
#[derive(Clone)]
pub struct Preorder<'a> {
    ctx: &'a IrContext,
    /// The operations still to visit, the next one last. Typical IR keeps
    /// it inline; only a wide or deep region moves it to the heap.
    stack: SmallVec<[OpRef; 16]>,
}

impl Preorder<'_> {
    /// Stack the operations of `region` so that its first one pops first.
    fn push_region(&mut self, region: RegionRef) {
        for &block in self.ctx.region(region).blocks.iter().rev() {
            self.stack
                .extend(self.ctx.block(block).ops.iter().rev().copied());
        }
    }
}

impl Iterator for Preorder<'_> {
    type Item = OpRef;

    fn next(&mut self) -> Option<OpRef> {
        let op = self.stack.pop()?;
        let regions: RegionList = self.ctx.op_regions(op).collect();
        for &region in regions.iter().rev() {
            self.push_region(region);
        }
        Some(op)
    }
}

/// Walk operations of a specific dialect type in a region.
pub fn walk_typed<T, B>(
    ctx: &IrContext,
    region: RegionRef,
    f: &mut dyn FnMut(T) -> ControlFlow<B, WalkAction>,
) -> ControlFlow<B, ()>
where
    T: DialectOp,
{
    walk_region(ctx, region, &mut |op| {
        if let Ok(typed) = T::from_op(ctx, op) {
            f(typed)
        } else {
            ControlFlow::Continue(WalkAction::Advance)
        }
    })
}

/// Call `f` on each type `ty` refers to directly: its parameters, the types
/// in its attributes, and the body of an identified type
/// (`design/ir.md` § "식별 타입").
pub fn visit_type_children(ctx: &IrContext, ty: TypeRef, f: &mut dyn FnMut(TypeRef)) {
    let data = ctx.get_type(ty);
    for &param in &data.params {
        f(param);
    }
    for attr in data.attrs.values() {
        attr.visit_types(&mut |nested| f(nested));
    }
    if let Some(body) = ctx.type_body(ty) {
        f(body);
    }
}

/// The types `roots` reach through [`visit_type_children`], `roots`
/// included, each once and in the order first reached.
pub fn reachable_types_from(
    ctx: &IrContext,
    roots: impl IntoIterator<Item = TypeRef>,
) -> Vec<TypeRef> {
    let mut seen = HashSet::default();
    let mut reached = Vec::new();
    let mut pending: Vec<TypeRef> = roots.into_iter().collect();
    pending.reverse();
    while let Some(ty) = pending.pop() {
        if !seen.insert(ty) {
            continue;
        }
        reached.push(ty);
        let start = pending.len();
        visit_type_children(ctx, ty, &mut |child| {
            if !seen.contains(&child) {
                pending.push(child);
            }
        });
        pending[start..].reverse();
    }
    reached
}

/// The types `op` and the operations nested in it reach: the types of their
/// results and block arguments and the types in their and their block
/// arguments' attributes, with
/// every type those reach through [`visit_type_children`]. Each appears
/// once, in the order first reached.
pub fn reachable_types(ctx: &IrContext, op: OpRef) -> Vec<TypeRef> {
    let mut roots = Vec::new();
    let _ = walk_op::<std::convert::Infallible>(ctx, op, &mut |op| {
        roots.extend_from_slice(ctx.op_result_types(op));
        for attr in ctx.op(op).attributes.values() {
            attr.visit_types(&mut |ty| roots.push(ty));
        }
        for region in ctx.op_regions(op) {
            for &block in &ctx.region(region).blocks {
                for arg in &ctx.block(block).args {
                    roots.push(arg.ty);
                    for attr in arg.attrs.values() {
                        attr.visit_types(&mut |ty| roots.push(ty));
                    }
                }
            }
        }
        ControlFlow::Continue(WalkAction::Advance)
    });
    reachable_types_from(ctx, roots)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::location::Span;

    use crate::*;
    use smallvec::smallvec;

    fn test_ctx() -> (IrContext, Location) {
        let mut ctx = IrContext::new();
        let path = ctx.intern_path("test.trb");
        let loc = Location::new(path, Span::new(0, 0));
        (ctx, loc)
    }

    fn i32_type(ctx: &mut IrContext) -> TypeRef {
        TypeDataBuilder::new("core.i32").intern(ctx)
    }

    #[test]
    fn walk_region_finds_all_ops() {
        let (mut ctx, loc) = test_ctx();
        let i32_ty = i32_type(&mut ctx);

        let op1_data = OperationDataBuilder::new(loc, "arith.constant")
            .result(i32_ty)
            .attr("value", Attribute::Int(1))
            .build(&mut ctx);
        let op1 = ctx.create_op(op1_data);
        let op2_data = OperationDataBuilder::new(loc, "arith.constant")
            .result(i32_ty)
            .attr("value", Attribute::Int(2))
            .build(&mut ctx);
        let op2 = ctx.create_op(op2_data);

        let block = ctx.create_block(BlockData {
            location: loc,
            args: vec![],
            ops: smallvec![],
            parent_region: None,
        });
        ctx.push_op(block, op1);
        ctx.push_op(block, op2);

        let region = ctx.create_region(RegionData {
            location: loc,
            blocks: smallvec![block],
            parent_op: None,
        });

        let mut count = 0;
        let _ = walk_region::<()>(&ctx, region, &mut |_op| {
            count += 1;
            ControlFlow::Continue(WalkAction::Advance)
        });
        assert_eq!(count, 2);
    }

    #[test]
    fn preorder_visits_in_walk_order() {
        use crate::parser::parse_test_module;

        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func @f(%c: core.i1) -> core.i32 {
    %a = arith.constant 1 : core.i32
    %b = arith.constant 2 : core.i32
    %r = scf.if %c -> (core.i32) {
      scf.yield %a
    } else {
      scf.yield %b
    }
    func.return %r
  }
  func.func @g() -> core.i32 {
    %0 = arith.constant 3 : core.i32
    func.return %0
  }
}"#,
        );
        let names = |ctx: &IrContext, ops: &[OpRef]| {
            ops.iter()
                .map(|&op| ctx.op(op).name.display(ctx).to_string())
                .collect::<Vec<_>>()
        };
        let nested = [
            "func.func",
            "arith.constant",
            "arith.constant",
            "scf.if",
            "scf.yield",
            "scf.yield",
            "func.return",
            "func.func",
            "arith.constant",
            "func.return",
        ];

        let mut walked = Vec::new();
        let _ = walk_op::<()>(&ctx, module.op(), &mut |op| {
            walked.push(op);
            ControlFlow::Continue(WalkAction::Advance)
        });
        let ops: Vec<_> = preorder(&ctx, module.op()).collect();
        assert_eq!(ops, walked);
        assert_eq!(ops[0], module.op());
        assert_eq!(names(&ctx, &ops[1..]), nested);

        let body = module.body(&ctx).expect("module has a body");
        let region_ops: Vec<_> = preorder_region(&ctx, body).collect();
        assert_eq!(region_ops, ops[1..]);
    }

    #[test]
    fn walk_with_early_exit() {
        let (mut ctx, loc) = test_ctx();
        let i32_ty = i32_type(&mut ctx);

        let op1_data = OperationDataBuilder::new(loc, "arith.constant")
            .result(i32_ty)
            .build(&mut ctx);
        let op1 = ctx.create_op(op1_data);
        let op2_data = OperationDataBuilder::new(loc, "arith.constant")
            .result(i32_ty)
            .build(&mut ctx);
        let op2 = ctx.create_op(op2_data);

        let block = ctx.create_block(BlockData {
            location: loc,
            args: vec![],
            ops: smallvec![],
            parent_region: None,
        });
        ctx.push_op(block, op1);
        ctx.push_op(block, op2);

        let region = ctx.create_region(RegionData {
            location: loc,
            blocks: smallvec![block],
            parent_op: None,
        });

        let mut visited = 0;
        let result = walk_region::<()>(&ctx, region, &mut |_op| {
            visited += 1;
            ControlFlow::Break(())
        });

        assert!(result.is_break());
        assert_eq!(visited, 1);
    }

    #[test]
    fn walk_skip_nested_regions() {
        let (mut ctx, loc) = test_ctx();
        let i32_ty = i32_type(&mut ctx);

        // Inner const
        let inner_op_data = OperationDataBuilder::new(loc, "arith.constant")
            .result(i32_ty)
            .build(&mut ctx);
        let inner_op = ctx.create_op(inner_op_data);
        let inner_block = ctx.create_block(BlockData {
            location: loc,
            args: vec![],
            ops: smallvec![],
            parent_region: None,
        });
        ctx.push_op(inner_block, inner_op);
        let inner_region = ctx.create_region(RegionData {
            location: loc,
            blocks: smallvec![inner_block],
            parent_op: None,
        });

        // Outer func op containing inner region
        let nil_ty = crate::dialect::core::Nil::params()
            .intern(&mut ctx)
            .as_type_ref();
        let func_ty = crate::dialect::func::func_sig(&mut ctx, [], [nil_ty]).as_type_ref();
        let func_op_data = OperationDataBuilder::new(loc, "func.func")
            .result(func_ty)
            .region(inner_region)
            .attr("sym_name", Attribute::String(ctx.intern_str("test_fn")))
            .attr("type", Attribute::Type(func_ty))
            .build(&mut ctx);
        let func_op = ctx.create_op(func_op_data);
        let outer_block = ctx.create_block(BlockData {
            location: loc,
            args: vec![],
            ops: smallvec![],
            parent_region: None,
        });
        ctx.push_op(outer_block, func_op);
        let outer_region = ctx.create_region(RegionData {
            location: loc,
            blocks: smallvec![outer_block],
            parent_op: None,
        });

        // Walk with Skip on func.func should not visit inner_op
        let mut found_const = false;
        let _ = walk_region::<()>(&ctx, outer_region, &mut |op| {
            let data = ctx.op(op);
            if data.name.is(&ctx, "func.func") {
                ControlFlow::<(), _>::Continue(WalkAction::Skip)
            } else if data.name.dialect(&ctx) == crate::dialect::arith::DIALECT_NAME {
                found_const = true;
                ControlFlow::Continue(WalkAction::Advance)
            } else {
                ControlFlow::Continue(WalkAction::Advance)
            }
        });

        assert!(!found_const);
    }

    #[test]
    fn reachable_types_include_block_argument_attributes() {
        let mut ctx = IrContext::new();
        let module = crate::parser::parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func @f(%x: core.i32 {k = core.tuple<core.i64>}) -> core.nil {
    func.return
  }
}"#,
        );
        let i64_ty = TypeDataBuilder::new("core.i64").intern(&mut ctx);
        assert!(reachable_types(&ctx, module.op()).contains(&i64_ty));
    }
}
