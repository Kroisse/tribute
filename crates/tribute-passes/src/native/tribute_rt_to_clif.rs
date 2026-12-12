//! Lower tribute_rt dialect operations to clif dialect for native backend.
//!
//! This pass converts boxing/unboxing operations to their native equivalents:
//! - `tribute_rt.box_int` → `clif.call @__tribute_alloc` + `clif.store`
//! - `tribute_rt.unbox_int` → `clif.load`
//! - `tribute_rt.box_nat` → `clif.call @__tribute_alloc` + `clif.store`
//! - `tribute_rt.unbox_nat` → `clif.load`
//! - `tribute_rt.box_float` → `clif.call @__tribute_alloc` + `clif.store`
//! - `tribute_rt.unbox_float` → `clif.load`
//! - `tribute_rt.box_bool` → `clif.call @__tribute_alloc` + `clif.store`
//! - `tribute_rt.unbox_bool` → `clif.load`
//!
//! ## Allocation Strategy
//!
//! Each boxed value is heap-allocated via `__tribute_alloc(size)` behind an
//! 8-byte RC header (refcount + rtti_idx), and the primitive value is stored
//! at payload offset 0.

use tribute_ir::dialect::tribute_rt;
use tribute_ir::dialect::tribute_rt::RC_HEADER_SIZE;
use trunk_ir::OpName;
use trunk_ir::context::IrContext;
use trunk_ir::dialect::clif;
use trunk_ir::dialect::core;
use trunk_ir::ops::DialectOp;
use trunk_ir::refs::{OpRef, TypeRef, ValueRef};
use trunk_ir::rewrite::rewriter::PatternRewriter;
use trunk_ir::rewrite::type_converter::TypeConverter;
use trunk_ir::rewrite::{
    ConversionError, ConversionTarget, Module, OpRewritePattern, PatternApplicator, RewritePattern,
};
use trunk_ir::types::{Location, TypeDataBuilder};

use super::adt_rc_header::rc_allocation;
use super::rtti::{RTTI_BOOL, RTTI_FLOAT, RTTI_INT, RTTI_NAT};

/// Generate boxing operations: allocate + store RC header + store value.
///
/// Returns a list of OpRefs where the last op produces the payload pointer result.
fn box_value(
    ctx: &mut IrContext,
    loc: Location,
    value: ValueRef,
    payload_size: u64,
    rtti_idx: u32,
) -> Vec<OpRef> {
    let ptr_ty = core::Ptr::params().intern(ctx).as_type_ref();
    let i64_ty = core::I64::type_ref(ctx);

    let alloc_size = payload_size
        .checked_add(RC_HEADER_SIZE)
        .expect("allocation size overflow: payload_size + RC_HEADER_SIZE exceeds u64::MAX");
    let alloc_size_i64 = i64::try_from(alloc_size).expect("allocation size does not fit in i64");
    let size_op = clif::Iconst::operands()
        .value(alloc_size_i64)
        .results(i64_ty)
        .build(ctx, loc);
    let mut ops = vec![size_op.op_ref()];
    let payload_ptr = rc_allocation(ctx, loc, size_op.result(ctx), rtti_idx, &mut ops);

    let store_val = clif::Store::operands(value, payload_ptr)
        .offset(0)
        .build(ctx, loc);
    ops.push(store_val.op_ref());

    // Identity pass-through so the last op produces the result.
    // Cranelift will optimize away iadd(ptr, 0).
    let zero_op = clif::Iconst::operands()
        .value(0)
        .results(ptr_ty)
        .build(ctx, loc);
    ops.push(zero_op.op_ref());
    let identity_op = clif::Iadd::operands(payload_ptr, zero_op.result(ctx))
        .results(ptr_ty)
        .build(ctx, loc);
    ops.push(identity_op.op_ref());

    ops
}

/// Lower tribute_rt boxing/unboxing operations to clif dialect.
///
/// This is a partial lowering: only box/unbox operations are converted.
/// `retain`/`release` ops pass through (handled by a future RC lowering pass).
fn lower(
    ctx: &mut IrContext,
    module: Module,
    type_converter: TypeConverter,
) -> Result<(), ConversionError> {
    // Pre-intern types for patterns
    let i32_ty = TypeDataBuilder::new("core.i32").intern(ctx);
    let f64_ty = TypeDataBuilder::new("core.f64").intern(ctx);

    let applicator = PatternApplicator::new(type_converter)
        .add_pattern(BoxPattern::new())
        .add_pattern(UnboxIntPattern { i32_ty })
        .add_pattern(UnboxNatPattern { i32_ty })
        .add_pattern(UnboxFloatPattern { f64_ty })
        .add_pattern(UnboxBoolPattern { i32_ty });

    let target = tribute_rt_to_clif_target();
    applicator
        .with_target(target)
        .apply_partial_conversion(ctx, module, "tribute-rt-to-clif")?;
    Ok(())
}

fn tribute_rt_to_clif_target() -> ConversionTarget {
    ConversionTarget::new()
        .illegal_dialect(tribute_rt::DIALECT_NAME)
        .legal_op("tribute_rt.retain")
        .legal_op("tribute_rt.release")
        .legal_op("tribute_rt.release_moving")
}

// =============================================================================
// Boxing Patterns (primitive → heap pointer)
// =============================================================================

/// Each boxing operation with its payload size in bytes and its RTTI index.
const BOXES: [(OpName, u64, u32); 4] = [
    (tribute_rt::BoxInt::NAME, 4, RTTI_INT),
    (tribute_rt::BoxNat::NAME, 4, RTTI_NAT),
    (tribute_rt::BoxBool::NAME, 4, RTTI_BOOL),
    (tribute_rt::BoxFloat::NAME, 8, RTTI_FLOAT),
];

/// Lowers each operation of [`BOXES`] through [`box_value`].
struct BoxPattern {
    roots: Vec<OpName>,
}

impl BoxPattern {
    fn new() -> Self {
        let roots = BOXES.iter().map(|&(name, ..)| name).collect();
        Self { roots }
    }
}

impl RewritePattern for BoxPattern {
    fn roots(&self) -> Option<&[OpName]> {
        Some(&self.roots)
    }

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        op: OpRef,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let name = ctx.op(op).name;
        let &(_, payload_size, rtti_idx) = BOXES.iter().find(|&&(from, ..)| from == name)?;
        let loc = ctx.op(op).location;
        let value = ctx.op_operands(op)[0];
        let mut ops = box_value(ctx, loc, value, payload_size, rtti_idx);
        let last = ops.pop().unwrap();
        for o in ops {
            rewriter.insert_op(o);
        }
        rewriter.replace_op(last);
        Some(())
    }
}

// =============================================================================
// Unboxing Patterns (heap pointer → primitive)
// =============================================================================

struct UnboxIntPattern {
    i32_ty: TypeRef,
}

impl OpRewritePattern for UnboxIntPattern {
    type Op = tribute_rt::UnboxInt;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        unbox_op: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = unbox_op.op_ref();
        let loc = ctx.op(op).location;
        let value = unbox_op.value(ctx);

        // If the input is already i32, the unbox is a no-op (value was stored raw).
        if ctx.value_ty(value) == self.i32_ty {
            rewriter.erase_op(vec![value]);
            return Some(());
        }

        let load_op = clif::Load::operands(value)
            .offset(0)
            .results(self.i32_ty)
            .build(ctx, loc);
        rewriter.replace_op(load_op.op_ref());
        Some(())
    }
}

struct UnboxNatPattern {
    i32_ty: TypeRef,
}

impl OpRewritePattern for UnboxNatPattern {
    type Op = tribute_rt::UnboxNat;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        unbox_op: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = unbox_op.op_ref();
        let loc = ctx.op(op).location;
        let value = unbox_op.value(ctx);

        if ctx.value_ty(value) == self.i32_ty {
            rewriter.erase_op(vec![value]);
            return Some(());
        }

        let load_op = clif::Load::operands(value)
            .offset(0)
            .results(self.i32_ty)
            .build(ctx, loc);
        rewriter.replace_op(load_op.op_ref());
        Some(())
    }
}

struct UnboxBoolPattern {
    i32_ty: TypeRef,
}

impl OpRewritePattern for UnboxBoolPattern {
    type Op = tribute_rt::UnboxBool;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        unbox_op: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = unbox_op.op_ref();
        let loc = ctx.op(op).location;
        let value = unbox_op.value(ctx);

        if ctx.value_ty(value) == self.i32_ty {
            rewriter.erase_op(vec![value]);
            return Some(());
        }

        let load_op = clif::Load::operands(value)
            .offset(0)
            .results(self.i32_ty)
            .build(ctx, loc);
        rewriter.replace_op(load_op.op_ref());
        Some(())
    }
}

struct UnboxFloatPattern {
    f64_ty: TypeRef,
}

impl OpRewritePattern for UnboxFloatPattern {
    type Op = tribute_rt::UnboxFloat;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        unbox_op: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = unbox_op.op_ref();
        let loc = ctx.op(op).location;
        let value = unbox_op.value(ctx);

        if ctx.value_ty(value) == self.f64_ty {
            rewriter.erase_op(vec![value]);
            return Some(());
        }

        let load_op = clif::Load::operands(value)
            .offset(0)
            .results(self.f64_ty)
            .build(ctx, loc);
        rewriter.replace_op(load_op.op_ref());
        Some(())
    }
}

/// Lowers `tribute_rt` boxing and unboxing to native allocations, loads, and
/// stores.
pub struct TributeRtToClif;

impl trunk_ir::pass::Pass for TributeRtToClif {
    type Target = trunk_ir::dialect::core::Module;

    fn name(&self) -> &'static str {
        "tribute-rt-to-clif"
    }

    fn run(
        &mut self,
        ctx: &mut trunk_ir::context::IrContext,
        target: trunk_ir::dialect::core::Module,
        _analyses: &mut trunk_ir::analysis::AnalysisCache,
    ) -> trunk_ir::pass::PassRunResult {
        let (type_converter, _) = crate::native::type_converter::native_type_converter(ctx);
        lower(ctx, target.into(), type_converter)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use trunk_ir::context::IrContext;
    use trunk_ir::parser::parse_test_module;

    fn run_pass(ir: &str) -> String {
        let mut ctx = IrContext::new();
        let module = parse_test_module(&mut ctx, ir);
        let (tc, _) = crate::native::type_converter::native_type_converter(&mut ctx);
        lower(&mut ctx, module, tc).unwrap();
        module.op().display(&ctx).to_string()
    }

    #[test]
    fn test_box_and_unbox_to_clif() {
        for (kind, scalar) in [
            ("int", "core.i32"),
            ("float", "core.f64"),
            ("nat", "core.i32"),
            ("bool", "core.i32"),
        ] {
            let boxed = run_pass(&format!(
                r#"core.module @test {{
  func.func @f(%0: {scalar}) -> core.ptr {{
    %1 = "tribute_rt.box_{kind}"(%0) : core.ptr
    func.return %1
  }}
}}"#
            ));
            insta::assert_snapshot!(format!("box_{kind}_to_clif"), boxed);

            let unboxed = run_pass(&format!(
                r#"core.module @test {{
  func.func @f(%0: core.ptr) -> {scalar} {{
    %1 = "tribute_rt.unbox_{kind}"(%0) : {scalar}
    func.return %1
  }}
}}"#
            ));
            insta::assert_snapshot!(format!("unbox_{kind}_to_clif"), unboxed);
        }
    }

    #[test]
    fn test_retain_release_pass_through() {
        let mut ctx = IrContext::new();
        let ir = r#"core.module @test {
  func.func @f(%0: core.ptr) -> core.ptr {
    %1 = tribute_rt.retain %0 : core.ptr
    tribute_rt.release %0 {alloc_size = 0}
    func.return %1
  }
}"#;
        let module = parse_test_module(&mut ctx, ir);
        let (tc, _) = crate::native::type_converter::native_type_converter(&mut ctx);
        lower(&mut ctx, module, tc).unwrap();

        let output = module.op().display(&ctx).to_string();
        assert!(
            output.contains("tribute_rt.retain"),
            "retain should be preserved"
        );
        assert!(
            output.contains("tribute_rt.release"),
            "release should be preserved"
        );
    }
}
