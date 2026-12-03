//! Signed `core.i1` arithmetic rewritten to the unsigned operations a
//! backend reads a zero-extended boolean with.
//!
//! A backend holds `core.i1` as 0 or 1, while a signed reading takes its set
//! bit as -1. `divsi`, `remsi`, and `shrsi` of `core.i1` operands have
//! unsigned equivalents with the same results and traps, so a backend that
//! has no signed reading at the declared width rewrites them with
//! [`BooleanDivsiPattern`], [`BooleanRemsiPattern`], and
//! [`BooleanShrsiPattern`] before type conversion widens the operands (see
//! `design/cranelift-backend.md`, "Cranelift 정수보다 좁은 정수", and
//! `design/wasm-backend.md`, "좁은 정수 표현").

use crate::context::IrContext;
use crate::dialect::{arith, core};
use crate::rewrite::{OpRewritePattern, PatternRewriter};
use crate::types::Attribute;

/// Rewrites `arith.divsi` of `core.i1` operands to `divui %a, (%b & ~%a)`.
///
/// Signed, a `core.i1` is 0 or -1, so the division traps on a zero divisor
/// and on `-1 / -1`, which overflows, and is otherwise `0 / -1 = 0`. The
/// `divui` divisor is zero exactly when the signed division traps.
pub struct BooleanDivsiPattern;

impl OpRewritePattern for BooleanDivsiPattern {
    type Op = arith::Divsi;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        divsi: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let (lhs, rhs) = (divsi.lhs(ctx), divsi.rhs(ctx));
        let i1_ty = ctx.value_ty(lhs);
        if !core::I1::matches(ctx, i1_ty) {
            return None;
        }
        let loc = ctx.op(divsi.op_ref()).location;
        let ones = arith::Constant::operands()
            .value(Attribute::Bool(true))
            .results(i1_ty)
            .build(ctx, loc);
        let not_lhs = arith::Xori::operands(lhs, ones.result(ctx)).build(ctx, loc);
        let divisor = arith::Andi::operands(rhs, not_lhs.result(ctx)).build(ctx, loc);
        let divui = arith::Divui::operands(lhs, divisor.result(ctx)).build(ctx, loc);
        rewriter.insert_op(ones.op_ref());
        rewriter.insert_op(not_lhs.op_ref());
        rewriter.insert_op(divisor.op_ref());
        rewriter.replace_op(divui.op_ref());
        Some(())
    }
}

/// Rewrites `arith.remsi` of `core.i1` operands to `arith.remui`.
///
/// Signed, a `core.i1` is 0 or -1, so the remainder traps on a zero divisor
/// and is otherwise 0, as `remui` is.
pub struct BooleanRemsiPattern;

impl OpRewritePattern for BooleanRemsiPattern {
    type Op = arith::Remsi;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        remsi: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let (lhs, rhs) = (remsi.lhs(ctx), remsi.rhs(ctx));
        if !core::I1::matches(ctx, ctx.value_ty(lhs)) {
            return None;
        }
        let loc = ctx.op(remsi.op_ref()).location;
        let remui = arith::Remui::operands(lhs, rhs).build(ctx, loc);
        rewriter.replace_op(remui.op_ref());
        Some(())
    }
}

/// Replaces `arith.shrsi` of a `core.i1` with its `value`.
///
/// Signed, a `core.i1` is 0 or -1, and an arithmetic shift fills with the
/// sign bit, so every shift amount leaves the value as it was.
pub struct BooleanShrsiPattern;

impl OpRewritePattern for BooleanShrsiPattern {
    type Op = arith::Shrsi;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        shrsi: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let value = shrsi.value(ctx);
        if !core::I1::matches(ctx, ctx.value_ty(value)) {
            return None;
        }
        rewriter.erase_op(vec![value]);
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_test_module;
    use crate::rewrite::{Module, TypeConverter};

    fn rewrite(ir: &str) -> String {
        let mut ctx = IrContext::new();
        let module: Module = parse_test_module(&mut ctx, ir);
        crate::rewrite::PatternApplicator::new(TypeConverter::new())
            .add_pattern(BooleanDivsiPattern)
            .add_pattern(BooleanRemsiPattern)
            .add_pattern(BooleanShrsiPattern)
            .apply_partial(&mut ctx, module);
        module.op().display(&ctx).to_string()
    }

    #[test]
    fn signed_boolean_arithmetic_becomes_unsigned() {
        let output = rewrite(
            r#"core.module @test {
  func.func @f(%a: core.i1, %b: core.i1) -> core.i1 {
    %d = arith.divsi %a, %b : core.i1
    %r = arith.remsi %d, %b : core.i1
    %s = arith.shrsi %r, %b : core.i1
    func.return %s
  }
}"#,
        );
        insta::assert_snapshot!(output);
    }

    #[test]
    fn wider_integers_are_left_signed() {
        let output = rewrite(
            r#"core.module @test {
  func.func @f(%a: core.i8, %b: core.i8) -> core.i8 {
    %d = arith.divsi %a, %b : core.i8
    %r = arith.remsi %d, %b : core.i8
    %s = arith.shrsi %r, %b : core.i8
    func.return %s
  }
}"#,
        );
        assert!(output.contains("arith.divsi"), "{output}");
        assert!(output.contains("arith.remsi"), "{output}");
        assert!(output.contains("arith.shrsi"), "{output}");
    }
}
