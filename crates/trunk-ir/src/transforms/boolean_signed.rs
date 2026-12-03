//! Signed `core.i1` arithmetic rewritten to the unsigned operations a
//! backend reads a zero-extended boolean with.
//!
//! A backend holds `core.i1` as 0 or 1, while a signed reading takes its set
//! bit as -1. `divsi`, `remsi`, and `shrsi` of `core.i1` operands have
//! unsigned equivalents with the same results and traps, so a backend that
//! has no signed reading at the declared width rewrites them with
//! [`BooleanSignedArithPattern`] before type conversion widens the operands
//! (see `design/cranelift-backend.md`, "Cranelift 정수보다 좁은 정수", and
//! `design/wasm-backend.md`, "좁은 정수 표현").

use crate::OpName;
use crate::context::IrContext;
use crate::dialect::{arith, core};
use crate::ops::DialectOp;
use crate::refs::OpRef;
use crate::rewrite::{PatternRewriter, RewritePattern};
use crate::types::Attribute;

/// Rewrites `arith.divsi`, `arith.remsi`, and `arith.shrsi` of `core.i1`
/// operands to unsigned operations that compute the same result.
///
/// Signed, a `core.i1` is 0 or -1:
///
/// - `shrsi` fills with the sign bit, so every shift amount leaves the value
///   as it was, and the operation is replaced by its `value`.
/// - `remsi` traps on a zero divisor and is otherwise 0, as `remui` is.
/// - `divsi` traps on a zero divisor and on `-1 / -1`, which overflows, and
///   is otherwise `0 / -1 = 0`. It becomes `divui %a, (%b & ~%a)`, whose
///   divisor is zero exactly when the signed division traps.
pub struct BooleanSignedArithPattern;

impl RewritePattern for BooleanSignedArithPattern {
    fn roots(&self) -> Option<&[OpName]> {
        Some(&[arith::Divsi::NAME, arith::Remsi::NAME, arith::Shrsi::NAME])
    }

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        op: OpRef,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        // Each root declares exactly two operands.
        let operands = ctx.op_operands(op);
        let (lhs, rhs) = (operands[0], operands[1]);
        if !core::I1::matches(ctx, ctx.value_ty(lhs)) {
            return None;
        }
        let loc = ctx.op(op).location;
        if arith::Shrsi::matches(ctx, op) {
            rewriter.erase_op(vec![lhs]);
        } else if arith::Remsi::matches(ctx, op) {
            let remui = arith::Remui::operands(lhs, rhs).build(ctx, loc);
            rewriter.replace_op(remui.op_ref());
        } else {
            let i1_ty = ctx.value_ty(lhs);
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
        }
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
            .add_pattern(BooleanSignedArithPattern)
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
