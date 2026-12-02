//! Lower intrinsic operator calls to arith dialect operations.
//!
//! This pass transforms `func.call @"std::Int::(+)"(a, b)` → `arith.addi(a, b)`, etc.
//! It runs in the shared pipeline before backend-specific lowering, handling
//! arithmetic and comparison intrinsics declared in the prelude for Int, Nat, and Float.
//!
//! A declaration is selected by its verified compiler intrinsic identity and
//! complete signature. An operator may also be a first-class value, so a
//! declaration referenced other than as the callee of a lowered call stays
//! valid: a declaration with a body gets the `arith` implementation, and a
//! bodyless one keeps its `abi = "intrinsic"` binding without the identity.
//! A bodyless declaration nothing else references is removed.

use tribute_ir::dialect::tribute_control::COMPILER_INTRINSIC_ATTR;
use trunk_ir::analysis::AnalysisCache;
use trunk_ir::context::{BlockArgData, BlockData, IrContext, RegionData};
use trunk_ir::dialect::{arith, core, func};
use trunk_ir::ops::DialectType;
use trunk_ir::pass::{Pass, PassRunResult};
use trunk_ir::refs::{OpRef, TypeRef, ValueRef};
use trunk_ir::rewrite::PatternRewriter;
use trunk_ir::types::Location;

use crate::intrinsic_lowering::{IntrinsicLowering, lower_intrinsics};

/// Lowers intrinsic arithmetic and comparison calls to `arith` operations and
/// gives intrinsic declarations a body.
pub struct LowerIntrinsicToArith;

impl Pass for LowerIntrinsicToArith {
    type Target = core::Module;

    fn name(&self) -> &'static str {
        "lower-intrinsic-to-arith"
    }

    fn run(
        &mut self,
        ctx: &mut IrContext,
        target: core::Module,
        _analyses: &mut AnalysisCache,
    ) -> PassRunResult {
        lower_intrinsics(self, ctx, target.into())?;
        Ok(())
    }
}

/// A binary `arith` operation.
#[derive(Clone, Copy)]
pub(crate) enum BinaryOp {
    Addi,
    Subi,
    Muli,
    Divsi,
    Remsi,
    Divui,
    Remui,
    Addf,
    Subf,
    Mulf,
    Divf,
}

/// What kind of arith operation to emit.
#[derive(Clone, Copy)]
pub(crate) enum ArithMapping {
    /// Binary arithmetic: addi, addf, subi, etc.
    Binary(BinaryOp),
    /// Integer comparison with predicate.
    CmpI(arith::CmpiPredicate),
    /// Float comparison with predicate.
    CmpF(arith::CmpfPredicate),
}

impl ArithMapping {
    /// The `arith` lowering of the arithmetic intrinsic `identity`.
    fn from_identity(identity: &str) -> Option<Self> {
        use arith::CmpfPredicate as F;
        use arith::CmpiPredicate as I;
        let (owner, operator) = identity.strip_prefix("std::")?.split_once("::")?;
        Some(match (owner, operator) {
            ("Int" | "Nat", "+") => Self::Binary(BinaryOp::Addi),
            ("Int" | "Nat", "-") => Self::Binary(BinaryOp::Subi),
            ("Int" | "Nat", "*") => Self::Binary(BinaryOp::Muli),
            ("Int", "/") => Self::Binary(BinaryOp::Divsi),
            ("Int", "%") => Self::Binary(BinaryOp::Remsi),
            ("Nat", "/") => Self::Binary(BinaryOp::Divui),
            ("Nat", "%") => Self::Binary(BinaryOp::Remui),
            ("Int" | "Nat", "==") => Self::CmpI(I::Eq),
            ("Int" | "Nat", "!=") => Self::CmpI(I::Ne),
            ("Int", "<") => Self::CmpI(I::Slt),
            ("Int", "<=") => Self::CmpI(I::Sle),
            ("Int", ">") => Self::CmpI(I::Sgt),
            ("Int", ">=") => Self::CmpI(I::Sge),
            ("Nat", "<") => Self::CmpI(I::Ult),
            ("Nat", "<=") => Self::CmpI(I::Ule),
            ("Nat", ">") => Self::CmpI(I::Ugt),
            ("Nat", ">=") => Self::CmpI(I::Uge),
            ("Float", "+") => Self::Binary(BinaryOp::Addf),
            ("Float", "-") => Self::Binary(BinaryOp::Subf),
            ("Float", "*") => Self::Binary(BinaryOp::Mulf),
            ("Float", "/") => Self::Binary(BinaryOp::Divf),
            ("Float", "==") => Self::CmpF(F::Oeq),
            ("Float", "!=") => Self::CmpF(F::Une),
            ("Float", "<") => Self::CmpF(F::Olt),
            ("Float", "<=") => Self::CmpF(F::Ole),
            ("Float", ">") => Self::CmpF(F::Ogt),
            ("Float", ">=") => Self::CmpF(F::Oge),
            _ => return None,
        })
    }

    fn is_float(self) -> bool {
        matches!(
            self,
            Self::Binary(BinaryOp::Addf | BinaryOp::Subf | BinaryOp::Mulf | BinaryOp::Divf)
                | Self::CmpF(_)
        )
    }

    /// Whether `ty` is the complete signature of this operation:
    /// `(core.i32, core.i32)` or `(core.f64, core.f64)` to the operand type
    /// or, for a comparison, `core.i1`.
    fn exact_signature(self, ctx: &IrContext, ty: TypeRef) -> bool {
        let Some(function) = func::FuncSig::from_type_ref(ctx, ty) else {
            return false;
        };
        let (&[left, right], Some(result)) = (function.inputs(ctx), function.single_result(ctx))
        else {
            return false;
        };
        let operand = if self.is_float() {
            core::F64::matches(ctx, left)
        } else {
            core::I32::matches(ctx, left)
        };
        let result = match self {
            Self::Binary(_) => result == left,
            Self::CmpI(_) | Self::CmpF(_) => core::I1::matches(ctx, result),
        };
        left == right && operand && result
    }

    fn build(self, ctx: &mut IrContext, loc: Location, lhs: ValueRef, rhs: ValueRef) -> OpRef {
        match self {
            Self::Binary(op) => match op {
                BinaryOp::Addi => arith::Addi::operands(lhs, rhs).build(ctx, loc).op_ref(),
                BinaryOp::Subi => arith::Subi::operands(lhs, rhs).build(ctx, loc).op_ref(),
                BinaryOp::Muli => arith::Muli::operands(lhs, rhs).build(ctx, loc).op_ref(),
                BinaryOp::Divsi => arith::Divsi::operands(lhs, rhs).build(ctx, loc).op_ref(),
                BinaryOp::Remsi => arith::Remsi::operands(lhs, rhs).build(ctx, loc).op_ref(),
                BinaryOp::Divui => arith::Divui::operands(lhs, rhs).build(ctx, loc).op_ref(),
                BinaryOp::Remui => arith::Remui::operands(lhs, rhs).build(ctx, loc).op_ref(),
                BinaryOp::Addf => arith::Addf::operands(lhs, rhs).build(ctx, loc).op_ref(),
                BinaryOp::Subf => arith::Subf::operands(lhs, rhs).build(ctx, loc).op_ref(),
                BinaryOp::Mulf => arith::Mulf::operands(lhs, rhs).build(ctx, loc).op_ref(),
                BinaryOp::Divf => arith::Divf::operands(lhs, rhs).build(ctx, loc).op_ref(),
            },
            Self::CmpI(predicate) => arith::Cmpi::operands(lhs, rhs)
                .predicate(predicate)
                .build(ctx, loc)
                .op_ref(),
            Self::CmpF(predicate) => arith::Cmpf::operands(lhs, rhs)
                .predicate(predicate)
                .build(ctx, loc)
                .op_ref(),
        }
    }
}

impl IntrinsicLowering for LowerIntrinsicToArith {
    type Intrinsic = ArithMapping;

    const FAMILY: &'static str = "arithmetic";

    const KEEPS_OTHER_REFERENCES: bool = true;

    fn classify(
        &self,
        ctx: &IrContext,
        function: func::Func,
        identity: &str,
    ) -> Option<ArithMapping> {
        let mapping = ArithMapping::from_identity(identity)?;
        mapping
            .exact_signature(ctx, function.r#type(ctx))
            .then_some(mapping)
    }

    fn accepts_call(&self, ctx: &IrContext, call: func::Call, _: ArithMapping) -> bool {
        let op = call.op_ref();
        ctx.op_operands(op).len() == 2 && ctx.op_results(op).len() == 1
    }

    fn lower_call(
        &self,
        ctx: &mut IrContext,
        call: func::Call,
        mapping: ArithMapping,
        rewriter: &mut PatternRewriter<'_>,
    ) {
        let op = call.op_ref();
        let &[lhs, rhs] = ctx.op_operands(op) else {
            unreachable!("`accepts_call` checked the operands");
        };
        let lowered = mapping.build(ctx, ctx.op(op).location, lhs, rhs);
        rewriter.replace_op(lowered);
    }

    /// A declaration with a body gets the `arith` implementation, so it works
    /// as a first-class value, and drops `abi = "intrinsic"` so the backend
    /// treats it as a normal function. A bodyless declaration still
    /// referenced keeps its binding without the identity, of which this pass
    /// is the last reader; an unreferenced one is removed.
    fn lower_declaration(
        &self,
        ctx: &mut IrContext,
        function: func::Func,
        mapping: ArithMapping,
        referenced: bool,
        rewriter: &mut PatternRewriter<'_>,
    ) {
        let op = function.op_ref();
        let loc = ctx.op(op).location;
        let func_ty = function.r#type(ctx);
        let sym_name = function.sym_name_ref(ctx);
        let replacement = match ctx.op_region(op, 0) {
            Some(old_body) => {
                let body = arith_body(ctx, loc, func_ty, mapping);
                ctx.detach_region(old_body);
                func::Func::operands()
                    .sym_name(sym_name)
                    .r#type(func_ty)
                    .regions(body)
                    .build(ctx, loc)
            }
            None if referenced => {
                let mut attributes = ctx.op(op).attributes.clone();
                attributes.view_mut(ctx).remove(COMPILER_INTRINSIC_ATTR);
                let declaration = func::Func::operands()
                    .sym_name(sym_name)
                    .r#type(func_ty)
                    .regions(None)
                    .build(ctx, loc);
                ctx.op_mut(declaration.op_ref()).attributes = attributes;
                declaration
            }
            None => {
                rewriter.erase_op(vec![]);
                return;
            }
        };
        rewriter.replace_op(replacement.op_ref());
    }
}

/// A body that applies `mapping` to the parameters of the signature `func_ty`
/// and returns the result.
fn arith_body(
    ctx: &mut IrContext,
    loc: Location,
    func_ty: TypeRef,
    mapping: ArithMapping,
) -> trunk_ir::refs::RegionRef {
    let function = func::FuncSig::from_type_ref(ctx, func_ty)
        .expect("`classify` checked the declaration's signature");
    let args = function
        .inputs(ctx)
        .iter()
        .map(|&ty| BlockArgData {
            ty,
            attrs: Default::default(),
        })
        .collect();
    let block = ctx.create_block(BlockData {
        location: loc,
        args,
        ops: Default::default(),
        parent_region: None,
    });
    let &[lhs, rhs] = ctx.block_args(block) else {
        unreachable!("`classify` checked the declaration's signature");
    };
    let result = mapping.build(ctx, loc, lhs, rhs);
    ctx.push_op(block, result);
    let value = ctx.op_results(result)[0];
    let ret = func::Return::operands([value]).build(ctx, loc);
    ctx.push_op(block, ret.op_ref());
    ctx.create_region(RegionData {
        location: loc,
        blocks: trunk_ir::smallvec::smallvec![block],
        parent_op: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use trunk_ir::ops::DialectOp;
    use trunk_ir::parser::parse_test_module;

    fn lower(input: &str) -> String {
        let mut ctx = IrContext::new();
        let module = parse_test_module(&mut ctx, input);
        let core = core::Module::from_op(&ctx, module.op()).expect("core.module");
        LowerIntrinsicToArith
            .run(&mut ctx, core, &mut Default::default())
            .unwrap();
        module.op().display(&ctx).to_string()
    }

    fn assert_unchanged(input: &str) {
        let mut ctx = IrContext::new();
        let before = parse_test_module(&mut ctx, input)
            .op()
            .display(&ctx)
            .to_string();
        assert_eq!(lower(input), before);
    }

    #[test]
    fn intrinsic_decl_gets_real_body() {
        let output = lower(
            r#"
            core.module @test {
                func.func @"std::Nat::+"(%0: core.i32, %1: core.i32) -> core.i32
                    attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::Nat::+"} {
                ^bb0:
                    func.unreachable
                }
            }
        "#,
        );
        insta::assert_snapshot!(output, @r#"
        core.module @test {
          func.func @"std::Nat::+"(%0: core.i32, %1: core.i32) -> core.i32 {
              %2 = arith.addi %0, %1 : core.i32
              func.return %2
          }
        }
        "#);
    }

    #[test]
    fn intrinsic_cmpi_gets_real_body() {
        let output = lower(
            r#"
            core.module @test {
                func.func @"std::Int::=="(%0: core.i32, %1: core.i32) -> core.i1
                    attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::Int::=="} {
                ^bb0:
                    func.unreachable
                }
            }
        "#,
        );
        insta::assert_snapshot!(output, @r#"
        core.module @test {
          func.func @"std::Int::=="(%0: core.i32, %1: core.i32) -> core.i1 {
              %2 = arith.cmpi eq, %0, %1 : core.i32
              func.return %2
          }
        }
        "#);
    }

    #[test]
    fn unreferenced_bodyless_intrinsic_decl_is_removed() {
        let output = lower(
            r#"
            core.module @test {
                func.func @"std::Nat::+"(%0: core.i32, %1: core.i32) -> core.i32
                    attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::Nat::+"}
                func.func @caller(%0: core.i32, %1: core.i32) -> core.i32 {
                ^bb0:
                    %2 = func.call @"std::Nat::+"(%0, %1) : (core.i32, core.i32) -> core.i32
                    func.return %2
                }
            }
        "#,
        );
        insta::assert_snapshot!(output, @"
        core.module @test {
          func.func @caller(%0: core.i32, %1: core.i32) -> core.i32 {
              %2 = arith.addi %0, %1 : core.i32
              func.return %2
          }
        }
        ");
    }

    #[test]
    fn referenced_bodyless_intrinsic_decl_keeps_binding_and_consumes_identity() {
        let output = lower(
            r#"
            core.module @test {
                func.func @"std::Nat::+"(%0: core.i32, %1: core.i32) -> core.i32
                    attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::Nat::+"}
                func.func @user() -> func.func_sig<(core.i32, core.i32) -> core.i32> {
                ^bb0:
                    %f = func.constant @"std::Nat::+" : (core.i32, core.i32) -> core.i32
                    func.return %f
                }
            }
        "#,
        );
        insta::assert_snapshot!(output, @r#"
        core.module @test {
          func.func @"std::Nat::+"(%arg0: core.i32, %arg1: core.i32) -> core.i32 attributes {abi = "intrinsic"}
          func.func @user() -> func.func_sig<(core.i32, core.i32) -> core.i32> {
              %0 = func.constant @"std::Nat::+" : (core.i32, core.i32) -> core.i32
              func.return %0
          }
        }
        "#);
    }

    #[test]
    fn same_identity_with_wrong_complete_signature_is_not_lowered() {
        assert_unchanged(
            r#"
            core.module @test {
                func.func @"std::Nat::+"(%0: core.f64, %1: core.f64) -> core.f64
                    attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::Nat::+"} {
                ^bb0:
                    func.unreachable
                }
            }
        "#,
        );
    }

    #[test]
    fn same_spelled_unregistered_declaration_is_not_lowered() {
        assert_unchanged(
            r#"
            core.module @test {
                func.func @"std::Nat::+"(%0: core.i32, %1: core.i32) -> core.i32
                    attributes {abi = "intrinsic"} {
                ^bb0:
                    func.return %0
                }
                func.func @caller(%0: core.i32, %1: core.i32) -> core.i32 {
                ^bb0:
                    %2 = func.call @"std::Nat::+"(%0, %1) : (core.i32, core.i32) -> core.i32
                    func.return %2
                }
            }
        "#,
        );
    }

    #[test]
    fn direct_calls_still_rewritten() {
        let output = lower(
            r#"
            core.module @test {
                func.func @"std::Nat::+"(%0: core.i32, %1: core.i32) -> core.i32
                    attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::Nat::+"} {
                ^bb0:
                    func.unreachable
                }
                func.func @caller(%0: core.i32, %1: core.i32) -> core.i32 {
                ^bb0:
                    %2 = func.call @"std::Nat::+"(%0, %1) : (core.i32, core.i32) -> core.i32
                    func.return %2
                }
            }
        "#,
        );
        insta::assert_snapshot!(output, @r#"
        core.module @test {
          func.func @"std::Nat::+"(%0: core.i32, %1: core.i32) -> core.i32 {
              %2 = arith.addi %0, %1 : core.i32
              func.return %2
          }
          func.func @caller(%0: core.i32, %1: core.i32) -> core.i32 {
              %2 = arith.addi %0, %1 : core.i32
              func.return %2
          }
        }
        "#);
    }

    #[test]
    fn maps_signedness_and_float_operators() {
        for (identity, expected) in [
            ("std::Int::/", "arith.divsi"),
            ("std::Nat::/", "arith.divui"),
            ("std::Int::<", "arith.cmpi slt"),
            ("std::Nat::<", "arith.cmpi ult"),
            ("std::Float::!=", "arith.cmpf une"),
        ] {
            let float = identity.starts_with("std::Float");
            let operand = if float { "core.f64" } else { "core.i32" };
            let result = if expected.contains("cmp") {
                "core.i1"
            } else {
                operand
            };
            let output = lower(&format!(
                r#"core.module @test {{
  func.func @"{identity}"(%0: {operand}, %1: {operand}) -> {result} attributes {{abi = "intrinsic", tribute.compiler_intrinsic = "{identity}"}}
  func.func @caller(%0: {operand}, %1: {operand}) -> {result} {{
    %2 = func.call @"{identity}"(%0, %1) : ({operand}, {operand}) -> {result}
    func.return %2
  }}
}}"#
            ));
            assert!(output.contains(expected), "{identity}: {output}");
        }
        assert!(ArithMapping::from_identity("std::Float::%").is_none());
        assert!(ArithMapping::from_identity("std::String::+").is_none());
    }
}
