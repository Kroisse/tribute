//! Lower arith dialect operations to wasm dialect (arena IR).
//!
//! This pass converts arithmetic operations to their wasm equivalents:
//! - `arith.constant` -> `wasm.{i32,i64,f32,f64}_const`
//! - `core.nil_value` -> `wasm.nop`
//! - `arith.{add,sub,mul,div,rem}` -> `wasm.{type}_{op}`
//! - `arith.cmp_*` -> `wasm.{type}_{cmp}`
//! - `arith.neg` -> `wasm.{f32,f64}_neg` or 0 - x for integers
//! - `arith.{andi,ori,xori,shli,shrsi,shrui}` -> `wasm.i{32,64}_{op}`
//! - `arith.{extsi,extui,trunci,sitofp,uitofp,fptosi,fptoui,extf,truncf}` ->
//!   the wasm conversion with the same signedness
//! - operations on `core.index` -> the same operations on `core.i32`, the
//!   Wasm index width, between unrealized casts

use trunk_ir::OpName;

use trunk_ir::context::{IrContext, OperationDataBuilder};
use trunk_ir::dialect::arith;
use trunk_ir::dialect::core::{self, FloatLike, IntegerLike};
use trunk_ir::dialect::wasm as wasm_dialect;
use trunk_ir::ops::DialectOp;
use trunk_ir::refs::{OpRef, TypeRef};
use trunk_ir::rewrite::{
    Module, OpRewritePattern, PatternApplicator, PatternRewriter, RewritePattern, TypeConverter,
};
use trunk_ir::transforms::boolean_signed::{
    BooleanDivsiPattern, BooleanRemsiPattern, BooleanShrsiPattern,
};
use trunk_ir::types::Attribute;

/// Lower arith dialect to wasm dialect using arena IR.
///
/// The `type_converter` parameter allows language-specific backends to provide
/// their own type conversion rules.
pub fn lower(ctx: &mut IrContext, module: Module, type_converter: TypeConverter) {
    // Signed boolean arithmetic becomes the unsigned arithmetic that reads
    // a `core.i1` held as 0 or 1.
    PatternApplicator::new(TypeConverter::new())
        .add_pattern(BooleanDivsiPattern)
        .add_pattern(BooleanRemsiPattern)
        .add_pattern(BooleanShrsiPattern)
        .apply_partial(ctx, module);
    let applicator = PatternApplicator::new(type_converter)
        .add_pattern(ArithIndexPattern)
        .add_pattern(ArithConstPattern)
        .add_pattern(NilValuePattern)
        .add_pattern(ArithBinOpPattern)
        .add_pattern(ArithCmpPattern)
        .add_pattern(ArithNegPattern)
        .add_pattern(ArithBitwisePattern)
        .add_pattern(ArithConversionPattern);
    applicator.apply_partial(ctx, module);
}

/// Pattern for `arith` operations on `core.index`.
///
/// A Wasm index is an `i32`. The operation is rebuilt on `core.i32`, with
/// its index operands and results passed through unrealized casts, and an
/// index cast becomes the `i32` extension or truncation it denotes. The
/// rebuilt operations lower like any other.
struct ArithIndexPattern;

impl RewritePattern for ArithIndexPattern {
    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        op: OpRef,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        if ctx.op(op).name.dialect(ctx) != arith::DIALECT_NAME {
            return None;
        }
        let operands = ctx.op_operands(op).to_vec();
        let result_types = ctx.op_result_types(op).to_vec();
        let has_index = operands
            .iter()
            .map(|&value| ctx.value_ty(value))
            .chain(result_types.iter().copied())
            .any(|ty| core::Index::matches(ctx, ty));
        if !has_index {
            return None;
        }
        let loc = ctx.op(op).location;
        let i32_ty = intern_i32_type(ctx);
        let to_i32 = |ctx: &IrContext, ty| {
            if core::Index::matches(ctx, ty) {
                i32_ty
            } else {
                ty
            }
        };
        let operands: Vec<_> = operands
            .into_iter()
            .map(|value| {
                if !core::Index::matches(ctx, ctx.value_ty(value)) {
                    return value;
                }
                let cast = core::UnrealizedConversionCast::operands(value)
                    .results(i32_ty)
                    .build(ctx, loc);
                rewriter.insert_op(cast.op_ref());
                cast.result(ctx)
            })
            .collect();
        let results: Vec<_> = if let Some(signed) = index_cast_signedness(ctx, op) {
            let &[operand] = operands.as_array()?;
            let dst_ty = to_i32(ctx, result_types[0]);
            let (Some(src), Some(dst)) = (
                IntegerLike::width(ctx, ctx.value_ty(operand)),
                IntegerLike::width(ctx, dst_ty),
            ) else {
                return None;
            };
            let converted = if src == dst {
                operand
            } else {
                let conversion = if dst < src {
                    arith::Trunci::operands(operand)
                        .results(dst_ty)
                        .build(ctx, loc)
                        .op_ref()
                } else if signed {
                    arith::Extsi::operands(operand)
                        .results(dst_ty)
                        .build(ctx, loc)
                        .op_ref()
                } else {
                    arith::Extui::operands(operand)
                        .results(dst_ty)
                        .build(ctx, loc)
                        .op_ref()
                };
                rewriter.insert_op(conversion);
                ctx.op_results(conversion)[0]
            };
            vec![converted]
        } else {
            let result_types: Vec<_> = result_types.iter().map(|&ty| to_i32(ctx, ty)).collect();
            let mut data = OperationDataBuilder::new(loc, ctx.op(op).name)
                .operands(operands)
                .results(result_types)
                .build(ctx);
            data.attributes = ctx.op(op).attributes.clone();
            let rebuilt = ctx.create_op(data);
            rewriter.insert_op(rebuilt);
            ctx.op_results(rebuilt).to_vec()
        };
        let original_types = ctx.op_result_types(op).to_vec();
        let values = results
            .into_iter()
            .zip(original_types)
            .map(|(value, ty)| {
                if ctx.value_ty(value) == ty {
                    return value;
                }
                let cast = core::UnrealizedConversionCast::operands(value)
                    .results(ty)
                    .build(ctx, loc);
                rewriter.insert_op(cast.op_ref());
                cast.result(ctx)
            })
            .collect();
        rewriter.erase_op(values);
        Some(())
    }
}

/// Whether `op` is `arith.index_cast` (`true`) or `arith.index_castui`
/// (`false`).
fn index_cast_signedness(ctx: &IrContext, op: OpRef) -> Option<bool> {
    if arith::IndexCast::matches(ctx, op) {
        Some(true)
    } else if arith::IndexCastui::matches(ctx, op) {
        Some(false)
    } else {
        None
    }
}

/// Pattern for `core.nil_value` -> `wasm.nop`
///
/// Nil has no Wasm representation; its value is a placeholder.
struct NilValuePattern;

impl OpRewritePattern for NilValuePattern {
    type Op = core::NilValue;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        nil_value: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = nil_value.op_ref();
        let result_ty = ctx.op_result_types(op)[0];
        let loc = ctx.op(op).location;
        let nop = wasm_dialect::Nop::operands()
            .results(result_ty)
            .build(ctx, loc);
        rewriter.replace_op(nop.op_ref());
        Some(())
    }
}

/// Pattern for `arith.constant` -> `wasm.{type}_const`
struct ArithConstPattern;

impl OpRewritePattern for ArithConstPattern {
    type Op = arith::Constant;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        const_op: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = const_op.op_ref();
        let result_types = ctx.op_result_types(op);
        let &result_ty = result_types.first()?;

        let type_name = type_suffix(ctx, result_ty)?;

        let loc = ctx.op(op).location;
        let value = const_op.value(ctx);

        let new_op_ref = match type_name {
            "i32" => match value {
                Attribute::Int(v) => {
                    let v = rewriter.require(
                        i32::try_from(v)
                            .ok()
                            .or_else(|| u32::try_from(v).ok().map(|v| v as i32)),
                        "integer constant does not fit in 32 bits",
                    )?;
                    let v = if is_bool(ctx, result_ty) { v & 1 } else { v };
                    wasm_dialect::I32Const::operands()
                        .value(v)
                        .results(result_ty)
                        .build(ctx, loc)
                        .op_ref()
                }
                Attribute::Bool(b) => wasm_dialect::I32Const::operands()
                    .value(if b { 1 } else { 0 })
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => {
                    return rewriter
                        .no_match(format!("expected Int or Bool for i32, got {value:?}"));
                }
            },
            "i64" => {
                let Attribute::Int(v) = value else {
                    return rewriter.no_match(format!("expected Int for i64, got {value:?}"));
                };
                let v = rewriter.require(
                    i64::try_from(v)
                        .ok()
                        .or_else(|| u64::try_from(v).ok().map(|v| v as i64)),
                    "integer constant does not fit in 64 bits",
                )?;
                wasm_dialect::I64Const::operands()
                    .value(v)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref()
            }
            "f32" => {
                let Attribute::FloatBits(v) = value else {
                    return rewriter.no_match(format!("expected FloatBits for f32, got {value:?}"));
                };
                wasm_dialect::F32Const::operands()
                    .value(f32::from_bits(v as u32))
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref()
            }
            "f64" => {
                let Attribute::FloatBits(v) = value else {
                    return rewriter.no_match(format!("expected FloatBits for f64, got {value:?}"));
                };
                wasm_dialect::F64Const::operands()
                    .value(f64::from_bits(v))
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref()
            }
            _ => return rewriter.no_match(format!("unsupported type suffix '{type_name}'")),
        };

        rewriter.replace_op(new_op_ref);
        Some(())
    }
}

/// Pattern for `arith.{addi,addf,subi,...}` -> `wasm.{type}_{op}`
struct ArithBinOpPattern;

impl RewritePattern for ArithBinOpPattern {
    fn roots(&self) -> Option<&[OpName]> {
        Some(&[
            arith::Addi::NAME,
            arith::Subi::NAME,
            arith::Muli::NAME,
            arith::Divsi::NAME,
            arith::Divui::NAME,
            arith::Remsi::NAME,
            arith::Remui::NAME,
            arith::Addf::NAME,
            arith::Subf::NAME,
            arith::Mulf::NAME,
            arith::Divf::NAME,
        ])
    }

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        op: OpRef,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let data = ctx.op(op);
        if data.name.dialect(ctx) != arith::DIALECT_NAME {
            return None;
        }

        let result_types = ctx.op_result_types(op);
        let &result_ty = result_types.first()?;
        let operands = ctx.op_operands(op).to_vec();
        let (Some(&lhs), Some(&rhs)) = (operands.first(), operands.get(1)) else {
            return None;
        };
        let suffix = type_suffix(ctx, result_ty)?;
        let loc = ctx.op(op).location;
        let name = data.name;
        // Division reads the unspecified upper bits of a narrow integer.
        rewriter.ensure(
            !(is_narrow(ctx, result_ty)
                && [
                    arith::Divsi::NAME,
                    arith::Divui::NAME,
                    arith::Remsi::NAME,
                    arith::Remui::NAME,
                ]
                .contains(&name)),
            "division of a narrow integer is not lowered",
        )?;

        let new_op = if name == arith::Addi::NAME {
            match suffix {
                // `wasm.i32_add` is declared on `core.i32` and infers that
                // result. Narrower integers have no defined wrap-around
                // representation here, so they stay unlowered.
                "i32" if core::I32::matches(ctx, result_ty) => {
                    wasm_dialect::I32Add::operands(lhs, rhs)
                        .build(ctx, loc)
                        .op_ref()
                }
                "i64" => wasm_dialect::I64Add::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => return None,
            }
        } else if name == arith::Addf::NAME {
            match suffix {
                "f32" => wasm_dialect::F32Add::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                "f64" => wasm_dialect::F64Add::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => return None,
            }
        } else if name == arith::Subi::NAME {
            match suffix {
                "i32" => wasm_dialect::I32Sub::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                "i64" => wasm_dialect::I64Sub::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => return None,
            }
        } else if name == arith::Subf::NAME {
            match suffix {
                "f32" => wasm_dialect::F32Sub::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                "f64" => wasm_dialect::F64Sub::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => return None,
            }
        } else if name == arith::Muli::NAME {
            match suffix {
                "i32" => wasm_dialect::I32Mul::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                "i64" => wasm_dialect::I64Mul::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => return None,
            }
        } else if name == arith::Mulf::NAME {
            match suffix {
                "f32" => wasm_dialect::F32Mul::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                "f64" => wasm_dialect::F64Mul::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => return None,
            }
        } else if name == arith::Divsi::NAME {
            match suffix {
                "i32" => wasm_dialect::I32DivS::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                "i64" => wasm_dialect::I64DivS::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => return None,
            }
        } else if name == arith::Divui::NAME {
            match suffix {
                "i32" => wasm_dialect::I32DivU::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                "i64" => wasm_dialect::I64DivU::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => return None,
            }
        } else if name == arith::Divf::NAME {
            match suffix {
                "f32" => wasm_dialect::F32Div::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                "f64" => wasm_dialect::F64Div::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => return None,
            }
        } else if name == arith::Remsi::NAME {
            match suffix {
                "i32" => wasm_dialect::I32RemS::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                "i64" => wasm_dialect::I64RemS::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => return None,
            }
        } else if name == arith::Remui::NAME {
            match suffix {
                "i32" => wasm_dialect::I32RemU::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                "i64" => wasm_dialect::I64RemU::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => return None,
            }
        } else {
            return None;
        };

        // Subtraction and multiplication carry into the bits above a
        // boolean. (`arith.addi` on a boolean is not lowered.)
        let normalize =
            is_bool(ctx, result_ty) && [arith::Subi::NAME, arith::Muli::NAME].contains(&name);
        replace_normalized(ctx, rewriter, new_op, normalize);
        Some(())
    }
}

/// Pattern for `arith.cmpi` / `arith.cmpf` -> `wasm.{type}_{cmp}`
struct ArithCmpPattern;

impl RewritePattern for ArithCmpPattern {
    fn roots(&self) -> Option<&[OpName]> {
        Some(&[arith::Cmpi::NAME, arith::Cmpf::NAME])
    }

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        op: OpRef,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let result_types = ctx.op_result_types(op);
        let &result_ty = result_types.first()?;
        let operands = ctx.op_operands(op).to_vec();
        let (Some(&lhs), Some(&rhs)) = (operands.first(), operands.get(1)) else {
            return None;
        };
        let loc = ctx.op(op).location;

        if let Ok(cmpi) = arith::Cmpi::from_op(ctx, op) {
            // Comparison reads the unspecified upper bits of a narrow integer.
            rewriter.ensure(
                !is_narrow(ctx, ctx.value_ty(lhs)),
                "comparison of a narrow integer is not lowered",
            )?;
            let predicate = cmpi.predicate(ctx);
            // A boolean is 0 or 1, read unsigned.
            let predicate = if is_bool(ctx, ctx.value_ty(lhs)) {
                predicate.on_unsigned_booleans()
            } else {
                predicate
            };
            let suffix = type_suffix(ctx, ctx.value_ty(lhs))?;
            let new_op = match (suffix, predicate) {
                ("i32", arith::CmpiPredicate::Eq) => wasm_dialect::I32Eq::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("i64", arith::CmpiPredicate::Eq) => wasm_dialect::I64Eq::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("i32", arith::CmpiPredicate::Ne) => wasm_dialect::I32Ne::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("i64", arith::CmpiPredicate::Ne) => wasm_dialect::I64Ne::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("i32", arith::CmpiPredicate::Slt) => wasm_dialect::I32LtS::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("i64", arith::CmpiPredicate::Slt) => wasm_dialect::I64LtS::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("i32", arith::CmpiPredicate::Sle) => wasm_dialect::I32LeS::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("i64", arith::CmpiPredicate::Sle) => wasm_dialect::I64LeS::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("i32", arith::CmpiPredicate::Sgt) => wasm_dialect::I32GtS::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("i64", arith::CmpiPredicate::Sgt) => wasm_dialect::I64GtS::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("i32", arith::CmpiPredicate::Sge) => wasm_dialect::I32GeS::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("i64", arith::CmpiPredicate::Sge) => wasm_dialect::I64GeS::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("i32", arith::CmpiPredicate::Ult) => wasm_dialect::I32LtU::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("i64", arith::CmpiPredicate::Ult) => wasm_dialect::I64LtU::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("i32", arith::CmpiPredicate::Ule) => wasm_dialect::I32LeU::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("i64", arith::CmpiPredicate::Ule) => wasm_dialect::I64LeU::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("i32", arith::CmpiPredicate::Ugt) => wasm_dialect::I32GtU::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("i64", arith::CmpiPredicate::Ugt) => wasm_dialect::I64GtU::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("i32", arith::CmpiPredicate::Uge) => wasm_dialect::I32GeU::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("i64", arith::CmpiPredicate::Uge) => wasm_dialect::I64GeU::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => return None,
            };
            rewriter.replace_op(new_op);
            Some(())
        } else if let Ok(cmpf) = arith::Cmpf::from_op(ctx, op) {
            let predicate = cmpf.predicate(ctx);
            let suffix = type_suffix(ctx, ctx.value_ty(lhs))?;
            let new_op = match (suffix, predicate) {
                ("f32", arith::CmpfPredicate::Oeq) => wasm_dialect::F32Eq::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("f64", arith::CmpfPredicate::Oeq) => wasm_dialect::F64Eq::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("f32", arith::CmpfPredicate::Une) => wasm_dialect::F32Ne::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("f64", arith::CmpfPredicate::Une) => wasm_dialect::F64Ne::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("f32", arith::CmpfPredicate::Olt) => wasm_dialect::F32Lt::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("f64", arith::CmpfPredicate::Olt) => wasm_dialect::F64Lt::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("f32", arith::CmpfPredicate::Ole) => wasm_dialect::F32Le::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("f64", arith::CmpfPredicate::Ole) => wasm_dialect::F64Le::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("f32", arith::CmpfPredicate::Ogt) => wasm_dialect::F32Gt::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("f64", arith::CmpfPredicate::Ogt) => wasm_dialect::F64Gt::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("f32", arith::CmpfPredicate::Oge) => wasm_dialect::F32Ge::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                ("f64", arith::CmpfPredicate::Oge) => wasm_dialect::F64Ge::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => return None,
            };
            rewriter.replace_op(new_op);
            Some(())
        } else {
            None
        }
    }
}

/// Pattern for `arith.negi` / `arith.negf` -> wasm ops
struct ArithNegPattern;

impl RewritePattern for ArithNegPattern {
    fn roots(&self) -> Option<&[OpName]> {
        Some(&[arith::Negi::NAME, arith::Negf::NAME])
    }

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        op: OpRef,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let loc = ctx.op(op).location;

        if let Ok(negf) = arith::Negf::from_op(ctx, op) {
            let &result_ty = ctx.op_result_types(op).first()?;
            let suffix = type_suffix(ctx, result_ty)?;
            let operand = negf.operand(ctx);

            match suffix {
                "f32" => {
                    rewriter.replace_op(
                        wasm_dialect::F32Neg::operands(operand)
                            .results(result_ty)
                            .build(ctx, loc)
                            .op_ref(),
                    );
                    Some(())
                }
                "f64" => {
                    rewriter.replace_op(
                        wasm_dialect::F64Neg::operands(operand)
                            .results(result_ty)
                            .build(ctx, loc)
                            .op_ref(),
                    );
                    Some(())
                }
                _ => None,
            }
        } else if let Ok(negi) = arith::Negi::from_op(ctx, op) {
            let &result_ty = ctx.op_result_types(op).first()?;
            let suffix = type_suffix(ctx, result_ty)?;
            let operand = negi.operand(ctx);

            match suffix {
                "i32" => {
                    let i32_ty = intern_i32_type(ctx);
                    let zero = wasm_dialect::I32Const::operands()
                        .value(0)
                        .results(i32_ty)
                        .build(ctx, loc);
                    let sub = wasm_dialect::I32Sub::operands(zero.result(ctx), operand)
                        .results(i32_ty)
                        .build(ctx, loc);
                    rewriter.insert_op(zero.op_ref());
                    let normalize = is_bool(ctx, result_ty);
                    replace_normalized(ctx, rewriter, sub.op_ref(), normalize);
                    Some(())
                }
                "i64" => {
                    let i64_ty = intern_i64_type(ctx);
                    let zero = wasm_dialect::I64Const::operands()
                        .value(0)
                        .results(i64_ty)
                        .build(ctx, loc);
                    let sub = wasm_dialect::I64Sub::operands(zero.result(ctx), operand)
                        .results(i64_ty)
                        .build(ctx, loc);
                    rewriter.insert_op(zero.op_ref());
                    rewriter.replace_op(sub.op_ref());
                    Some(())
                }
                _ => None,
            }
        } else {
            None
        }
    }
}

/// Pattern for `arith.{andi,ori,xori,shli,shrsi,shrui}` -> `wasm.i{32,64}_{op}`
struct ArithBitwisePattern;

impl RewritePattern for ArithBitwisePattern {
    fn roots(&self) -> Option<&[OpName]> {
        Some(&[
            arith::Andi::NAME,
            arith::Ori::NAME,
            arith::Xori::NAME,
            arith::Shli::NAME,
            arith::Shrsi::NAME,
            arith::Shrui::NAME,
        ])
    }

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        op: OpRef,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let data = ctx.op(op);
        if data.name.dialect(ctx) != arith::DIALECT_NAME {
            return None;
        }

        let name = data.name;
        let is_bitwise = [
            arith::Andi::NAME,
            arith::Ori::NAME,
            arith::Xori::NAME,
            arith::Shli::NAME,
            arith::Shrsi::NAME,
            arith::Shrui::NAME,
        ]
        .contains(&name);

        if !is_bitwise {
            return None;
        }

        let result_types = ctx.op_result_types(op);
        let &result_ty = result_types.first()?;
        let operands = ctx.op_operands(op).to_vec();
        let (Some(&lhs), Some(&rhs)) = (operands.first(), operands.get(1)) else {
            return None;
        };
        // A right shift moves the unspecified upper bits of a narrow integer
        // into the result.
        rewriter.ensure(
            !(is_narrow(ctx, result_ty)
                && (name == arith::Shrsi::NAME || name == arith::Shrui::NAME)),
            "right shift of a narrow integer is not lowered",
        )?;
        let suffix = type_suffix(ctx, result_ty)?;
        let loc = ctx.op(op).location;

        let new_op = if name == arith::Andi::NAME {
            match suffix {
                "i64" => wasm_dialect::I64And::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                "i32" => wasm_dialect::I32And::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => return None,
            }
        } else if name == arith::Ori::NAME {
            match suffix {
                "i64" => wasm_dialect::I64Or::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                "i32" => wasm_dialect::I32Or::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => return None,
            }
        } else if name == arith::Xori::NAME {
            match suffix {
                "i64" => wasm_dialect::I64Xor::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                "i32" => wasm_dialect::I32Xor::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => return None,
            }
        } else if name == arith::Shli::NAME {
            match suffix {
                "i64" => wasm_dialect::I64Shl::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                "i32" => wasm_dialect::I32Shl::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => return None,
            }
        } else if name == arith::Shrsi::NAME {
            match suffix {
                "i64" => wasm_dialect::I64ShrS::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                "i32" => wasm_dialect::I32ShrS::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => return None,
            }
        } else if name == arith::Shrui::NAME {
            match suffix {
                "i64" => wasm_dialect::I64ShrU::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                "i32" => wasm_dialect::I32ShrU::operands(lhs, rhs)
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref(),
                _ => return None,
            }
        } else {
            return None;
        };

        // A left shift moves bits past a boolean.
        let normalize = is_bool(ctx, result_ty) && name == arith::Shli::NAME;
        replace_normalized(ctx, rewriter, new_op, normalize);
        Some(())
    }
}

/// Pattern for `arith.{cast,trunc,extend,convert}` -> wasm conversion ops
struct ArithConversionPattern;

impl RewritePattern for ArithConversionPattern {
    fn roots(&self) -> Option<&[OpName]> {
        Some(&[
            arith::Extsi::NAME,
            arith::Extui::NAME,
            arith::Trunci::NAME,
            arith::Sitofp::NAME,
            arith::Uitofp::NAME,
            arith::Fptosi::NAME,
            arith::Fptoui::NAME,
            arith::Extf::NAME,
            arith::Truncf::NAME,
        ])
    }

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        op: OpRef,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let kind = conversion_kind(ctx, op)?;
        let &operand = ctx.op_operands(op).first()?;
        let &dst_ty = ctx.op_result_types(op).first()?;
        let src_ty = ctx.value_ty(operand);
        if is_narrow(ctx, src_ty) || is_narrow(ctx, dst_ty) {
            return lower_narrow_conversion(ctx, op, rewriter, kind);
        }
        // Other widths below 32 bits (such as booleans) have no conversion
        // here; they stay unconverted and fail the conversion boundary.
        let exact = |ctx: &IrContext, ty| {
            IntegerLike::width(ctx, ty).is_none_or(|width| matches!(width, 32 | 64))
        };
        rewriter.ensure(
            exact(ctx, src_ty) && exact(ctx, dst_ty),
            "conversion width is neither 32 nor 64 bits",
        )?;
        let (Some(src), Some(dst)) = (type_suffix(ctx, src_ty), type_suffix(ctx, dst_ty)) else {
            return None;
        };
        let loc = ctx.op(op).location;

        macro_rules! build {
            ($op:ident) => {
                wasm_dialect::$op::operands(operand)
                    .results(dst_ty)
                    .build(ctx, loc)
                    .op_ref()
            };
        }
        let new_op = match (kind, src, dst) {
            ("extsi", "i32", "i64") => build!(I64ExtendI32S),
            ("extui", "i32", "i64") => build!(I64ExtendI32U),
            ("trunci", "i64", "i32") => build!(I32WrapI64),
            ("sitofp", "i32", "f32") => build!(F32ConvertI32S),
            ("sitofp", "i32", "f64") => build!(F64ConvertI32S),
            ("sitofp", "i64", "f32") => build!(F32ConvertI64S),
            ("sitofp", "i64", "f64") => build!(F64ConvertI64S),
            ("uitofp", "i32", "f32") => build!(F32ConvertI32U),
            ("uitofp", "i32", "f64") => build!(F64ConvertI32U),
            ("uitofp", "i64", "f32") => build!(F32ConvertI64U),
            ("uitofp", "i64", "f64") => build!(F64ConvertI64U),
            ("fptosi", "f32", "i32") => build!(I32TruncF32S),
            ("fptosi", "f64", "i32") => build!(I32TruncF64S),
            ("fptosi", "f32", "i64") => build!(I64TruncF32S),
            ("fptosi", "f64", "i64") => build!(I64TruncF64S),
            ("fptoui", "f32", "i32") => build!(I32TruncF32U),
            ("fptoui", "f64", "i32") => build!(I32TruncF64U),
            ("fptoui", "f32", "i64") => build!(I64TruncF32U),
            ("fptoui", "f64", "i64") => build!(I64TruncF64U),
            ("extf", "f32", "f64") => build!(F64PromoteF32),
            ("truncf", "f64", "f32") => build!(F32DemoteF64),
            _ => return None,
        };
        rewriter.replace_op(new_op);
        Some(())
    }
}

/// Whether `ty` is `core.i1`, which an `i32` holds as 0 or 1.
fn is_bool(ctx: &IrContext, ty: TypeRef) -> bool {
    IntegerLike::width(ctx, ty) == Some(1)
}

/// Replace the operation being rewritten with `new_op`, followed, when
/// `normalize`, by an `i32.and` with 1 that clears the bits above a boolean
/// result.
fn replace_normalized(
    ctx: &mut IrContext,
    rewriter: &mut PatternRewriter<'_>,
    new_op: OpRef,
    normalize: bool,
) {
    if !normalize {
        rewriter.replace_op(new_op);
        return;
    }
    rewriter.insert_op(new_op);
    let value = ctx.op_results(new_op)[0];
    let ty = ctx.value_ty(value);
    let loc = ctx.op(new_op).location;
    let i32_ty = intern_i32_type(ctx);
    let one = wasm_dialect::I32Const::operands()
        .value(1)
        .results(i32_ty)
        .build(ctx, loc);
    rewriter.insert_op(one.op_ref());
    let and = wasm_dialect::I32And::operands(value, one.result(ctx))
        .results(ty)
        .build(ctx, loc);
    rewriter.replace_op(and.op_ref());
}

/// Whether `ty` is an 8- or 16-bit integer.
///
/// These live in an `i32` whose upper bits are unspecified; whoever reads
/// the value normalizes it.
fn is_narrow(ctx: &IrContext, ty: TypeRef) -> bool {
    matches!(IntegerLike::width(ctx, ty), Some(8 | 16))
}

/// Lower an integer conversion from or to an 8- or 16-bit integer.
///
/// Extensions normalize the unspecified upper bits: zero extension masks,
/// sign extension uses `i32.extend{8,16}_s`. Truncation to a narrow integer
/// masks an `i32` or wraps an `i64`. Conversions between narrow integers and
/// floats or booleans stay unconverted.
fn lower_narrow_conversion(
    ctx: &mut IrContext,
    op: OpRef,
    rewriter: &mut PatternRewriter<'_>,
    kind: &str,
) -> Option<()> {
    let operand = ctx.op_operands(op)[0];
    let dst_ty = ctx.op_result_types(op)[0];
    let (Some(src), Some(dst)) = (
        IntegerLike::width(ctx, ctx.value_ty(operand)),
        IntegerLike::width(ctx, dst_ty),
    ) else {
        return None;
    };
    if src == 1 || dst == 1 {
        return None;
    }
    let loc = ctx.op(op).location;
    if kind == "trunci" && src == 64 {
        let wrap = wasm_dialect::I32WrapI64::operands(operand)
            .results(dst_ty)
            .build(ctx, loc);
        rewriter.replace_op(wrap.op_ref());
        return Some(());
    }
    let i32_ty = intern_i32_type(ctx);
    // The width to normalize from, and the type of the normalized `i32`.
    let (width, normalized_ty) = match kind {
        "extui" | "extsi" => (src, if dst == 64 { i32_ty } else { dst_ty }),
        "trunci" => (dst, dst_ty),
        _ => return None,
    };
    let normalized = match (kind, width) {
        ("extsi", 8) => wasm_dialect::I32Extend8S::operands(operand)
            .results(normalized_ty)
            .build(ctx, loc)
            .op_ref(),
        ("extsi", _) => wasm_dialect::I32Extend16S::operands(operand)
            .results(normalized_ty)
            .build(ctx, loc)
            .op_ref(),
        _ => {
            let mask = wasm_dialect::I32Const::operands()
                .value(((1u32 << width) - 1) as i32)
                .results(i32_ty)
                .build(ctx, loc);
            rewriter.insert_op(mask.op_ref());
            wasm_dialect::I32And::operands(operand, mask.result(ctx))
                .results(normalized_ty)
                .build(ctx, loc)
                .op_ref()
        }
    };
    if dst != 64 {
        rewriter.replace_op(normalized);
        return Some(());
    }
    rewriter.insert_op(normalized);
    let value = ctx.op_results(normalized)[0];
    let widen = if kind == "extsi" {
        wasm_dialect::I64ExtendI32S::operands(value)
            .results(dst_ty)
            .build(ctx, loc)
            .op_ref()
    } else {
        wasm_dialect::I64ExtendI32U::operands(value)
            .results(dst_ty)
            .build(ctx, loc)
            .op_ref()
    };
    rewriter.replace_op(widen);
    Some(())
}

/// The name of an `arith` conversion operation, if `op` is one.
fn conversion_kind(ctx: &IrContext, op: OpRef) -> Option<&'static str> {
    [
        (
            arith::Extsi::matches as fn(&IrContext, OpRef) -> bool,
            "extsi",
        ),
        (arith::Extui::matches, "extui"),
        (arith::Trunci::matches, "trunci"),
        (arith::Sitofp::matches, "sitofp"),
        (arith::Uitofp::matches, "uitofp"),
        (arith::Fptosi::matches, "fptosi"),
        (arith::Fptoui::matches, "fptoui"),
        (arith::Extf::matches, "extf"),
        (arith::Truncf::matches, "truncf"),
    ]
    .into_iter()
    .find_map(|(matches, name)| matches(ctx, op).then_some(name))
}

// ============================================================================
// Helpers
// ============================================================================

/// Get the wasm value type suffix for an arith operand or result type.
///
/// Integers up to 32 bits use `i32`, 64-bit integers use `i64`, and `core`
/// floats use their own suffix. Other types have no suffix, and patterns
/// leave their operations unconverted so the conversion boundary rejects them.
pub(crate) fn type_suffix(ctx: &IrContext, ty: TypeRef) -> Option<&'static str> {
    if let Some(width) = FloatLike::width(ctx, ty) {
        return Some(if width == 32 { "f32" } else { "f64" });
    }
    match IntegerLike::width(ctx, ty) {
        Some(64) => Some("i64"),
        Some(width) if width <= 32 => Some("i32"),
        _ => None,
    }
}

/// Intern a core.i32 type.
pub(crate) fn intern_i32_type(ctx: &mut IrContext) -> TypeRef {
    use trunk_ir::types::TypeDataBuilder;
    TypeDataBuilder::new("core.i32").intern(ctx)
}

/// Intern a core.i64 type.
pub(crate) fn intern_i64_type(ctx: &mut IrContext) -> TypeRef {
    use trunk_ir::types::TypeDataBuilder;
    TypeDataBuilder::new("core.i64").intern(ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use trunk_ir::parser::parse_test_module;

    #[test]
    fn index_operations_lower_on_i32_between_unrealized_casts() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"
core.module @test {
  func.func @f(%n: core.i32, %w: core.i64, %i: core.index) -> core.i64 {
    %one = arith.constant 1 : core.index
    %a = arith.index_cast %n : core.i32 to core.index
    %b = arith.index_castui %w : core.i64 to core.index
    %sum = arith.addi %a, %b : core.index
    %next = arith.addi %sum, %one : core.index
    %lt = arith.cmpi ult, %next, %i : core.index
    %wide = arith.index_castui %next : core.index to core.i64
    func.return %wide
  }
}
"#,
        );

        lower(&mut ctx, module, TypeConverter::new());

        let output = module.op().display(&ctx).to_string();
        assert!(!output.contains("arith."), "{output}");
        for op in [
            "wasm.i32_const",
            "wasm.i32_wrap_i64",
            "wasm.i32_add",
            "wasm.i32_lt_u",
            "wasm.i64_extend_i32_u",
        ] {
            assert!(output.contains(op), "missing {op}:\n{output}");
        }
        assert!(output.contains(": core.index"), "{output}");
    }

    #[test]
    fn uncategorized_types_are_left_unconverted() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"
core.module @test {
  func.func @f(%a: test.opaque, %b: test.opaque, %x: core.f64, %y: core.f64) {
    %c = arith.constant 0 : test.opaque
    %sum = arith.addi %a, %b : test.opaque
    %bits = arith.andi %x, %y : core.f64
    func.return
  }
}
"#,
        );

        lower(&mut ctx, module, TypeConverter::new());

        let output = module.op().display(&ctx).to_string();
        for op in ["arith.constant", "arith.addi", "arith.andi"] {
            assert!(output.contains(op), "{op} should remain:\n{output}");
        }
        assert!(!output.contains("wasm.i32"), "{output}");
    }

    #[test]
    fn narrow_integer_addition_is_left_unconverted() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"
core.module @test {
  func.func @f(%a: core.i8, %b: core.i8, %c: core.i32, %d: core.i32) {
    %narrow = arith.addi %a, %b : core.i8
    %wide = arith.addi %c, %d : core.i32
    func.return
  }
}
"#,
        );

        lower(&mut ctx, module, TypeConverter::new());

        let output = module.op().display(&ctx).to_string();
        assert!(
            output.contains("arith.addi %0, %1 : core.i8"),
            "i8 addition should remain:\n{output}"
        );
        assert_eq!(output.matches("wasm.i32_add").count(), 1, "{output}");
    }

    #[test]
    fn boolean_results_stay_zero_or_one() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func @f(%a: core.i1, %b: core.i1) {
    %t = arith.constant -1 : core.i1
    %d = arith.subi %a, %b : core.i1
    %m = arith.muli %a, %t : core.i1
    %n = arith.negi %a : core.i1
    %s = arith.shli %a, %b : core.i1
    %x = arith.xori %a, %b : core.i1
    func.return
  }
}"#,
        );

        lower(&mut ctx, module, TypeConverter::new());

        let output = module.op().display(&ctx).to_string();
        assert!(!output.contains("arith."), "{output}");
        assert!(!output.contains("wasm.i32_const -1"), "{output}");
        assert_eq!(output.matches("wasm.i32_and").count(), 4, "{output}");
    }

    #[test]
    fn signed_boolean_comparisons_reverse_into_unsigned_ones() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func @f(%a: core.i1, %b: core.i1) {
    %lt = arith.cmpi slt, %a, %b : core.i1
    %le = arith.cmpi sle, %a, %b : core.i1
    %gt = arith.cmpi sgt, %a, %b : core.i1
    %ge = arith.cmpi sge, %a, %b : core.i1
    func.return
  }
}"#,
        );

        lower(&mut ctx, module, TypeConverter::new());

        let output = module.op().display(&ctx).to_string();
        assert!(!output.contains("arith."), "{output}");
        assert!(!output.contains("_s "), "{output}");
        let ops: Vec<_> = ["i32_gt_u", "i32_ge_u", "i32_lt_u", "i32_le_u"]
            .into_iter()
            .filter(|op| output.contains(&format!("wasm.{op}")))
            .collect();
        assert_eq!(ops.len(), 4, "{output}");
    }

    #[test]
    fn signed_boolean_arithmetic_lowers_to_unsigned_instructions() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func @f(%a: core.i1, %b: core.i1) -> core.i1 {
    %d = arith.divsi %a, %b : core.i1
    %r = arith.remsi %d, %b : core.i1
    %s = arith.shrsi %r, %b : core.i1
    func.return %s
  }
}"#,
        );

        lower(&mut ctx, module, TypeConverter::new());

        // The divisor `%b & ~%a` is zero exactly when the signed division traps.
        assert_eq!(
            module.op().display(&ctx).to_string(),
            r#"core.module @test {
  func.func @f(%0: core.i1, %1: core.i1) -> core.i1 {
      %2 = wasm.i32_const 1 : core.i1
      %3 = wasm.i32_xor %0, %2 : core.i1
      %4 = wasm.i32_and %1, %3 : core.i1
      %5 = wasm.i32_div_u %0, %4 : core.i1
      %6 = wasm.i32_rem_u %5, %1 : core.i1
      func.return %6
  }
}
"#
        );
    }

    #[test]
    fn conversions_keep_their_signedness() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func @convert(%n: core.i32, %w: core.i64, %x: core.f32, %y: core.f64) {
    %s = arith.extsi %n : core.i32 to core.i64
    %u = arith.extui %n : core.i32 to core.i64
    %t = arith.trunci %w : core.i64 to core.i32
    %sf = arith.sitofp %n : core.i32 to core.f64
    %uf = arith.uitofp %w : core.i64 to core.f32
    %si = arith.fptosi %y : core.f64 to core.i32
    %ui = arith.fptoui %x : core.f32 to core.i64
    %e = arith.extf %x : core.f32 to core.f64
    %r = arith.truncf %y : core.f64 to core.f32
    func.return
  }
}"#,
        );

        lower(&mut ctx, module, TypeConverter::new());

        let output = module.op().display(&ctx).to_string();
        for op in [
            "wasm.i64_extend_i32_s",
            "wasm.i64_extend_i32_u",
            "wasm.i32_wrap_i64",
            "wasm.f64_convert_i32_s",
            "wasm.f32_convert_i64_u",
            "wasm.i32_trunc_f64_s",
            "wasm.i64_trunc_f32_u",
            "wasm.f64_promote_f32",
            "wasm.f32_demote_f64",
        ] {
            assert!(output.contains(op), "missing {op}:\n{output}");
        }
        assert!(!output.contains("arith."), "{output}");
    }

    #[test]
    fn narrow_integer_conversions_normalize_the_upper_bits() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func @convert(%b: core.i8, %h: core.i16, %n: core.i32, %w: core.i64) {
    %zb = arith.extui %b : core.i8 to core.i32
    %zh = arith.extui %h : core.i16 to core.i64
    %sb = arith.extsi %b : core.i8 to core.i32
    %sh = arith.extsi %h : core.i16 to core.i64
    %tb = arith.trunci %n : core.i32 to core.i8
    %th = arith.trunci %w : core.i64 to core.i16
    func.return
  }
}"#,
        );

        lower(&mut ctx, module, TypeConverter::new());

        let output = module.op().display(&ctx).to_string();
        assert!(!output.contains("arith."), "{output}");
        for expected in [
            "wasm.i32_const 255",
            "wasm.i32_const 65535",
            "wasm.i64_extend_i32_u",
            "wasm.i32_extend8_s",
            "wasm.i32_extend16_s",
            "wasm.i64_extend_i32_s",
            "wasm.i32_wrap_i64",
        ] {
            assert!(output.contains(expected), "missing {expected}:\n{output}");
        }
        assert_eq!(output.matches("wasm.i32_and").count(), 3, "{output}");
    }

    #[test]
    fn narrow_integer_operations_that_read_upper_bits_stay_unconverted() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func @read(%a: core.i8, %b: core.i8, %p: core.i1) {
    %lt = arith.cmpi ult, %a, %b : core.i8
    %q = arith.divui %a, %b : core.i8
    %r = arith.remsi %a, %b : core.i8
    %s = arith.shrui %a, %b : core.i8
    %f = arith.sitofp %a : core.i8 to core.f64
    %e = arith.extsi %p : core.i1 to core.i32
    %x = arith.xori %a, %b : core.i8
    func.return
  }
}"#,
        );

        lower(&mut ctx, module, TypeConverter::new());

        let output = module.op().display(&ctx).to_string();
        assert_eq!(output.matches("arith.").count(), 6, "{output}");
        assert!(output.contains("wasm.i32_xor"), "{output}");
    }

    #[test]
    fn lowers_unsigned_comparisons() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"
core.module @test {
  func.func @compare(%a: core.i32, %b: core.i32, %c: core.i64, %d: core.i64) {
    %0 = arith.cmpi ult, %a, %b : core.i32
    %1 = arith.cmpi ule, %a, %b : core.i32
    %2 = arith.cmpi ugt, %a, %b : core.i32
    %3 = arith.cmpi uge, %a, %b : core.i32
    %4 = arith.cmpi ult, %c, %d : core.i64
    %5 = arith.cmpi ule, %c, %d : core.i64
    %6 = arith.cmpi ugt, %c, %d : core.i64
    %7 = arith.cmpi uge, %c, %d : core.i64
    func.return
  }
}
"#,
        );

        lower(&mut ctx, module, TypeConverter::new());

        let output = module.op().display(&ctx).to_string();
        assert!(!output.contains("arith.cmpi"), "{output}");
        for expected in [
            "wasm.i32_lt_u",
            "wasm.i32_le_u",
            "wasm.i32_gt_u",
            "wasm.i32_ge_u",
            "wasm.i64_lt_u",
            "wasm.i64_le_u",
            "wasm.i64_gt_u",
            "wasm.i64_ge_u",
        ] {
            assert!(output.contains(expected), "missing {expected}:\n{output}");
        }
    }
}
