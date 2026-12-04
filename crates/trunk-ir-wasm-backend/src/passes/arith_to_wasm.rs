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
use trunk_ir::refs::{OpRef, TypeRef, ValueRef};
use trunk_ir::rewrite::{
    Module, OpRewritePattern, PatternApplicator, PatternRewriter, RewritePattern, TypeConverter,
};
use trunk_ir::transforms::boolean_signed::{
    BooleanDivsiPattern, BooleanRemsiPattern, BooleanShrsiPattern,
};
use trunk_ir::types::{Attribute, Location};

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
        .add_pattern(ArithBinaryPattern::new())
        .add_pattern(ArithCmpPattern)
        .add_pattern(ArithNegPattern)
        .add_pattern(ArithConversionPattern::new());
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

        let loc = ctx.op(op).location;
        let value = const_op.value(ctx);

        let new_op_ref = match num_type(ctx, result_ty)? {
            NumType::I32 => match value {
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
            NumType::I64 => {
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
            NumType::F32 => {
                let Attribute::FloatBits(v) = value else {
                    return rewriter.no_match(format!("expected FloatBits for f32, got {value:?}"));
                };
                wasm_dialect::F32Const::operands()
                    .value(f32::from_bits(v as u32))
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref()
            }
            NumType::F64 => {
                let Attribute::FloatBits(v) = value else {
                    return rewriter.no_match(format!("expected FloatBits for f64, got {value:?}"));
                };
                wasm_dialect::F64Const::operands()
                    .value(f64::from_bits(v))
                    .results(result_ty)
                    .build(ctx, loc)
                    .op_ref()
            }
        };

        rewriter.replace_op(new_op_ref);
        Some(())
    }
}

/// Builds a `wasm` operation from its location, operands, and result type.
type Binary = fn(&mut IrContext, Location, ValueRef, ValueRef, TypeRef) -> OpRef;
/// Builds a `wasm` operation from its location, operand, and result type.
type Unary = fn(&mut IrContext, Location, ValueRef, TypeRef) -> OpRef;

macro_rules! binary {
    ($op:ident) => {
        |ctx, loc, lhs, rhs, ty| {
            wasm_dialect::$op::operands(lhs, rhs)
                .results(ty)
                .build(ctx, loc)
                .op_ref()
        }
    };
}

macro_rules! unary {
    ($op:ident) => {
        |ctx, loc, operand, ty| {
            wasm_dialect::$op::operands(operand)
                .results(ty)
                .build(ctx, loc)
                .op_ref()
        }
    };
}

/// What an integer operation does with the bits of an `i32` above a
/// narrower result type.
#[derive(Clone, Copy, PartialEq, Eq)]
enum UpperBits {
    /// It keeps them as its operands had them.
    Kept,
    /// It carries into them, so a boolean result is cleared back to 0 or 1.
    Carried,
    /// It reads them, so it is not lowered on an 8- or 16-bit integer, whose
    /// upper bits are unspecified.
    Read,
}

/// A row of [`INTEGER_BINARY`] whose operations take their result type.
macro_rules! integer {
    ($from:ident, $upper_bits:ident, $i32:ident, $i64:ident) => {
        (
            arith::$from::NAME,
            UpperBits::$upper_bits,
            binary!($i32),
            binary!($i64),
        )
    };
}

/// Each binary integer `arith` operation, what it does with the upper bits
/// of a narrower integer, and the `wasm` operations it lowers to on `i32`
/// and on `i64`.
const INTEGER_BINARY: [(OpName, UpperBits, Binary, Binary); 13] = [
    // `wasm.i32_add` is declared on `core.i32` and infers that result.
    (
        arith::Addi::NAME,
        UpperBits::Carried,
        |ctx, loc, lhs, rhs, _| {
            wasm_dialect::I32Add::operands(lhs, rhs)
                .build(ctx, loc)
                .op_ref()
        },
        binary!(I64Add),
    ),
    integer!(Subi, Carried, I32Sub, I64Sub),
    integer!(Muli, Carried, I32Mul, I64Mul),
    integer!(Divsi, Read, I32DivS, I64DivS),
    integer!(Divui, Read, I32DivU, I64DivU),
    integer!(Remsi, Read, I32RemS, I64RemS),
    integer!(Remui, Read, I32RemU, I64RemU),
    integer!(Andi, Kept, I32And, I64And),
    integer!(Ori, Kept, I32Or, I64Or),
    integer!(Xori, Kept, I32Xor, I64Xor),
    integer!(Shli, Carried, I32Shl, I64Shl),
    integer!(Shrsi, Read, I32ShrS, I64ShrS),
    integer!(Shrui, Read, I32ShrU, I64ShrU),
];

/// Each binary float `arith` operation and the `wasm` operations it lowers
/// to on `f32` and on `f64`.
const FLOAT_BINARY: [(OpName, Binary, Binary); 4] = [
    (arith::Addf::NAME, binary!(F32Add), binary!(F64Add)),
    (arith::Subf::NAME, binary!(F32Sub), binary!(F64Sub)),
    (arith::Mulf::NAME, binary!(F32Mul), binary!(F64Mul)),
    (arith::Divf::NAME, binary!(F32Div), binary!(F64Div)),
];

/// Lowers each operation of [`INTEGER_BINARY`] and [`FLOAT_BINARY`] at the
/// number type of its result.
struct ArithBinaryPattern {
    roots: Vec<OpName>,
}

impl ArithBinaryPattern {
    fn new() -> Self {
        let integer = INTEGER_BINARY.iter().map(|&(name, ..)| name);
        let float = FLOAT_BINARY.iter().map(|&(name, ..)| name);
        Self {
            roots: integer.chain(float).collect(),
        }
    }
}

impl RewritePattern for ArithBinaryPattern {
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
        let result_ty = ctx.op_result_types(op)[0];
        let operands = ctx.op_operands(op);
        let (lhs, rhs) = (operands[0], operands[1]);
        let integer = || INTEGER_BINARY.iter().find(|row| row.0 == name);
        let float = || FLOAT_BINARY.iter().find(|row| row.0 == name);
        let (build, upper_bits) = match num_type(ctx, result_ty)? {
            NumType::I32 => integer().map(|&(_, bits, i32_op, _)| (i32_op, bits))?,
            NumType::I64 => integer().map(|&(_, bits, _, i64_op)| (i64_op, bits))?,
            NumType::F32 => float().map(|&(_, f32_op, _)| (f32_op, UpperBits::Kept))?,
            NumType::F64 => float().map(|&(_, _, f64_op)| (f64_op, UpperBits::Kept))?,
        };
        rewriter.ensure(
            !(upper_bits == UpperBits::Read && is_narrow(ctx, result_ty)),
            "operation reads the unspecified upper bits of a narrow integer",
        )?;
        // Integers narrower than `core.i32` have no defined wrap-around
        // representation in `wasm.i32_add`, so they stay unlowered.
        if name == arith::Addi::NAME && IntegerLike::width(ctx, result_ty).is_some_and(|w| w < 32) {
            return None;
        }
        let loc = ctx.op(op).location;
        let new_op = build(ctx, loc, lhs, rhs, result_ty);
        let normalize = upper_bits == UpperBits::Carried && is_bool(ctx, result_ty);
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
            use arith::CmpiPredicate as P;
            let (i32_op, i64_op): (Binary, Binary) = match predicate {
                P::Eq => (binary!(I32Eq), binary!(I64Eq)),
                P::Ne => (binary!(I32Ne), binary!(I64Ne)),
                P::Slt => (binary!(I32LtS), binary!(I64LtS)),
                P::Sle => (binary!(I32LeS), binary!(I64LeS)),
                P::Sgt => (binary!(I32GtS), binary!(I64GtS)),
                P::Sge => (binary!(I32GeS), binary!(I64GeS)),
                P::Ult => (binary!(I32LtU), binary!(I64LtU)),
                P::Ule => (binary!(I32LeU), binary!(I64LeU)),
                P::Ugt => (binary!(I32GtU), binary!(I64GtU)),
                P::Uge => (binary!(I32GeU), binary!(I64GeU)),
            };
            let build = match num_type(ctx, ctx.value_ty(lhs))? {
                NumType::I32 => i32_op,
                NumType::I64 => i64_op,
                NumType::F32 | NumType::F64 => return None,
            };
            rewriter.replace_op(build(ctx, loc, lhs, rhs, result_ty));
            Some(())
        } else if let Ok(cmpf) = arith::Cmpf::from_op(ctx, op) {
            use arith::CmpfPredicate as P;
            let (f32_op, f64_op): (Binary, Binary) = match cmpf.predicate(ctx) {
                P::Oeq => (binary!(F32Eq), binary!(F64Eq)),
                P::Une => (binary!(F32Ne), binary!(F64Ne)),
                P::Olt => (binary!(F32Lt), binary!(F64Lt)),
                P::Ole => (binary!(F32Le), binary!(F64Le)),
                P::Ogt => (binary!(F32Gt), binary!(F64Gt)),
                P::Oge => (binary!(F32Ge), binary!(F64Ge)),
            };
            let build = match num_type(ctx, ctx.value_ty(lhs))? {
                NumType::F32 => f32_op,
                NumType::F64 => f64_op,
                NumType::I32 | NumType::I64 => return None,
            };
            rewriter.replace_op(build(ctx, loc, lhs, rhs, result_ty));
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
        let operand = ctx.op_operands(op)[0];
        let result_ty = ctx.op_result_types(op)[0];
        // Each operation's declaration fixes whether its type is an integer
        // or a float.
        let new_op = match num_type(ctx, result_ty)? {
            NumType::F32 => wasm_dialect::F32Neg::operands(operand)
                .results(result_ty)
                .build(ctx, loc)
                .op_ref(),
            NumType::F64 => wasm_dialect::F64Neg::operands(operand)
                .results(result_ty)
                .build(ctx, loc)
                .op_ref(),
            NumType::I32 => {
                let i32_ty = intern_i32_type(ctx);
                let zero = wasm_dialect::I32Const::operands()
                    .value(0)
                    .results(i32_ty)
                    .build(ctx, loc);
                rewriter.insert_op(zero.op_ref());
                let sub = wasm_dialect::I32Sub::operands(zero.result(ctx), operand)
                    .results(i32_ty)
                    .build(ctx, loc);
                let normalize = is_bool(ctx, result_ty);
                replace_normalized(ctx, rewriter, sub.op_ref(), normalize);
                return Some(());
            }
            NumType::I64 => {
                let i64_ty = core::I64::type_ref(ctx);
                let zero = wasm_dialect::I64Const::operands()
                    .value(0)
                    .results(i64_ty)
                    .build(ctx, loc);
                rewriter.insert_op(zero.op_ref());
                wasm_dialect::I64Sub::operands(zero.result(ctx), operand)
                    .results(i64_ty)
                    .build(ctx, loc)
                    .op_ref()
            }
        };
        rewriter.replace_op(new_op);
        Some(())
    }
}

/// A row of [`CONVERSIONS`].
macro_rules! conversion {
    ($from:ident, $src:ident -> $dst:ident, $op:ident) => {
        (
            arith::$from::NAME,
            NumType::$src,
            NumType::$dst,
            unary!($op),
        )
    };
}

/// Each `arith` conversion between Wasm number types and the `wasm`
/// operation it lowers to.
const CONVERSIONS: [(OpName, NumType, NumType, Unary); 21] = [
    conversion!(Extsi, I32 -> I64, I64ExtendI32S),
    conversion!(Extui, I32 -> I64, I64ExtendI32U),
    conversion!(Trunci, I64 -> I32, I32WrapI64),
    conversion!(Sitofp, I32 -> F32, F32ConvertI32S),
    conversion!(Sitofp, I32 -> F64, F64ConvertI32S),
    conversion!(Sitofp, I64 -> F32, F32ConvertI64S),
    conversion!(Sitofp, I64 -> F64, F64ConvertI64S),
    conversion!(Uitofp, I32 -> F32, F32ConvertI32U),
    conversion!(Uitofp, I32 -> F64, F64ConvertI32U),
    conversion!(Uitofp, I64 -> F32, F32ConvertI64U),
    conversion!(Uitofp, I64 -> F64, F64ConvertI64U),
    conversion!(Fptosi, F32 -> I32, I32TruncF32S),
    conversion!(Fptosi, F64 -> I32, I32TruncF64S),
    conversion!(Fptosi, F32 -> I64, I64TruncF32S),
    conversion!(Fptosi, F64 -> I64, I64TruncF64S),
    conversion!(Fptoui, F32 -> I32, I32TruncF32U),
    conversion!(Fptoui, F64 -> I32, I32TruncF64U),
    conversion!(Fptoui, F32 -> I64, I64TruncF32U),
    conversion!(Fptoui, F64 -> I64, I64TruncF64U),
    conversion!(Extf, F32 -> F64, F64PromoteF32),
    conversion!(Truncf, F64 -> F32, F32DemoteF64),
];

/// Lowers each operation of [`CONVERSIONS`]. An integer extension or
/// truncation from or to an 8- or 16-bit integer lowers through
/// [`lower_narrow_conversion`] instead.
struct ArithConversionPattern {
    roots: Vec<OpName>,
}

impl ArithConversionPattern {
    fn new() -> Self {
        // An operation named by several rows is a root once: the applicator
        // registers a pattern once per root.
        let roots = CONVERSIONS.iter().map(|&(name, ..)| name).collect();
        Self { roots }
    }
}

impl RewritePattern for ArithConversionPattern {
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
        let operand = ctx.op_operands(op)[0];
        let dst_ty = ctx.op_result_types(op)[0];
        let src_ty = ctx.value_ty(operand);
        if is_narrow(ctx, src_ty) || is_narrow(ctx, dst_ty) {
            return lower_narrow_conversion(ctx, op, rewriter, name);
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
        let (src, dst) = (num_type(ctx, src_ty)?, num_type(ctx, dst_ty)?);
        let &(.., build) = CONVERSIONS
            .iter()
            .find(|&&(from, s, d, _)| from == name && s == src && d == dst)?;
        let loc = ctx.op(op).location;
        rewriter.replace_op(build(ctx, loc, operand, dst_ty));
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
    name: OpName,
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
    let truncates = name == arith::Trunci::NAME;
    let signed = name == arith::Extsi::NAME;
    if truncates && src == 64 {
        let wrap = wasm_dialect::I32WrapI64::operands(operand)
            .results(dst_ty)
            .build(ctx, loc);
        rewriter.replace_op(wrap.op_ref());
        return Some(());
    }
    let i32_ty = intern_i32_type(ctx);
    // The width to normalize from, and the type of the normalized `i32`.
    let (width, normalized_ty) = if truncates {
        (dst, dst_ty)
    } else if signed || name == arith::Extui::NAME {
        (src, if dst == 64 { i32_ty } else { dst_ty })
    } else {
        return None;
    };
    let normalized = match (signed, width) {
        (true, 8) => wasm_dialect::I32Extend8S::operands(operand)
            .results(normalized_ty)
            .build(ctx, loc)
            .op_ref(),
        (true, _) => wasm_dialect::I32Extend16S::operands(operand)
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
    let widen = if signed {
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

// ============================================================================
// Helpers
// ============================================================================

/// The Wasm number type that holds an `arith` operand or result.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NumType {
    I32,
    I64,
    F32,
    F64,
}

/// The Wasm number type that holds `ty`.
///
/// Integers up to 32 bits are held in an `i32`, 64-bit integers in an
/// `i64`, and `core` floats in the float of their width. Other types have
/// none, and patterns leave their operations unconverted so the conversion
/// boundary rejects them.
fn num_type(ctx: &IrContext, ty: TypeRef) -> Option<NumType> {
    if let Some(width) = FloatLike::width(ctx, ty) {
        return Some(if width == 32 {
            NumType::F32
        } else {
            NumType::F64
        });
    }
    match IntegerLike::width(ctx, ty) {
        Some(64) => Some(NumType::I64),
        Some(width) if width <= 32 => Some(NumType::I32),
        _ => None,
    }
}

/// Intern a core.i32 type.
fn intern_i32_type(ctx: &mut IrContext) -> TypeRef {
    core::I32::type_ref(ctx)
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
    fn each_operation_lowers_to_its_wasm_counterpart() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"
core.module @test {
  func.func @f(%a: core.i32, %b: core.i32, %v: core.i64, %w: core.i64, %x: core.f32, %y: core.f32, %p: core.f64, %q: core.f64) {
    %addi32 = arith.addi %a, %b : core.i32
    %addi64 = arith.addi %v, %w : core.i64
    %subi32 = arith.subi %a, %b : core.i32
    %subi64 = arith.subi %v, %w : core.i64
    %muli32 = arith.muli %a, %b : core.i32
    %muli64 = arith.muli %v, %w : core.i64
    %divsi32 = arith.divsi %a, %b : core.i32
    %divsi64 = arith.divsi %v, %w : core.i64
    %divui32 = arith.divui %a, %b : core.i32
    %divui64 = arith.divui %v, %w : core.i64
    %remsi32 = arith.remsi %a, %b : core.i32
    %remsi64 = arith.remsi %v, %w : core.i64
    %remui32 = arith.remui %a, %b : core.i32
    %remui64 = arith.remui %v, %w : core.i64
    %andi32 = arith.andi %a, %b : core.i32
    %andi64 = arith.andi %v, %w : core.i64
    %ori32 = arith.ori %a, %b : core.i32
    %ori64 = arith.ori %v, %w : core.i64
    %xori32 = arith.xori %a, %b : core.i32
    %xori64 = arith.xori %v, %w : core.i64
    %shli32 = arith.shli %a, %b : core.i32
    %shli64 = arith.shli %v, %w : core.i64
    %shrsi32 = arith.shrsi %a, %b : core.i32
    %shrsi64 = arith.shrsi %v, %w : core.i64
    %shrui32 = arith.shrui %a, %b : core.i32
    %shrui64 = arith.shrui %v, %w : core.i64
    %addf32 = arith.addf %x, %y : core.f32
    %addf64 = arith.addf %p, %q : core.f64
    %subf32 = arith.subf %x, %y : core.f32
    %subf64 = arith.subf %p, %q : core.f64
    %mulf32 = arith.mulf %x, %y : core.f32
    %mulf64 = arith.mulf %p, %q : core.f64
    %divf32 = arith.divf %x, %y : core.f32
    %divf64 = arith.divf %p, %q : core.f64
    %negi32 = arith.negi %a : core.i32
    %negi64 = arith.negi %v : core.i64
    %negf32 = arith.negf %x : core.f32
    %negf64 = arith.negf %p : core.f64
    %eq32 = arith.cmpi eq, %a, %b : core.i32
    %eq64 = arith.cmpi eq, %v, %w : core.i64
    %ne32 = arith.cmpi ne, %a, %b : core.i32
    %ne64 = arith.cmpi ne, %v, %w : core.i64
    %slt32 = arith.cmpi slt, %a, %b : core.i32
    %slt64 = arith.cmpi slt, %v, %w : core.i64
    %sle32 = arith.cmpi sle, %a, %b : core.i32
    %sle64 = arith.cmpi sle, %v, %w : core.i64
    %sgt32 = arith.cmpi sgt, %a, %b : core.i32
    %sgt64 = arith.cmpi sgt, %v, %w : core.i64
    %sge32 = arith.cmpi sge, %a, %b : core.i32
    %sge64 = arith.cmpi sge, %v, %w : core.i64
    %ult32 = arith.cmpi ult, %a, %b : core.i32
    %ult64 = arith.cmpi ult, %v, %w : core.i64
    %ule32 = arith.cmpi ule, %a, %b : core.i32
    %ule64 = arith.cmpi ule, %v, %w : core.i64
    %ugt32 = arith.cmpi ugt, %a, %b : core.i32
    %ugt64 = arith.cmpi ugt, %v, %w : core.i64
    %uge32 = arith.cmpi uge, %a, %b : core.i32
    %uge64 = arith.cmpi uge, %v, %w : core.i64
    %oeq32 = arith.cmpf oeq, %x, %y : core.f32
    %oeq64 = arith.cmpf oeq, %p, %q : core.f64
    %une32 = arith.cmpf une, %x, %y : core.f32
    %une64 = arith.cmpf une, %p, %q : core.f64
    %olt32 = arith.cmpf olt, %x, %y : core.f32
    %olt64 = arith.cmpf olt, %p, %q : core.f64
    %ole32 = arith.cmpf ole, %x, %y : core.f32
    %ole64 = arith.cmpf ole, %p, %q : core.f64
    %ogt32 = arith.cmpf ogt, %x, %y : core.f32
    %ogt64 = arith.cmpf ogt, %p, %q : core.f64
    %oge32 = arith.cmpf oge, %x, %y : core.f32
    %oge64 = arith.cmpf oge, %p, %q : core.f64
    %extsi = arith.extsi %a : core.i32 to core.i64
    %extui = arith.extui %a : core.i32 to core.i64
    %trunci = arith.trunci %v : core.i64 to core.i32
    %sitofp32_32 = arith.sitofp %a : core.i32 to core.f32
    %sitofp32_64 = arith.sitofp %a : core.i32 to core.f64
    %sitofp64_32 = arith.sitofp %v : core.i64 to core.f32
    %sitofp64_64 = arith.sitofp %v : core.i64 to core.f64
    %uitofp32_32 = arith.uitofp %a : core.i32 to core.f32
    %uitofp32_64 = arith.uitofp %a : core.i32 to core.f64
    %uitofp64_32 = arith.uitofp %v : core.i64 to core.f32
    %uitofp64_64 = arith.uitofp %v : core.i64 to core.f64
    %fptosi32_32 = arith.fptosi %x : core.f32 to core.i32
    %fptosi64_32 = arith.fptosi %p : core.f64 to core.i32
    %fptosi32_64 = arith.fptosi %x : core.f32 to core.i64
    %fptosi64_64 = arith.fptosi %p : core.f64 to core.i64
    %fptoui32_32 = arith.fptoui %x : core.f32 to core.i32
    %fptoui64_32 = arith.fptoui %p : core.f64 to core.i32
    %fptoui32_64 = arith.fptoui %x : core.f32 to core.i64
    %fptoui64_64 = arith.fptoui %p : core.f64 to core.i64
    %extf = arith.extf %x : core.f32 to core.f64
    %truncf = arith.truncf %p : core.f64 to core.f32
    func.return
  }
}
"#,
        );

        lower(&mut ctx, module, TypeConverter::new());

        insta::assert_snapshot!(module.op().display(&ctx).to_string());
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
