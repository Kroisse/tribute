//! Lower the `std::runtime::Slots` and `std::runtime::ByteArray` intrinsics
//! to `adt` array operations, and the representation intrinsics of a
//! primitive type to their argument.
//!
//! Each array intrinsic is one `adt.array_*` operation (`design/types.md`,
//! "Slots" and "ByteArray"); a byte read is zero-extended to the `Nat` it
//! returns. A representation intrinsic converts between a primitive type and
//! its representation, which share one IR type (`design/types.md`,
//! "Primitive 타입의 표현"). Positions and lengths are `Nat` at the call and `core.index` at
//! the array, converted with `arith.index_castui`; a length that does not
//! fit `Nat` is truncated, as `Nat` bounds every array the runtime builds. A call is selected through
//! the declaration its callee names and that declaration's verified compiler
//! intrinsic identity, never by the callee's spelling. The declarations,
//! generic and specialized, are removed afterwards, so a declaration used
//! other than as the callee of a call of its shape, such as a function
//! value, is rejected before anything is rewritten.

use tribute_ir::dialect::adt;
use trunk_ir::analysis::AnalysisCache;
use trunk_ir::context::IrContext;
use trunk_ir::dialect::{arith, core, func};
use trunk_ir::pass::{Pass, PassRunResult};
use trunk_ir::refs::{OpRef, TypeRef, ValueRef};
use trunk_ir::rewrite::PatternRewriter;
use trunk_ir::types::{Attribute, Location};

use crate::intrinsic_lowering::{IntrinsicLowering, lower_intrinsics};

/// One `Slots` operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlotsOp {
    Empty,
    Len,
    Get,
    Insert,
    Remove,
    Replace,
    /// `ByteArray::get`: an element read widened to `Nat`.
    ByteGet,
    /// `T::impl::repr` or `T::impl::from_repr`: the value itself.
    Representation,
}

impl SlotsOp {
    fn from_identity(identity: &str) -> Option<Self> {
        if tribute_ir::runtime_items::REPRESENTATION_INTRINSICS.contains(&identity) {
            return Some(Self::Representation);
        }
        if let Some(name) = identity.strip_prefix("std::runtime::ByteArray::") {
            return Some(match name {
                "len" => Self::Len,
                "get" => Self::ByteGet,
                _ => return None,
            });
        }
        Some(match identity.strip_prefix("std::runtime::Slots::")? {
            "empty" => Self::Empty,
            "len" => Self::Len,
            "get" => Self::Get,
            "insert" => Self::Insert,
            "remove" => Self::Remove,
            "replace" => Self::Replace,
            _ => return None,
        })
    }

    fn arity(self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Len | Self::Representation => 1,
            Self::Get | Self::ByteGet | Self::Remove => 2,
            Self::Insert | Self::Replace => 3,
        }
    }
}

/// Lowers every call to a `Slots` intrinsic and removes the declarations.
pub struct LowerSlotsIntrinsics;

impl Pass for LowerSlotsIntrinsics {
    type Target = core::Module;

    fn name(&self) -> &'static str {
        "lower-slots-intrinsics"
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

impl IntrinsicLowering for LowerSlotsIntrinsics {
    type Intrinsic = SlotsOp;

    const FAMILY: &'static str = "Slots";

    fn classify(&self, _ctx: &IrContext, _function: func::Func, identity: &str) -> Option<SlotsOp> {
        SlotsOp::from_identity(identity)
    }

    fn accepts_call(&self, ctx: &IrContext, call: func::Call, slots_op: SlotsOp) -> bool {
        let op = call.op_ref();
        ctx.op_operands(op).len() == slots_op.arity() && ctx.op_results(op).len() == 1
    }

    fn lower_call(
        &self,
        ctx: &mut IrContext,
        call: func::Call,
        slots_op: SlotsOp,
        rewriter: &mut PatternRewriter<'_>,
    ) {
        let op = call.op_ref();
        let args = ctx.op_operands(op).to_vec();
        let result_ty = ctx.op_result_types(op)[0];
        let location = ctx.op(op).location;
        if slots_op == SlotsOp::Representation {
            // A primitive value and its representation share one IR type.
            rewriter.erase_op(vec![args[0]]);
            return;
        }
        let mut lower = Lowering {
            ctx,
            rewriter,
            location,
        };
        let lowered = match slots_op {
            SlotsOp::Representation => unreachable!("forwarded above"),
            SlotsOp::Empty => adt::ArrayOf::operands([])
                .r#type(result_ty)
                .build(lower.ctx, location)
                .op_ref(),
            SlotsOp::Len => {
                let len = adt::ArrayLen::operands(args[0]).build(lower.ctx, location);
                lower.insert(len.op_ref());
                arith::IndexCastui::operands(len.result(lower.ctx))
                    .results(result_ty)
                    .build(lower.ctx, location)
                    .op_ref()
            }
            SlotsOp::Get => {
                let at = lower.position(args[1]);
                adt::ArrayGet::operands(args[0], at)
                    .build(lower.ctx, location)
                    .op_ref()
            }
            SlotsOp::ByteGet => {
                let at = lower.position(args[1]);
                let byte = adt::ArrayGet::operands(args[0], at).build(lower.ctx, location);
                lower.insert(byte.op_ref());
                arith::Extui::operands(byte.result(lower.ctx))
                    .results(result_ty)
                    .build(lower.ctx, location)
                    .op_ref()
            }
            SlotsOp::Insert => {
                let at = lower.position(args[1]);
                lower.splice(result_ty, args[0], at, at, Some(args[2]))
            }
            SlotsOp::Remove => {
                let at = lower.position(args[1]);
                let after = lower.successor(at);
                lower.splice(result_ty, args[0], at, after, None)
            }
            SlotsOp::Replace => {
                let at = lower.position(args[1]);
                adt::ArraySet::operands(args[0], at, args[2])
                    .build(lower.ctx, location)
                    .op_ref()
            }
        };
        rewriter.replace_op(lowered);
    }
}

/// Builds the operations one call lowers to, inserting all but the last.
struct Lowering<'a, 'r> {
    ctx: &'a mut IrContext,
    rewriter: &'a mut PatternRewriter<'r>,
    location: Location,
}

impl Lowering<'_, '_> {
    fn insert(&mut self, op: OpRef) {
        self.rewriter.insert_op(op);
    }

    fn index_type(&mut self) -> TypeRef {
        core::Index::type_ref(self.ctx)
    }

    /// A `Nat` position as an array index. A `Nat` is never negative.
    fn position(&mut self, at: ValueRef) -> ValueRef {
        let index_ty = self.index_type();
        let cast = arith::IndexCastui::operands(at)
            .results(index_ty)
            .build(self.ctx, self.location);
        self.insert(cast.op_ref());
        cast.result(self.ctx)
    }

    /// The index after `at`.
    fn successor(&mut self, at: ValueRef) -> ValueRef {
        let index_ty = self.index_type();
        let one = arith::Constant::operands()
            .value(Attribute::Int(1))
            .results(index_ty)
            .build(self.ctx, self.location);
        self.insert(one.op_ref());
        let after = arith::Addi::operands(at, one.result(self.ctx)).build(self.ctx, self.location);
        self.insert(after.op_ref());
        after.result(self.ctx)
    }

    fn splice(
        &mut self,
        array_ty: TypeRef,
        source: ValueRef,
        start: ValueRef,
        end: ValueRef,
        element: Option<ValueRef>,
    ) -> OpRef {
        adt::ArraySplice::operands(source, start, end, element)
            .r#type(array_ty)
            .build(self.ctx, self.location)
            .op_ref()
    }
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
        LowerSlotsIntrinsics
            .run(&mut ctx, core, &mut Default::default())
            .unwrap();
        module.op().display(&ctx).to_string()
    }

    #[test]
    fn lowers_each_operation_to_one_array_operation() {
        let output = lower(
            r#"core.module @test {
  func.func private @"std::runtime::Slots::empty$Nat"() -> adt.array<core.i32> attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::runtime::Slots::empty"}
  func.func private @"std::runtime::Slots::len$Nat"(%s: adt.array<core.i32>) -> core.i32 attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::runtime::Slots::len"}
  func.func private @"std::runtime::Slots::get$Nat"(%s: adt.array<core.i32>, %at: core.i32) -> core.i32 attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::runtime::Slots::get"}
  func.func private @"std::runtime::Slots::insert$Nat"(%s: adt.array<core.i32>, %at: core.i32, %v: core.i32) -> adt.array<core.i32> attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::runtime::Slots::insert"}
  func.func private @"std::runtime::Slots::remove$Nat"(%s: adt.array<core.i32>, %at: core.i32) -> adt.array<core.i32> attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::runtime::Slots::remove"}
  func.func private @"std::runtime::Slots::replace$Nat"(%s: adt.array<core.i32>, %at: core.i32, %v: core.i32) -> adt.array<core.i32> attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::runtime::Slots::replace"}
  func.func private @"std::runtime::Slots::empty"() -> adt.array<tribute_rt.anyref> attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::runtime::Slots::empty"}
  func.func @run(%at: core.i32, %v: core.i32) -> core.i32 {
    %0 = func.call @"std::runtime::Slots::empty$Nat"() : () -> adt.array<core.i32>
    %1 = func.call @"std::runtime::Slots::insert$Nat"(%0, %at, %v) : (adt.array<core.i32>, core.i32, core.i32) -> adt.array<core.i32>
    %2 = func.call @"std::runtime::Slots::replace$Nat"(%1, %at, %v) : (adt.array<core.i32>, core.i32, core.i32) -> adt.array<core.i32>
    %3 = func.call @"std::runtime::Slots::remove$Nat"(%2, %at) : (adt.array<core.i32>, core.i32) -> adt.array<core.i32>
    %4 = func.call @"std::runtime::Slots::get$Nat"(%1, %at) : (adt.array<core.i32>, core.i32) -> core.i32
    %5 = func.call @"std::runtime::Slots::len$Nat"(%3) : (adt.array<core.i32>) -> core.i32
    func.return %5
  }
}"#,
        );
        insta::assert_snapshot!(output, @"
        core.module @test {
          func.func @run(%0: core.i32, %1: core.i32) -> core.i32 {
              %2 = adt.array_of {type = adt.array<core.i32>} : adt.array<core.i32>
              %3 = arith.index_castui %0 : core.i32 to core.index
              %4 = adt.array_splice %2 [%3, %3] (%1) attributes {type = adt.array<core.i32>} : adt.array<core.i32>
              %5 = arith.index_castui %0 : core.i32 to core.index
              %6 = adt.array_set %4[%5] = %1 : adt.array<core.i32>
              %7 = arith.index_castui %0 : core.i32 to core.index
              %8 = arith.constant 1 : core.index
              %9 = arith.addi %7, %8 : core.index
              %10 = adt.array_splice %6 [%7, %9] () attributes {type = adt.array<core.i32>} : adt.array<core.i32>
              %11 = arith.index_castui %0 : core.i32 to core.index
              %12 = adt.array_get %4, %11 : core.i32
              %13 = adt.array_len %10 : core.index
              %14 = arith.index_castui %13 : core.index to core.i32
              func.return %14
          }
        }
        ");
    }

    #[test]
    fn lowers_byte_array_reads_to_widened_array_reads() {
        let output = lower(
            r#"core.module @test {
  func.func private @"std::runtime::ByteArray::len"(%b: adt.array<core.i8>) -> core.i32 attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::runtime::ByteArray::len"}
  func.func private @"std::runtime::ByteArray::get"(%b: adt.array<core.i8>, %at: core.i32) -> core.i32 attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::runtime::ByteArray::get"}
  func.func @run(%b: adt.array<core.i8>, %at: core.i32) -> core.i32 {
    %0 = func.call @"std::runtime::ByteArray::len"(%b) : (adt.array<core.i8>) -> core.i32
    %1 = func.call @"std::runtime::ByteArray::get"(%b, %at) : (adt.array<core.i8>, core.i32) -> core.i32
    func.return %1
  }
}"#,
        );
        insta::assert_snapshot!(output, @"
        core.module @test {
          func.func @run(%0: adt.array<core.i8>, %1: core.i32) -> core.i32 {
              %2 = adt.array_len %0 : core.index
              %3 = arith.index_castui %2 : core.index to core.i32
              %4 = arith.index_castui %1 : core.i32 to core.index
              %5 = adt.array_get %0, %4 : core.i8
              %6 = arith.extui %5 : core.i8 to core.i32
              func.return %6
          }
        }
        ");
    }

    #[test]
    fn handles_every_registered_identity() {
        for identity in tribute_ir::runtime_items::SLOTS_INTRINSICS
            .into_iter()
            .chain(tribute_ir::runtime_items::BYTE_ARRAY_INTRINSICS)
            .chain(tribute_ir::runtime_items::REPRESENTATION_INTRINSICS)
        {
            assert!(SlotsOp::from_identity(identity).is_some(), "{identity}");
        }
        assert_eq!(SlotsOp::from_identity("std::runtime::Slots::set"), None);
        assert_eq!(SlotsOp::from_identity("std::Int::+"), None);
        assert_eq!(LowerSlotsIntrinsics.name(), "lower-slots-intrinsics");
    }

    #[test]
    fn rejects_a_function_value_before_rewriting() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func private @"std::runtime::Slots::len$Nat"(%s: adt.array<core.i32>) -> core.i32 attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::runtime::Slots::len"}
  func.func @run(%s: adt.array<core.i32>) -> core.i32 {
    %0 = func.call @"std::runtime::Slots::len$Nat"(%s) : (adt.array<core.i32>) -> core.i32
    %f = func.constant @"std::runtime::Slots::len$Nat" : (adt.array<core.i32>) -> core.i32
    func.return %0
  }
}"#,
        );
        let before = module.op().display(&ctx).to_string();
        let core = core::Module::from_op(&ctx, module.op()).expect("core.module");
        let error = LowerSlotsIntrinsics
            .run(&mut ctx, core, &mut Default::default())
            .expect_err("a function value is rejected");
        assert!(error.to_string().contains("func.constant"), "{error}");
        assert_eq!(module.op().display(&ctx).to_string(), before);
    }

    #[test]
    fn rejects_a_call_of_another_shape_before_rewriting() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func private @"std::runtime::Slots::len$Nat"(%s: adt.array<core.i32>) -> core.i32 attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::runtime::Slots::len"}
  func.func @run(%s: adt.array<core.i32>, %n: core.i32) -> core.i32 {
    %0 = func.call @"std::runtime::Slots::len$Nat"(%s) : (adt.array<core.i32>) -> core.i32
    %1 = func.call @"std::runtime::Slots::len$Nat"(%s, %n) : (adt.array<core.i32>, core.i32) -> core.i32
    func.return %0
  }
}"#,
        );
        let before = module.op().display(&ctx).to_string();
        let core = core::Module::from_op(&ctx, module.op()).expect("core.module");
        let error = LowerSlotsIntrinsics
            .run(&mut ctx, core, &mut Default::default())
            .expect_err("a call of another shape is rejected");
        assert!(error.to_string().contains("func.call"), "{error}");
        assert_eq!(module.op().display(&ctx).to_string(), before);
    }

    #[test]
    fn leaves_a_same_spelled_function_without_the_identity() {
        let input = r#"core.module @test {
  func.func @"std::runtime::Slots::len"(%n: core.i32) -> core.i32 {
    func.return %n
  }
  func.func @run(%n: core.i32) -> core.i32 {
    %0 = func.call @"std::runtime::Slots::len"(%n) : (core.i32) -> core.i32
    func.return %0
  }
}"#;
        let mut ctx = IrContext::new();
        let before = parse_test_module(&mut ctx, input)
            .op()
            .display(&ctx)
            .to_string();
        assert_eq!(lower(input), before);
    }
}
