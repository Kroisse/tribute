//! Which values of an `adt` operation are aggregates, for representation
//! selection (`design/abi-boundary.md` § "표현 선택").

use trunk_ir::context::IrContext;
use trunk_ir::ops::DialectOp;
use trunk_ir::refs::TypeRef;

use super::{
    Array, ArrayConst, ArrayGet, ArrayLen, ArrayNew, ArrayOf, ArraySet, ArraySplice, Enum, Struct,
    StructGet, StructNew, StructUpdate, VariantGet, VariantIs, VariantNew, VariantTag,
};
use trunk_ir::ops::DialectType;

/// Whether `ty` is the type of an aggregate value: an `adt.struct`,
/// `adt.enum`, or `adt.array`, which representation selection puts in a
/// box.
pub fn is_aggregate(ctx: &IrContext, ty: TypeRef) -> bool {
    Struct::matches(ctx, ty) || Enum::matches(ctx, ty) || Array::matches(ctx, ty)
}

/// The aggregate values an operation reads and builds as values: the `adt`
/// operations, and the operations of other dialects that read or build an
/// `adt` value, such as `tribute_io.write`. Representation selection takes
/// the value an operation reads out of its box and puts the value it builds
/// into one; a field or element value the operation stores or reads keeps
/// the storage representation of its field.
#[trunk_ir::op_interface]
pub trait ValueAccess: DialectOp {
    /// The position of the operand holding the aggregate the operation
    /// reads or updates, if any.
    fn accessed_operand(&self, ctx: &IrContext) -> Option<u32>;

    /// Whether the result is a new aggregate value, rather than a value read
    /// out of one.
    fn builds(&self, ctx: &IrContext) -> bool;
}

macro_rules! builds {
    ($($op:ty),* $(,)?) => {$(
        impl ValueAccess for $op {
            fn accessed_operand(&self, _ctx: &IrContext) -> Option<u32> {
                None
            }

            fn builds(&self, _ctx: &IrContext) -> bool {
                true
            }
        }
    )*};
}

/// Operations whose first operand is the aggregate they read (`ref`) or
/// update (`source`), and whether they build a new one.
macro_rules! accesses_first {
    ($builds:literal: $($op:ty),* $(,)?) => {$(
        impl ValueAccess for $op {
            fn accessed_operand(&self, _ctx: &IrContext) -> Option<u32> {
                Some(0)
            }

            fn builds(&self, _ctx: &IrContext) -> bool {
                $builds
            }
        }
    )*};
}

builds!(StructNew, VariantNew, ArrayNew, ArrayOf, ArrayConst);
accesses_first!(true: StructUpdate, ArraySet, ArraySplice);
accesses_first!(false: StructGet, VariantIs, VariantTag, VariantGet, ArrayGet, ArrayLen);
