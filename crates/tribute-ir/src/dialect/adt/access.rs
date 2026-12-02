//! Which values of an `adt` operation are aggregates, for representation
//! selection (`design/abi-boundary.md` § "표현 선택").

use trunk_ir::context::IrContext;
use trunk_ir::ops::DialectOp;
use trunk_ir::refs::ValueRef;

use super::{
    ArrayConst, ArrayGet, ArrayLen, ArrayNew, ArrayOf, ArraySet, ArraySplice, StructGet, StructNew,
    StructUpdate, VariantGet, VariantIs, VariantNew, VariantTag,
};

/// The aggregate values an operation reads and builds as values: the `adt`
/// operations, and the operations of other dialects that read or build an
/// `adt` value, such as `tribute_io.write`. Representation selection takes
/// the value an operation reads out of its box and puts the value it builds
/// into one; a field or element value the operation stores or reads keeps
/// the storage representation of its field.
#[trunk_ir::op_interface]
pub trait ValueAccess: DialectOp {
    /// The operand holding the aggregate the operation reads or updates, if
    /// any.
    fn accessed(&self, ctx: &IrContext) -> Option<ValueRef>;

    /// Whether the result is a new aggregate value, rather than a value read
    /// out of one.
    fn builds(&self, ctx: &IrContext) -> bool;
}

macro_rules! builds {
    ($($op:ty),* $(,)?) => {$(
        impl ValueAccess for $op {
            fn accessed(&self, _ctx: &IrContext) -> Option<ValueRef> {
                None
            }

            fn builds(&self, _ctx: &IrContext) -> bool {
                true
            }
        }
    )*};
}

macro_rules! updates {
    ($($op:ty => $source:ident),* $(,)?) => {$(
        impl ValueAccess for $op {
            fn accessed(&self, ctx: &IrContext) -> Option<ValueRef> {
                Some(self.$source(ctx))
            }

            fn builds(&self, _ctx: &IrContext) -> bool {
                true
            }
        }
    )*};
}

macro_rules! reads {
    ($($op:ty),* $(,)?) => {$(
        impl ValueAccess for $op {
            fn accessed(&self, ctx: &IrContext) -> Option<ValueRef> {
                Some(self.r#ref(ctx))
            }

            fn builds(&self, _ctx: &IrContext) -> bool {
                false
            }
        }
    )*};
}

builds!(StructNew, VariantNew, ArrayNew, ArrayOf, ArrayConst);
updates!(StructUpdate => source, ArraySet => source, ArraySplice => source);
reads!(
    StructGet, VariantIs, VariantTag, VariantGet, ArrayGet, ArrayLen
);
