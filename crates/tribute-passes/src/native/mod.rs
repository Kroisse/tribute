//! Native lowering passes for Tribute.
//!
//! This module contains Tribute-specific passes that lower high-level Tribute IR
//! to native (Cranelift) dialect operations.
//!
//! ## Passes
//!
//! - `entrypoint`: Generate C ABI `main` wrapper for native binaries
//! - `type_converter`: Native type converter for IR-level type transformations
//! - `adt_rc_header`: Lower `adt.struct_new` to clif alloc + RC header init + field stores
//! - `array_to_clif`: Lower the `adt` array operations, from `adt_rc_header`
//! - `struct_to_mem`: Lower the `adt.struct` layout of field accesses to `mem.struct`
//! - `descriptor_to_clif`: Lower `tribute_rtti.descriptor` to a read of the RC header
//! - `tribute_rt_to_clif`: Lower `tribute_rt.box_*`/`unbox_*` to clif alloc + load/store
//! - `rc_optimization`: Eliminate redundant local retain/release pairs
//! - `rc_lowering`: Lower `tribute_rt.retain`/`release` to inline `clif.*` ops
//! - `sanitize_access`: Check every memory access of a sanitized build

pub mod adapt_closure_layout;
pub mod adt_rc_header;
pub mod adt_to_clif;
mod array_layout;
mod array_to_clif;
pub mod cast_legalization;
pub mod clif_lowering;
pub mod const_to_native;
pub mod descriptor_records;
pub mod descriptor_to_clif;
pub mod entrypoint;
pub mod io;
pub mod list;
pub mod optimization;
pub mod ownership_lowering;
pub mod ownership_plan;
mod ownership_transfers;
pub mod rc_lowering;
pub mod rc_materialization;
pub mod rc_optimization;
pub mod rtti;
pub mod sanitize_access;
pub mod struct_to_mem;
pub mod tribute_rt_to_clif;
pub mod type_converter;

use trunk_ir::OperationDataBuilder;
use trunk_ir::context::IrContext;
use trunk_ir::dialect::func;
use trunk_ir::refs::{OpRef, TypeRef};
use trunk_ir::types::{Attribute, Location};

/// Build a bodyless extern `func.func` declaration with `abi = "C"`.
///
/// This is the common pattern for declaring external runtime functions
/// that are linked at native code generation time.
pub(crate) fn build_extern_func(
    ctx: &mut IrContext,
    loc: Location,
    name: &str,
    params: &[TypeRef],
    result: TypeRef,
) -> OpRef {
    let func_ty = func::func_sig(ctx, params.iter().copied(), [result]).as_type_ref();

    let data = OperationDataBuilder::new(loc, "func.func")
        .attr("sym_name", Attribute::String(ctx.intern_str(name)))
        .attr("type", Attribute::Type(func_ty))
        .attr("abi", ctx.string_attr("C"))
        .attr("sym_visibility", ctx.string_attr("private"))
        .build(ctx);
    ctx.create_op(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use trunk_ir::Span;
    use trunk_ir::callable::{CallableBody, classify_callable_body};
    use trunk_ir::dialect::core;
    use trunk_ir::ops::DialectType;

    #[test]
    fn runtime_externs_have_a_signature_and_binding_but_no_body() {
        let mut ctx = IrContext::new();
        let path = ctx.intern_path("test.ir");
        let loc = Location::new(path, Span::new(0, 0));
        let ptr = core::Ptr::params().intern(&mut ctx).as_type_ref();
        let i32 = trunk_ir::TypeDataBuilder::new("core.i32").intern(&mut ctx);
        let op = build_extern_func(&mut ctx, loc, "runtime", &[ptr, i32], ptr);
        assert_eq!(
            classify_callable_body(&ctx, op),
            Ok(CallableBody::Declaration)
        );
        assert_eq!(ctx.op_attrs(op).get_str("abi"), Some("C"));
        let signature =
            func::FuncSig::from_type_ref(&ctx, ctx.op_attrs(op).get_type("type").unwrap()).unwrap();
        assert_eq!(signature.inputs(&ctx), &[ptr, i32]);
        assert_eq!(signature.results(&ctx), &[ptr]);
    }
}
