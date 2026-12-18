//! Declarations of external C functions that passes share.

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
    use trunk_ir::attr_kind::SymbolVisibility;
    use trunk_ir::callable::{CallableBody, classify_callable_body};
    use trunk_ir::dialect::core;
    use trunk_ir::ops::{DialectOp, DialectType};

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
        assert_eq!(
            func::Func::from_op(&ctx, op).unwrap().sym_visibility(&ctx),
            SymbolVisibility::Private
        );
        let signature =
            func::FuncSig::from_type_ref(&ctx, ctx.op_attrs(op).get_type("type").unwrap()).unwrap();
        assert_eq!(signature.inputs(&ctx), &[ptr, i32]);
        assert_eq!(signature.results(&ctx), &[ptr]);
    }
}
