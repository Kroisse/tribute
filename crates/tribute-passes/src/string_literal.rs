//! The `adt` operations a byte or string constant becomes on every target.
//!
//! An `adt.bytes_const` is the representation of `Bytes` viewing all of an
//! `adt.array_const` of its bytes, and an `adt.string_const` is the `Leaf` of
//! the prelude `String` holding such a value (`design/string.md` § "Constant
//! lowering"). [`ExpandLiterals`] expands both inside the representation/ABI
//! boundary, before representation selection, so each target lowers only
//! the `adt.array_const` among the results.

use std::ops::ControlFlow;

use derive_more::{Display, Error};

use crate::collections::HashSet;
use tribute_ir::dialect::adt;
use tribute_ir::metadata::{BytesRepr, StringLeaf};
use trunk_ir::analysis::AnalysisCache;
use trunk_ir::context::IrContext;
use trunk_ir::dialect::{arith, core};
use trunk_ir::ops::DialectOp;
use trunk_ir::pass::{Pass, PassRunResult};
use trunk_ir::refs::{OpRef, TypeRef, ValueRef};
use trunk_ir::rewrite::{Module, erase_op};
use trunk_ir::types::{Attribute, Location};
use trunk_ir::walk::{WalkAction, walk_op};

/// The layouts the constants of a module build, from its nominal
/// declarations.
#[derive(Clone, Debug, Default)]
struct LiteralLayouts {
    /// The representation of each `Bytes` value type a constant builds.
    bytes: Vec<BytesRepr>,
    /// The `Leaf` of the prelude `String`, when the module has string
    /// constants and declares it.
    string: Option<StringLeaf>,
}

impl LiteralLayouts {
    /// The layouts of `literals` in `module`: the representation of each
    /// `adt.bytes_const` result type and, when there are string constants,
    /// the `String` leaf and the representation of its `Bytes`.
    fn collect(ctx: &IrContext, module: Module, literals: &[Literal]) -> Self {
        let mut bytes_types = Vec::new();
        let mut strings = false;
        for literal in literals {
            match literal {
                Literal::Bytes(bytes) => {
                    let ty = ctx.value_ty(bytes.result(ctx));
                    if !bytes_types.contains(&ty) {
                        bytes_types.push(ty);
                    }
                }
                Literal::String(_) => strings = true,
            }
        }
        if bytes_types.is_empty() && !strings {
            return Self::default();
        }
        let decls = adt::NominalDecls::collect(ctx, module);
        let string = strings
            .then(|| tribute_ir::metadata::string_leaf(ctx, module, &decls))
            .flatten();
        if let Some(leaf) = string
            && !bytes_types.contains(&leaf.bytes)
        {
            bytes_types.push(leaf.bytes);
        }
        let bytes = bytes_types
            .into_iter()
            .filter_map(|ty| BytesRepr::of(ctx, &decls, ty))
            .collect();
        Self { bytes, string }
    }

    /// The representation of the `Bytes` value type `ty`.
    fn bytes_repr(&self, ty: TypeRef) -> Option<&BytesRepr> {
        self.bytes.iter().find(|repr| repr.ty == ty)
    }

    /// The `Leaf` of the prelude `String`, when string constants need it.
    fn string_leaf(&self) -> Option<StringLeaf> {
        self.string
    }
}

/// A constant of the `Nat` field type `ty`.
fn nat(ctx: &mut IrContext, ty: TypeRef, value: usize, loc: Location) -> arith::Constant {
    arith::Constant::operands()
        .value(Attribute::Int(value as i128))
        .results(ty)
        .build(ctx, loc)
}

/// Build a `repr` value viewing all of `bytes` before `at`, and return it.
fn build_bytes(
    ctx: &mut IrContext,
    repr: &BytesRepr,
    bytes: &[u8],
    at: OpRef,
) -> Result<ValueRef, LiteralError> {
    let nat_ty =
        adt::field_type(ctx, repr.ty, repr.start as usize).ok_or(LiteralError::MissingStartType)?;
    let loc = ctx.op(at).location;
    let array_ty = tribute_ir::runtime_layout::byte_array(ctx);
    let data = adt::ArrayConst::operands()
        .value(bytes.into())
        .results(array_ty)
        .build(ctx, loc);
    let start = nat(ctx, nat_ty, 0, loc);
    let len = nat(ctx, nat_ty, bytes.len(), loc);
    let value =
        adt::StructNew::operands(repr.fields(data.result(ctx), start.result(ctx), len.result(ctx)))
            .results(repr.ty)
            .build(ctx, loc);
    insert_before(
        ctx,
        at,
        [data.op_ref(), start.op_ref(), len.op_ref(), value.op_ref()],
    );
    Ok(value.result(ctx))
}

/// Insert `ops` in order before `at`.
fn insert_before(ctx: &mut IrContext, at: OpRef, ops: impl IntoIterator<Item = OpRef>) {
    let block = at.parent_block(ctx).expect("a constant belongs to a block");
    for op in ops {
        ctx.insert_op_before(block, at, op);
    }
}

/// A byte or string constant to expand.
#[derive(Clone, Copy)]
enum Literal {
    Bytes(adt::BytesConst),
    String(adt::StringConst),
}

impl Literal {
    /// Replace the constant with the `adt` values it stands for.
    fn expand(self, ctx: &mut IrContext, layouts: &LiteralLayouts) -> Result<(), LiteralError> {
        let (op, value) = match self {
            Literal::Bytes(bytes_const) => {
                let op = bytes_const.op_ref();
                let ty = ctx.value_ty(bytes_const.result(ctx));
                let repr = *layouts
                    .bytes_repr(ty)
                    .ok_or(LiteralError::UndeclaredBytes)?;
                let bytes = bytes_const.value(ctx).to_vec();
                (op, build_bytes(ctx, &repr, &bytes, op)?)
            }
            Literal::String(string_const) => {
                let op = string_const.op_ref();
                let leaf = layouts
                    .string_leaf()
                    .ok_or(LiteralError::MissingCanonicalStringType)?;
                let ty = ctx.value_ty(string_const.result(ctx));
                if adt::layout_of(ctx, ty) != Some(leaf.string) {
                    return Err(LiteralError::InvalidStringResultType {
                        actual: ctx.get_type(ty).name.to_text(ctx).into_owned(),
                    });
                }
                let repr = *layouts
                    .bytes_repr(leaf.bytes)
                    .ok_or(LiteralError::UndeclaredBytes)?;
                let text = string_const.value(ctx).as_bytes().to_vec();
                let bytes = build_bytes(ctx, &repr, &text, op)?;
                let string = adt::VariantNew::operands([bytes])
                    .tag(u64::from(leaf.leaf))
                    .results(leaf.string)
                    .build(ctx, ctx.op(op).location);
                insert_before(ctx, op, [string.op_ref()]);
                (op, string.result(ctx))
            }
        };
        let old = ctx.op_result(op, 0);
        ctx.replace_all_uses(old, value);
        erase_op(ctx, op);
        Ok(())
    }
}

/// The distinct payloads of the `adt.array_const` operations in `module`,
/// in first-occurrence order, which each target turns into one static
/// object.
pub(crate) fn array_const_payloads(ctx: &IrContext, module: Module) -> Vec<Vec<u8>> {
    let mut payloads = Vec::new();
    let mut seen = HashSet::default();
    for op in trunk_ir::walk::preorder(ctx, module.op()) {
        if let Ok(constant) = adt::ArrayConst::from_op(ctx, op) {
            seen.get_or_insert_with(constant.value(ctx), |bytes: &[u8]| {
                payloads.push(bytes.to_vec());
                bytes.to_vec()
            });
        }
    }
    payloads
}

/// A byte or string constant this module cannot expand.
#[derive(Debug, Display, Error, PartialEq, Eq)]
pub enum LiteralError {
    #[display("adt.string_const requires the canonical prelude String type")]
    MissingCanonicalStringType,
    #[display("adt.string_const must produce a value of the canonical String type, found {actual}")]
    InvalidStringResultType {
        #[error(not(source))]
        actual: String,
    },
    #[display("a byte or string constant builds a type that is no declared Bytes representation")]
    UndeclaredBytes,
    #[display("the start field of a Bytes representation has no type")]
    MissingStartType,
}

/// Expands every `adt.bytes_const` and `adt.string_const` of a module into
/// `adt` values over an `adt.array_const`.
pub struct ExpandLiterals;

impl Pass for ExpandLiterals {
    type Target = core::Module;

    fn name(&self) -> &'static str {
        "expand-literals"
    }

    fn run(
        &mut self,
        ctx: &mut IrContext,
        target: core::Module,
        _analyses: &mut AnalysisCache,
    ) -> PassRunResult {
        let module: Module = target.into();
        // Each constant expands on its own into operations that are not
        // constants, so the walk that finds them is the only one needed.
        let mut literals = Vec::new();
        let _ = walk_op::<()>(ctx, module.op(), &mut |op| {
            if let Ok(bytes) = adt::BytesConst::from_op(ctx, op) {
                literals.push(Literal::Bytes(bytes));
            } else if let Ok(string) = adt::StringConst::from_op(ctx, op) {
                literals.push(Literal::String(string));
            }
            ControlFlow::Continue(WalkAction::Advance)
        });
        if literals.is_empty() {
            return Ok(());
        }
        let layouts = LiteralLayouts::collect(ctx, module, &literals);
        for literal in literals {
            literal.expand(ctx, &layouts)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use trunk_ir::parser::parse_test_module;

    const STRINGS: &str = r#"core.module @test {
  !Bytes = adt.struct<"std::Bytes", (core.i32, adt.array<core.i8>, core.i32)>
  !PreludeString = adt.enum<"String", [(core.i32), (!Bytes)]>
  !UserString = adt.enum<"user::String", [(!Bytes), (core.i32)]>
  adt.struct_decl "std::Bytes" !Bytes ["len", "data", "start"]
  adt.enum_decl "String" !PreludeString ["Branch", "Leaf"]
  adt.enum_decl "user::String" !UserString ["Leaf", "Branch"]
  func.func @main() -> !PreludeString {
    %string = adt.string_const "hello" : !PreludeString
    func.return %string
  }
}"#;

    fn type_alias(ctx: &IrContext, name: &str) -> TypeRef {
        ctx.type_aliases()
            .iter()
            .find_map(|(alias, ty)| (*alias == name).then_some(*ty))
            .unwrap_or_else(|| panic!("missing type alias !{name}"))
    }

    fn attach_string(ctx: &mut IrContext, module: Module, name: &str) {
        let string = type_alias(ctx, name);
        tribute_ir::metadata::WellKnownTypes {
            string: Some(string),
        }
        .attach(ctx, module.op());
    }

    fn expand(ctx: &mut IrContext, module: Module) -> PassRunResult {
        let core = core::Module::from_op(ctx, module.op()).expect("core.module");
        ExpandLiterals.run(ctx, core, &mut AnalysisCache::new())
    }

    #[test]
    fn a_string_is_the_declared_leaf_of_bytes_over_an_array_constant() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(&mut ctx, STRINGS);
        attach_string(&mut ctx, module, "PreludeString");

        expand(&mut ctx, module).expect("the string constant expands");

        let output = module.op().display(&ctx).to_string();
        assert!(!output.contains("adt.string_const"), "{output}");
        assert!(
            output.contains(r#"adt.array_const dense<"0x68656C6C6F">"#),
            "{output}"
        );
        // The declarations, not fixed positions, place the fields and
        // locate `Leaf`: `len`, `data`, `start`.
        assert!(output.contains("adt.struct_new(%2, %0, %1)"), "{output}");
        assert!(output.contains("adt.variant_new 1("), "{output}");
    }

    #[test]
    fn a_user_lookalike_is_not_the_string() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(&mut ctx, STRINGS);
        attach_string(&mut ctx, module, "UserString");

        let error = expand(&mut ctx, module).expect_err("the result is not the String");

        assert!(
            error
                .to_string()
                .contains("adt.string_const must produce a value of the canonical String type"),
            "{error}"
        );
    }

    #[test]
    fn a_string_needs_the_prelude_string() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(&mut ctx, STRINGS);

        let error = expand(&mut ctx, module).expect_err("there is no String");

        assert!(
            error
                .to_string()
                .contains("adt.string_const requires the canonical prelude String type"),
            "{error}"
        );
    }

    #[test]
    fn bytes_need_no_string() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  !Repr = adt.struct<"std::Bytes::Repr", (core.i32, adt.array<core.i8>, core.i32)>
  adt.struct_decl "std::Bytes::Repr" !Repr ["len", "data", "start"]
  func.func @main() -> !Repr {
    %bytes = adt.bytes_const b"hi" : !Repr
    func.return %bytes
  }
}"#,
        );

        expand(&mut ctx, module).expect("the bytes constant expands");

        let output = module.op().display(&ctx).to_string();
        assert!(!output.contains("adt.bytes_const"), "{output}");
        assert!(
            output.contains(r#"adt.array_const dense<"0x6869">"#),
            "{output}"
        );
    }
}
