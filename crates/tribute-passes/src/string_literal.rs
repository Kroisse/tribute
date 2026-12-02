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
use tribute_ir::dialect::adt;
use tribute_ir::metadata::{BytesRepr, StringLeaf};
use trunk_ir::analysis::AnalysisCache;
use trunk_ir::context::IrContext;
use trunk_ir::dialect::{arith, core};
use trunk_ir::ops::DialectOp;
use trunk_ir::pass::{Pass, PassRunResult};
use trunk_ir::refs::{OpRef, TypeRef, ValueRef};
use trunk_ir::rewrite::{
    ConversionTarget, Module, OpRewritePattern, PatternApplicator, PatternRewriter, TypeConverter,
};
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
    /// The layouts of the constants in `module`: the representation of each
    /// `adt.bytes_const` result type and, when `strings` is set, the
    /// `String` leaf and the representation of its `Bytes`.
    fn collect(ctx: &IrContext, module: Module, strings: bool) -> Self {
        let mut bytes_types = Vec::new();
        let _ = trunk_ir::walk::walk_op::<()>(ctx, module.op(), &mut |op| {
            if adt::BytesConst::matches(ctx, op) {
                let ty = ctx.op_result_types(op)[0];
                if !bytes_types.contains(&ty) {
                    bytes_types.push(ty);
                }
            }
            std::ops::ControlFlow::Continue(trunk_ir::walk::WalkAction::Advance)
        });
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

/// Builds the target's constant of a `Nat` field type at a location: the
/// operation and its result.
type NatConstant<'a> = &'a dyn Fn(&mut IrContext, TypeRef, i64, Location) -> (OpRef, ValueRef);

/// The operations that build a `repr` value viewing all of `bytes`, in
/// order. The last one produces the value.
fn build_bytes(
    ctx: &mut IrContext,
    repr: &BytesRepr,
    bytes: &[u8],
    loc: Location,
    nat: NatConstant<'_>,
) -> Option<Vec<OpRef>> {
    let nat_ty = adt::field_type(ctx, repr.ty, repr.start as usize)?;
    let array_ty = tribute_ir::runtime_layout::byte_array(ctx);
    let data = adt::ArrayConst::operands()
        .value(bytes.into())
        .results(array_ty)
        .build(ctx, loc);
    let (start_op, start) = nat(ctx, nat_ty, 0, loc);
    let (len_op, len) = nat(ctx, nat_ty, bytes.len() as i64, loc);
    let value = adt::StructNew::operands(repr.fields(data.result(ctx), start, len))
        .results(repr.ty)
        .build(ctx, loc);
    Some(vec![data.op_ref(), start_op, len_op, value.op_ref()])
}

/// Insert all of `ops` but the last, which replaces the matched operation.
fn replace_with(rewriter: &mut PatternRewriter<'_>, mut ops: Vec<OpRef>) {
    let last = ops.pop().expect("a constant builds its value");
    for op in ops {
        rewriter.insert_op(op);
    }
    rewriter.replace_op(last);
}

/// Expands `adt.bytes_const` to its representation over an
/// `adt.array_const`.
struct ExpandBytesConst<'a> {
    layouts: &'a LiteralLayouts,
    nat: NatConstant<'a>,
}

impl OpRewritePattern for ExpandBytesConst<'_> {
    type Op = adt::BytesConst;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        bytes_const: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = bytes_const.op_ref();
        let result_ty = ctx.op_result_types(op)[0];
        let repr = *rewriter.require(
            self.layouts.bytes_repr(result_ty),
            "the result type is not a declared `Bytes` representation",
        )?;
        let bytes = bytes_const.value(ctx).to_vec();
        let loc = ctx.op(op).location;
        let ops = build_bytes(ctx, &repr, &bytes, loc, self.nat);
        let ops = rewriter.require(ops, "the `start` field has no type")?;
        replace_with(rewriter, ops);
        Some(())
    }

    fn name(&self) -> &'static str {
        "ExpandBytesConst"
    }
}

/// Expands `adt.string_const` to `String::Leaf` of a `Bytes` representation
/// over an `adt.array_const`.
struct ExpandStringConst<'a> {
    layouts: &'a LiteralLayouts,
    nat: NatConstant<'a>,
}

impl OpRewritePattern for ExpandStringConst<'_> {
    type Op = adt::StringConst;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        string_const: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = string_const.op_ref();
        let leaf = rewriter.require(self.layouts.string, "the prelude `String` is not declared")?;
        let repr = *rewriter.require(
            self.layouts.bytes_repr(leaf.bytes),
            "the `String` leaf holds no declared `Bytes` representation",
        )?;
        let text = string_const.value(ctx).as_bytes().to_vec();
        let loc = ctx.op(op).location;
        let mut ops = rewriter.require(
            build_bytes(ctx, &repr, &text, loc, self.nat),
            "the `start` field has no type",
        )?;
        let bytes = ctx.op_result(*ops.last().expect("bytes value"), 0);
        let string = adt::VariantNew::operands([bytes])
            .tag(u64::from(leaf.leaf))
            .results(leaf.string)
            .build(ctx, loc);
        ops.push(string.op_ref());
        replace_with(rewriter, ops);
        Some(())
    }

    fn name(&self) -> &'static str {
        "ExpandStringConst"
    }
}

/// A string constant this module cannot expand.
#[derive(Debug, Display, Error, PartialEq, Eq)]
pub enum LiteralError {
    #[display("adt.string_const requires the canonical prelude String type")]
    MissingCanonicalStringType,
    #[display("adt.string_const must produce a value of the canonical String type, found {actual}")]
    InvalidStringResultType {
        #[error(not(source))]
        actual: String,
    },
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
        let mut strings = Vec::new();
        let _ = walk_op::<()>(ctx, module.op(), &mut |op| {
            if adt::StringConst::matches(ctx, op) {
                strings.push(ctx.op_result_types(op)[0]);
            }
            ControlFlow::Continue(WalkAction::Advance)
        });
        let layouts = LiteralLayouts::collect(ctx, module, !strings.is_empty());
        if !strings.is_empty() {
            let leaf = layouts
                .string_leaf()
                .ok_or(LiteralError::MissingCanonicalStringType)?;
            if let Some(&wrong) = strings
                .iter()
                .find(|&&ty| adt::layout_of(ctx, ty) != Some(leaf.string))
            {
                return Err(LiteralError::InvalidStringResultType {
                    actual: ctx.get_type(wrong).name.to_text(ctx).into_owned(),
                }
                .into());
            }
        }

        let nat = |ctx: &mut IrContext, ty: TypeRef, value: i64, location| {
            let constant = arith::Constant::operands()
                .value(Attribute::Int(i128::from(value)))
                .results(ty)
                .build(ctx, location);
            (constant.op_ref(), constant.result(ctx))
        };
        PatternApplicator::new(TypeConverter::new())
            .add_pattern(ExpandBytesConst {
                layouts: &layouts,
                nat: &nat,
            })
            .add_pattern(ExpandStringConst {
                layouts: &layouts,
                nat: &nat,
            })
            .with_target(
                ConversionTarget::new()
                    .illegal_op("adt.bytes_const")
                    .illegal_op("adt.string_const"),
            )
            .apply_partial_conversion(ctx, module, "expand-literals")?;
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
