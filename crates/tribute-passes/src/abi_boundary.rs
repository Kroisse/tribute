//! Representation/ABI boundary exit verification.
//!
//! The boundary exit contract (`design/abi-boundary.md`, "Representation/ABI 경계")
//! forbids upper-level control operations, types, and semantic metadata past
//! the point where target dialect lowering begins. This module reports every
//! violation of that contract, and the pipeline rejects a module with any.

use rustc_hash::FxHashMap as HashMap;
use rustc_hash::FxHashSet as HashSet;
use std::borrow::Cow;
use std::ops::ControlFlow;
use std::rc::Rc;

use itertools::Itertools;

use tribute_ir::dialect::adt::{self, DynValueAccess};
use tribute_ir::dialect::heap;
use trunk_ir::Symbol;
use trunk_ir::SymbolPath;
use trunk_ir::analysis::AnalysisCache;
use trunk_ir::attr_kind::SymbolVisibility;
use trunk_ir::context::IrContext;
use trunk_ir::dialect::{core, func};
use trunk_ir::op_def::{OpDef, OpViolation};
use trunk_ir::ops::{DialectOp, DialectType};
use trunk_ir::pass::{Pass, PassRunResult};
use trunk_ir::refs::{OpRef, TypeRef, ValueDef, ValueRef};
use trunk_ir::rewrite::Module;
use trunk_ir::symbol_table::{SymbolTable, link_name};
use trunk_ir::types::Attribute;
use trunk_ir::walk::{WalkAction, walk_op};

/// Dialects whose operations must be consumed inside the boundary.
const FORBIDDEN_DIALECTS: &[&str] = &[
    tribute_ir::dialect::tribute_control::DIALECT_NAME,
    tribute_ir::dialect::ability::DIALECT_NAME,
    tribute_ir::dialect::effect::DIALECT_NAME,
    tribute_ir::dialect::closure::DIALECT_NAME,
];

/// Semantic control metadata that must not cross the boundary.
const FORBIDDEN_ATTRIBUTES: &[&str] = &[
    "tribute.calling_convention",
    "tribute.cps_continuation_frame_result",
    tribute_ir::dialect::tribute_control::ABILITY_ROW_ATTR,
    tribute_ir::dialect::tribute_control::ROW_BINDERS_ATTR,
    tribute_ir::dialect::tribute_control::ROW_UNIONS_ATTR,
    tribute_ir::dialect::tribute_control::INFERRED_ROW_ATTR,
    tribute_ir::dialect::tribute_control::QUANTIFIED_ROWS_ATTR,
    tribute_ir::dialect::tribute_control::ROW_ARGS_ATTR,
    tribute_ir::dialect::tribute_control::ROW_PARAMS_ATTR,
];

/// Prefix of language-specific attributes, which must be classified.
const LANGUAGE_ATTRIBUTE_PREFIX: &str = "tribute.";

/// Language-specific metadata the boundary preserves: source/debug positions,
/// type identity metadata, and the physical parameter ownership contract. A
/// new key must be classified explicitly.
const PRESERVED_ATTRIBUTES: &[&str] = &[
    "tribute.definition",
    tribute_ir::metadata::PRELUDE_TYPES_ATTR,
    crate::target_abi::OWNERSHIP_ATTR,
];

/// Whether `name` is language-specific metadata the boundary preserves.
pub fn is_preserved_attribute(name: &str) -> bool {
    PRESERVED_ATTRIBUTES.contains(&name)
}

/// The target whose boundary exit is verified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetKind {
    Native,
    Wasm,
}

impl TargetKind {
    /// Whether this target binds the C helper whose link name is `name`.
    ///
    /// Native links every C name through the runtime library and the linker;
    /// Wasm binds only the helpers it implements.
    pub fn binds_c_helper(self, name: &Symbol) -> bool {
        match self {
            TargetKind::Native => true,
            TargetKind::Wasm => crate::wasm::runtime_bindings::provides(name),
        }
    }
}

/// One class of boundary exit violation.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, derive_more::Display)]
pub enum ViolationKind {
    /// An operation of a dialect that the boundary must consume.
    #[display("forbidden op {name}")]
    ForbiddenOp { name: Cow<'static, str> },
    /// A `closure.closure` type.
    #[display("forbidden type {name}")]
    ForbiddenType { name: Cow<'static, str> },
    /// Semantic control metadata listed by the exit contract.
    #[display("forbidden attribute {_0}")]
    ForbiddenAttribute(String),
    /// A language-specific attribute that is neither forbidden nor preserved.
    #[display("unclassified attribute {_0}")]
    UnclassifiedAttribute(String),
    /// A callable signature whose result is `core.never`.
    #[display("callable result core.never")]
    NeverCallableResult,
    /// An `adt` value outside the box access representation selection
    /// leaves.
    #[display("adt value outside box access")]
    AggregateOutsideBoxAccess,
    /// An unrealized cast whose source already has the declared type.
    #[display("identity unrealized cast")]
    IdentityCast,
    /// An unrealized cast between a scalar and `tribute_rt.anyref`, which the
    /// pass that created it must have boxed or unboxed.
    #[display("unrealized cast between a scalar and tribute_rt.anyref")]
    RepresentationCast,
    /// An unrealized cast between two boxes, which only `heap.cast` relates
    /// (`design/tribute-dialects.md` § "`heap`").
    #[display("unrealized cast between two boxes")]
    BoxCast,
    /// A `func.constant` whose type is not its target's exact signature.
    #[display("function reference differs from its target signature")]
    ReferenceSignatureMismatch,
    /// A `tribute_rt.convention_table` entry that names no function
    /// definition.
    #[display("convention table entry names no function")]
    UnresolvedConventionEntry,
    /// An operation that violates its declarative schema or a flag it
    /// declares. The schema requires the exact signature of a function or
    /// indirect call.
    #[display("invalid operation: {_0}")]
    InvalidOperation(String),
    /// A proper-tail signature input without the consumed ownership contract.
    #[display("tail signature input without the consumed ownership contract")]
    UnconsumedTailInput,
    /// A parameter ownership contract other than `"consumed"`.
    #[display("unknown ownership contract {_0}")]
    UnknownOwnership(String),
    /// A referenced C declaration that the target does not bind.
    #[display("unsatisfiable runtime binding {_0}")]
    UnsatisfiableRuntimeBinding(String),
    /// A root `main` that is not the parameterless `Nil` wrapper with the
    /// platform convention.
    #[display("malformed root entry")]
    MalformedRootEntry,
    /// A `public` function definition other than the root `main`.
    #[display("public definition other than the root entry")]
    PublicDefinition,
}

/// A single boundary exit violation.
#[derive(Clone, Debug, PartialEq, Eq, derive_more::Display)]
#[display("{kind}: {detail}")]
pub struct BoundaryViolation {
    pub kind: ViolationKind,
    /// The operation where the violation was found, if it is not an alias.
    pub op: Option<OpRef>,
    pub detail: String,
}

/// Report every boundary exit violation in `module` for `target`, in IR
/// order.
///
/// Operations, aliases, result types, block arguments and their attributes,
/// and nested type parameters and attributes are all inspected. Referenced C
/// declarations that `target` does not bind are reported last.
fn verify_boundary_exit(
    ctx: &IrContext,
    module: Module,
    target: TargetKind,
) -> Vec<BoundaryViolation> {
    let mut verifier = Verifier::new(ctx);
    for (name, ty) in ctx.type_aliases().iter().cloned() {
        verifier.check_type(ty, None, &format!("alias !{name}"));
    }
    let mut ops = Vec::new();
    let _ = walk_op::<()>(ctx, module.op(), &mut |op| {
        ops.push(op);
        ControlFlow::Continue(WalkAction::Advance)
    });
    let functions = SymbolTable::collect(ctx, module);
    for &op in &ops {
        verifier.check_op(op, &functions);
    }
    verifier.check_runtime_bindings(&ops, &functions, target);
    verifier.check_public_definitions(&ops, module, &functions);
    verifier.check_root_entry(module, &functions);
    verifier.violations
}

/// The boundary exit violations of a module, reported together.
#[derive(Clone, Debug, PartialEq, Eq, derive_more::Display, derive_more::Error)]
#[display(
    "{target:?} representation/ABI boundary exit violations: {}",
    violations.iter().format("; ")
)]
pub struct BoundaryExitError {
    pub target: TargetKind,
    pub violations: Vec<BoundaryViolation>,
}

/// Reject a module whose representation/ABI boundary exit violates the
/// contract for `target`.
fn check_boundary_exit(
    ctx: &IrContext,
    module: Module,
    target: TargetKind,
) -> Result<(), BoundaryExitError> {
    let violations = verify_boundary_exit(ctx, module, target);
    if violations.is_empty() {
        Ok(())
    } else {
        Err(BoundaryExitError { target, violations })
    }
}

/// Reject a module whose representation/ABI boundary exit violates the
/// contract for `target`. It verifies in every build, unlike the debug
/// verifier of a [`trunk_ir::pass::PassManager`].
pub struct CheckBoundaryExit {
    pub target: TargetKind,
}

impl Pass for CheckBoundaryExit {
    type Target = core::Module;

    fn name(&self) -> &'static str {
        "check-boundary-exit"
    }

    fn run(
        &mut self,
        ctx: &mut IrContext,
        target: core::Module,
        _analyses: &mut AnalysisCache,
    ) -> PassRunResult {
        check_boundary_exit(ctx, target.into(), self.target)?;
        Ok(())
    }
}

/// A violation found inside a type, relative to the site that uses the type.
type TypeViolation = (ViolationKind, String);

struct Verifier<'a> {
    ctx: &'a IrContext,
    /// Violations inside each type, computed once and replayed at every use.
    type_violations: HashMap<TypeRef, Rc<[TypeViolation]>>,
    /// Types being computed, to stop recursion through cyclic references.
    computing: HashSet<TypeRef>,
    violations: Vec<BoundaryViolation>,
}

impl<'a> Verifier<'a> {
    fn new(ctx: &'a IrContext) -> Self {
        Self {
            ctx,
            type_violations: HashMap::default(),
            computing: HashSet::default(),
            violations: Vec::new(),
        }
    }

    fn report(&mut self, kind: ViolationKind, op: Option<OpRef>, detail: String) {
        self.violations.push(BoundaryViolation { kind, op, detail });
    }

    /// Report each C declaration referenced from another operation that
    /// `target` does not bind.
    fn check_runtime_bindings(
        &mut self,
        ops: &[OpRef],
        functions: &SymbolTable,
        target: TargetKind,
    ) {
        let ctx = self.ctx;
        let mut unbound = Vec::new();
        for &op in ops {
            let mut references = Vec::new();
            ctx.op(op)
                .attributes
                .visit_symbol_refs(&mut |reference| references.push(reference.clone()));
            for reference in references {
                let Some(declaration) = functions.resolve(ctx, op, &reference) else {
                    continue;
                };
                if declaration == op
                    || unbound.contains(&declaration)
                    || !crate::wasm::runtime_bindings::is_c_declaration(ctx, declaration)
                {
                    continue;
                }
                let Some(name) = link_name(ctx, declaration) else {
                    continue;
                };
                if !target.binds_c_helper(&name) {
                    unbound.push(declaration);
                }
            }
        }
        for declaration in unbound {
            let name = link_name(ctx, declaration)
                .map(|name| name.to_string())
                .unwrap_or_default();
            self.report(
                ViolationKind::UnsatisfiableRuntimeBinding(name.clone()),
                Some(declaration),
                format!("C declaration @{name} is referenced but {target:?} does not bind it"),
            );
        }
    }

    /// Report each `public` function definition other than the root `main`:
    /// every other callable of the module is internal to it.
    fn check_public_definitions(&mut self, ops: &[OpRef], module: Module, functions: &SymbolTable) {
        let ctx = self.ctx;
        let main = functions.resolve_in(ctx, module.op(), &SymbolPath::new(["main"]));
        for &op in ops {
            let Ok(function) = func::Func::from_op(ctx, op) else {
                continue;
            };
            if Some(op) != main
                && ctx.op_has_regions(op)
                && function.sym_visibility(ctx) == SymbolVisibility::Public
            {
                self.report(
                    ViolationKind::PublicDefinition,
                    Some(op),
                    format!("func.func @{}", function.sym_name(ctx)),
                );
            }
        }
    }

    /// Report a root `main` that is not a `public` parameterless `Nil`
    /// definition with the platform convention.
    fn check_root_entry(&mut self, module: Module, functions: &SymbolTable) {
        let ctx = self.ctx;
        let Some(main) = functions.resolve_in(ctx, module.op(), &SymbolPath::new(["main"])) else {
            return;
        };
        let Ok(function) = func::Func::from_op(ctx, main) else {
            return;
        };
        let well_formed = ctx.op_has_regions(main)
            && function.sym_visibility(ctx) == SymbolVisibility::Public
            && func::FuncSig::from_type_ref(ctx, function.r#type(ctx)).is_some_and(|signature| {
                signature.inputs(ctx).is_empty()
                    && signature.call_conv(ctx) == Some(func::CallConv::Platform)
                    && matches!(signature.results(ctx), [result] if core::Nil::matches(ctx, *result))
            });
        if !well_formed {
            self.report(
                ViolationKind::MalformedRootEntry,
                Some(main),
                "root main must be a parameterless Nil definition with the platform convention"
                    .to_owned(),
            );
        }
    }

    fn check_op(&mut self, op: OpRef, functions: &SymbolTable) {
        let ctx = self.ctx;
        let data = ctx.op(op);
        let op_name = data.name.display(ctx).to_string();
        if FORBIDDEN_DIALECTS.contains(&data.name.dialect(ctx)) {
            self.report(
                ViolationKind::ForbiddenOp {
                    name: data.name.to_text(ctx),
                },
                Some(op),
                op_name.clone(),
            );
        }
        for (name, value) in data.attributes.iter() {
            let name = ctx.str(name);
            let context = format!("{op_name} attribute {name}");
            self.check_attribute_name(name, Some(op), &context);
            self.check_attribute(value, Some(op), &context);
        }
        for &ty in ctx.op_result_types(op) {
            self.check_type(ty, Some(op), &format!("{op_name} result"));
        }
        for &result in ctx.op_results(op) {
            self.check_box_access(result, Some(op), &op_name);
        }
        for region in ctx.op_regions(op) {
            for &block in &ctx.region(region).blocks {
                for (index, argument) in ctx.block(block).args.iter().enumerate() {
                    let context = format!("{op_name} block argument");
                    self.check_type(argument.ty, Some(op), &context);
                    self.check_box_access(ctx.block_arg(block, index as u32), Some(op), &context);
                    for (name, value) in argument.attrs.iter() {
                        let name = ctx.str(name);
                        let context = format!("{context} attribute {name}");
                        self.check_attribute_name(name, Some(op), &context);
                        self.check_attribute(value, Some(op), &context);
                    }
                }
            }
        }
        // The checks below read operations through their typed accessors,
        // which assume the declared schema. As the per-pass debug checkpoint
        // does, this runs the declarative stages and the flag verifiers, not
        // the `#[verify]` hooks.
        if let Some(def) = OpDef::of(ctx, op) {
            let mut violations: Vec<_> = def
                .schema
                .verify(ctx, op)
                .into_iter()
                .map(OpViolation::Schema)
                .collect();
            if violations.is_empty() {
                violations.extend(def.verify_flags(ctx, op));
            }
            if !violations.is_empty() {
                for violation in violations {
                    self.report(
                        ViolationKind::InvalidOperation(violation.to_string()),
                        Some(op),
                        op_name.clone(),
                    );
                }
                return;
            }
        }
        if let Ok(cast) = core::UnrealizedConversionCast::from_op(ctx, op) {
            let from = ctx.value_ty(cast.value(ctx));
            let to = ctx.value_ty(cast.result(ctx));
            if from == to {
                self.report(ViolationKind::IdentityCast, Some(op), op_name.clone());
            } else if tribute_ir::dialect::tribute_rt::changes_representation(ctx, from, to) {
                self.report(ViolationKind::RepresentationCast, Some(op), op_name.clone());
            } else if heap::Box::matches(ctx, from) && heap::Box::matches(ctx, to) {
                self.report(ViolationKind::BoxCast, Some(op), op_name.clone());
            }
        }
        if let Ok(constant) = func::Constant::from_op(ctx, op) {
            let target = constant.value(ctx);
            let expected = functions
                .resolve(ctx, op, target)
                .and_then(|function| func::Func::from_op(ctx, function).ok())
                .map(|function| function.r#type(ctx));
            if expected.is_none() || ctx.op_result_types(op) != [expected.unwrap()] {
                self.report(
                    ViolationKind::ReferenceSignatureMismatch,
                    Some(op),
                    format!("{op_name} @{target}"),
                );
            }
        }
        if let Ok(table) = tribute_ir::dialect::tribute_rt::ConventionTable::from_op(ctx, op) {
            for entry in table.entries(ctx) {
                let resolved = functions
                    .resolve(ctx, op, entry)
                    .is_some_and(|function| func::Func::matches(ctx, function));
                if !resolved {
                    self.report(
                        ViolationKind::UnresolvedConventionEntry,
                        Some(op),
                        format!("{op_name} @{entry}"),
                    );
                }
            }
        }
    }

    /// Report an aggregate value outside box access: one that an operation
    /// building it or `heap.unbox_value` does not produce, or that a use
    /// other than an operation reading it or `heap.box_value` takes
    /// (`design/tribute-dialects.md` § "표현 선택 뒤의 형태"). Every type is
    /// boxed, so no aggregate is legal anywhere else.
    fn check_box_access(&mut self, value: ValueRef, op: Option<OpRef>, context: &str) {
        let ctx = self.ctx;
        let ty = ctx.value_ty(value);
        if !adt::is_aggregate(ctx, ty) {
            return;
        }
        let produced = match ctx.value_def(value) {
            ValueDef::OpResult(producer, _) => {
                heap::UnboxValue::matches(ctx, producer)
                    || DynValueAccess::get(ctx, producer).is_some_and(|access| access.builds(ctx))
            }
            ValueDef::BlockArg(..) => false,
        };
        let used = ctx.uses(value).iter().all(|used| {
            heap::BoxValue::matches(ctx, used.user)
                || DynValueAccess::get(ctx, used.user)
                    .is_some_and(|access| access.accessed_operand(ctx) == Some(used.operand_index))
        });
        if !(produced && used) {
            self.report(
                ViolationKind::AggregateOutsideBoxAccess,
                op,
                format!("{context} of type {}", ty.display(ctx)),
            );
        }
    }

    fn check_attribute_name(&mut self, name: &str, op: Option<OpRef>, context: &str) {
        if let Some(kind) = classify_attribute_name(name) {
            self.report(kind, op, context.to_owned());
        }
    }

    fn check_attribute(&mut self, attribute: &Attribute, op: Option<OpRef>, context: &str) {
        let mut found = Vec::new();
        self.attribute_violations(attribute, "", &mut found);
        for (kind, location) in found {
            self.report(kind, op, format!("{context}{location}"));
        }
    }

    /// Violations inside an attribute value: attribute names nested in
    /// dictionaries and every nested type, with locations relative to `location`.
    fn attribute_violations(
        &mut self,
        attribute: &Attribute,
        location: &str,
        found: &mut Vec<TypeViolation>,
    ) {
        match attribute {
            Attribute::Type(ty) => {
                for (kind, inner) in self.type_violations(*ty).iter() {
                    found.push((kind.clone(), format!("{location}{inner}")));
                }
            }
            Attribute::List(values) => {
                for value in values {
                    self.attribute_violations(value, location, found);
                }
            }
            Attribute::Dict(entries) => {
                for (name, value) in entries.iter() {
                    let name = self.ctx.str(name);
                    let location = format!("{location} key {name}");
                    if let Some(kind) = classify_attribute_name(name) {
                        found.push((kind, location.clone()));
                    }
                    self.attribute_violations(value, &location, found);
                }
            }
            _ => {}
        }
    }

    /// Report every violation inside `ty` at this use site.
    fn check_type(&mut self, ty: TypeRef, op: Option<OpRef>, context: &str) {
        for (kind, location) in self.type_violations(ty).iter() {
            self.report(kind.clone(), op, format!("{context}{location}"));
        }
    }

    /// Violations inside `ty`, with locations relative to the type.
    fn type_violations(&mut self, ty: TypeRef) -> Rc<[TypeViolation]> {
        if let Some(cached) = self.type_violations.get(&ty) {
            return cached.clone();
        }
        if !self.computing.insert(ty) {
            return Rc::from([]);
        }
        let ctx = self.ctx;
        let data = ctx.get_type(ty);
        let mut found = Vec::new();
        if tribute_ir::dialect::closure::Closure::matches(ctx, ty) {
            found.push((
                ViolationKind::ForbiddenType {
                    name: data.name.to_text(ctx),
                },
                String::new(),
            ));
        }
        if let Some(signature) = func::FuncSig::from_type_ref(ctx, ty)
            && signature
                .results(ctx)
                .iter()
                .any(|&result| core::Never::matches(ctx, result))
        {
            found.push((ViolationKind::NeverCallableResult, String::new()));
        }
        if let Some(signature) = func::FuncSig::from_type_ref(ctx, ty) {
            found.extend(ownership_violations(ctx, signature));
        }
        for (name, value) in data.attrs.iter() {
            let name = ctx.str(name);
            let location = format!(" type attribute {name}");
            if let Some(kind) = classify_attribute_name(name) {
                found.push((kind, location.clone()));
            }
            self.attribute_violations(value, &location, &mut found);
        }
        // A nominal layout's fields are in its body.
        for parameter in data.params.iter().copied().chain(ctx.type_body(ty)) {
            found.extend(self.type_violations(parameter).iter().cloned());
        }
        self.computing.remove(&ty);
        let found: Rc<[TypeViolation]> = found.into();
        self.type_violations.insert(ty, found.clone());
        found
    }
}

/// Violations of the parameter ownership contract `signature` states.
fn ownership_violations(ctx: &IrContext, signature: func::FuncSig) -> Vec<TypeViolation> {
    let tail = signature.call_conv(ctx) == Some(func::CallConv::Tail);
    let mut found = Vec::new();
    for (index, attrs) in signature.input_attrs(ctx).enumerate() {
        let location = format!(" input {index}");
        match attrs.view(ctx).get(crate::target_abi::OWNERSHIP_ATTR) {
            Some(Attribute::String(mode)) if ctx.str(*mode) == crate::target_abi::CONSUMED => {}
            Some(Attribute::String(mode)) => found.push((
                ViolationKind::UnknownOwnership(ctx.str(*mode).to_owned()),
                location,
            )),
            Some(other) => found.push((
                ViolationKind::UnknownOwnership(format!("{other:?}")),
                location,
            )),
            None if tail => found.push((ViolationKind::UnconsumedTailInput, location)),
            None => {}
        }
    }
    found
}

/// The violation a language-specific attribute name represents, if any.
fn classify_attribute_name(name: &str) -> Option<ViolationKind> {
    if FORBIDDEN_ATTRIBUTES.contains(&name) {
        Some(ViolationKind::ForbiddenAttribute(name.to_owned()))
    } else if name.starts_with(LANGUAGE_ATTRIBUTE_PREFIX) && !PRESERVED_ATTRIBUTES.contains(&name) {
        Some(ViolationKind::UnclassifiedAttribute(name.to_owned()))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use trunk_ir::parser::parse_test_module;

    fn kinds(input: &str) -> Vec<ViolationKind> {
        let mut ctx = IrContext::new();
        let module = parse_test_module(&mut ctx, input);
        verify_boundary_exit(&ctx, module, TargetKind::Native)
            .into_iter()
            .map(|violation| violation.kind)
            .collect()
    }

    fn attribute(name: &str) -> ViolationKind {
        ViolationKind::ForbiddenAttribute(name.to_owned())
    }

    const RUNTIME_BINDINGS: &str = r#"core.module @test {
  !Bytes = heap.box<adt.array<core.i8>>
  func.func private @__tribute_next_tag() -> core.i32 attributes {abi = "C"}
  func.func private @__tribute_byte_array_range_equal(%left: !Bytes, %ls: core.i32, %right: !Bytes, %rs: core.i32, %len: core.i32) -> core.i32 attributes {abi = "C"}
  func.func private @__tribute_unbound_helper(%bytes: !Bytes) -> core.nil attributes {abi = "C"}
  func.func private @user_bridge(%value: core.i32) -> core.i32 attributes {abi = "C"}
  func.func private @unused_bridge(%value: core.i32) -> core.i32 attributes {abi = "C"}
  func.func private @worker(%ev: core.ptr, %bytes: !Bytes, %n: core.i32) -> core.i32 {
    %printed = func.call @__tribute_unbound_helper(%bytes) : (!Bytes) -> core.nil
    %same = func.call @__tribute_byte_array_range_equal(%bytes, %n, %bytes, %n, %n) : (!Bytes, core.i32, !Bytes, core.i32, core.i32) -> core.i32
    %id = func.call @user_bridge(%same) : (core.i32) -> core.i32
    %tag = func.call @__tribute_next_tag() : () -> core.i32
    func.return %tag
  }
}"#;

    fn runtime_binding_violations(target: TargetKind) -> Vec<ViolationKind> {
        let mut ctx = IrContext::new();
        let module = parse_test_module(&mut ctx, RUNTIME_BINDINGS);
        verify_boundary_exit(&ctx, module, target)
            .into_iter()
            .map(|violation| violation.kind)
            .collect()
    }

    #[test]
    fn wasm_rejects_referenced_c_declarations_it_does_not_bind() {
        assert_eq!(
            runtime_binding_violations(TargetKind::Wasm),
            [
                ViolationKind::UnsatisfiableRuntimeBinding("__tribute_unbound_helper".to_owned()),
                ViolationKind::UnsatisfiableRuntimeBinding("user_bridge".to_owned()),
            ]
        );
    }

    #[test]
    fn native_links_every_c_declaration() {
        assert_eq!(runtime_binding_violations(TargetKind::Native), []);
    }

    #[test]
    fn physical_module_has_no_violations() {
        let violations = kinds(
            r#"core.module @test {
  func.func private @target(%value: core.i32 {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} attributes {tribute.types = {"std::String" = core.i32}} {
    func.return
  }
  func.func private @caller(%value: core.i32 {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    %reference = func.constant @target : (core.i32 {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"}
    func.tail_call_indirect %reference(%value) : (core.i32 {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"}
  }
}"#,
        );
        assert_eq!(violations, []);
    }

    #[test]
    fn an_indirect_call_without_its_exact_signature_is_reported() {
        for attributes in ["", " {signature = core.i32}"] {
            let mut ctx = IrContext::new();
            let input = format!(
                r#"core.module @test {{
  func.func private @caller(%reference: func.func_sig<(core.i32) -> ()>, %value: core.i32) {{
    "func.call_indirect"(%reference, %value){attributes}
    func.return
  }}
}}"#
            );
            let module = parse_test_module(&mut ctx, &input);
            let violations = verify_boundary_exit(&ctx, module, TargetKind::Native);
            assert_eq!(violations.len(), 1, "{violations:?}");
            assert!(
                matches!(&violations[0].kind, ViolationKind::InvalidOperation(message)
                    if message.contains("signature")),
                "{violations:?}"
            );
            assert_eq!(violations[0].detail, "func.call_indirect");
        }
    }

    #[test]
    fn prelude_types_cross_the_boundary() {
        let violations = kinds(
            r#"core.module @test {tribute.types = {"std::String" = core.i32, "std::runtime::evidence::Marker" = core.i64}} {
  func.func private @helper() {
    func.return
  }
}"#,
        );
        assert_eq!(violations, []);
    }

    #[test]
    fn forbidden_operations_and_closure_types_are_reported() {
        let violations = kinds(
            r#"core.module @test {
  !closure = closure.closure<func.func_sig<(core.i32) -> core.i32>>
  func.func private @run(%callback: !closure) -> !closure {
    func.return %callback
  }
}"#,
        );
        assert!(violations.contains(&ViolationKind::ForbiddenType {
            name: "closure.closure".into(),
        }));

        let violations = kinds(
            r#"core.module @test {
  func.func private @run(%evidence: core.ptr) {
    %created = closure.new [@run] : core.ptr
    func.return
  }
}"#,
        );
        assert!(violations.contains(&ViolationKind::ForbiddenOp {
            name: "closure.new".into(),
        }));
    }

    #[test]
    fn semantic_metadata_is_found_in_nested_positions() {
        // Operation attribute.
        assert_eq!(
            kinds(
                r#"core.module @test {
  func.func private @run() attributes {tribute.calling_convention = "cps"} {
    func.return
  }
}"#
            ),
            [attribute("tribute.calling_convention")]
        );
        // Type attribute inside an alias.
        assert_eq!(
            kinds(
                r#"core.module @test {
  !frame = adt.struct<"Frame", {tribute.cps_continuation_frame_result = core.nil}>
}"#
            ),
            [attribute("tribute.cps_continuation_frame_result")]
        );
        // Type attribute nested in a signature parameter of an attribute list.
        assert_eq!(
            kinds(
                r#"core.module @test {
  func.func private @run() attributes {evidence = [func.func_sig<(adt.struct<"Frame", {tribute.cps_continuation_frame_result = core.nil}>) -> ()>]} {
    func.return
  }
}"#
            ),
            [attribute("tribute.cps_continuation_frame_result")]
        );
        // Dictionary keys and types nested in dictionary values.
        assert_eq!(
            kinds(
                r#"core.module @test {
  func.func private @run() attributes {meta = [{tribute.calling_convention = "cps"}]} {
    func.return
  }
}"#
            ),
            [attribute("tribute.calling_convention")]
        );
        assert_eq!(
            kinds(
                r#"core.module @test {
  !frame = adt.struct<"Frame", {meta = {entry = {tribute.cps_continuation_frame_result = core.nil}}}>
}"#
            ),
            [attribute("tribute.cps_continuation_frame_result")]
        );
        assert_eq!(
            kinds(
                r#"core.module @test {
  func.func private @run() attributes {meta = {ty = adt.struct<"Frame", {tribute.cps_continuation_frame_result = core.nil}>}} {
    func.return
  }
}"#
            ),
            [attribute("tribute.cps_continuation_frame_result")]
        );
        // Block argument attribute. Textual IR cannot spell block argument
        // attributes other than names, so attach one directly.
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func private @run(%value: core.i32) {
    func.return
  }
}"#,
        );
        let function = module.ops(&ctx)[0];
        let entry = ctx.region(ctx.op_region(function, 0).unwrap()).blocks[0];
        let nil = core::Nil::params().intern(&mut ctx).as_type_ref();
        ctx.block_arg_attrs_mut(entry, 0).insert(
            "tribute.cps_continuation_frame_result",
            Attribute::Type(nil),
        );
        itertools::assert_equal(
            verify_boundary_exit(&ctx, module, TargetKind::Native)
                .into_iter()
                .map(|violation| violation.kind),
            [attribute("tribute.cps_continuation_frame_result")],
        );
    }

    #[test]
    fn language_attributes_must_be_classified() {
        assert_eq!(
            kinds(
                r#"core.module @test {
  func.func private @run() attributes {tribute.renamed_convention = 2, tribute.definition = loc("test.trb" 1:2)} {
    func.return
  }
}"#
            ),
            [ViolationKind::UnclassifiedAttribute(
                "tribute.renamed_convention".to_owned()
            )]
        );
    }

    #[test]
    fn never_results_identity_casts_and_reference_mismatches_are_reported() {
        let violations = kinds(
            r#"core.module @test {
  func.func private @never() -> core.never {
    func.unreachable
  }
  func.func private @target(%env: core.ptr, %value: core.i32) -> (), {call_conv = "tail"} {
    func.return
  }
  func.func private @caller(%value: core.i32) {
    %same = core.unrealized_conversion_cast %value : core.i32 to core.i32
    %reference = func.constant @target : (core.i32) -> (), {call_conv = "tail"}
    func.return
  }
}"#,
        );
        assert!(violations.contains(&ViolationKind::NeverCallableResult));
        assert!(violations.contains(&ViolationKind::IdentityCast));
        assert!(violations.contains(&ViolationKind::ReferenceSignatureMismatch));
    }

    #[test]
    fn casts_between_scalars_and_anyref_are_reported() {
        for scalar in [
            "core.i32",
            "core.i1",
            "core.f64",
            "tribute_rt.int",
            "tribute_rt.nat",
            "tribute_rt.bool",
            "tribute_rt.float",
        ] {
            let module = format!(
                r#"core.module @test {{
  func.func private @run(%value: {scalar}, %erased: tribute_rt.anyref) {{
    %boxed = core.unrealized_conversion_cast %value : {scalar} to tribute_rt.anyref
    %unboxed = core.unrealized_conversion_cast %erased : tribute_rt.anyref to {scalar}
    func.return
  }}
}}"#
            );
            assert_eq!(
                kinds(&module),
                [
                    ViolationKind::RepresentationCast,
                    ViolationKind::RepresentationCast,
                ],
                "{scalar}"
            );
        }
        assert_eq!(
            kinds(
                r#"core.module @test {
  func.func private @run(%pointer: core.ptr, %erased: tribute_rt.anyref, %value: core.i32) {
    %retyped = core.unrealized_conversion_cast %pointer : core.ptr to tribute_rt.anyref
    %restored = core.unrealized_conversion_cast %erased : tribute_rt.anyref to core.ptr
    %widened = core.unrealized_conversion_cast %value : core.i32 to core.i64
    func.return
  }
}"#
            ),
            []
        );
    }

    #[test]
    fn reference_calling_convention_must_match_its_target() {
        let tail = "func.func_sig<(core.i32 {tribute.ownership = \"consumed\"}) -> (), {call_conv = \"tail\"}>";
        let platform = "func.func_sig<(core.i32 {tribute.ownership = \"consumed\"}) -> ()>";
        assert_eq!(
            kinds(&reference_module(tail, platform)),
            [ViolationKind::ReferenceSignatureMismatch]
        );
        assert_eq!(
            kinds(&reference_module(platform, tail)),
            [ViolationKind::ReferenceSignatureMismatch]
        );
        assert_eq!(kinds(&reference_module(tail, tail)), []);
    }

    /// A module whose `@target` has signature `definition` and is referenced
    /// at type `reference`.
    fn reference_module(definition: &str, reference: &str) -> String {
        format!(
            r#"core.module @test {{
  "func.func"() ({{
    ^bb0(%value: core.i32):
      func.return
  }}) {{sym_name = "target", sym_visibility = "private", type = {definition}}}
  func.func private @caller() {{
    %reference = "func.constant"() {{value = @target}} : {reference}
    func.return
  }}
}}"#
        )
    }

    #[test]
    fn the_root_entry_is_a_parameterless_nil_wrapper() {
        let entry = |header: &str, attributes: &str, body: &str| {
            format!(
                r#"core.module @test {{
  func.func @main{header}{attributes} {{
    {body}
  }}
}}"#
            )
        };
        assert_eq!(kinds(&entry("() -> core.nil", "", "func.return")), []);
        for malformed in [
            entry("()", "", "func.return"),
            entry("(%value: core.i32) -> core.nil", "", "func.return"),
            entry(
                "() -> core.i32",
                "",
                "%zero = arith.constant 0 : core.i32\n    func.return %zero",
            ),
            entry("() -> (), {call_conv = \"tail\"}", "", "func.return"),
        ] {
            assert_eq!(
                kinds(&malformed),
                [ViolationKind::MalformedRootEntry],
                "{malformed}"
            );
        }
        assert_eq!(
            kinds(
                r#"core.module @test {
  func.func private @main() -> core.nil attributes {abi = "C"}
}"#
            ),
            [ViolationKind::MalformedRootEntry]
        );
    }

    #[test]
    fn the_ownership_contract_must_be_complete_and_known() {
        let unmarked_tail = "func.func_sig<(core.i32) -> (), {call_conv = \"tail\"}>";
        assert_eq!(
            kinds(&reference_module(unmarked_tail, unmarked_tail)),
            [
                ViolationKind::UnconsumedTailInput,
                ViolationKind::UnconsumedTailInput,
            ]
        );
        let borrowed = "func.func_sig<(core.i32 {tribute.ownership = \"borrowed\"}) -> ()>";
        assert_eq!(
            kinds(&reference_module(borrowed, borrowed)),
            [
                ViolationKind::UnknownOwnership("borrowed".to_owned()),
                ViolationKind::UnknownOwnership("borrowed".to_owned()),
            ]
        );
        let consumed = "func.func_sig<(core.i32 {tribute.ownership = \"consumed\"}) -> ()>";
        let unmarked = "func.func_sig<(core.i32) -> ()>";
        assert_eq!(
            kinds(&reference_module(consumed, unmarked)),
            [ViolationKind::ReferenceSignatureMismatch]
        );
    }

    #[test]
    fn aggregates_cross_the_boundary_only_inside_box_access() {
        assert_eq!(
            kinds(
                r#"core.module @test {
  !Point = adt.struct<"Point", (core.i32, core.i32)>
  func.func private @flip(%p: heap.box<!Point>) -> heap.box<!Point> {
    %v = heap.unbox_value %p : !Point
    %x = adt.struct_get %v {type = !Point, field = 0} : core.i32
    %y = adt.struct_get %v {type = !Point, field = 1} : core.i32
    %q = adt.struct_new(%y, %x) : (core.i32, core.i32) -> !Point
    %b = heap.box_value %q : heap.box<!Point>
    func.return %b
  }
}"#
            ),
            []
        );
    }

    #[test]
    fn aggregates_outside_box_access_are_reported() {
        let outside = ViolationKind::AggregateOutsideBoxAccess;
        // A parameter, a returned value, and a call result carry the box.
        assert_eq!(
            kinds(
                r#"core.module @test {
  !Point = adt.struct<"Point", (core.i32, core.i32)>
  func.func private @id(%p: !Point) -> !Point {
    func.return %p
  }
  func.func private @make(%x: core.i32) -> !Point {
    %p = adt.struct_new(%x, %x) : (core.i32, core.i32) -> !Point
    func.return %p
  }
  func.func private @call(%x: core.i32) -> core.i32 {
    %p = func.call @make(%x) : (core.i32) -> !Point
    %y = adt.struct_get %p {type = !Point, field = 0} : core.i32
    func.return %y
  }
}"#
            ),
            [outside.clone(), outside.clone(), outside]
        );
    }

    #[test]
    fn boxes_cast_only_through_heap_cast() {
        assert_eq!(
            kinds(
                r#"core.module @test {
  !A = adt.struct<"A", (core.i32)>
  !B = adt.struct<"B", (core.i32)>
  func.func private @f(%a: heap.box<!A>) -> heap.box<!B> {
    %b = core.unrealized_conversion_cast %a : heap.box<!A> to heap.box<!B>
    func.return %b
  }
}"#
            ),
            [ViolationKind::BoxCast]
        );
    }

    #[test]
    fn forbidden_markers_are_found_deep_inside_types() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  !frame = adt.struct<"Frame", {tribute.cps_continuation_frame_result = core.nil}>
  !holder = adt.struct<"Holder", (func.func_sig<(core.ptr) -> !frame>)>
  func.func private @run(%value: heap.box<!holder>) {
    func.return
  }
}"#,
        );
        let run = module.ops(&ctx)[0];
        let violations = verify_boundary_exit(&ctx, module, TargetKind::Native);
        assert!(
            violations
                .iter()
                .all(|violation| violation.kind
                    == attribute("tribute.cps_continuation_frame_result")),
            "{violations:#?}"
        );
        assert!(
            violations.iter().any(|violation| violation.op == Some(run)),
            "the marker must be reported where the function uses it: {violations:#?}"
        );
    }

    #[test]
    fn nominal_row_arguments_and_binders_are_forbidden() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  !Holder = adt.struct<"Holder"['a0], (core.ptr)>
  func.func private @run(%value: adt.struct<"Holder"[row()]>, %layout: !Holder) {
    func.return
  }
}"#,
        );
        let violations = verify_boundary_exit(&ctx, module, TargetKind::Native);
        for name in ["row_args", "row_params"] {
            assert!(
                violations
                    .iter()
                    .any(|violation| violation.kind == attribute(name)),
                "{name}: {violations:#?}"
            );
        }
    }

    #[test]
    fn debug_information_does_not_change_the_result() {
        let verify = |input: &str, relocate: bool| {
            let mut ctx = IrContext::new();
            let module = parse_test_module(&mut ctx, input);
            if relocate {
                let path = ctx.intern_path("file:///elsewhere.trb");
                let location = trunk_ir::types::Location::new(path, trunk_ir::Span::new(7, 11));
                let mut ops = Vec::new();
                let _ = walk_op::<()>(&ctx, module.op(), &mut |op| {
                    ops.push(op);
                    ControlFlow::Continue(WalkAction::Advance)
                });
                for op in ops {
                    ctx.op_mut(op).location = location;
                }
            }
            verify_boundary_exit(&ctx, module, TargetKind::Native)
                .into_iter()
                .map(|violation| (violation.kind, violation.detail))
                .collect::<Vec<_>>()
        };
        let plain = verify(
            r#"core.module @test {
  !frame = heap.box<adt.struct<"Frame", ()>>
  func.func private @run(%frame: !frame) attributes {tribute.calling_convention = "cps"} {
    %same = core.unrealized_conversion_cast %frame : !frame to !frame
    func.return
  }
}"#,
            false,
        );
        let annotated = verify(
            r#"core.module @test {
  !frame = heap.box<adt.struct<"Frame", (), {tribute.definition = loc("test.trb" 10:20)}>>
  func.func private @run(%frame: !frame) attributes {tribute.calling_convention = "cps", tribute.definition = loc("test.trb" 30:40)} {
    %same = core.unrealized_conversion_cast %frame : !frame to !frame
    func.return
  }
}"#,
            true,
        );
        itertools::assert_equal(
            plain.iter().map(|(kind, _)| kind.clone()),
            [
                attribute("tribute.calling_convention"),
                ViolationKind::IdentityCast,
            ],
        );
        assert_eq!(annotated, plain);
    }

    #[test]
    fn references_resolve_in_the_nearest_module() {
        let violations = kinds(
            r#"core.module @test {
  core.module @left {
    func.func private @same(%value: core.i32) {
      func.return
    }
    func.func private @take() {
      %reference = func.constant @same : (core.i32) -> ()
      func.return
    }
  }
  core.module @right {
    func.func private @same(%value: core.i64) -> core.i64 {
      func.return %value
    }
  }
}"#,
        );
        assert_eq!(violations, []);

        // A reference is not looked up in an enclosing module.
        let violations = kinds(
            r#"core.module @test {
  func.func private @same(%value: core.i32) {
    func.return
  }
  core.module @left {
    func.func private @take() {
      %reference = func.constant @same : (core.i32) -> ()
      func.return
    }
  }
}"#,
        );
        assert_eq!(violations, [ViolationKind::ReferenceSignatureMismatch]);
    }

    #[test]
    fn convention_table_entries_must_name_function_definitions() {
        let violations = kinds(
            r#"core.module @test {
  func.func private @target(%value: core.i32) {
    func.return
  }
  func.func private @make() {
    %table = tribute_rt.convention_table [@target] : tribute_rt.convention_table_ref
    %missing = tribute_rt.convention_table [@target, @missing] : tribute_rt.convention_table_ref
    func.return
  }
}"#,
        );
        assert_eq!(violations, [ViolationKind::UnresolvedConventionEntry]);
    }

    #[test]
    fn unknown_keys_under_preserved_prefixes_must_be_classified() {
        assert_eq!(
            kinds(
                r#"core.module @test {
  func.func private @run() attributes {tribute.definition.convention = 2} {
    func.return
  }
}"#
            ),
            [ViolationKind::UnclassifiedAttribute(
                "tribute.definition.convention".to_owned()
            )]
        );
    }

    #[test]
    fn the_physical_ownership_contract_is_preserved() {
        assert_eq!(
            kinds(
                r#"core.module @test {
  func.func private @run(%value: tribute_rt.anyref {tribute.ownership = "consumed"}) -> (), {call_conv = "tail"} {
    func.unreachable
  }
}"#
            ),
            []
        );
    }

    #[test]
    fn a_shared_type_is_reported_at_every_use() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func private @first() -> core.never {
    func.unreachable
  }
  func.func private @second() -> core.never {
    func.unreachable
  }
}"#,
        );
        let sites: Vec<_> = verify_boundary_exit(&ctx, module, TargetKind::Native)
            .into_iter()
            .filter(|violation| violation.kind == ViolationKind::NeverCallableResult)
            .map(|violation| violation.op)
            .collect();
        assert_eq!(sites.len(), 2, "{sites:?}");
        assert_ne!(sites[0], sites[1]);
    }

    #[test]
    fn the_root_main_is_the_only_public_definition() {
        assert_eq!(
            kinds(
                r#"core.module @test {
  func.func @main() -> core.nil {
    func.return
  }
  func.func private @helper() {
    func.return
  }
  func.func private @external() -> core.i32 attributes {abi = "C"}
}"#
            ),
            []
        );
    }

    #[test]
    fn a_public_definition_other_than_the_root_main_is_reported() {
        assert_eq!(
            kinds(
                r#"core.module @test {
  func.func @main() -> core.nil {
    func.return
  }
  func.func @exported() {
    func.return
  }
}"#
            ),
            [ViolationKind::PublicDefinition]
        );
        // A nested module's `main` is not the root entry.
        assert_eq!(
            kinds(
                r#"core.module @test {
  func.func @main() -> core.nil {
    func.return
  }
  core.module @inner {
    func.func @main() -> core.nil {
      func.return
    }
    func.func @exported() {
      func.return
    }
  }
}"#
            ),
            [
                ViolationKind::PublicDefinition,
                ViolationKind::PublicDefinition
            ]
        );
    }

    #[test]
    fn a_private_root_main_is_malformed() {
        assert_eq!(
            kinds(
                r#"core.module @test {
  func.func private @main() -> core.nil {
    func.return
  }
}"#
            ),
            [ViolationKind::MalformedRootEntry]
        );
    }
}
