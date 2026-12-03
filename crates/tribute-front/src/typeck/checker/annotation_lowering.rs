//! Lowering of a type annotation to a `Type`.
//!
//! One `match` over `TypeAnnotationKind` serves every place an annotation is
//! written. A [`AnnotationLowering`] supplies what differs between them: how
//! a type variable name resolves, what `_` means, how an ability row is
//! converted, and where the type constructors come from.

use trunk_ir::{Symbol, SymbolPath};

use crate::ast::{AbilityRow, NodeId, Type, TypeAnnotation, TypeAnnotationKind};
use crate::typeck::context::ModuleTypeEnv;

use super::TypeChecker;

pub(super) trait AnnotationLowering<'db> {
    /// The environment that builds the lowered types.
    fn env(&self) -> &ModuleTypeEnv<'db>;

    /// The type a name denotes when it is a type variable or type parameter
    /// of the enclosing signature, declaration, or body. A name this returns
    /// `None` for is looked up as a type.
    fn type_parameter(&mut self, name: &Symbol) -> Option<Type<'db>>;

    /// The type of an inferred annotation, `_`.
    fn infer(&mut self) -> Type<'db>;

    /// Convert the ability row written in a function type or as a type
    /// argument.
    fn row(&mut self, checker: &TypeChecker<'db>, abilities: &[TypeAnnotation]) -> AbilityRow<'db>;

    /// Lower the type arguments of an applied type with `lower`, in the
    /// scope its arguments are written in.
    fn type_arguments(
        &mut self,
        lower: impl FnOnce(&mut Self) -> Vec<Type<'db>>,
    ) -> Vec<Type<'db>> {
        lower(self)
    }

    /// The type already lowered for the annotation `node`.
    fn memoized(&self, _node: NodeId) -> Option<Type<'db>> {
        None
    }

    /// Remember the type lowered for the annotation `node`.
    fn memoize(&mut self, _node: NodeId, _ty: Type<'db>) {}
}

impl<'db> TypeChecker<'db> {
    pub(super) fn lower_annotation<L: AnnotationLowering<'db>>(
        &self,
        lowering: &mut L,
        ann: &TypeAnnotation,
    ) -> Type<'db> {
        if let Some(ty) = lowering.memoized(ann.id) {
            return ty;
        }
        let ty = match &ann.kind {
            TypeAnnotationKind::Named(name) => match lowering.type_parameter(name) {
                Some(ty) => ty,
                None => {
                    let env = lowering.env();
                    let ty = env.primitive_type(name).unwrap_or_else(|| {
                        env.named_type_in_scope(
                            SymbolPath::new([name.clone()]),
                            vec![],
                            self.current_prefix(),
                        )
                    });
                    self.check_nominal_arity(ann, ty, false)
                }
            },
            TypeAnnotationKind::Path(parts) => {
                let ty = lowering.env().path_type(parts);
                self.check_nominal_arity(ann, ty, false)
            }
            TypeAnnotationKind::App {
                ctor,
                row_args,
                args,
            } => {
                if let Some((id, name)) = self.applied_nominal(ctor) {
                    let row_args = row_args.iter().map(|row| lowering.row(self, row)).collect();
                    let arg_types = lowering.type_arguments(|lowering| {
                        args.iter()
                            .map(|a| self.lower_annotation(lowering, a))
                            .collect()
                    });
                    let ty = lowering
                        .env()
                        .named_type_with_id(id, name, row_args, arg_types);
                    self.check_nominal_arity(ann, ty, true)
                } else {
                    lowering.env().error_type()
                }
            }
            TypeAnnotationKind::Func {
                params,
                result,
                abilities,
            } => {
                let param_types: Vec<Type<'db>> = params
                    .iter()
                    .map(|p| self.lower_annotation(lowering, p))
                    .collect();
                let result_ty = self.lower_annotation(lowering, result);
                let effect = lowering.row(self, abilities);
                lowering.env().func_type(param_types, result_ty, effect)
            }
            TypeAnnotationKind::Tuple(elems) => {
                let elem_types: Vec<Type<'db>> = elems
                    .iter()
                    .map(|e| self.lower_annotation(lowering, e))
                    .collect();
                lowering.env().tuple_type(elem_types)
            }
            TypeAnnotationKind::Infer => lowering.infer(),
            TypeAnnotationKind::Error => lowering.env().error_type(),
        };
        lowering.memoize(ann.id, ty);
        ty
    }
}
