//! Type annotations written in a function body, converted with the body's
//! inference variables.

use trunk_ir::Symbol;

use crate::ast::{AbilityRow, NodeId, Type, TypeAnnotation};
use crate::typeck::checker::TypeChecker;
use crate::typeck::checker::annotation_lowering::AnnotationLowering;
use crate::typeck::context::ModuleTypeEnv;
use crate::typeck::func_context::FunctionInferenceContext;

/// Annotations in a function body: type parameters and row names come from
/// the body's scope, `_` is a fresh inference variable, and each annotation
/// is lowered once.
struct BodyLowering<'c, 'a, 'db> {
    ctx: &'c mut FunctionInferenceContext<'a, 'db>,
}

impl<'db> AnnotationLowering<'db> for BodyLowering<'_, '_, 'db> {
    fn env(&self) -> &ModuleTypeEnv<'db> {
        self.ctx.env()
    }

    fn type_parameter(&mut self, name: &Symbol) -> Option<Type<'db>> {
        self.ctx.annotation_type_parameter(name)
    }

    fn infer(&mut self) -> Type<'db> {
        self.ctx.fresh_type_var()
    }

    fn row(&mut self, checker: &TypeChecker<'db>, abilities: &[TypeAnnotation]) -> AbilityRow<'db> {
        checker.ability_annotations_to_row_with_ctx(self.ctx, abilities)
    }

    fn memoized(&self, node: NodeId) -> Option<Type<'db>> {
        self.ctx.annotation_type(node)
    }

    fn memoize(&mut self, node: NodeId, ty: Type<'db>) {
        self.ctx.record_annotation_type(node, ty);
    }
}

impl<'db> TypeChecker<'db> {
    /// Convert a type annotation to a Type within a function body.
    ///
    /// Uses FunctionInferenceContext for fresh type variables.
    pub(super) fn annotation_to_type_with_ctx(
        &self,
        ctx: &mut FunctionInferenceContext<'_, 'db>,
        ann: &TypeAnnotation,
    ) -> Type<'db> {
        self.lower_annotation(&mut BodyLowering { ctx }, ann)
    }

    /// Convert the ability row written in a function type or a lambda's
    /// return annotation. Row-variable entries share one tail.
    pub(super) fn ability_annotations_to_row_with_ctx(
        &self,
        ctx: &mut FunctionInferenceContext<'_, 'db>,
        abilities: &[crate::ast::TypeAnnotation],
    ) -> AbilityRow<'db> {
        use crate::ast::TypeAnnotationKind;

        let mut rows = Vec::new();
        for ability in abilities {
            let row = match &ability.kind {
                TypeAnnotationKind::Named(name) if crate::ast::is_type_variable(name) => {
                    ctx.annotation_row(name.clone())
                }
                TypeAnnotationKind::Infer => ctx.fresh_row_var(),
                _ => continue,
            };
            if !rows.contains(&row) {
                rows.push(row);
            }
        }
        let rest = match rows.as_slice() {
            [] => None,
            [row] => Some(*row),
            _ => {
                let result = ctx.fresh_row_var();
                ctx.constrain_row_union(crate::ast::RowUnion {
                    sources: rows
                        .into_iter()
                        .map(|row| AbilityRow::open(self.db(), row))
                        .collect(),
                    result: AbilityRow::open(self.db(), result),
                });
                Some(result)
            }
        };
        let converted = crate::ast::abilities_to_ability_row(
            self.db(),
            abilities,
            self.current_prefix(),
            &mut |a| self.annotation_to_type_with_ctx(ctx, a),
            || rest.expect("row annotations allocate a tail"),
        );
        AbilityRow::new(self.db(), converted.instances(self.db()), rest)
    }
}
