//! Lower the public prelude List construction intrinsic to shared `list.*` IR.
//!
//! A call is selected through the declaration its callee names and that
//! declaration's verified compiler intrinsic identity, never by the callee's
//! spelling; a specialization of the generic intrinsic carries the base
//! identity on its own declaration. The declarations are removed afterwards,
//! so a declaration used other than as the callee of a call of its shape is
//! rejected before anything is rewritten.

use tribute_ir::dialect::list;
use trunk_ir::analysis::AnalysisCache;
use trunk_ir::context::IrContext;
use trunk_ir::dialect::{core, func};
use trunk_ir::ops::DialectType;
use trunk_ir::pass::{Pass, PassRunResult};
use trunk_ir::rewrite::PatternRewriter;

use crate::intrinsic_lowering::{IntrinsicLowering, lower_intrinsics};

const PREPEND_INTRINSIC: &str = "std::collections::List::__tribute_list_prepend_intrinsic";

pub struct LowerListIntrinsics;

impl Pass for LowerListIntrinsics {
    type Target = core::Module;

    fn name(&self) -> &'static str {
        "lower-list-intrinsics"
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

impl IntrinsicLowering for LowerListIntrinsics {
    type Intrinsic = ();

    const FAMILY: &'static str = "List";

    fn classify(&self, ctx: &IrContext, function: func::Func, identity: &str) -> Option<()> {
        // Pre-CPS validation authenticates the exact semantic identity and
        // complete concrete signature. Keep that signature intact for a
        // specialized generic intrinsic; this target-neutral lowering only
        // needs its callable arity.
        let signature = func::FuncSig::from_type_ref(ctx, function.r#type(ctx))?;
        (identity == PREPEND_INTRINSIC
            && matches!(signature.inputs(ctx), [_, _])
            && signature.single_result(ctx).is_some()
            && ctx.op_attrs(function.op_ref()).get_str("abi") == Some("intrinsic"))
        .then_some(())
    }

    fn accepts_call(&self, ctx: &IrContext, call: func::Call, (): ()) -> bool {
        let op = call.op_ref();
        ctx.op_operands(op).len() == 2 && ctx.op_results(op).len() == 1
    }

    fn lower_call(
        &self,
        ctx: &mut IrContext,
        call: func::Call,
        (): (),
        rewriter: &mut PatternRewriter<'_>,
    ) {
        let op = call.op_ref();
        let &[element, tail] = ctx.op_operands(op) else {
            unreachable!("`accepts_call` checked the operands");
        };
        let element_ty = ctx.value_ty(element);
        let prepend = list::Prepend::operands(element, tail)
            .element_type(element_ty)
            .build(ctx, ctx.op(op).location);
        rewriter.replace_op(prepend.op_ref());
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
        LowerListIntrinsics
            .run(&mut ctx, core, &mut Default::default())
            .unwrap();
        module.op().display(&ctx).to_string()
    }

    fn assert_unchanged(input: &str) {
        let mut ctx = IrContext::new();
        let before = parse_test_module(&mut ctx, input)
            .op()
            .display(&ctx)
            .to_string();
        assert_eq!(lower(input), before);
    }

    #[test]
    fn lowers_specialized_prepend_and_removes_declarations() {
        let output = lower(
            r#"
            core.module @test {
                func.func @"std::collections::List::__tribute_list_prepend_intrinsic"(%0: tribute_rt.anyref, %1: tribute_rt.anyref) -> tribute_rt.anyref
                    attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::collections::List::__tribute_list_prepend_intrinsic"}
                func.func @"std::collections::List::__tribute_list_prepend_intrinsic$String"(%0: tribute_rt.anyref, %1: tribute_rt.anyref) -> tribute_rt.anyref
                    attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::collections::List::__tribute_list_prepend_intrinsic"}
                func.func @caller(%0: tribute_rt.anyref, %1: tribute_rt.anyref) -> tribute_rt.anyref {
                ^bb0:
                    %2 = func.call @"std::collections::List::__tribute_list_prepend_intrinsic$String"(%0, %1) : (tribute_rt.anyref, tribute_rt.anyref) -> tribute_rt.anyref
                    func.return %2
                }
            }
            "#,
        );
        insta::assert_snapshot!(output, @"
        core.module @test {
          func.func @caller(%0: tribute_rt.anyref, %1: tribute_rt.anyref) -> tribute_rt.anyref {
              %2 = list.prepend %0, %1 {element_type = tribute_rt.anyref} : tribute_rt.anyref
              func.return %2
          }
        }
        ");
    }

    #[test]
    fn leaves_same_spelled_public_source_function_untouched() {
        assert_unchanged(
            r#"
            core.module @test {
                func.func @"List::prepend"(%0: tribute_rt.int, %1: tribute_rt.int) -> tribute_rt.int {
                ^bb0:
                    func.return %0
                }
                func.func @caller(%0: tribute_rt.int, %1: tribute_rt.int) -> tribute_rt.int {
                ^bb0:
                    %2 = func.call @"List::prepend"(%0, %1) : (tribute_rt.int, tribute_rt.int) -> tribute_rt.int
                    func.return %2
                }
            }
            "#,
        );
    }

    #[test]
    fn leaves_same_spelled_hidden_source_function_untouched() {
        assert_unchanged(
            r#"
            core.module @test {
                func.func @"std::collections::List::__tribute_list_prepend_intrinsic"(%0: tribute_rt.int, %1: tribute_rt.int) -> tribute_rt.int
                    attributes {tribute.compiler_intrinsic = "std::collections::List::__tribute_list_prepend_intrinsic"} {
                ^bb0:
                    func.return %0
                }
                func.func @caller(%0: tribute_rt.int, %1: tribute_rt.int) -> tribute_rt.int {
                ^bb0:
                    %2 = func.call @"std::collections::List::__tribute_list_prepend_intrinsic"(%0, %1) : (tribute_rt.int, tribute_rt.int) -> tribute_rt.int
                    func.return %2
                }
            }
            "#,
        );
    }

    #[test]
    fn specialized_declaration_without_the_identity_is_not_lowered() {
        let output = lower(
            r#"
            core.module @test {
                func.func @"std::collections::List::__tribute_list_prepend_intrinsic"(%0: tribute_rt.anyref, %1: tribute_rt.anyref) -> tribute_rt.anyref
                    attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::collections::List::__tribute_list_prepend_intrinsic"}
                func.func @"std::collections::List::__tribute_list_prepend_intrinsic$String"(%0: tribute_rt.anyref, %1: tribute_rt.anyref) -> tribute_rt.anyref {
                ^bb0:
                    func.return %0
                }
                func.func @caller(%0: tribute_rt.anyref, %1: tribute_rt.anyref) -> tribute_rt.anyref {
                ^bb0:
                    %2 = func.call @"std::collections::List::__tribute_list_prepend_intrinsic$String"(%0, %1) : (tribute_rt.anyref, tribute_rt.anyref) -> tribute_rt.anyref
                    func.return %2
                }
            }
            "#,
        );
        insta::assert_snapshot!(output, @r#"
        core.module @test {
          func.func @"std::collections::List::__tribute_list_prepend_intrinsic$String"(%0: tribute_rt.anyref, %1: tribute_rt.anyref) -> tribute_rt.anyref {
              func.return %0
          }
          func.func @caller(%0: tribute_rt.anyref, %1: tribute_rt.anyref) -> tribute_rt.anyref {
              %2 = func.call @"std::collections::List::__tribute_list_prepend_intrinsic$String"(%0, %1) : (tribute_rt.anyref, tribute_rt.anyref) -> tribute_rt.anyref
              func.return %2
          }
        }
        "#);
    }

    #[test]
    fn rejects_a_function_value_before_rewriting() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"
            core.module @test {
                func.func @"std::collections::List::__tribute_list_prepend_intrinsic"(%0: tribute_rt.anyref, %1: tribute_rt.anyref) -> tribute_rt.anyref
                    attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::collections::List::__tribute_list_prepend_intrinsic"}
                func.func @caller() -> func.func_sig<(tribute_rt.anyref, tribute_rt.anyref) -> tribute_rt.anyref> {
                ^bb0:
                    %0 = func.constant @"std::collections::List::__tribute_list_prepend_intrinsic" : (tribute_rt.anyref, tribute_rt.anyref) -> tribute_rt.anyref
                    func.return %0
                }
            }
            "#,
        );
        let before = module.op().display(&ctx).to_string();
        let core = core::Module::from_op(&ctx, module.op()).expect("core.module");
        let error = LowerListIntrinsics
            .run(&mut ctx, core, &mut Default::default())
            .expect_err("a function value is rejected");
        assert!(
            error.to_string().contains("List intrinsic")
                && error.to_string().contains("func.constant"),
            "{error}"
        );
        assert_eq!(module.op().display(&ctx).to_string(), before);
    }
}
