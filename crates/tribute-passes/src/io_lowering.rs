//! Lower embedded standard-library I/O intrinsics to the shared I/O dialect.
//!
//! A call is selected through the declaration its callee names and that
//! declaration's verified compiler intrinsic identity, never by the callee's
//! spelling. The declarations are removed afterwards, so a declaration used
//! other than as the callee of a call of its shape is rejected before
//! anything is rewritten.

use trunk_ir::analysis::AnalysisCache;
use trunk_ir::context::IrContext;
use trunk_ir::dialect::{arith, core, func};
use trunk_ir::pass::{Pass, PassRunResult};
use trunk_ir::rewrite::PatternRewriter;

use tribute_ir::dialect::tribute_io;

use crate::intrinsic_lowering::{IntrinsicLowering, lower_intrinsics};

#[derive(Clone, Copy)]
pub(crate) enum IoIntrinsic {
    Write,
    ReadLine,
}

pub struct LowerIoIntrinsics;

impl Pass for LowerIoIntrinsics {
    type Target = core::Module;

    fn name(&self) -> &'static str {
        "lower-io-intrinsics"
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

impl IntrinsicLowering for LowerIoIntrinsics {
    type Intrinsic = IoIntrinsic;

    const FAMILY: &'static str = "I/O";

    fn classify(
        &self,
        _ctx: &IrContext,
        _function: func::Func,
        identity: &str,
    ) -> Option<IoIntrinsic> {
        match identity {
            "std::io::__tribute_io_write" => Some(IoIntrinsic::Write),
            "std::io::__tribute_io_read_line" => Some(IoIntrinsic::ReadLine),
            _ => None,
        }
    }

    fn accepts_call(&self, ctx: &IrContext, call: func::Call, intrinsic: IoIntrinsic) -> bool {
        let op = call.op_ref();
        let (operands, results) = (ctx.op_operands(op).len(), ctx.op_results(op).len());
        match intrinsic {
            IoIntrinsic::Write => operands == 4 && results <= 1,
            IoIntrinsic::ReadLine => operands == 0 && results == 1,
        }
    }

    fn lower_call(
        &self,
        ctx: &mut IrContext,
        call: func::Call,
        intrinsic: IoIntrinsic,
        rewriter: &mut PatternRewriter<'_>,
    ) {
        let op = call.op_ref();
        let loc = ctx.op(op).location;
        let result_ty = ctx.op_result_types(op).first().copied();
        match intrinsic {
            IoIntrinsic::Write => {
                let &[data, start, len, newline] = ctx.op_operands(op) else {
                    unreachable!("`accepts_call` checked the operands");
                };
                // `write` takes its range as `core.index` and has no result:
                // the stub's `Nil` result is a nil value (`design/io.md`
                // § "Runtime Boundary").
                let index_ty = core::Index::type_ref(ctx);
                let [start, len] = [start, len].map(|position| {
                    let cast = arith::IndexCastui::operands(position)
                        .results(index_ty)
                        .build(ctx, loc);
                    rewriter.insert_op(cast.op_ref());
                    cast.result(ctx)
                });
                let write = tribute_io::Write::operands(data, start, len, newline).build(ctx, loc);
                rewriter.insert_op(write.op_ref());
                let results = match result_ty {
                    Some(_) => {
                        let nil = core::NilValue::operands().build(ctx, loc);
                        rewriter.insert_op(nil.op_ref());
                        vec![nil.result(ctx)]
                    }
                    None => vec![],
                };
                rewriter.erase_op(results);
            }
            IoIntrinsic::ReadLine => {
                let read = tribute_io::ReadLine::operands()
                    .results(result_ty.expect("`accepts_call` checked the result"))
                    .build(ctx, loc);
                rewriter.replace_op(read.op_ref());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use trunk_ir::ops::DialectOp;
    use trunk_ir::parser::parse_test_module;

    fn lower(input: &str) -> Result<String, String> {
        let mut ctx = IrContext::new();
        let module = parse_test_module(&mut ctx, input);
        let core = core::Module::from_op(&ctx, module.op()).expect("core.module");
        LowerIoIntrinsics
            .run(&mut ctx, core, &mut Default::default())
            .map_err(|error| error.to_string())?;
        let result = trunk_ir::validation::validate_op_schemas(&ctx, module.op());
        let output = module.op().display(&ctx).to_string();
        assert!(result.is_ok(), "{result}\n{output}");
        Ok(output)
    }

    #[test]
    fn lowers_calls_and_removes_private_declarations() {
        let output = lower(
            r#"
            core.module @test {
                func.func private @"std::io::__tribute_io_write"(%0: adt.array<core.i8>, %s: core.i32, %n: core.i32, %1: core.i1) -> core.nil
                    attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::io::__tribute_io_write"}
                func.func private @"std::io::__tribute_io_read_line"() -> core.ptr
                    attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::io::__tribute_io_read_line"}
                func.func @write(%0: adt.array<core.i8>, %s: core.i32, %n: core.i32, %1: core.i1) -> core.nil {
                ^bb0:
                    %2 = func.call @"std::io::__tribute_io_write"(%0, %s, %n, %1) : (adt.array<core.i8>, core.i32, core.i32, core.i1) -> core.nil
                    func.return %2
                }
                func.func @read() -> core.ptr {
                ^bb0:
                    %3 = func.call @"std::io::__tribute_io_read_line"() : () -> core.ptr
                    func.return %3
                }
            }
            "#,
        )
        .unwrap();
        insta::assert_snapshot!(output, @"
        core.module @test {
          func.func @write(%0: adt.array<core.i8>, %1: core.i32, %2: core.i32, %3: core.i1) -> core.nil {
              %4 = arith.index_castui %1 : core.i32 to core.index
              %5 = arith.index_castui %2 : core.i32 to core.index
              tribute_io.write %0, %4, %5, %3
              %6 = core.nil_value : core.nil
              func.return %6
          }
          func.func @read() -> core.ptr {
              %0 = tribute_io.read_line : core.ptr
              func.return %0
          }
        }
        ");
    }

    #[test]
    fn leaves_same_spelled_functions_without_the_identity() {
        let input = r#"
            core.module @test {
                func.func private @"std::io::__tribute_io_read_line"() -> core.ptr attributes {abi = "intrinsic"}
                func.func @read() -> core.ptr {
                ^bb0:
                    %0 = func.call @"std::io::__tribute_io_read_line"() : () -> core.ptr
                    func.return %0
                }
            }
            "#;
        let mut ctx = IrContext::new();
        let before = parse_test_module(&mut ctx, input)
            .op()
            .display(&ctx)
            .to_string();
        assert_eq!(lower(input).unwrap(), before);
    }

    #[test]
    fn rejects_a_call_of_another_shape_before_rewriting() {
        let error = lower(
            r#"
            core.module @test {
                func.func private @"std::io::__tribute_io_read_line"() -> core.ptr
                    attributes {abi = "intrinsic", tribute.compiler_intrinsic = "std::io::__tribute_io_read_line"}
                func.func @read(%0: core.ptr) -> core.ptr {
                ^bb0:
                    %1 = func.call @"std::io::__tribute_io_read_line"(%0) : (core.ptr) -> core.ptr
                    func.return %1
                }
            }
            "#,
        )
        .expect_err("a call of another shape is rejected");
        assert!(
            error.contains("I/O intrinsic") && error.contains("func.call"),
            "{error}"
        );
    }
}
