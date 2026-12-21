//! Native entrypoint generation pass.
//!
//! Root bridge composition inside the representation/ABI boundary leaves a
//! parameterless wrapper `main` that nothing in the module references. This
//! pass adapts that wrapper in place into the C ABI `main`: it takes `argc`
//! and `argv`, hands them to the runtime, initializes the runtime, and
//! returns the wrapper's `Int` result, or 0 for `Nil`, as the exit code
//! (`design/io.md` § "Native Runtime ABI").

use trunk_ir::Symbol;
use trunk_ir::context::{BlockArgData, IrContext};
use trunk_ir::dialect::arith;
use trunk_ir::dialect::core;
use trunk_ir::dialect::func;
use trunk_ir::ops::{DialectOp, DialectType};
use trunk_ir::refs::{BlockRef, OpRef};
use trunk_ir::rewrite::Module;
use trunk_ir::types::{Attribute, AttributeMap, Location};

const SET_ARGS_FN: &str = "__tribute_env_set_args";

/// Adapt the root wrapper `main` into the native C ABI entrypoint.
///
/// This pass:
/// 1. Ensures the `__tribute_env_set_args` and `__tribute_init` (and
///    optionally `__asan_init`) declarations exist
/// 2. Gives `main` the `argc` and `argv` parameters and calls those
///    functions at its start
/// 3. Retypes `main` to `(i32, ptr) -> i32`; a `Nil` wrapper returns 0, and
///    an `Int` wrapper returns its result
fn generate_native_entrypoint(ctx: &mut IrContext, module: Module, sanitize: bool) {
    let Some(first_block) = module.first_block(ctx) else {
        return;
    };

    let loc = ctx.op(module.op()).location;
    let main_sym = Symbol::new("main");
    let init_sym = Symbol::new("__tribute_init");
    let set_args_sym = Symbol::new(SET_ARGS_FN);
    let asan_init_sym = Symbol::new("__asan_init");
    let asan_exit_sym = Symbol::new("__asan_exit");

    let ops = &ctx.block(first_block).ops;
    let mut main_op = None;
    let mut has_tribute_init = false;
    let mut has_set_args = false;
    let mut has_asan_init = false;
    let mut has_asan_exit = false;
    for &op in ops {
        if let Ok(func_op) = func::Func::from_op(ctx, op) {
            let name = func_op.sym_name(ctx);
            if name == main_sym {
                main_op = Some(func_op);
            }
            if name == init_sym {
                has_tribute_init = true;
            }
            if name == set_args_sym {
                has_set_args = true;
            }
            if name == asan_init_sym {
                has_asan_init = true;
            }
            if name == asan_exit_sym {
                has_asan_exit = true;
            }
        }
    }

    let Some(main) = main_op else {
        tracing::warn!("No main function found; skipping entrypoint generation");
        return;
    };

    // Root bridge composition consumes the source convention and exposes a
    // `main` without hidden parameters.
    let signature = func::FuncSig::from_type_ref(ctx, main.r#type(ctx))
        .expect("entrypoint: `main` must have a func.func_sig type");
    assert!(
        signature.inputs(ctx).is_empty(),
        "entrypoint: root `main` must have no hidden parameters after the entry bridge"
    );
    let body = ctx
        .op_region(main.op_ref(), 0)
        .expect("entrypoint: root `main` must be a definition");
    let blocks = ctx.region(body).blocks.clone();
    let entry = *blocks
        .first()
        .expect("entrypoint: root `main` must have an entry block");

    let nil_ty = core::Nil::params().intern(ctx).as_type_ref();
    let i32_ty = core::I32::type_ref(ctx);
    let ptr_ty = core::Ptr::params().intern(ctx).as_type_ref();
    // An `Int` wrapper's result is the exit code.
    let returns_exit_code = signature.results(ctx) == [i32_ty];

    let argc = ctx.add_block_arg(
        entry,
        BlockArgData {
            ty: i32_ty,
            attrs: AttributeMap::new(),
        },
    );
    let argv = ctx.add_block_arg(
        entry,
        BlockArgData {
            ty: ptr_ty,
            attrs: AttributeMap::new(),
        },
    );

    if !has_set_args {
        let set_args_op =
            crate::extern_decl::build_extern_func(ctx, loc, SET_ARGS_FN, &[i32_ty, ptr_ty], nil_ty);
        ctx.insert_op_before(first_block, ctx.block(first_block).ops[0], set_args_op);
    }
    if !has_tribute_init {
        let init_op =
            crate::extern_decl::build_extern_func(ctx, loc, "__tribute_init", &[], nil_ty);
        ctx.insert_op_before(first_block, ctx.block(first_block).ops[0], init_op);
    }
    if sanitize && !has_asan_init {
        let asan_op = crate::extern_decl::build_extern_func(ctx, loc, "__asan_init", &[], nil_ty);
        ctx.insert_op_before(first_block, ctx.block(first_block).ops[0], asan_op);
    }
    if sanitize && !has_asan_exit {
        let asan_op = crate::extern_decl::build_extern_func(ctx, loc, "__asan_exit", &[], nil_ty);
        ctx.insert_op_before(first_block, ctx.block(first_block).ops[0], asan_op);
    }

    // Initialize ASan before anything else, hand the arguments to the
    // runtime before any other runtime call, then initialize the runtime TLS
    // before any ability use.
    let mut init_calls = Vec::new();
    if sanitize {
        init_calls.push((asan_init_sym, vec![]));
    }
    init_calls.push((set_args_sym, vec![argc, argv]));
    init_calls.push((init_sym, vec![]));
    for (callee, args) in init_calls.into_iter().rev() {
        let call = func::Call::operands(args)
            .callee(trunk_ir::SymbolPath::new([callee]))
            .results([nil_ty])
            .build(ctx, loc);
        prepend_op(ctx, entry, call.op_ref());
    }

    for block in blocks {
        let returns: Vec<OpRef> = ctx
            .block(block)
            .ops
            .iter()
            .copied()
            .filter(|&op| func::Return::matches(ctx, op))
            .collect();
        for ret in returns {
            let location = ctx.op(ret).location;
            if sanitize {
                // Report the allocations the program left live.
                let exit = func::Call::operands([])
                    .callee(trunk_ir::SymbolPath::new([asan_exit_sym.clone()]))
                    .results([nil_ty])
                    .build(ctx, location);
                ctx.insert_op_before(block, ret, exit.op_ref());
            }
            // A `Nil` result is exit code 0.
            if !returns_exit_code {
                replace_with_exit_code(ctx, block, ret, i32_ty, location);
            }
        }
    }

    let func_ty = func::func_sig(ctx, [i32_ty, ptr_ty], [i32_ty]).as_type_ref();
    ctx.op_attrs_mut(main.op_ref())
        .insert("type", Attribute::Type(func_ty));
}

fn prepend_op(ctx: &mut IrContext, block: BlockRef, op: OpRef) {
    match ctx.block(block).ops.first().copied() {
        Some(first) => ctx.insert_op_before(block, first, op),
        None => ctx.push_op(block, op),
    }
}

fn replace_with_exit_code(
    ctx: &mut IrContext,
    block: BlockRef,
    ret: OpRef,
    i32_ty: trunk_ir::refs::TypeRef,
    location: Location,
) {
    let zero = arith::Constant::operands()
        .value(Attribute::Int(0))
        .results(i32_ty)
        .build(ctx, location);
    ctx.insert_op_before(block, ret, zero.op_ref());
    let exit = func::Return::operands([zero.result(ctx)]).build(ctx, location);
    ctx.insert_op_before(block, ret, exit.op_ref());
    ctx.remove_op_from_block(block, ret);
    ctx.remove_op(ret);
}

/// Adapts the root wrapper `main` into the native C ABI entrypoint.
pub struct GenerateNativeEntrypoint {
    /// Whether the entrypoint initializes the sanitizer runtime.
    pub sanitize: bool,
}

impl trunk_ir::pass::Pass for GenerateNativeEntrypoint {
    type Target = trunk_ir::dialect::core::Module;

    fn name(&self) -> &'static str {
        "native-entrypoint"
    }

    fn run(
        &mut self,
        ctx: &mut trunk_ir::context::IrContext,
        target: trunk_ir::dialect::core::Module,
        _analyses: &mut trunk_ir::analysis::AnalysisCache,
    ) -> trunk_ir::pass::PassRunResult {
        generate_native_entrypoint(ctx, target.into(), self.sanitize);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use trunk_ir::parser::parse_test_module;

    fn adapt(input: &str, sanitize: bool) -> String {
        let mut ctx = IrContext::new();
        let module = parse_test_module(&mut ctx, input);
        generate_native_entrypoint(&mut ctx, module, sanitize);
        module.op().display(&ctx).to_string()
    }

    const WRAPPER_MAIN: &str = r#"core.module @test {
  func.func @__tribute_main() -> core.nil {
    %nil = core.nil_value : core.nil
    func.return %nil
  }
  func.func @main() -> core.nil {
    %result = func.call @__tribute_main() : () -> core.nil
    func.return %result
  }
}"#;

    #[test]
    fn wrapper_main_becomes_the_c_entrypoint_in_place() {
        let printed = adapt(WRAPPER_MAIN, false);

        assert_eq!(
            printed,
            r#"core.module @test {
  func.func private @__tribute_init() -> core.nil attributes {abi = "C"}
  func.func private @__tribute_env_set_args(%arg0: core.i32, %arg1: core.ptr) -> core.nil attributes {abi = "C"}
  func.func @__tribute_main() -> core.nil {
      %0 = core.nil_value : core.nil
      func.return %0
  }
  func.func @main(%0: core.i32, %1: core.ptr) -> core.i32 {
      %2 = func.call @__tribute_env_set_args(%0, %1) : (core.i32, core.ptr) -> core.nil
      %3 = func.call @__tribute_init() : () -> core.nil
      %4 = func.call @__tribute_main() : () -> core.nil
      %5 = arith.constant 0 : core.i32
      func.return %5
  }
}
"#
        );
    }

    #[test]
    fn int_wrapper_main_returns_its_result_as_the_exit_code() {
        let printed = adapt(
            r#"core.module @test {
  func.func @__tribute_main() -> core.i32 {
    %code = arith.constant 3 : core.i32
    func.return %code
  }
  func.func @main() -> core.i32 {
    %result = func.call @__tribute_main() : () -> core.i32
    func.return %result
  }
}"#,
            true,
        );
        let main = printed
            .split_once("func.func @main")
            .expect("the entrypoint")
            .1;

        assert_eq!(
            main,
            r#"(%0: core.i32, %1: core.ptr) -> core.i32 {
      %2 = func.call @__asan_init() : () -> core.nil
      %3 = func.call @__tribute_env_set_args(%0, %1) : (core.i32, core.ptr) -> core.nil
      %4 = func.call @__tribute_init() : () -> core.nil
      %5 = func.call @__tribute_main() : () -> core.i32
      %6 = func.call @__asan_exit() : () -> core.nil
      func.return %5
  }
}
"#
        );
    }

    #[test]
    fn sanitizer_initialization_runs_first() {
        let printed = adapt(WRAPPER_MAIN, true);

        let asan = printed
            .find("func.call @__asan_init(")
            .expect("asan init call");
        let init = printed
            .find("func.call @__tribute_init(")
            .expect("runtime init call");
        let worker = printed
            .find("func.call @__tribute_main(")
            .expect("worker call");
        let exit = printed
            .find("func.call @__asan_exit(")
            .expect("asan exit call");
        let ret = printed.rfind("func.return").expect("exit return");
        assert!(
            asan < init && init < worker && worker < exit && exit < ret,
            "{printed}"
        );
        assert!(
            printed.contains("func.func private @__asan_init()"),
            "{printed}"
        );
        assert!(
            printed.contains("func.func private @__asan_exit()"),
            "{printed}"
        );
    }

    #[test]
    fn module_without_main_is_unchanged() {
        let input = r#"core.module @test {
  func.func @helper() -> core.i32 {
    %one = arith.constant 1 : core.i32
    func.return %one
  }
}"#;
        let printed = adapt(input, false);

        assert!(!printed.contains("__tribute_init"), "{printed}");
        assert!(
            printed.contains("func.func @helper() -> core.i32"),
            "{printed}"
        );
    }

    #[test]
    #[should_panic(expected = "must have no hidden parameters")]
    fn main_with_hidden_parameters_is_rejected() {
        adapt(
            r#"core.module @test {
  func.func @main(%evidence: core.i32) -> core.nil {
    func.return
  }
}"#,
            false,
        );
    }
}
