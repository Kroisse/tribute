use super::callable_origin::indirect_callees;
use super::*;
use trunk_ir::Span;
use trunk_ir::context::BlockArgData;
use trunk_ir::dialect::core;
use trunk_ir::op_flag::OpFlag;
use trunk_ir::parser::parse_module;
use trunk_ir::types::AttributeMap;

fn location(ctx: &mut IrContext) -> Location {
    let path = ctx.intern_path("tribute-control-test.trb");
    Location::new(path, Span::new(7, 19))
}

fn ability_type(_: &mut IrContext, name: &str) -> SymbolPath {
    SymbolPath::new([name])
}

fn block(ctx: &mut IrContext, loc: Location, args: &[TypeRef]) -> BlockRef {
    ctx.create_block(
        loc,
        args.iter().copied().map(|ty| BlockArgData {
            ty,
            attrs: AttributeMap::new(),
        }),
    )
}

fn region(ctx: &mut IrContext, loc: Location, block: BlockRef) -> RegionRef {
    ctx.create_region(loc, [block])
}

fn module(ctx: &mut IrContext, loc: Location, ops: &[OpRef]) -> Module {
    let body_block = block(ctx, loc, &[]);
    for op in ops {
        ctx.push_op(body_block, *op);
    }
    let body = region(ctx, loc, body_block);
    let module = core::Module::operands()
        .sym_name("test")
        .regions(body)
        .build(ctx, loc);
    Module::new(ctx, module.op_ref()).expect("core.module")
}

fn identity_func(
    ctx: &mut IrContext,
    loc: Location,
    symbol: &str,
    ty: TypeRef,
    value_ty: TypeRef,
) -> Func {
    let entry = block(ctx, loc, &[value_ty]);
    let value = ctx.block_arg(entry, 0);
    let ret = Return::operands(value).build(ctx, loc);
    ctx.push_op(entry, ret.op_ref());
    let body = region(ctx, loc, entry);
    Func::operands()
        .sym_name(ctx.intern_str(symbol))
        .r#type(ty)
        .regions(body)
        .build(ctx, loc)
}

struct ValidFixture {
    ctx: IrContext,
    module: Module,
    handle: OpRef,
}

fn builder_fixture() -> ValidFixture {
    let mut ctx = IrContext::new();
    let loc = location(&mut ctx);
    let i32_ty = core::I32::type_ref(&mut ctx);
    let ability = ability_type(&mut ctx, "State");
    let direct = FuncSig::params([i32_ty], i32_ty)
        .intern(&mut ctx)
        .as_type_ref();

    let id = identity_func(&mut ctx, loc, "id", direct, i32_ty);

    let entry = block(&mut ctx, loc, &[i32_ty]);
    let x = ctx.block_arg(entry, 0);

    let function_ref = FuncRef::operands()
        .value(SymbolPath::new(["id"]))
        .results(direct)
        .build(&mut ctx, loc);
    ctx.push_op(entry, function_ref.op_ref());
    let function_ref_value = function_ref.result(&ctx);
    let direct_call = Call::operands([x])
        .callee(SymbolPath::new(["id"]))
        .results(i32_ty)
        .build(&mut ctx, loc);
    ctx.push_op(entry, direct_call.op_ref());
    let indirect_call = CallIndirect::operands(function_ref_value, [x]).build(&mut ctx, loc);
    ctx.push_op(entry, indirect_call.op_ref());

    let lambda_ty = FuncSig::params([], i32_ty).intern(&mut ctx).as_type_ref();
    let lambda_block = block(&mut ctx, loc, &[]);
    let lambda_return = Return::operands(x).build(&mut ctx, loc);
    ctx.push_op(lambda_block, lambda_return.op_ref());
    let lambda_body = region(&mut ctx, loc, lambda_block);
    let lambda = Lambda::operands()
        .results(lambda_ty)
        .regions(lambda_body)
        .build(&mut ctx, loc);
    ctx.push_op(entry, lambda.op_ref());

    let body_block = block(&mut ctx, loc, &[]);
    let perform = Perform::operands([x])
        .ability(ability.clone())
        .op_name("get")
        .operation_kind(OperationKind::Op)
        .results(i32_ty)
        .build(&mut ctx, loc);
    ctx.push_op(body_block, perform.op_ref());
    let perform_result = perform.result(&ctx);
    let body_yield = Yield::operands(perform_result).build(&mut ctx, loc);
    ctx.push_op(body_block, body_yield.op_ref());
    let handle_body = region(&mut ctx, loc, body_block);

    let completion_block = block(&mut ctx, loc, &[i32_ty]);
    let completed = ctx.block_arg(completion_block, 0);
    let completion_yield = Yield::operands(completed).build(&mut ctx, loc);
    ctx.push_op(completion_block, completion_yield.op_ref());
    let completion = region(&mut ctx, loc, completion_block);

    let handler_block = block(&mut ctx, loc, &[i32_ty]);
    let operation_arg = ctx.block_arg(handler_block, 0);
    let resume_op = Resume::operands(operation_arg)
        .results(i32_ty)
        .build(&mut ctx, loc);
    ctx.push_op(handler_block, resume_op.op_ref());
    let resumed_value = resume_op.result(&ctx);
    let handler_yield = Yield::operands(resumed_value).build(&mut ctx, loc);
    ctx.push_op(handler_block, handler_yield.op_ref());
    let arm = region(&mut ctx, loc, handler_block);
    let binding = HandlerBinding {
        ability: ability.clone(),
        op_name: ctx.intern_str("get"),
        kind: OperationKind::Op,
        declared: OperationKind::Op,
        operation_result_type: i32_ty,
    };
    let handle = Handle::build_with_arms(
        &mut ctx,
        loc,
        i32_ty,
        handle_body,
        completion,
        [(binding, arm)],
    );
    ctx.push_op(entry, handle.op_ref());
    let handle_result = handle.result(&ctx);
    let ret = Return::operands(handle_result).build(&mut ctx, loc);
    ctx.push_op(entry, ret.op_ref());
    let control_body = region(&mut ctx, loc, entry);
    let control = Func::operands()
        .sym_name("control")
        .r#type(direct)
        .regions(control_body)
        .build(&mut ctx, loc);

    let module = module(&mut ctx, loc, &[id.op_ref(), control.op_ref()]);
    let declarations = vec![OperationDeclaration::new(
        ability,
        ctx.intern_str("get"),
        ctx.intern_str("op"),
        [i32_ty],
        i32_ty,
    )];

    declare_operations(&mut ctx, module, &declarations);

    ValidFixture {
        ctx,
        module,
        handle: handle.op_ref(),
    }
}

const VALID_CONTROL_MODULE: &str = r#"core.module @test {
  !callable = tribute_control.func_sig<(core.i32) -> core.i32>

  tribute_control.func @id(%value: core.i32) -> core.i32 {
    tribute_control.return %value
  }
  tribute_control.func @control(%value: core.i32) -> core.i32 {
    %function = tribute_control.func_ref @id : !callable
    %direct = tribute_control.call @id(%value) : (core.i32) -> core.i32
    %indirect = tribute_control.call_indirect %function(%value) : (core.i32) -> core.i32
    %closure = tribute_control.lambda() -> core.i32 {
      tribute_control.return %value
    }
    %handled = tribute_control.handle : core.i32 {
      %performed = tribute_control.perform op @State @get(%value) : (core.i32) -> core.i32
      tribute_control.yield %performed
    } do(%completed: core.i32) {
        tribute_control.yield %completed
    } op @State @get(%argument: core.i32) : core.i32 {
        %resumed = tribute_control.resume %argument : core.i32 -> core.i32
        tribute_control.yield %resumed
    }
    tribute_control.return %handled
  }
}"#;

fn parse_fixture(input: &str) -> (IrContext, Module) {
    let mut ctx = IrContext::new();
    let root = parse_module(&mut ctx, input)
        .unwrap_or_else(|error| panic!("failed to parse fixture:\n{error}\n\n{input}"));
    let module = Module::new(&ctx, root).expect("core.module fixture");
    (ctx, module)
}

fn control_ops(ctx: &IrContext, module: Module, name: trunk_ir::OpName) -> Vec<OpRef> {
    let mut matches = Vec::new();
    let body = module.body(ctx).expect("module body");
    walk_region_ops(ctx, body, &mut |op| {
        if ctx.op(op).name == name {
            matches.push(op);
        }
    });
    matches
}

#[test]
fn calls_name_their_callee_and_arguments() {
    use trunk_ir::op_interface::{Callee, DynCallLike};

    let (ctx, module) = parse_fixture(VALID_CONTROL_MODULE);
    let direct = control_op(&ctx, module, Call::NAME);
    let call = DynCallLike::get(&ctx, direct).expect("a call");
    assert_eq!(
        call.callable_for_callee(&ctx).symbol(),
        Some(&SymbolPath::new(["id"]))
    );
    assert_eq!(call.arg_operands(&ctx), ctx.op_operands(direct));

    let indirect = control_op(&ctx, module, CallIndirect::NAME);
    let call = DynCallLike::get(&ctx, indirect).expect("a call");
    let operands = ctx.op_operands(indirect);
    assert_eq!(call.callable_for_callee(&ctx), Callee::Value(operands[0]));
    assert_eq!(call.arg_operands(&ctx), &operands[1..]);
}

fn control_op(ctx: &IrContext, module: Module, name: trunk_ir::OpName) -> OpRef {
    let matches = control_ops(ctx, module, name);
    assert_eq!(
        matches.len(),
        1,
        "expected exactly one {}",
        name.display(ctx)
    );
    matches[0]
}

fn valid_fixture() -> ValidFixture {
    let (mut ctx, module) = parse_fixture(VALID_CONTROL_MODULE);
    let handle = control_op(&ctx, module, Handle::NAME);
    let typed = Handle::from_op(&ctx, handle).expect("typed handle");
    let (binding, arm) = typed
        .handlers(&ctx)
        .zip(typed.arms(&ctx))
        .next()
        .expect("one arm");
    let handler_block = ctx.region(arm).blocks[0];
    let kind = ctx.intern_str(binding.kind.keyword());
    let parameter_types = block_arg_types(&ctx, handler_block);
    let declarations = vec![OperationDeclaration::new(
        binding.ability,
        binding.op_name,
        kind,
        parameter_types.iter().copied(),
        binding.operation_result_type,
    )];

    declare_operations(&mut ctx, module, &declarations);

    ValidFixture {
        ctx,
        module,
        handle,
    }
}

const DECLARED_PERFORM: &str = r#"core.module @test {
  tribute_control.func @run() -> core.i32 {
    %value = tribute_control.perform op @State @get() : () -> core.i32
    tribute_control.return %value
  }
  ability.decl @State {
    ability.operation {kind = "op", op_name = "get", param_types = [], result_type = core.i32}
  }
}"#;

const FN_ARM_FOR_OP_OPERATION: &str = r#"core.module @test {
  tribute_control.func @run() -> core.i32 {
    %handled = tribute_control.handle : core.i32 {
      %performed = tribute_control.perform op @State @get() : () -> core.i32
      tribute_control.yield %performed
    } do(%value: core.i32) {
        tribute_control.yield %value
    } fn op @State @get() : core.i32 {
        %answer = arith.constant 1 : core.i32
        tribute_control.yield %answer
    }
    tribute_control.return %handled
  }
  ability.decl @State {
    ability.operation {kind = "op", op_name = "get", param_types = [], result_type = core.i32}
  }
}"#;

#[test]
fn an_fn_arm_for_an_op_operation_round_trips_and_validates() {
    let (ctx, module) = parse_fixture(FN_ARM_FOR_OP_OPERATION);
    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(result.is_ok(), "{result}");

    let handle = Handle::from_op(&ctx, control_op(&ctx, module, Handle::NAME)).unwrap();
    let binding = handle.handlers(&ctx).next().unwrap();
    assert_eq!(binding.kind, OperationKind::Fn);
    assert_eq!(binding.declared, OperationKind::Op);

    let printed = assert_round_trip(&ctx, module);
    assert!(
        printed.contains("} fn op @State @get() : core.i32 {"),
        "{printed}"
    );

    // The declared kind is compared with the resolved declaration.
    let (ctx, module) = parse_fixture(&FN_ARM_FOR_OP_OPERATION.replace(
        r#"{kind = "op", op_name = "get""#,
        r#"{kind = "fn", op_name = "get""#,
    ));
    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(
        messages(&result).contains("declared kind does not match the resolved declaration"),
        "{result}"
    );
}

#[test]
fn a_binding_prints_its_declared_kind_only_when_it_differs() {
    let (mut ctx, module) = parse_fixture(FN_ARM_FOR_OP_OPERATION);
    let handle = Handle::from_op(&ctx, control_op(&ctx, module, Handle::NAME)).unwrap();
    let mut binding = handle.handlers(&ctx).next().unwrap();

    let attr = binding.to_attribute(&mut ctx);
    let Attribute::Dict(entries) = &attr else {
        panic!("a binding is a dictionary");
    };
    assert_eq!(entries.len(), 5);
    assert_eq!(
        HandlerBinding::from_attribute(&ctx, &attr).unwrap(),
        binding
    );
    assert_eq!(binding.header(&ctx).to_string(), "fn op @State @get");

    binding.declared = OperationKind::Fn;
    let attr = binding.to_attribute(&mut ctx);
    let Attribute::Dict(entries) = &attr else {
        panic!("a binding is a dictionary");
    };
    assert_eq!(entries.len(), 4);
    assert_eq!(binding.header(&ctx).to_string(), "fn @State @get");
}

#[test]
fn a_binding_rejects_an_op_arm_for_an_fn_operation_and_unknown_entries() {
    let (mut ctx, module) = parse_fixture(FN_ARM_FOR_OP_OPERATION);
    let handle = Handle::from_op(&ctx, control_op(&ctx, module, Handle::NAME)).unwrap();
    let binding = handle.handlers(&ctx).next().unwrap();
    let op = ctx.string_attr("op");
    let fn_kind = ctx.string_attr("fn");
    let bogus = ctx.string_attr("bogus");
    let dict = |ctx: &mut IrContext, kind: &Attribute, extra: (&'static str, &Attribute)| {
        Attribute::Dict(AttributeMap::from_entries(
            ctx,
            [
                ("ability", Attribute::SymbolRef(binding.ability.clone())),
                ("op_name", Attribute::String(binding.op_name)),
                ("kind", kind.clone()),
                (
                    "operation_result_type",
                    Attribute::Type(binding.operation_result_type),
                ),
                (extra.0, extra.1.clone()),
            ],
        ))
    };

    let op_for_fn = dict(&mut ctx, &op, ("declared_kind", &fn_kind));
    assert_eq!(
        HandlerBinding::from_attribute(&ctx, &op_for_fn).unwrap_err(),
        "an op arm cannot handle an fn operation"
    );

    let never = trunk_ir::dialect::core::Never::params()
        .intern(&mut ctx)
        .as_type_ref();
    let fn_for_never = Attribute::Dict(AttributeMap::from_entries(
        &mut ctx,
        [
            ("ability", Attribute::SymbolRef(binding.ability.clone())),
            ("op_name", Attribute::String(binding.op_name)),
            ("kind", fn_kind.clone()),
            ("operation_result_type", Attribute::Type(never)),
            ("declared_kind", op.clone()),
        ],
    ));
    assert_eq!(
        HandlerBinding::from_attribute(&ctx, &fn_for_never).unwrap_err(),
        "an fn arm cannot handle an op operation that never returns"
    );

    let unknown_declared = dict(&mut ctx, &fn_kind, ("declared_kind", &bogus));
    assert_eq!(
        HandlerBinding::from_attribute(&ctx, &unknown_declared).unwrap_err(),
        "handlers declared_kind must be fn or op"
    );

    let fifth_unknown = dict(&mut ctx, &fn_kind, ("extra", &bogus));
    assert!(
        HandlerBinding::from_attribute(&ctx, &fifth_unknown)
            .unwrap_err()
            .contains("must have exactly")
    );

    let valid = dict(&mut ctx, &fn_kind, ("declared_kind", &op));
    assert_eq!(
        HandlerBinding::from_attribute(&ctx, &valid).unwrap(),
        binding
    );
}

#[test]
fn ability_instances_are_symbol_references() {
    let (ctx, module) = parse_fixture(&evidence_plan_module(
        "[{mask = @State}, {dup = @Log}]",
        "[{mask = @State}]",
    ));
    let referenced = |name: trunk_ir::OpName| {
        let mut referenced = Vec::new();
        ctx.op(control_op(&ctx, module, name))
            .attributes
            .visit_symbol_refs(&mut |path| referenced.push(path.to_string()));
        referenced
    };
    // A call's callee, then the instances its evidence plan names.
    assert_eq!(referenced(Call::NAME), ["id", "State", "Log"]);
    assert_eq!(referenced(Perform::NAME), ["State"]);
    // A handle's bindings, then the instances its evidence plan names.
    assert_eq!(referenced(Handle::NAME), ["State", "State"]);
}

#[test]
fn a_textual_module_declares_the_operations_it_performs() {
    let (ctx, module) = parse_fixture(DECLARED_PERFORM);
    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(result.is_ok(), "{result}");

    let printed = assert_round_trip(&ctx, module);
    assert!(printed.contains("ability.decl"), "{printed}");
}

#[test]
fn an_operation_is_checked_against_the_declaration_of_its_instance() {
    let undeclared = DECLARED_PERFORM.replace(
        r#"op_name = "get", param_types"#,
        r#"op_name = "set", param_types"#,
    );
    let (ctx, module) = parse_fixture(&undeclared);
    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(
        messages(&result).contains("no resolved operation declaration"),
        "{result}"
    );

    let other_kind = DECLARED_PERFORM.replace(r#"{kind = "op""#, r#"{kind = "fn""#);
    let (ctx, module) = parse_fixture(&other_kind);
    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(
        !result.is_ok(),
        "a perform must agree with the declared kind"
    );

    let twice = DECLARED_PERFORM.replacen(
        "  ability.decl",
        r#"  ability.decl @State {
    ability.operation {kind = "op", op_name = "get", param_types = [], result_type = core.i32}
  }
  ability.decl"#,
        1,
    );
    let (ctx, module) = parse_fixture(&twice);
    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(
        messages(&result).contains("duplicate operation declaration"),
        "{result}"
    );
}

fn assert_round_trip(ctx: &IrContext, module: Module) -> String {
    let printed = module.op().display(ctx).to_string();
    let mut reparsed_ctx = IrContext::new();
    let reparsed = parse_module(&mut reparsed_ctx, &printed)
        .unwrap_or_else(|error| panic!("failed to reparse:\n{error}\n\n{printed}"));
    let reprinted = reparsed.display(&reparsed_ctx).to_string();
    assert_eq!(printed, reprinted);
    printed
}

fn messages(result: &ValidationResult) -> String {
    result
        .errors
        .iter()
        .map(|error| error.message.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

fn append_module_op(ctx: &mut IrContext, module: Module, op: OpRef) {
    let body = module.body(ctx).expect("module body");
    let body_block = ctx.region(body).blocks[0];
    ctx.push_op(body_block, op);
}

fn assert_diagnostics(result: &ValidationResult, expected: &[&str]) {
    let messages = messages(result);
    for expected in expected {
        assert!(
            messages.contains(expected),
            "missing diagnostic `{expected}`:\n{result}"
        );
    }
}

fn assert_op_diagnostics(result: &ValidationResult, op: OpRef, expected: &[&str]) {
    let messages = result
        .errors
        .iter()
        .filter(|error| error.op == Some(op))
        .map(|error| error.message.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    for expected in expected {
        assert!(
            messages.contains(expected),
            "operation {op} is missing diagnostic `{expected}`:\n{result}"
        );
    }
}

#[test]
fn callable_accessors_are_exact() {
    let mut ctx = IrContext::new();
    let i32_ty = core::I32::type_ref(&mut ctx);

    let ty = FuncSig::params([i32_ty], i32_ty).intern(&mut ctx);
    assert_eq!(ty.result(&ctx), i32_ty);
    assert_eq!(ty.inputs(&ctx), &[i32_ty]);
}

#[test]
fn callable_wrapper_rejects_missing_result_component() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !malformed = tribute_control.func_sig<() -> ()>
}"#,
    );
    let malformed = ctx
        .types()
        .iter()
        .find_map(|(ty, _)| FuncSig::matches(&ctx, ty).then_some(ty))
        .expect("malformed callable type");
    assert!(FuncSig::from_type_ref(&ctx, malformed).is_none());

    let result = validate_local(&ctx, module);
    assert!(messages(&result).contains("ResultCount(0)"));
}

#[test]
fn func_sig_rejects_raw_delimiter_failures_before_conversion() {
    let (mut ctx, module) = parse_fixture("core.module @test {}");
    let i32_ty = core::I32::type_ref(&mut ctx);
    let malformed = [
        TypeDataBuilder::new("tribute_control.func_sig")
            .param(i32_ty)
            .build(&mut ctx),
        TypeDataBuilder::new("tribute_control.func_sig")
            .param(i32_ty)
            .attr(
                trunk_ir::dialect::func::NUM_INPUTS_ATTR,
                ctx.string_attr("bad"),
            )
            .attr(trunk_ir::dialect::func::NUM_RESULTS_ATTR, Attribute::Int(1))
            .build(&mut ctx),
        TypeDataBuilder::new("tribute_control.func_sig")
            .param(i32_ty)
            .attr(trunk_ir::dialect::func::NUM_INPUTS_ATTR, Attribute::Int(2))
            .attr(trunk_ir::dialect::func::NUM_RESULTS_ATTR, Attribute::Int(1))
            .build(&mut ctx),
        TypeDataBuilder::new("tribute_control.func_sig")
            .param(i32_ty)
            .attr(
                trunk_ir::dialect::func::NUM_INPUTS_ATTR,
                Attribute::Int(i128::from(u32::MAX) + 1),
            )
            .attr(trunk_ir::dialect::func::NUM_RESULTS_ATTR, Attribute::Int(1))
            .build(&mut ctx),
        TypeDataBuilder::new("tribute_control.func_sig")
            .param(i32_ty)
            .attr(trunk_ir::dialect::func::NUM_INPUTS_ATTR, Attribute::Int(0))
            .attr(trunk_ir::dialect::func::NUM_RESULTS_ATTR, Attribute::Int(2))
            .build(&mut ctx),
    ];
    for data in malformed {
        let ty = ctx.intern_type(data);
        assert!(FuncSig::matches(&ctx, ty));
        assert!(FuncSig::from_type_ref(&ctx, ty).is_none());
    }
    let errors = validate_local(&ctx, module);
    assert!(messages(&errors).contains("malformed tribute_control.func_sig"));
}

#[test]
fn all_operations_construct_with_typed_accessors_and_preserve_locations() {
    // This is intentionally builder-based: it verifies every public
    // constructor/accessor and preservation of caller-provided locations.
    let fixture = builder_fixture();
    let ctx = &fixture.ctx;
    let mut names = HashSet::default();
    let body = fixture.module.body(ctx).expect("module body");
    walk_region_ops(ctx, body, &mut |op| {
        let data = ctx.op(op);
        if data.name.dialect(ctx) == DIALECT_NAME {
            names.insert(data.name);
            assert_eq!(data.location.span, Span::new(7, 19));
        }
    });
    for expected in [
        Func::NAME,
        Lambda::NAME,
        FuncRef::NAME,
        Call::NAME,
        CallIndirect::NAME,
        Return::NAME,
        Perform::NAME,
        Handle::NAME,
        Resume::NAME,
        Yield::NAME,
    ] {
        assert!(names.contains(&expected), "{expected:?}");
    }

    let handle = Handle::from_op(ctx, fixture.handle).expect("typed handle accessor");
    let kinds: Vec<_> = handle.handlers(ctx).map(|binding| binding.kind).collect();
    assert_eq!(kinds, [OperationKind::Op]);
    assert_eq!(handle.arms(ctx).count(), 1);
    assert_eq!(handle.result_ty(ctx), ctx.value_ty(handle.result(ctx)));
}

#[test]
fn custom_assembly_round_trips_declarations_definitions_and_lambdas() {
    let input = r#"core.module @test {
  !inner = tribute_control.func_sig<(core.i32) -> core.i32>
  !shared = tribute_control.func_sig<(core.i32, core.i32) -> core.i32, {metadata = [[!inner, @signature]]}>
  !lambda = tribute_control.func_sig<(core.i32, core.i32) -> core.i32, {metadata = [[!inner, @lambda]]}>
  !distinct = tribute_control.func_sig<(core.i32, core.i32) -> core.i32, {metadata = [[!inner, @distinct]]}>
  "tribute_control.func"() {metadata = @declaration, sym_name = "decl", type = !shared, visibility = @private}
  "tribute_control.func"() ({
    ^bb0(%left: core.i32, %right: core.i32):
      tribute_control.return %left
  }) {metadata = @definition, sym_name = "definition", type = !shared, visibility = @private}
  "tribute_control.func"() {sym_name = "different", type = !distinct}
  tribute_control.func @identity(%value: core.i32) -> core.i32 {
    tribute_control.return %value
  }
  tribute_control.func @outer(%first: core.i32, %second: core.i32) -> core.i32 {
    %captured = "tribute_control.lambda"() ({
      ^bb0(%left: core.i32, %right: core.i32):
        tribute_control.return %first
    }) {debug_name = "apply", inline_hint = true, metadata = @operation} : !lambda
    %empty = tribute_control.lambda() -> core.i32 {
      %constant = arith.constant 1 : core.i32
      tribute_control.return %constant
    }
    tribute_control.return %first
  }
}"#;
    let (ctx, module) = parse_fixture(input);
    let printed = assert_round_trip(&ctx, module);
    assert!(
        printed.contains("!shared = tribute_control.func_sig"),
        "{printed}"
    );
    assert!(
        printed.contains("metadata = [[!inner, @signature]]"),
        "{printed}"
    );
    assert!(printed.contains("type = !shared"), "{printed}");
    assert!(printed.contains("sym_name = \"decl\""), "{printed}");
    assert!(printed.contains("sym_name = \"definition\""), "{printed}");
    assert!(printed.contains("metadata = @declaration"), "{printed}");
    assert!(printed.contains("metadata = @definition"), "{printed}");
    assert!(printed.contains(" : !lambda"), "{printed}");
    assert!(printed.contains("metadata = @operation"), "{printed}");
    assert!(
        printed.contains("%2 = \"tribute_control.lambda\"()"),
        "generic fallback must not consume an extra lambda result name: {printed}"
    );
    assert!(printed.contains("-> core.i32 {"), "{printed}");
    assert!(printed.contains("debug_name = \"apply\""));
    assert!(printed.contains("inline_hint = true"));
    assert!(
        printed.contains("^bb"),
        "generic regions retain entry args: {printed}"
    );

    let funcs: Vec<_> = module
        .ops(&ctx)
        .iter()
        .copied()
        .filter(|op| Func::matches(&ctx, *op))
        .collect();
    let declaration = funcs
        .iter()
        .copied()
        .find(|op| ctx.op_attrs(*op).get_str("sym_name") == Some("decl"))
        .unwrap();
    let definition = funcs
        .iter()
        .copied()
        .find(|op| ctx.op_attrs(*op).get_str("sym_name") == Some("definition"))
        .unwrap();
    let shared = ctx.op_attrs(declaration).get_type("type").unwrap();
    assert_eq!(shared, ctx.op_attrs(definition).get_type("type").unwrap());
    let distinct = funcs
        .iter()
        .copied()
        .find(|op| ctx.op_attrs(*op).get_str("sym_name") == Some("different"))
        .and_then(|op| ctx.op_attrs(op).get_type("type"))
        .unwrap();
    assert_ne!(shared, distinct);
    assert!(matches!(
        ctx.type_attrs(shared).get("metadata"),
        Some(Attribute::List(_))
    ));
    assert_eq!(
        ctx.op_attrs(declaration).get_symbol_ref("metadata"),
        Some(&SymbolPath::new(["declaration"]))
    );

    let inline = r#"core.module @test {
  "tribute_control.func"() {sym_name = "inline", type = tribute_control.func_sig<(core.i32) -> core.i32, {metadata = @inline}>}
}"#;
    let (inline_ctx, inline_module) = parse_fixture(inline);
    let inline_printed = assert_round_trip(&inline_ctx, inline_module);
    assert!(
        inline_printed.contains(
            "type = tribute_control.func_sig<(core.i32) -> core.i32, {metadata = @inline}>"
        ),
        "single-use attributed signature must stay inline: {inline_printed}"
    );
}

#[test]
fn malformed_func_sig_storage_uses_generic_assembly_without_loss() {
    let input = r#"core.module @test {
  "tribute_control.func"() {sym_name = "missing"}
  "tribute_control.func"() {sym_name = "broken", type = tribute_control.func_sig<core.i32, {num_inputs = 2, num_results = 1}>}
  %lambda = "tribute_control.lambda"() : tribute_control.func_sig<core.i32, {num_inputs = 2, num_results = 1}>
}"#;
    let (ctx, module) = parse_fixture(input);
    let printed = assert_round_trip(&ctx, module);

    assert!(
        printed.contains("\"tribute_control.func\"() {sym_name = \"missing\"}"),
        "missing source signatures must use generic assembly: {printed}"
    );
    assert!(
        printed.contains(
            "!t0 = tribute_control.func_sig<core.i32, {num_inputs = 2, num_results = 1}>"
        ),
        "malformed signature type/count storage must remain intact: {printed}"
    );
    assert!(
        printed.contains("\"tribute_control.func\"() {sym_name = \"broken\", type = !t0}"),
        "malformed function signature must remain attached to the function: {printed}"
    );
    assert!(
        printed.contains("%0 = \"tribute_control.lambda\"() : !t0"),
        "malformed lambda signature must remain attached to the lambda: {printed}"
    );

    let errors = validate_local(&ctx, module);
    let errors = messages(&errors);
    assert!(
        errors.contains("malformed tribute_control.func_sig"),
        "{errors}"
    );
}

#[test]
fn generic_control_operations_round_trip_and_validate() {
    let fixture = valid_fixture();
    let result = validate(&fixture.ctx, fixture.module, &[], &mut Default::default());
    assert!(result.is_ok(), "{result}");

    let printed = assert_round_trip(&fixture.ctx, fixture.module);
    for expected in [
        "tribute_control.func_ref",
        "tribute_control.call ",
        "tribute_control.call_indirect",
        "tribute_control.perform",
        "tribute_control.handle",
        "} op @State @get(",
        "tribute_control.resume",
        "tribute_control.yield",
    ] {
        assert!(printed.contains(expected), "missing {expected}\n{printed}");
    }
}

#[test]
fn parser_rejects_conventions_on_control_callables() {
    for input in [
        r#"core.module @test {
  tribute_control.func @bad() -> core.i32 convention(direct)
}"#,
        r#"core.module @test {
  %0 = tribute_control.lambda() -> core.i32 convention(cps) {
    %1 = arith.constant 1 : core.i32
    tribute_control.return %1
  }
}"#,
        r#"core.module @test {
  tribute_cps.func @bad() -> core.i32 convention(fast)
}"#,
        r#"core.module @test {
  tribute_cps.func @bad() -> core.i32 convention(direct) convention(cps)
}"#,
        r#"core.module @test {
  tribute_control.func @bad() -> core.i32 attributes {tribute.calling_convention = "direct"}
}"#,
        r#"core.module @test {
  %0 = tribute_control.lambda() -> core.i32 attributes {tribute.calling_convention = "cps"} {
    %1 = arith.constant 1 : core.i32
    tribute_control.return %1
  }
}"#,
        r#"core.module @test {
  tribute_control.func @bad() -> core.i32 signature_attributes {metadata = @retired}
}"#,
        r#"core.module @test {
  %0 = tribute_control.lambda() -> core.i32 signature_attributes {metadata = @retired} {
    %1 = arith.constant 1 : core.i32
    tribute_control.return %1
  }
}"#,
    ] {
        let mut ctx = IrContext::new();
        assert!(parse_module(&mut ctx, input).is_err(), "{input}");
    }
}

#[test]
fn parser_preserves_underscore_named_extra_attribute() {
    let input = r#"core.module @test {
  tribute_control.func @ok() -> core.i32 attributes {tribute_calling_convention = 7}
}"#;
    let mut ctx = IrContext::new();
    let root = parse_module(&mut ctx, input).expect("ordinary extra attribute should parse");
    let module = Module::new(&ctx, root).expect("core.module");
    let printed = assert_round_trip(&ctx, module);
    assert!(printed.contains("tribute_calling_convention = 7"));
}

#[test]
fn validator_rejects_invalid_convention_and_duplicate_op_metadata() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !bad = tribute_control.func_sig<() -> core.i32, {tribute.calling_convention = 3}>
  %call = tribute_control.call @missing() attributes {tribute.calling_convention = "direct"} : () -> core.i32
}"#,
    );
    let result = validate_local(&ctx, module);
    let messages = messages(&result);
    assert!(messages.contains("malformed tribute_control.func_sig: Convention"));
    assert!(messages.contains("belongs only on physical operations"));
}

#[test]
fn validator_rejects_nested_unresolved_call_and_perform_types() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !wrapper = core.tuple<type.var>
  !never = core.never
  %value = arith.constant 0 : !wrapper
  %call = tribute_control.call @id(%value) : (!wrapper) -> !wrapper
  %perform = tribute_control.perform op @State @get(%value) : (!wrapper) -> !wrapper
}"#,
    );
    let never = ctx
        .types()
        .iter()
        .find_map(|(ty, data)| (data.name.is(&ctx, "core.never")).then_some(ty))
        .expect("core.never");
    assert!(!contains_unresolved_type(
        &ctx,
        never,
        &mut HashSet::default()
    ));

    let result = validate_local(&ctx, module);
    for op in [
        control_op(&ctx, module, Call::NAME),
        control_op(&ctx, module, Perform::NAME),
    ] {
        assert_eq!(
            result
                .errors
                .iter()
                .filter(|error| {
                    error.op == Some(op)
                        && error
                            .message
                            .contains("operand and result types must be resolved")
                })
                .count(),
            1,
            "{result}"
        );
    }
}

#[test]
fn a_handle_without_handler_clauses_survives_a_round_trip() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  }
}"#,
    );
    let printed = module.op().display(&ctx).to_string();
    let (reparsed, module) = parse_fixture(&printed);
    let result = validate_local(&reparsed, module);
    assert!(result.is_ok(), "{result}\n{printed}");
}

#[test]
fn a_handle_with_an_arm_without_blocks_prints_generically() {
    let mut ctx = IrContext::new();
    let loc = location(&mut ctx);
    let i32_ty = core::I32::type_ref(&mut ctx);
    let body_block = block(&mut ctx, loc, &[]);
    let body = region(&mut ctx, loc, body_block);
    let completion_block = block(&mut ctx, loc, &[i32_ty]);
    let completion = region(&mut ctx, loc, completion_block);
    let arm = ctx.create_region(loc, []);
    let binding = HandlerBinding {
        ability: SymbolPath::new(["State"]),
        op_name: ctx.intern_str("get"),
        kind: OperationKind::Fn,
        declared: OperationKind::Fn,
        operation_result_type: i32_ty,
    };
    let handle = Handle::build_with_arms(&mut ctx, loc, i32_ty, body, completion, [(binding, arm)]);
    let module = module(&mut ctx, loc, &[handle.op_ref()]);

    let printed = assert_round_trip(&ctx, module);
    assert!(
        printed.contains("\"tribute_control.handle\"()"),
        "{printed}"
    );
}

#[test]
fn validator_rejects_structure_arity_type_and_terminator_errors() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = "tribute_control.handle"() ({
  }) {handlers = []} : core.i32
  tribute_control.func @unterminated(%value: core.i32) -> core.i32 {
    %unused = arith.constant 0 : core.i32
  }
  %indirect = "tribute_control.call_indirect"() : core.i32
}"#,
    );

    let result = validate_local(&ctx, module);
    let messages = messages(&result);
    assert!(
        messages.contains("expected at least 2 region(s), found 1"),
        "{messages}"
    );
    assert!(messages.contains("body must end in tribute_control.return or another callable exit"));
    assert!(messages.contains("expected at least 1 operand(s), found 0"));
}

#[test]
fn local_validator_reports_unknown_and_unattached_operations() {
    let (mut ctx, module) = parse_fixture(
        r#"core.module @test {
  %integer = arith.constant 1 : core.i32
  "tribute_control.unknown"()
}"#,
    );
    let loc = location(&mut ctx);
    let i32_value = module
        .ops(&ctx)
        .iter()
        .copied()
        .find(|op| ctx.op(*op).name.is(&ctx, "arith.constant"))
        .map(|op| ctx.op_result(op, 0))
        .unwrap();
    let unknown_name = ctx
        .lookup_op_name("tribute_control.unknown")
        .expect("the fixture uses tribute_control.unknown");
    let unknown = control_op(&ctx, module, unknown_name);

    let result = validate_local(&ctx, module);
    assert_op_diagnostics(
        &result,
        unknown,
        &["unsupported tribute_control operation 'unknown'"],
    );

    let unattached_return = Return::operands(i32_value).build(&mut ctx, loc);
    let mut return_errors = Vec::new();
    validate_local_operation(&ctx, unattached_return.op_ref(), &mut return_errors);
    let return_result = ValidationResult {
        errors: return_errors,
    };
    assert_op_diagnostics(
        &return_result,
        unattached_return.op_ref(),
        &["Terminator: must terminate its block"],
    );

    let unattached_yield = Yield::operands(i32_value).build(&mut ctx, loc);
    let mut yield_errors = Vec::new();
    validate_local_operation(&ctx, unattached_yield.op_ref(), &mut yield_errors);
    let yield_result = ValidationResult {
        errors: yield_errors,
    };
    assert_op_diagnostics(
        &yield_result,
        unattached_yield.op_ref(),
        &["Terminator: must terminate its block"],
    );
}

#[test]
fn local_validator_checks_handle_and_handler_region_contracts() {
    let (ctx, handle_module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    ^body(%unexpected: core.i32):
      %body_value = arith.constant 0 : core.i32
      tribute_control.yield %body_value
  } do(%value: core.i1, %extra: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %wrong = arith.constant false : core.i1
      tribute_control.yield %wrong
  }
}"#,
    );
    let local = validate_local(&ctx, handle_module);
    assert_diagnostics(
        &local,
        &[
            "body block must not have arguments",
            "completion block must have exactly one argument",
            "completion argument type must match the body yield type",
            "completion yield type must match handle result type",
            "arm State::get yield type does not match its kind-specific result",
        ],
    );

    let (ctx, fn_module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body_value = arith.constant 0 : core.i32
    tribute_control.yield %body_value
  } do(%value: core.i32) {
      tribute_control.yield %value
  } fn @State @get(%argument: core.i32) : core.i1 {
      tribute_control.yield %argument
  }
}"#,
    );
    let local = validate_local(&ctx, fn_module);
    assert_diagnostics(
        &local,
        &["arm State::get yield type does not match its kind-specific result"],
    );

    let mut ctx = IrContext::new();
    let loc = location(&mut ctx);
    let i32_ty = core::I32::type_ref(&mut ctx);
    let module = module(&mut ctx, loc, &[]);
    // Textual regions always receive an implicit entry block, so zero-block
    // regions require direct in-memory construction.
    for malformed in 0..3 {
        let mut regions = Vec::new();
        for index in 0..3 {
            if index == malformed {
                regions.push(ctx.create_region(loc, []));
            } else {
                let region_block = block(&mut ctx, loc, &[]);
                regions.push(region(&mut ctx, loc, region_block));
            }
        }
        let [body, completion, arm] = regions[..] else {
            unreachable!("three regions");
        };
        let binding = HandlerBinding {
            ability: SymbolPath::new(["State"]),
            op_name: ctx.intern_str("get"),
            kind: OperationKind::Fn,
            declared: OperationKind::Fn,
            operation_result_type: i32_ty,
        };
        let malformed_handle =
            Handle::build_with_arms(&mut ctx, loc, i32_ty, body, completion, [(binding, arm)]);
        append_module_op(&mut ctx, module, malformed_handle.op_ref());
    }

    let local = validate_local(&ctx, module);
    assert_diagnostics(
        &local,
        &[
            "body region expects exactly one block, found 0",
            "completion region expects exactly one block, found 0",
            "arm region expects exactly one block, found 0",
        ],
    );
}

#[test]
fn whole_ir_resolves_references_in_the_nearest_module() {
    let (ctx, module) = parse_fixture(
        r#"core.module @outer {
  core.module @integers {
    !callable = tribute_control.func_sig<(core.i32) -> core.i32>
    tribute_control.func @id(%value: core.i32) -> core.i32 {
      tribute_control.return %value
    }
    tribute_control.func @use(%value: core.i32) -> core.i32 {
      %reference = tribute_control.func_ref @id : !callable
      %direct = tribute_control.call @id(%value) : (core.i32) -> core.i32
      %indirect = tribute_control.call_indirect %reference(%direct) : (core.i32) -> core.i32
      tribute_control.return %indirect
    }
  }
  core.module @booleans {
    !callable = tribute_control.func_sig<(core.i1) -> core.i1>
    tribute_control.func @id(%value: core.i1) -> core.i1 {
      tribute_control.return %value
    }
    tribute_control.func @use(%value: core.i1) -> core.i1 {
      %reference = tribute_control.func_ref @id : !callable
      %direct = tribute_control.call @id(%value) : (core.i1) -> core.i1
      %indirect = tribute_control.call_indirect %reference(%direct) : (core.i1) -> core.i1
      tribute_control.return %indirect
    }
  }
}"#,
    );

    let result = validate_whole_ir(&ctx, module, &[]);
    assert!(result.is_ok(), "{:?}", result.errors);

    // A reference is never looked up in an enclosing module.
    let (ctx, module) = parse_fixture(
        r#"core.module @outer {
  tribute_control.func @id(%value: core.i32) -> core.i32 {
    tribute_control.return %value
  }
  core.module @integers {
    tribute_control.func @use(%value: core.i32) -> core.i32 {
      %direct = tribute_control.call @id(%value) : (core.i32) -> core.i32
      tribute_control.return %direct
    }
  }
}"#,
    );
    let result = validate_whole_ir(&ctx, module, &[]);
    assert!(
        messages(&result).contains("unresolved callee @id"),
        "{:?}",
        result.errors
    );
}

#[test]
fn whole_ir_reports_symbol_and_declaration_contracts() {
    let (mut ctx, module) = parse_fixture(
        r#"core.module @test {
  !direct = tribute_control.func_sig<(core.i32) -> core.i32>
  !cps = tribute_control.func_sig<(core.i32) -> core.i32>
  !different = tribute_control.func_sig<() -> core.i1>

  tribute_control.func @id(%value: core.i32) -> core.i32
  tribute_control.func @id(%value: core.i32) -> core.i32
  tribute_control.func @cps_target(%value: core.i32) -> core.i32 {
    tribute_control.return %value
  }
  %weak = tribute_control.func_ref @cps_target : !direct
  %wrong_signature = tribute_control.func_ref @id : !different
  %missing_ref = tribute_control.func_ref @missing : !direct
  %missing_call = tribute_control.call @missing() : () -> core.i32
  %false = arith.constant false : core.i1
  %bad_call = tribute_control.call @id(%false) : (core.i1) -> core.i1
  %unknown_perform = tribute_control.perform op @State @missing() : () -> core.i32
  %bad_perform = tribute_control.perform fn @State @get(%false) : (core.i1) -> core.i1
}"#,
    );
    let i32_ty = ctx
        .types()
        .iter()
        .find_map(|(ty, data)| (data.name.is(&ctx, "core.i32")).then_some(ty))
        .expect("core.i32");
    let declaration = OperationDeclaration {
        ability: SymbolPath::new(["State"]),
        op_name: ctx.intern_str("get"),
        kind: ctx.intern_str("op"),
        parameter_types: vec![i32_ty],
        result_type: i32_ty,
    };
    let declarations = [declaration.clone(), declaration];
    let result = {
        declare_operations(&mut ctx, module, &declarations);
        validate_whole_ir(&ctx, module, &[])
    };
    assert_diagnostics(
        &result,
        &[
            "duplicate function symbol @id",
            "func_ref result source signature does not match its target",
            "unresolved function symbol @missing",
            "unresolved callee @missing",
            "call argument types do not match the logical signature",
            "call result types do not match the logical signature",
            "duplicate operation declaration",
            "no resolved operation declaration",
            "operation_kind does not match the resolved declaration",
            "operation argument types do not match the logical signature",
            "operation result type does not match the resolved declaration",
        ],
    );
}

#[test]
fn whole_ir_rejects_duplicate_and_declaration_mismatched_handlers() {
    let (mut ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %input = arith.constant 0 : core.i32
    %performed = tribute_control.perform op @State @get(%input) : (core.i32) -> core.i32
    tribute_control.yield %performed
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %resumed = tribute_control.resume %argument : core.i32 -> core.i32
      tribute_control.yield %resumed
  } op @State @get(%argument: core.i32) : core.i32 {
      %resumed = tribute_control.resume %argument : core.i32 -> core.i32
      tribute_control.yield %resumed
  }
}"#,
    );
    let handle = Handle::from_op(&ctx, control_op(&ctx, module, Handle::NAME)).unwrap();
    let binding = handle.handlers(&ctx).next().unwrap();
    let fn_kind = ctx.intern_str("fn");
    let result_type = binding.operation_result_type;
    let declarations = [OperationDeclaration::new(
        binding.ability,
        binding.op_name,
        fn_kind,
        [result_type],
        result_type,
    )];
    let result = {
        declare_operations(&mut ctx, module, &declarations);
        validate(&ctx, module, &[], &mut Default::default())
    };
    let messages = messages(&result);
    assert!(messages.contains("duplicate handler arm"));
    assert!(messages.contains("kind does not match the resolved declaration"));
    assert!(messages.contains("operation_kind does not match the resolved declaration"));
}

#[test]
fn whole_ir_rejects_two_resumes_of_one_arm() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %first = tribute_control.resume %argument : core.i32 -> core.i32
      %second = tribute_control.resume %argument : core.i32 -> core.i32
      tribute_control.yield %first
  }
}"#,
    );
    let result = validate_whole_ir(&ctx, module, &[]);
    assert!(messages(&result).contains("more than one tribute_control.resume"));
}

#[test]
fn whole_ir_rejects_a_direct_resume_and_a_resume_in_a_lambda() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %direct = tribute_control.resume %argument : core.i32 -> core.i32
      %later = tribute_control.lambda() -> core.i32 {
        %resumed = tribute_control.resume %argument : core.i32 -> core.i32
        tribute_control.return %resumed
      }
      %called = tribute_control.call_indirect %later() : () -> core.i32
      tribute_control.yield %direct
  }
}"#,
    );
    let result = validate_whole_ir(&ctx, module, &[]);
    assert!(
        messages(&result).contains("more than one tribute_control.resume"),
        "{result}"
    );
}

#[test]
fn whole_ir_accepts_mutually_exclusive_resumes_in_scf_branches() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %flag = arith.constant true : core.i1
      %answer = scf.if %flag -> (core.i32) {
        %left = tribute_control.resume %argument : core.i32 -> core.i32
        scf.yield %left
      } else {
        %right = tribute_control.resume %argument : core.i32 -> core.i32
        scf.yield %right
      }
      tribute_control.yield %answer
  }
}"#,
    );
    let result = validate_whole_ir(&ctx, module, &[]);
    assert!(
        !messages(&result).contains("tribute_control.resume"),
        "{result}"
    );
    let local = validate_local(&ctx, module);
    assert!(local.is_ok(), "{local}");
}

#[test]
fn a_resume_in_a_nested_handle_body_binds_to_the_outer_arm() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %outer = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %nested = tribute_control.handle : core.i32 {
        %resumed = tribute_control.resume %argument : core.i32 -> core.i32
        tribute_control.yield %resumed
      } do(%inner: core.i32) {
          tribute_control.yield %inner
      }
      tribute_control.yield %nested
  }
}"#,
    );
    let outer = control_ops(&ctx, module, Handle::NAME)[0];
    let resume = control_op(&ctx, module, Resume::NAME);
    let resumption = DynResumptionRegions::enclosing(&ctx, resume).expect("a resumption");
    assert_eq!(resumption.handle, outer);
    assert_eq!(
        resumption.arm,
        ctx.op_regions(outer).nth(2).expect("the outer arm")
    );
    let local = validate_local(&ctx, module);
    assert!(local.is_ok(), "{local}");
    let whole = validate_whole_ir(&ctx, module, &[]);
    assert!(
        !messages(&whole).contains("tribute_control.resume"),
        "{whole}"
    );
}

#[test]
fn a_resume_in_a_lambda_in_an_arm_makes_the_lambda_a_carrier() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %continuation = tribute_control.lambda() -> core.i32 {
        %resumed = tribute_control.resume %argument : core.i32 -> core.i32
        tribute_control.return %resumed
      }
      %plain = tribute_control.lambda() -> core.i32 {
        tribute_control.return %argument
      }
      %answer = tribute_control.call_indirect %continuation() : () -> core.i32
      tribute_control.yield %answer
  }
}"#,
    );
    let lambdas = control_ops(&ctx, module, Lambda::NAME);
    let [continuation, plain] = lambdas[..] else {
        panic!("two lambdas");
    };
    let handle = control_op(&ctx, module, Handle::NAME);
    let carried = DynResumptionRegions::carried_by(&ctx, continuation).expect("a carrier");
    assert_eq!(carried.handle, handle);
    assert_eq!(DynResumptionRegions::carried_by(&ctx, plain), None);
    let local = validate_local(&ctx, module);
    assert!(local.is_ok(), "{local}");
    let whole = validate_whole_ir(&ctx, module, &[]);
    assert!(!messages(&whole).contains("resumption carrier"), "{whole}");
}

#[test]
fn local_validation_checks_the_resume_types_against_the_arm() {
    let wrong_value = r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %flag = arith.constant false : core.i1
      %resumed = tribute_control.resume %flag : core.i1 -> core.i32
      tribute_control.yield %resumed
  }
}"#;
    let (ctx, module) = parse_fixture(wrong_value);
    let local = validate_local(&ctx, module);
    assert_diagnostics(
        &local,
        &["operand type does not match the operation result type of the enclosing arm"],
    );

    // The resumed computation ends where the body does, so a resume returns
    // the body's `core.i32`, not the handle's `core.i1`.
    let handle_result = r#"core.module @test {
  %handled = tribute_control.handle : core.i1 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      %done = arith.constant true : core.i1
      tribute_control.yield %done
  } op @State @get(%argument: core.i32) : core.i32 {
      %resumed = tribute_control.resume %argument : core.i32 -> core.i1
      tribute_control.yield %resumed
  }
}"#;
    let (ctx, module) = parse_fixture(handle_result);
    let local = validate_local(&ctx, module);
    assert_diagnostics(
        &local,
        &["result type does not match the body result type of the enclosing handle"],
    );

    let body_result = r#"core.module @test {
  %handled = tribute_control.handle : core.i1 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      %done = arith.constant true : core.i1
      tribute_control.yield %done
  } op @State @get(%argument: core.i32) : core.i32 {
      %resumed = tribute_control.resume %argument : core.i32 -> core.i32
      %done = arith.constant false : core.i1
      tribute_control.yield %done
  }
}"#;
    let (ctx, module) = parse_fixture(body_result);
    let local = validate_local(&ctx, module);
    assert!(local.is_ok(), "{local}");
}

#[test]
fn local_validation_rejects_a_resume_without_a_resumptive_arm() {
    for (name, fixture) in [
        (
            "in a func body",
            r#"core.module @test {
  tribute_control.func @run(%value: core.i32) -> core.i32 {
    %resumed = tribute_control.resume %value : core.i32 -> core.i32
    tribute_control.return %resumed
  }
}"#,
        ),
        (
            "in a fn arm",
            r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } fn @State @get(%argument: core.i32) : core.i32 {
      %resumed = tribute_control.resume %argument : core.i32 -> core.i32
      tribute_control.yield %resumed
  }
}"#,
        ),
        (
            "in an op -> Never arm",
            r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.never {
      %resumed = tribute_control.resume %argument : core.i32 -> core.i32
      tribute_control.yield %resumed
  }
}"#,
        ),
    ] {
        let (ctx, module) = parse_fixture(fixture);
        let local = validate_local(&ctx, module);
        assert!(
            messages(&local).contains("must be inside a resumptive op arm"),
            "{name}: {local}"
        );
    }
}

#[test]
fn whole_ir_rejects_branching_and_escape_at_each_affine_carrier() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %inner = tribute_control.lambda() -> core.i32 {
        %resumed = tribute_control.resume %argument : core.i32 -> core.i32
        tribute_control.return %resumed
      }
      %wrapper = tribute_control.lambda() -> core.i32 {
        %called = tribute_control.call_indirect %inner() : () -> core.i32
        tribute_control.return %called
      }
      %escape =tribute_control.call @id(%wrapper) : (tribute_control.func_sig<() -> core.i32>) -> core.i32
      %first_capture = tribute_control.lambda() -> core.i32 {
        %called = tribute_control.call_indirect %wrapper() : () -> core.i32
        tribute_control.return %called
      }
      %second_capture = tribute_control.lambda() -> core.i32 {
        %called = tribute_control.call_indirect %wrapper() : () -> core.i32
        tribute_control.return %called
      }
      %first = tribute_control.call_indirect %wrapper() : () -> core.i32
      %second = tribute_control.call_indirect %wrapper() : () -> core.i32
      tribute_control.yield %first
  }
}"#,
    );
    let result = validate_whole_ir(&ctx, module, &[]);
    assert_diagnostics(
        &result,
        &[
            "resumption carrier escapes through",
            "resumption carrier branches into multiple lambda captures",
            "resumption carrier call is outside its capture path",
        ],
    );
}

#[test]
fn whole_ir_rejects_a_carrier_lambda_yielded_out_of_its_arm() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : tribute_control.func_sig<() -> core.i32> {
    %body = tribute_control.lambda() -> core.i32 {
      %zero = arith.constant 0 : core.i32
      tribute_control.return %zero
    }
    tribute_control.yield %body
  } do(%value: tribute_control.func_sig<() -> core.i32>) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %continuation = tribute_control.lambda() -> core.i32 {
        %resumed = tribute_control.resume %argument : core.i32 -> core.i32
        tribute_control.return %resumed
      }
      tribute_control.yield %continuation
  }
}"#,
    );
    let result = validate_whole_ir(&ctx, module, &[]);
    assert_diagnostics(&result, &["resumption carrier escapes through"]);
}

#[test]
fn whole_ir_rejects_sibling_carrier_lambdas() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %first = tribute_control.lambda() -> core.i32 {
        %resumed = tribute_control.resume %argument : core.i32 -> core.i32
        tribute_control.return %resumed
      }
      %second = tribute_control.lambda() -> core.i32 {
        %resumed = tribute_control.resume %argument : core.i32 -> core.i32
        tribute_control.return %resumed
      }
      tribute_control.yield %argument
  }
}"#,
    );
    let result = validate_whole_ir(&ctx, module, &[]);
    assert_diagnostics(&result, &["more than one tribute_control.resume"]);
}

#[test]
fn whole_ir_allows_mutually_exclusive_lambda_capture_and_terminal_paths() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %flag = arith.constant true : core.i1
      %value = scf.if %flag -> (core.i32) {
        %left = tribute_control.lambda() -> core.i32 {
          %resumed = tribute_control.resume %argument : core.i32 -> core.i32
          tribute_control.return %resumed
        }
        %called = tribute_control.call_indirect %left() : () -> core.i32
        scf.yield %called
      } else {
        %right = tribute_control.lambda() -> core.i32 {
          %resumed = tribute_control.resume %argument : core.i32 -> core.i32
          tribute_control.return %resumed
        }
        %called = tribute_control.call_indirect %right() : () -> core.i32
        scf.yield %called
      }
      tribute_control.yield %value
  }
}"#,
    );
    let result = validate_whole_ir(&ctx, module, &[]);
    let diagnostics = messages(&result);
    for forbidden in ["more than one tribute_control.resume", "resumption carrier"] {
        assert!(!diagnostics.contains(forbidden), "{result}");
    }
}

#[test]
fn whole_ir_allows_mutually_exclusive_switch_capture_paths() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %choice = arith.constant 0 : core.i32
      scf.index_switch %choice : (core.i32) -> ()
      case 0 {
        %left = tribute_control.lambda() -> core.i32 {
          %left_resumed = tribute_control.resume %argument : core.i32 -> core.i32
          tribute_control.return %left_resumed
        }
        %left_called = tribute_control.call_indirect %left() : () -> core.i32
        scf.yield
      }
      case 1 {
        %right = tribute_control.lambda() -> core.i32 {
          %right_resumed = tribute_control.resume %argument : core.i32 -> core.i32
          tribute_control.return %right_resumed
        }
        %right_called = tribute_control.call_indirect %right() : () -> core.i32
        scf.yield
      }
      default {
        scf.yield
      }
      tribute_control.yield %argument
  }
}"#,
    );
    let result = validate_whole_ir(&ctx, module, &[]);
    let diagnostics = messages(&result);
    for forbidden in ["more than one tribute_control.resume", "resumption carrier"] {
        assert!(!diagnostics.contains(forbidden), "{result}");
    }

    let mut branch_lambda = None;
    let mut switch = None;
    walk_region_ops(&ctx, module.body(&ctx).unwrap(), &mut |op| {
        let data = ctx.op(op);
        if data.name.is(&ctx, "tribute_control.lambda") {
            branch_lambda.get_or_insert(op);
        } else if data.name.is(&ctx, "scf.index_switch") {
            switch = Some(op);
        }
    });
    assert!(!ops_are_mutually_exclusive(
        &ctx,
        branch_lambda.unwrap(),
        switch.unwrap(),
    ));
}

#[test]
fn whole_ir_rejects_same_path_lambda_carrier_terminals() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %continuation = tribute_control.lambda() -> core.i32 {
        %resumed = tribute_control.resume %argument : core.i32 -> core.i32
        tribute_control.return %resumed
      }
      %first = tribute_control.call_indirect %continuation() : () -> core.i32
      %second = tribute_control.call_indirect %continuation() : () -> core.i32
      tribute_control.yield %first
  }
}"#,
    );
    let result = validate_whole_ir(&ctx, module, &[]);
    assert!(
        messages(&result).contains("multiple static terminal uses"),
        "{result}"
    );
}

/// The lambdas between a carrier and its use enclose one another, so they
/// are one path.
#[test]
fn whole_ir_allows_a_carrier_used_two_lambdas_deep() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %inner = tribute_control.lambda() -> core.i32 {
        %resumed = tribute_control.resume %argument : core.i32 -> core.i32
        tribute_control.return %resumed
      }
      %outer = tribute_control.lambda() -> core.i32 {
        %middle = tribute_control.lambda() -> core.i32 {
          %called = tribute_control.call_indirect %inner() : () -> core.i32
          tribute_control.return %called
        }
        %entered = tribute_control.call_indirect %middle() : () -> core.i32
        tribute_control.return %entered
      }
      %answer = tribute_control.call_indirect %outer() : () -> core.i32
      tribute_control.yield %answer
  }
}"#,
    );
    let result = validate_whole_ir(&ctx, module, &[]);
    assert!(
        !messages(&result).contains("resumption carrier"),
        "{result}"
    );
}

/// Two lambdas inside one lambda that close over a carrier are two paths.
#[test]
fn whole_ir_rejects_sibling_lambdas_over_a_carrier_inside_a_lambda() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %inner = tribute_control.lambda() -> core.i32 {
        %resumed = tribute_control.resume %argument : core.i32 -> core.i32
        tribute_control.return %resumed
      }
      %outer = tribute_control.lambda() -> core.i32 {
        %left = tribute_control.lambda() -> core.i32 {
          %called = tribute_control.call_indirect %inner() : () -> core.i32
          tribute_control.return %called
        }
        %right = tribute_control.lambda() -> core.i32 {
          %called = tribute_control.call_indirect %inner() : () -> core.i32
          tribute_control.return %called
        }
        %entered = tribute_control.call_indirect %left() : () -> core.i32
        tribute_control.return %entered
      }
      %answer = tribute_control.call_indirect %outer() : () -> core.i32
      tribute_control.yield %answer
  }
}"#,
    );
    let result = validate_whole_ir(&ctx, module, &[]);
    assert_diagnostics(
        &result,
        &["resumption carrier branches into multiple lambda captures"],
    );
}

/// One call of a lambda runs one of its bodies, so a carrier may be called
/// from each of them.
#[test]
fn whole_ir_allows_a_carrier_called_from_each_body_of_a_lambda() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %inner = tribute_cps.lambda() -> core.i32 entries {
        cps {
          %resumed = tribute_control.resume %argument : core.i32 -> core.i32
          tribute_control.return %resumed
        }
      }
      %wrapper = tribute_cps.lambda() -> core.i32 entries {
        direct {
          %direct = tribute_cps.call_indirect %inner() attributes {convention = "cps"} : () -> core.i32
          tribute_control.return %direct
        }
        cps {
          %cps = tribute_cps.call_indirect %inner() attributes {convention = "cps"} : () -> core.i32
          tribute_control.return %cps
        }
      }
      %answer = tribute_cps.call_indirect %wrapper() attributes {convention = "cps"} : () -> core.i32
      tribute_control.yield %answer
  }
}"#,
    );
    let result = validate_whole_ir(&ctx, module, &[]);
    assert!(
        !messages(&result).contains("resumption carrier"),
        "{result}"
    );
}

fn assert_single_carrier_escape(result: &ValidationResult) {
    let carrier_errors = result
        .errors
        .iter()
        .map(|error| error.message.as_str())
        .filter(|message| message.contains("resumption carrier"))
        .collect::<Vec<_>>();
    assert!(
        matches!(carrier_errors[..], [only] if only.contains("resumption carrier escapes through")),
        "{result}"
    );
}

/// A carrier may be passed to a source tail call of the enclosing function
/// as to its recursive call, including the transfer that enters the
/// function's `Cps` entry instance, which names the instance it enters
/// for in `entry_of`. A tail transfer to another function or to a callable
/// value lets it escape, as a call does.
#[test]
fn whole_ir_allows_a_carrier_in_a_tail_call_of_the_enclosing_function() {
    let validate = |tail: &str| {
        let (ctx, module) = parse_fixture(&format!(
            r#"core.module @test {{
  tribute_cps.func @other(%k: tribute_control.func_sig<() -> core.i32>) -> core.i32 convention(cps) {{
    %r = tribute_cps.call_indirect %k() attributes {{convention = "cps"}} : () -> core.i32
    tribute_control.return %r
  }}
  tribute_cps.func @"run$7"(%k: tribute_control.func_sig<() -> core.i32>) -> core.i32 convention(cps) attributes {{entry_of = "run"}} {{
    %r = tribute_cps.call_indirect %k() attributes {{convention = "cps"}} : () -> core.i32
    tribute_control.return %r
  }}
  tribute_cps.func @run(%k: tribute_control.func_sig<() -> core.i32>) -> core.i32 convention(direct) {{
    %handled = tribute_control.handle : core.i32 {{
      %body = arith.constant 0 : core.i32
      tribute_control.yield %body
    }} do(%value: core.i32) {{
        tribute_control.yield %value
    }} op @State @get(%argument: core.i32) : core.i32 {{
        %carrier = tribute_cps.lambda() -> core.i32 entries {{
          cps {{
            %resumed = tribute_control.resume %argument : core.i32 -> core.i32
            tribute_control.return %resumed
          }}
        }}
        {tail}
    }}
    tribute_control.return %handled
  }}
}}"#
        ));
        validate_whole_ir(&ctx, module, &[])
    };
    let own = validate(
        r#"tribute_control.tail_call @"run$7"(%carrier) : (tribute_control.func_sig<() -> core.i32>) -> ()"#,
    );
    assert!(!messages(&own).contains("resumption carrier"), "{own}");
    assert_single_carrier_escape(&validate(
        "tribute_control.tail_call @other(%carrier) : (tribute_control.func_sig<() -> core.i32>) -> ()",
    ));
    assert_single_carrier_escape(&validate(
        r#"%other = tribute_cps.func_ref @"other$8" : tribute_control.func_sig<(tribute_control.func_sig<() -> core.i32>) -> core.i32>
        tribute_cps.tail_call_indirect %other(%carrier) attributes {convention = "cps"} : (tribute_control.func_sig<() -> core.i32>) -> core.i32"#,
    ));
}

/// A lambda that closes over a carrier and calls it once is its one path.
#[test]
fn whole_ir_allows_a_carrier_called_once_inside_a_lambda() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %inner = tribute_control.lambda() -> core.i32 {
        %resumed = tribute_control.resume %argument : core.i32 -> core.i32
        tribute_control.return %resumed
      }
      %outer = tribute_control.lambda() -> core.i32 {
        %called = tribute_control.call_indirect %inner() : () -> core.i32
        tribute_control.return %called
      }
      %answer = tribute_control.call_indirect %outer() : () -> core.i32
      tribute_control.yield %answer
  }
}"#,
    );
    let result = validate_whole_ir(&ctx, module, &[]);
    assert!(
        !messages(&result).contains("resumption carrier"),
        "{result}"
    );
}

#[test]
fn whole_ir_rejects_a_carrier_stored_inside_a_lambda() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !Continuation = tribute_control.func_sig<() -> core.i32>
  !Holder = adt.struct<"Holder", (!Continuation)>
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %inner = tribute_control.lambda() -> core.i32 {
        %resumed = tribute_control.resume %argument : core.i32 -> core.i32
        tribute_control.return %resumed
      }
      %outer = tribute_control.lambda() -> core.i32 {
        %holder = adt.struct_new(%inner) : (!Continuation) -> !Holder
        tribute_control.return %argument
      }
      %answer = tribute_control.call_indirect %outer() : () -> core.i32
      tribute_control.yield %answer
  }
}"#,
    );
    let result = validate_whole_ir(&ctx, module, &[]);
    assert_single_carrier_escape(&result);
}

#[test]
fn whole_ir_rejects_a_carrier_returned_from_a_lambda() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !Continuation = tribute_control.func_sig<() -> core.i32>
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %inner = tribute_control.lambda() -> core.i32 {
        %resumed = tribute_control.resume %argument : core.i32 -> core.i32
        tribute_control.return %resumed
      }
      %outer = tribute_control.lambda() -> !Continuation {
        tribute_control.return %inner
      }
      %returned = tribute_control.call_indirect %outer() : () -> !Continuation
      tribute_control.yield %argument
  }
}"#,
    );
    let result = validate_whole_ir(&ctx, module, &[]);
    assert_single_carrier_escape(&result);
}

/// Only the callee operand of an indirect call consumes a carrier; an
/// argument hands it to a callable that may keep it.
#[test]
fn whole_ir_rejects_a_carrier_passed_as_an_argument_inside_a_lambda() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !Continuation = tribute_control.func_sig<() -> core.i32>
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %inner = tribute_control.lambda() -> core.i32 {
        %resumed = tribute_control.resume %argument : core.i32 -> core.i32
        tribute_control.return %resumed
      }
      %apply = tribute_control.lambda(%callback: !Continuation) -> core.i32 {
        %called = tribute_control.call_indirect %callback() : () -> core.i32
        tribute_control.return %called
      }
      %outer = tribute_control.lambda() -> core.i32 {
        %applied = tribute_control.call_indirect %apply(%inner) : (!Continuation) -> core.i32
        tribute_control.return %applied
      }
      %answer = tribute_control.call_indirect %outer() : () -> core.i32
      tribute_control.yield %answer
  }
}"#,
    );
    let result = validate_whole_ir(&ctx, module, &[]);
    assert_single_carrier_escape(&result);
}

#[test]
fn a_resume_in_an_op_never_arm_is_rejected_where_it_stands() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.never {
      %resumed = tribute_control.resume %argument : core.i32 -> core.i32
      tribute_control.yield %resumed
  }
}"#,
    );
    let resume = control_op(&ctx, module, Resume::NAME);
    let result = validate_local(&ctx, module);
    assert_eq!(result.errors.len(), 1, "{result}");
    assert_op_diagnostics(&result, resume, &["must be inside a resumptive op arm"]);
}

#[test]
fn a_resumptive_arm_nested_in_an_op_never_arm_provides_its_own_resumption() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %outer = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @Fail @fail(%argument: core.i32) : core.never {
      %nested = tribute_control.handle : core.i32 {
        tribute_control.yield %argument
      } do(%value: core.i32) {
          tribute_control.yield %value
      } op @State @get(%inner_argument: core.i32) : core.i32 {
          %resumed = tribute_control.resume %inner_argument : core.i32 -> core.i32
          tribute_control.yield %resumed
      }
      tribute_control.yield %nested
  }
}"#,
    );
    let resume = control_op(&ctx, module, Resume::NAME);
    let nested = ctx.op_operands(resume)[0];
    let trunk_ir::ValueDef::BlockArg(block, _) = ctx.value_def(nested) else {
        panic!("the resumed value is the nested arm's argument");
    };
    let resumption = DynResumptionRegions::enclosing(&ctx, resume).expect("a resumption");
    assert_eq!(ctx.region(resumption.arm).blocks[..], [block]);
    let result = validate_local(&ctx, module);
    assert!(result.errors.is_empty(), "{result}");
}

#[test]
fn a_nested_handles_fn_arm_is_a_barrier_to_the_outer_resumption() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %outer = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %nested = tribute_control.handle : core.i32 {
        tribute_control.yield %argument
      } do(%value: core.i32) {
          tribute_control.yield %value
      } fn @State @get(%inner_argument: core.i32) : core.i32 {
          %crossed = tribute_control.resume %inner_argument : core.i32 -> core.i32
          tribute_control.yield %crossed
      }
      tribute_control.yield %nested
  }
}"#,
    );
    let resume = control_op(&ctx, module, Resume::NAME);
    assert_eq!(DynResumptionRegions::enclosing(&ctx, resume), None);
    let local = validate_local(&ctx, module);
    assert_op_diagnostics(&local, resume, &["must be inside a resumptive op arm"]);
}

#[test]
fn a_carrier_lambda_used_in_another_handlers_arm_is_rejected() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %outer = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %continuation = tribute_control.lambda() -> core.i32 {
        %resumed = tribute_control.resume %argument : core.i32 -> core.i32
        tribute_control.return %resumed
      }
      %nested = tribute_control.handle : core.i32 {
        tribute_control.yield %argument
      } do(%value: core.i32) {
          tribute_control.yield %value
      } op @Log @write(%inner_argument: core.i32) : core.i32 {
          %crossed = tribute_control.call_indirect %continuation() : () -> core.i32
          tribute_control.yield %crossed
      }
      tribute_control.yield %nested
  }
}"#,
    );
    let result = validate_whole_ir(&ctx, module, &[]);
    assert!(
        messages(&result).contains("resumption carrier crosses into a different handler arm"),
        "{result}"
    );
}

#[test]
fn callable_components_reject_physical_callable_types() {
    for physical in [
        "func.func_sig<() -> core.i32>",
        "clif.func_sig<() -> core.i32>",
        "wasm.func_sig<() -> core.i32>",
        "closure.closure<func.func_sig<() -> core.i32>>",
    ] {
        let (ctx, module) = parse_fixture(&format!(
            r#"core.module @test {{
  !physical = {physical}
  !wrapper = core.tuple<!physical>
  !as_input = tribute_control.func_sig<(!wrapper) -> core.i32>
  !as_result = tribute_control.func_sig<(core.i32) -> !wrapper>
}}"#
        ));

        let result = validate_local(&ctx, module);
        let rejected = result
            .errors
            .iter()
            .filter(|error| error.message.contains("a physical callable type"))
            .count();
        assert_eq!(rejected, 2, "{physical}: {result}");
    }
}

#[test]
fn callable_components_accept_source_logical_types() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !S = adt.struct<"S", ()>
  !R = adt.struct<"S">
  !callback = tribute_control.func_sig<(!R) -> tribute_rt.anyref>
  !sig = tribute_control.func_sig<(!callback, core.ptr, core.tuple<!R, core.i32>) -> !R>
}"#,
    );

    let result = validate_local(&ctx, module);
    assert!(result.is_ok(), "{result}");
}

#[test]
fn validator_reports_a_resume_under_a_malformed_binding_without_panicking() {
    let (mut ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%completed: core.i32) {
    tribute_control.yield %completed
  } op @State @get(%value: core.i32) : core.i32 {
    %resumed = tribute_control.resume %value : core.i32 -> core.i32
    tribute_control.yield %resumed
  }
}"#,
    );
    let handle = control_op(&ctx, module, Handle::NAME);
    let resume = control_op(&ctx, module, Resume::NAME);
    ctx.op_attrs_mut(handle)
        .insert("handlers", Attribute::List(Vec::new()));
    assert_eq!(DynResumptionRegions::enclosing(&ctx, resume), None);
    let local = validate_local(&ctx, module);
    assert_op_diagnostics(&local, resume, &["must be inside a resumptive op arm"]);
    let _ = validate_whole_ir(&ctx, module, &[]);
}

#[test]
fn whole_ir_rejects_branch_after_transitive_lambda_transfer() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %handled = tribute_control.handle : core.i32 {
    %body = arith.constant 0 : core.i32
    tribute_control.yield %body
  } do(%value: core.i32) {
      tribute_control.yield %value
  } op @State @get(%argument: core.i32) : core.i32 {
      %inner = tribute_control.lambda() -> core.i32 {
        %resumed = tribute_control.resume %argument : core.i32 -> core.i32
        tribute_control.return %resumed
      }
      %wrapper = tribute_control.lambda() -> core.i32 {
        %called = tribute_control.call_indirect %inner() : () -> core.i32
        tribute_control.return %called
      }
      %first =tribute_control.call_indirect %wrapper() : () -> core.i32
      %second = tribute_control.call_indirect %wrapper() : () -> core.i32
      tribute_control.yield %first
  }
}"#,
    );
    let result = validate_whole_ir(&ctx, module, &[]);
    assert!(
        messages(&result).contains("multiple static terminal uses"),
        "{result}"
    );
}

#[test]
fn a_trap_ends_a_callable_body_or_an_arm_in_any_position() {
    let validate_body = |body: &str| {
        let (ctx, module) = parse_fixture(&format!(
            r#"core.module @test {{
  tribute_control.func @g(%n: core.i32, %flag: core.i1) -> core.i32 {{
{body}
  }}
}}"#
        ));
        messages(&validate_local(&ctx, module))
    };

    assert_eq!(validate_body("    tribute_control.trap out_of_range"), "");
    // The arm's operation need not be in tail position.
    assert_eq!(
        validate_body(
            r#"    %value = scf.if %flag -> (core.i32) {
      tribute_control.trap missing_ability
    } else {
      scf.yield %n
    }
    %next = arith.addi %value, %n : core.i32
    tribute_control.return %next"#,
        ),
        ""
    );
    assert_eq!(
        validate_body(
            r#"    %value = scf.index_switch %n : (core.i32) -> core.i32
    case 0 {
      tribute_control.trap out_of_range
    }
    default {
      scf.yield %n
    }
    tribute_control.return %value"#,
        ),
        ""
    );

    let not_last = validate_body(
        r#"    tribute_control.trap out_of_range
    tribute_control.return %n"#,
    );
    assert!(
        not_last.contains("Terminator: must terminate its block"),
        "{not_last}"
    );

    let in_handle = validate_body(
        r#"    %handled = tribute_control.handle : core.i32 {
      tribute_control.trap out_of_range
    } do(%value: core.i32) {
        tribute_control.yield %value
    }
    tribute_control.return %handled"#,
    );
    assert!(
        in_handle
            .contains("must end a callable body or an arm of an operation that selects one region"),
        "{in_handle}"
    );
}

#[test]
fn a_trap_cause_is_one_of_its_keywords() {
    let mut ctx = IrContext::new();
    let error = trunk_ir::parser::parse_module(
        &mut ctx,
        r#"core.module @test {
  tribute_control.func @g() -> core.i32 {
    tribute_control.trap elsewhere
  }
}"#,
    );
    assert!(error.is_err());
}

#[test]
fn tail_call_arms_must_belong_to_a_one_result_if_or_switch_in_tail_position() {
    let validate_body = |body: &str| {
        let (ctx, module) = parse_fixture(&format!(
            r#"core.module @test {{
  tribute_control.func @f(%n: core.i32) -> core.i32 {{
    tribute_control.return %n
  }}
  tribute_control.func @g(%n: core.i32, %flag: core.i1) -> core.i32 {{
{body}
  }}
}}"#
        ));
        messages(&validate_local(&ctx, module))
    };

    let tail_if = validate_body(
        r#"    %value = scf.if %flag -> (core.i32) {
      tribute_control.tail_call @f(%n) : (core.i32) -> ()
    } else {
      scf.yield %n
    }
    tribute_control.return %value"#,
    );
    assert!(!tail_if.contains("tail position"), "{tail_if}");

    let unused_if = validate_body(
        r#"    %value = scf.if %flag -> (core.i32) {
      tribute_control.tail_call @f(%n) : (core.i32) -> ()
    } else {
      scf.yield %n
    }
    tribute_control.return %n"#,
    );
    assert!(unused_if.contains("tail position"), "{unused_if}");

    let resultless_if = validate_body(
        r#"    scf.if %flag {
      tribute_control.tail_call @f(%n) : (core.i32) -> ()
    } else {
      scf.yield
    }
    tribute_control.return %n"#,
    );
    assert!(resultless_if.contains("tail position"), "{resultless_if}");

    let tail_switch = validate_body(
        r#"    %value = scf.index_switch %n : (core.i32) -> core.i32
    case 0 {
      tribute_control.tail_call @f(%n) : (core.i32) -> ()
    }
    default {
      scf.yield %n
    }
    tribute_control.return %value"#,
    );
    assert!(!tail_switch.contains("tail position"), "{tail_switch}");

    let resultless_switch = validate_body(
        r#"    scf.index_switch %n : (core.i32) -> ()
    case 0 {
      tribute_control.tail_call @f(%n) : (core.i32) -> ()
    }
    default {
      scf.yield
    }
    tribute_control.return %n"#,
    );
    assert!(
        resultless_switch.contains("tail position"),
        "{resultless_switch}"
    );

    let loop_arm = validate_body(
        r#"    %value = scf.loop(%n) -> (core.i32) {
    ^bb0(%i: core.i32):
      tribute_control.tail_call @f(%i) : (core.i32) -> ()
    }
    tribute_control.return %value"#,
    );
    assert!(loop_arm.contains("tail position"), "{loop_arm}");
}

/// A handle in tail position makes its completion and `op` arms tail
/// positions; its body, its `fn` arms, and the arms of a handle whose result
/// does not flow straight into the callable's `return` are not.
#[test]
fn tail_calls_end_the_completion_and_op_arms_of_a_tail_handle() {
    let validate = |completion: &str, op_arm: &str, after: &str| {
        let (ctx, module) = parse_fixture(&format!(
            r#"core.module @test {{
  ability.decl @Ctl {{
    ability.operation {{kind = "op", op_name = "ctl", param_types = [], result_type = core.i32}}
    ability.operation {{kind = "fn", op_name = "peek", param_types = [], result_type = core.i32}}
  }}
  tribute_control.func @f(%n: core.i32) -> core.i32 {{
    tribute_control.return %n
  }}
  tribute_control.func @g(%n: core.i32) -> core.i32 {{
    %r = tribute_control.handle : core.i32 {{
      %c = tribute_control.perform op @Ctl @ctl() : () -> core.i32
      tribute_control.yield %c
    }} do(%v: core.i32) {{
        {completion}
    }} op @Ctl @ctl() : core.i32 {{
        {op_arm}
    }} fn @Ctl @peek() : core.i32 {{
        tribute_control.yield %n
    }}
{after}
  }}
}}"#
        ));
        messages(&validate_local(&ctx, module))
    };
    let tail = "tribute_control.tail_call @f(%n) : (core.i32) -> ()";
    let yield_n = "tribute_control.yield %n";
    let ret = "    tribute_control.return %r";
    assert_eq!(validate(tail, tail, ret), "");
    let not_tail = validate(
        tail,
        yield_n,
        "    %s = arith.addi %r, %n : core.i32\n    tribute_control.return %s",
    );
    assert!(not_tail.contains("tail position"), "{not_tail}");
    let cast = validate(
        yield_n,
        tail,
        "    %s = core.unrealized_conversion_cast %r : core.i32 to core.i32\n    tribute_control.return %s",
    );
    assert!(cast.contains("tail position"), "{cast}");

    let in_body_or_fn_arm = |body: &str, fn_arm: &str| {
        let (ctx, module) = parse_fixture(&format!(
            r#"core.module @test {{
  ability.decl @Ctl {{
    ability.operation {{kind = "fn", op_name = "peek", param_types = [], result_type = core.i32}}
  }}
  tribute_control.func @f(%n: core.i32) -> core.i32 {{
    tribute_control.return %n
  }}
  tribute_control.func @g(%n: core.i32) -> core.i32 {{
    %r = tribute_control.handle : core.i32 {{
      {body}
    }} do(%v: core.i32) {{
        tribute_control.yield %v
    }} fn @Ctl @peek() : core.i32 {{
        {fn_arm}
    }}
    tribute_control.return %r
  }}
}}"#
        ));
        messages(&validate_local(&ctx, module))
    };
    let handle_arm = "must not be inside a tribute_control.handle body or fn arm";
    let body = in_body_or_fn_arm(tail, yield_n);
    assert!(body.contains(handle_arm), "{body}");
    let fn_arm = in_body_or_fn_arm(yield_n, tail);
    assert!(fn_arm.contains(handle_arm), "{fn_arm}");
}

#[test]
fn local_validator_rejects_external_reference_in_isolated_func() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  %external = arith.constant 1 : core.i32
  tribute_control.func @invalid() -> core.i32 {
    tribute_control.return %external
  }
}"#,
    );

    let result = validate_local(&ctx, module);
    let messages = messages(&result);
    assert!(
        messages.contains("IsolatedFromAbove: operand #0 of tribute_control.return uses")
            && messages.contains("defined outside this isolated operation"),
        "{messages}"
    );
}

#[test]
fn a_registered_intrinsic_is_accepted_only_at_its_identity() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  tribute_control.func @"Nat::+"(%left: core.i32, %right: core.i32) -> core.i32
    attributes {abi = "intrinsic", tribute.compiler_intrinsic = "Nat::+"}
}"#,
    );
    let exact =
        CompilerIntrinsicDeclaration::new(SymbolPath::new(["Nat::+"]), Symbol::new("Nat::+"));
    assert!(
        validate(
            &ctx,
            module,
            std::slice::from_ref(&exact),
            &mut Default::default()
        )
        .is_ok()
    );

    let another = CompilerIntrinsicDeclaration::new(exact.symbol, Symbol::new("Int::+"));
    let result = validate(&ctx, module, &[another], &mut Default::default());
    assert!(
        messages(&result).contains("identity does not match"),
        "{result}"
    );

    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(
        messages(&result).contains("unregistered declaration"),
        "{result}"
    );
}

#[test]
fn registered_intrinsic_requires_direct_convention() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  tribute_cps.func @read(%value: core.i32) -> core.i32 convention(cps)
    attributes {tribute.compiler_intrinsic = "read"}
}"#,
    );
    let declaration =
        CompilerIntrinsicDeclaration::new(SymbolPath::new(["read"]), Symbol::new("read"));

    let result = validate(&ctx, module, &[declaration], &mut Default::default());
    assert!(
        messages(&result).contains("must use Direct calling convention"),
        "{result}"
    );
}

#[test]
fn exact_registered_intrinsic_has_indirect_callable_provenance() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !F = tribute_control.func_sig<(core.i32, core.i32) -> core.i32>
  tribute_control.func @"Nat::+"(%left: core.i32, %right: core.i32) -> core.i32
    attributes {abi = "intrinsic", tribute.compiler_intrinsic = "Nat::+"}
  tribute_control.func @caller(%left: core.i32, %right: core.i32) -> core.i32 {
    %callee = tribute_control.func_ref @"Nat::+" : !F
    %result = tribute_control.call_indirect %callee(%left, %right) : (core.i32, core.i32) -> core.i32
    tribute_control.return %result
  }
}"#,
    );
    let declaration =
        CompilerIntrinsicDeclaration::new(SymbolPath::new(["Nat::+"]), Symbol::new("Nat::+"));

    let result = validate(&ctx, module, &[declaration], &mut Default::default());
    assert!(result.is_ok(), "{result}");
}

#[test]
fn intrinsic_registry_order_duplicates_and_defined_claims_fail_closed() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  tribute_control.func @"Int::+"(%left: core.i32, %right: core.i32) -> core.i32
    attributes {abi = "intrinsic", tribute.compiler_intrinsic = "Int::+"}
  tribute_control.func @"Nat::+"(%left: core.i32, %right: core.i32) -> core.i32
    attributes {abi = "intrinsic", tribute.compiler_intrinsic = "Nat::+"} {
    tribute_control.return %left
  }
}"#,
    );
    let declaration = |symbol: Symbol| {
        CompilerIntrinsicDeclaration::new(SymbolPath::new([symbol.clone()]), symbol)
    };
    let nat = declaration(Symbol::new("Nat::+"));
    let int = declaration(Symbol::new("Int::+"));

    let result = validate(
        &ctx,
        module,
        &[nat.clone(), int, nat],
        &mut Default::default(),
    );
    let diagnostics = messages(&result);
    assert!(
        diagnostics.contains("not deterministically ordered"),
        "{result}"
    );
    assert!(
        diagnostics.contains("duplicate compiler intrinsic"),
        "{result}"
    );
    assert!(
        diagnostics.contains("defined Tribute function cannot claim compiler intrinsic"),
        "{result}"
    );
}

#[test]
fn managed_return_contracts_fail_closed() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  tribute_control.func @wrong_return(%integer: core.i32, %flag: core.i1) -> core.i32 {
    tribute_control.return %flag
  }
}"#,
    );

    let result = validate(&ctx, module, &[], &mut Default::default());
    let diagnostics = messages(&result);
    assert!(
        diagnostics.contains("return operand type does not match containing semantic callable"),
        "{result}"
    );
}

#[test]
fn a_nominal_value_of_a_layout_without_a_body_fails_closed() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  tribute_control.func @read(%value: adt.struct<"Missing">) -> adt.struct<"Missing"> {
    tribute_control.return %value
  }
}"#,
    );

    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(
        messages(&result).contains("nominal layout \"Missing\" has no body"),
        "{result}"
    );
}

#[test]
fn managed_defined_boundaries_null_and_compatible_cast_are_valid() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !S = adt.struct<"S", ()>
  !R = adt.struct<"S">
  tribute_control.func @managed(%value: !R) -> !R {
    %null = adt.ref_null : !R
    %cast = adt.ref_cast %null : !R to !R
    tribute_control.return %cast
  }
}"#,
    );

    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(result.is_ok(), "{result}");
}

#[test]
fn managed_bodyless_external_read_line_shape_and_raw_pointer_cast_chain_fail_closed() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !ReadLineResult = adt.enum<"ReadLineResult", [(adt.array<core.i8>), (), (), (core.i32, adt.array<core.i8>)]>
  !ReadLineResultRef = adt.enum<"ReadLineResult">
  tribute_control.func @user_read_line() -> !ReadLineResultRef
    attributes {abi = "intrinsic"}
  tribute_control.func @masquerade(%raw: core.ptr) -> !ReadLineResultRef {
    %middle = core.unrealized_conversion_cast %raw : core.ptr to core.i64
    %managed = core.unrealized_conversion_cast %middle : core.i64 to !ReadLineResultRef
    tribute_control.return %managed
  }
}"#,
    );

    let result = validate(&ctx, module, &[], &mut Default::default());
    let diagnostics = messages(&result);
    assert!(diagnostics.contains("bodyless external"), "{result}");
    assert!(diagnostics.contains("core.ptr cast chain"), "{result}");
}

#[test]
fn managed_nested_aggregate_in_bodyless_c_external_is_a_trusted_user_boundary() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !S = adt.struct<"S", ()>
  !R = adt.struct<"S">
  !Container = adt.struct<"Container", (!R)>
  tribute_control.func @private_helper(%value: !Container) -> core.i32
    attributes {abi = "C"}
}"#,
    );

    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(result.is_ok(), "{result}");
}

#[test]
fn primitive_external_remains_a_conservative_boundary() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  tribute_control.func @primitive(%buffer: core.ptr, %length: core.i32) -> core.ptr
    attributes {abi = "C"}
}"#,
    );

    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(result.is_ok(), "{result}");
}

#[test]
fn ref_cast_rejects_distinct_nominal_managed_references() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !S = adt.struct<"S", ()>
  !T = adt.struct<"T", ()>
  !RS = adt.struct<"S">
  !RT = adt.struct<"T">
  tribute_control.func @incompatible(%value: !RS) -> !RT {
    %cast = adt.ref_cast %value : !RS to !RT
    tribute_control.return %cast
  }
}"#,
    );

    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(
        messages(&result).contains("compatible managed nominal reference types"),
        "{result}"
    );
}

#[test]
fn indirect_call_rejects_typed_callable_cast_without_semantic_provenance() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  tribute_control.func @caller(%raw: core.ptr, %value: core.i32) -> core.i32 {
    %callee = core.unrealized_conversion_cast %raw : core.ptr to tribute_control.func_sig<(core.i32) -> core.i32>
    %result = tribute_control.call_indirect %callee(%value) : (core.i32) -> core.i32
    tribute_control.return %result
  }
}"#,
    );

    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(
        messages(&result).contains("callable provenance"),
        "{result}"
    );
}

#[test]
fn indirect_call_rejects_callable_from_uncontracted_structured_block_argument() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !F = tribute_control.func_sig<(core.i32) -> core.i32>
  tribute_control.func @caller(%condition: core.i1, %value: core.i32) -> core.i32 {
    %result = scf.if %condition -> (core.i32) {
      ^then(%callee: !F):
        %called = tribute_control.call_indirect %callee(%value) : (core.i32) -> core.i32
        scf.yield %called
    } else {
      ^else:
        scf.yield %value
    }
    tribute_control.return %result
  }
}"#,
    );

    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(
        messages(&result).contains("callable provenance"),
        "{result}"
    );
}

#[test]
fn callable_handle_completion_argument_traces_the_body_yield() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !F = tribute_control.func_sig<(core.i32) -> core.i32>
  tribute_control.func @id(%value: core.i32) -> core.i32 {
    tribute_control.return %value
  }
  tribute_control.func @caller(%value: core.i32) -> !F {
    %callback = tribute_control.handle : !F {
      %source = tribute_control.func_ref @id : !F
      tribute_control.yield %source
    } do(%callback: !F) {
        %ignored = tribute_control.call_indirect %callback(%value) : (core.i32) -> core.i32
        tribute_control.yield %callback
    }
    tribute_control.return %callback
  }
}"#,
    );

    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(result.is_ok(), "{result}");
}

#[test]
fn callable_handler_parameter_requires_an_exact_operation_declaration() {
    let (mut ctx, module) = parse_fixture(
        r#"core.module @test {
  !F = tribute_control.func_sig<(core.i32) -> core.i32>
  tribute_control.func @caller(%value: core.i32) -> core.i32 {
    %handled = tribute_control.handle : core.i32 {
      tribute_control.yield %value
    } do(%completed: core.i32) {
        tribute_control.yield %completed
    } fn @Callback @apply(%callback: !F) : core.i32 {
        %called = tribute_control.call_indirect %callback(%value) : (core.i32) -> core.i32
        tribute_control.yield %called
    }
    tribute_control.return %handled
  }
}"#,
    );
    let handle = Handle::from_op(&ctx, control_op(&ctx, module, Handle::NAME)).unwrap();
    let (binding, arm) = handle.handlers(&ctx).zip(handle.arms(&ctx)).next().unwrap();
    let handler_block = ctx.region(arm).blocks[0];
    let callback_type = ctx.value_ty(ctx.block_args(handler_block)[0]);
    let operation_result = binding.operation_result_type;
    let declaration = OperationDeclaration::new(
        binding.ability,
        ctx.intern_str("apply"),
        ctx.intern_str("fn"),
        [callback_type],
        operation_result,
    );

    let result = {
        declare_operations(&mut ctx, module, &[declaration]);
        validate(&ctx, module, &[], &mut Default::default())
    };
    assert!(result.is_ok(), "{result}");
}

fn performed_callable_module(declared_result: &str) -> String {
    format!(
        r#"core.module @test {{
  !F = tribute_control.func_sig<(core.i32) -> core.i32>
  tribute_control.func @run(%value: core.i32) -> core.i32 {{
    %callee = tribute_control.perform fn @Reader @read() : () -> !F
    %result = tribute_control.call_indirect %callee(%value) : (core.i32) -> core.i32
    tribute_control.return %result
  }}
  ability.decl @Reader {{
    ability.operation {{kind = "fn", op_name = "read", param_types = [], result_type = {declared_result}}}
  }}
}}"#
    )
}

#[test]
fn declared_perform_result_has_callable_provenance() {
    let (ctx, module) = parse_fixture(&performed_callable_module("!F"));

    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(result.is_ok(), "{result}");
}

#[test]
fn perform_result_needs_the_declared_callable_type() {
    let (ctx, module) = parse_fixture(&performed_callable_module("core.i32"));

    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(
        messages(&result).contains("callable provenance"),
        "{result}"
    );
}

fn handled_callable_module(body_yield: &str, op_yield: &str) -> String {
    format!(
        r#"core.module @test {{
  !F = tribute_control.func_sig<(core.i32) -> core.i32>
  tribute_control.func @inc(%n: core.i32) -> core.i32 {{
    tribute_control.return %n
  }}
  %f = tribute_control.handle : !F {{
    %next = tribute_control.perform op @Gen @next() : () -> core.i32
    %inc = tribute_control.func_ref @inc : !F
    %cast = core.unrealized_conversion_cast %next : core.i32 to !F
    tribute_control.yield {body_yield}
  }} do(%k: !F) {{
      tribute_control.yield %k
  }} op @Gen @next() : core.i32 {{
      %resumed_value = arith.constant 40 : core.i32
      %g = tribute_control.resume %resumed_value : core.i32 -> !F
      %called = tribute_control.call_indirect %g(%resumed_value) : (core.i32) -> core.i32
      %zero = arith.constant 0 : core.i32
      %bad = core.unrealized_conversion_cast %zero : core.i32 to !F
      tribute_control.yield {op_yield}
  }} fn @Ask @ask() : core.i32 {{
      %answer = arith.constant 2 : core.i32
      tribute_control.yield %answer
  }}
  %one = arith.constant 1 : core.i32
  %result = tribute_control.call_indirect %f(%one) : (core.i32) -> core.i32
  ability.decl @Gen {{
    ability.operation {{kind = "op", op_name = "next", param_types = [], result_type = core.i32}}
  }}
  ability.decl @Ask {{
    ability.operation {{kind = "fn", op_name = "ask", param_types = [], result_type = core.i32}}
  }}
}}"#
    )
}

#[test]
fn handle_and_resume_results_have_callable_provenance() {
    let (ctx, module) = parse_fixture(&handled_callable_module("%inc", "%g"));

    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(result.is_ok(), "{result}");
}

#[test]
fn handle_result_needs_every_yield_to_have_callable_provenance() {
    let (ctx, module) = parse_fixture(&handled_callable_module("%inc", "%bad"));

    let result = validate(&ctx, module, &[], &mut Default::default());
    // Only the handle result loses its provenance; the resume returns the
    // body's yield.
    assert_eq!(
        messages(&result).matches("callable provenance").count(),
        1,
        "{result}"
    );
}

#[test]
fn resume_result_follows_the_body_yield() {
    let (ctx, module) = parse_fixture(&handled_callable_module("%cast", "%g"));

    let result = validate(&ctx, module, &[], &mut Default::default());
    // The resumed `%g` and the handle result, through the completion
    // argument and the arm's yield of `%g`.
    assert_eq!(
        messages(&result).matches("callable provenance").count(),
        2,
        "{result}"
    );
}

#[test]
fn resume_result_needs_an_enclosing_resumptive_arm() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !F = tribute_control.func_sig<(core.i32) -> core.i32>
  tribute_control.func @caller(%value: core.i32) -> core.i32 {
    %from_func = tribute_control.resume %value : core.i32 -> !F
    %first = tribute_control.call_indirect %from_func(%value) : (core.i32) -> core.i32
    %from_lambda = tribute_control.lambda() -> core.i32 {
      %again = tribute_control.resume %first : core.i32 -> !F
      %called = tribute_control.call_indirect %again(%first) : (core.i32) -> core.i32
      tribute_control.return %called
    }
    tribute_control.return %first
  }
}"#,
    );

    let result = validate(&ctx, module, &[], &mut Default::default());
    assert_eq!(
        messages(&result).matches("callable provenance").count(),
        2,
        "{result}"
    );
}

#[test]
fn lambda_parameters_indirect_results_and_list_heads_have_callable_provenance() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !F = tribute_control.func_sig<(core.i32) -> core.i32>
  !G = tribute_control.func_sig<(!F, core.i32) -> core.i32>
  !H = tribute_control.func_sig<(core.i32) -> !F>
  tribute_control.func @caller(%list: core.ptr, %make: !H, %value: core.i32) -> core.i32 {
    %apply = tribute_control.lambda(%callback: !F, %argument: core.i32) -> core.i32 {
      %applied = tribute_control.call_indirect %callback(%argument) : (core.i32) -> core.i32
      tribute_control.return %applied
    }
    %made = tribute_control.call_indirect %make(%value) : (core.i32) -> !F
    %first = tribute_control.call_indirect %made(%value) : (core.i32) -> core.i32
    %head = list.head %list {element_type = !F} : !F
    %second = tribute_control.call_indirect %head(%first) : (core.i32) -> core.i32
    %third = tribute_control.call_indirect %apply(%head, %second) : (!F, core.i32) -> core.i32
    tribute_control.return %third
  }
}"#,
    );

    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(result.is_ok(), "{result}");
}

#[test]
fn indirect_calls_sharing_a_callee_chain_evaluate_each_value_once() {
    const CHAIN: usize = 8;
    const CALLS: usize = 5;
    let mut text = String::from("core.module @test {\n");
    text.push_str("  !F0 = tribute_control.func_sig<(core.i32) -> core.i32>\n");
    for depth in 1..=CHAIN {
        text.push_str(&format!(
            "  !F{depth} = tribute_control.func_sig<(core.i32) -> !F{}>\n",
            depth - 1
        ));
    }
    text.push_str(&format!(
        "  tribute_control.func @caller(%v{CHAIN}: !F{CHAIN}, %x: core.i32) -> core.i32 {{\n"
    ));
    for depth in (0..CHAIN).rev() {
        text.push_str(&format!(
            "    %v{depth} = tribute_control.call_indirect %v{}(%x) : (core.i32) -> !F{depth}\n",
            depth + 1
        ));
    }
    for call in 0..CALLS {
        text.push_str(&format!(
            "    %r{call} = tribute_control.call_indirect %v0(%x) : (core.i32) -> core.i32\n"
        ));
    }
    text.push_str("    tribute_control.return %r0\n  }\n}");
    let (ctx, module) = parse_fixture(&text);
    let body = module.body(&ctx).unwrap();
    let functions = SymbolTable::collect(&ctx, module);
    let (registered, declarations, layouts) =
        (HashMap::default(), HashMap::default(), HashMap::default());
    let mut query = CallableQuery::new(&functions, &registered, &declarations, &layouts);

    let callees = indirect_callees(&ctx, body);
    for &callee in &callees {
        query.accepts(&ctx, callee);
    }
    query.resolve(&ctx);

    assert_eq!(callees.len(), CHAIN + CALLS);
    assert!(callees.iter().all(|&callee| query.is_origin(callee)));
    assert_eq!(query.evaluations, CHAIN + 1);
}

#[test]
fn a_withdrawn_origin_withdraws_the_values_that_depend_on_it() {
    let (ctx, module) = parse_fixture(&handled_callable_module("%cast", "%g"));
    let body = module.body(&ctx).unwrap();
    let functions = SymbolTable::collect(&ctx, module);
    let declarations = declared_operations(&ctx, module, &mut Vec::new());
    let declarations = declaration_map(&ctx, &declarations, &mut Vec::new());
    let (registered, layouts) = (HashMap::default(), HashMap::default());
    let mut query = CallableQuery::new(&functions, &registered, &declarations, &layouts);

    let callees = indirect_callees(&ctx, body);
    for &callee in &callees {
        query.accepts(&ctx, callee);
    }
    query.resolve(&ctx);

    assert!(callees.iter().all(|&callee| !query.is_origin(callee)));
}

#[test]
fn a_value_withdrawn_twice_is_not_evaluated_again() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !F = tribute_control.func_sig<(core.i32) -> core.i32>
  %f = tribute_control.handle : !F {
    %body = tribute_control.perform op @Gen @next() : () -> core.i32
    tribute_control.yield %body
  } do(%k: core.i32) {
      %done = core.unrealized_conversion_cast %k : core.i32 to !F
      tribute_control.yield %done
  } op @Gen @next() : core.i32 {
      %zero = arith.constant 0 : core.i32
      %bad = core.unrealized_conversion_cast %zero : core.i32 to !F
      tribute_control.yield %bad
  }
  %one = arith.constant 1 : core.i32
  %result = tribute_control.call_indirect %f(%one) : (core.i32) -> core.i32
  ability.decl @Gen {
    ability.operation {kind = "op", op_name = "next", param_types = [], result_type = core.i32}
  }
}"#,
    );
    let body = module.body(&ctx).unwrap();
    let functions = SymbolTable::collect(&ctx, module);
    let declarations = declared_operations(&ctx, module, &mut Vec::new());
    let declarations = declaration_map(&ctx, &declarations, &mut Vec::new());
    let (registered, layouts) = (HashMap::default(), HashMap::default());
    let mut query = CallableQuery::new(&functions, &registered, &declarations, &layouts);

    let callees = indirect_callees(&ctx, body);
    assert_eq!(callees.len(), 1);
    let callee = callees[0];
    query.accepts(&ctx, callee);
    query.resolve(&ctx);

    // The handle result, both yields, then the handle result once more:
    // the second withdrawal finds it already withdrawn.
    assert!(!query.is_origin(callee));
    assert_eq!(query.evaluations, 4);
}

#[test]
fn exact_adt_callable_projections_have_semantic_provenance() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !F = tribute_control.func_sig<(core.i32) -> core.i32>
  !Tuple = adt.struct<"Tuple", (!F)>
  !TupleRef = adt.struct<"Tuple">
  !Choice = adt.enum<"Choice", [(!F)]>
  !ChoiceRef = adt.enum<"Choice">
  tribute_control.func @caller(%tuple: !TupleRef, %choice: !ChoiceRef, %value: core.i32) -> core.i32 {
    %tuple_callee = adt.struct_get %tuple {type = !Tuple, field = 0} : !F
    %tuple_result = tribute_control.call_indirect %tuple_callee(%value) : (core.i32) -> core.i32
    %choice_callee = adt.variant_get %choice {type = !Choice, tag = 0, field = 0} : !F
    %choice_result = tribute_control.call_indirect %choice_callee(%tuple_result) : (core.i32) -> core.i32
    tribute_control.return %choice_result
  }
}"#,
    );

    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(result.is_ok(), "{result}");
}

#[test]
fn adt_callable_projections_take_the_sources_row_arguments() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !F = tribute_control.func_sig<(core.i32) -> core.i32>
  !Tuple = adt.struct<"Tuple"['a0], (tribute_control.func_sig<(core.i32) -> core.i32 row(| 'a0)>)>
  !TupleRef = adt.struct<"Tuple"[row()]>
  !Choice = adt.enum<"Choice"['a0], [(tribute_control.func_sig<(core.i32) -> core.i32 row(| 'a0)>)]>
  !ChoiceRef = adt.enum<"Choice"[row()]>
  tribute_control.func @caller(%tuple: !TupleRef, %choice: !ChoiceRef, %value: core.i32) -> core.i32 {
    %tuple_callee = adt.struct_get %tuple {type = !Tuple, field = 0} : !F
    %tuple_result = tribute_control.call_indirect %tuple_callee(%value) : (core.i32) -> core.i32
    %choice_callee = adt.variant_get %choice {type = !Choice, tag = 0, field = 0} : !F
    %choice_result = tribute_control.call_indirect %choice_callee(%tuple_result) : (core.i32) -> core.i32
    tribute_control.return %choice_result
  }
}"#,
    );

    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(result.is_ok(), "{result}");
}

#[test]
fn adt_callable_projection_requires_matching_declared_field_type() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !F = tribute_control.func_sig<(core.i32) -> core.i32>
  !Tuple = adt.struct<"Tuple", (core.i32)>
  !TupleRef = adt.struct<"Tuple">
  !Choice = adt.enum<"Choice", [(core.i32)]>
  !ChoiceRef = adt.enum<"Choice">
  tribute_control.func @caller(%tuple: !TupleRef, %choice: !ChoiceRef, %value: core.i32) -> core.i32 {
    %tuple_callee = adt.struct_get %tuple {type = !Tuple, field = 0} : !F
    %tuple_result = tribute_control.call_indirect %tuple_callee(%value) : (core.i32) -> core.i32
    %choice_callee = adt.variant_get %choice {type = !Choice, tag = 0, field = 0} : !F
    %choice_result = tribute_control.call_indirect %choice_callee(%tuple_result) : (core.i32) -> core.i32
    tribute_control.return %choice_result
  }
}"#,
    );

    let result = validate(&ctx, module, &[], &mut Default::default());
    assert_eq!(
        messages(&result).matches("callable provenance").count(),
        2,
        "{result}"
    );
}

#[test]
fn another_layout_rejects_callable_projection_spoofing() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !F = tribute_control.func_sig<(core.i32) -> core.i32>
  !Canonical = adt.struct<"Tuple", (core.i32)>
  !Spoofed = adt.struct<"Tuple", (!F), {k = 1}>
  !TupleRef = adt.struct<"Tuple">
  tribute_control.func @caller(%tuple: !TupleRef, %value: core.i32) -> core.i32 {
    %canonical = adt.struct_new(%value) : (core.i32) -> !TupleRef
    %callee = adt.struct_get %tuple {type = !Spoofed, field = 0} : !F
    %result = tribute_control.call_indirect %callee(%value) : (core.i32) -> core.i32
    tribute_control.return %result
  }
}"#,
    );

    let result = validate(&ctx, module, &[], &mut Default::default());
    let diagnostics = messages(&result);
    assert!(diagnostics.contains("callable provenance"), "{result}");
}

#[test]
fn unreachable_nominal_layout_collision_does_not_affect_validation() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !UnusedStruct = adt.struct<"Unused", (core.i32)>
  !UnusedEnum = adt.enum<"Unused", [(core.i32)]>
  tribute_control.func @caller(%value: core.i32) -> core.i32 {
    tribute_control.return %value
  }
}"#,
    );

    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(result.is_ok(), "{result}");
}

#[test]
fn indirect_call_rejects_callable_from_unclassified_external() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !F = tribute_control.func_sig<(core.i32) -> core.i32>
  tribute_control.func @factory() -> !F attributes {abi = "C"}
  tribute_control.func @caller(%value: core.i32) -> core.i32 {
    %callee = tribute_control.call @factory() : () -> !F
    %result = tribute_control.call_indirect %callee(%value) : (core.i32) -> core.i32
    tribute_control.return %result
  }
}"#,
    );

    let result = validate(&ctx, module, &[], &mut Default::default());
    assert!(
        messages(&result).contains("callable provenance"),
        "{result}"
    );
}

#[test]
fn only_func_is_isolated_and_only_safe_value_ops_are_pure() {
    let fixture = valid_fixture();
    let ctx = &fixture.ctx;
    let body = fixture.module.body(ctx).expect("module body");
    let mut func = None;
    let mut lambda = None;
    let mut func_ref = None;
    let mut call = None;
    walk_region_ops(ctx, body, &mut |op| {
        func = func.or_else(|| Func::matches(ctx, op).then_some(op));
        lambda = lambda.or_else(|| Lambda::matches(ctx, op).then_some(op));
        func_ref = func_ref.or_else(|| FuncRef::matches(ctx, op).then_some(op));
        call = call.or_else(|| Call::matches(ctx, op).then_some(op));
    });
    let func = func.expect("func");
    assert!(IsolatedFromAbove::is_set(ctx, func));
    if let Some(lambda) = lambda {
        assert!(!IsolatedFromAbove::is_set(ctx, lambda));
    }
    assert!(Pure::is_set(ctx, func_ref.expect("func_ref")));
    assert!(!Pure::is_set(ctx, call.expect("call")));
}

#[test]
fn nested_self_calls_are_recognized_in_their_module() {
    let (ctx, module) = parse_fixture(
        r#"core.module @outer {
  core.module @inner {
    tribute_control.func @loop(%value: core.i32) -> core.i32 {
      %again = tribute_control.call @loop(%value) : (core.i32) -> core.i32
      tribute_control.return %again
    }
  }
}"#,
    );
    let mut calls = Vec::new();
    let _ = walk_op::<()>(&ctx, module.op(), &mut |op| {
        if Call::matches(&ctx, op) {
            calls.push(op);
        }
        ControlFlow::Continue(WalkAction::Advance)
    });
    assert_eq!(calls.len(), 1);
    assert!(direct_call_reenters_enclosing_func(&ctx, calls[0]));
}

/// `VALID_CONTROL_MODULE` with evidence selections on its call, indirect
/// call, handle, and resume.
fn evidence_plan_module(call: &str, handle: &str) -> String {
    VALID_CONTROL_MODULE
        .replace(
            "tribute_control.call @id(%value)",
            &format!("tribute_control.call @id(%value) attributes {{evidence_plan = {call}}}"),
        )
        .replace(
            "(%function, %value) : core.i32",
            "(%function, %value) {evidence_plan = [{dup = @State}]} : core.i32",
        )
        .replace(
            "%handled = tribute_control.handle : core.i32 {",
            &format!(
                "%handled = tribute_control.handle attributes {{evidence_plan = {handle}}} : core.i32 {{"
            ),
        )
        .replace(
            "tribute_control.resume %argument : core.i32 -> core.i32",
            "tribute_control.resume %argument {evidence_plan = [{mask = @Log}]} : core.i32 -> core.i32",
        )
}

#[test]
fn evidence_plans_validate_and_round_trip() {
    let (ctx, module) = parse_fixture(&evidence_plan_module(
        "[{mask = @State}, {dup = @Log}]",
        "[{mask = @State}]",
    ));
    let result = validate_local(&ctx, module);
    assert!(result.is_ok(), "{result}");

    let call = Call::from_op(&ctx, control_op(&ctx, module, Call::NAME)).unwrap();
    match call.evidence_plan(&ctx).unwrap().next() {
        Some(EvidenceStep::Mask(state)) => assert_eq!(state, SymbolPath::new(["State"])),
        other => panic!("expected a leading mask, found {other:?}"),
    }
    let steps: Vec<_> = call.evidence_plan(&ctx).unwrap().collect();
    assert!(matches!(
        steps[..],
        [EvidenceStep::Mask(_), EvidenceStep::Dup(_)]
    ));

    let printed = assert_round_trip(&ctx, module);
    assert!(
        printed.contains("evidence_plan = [{mask = @State}, {dup = @Log}]"),
        "{printed}"
    );
}

#[test]
fn a_resume_with_a_function_typed_operand_round_trips() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  !F = tribute_control.func_sig<(core.i32) -> core.i32>
  tribute_control.func @inc(%n: core.i32) -> core.i32 {
    tribute_control.return %n
  }
  %f = tribute_control.handle : !F {
    %body = tribute_control.perform op @Gen @next() : () -> !F
    tribute_control.yield %body
  } do(%k: !F) {
      tribute_control.yield %k
  } op @Gen @next() : !F {
      %inc = tribute_control.func_ref @inc : !F
      %g = tribute_control.resume %inc : !F -> !F
      tribute_control.yield %g
  }
}"#,
    );
    let result = validate_local(&ctx, module);
    assert!(result.is_ok(), "{result}");

    let printed = assert_round_trip(&ctx, module);
    assert!(printed.contains(" = tribute_control.resume %"), "{printed}");
    assert!(printed.contains(" : !F -> !F\n"), "{printed}");
}

#[test]
fn evidence_plans_with_row_tails_validate_and_round_trip() {
    let plan = "[{select = 1}, {push = @State}, {dup = @State}, \
                    {tails = [[], [{select = 0}, {mask = @Log}]]}]";
    let (ctx, module) = parse_fixture(&evidence_plan_module(plan, "[{mask = @State}]"));
    let result = validate_local(&ctx, module);
    assert!(result.errors.is_empty(), "{result}");
    let call = Call::from_op(&ctx, control_op(&ctx, module, Call::NAME)).unwrap();
    let steps: Vec<_> = call.evidence_plan(&ctx).unwrap().collect();
    let [
        EvidenceStep::Select(1),
        EvidenceStep::Push(_),
        EvidenceStep::Dup(_),
        EvidenceStep::Tails(tails),
    ] = steps.as_slice()
    else {
        panic!("unexpected plan: {steps:?}");
    };
    assert!(tails[0].is_empty());
    assert!(matches!(
        tails[1].as_slice(),
        [EvidenceStep::Select(0), EvidenceStep::Mask(_)]
    ));
    let printed = module.op().display(&ctx).to_string();
    assert!(
        printed.contains("{tails = [[], [{select = 0}, {mask = @Log}]]}"),
        "{printed}"
    );
}

#[test]
fn evidence_plans_with_fresh_tails_validate_and_round_trip() {
    let plan = "[{tails = [[{fresh = unit}, {push = @State}], [{fresh = unit}]]}]";
    let (ctx, module) = parse_fixture(&evidence_plan_module(plan, "[{mask = @State}]"));
    let result = validate_local(&ctx, module);
    assert!(result.errors.is_empty(), "{result}");
    let call = Call::from_op(&ctx, control_op(&ctx, module, Call::NAME)).unwrap();
    let steps: Vec<_> = call.evidence_plan(&ctx).unwrap().collect();
    let [EvidenceStep::Tails(tails)] = steps.as_slice() else {
        panic!("unexpected plan: {steps:?}");
    };
    assert!(matches!(
        tails[0].as_slice(),
        [EvidenceStep::Fresh, EvidenceStep::Push(_)]
    ));
    assert_eq!(tails[1], [EvidenceStep::Fresh]);
    let printed = module.op().display(&ctx).to_string();
    assert!(printed.contains(plan), "{printed}");
}

#[test]
fn evidence_plan_verifier_rejects_malformed_selections() {
    for (call, handle, expected) in [
        ("[]", "[{mask = @State}]", "evidence_plan must not be empty"),
        (
            "[{mask = @State}, {dup = @State}]",
            "[{mask = @State}]",
            "names ability instance",
        ),
        (
            "[{keep = @State}]",
            "[{mask = @State}]",
            "must be mask, dup, select, fresh, push, or tails, found keep",
        ),
        (
            "[{mask = @State}, {fresh = unit}]",
            "[{mask = @State}]",
            "fresh must be the first step",
        ),
        ("[{fresh = 0}]", "[{mask = @State}]", "fresh takes no value"),
        (
            "[{mask = @State}, {select = 0}]",
            "[{mask = @State}]",
            "select must be the first step",
        ),
        (
            "[{select = @State}]",
            "[{mask = @State}]",
            "select must be a row tail index",
        ),
        (
            "[{push = @State}]",
            "[{mask = @State}]",
            "push requires a selected row tail",
        ),
        (
            "[{tails = [[], []]}, {mask = @State}]",
            "[{mask = @State}]",
            "tails must be the last step",
        ),
        (
            "[{tails = [[{tails = [[]]}]]}]",
            "[{mask = @State}]",
            "a row tail may not attach tails",
        ),
        (
            "[{tails = [{mask = @State}]}]",
            "[{mask = @State}]",
            "tails must be a list of plans",
        ),
        (
            "[{outer = @State}]",
            "[{mask = @State}]",
            "must be mask, dup, select, fresh, push, or tails, found outer",
        ),
        (
            "[{mask = core.i32}]",
            "[{mask = @State}]",
            "evidence_plan mask must name an ability instance",
        ),
        (
            "[{mask = @State, dup = @Log}]",
            "[{mask = @State}]",
            "must have exactly one entry, found 2",
        ),
        (
            "[{mask = @State}]",
            "[{dup = @State}]",
            "a handle's evidence_plan may only mask",
        ),
    ] {
        let (ctx, module) = parse_fixture(&evidence_plan_module(call, handle));
        let result = validate_local(&ctx, module);
        let op = if handle.contains("dup") {
            control_op(&ctx, module, Handle::NAME)
        } else {
            control_op(&ctx, module, Call::NAME)
        };
        assert_op_diagnostics(&result, op, &[expected]);
        assert_eq!(result.errors.len(), 1, "{call} {handle}: {result}");
    }
}

#[test]
fn source_tail_calls_reject_an_evidence_plan() {
    let (ctx, module) = parse_fixture(
        r#"core.module @test {
  tribute_control.func @f(%n: core.i32) -> core.i32 {
    tribute_control.return %n
  }
  tribute_control.func @g(%n: core.i32) -> core.i32 {
    tribute_control.tail_call @f(%n) attributes {evidence_plan = [{mask = @State}]} : (core.i32) -> ()
  }
}"#,
    );
    let result = validate_local(&ctx, module);
    assert_eq!(result.errors.len(), 1, "{result}");
    assert!(
        result
            .to_string()
            .contains("has unsupported attribute 'evidence_plan'"),
        "{result}"
    );
}

#[test]
fn evidence_plan_elements_must_be_type_dictionaries() {
    let (ctx, module) = parse_fixture(&evidence_plan_module("[1]", "[{mask = @State}]"));
    let result = validate_local(&ctx, module);
    assert_eq!(result.errors.len(), 1, "{result}");
    assert_eq!(
        result.errors[0].op,
        Some(control_op(&ctx, module, Call::NAME))
    );
}
