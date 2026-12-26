//! Verification of the abstract continuation frame operations.

use rustc_hash::FxHashSet as HashSet;
use trunk_ir::IrContext;
use trunk_ir::dialect::core::Never;
use trunk_ir::dialect::func;
use trunk_ir::ops::DialectType;
use trunk_ir::refs::{TypeRef, ValueRef};

use super::{Frame, Handle, SelectedFrame, SuffixFrame, is_evidence_shaped};
use crate::dialect::tribute_control::{
    EvidencePlanSite, HandlerBinding, OperationKind, verify_evidence_plan,
};

fn is_never(ctx: &IrContext, ty: TypeRef) -> bool {
    Never::from_type_ref(ctx, ty).is_some()
}

/// The function signature of a closure type.
fn closure_signature(ctx: &IrContext, ty: TypeRef) -> Option<func::FuncSig> {
    let data = ctx.get_type(ty);
    if !data.name.is(ctx, "closure.closure") {
        return None;
    }
    let [function] = data.params.as_array()?;
    func::FuncSig::from_type_ref(ctx, *function)
}

/// A `closure.closure` that returns `core.never`: a continuation,
/// completion, or `op` handler arm, entered through `Cps`.
///
/// Provides the `Inputs` and `Results` lists of its function type.
pub struct CpsClosure;

impl trunk_ir::type_constraint::TypeConstraint for CpsClosure {
    const DESC: &'static trunk_ir::type_constraint::ConstraintDesc = {
        use trunk_ir::type_constraint::{
            ConstraintDesc, Projected, ProjectionDesc, ProjectionKind,
        };
        &ConstraintDesc {
            name: "CpsClosure",
            exact: false,
            projections: &[
                ProjectionDesc {
                    name: "Inputs",
                    kind: ProjectionKind::List,
                },
                ProjectionDesc {
                    name: "Results",
                    kind: ProjectionKind::List,
                },
            ],
            matches: is_cps_closure,
            project: |ctx, ty, index| {
                if !is_cps_closure(ctx, ty) {
                    return None;
                }
                let signature = closure_signature(ctx, ty)?;
                match index {
                    0 => Some(Projected::List(signature.inputs(ctx))),
                    1 => Some(Projected::List(signature.results(ctx))),
                    _ => None,
                }
            },
            fixed: None,
        }
    };
}

/// Any type but `core.never`: the value a resumption receives.
pub struct NotNever;

impl trunk_ir::type_constraint::TypeConstraint for NotNever {
    const DESC: &'static trunk_ir::type_constraint::ConstraintDesc =
        &trunk_ir::type_constraint::ConstraintDesc {
            name: "NotNever",
            exact: false,
            projections: &[],
            matches: |ctx, ty| !is_never(ctx, ty),
            project: |_, _, _| None,
            fixed: None,
        };
}

fn is_cps_closure(ctx: &IrContext, ty: TypeRef) -> bool {
    closure_signature(ctx, ty).is_some_and(
        |signature| matches!(signature.results(ctx), [result] if is_never(ctx, *result)),
    )
}

/// Check that `value` is a `Cps` closure `(Evidence, frame, rest...) -> core.never`
/// and return the inputs after the frame.
fn cps_closure_rest<'a>(
    ctx: &'a IrContext,
    value: ValueRef,
    frame: TypeRef,
    role: &str,
) -> Result<&'a [TypeRef], String> {
    let Some(signature) = closure_signature(ctx, ctx.value_ty(value)) else {
        return Err(format!("{role} must be a closure"));
    };
    let results = signature.results(ctx);
    if !matches!(results, [result] if is_never(ctx, *result)) {
        return Err(format!("{role} must return core.never"));
    }
    match signature.inputs(ctx) {
        [evidence, input_frame, rest @ ..]
            if is_evidence_shaped(ctx, *evidence) && *input_frame == frame =>
        {
            Ok(rest)
        }
        _ => Err(format!(
            "{role} must take the evidence and the frame of the answer first"
        )),
    }
}

/// The answer type of an `ability.frame`.
fn frame_result(ctx: &IrContext, ty: TypeRef) -> Option<TypeRef> {
    Frame::from_type_ref(ctx, ty).map(|frame| frame.result(ctx))
}

impl trunk_ir::ops::Verify for SuffixFrame {
    fn verify(&self, ctx: &IrContext) -> Result<(), trunk_ir::ops::VerificationError> {
        Ok(verify_evidence_plan(
            ctx,
            self.op_ref(),
            EvidencePlanSite::Source,
        )?)
    }
}

impl trunk_ir::ops::Verify for SelectedFrame {
    fn verify(&self, ctx: &IrContext) -> Result<(), trunk_ir::ops::VerificationError> {
        Ok(verify_evidence_plan(
            ctx,
            self.op_ref(),
            EvidencePlanSite::Source,
        )?)
    }
}

impl trunk_ir::ops::Verify for Handle {
    fn verify(&self, ctx: &IrContext) -> Result<(), trunk_ir::ops::VerificationError> {
        let op = self.op_ref();
        verify_evidence_plan(ctx, op, EvidencePlanSite::Handle)?;
        let bindings = HandlerBinding::list(ctx, ctx.op_attrs(op).get("handlers"))
            .map_err(|error| format!("ability.handle {error}"))?;
        let mut seen = HashSet::default();
        for binding in &bindings {
            if !seen.insert((binding.ability.clone(), binding.op_name)) {
                return Err(format!(
                    "ability.handle binds operation {} twice",
                    ctx.str(binding.op_name)
                )
                .into());
            }
        }
        let arms = self.arms(ctx);
        if arms.len() != bindings.len() {
            return Err(format!(
                "ability.handle has {} handlers but {} arms",
                bindings.len(),
                arms.len()
            )
            .into());
        }

        let exit = ctx.value_ty(self.exit(ctx));
        let body_frame = verify_body(ctx, *self)?;
        let body_type = frame_result(ctx, body_frame).expect("body frame was checked");
        let rest = cps_closure_rest(ctx, self.completion(ctx), exit, "ability.handle completion")?;
        if rest != [body_type] {
            return Err("ability.handle completion must take the value of the body frame".into());
        }

        for (binding, &arm) in bindings.iter().zip(arms) {
            verify_arm(ctx, binding, arm, (exit, body_frame))?;
        }
        Ok(())
    }
}

/// Check the body entry block and return its frame type.
fn verify_body(ctx: &IrContext, handle: Handle) -> Result<TypeRef, String> {
    let body = ctx
        .op_region(handle.op_ref(), 0)
        .ok_or("ability.handle requires a body region")?;
    let entry = ctx
        .region(body)
        .blocks
        .first()
        .copied()
        .ok_or("ability.handle body must have an entry block")?;
    let evidence = ctx.value_ty(handle.evidence(ctx));
    match ctx.block_args(entry) {
        [body_evidence, frame]
            if ctx.value_ty(*body_evidence) == evidence
                && frame_result(ctx, ctx.value_ty(*frame)).is_some() =>
        {
            Ok(ctx.value_ty(*frame))
        }
        _ => Err("ability.handle body must take the extended evidence and an ability.frame".into()),
    }
}

fn verify_arm(
    ctx: &IrContext,
    binding: &HandlerBinding,
    arm: ValueRef,
    (exit, body_frame): (TypeRef, TypeRef),
) -> Result<(), String> {
    let name = ctx.str(binding.op_name);
    match binding.kind {
        OperationKind::Fn => {
            let Some(signature) = closure_signature(ctx, ctx.value_ty(arm)) else {
                return Err(format!("arm of fn operation {name} must be a closure"));
            };
            if !matches!(signature.inputs(ctx), [evidence, ..] if is_evidence_shaped(ctx, *evidence))
            {
                return Err(format!(
                    "arm of fn operation {name} must take the evidence first"
                ));
            }
            if signature.results(ctx) != [binding.operation_result_type] {
                return Err(format!(
                    "arm of fn operation {name} must return the operation result"
                ));
            }
        }
        OperationKind::Op => {
            let role = format!("arm of op operation {name}");
            let rest = cps_closure_rest(ctx, arm, exit, &role)?;
            if binding.is_resumptive(ctx) {
                let token_matches = rest.last().is_some_and(|&token| {
                    is_resume_exact(ctx, token, body_frame, binding.operation_result_type)
                });
                if !token_matches {
                    return Err(format!(
                        "{role} must end with a resumption of the operation result \
                         into the body frame"
                    ));
                }
            }
            // A `core.never` arm takes only the operation arguments. Its
            // inputs are not checked for resumptions: a `Cps` function
            // argument has the same type as a resumption, so only the
            // operation's parameter list could tell them apart.
        }
    }
    Ok(())
}

/// Whether `ty` is `ResumeExact<input, R>`: a `Cps` closure
/// `(Evidence, frame, input) -> core.never`.
fn is_resume_exact(ctx: &IrContext, ty: TypeRef, frame: TypeRef, input: TypeRef) -> bool {
    is_cps_closure(ctx, ty)
        && closure_signature(ctx, ty).is_some_and(|signature| {
            matches!(
                signature.inputs(ctx),
                [evidence, input_frame, value]
                    if is_evidence_shaped(ctx, *evidence)
                        && *input_frame == frame
                        && *value == input
            )
        })
}

#[cfg(test)]
mod tests {
    use trunk_ir::IrContext;
    use trunk_ir::parser::parse_module;
    use trunk_ir::rewrite::Module;
    use trunk_ir::validation::validate_operation_verifiers;

    const TYPES: &str = r#"  !marker = adt.struct<"std::runtime::evidence::Marker">
  !ev = adt.array<!marker>
  !frame_i32 = ability.frame<core.i32>
  !frame_nil = ability.frame<core.nil>
  !completion = closure.closure<func.func_sig<(!ev, !frame_i32, core.nil) -> core.never>>
  !resume = closure.closure<func.func_sig<(!ev, !frame_i32, core.i32) -> core.never>>
  !token = closure.closure<func.func_sig<(!ev, !frame_nil, core.i32) -> core.never>>
  !op_arm = closure.closure<func.func_sig<(!ev, !frame_i32, core.i32, !token) -> core.never>>
  !exit_token_arm = closure.closure<func.func_sig<(!ev, !frame_i32, core.i32, !resume) -> core.never>>
  !never_arm = closure.closure<func.func_sig<(!ev, !frame_i32, core.i32) -> core.never>>
  !fn_arm = closure.closure<func.func_sig<(!ev) -> core.i32>>"#;

    fn module(params: &str, body: &str) -> String {
        format!(
            r#"core.module @test {{
{TYPES}
  func.func @run(%ev: !ev, %exit: !frame_i32{params}) -> core.never {{
{body}
  }}
}}"#
        )
    }

    fn parse(text: &str) -> (IrContext, Module) {
        let mut ctx = IrContext::new();
        let root = parse_module(&mut ctx, text)
            .unwrap_or_else(|error| panic!("failed to parse:\n{error}\n\n{text}"));
        let module = Module::new(&ctx, root).expect("core.module");
        (ctx, module)
    }

    /// The verifier messages for `text`, empty when it verifies.
    fn errors(text: &str) -> String {
        let (ctx, module) = parse(text);
        let result = validate_operation_verifiers(&ctx, module);
        if result.is_ok() {
            String::new()
        } else {
            result.to_string()
        }
    }

    fn binding(kind: &str, op_name: &str, result: &str) -> String {
        format!(
            r#"{{ability = @State, kind = "{kind}", op_name = "{op_name}", operation_result_type = {result}}}"#
        )
    }

    /// A handle in generic syntax, which writes bindings and arms that do
    /// not pair up.
    fn handle(handlers: &[String], arms: &str, attrs: &str) -> String {
        let arms = if arms.is_empty() {
            String::new()
        } else {
            format!(", {arms}")
        };
        format!(
            r#"    "ability.handle"(%ev, %exit, %done{arms}) ({{
      ^body(%inner: !ev, %frame: !frame_nil):
        %unit = core.nil_value : core.nil
        ability.exit %frame, %unit
    }}) {{handlers = [{}]{attrs}}}"#,
            handlers.join(", ")
        )
    }

    const ARMS: &str = ", %get: !op_arm, %fail: !never_arm, %peek: !fn_arm, %done: !completion";

    fn valid_handle() -> String {
        module(
            ARMS,
            &handle(
                &[
                    binding("op", "get", "core.i32"),
                    binding("op", "fail", "core.never"),
                    binding("fn", "peek", "core.i32"),
                ],
                "%get, %fail, %peek",
                "",
            ),
        )
    }

    #[test]
    fn a_selected_frame_round_trips_and_rejects_a_malformed_plan() {
        let selected = |plan: &str| {
            module(
                "",
                &format!(
                    "    %frame = ability.selected_frame %exit {{evidence_plan = {plan}}} : !frame_i32\n    func.unreachable"
                ),
            )
        };

        let text = selected("[{select = 0}, {push = @State}]");
        let (ctx, module) = parse(&text);
        let result = validate_operation_verifiers(&ctx, module);
        assert!(result.is_ok(), "{result}");
        let printed = module.op().display(&ctx).to_string();
        let (reparsed, reparsed_module) = parse(&printed);
        assert_eq!(printed, reparsed_module.op().display(&reparsed).to_string());

        for (plan, expected) in [
            ("[]", "evidence_plan must not be empty"),
            (
                "[{mask = @State}, {select = 0}]",
                "select must be the first step",
            ),
        ] {
            let message = errors(&selected(plan));
            assert!(message.contains(expected), "{plan}: {message}");
        }
    }

    #[test]
    fn frame_operations_round_trip_and_verify() {
        let text = module(
            ", %k: !completion, %arg: core.i32",
            r#"    %frame = ability.suffix_frame %ev, %exit, %k {evidence_plan = [{mask = @State}]} : !frame_nil
    ability.abort @State @fail(%arg) [%ev, %exit] : (core.i32) -> ()"#,
        );
        let (ctx, module) = parse(&text);
        let result = validate_operation_verifiers(&ctx, module);
        assert!(result.is_ok(), "{result}");

        let printed = module.op().display(&ctx).to_string();
        let (reparsed, reparsed_module) = parse(&printed);
        assert_eq!(printed, reparsed_module.op().display(&reparsed).to_string());
        assert_eq!(errors(&valid_handle()), "");
    }

    #[test]
    fn handle_writes_each_binding_with_its_arm() {
        let (ctx, module) = parse(&valid_handle());
        let printed = module.op().display(&ctx).to_string();
        let handle = printed
            .lines()
            .skip_while(|line| !line.contains("ability.handle"))
            .take(5)
            .map(str::trim)
            .collect::<Vec<_>>();
        assert_eq!(
            handle,
            [
                "ability.handle %0, %1, %5 [",
                "op @State @get : core.i32 = %2,",
                "op @State @fail : core.never = %3,",
                "fn @State @peek : core.i32 = %4",
                "] {",
            ],
            "{printed}"
        );
        let (reparsed, reparsed_module) = parse(&printed);
        assert_eq!(printed, reparsed_module.op().display(&reparsed).to_string());
    }

    #[test]
    fn perform_takes_the_frame_and_an_exact_resumption() {
        let perform = |params: &str, resumption: &str| {
            module(
                params,
                &format!(
                    r#"    ability.perform @State @set(%arg) [%ev, %exit, {resumption}] : (core.i32) -> ()"#
                ),
            )
        };
        let valid = perform(", %k: !resume, %arg: core.i32", "%k");
        let (ctx, parsed) = parse(&valid);
        let printed = parsed.op().display(&ctx).to_string();
        let (reparsed, reparsed_module) = parse(&printed);
        assert_eq!(printed, reparsed_module.op().display(&reparsed).to_string());
        assert_eq!(errors(&valid), "");

        const NEVER: &str =
            "closure.closure<func.func_sig<(!ev, !frame_i32, core.never) -> core.never>>";
        let cases = [
            (
                "resumption into another frame",
                perform(", %other: !frame_nil, %k: !resume, %arg: core.i32", "%k")
                    .replace("%ev, %exit, %k", "%ev, %other, %k"),
                "element #1 of `C::Inputs`: expected same type as operand #1 `frame` \
                 (F = ability.frame<core.nil>), found ability.frame<core.i32>",
            ),
            (
                "direct resumption",
                perform(", %k: !fn_arm, %arg: core.i32", "%k"),
                "operand #2 `resumption`: expected C: CpsClosure",
            ),
            (
                "resumption of an operation that returns never",
                perform(&format!(", %k: {NEVER}, %arg: core.i32"), "%k"),
                "element #2 of `C::Inputs`: expected NotNever, found core.never",
            ),
            (
                "resumption with resume tokens",
                perform(", %k: !op_arm, %arg: core.i32", "%k"),
                "constraint on C::Inputs: expected a list of 3 type(s)",
            ),
        ];
        for (name, text, expected) in cases {
            let error = errors(&text);
            assert!(
                error.contains(expected),
                "{name}: expected {expected:?}, got {error:?}"
            );
        }
    }

    #[test]
    fn never_arm_accepts_cps_function_arguments() {
        // `!op_arm`'s last input has the type of a resumption, as a `Cps`
        // function argument of the operation would.
        let text = module(
            ARMS,
            &handle(&[binding("op", "get", "core.never")], "%get", ""),
        );
        assert_eq!(errors(&text), "");
    }

    #[test]
    fn exit_value_must_match_the_frame_answer() {
        let text = module(", %value: core.nil", "    ability.exit %exit, %value");
        assert!(!errors(&text).is_empty());
    }

    #[test]
    fn malformed_frames_and_handles_are_rejected() {
        let wrong_value = module(
            ", %k: !completion",
            "    %frame = ability.suffix_frame %ev, %exit, %k : !frame_i32\n    func.unreachable",
        );
        let wrong_outer = module(
            ", %k: !completion, %other: !frame_nil",
            "    %frame = ability.suffix_frame %ev, %other, %k : !frame_nil\n    func.unreachable",
        );
        let direct_continuation = module(
            ", %k: !fn_arm",
            "    %frame = ability.suffix_frame %ev, %exit, %k : !frame_nil\n    func.unreachable",
        );
        let cases = [
            (
                "suffix frame of another value",
                wrong_value,
                "element #2 of `C::Inputs`: expected G::Result = core.i32, found core.nil",
            ),
            (
                "suffix frame around another frame",
                wrong_outer,
                "element #1 of `C::Inputs`: expected same type as operand #1 `outer`",
            ),
            (
                "direct continuation",
                direct_continuation,
                "operand #2 `continuation`: expected C: CpsClosure",
            ),
            (
                "duplicate binding",
                module(
                    ARMS,
                    &handle(
                        &[binding("op", "get", "core.i32"), binding("op", "get", "core.i32")],
                        "%get, %get",
                        "",
                    ),
                ),
                "binds operation get twice",
            ),
            (
                "missing arm",
                module(ARMS, &handle(&[binding("op", "get", "core.i32")], "", "")),
                "has 1 handlers but 0 arms",
            ),
            (
                "fn binding with a cps arm",
                module(ARMS, &handle(&[binding("fn", "get", "core.i32")], "%get", "")),
                "must return the operation result",
            ),
            (
                "fn arm with the wrong result",
                module(ARMS, &handle(&[binding("fn", "peek", "core.nil")], "%peek", "")),
                "must return the operation result",
            ),
            (
                "op binding with a fn arm",
                module(ARMS, &handle(&[binding("op", "peek", "core.i32")], "%peek", "")),
                "must return core.never",
            ),
            (
                "resumptive arm without a token",
                module(ARMS, &handle(&[binding("op", "fail", "core.i32")], "%fail", "")),
                "must end with a resumption",
            ),
            (
                "token into the handle answer frame",
                module(
                    ", %get: !exit_token_arm, %done: !completion",
                    &handle(&[binding("op", "get", "core.i32")], "%get", ""),
                ),
                "must end with a resumption",
            ),
            (
                "non-mask handle selection",
                module(
                    ARMS,
                    &handle(
                        &[binding("op", "get", "core.i32")],
                        "%get",
                        ", evidence_plan = [{dup = @State}]",
                    ),
                ),
                "evidence_plan",
            ),
            (
                "malformed binding",
                module(
                    ARMS,
                    &handle(
                        &[r#"{ability = @State, kind = "ctl", op_name = "get", operation_result_type = core.i32}"#.to_string()],
                        "%get",
                        "",
                    ),
                ),
                "handlers kind must be fn or op",
            ),
        ];
        for (name, text, expected) in cases {
            let error = errors(&text);
            assert!(
                error.contains(expected),
                "{name}: expected {expected:?}, got {error:?}"
            );
        }
    }

    #[test]
    fn handler_binding_round_trips_through_its_attribute() {
        let mut ctx = IrContext::new();
        let state = trunk_ir::SymbolPath::new(["State"]);
        let never = trunk_ir::dialect::core::Never::params()
            .intern(&mut ctx)
            .as_type_ref();
        let i32_ty = trunk_ir::types::TypeDataBuilder::new("core.i32").intern(&mut ctx);
        let op_name = ctx.intern_str("get");
        for (kind, result, resumptive) in [
            (super::OperationKind::Op, i32_ty, true),
            (super::OperationKind::Op, never, false),
            (super::OperationKind::Fn, i32_ty, false),
        ] {
            let binding = super::HandlerBinding {
                ability: state.clone(),
                op_name,
                kind,
                declared: kind,
                operation_result_type: result,
            };
            let attr = <super::HandlerBinding as trunk_ir::attr_kind::AttrKind>::write(
                &mut ctx,
                binding.clone(),
            );
            let read = <super::HandlerBinding as trunk_ir::attr_kind::AttrKind>::read(&ctx, &attr);
            assert_eq!(read, binding);
            assert_eq!(read.is_resumptive(&ctx), resumptive);
        }
    }

    #[test]
    fn malformed_bindings_closures_and_bodies_are_rejected() {
        const EXTRA: &str = r#"  !returning = closure.closure<func.func_sig<(!ev, !frame_i32, core.nil) -> core.i32>>
  !no_evidence = closure.closure<func.func_sig<(core.i32) -> core.i32>>"#;
        let with_extra = |params: &str, body: &str| {
            module(params, body).replacen(TYPES, &format!("{TYPES}\n{EXTRA}"), 1)
        };
        let extra_arms = ", %returning: !returning, %no_evidence: !no_evidence, %value: core.i32";
        let arms = format!("{ARMS}{extra_arms}");
        let one = |kind: &str, result: &str, arm: &str| {
            with_extra(&arms, &handle(&[binding(kind, "get", result)], arm, ""))
        };
        let raw_binding =
            |entries: &str| with_extra(&arms, &handle(&[format!("{{{entries}}}")], "%get", ""));
        let body = |args: &str| {
            with_extra(
                &arms,
                &format!(
                    r#"    ability.handle %ev, %exit, %done [] {{
      ^body({args}):
        func.unreachable
    }}"#
                ),
            )
        };
        let cases = [
            (
                "non-closure fn arm",
                one("fn", "core.i32", "%value"),
                "`arms`: expected closure.closure",
            ),
            (
                "returning cps arm",
                one("op", "core.i32", "%returning"),
                "must return core.never",
            ),
            (
                "fn arm without evidence",
                one("fn", "core.i32", "%no_evidence"),
                "must take the evidence first",
            ),
            (
                "completion of another value",
                with_extra(
                    &arms.replace("%done: !completion", "%done: !resume"),
                    &handle(&[], "", ""),
                ),
                "completion must take the value of the body frame",
            ),
            (
                "body without frame",
                body("%inner: !ev"),
                "must take the extended evidence and an ability.frame",
            ),
            (
                "body with another evidence",
                body("%inner: core.i32, %frame: !frame_nil"),
                "must take the extended evidence",
            ),
            (
                "binding with an extra entry",
                raw_binding(
                    r#"ability = @State, extra = 1, kind = "op", op_name = "get", operation_result_type = core.i32"#,
                ),
                "must have exactly",
            ),
            (
                "binding without an ability",
                raw_binding(
                    r#"ability = core.i32, kind = "op", op_name = "get", operation_result_type = core.i32"#,
                ),
                "ability must be a symbol reference",
            ),
            (
                "binding with a numeric name",
                raw_binding(
                    r#"ability = @State, kind = "op", op_name = 1, operation_result_type = core.i32"#,
                ),
                "op_name must be a string",
            ),
            (
                "binding with a numeric kind",
                raw_binding(
                    r#"ability = @State, kind = 1, op_name = "get", operation_result_type = core.i32"#,
                ),
                "kind must be fn or op",
            ),
            (
                "binding without a result type",
                raw_binding(
                    r#"ability = @State, kind = "op", op_name = "get", operation_result_type = 1"#,
                ),
                "operation_result_type must be a type",
            ),
            (
                "binding that is not a dictionary",
                with_extra(&arms, &handle(&["1".to_string()], "%get", "")),
                "must be a [Dict<any>] attribute",
            ),
        ];
        for (name, text, expected) in cases {
            let error = errors(&text);
            assert!(
                error.contains(expected),
                "{name}: expected {expected:?}, got {error:?}"
            );
        }
    }

    fn fn_arm_for_op_operation() -> String {
        module(
            ARMS,
            &handle(
                &[
                    binding("op", "get", "core.i32"),
                    binding("op", "fail", "core.never"),
                    r#"{ability = @State, declared_kind = "op", kind = "fn", op_name = "peek", operation_result_type = core.i32}"#
                        .to_string(),
                ],
                "%get, %fail, %peek",
                "",
            ),
        )
    }

    #[test]
    fn an_fn_arm_for_an_op_operation_writes_both_keywords() {
        let text = fn_arm_for_op_operation();
        assert_eq!(errors(&text), "");
        let (ctx, module) = parse(&text);
        let printed = module.op().display(&ctx).to_string();
        assert!(
            printed.contains("fn op @State @peek : core.i32 = %4"),
            "{printed}"
        );
        let (reparsed, reparsed_module) = parse(&printed);
        assert_eq!(printed, reparsed_module.op().display(&reparsed).to_string());
        assert_eq!(errors(&printed), "");

        // A binding whose kinds are equal writes one keyword.
        let (ctx, module) = parse(&valid_handle());
        let printed = module.op().display(&ctx).to_string();
        assert!(printed.contains("fn @State @peek"), "{printed}");
        assert!(!printed.contains("fn op "), "{printed}");
        assert!(!printed.contains("op op "), "{printed}");
    }

    #[test]
    fn malformed_declared_kinds_are_rejected() {
        let raw = |entries: &str| {
            module(
                ARMS,
                &handle(&[format!("{{{entries}}}")], "%get, %fail, %peek", ""),
            )
        };
        let cases = [
            (
                "op arm for an fn operation",
                raw(
                    r#"ability = @State, declared_kind = "fn", kind = "op", op_name = "get", operation_result_type = core.i32"#,
                ),
                "an op arm cannot handle an fn operation",
            ),
            (
                "unknown declared kind",
                raw(
                    r#"ability = @State, declared_kind = "bogus", kind = "fn", op_name = "peek", operation_result_type = core.i32"#,
                ),
                "declared_kind must be fn or op",
            ),
            (
                "six entries",
                raw(
                    r#"ability = @State, extra = "op", kind = "fn", op_name = "peek", operation_result_type = core.i32, other = 1"#,
                ),
                "must have exactly",
            ),
            (
                "fifth entry that is not declared_kind",
                raw(
                    r#"ability = @State, extra = "op", kind = "fn", op_name = "peek", operation_result_type = core.i32"#,
                ),
                "must have exactly",
            ),
        ];
        for (name, text, expected) in cases {
            let error = errors(&text);
            assert!(
                error.contains(expected),
                "{name}: expected {expected:?}, got {error:?}"
            );
        }
    }
}
