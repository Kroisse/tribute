//! Target-independent effect ABI dialect.
//!
//! The `effect` dialect sits between high-level `ability` operations and
//! backend-specific evidence/callable representations. It preserves effect
//! dispatch semantics without exposing Marker fields, handler-table storage, or
//! closure function/environment layout to shared lowering passes.

use trunk_ir::attr_kind::{SymbolRef, Type};
use trunk_ir::dialect::core::I32;
use trunk_ir::op_flag::{Pure, Terminator};
use trunk_ir::op_interface::CallableExit;

use super::ability::{CpsClosure, Evidence, Selectable, Selection};
use super::tribute_control::{EvidencePlanSite, EvidenceStep, verify_evidence_plan};
use super::tribute_rt::Anyref;
use crate::continuation_frame::FrameRef;

#[trunk_ir::dialect]
mod effect {
    /// Allocate the runtime-unique prompt token for one dynamic handler
    /// installation. `resolve_evidence` lowers this before target lowering.
    #[asm_format(attr_dict_bare ":" type(result))]
    fn fresh_prompt_tag() -> Value<I32> {}

    /// Extend the current evidence with a handler for one ability.
    ///
    /// Operands are semantic ABI values:
    /// - `evidence`: current evidence value.
    /// - `prompt_tag`: runtime tag associated with the handler installation.
    /// - `tr_dispatch_fn`: tail-resumptive dispatch closure.
    /// - `outer`: the evidence the handler is installed on, before the
    ///   installation's selection.
    ///
    /// ```text
    /// %extended = effect.extend @State %ev, %prompt, %dispatch, %ev : !Evidence
    /// ```
    #[flags(Pure)]
    #[asm_format(ability evidence "," prompt_tag "," tr_dispatch_fn "," outer attr_dict ":" type(result))]
    fn extend<E: Evidence>(
        ability: Attr<SymbolRef>,
        evidence: Value<E>,
        prompt_tag: Value<I32>,
        tr_dispatch_fn: Value<_>,
        outer: Value<E>,
    ) -> Value<E> {
    }

    // === Steps of an evidence plan ===
    //
    // The operand named `evidence` of each step is an evidence or a
    // selection, and the step's other value operands and its result have
    // that type.

    /// Remove the top handler of one ability from the evidence, exposing the
    /// handler it shadows.
    ///
    /// On a selection, the result is the selection that removes that
    /// handler from the evidence its operand selects
    /// (`design/cps-effects.md`, "Selection").
    #[flags(Pure)]
    #[asm_format(ability evidence attr_dict ":" type(result))]
    fn mask<E: Selectable>(ability: Attr<SymbolRef>, evidence: Value<E>) -> Value<E> {}

    /// Push a copy of the top handler of one ability onto the evidence.
    ///
    /// On a selection, the result is the selection that pushes that copy
    /// onto the evidence its operand selects (`design/cps-effects.md`,
    /// "Selection").
    #[flags(Pure)]
    #[asm_format(ability evidence attr_dict ":" type(result))]
    fn dup<E: Selectable>(ability: Attr<SymbolRef>, evidence: Value<E>) -> Value<E> {}

    /// The evidence of the row tail `index` of the callable that received
    /// `evidence`, or `evidence` itself when it holds no such row tail.
    ///
    /// On a selection, the result is the selection attached to that row
    /// tail, or the one that follows the row tail from the operand's base;
    /// it selects the row tail's evidence wherever the evidence the operand
    /// selects holds that row tail (`design/cps-effects.md`, "Selection").
    #[flags(Pure)]
    #[asm_format(evidence attr_dict_bare ":" type(result))]
    fn tail<E: Selectable>(index: Attr<u32>, evidence: Value<E>) -> Value<E> {}

    /// Set the evidence of the row tail `index` that a callee receives with
    /// `evidence`.
    ///
    /// On a selection, `tail` is a selection and the result attaches it to
    /// that row tail (`design/cps-effects.md`, "Selection").
    #[flags(Pure)]
    #[asm_format(evidence "," tail attr_dict_bare ":" type(result))]
    fn with_tail<E: Selectable>(index: Attr<u32>, evidence: Value<E>, tail: Value<E>) -> Value<E> {}

    /// Push the top handler that `source` holds for one ability onto
    /// `evidence`.
    ///
    /// On a selection, `source` is a selection and the result pushes the
    /// top handler of the evidence `source` selects
    /// (`design/cps-effects.md`, "Selection").
    #[flags(Pure)]
    #[asm_format(ability evidence "," source attr_dict ":" type(result))]
    fn push<E: Selectable>(
        ability: Attr<SymbolRef>,
        evidence: Value<E>,
        source: Value<E>,
    ) -> Value<E> {
    }

    // === Selections ===

    /// The selection that makes of a base evidence that evidence itself.
    ///
    /// ```text
    /// %s = effect.base_selection : !Selection
    /// ```
    #[flags(Pure)]
    #[asm_format(attr_dict_bare ":" type(result))]
    fn base_selection() -> Value<impl Selection> {}

    /// The selection that makes the empty evidence of any base: what a
    /// `fresh` step starts from, read on a selection.
    ///
    /// ```text
    /// %s = effect.empty_selection : !Selection
    /// ```
    #[flags(Pure)]
    #[asm_format(attr_dict_bare ":" type(result))]
    fn empty_selection() -> Value<impl Selection> {}

    /// `selection` followed by the steps of `evidence_plan`.
    ///
    /// ```text
    /// %t = effect.selection_after %s {evidence_plan = [{mask = @State}]} : !Selection
    /// ```
    ///
    /// - **Shape:** `evidence_plan` is a selection in the syntax of
    ///   `design/tribute-dialects.md`, "Evidence 선택 속성", and is not
    ///   empty.
    /// - **Meaning:** the evidence the result makes of a base evidence is
    ///   the plan applied to the evidence `selection` makes of it.
    /// - **Lowering:** `resolve_evidence` replaces the operation with the
    ///   steps of the plan on `selection`, as it replaces the plan of a
    ///   call with the steps on its evidence.
    #[flags(Pure)]
    #[verify]
    #[asm_format(selection attr_dict_bare ":" type(result))]
    fn selection_after<S: Selection>(
        evidence_plan: Attr<[EvidenceStep]>,
        selection: Value<S>,
    ) -> Value<S> {
    }

    /// The evidence `selection` makes of the base evidence `evidence`.
    ///
    /// ```text
    /// %selected = effect.instantiate %s, %ev : !Evidence
    /// ```
    #[flags(Pure)]
    #[asm_format(selection "," evidence attr_dict_bare ":" type(result))]
    fn instantiate<E: Evidence>(selection: Value<impl Selection>, evidence: Value<E>) -> Value<E> {}

    /// Dispatch a tail-resumptive `fn` ability operation.
    ///
    /// The operation carries ability identity and operation name as attributes,
    /// while the backend chooses the concrete lookup and callable layout.
    /// `payload` is the packed operation argument erased to `anyref`, and the
    /// result is the operation's result erased the same way.
    ///
    /// ```text
    /// %result = effect.dispatch_tail @Console @read(%payload) [%ev] : tribute_rt.anyref
    /// ```
    #[asm_format(ability symbol(op_name) "(" payload ")" "[" evidence "]" attr_dict ":" type(result))]
    fn dispatch_tail<E: Evidence>(
        ability: Attr<SymbolRef>,
        op_name: Attr<String>,
        evidence: Value<E>,
        payload: Value<Anyref>,
    ) -> Value<Anyref> {
    }

    /// Dispatch a general CPS `op` ability operation.
    ///
    /// `dispatch` and `resume` retain their exact result-indexed CPS closure
    /// types. `payload` is the single packed operation argument value, erased
    /// to `anyref`. The operation is resultless: backend lowering performs the
    /// final proper tail transfer.
    ///
    /// ```text
    /// effect.dispatch_cps @State @get(%payload) [%ev, %dispatch, %resume] -> core.i32
    /// ```
    #[flags(Terminator)]
    #[implements(CallableExit)]
    #[asm_format(ability symbol(op_name) "(" payload ")" "[" evidence "," dispatch "," resume "]" attr_dict "->" answer_type)]
    fn dispatch_cps<E: Evidence>(
        ability: Attr<SymbolRef>,
        op_name: Attr<String>,
        answer_type: Attr<Type>,
        evidence: Value<E>,
        dispatch: Value<_>,
        resume: Value<_>,
        payload: Value<Anyref>,
    ) {
    }

    /// The evidence a computation starts on when no handler is installed
    /// around it: the root entry's, a value delimiter's in a `Direct` flow,
    /// whose callable receives none, and the evidence a `fresh` selection
    /// starts from. The target ABI boundary builds it.
    #[asm_format(attr_dict_bare ":" type(result))]
    fn initial_evidence() -> Value<impl Evidence> {}

    /// Run the CPS computation `body` to completion in a flow that is not
    /// Cps, and yield its answer.
    ///
    /// `body` is `(Evidence, frame) -> core.never` over the frame layout of
    /// the answer, and the result is that answer. Physicalization erases the
    /// `core.never` result and the frame's answer; the target ABI boundary
    /// replaces the operation right after it, building the completion cell
    /// and the terminal frame.
    #[asm_format(body "," evidence attr_dict_bare ":" type(result))]
    fn delimit<C, F: FrameRef>(body: Value<C>, evidence: Value<Evidence>) -> Value<F::Result>
    where
        C: CpsClosure<Inputs = (Evidence, F)>,
    {
    }
}

impl trunk_ir::ops::Verify for SelectionAfter {
    fn verify(&self, ctx: &trunk_ir::IrContext) -> Result<(), trunk_ir::ops::VerificationError> {
        Ok(verify_evidence_plan(
            ctx,
            self.op_ref(),
            EvidencePlanSite::Source,
        )?)
    }
}

impl trunk_ir::op_interface::CallableExit for DispatchCps {
    fn verify_callable_exit(
        &self,
        ctx: &trunk_ir::IrContext,
    ) -> Result<(), trunk_ir::op_interface::ControlFlowInterfaceError> {
        let attrs = ctx.op_attrs(self.op_ref());
        if ctx.op_operands(self.op_ref()).len() == 4
            && attrs.get_symbol_ref("ability").is_some()
            && attrs.get_string_ref("op_name").is_some()
            && attrs.get_type("answer_type").is_some()
        {
            Ok(())
        } else {
            Err(trunk_ir::op_interface::ControlFlowInterfaceError::new(
                "effect.dispatch_cps CallableExit has an invalid final CPS shape",
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use trunk_ir::ops::DialectOp;
    use trunk_ir::refs::PathRef;
    use trunk_ir::types::{Attribute, Location};
    use trunk_ir::{IrContext, Span};

    fn dummy_location() -> Location {
        Location::new(PathRef::from_u32(0), Span::default())
    }

    fn ability(_: &mut IrContext, name: &str) -> trunk_ir::SymbolPath {
        trunk_ir::SymbolPath::new([name])
    }

    /// A type of the evidence's shape: an array of a nominal struct.
    fn evidence_type(ctx: &mut IrContext) -> trunk_ir::TypeRef {
        let marker = crate::dialect::adt::Struct::from_fields(
            ctx,
            "std::runtime::evidence::Marker",
            [],
            trunk_ir::types::AttributeMap::new(),
        );
        crate::dialect::adt::Array::params(marker.as_type_ref())
            .intern(ctx)
            .as_type_ref()
    }

    fn const_i32(
        ctx: &mut IrContext,
        loc: Location,
        ty: trunk_ir::TypeRef,
        value: i128,
    ) -> trunk_ir::ValueRef {
        trunk_ir::dialect::arith::Constant::operands()
            .value(Attribute::Int(value))
            .results(ty)
            .build(ctx, loc)
            .result(ctx)
    }

    fn violations(ctx: &IrContext, op: trunk_ir::OpRef) -> Vec<String> {
        trunk_ir::op_def::OpDef::of(ctx, op)
            .expect("effect operations are registered")
            .verify(ctx, op)
            .iter()
            .map(|violation| format!("{violation:?}"))
            .collect()
    }

    #[test]
    fn extend_round_trips_through_typed_wrapper() {
        let mut ctx = IrContext::new();
        let loc = dummy_location();
        let i32_ty = trunk_ir::dialect::core::I32::type_ref(&mut ctx);
        let ptr_ty = trunk_ir::dialect::core::Ptr::params()
            .intern(&mut ctx)
            .as_type_ref();
        let evidence_ty = evidence_type(&mut ctx);
        let ability = ability(&mut ctx, "State");

        let evidence = const_i32(&mut ctx, loc, evidence_ty, 0);
        let prompt_tag = const_i32(&mut ctx, loc, i32_ty, 7);
        let tr_dispatch_fn = const_i32(&mut ctx, loc, ptr_ty, 0);
        let op = super::Extend::operands(evidence, prompt_tag, tr_dispatch_fn, evidence)
            .ability(ability.clone())
            .build(&mut ctx, loc);
        let wrapper = super::Extend::from_op(&ctx, op.op_ref()).expect("effect.extend matches");

        assert_eq!(wrapper.evidence(&ctx), evidence);
        assert_eq!(wrapper.prompt_tag(&ctx), prompt_tag);
        assert_eq!(wrapper.tr_dispatch_fn(&ctx), tr_dispatch_fn);
        assert_eq!(wrapper.outer(&ctx), evidence);
        assert_eq!(*wrapper.ability(&ctx), ability);
        assert_eq!(ctx.value_ty(wrapper.result(&ctx)), evidence_ty);
        assert!(violations(&ctx, op.op_ref()).is_empty());
    }

    #[test]
    fn delimit_yields_the_answer_of_its_body_frame() {
        use trunk_ir::parser::parse_module;
        use trunk_ir::rewrite::Module;
        use trunk_ir::validation::validate_operation_verifiers;

        let errors = |body_type: &str, result: &str| {
            let text = format!(
                r#"core.module @test {{
  !marker = adt.struct<"std::runtime::evidence::Marker">
  !ev = adt.array<!marker>
  !frame = adt.struct<"frame_i32", {{tribute.cps_continuation_frame_result = core.i32}}>
  !body = closure.closure<func.func_sig<{body_type} -> core.never>>
  func.func @run(%ev: !ev, %body: !body) -> {result} {{
    %answer = effect.delimit %body, %ev : {result}
    func.return %answer
  }}
}}"#
            );
            let mut ctx = IrContext::new();
            let root = parse_module(&mut ctx, &text).expect("test module parses");
            let module = Module::new(&ctx, root).expect("core.module");
            validate_operation_verifiers(&ctx, module)
                .errors
                .iter()
                .map(|error| error.to_string())
                .collect::<Vec<_>>()
                .join("\n")
        };

        assert_eq!(errors("(!ev, !frame)", "core.i32"), "");
        // The result is the answer the body's frame carries.
        assert!(errors("(!ev, !frame)", "core.nil").contains("F::Result"));
        // The body takes an evidence and a frame, and nothing else.
        assert!(errors("(!ev, !frame, core.i32)", "core.i32").contains("C::Inputs"));
        assert!(errors("(!ev, core.i32)", "core.i32").contains("ContinuationFrame"));
    }

    #[test]
    fn evidence_operands_must_have_the_evidence_type() {
        let mut ctx = IrContext::new();
        let loc = dummy_location();
        let ptr_ty = trunk_ir::dialect::core::Ptr::params()
            .intern(&mut ctx)
            .as_type_ref();
        let evidence_ty = evidence_type(&mut ctx);
        let ability = ability(&mut ctx, "State");
        let evidence = const_i32(&mut ctx, loc, evidence_ty, 0);
        let pointer = const_i32(&mut ctx, loc, ptr_ty, 0);

        let mask = super::Mask::operands(pointer)
            .ability(ability.clone())
            .build(&mut ctx, loc);
        assert!(!violations(&ctx, mask.op_ref()).is_empty());

        let push = super::Push::operands(evidence, pointer)
            .ability(ability.clone())
            .build(&mut ctx, loc);
        assert!(!violations(&ctx, push.op_ref()).is_empty());

        let with_tail = super::WithTail::operands(evidence, evidence)
            .index(1)
            .build(&mut ctx, loc);
        assert!(violations(&ctx, with_tail.op_ref()).is_empty());
        assert_eq!(ctx.value_ty(with_tail.result(&ctx)), evidence_ty);
    }

    #[test]
    fn dispatch_payloads_are_anyref() {
        let mut ctx = IrContext::new();
        let loc = dummy_location();
        let i32_ty = trunk_ir::dialect::core::I32::type_ref(&mut ctx);
        let anyref_ty = crate::dialect::tribute_rt::Anyref::params()
            .intern(&mut ctx)
            .as_type_ref();
        let evidence_ty = evidence_type(&mut ctx);
        let ability = ability(&mut ctx, "Console");
        let evidence = const_i32(&mut ctx, loc, evidence_ty, 0);
        let closure = const_i32(&mut ctx, loc, anyref_ty, 1);
        let unboxed = const_i32(&mut ctx, loc, i32_ty, 2);

        let tail = super::DispatchTail::operands(evidence, unboxed)
            .ability(ability.clone())
            .op_name("print")
            .build(&mut ctx, loc);
        assert!(!violations(&ctx, tail.op_ref()).is_empty());
        assert_eq!(ctx.value_ty(tail.result(&ctx)), anyref_ty);

        let cps = super::DispatchCps::operands(evidence, closure, closure, unboxed)
            .ability(ability)
            .op_name("get")
            .answer_type(i32_ty)
            .build(&mut ctx, loc);
        assert!(!violations(&ctx, cps.op_ref()).is_empty());
    }

    #[test]
    fn dispatch_ops_round_trip_and_print_their_operation() {
        let mut ctx = IrContext::new();
        let loc = dummy_location();
        let anyref_ty = crate::dialect::tribute_rt::Anyref::params()
            .intern(&mut ctx)
            .as_type_ref();
        let ability = ability(&mut ctx, "Console");
        let evidence_ty = evidence_type(&mut ctx);
        let evidence = const_i32(&mut ctx, loc, evidence_ty, 0);
        let payload = const_i32(&mut ctx, loc, anyref_ty, 1);
        let dispatch = const_i32(&mut ctx, loc, anyref_ty, 2);
        let resume = const_i32(&mut ctx, loc, anyref_ty, 3);

        let tail = super::DispatchTail::operands(evidence, payload)
            .ability(ability.clone())
            .op_name("print")
            .build(&mut ctx, loc);
        let cps = super::DispatchCps::operands(evidence, dispatch, resume, payload)
            .ability(ability.clone())
            .op_name("get")
            .answer_type(anyref_ty)
            .build(&mut ctx, loc);

        let tail_wrapper =
            super::DispatchTail::from_op(&ctx, tail.op_ref()).expect("effect.dispatch_tail");
        let cps_wrapper =
            super::DispatchCps::from_op(&ctx, cps.op_ref()).expect("effect.dispatch_cps");

        assert_eq!(tail_wrapper.evidence(&ctx), evidence);
        assert_eq!(tail_wrapper.payload(&ctx), payload);
        assert_eq!(*tail_wrapper.ability(&ctx), ability);
        assert_eq!(tail_wrapper.op_name(&ctx), "print");
        assert_eq!(cps_wrapper.dispatch(&ctx), dispatch);
        assert_eq!(cps_wrapper.resume(&ctx), resume);
        assert_eq!(cps_wrapper.op_name(&ctx), "get");

        let tail_printed = tail.op_ref().display(&ctx).to_string();
        assert!(
            tail_printed.contains("effect.dispatch_tail @Console @print("),
            "{tail_printed}"
        );
    }
}
