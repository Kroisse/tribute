//! Arena-based func dialect.

use crate::attr_kind::{SymbolRef, SymbolVisibility};
use crate::op_flag::{IsolatedFromAbove, Pure, Terminator};
use crate::op_interface::{
    self, CallLike, CallableExit, CallableOwner, Callee, ControlFlowInterfaceError,
    IndirectCallLike,
};
use crate::ops::DialectType;
use crate::parser::{AsmParser, ParseResult};
use crate::{Attribute, AttributeMap, IrContext, TypeDataBuilder, TypeRef};

/// The exact callable signature retained after a typed indirect callee becomes
/// a runtime function or table index.
const INDIRECT_CALL_SIGNATURE_ATTR: &str = "signature";

#[trunk_ir::dialect]
mod func {
    /// A function `sym_name` of signature `type`, or its declaration when
    /// it has no body.
    ///
    /// ```text
    /// func.func @f(%a: core.i32) -> core.i32 {
    ///     func.return %a
    /// }
    ///
    /// func.func private @g(%a: core.i32) -> core.i32
    /// ```
    ///
    /// - **Shape:** the attributes `sym_name` and `type`, a
    ///   `func.func_sig`, the keyword attribute `sym_visibility` (`public`
    ///   or `private`, `public` by default), and the optional region
    ///   `body`. The visibility is written before the name, and `public`
    ///   is not written.
    /// - **Verification:** a body has an entry block whose arguments have
    ///   the signature's input types, in order. A declaration is `private`.
    /// - **Symbol:** a `SymbolDefinition`. A `public` definition can be
    ///   referenced from outside the module and is not discardable; a
    ///   `private` one is removed once nothing live uses it. A declaration
    ///   is an import: its link name, `link_name` or else `sym_name`, names
    ///   the definition outside the module (`design/ir.md`, "Core
    ///   Invariants").
    /// - **Convention:** the signature carries no machine calling
    ///   convention. A backend chooses one from the visibility and the body
    ///   (`design/ir.md`, "`clif.func_sig` 네이티브 호출 계약").
    #[verify]
    #[asm_format(sym_visibility symbol(sym_name) signature(r#type, body) attr_dict region(body))]
    #[implements(CallableOwner, op_interface::SymbolDefinition)]
    #[flags(IsolatedFromAbove)]
    fn func<S: FuncSig>(
        sym_name: Attr<String>,
        r#type: Attr<TypeOf<S>>,
        #[default(SymbolVisibility::Public)] sym_visibility: Attr<SymbolVisibility>,
    ) {
        #[region(body?)]
        {}
    }

    /// Direct call to the function `callee`; its results are the call's results.
    ///
    /// ```text
    /// %r = func.call @f(%a, %b) : (core.i32, core.i64) -> core.i32
    /// ```
    #[implements(CallLike)]
    #[asm_format(callee "(" args ")" attr_dict ":" functional_type(args, results))]
    fn call(callee: Attr<SymbolRef>, args: Variadic<_>) -> Variadic<_> {}

    #[verify]
    #[asm_format(callee "(" args ")" attr_dict ":" signature(signature))]
    #[implements(CallLike, IndirectCallLike)]
    fn call_indirect<S: FuncSig>(
        signature: Attr<TypeOf<S>>,
        callee: Value<_>,
        args: Values<S::Inputs>,
    ) -> Values<S::Results> {
    }

    /// Proper tail call to the function `callee`.
    ///
    /// ```text
    /// func.tail_call @f(%a) : (core.i32) -> ()
    /// ```
    #[flags(Terminator)]
    #[implements(CallableExit, CallLike)]
    #[asm_format(callee "(" args ")" attr_dict ":" functional_type(args))]
    fn tail_call(callee: Attr<SymbolRef>, args: Variadic<_>) {}

    #[verify]
    #[asm_format(callee "(" args ")" attr_dict ":" signature(signature))]
    #[flags(Terminator)]
    #[implements(CallableExit, CallLike, IndirectCallLike)]
    fn tail_call_indirect<S: FuncSig>(
        signature: Attr<TypeOf<S>>,
        callee: Value<_>,
        args: Values<S::Inputs>,
    ) {
    }

    #[flags(Terminator)]
    #[implements(CallableExit)]
    #[asm_format(values attr_dict_bare)]
    fn r#return(values: Variadic<_>) {}

    #[flags(Pure)]
    #[asm_format(value attr_dict ":" signature(result))]
    fn constant<S: FuncSig>(value: Attr<SymbolRef>) -> Value<S> {}

    #[flags(Terminator)]
    #[implements(CallableExit)]
    #[asm_format(attr_dict_bare)]
    fn unreachable() {}

    /// Ends the execution with the trap `code` names.
    ///
    /// ```text
    /// func.trap "out_of_range"
    /// ```
    ///
    /// - **Shape:** the attribute `code`, and no operand, result, region, or
    ///   successor. A `Terminator`, registered as a `CallableExit`.
    /// - **Meaning:** a defined end of the execution: a program may reach it,
    ///   and reaching it always traps. `func.unreachable` instead marks a
    ///   point no execution reaches. `code` names the cause for a reader of
    ///   the IR and for a target whose trap can carry one; it does not
    ///   change what the operation does.
    /// - **Placement:** it ends its block. In place of `scf.yield` it may end
    ///   an arm of an operation that selects one region, in any position;
    ///   the operation's results come from its other arms.
    /// - **Lowering:** a target lowers it to its trap instruction, keeping
    ///   `code` where that instruction has one.
    #[flags(Terminator)]
    #[implements(CallableExit)]
    #[asm_format(code attr_dict_bare)]
    fn trap(code: Attr<String>) {}
}

/// Signature attribute recording the machine calling convention.
pub const CALL_CONV_ATTR: &str = "call_conv";

/// Machine calling convention of a physical callable signature.
///
/// The convention belongs to the signature, so a definition, the direct
/// callees it declares, and every indirect call read it from the same type.
/// Targets without distinct machine conventions ignore it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CallConv {
    /// The platform's default convention; the attribute is absent.
    #[default]
    Platform,
    /// The convention that supports guaranteed proper tail transfers.
    Tail,
}

impl CallConv {
    fn name(self) -> Option<&'static str> {
        match self {
            Self::Platform => None,
            Self::Tail => Some("tail"),
        }
    }

    /// Read the convention from signature attributes.
    ///
    /// Returns `None` for a malformed `call_conv` value.
    pub fn from_attrs(ctx: &IrContext, attrs: &AttributeMap) -> Option<Self> {
        match attrs.view(ctx).get(CALL_CONV_ATTR) {
            None => Some(Self::Platform),
            Some(Attribute::String(name)) if ctx.str(*name) == "tail" => Some(Self::Tail),
            Some(_) => None,
        }
    }

    /// Write the convention into signature attributes.
    pub fn set_in(self, ctx: &mut IrContext, attrs: &mut AttributeMap) {
        match self.name() {
            Some(name) => {
                let name = ctx.string_attr(name);
                attrs.view_mut(ctx).insert(CALL_CONV_ATTR, name);
            }
            None => {
                attrs.view_mut(ctx).remove(CALL_CONV_ATTR);
            }
        }
    }
}

/// Reserved delimiter attribute for the number of function inputs.
pub const NUM_INPUTS_ATTR: &str = "num_inputs";

/// Reserved delimiter attribute for the number of function results.
pub const NUM_RESULTS_ATTR: &str = "num_results";

/// Return the interned name of the `func.func_sig` type.
/// Why a name-matching `func.func_sig` does not satisfy its storage invariant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FuncSigTypeError {
    MissingCount(&'static str),
    InvalidCount(&'static str),
    CountOverflow,
    LengthMismatch {
        num_inputs: u32,
        num_results: u32,
        params: usize,
    },
}

impl std::fmt::Display for FuncSigTypeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingCount(name) => write!(f, "missing required `{name}` u32 attribute"),
            Self::InvalidCount(name) => write!(f, "`{name}` must be a u32 attribute"),
            Self::CountOverflow => write!(f, "input and result counts overflow u32"),
            Self::LengthMismatch {
                num_inputs,
                num_results,
                params,
            } => write!(
                f,
                "num_inputs ({num_inputs}) + num_results ({num_results}) must equal params length ({params})"
            ),
        }
    }
}

impl std::error::Error for FuncSigTypeError {}

/// Validated wrapper for an input-first `func.func_sig` type with zero or more
/// results.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FuncSig(TypeRef);

crate::impl_func_sig_constraint!(FuncSig, "func.func_sig");

impl crate::type_verifier::VerifyType for FuncSig {
    /// Validate a name-matching `func.func_sig`, including both delimiter counts.
    fn verify(ctx: &IrContext, ty: TypeRef) -> Result<Self, crate::ops::VerificationError> {
        let data = ctx.get_type(ty);
        debug_assert!(data.name == <Self as DialectType>::NAME);

        let num_inputs = read_count(ctx, &data.attrs, NUM_INPUTS_ATTR)?;
        let num_results = read_count(ctx, &data.attrs, NUM_RESULTS_ATTR)?;
        let total = num_inputs
            .checked_add(num_results)
            .ok_or(FuncSigTypeError::CountOverflow)?;
        if usize::try_from(total).ok() != Some(data.params.len()) {
            return Err(FuncSigTypeError::LengthMismatch {
                num_inputs,
                num_results,
                params: data.params.len(),
            }
            .into());
        }
        Ok(Self(ty))
    }
}

impl FuncSig {
    fn counts(self, ctx: &IrContext) -> (usize, usize) {
        let data = ctx.get_type(self.0);
        let num_inputs = read_count(ctx, &data.attrs, NUM_INPUTS_ATTR)
            .expect("validated func.func_sig must retain a valid num_inputs attribute");
        let num_results = read_count(ctx, &data.attrs, NUM_RESULTS_ATTR)
            .expect("validated func.func_sig must retain a valid num_results attribute");
        (
            usize::try_from(num_inputs).expect("u32 must fit usize"),
            usize::try_from(num_results).expect("u32 must fit usize"),
        )
    }

    pub fn as_type_ref(&self) -> TypeRef {
        self.0
    }

    pub fn inputs<'a>(&self, ctx: &'a IrContext) -> &'a [TypeRef] {
        let (num_inputs, _) = self.counts(ctx);
        &ctx.get_type(self.0).params[..num_inputs]
    }

    pub fn results<'a>(&self, ctx: &'a IrContext) -> &'a [TypeRef] {
        let (num_inputs, num_results) = self.counts(ctx);
        &ctx.get_type(self.0).params[num_inputs..num_inputs + num_results]
    }

    /// The attributes of each input, in order; empty for an input without any.
    pub fn input_attrs<'a>(&self, ctx: &'a IrContext) -> impl Iterator<Item = &'a AttributeMap> {
        let (num_inputs, _) = self.counts(ctx);
        let data = ctx.get_type(self.0);
        (0..num_inputs).map(move |index| data.param_attrs(ctx, index))
    }

    /// The attributes of each result, in order; empty for a result without any.
    pub fn result_attrs<'a>(&self, ctx: &'a IrContext) -> impl Iterator<Item = &'a AttributeMap> {
        let (num_inputs, num_results) = self.counts(ctx);
        let data = ctx.get_type(self.0);
        (num_inputs..num_inputs + num_results).map(move |index| data.param_attrs(ctx, index))
    }

    /// Each input paired with its own attributes, for rebuilding a signature
    /// with [`func_sig_with_param_attrs`].
    pub fn inputs_with_attrs<'a>(
        &self,
        ctx: &'a IrContext,
    ) -> impl Iterator<Item = (TypeRef, &'a AttributeMap)> {
        self.inputs(ctx).iter().copied().zip(self.input_attrs(ctx))
    }

    /// Each result paired with its own attributes, for rebuilding a signature
    /// with [`func_sig_with_param_attrs`].
    pub fn results_with_attrs<'a>(
        &self,
        ctx: &'a IrContext,
    ) -> impl Iterator<Item = (TypeRef, &'a AttributeMap)> {
        self.results(ctx)
            .iter()
            .copied()
            .zip(self.result_attrs(ctx))
    }

    /// Rebuild this signature after `edit` inserts, removes, or replaces
    /// parameter/attribute pairs, so each attribute stays with its parameter.
    /// Non-reserved attributes are kept.
    pub fn rebuild(
        self,
        ctx: &mut IrContext,
        edit: impl FnOnce(&mut Vec<(TypeRef, AttributeMap)>, &mut Vec<(TypeRef, AttributeMap)>),
    ) -> FuncSig {
        let owned = |(ty, attrs): (TypeRef, &AttributeMap)| (ty, attrs.clone());
        let mut inputs: Vec<_> = self.inputs_with_attrs(ctx).map(owned).collect();
        let mut results: Vec<_> = self.results_with_attrs(ctx).map(owned).collect();
        let mut attrs = ctx.get_type(self.0).attrs.clone();
        Self::remove_reserved_attrs(ctx, &mut attrs);
        edit(&mut inputs, &mut results);
        func_sig_with_param_attrs(ctx, inputs, results, attrs)
    }

    /// The result of a signature with exactly one result.
    pub fn single_result(&self, ctx: &IrContext) -> Option<TypeRef> {
        match self.results(ctx) {
            &[result] => Some(result),
            _ => None,
        }
    }

    /// Iterate function metadata without the input/result count delimiters.
    pub fn non_reserved_attrs<'a>(
        &self,
        ctx: &'a IrContext,
    ) -> impl Iterator<Item = (crate::StringRef, &'a Attribute)> {
        ctx.get_type(self.0)
            .attrs
            .iter()
            .filter(|&(key, _)| ![NUM_INPUTS_ATTR, NUM_RESULTS_ATTR].contains(&ctx.str(key)))
    }

    /// Remove input/result count delimiters from owned function metadata before rebuilding it.
    pub fn remove_reserved_attrs(ctx: &mut crate::IrContext, attrs: &mut AttributeMap) {
        let mut attrs = attrs.view_mut(ctx);
        attrs.remove(NUM_INPUTS_ATTR);
        attrs.remove(NUM_RESULTS_ATTR);
    }

    pub fn is_resultless(&self, ctx: &IrContext) -> bool {
        self.results(ctx).is_empty()
    }

    /// The machine calling convention, or `None` if `call_conv` is malformed.
    pub fn call_conv(&self, ctx: &IrContext) -> Option<CallConv> {
        CallConv::from_attrs(ctx, &ctx.get_type(self.0).attrs)
    }

    /// Return this signature with its machine calling convention replaced.
    pub fn with_call_conv(self, ctx: &mut IrContext, call_conv: CallConv) -> Self {
        let inputs = self.inputs(ctx).to_vec();
        let results = self.results(ctx).to_vec();
        let mut attrs = ctx.get_type(self.0).attrs.clone();
        Self::remove_reserved_attrs(ctx, &mut attrs);
        call_conv.set_in(ctx, &mut attrs);
        func_sig_with_attrs(ctx, inputs, results, attrs)
    }
}

static FUNC_SIG_DEF: crate::type_def::TypeDef = crate::type_def::TypeDef::new("func.func_sig")
    .with_verifier::<FuncSig>()
    .with_asm_format::<FuncSig>();

crate::register_type_def!(&FUNC_SIG_DEF);

impl crate::asm_format::TypeAsmFormat for FuncSig {
    fn print(&self, p: &mut crate::printer::AsmPrinter<'_>) -> std::fmt::Result {
        print_signature_type(p, self.0)
    }

    fn parse(p: &mut AsmParser<'_>, name: &str) -> ParseResult<Option<TypeRef>> {
        parse_signature_type(p, name, None)
    }
}

impl crate::asm_format::SignatureCodec for FuncSig {
    fn decompose(ctx: &IrContext, ty: TypeRef) -> Option<crate::asm_format::SignatureParts<'_>> {
        Self::from_type_ref(ctx, ty)?;
        signature_codec_parts(ctx, ty)
    }

    fn build(
        p: &mut AsmParser<'_>,
        inputs: Vec<(TypeRef, AttributeMap)>,
        results: Vec<(TypeRef, AttributeMap)>,
        tail: AttributeMap,
    ) -> ParseResult<TypeRef> {
        signature_from_parts(p, "func.func_sig", inputs, results, tail, None)
    }
}

/// The type attributes the function syntax writes after the results: all
/// but the counts, and but the parameter attributes when those are
/// written after their parameters.
fn signature_tail_attrs<'a>(
    ctx: &'a IrContext,
    data: &'a crate::types::TypeData,
    inline_param_attrs: bool,
) -> impl Iterator<Item = (crate::StringRef, &'a Attribute)> {
    data.attrs.iter().filter(move |&(key, _)| {
        let key = ctx.str(key);
        key != NUM_INPUTS_ATTR
            && key != NUM_RESULTS_ATTR
            && !(inline_param_attrs && key == crate::types::PARAM_ATTRS_ATTR)
    })
}

/// Print a validated signature type as `name<(inputs) -> results>`, the
/// remaining type attributes after a comma, `, {k = v}`.
///
/// The type stores its inputs then its results as parameters, delimited by
/// [`NUM_INPUTS_ATTR`] and [`NUM_RESULTS_ATTR`], which the syntax implies and
/// does not print. Parameter attributes follow their parameter. Signature
/// types of other dialects that share this layout reuse it with
/// [`parse_signature_type`] in their
/// [`TypeAsmFormat`](crate::asm_format::TypeAsmFormat).
pub fn print_signature_type(
    p: &mut crate::printer::AsmPrinter<'_>,
    ty: TypeRef,
) -> std::fmt::Result {
    use crate::asm_format::{display_signature_param, display_signature_results, write_dict_tail};
    use itertools::Itertools as _;
    use std::fmt::Write;

    let s = p.state();
    let ctx = s.ctx();
    let data = ctx.get_type(ty);
    let parts = signature_parts(ctx, ty);

    let inputs = parts
        .inputs
        .iter()
        .map(|&(input, attrs)| display_signature_param(s, input, attrs))
        .format(", ");
    write!(
        p,
        "{}<({inputs}) -> {}",
        data.name.display(ctx),
        display_signature_results(s, &parts.results)
    )?;
    write_dict_tail(p, &parts.tail)?;
    p.write_char('>')
}

/// The inputs, results, and remaining type attributes of a validated
/// signature type that stores its inputs then its results as parameters,
/// delimited by [`NUM_INPUTS_ATTR`] and [`NUM_RESULTS_ATTR`]. Each parameter
/// carries its own attributes; malformed parameter attributes, which the
/// function form cannot spell beside their parameters, stay in the tail.
///
/// Signature types of other dialects with this layout decompose through it
/// in their [`SignatureCodec`](crate::asm_format::SignatureCodec).
pub fn signature_parts(ctx: &IrContext, ty: TypeRef) -> crate::asm_format::SignatureParts<'_> {
    static NO_ATTRS: AttributeMap = AttributeMap::new();
    let data = ctx.get_type(ty);
    let inline_param_attrs = data.validate_param_attrs(ctx).is_ok();
    let mut params = data
        .params_with_attrs(ctx)
        .map(|(param, attrs)| (param, if inline_param_attrs { attrs } else { &NO_ATTRS }));
    let inputs = params
        .by_ref()
        .take(signature_input_count(ctx, data))
        .collect();
    crate::asm_format::SignatureParts {
        inputs,
        results: params.collect(),
        tail: signature_tail_attrs(ctx, data, inline_param_attrs).collect(),
    }
}

/// [`signature_parts`] for a [`SignatureCodec`](crate::asm_format::SignatureCodec):
/// `None` when the parameter attributes are malformed, since the parser
/// reserves `param_attrs` for the attributes written beside each parameter.
pub fn signature_codec_parts(
    ctx: &IrContext,
    ty: TypeRef,
) -> Option<crate::asm_format::SignatureParts<'_>> {
    ctx.get_type(ty).validate_param_attrs(ctx).ok()?;
    Some(signature_parts(ctx, ty))
}

fn signature_input_count(ctx: &IrContext, data: &crate::types::TypeData) -> usize {
    read_count(ctx, &data.attrs, NUM_INPUTS_ATTR)
        .expect("a validated signature type stores its input count") as usize
}

/// Parse the rest of `name<(inputs) -> results>` after its opening bracket,
/// as [`print_signature_type`] writes it.
///
/// A list that does not start with `(` is not this syntax, and the parser
/// reads the generic form instead. The type attributes and the result count
/// are checked as for an operation's `signature` element.
pub fn parse_signature_type(
    p: &mut AsmParser<'_>,
    name: &str,
    max_results: Option<usize>,
) -> ParseResult<Option<TypeRef>> {
    if !p.peek().starts_with('(') {
        return Ok(None);
    }
    let inputs = p.parse_param_list()?;
    p.parse_punct("->")?;
    let results = crate::asm_format::parse_signature_results(p)?;
    let tail = crate::asm_format::parse_dict_tail(p)?;
    p.parse_punct(">")?;
    signature_from_parts(p, name, inputs, results, tail, max_results).map(Some)
}

/// Build a signature type from its parsed parts.
///
/// The syntax owns the delimiter counts, so type attributes that write them
/// are rejected, as is a result count above `max_results`.
pub fn signature_from_parts(
    p: &mut AsmParser<'_>,
    name: &str,
    inputs: Vec<(TypeRef, AttributeMap)>,
    results: Vec<(TypeRef, AttributeMap)>,
    attrs: AttributeMap,
    max_results: Option<usize>,
) -> ParseResult<TypeRef> {
    if max_results.is_some_and(|max| results.len() > max) {
        return Err(p.expected("no more results than the signature type allows"));
    }
    let view = attrs.view(p.ctx());
    if view.contains_key(NUM_INPUTS_ATTR) || view.contains_key(NUM_RESULTS_ATTR) {
        return Err(p.expected(
            "signature attributes without `num_inputs` or `num_results`, which the syntax implies",
        ));
    }
    build_signature_type(p, name, inputs, results, attrs)
}

/// The signature type `name` whose parameters are `inputs` then `results`,
/// with [`NUM_INPUTS_ATTR`] and [`NUM_RESULTS_ATTR`] added to `attrs`.
pub fn build_signature_type(
    p: &mut AsmParser<'_>,
    name: &str,
    inputs: Vec<(TypeRef, AttributeMap)>,
    results: Vec<(TypeRef, AttributeMap)>,
    mut attrs: AttributeMap,
) -> ParseResult<TypeRef> {
    let mut view = attrs.view_mut(p.ctx_mut());
    view.insert(NUM_INPUTS_ATTR, Attribute::Int(inputs.len() as i128));
    view.insert(NUM_RESULTS_ATTR, Attribute::Int(results.len() as i128));
    let mut params = inputs;
    params.extend(results);
    p.build_type(name, params, attrs)
}

impl DialectType for FuncSig {
    const DEF: &'static crate::type_def::TypeDef = &FUNC_SIG_DEF;

    fn from_type_ref(ctx: &IrContext, ty: TypeRef) -> Option<Self> {
        if !Self::matches(ctx, ty) {
            return None;
        }
        <Self as crate::type_verifier::VerifyType>::verify(ctx, ty).ok()
    }

    fn as_type_ref(&self) -> TypeRef {
        self.0
    }
}

impl From<FuncSig> for TypeRef {
    fn from(ty: FuncSig) -> Self {
        ty.0
    }
}

fn read_count(
    ctx: &crate::IrContext,
    attrs: &AttributeMap,
    name: &'static str,
) -> Result<u32, FuncSigTypeError> {
    match attrs.view(ctx).get(name) {
        None => Err(FuncSigTypeError::MissingCount(name)),
        Some(Attribute::Int(value)) => {
            u32::try_from(*value).map_err(|_| FuncSigTypeError::InvalidCount(name))
        }
        Some(_) => Err(FuncSigTypeError::InvalidCount(name)),
    }
}

/// Construct a canonical `func.func_sig` with zero or more results.
pub fn func_sig(
    ctx: &mut IrContext,
    inputs: impl IntoIterator<Item = TypeRef>,
    results: impl IntoIterator<Item = TypeRef>,
) -> FuncSig {
    func_sig_with_attrs(ctx, inputs, results, AttributeMap::new())
}

/// Construct a canonical `func.func_sig` whose inputs and results carry their
/// own attributes, stored as the type's per-parameter attributes.
///
/// A per-parameter attribute value already in `attrs` is replaced, so a caller
/// that adds, removes, or replaces parameters may pass the source signature's
/// remaining attributes unchanged.
pub fn func_sig_with_param_attrs(
    ctx: &mut IrContext,
    inputs: impl IntoIterator<Item = (TypeRef, AttributeMap)>,
    results: impl IntoIterator<Item = (TypeRef, AttributeMap)>,
    mut attrs: AttributeMap,
) -> FuncSig {
    let (inputs, input_attrs): (Vec<_>, Vec<_>) = inputs.into_iter().unzip();
    let (results, result_attrs): (Vec<_>, Vec<_>) = results.into_iter().unzip();
    match crate::types::param_attrs_attribute(input_attrs.into_iter().chain(result_attrs)) {
        Some(value) => {
            attrs
                .view_mut(ctx)
                .insert(crate::types::PARAM_ATTRS_ATTR, value);
        }
        None => {
            attrs.view_mut(ctx).remove(crate::types::PARAM_ATTRS_ATTR);
        }
    }
    func_sig_with_attrs(ctx, inputs, results, attrs)
}

/// Construct a canonical `func.func_sig` while preserving non-reserved attributes.
///
/// Per-parameter attributes in `attrs` must have one entry per input and result.
pub fn func_sig_with_attrs(
    ctx: &mut IrContext,
    inputs: impl IntoIterator<Item = TypeRef>,
    results: impl IntoIterator<Item = TypeRef>,
    mut attrs: AttributeMap,
) -> FuncSig {
    assert!(
        !attrs.view(ctx).contains_key(NUM_INPUTS_ATTR)
            && !attrs.view(ctx).contains_key(NUM_RESULTS_ATTR),
        "func.func_sig count attributes are reserved"
    );

    let inputs: Vec<_> = inputs.into_iter().collect();
    let results: Vec<_> = results.into_iter().collect();
    let num_inputs = u32::try_from(inputs.len()).expect("func.func_sig input count exceeds u32");
    let num_results = u32::try_from(results.len()).expect("func.func_sig result count exceeds u32");
    if let Err(error) =
        crate::types::normalize_param_attrs(ctx, &mut attrs, inputs.len() + results.len())
    {
        panic!("func.func_sig: {error}");
    }

    let mut builder = TypeDataBuilder::new(<FuncSig as DialectType>::NAME)
        .params(inputs)
        .params(results);
    for (key, value) in attrs {
        builder = builder.attr(key, value);
    }
    let ty = builder
        .attr(NUM_INPUTS_ATTR, Attribute::from(num_inputs))
        .attr(NUM_RESULTS_ATTR, Attribute::from(num_results))
        .intern(ctx);
    <FuncSig as crate::type_verifier::VerifyType>::verify(ctx, ty)
        .expect("func.func_sig constructor must produce a valid type")
}

impl CallLike for Call {
    fn callable_for_callee<'a>(&self, ctx: &'a IrContext) -> Callee<'a> {
        Callee::Symbol(self.callee(ctx))
    }

    fn arg_operands<'a>(&self, ctx: &'a IrContext) -> &'a [crate::ValueRef] {
        self.args(ctx)
    }
}

impl CallLike for CallIndirect {
    fn callable_for_callee<'a>(&self, ctx: &'a IrContext) -> Callee<'a> {
        Callee::Value(self.callee(ctx))
    }

    fn arg_operands<'a>(&self, ctx: &'a IrContext) -> &'a [crate::ValueRef] {
        self.args(ctx)
    }
}

impl IndirectCallLike for CallIndirect {
    fn exact_signature(&self, ctx: &crate::IrContext) -> crate::TypeRef {
        self.signature(ctx)
    }

    fn set_exact_signature(&self, ctx: &mut crate::IrContext, signature: crate::TypeRef) {
        set_signature_attr(ctx, self.op_ref(), signature);
    }
}

impl crate::ops::Verify for Func {
    /// A declaration is `private`, and a body's entry block arguments have
    /// the signature's input types.
    fn verify(&self, ctx: &crate::IrContext) -> Result<(), crate::ops::VerificationError> {
        let Some(body) = ctx.op_region(self.op_ref(), 0) else {
            if self.sym_visibility(ctx) == SymbolVisibility::Public {
                return Err("a declaration must be `private`".into());
            }
            return Ok(());
        };
        let Some(&entry) = ctx.region(body).blocks.first() else {
            return Err("body requires an entry block".into());
        };
        let signature =
            FuncSig::from_type_ref(ctx, self.r#type(ctx)).expect("schema-verified func.func_sig");
        let inputs = signature.inputs(ctx);
        let args = ctx.block_args(entry);
        if args.len() != inputs.len() {
            return Err(format!(
                "entry argument count mismatch: expected {}, found {}",
                inputs.len(),
                args.len()
            )
            .into());
        }
        if let Some(index) = args
            .iter()
            .zip(inputs)
            .position(|(&arg, &ty)| ctx.value_ty(arg) != ty)
        {
            return Err(format!("entry argument #{index} type mismatch").into());
        }
        Ok(())
    }
}

impl crate::ops::Verify for CallIndirect {
    fn verify(&self, ctx: &crate::IrContext) -> Result<(), crate::ops::VerificationError> {
        Ok(verify_typed_callee(
            ctx,
            self.callee(ctx),
            self.signature(ctx),
        )?)
    }
}

impl crate::ops::Verify for TailCallIndirect {
    fn verify(&self, ctx: &crate::IrContext) -> Result<(), crate::ops::VerificationError> {
        Ok(verify_typed_callee(
            ctx,
            self.callee(ctx),
            self.signature(ctx),
        )?)
    }
}

/// A callee whose type is a `func.func_sig` must carry that exact signature.
/// Any other callee, such as a closure whose type names a callable identity
/// rather than an entry ABI, a pointer, or a table index, is not checked.
fn verify_typed_callee(
    ctx: &crate::IrContext,
    callee: crate::ValueRef,
    signature: crate::TypeRef,
) -> Result<(), String> {
    let callee_ty = ctx.value_ty(callee);
    if FuncSig::from_type_ref(ctx, callee_ty).is_some() && callee_ty != signature {
        return Err("exact indirect signature differs from typed callee".into());
    }
    Ok(())
}

impl CallLike for TailCall {
    fn callable_for_callee<'a>(&self, ctx: &'a IrContext) -> Callee<'a> {
        Callee::Symbol(self.callee(ctx))
    }

    fn arg_operands<'a>(&self, ctx: &'a IrContext) -> &'a [crate::ValueRef] {
        self.args(ctx)
    }
}

impl CallLike for TailCallIndirect {
    fn callable_for_callee<'a>(&self, ctx: &'a IrContext) -> Callee<'a> {
        Callee::Value(self.callee(ctx))
    }

    fn arg_operands<'a>(&self, ctx: &'a IrContext) -> &'a [crate::ValueRef] {
        self.args(ctx)
    }
}

impl IndirectCallLike for TailCallIndirect {
    fn exact_signature(&self, ctx: &crate::IrContext) -> crate::TypeRef {
        self.signature(ctx)
    }

    fn set_exact_signature(&self, ctx: &mut crate::IrContext, signature: crate::TypeRef) {
        set_signature_attr(ctx, self.op_ref(), signature);
    }
}

impl CallableExit for Return {
    fn returns_to_caller(&self, _ctx: &crate::IrContext) -> bool {
        true
    }
}

impl CallableExit for TailCall {
    fn verify_callable_exit(
        &self,
        ctx: &crate::IrContext,
    ) -> Result<(), ControlFlowInterfaceError> {
        if ctx
            .op_attrs(self.op_ref())
            .get_symbol_ref("callee")
            .is_some()
        {
            Ok(())
        } else {
            Err(ControlFlowInterfaceError::new(
                "func.tail_call CallableExit requires a callee symbol",
            ))
        }
    }
}

impl CallableExit for TailCallIndirect {
    fn verify_callable_exit(
        &self,
        ctx: &crate::IrContext,
    ) -> Result<(), ControlFlowInterfaceError> {
        if ctx.op_operands(self.op_ref()).is_empty() {
            return Err(ControlFlowInterfaceError::new(
                "func.tail_call_indirect CallableExit requires a callee operand",
            ));
        }
        match ctx.op_attrs(self.op_ref()).get("signature") {
            None => Ok(()),
            Some(Attribute::Type(signature))
                if FuncSig::from_type_ref(ctx, *signature).is_some() =>
            {
                Ok(())
            }
            Some(_) => Err(ControlFlowInterfaceError::new(
                "func.tail_call_indirect CallableExit has an invalid exact signature",
            )),
        }
    }
}

impl CallableExit for Unreachable {
    fn verify_callable_exit(
        &self,
        ctx: &crate::IrContext,
    ) -> Result<(), ControlFlowInterfaceError> {
        if ctx.op_operands(self.op_ref()).is_empty() {
            Ok(())
        } else {
            Err(ControlFlowInterfaceError::new(
                "func.unreachable CallableExit must not have operands",
            ))
        }
    }
}

impl CallableExit for Trap {}

fn set_signature_attr(ctx: &mut crate::IrContext, op: crate::OpRef, signature: crate::TypeRef) {
    debug_assert!(FuncSig::from_type_ref(ctx, signature).is_some());
    ctx.op_attrs_mut(op).insert(
        INDIRECT_CALL_SIGNATURE_ATTR,
        crate::Attribute::Type(signature),
    );
}

/// Remove the `func`-owned exact-signature attribute from copied metadata.
pub fn remove_indirect_call_signature(
    ctx: &mut crate::IrContext,
    attributes: &mut crate::AttributeMap,
) {
    attributes
        .view_mut(ctx)
        .remove(INDIRECT_CALL_SIGNATURE_ATTR);
}

impl Func {
    /// Return the function body when this declaration has one.
    pub fn body_if_present(&self, ctx: &crate::IrContext) -> Option<crate::RegionRef> {
        ctx.op_region(self.op_ref(), 0)
    }
}

impl crate::op_interface::CallableOwner for Func {
    fn callable_signature(
        &self,
        ctx: &crate::IrContext,
        _: crate::refs::RegionRef,
    ) -> Option<crate::dialect::func::FuncSig> {
        ctx.op_attrs(self.op_ref())
            .get_type("type")
            .and_then(|ty| crate::dialect::func::FuncSig::from_type_ref(ctx, ty))
    }
}
/// A `public` function can be referenced from outside the module, so it is
/// kept. A `private` one, which every declaration is, goes once nothing
/// uses it.
impl op_interface::SymbolDefinition for Func {
    fn is_discardable(&self, ctx: &IrContext) -> bool {
        self.sym_visibility(ctx) == SymbolVisibility::Private
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SymbolPath;
    use crate::op_interface::{Callee, DynCallLike, DynCallableExit, DynIndirectCallLike};
    use crate::ops::DialectOp;
    use crate::parser::parse_test_module;

    /// The parameter count, the attribute count of each parameter, and the
    /// input and result counts of a signature type.
    fn signature_layout(text: &str) -> (Vec<usize>, i128, i128, usize) {
        let mut ctx = crate::IrContext::new();
        let ty = crate::parser::parse_type(&mut ctx, text).expect("signature should parse");
        let data = ctx.get_type(ty);
        let params = data
            .params_with_attrs(&ctx)
            .map(|(_, attrs)| attrs.len())
            .collect();
        let count = |key| match ctx.type_attrs(ty).get(key) {
            Some(Attribute::Int(count)) => *count,
            other => panic!("expected integer `{key}`, got {other:?}"),
        };
        let attrs = ctx
            .type_attrs(ty)
            .iter()
            .filter(|(key, _)| *key != crate::types::PARAM_ATTRS_ATTR)
            .count();
        (
            params,
            count(NUM_INPUTS_ATTR),
            count(NUM_RESULTS_ATTR),
            attrs,
        )
    }

    #[test]
    fn signature_syntax_parses_into_the_generic_form() {
        let (params, inputs, results, attrs) = signature_layout(
            "func.func_sig<(core.i32 {a = @x}, core.ptr) -> (core.i64 {b = @y}), {call_conv = \"tail\"}>",
        );
        assert_eq!(params, [1, 0, 1]);
        assert_eq!((inputs, results), (2, 1));
        assert_eq!(attrs, 3);
    }

    #[test]
    fn signature_syntax_counts_empty_and_multiple_results() {
        let (params, _, results, _) = signature_layout("func.func_sig<(core.i32) -> ()>");
        assert_eq!(params.len(), 1);
        assert_eq!(results, 0);

        let (params, inputs, results, _) =
            signature_layout("wasm.func_sig<() -> (core.i32, core.i64)>");
        assert_eq!(params.len(), 2);
        assert_eq!((inputs, results), (0, 2));
    }

    #[test]
    fn visibility_is_a_keyword_before_the_name_and_public_is_not_written() {
        let input = r#"core.module @test {
  func.func private @helper(%0: core.i32) -> core.i32 {
    func.return %0
  }
  func.func public @exported() -> core.nil {
    func.unreachable
  }
  func.func private @declared(%0: core.i32) -> core.i32
  "func.func"() {sym_name = "generic", sym_visibility = "private", type = func.func_sig<() -> ()>}
  "func.func"() {sym_name = "generic_public", sym_visibility = "public", type = func.func_sig<() -> ()>}
}"#;
        let mut ctx = crate::IrContext::new();
        let module = parse_test_module(&mut ctx, input);

        let visibilities: Vec<_> = module
            .ops(&ctx)
            .iter()
            .map(|&op| {
                Func::from_op(&ctx, op)
                    .expect("a function")
                    .sym_visibility(&ctx)
            })
            .collect();
        assert_eq!(
            visibilities,
            [
                SymbolVisibility::Private,
                SymbolVisibility::Public,
                SymbolVisibility::Private,
                SymbolVisibility::Private,
                SymbolVisibility::Public,
            ]
        );

        assert_eq!(
            module.op().display(&ctx).to_string(),
            r#"core.module @test {
  func.func private @helper(%0: core.i32) -> core.i32 {
      func.return %0
  }
  func.func @exported() -> core.nil {
      func.unreachable
  }
  func.func private @declared(%arg0: core.i32) -> core.i32
  func.func private @generic()
  func.func @generic_public()
}
"#
        );
    }

    #[test]
    fn visibility_keyword_rejects_another_word() {
        let mut ctx = crate::IrContext::new();
        let error = crate::parser::parse_module(
            &mut ctx,
            "core.module @test {\n  func.func nested @f() -> core.nil\n}",
        )
        .expect_err("`nested` is not a visibility");
        assert!(
            error
                .to_string()
                .contains("expected keyword, found `nested`"),
            "{error}"
        );
    }

    #[test]
    fn signature_generic_spelling_round_trips_to_the_custom_syntax() {
        let input = r#"core.module @test {
  !generic = func.func_sig<core.i32 {a = 1}, core.i64, {num_inputs = 1, num_results = 1}>
}"#;
        let mut ctx = crate::IrContext::new();
        let module = parse_test_module(&mut ctx, input);
        let printed = module.op().display(&ctx).to_string();
        assert!(
            printed.contains("!generic = func.func_sig<(core.i32 {a = 1}) -> core.i64>"),
            "{printed}"
        );
    }

    #[test]
    fn call_conv_is_a_signature_attribute_that_round_trips() {
        let input = r#"core.module @test {
  func.func @transfer(%callee: func.func_sig<(core.i32) -> (), {call_conv = "tail"}>, %value: core.i32) -> (), {call_conv = "tail"} {
    func.tail_call_indirect %callee(%value) : (core.i32) -> (), {call_conv = "tail"}
  }
}"#;
        let mut ctx = crate::IrContext::new();
        let module = parse_test_module(&mut ctx, input);
        let function = Func::from_op(&ctx, module.ops(&ctx)[0]).expect("function");
        let signature = FuncSig::from_type_ref(&ctx, function.r#type(&ctx)).expect("signature");
        assert_eq!(signature.call_conv(&ctx), Some(CallConv::Tail));

        let printed = module.op().display(&ctx).to_string();
        assert!(printed.contains("call_conv = \"tail\""), "{printed}");
        let mut reparsed_ctx = crate::IrContext::new();
        let reparsed = parse_test_module(&mut reparsed_ctx, &printed);
        assert_eq!(reparsed.op().display(&reparsed_ctx).to_string(), printed);
    }

    #[test]
    fn with_call_conv_changes_type_identity_and_preserves_the_rest() {
        let mut ctx = crate::IrContext::new();
        let i32_ty = TypeDataBuilder::new("core.i32").intern(&mut ctx);
        let mut attrs = AttributeMap::new();
        attrs
            .view_mut(&mut ctx)
            .insert("note", Attribute::SymbolRef(SymbolPath::new(["kept"])));
        let platform = func_sig_with_attrs(&mut ctx, [i32_ty], [], attrs);
        assert_eq!(platform.call_conv(&ctx), Some(CallConv::Platform));

        let tail = platform.with_call_conv(&mut ctx, CallConv::Tail);
        assert_ne!(tail, platform);
        assert_eq!(tail.call_conv(&ctx), Some(CallConv::Tail));
        assert_eq!(tail.inputs(&ctx), [i32_ty]);
        assert!(tail.results(&ctx).is_empty());
        assert!(
            tail.non_reserved_attrs(&ctx)
                .any(|(key, _)| ctx.str(key) == "note")
        );
        assert_eq!(tail.with_call_conv(&mut ctx, CallConv::Platform), platform);
    }

    #[test]
    fn inserting_a_parameter_moves_parameter_attributes_with_their_parameters() {
        let mut ctx = crate::IrContext::new();
        let i32_ty = TypeDataBuilder::new("core.i32").intern(&mut ctx);
        let ptr_ty = crate::dialect::core::Ptr::params()
            .intern(&mut ctx)
            .as_type_ref();
        let marked = AttributeMap::from_entries(
            &mut ctx,
            [("k", Attribute::SymbolRef(SymbolPath::new(["v"])))],
        );
        let source = func_sig_with_param_attrs(
            &mut ctx,
            [(i32_ty, marked.clone())],
            [(i32_ty, AttributeMap::new())],
            AttributeMap::new(),
        );

        let rebuilt = source.rebuild(&mut ctx, |inputs, _| {
            inputs.insert(0, (ptr_ty, AttributeMap::new()));
        });

        assert_eq!(rebuilt.inputs(&ctx), [ptr_ty, i32_ty]);
        assert!(
            rebuilt
                .inputs_with_attrs(&ctx)
                .eq([(ptr_ty, &AttributeMap::new()), (i32_ty, &marked)])
        );
        assert!(
            rebuilt
                .results_with_attrs(&ctx)
                .eq([(i32_ty, &AttributeMap::new())])
        );
    }

    #[test]
    fn malformed_call_conv_is_reported_rather_than_defaulted() {
        let mut ctx = crate::IrContext::new();
        let mut attrs = AttributeMap::new();
        let fast = ctx.string_attr("fast");
        attrs.view_mut(&mut ctx).insert(CALL_CONV_ATTR, fast);
        let signature = func_sig_with_attrs(&mut ctx, [], [], attrs);
        assert_eq!(signature.call_conv(&ctx), None);
    }

    #[test]
    fn indirect_signature_is_declared_and_round_trips() {
        let input = r#"core.module @test {
  func.func @run(%callee: func.func_sig<(core.i32) -> core.i32>, %value: core.i32) -> core.i32 {
    %result = func.call_indirect %callee(%value) : (core.i32) -> core.i32
    func.return %result
  }
}"#;
        let mut ctx = crate::IrContext::new();
        let module = parse_test_module(&mut ctx, input);
        let function = Func::from_op(&ctx, ctx.block(module.first_block(&ctx).unwrap()).ops[0])
            .expect("function");
        let body = function.body_if_present(&ctx).expect("function body");
        let call = CallIndirect::from_op(&ctx, ctx.block(ctx.region(body).blocks[0]).ops[0])
            .expect("indirect call");
        assert!(
            FuncSig::from_type_ref(&ctx, call.signature(&ctx)).is_some(),
            "declared signature"
        );

        let printed = module.op().display(&ctx).to_string();
        assert!(
            printed.contains("func.call_indirect %0(%1) : (core.i32) -> core.i32"),
            "{printed}"
        );
        assert!(!printed.contains("func.indirect_call_signature"));
    }

    #[test]
    fn indirect_call_signature_recognizes_only_indirect_calls() {
        let mut ctx = crate::IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func @ordinary(%callee: func.func_sig<(core.i32) -> core.i32>, %value: core.i32) -> core.i32 {
    %result = func.call_indirect %callee(%value) : (core.i32) -> core.i32
    func.return %result
  }
  func.func @tail(%callee: func.func_sig<(core.i32) -> core.nil>, %value: core.i32) -> core.nil {
    func.tail_call_indirect %callee(%value) : (core.i32) -> core.nil
  }
  func.func @direct() -> core.nil {
    func.return
  }
}"#,
        );

        let functions = module.ops(&ctx);
        let ordinary = Func::from_op(&ctx, functions[0]).expect("ordinary function");
        let tail = Func::from_op(&ctx, functions[1]).expect("tail function");
        let direct = Func::from_op(&ctx, functions[2]).expect("direct function");
        let ordinary_op = ctx
            .block(ctx.region(ordinary.body_if_present(&ctx).unwrap()).blocks[0])
            .ops[0];
        let tail_op = ctx
            .block(ctx.region(tail.body_if_present(&ctx).unwrap()).blocks[0])
            .ops[0];
        let direct_op = ctx
            .block(ctx.region(direct.body_if_present(&ctx).unwrap()).blocks[0])
            .ops[0];

        for op in [ordinary_op, tail_op] {
            let indirect = DynIndirectCallLike::get(&ctx, op).expect("indirect call");
            assert!(FuncSig::from_type_ref(&ctx, indirect.exact_signature(&ctx)).is_some());
            let call = DynCallLike::get(&ctx, op).expect("call");
            let operands = ctx.op_operands(op);
            assert_eq!(call.callable_for_callee(&ctx), Callee::Value(operands[0]));
            assert_eq!(call.arg_operands(&ctx), &operands[1..]);
        }
        assert!(DynIndirectCallLike::get(&ctx, direct_op).is_none());
        let direct = DynCallLike::get(&ctx, direct_op);
        assert!(direct.is_none(), "func.return is not a call");
    }

    #[test]
    fn callable_exit_rejects_wrong_kind_indirect_tail_signature() {
        let mut ctx = crate::IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func @tail(%callee: func.func_sig<() -> ()>) {
    "func.tail_call_indirect"(%callee)
  }
}"#,
        );
        let function = Func::from_op(&ctx, module.ops(&ctx)[0]).expect("tail function");
        let tail = ctx.block(ctx.region(function.body(&ctx)).blocks[0]).ops[0];
        ctx.op_attrs_mut(tail)
            .insert("signature", Attribute::Int(0));

        assert!(DynCallableExit::prove(&ctx, tail).is_err());
    }

    #[test]
    fn only_exits_that_do_not_return_prove_without_return() {
        let mut ctx = crate::IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func @tail() {
    func.tail_call @tail() : () -> ()
  }
  func.func @indirect(%k: func.func_sig<() -> ()>) {
    func.tail_call_indirect %k() : () -> ()
  }
  func.func @trap() {
    func.trap "oob"
  }
  func.func @unreachable() {
    func.unreachable
  }
  func.func @ret() {
    func.return
  }
  func.func @other() {
    "test.exit"()
  }
}"#,
        );
        let answers: Vec<_> = module
            .ops(&ctx)
            .iter()
            .map(|&op| {
                let function = Func::from_op(&ctx, op).expect("function");
                let exit = *ctx
                    .block(ctx.region(function.body(&ctx)).blocks[0])
                    .ops
                    .last()
                    .expect("exit");
                (
                    DynCallableExit::prove(&ctx, exit).is_ok(),
                    DynCallableExit::prove_without_return(&ctx, exit).is_ok(),
                )
            })
            .collect();
        assert_eq!(
            answers,
            [
                (true, true),
                (true, true),
                (true, true),
                (true, true),
                (true, false),
                (false, false),
            ]
        );
    }
}

#[cfg(test)]
mod result_list_tests {
    use super::*;
    use crate::IrContext;
    use crate::SymbolPath;
    use crate::dialect::core;
    use crate::ops::VariadicResults as _;
    use crate::parser::parse_module;
    use crate::rewrite::Module;
    use crate::validation::validate_all;

    #[test]
    fn function_assembly_preserves_arity_and_type_attributes() {
        for inputs in ["", "%x: core.i32, %y: core.i64"] {
            for result in ["", " -> core.nil"] {
                for body in ["", " { func.unreachable }"] {
                    let input =
                        format!("core.module @m {{ func.func @f({inputs}){result}{body} }}");
                    let mut ctx = IrContext::new();
                    let op = parse_module(&mut ctx, &input).unwrap();
                    let printed = op.display(&ctx).to_string();
                    let copy = parse_module(&mut ctx, &printed).unwrap();
                    let a = Module::new(&ctx, op).unwrap().ops(&ctx)[0];
                    let b = Module::new(&ctx, copy).unwrap().ops(&ctx)[0];
                    assert_eq!(
                        ctx.op_attrs(a).get_type("type"),
                        ctx.op_attrs(b).get_type("type")
                    );
                    assert_eq!(copy.display(&ctx).to_string(), printed);
                }
            }
        }
        for input in [
            "core.module @m { \"func.func\"() {sym_name = \"f\", type = func.func_sig<(core.i32) -> (), {tag = @kept, nested = [core.i64]}>} }",
            "core.module @m { func.func @f(%x: core.i32) -> (), {tag = @kept, nested = [core.i64]} { func.return } }",
        ] {
            let mut ctx = IrContext::new();
            let op = parse_module(&mut ctx, input).unwrap();
            let printed = op.display(&ctx).to_string();
            assert!(printed.contains("tag = @kept"), "{printed}");
            let copy = parse_module(&mut ctx, &printed).unwrap();
            let a = Module::new(&ctx, op).unwrap().ops(&ctx)[0];
            let b = Module::new(&ctx, copy).unwrap().ops(&ctx)[0];
            assert_eq!(
                ctx.op_attrs(a).get_type("type"),
                ctx.op_attrs(b).get_type("type")
            );
        }
        let mut ctx = IrContext::new();
        assert!(
            parse_module(
                &mut ctx,
                "core.module @m { func.func @f() attributes {type = func.func_sig<() -> core.nil>} }"
            )
            .is_err()
        );
    }

    #[test]
    fn call_constructors_support_zero_and_one_results() {
        let mut ctx = IrContext::new();
        let module = crate::parser::parse_test_module(&mut ctx, "core.module @m {}");
        let loc = ctx.op(module.op()).location;
        let nil = core::Nil::params().intern(&mut ctx).as_type_ref();
        for results in [vec![], vec![nil]] {
            let signature = func_sig(&mut ctx, [], results.clone()).as_type_ref();
            let callee = Constant::operands()
                .value(SymbolPath::new(["f"]))
                .results(signature)
                .build(&mut ctx, loc)
                .result(&ctx);
            let direct = Call::operands([])
                .callee(SymbolPath::new(["f"]))
                .results(results.clone())
                .build(&mut ctx, loc);
            let indirect = CallIndirect::operands(callee, [])
                .signature(signature)
                .build(&mut ctx, loc);
            assert_eq!(ctx.op_result_types(direct.op_ref()), results);
            assert_eq!(ctx.op_result_types(indirect.op_ref()), results);
            assert_eq!(direct.single_result(&ctx).is_some(), results.len() == 1);
        }
    }

    fn verify(input: &str) -> String {
        let mut ctx = IrContext::new();
        let module = crate::parser::parse_test_module(&mut ctx, input);
        validate_all(&ctx, module, &mut Default::default()).to_string()
    }

    #[test]
    fn complete_call_return_and_tail_contracts() {
        let valid = "core.module @m {
          func.func private @sink(%x: core.i32)
          func.func private @value(%x: core.i32) -> core.i32
          func.func @run(%k: func.func_sig<(core.i32) -> ()>, %x: core.i32) {
            func.call @sink(%x) : (core.i32) -> ()
            func.call_indirect %k(%x) : (core.i32) -> ()
            %r = func.call @value(%x) : (core.i32) -> core.i32
            func.return
          }
          func.func @tail(%x: core.i32) { func.tail_call @sink(%x) : (core.i32) -> () }
          func.func @logical(%k: func.func_sig<(core.i32) -> core.never>, %x: core.i32) -> core.never {
            func.tail_call_indirect %k(%x) : (core.i32) -> core.never
          }
          func.func @one(%k: func.func_sig<(core.i32) -> core.i32>, %x: core.i32) -> core.i32 {
            %r = func.call_indirect %k(%x) : (core.i32) -> core.i32
            func.return %r
          }
        }";
        assert_eq!(verify(valid), "validation passed");
        for (old, new, expected) in [
            (
                "func.call @sink(%x) : (core.i32) -> ()",
                "%bad = func.call @sink(%x) : (core.i32) -> core.nil",
                "call result list mismatch",
            ),
            (
                "func.call @sink(%x) : (core.i32) -> ()",
                "func.call @sink() : () -> ()",
                "call argument count mismatch",
            ),
            ("func.return %r", "func.return", "return count mismatch"),
            (
                "func.return %r",
                "func.return %k",
                "return #0 type mismatch",
            ),
            (
                "@tail(%x: core.i32)",
                "@tail(%x: core.i32) -> core.nil",
                "tail caller/callee result lists differ",
            ),
            (
                "func.call_indirect %k(%x) : (core.i32) -> ()",
                "func.call_indirect %k(%x) : (core.i64) -> ()",
                "expected S::Inputs = (core.i64), found (core.i32)",
            ),
        ] {
            let text = verify(&valid.replace(old, new));
            assert!(text.contains(expected), "{expected}: {text}");
        }
        let order = "core.module @m { func.func private @f(%a: core.i32, %b: core.i64) func.func @g(%a: core.i32, %b: core.i64) { func.call @f(%b, %a) : (core.i64, core.i32) -> () func.return } }";
        let errors = verify(order);
        assert!(
            errors.contains("call argument #0 type mismatch"),
            "{errors}"
        );
        assert!(
            errors.contains("call argument #1 type mismatch"),
            "{errors}"
        );
    }

    #[test]
    fn a_declaration_must_be_private() {
        assert_eq!(
            verify("core.module @m { func.func private @f(%x: core.i32) }"),
            "validation passed"
        );
        let errors = verify("core.module @m { func.func @f(%x: core.i32) }");
        assert!(
            errors.contains("a declaration must be `private`"),
            "{errors}"
        );
        let errors = verify("core.module @m { func.func public @f(%x: core.i32) }");
        assert!(
            errors.contains("a declaration must be `private`"),
            "{errors}"
        );
        assert_eq!(
            verify("core.module @m { func.func @f() { func.return } }"),
            "validation passed"
        );
    }
}

#[cfg(test)]
mod owner_identity_tests {
    #[test]
    fn operation_name_and_type_attribute_do_not_establish_ownership() {
        let mut ctx = crate::IrContext::new();
        let module = crate::parser::parse_test_module(
            &mut ctx,
            "core.module @m {
          func.func @f(%k: func.func_sig<() -> core.never>) -> core.never {
            \"test.lambda\"() ({ func.tail_call_indirect %k() : () -> core.never }) {type = func.func_sig<() -> core.nil>}
            func.unreachable
          }
        }",
        );
        let result = crate::validation::validate_all(&ctx, module, &mut Default::default());
        assert!(result.is_ok(), "{result}");
    }

    #[test]
    fn missing_runtime_symbols_do_not_hide_known_invalid_declarations() {
        for declaration in [
            "func.func private @f() func.func private @f()",
            "\"test.object\"() {sym_name = \"f\"}",
        ] {
            let mut ctx = crate::IrContext::new();
            let input = format!(
                "core.module @m {{ {declaration} func.func @run() {{ func.call @runtime() : () -> () func.call @f() : () -> () func.return }} }}"
            );
            let module = crate::parser::parse_test_module(&mut ctx, &input);
            let result = crate::validation::validate_all(&ctx, module, &mut Default::default());
            assert!(
                result
                    .to_string()
                    .contains("uniquely resolved valid callable"),
                "{result}"
            );
        }
    }
}

#[cfg(test)]
mod normal_validation_regressions {
    use super::Func;
    use crate::ops::DialectOp;
    use crate::parser::parse_test_module;

    #[test]
    fn normal_validation_rejects_known_contract_mismatches() {
        for (body, expected) in [
            (
                "%a = func.call @pair() : () -> core.i32\nfunc.return",
                "call result list mismatch",
            ),
            (
                "%a = func.call @sink() : () -> core.i32\nfunc.return",
                "call result list mismatch",
            ),
            ("func.return %k", "return count mismatch"),
        ] {
            let mut ctx = crate::IrContext::new();
            let input = format!(
                "core.module @m {{ func.func @sink() func.func @pair() -> (core.i32, core.i32) func.func @run(%k: func.func_sig<() -> ()>) {{ func.call @runtime() : () -> () {body} }} }}"
            );
            let module = crate::parser::parse_test_module(&mut ctx, &input);
            let result = crate::validation::validate_all(&ctx, module, &mut Default::default());
            assert!(
                result.to_string().contains(expected),
                "{expected}: {result}"
            );
        }
    }

    #[test]
    fn function_body_entry_must_take_the_signature_inputs() {
        let verify = |body: &str| {
            let input = format!(
                "core.module @m {{\n  \"func.func\"() ({body}) \
                 {{sym_name = \"f\", type = func.func_sig<(core.i32) -> ()>}}\n}}"
            );
            let mut ctx = crate::IrContext::new();
            let module = parse_test_module(&mut ctx, &input);
            let func = module.ops(&ctx)[0];
            Func::DEF
                .verify(&ctx, func)
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            verify("{\n  ^bb0(%a: core.i32):\n    func.return\n  }"),
            Vec::<String>::new()
        );
        assert_eq!(
            verify("{\n  ^bb0(%a: core.i64):\n    func.return\n  }"),
            ["entry argument #0 type mismatch"]
        );
        assert_eq!(
            verify("{\n  ^bb0:\n    func.return\n  }"),
            ["entry argument count mismatch: expected 1, found 0"]
        );
        assert_eq!(verify("{\n  }"), ["body requires an entry block"]);
    }

    #[test]
    fn malformed_explicit_custom_function_type_is_rejected() {
        let mut ctx = crate::IrContext::new();
        let error = crate::parser::parse_module(
            &mut ctx,
            "core.module @m { func.func @f() attributes {type = 1} }",
        )
        .unwrap_err();
        assert!(
            error
                .message
                .contains("without the attributes the format writes"),
            "{error}"
        );
    }
}
