//! Arena-based clif dialect.

use crate::attr_kind::Bytes;
use crate::attr_kind::SymbolRef;
use crate::attr_kind::SymbolVisibility;
use crate::dialect::arith;
use crate::dialect::core::{I8, I32, IntegerLike};
use crate::op_flag::{IsolatedFromAbove, NoTerminator, Terminator};
use crate::op_interface::{CallLike, Callee, IndirectCallLike};
use crate::ops::{DialectOp, DialectType};
use crate::transforms::canonicalize::{
    ConstantLike, ConstantMaterializer, Fold, FoldResult, canonical_int_of_type, const_int_value,
};
use crate::types::{Attribute, AttributeMap, Location, TypeDataBuilder};
use crate::{IrContext, ValueRef};
use itertools::Itertools;
use rustc_hash::FxHashSet as HashSet;

crate::attr_kind::keyword_kind! {
    /// The condition of `clif.icmp`, Cranelift's `IntCC`.
    pub enum IntCond {
        Eq = "eq",
        Ne = "ne",
        Slt = "slt",
        Sle = "sle",
        Sgt = "sgt",
        Sge = "sge",
        Ult = "ult",
        Ule = "ule",
        Ugt = "ugt",
        Uge = "uge",
    }
}

crate::attr_kind::keyword_kind! {
    /// The condition of `clif.fcmp`, the ordered comparisons and unordered
    /// inequality of Cranelift's `FloatCC`.
    pub enum FloatCond {
        Eq = "eq",
        Ne = "ne",
        Lt = "lt",
        Le = "le",
        Gt = "gt",
        Ge = "ge",
    }
}

impl From<arith::CmpiPredicate> for IntCond {
    fn from(predicate: arith::CmpiPredicate) -> Self {
        use arith::CmpiPredicate as P;
        match predicate {
            P::Eq => Self::Eq,
            P::Ne => Self::Ne,
            P::Slt => Self::Slt,
            P::Sle => Self::Sle,
            P::Sgt => Self::Sgt,
            P::Sge => Self::Sge,
            P::Ult => Self::Ult,
            P::Ule => Self::Ule,
            P::Ugt => Self::Ugt,
            P::Uge => Self::Uge,
        }
    }
}

impl From<arith::CmpfPredicate> for FloatCond {
    fn from(predicate: arith::CmpfPredicate) -> Self {
        use arith::CmpfPredicate as P;
        match predicate {
            P::Oeq => Self::Eq,
            P::Une => Self::Ne,
            P::Olt => Self::Lt,
            P::Ole => Self::Le,
            P::Ogt => Self::Gt,
            P::Oge => Self::Ge,
        }
    }
}

#[trunk_ir::dialect]
mod clif {
    /// A native function `sym_name` of signature `type`, or its declaration
    /// when it has no body.
    ///
    /// ```text
    /// clif.func private @f(%a: core.i32) -> core.i32, {call_conv = "tail"} {
    ///     clif.return %a
    /// }
    /// ```
    ///
    /// - **Shape:** the attributes `sym_name` and `type`, a
    ///   `clif.func_sig`, the keyword attribute `sym_visibility` (`public`
    ///   or `private`, `public` by default), and the optional region
    ///   `body`. The visibility is written before the name, and `public`
    ///   is not written.
    /// - **Verification:** a declaration is `private`.
    /// - **Symbol:** a `public` definition is exported under its link name,
    ///   `link_name` or else `sym_name`, and a `private` one has local
    ///   linkage. A declaration is an external binding linked by its link
    ///   name (`design/cranelift-backend.md`, "Bodyless 선언의 바인딩").
    /// - **Convention:** the machine calling convention is the signature's
    ///   `call_conv`, whatever the visibility (`design/ir.md`,
    ///   "`clif.func_sig` 네이티브 호출 계약").
    #[verify]
    #[asm_format(sym_visibility symbol(sym_name) signature(r#type, body) attr_dict region(body))]
    #[flags(IsolatedFromAbove)]
    fn func<S: FuncSig>(
        sym_name: Attr<String>,
        r#type: Attr<TypeOf<S>>,
        #[default(SymbolVisibility::Public)] sym_visibility: Attr<SymbolVisibility>,
    ) {
        #[region(body?)]
        {}
    }

    /// A module-local data object that `symbol_addr` can reference, holding
    /// `bytes` when the program starts. It is read-only unless `writable`,
    /// which places it where the program may store into it, as a static RC
    /// object's refcount needs (`design/rc.md` § "정적 객체").
    ///
    /// The optional `relocs` region lists `func_reloc` declarations, like
    /// cranelift-module's `DataDescription::function_relocs`. Their
    /// pointer-width ranges must fit in `bytes` and must not overlap;
    /// emission checks both against the target pointer width.
    #[verify]
    ///
    /// ```text
    /// clif.data @table(b"\0\0\0\0\0\0\0\0") align 8 {
    ///   clif.func_reloc @f at 0
    /// }
    /// clif.data @cell(b"\0\0\0\0") align 4 attributes {writable = true}
    /// ```
    #[flags(NoTerminator)]
    #[asm_format(symbol(sym_name) "(" bytes ")" "align" align attr_dict region(relocs))]
    fn data(
        sym_name: Attr<String>,
        bytes: Attr<Bytes>,
        align: Attr<u32>,
        #[default(false)] writable: Attr<bool>,
    ) {
        #[region(relocs?)]
        {}
    }

    /// Asks the linker to write the address of `func` over the pointer-sized
    /// bytes at `offset` of the enclosing `data`. Only a `data` region holds it.
    #[verify]
    #[asm_format(func "at" offset attr_dict)]
    fn func_reloc(offset: Attr<u32>, func: Attr<SymbolRef>) {}

    #[implements(CallLike)]
    #[asm_format(callee "(" args ")" attr_dict ":" functional_type(args, results))]
    fn call(callee: Attr<SymbolRef>, args: Variadic<_>) -> Variadic<_> {}

    #[verify]
    #[asm_format(callee "(" args ")" attr_dict ":" signature(sig))]
    #[implements(CallLike, IndirectCallLike)]
    fn call_indirect<S: FuncSig>(
        sig: Attr<TypeOf<S>>,
        callee: Value<_>,
        args: Values<S::Inputs>,
    ) -> Variadic<_> {
    }

    #[flags(Terminator)]
    #[asm_format(values attr_dict_bare)]
    fn r#return(values: Variadic<_>) {}

    // Constants
    /// An integer constant, Cranelift's `iconst`. The immediate holds the
    /// bits of the result's integer type, read signed or unsigned: `-1`
    /// and `255` are the same `core.i8`. The native emitter stores the
    /// immediate as written in the result's Cranelift type, which for a
    /// `core.i1` is `I8`, so a one-bit true is written `1`.
    ///
    /// As a `ConstantLike`, it reports the canonical form of its value
    /// (`transforms::canonicalize::canonical_int`), sign-extended from the
    /// width, so `clif.iconst 1 : core.i1` reads `-1`.
    ///
    /// ```text
    /// %c = clif.iconst 200 : core.i8
    /// ```
    #[implements(ConstantLike)]
    #[asm_format(attr_dict_bare value ":" type(result))]
    fn iconst(value: Attr<i64>) -> Value<_> {}

    #[asm_format(attr_dict_bare value ":" type(result))]
    fn f32const(value: Attr<f32>) -> Value<_> {}

    #[asm_format(attr_dict_bare value ":" type(result))]
    fn f64const(value: Attr<f64>) -> Value<_> {}

    // Integer arithmetic
    #[implements(Fold)]
    #[asm_format(lhs "," rhs attr_dict_bare ":" type(result))]
    fn iadd(lhs: Value<_>, rhs: Value<_>) -> Value<_> {}
    #[implements(Fold)]
    #[asm_format(lhs "," rhs attr_dict_bare ":" type(result))]
    fn isub(lhs: Value<_>, rhs: Value<_>) -> Value<_> {}
    #[implements(Fold)]
    #[asm_format(lhs "," rhs attr_dict_bare ":" type(result))]
    fn imul(lhs: Value<_>, rhs: Value<_>) -> Value<_> {}
    #[asm_format(lhs "," rhs attr_dict_bare ":" type(result))]
    fn sdiv(lhs: Value<_>, rhs: Value<_>) -> Value<_> {}
    #[asm_format(lhs "," rhs attr_dict_bare ":" type(result))]
    fn udiv(lhs: Value<_>, rhs: Value<_>) -> Value<_> {}
    #[asm_format(lhs "," rhs attr_dict_bare ":" type(result))]
    fn srem(lhs: Value<_>, rhs: Value<_>) -> Value<_> {}
    #[asm_format(lhs "," rhs attr_dict_bare ":" type(result))]
    fn urem(lhs: Value<_>, rhs: Value<_>) -> Value<_> {}
    #[asm_format(operand attr_dict_bare ":" type(result))]
    fn ineg(operand: Value<_>) -> Value<_> {}

    // Float arithmetic
    #[asm_format(lhs "," rhs attr_dict_bare ":" type(result))]
    fn fadd(lhs: Value<_>, rhs: Value<_>) -> Value<_> {}
    #[asm_format(lhs "," rhs attr_dict_bare ":" type(result))]
    fn fsub(lhs: Value<_>, rhs: Value<_>) -> Value<_> {}
    #[asm_format(lhs "," rhs attr_dict_bare ":" type(result))]
    fn fmul(lhs: Value<_>, rhs: Value<_>) -> Value<_> {}
    #[asm_format(lhs "," rhs attr_dict_bare ":" type(result))]
    fn fdiv(lhs: Value<_>, rhs: Value<_>) -> Value<_> {}
    #[asm_format(operand attr_dict_bare ":" type(result))]
    fn fneg(operand: Value<_>) -> Value<_> {}

    // Comparisons
    /// Compare two integers, yielding `1` or `0` as Cranelift's `icmp`
    /// does.
    #[asm_format(cond "," lhs "," rhs attr_dict_bare ":" type(lhs))]
    fn icmp(cond: Attr<IntCond>, lhs: Value<_>, rhs: Value<_>) -> Value<I8> {}

    /// Compare two floats, yielding `1` or `0` as Cranelift's `fcmp` does.
    #[asm_format(cond "," lhs "," rhs attr_dict_bare ":" type(lhs))]
    fn fcmp(cond: Attr<FloatCond>, lhs: Value<_>, rhs: Value<_>) -> Value<I8> {}

    // Bitwise
    #[asm_format(lhs "," rhs attr_dict_bare ":" type(result))]
    fn band(lhs: Value<_>, rhs: Value<_>) -> Value<_> {}
    #[asm_format(lhs "," rhs attr_dict_bare ":" type(result))]
    fn bor(lhs: Value<_>, rhs: Value<_>) -> Value<_> {}
    #[asm_format(lhs "," rhs attr_dict_bare ":" type(result))]
    fn bxor(lhs: Value<_>, rhs: Value<_>) -> Value<_> {}
    #[asm_format(lhs "," rhs attr_dict_bare ":" type(result))]
    fn ishl(lhs: Value<_>, rhs: Value<_>) -> Value<_> {}
    #[asm_format(lhs "," rhs attr_dict_bare ":" type(result))]
    fn sshr(lhs: Value<_>, rhs: Value<_>) -> Value<_> {}
    #[asm_format(lhs "," rhs attr_dict_bare ":" type(result))]
    fn ushr(lhs: Value<_>, rhs: Value<_>) -> Value<_> {}

    // Control flow
    #[flags(Terminator)]
    #[asm_format(cond "[" successor(then_dest) "," successor(else_dest) "]" attr_dict_bare)]
    fn brif(cond: Value<_>) {
        #[successor(then_dest)]
        {}
        #[successor(else_dest)]
        {}
    }

    #[flags(Terminator)]
    #[asm_format(args "[" successor(dest) "]" attr_dict_bare)]
    fn jump(args: Variadic<_>) {
        #[successor(dest)]
        {}
    }

    /// A branch through a jump table, like Cranelift's `br_table`.
    ///
    /// `index` is an unsigned 32-bit position in `table`. Control transfers
    /// to the successor at that position, or to `default` when the index is
    /// out of bounds. Successors take no block arguments.
    ///
    /// ```text
    /// clif.br_table %index, ^default [^first, ^second]
    /// ```
    #[flags(Terminator)]
    #[asm_format(index "," successor(default) "[" successors(table) "]" attr_dict)]
    fn br_table(index: Value<I32>) {
        #[successor(default)]
        {}
        #[successors(table)]
        {}
    }

    /// A multi-way branch, like `cranelift_frontend::Switch`.
    ///
    /// Control transfers to the `targets` successor at the position where
    /// `cases` holds the unsigned value of `index`, or to `default` when no
    /// case matches. Cases may be sparse and need not start at 0. Successors
    /// take no block arguments.
    ///
    /// Each case is written with its target:
    ///
    /// ```text
    /// clif.switch %index, ^default [0: ^first, 5: ^second]
    /// ```
    #[verify]
    #[flags(Terminator)]
    #[asm_format(index "," successor(default) "[" custom(SwitchCases(cases, targets)) "]" attr_dict)]
    fn switch(cases: Attr<[u64]>, index: Value<impl IntegerLike>) {
        #[successor(default)]
        {}
        #[successors(targets)]
        {}
    }

    #[flags(Terminator)]
    #[asm_format(attr_dict_bare)]
    fn trap(code: Attr<String>) {}

    /// Traps when `cond` is non-zero and otherwise continues with the next
    /// operation, like Cranelift's `trapnz`. It is not a terminator, so a
    /// lowering can guard an access without splitting its block. `code`
    /// names the failed check, as `trap`'s does.
    #[asm_format(cond attr_dict_bare)]
    fn trapnz(code: Attr<String>, cond: Value<impl IntegerLike>) {}

    #[flags(Terminator)]
    #[implements(CallLike)]
    #[asm_format(callee "(" args ")" attr_dict ":" functional_type(args))]
    fn return_call(callee: Attr<SymbolRef>, args: Variadic<_>) {}

    #[flags(Terminator)]
    #[asm_format(callee "(" args ")" attr_dict ":" signature(sig))]
    #[implements(CallLike, IndirectCallLike)]
    fn return_call_indirect<S: FuncSig>(
        sig: Attr<TypeOf<S>>,
        callee: Value<_>,
        args: Values<S::Inputs>,
    ) {
    }

    // Memory
    #[asm_format(addr attr_dict_bare ":" type(result))]
    fn load(offset: Attr<i32>, addr: Value<_>) -> Value<_> {}

    #[asm_format(value "," addr attr_dict_bare)]
    fn store(offset: Attr<i32>, value: Value<_>, addr: Value<_>) {}

    #[asm_format(addr "," value attr_dict_bare ":" type(result))]
    fn atomic_rmw(
        bin_op: Attr<String>,
        offset: Attr<i32>,
        addr: Value<_>,
        value: Value<_>,
    ) -> Value<_> {
    }

    #[asm_format(attr_dict_bare ":" type(result))]
    fn stack_slot(size: Attr<u32>, align: Attr<u32>) -> Value<_> {}

    #[asm_format(slot attr_dict_bare ":" type(result))]
    fn stack_addr(slot: Value<_>) -> Value<_> {}

    #[asm_format(sym attr_dict ":" type(result))]
    fn symbol_addr(sym: Attr<SymbolRef>) -> Value<_> {}

    // Type conversions
    #[asm_format(operand attr_dict_bare ":" type(operand) "to" type(result))]
    fn ireduce(operand: Value<_>) -> Value<_> {}
    #[asm_format(operand attr_dict_bare ":" type(operand) "to" type(result))]
    fn uextend(operand: Value<_>) -> Value<_> {}
    #[asm_format(operand attr_dict_bare ":" type(operand) "to" type(result))]
    fn sextend(operand: Value<_>) -> Value<_> {}
    #[asm_format(operand attr_dict_bare ":" type(operand) "to" type(result))]
    fn fpromote(operand: Value<_>) -> Value<_> {}
    #[asm_format(operand attr_dict_bare ":" type(operand) "to" type(result))]
    fn fdemote(operand: Value<_>) -> Value<_> {}
    #[asm_format(operand attr_dict_bare ":" type(operand) "to" type(result))]
    fn fcvt_to_sint(operand: Value<_>) -> Value<_> {}
    #[asm_format(operand attr_dict_bare ":" type(operand) "to" type(result))]
    fn fcvt_from_sint(operand: Value<_>) -> Value<_> {}
    #[asm_format(operand attr_dict_bare ":" type(operand) "to" type(result))]
    fn fcvt_to_uint(operand: Value<_>) -> Value<_> {}
    #[asm_format(operand attr_dict_bare ":" type(operand) "to" type(result))]
    fn fcvt_from_uint(operand: Value<_>) -> Value<_> {}
}

const INDIRECT_CALL_SIGNATURE_ATTR: &str = "sig";

pub const NUM_INPUTS_ATTR: &str = "num_inputs";
pub const NUM_RESULTS_ATTR: &str = "num_results";

/// Why a name-matching `clif.func_sig` does not satisfy its storage invariant.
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
                "num_inputs ({num_inputs}) + num_results ({num_results}) must equal params length ({params})",
            ),
        }
    }
}

impl std::error::Error for FuncSigTypeError {}

/// Validated wrapper for an input-first, zero-or-more-result `clif.func_sig`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FuncSig(crate::TypeRef);

crate::impl_func_sig_constraint!(FuncSig, "clif.func_sig");

impl crate::type_verifier::VerifyType for FuncSig {
    fn verify(
        ctx: &crate::IrContext,
        ty: crate::TypeRef,
    ) -> Result<Self, crate::ops::VerificationError> {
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
    fn counts(self, ctx: &crate::IrContext) -> (usize, usize) {
        let data = ctx.get_type(self.0);
        let inputs = usize::try_from(
            read_count(ctx, &data.attrs, NUM_INPUTS_ATTR)
                .expect("validated clif.func_sig must retain num_inputs"),
        )
        .expect("u32 must fit usize");
        let results = usize::try_from(
            read_count(ctx, &data.attrs, NUM_RESULTS_ATTR)
                .expect("validated clif.func_sig must retain num_results"),
        )
        .expect("u32 must fit usize");
        (inputs, results)
    }

    pub fn inputs(self, ctx: &crate::IrContext) -> &[crate::TypeRef] {
        let (inputs, _) = self.counts(ctx);
        &ctx.get_type(self.0).params[..inputs]
    }

    pub fn results(self, ctx: &crate::IrContext) -> &[crate::TypeRef] {
        let (inputs, results) = self.counts(ctx);
        &ctx.get_type(self.0).params[inputs..inputs + results]
    }

    pub fn is_resultless(self, ctx: &crate::IrContext) -> bool {
        self.results(ctx).is_empty()
    }

    pub fn single_result(self, ctx: &crate::IrContext) -> Option<crate::TypeRef> {
        let results = self.results(ctx);
        (results.len() == 1).then(|| results[0])
    }

    /// The machine calling convention, or `None` if `call_conv` is malformed.
    pub fn call_conv(self, ctx: &crate::IrContext) -> Option<crate::dialect::func::CallConv> {
        crate::dialect::func::CallConv::from_attrs(ctx, &ctx.get_type(self.0).attrs)
    }

    pub fn non_reserved_attrs(
        self,
        ctx: &crate::IrContext,
    ) -> impl Iterator<Item = (crate::StringRef, &Attribute)> {
        ctx.get_type(self.0)
            .attrs
            .iter()
            .filter(|&(key, _)| ![NUM_INPUTS_ATTR, NUM_RESULTS_ATTR].contains(&ctx.str(key)))
    }

    pub fn remove_reserved_attrs(ctx: &mut crate::IrContext, attrs: &mut AttributeMap) {
        let mut attrs = attrs.view_mut(ctx);
        attrs.remove(NUM_INPUTS_ATTR);
        attrs.remove(NUM_RESULTS_ATTR);
    }
}

static FUNC_SIG_DEF: crate::type_def::TypeDef = crate::type_def::TypeDef::new("clif.func_sig")
    .with_verifier::<FuncSig>()
    .with_asm_format::<FuncSig>();

crate::register_type_def!(&FUNC_SIG_DEF);

/// The function syntax `func.func_sig` also uses, `clif.func_sig<(A) -> R>`,
/// with any number of results.
impl crate::asm_format::TypeAsmFormat for FuncSig {
    fn print(&self, p: &mut crate::printer::AsmPrinter<'_>) -> std::fmt::Result {
        super::func::print_signature_type(p, self.0)
    }

    fn parse(
        p: &mut crate::parser::AsmParser<'_>,
        name: &str,
    ) -> crate::parser::ParseResult<Option<crate::TypeRef>> {
        super::func::parse_signature_type(p, name, None)
    }
}

impl crate::asm_format::SignatureCodec for FuncSig {
    fn decompose(
        ctx: &crate::IrContext,
        ty: crate::TypeRef,
    ) -> Option<crate::asm_format::SignatureParts<'_>> {
        Self::from_type_ref(ctx, ty)?;
        super::func::signature_codec_parts(ctx, ty)
    }

    fn build(
        p: &mut crate::parser::AsmParser<'_>,
        inputs: Vec<(crate::TypeRef, crate::AttributeMap)>,
        results: Vec<(crate::TypeRef, crate::AttributeMap)>,
        tail: crate::AttributeMap,
    ) -> crate::parser::ParseResult<crate::TypeRef> {
        super::func::signature_from_parts(p, "clif.func_sig", inputs, results, tail, None)
    }
}

impl DialectType for FuncSig {
    const DEF: &'static crate::type_def::TypeDef = &FUNC_SIG_DEF;

    fn from_type_ref(ctx: &crate::IrContext, ty: crate::TypeRef) -> Option<Self> {
        Self::matches(ctx, ty)
            .then(|| <Self as crate::type_verifier::VerifyType>::verify(ctx, ty).ok())
            .flatten()
    }

    fn as_type_ref(&self) -> crate::TypeRef {
        self.0
    }
}

impl From<FuncSig> for crate::TypeRef {
    fn from(value: FuncSig) -> Self {
        value.0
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

/// Construct a canonical target-owned `clif.func_sig`.
pub fn func_sig(
    ctx: &mut crate::IrContext,
    inputs: impl IntoIterator<Item = crate::TypeRef>,
    results: impl IntoIterator<Item = crate::TypeRef>,
) -> FuncSig {
    func_sig_with_attrs(ctx, inputs, results, AttributeMap::new())
}

/// Construct a canonical target signature while preserving non-reserved attributes.
pub fn func_sig_with_attrs(
    ctx: &mut crate::IrContext,
    inputs: impl IntoIterator<Item = crate::TypeRef>,
    results: impl IntoIterator<Item = crate::TypeRef>,
    attrs: AttributeMap,
) -> FuncSig {
    assert!(
        !attrs.view(ctx).contains_key(NUM_INPUTS_ATTR)
            && !attrs.view(ctx).contains_key(NUM_RESULTS_ATTR),
        "clif.func_sig count attributes are reserved"
    );
    let inputs: Vec<_> = inputs.into_iter().collect();
    let results: Vec<_> = results.into_iter().collect();
    let num_inputs = u32::try_from(inputs.len()).expect("clif.func_sig input count exceeds u32");
    let num_results = u32::try_from(results.len()).expect("clif.func_sig result count exceeds u32");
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
    FuncSig(ty)
}

impl crate::ops::Verify for Func {
    /// A declaration is `private`.
    fn verify(&self, ctx: &crate::IrContext) -> Result<(), crate::ops::VerificationError> {
        if !ctx.op_has_regions(self.op_ref())
            && self.sym_visibility(ctx) == SymbolVisibility::Public
        {
            return Err("a declaration must be `private`".into());
        }
        Ok(())
    }
}

impl crate::ops::Verify for CallIndirect {
    /// Results match the signature's result list, or its projection without
    /// zero-width `core.nil` slots, which the emitter does not materialize.
    fn verify(&self, ctx: &crate::IrContext) -> Result<(), crate::ops::VerificationError> {
        let signature =
            FuncSig::from_type_ref(ctx, self.sig(ctx)).expect("schema-verified clif.func_sig");
        let expected = signature.results(ctx);
        let actual = ctx.op_result_types(self.op_ref());
        let runtime = expected
            .iter()
            .copied()
            .filter(|&ty| !crate::dialect::core::Nil::matches(ctx, ty));
        if actual == expected || actual.iter().copied().eq(runtime) {
            return Ok(());
        }
        Err(format!(
            "results ({}) match neither the signature results ({}) nor their runtime projection",
            actual
                .iter()
                .map(|&ty| ty.display(ctx).to_string())
                .format(", "),
            expected
                .iter()
                .map(|&ty| ty.display(ctx).to_string())
                .format(", "),
        )
        .into())
    }
}

impl Data {
    /// The `(offset, function)` relocations of a verified data object, in
    /// declaration order.
    pub fn relocations(self, ctx: &crate::IrContext) -> Vec<(u32, crate::SymbolPath)> {
        reloc_ops(ctx, self.op_ref())
            .map(|op| {
                let reloc = FuncReloc::from_op(ctx, op).expect("verified clif.data relocations");
                (reloc.offset(ctx), reloc.func(ctx).clone())
            })
            .collect()
    }
}

/// The operations of a data object's relocation region, if it has one.
fn reloc_ops(ctx: &crate::IrContext, op: crate::OpRef) -> impl Iterator<Item = crate::OpRef> + '_ {
    ctx.op_region(op, 0)
        .into_iter()
        .flat_map(|region| ctx.region(region).blocks.iter())
        .flat_map(|&block| ctx.block(block).ops.iter().copied())
}

impl crate::ops::Verify for Switch {
    /// Every case has one target, and no case value repeats.
    fn verify(&self, ctx: &crate::IrContext) -> Result<(), crate::ops::VerificationError> {
        let cases = self.cases(ctx).count();
        let targets = self.targets(ctx).count();
        if cases != targets {
            return Err(format!("{cases} case(s) but {targets} target(s)").into());
        }
        let mut seen = HashSet::default();
        match self.cases(ctx).find(|&case| !seen.insert(case)) {
            Some(case) => Err(format!("duplicate case {case}").into()),
            None => Ok(()),
        }
    }
}

/// The cases of a `clif.switch` paired with their targets, as
/// `0: ^first, 5: ^second`.
pub struct SwitchCases;

impl crate::asm_format::OpAsmDirective for SwitchCases {
    /// Each case with its target.
    type Parts<'a> = Vec<(i128, crate::BlockRef)>;

    fn decompose<'a>(
        _ctx: &'a crate::IrContext,
        entities: &'a [crate::asm_format::CustomEntity<'a>],
    ) -> Option<Self::Parts<'a>> {
        use crate::asm_format::CustomEntity;
        let [
            CustomEntity::Attribute(Some(Attribute::List(cases))),
            CustomEntity::Successors(targets),
        ] = entities
        else {
            return None;
        };
        if cases.len() != targets.len() {
            return None;
        }
        cases
            .iter()
            .zip(targets)
            .map(|(case, &target)| match *case {
                Attribute::Int(case) => Some((case, target)),
                _ => None,
            })
            .collect()
    }

    fn print(p: &mut crate::printer::OpAsmPrinter<'_>, parts: Self::Parts<'_>) -> std::fmt::Result {
        use itertools::Itertools as _;
        use std::fmt::Write as _;

        let s = p.state();
        let cases = parts.into_iter().format_with(", ", |(case, target), f| {
            f(&format_args!("{case}: {}", s.block(target)))
        });
        write!(p, "{cases}")
    }

    fn parse(
        p: &mut crate::parser::OpAsmParser<'_>,
    ) -> crate::parser::ParseResult<Vec<crate::asm_format::ParsedEntity>> {
        use crate::asm_format::ParsedEntity;
        use crate::parser::lexer::integer_lit;

        let mut cases = Vec::new();
        let mut targets = Vec::new();
        let mut case = p.parse_optional_token("a case", integer_lit)?;
        while let Some(value) = case {
            cases.push(crate::Attribute::Int(value));
            p.parse_punct(":")?;
            targets.push(p.parse_successor()?);
            case = if p.parse_optional_punct(",") {
                Some(p.parse_integer()?)
            } else {
                None
            };
        }
        Ok(vec![
            ParsedEntity::Attribute(Some(crate::Attribute::List(cases))),
            ParsedEntity::Successors(targets),
        ])
    }
}

impl crate::ops::Verify for Data {
    /// The relocation region holds only `func_reloc` declarations at distinct
    /// offsets.
    fn verify(&self, ctx: &crate::IrContext) -> Result<(), crate::ops::VerificationError> {
        let mut offsets = HashSet::default();
        for op in reloc_ops(ctx, self.op_ref()) {
            let Ok(reloc) = FuncReloc::from_op(ctx, op) else {
                return Err(format!(
                    "relocation region holds {}, not clif.func_reloc",
                    ctx.op(op).name.display(ctx)
                )
                .into());
            };
            let offset = reloc.offset(ctx);
            if !offsets.insert(offset) {
                return Err(format!("duplicate relocation offset {offset}").into());
            }
        }
        Ok(())
    }
}

impl crate::ops::Verify for FuncReloc {
    /// A relocation belongs to the region of a `data` object.
    fn verify(&self, ctx: &crate::IrContext) -> Result<(), crate::ops::VerificationError> {
        match self.op_ref().parent_op(ctx) {
            Some(owner) if Data::matches(ctx, owner) => Ok(()),
            _ => Err("clif.func_reloc must be inside a clif.data relocation region".into()),
        }
    }
}

fn set_signature_attr(ctx: &mut crate::IrContext, op: crate::OpRef, signature: crate::TypeRef) {
    debug_assert!(FuncSig::from_type_ref(ctx, signature).is_some());
    ctx.op_attrs_mut(op).insert(
        INDIRECT_CALL_SIGNATURE_ATTR,
        crate::Attribute::Type(signature),
    );
}

impl IndirectCallLike for CallIndirect {
    fn exact_signature(&self, ctx: &crate::IrContext) -> crate::TypeRef {
        self.sig(ctx)
    }

    fn set_exact_signature(&self, ctx: &mut crate::IrContext, signature: crate::TypeRef) {
        set_signature_attr(ctx, self.op_ref(), signature);
    }
}

impl IndirectCallLike for ReturnCallIndirect {
    fn exact_signature(&self, ctx: &crate::IrContext) -> crate::TypeRef {
        self.sig(ctx)
    }

    fn set_exact_signature(&self, ctx: &mut crate::IrContext, signature: crate::TypeRef) {
        set_signature_attr(ctx, self.op_ref(), signature);
    }
}

impl CallLike for Call {
    fn callable_for_callee<'a>(&self, ctx: &'a IrContext) -> Callee<'a> {
        Callee::Symbol(self.callee(ctx))
    }

    fn arg_operands<'a>(&self, ctx: &'a IrContext) -> &'a [ValueRef] {
        self.args(ctx)
    }
}

impl CallLike for ReturnCall {
    fn callable_for_callee<'a>(&self, ctx: &'a IrContext) -> Callee<'a> {
        Callee::Symbol(self.callee(ctx))
    }

    fn arg_operands<'a>(&self, ctx: &'a IrContext) -> &'a [ValueRef] {
        self.args(ctx)
    }
}

impl CallLike for CallIndirect {
    fn callable_for_callee<'a>(&self, ctx: &'a IrContext) -> Callee<'a> {
        Callee::Value(self.callee(ctx))
    }

    fn arg_operands<'a>(&self, ctx: &'a IrContext) -> &'a [ValueRef] {
        self.args(ctx)
    }
}

impl CallLike for ReturnCallIndirect {
    fn callable_for_callee<'a>(&self, ctx: &'a IrContext) -> Callee<'a> {
        Callee::Value(self.callee(ctx))
    }

    fn arg_operands<'a>(&self, ctx: &'a IrContext) -> &'a [ValueRef] {
        self.args(ctx)
    }
}

/// The immediate in its canonical form for the result's width, since an
/// immediate may also spell a narrow value as unsigned (`255 : core.i8` is
/// `-1`).
impl ConstantLike for Iconst {
    fn constant_value(&self, ctx: &IrContext) -> Attribute {
        let value = i128::from(self.value(ctx));
        let ty = ctx.value_ty(self.result(ctx));
        Attribute::Int(canonical_int_of_type(ctx, value, ty).unwrap_or(value))
    }
}

/// Materializes a `clif.iconst` of an integer type of at most 64 bits.
///
/// The immediate is the value's bit pattern zero-extended from the type's
/// width, which the native emitter stores as written: a `core.i1` lives in
/// a Cranelift `I8`, so true is `1`, not the sign-extended `-1`.
impl ConstantMaterializer for Dialect {
    fn materialize_constant(
        &self,
        ctx: &mut IrContext,
        value: Attribute,
        ty: crate::TypeRef,
        location: Location,
    ) -> Option<crate::OpRef> {
        let Attribute::Int(value) = value else {
            return None;
        };
        let width = IntegerLike::width(ctx, ty)?;
        if !(1..=64).contains(&width) {
            return None;
        }
        // Either reading of the width's bits: signed or unsigned.
        if !(-(1i128 << (width - 1))..(1i128 << width)).contains(&value) {
            return None;
        }
        let value = (value as u64 & (u64::MAX >> (64 - width))) as i64;
        Some(
            Iconst::operands()
                .value(value)
                .results(ty)
                .build(ctx, location)
                .op_ref(),
        )
    }
}

crate::register_interfaces!(Dialect: ConstantMaterializer);

/// Fold a binary integer operation whose operands are both constants to
/// `apply` of them, wrapped to the result's width, when that width is a
/// native Cranelift integer width.
fn fold_integer_binary(
    ctx: &IrContext,
    op: crate::OpRef,
    apply: fn(i128, i128) -> i128,
) -> Option<FoldResult> {
    let &[lhs, rhs] = ctx.op_operands(op) else {
        return None;
    };
    let &[result_ty] = ctx.op_result_types(op) else {
        return None;
    };
    // The native emitter computes a narrower integer, such as a `core.i1`
    // in a Cranelift `I8`, at its native width without masking, so wrapping
    // to the declared width would not match what it computes.
    let width = IntegerLike::width(ctx, result_ty)?;
    if !matches!(width, 8 | 16 | 32 | 64) {
        return None;
    }
    let (a, b) = (const_int_value(ctx, lhs)?, const_int_value(ctx, rhs)?);
    Some(FoldResult::Constant(Attribute::Int(
        arith::wrap_signed_to_width(apply(a, b), width),
    )))
}

/// `clif.iadd const(a), const(b)` → `clif.iconst(wrap(a+b))`.
impl Fold for Iadd {
    fn fold(&self, ctx: &IrContext) -> Option<FoldResult> {
        fold_integer_binary(ctx, self.op_ref(), i128::wrapping_add)
    }
}

/// `clif.isub const(a), const(b)` → `clif.iconst(wrap(a-b))`.
impl Fold for Isub {
    fn fold(&self, ctx: &IrContext) -> Option<FoldResult> {
        fold_integer_binary(ctx, self.op_ref(), i128::wrapping_sub)
    }
}

/// `clif.imul const(a), const(b)` → `clif.iconst(wrap(a*b))`.
impl Fold for Imul {
    fn fold(&self, ctx: &IrContext) -> Option<FoldResult> {
        fold_integer_binary(ctx, self.op_ref(), i128::wrapping_mul)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::op_def::OpDef;
    use crate::op_interface::{DynCallLike, DynIndirectCallLike};
    use crate::parser::parse_test_module;
    use crate::rewrite::{PatternApplicator, TypeConverter};
    use crate::transforms::canonicalize::{FoldDispatchPattern, fold_ops_for_dialect};

    #[test]
    fn function_visibility_round_trips() {
        let input = r#"core.module @test {
  clif.func private @local() -> core.i32, {call_conv = "tail"} {
      %0 = clif.iconst 1 : core.i32
      clif.return %0
  }
  clif.func @exported() -> core.i32 {
      %0 = clif.iconst 1 : core.i32
      clif.return %0
  }
  clif.func private @declared(%arg0: core.i32) -> core.i32
}
"#;
        let mut ctx = crate::IrContext::new();
        let module = parse_test_module(&mut ctx, input);
        assert_eq!(module.op().display(&ctx).to_string(), input);
    }

    #[test]
    fn a_declaration_must_be_private() {
        let verify = |input: &str| {
            let mut ctx = crate::IrContext::new();
            let module = parse_test_module(&mut ctx, input);
            crate::validation::validate_operation_verifiers(&ctx, module).to_string()
        };
        assert_eq!(
            verify("core.module @test { clif.func private @f(%x: core.i32) }"),
            "validation passed"
        );
        let errors = verify("core.module @test { clif.func @f(%x: core.i32) }");
        assert!(
            errors.contains("a declaration must be `private`"),
            "{errors}"
        );
        assert_eq!(
            verify("core.module @test { clif.func @f() { clif.return } }"),
            "validation passed"
        );
    }

    #[test]
    fn integer_folds_materialize_clif_constants() {
        let mut ctx = crate::IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  clif.func @f(%x: core.i8) -> (core.i8, core.i8) {
      %a = clif.iconst 100 : core.i8
      %b = clif.iconst 100 : core.i8
      %sum = clif.iadd %a, %b : core.i8
      %c = clif.iconst 3 : core.i8
      %product = clif.imul %sum, %c : core.i8
      %partial = clif.isub %x, %c : core.i8
      clif.return %product, %partial
  }
}"#,
        );
        let result = PatternApplicator::new(TypeConverter::new())
            .add_pattern_box(Box::new(FoldDispatchPattern::from_ops(
                fold_ops_for_dialect("clif"),
            )))
            .apply_partial(&mut ctx, module);
        assert!(result.reached_fixpoint);
        // `100 + 100` wraps to `-56` in eight bits, written as its bits
        // `200`, and `-56 * 3` to `88`. The subtraction of a parameter
        // stays.
        assert_eq!(
            module.op().display(&ctx).to_string(),
            r#"core.module @test {
  clif.func @f(%0: core.i8) -> (core.i8, core.i8) {
      %1 = clif.iconst 100 : core.i8
      %2 = clif.iconst 100 : core.i8
      %3 = clif.iconst 200 : core.i8
      %4 = clif.iconst 3 : core.i8
      %5 = clif.iconst 88 : core.i8
      %6 = clif.isub %0, %4 : core.i8
      clif.return %5, %6
  }
}
"#
        );
    }

    #[test]
    fn integer_folds_skip_widths_narrower_than_their_native_type() {
        let mut ctx = crate::IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  clif.func @f() -> core.i1 {
      %t = clif.iconst 1 : core.i1
      %r = clif.iadd %t, %t : core.i1
      clif.return %r
  }
}"#,
        );
        let result = PatternApplicator::new(TypeConverter::new())
            .add_pattern_box(Box::new(FoldDispatchPattern::from_ops(
                fold_ops_for_dialect("clif"),
            )))
            .apply_partial(&mut ctx, module);
        // A `core.i1` lives in a Cranelift `I8` that the emitter adds
        // without masking, so `1 + 1` is `2` there, not the one-bit `0`.
        assert_eq!(result.total_changes, 0);
    }

    #[test]
    fn a_one_bit_true_immediate_selects_the_then_region() {
        let mut ctx = crate::IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func @f(%x: core.i32, %y: core.i32) -> core.i32 {
    %t = clif.iconst 1 : core.i1
    %r = scf.if %t -> (core.i32) {
      scf.yield %x
    } else {
      scf.yield %y
    }
    func.return %r
  }
}"#,
        );
        PatternApplicator::new(TypeConverter::new())
            .add_pattern_box(Box::new(FoldDispatchPattern::from_ops(
                fold_ops_for_dialect("scf"),
            )))
            .apply_partial(&mut ctx, module);
        let printed = module.op().display(&ctx).to_string();
        assert!(!printed.contains("scf.if"), "{printed}");
        assert!(printed.contains("func.return %0"), "{printed}");
    }

    #[test]
    fn unsigned_immediates_read_as_signed_constants_of_their_width() {
        let mut ctx = crate::IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func @f() -> core.i8 {
    %a = clif.iconst 255 : core.i8
    %b = clif.iconst 2 : core.i8
    %r = arith.divsi %a, %b : core.i8
    func.return %r
  }
}"#,
        );
        PatternApplicator::new(TypeConverter::new())
            .add_pattern_box(Box::new(FoldDispatchPattern::from_ops(
                fold_ops_for_dialect("arith"),
            )))
            .apply_partial(&mut ctx, module);
        // `-1 / 2` is `0`; reading the immediate as `255` would give `127`.
        let printed = module.op().display(&ctx).to_string();
        assert!(printed.contains("arith.constant 0 : core.i8"), "{printed}");
        assert!(!printed.contains("arith.divsi"), "{printed}");
    }

    #[test]
    fn indirect_call_interface_uses_clif_owned_sig() {
        let mut ctx = crate::IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  clif.func @ordinary(%callee: core.ptr, %value: core.i32) -> core.i32 {
    %result = clif.call_indirect %callee(%value) : (core.i32) -> core.i32
    clif.return %result
  }
  clif.func @tail(%callee: core.ptr, %value: core.i32) -> core.nil {
    clif.return_call_indirect %callee(%value) : (core.i32) -> core.nil
  }
  clif.func @direct() -> core.nil {
    clif.return
  }
}"#,
        );
        let functions = module.ops(&ctx);
        let body_op = |index| {
            let body = ctx.op_region(functions[index], 0).unwrap();
            ctx.block(ctx.region(body).blocks[0]).ops[0]
        };

        let ordinary = body_op(0);
        let tail = body_op(1);
        let direct = body_op(2);
        for op in [ordinary, tail] {
            let indirect = DynIndirectCallLike::get(&ctx, op).expect("indirect call");
            assert!(FuncSig::from_type_ref(&ctx, indirect.exact_signature(&ctx)).is_some());
            let call = DynCallLike::get(&ctx, op).expect("call");
            let operands = ctx.op_operands(op);
            assert_eq!(call.callable_for_callee(&ctx), Callee::Value(operands[0]));
            assert_eq!(call.arg_operands(&ctx), &operands[1..]);
        }
        assert!(DynIndirectCallLike::get(&ctx, direct).is_none());

        let printed = module.op().display(&ctx).to_string();
        assert!(
            printed.contains("clif.call_indirect %0(%1) : (core.i32) -> core.i32"),
            "{printed}"
        );
    }

    #[test]
    fn indirect_call_results_match_the_signature_or_its_runtime_projection() {
        let violations = |call: &str| {
            let mut ctx = crate::IrContext::new();
            let module = parse_test_module(
                &mut ctx,
                &format!(
                    r#"core.module @test {{
  clif.func @caller(%callee: core.ptr) {{
    {call}
    clif.return
  }}
}}"#
                ),
            );
            let mut found = String::new();
            let _ = crate::walk::walk_op::<()>(&ctx, module.op(), &mut |op| {
                if CallIndirect::matches(&ctx, op) {
                    found = OpDef::of(&ctx, op)
                        .expect("clif.call_indirect is registered")
                        .verify(&ctx, op)
                        .iter()
                        .format("\n")
                        .to_string();
                }
                std::ops::ControlFlow::Continue(crate::walk::WalkAction::Advance)
            });
            found
        };

        assert_eq!(
            violations("%a, %b = clif.call_indirect %callee() : () -> (core.i32, core.i64)"),
            ""
        );
        assert_eq!(
            violations(
                r#"%a = "clif.call_indirect"(%callee) {sig = clif.func_sig<() -> (core.nil, core.i32)>} : core.i32"#
            ),
            ""
        );
        let mismatch = violations(
            r#"%a, %b = "clif.call_indirect"(%callee) {sig = clif.func_sig<() -> (core.i32, core.i64)>} : core.i64, core.i32"#,
        );
        assert!(
            mismatch.contains("results (core.i64, core.i32) match neither"),
            "{mismatch}"
        );
    }

    #[test]
    fn func_sig_round_trips_through_type_aliases() {
        let mut ctx = crate::IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  !scalar = core.i32
  !callable = clif.func_sig<(!scalar) -> (!scalar, !scalar), {nested = [!scalar]}>
}"#,
        );
        let printed = module.op().display(&ctx).to_string();
        assert!(
            printed.contains(
                "!callable = clif.func_sig<(!scalar) -> (!scalar, !scalar), {nested = [!scalar]}>"
            ),
            "{printed}"
        );
        let mut reparsed = crate::IrContext::new();
        let copy = parse_test_module(&mut reparsed, &printed);
        assert_eq!(copy.op().display(&reparsed).to_string(), printed);
    }

    #[test]
    fn func_writes_its_signature_in_the_function_form() {
        let source = r#"core.module @test {
  clif.func private @external(%arg0: core.i32) -> core.i32
  clif.func @pair(%0: core.i32) -> (core.i32, core.i64), {call_conv = "tail"} {
      %1 = clif.iconst 1 : core.i64
      clif.return %0, %1
  }
}
"#;
        let mut ctx = crate::IrContext::new();
        let module = parse_test_module(&mut ctx, source);
        assert_eq!(module.op().display(&ctx).to_string(), source);
    }

    #[test]
    #[should_panic(expected = "count attributes are reserved")]
    fn func_sig_constructor_rejects_reserved_count_attributes() {
        let mut ctx = crate::IrContext::new();
        let mut attrs = AttributeMap::new();
        attrs
            .view_mut(&mut ctx)
            .insert(NUM_INPUTS_ATTR, Attribute::Int(0));
        let _ = func_sig_with_attrs(&mut ctx, [], [], attrs);
    }
}

#[cfg(test)]
mod branch_table_tests {
    use super::*;
    use crate::op_def::OpDef;
    use crate::parser::parse_test_module;

    fn module(branch: &str) -> String {
        format!(
            r#"core.module @test {{
  clif.func @select(%index: core.i32) {{
    ^entry:
      {branch}
    ^default:
      clif.return
    ^first:
      clif.return
    ^second:
      clif.return
  }}
}}"#
        )
    }

    fn assert_round_trips(branch: &str, printed_branch: &str) {
        let mut ctx = crate::IrContext::new();
        let parsed = parse_test_module(&mut ctx, &module(branch));
        let printed = parsed.op().display(&ctx).to_string();
        assert!(printed.contains(printed_branch), "{printed}");
        let mut reparsed_ctx = crate::IrContext::new();
        let reparsed = parse_test_module(&mut reparsed_ctx, &printed);
        assert_eq!(reparsed.op().display(&reparsed_ctx).to_string(), printed);
    }

    /// The violations of the `clif.switch` in [`module`], one per line.
    fn switch_violations(branch: &str) -> String {
        let mut ctx = crate::IrContext::new();
        let module = parse_test_module(&mut ctx, &module(branch));
        let mut violations = String::new();
        let _ = crate::walk::walk_op::<()>(&ctx, module.op(), &mut |op| {
            if Switch::matches(&ctx, op) {
                let found = OpDef::of(&ctx, op)
                    .expect("clif.switch is registered")
                    .verify(&ctx, op);
                violations = found.iter().format("\n").to_string();
            }
            std::ops::ControlFlow::Continue(crate::walk::WalkAction::Advance)
        });
        violations
    }

    #[test]
    fn branch_tables_round_trip() {
        assert_round_trips(
            "clif.br_table %index, ^default [^first, ^second]",
            "clif.br_table %0, ^bb1 [^bb2, ^bb3]",
        );
        assert_round_trips(
            "clif.br_table %index, ^default []",
            "clif.br_table %0, ^bb1 []",
        );
        assert_round_trips(
            "clif.switch %index, ^default [0: ^first, 18446744073709551615: ^second]",
            "clif.switch %0, ^bb1 [0: ^bb2, 18446744073709551615: ^bb3]",
        );
        assert_round_trips("clif.switch %index, ^default []", "clif.switch %0, ^bb1 []");
        // A switch whose cases and targets disagree has no custom form.
        assert_round_trips(
            r#""clif.switch"(%index)[^default, ^first] {cases = [0, 5]}"#,
            "\"clif.switch\"(%0)[^bb1, ^bb2] {cases = [0, 5]}",
        );
    }

    #[test]
    fn branch_table_builders_take_the_default_then_the_rest() {
        let mut ctx = crate::IrContext::new();
        let parsed = parse_test_module(&mut ctx, &module("clif.br_table %index, ^default []"));
        let func = Func::from_op(&ctx, parsed.ops(&ctx)[0]).unwrap();
        let blocks = ctx.region(func.body(&ctx)).blocks.clone();
        let index = ctx.block_args(blocks[0])[0];
        let location = ctx.op(func.op_ref()).location;

        let br_table = BrTable::operands(index)
            .successors(blocks[1], [blocks[2], blocks[3]])
            .build(&mut ctx, location);
        assert_eq!(br_table.default(&ctx), blocks[1]);
        itertools::assert_equal(br_table.table(&ctx), [blocks[2], blocks[3]]);

        let switch = Switch::operands(index)
            .cases([3, 9])
            .successors(blocks[1], [blocks[2], blocks[3]])
            .build(&mut ctx, location);
        assert_eq!(switch.default(&ctx), blocks[1]);
        itertools::assert_equal(switch.targets(&ctx), [blocks[2], blocks[3]]);
        itertools::assert_equal(switch.cases(&ctx), [3, 9]);
    }

    #[test]
    fn switch_requires_one_target_per_distinct_case() {
        assert_eq!(
            switch_violations("clif.switch %index, ^default [0: ^first, 5: ^second]"),
            ""
        );
        assert_eq!(switch_violations("clif.switch %index, ^default []"), "");
        let mismatch =
            switch_violations(r#""clif.switch"(%index)[^default, ^first] {cases = [0, 5]}"#);
        assert!(mismatch.contains("2 case(s) but 1 target(s)"), "{mismatch}");
        let duplicate = switch_violations("clif.switch %index, ^default [5: ^first, 5: ^second]");
        assert!(duplicate.contains("duplicate case 5"), "{duplicate}");
    }
}
