# TrunkIR System

TrunkIR is Tribute's multi-level dialect IR, inspired by MLIR's dialect concept.

## Core Structures

- **`IrContext`** — Arena-based context holding all operations, blocks,
  regions, and types
- **`OpRef`**, **`ValueRef`**, **`BlockRef`**, **`RegionRef`**, **`TypeRef`**
  — Arena references to IR entities
- **`Symbol`** — Interned name (8 bytes, O(1) equality, `Clone` but not
  `Copy`). Take `&Symbol` where the name is only read, and clone it only to
  store it. Names of at most 7 bytes are inline, trunk-ir's own declared names
  are static, and other names are reference-counted and released with their
  last symbol. A qualified name is a `SymbolPath`, one `Symbol` per component.
- **`OpName`**, **`TypeName`** — An operation's or type's `dialect.name`,
  `Copy` and compared by handle, not text. See
  [operation and type names](#operation-and-type-names).

## Dialect Organization

Dialects are split across two crates:

- **trunk-ir** (`crates/trunk-ir/src/dialect/`):
  Language-agnostic dialects (core, func, scf, arith, mem, cf, clif,
  wasm)
- **tribute-ir** (`crates/tribute-ir/src/dialect/`):
  Tribute-specific dialects (tribute_control, tribute_cps, ability, effect,
  closure, adt, heap, list, tribute_io, tribute_rt)

Dialect levels (high → low):

- **High-level**: tribute_control, tribute_cps, ability, effect, closure, adt,
  heap, list, tribute_io, tribute_rt — Tribute language concepts
- **Mid-level**: func, scf, arith, mem — structured operations
- **Low-level**: cf, wasm, clif — target-specific

## Source-logical Control

The frontend emits `tribute_control` callable/control operations with exact
source signatures and checked operation kinds. Class specialization replaces
the callables and indirect transfers whose meaning depends on a convention with
their `tribute_cps` operations. Shared `tribute_control_to_cps` legalization
alone constructs continuations and the `func`/`closure` graph.
Target ABI lowering validates that graph before physicalizing CPS results and
selecting closure storage. Each operation's own contract is the doc comment
on its declaration in
[`tribute_control`](../../crates/tribute-ir/src/dialect/tribute_control.rs),
[`tribute_cps`](../../crates/tribute-ir/src/dialect/tribute_cps.rs), and
[`ability`](../../crates/tribute-ir/src/dialect/ability.rs). See
[the high-level dialect rules](../../design/tribute-dialects.md) for the rules
that span operations, and
[the pipeline order](../../design/lowering.md#pipeline-order).

The target [representation/ABI boundary](../../design/abi-boundary.md#representationabi-경계)
ends with an exit verification that rejects any violation in every build; later
passes read only the physical contracts it checked. After the frontend, the
pipeline is one ordered chain of stages that `stage_passes` in
[src/pipeline.rs](../../src/pipeline.rs) builds; each entry point runs a
contiguous range of it as one `PassManager`. `pipeline::dump_ir`
(`--dump-ir`) runs the chain to that exit and prints the module, and tests
split a compilation there with `run_target_to_boundary_exit` and
`emit_from_boundary_exit`. The stage order is in the top-of-file comment in
[src/pipeline.rs](../../src/pipeline.rs).

## `#[dialect]` Macro

Operations and types are defined with the `#[trunk_ir::dialect]` attribute
macro on a `mod`; it takes no arguments.

The doc comment on an operation or type declaration is copied onto its
generated wrapper. It states that one entity's contract: its shape, meaning,
verification, ownership and value flow, and location, with its textual form
in a `text` code block. It is authoritative for that entity; rules that span
entities stay in [`design/`](../../design/). Write it in English and
refer to `design/` sections by file and heading rather than Markdown links,
which rustdoc cannot resolve.

- `struct` definitions generate typed type wrappers. IR type parameters are
  declared in `<..>`, where `#[rest]` marks a variadic last one, and type
  attributes as fields typed like operation attributes:
  `struct Ref<Pointee> { nullable: Attr<bool> }`, with optional ones as
  `Option<Attr<K>>`. A wrapper accepts only types with the declared
  parameters and attributes.
- `fn` definitions declare operations. The signature declares each entity and
  its type constraint, following
  [the declarative schema contract](../../design/ir.md#선언적-operation-schema).
  `_` leaves an entity unconstrained. For example:

```rust
fn addi<T: IntegerLike>(lhs: Value<T>, rhs: Value<T>) -> Value<T> {}

fn i32_add(lhs: Value<I32>, rhs: Value<I32>) -> Value<I32> {}

fn cmpi<T: IntegerLike>(
    predicate: Attr<CmpiPredicate>,
    lhs: Value<T>,
    rhs: Value<T>,
) -> Value<I1> {}

fn call_indirect<S: FuncSig>(
    convention: Attr<CallingConvention>,
    evidence_plan: Option<Attr<[EvidenceStep]>>,
    callee: Value<S>,
    args: Values<S::Inputs>,
) -> Value<S::Result> {}

#[verify]
fn call_indirect<S: FuncSig>(
    signature: Attr<TypeOf<S>>,
    callee: Value<_>,
    args: Values<S::Inputs>,
) -> Values<S::Results> {}

fn perform<F: Frame, C>(frame: Value<F>, resumption: Value<C>)
where
    C: CpsClosure<Inputs = (Evidence, F, impl NotNever)>,
{}
```

- Parameters are `Value<C>`, `Variadic<C>`, `Values<L>`, `Attr<K>`,
  `Attr<[K]>` (a list whose every element has kind `K`),
  `Option<Attr<..>>`, and `#[default(v)] name: Attr<K>`, an optional
  attribute whose absence means `v`. `v` is an expression of the kind's
  accessor type that also converts into its builder type, and the accessor
  type must implement `PartialEq`. `AttrKind::same` decides equality, comparing
  floating-point values by their bits, so `-0.0` is not the default `0.0`.
  The accessor returns `v` when the
  attribute is absent, and the builder, the parser, and the printer drop a
  value equal to `v`, so absence is the canonical form. A type attribute
  takes a default the same way, as `heap.box` declares `nullable`. A type is
  interned by its contents, so a written default would be another type: the
  builder omits it, and the definition's verifier, which IR validation runs,
  rejects a type that holds it. Results are `Value<C>` or
  `Option<Value<C>>` (accessor `result`) or `Variadic<C>` / `Values<L>`
  (accessor `results`). The macro
  implements the `ops::VariadicResults` mixin for every wrapper with
  variadic results, as ODS attaches MLIR's `OpTrait::VariadicResults`:
  `single_result` returns the result of an operation with exactly one, and
  `result` expects its producer to have built exactly one. The generated
  entity accessors deny Clippy's `same_name_method`, so an accessor that
  would shadow a method of a trait the wrapper implements, such as an
  operand named `result` on a variadic-result operation, fails the lint.
- Attribute kinds are Rust types implementing `attr_kind::AttrKind`, resolved
  in the dialect's scope like bounds: primitives (`bool`, `i32`, `i64`, `u32`,
  `u64`, `f32`, `f64`), `String`, the markers
  `attr_kind::{Type, SymbolRef, Bytes}`, and `core::Index`, a static
  `core.index` such as a variant's position, read as `u64`. A kind defines
  its schema domain,
  the values its accessor returns and its builder setter takes, and how a
  declarative format writes and reads its values, so a dialect adds a kind
  by implementing the trait. A kind narrower than its
  `KIND`, such as a keyword, checks the rest in `AttrKind::accepts` and names
  its values in `DOMAIN`, as `CallingConvention` does. Inside trunk-ir,
  `attr_kind::keyword_kind!` declares such a kind as an enum stored as its
  keyword string, as `arith::CmpiPredicate` and `clif::IntCond` are. `_`
  accepts any attribute.
- `Attr<TypeOf<V>>` is a type attribute whose value binds the type variable
  `V`. `V` needs no bound.
- A list attribute's accessor iterates its elements, and its builder setter
  takes an iterator. For `Attr<[String]>` the accessor yields `&str` and
  `<name>_ref` yields the `StringRef`s, as for a single string. `String` is
  the only kind the macro recognizes by name, to generate `<name>_ref`.
- `Attr<Dict<V>>` (`attr_kind::Dict`) is a dictionary whose every value has
  kind `V`. Its accessor returns a view with `get(key)`, `len()`, and
  `iter()` in key order, and its builder setter takes the
  `(StringArg, value)` entries.
- Regions and successors are declared in the body: `#[region(name)] {}`,
  `#[region(name?)] {}` for an optional last region such as the body of an
  external function, and `#[successor(name)] {}`. `#[regions(name)] {}` and
  `#[successors(name)] {}` declare the rest of the region or successor list
  and must come last of their kind; their accessors iterate those regions or
  blocks, and the builder takes them as an iterator.
- Bounds are Rust types implementing `type_constraint::TypeConstraint`:
  `core` scalar categories (`IntegerLike` for fixed-width integers,
  `IntegerOrIndex` for those and `core.index`, `FloatLike`,
  `NumericLike`, `ScalarLike`), exact `core` scalars (`I1`–`I64`, `Index`,
  `F32`, `F64`), macro-defined type wrappers
  (projections are their declared parameters), and the `func`/`clif`/`wasm`
  `FuncSig` wrappers (`Inputs`/`Results`). Unknown, ambiguous, or wrong-kind
  projections and conflicting exact bounds fail to compile.
- A variable's bound may constrain its projections with associated item
  constraints, `C: CpsClosure<Inputs = (Evidence, F)>`, in the generic list
  or in `where`. The right-hand side is a single-type constraint, an exact
  list `(A, B)`, or another projection of the same kind. A named variable on
  the right-hand side is bound there if nothing bound it earlier, so a type
  that occurs only inside an operand's type can be named and projected
  again (`F::Result`). A constraint that projects a variable nothing binds
  fails to compile.
- A bound written directly in a result, without `impl`, is that one fixed
  type (`-> Value<I32>`); it must denote exactly one type.
- `#[verify]` on an operation requires `trunk_ir::ops::Verify` for its
  wrapper. It checks what the schema cannot express and runs only after
  every generated check passed.
- `#[asm_format(..)]` on an operation lists its custom syntax as format
  elements, which the shared printer and parser both interpret
  ([declarative assembly format](../../design/ir.md#선언적-어셈블리-형식)):

  ```rust
  #[asm_format("call" callee "(" args ")" attr_dict (":" types(results)^)?)]
  fn invoke(callee: Attr<SymbolRef>, args: Variadic<_>) -> Variadic<_> {}
  ```

  String literals are keywords and punctuation, a bare name is an operand
  or attribute, and `symbol(..)`, `type(..)`/`types(..)`, `attr_dict`
  (`attributes {..}`) or `attr_dict_bare` (`{..}`, not before a region),
  `region(..)`/`regions(..)`, and
  `successor(..)`/`successors(..)` write the other entities.
  An attribute is written with its kind's syntax, `AttrKind::print_text`
  and `AttrKind::parse_text`, which default to the attribute syntax; a
  keyword kind writes a bare identifier, read back with
  `asm_format::parse_keyword`, as `tribute_control.perform` writes its
  `operation_kind`. `custom(D(a, b))` leaves the
  operands, attributes, successors, and regions it names to `D`'s
  `asm_format::OpAsmDirective`, as MLIR's `custom<D>` does; `clif.switch`
  writes each case with its target as `[0: ^first, 5: ^second]` this way,
  `scf.index_switch` writes each case with its region on its own line
  through `OpAsmPrinter::newline`, and `tribute_control.handle` writes
  each arm after its binding with the arm's entry block arguments, through
  `AsmState::entry_args` and `OpAsmParser::parse_region_with_entry`.
  `type(x)` on a single operand writes its type, which the parser checks
  against the operand's definition.
  `signature(t, body)` writes the type of `t`, an `Attr<TypeOf<S>>`
  attribute, a fixed `Value<S>` operand, or a `Value<S>` result, as
  `(%a: A) -> R`, through the `asm_format::SignatureCodec` of `S`'s bound,
  with the inputs as the entry block arguments of `body`, which then elides
  its entry block, as `func.func` does. `args(r)` writes the entry block
  arguments of region `r` as `(%a: A, ..)` with their own types, and `r`
  elides its entry block. `functional_type(xs, results)` writes the types
  of operand `xs` and of the results as `(A, B) -> R`, as MLIR's
  `functional-type` does for `func.call @f(%a) : (A) -> R`; an operation
  without results names only `xs` and writes `-> ()`. The parser rejects
  written operand types that differ from the operands' types. `("kw" .. x^)?`
  opens with a literal and is written only when its anchor `x` is present;
  an optional `bool` anchor is a flag the group's literals stand for. A
  format may begin with any element, closes each variadic successor list
  with `")"` or `"]"`, writes no operand or `,` right after a variadic operand
  list, and writes results that may be absent in an optional group that ends
  the format or comes before a literal, as `(":" types(..)^)?` or
  `("->" "(" types(..)^ ")")?`. A format need not write a result type the
  declaration fixes; the parser then takes it from the schema, and the
  printer uses the format only for operations whose results have that
  type, as `arith.cmpi slt, %a, %b : core.i32` leaves out its `core.i1`
  result. An
  operand list stays on its line, so an empty one does not read the next
  line's `%r = ..`.
  The macro reports a broken rule, a missing entity, or one written twice at
  the element at fault. An operation the format cannot spell without loss
  prints generically, as `"dialect.op"(%a)` with a quoted name.
- `#[asm_format]` without elements on an operation requires
  `trunk_ir::asm_format::OpAsmFormat` for its wrapper, which prints and
  parses the operation's custom syntax by hand. Generic syntax stays
  readable for every operation. See [printing](#printing) and
  [parsing](#parsing) for the printer and parser a custom format works
  through.
- On a type `struct`, `#[verify]` requires `trunk_ir::type_verifier::VerifyType`
  and `#[asm_format]` requires `trunk_ir::asm_format::TypeAsmFormat`. A
  hand-written `TypeDef` adds the same hooks with `with_verifier` and
  `with_asm_format`. A `#[verify]` type's wrapper accepts only types that
  pass the verifier, so its `params(..)` builder's `intern` runs the verifier
  and returns a `Result`. `#[alias_hint]` requires
  `trunk_ir::asm_format::TypeAliasHint`, which writes the alias name the
  printer gives the type when it generates aliases, as MLIR's `getAlias`
  does, so a hint can build a name from the type's parameters, as
  `heap.box` writes `Point_box`; writing nothing suggests none. A
  hand-written `TypeDef` adds it with `with_alias_hint`.
  `#[implements(..)]` on a type registers the wrapper's
  [type interfaces](#type-interfaces).
- `#[identified]` on a type requires `trunk_ir::type_def::IdentifiedType`,
  whose `identifier` reads an instance's identifier; a hand-written
  `TypeDef` adds it with `with_identifier`. An instance with an identifier
  is an [identified type](../../design/ir.md#식별-타입), and one without is
  an ordinary type, so one definition can have both, as LLVM's struct type
  does. An identified type's data is a key, and
  `IrContext::bind_type_body` binds its body once, which
  `IrContext::type_body` reads. Its `TypeAsmFormat` writes the body where
  `AsmPrinter::identified_body` returns one, and reads a written body with
  `AsmParser::bind_type_body`. The printer gives every identified type a
  module reaches an alias named by its identifier, which takes precedence
  over an alias hint. `validation::validate_type_bodies` rejects an
  identified type without a body.
- The function syntax `<(inputs) -> results, {attrs}>` belongs to the
  signature types that register it: their `TypeAsmFormat` calls
  `func::print_signature_type` and `func::parse_signature_type`, which
  store it in the generic form with `num_inputs`/`num_results`. The core
  printer and parser have no function syntax of their own, so another
  dialect's `*.func_sig` uses the generic form unless it registers the same
  hooks.
- A hand-written `TypeDef` is a `static` registered with
  `trunk_ir::register_type_def!(&DEF)`. Dialect crates never use
  `inventory` directly; registration goes through `#[dialect]` and these
  macros.

Each operation gets a builder that groups inputs by entity kind. For the
declarations above:

```rust
let sum = arith::Addi::operands(lhs, rhs).build(ctx, loc); // result is `T`
let cmp = arith::Cmpi::operands(lhs, rhs) // or `Op::operands()` without operands
    .predicate(CmpiPredicate::Slt)         // attributes by name
    .build(ctx, loc);                       // result is `core.i1`
let called = tribute_cps::CallIndirect::operands(callee, args) // result is `S::Result`
    .convention(CallingConvention::Cps)
    .build(ctx, loc);
```

The builder infers result types that are fixed types, variables bound by a
single operand or a required attribute, or projections of such variables;
`.results(..)` exists only when they are not all inferred, as for
`-> Value<impl IntegerLike>`. Result types,
regions (`.regions(..)`), and successors (`.successors(..)`) are each set in
one call, in declaration order; variadic successors are passed as an
iterator. Missing required inputs panic in `build`; the builder does not check
input types.

**Operation definition**: every generated operation wrapper exposes
`DialectOp::DEF`, the `static` `op_def::OpDef` the declaration emits.
`OpDef::of(ctx, op)` reads it from the operation's name handle. An `OpDef`
holds the declarative `op_schema::OpSchema` and the hooks its declaration
opts into, such as `#[verify]` and `#[asm_format]`. `OpSchema::verify` runs
the declarative stages: counts and attributes, individual type constraints,
variable bindings, then projections and type lists. `OpDef::verify` adds the
verifiers of the declared [flags](#operation-flags) and then the `#[verify]`
hook after them; each stage runs only if the earlier ones passed.
`validate_operation_verifiers` runs `OpDef::verify` on each operation.
Remaining operation-specific checks run afterwards and may assume the
declared shape. The `tribute_control` local validator and the native and Wasm
backend boundaries (`validate_clif_ir`, `validate_wasm_ir`) run
`OpDef::verify` the same way before their own checks, so those checks
cover only what the definition cannot express, such as symbol lookups,
enclosing callables, and region contents. Passes and backends assume
schema-valid input and do not repeat these checks; a test does not write a
schema-violating operation in generic form to exercise a pass. A check
that reads only the operation itself belongs in its `#[verify]` hook; the
`tribute_control` local validator reaches each operation's checks on its
placement and regions through the `LocalValidation` interface.
Debug builds also run `validate_op_schemas`, the declarative stages, the
flag verifiers (`OpDef::verify_flags`), and the block-ending rule without
the `#[verify]` hook, after every pipeline pass, reporting the pass that
left an operation in violation. A pass that retypes a value before target
type conversion inserts `core.unrealized_conversion_cast` back to the type
its uses declare. `PatternApplicator` does this for a staged conversion with
`with_auto_type_conversion(true)` and a `ConversionTarget`. It casts the
operands only of operations the target declares illegal. Where it retypes a
block argument or a replaced result that an operation the target has no rule
for still uses, it casts back to the old type if the new one violates that
operation's schema. A pass that erases or recovers a value's type emits any
representation change itself: `tribute_rt::convert_value` boxes or unboxes a
scalar crossing `tribute_rt.anyref` and casts every other pair, so a cast
before target conversion only retypes a value. A target
conversion converts every value's type, including cast results through
`UnrealizedCastConversionPattern`; its materializer builds only real
representation changes and never forwards a value of another type. A target
whose type system accepts subtype references writes those upcasts as its own
explicit operation, since schemas compare types exactly; the Wasm target's
`ReferenceUpcastPattern` turns them into `wasm.ref_upcast` by the backend's physical
assignability rule. The converter-free `ReconcileUnrealizedCasts` pass then folds
identities and cast chains, and a cast left after that is rejected by the
target emission boundary.
Typed accessors do not check the schema; for an optional region or result,
inspect the operation before calling the accessor. An interface queried on
unverified IR, such as `Branch` for the validator, reads attributes fallibly
and reports failure in its result; an interface queried only on IR that
satisfies its schema, such as `CallLike`, reads through the accessors.

### Printing

The printer is split as MLIR's is. A pre-pass builds an immutable
`printer::AsmState` before anything is written: the name of every value
(`%N`) and block label (`^bbN`) the printed operation writes, numbered in
the order the printer writes them, and the type aliases of each module.
The mutable `printer::AsmPrinter` writes to any `fmt::Write` and owns the
indentation: it writes the current indentation before the first character
of each line, so text written through it is indented and an empty line
stays empty. `printer::OpAsmPrinter` dereferences to it and adds the
structure of operations: regions, a region whose entry block the format
wrote (`print_region_without_entry`, `print_body`), new lines, and generic
form. `TypeAsmFormat::print`, `AttrKind::print_text`, and
`SignatureCodec::write_tail` take an `AsmPrinter`; `OpAsmFormat::print` and
`OpAsmDirective::print` take an `OpAsmPrinter`.

The leaves of the printed form are `Display` values of the state, written
with `write!` and the `Itertools::format` adapters
([code conventions](conventions.md#formatting-utilities)):

```rust
fn print(&self, p: &mut OpAsmPrinter<'_>) -> fmt::Result {
    let s = p.state();
    write!(p, "{} = my.op {} : {}", s.value(result), s.values(operands), s.ty(ty))?;
    write!(p, " {}", s.entry_args(body))?;
    p.print_region_without_entry(body)
}
```

`AsmState` offers `ty`, `attr`, `attr_dict`, `value`, `values`, `block`,
and `entry_args`; `printer::display_symbol_ref` and `display_symbol_text`
need no state. A format names nothing while printing. The
pre-pass, `printer::AsmNamer`, names each operation as its format writes it:
generic form names the results, then each region; a declarative format
follows its elements; a hand-written format names by default its results,
then each region in order, with fresh numbering for an operation isolated
from above. A hand-written format that writes names in another order, or
writes one name for values of several regions, overrides
`OpAsmFormat::assign_names` (or `OpAsmDirective::assign_names`), as
`tribute_control.lambda` shares each parameter across its bodies with
`AsmNamer::share`.

The entry points are `Display` values rather than functions that return a
`String`, as `Path::display` is: `op.display(ctx)` writes an operation, a
module with its type aliases, and runs the pre-pass for it on each write;
`ty.display(ctx)` writes a type in full. Write them with `write!` or
`format!`, and call `to_string()` only where a `String` is the result. A
tool that keeps the state across writes builds `AsmState::new(ctx, op)` and
writes through `OpAsmPrinter::new(&state, &mut out)`.

### Parsing

The parser reads text straight into the `IrContext`, as MLIR's does, with
no intermediate tree. `parser::AsmParser` reads types, attributes, symbols,
and tokens; `parser::OpAsmParser` dereferences to it and adds operands,
successors, block arguments, regions, and operations. Each piece is the
counterpart of the printer's piece that writes the same thing, and returns
IR: `parse_operand` (`AsmState::value`) a `ValueRef`, `parse_type` a
`TypeRef`, `parse_attribute` and `parse_attr::<K>` an `Attribute`,
`parse_attr_dict` an `AttributeMap`, `parse_successor` (`AsmState::block`)
a `BlockRef`, `parse_entry_args` (`AsmState::entry_args`) the `Argument`s a
header writes, and `parse_region`, `parse_region_with_args`
(`print_region_without_entry`), and `parse_region_with_entry` a
`RegionRef`. `TypeAsmFormat::parse`, `AttrKind::parse_text`, and
`SignatureCodec::{parse_tail, build}` take an `AsmParser`;
`OpAsmFormat::parse` and `OpAsmDirective::parse` take an `OpAsmParser`.

```rust
fn parse(p: &mut OpAsmParser<'_>, state: &mut OperationState) -> ParseResult<()> {
    let callee = p.parse_operand()?;
    let args = p.parse_delimited("(", ")", |p| p.parse_operand())?;
    p.parse_punct(":")?;
    state.result_types.push(p.parse_type()?);
    let params = p.parse_entry_args()?;
    state.regions.push(p.parse_region_with_args(&params)?);
    state.operands = std::iter::once(callee).chain(args).collect();
    Ok(())
}
```

An `OpAsmFormat` fills the `parser::OperationState`; the parser creates the
operation, reads a declared default as absent, and names the results the
text wrote before `=` (`OpAsmParser::num_results` tells how many). A
format reads its own `@name`. An `OpAsmDirective` returns one
`ParsedEntity` for each entity its element names. A `TypeAsmFormat` that
finds text that is not its syntax returns `None` before it reads anything,
and the parser reads the generic form instead.

Names resolve as they are read: a value name in this or an enclosing
region, a block label in the same region. A block is created at its first
mention and filled where its label is defined; a value used before its
definition, such as a later block's argument, gets a placeholder that the
definition replaces. Every error carries its byte offset in the text,
including an undefined name, which is reported at its first use.

A piece does not backtrack. `parse_*` reads its construct or fails;
`parse_optional_*` returns `None`, leaving the text as it was, when the
construct is absent, and fails like `parse_*` once it has begun. A format
tells its alternatives apart with optional pieces before it reads further.
Operations, blocks, regions, and values are created only after a piece
has committed to its construct, so an absent one leaves nothing in the
context; types and strings interned on the way are content-addressed and
change no IR. `parse_token` and `parse_optional_token` read a token of a
format's own with a `parser::lexer` function or another winnow parser of
text. `parser::parse_module`, `parse_type`, and `parse_attribute` read a
whole text.

## Operation Interfaces

An operation interface is a trait that operation wrappers implement,
declared with `#[trunk_ir::op_interface]`:

```rust
#[op_interface]
pub trait Branch: DialectOp {
    fn successors(&self, ctx: &IrContext) -> Result<BranchSuccessors, ControlFlowInterfaceError>;
}
```

An operation declares the interfaces it implements in its `#[dialect]`
declaration, and implements each one next to it:

```rust
#[trunk_ir::dialect]
mod cf {
    #[implements(Branch)]
    fn br(args: Variadic<_>) {
        #[successor(dest)]
        {}
    }
}

impl Branch for Br {
    fn successors(&self, ctx: &IrContext) -> Result<BranchSuccessors, ControlFlowInterfaceError> { .. }
}
```

Each method takes `&self`, then the context (`&IrContext` or
`&mut IrContext`), and may be generic over lifetimes only; default bodies
are dispatched like other methods. A result borrowed from the context names
the context's lifetime, since elision would tie it to `&self`, as
`direct_callee` does below. The trait hooks a declaration opts into, such as
`Verify` and `OpAsmFormat`, take `&self` the same way. `#[implements(..)]`
registers the implementation by the operation's name, and a missing `impl`
is reported at its entry. The paths resolve where the `#[dialect]` module is declared.
Registering an operation twice for one interface panics when that interface
is first queried. An operation that `#[dialect]` does not declare, or an
interface added to another crate's operation, is registered with
`register_interfaces!(Op: InterfaceA, InterfaceB; Other: InterfaceC)`.

The macro generates `DynBranch`, a copyable handle to an operation and its
implementation:

```rust
if let Some(branch) = DynBranch::get(ctx, op) {
    let successors = branch.successors(ctx)?;
}
let is_branch = DynBranch::is_implemented(ctx, op);
```

Every interface query starts from the handle. A query that combines
interfaces, or turns a missing implementation into an error, is an
associated function in a hand-written `impl DynFoo` block next to the trait,
such as `DynRegionBranch::value_transfer(ctx, op, point, successor)` and
`DynCallableExit::prove(ctx, op)`. Other queries call the handle's methods
directly, getting the handle once when they ask it several things:

```rust
let call = DynIndirectCallLike::get(ctx, op)?;
let (callee, signature) = (call.indirect_callee(ctx)?, call.exact_signature(ctx));
```

Any crate can declare an interface; an implementation follows the orphan
rule, so it lives with the interface or with the operation.

### Operation Flags

An operation flag is a property without behavior, such as `Pure` and
`IsolatedFromAbove` in `trunk_ir::op_flag`. An operation lists its flags in
`#[flags(..)]`; they are stored in its `OpDef`, so a flag has no
per-operation `impl` and no registry:

```rust
#[trunk_ir::dialect]
mod arith {
    #[flags(Pure)]
    fn addi<T: IntegerLike>(lhs: Value<T>, rhs: Value<T>) -> Value<T> {}
}

let removable = Pure::is_set(ctx, op); // `OpFlag::is_set`
let isolated = def.has_flag::<IsolatedFromAbove>();
```

Only the dialect that defines an operation sets its flags. A property that
another crate attaches to an operation it does not define is an interface,
even without methods. Any crate declares a flag as a unit struct with
`#[trunk_ir::op_flag]`, which adds the `static` `OpFlagDef` that identifies
it by address and its `OpFlag` impl:

```rust
#[op_flag]
pub struct Pure;
```

A flag whose property is an invariant checks it once, for every operation
that declares it, as an MLIR trait's `verifyTrait` does.
`#[op_flag(verify)]` requires `op_flag::VerifyFlag` for the flag, and
`OpDef::verify` runs it after the declarative stages and before the
operation's `#[verify]` hook, so every caller of `OpDef::verify`, including
the backend boundaries, checks it. A violation is an `OpViolation::Flag`
naming the flag. The verifier may walk the operation's regions:
`IsolatedFromAbove` rejects an operand anywhere in them whose value is
defined outside the operation, and does not enter a nested operation with
the flag, which checks itself. `validate_value_integrity` still checks value
visibility between regions, starting a new scope at each `IsolatedFromAbove`
operation. A flag's invariant holds at every stage of the pipeline, unlike
a `#[verify]` hook's, so the per-pass debug checkpoint
(`validate_op_schemas`) runs every flag verifier through
`OpDef::verify_flags` and reports a broken invariant at the pass that
broke it.

`Pure` states no invariant. `NoTerminator` changes the rule for the blocks
of operations without it, so it has no verifier.

`Pure` lets DCE remove an operation whose results are unused, so an
operation that can reach a defined trap, such as an array range check or
integer division by zero, does not declare it. Unlike MLIR, where such an
execution is undefined and only speculation cares, a reachable trap here is
an observable end that optimization must keep
([trap rules](../../design/tribute-dialects.md#trap)). A trap that guards a
precondition every compiler-generated use establishes, as `list.head` does,
is an assertion and leaves the operation pure.

`Terminator` marks an operation that must be the last of its block, as
MLIR's `IsTerminator` does. It says nothing about where control goes, which
`CallableExit`, `Branch`, and `RegionBranchTerminator` describe; every
operation implementing one of those, and every unconditional trap, carries
it, as does `wasm.yield`, which ends a Wasm structured region. A
conditional branch that may fall through (`wasm.br_if`, `clif.trapnz`)
does not. Its verifier, as `IsTerminator::verifyTrait` is, rejects a
flagged operation that is detached or that some operation follows, so every
caller of `OpDef::verify` and the debug checkpoint check it. Test whether an
operation ends its block with `Terminator::is_set` rather than a list of
names, and leave its placement to the flag rather than repeating it in a
dialect validator.

Every block must end in a `Terminator`, unless the operation that owns its
region declares `NoTerminator`, as MLIR's `NoTerminator` does:
`core.module`, `ability.decl`, `clif.data`, and `wasm.elem`. This rule
concerns operations without a flag, so it stays a structural check, which
the operation verifier, `validate_op_schemas`, and the backend boundaries
(`validate_block_endings`) run. A pass that builds a structured
operation whose every arm leaves the callable puts `func.unreachable` after
it.

### Type Interfaces

A type interface is the same mechanism for types, declared with
`#[trunk_ir::type_interface]` on a trait over `DialectType`. A `#[dialect]`
type lists it in `#[implements(..)]`, and `register_interfaces!` registers
the impl for a type declared elsewhere:

```rust
#[type_interface]
pub trait ManagedRefType: DialectType {}

#[trunk_ir::dialect]
mod closure {
    #[implements(ManagedRefType)]
    struct Closure<FuncType>;
}

impl ManagedRefType for Closure {}
impl ManagedRefType for core::Bytes {}
register_interfaces!(core::Bytes: ManagedRefType);

let managed = DynManagedRefType::is_implemented(ctx, ty);
```

The registry is keyed by type name. A method is called on the type's
wrapper, so `DynX::get(ctx, ty)` returns a handle, whose `ty()` is the
queried type, only for a type that passes its definition's shape and
verifier, and `None` for a malformed one; every method may then be queried
on the handle, including on unverified IR. `DynX::is_implemented` answers
by name alone, as a marker interface does.
A hook that core infrastructure reaches through the definition, such as a
verifier, an assembly format, an alias hint, or an identifier, belongs on
`TypeDef` instead.

### Dialect Interfaces

A dialect interface is the same mechanism for a whole dialect, declared
with `#[trunk_ir::dialect_interface]` on a trait over `ops::Dialect`.
`#[dialect]` generates a `Dialect` marker in each dialect's module, which
implements the interface and is registered with `register_interfaces!`:

```rust
#[dialect_interface]
pub trait ConstantMaterializer: Dialect {
    fn materialize_constant(&self, ctx: &mut IrContext, value: Attribute,
                            ty: TypeRef, location: Location) -> Option<OpRef>;
}

impl ConstantMaterializer for arith::Dialect { .. }
register_interfaces!(arith::Dialect: ConstantMaterializer);

let materializer = DynConstantMaterializer::get(op_name.dialect(ctx));
```

The registry is keyed by dialect name, so `DynX::get(dialect)` and
`DynX::is_implemented(dialect)` take the name alone. Use one for a question
the dialect answers without an operation to ask, such as which operation
holds its constants.

### Folding

An operation folds by implementing the `Fold` interface of
`transforms::canonicalize`; the doc comment on `Fold` states the contract.
A fold reads an operand's constant with `constant_value` or
`const_int_value`, which accept any operation implementing `ConstantLike`,
and returns `FoldResult::Constant(attr)` for a constant result. The
canonicalize driver builds that constant through the folded operation's
dialect's `ConstantMaterializer`
([folding](../../design/ir.md#folding과-상수-materialization)). The
materializer returns a detached operation, or `None` without changing the
IR when the dialect has no constant for the value and type.

## Working with IR

A declared type is built like an operation: start from its parameters in
declaration order, set attributes by name, and intern it. `param_attrs` sets
the parameters' own attributes. A `#[verify]` type is verified when it is
interned, so its `intern` returns a `Result`; other types return the
wrapper. Convert a wrapper with `.as_type_ref()`:

```rust
let nil_ty = core::Nil::params().intern(ctx).as_type_ref();
let ref_ty = core::Ref::params(pointee).nullable(false).intern(ctx);
let func_ty = func::func_sig(ctx, params, [return_ty]).as_type_ref();
```

The source signature `tribute_control.func_sig` is declared by hand but is
built the same way. It has no calling convention; a `tribute_cps` operation
declares the convention it was assigned:

```rust
let callback = tribute_control::FuncSig::params([i32_ty], i32_ty)
    .row(row)
    .intern(ctx);
```

String attribute values live in the context's string pool; an attribute
holds only a `StringRef`. Create and read them through the context, and do
not carry a `StringRef` to another context:

```rust
let abi = ctx.string_attr("C");
attrs.view_mut(ctx).insert("abi", abi);
let is_c = ctx.op_attrs(op).get_str("abi") == Some("C");
let value: &str = string_const.value(ctx); // generated accessor
```

A builder setter for a string attribute takes a `StringArg`: a `StringRef`,
or text as a `Cow<'static, str>` (a `&'static str` or an owned `String`).
The builder interns text when it creates the operation, so `.code("oob")`
and `.sym_name("main")` need no context. Pass text directly
instead of constructing a `Symbol` solely for a string attribute. For a borrowed
runtime name, pass `ctx.intern_str(name)`. `Symbol` and `SymbolPath` do not convert
to a string argument automatically. For an existing symbol, pass
`ctx.intern_symbol_text(&symbol)` explicitly. `SymbolPath` represents a symbol
reference; use `path.to_string()` when its textual spelling is needed as a
string value.

A generated string accessor returns the text, like MLIR's `getValue()`.
`<name>_ref` returns the `StringRef`; use it to copy the
value into another operation without borrowing the context or interning
again:

```rust
let copy = adt::StringConst::operands()
    .value(string_const.value_ref(ctx))
    .results(ty)
    .build(ctx, loc);
```

Attribute keys are names, not symbols: an `AttributeMap` keys its entries by
`StringRef` in the same pool, ordered by their text. The map itself offers
only what needs no key text (`len`, `iter` over `StringRef` keys, `values`);
every lookup and change goes through a view bound to the context:

- `ctx.op_attrs(op)`, `ctx.type_attrs(ty)`, and `attrs.view(ctx)` for any
  other map read by key text or handle, `get_type("type")`, and print keys
  and string values as text with `{:?}`.
- `ctx.op_attrs_mut(op)`, `ctx.block_arg_attrs_mut(block, i)`, and
  `attrs.view_mut(ctx)` for a map outside the context change it, interning
  new keys. The view borrows the context, so build any value that needs the
  context before taking it.

```rust
let callee = ctx.op_attrs(op).get_symbol_ref("callee");
let is_bodyless = !ctx.op_attrs(op).contains_key("body");
let name = ctx.string_attr("x");
let mut attrs = ctx.op_attrs_mut(op);
attrs.insert("type", Attribute::Type(ty));
attrs.remove("signature");
ctx.block_arg_attrs_mut(block, 0).insert("bind_name", name);
```

`AttributeMap::from_entries(ctx, [("bind_name", name)])` builds a map, and
`AttributeMap::from_refs(ctx, entries)` builds one from keys already pooled
in the context, such as the entries of another map. A type is built with
`TypeDataBuilder`, whose `attr` keys are interned when it is built:
`TypeDataBuilder::new("core.i32").intern(ctx)` builds and interns it.

Attributes that embed types (directly or inside `List`/`Dict` values) are
converted and inspected through the shared traversal instead of matching
individual variants:

```rust
let converted = attribute.map_types(|ty| converter.convert_type_or_identity(ctx, ty));
attribute.visit_types(&mut |ty| seen.push(ty));
```

A name that refers to a symbol table definition is an `Attribute::SymbolRef`
(`callee = @foo`, declared `Attr<SymbolRef>`). It holds a `SymbolPath`, one
`Symbol` per component, resolved as MLIR resolves symbols: the first component
in the module nearest to the operation that holds the reference, never in an
enclosing one, and each further component in the module the previous one
names. Definition names and other fixed names are strings. Collect the
references an operation makes with the shared traversal rather than by
listing attribute names:

```rust
ctx.op(op).attributes.visit_symbol_refs(&mut |path| referenced.push(path.clone()));
```

A path is built from its components: `SymbolPath::new(["main"])` is a
definition in the root module, and `SymbolPath::new(["left", "helper"])` is
`helper` in the module `left`. Text and symbols do not convert into a path,
so the components are always spelled out. A name is never split:
`SymbolPath::new(["left::helper"])` is one component, a root definition whose
name contains `::`. The printer writes
`@left::@helper` for the nested path and `@"left::helper"` for the single
name. Read a path with `leaf()`, `modules()`, and `as_simple()`; it
dereferences to the slice of its components, so a function that only reads
a path takes `&[Symbol]`. A path compares with another path, or with an
array of its components: `path == ["std", "io", "Io"]` compares text
component by component, and `path == [symbol!("main")]` compares atoms.
The path without components, `SymbolPath::root()`, is the root module, and
`parent()` is the module that encloses a path. Build a nested path with
`module.child(name)`, replace the last component with `sibling(name)`, and
walk nested modules with `push` and `pop`. A definition's path and a symbol
reference have at least one component, so `leaf()` is `None` only for the
root module; IR validation rejects a reference to it.
A definition is identified by its operation, not by a path. `SymbolTable`
holds one scope per symbol table operation, and the analyses that name
functions (call graph, global DCE, the inliner) are keyed by the defining
`OpRef`. Resolve a reference from the operation that holds it with
`SymbolTable::resolve(ctx, op, path)`, or from a given table with
`resolve_in(ctx, table, path)`; an unresolved or duplicated name yields
`None`. `symbol_table::qualified_name` spells a definition's path from the
root for diagnostics only; do not look a written reference up by it.

A compiler-owned runtime item is identified by its canonical path under
`std::runtime`: lowering reads a runtime function with
`tribute_ir::runtime_items::RuntimeFunction::lookup` and a runtime type with
`runtime_items::runtime_type`, which reads the root module's `tribute.types`
dictionary through `tribute_ir::metadata`. See
[the runtime module](../../design/modules.md#compiler-소유-runtime-모듈).

A direct call operation implements the `CallLike`
[operation interface](#operation-interfaces), declared with
`#[implements(CallLike)]`, so analyses can tell its callee
from an address reference. Each implementation names its callee through the
wrapper's accessor:

```rust
impl CallLike for Call {
    fn direct_callee<'a>(&self, ctx: &'a IrContext) -> &'a SymbolPath {
        self.callee(ctx)
    }
}

let callee = DynCallLike::get(ctx, op).map(|call| call.direct_callee(ctx));
```

Every other reference an operation holds takes its target's address, which
the call graph records as an escape.

Per-parameter attributes (`param_attrs`, see
[the type model](../../design/ir.md#타입-매개변수-속성)) are built with the
parameter they describe and read back by position:

```rust
let sig = func::func_sig_with_param_attrs(
    ctx,
    [(env_ty, AttributeMap::new()), (value_ty, attrs)],
    [],
    AttributeMap::new(),
);
let first = sig.input_attrs(ctx).next();
let data = ctx.get_type(sig.as_type_ref());
let value_attrs = data.param_attrs(1);
```

A rebuild that inserts or removes parameters edits the parameter/attribute
pairs through `FuncSig::rebuild`, so each attribute stays with its parameter.
Copying the attributes into `func_sig_with_attrs` would keep the old
positions:

```rust
let rebuilt = sig.rebuild(ctx, |inputs, _| {
    inputs.insert(index, (env_ty, AttributeMap::new()));
});
```

An inserted parameter carries whatever its inserting layer's contract assigns.
Inside the representation/ABI boundary, a parameter inserted into a physical
callable takes `target_abi::physical_parameter_attrs(convention)`, so it has
the same ownership contract as the callable's other inputs.

Operations are created with their builders:

```rust
let c = arith::Constant::operands()
    .value(Attribute::Int(42))
    .results(i32_ty)
    .build(&mut ctx, loc);
```

Matching uses typed wrappers (see [code conventions](conventions.md) for
✅/❌ patterns):

```rust
if let Ok(func) = func::Func::from_op(&ctx, op) { ... }
if func::Call::matches(&ctx, op) { ... }
```

### Operation and Type Names

`OperationData::name` is an `OpName` and `TypeData::name` a `TypeName`, one
handle for the dialect and the name together, as MLIR's `OperationName`
is (see [the IR contract](../../design/ir.md)). A name declared by
`#[dialect]` is registered: its handle points to the `static` definition the
declaration emits (`OpDef`, `TypeDef`), so it is valid in every context and
compares by address. A typed wrapper's `NAME` is that handle, and `matches`
compares it. Any other name, such as an operation the parser reads in
generic syntax or a test dialect's, keeps its text in the context's string
pool and is valid only in that context.

Builders take a definition, a handle, or the `dialect.name` text, split at
its first `.`; text is resolved when the builder builds, to the registered
definition when there is one:

```rust
let op = OperationDataBuilder::new(loc, "test.op").build(ctx);
let copy = OperationDataBuilder::new(loc, ctx.op(op).name).build(ctx);
let ty = TypeDataBuilder::new(core::I32::NAME).intern(ctx);
let name: OpName = ctx.intern_op_name("test.op");
```

Read a name's text through the context, the way a string attribute is read:
`name.dialect(ctx)`, `name.strip_dialect(ctx)`, and `name.display(ctx)` for
`dialect.name`. Prefer a wrapper's `matches` to comparing text; compare text
with `name.is(ctx, "dialect.name")` only for a name no wrapper declares.
Compare a dialect with the constant `#[dialect]` generates for it,
`name.dialect(ctx) == wasm::DIALECT_NAME`, rather than a string literal.

A query about one entity is a method of its reference that takes the
context, as a typed wrapper's accessor is, so the same question has one
name on each kind of entity. The parent queries take this form:
`op.parent_block(ctx)`, `op.parent_region(ctx)`, and `op.parent_op(ctx)`,
`block.parent_region(ctx)` and `block.parent_op(ctx)`, and
`region.parent_op(ctx)`, as MLIR's `getBlock`, `getParentRegion`, and
`getParentOp` are. `op.ancestors(ctx)` iterates the enclosing operations,
nearest first, and `op.ancestors_with_regions(ctx)` pairs each with the
region that holds the previous one, for a walk that asks which region of an
owner it came from. `a.is_ancestor(ctx, b)` asks whether `b` is `a` or
nested in it, and `is_proper_ancestor` excludes `a` itself, as MLIR's
`isAncestor` and `isProperAncestor` do; regions have `is_ancestor`. Write a
new query in this form; the context's `op_*`,
`block_*`, and `value_*` accessors predate it.

The parent link fields (`parent_block`, `parent_region`, `parent_op`) are
private to trunk-ir; the context sets them as an entity is attached. The
context builds a detached block or region from its parts:
`ctx.create_block(location, args)` and
`ctx.create_region(location, blocks)`, which links the blocks it is given.
Attach an operation to a block with `push_op`, `insert_op_before`,
or `set_block_ops`, a block to a region with `push_block` or
`insert_block_before`, and a region to an operation with
`push_op_region`, as MLIR's `Block::push_back` and `Region::push_back`
do. `rewrite::split_block` places the tail of a block right after it.
Each of them panics on an entity that is already
attached. The `ops` and `blocks` lists are still public: change them
through these methods rather than the field, which would leave the links
behind.

An operation's regions and successors are read through the context, not
through `OperationData`: `ctx.op_regions(op)` and `ctx.op_successors(op)`
iterate `RegionRef`/`BlockRef`, `ctx.op_region(op, i)` and
`ctx.op_successor(op, i)` index them, and `op_region_count` /
`op_successor_count` give their lengths. Ask `op_has_regions` /
`op_has_successors` whether a list is empty: the region list is linked, so
counting it walks every region. Change them through the context's
methods (`push_op_region`, `clear_op_regions`, `detach_region`,
`set_op_successor`, `truncate_op_successors`), which keep region parent
links consistent. Prefer a typed accessor such as `func.body(ctx)` when the
operation's wrapper declares the region.

`op_region` and `op_successor` return `Option`. Outside tests, do not
`unwrap()` them: propagate a missing entry with `?` or `ok_or_else` into the
function's error, fall back as a printer does to generic output, or use
`expect` with a message that names the violated contract.

When a loop must mutate the IR while walking such a list, collect a snapshot
into the list's `SmallVec` alias rather than a `Vec`. These lists rarely
exceed four entries, so the alias does not allocate:

```rust
let regions: RegionList = ctx.op_regions(op).collect();
let successors: BlockList = ctx.op_successors(op).collect();
let ops: OpList = ctx.block(block).ops.clone();
for region in regions {
    rewrite_region(ctx, region);
}
```

Tests compare such a list with a `smallvec_inline!` literal, or compare its
slice with an array, instead of collecting into a `Vec`:

```rust
let regions: RegionList = ctx.op_regions(op).collect();
assert_eq!(regions, smallvec_inline![body, completion]);
assert_eq!(regions[..], [body, completion]);
```
