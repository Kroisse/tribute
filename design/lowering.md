# Lowering Pass Architecture

TrunkIR lowering is dialect-based and incremental. Passes should lower one
semantic layer at a time, keep mixed-dialect IR valid between steps, and verify
the boundaries they claim to establish.

## Design Decisions

| Topic | Decision |
| ---- | ---- |
| Pass shape | Dialect-specific passes, not one monolithic lowerer |
| Rewriting | `PatternApplicator` fixpoint rewrites |
| Conversion | One configured target controls rewriting and verification |
| Type adaptation | Explicit opt-in, independent of conversion legality |
| State | Precomputed analyses or immutable plans, not mutable pass state |
| Boundaries | `ConversionTarget` verification, not `Module<Phase>` types |
| Failure | Structured pass errors propagated by `PassManager` |

## Pass Failures

Expected pass failures return a typed source through the pass `run` result; they
do not panic. `PassManager` attaches the failing pass name as `PassError`, stops
before later passes or nested managers, and propagates `PassResult<T>` to the
compiler pipeline. Verifier failures use the same path.

Instrumentation runs only after a pass succeeds. The verifier then runs on the
successful result; a verifier failure stops the pipeline before further work.

## Operation-Anchored Scheduling

Use nested pass managers for transformations whose contract is scoped to one
operation instance instead of the whole module. In particular, intraprocedural
passes should target `func.func` through `PassManager::nest::<func::Func>()`
when they do not create, erase, or retarget sibling functions and do not need
module-wide symbol or call-site decisions.

Nested pass-manager anchors must declare the `IsolatedFromAbove` flag.
This keeps nested pipelines on operations whose regions can be reasoned about
without capturing values from the parent scope. `func.func` and `core.module`
are valid anchors; region-bearing control-flow operations such as `scf.if`
remain part of their enclosing function pipeline unless a documented exception
is added.

Run a nested pipeline coherently for one anchor before advancing to the next
matching operation. Module passes remain responsible for symbol-table changes,
function creation or deletion, cross-function call rewrites, global DCE, and
pipeline-boundary conversion checks.

`PatternApplicator` and local region transforms support `func.func`-anchored
application for these passes. For example, `Canonicalize` and
`EliminateDeadCode::<func::Func>::new()` run cleanup under one `func.func`
scope, and `ScfToCf` lowers structured control flow inside one
function.
Module-wide entry points explicitly apply the same transform to all functions.
Production scheduling uses nested function passes when the transform does not
create functions, delete functions, or rewrite cross-function symbols.

## Conversion Modes

Use partial conversion when a pass only promises to remove a declared illegal
set from one step. Unknown operations may remain for later passes.

Use full conversion at pipeline boundaries. Full conversion fails on both
illegal and unknown operations, so every allowed operation must be declared
legal by the boundary target.

Shared lowering passes must not call unchecked `apply_partial` when their API or
name claims to complete a lowering stage. Use named `ConversionTarget`s for
pipeline boundaries instead of open-coding legality rules per pass.
Failed boundaries report `rewrite::ConversionError`.

The shared effect pipeline establishes the `ability-lowered` partial boundary
after `LowerHandleDispatch`: residual `ability.*` operations are illegal, while
operations owned by later lowering stages remain unknown and are allowed.

The effect ABI boundary is represented by `effect.*` operations. Shared ability
lowering may produce `effect.extend`, `effect.dispatch_tail`, and
`effect.dispatch_cps`; backend-specific lowering must eliminate them before a
backend-ready full conversion target. Shared passes must not lower these
operations by inspecting concrete Marker fields or backend closure layouts.
Both targets map the ABI to calls to the evidence runtime items of
[`std::runtime::evidence`](cps-effects.md#handle-evidence-extension--handler-closures)
and lower dispatch to evidence lookup and closure unpacking. Ordinary
source-result calls become `func.call_indirect` and CPS transfers become proper-tail
`func.tail_call_indirect`. Native dialect lowering turns them into
`clif.call_indirect` and `clif.return_call_indirect`, and Wasm dialect lowering
into `wasm.call_indirect` and `wasm.return_call_indirect`.

## Legality Precedence

`ConversionTarget` legality is structural, not callback-order based:

1. operation dynamic rule
2. operation static rule
3. dialect dynamic rule
4. dialect static rule
5. unknown-operation dynamic fallback
6. `Unknown`

Dynamic rules return `Legal` or `Illegal` to decide at that tier. Returning
`Defer` continues to the next structural tier. Re-registering the same static
or dynamic key is invalid; operation-level rules may intentionally override
dialect-level rules.

## Recursive Legality

A legal operation may be marked recursively legal. Conversion verification and
pattern application then treat the operation as an opaque legal boundary: the
operation itself is checked, but its nested regions are not inspected by that
conversion target.

Recursive legality applies in both partial and full conversion modes. Without
the recursive marker, descendants of a legal operation are still visited and
checked normally. Static recursive legality requires the same operation to be
registered as statically legal. Dynamic recursive legality is operation-specific
and applies only when that operation's dynamic rule returns `Legal`.

## Pattern Rewriting

Patterns match one operation family and mutate through `PatternRewriter`.
`PatternApplicator` applies patterns to a fixpoint: it sweeps every operation in
the scope once, then offers only the operations a rewrite may have enabled a
pattern on, until a round changes nothing. Its conversion target controls
legality-aware rewriting and final verification.
Type adaptation is enabled separately when a pass needs it.

Rules:

- A pattern decides only from the IR and read-only data it borrows from the
  driver. Output the driver reads back, such as a count, never decides a later
  rewrite. A pattern does not cache IR facts between matches; later rewrites
  make them stale.
- A pattern changes attached IR only through `PatternRewriter`. The applicator
  revisits the operations those changes touch, the users of replaced values,
  the definers of operands, and the ancestors of the rewritten operation; a
  change made directly on attached IR is not revisited. Debug builds check at
  the fixpoint that no pattern still matches.
- A pattern that matches only some operation names declares them as its
  roots; the applicator offers it only those operations, in the order the
  patterns were added. A pattern for one operation names its typed wrapper,
  which is its only root.
- Prefer focused patterns over large manual tree walks.
- Use explicit partial or full conversion entry points when legality matters.
- Keep exact API behavior in Rustdoc near `ConversionTarget`,
  `ConversionMode`, `PatternApplicator`, and `PatternRewriter`.

## Pipeline Order

This section is the single source of the concrete pass order after the
frontend. Other documents summarize it and link here. The order is one chain of
stages, which `stage_passes` in `src/pipeline.rs` builds; each compiler entry
point runs a contiguous range of it. The contracts each stage establishes
belong to [abi-boundary.md](abi-boundary.md) and
[cps-effects.md](cps-effects.md).

```text
ast_to_ir           source-logical tribute_control IR, without conventions
Specialize          unreferenced source function elimination (reachable
                    functions only), dead pure operation elimination,
                    convention class specialization (tribute_cps),
                    unreferenced source function elimination again
CheckFnArms         reject fn-arm calls that reach a Cps callee
LegalizeCps         tribute_control_to_cps, lower_continuation_frames,
                    lower_closure_lambda, intrinsic/List/slots/I/O
                    intrinsic lowering
LowerEffects        lower_ability_call, resolve_evidence,
                    lower_handle_dispatch
CheckArity          call arity check
── representation/ABI boundary ──
EnterTarget         value integrity check, global DCE (runtime functions
                    kept), function inlining, canonicalization, CPS callable
                    physicalization (physical signatures, root entry bridge,
                    value delimiters), closure lowering, target evidence
                    lowering
ExitBoundary        closure storage layout, literal expansion (Bytes and
                    String literals to adt values over adt.array_const),
                    representation selection (boxed adt values to heap.box;
                    unboxed values stay adt values and inline fields;
                    box access stays at the value level; boxed struct
                    types recorded in the module),
                    value integrity check, global DCE, canonicalization,
                    boundary exit verification
── target dialect lowering ──
LowerTarget         Wasm or native lowering (next two sections)
```

The [representation/ABI boundary](abi-boundary.md#representationabi-경계)
spans `EnterTarget` through `ExitBoundary`; every later pass consumes only its
exit contract. Emission (`emit_wasm`, `emit_native`) is not a stage: the
compiler runs it after the stage chain returns. Case pattern lowering is part
of `ast_to_ir`, not a separate pass.

## 출력 결정성

같은 compiler binary에 같은 입력(source와 `CompilationConfig`)을 주면 target의
representation/ABI 경계 출구의 IR text, native object의 바이트, Wasm module의
바이트가 같다. 새 database에서 compile하든, 다른 process에서 compile하든 결과는
달라지지 않는다. Native object를 runtime library와 link한 실행 파일은 선택한
sysroot와 linker에 따라 달라지므로 이 계약에 포함하지 않는다.

- Pass는 시간, 메모리 주소, thread 스케줄에 기대어 결정하지 않는다. 최적화
  예산은 시간이 아니라 fuel이나 반복 횟수로 센다.
- 순서 없는 컨테이너의 순회 순서는 출력에 드러내지 않는다. 그런 컨테이너를
  출력에 반영할 때는 정렬하거나, 삽입 순서가 결정적인 컨테이너를 쓴다.
- 병렬로 계산한 결과는 완료 순서가 아니라 정해진 순서로 합친다.

다른 기계나 OS 사이의 재현성과 source 경로의 정규화는 이 계약에 포함하지 않는다.

## Ownership Planning

Both targets plan ownership once, on structured IR, right after the
[boundary](#pipeline-order) exit and before target dialect lowering
([계획 지점](rc.md#계획-지점)):

```text
target-private lowering that creates managed values (structured control kept)
typed ownership/RTTI planning + explicit RC materialization
paired retain/release elimination
```

Target lowering after this point expands the planned RC operations and adds
none. The Wasm target's transitional WasmGC representation skips this stage.

## Wasm Lowering

The Wasm pipeline lowers target-independent dialects into `wasm.*` while using
analysis plans for type indices, function indices, data segments, imports, and
memory layout.

The Wasm target's memory model is the linear-memory representation
([wasm-backend.md](wasm-backend.md#linear-memory-표현)). It runs after
[ownership planning](#ownership-planning), lowers structured control with
`scf_to_wasm`, lowers object access and RC operations to linear-memory loads,
stores, and allocator calls, and has no GC type stages.

After the [boundary](#pipeline-order) exit, the transitional WasmGC
representation's dialect lowering runs:

```text
validate_lowerable_structured_control
unboxed value scalarization
heap_references_to_wasm
convert_builtin_layouts (heap.cell and heap.box included)
io_to_wasm
arith_to_wasm
scf_to_wasm
convert_signatures
func_to_wasm
wasm_func_signature_conversion
tribute_rt_to_wasm
const_to_wasm
adt_to_wasm
intrinsic_to_wasm
wasm_lowerer
convert_struct_layouts
verify_wasm_backend_ready
cast legalization + wasm.ref_upcast for reference upcasts + ReconcileUnrealizedCasts
finalize_wasm_gc_types
verify_wasm_emission_ready
```

`wasm-backend-ready` is a partial conversion boundary after dialect lowering.
It rejects residual `ability.*` and `effect.*` while allowing later-stage
infrastructure such as unrealized casts. The boundary's Wasm evidence stage
creates its own runtime helpers and lowers dispatch to ordinary or proper-tail
indirect calls with explicit exact signatures, so Wasm dialect lowering never
sees `effect.*`. Final GC indices are assigned only after
cast conversion and reconciliation; final emission validation rejects any
remaining `core.unrealized_conversion_cast` and checks the complete module
before producing a binary.

The lower-level `trunk-ir-wasm-backend` pass group handles target-independent
dialect conversion:

```text
arith_to_wasm
scf_to_wasm
func_to_wasm
```

`heap` is a Tribute dialect, so its Wasm lowering belongs to `tribute-passes`,
not to this pass group. `heap_references_to_wasm` lowers `heap.null` and
`heap.is_null` to GC reference operations, and `heap.cast` and the boundary
conversions to casts, and erases the `heap.boxed_layout` records.
`convert_builtin_layouts` then turns each `heap.box` into
the GC reference of its layout, which makes those casts identities apart from
a closure capture cast, and each `heap.cell` into the one-field struct that
holds its value. `adt_to_wasm` lowers the rest, including `adt` operations on
boxed values, directly to GC object accesses.

Expected boundary: backend-ready Wasm IR contains `wasm.*` plus explicitly
allowed infrastructure operations.

## Native Lowering

The native pipeline lowers Tribute-specific runtime operations and
target-independent dialects into `clif.*`, then validates the native backend
boundary before emission.

After the [boundary](#pipeline-order) exit, native lowering runs:

```text
native String/Bytes/I/O/List lowering
typed ownership/RTTI planning + explicit RC materialization (shared)
scf_to_cf
unboxed value scalarization
struct_to_mem
func_to_clif
cf_to_clif
adt_to_clif
arith_to_clif + mem_to_clif
runtime/constant/intrinsic lowering
cast legalization + ReconcileUnrealizedCasts + RC lowering
backend-ready verification
```

Expected boundary: backend-ready native IR contains `clif.*` plus explicitly
allowed infrastructure operations.

## Analyses And Plans

Module or function analyses should be pure computations over IR. Passes may use
analysis results, but should not accumulate hidden mutable state that affects
rewrite behavior.

Analyses query prerequisites through the computation-scoped analysis context,
which provides read-only IR access and typed lookups through the same
pipeline-scoped cache. Cache identity is the pair `(TypeId, OpRef)`, so an
analysis may depend on a different analysis and/or a different operation
target, including a target in another module or region. The context records
each direct prerequisite whether it is already cached or newly computed.

The cache detects direct and indirect construction cycles and reports a
structured analysis failure. A computation publishes its result and its entire
new direct-dependency set only after it succeeds; failed computations publish
neither a cache result nor dependency metadata. Replacing a cached result
replaces its dependency set, removing obsolete reverse edges. Invalidating a
key invalidates every transitive dependent, while invalidating only a dependent
does not invalidate its prerequisites. Invalidating all analyses rooted at one
operation also follows reverse dependencies to other targets. Clearing a cache
removes results, dependency metadata, and construction state.

Planner-style data, such as data segments, WASI imports, memory layout, or
native layout metadata, should be represented as immutable plans that can be
computed before the pass that consumes them.

## References

- [MLIR Dialect Conversion](https://mlir.llvm.org/docs/DialectConversion/)
- [MLIR Pattern Rewriting](https://mlir.llvm.org/docs/PatternRewriter/)
