//! Operation interface system for querying operation properties.
//!
//! Each interface is a trait declared with `#[op_interface]`. An operation
//! implements it with an `impl` and registers it with `#[implements(..)]`
//! on its `#[dialect]` declaration or with [`register_interfaces!`](crate::register_interfaces).
//! Properties without behavior are [operation flags](mod@crate::op_flag) instead.

use std::fmt;

use smallvec::SmallVec;

use crate::SymbolPath;
use crate::ops::DialectOp;
use crate::{BlockRef, IrContext, OpRef, RegionRef, TypeRef, ValueRef};
use trunk_ir_macros::op_interface;

/// Register interface implementations of operations or types that
/// `#[dialect]` does not declare, or of interfaces declared elsewhere.
///
/// ```text
/// register_interfaces!(Exit: CallableExit; Br: Branch);
/// register_interfaces!(core::Ptr: AddressType);
/// ```
///
/// Each entry requires the interface's impl for the operation or type
/// wrapper, as `#[implements(..)]` on a `#[dialect]` declaration does.
#[macro_export]
macro_rules! register_interfaces {
    ($($wrapper:ty : $($interface:path),+ $(,)?);+ $(;)?) => {
        $($(
            $crate::__private::inventory::submit! {
                <$wrapper as $interface>::__TRUNK_IR_INTERFACE
            }
        )+)+
    };
}

// =============================================================================
// Symbol interfaces
// =============================================================================

/// A symbol definition: an operation that a symbol table names by its
/// `sym_name`, the counterpart of MLIR's `SymbolOpInterface`.
///
/// The definition's uses are the symbol references in its own attributes and
/// in its regions. Global DCE removes a discardable definition that no live
/// operation uses; an operation that does not implement this interface is
/// never removed by it, and the references it holds are roots.
#[op_interface]
pub trait SymbolDefinition: DialectOp {
    /// Whether the definition may be removed when nothing live uses it. A
    /// definition that is visible outside the module answers `false`.
    fn is_discardable(&self, _ctx: &IrContext) -> bool {
        true
    }

    /// Whether the definition declares a symbol defined elsewhere, without a
    /// body of its own.
    fn is_declaration(&self, ctx: &IrContext) -> bool {
        !ctx.op_has_regions(self.op_ref())
    }
}

// =============================================================================
// Control-flow interfaces
// =============================================================================

/// Failure to provide a complete control-flow interface answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ControlFlowInterfaceError {
    kind: ControlFlowInterfaceErrorKind,
    detail: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ControlFlowInterfaceErrorKind {
    Incomplete,
    NotApplicable,
}

impl ControlFlowInterfaceError {
    pub fn new(detail: impl Into<String>) -> Self {
        Self {
            kind: ControlFlowInterfaceErrorKind::Incomplete,
            detail: detail.into(),
        }
    }

    pub fn not_applicable(detail: impl Into<String>) -> Self {
        Self {
            kind: ControlFlowInterfaceErrorKind::NotApplicable,
            detail: detail.into(),
        }
    }

    pub fn is_not_applicable(&self) -> bool {
        self.kind == ControlFlowInterfaceErrorKind::NotApplicable
    }
}

impl fmt::Display for ControlFlowInterfaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.detail)
    }
}

impl std::error::Error for ControlFlowInterfaceError {}

/// Values forwarded along one control-flow edge.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ForwardedValues {
    values: SmallVec<[ValueRef; 4]>,
}

impl ForwardedValues {
    pub fn new(values: impl IntoIterator<Item = ValueRef>) -> Self {
        Self {
            values: values.into_iter().collect(),
        }
    }

    pub fn as_slice(&self) -> &[ValueRef] {
        &self.values
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

/// One raw block successor and the values forwarded to its block arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchSuccessor {
    pub block: BlockRef,
    pub forwarded: ForwardedValues,
}

impl BranchSuccessor {
    pub fn new(block: BlockRef, forwarded: impl IntoIterator<Item = ValueRef>) -> Self {
        Self {
            block,
            forwarded: ForwardedValues::new(forwarded),
        }
    }
}

/// Complete block-successor answer for one branch operation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BranchSuccessors {
    edges: SmallVec<[BranchSuccessor; 2]>,
}

impl BranchSuccessors {
    pub fn new(edges: impl IntoIterator<Item = BranchSuccessor>) -> Self {
        Self {
            edges: edges.into_iter().collect(),
        }
    }

    pub fn as_slice(&self) -> &[BranchSuccessor] {
        &self.edges
    }
}

/// Source of a transfer through a region-holding operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegionBranchPoint {
    /// First entry into the operation from its parent block.
    Parent,
    /// A terminator in one of the operation's semantic nested regions.
    Terminator(OpRef),
}

/// Target of a transfer through a region-holding operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegionSuccessor {
    /// Enter a nested region.
    Region(RegionRef),
    /// Leave the operation and make its results available.
    Parent,
}

/// Complete successor answer for one region branch point.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RegionSuccessors {
    successors: SmallVec<[RegionSuccessor; 4]>,
}

impl RegionSuccessors {
    pub fn new(successors: impl IntoIterator<Item = RegionSuccessor>) -> Self {
        Self {
            successors: successors.into_iter().collect(),
        }
    }

    pub fn as_slice(&self) -> &[RegionSuccessor] {
        &self.successors
    }
}

/// Values receiving the forwarded operands of a region transfer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SuccessorInputs {
    values: SmallVec<[ValueRef; 4]>,
}

impl SuccessorInputs {
    fn new(values: impl IntoIterator<Item = ValueRef>) -> Self {
        Self {
            values: values.into_iter().collect(),
        }
    }

    pub fn as_slice(&self) -> &[ValueRef] {
        &self.values
    }
}

/// Named operand-to-input transfer for one region edge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionValueTransfer {
    pub successor: RegionSuccessor,
    pub forwarded: ForwardedValues,
    pub inputs: SuccessorInputs,
}

/// Exact callable region signature supplied by the owning dialect.
/// A registered owner with an invalid signature is still an ownership boundary.
#[op_interface]
pub trait CallableOwner: DialectOp {
    /// The signature of the callable whose body is `body`, one of this
    /// operation's regions.
    fn callable_signature(
        &self,
        ctx: &IrContext,
        body: crate::refs::RegionRef,
    ) -> Option<crate::dialect::func::FuncSig>;
}

/// Semantics of operations that leave the current callable.
///
/// Callable exits are distinct from generic structured-region terminators:
/// a yield, break, or continue can transfer control to an enclosing structured
/// operation, while a callable exit cannot execute a following operation in
/// that callable.
///
/// The default contract rejects results, raw block successors, and nested
/// regions. A model may explicitly permit regions and supplies only its
/// dialect-specific checks; registration alone is never proof of termination.
///
/// An exit either returns its operands to the callable's caller, as
/// `func.return` does, or never returns there: a proper tail transfer hands
/// the caller's continuation to another callable, and a trap or unreachable
/// point ends the execution. A returning exit says so through
/// `returns_to_caller`.
#[op_interface]
pub trait CallableExit: DialectOp {
    /// Whether this callable exit may own structured regions.
    fn allows_nested_regions(&self, _ctx: &IrContext) -> bool {
        false
    }

    /// Whether this exit returns control to the callable's caller.
    fn returns_to_caller(&self, _ctx: &IrContext) -> bool {
        false
    }

    /// Check the dialect-specific part of the callable-exit contract.
    fn verify_callable_exit(&self, _ctx: &IrContext) -> Result<(), ControlFlowInterfaceError> {
        Ok(())
    }

    fn exits_callable(&self, ctx: &IrContext) -> Result<(), ControlFlowInterfaceError> {
        let op = self.op_ref();
        if !ctx.op_results(op).is_empty() {
            return Err(ControlFlowInterfaceError::new(
                "CallableExit must not produce SSA results",
            ));
        }
        if ctx.op_has_successors(op) {
            return Err(ControlFlowInterfaceError::new(
                "CallableExit must not have block successors",
            ));
        }
        if !self.allows_nested_regions(ctx) && ctx.op_has_regions(op) {
            return Err(ControlFlowInterfaceError::new(
                "CallableExit must not contain nested regions",
            ));
        }
        self.verify_callable_exit(ctx)
    }
}

impl DynCallableExit {
    /// Prove that an operation leaves the current callable.
    ///
    /// A missing registration and a failed typed query are both errors so
    /// generic consumers remain conservative.
    pub fn prove(ctx: &IrContext, op: OpRef) -> Result<(), ControlFlowInterfaceError> {
        DynCallableExit::get(ctx, op)
            .ok_or_else(|| {
                ControlFlowInterfaceError::new("operation has no CallableExit registration")
            })?
            .exits_callable(ctx)
    }

    /// Prove that an operation leaves the current callable without
    /// returning to its caller: a proper tail transfer, a trap, or an
    /// unreachable point.
    pub fn prove_without_return(
        ctx: &IrContext,
        op: OpRef,
    ) -> Result<(), ControlFlowInterfaceError> {
        let exit = DynCallableExit::get(ctx, op).ok_or_else(|| {
            ControlFlowInterfaceError::new("operation has no CallableExit registration")
        })?;
        exit.exits_callable(ctx)?;
        if exit.returns_to_caller(ctx) {
            return Err(ControlFlowInterfaceError::new(
                "CallableExit returns to the caller",
            ));
        }
        Ok(())
    }
}

/// What a call transfers control to, as MLIR's `CallInterfaceCallable` is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Callee<'a> {
    /// The definition a direct call names. It is the one symbol reference of
    /// the operation that is a call; any other reference takes its target's
    /// address.
    Symbol(&'a SymbolPath),
    /// The value an indirect call calls, such as a function pointer, a
    /// closure, or a table index.
    Value(ValueRef),
}

impl<'a> Callee<'a> {
    pub fn symbol(self) -> Option<&'a SymbolPath> {
        match self {
            Callee::Symbol(path) => Some(path),
            Callee::Value(_) => None,
        }
    }

    pub fn value(self) -> Option<ValueRef> {
        match self {
            Callee::Symbol(_) => None,
            Callee::Value(value) => Some(value),
        }
    }
}

/// A call or tail call, direct or indirect, as MLIR's `CallOpInterface` is.
///
/// Queries assume the operation satisfies its schema, so an implementation
/// reads its callee and arguments through the wrapper's generated accessors.
#[op_interface]
pub trait CallLike: DialectOp {
    fn callable_for_callee<'a>(&self, ctx: &'a IrContext) -> Callee<'a>;

    /// The arguments supplied to the callee, excluding an indirect callee.
    fn arg_operands<'a>(&self, ctx: &'a IrContext) -> &'a [ValueRef];
}

/// The exact signature of an indirect call, which also implements `CallLike`.
///
/// The schema of each implementing operation requires the signature, a
/// function signature type of the operation's dialect, so queries assume the
/// operation satisfies its schema. Consumers do not reconstruct the contract
/// from erased operands or operation result types.
#[op_interface]
pub trait IndirectCallLike: DialectOp {
    fn exact_signature(&self, ctx: &IrContext) -> TypeRef;

    /// Replace the signature with `signature`, which must be a function
    /// signature type of the operation's dialect.
    fn set_exact_signature(&self, ctx: &mut IrContext, signature: TypeRef);
}

/// Block branch semantics.
#[op_interface]
pub trait Branch: DialectOp {
    fn successors(&self, ctx: &IrContext) -> Result<BranchSuccessors, ControlFlowInterfaceError>;
}

/// Control-flow semantics between an operation and nested regions.
#[op_interface]
pub trait RegionBranch: DialectOp {
    fn successors(
        &self,
        ctx: &IrContext,
        point: RegionBranchPoint,
    ) -> Result<RegionSuccessors, ControlFlowInterfaceError>;

    fn entry_successor_operands(
        &self,
        ctx: &IrContext,
        successor: RegionSuccessor,
    ) -> Result<ForwardedValues, ControlFlowInterfaceError>;

    /// How many times each region may run per execution of the operation,
    /// in region order, as MLIR's `getRegionInvocationBounds` declares it.
    /// The default leaves every bound unknown.
    fn region_invocation_bounds(&self, ctx: &IrContext) -> SmallVec<[InvocationBounds; 4]> {
        ctx.op_regions(self.op_ref())
            .map(|_| InvocationBounds::UNKNOWN)
            .collect()
    }
}

/// The least and the most times a region runs per execution of its
/// operation; `max` is `None` when no bound is known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvocationBounds {
    pub min: u32,
    pub max: Option<u32>,
}

impl InvocationBounds {
    pub const UNKNOWN: Self = Self { min: 0, max: None };
    /// A region that runs once or not at all, as one arm of a selection.
    pub const AT_MOST_ONCE: Self = Self {
        min: 0,
        max: Some(1),
    };
}

impl DynRegionBranch {
    /// Whether `op` declares that each of its regions runs at most once per
    /// execution, so no region repeats as a loop body does. An operation
    /// without `RegionBranch` answers `false`.
    pub fn runs_each_region_at_most_once(ctx: &IrContext, op: OpRef) -> bool {
        DynRegionBranch::get(ctx, op).is_some_and(|interface| {
            interface
                .region_invocation_bounds(ctx)
                .iter()
                .all(|bounds| bounds.max.is_some_and(|max| max <= 1))
        })
    }

    /// Whether `op` runs exactly one of its regions, once, and each region
    /// is an arm that either returns to `op` with its results or leaves the
    /// callable, as `scf.if` and `scf.index_switch` do.
    ///
    /// Entry reaches only regions, every region runs at most once by
    /// [`RegionBranch::region_invocation_bounds`], and each region's single
    /// block ends in a terminator whose only successor is the parent or in
    /// a proven [`CallableExit`]. The bounds exclude a loop whose body ends
    /// in a callable exit and so shows no back edge; the terminator rule
    /// excludes an operation that branches from one region to another. A
    /// failed query answers `false`.
    pub fn selects_one_region(ctx: &IrContext, op: OpRef) -> bool {
        let Some(interface) = DynRegionBranch::get(ctx, op) else {
            return false;
        };
        if !Self::runs_each_region_at_most_once(ctx, op) {
            return false;
        }
        let entry_reaches_regions = interface
            .successors(ctx, RegionBranchPoint::Parent)
            .is_ok_and(|successors| {
                !successors.as_slice().is_empty()
                    && successors
                        .as_slice()
                        .iter()
                        .all(|successor| matches!(successor, RegionSuccessor::Region(_)))
            });
        if !entry_reaches_regions {
            return false;
        }
        ctx.op_regions(op).all(|region| {
            let [block] = ctx.region(region).blocks.as_slice() else {
                return false;
            };
            let Some(&last) = ctx.block(*block).ops.last() else {
                return false;
            };
            if DynRegionBranchTerminator::is_implemented(ctx, last) {
                interface
                    .successors(ctx, RegionBranchPoint::Terminator(last))
                    .is_ok_and(|successors| successors.as_slice() == [RegionSuccessor::Parent])
            } else {
                DynCallableExit::prove(ctx, last).is_ok()
            }
        })
    }

    /// Build the named value transfer for one already-reported successor.
    pub fn value_transfer(
        ctx: &IrContext,
        op: OpRef,
        point: RegionBranchPoint,
        successor: RegionSuccessor,
    ) -> Result<RegionValueTransfer, ControlFlowInterfaceError> {
        let interface = DynRegionBranch::get(ctx, op).ok_or_else(|| {
            ControlFlowInterfaceError::new("operation has no RegionBranch registration")
        })?;
        let forwarded = match point {
            RegionBranchPoint::Parent => interface.entry_successor_operands(ctx, successor)?,
            RegionBranchPoint::Terminator(terminator) => {
                DynRegionBranchTerminator::get(ctx, terminator)
                    .ok_or_else(|| {
                        ControlFlowInterfaceError::new(format!(
                            "terminator {terminator} has no RegionBranchTerminator registration"
                        ))
                    })?
                    .successor_operands(ctx, successor)?
            }
        };
        let inputs = match successor {
            RegionSuccessor::Parent => SuccessorInputs::new(ctx.op_results(op).iter().copied()),
            RegionSuccessor::Region(region) => {
                let entry = ctx.region(region).blocks.first().copied().ok_or_else(|| {
                    ControlFlowInterfaceError::new(format!(
                        "successor region {region} has no entry block"
                    ))
                })?;
                SuccessorInputs::new(ctx.block_args(entry).iter().copied())
            }
        };
        Ok(RegionValueTransfer {
            successor,
            forwarded,
            inputs,
        })
    }
}

/// SSA forwarding semantics for a nested-region terminator.
#[op_interface]
pub trait RegionBranchTerminator: DialectOp {
    fn successor_operands(
        &self,
        ctx: &IrContext,
        successor: RegionSuccessor,
    ) -> Result<ForwardedValues, ControlFlowInterfaceError>;
}
