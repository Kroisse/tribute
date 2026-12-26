//! Cached native parameter-entry contracts.

use std::sync::OnceLock;

use trunk_ir::analysis::{Analysis, AnalysisContext, AnalysisError};
use trunk_ir::transforms::call_graph::{CallGraph, recursive_functions};

use super::*;
use crate::target_abi::{CONSUMED, OWNERSHIP_ATTR};

type Contracts = HashMap<OpRef, Vec<EntryOwnership>>;

/// Parameter-entry contracts of every `func.func` in a module.
///
/// The target is a `core.module` op. The analysis proves which managed
/// parameters of defined functions are only borrowed; whether a planner
/// relies on that proof is a policy it applies by selecting a view, so the
/// policy never takes part in the cached computation.
pub struct NativeEntryContracts {
    proven: Contracts,
    /// Functions with a body. Only their borrowed entries are proven rather
    /// than declared.
    defined: HashSet<OpRef>,
    retained: OnceLock<Contracts>,
}

impl NativeEntryContracts {
    /// Select the contracts for the borrowed-parameter policy without
    /// recomputing the proof.
    pub fn view(&self, elide_proven_borrowed_parameters: bool) -> &Contracts {
        if elide_proven_borrowed_parameters {
            return &self.proven;
        }
        self.retained.get_or_init(|| {
            let mut contracts = self.proven.clone();
            for (function, entries) in &mut contracts {
                if !self.defined.contains(function) {
                    continue;
                }
                for entry in entries {
                    if *entry == EntryOwnership::Borrowed {
                        *entry = EntryOwnership::Retained;
                    }
                }
            }
            contracts
        })
    }
}

impl Analysis for NativeEntryContracts {
    fn compute(ctx: &mut AnalysisContext<'_>, target: OpRef) -> Result<Self, AnalysisError> {
        let module = ctx.get::<NativeOwnershipModuleFacts>(target)?;
        let call_graph = ctx.get::<CallGraph>(target)?;
        compute_entry_contracts(ctx.ir(), &call_graph, &module)
            .map_err(|error| AnalysisError::new::<Self>(target, error))
    }
}

fn compute_entry_contracts(
    ctx: &IrContext,
    call_graph: &CallGraph,
    module: &NativeOwnershipModuleFacts,
) -> Result<NativeEntryContracts, OwnershipPlanError> {
    let managed_layouts = module.managed_layouts();
    let recursive = recursive_functions(call_graph);
    let mut summaries = HashMap::default();
    let mut defined = HashSet::default();
    for &(_, op) in module.functions() {
        let entry = match ownership_callable_body(ctx, op)? {
            CallableBody::Declaration => {
                let signature = validate_bodyless_signature(ctx, op, managed_layouts)?;
                let entries = bodyless_c_entry_contract(ctx, signature, op, managed_layouts)
                    .unwrap_or_else(|| vec![EntryOwnership::Plain; signature.inputs(ctx).len()]);
                summaries.insert(op, entries);
                continue;
            }
            CallableBody::Definition { entry, .. } => entry,
        };
        // A caller outside the module does not follow an inferred contract.
        let public = func::Func::from_op(ctx, op).is_ok_and(|function| {
            function.sym_visibility(ctx) == trunk_ir::attr_kind::SymbolVisibility::Public
        });
        let ineligible = recursive.contains(&op) || public;
        let signature = ctx
            .op_attrs(op)
            .get_type("type")
            .and_then(|ty| func::FuncSig::from_type_ref(ctx, ty))
            .ok_or_else(|| OwnershipPlanError::new("function definition lacks exact signature"))?;
        let consumed = consumed_inputs(ctx, signature)?;
        if consumed.len() != ctx.block_args(entry).len() {
            return Err(OwnershipPlanError::new(
                "function entry arity differs from its exact signature",
            ));
        }
        defined.insert(op);
        summaries.insert(
            op,
            ctx.block_args(entry)
                .iter()
                .zip(consumed)
                .map(|(&parameter, consumed)| {
                    if !is_managed_value(ctx, parameter, managed_layouts) {
                        EntryOwnership::Plain
                    } else if consumed {
                        EntryOwnership::Consumed
                    } else if ineligible {
                        EntryOwnership::Retained
                    } else {
                        EntryOwnership::Borrowed
                    }
                })
                .collect::<Vec<_>>(),
        );
    }

    loop {
        let mut changed = false;
        for &(_, op) in module.functions() {
            let CallableBody::Definition {
                region: body,
                entry,
            } = ownership_callable_body(ctx, op)?
            else {
                continue;
            };
            for (index, &parameter) in ctx.block_args(entry).iter().enumerate() {
                if summaries[&op][index] == EntryOwnership::Borrowed
                    && !value_is_borrowed(
                        ctx,
                        body,
                        parameter,
                        module,
                        &summaries,
                        &mut HashSet::default(),
                    )
                {
                    summaries.get_mut(&op).unwrap()[index] = EntryOwnership::Retained;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    Ok(NativeEntryContracts {
        proven: summaries,
        defined,
        retained: OnceLock::new(),
    })
}

/// Native `extern "C"` declarations are the one trusted bodyless managed
/// boundary. Their logical managed arguments are borrowed for the call; a
/// logical managed result is a fresh owned value, as for every call result.
fn bodyless_c_entry_contract(
    ctx: &IrContext,
    signature: func::FuncSig,
    op: OpRef,
    managed_layouts: &HashSet<TypeRef>,
) -> Option<Vec<EntryOwnership>> {
    if ctx.op_attrs(op).get_str("abi") != Some("C") {
        return None;
    }
    Some(
        signature
            .inputs(ctx)
            .iter()
            .map(|&ty| {
                if is_typed_managed_reference(ctx, ty, managed_layouts) {
                    EntryOwnership::Borrowed
                } else {
                    EntryOwnership::Plain
                }
            })
            .collect(),
    )
}

/// Which inputs of `signature` carry the `consumed` entry contract that the
/// representation/ABI boundary records in the exact physical signature.
///
/// The marker is inert on unmanaged inputs; callers combine it with the typed
/// managed-reference contract. Any other ownership value is rejected.
pub(super) fn consumed_inputs(
    ctx: &IrContext,
    signature: func::FuncSig,
) -> Result<Vec<bool>, OwnershipPlanError> {
    signature
        .input_attrs(ctx)
        .map(|attrs| match attrs.view(ctx).get(OWNERSHIP_ATTR) {
            None => Ok(false),
            Some(Attribute::String(mode)) if ctx.str(*mode) == CONSUMED => Ok(true),
            Some(_) => Err(OwnershipPlanError::new(format!(
                "unknown {OWNERSHIP_ATTR} parameter contract"
            ))),
        })
        .collect()
}

fn value_is_borrowed(
    ctx: &IrContext,
    body: RegionRef,
    value: ValueRef,
    module: &NativeOwnershipModuleFacts,
    summaries: &Contracts,
    visiting: &mut HashSet<ValueRef>,
) -> bool {
    if !visiting.insert(value) {
        return true;
    }
    ctx.uses(value).iter().all(|use_| {
        let op = use_.user;
        if op.parent_region(ctx) != Some(body) {
            return false;
        }
        let index = use_.operand_index as usize;
        let roles = DynOperandOwnership::get(ctx, op)
            .and_then(|op| op.operand_roles(ctx).ok())
            .unwrap_or_default();
        // Writing into the parameter's object releases the replaced field,
        // which the caller may still hold as a borrowed projection.
        if roles
            .iter()
            .any(|role| matches!(role, OperandRole::Assign { target, .. } if *target == index))
        {
            return false;
        }
        match roles.get(index) {
            Some(OperandRole::Borrow | OperandRole::Project { .. } | OperandRole::Copy { .. }) => {
                return true;
            }
            Some(OperandRole::Forward) => {
                return value_is_borrowed(
                    ctx,
                    body,
                    ctx.op_result(op, 0),
                    module,
                    summaries,
                    visiting,
                );
            }
            Some(OperandRole::Initialize { .. } | OperandRole::Assign { .. }) => return false,
            None => {}
        }
        if let Ok(call) = func::Call::from_op(ctx, op) {
            return module
                .callee(ctx, op, call.callee(ctx))
                .and_then(|callee| summaries.get(&callee))
                .and_then(|entries| entries.get(index))
                == Some(&EntryOwnership::Borrowed);
        }
        false
    })
}

fn validate_bodyless_signature(
    ctx: &IrContext,
    op: OpRef,
    managed_layouts: &HashSet<TypeRef>,
) -> Result<func::FuncSig, OwnershipPlanError> {
    let signature = ctx
        .op_attrs(op)
        .get_type("type")
        .and_then(|ty| func::FuncSig::from_type_ref(ctx, ty))
        .expect("a schema-valid function declares a func signature");
    if ctx.op_attrs(op).get_str("abi") == Some("C") {
        return Ok(signature);
    }
    if signature
        .inputs(ctx)
        .iter()
        .chain(signature.results(ctx))
        .any(|&ty| is_typed_managed_reference(ctx, ty, managed_layouts))
    {
        return Err(OwnershipPlanError::new(
            "bodyless native declaration exposes a managed reference",
        ));
    }
    Ok(signature)
}
