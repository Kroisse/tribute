//! Compiler passes for Tribute.
//!
//! This crate contains the various transformation passes used in the Tribute compiler,
//! including boxing, closures, and effect handling.
//!
//! ## Pipeline
//!
//! This crate focuses on individual compiler passes and utilities.
//! Name resolution and TDNR are handled at the AST level in `tribute-front`.

// === TrunkIR passes ===
pub mod abi_boundary;
pub mod check_convention_classes;
pub mod check_fn_arm_calls;
pub mod closure_lower;
mod collections;
mod convention_classes;
mod convention_table;
mod cps_builders;
mod effect_dispatch;
pub mod evidence_lowering;
mod extern_decl;
mod intrinsic_lowering;
pub mod intrinsic_to_arith;
pub mod io_lowering;
pub mod list_intrinsics;
pub mod lower_ability_call;
pub mod lower_closure_lambda;
pub mod lower_continuation_frames;
pub mod lower_handle_dispatch;
pub mod native;
pub mod representation_selection;
pub mod resolve_evidence;
pub mod slots_intrinsics;
pub mod specialize_convention_classes;
pub mod string_literal;
pub mod target_abi;
#[cfg(test)]
mod test_support;
pub mod tribute_control_to_cps;
pub mod type_converter;
pub mod unreferenced_source_functions;
pub mod wasm;

// Re-exports
pub use trunk_ir::rewrite::{ApplyResult, PatternApplicator, PatternRewriter, RewritePattern};
pub use type_converter::generic_type_converter;
