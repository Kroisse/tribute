//! Native lowering passes for Tribute.
//!
//! This module contains Tribute-specific passes that lower high-level Tribute IR
//! to native (Cranelift) dialect operations.
//!
//! ## Passes
//!
//! - `entrypoint`: Generate C ABI `main` wrapper for native binaries
//! - `type_converter`: Native type converter for IR-level type transformations
//! - `adt_rc_header`: Lower `adt.struct_new` to clif alloc + RC header init + field stores
//! - `array_to_clif`: Lower the `adt` array operations, from `adt_rc_header`
//! - `struct_to_mem`: Lower the `adt.struct` layout of field accesses to `mem.struct`
//! - `descriptor_to_clif`: Lower `tribute_rtti.descriptor` to a read of the RC header
//! - `tribute_rt_to_clif`: Lower `tribute_rt.box_*`/`unbox_*` to clif alloc + load/store
//! - `rc_optimization`: Eliminate redundant local retain/release pairs
//! - `rc_lowering`: Lower `tribute_rt.retain`/`release` to inline `clif.*` ops
//! - `sanitize_access`: Check every memory access of a sanitized build

pub mod adapt_closure_layout;
pub mod adt_rc_header;
pub mod adt_to_clif;
mod array_layout;
mod array_to_clif;
pub mod cast_legalization;
pub mod clif_lowering;
pub mod const_to_native;
pub mod descriptor_records;
pub mod descriptor_to_clif;
pub mod entrypoint;
pub mod io;
pub mod list;
pub mod optimization;
pub mod ownership_lowering;
pub mod ownership_plan;
mod ownership_transfers;
pub mod rc_lowering;
pub mod rc_materialization;
pub mod rc_optimization;
pub mod rtti;
pub mod sanitize_access;
pub mod struct_to_mem;
pub mod tribute_rt_to_clif;
pub mod type_converter;
