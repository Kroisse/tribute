//! Lower `adt.struct_new`, `adt.variant_new`, and `heap.cell_new` operations
//! with RC header initialization.
//!
//! This pass converts ADT construction ops to `clif.*` operations that:
//! 1. Allocate memory via `__tribute_alloc(payload_size + RC_HEADER_SIZE)`
//! 2. Store refcount = 1 and rtti_idx in the RC header
//! 3. Store field values in the payload area
//!
//! The `adt` array operations are lowered in the same applicator, through
//! `array_to_clif`, because array construction also
//! reads the declared RTTI layouts. So are `heap.cast`, `heap.box_value`, and
//! `heap.unbox_value`, which become the pointer they take.
//!
//! This is a Tribute-specific pass that must run before the language-agnostic
//! `adt_to_clif` pass (which handles field access operations).
//!
//! ## Pipeline Position
//!
//! Runs at Phase 1.95, after RTTI assignment (Phase 1.9) and before
//! `adt_to_clif` (Phase 2).

use std::marker::PhantomData;

use rustc_hash::FxHashMap as HashMap;

use tribute_ir::dialect::adt::layout::{
    StructLayout, compute_struct_layout, compute_variant_layout, natural_layout,
};
use tribute_ir::dialect::tribute_rt::{RC_HEADER_SIZE, REFCOUNT_OFFSET, RTTI_IDX_OFFSET};
use tribute_ir::dialect::{adt, heap};
use trunk_ir::SymbolPath;
use trunk_ir::context::IrContext;
use trunk_ir::dialect::clif;
use trunk_ir::dialect::core;
use trunk_ir::ops::{DialectOp, DialectType, VariadicResults};
use trunk_ir::refs::{OpRef, TypeRef, ValueRef};
use trunk_ir::rewrite::rewriter::PatternRewriter;
use trunk_ir::rewrite::type_converter::TypeConverter;
use trunk_ir::rewrite::{
    ConversionError, ConversionTarget, Module, OpRewritePattern, PatternApplicator,
};
use trunk_ir::types::{Location, TypeDataBuilder};

/// Name of the runtime allocation function.
const ALLOC_FN: &str = "__tribute_alloc";

/// Lowers an operation whose result is its one operand under another type,
/// `heap.cast` or a boundary conversion of a boxed value, to that operand:
/// a box, the value it holds, and every view of it are the same pointer.
/// It runs with the allocations, which turn the values these operations
/// take into pointers.
struct SamePointerPattern<Op>(PhantomData<Op>);

impl<Op: DialectOp> OpRewritePattern for SamePointerPattern<Op> {
    type Op = Op;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        op: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        // Each of these operations declares exactly one operand.
        let operand = ctx.op_operands(op.op_ref())[0];
        rewriter.erase_op(vec![operand]);
        Some(())
    }
}

/// Lowers `heap.cast` to its operand, the same pointer.
///
/// A cast to a nullable box keeps its result type through a
/// `core.unrealized_conversion_cast`: `heap.is_null`, which a later pass
/// lowers, still declares a box, and the operand may already be the pointer
/// of an allocation this pass lowered.
struct CastPattern;

impl OpRewritePattern for CastPattern {
    type Op = heap::Cast;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        cast: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let operand = cast.r#ref(ctx);
        let result_ty = cast.result_ty(ctx);
        let nullable =
            heap::Box::from_type_ref(ctx, result_ty).is_some_and(|boxed| boxed.nullable(ctx));
        if nullable {
            let location = ctx.op(cast.op_ref()).location;
            let retyped = core::UnrealizedConversionCast::operands(operand)
                .results(result_ty)
                .build(ctx, location);
            rewriter.replace_op(retyped.op_ref());
        } else {
            rewriter.erase_op(vec![operand]);
        }
        Some(())
    }
}

/// Lower `adt.struct_new` and `adt.variant_new` operations with RC headers,
/// and the array operations through [`super::array_to_clif`].
///
/// Each header stores the RTTI index its `tribute_rtti.layout` declares. As
/// the last reader of those declarations, this pass erases them.
fn lower(
    ctx: &mut IrContext,
    module: Module,
    type_converter: TypeConverter,
) -> Result<(), ConversionError> {
    let rtti_map = &tribute_ir::dialect::tribute_rtti::Layout::declared_indices(ctx, module);
    // Pre-intern types
    let ptr_ty = core::Ptr::params().intern(ctx).as_type_ref();
    let i64_ty = TypeDataBuilder::new("core.i64").intern(ctx);
    let arrays = super::array_to_clif::prepare(ctx, module, &type_converter);

    let applicator = PatternApplicator::new(type_converter)
        .add_pattern(CastPattern)
        .add_pattern(SamePointerPattern::<heap::BoxValue>(PhantomData))
        .add_pattern(SamePointerPattern::<heap::UnboxValue>(PhantomData))
        .add_pattern(StructNewPattern {
            rtti_map: rtti_map.clone(),
            ptr_ty,
            i64_ty,
        })
        .add_pattern(VariantNewPattern {
            rtti_map: rtti_map.clone(),
            ptr_ty,
            i64_ty,
        })
        .add_pattern(CellNewPattern {
            rtti_map: rtti_map.clone(),
            ptr_ty,
            i64_ty,
        });
    let applicator = arrays.add_patterns(applicator);

    let target = ConversionTarget::new()
        .illegal_op("heap.cast")
        .illegal_op("heap.box_value")
        .illegal_op("heap.unbox_value")
        .illegal_op("adt.struct_new")
        .illegal_op("adt.variant_new")
        .illegal_op("heap.cell_new")
        .illegal_op("adt.array_new")
        .illegal_op("adt.array_of")
        .illegal_op("adt.array_splice")
        .illegal_op("adt.array_get")
        .illegal_op("adt.array_set")
        .illegal_op("adt.array_len");
    applicator
        .with_target(target)
        .apply_partial_conversion(ctx, module, "adt-rc-header")?;
    for layout in tribute_ir::dialect::tribute_rtti::Layout::declared(ctx, module) {
        trunk_ir::rewrite::erase_op(ctx, layout.op_ref());
    }
    Ok(())
}

/// Allocate `size` bytes through `__tribute_alloc` and initialize the RC
/// header with refcount 1 and `rtti_idx`. Appends the operations to `ops` and
/// returns the payload pointer, right after the header.
pub(super) fn rc_allocation(
    ctx: &mut IrContext,
    loc: Location,
    size: ValueRef,
    rtti_idx: u32,
    ops: &mut Vec<OpRef>,
) -> ValueRef {
    let ptr_ty = core::Ptr::params().intern(ctx).as_type_ref();
    let i64_ty = core::I64::type_ref(ctx);
    let i32_ty = core::I32::type_ref(ctx);

    let call_op = clif::Call::operands([size])
        .callee(SymbolPath::new([ALLOC_FN]))
        .results([ptr_ty])
        .build(ctx, loc);
    let raw_ptr = call_op.result(ctx);
    ops.push(call_op.op_ref());

    let rc_one = clif::Iconst::operands()
        .value(1)
        .results(i32_ty)
        .build(ctx, loc);
    ops.push(rc_one.op_ref());
    let store_rc = clif::Store::operands(rc_one.result(ctx), raw_ptr)
        .offset(REFCOUNT_OFFSET as i32)
        .build(ctx, loc);
    ops.push(store_rc.op_ref());

    let rtti_val = clif::Iconst::operands()
        .value(i64::from(rtti_idx))
        .results(i32_ty)
        .build(ctx, loc);
    ops.push(rtti_val.op_ref());
    let store_rtti = clif::Store::operands(rtti_val.result(ctx), raw_ptr)
        .offset(RTTI_IDX_OFFSET as i32)
        .build(ctx, loc);
    ops.push(store_rtti.op_ref());

    let hdr_size = clif::Iconst::operands()
        .value(RC_HEADER_SIZE as i64)
        .results(i64_ty)
        .build(ctx, loc);
    ops.push(hdr_size.op_ref());
    let payload_ptr = clif::Iadd::operands(raw_ptr, hdr_size.result(ctx))
        .results(ptr_ty)
        .build(ctx, loc);
    ops.push(payload_ptr.op_ref());
    payload_ptr.result(ctx)
}

/// Pattern for `adt.struct_new(fields...)` -> heap allocation + RC header + stores.
///
/// Generates:
/// ```text
/// %size      = clif.iconst(layout.total_size + 8)
/// %raw_ptr   = clif.call @__tribute_alloc(%size) : (core.i64) -> core.ptr
/// %rc_one    = clif.iconst(1)
/// clif.store(%rc_one, %raw_ptr, offset=0)        // refcount
/// %rtti_idx  = clif.iconst(<rtti_idx>)
/// clif.store(%rtti_idx, %raw_ptr, offset=4)      // rtti_idx
/// %hdr_size  = clif.iconst(8)
/// %payload   = clif.iadd(%raw_ptr, %hdr_size)    // payload_ptr
/// clif.store(%field0, %payload, offset=0)
/// clif.store(%field1, %payload, offset=4)
/// ...
/// %result    = clif.iadd(%payload, %zero)         // identity
/// ```
struct StructNewPattern {
    rtti_map: HashMap<(TypeRef, Option<u32>), u32>,
    ptr_ty: TypeRef,
    i64_ty: TypeRef,
}

impl OpRewritePattern for StructNewPattern {
    type Op = adt::StructNew;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        struct_new: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = struct_new.op_ref();
        let struct_ty = struct_new.layout(ctx);
        let tc = rewriter.type_converter();

        let Some(layout) = compute_struct_layout(ctx, struct_ty, tc) else {
            panic!(
                "adt_rc_header: cannot compute layout for struct_new type {:?}; \
                 the struct type matched adt.struct_new but has no valid layout",
                struct_ty
            );
        };

        let rtti_idx = self
            .rtti_map
            .get(&(struct_ty, None))
            .copied()
            .unwrap_or_else(|| {
                panic!(
                    "adt_rc_header: missing RTTI entry for struct type {:?}; \
                     ensure its tribute_rtti.layout is declared; layout = {:?}",
                    struct_ty,
                    ctx.get_type(struct_ty)
                )
            });
        allocate_fields(
            ctx,
            rewriter,
            op,
            &layout,
            rtti_idx,
            (self.i64_ty, self.ptr_ty),
        );
        Some(())
    }
}

/// Replace `op` with an RC allocation of `layout` whose header records
/// `rtti_idx`, storing the operands of `op` as its fields in order.
fn allocate_fields(
    ctx: &mut IrContext,
    rewriter: &mut PatternRewriter<'_>,
    op: OpRef,
    layout: &StructLayout,
    rtti_idx: u32,
    (i64_ty, ptr_ty): (TypeRef, TypeRef),
) {
    let loc = ctx.op(op).location;
    let fields: Vec<_> = ctx.op_operands(op).to_vec();

    let mut ops: Vec<OpRef> = Vec::new();

    // 1. Compute allocation size (payload + RC header)
    let alloc_size = layout.total_size as u64 + RC_HEADER_SIZE;
    let size_op = clif::Iconst::operands()
        .value(alloc_size as i64)
        .results(i64_ty)
        .build(ctx, loc);
    let size_val = size_op.result(ctx);
    ops.push(size_op.op_ref());

    // 2-5. Allocate with the RC header and find the payload
    let payload_val = rc_allocation(ctx, loc, size_val, rtti_idx, &mut ops);

    // 6. Store each field at its computed offset (relative to payload)
    assert_eq!(
        fields.len(),
        layout.field_offsets.len(),
        "adt_rc_header: allocation operand count ({}) != layout field count ({})",
        fields.len(),
        layout.field_offsets.len(),
    );
    for (i, &field_val) in fields.iter().enumerate() {
        let offset = layout.field_offsets[i] as i32;
        let store_op = clif::Store::operands(field_val, payload_val)
            .offset(offset)
            .build(ctx, loc);
        ops.push(store_op.op_ref());
    }

    // 7. Identity pass-through
    let zero_op = clif::Iconst::operands()
        .value(0)
        .results(i64_ty)
        .build(ctx, loc);
    let zero_val = zero_op.result(ctx);
    ops.push(zero_op.op_ref());

    let identity_op = clif::Iadd::operands(payload_val, zero_val)
        .results(ptr_ty)
        .build(ctx, loc);
    ops.push(identity_op.op_ref());

    let last = ops.pop().unwrap();
    for o in ops {
        rewriter.insert_op(o);
    }
    rewriter.replace_op(last);
}

/// Pattern for `heap.cell_new(value)` -> heap allocation + RC header + one
/// store: a cell's object holds its value as its only field.
struct CellNewPattern {
    rtti_map: HashMap<(TypeRef, Option<u32>), u32>,
    ptr_ty: TypeRef,
    i64_ty: TypeRef,
}

impl OpRewritePattern for CellNewPattern {
    type Op = heap::CellNew;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        cell_new: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = cell_new.op_ref();
        let cell_ty = ctx.value_ty(cell_new.result(ctx));
        let contents = ctx.value_ty(cell_new.value(ctx));
        let contents = rewriter
            .type_converter()
            .convert_type_or_identity(ctx, contents);
        let layout = natural_layout(ctx, [contents]);
        let rtti_idx = *self.rtti_map.get(&(cell_ty, None)).unwrap_or_else(|| {
            panic!(
                "adt_rc_header: missing RTTI entry for cell type {cell_ty:?}; \
                 ensure its tribute_rtti.layout is declared"
            )
        });
        allocate_fields(
            ctx,
            rewriter,
            op,
            &layout,
            rtti_idx,
            (self.i64_ty, self.ptr_ty),
        );
        Some(())
    }
}

/// Pattern for `adt.variant_new(fields...)` -> heap allocation + RC header + stores.
///
/// The header's RTTI index is the variant's descriptor number and is what
/// tells the variant apart; the payload holds only the variant's fields.
///
/// Generates:
/// ```text
/// %size      = clif.iconst(variant_layout.total_size + 8)
/// %raw_ptr   = clif.call @__tribute_alloc(%size) : (core.i64) -> core.ptr
/// %rc_one    = clif.iconst(1)
/// clif.store(%rc_one, %raw_ptr, offset=0)        // refcount
/// %rtti_idx  = clif.iconst(<rtti_idx>)
/// clif.store(%rtti_idx, %raw_ptr, offset=4)      // rtti_idx
/// %hdr_size  = clif.iconst(8)
/// %payload   = clif.iadd(%raw_ptr, %hdr_size)    // payload_ptr
/// clif.store(%field0, %payload, offset=0)         // first field
/// clif.store(%field1, %payload, offset=8)         // second field
/// ...
/// %result    = clif.iadd(%payload, %zero)         // identity
/// ```
struct VariantNewPattern {
    rtti_map: HashMap<(TypeRef, Option<u32>), u32>,
    ptr_ty: TypeRef,
    i64_ty: TypeRef,
}

impl OpRewritePattern for VariantNewPattern {
    type Op = adt::VariantNew;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        variant_new: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = variant_new.op_ref();
        let enum_ty = variant_new.layout(ctx);
        let tag = variant_new.variant(ctx);
        let tc = rewriter.type_converter();

        let Some(variant_layout) = compute_variant_layout(ctx, enum_ty, tag, tc) else {
            panic!(
                "adt_rc_header: cannot compute the layout of variant {:?} of {:?}; \
                 the variant_new names no variant of a valid adt.enum layout",
                tag, enum_ty
            );
        };

        let loc = ctx.op(op).location;
        let fields: Vec<_> = ctx.op_operands(op).to_vec();

        let mut ops: Vec<OpRef> = Vec::new();

        // 1. Compute allocation size (payload + RC header)
        let alloc_size = variant_layout.total_size as u64 + RC_HEADER_SIZE;
        let size_op = clif::Iconst::operands()
            .value(alloc_size as i64)
            .results(self.i64_ty)
            .build(ctx, loc);
        let size_val = size_op.result(ctx);
        ops.push(size_op.op_ref());

        // 2-5. Allocate with the RC header and find the payload
        let rtti_idx = self
            .rtti_map
            .get(&(enum_ty, Some(tag)))
            .copied()
            .unwrap_or_else(|| {
                panic!(
                    "adt_rc_header: missing RTTI entry for enum type {:?}; \
                     ensure its tribute_rtti.layout is declared",
                    enum_ty
                )
            });
        let payload_val = rc_allocation(ctx, loc, size_val, rtti_idx, &mut ops);

        // 6. Store each field at its computed offset from the payload
        assert_eq!(
            fields.len(),
            variant_layout.field_offsets.len(),
            "adt_rc_header: variant_new operand count ({}) != variant field count ({})",
            fields.len(),
            variant_layout.field_offsets.len(),
        );
        for (i, &field_val) in fields.iter().enumerate() {
            let offset = variant_layout.field_offsets[i] as i32;
            let store_op = clif::Store::operands(field_val, payload_val)
                .offset(offset)
                .build(ctx, loc);
            ops.push(store_op.op_ref());
        }

        // 7. Identity pass-through
        let zero_op = clif::Iconst::operands()
            .value(0)
            .results(self.i64_ty)
            .build(ctx, loc);
        let zero_val = zero_op.result(ctx);
        ops.push(zero_op.op_ref());

        let identity_op = clif::Iadd::operands(payload_val, zero_val)
            .results(self.ptr_ty)
            .build(ctx, loc);
        ops.push(identity_op.op_ref());

        let last = ops.pop().unwrap();
        for o in ops {
            rewriter.insert_op(o);
        }
        rewriter.replace_op(last);
        Some(())
    }
}

/// Lowers ADT construction to allocations that initialize the RC header.
pub struct AdtRcHeader;

impl trunk_ir::pass::Pass for AdtRcHeader {
    type Target = trunk_ir::dialect::core::Module;

    fn name(&self) -> &'static str {
        "adt-rc-header"
    }

    fn run(
        &mut self,
        ctx: &mut trunk_ir::context::IrContext,
        target: trunk_ir::dialect::core::Module,
        _analyses: &mut trunk_ir::analysis::AnalysisCache,
    ) -> trunk_ir::pass::PassRunResult {
        let (type_converter, _) = crate::native::type_converter::native_type_converter(ctx);
        lower(ctx, target.into(), type_converter)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use trunk_ir::Span;

    use trunk_ir::context::{BlockArgData, IrContext, OperationDataBuilder};
    use trunk_ir::dialect::core;
    use trunk_ir::dialect::func;
    use trunk_ir::rewrite::Module;
    use trunk_ir::types::Attribute;
    use trunk_ir::types::Location;

    #[test]
    fn box_views_are_the_same_pointer() {
        let mut ctx = IrContext::new();
        let module = trunk_ir::parser::parse_test_module(
            &mut ctx,
            r#"core.module @test {
  !S = adt.struct<"S", (core.i32)>
  func.func @test_fn(%0: heap.box<nullable !S>) -> heap.box<!S> {
    %1 = heap.cast %0 : heap.box<nullable !S> to heap.box<!S>
    %2 = heap.unbox_value %1 : !S
    %3 = heap.box_value %2 : heap.box<!S>
    func.return %3
  }
}"#,
        );

        lower(&mut ctx, module, TypeConverter::new()).expect("the views lower");

        assert_eq!(
            module.op().display(&ctx).to_string(),
            r#"core.module @test {
  !S = adt.struct<"S", (core.i32)>
  !S_nbox = heap.box<nullable !S>

  func.func @test_fn(%0: !S_nbox) -> heap.box<!S> {
      func.return %0
  }
}
"#
        );
    }

    #[test]
    fn a_cast_to_a_nullable_box_keeps_its_type_for_a_null_check() {
        let mut ctx = IrContext::new();
        let module = trunk_ir::parser::parse_test_module(
            &mut ctx,
            r#"core.module @test {
  !S = adt.struct<"S", (core.i32)>
  func.func @test_fn(%0: heap.box<!S>) -> core.i1 {
    %1 = heap.cast %0 : heap.box<!S> to heap.box<nullable !S>
    %2 = heap.is_null %1 : heap.box<nullable !S>
    func.return %2
  }
}"#,
        );

        lower(&mut ctx, module, TypeConverter::new()).expect("the cast lowers");

        assert_eq!(
            module.op().display(&ctx).to_string(),
            r#"core.module @test {
  !S = adt.struct<"S", (core.i32)>
  !S_nbox = heap.box<nullable !S>

  func.func @test_fn(%0: heap.box<!S>) -> core.i1 {
      %1 = core.unrealized_conversion_cast %0 : heap.box<!S> to !S_nbox
      %2 = heap.is_null %1 : !S_nbox
      func.return %2
  }
}
"#
        );
    }

    fn test_ctx() -> (IrContext, Location) {
        let mut ctx = IrContext::new();
        let path = ctx.intern_path("file:///test.trb");
        let loc = Location::new(path, Span::new(0, 0));
        (ctx, loc)
    }

    fn build_and_lower(
        ctx: &mut IrContext,
        loc: Location,
        struct_ty: TypeRef,
        field_types: &[TypeRef],
    ) -> String {
        // Keep the test at the typed pre-erasure boundary consumed by the
        // ownership plan. The ADT lowering later selects `core.ptr`.
        let func_ty = func::func_sig(ctx, field_types.iter().copied(), [struct_ty]).as_type_ref();

        // Create entry block with field arguments
        let args: Vec<BlockArgData> = field_types
            .iter()
            .map(|&ty| BlockArgData {
                ty,
                attrs: Default::default(),
            })
            .collect();

        let entry = ctx.create_block(loc, args);

        // adt.struct_new with field args as operands
        let field_vals: Vec<_> = (0..field_types.len())
            .map(|i| ctx.block_arg(entry, i as u32))
            .collect();

        let struct_new_ref = tribute_ir::dialect::adt::StructNew::operands(field_vals)
            .results(struct_ty)
            .build(ctx, loc)
            .op_ref();
        let struct_result = ctx.op_result(struct_new_ref, 0);
        ctx.push_op(entry, struct_new_ref);

        let ret = func::Return::operands([struct_result]).build(ctx, loc);
        ctx.push_op(entry, ret.op_ref());

        let body = ctx.create_region(loc, [entry]);
        let func_op = func::Func::operands()
            .sym_name("create_struct")
            .r#type(func_ty)
            .regions(body)
            .build(ctx, loc);

        // Build module
        let module_block = ctx.create_block(loc, []);
        ctx.push_op(module_block, func_op.op_ref());

        let module_region = ctx.create_region(loc, [module_block]);

        let module_data = OperationDataBuilder::new(loc, "core.module")
            .attr("sym_name", Attribute::String(ctx.intern_str("test")))
            .region(module_region)
            .build(ctx);
        let module_op = ctx.create_op(module_data);
        let module = Module::new(ctx, module_op).expect("valid arena module");

        // Run RTTI pass first (needed for rtti_map)
        let (tc, _) = crate::native::type_converter::native_type_converter(ctx);
        let plan = crate::native::ownership_plan::build_native_ownership_plan(
            ctx,
            module,
            crate::native::ownership_plan::NativeOwnershipPlanOptions::production(),
            &mut Default::default(),
        )
        .expect("typed ownership plan");
        // Model the representation-only signature rewrite that occurs after
        // planning in the production pipeline to isolate ADT lowering here.
        let ptr_ty = core::Ptr::params().intern(ctx).as_type_ref();
        let erased_func_ty =
            func::func_sig(ctx, field_types.iter().copied(), [ptr_ty]).as_type_ref();
        ctx.op_attrs_mut(func_op.op_ref())
            .insert("type", Attribute::Type(erased_func_ty));
        crate::native::rtti::declare_rtti_layouts(ctx, module, plan.rtti_types());
        crate::native::rtti::generate_rtti(ctx, module, &tc).expect("declared layouts");

        // Run adt_rc_header pass
        lower(ctx, module, tc).unwrap();

        module.op().display(ctx).to_string()
    }

    #[test]
    fn test_struct_new_to_clif() {
        let (mut ctx, loc) = test_ctx();
        let i32_ty = core::I32::type_ref(&mut ctx);

        // Point(x: i32, y: i32) - two scalar fields
        let point_ty = crate::native::rtti::make_struct_type(&mut ctx, &[i32_ty, i32_ty]);
        let output = build_and_lower(&mut ctx, loc, point_ty, &[i32_ty, i32_ty]);
        insta::assert_snapshot!(output);
    }

    #[test]
    fn test_struct_new_empty() {
        let (mut ctx, loc) = test_ctx();

        // Unit struct with no fields
        let unit_ty = crate::native::rtti::make_struct_type(&mut ctx, &[]);
        let output = build_and_lower(&mut ctx, loc, unit_ty, &[]);
        insta::assert_snapshot!(output);
    }
}
