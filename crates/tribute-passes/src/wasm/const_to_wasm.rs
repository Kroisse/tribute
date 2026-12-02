//! Lower `adt.array_const` to wasm data segments.
//!
//! The representation/ABI boundary has already expanded byte and string
//! constants into `adt` values over `adt.array_const`
//! ([`crate::string_literal`]). This pass uses a two-phase approach:
//! 1. Analysis: Collect the distinct array constant payloads of the input IR
//! 2. Transform: Declare a passive `wasm.data` segment for each payload and
//!    replace each constant with wasm ops that reference it
//!
//! A data index is the position of its segment among the module's `wasm.data`
//! operations, so later steps read the segments from the IR itself.

use hashbrown::hash_map::EntryRef;

use crate::collections::{HashMap, HashSet};

use tribute_ir::dialect::adt;
use trunk_ir::context::IrContext;
use trunk_ir::dialect::wasm as wasm_dialect;
use trunk_ir::dialect::wasm_gc;
use trunk_ir::ops::DialectOp;
use trunk_ir::refs::{OpRef, RegionRef};
use trunk_ir::rewrite::{
    Module, OpRewritePattern, PatternApplicator, PatternRewriter, TypeConverter,
};

/// Result of constant analysis.
pub struct ConstAnalysis {
    /// Distinct array constant payloads, in first-occurrence order.
    pub contents: Vec<Vec<u8>>,
}

/// Context for collecting const payloads during analysis.
struct ConstCollector {
    contents: Vec<Vec<u8>>,
    seen: HashSet<Vec<u8>>,
}

impl ConstCollector {
    fn new() -> Self {
        Self {
            contents: Vec::new(),
            seen: HashSet::default(),
        }
    }

    fn collect_content(&mut self, bytes: &[u8]) {
        self.seen.get_or_insert_with(bytes, |bytes| {
            self.contents.push(bytes.to_vec());
            bytes.to_vec()
        });
    }

    fn visit_op(&mut self, ctx: &IrContext, op: OpRef) {
        if let Ok(constant) = adt::ArrayConst::from_op(ctx, op) {
            self.collect_content(constant.value(ctx));
        }
    }
}

/// Walk all operations in a region recursively.
fn walk_ops_in_region(
    ctx: &IrContext,
    region: RegionRef,
    callback: &mut impl FnMut(&IrContext, OpRef),
) {
    for &block in ctx.region(region).blocks.iter() {
        for &op in ctx.block(block).ops.iter() {
            callback(ctx, op);
            for nested in ctx.op_regions(op) {
                walk_ops_in_region(ctx, nested, callback);
            }
        }
    }
}

/// Analyze a module to collect the distinct array constant payloads.
pub(crate) fn analyze_consts(ctx: &IrContext, module: Module) -> ConstAnalysis {
    let mut collector = ConstCollector::new();

    // Walk all operations in module body (recursively into nested regions)
    if let Some(body) = module.body(ctx) {
        walk_ops_in_region(ctx, body, &mut |ctx, op| {
            collector.visit_op(ctx, op);
        });
    }

    ConstAnalysis {
        contents: collector.contents,
    }
}

/// Lower array constants using an analysis of the same input IR.
///
/// Declares a passive `wasm.data` segment for every payload in `analysis`
/// that the module does not already carry, then lowers the constants to
/// reference those segments.
pub(crate) fn lower(ctx: &mut IrContext, module: Module, analysis: &ConstAnalysis) {
    let segments = declare_data_segments(ctx, module, &analysis.contents);
    PatternApplicator::new(TypeConverter::new())
        .add_pattern(ArrayConstPattern::new(&segments))
        .apply_partial(ctx, module);
}

/// Passive data segment index by payload.
type DataSegments = HashMap<Vec<u8>, u32>;

/// Map each payload to a passive `wasm.data` segment of the module.
///
/// Reuses an existing passive segment with the same bytes and appends a new
/// one at the end of the module for every other payload. A segment's data
/// index is its position among the module's `wasm.data` operations.
fn declare_data_segments(
    ctx: &mut IrContext,
    module: Module,
    contents: &[Vec<u8>],
) -> DataSegments {
    let mut segments = DataSegments::default();
    let Some(module_block) = module.first_block(ctx) else {
        return segments;
    };

    let mut next_idx = 0;
    for &op in ctx.block(module_block).ops.iter() {
        let Ok(data) = wasm_dialect::Data::from_op(ctx, op) else {
            continue;
        };
        if data.passive(ctx) {
            segments
                .entry_ref(data.bytes(ctx).as_slice())
                .or_insert(next_idx);
        }
        next_idx += 1;
    }

    let location = ctx.op(module.op()).location;
    for content in contents {
        let EntryRef::Vacant(entry) = segments.entry_ref(content.as_slice()) else {
            continue;
        };
        let op = wasm_dialect::Data::operands()
            .offset(0)
            .bytes(content.as_slice().into())
            .passive(true)
            .build(ctx, location);
        ctx.push_op(module_block, op.op_ref());
        entry.insert(next_idx);
        next_idx += 1;
    }
    segments
}

/// Look up the data index and length of the segment holding `content`.
fn lookup_segment(segments: &DataSegments, content: &[u8]) -> Option<(u32, u32)> {
    segments
        .get(content)
        .map(|&data_idx| (data_idx, content.len() as u32))
}

/// Pattern for `adt.array_const` -> `wasm_gc.array_new_data` of its passive
/// data segment, a new array on each evaluation.
struct ArrayConstPattern<'a> {
    segments: &'a DataSegments,
}

impl<'a> ArrayConstPattern<'a> {
    fn new(segments: &'a DataSegments) -> Self {
        Self { segments }
    }
}

impl OpRewritePattern for ArrayConstPattern<'_> {
    type Op = adt::ArrayConst;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        array_const: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = array_const.op_ref();
        let content: Vec<u8> = array_const.value(ctx).to_vec();

        let (data_idx, len) = lookup_segment(self.segments, &content)?;

        let location = ctx.op(op).location;
        let result_ty = ctx.op_result_types(op)[0];
        let array_ty = super::type_converter::gc_array_type(ctx, result_ty);
        let i32_ty = trunk_ir::dialect::core::I32::type_ref(ctx);
        let constant = |ctx: &mut IrContext, value: u32| {
            wasm_dialect::I32Const::operands()
                .value(value as i32)
                .results(i32_ty)
                .build(ctx, location)
        };
        let offset = constant(ctx, 0);
        let size = constant(ctx, len);
        let array = wasm_gc::ArrayNewData::operands(offset.result(ctx), size.result(ctx))
            .r#type(array_ty)
            .data_idx(data_idx)
            .build(ctx, location);
        // The byte array keeps its `adt.array` type until `adt` lowering is
        // done, which then makes this cast an identity.
        let cast = trunk_ir::dialect::core::UnrealizedConversionCast::operands(array.result(ctx))
            .results(result_ty)
            .build(ctx, location);
        for inserted in [offset.op_ref(), size.op_ref(), array.op_ref()] {
            rewriter.insert_op(inserted);
        }
        rewriter.replace_op(cast.op_ref());
        Some(())
    }

    fn name(&self) -> &'static str {
        "ArrayConstPattern"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use trunk_ir::parser::parse_test_module;

    #[test]
    fn analysis_deduplicates_payloads() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  wasm.func @main() -> core.nil {
    %first = adt.array_const dense<"0x6669727374"> : adt.array<core.i8>
    %second = adt.array_const dense<"0x7365636F6E64"> : adt.array<core.i8>
    %again = adt.array_const dense<"0x6669727374"> : adt.array<core.i8>
    %empty = adt.array_const dense<"0x"> : adt.array<core.i8>
    %empty_again = adt.array_const dense<"0x"> : adt.array<core.i8>
    wasm.return
  }
}"#,
        );

        let analysis = analyze_consts(&ctx, module);

        assert_eq!(
            analysis.contents,
            vec![b"first".to_vec(), b"second".to_vec(), Vec::new()]
        );
    }

    #[test]
    fn lowering_declares_one_passive_segment_per_payload() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  wasm.func @main() -> core.nil {
    %first = adt.array_const dense<"0x6669727374"> : adt.array<core.i8>
    %second = adt.array_const dense<"0x7365636F6E64"> : adt.array<core.i8>
    %again = adt.array_const dense<"0x6669727374"> : adt.array<core.i8>
    wasm.return
  }
}"#,
        );
        let analysis = analyze_consts(&ctx, module);

        lower(&mut ctx, module, &analysis);

        let output = module.op().display(&ctx).to_string();
        assert_eq!(
            data_segments(&ctx, module),
            [b"first".to_vec(), b"second".to_vec()]
        );
        assert_eq!(
            bytes_from_data(&ctx, module),
            [(0, 5), (1, 6), (0, 5)],
            "{output}"
        );
    }

    #[test]
    fn lowering_reuses_existing_passive_segments() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  wasm.data(b"active") offset 0
  wasm.data(b"kept") offset 0 passive
  wasm.func @main() -> core.nil {
    %new = adt.array_const dense<"0x6E6577"> : adt.array<core.i8>
    %kept = adt.array_const dense<"0x6B657074"> : adt.array<core.i8>
    %active = adt.array_const dense<"0x616374697665"> : adt.array<core.i8>
    wasm.return
  }
}"#,
        );
        let analysis = analyze_consts(&ctx, module);

        lower(&mut ctx, module, &analysis);

        let output = module.op().display(&ctx).to_string();
        assert_eq!(
            data_segments(&ctx, module),
            [
                b"active".to_vec(),
                b"kept".to_vec(),
                b"new".to_vec(),
                b"active".to_vec()
            ],
            "{output}"
        );
        assert_eq!(
            bytes_from_data(&ctx, module),
            [(2, 3), (1, 4), (3, 6)],
            "{output}"
        );
    }

    fn data_segments(ctx: &IrContext, module: Module) -> Vec<Vec<u8>> {
        module
            .ops(ctx)
            .iter()
            .copied()
            .filter_map(|op| wasm_dialect::Data::from_op(ctx, op).ok())
            .map(|data| data.bytes(ctx).to_vec())
            .collect()
    }

    fn bytes_from_data(ctx: &IrContext, module: Module) -> Vec<(u32, u32)> {
        let func = module
            .ops(ctx)
            .iter()
            .copied()
            .find(|&op| wasm_dialect::Func::from_op(ctx, op).is_ok())
            .expect("wasm.func");
        let body = ctx.op_region(func, 0).unwrap();
        let block = ctx.region(body).blocks[0];
        ctx.block(block)
            .ops
            .iter()
            .filter_map(|&op| wasm_gc::ArrayNewData::from_op(ctx, op).ok())
            .map(|array| {
                let trunk_ir::refs::ValueDef::OpResult(def, _) = ctx.value_def(array.size(ctx))
                else {
                    panic!("the size is a constant");
                };
                let size =
                    wasm_dialect::I32Const::from_op(ctx, def).expect("the size is a constant");
                (array.data_idx(ctx), size.value(ctx) as u32)
            })
            .collect()
    }
}
