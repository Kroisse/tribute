//! Lower `adt.array_const` to native (clif) operations.
//!
//! The representation/ABI boundary has already expanded byte and string
//! constants into `adt` values over `adt.array_const`
//! ([`crate::string_literal`]). This pass uses a two-phase approach:
//! 1. **Analysis**: Collect the distinct array constant payloads of the input
//!    IR
//! 2. **Lowering**: Declare one static byte array object per payload, a
//!    writable `clif.data` holding an RC header and the array
//!    (`design/rc.md` § "정적 객체"), and replace each constant with clif
//!    operations that:
//!    - Take the object's address via `clif.symbol_addr`
//!    - Retain it, which makes the unit the constant's owned value holds
//!
//! A static object is never allocated, copied, or freed: its refcount starts
//! at `2^31`, so balanced retains and releases never bring it to zero. The
//! Cranelift backend emits the declared `clif.data` objects from the IR.

use hashbrown::hash_map::EntryRef;

use crate::collections::{HashMap, HashSet};

use tribute_ir::dialect::adt;
use tribute_ir::dialect::tribute_rt;
use trunk_ir::Symbol;
use trunk_ir::context::IrContext;
use trunk_ir::dialect::clif;
use trunk_ir::dialect::core;
use trunk_ir::ops::DialectOp;
use trunk_ir::refs::{OpRef, RegionRef, TypeRef, ValueRef};
use trunk_ir::rewrite::{
    ConversionError, ConversionTarget, Module, OpRewritePattern, PatternApplicator,
    PatternRewriter, TypeConverter,
};
use trunk_ir::types::TypeDataBuilder;

use tribute_ir::dialect::tribute_rt::{RC_HEADER_SIZE, REFCOUNT_OFFSET};
use trunk_ir::SymbolPath;

/// Prefix of the data objects this pass declares.
const STATIC_BYTES_PREFIX: &str = "__tribute_static_bytes_";

/// The refcount a static object starts with (`design/rc.md` § "정적 객체").
const STATIC_REFCOUNT: u32 = 1 << 31;

/// The reserved RTTI index of the byte array.
const BYTE_ARRAY_RTTI_IDX: u32 = 0;

/// The image of a static byte array object holding `content`: the RC header
/// (refcount, RTTI index), then the array payload (`len: i64`, the bytes),
/// little-endian as the RTTI table is.
fn static_byte_array_image(content: &[u8]) -> Vec<u8> {
    let mut image = Vec::with_capacity(RC_HEADER_SIZE as usize + 8 + content.len());
    image.extend_from_slice(&STATIC_REFCOUNT.to_le_bytes());
    image.extend_from_slice(&BYTE_ARRAY_RTTI_IDX.to_le_bytes());
    image.extend_from_slice(&(content.len() as u64).to_le_bytes());
    image.extend_from_slice(content);
    image
}

/// Result of const analysis.
pub struct NativeConstAnalysis {
    /// Distinct array constant payloads, in first-occurrence order.
    contents: Vec<Vec<u8>>,
}

impl NativeConstAnalysis {
    pub fn is_empty(&self) -> bool {
        self.contents.is_empty()
    }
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

    fn intern(&mut self, content: &[u8]) {
        self.seen.get_or_insert_with(content, |content| {
            self.contents.push(content.to_vec());
            content.to_vec()
        });
    }

    fn visit_op(&mut self, ctx: &IrContext, op: OpRef) {
        if let Ok(constant) = adt::ArrayConst::from_op(ctx, op) {
            self.intern(constant.value(ctx));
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

/// Analyze a module to collect all array constants.
fn analyze_consts(ctx: &IrContext, module: Module) -> NativeConstAnalysis {
    let mut collector = ConstCollector::new();

    if let Some(body) = module.body(ctx) {
        walk_ops_in_region(ctx, body, &mut |ctx, op| {
            collector.visit_op(ctx, op);
        });
    }

    NativeConstAnalysis {
        contents: collector.contents,
    }
}

/// Lower `adt.array_const` operations to native clif ops.
///
/// `adt.array_const dense<"0x68656C6C6F">` becomes:
/// ```text
/// %object = clif.symbol_addr @__tribute_static_bytes_0
/// %one = clif.iconst 1 : core.i32
/// %old = clif.atomic_rmw %object, %one {bin_op = "add", offset = 0}
/// %header = clif.iconst 8 : core.i64
/// %payload = clif.iadd %object, %header
/// %result = tribute_rt.from_raw %payload : adt.array<core.i8>
/// ```
fn lower(
    ctx: &mut IrContext,
    module: Module,
    analysis: &NativeConstAnalysis,
) -> Result<(), ConversionError> {
    if analysis.is_empty() {
        return Ok(());
    }

    let ptr_ty = core::Ptr::params().intern(ctx).as_type_ref();
    let i64_ty = TypeDataBuilder::new("core.i64").intern(ctx);
    let i32_ty = TypeDataBuilder::new("core.i32").intern(ctx);

    let content_to_symbol = declare_static_byte_arrays(ctx, module, &analysis.contents);

    let target = ConversionTarget::new().illegal_op("adt.array_const");
    PatternApplicator::new(TypeConverter::new())
        .add_pattern(ArrayConstNativePattern {
            content_to_symbol,
            ptr_ty,
            i64_ty,
            i32_ty,
        })
        .with_target(target)
        .apply_partial_conversion(ctx, module, "const-to-native")?;
    Ok(())
}

/// Map each payload to a static byte array object of the module, a writable
/// 8-aligned `clif.data` holding [`static_byte_array_image`].
///
/// Appends one object at the end of the module for each distinct payload,
/// under a symbol no module-level operation already uses. An existing data
/// object is never reused, even with the same image: it may be written as
/// ordinary mutable data, which would change the literal's header or bytes.
fn declare_static_byte_arrays(
    ctx: &mut IrContext,
    module: Module,
    contents: &[Vec<u8>],
) -> HashMap<Vec<u8>, Symbol> {
    let mut image_to_symbol: HashMap<Vec<u8>, Symbol> = HashMap::default();
    let mut content_to_symbol = HashMap::default();
    let Some(module_block) = module.first_block(ctx) else {
        return content_to_symbol;
    };

    let mut taken = HashSet::default();
    for &op in ctx.block(module_block).ops.iter() {
        if let Some(name) = ctx.op_attrs(op).get_str("sym_name").map(Symbol::new) {
            taken.insert(name);
        }
    }

    let location = ctx.op(module.op()).location;
    let mut next_idx = 0u32;
    for content in contents {
        let image = static_byte_array_image(content);
        let sym = match image_to_symbol.entry_ref(image.as_slice()) {
            EntryRef::Occupied(entry) => entry.get().clone(),
            EntryRef::Vacant(entry) => {
                let sym = loop {
                    let candidate = Symbol::new(&format!("{STATIC_BYTES_PREFIX}{next_idx}"));
                    next_idx += 1;
                    if !taken.contains(&candidate) {
                        break candidate;
                    }
                };
                let data = clif::Data::operands()
                    .sym_name(ctx.intern_symbol_text(&sym))
                    .bytes(image.as_slice().into())
                    .align(8)
                    .writable(true)
                    .regions(None)
                    .build(ctx, location);
                ctx.push_op(module_block, data.op_ref());
                entry.insert(sym.clone());
                sym
            }
        };
        content_to_symbol.insert(content.clone(), sym);
    }
    content_to_symbol
}

/// Emit clif ops that take one unit of the static byte array object
/// `object_sym`: retain it and return its payload pointer.
///
/// Returns the ops to insert, in order, and the payload pointer they produce.
fn emit_static_byte_array(
    ctx: &mut IrContext,
    loc: trunk_ir::types::Location,
    object_sym: Symbol,
    ptr_ty: TypeRef,
    i64_ty: TypeRef,
    i32_ty: TypeRef,
) -> (Vec<OpRef>, ValueRef) {
    let object = clif::SymbolAddr::operands()
        .sym(SymbolPath::new([object_sym]))
        .results(ptr_ty)
        .build(ctx, loc);
    // The retain an owned unit needs, as `tribute_rt.retain` lowers to; the
    // object is never null.
    let one = clif::Iconst::operands()
        .value(1)
        .results(i32_ty)
        .build(ctx, loc);
    let retain = clif::AtomicRmw::operands(object.result(ctx), one.result(ctx))
        .bin_op("add")
        .offset(REFCOUNT_OFFSET as i32)
        .results(i32_ty)
        .build(ctx, loc);
    let header = clif::Iconst::operands()
        .value(RC_HEADER_SIZE as i64)
        .results(i64_ty)
        .build(ctx, loc);
    let payload = clif::Iadd::operands(object.result(ctx), header.result(ctx))
        .results(ptr_ty)
        .build(ctx, loc);
    (
        vec![
            object.op_ref(),
            one.op_ref(),
            retain.op_ref(),
            header.op_ref(),
            payload.op_ref(),
        ],
        payload.result(ctx),
    )
}

/// Pattern for `adt.array_const` → one unit of its static byte array object.
struct ArrayConstNativePattern {
    content_to_symbol: HashMap<Vec<u8>, Symbol>,
    ptr_ty: TypeRef,
    i64_ty: TypeRef,
    i32_ty: TypeRef,
}

impl OpRewritePattern for ArrayConstNativePattern {
    type Op = adt::ArrayConst;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        array_const: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = array_const.op_ref();
        let content: Vec<u8> = array_const.value(ctx).to_vec();

        let data_sym = self.content_to_symbol.get(&content).cloned()?;

        let loc = ctx.op(op).location;
        let (insert_ops, payload) =
            emit_static_byte_array(ctx, loc, data_sym, self.ptr_ty, self.i64_ty, self.i32_ty);

        // The payload is a `core.ptr` to the static object; the constant is the
        // owned managed value whose unit the retain made.
        let result_ty = ctx.op_result_types(op)[0];
        let typed = tribute_rt::FromRaw::operands(payload)
            .results(result_ty)
            .build(ctx, loc);

        for o in insert_ops {
            rewriter.insert_op(o);
        }
        rewriter.replace_op(typed.op_ref());
        Some(())
    }

    fn name(&self) -> &'static str {
        "ArrayConstNativePattern"
    }
}

/// Lowers string and bytes constants to `clif.data` objects and RC-managed
/// allocations.
pub struct ConstToNative;

impl trunk_ir::pass::Pass for ConstToNative {
    type Target = trunk_ir::dialect::core::Module;

    fn name(&self) -> &'static str {
        "const-to-native"
    }

    fn run(
        &mut self,
        ctx: &mut trunk_ir::context::IrContext,
        target: trunk_ir::dialect::core::Module,
        _analyses: &mut trunk_ir::analysis::AnalysisCache,
    ) -> trunk_ir::pass::PassRunResult {
        let analysis = analyze_consts(ctx, target.into());
        lower(ctx, target.into(), &analysis)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use trunk_ir::parser::parse_test_module;

    fn data_objects(ctx: &IrContext, module: Module) -> Vec<(String, Vec<u8>, u32, bool)> {
        module
            .ops(ctx)
            .iter()
            .copied()
            .filter_map(|op| clif::Data::from_op(ctx, op).ok())
            .map(|data| {
                (
                    data.sym_name(ctx).to_string(),
                    data.bytes(ctx).to_vec(),
                    data.align(ctx),
                    data.writable(ctx),
                )
            })
            .collect()
    }

    #[test]
    fn static_object_image_is_a_header_and_an_array() {
        let image = static_byte_array_image(b"ab");
        assert_eq!(
            image,
            [
                0, 0, 0, 0x80, // refcount 2^31
                0, 0, 0, 0, // RTTI index 0
                2, 0, 0, 0, 0, 0, 0, 0, // len
                b'a', b'b',
            ]
        );
    }

    #[test]
    fn each_evaluation_retains_the_static_object() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func @main() -> core.nil {
    %first = adt.array_const dense<"0x6669727374"> : adt.array<core.i8>
    func.return
  }
}"#,
        );
        let analysis = analyze_consts(&ctx, module);

        lower(&mut ctx, module, &analysis).expect("bytes constants should lower");

        let output = module.op().display(&ctx).to_string();
        assert!(output.contains("clif.atomic_rmw"), "{output}");
        assert!(output.contains(r#"bin_op = "add""#), "{output}");
        assert!(output.contains("tribute_rt.from_raw"), "{output}");
        assert!(
            !output.contains("clif.call"),
            "nothing is allocated: {output}"
        );
    }

    fn symbol_addrs(ctx: &IrContext, module: Module) -> Vec<String> {
        let mut symbols = Vec::new();
        if let Some(body) = module.body(ctx) {
            walk_ops_in_region(ctx, body, &mut |ctx, op| {
                if let Ok(addr) = clif::SymbolAddr::from_op(ctx, op) {
                    symbols.push(addr.sym(ctx).to_string());
                }
            });
        }
        symbols
    }

    #[test]
    fn lowering_declares_one_data_object_per_payload() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func @main() -> core.nil {
    %first = adt.array_const dense<"0x6669727374"> : adt.array<core.i8>
    %second = adt.array_const dense<"0x7365636F6E64"> : adt.array<core.i8>
    %again = adt.array_const dense<"0x6669727374"> : adt.array<core.i8>
    func.return
  }
}"#,
        );
        let analysis = analyze_consts(&ctx, module);

        lower(&mut ctx, module, &analysis).expect("bytes constants should lower");

        assert_eq!(
            data_objects(&ctx, module),
            [
                (
                    "__tribute_static_bytes_0".to_owned(),
                    static_byte_array_image(b"first"),
                    8,
                    true
                ),
                (
                    "__tribute_static_bytes_1".to_owned(),
                    static_byte_array_image(b"second"),
                    8,
                    true
                ),
            ]
        );
        assert_eq!(
            symbol_addrs(&ctx, module),
            [
                "__tribute_static_bytes_0",
                "__tribute_static_bytes_1",
                "__tribute_static_bytes_0"
            ]
        );
    }

    #[test]
    fn lowering_declares_its_own_data_objects_and_avoids_taken_symbols() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  clif.data @kept_object(b"\0\0\0\x80\0\0\0\0\x04\0\0\0\0\0\0\0kept") align 8 attributes {writable = true}
  clif.data @read_only(b"\0\0\0\x80\0\0\0\0\x04\0\0\0\0\0\0\0wide") align 8
  func.func @__tribute_static_bytes_0() -> core.nil {
    func.return
  }
  func.func @main() -> core.nil {
    %kept = adt.array_const dense<"0x6B657074"> : adt.array<core.i8>
    %wide = adt.array_const dense<"0x77696465"> : adt.array<core.i8>
    func.return
  }
}"#,
        );
        let analysis = analyze_consts(&ctx, module);

        lower(&mut ctx, module, &analysis).expect("bytes constants should lower");

        // Existing objects with the same image are left alone, writable or
        // not: the program may write them as ordinary data.
        assert_eq!(
            data_objects(&ctx, module),
            [
                (
                    "kept_object".to_owned(),
                    static_byte_array_image(b"kept"),
                    8,
                    true
                ),
                (
                    "read_only".to_owned(),
                    static_byte_array_image(b"wide"),
                    8,
                    false
                ),
                (
                    "__tribute_static_bytes_1".to_owned(),
                    static_byte_array_image(b"kept"),
                    8,
                    true
                ),
                (
                    "__tribute_static_bytes_2".to_owned(),
                    static_byte_array_image(b"wide"),
                    8,
                    true
                ),
            ]
        );
        assert_eq!(
            symbol_addrs(&ctx, module),
            ["__tribute_static_bytes_1", "__tribute_static_bytes_2"]
        );
    }

    #[test]
    fn lowered_bytes_constant_keeps_its_declared_type_at_block_arguments() {
        let mut ctx = IrContext::new();
        let module = parse_test_module(
            &mut ctx,
            r#"core.module @test {
  func.func @pick(%x: adt.array<core.i8>, %flag: core.i1) -> adt.array<core.i8> {
    ^entry:
      cf.cond_br %flag [^param, ^literal]
    ^param:
      cf.br %x [^merge]
    ^literal:
      %no = adt.array_const dense<"0x6E6F"> : adt.array<core.i8>
      cf.br %no [^merge]
    ^merge(%picked: adt.array<core.i8>):
      func.return %picked
  }
}"#,
        );
        let analysis = analyze_consts(&ctx, module);

        lower(&mut ctx, module, &analysis).expect("bytes constants should lower");

        let bytes_ty = tribute_ir::runtime_layout::byte_array(&mut ctx);
        let mut forwarded = Vec::new();
        let body = module.body(&ctx).expect("module body");
        walk_ops_in_region(&ctx, body, &mut |ctx, op| {
            if trunk_ir::dialect::cf::Br::matches(ctx, op) {
                forwarded.extend(ctx.op_operands(op).iter().map(|&value| ctx.value_ty(value)));
            }
        });
        assert_eq!(forwarded, [bytes_ty, bytes_ty]);
    }
}
