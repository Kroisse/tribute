//! Representation selection: the value representation of every `adt` type
//! (`design/abi-boundary.md` § "표현 선택").
//!
//! Every struct type is boxed. The policy that leaves small struct types
//! unboxed needs target lowering of unboxed values, which the targets do
//! not have, and choosing boxed is always valid: the representation is not
//! observable, and the module records the choice.
//!
//! Selection converts types in two positions. A value position (a result,
//! a block argument, a field, an element, a signature input or result)
//! holds an `adt` value in its box: `heap.box<L>`. A layout position (an
//! attribute of an `adt` operation, the layout of a box, the
//! `tribute.types` metadata) names the layout itself, with its fields in
//! their storage representation. Each operation that reads or builds an
//! aggregate as a value ([`adt::ValueAccess`]) then reads it out of its box
//! with `heap.unbox_value` and puts what it builds into one with
//! `heap.box_value`, so box access stays at the value level. A cast between
//! a closure capture box and its base box becomes `heap.cast`.

use std::ops::ControlFlow;

use derive_more::{Display, Error};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use tribute_ir::dialect::adt::{self, DynValueAccess, is_aggregate};
use tribute_ir::dialect::{heap, tribute_control};
use trunk_ir::analysis::AnalysisCache;
use trunk_ir::context::IrContext;
use trunk_ir::dialect::core;
use trunk_ir::ops::{DialectOp, DialectType, Verify};
use trunk_ir::pass::{Pass, PassRunResult};
use trunk_ir::refs::{OpRef, TypeRef, ValueDef, ValueRef};
use trunk_ir::rewrite::Module;
use trunk_ir::types::Attribute;
use trunk_ir::walk::{WalkAction, walk_op};

/// Selects the representation of every `adt` value: it boxes them all and
/// records the struct layouts it boxed.
pub struct SelectRepresentation;

impl Pass for SelectRepresentation {
    type Target = core::Module;

    fn name(&self) -> &'static str {
        "select-representation"
    }

    fn run(
        &mut self,
        ctx: &mut IrContext,
        target: core::Module,
        _analyses: &mut AnalysisCache,
    ) -> PassRunResult {
        select(ctx, target.into())?;
        Ok(())
    }
}

/// An aggregate that representation selection cannot box.
#[derive(Debug, Display, Error)]
#[display("representation selection: {} cannot be boxed: {reason}", ty)]
pub struct SelectionError {
    #[error(not(source))]
    ty: String,
    #[error(not(source))]
    reason: String,
}

/// The box of the layout `layout`.
fn box_of(ctx: &mut IrContext, layout: TypeRef) -> Result<TypeRef, SelectionError> {
    heap::Box::params(layout)
        .intern(ctx)
        .map(|boxed| boxed.as_type_ref())
        .map_err(|error| SelectionError {
            ty: layout.display(ctx).to_string(),
            reason: error.to_string(),
        })
}

/// The type conversion of representation selection, in its two positions.
struct Selection<'a> {
    ctx: &'a mut IrContext,
    layouts: HashMap<TypeRef, TypeRef>,
    values: HashMap<TypeRef, TypeRef>,
    /// The box of each layout, which `layouts` and `values` resetting
    /// leaves valid.
    boxes: HashMap<TypeRef, TypeRef>,
}

impl<'a> Selection<'a> {
    fn new(ctx: &'a mut IrContext) -> Self {
        Self {
            ctx,
            layouts: HashMap::default(),
            values: HashMap::default(),
            boxes: HashMap::default(),
        }
    }

    /// The box of the layout `layout`.
    fn box_of(&mut self, layout: TypeRef) -> Result<TypeRef, SelectionError> {
        if let Some(&boxed) = self.boxes.get(&layout) {
            return Ok(boxed);
        }
        let boxed = box_of(self.ctx, layout)?;
        self.boxes.insert(layout, boxed);
        Ok(boxed)
    }

    /// `ty` in a value position: an aggregate in its box, and any other
    /// type with its parts converted.
    fn value(&mut self, ty: TypeRef) -> Result<TypeRef, SelectionError> {
        if let Some(&converted) = self.values.get(&ty) {
            return Ok(converted);
        }
        let layout = self.layout(ty)?;
        let converted = if is_aggregate(self.ctx, ty) {
            self.box_of(layout)?
        } else {
            layout
        };
        self.values.insert(ty, converted);
        Ok(converted)
    }

    /// `ty` in a layout position: the type itself, with the fields and
    /// elements it holds in their storage representation. A box holds a
    /// layout; every other parameter is a value position, and every type
    /// attribute names a layout. A tuple layout is named by its elements,
    /// so converting them renames it (`design/tribute-dialects.md` §
    /// "Nominal layout 변환").
    fn layout(&mut self, ty: TypeRef) -> Result<TypeRef, SelectionError> {
        if let Some(&converted) = self.layouts.get(&ty) {
            return Ok(converted);
        }
        if let Some(elements) = tribute_control::logical_tuple_elements(self.ctx, ty) {
            let mut elements = elements.to_vec();
            for element in &mut elements {
                *element = self.value(*element)?;
            }
            let converted = tribute_control::logical_tuple_type(self.ctx, &elements);
            self.layouts.insert(ty, converted);
            return Ok(converted);
        }
        let data = self.ctx.get_type(ty).clone();
        let boxed = heap::Box::matches(self.ctx, ty);
        let mut converted = data.clone();
        for param in &mut converted.params {
            *param = if boxed {
                self.layout(*param)?
            } else {
                self.value(*param)?
            };
        }
        let attrs = data
            .attrs
            .iter()
            .map(|(name, value)| Ok((name, self.attribute(value.clone())?)))
            .collect::<Result<Vec<_>, SelectionError>>()?;
        converted.attrs.clear();
        converted.attrs.view_mut(self.ctx).extend(attrs);
        let converted = if converted == data {
            ty
        } else {
            self.ctx.intern_type(converted)
        };
        self.layouts.insert(ty, converted);
        Ok(converted)
    }

    /// The types `attribute` holds, in layout positions.
    fn attribute(&mut self, attribute: Attribute) -> Result<Attribute, SelectionError> {
        attribute.try_map_types(&mut |ty| self.layout(ty))
    }

    /// The types `attribute` holds, in value positions.
    fn value_attribute(&mut self, attribute: Attribute) -> Result<Attribute, SelectionError> {
        attribute.try_map_types(&mut |ty| self.value(ty))
    }
}

impl tribute_ir::dialect::adt::convert::LayoutBlindConversion for Selection<'_> {
    type Error = SelectionError;

    fn ctx(&self) -> &IrContext {
        self.ctx
    }

    fn ctx_mut(&mut self) -> &mut IrContext {
        self.ctx
    }

    fn convert(&mut self, ty: TypeRef) -> Result<TypeRef, Self::Error> {
        self.layout(ty)
    }

    fn key_follows_body(&self, layout: TypeRef) -> bool {
        tribute_control::logical_tuple_elements(self.ctx, layout).is_some()
    }

    fn fix(&mut self, from: TypeRef, to: TypeRef) {
        self.layouts.insert(from, to);
    }

    fn reset(&mut self) {
        self.layouts.clear();
        self.values.clear();
    }
}

fn collect_ops(ctx: &IrContext, root: OpRef) -> Vec<OpRef> {
    let mut ops = Vec::new();
    let _ = walk_op::<()>(ctx, root, &mut |op| {
        ops.push(op);
        ControlFlow::Continue(WalkAction::Advance)
    });
    ops
}

/// Whether the attributes of `op` name layouts rather than value types: the
/// `adt` dialect's attributes name the layout an operation accesses or a
/// declaration names, and the module's `tribute.types` names layouts.
fn names_layouts(ctx: &IrContext, module: Module, op: OpRef) -> bool {
    op == module.op() || ctx.op(op).name.dialect(ctx) == adt::DIALECT_NAME
}

/// Box every aggregate value of `module` and record the struct layouts it
/// boxed.
fn select(ctx: &mut IrContext, module: Module) -> Result<(), SelectionError> {
    let ops = collect_ops(ctx, module.op());
    let aliases = ctx.type_aliases().to_vec();
    let roots: Vec<_> = trunk_ir::walk::reachable_types(ctx, module.op())
        .into_iter()
        .chain(aliases.iter().map(|&(_, ty)| ty))
        .collect();
    let mut selection = Selection::new(ctx);
    adt::convert::convert_layouts(&mut selection, roots, "box")?;

    let mut alias_updates = Vec::new();
    let mut attribute_updates = Vec::new();
    let mut result_updates = Vec::new();
    let mut block_arg_updates = Vec::new();
    let mut block_attribute_updates = Vec::new();
    for (name, ty) in aliases {
        let converted = selection.layout(ty)?;
        if converted != ty {
            alias_updates.push((name, converted));
        }
    }
    for &op in &ops {
        let layouts = names_layouts(selection.ctx, module, op);
        for (name, value) in selection.ctx.op(op).attributes.clone() {
            let converted = if layouts {
                selection.attribute(value.clone())?
            } else {
                selection.value_attribute(value.clone())?
            };
            if converted != value {
                attribute_updates.push((op, name, converted));
            }
        }
        let builds = DynValueAccess::get(selection.ctx, op)
            .is_some_and(|access| access.builds(selection.ctx));
        for (index, ty) in selection
            .ctx
            .op_result_types(op)
            .to_vec()
            .into_iter()
            .enumerate()
        {
            let converted = if builds {
                selection.layout(ty)?
            } else {
                selection.value(ty)?
            };
            if converted != ty {
                result_updates.push((op, index as u32, converted));
            }
        }
        for region in selection
            .ctx
            .op_regions(op)
            .collect::<trunk_ir::RegionList>()
        {
            for block in selection.ctx.region(region).blocks.clone() {
                let args = selection.ctx.block(block).args.to_vec();
                for (index, argument) in args.into_iter().enumerate() {
                    let mut attrs = argument.attrs.clone();
                    for (name, value) in argument.attrs.iter() {
                        let value = selection.value_attribute(value.clone())?;
                        attrs.view_mut(selection.ctx).insert(name, value);
                    }
                    if attrs != argument.attrs {
                        block_attribute_updates.push((block, index, attrs));
                    }
                    let converted = selection.value(argument.ty)?;
                    if converted != argument.ty {
                        block_arg_updates.push((block, index as u32, converted));
                    }
                }
            }
        }
    }

    let ctx = &mut *selection.ctx;
    for (name, ty) in alias_updates {
        ctx.register_type_alias(name, ty);
    }
    for (op, name, value) in attribute_updates {
        ctx.op_attrs_mut(op).insert(name, value);
    }
    for (op, index, ty) in result_updates {
        ctx.set_op_result_type(op, index, ty);
    }
    for (block, index, ty) in block_arg_updates {
        ctx.set_block_arg_type(block, index, ty);
    }
    for (block, index, attrs) in block_attribute_updates {
        ctx.block_mut(block).args[index].attrs = attrs;
    }

    // Every built value is boxed before any read is placed, so a read sees
    // a box whatever order the blocks are listed in.
    for &op in &ops {
        box_built_value(&mut selection, op)?;
    }
    let ctx = selection.ctx;
    for &op in &ops {
        unbox_accessed_value(ctx, op);
        cast_boxes(ctx, op);
    }
    record_boxed_structs(ctx, module);
    Ok(())
}

/// Put the aggregate `op` builds into a box.
fn box_built_value(selection: &mut Selection<'_>, op: OpRef) -> Result<(), SelectionError> {
    if !DynValueAccess::get(selection.ctx, op).is_some_and(|access| access.builds(selection.ctx)) {
        return Ok(());
    }
    let value: ValueRef = selection.ctx.op_result(op, 0);
    let boxed_ty = selection.box_of(selection.ctx.value_ty(value))?;
    let ctx = &mut *selection.ctx;
    let block = op
        .parent_block(ctx)
        .expect("a value-building operation belongs to a block");
    let boxed = heap::BoxValue::operands(value)
        .results(boxed_ty)
        .build(ctx, ctx.op(op).location);
    let ops = &ctx.block(block).ops;
    let after = ops
        .iter()
        .position(|&candidate| candidate == op)
        .and_then(|position| ops.get(position + 1).copied())
        .expect("a value-building operation is followed by its block's terminator");
    ctx.insert_op_before(block, after, boxed.op_ref());
    let result = boxed.result(ctx);
    ctx.replace_all_uses(value, result);
    ctx.set_op_operand(boxed.op_ref(), 0, value);
    Ok(())
}

/// Take the aggregate `op` accesses out of its box.
fn unbox_accessed_value(ctx: &mut IrContext, op: OpRef) {
    let Some(index) = DynValueAccess::get(ctx, op).and_then(|access| access.accessed_operand(ctx))
    else {
        return;
    };
    let accessed = ctx.op_operands(op)[index as usize];
    // A box this pass just put a value into gives that value back, so later
    // struct read forwarding still sees the construction. That value
    // dominates the box, which dominates this read.
    let just_boxed = match ctx.value_def(accessed) {
        ValueDef::OpResult(producer, _) => heap::BoxValue::from_op(ctx, producer)
            .ok()
            .map(|boxed| boxed.value(ctx)),
        ValueDef::BlockArg(..) => None,
    };
    if let Some(value) = just_boxed {
        ctx.set_op_operand(op, index, value);
    } else if heap::Box::matches(ctx, ctx.value_ty(accessed)) {
        let block = op
            .parent_block(ctx)
            .expect("an operation that accesses a value belongs to a block");
        let unboxed = heap::UnboxValue::operands(accessed).build(ctx, ctx.op(op).location);
        ctx.insert_op_before(block, op, unboxed.op_ref());
        ctx.set_op_operand(op, index, unboxed.result(ctx));
    }
}

/// Replace an unrealized cast between two boxes that `heap.cast` relates,
/// such as a closure capture box and its base box, with `heap.cast`.
fn cast_boxes(ctx: &mut IrContext, op: OpRef) {
    let Ok(cast) = core::UnrealizedConversionCast::from_op(ctx, op) else {
        return;
    };
    let (input, output) = (cast.value(ctx), cast.result(ctx));
    let to = ctx.value_ty(output);
    if !heap::Box::matches(ctx, ctx.value_ty(input)) || !heap::Box::matches(ctx, to) {
        return;
    }
    let location = ctx.op(op).location;
    let replacement = heap::Cast::operands(input).results(to).build(ctx, location);
    if replacement.verify(ctx).is_err() {
        ctx.remove_op(replacement.op_ref());
        return;
    }
    let block = op.parent_block(ctx).expect("a cast belongs to a block");
    ctx.insert_op_before(block, op, replacement.op_ref());
    ctx.replace_all_uses(output, replacement.result(ctx));
    trunk_ir::rewrite::erase_op(ctx, op);
}

/// Record each struct layout of the module's boxes with a
/// `heap.boxed_layout` at the end of the module.
fn record_boxed_structs(ctx: &mut IrContext, module: Module) {
    let mut seen = HashSet::default();
    let mut boxed = Vec::new();
    for ty in trunk_ir::walk::reachable_types(ctx, module.op()) {
        let Some(layout) = heap::Box::from_type_ref(ctx, ty).map(|boxed| boxed.layout(ctx)) else {
            continue;
        };
        if !adt::Struct::matches(ctx, layout) {
            continue;
        }
        let layout = adt::layout_of(ctx, layout).unwrap_or(layout);
        if seen.insert(layout) {
            boxed.push(layout);
        }
    }
    let Some(body) = module.first_block(ctx) else {
        return;
    };
    let location = ctx.op(module.op()).location;
    for layout in boxed {
        let record = heap::BoxedLayout::operands()
            .layout(layout)
            .build(ctx, location);
        ctx.push_op(body, record.op_ref());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use trunk_ir::parser::parse_test_module;

    /// Select the representation of `text` and print the module.
    fn selected(text: &str) -> String {
        let mut ctx = IrContext::new();
        let module = parse_test_module(&mut ctx, text);
        select(&mut ctx, module).expect("selection");
        let validation = trunk_ir::validation::validate_all(&ctx, module, &mut Default::default());
        let output = module.op().display(&ctx).to_string();
        assert!(validation.is_ok(), "{:?}\n{output}", validation.errors);
        output
    }

    #[test]
    fn a_struct_value_lives_in_its_box_between_operations() {
        let output = selected(
            r#"core.module @test {
  !Point = adt.struct<"Point", (core.i32, core.i32)>
  func.func @flip(%p: !Point) -> !Point {
    %x = adt.struct_get %p {type = !Point, field = 0} : core.i32
    %y = adt.struct_get %p {type = !Point, field = 1} : core.i32
    %q = adt.struct_new(%y, %x) : (core.i32, core.i32) -> !Point
    func.return %q
  }
}"#,
        );
        assert_eq!(
            output,
            r#"core.module @test {
  !Point = adt.struct<"Point", (core.i32, core.i32)>
  !Point_box = heap.box<!Point>

  func.func @flip(%0: !Point_box) -> !Point_box {
      %1 = heap.unbox_value %0 : !Point
      %2 = adt.struct_get %1 {field = 0, type = !Point} : core.i32
      %3 = heap.unbox_value %0 : !Point
      %4 = adt.struct_get %3 {field = 1, type = !Point} : core.i32
      %5 = adt.struct_new(%4, %2) : (core.i32, core.i32) -> !Point
      %6 = heap.box_value %5 : !Point_box
      func.return %6
  }
  heap.boxed_layout !Point
}
"#
        );
    }

    #[test]
    fn a_recursive_struct_holds_the_box_of_its_new_key() {
        // The update reads its source out of the box and stores the same
        // value, as a field, in its box.
        let output = selected(
            r#"core.module @test {
  !Node = adt.struct<"Node", (core.i32, adt.struct<"Node">)>
  func.func @relink(%n: !Node) -> !Node {
    %m = adt.struct_update %n[1] = %n : !Node
    func.return %m
  }
}"#,
        );
        assert_eq!(
            output,
            r#"core.module @test {
  !Node = adt.struct<"Node$box", (core.i32, heap.box<adt.struct<"Node$box">>)>
  !"Node$box_box" = heap.box<!Node>

  func.func @relink(%0: !"Node$box_box") -> !"Node$box_box" {
      %1 = heap.unbox_value %0 : !Node
      %2 = adt.struct_update %1[1] = %0 : !Node
      %3 = heap.box_value %2 : !"Node$box_box"
      func.return %3
  }
  heap.boxed_layout !Node
}
"#
        );
    }

    #[test]
    fn fields_elements_and_cell_contents_are_boxes() {
        // A variant field read is the stored box, which crosses an erasure
        // cast as a box. Only structs are recorded.
        let output = selected(
            r#"core.module @test {
  !Point = adt.struct<"Point", (core.i32, core.i32)>
  !Shape = adt.enum<"Shape", [(), (!Point)]>
  !Points = adt.array<!Point>
  func.func @f(%s: !Shape, %ps: !Points, %c: heap.cell<!Point>) -> tribute_rt.anyref {
    %p = adt.variant_get %s {type = !Shape, tag = 1, field = 0} : !Point
    %a = core.unrealized_conversion_cast %p : !Point to tribute_rt.anyref
    func.return %a
  }
}"#,
        );
        assert_eq!(
            output,
            r#"core.module @test {
  !Point = adt.struct<"Point", (core.i32, core.i32)>
  !Points = adt.array<heap.box<!Point>>
  !Shape = adt.enum<"Shape$box", [(), (heap.box<adt.struct<"Point">>)]>

  func.func @f(%0: heap.box<!Shape>, %1: heap.box<!Points>, %2: heap.cell<heap.box<!Point>>) -> tribute_rt.anyref {
      %3 = heap.unbox_value %0 : !Shape
      %4 = adt.variant_get %3 {field = 0, tag = 1, type = !Shape} : heap.box<!Point>
      %5 = core.unrealized_conversion_cast %4 : heap.box<!Point> to tribute_rt.anyref
      func.return %5
  }
  heap.boxed_layout !Point
}
"#
        );
    }

    #[test]
    fn a_value_just_built_is_read_without_its_box() {
        let output = selected(
            r#"core.module @test {
  !Point = adt.struct<"Point", (core.i32, core.i32)>
  func.func @first(%x: core.i32) -> core.i32 {
    %p = adt.struct_new(%x, %x) : (core.i32, core.i32) -> !Point
    %y = adt.struct_get %p {type = !Point, field = 0} : core.i32
    func.return %y
  }
}"#,
        );
        assert!(output.contains("adt.struct_get %1"), "{output}");
        assert!(!output.contains("heap.unbox_value"), "{output}");
    }

    #[test]
    fn a_read_listed_before_the_value_it_reads_still_unboxes() {
        // `^read` is listed before `^build`, which dominates it.
        let output = selected(
            r#"core.module @test {
  !A = adt.array<core.i32>
  func.func @f(%x: core.i32) -> core.index {
    ^entry:
      cf.br [^build]
    ^read:
      %n = adt.array_len %a : core.index
      func.return %n
    ^build:
      %a = adt.array_of %x, %x {type = !A} : !A
      cf.br [^read]
  }
}"#,
        );
        assert!(output.contains("adt.array_len %"), "{output}");
        assert!(output.contains("heap.box_value"), "{output}");
    }

    #[test]
    fn a_capture_box_casts_to_its_base_box() {
        let output = selected(
            r#"core.module @test {
  !Base = adt.struct<(core.ptr), {layout = "closure"}>
  !Captures = adt.struct<(core.ptr, core.i32), {layout = "closure_captures", closure_base = !Base}>
  func.func @erase(%c: !Captures) -> !Base {
    %b = core.unrealized_conversion_cast %c : !Captures to !Base
    func.return %b
  }
}"#,
        );
        assert!(output.contains("heap.cast %0"), "{output}");
        assert!(!output.contains("unrealized_conversion_cast"), "{output}");
    }
}
