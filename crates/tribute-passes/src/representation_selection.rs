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
//! holds an `adt` value in its box: `heap.box<L>`. A layout position (the
//! `type` attribute of an `adt` operation, the layout of a box, the
//! `tribute.types` metadata) names the layout itself, with its fields in
//! their storage representation. Each `adt` operation then reads the
//! aggregate it accesses out of its box with `heap.unbox_value` and puts
//! the aggregate it builds into one with `heap.box_value`, so box access
//! stays at the value level ([`adt::ValueAccess`]).

use std::ops::ControlFlow;

use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use tribute_ir::dialect::adt::{self, DynValueAccess};
use tribute_ir::dialect::heap;
use trunk_ir::analysis::AnalysisCache;
use trunk_ir::context::IrContext;
use trunk_ir::dialect::core;
use trunk_ir::ops::DialectType;
use trunk_ir::pass::{Pass, PassRunResult};
use trunk_ir::refs::{OpRef, TypeRef, ValueRef};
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
        select(ctx, target.into());
        Ok(())
    }
}

/// Whether `ty` is the type of an aggregate value, which a value position
/// holds in a box.
fn is_aggregate(ctx: &IrContext, ty: TypeRef) -> bool {
    adt::Struct::matches(ctx, ty) || adt::Enum::matches(ctx, ty) || adt::Array::matches(ctx, ty)
}

/// The type conversion of representation selection, in its two positions.
struct Selection<'a> {
    ctx: &'a mut IrContext,
    layouts: HashMap<TypeRef, TypeRef>,
    values: HashMap<TypeRef, TypeRef>,
}

impl<'a> Selection<'a> {
    fn new(ctx: &'a mut IrContext) -> Self {
        Self {
            ctx,
            layouts: HashMap::default(),
            values: HashMap::default(),
        }
    }

    /// `ty` in a value position: an aggregate in its box, and any other
    /// type with its parts converted.
    fn value(&mut self, ty: TypeRef) -> TypeRef {
        if let Some(&converted) = self.values.get(&ty) {
            return converted;
        }
        let layout = self.layout(ty);
        let converted = if is_aggregate(self.ctx, ty) {
            heap::Box::params(layout)
                .intern(self.ctx)
                .map_or(layout, |boxed| boxed.as_type_ref())
        } else {
            layout
        };
        self.values.insert(ty, converted);
        converted
    }

    /// `ty` in a layout position: the type itself, with the fields and
    /// elements it holds in their storage representation. A box holds a
    /// layout; every other parameter is a value position, and every type
    /// attribute names a layout.
    fn layout(&mut self, ty: TypeRef) -> TypeRef {
        if let Some(&converted) = self.layouts.get(&ty) {
            return converted;
        }
        let data = self.ctx.get_type(ty).clone();
        let boxed = heap::Box::matches(self.ctx, ty);
        let mut converted = data.clone();
        for param in &mut converted.params {
            *param = if boxed {
                self.layout(*param)
            } else {
                self.value(*param)
            };
        }
        let attrs: Vec<_> = data
            .attrs
            .iter()
            .map(|(name, value)| (name, self.attribute(value.clone())))
            .collect();
        converted.attrs.clear();
        converted.attrs.view_mut(self.ctx).extend(attrs);
        let converted = if converted == data {
            ty
        } else {
            self.ctx.intern_type(converted)
        };
        self.layouts.insert(ty, converted);
        converted
    }

    /// The types `attribute` holds, in layout positions.
    fn attribute(&mut self, attribute: Attribute) -> Attribute {
        attribute.map_types(|ty| self.layout(ty))
    }

    /// The types `attribute` holds, in value positions.
    fn value_attribute(&mut self, attribute: Attribute) -> Attribute {
        attribute.map_types(|ty| self.value(ty))
    }
}

impl tribute_ir::dialect::adt::convert::LayoutBlindConversion for Selection<'_> {
    type Error = std::convert::Infallible;

    fn ctx(&self) -> &IrContext {
        self.ctx
    }

    fn ctx_mut(&mut self) -> &mut IrContext {
        self.ctx
    }

    fn convert(&mut self, ty: TypeRef) -> Result<TypeRef, Self::Error> {
        Ok(self.layout(ty))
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

/// Box every aggregate value of `module` and record the struct layouts it
/// boxed.
fn select(ctx: &mut IrContext, module: Module) {
    let ops = collect_ops(ctx, module.op());
    let aliases = ctx.type_aliases().to_vec();
    let roots: Vec<_> = trunk_ir::walk::reachable_types(ctx, module.op())
        .into_iter()
        .chain(aliases.iter().map(|&(_, ty)| ty))
        .collect();
    let mut selection = Selection::new(ctx);
    let Ok(_) = adt::convert::convert_layouts(&mut selection, roots, "box");

    let mut alias_updates = Vec::new();
    let mut attribute_updates = Vec::new();
    let mut result_updates = Vec::new();
    let mut block_arg_updates = Vec::new();
    for (name, ty) in aliases {
        let converted = selection.layout(ty);
        if converted != ty {
            alias_updates.push((name, converted));
        }
    }
    for &op in &ops {
        // An `adt` operation and the module's metadata name layouts; every
        // other operation's types are those of values.
        let names_layouts = ctx_dialect_is_adt(selection.ctx, op) || op == module.op();
        for (name, value) in selection.ctx.op(op).attributes.clone() {
            let converted = if names_layouts {
                selection.attribute(value.clone())
            } else {
                selection.value_attribute(value.clone())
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
                selection.layout(ty)
            } else {
                selection.value(ty)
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
                    let converted = selection.value(argument.ty);
                    if converted != argument.ty {
                        block_arg_updates.push((block, index as u32, converted));
                    }
                }
            }
        }
    }

    let ctx = selection.ctx;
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

    for op in ops {
        place_box_access(ctx, op);
    }
    record_boxed_structs(ctx, module);
}

fn ctx_dialect_is_adt(ctx: &IrContext, op: OpRef) -> bool {
    ctx.op(op).name.dialect(ctx) == adt::DIALECT_NAME
}

/// Unbox the aggregate `op` accesses and box the aggregate it builds.
fn place_box_access(ctx: &mut IrContext, op: OpRef) {
    let Some(access) = DynValueAccess::get(ctx, op) else {
        return;
    };
    let block = ctx
        .op(op)
        .parent_block
        .expect("an adt operation belongs to a block");
    let location = ctx.op(op).location;
    if let Some(accessed) = access.accessed(ctx)
        && heap::Box::matches(ctx, ctx.value_ty(accessed))
    {
        let index = ctx
            .op_operands(op)
            .iter()
            .position(|&operand| operand == accessed)
            .expect("the accessed value is an operand");
        let unboxed = heap::UnboxValue::operands(accessed).build(ctx, location);
        ctx.insert_op_before(block, op, unboxed.op_ref());
        ctx.set_op_operand(op, index as u32, unboxed.result(ctx));
    }
    if access.builds(ctx) {
        let value: ValueRef = ctx.op_result(op, 0);
        let Ok(boxed) = heap::Box::params(ctx.value_ty(value)).intern(ctx) else {
            return;
        };
        let boxed = heap::BoxValue::operands(value)
            .results(boxed.as_type_ref())
            .build(ctx, location);
        let ops = &ctx.block(block).ops;
        let after = ops
            .iter()
            .position(|&candidate| candidate == op)
            .and_then(|position| ops.get(position + 1).copied())
            .expect("an adt operation is followed by its block's terminator");
        ctx.insert_op_before(block, after, boxed.op_ref());
        let result = boxed.result(ctx);
        ctx.replace_all_uses(value, result);
        ctx.set_op_operand(boxed.op_ref(), 0, value);
    }
}

/// Record the struct layouts of the module's boxes.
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
    tribute_ir::metadata::record_boxed_types(ctx, module.op(), boxed);
}
