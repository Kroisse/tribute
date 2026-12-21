//! Private immutable CPS continuation frames `ContinuationFrame<R>`.
//!
//! A frame is a nominal `adt` layout whose key carries its result type `R`.
//! The frame reference is the layout's key, made before its body, so the
//! layout may refer to itself recursively.

use trunk_ir::context::IrContext;
use trunk_ir::ops::DialectType;
use trunk_ir::refs::TypeRef;
use trunk_ir::types::{Attribute, AttributeMap, StringArg};

use crate::dialect::{adt, heap};

/// Result type carried by a continuation frame reference and its layout.
pub const RESULT_ATTR: &str = "tribute.cps_continuation_frame_result";
/// Name prefix of the compiler-generated continuation frame layouts.
pub const NAME_PREFIX: &str = "__tribute_continuation_frame_";
/// Name prefix of the `Selected<R>` layout of each frame layout, which
/// takes the frame layout's number.
pub const SELECTED_NAME_PREFIX: &str = "__tribute_selected_layer_";

/// Make the nominal reference for one frame: the key of its layout, whose
/// body [`layout_type`] binds and may use this reference.
pub fn ref_type(ctx: &mut IrContext, name: impl Into<StringArg>, result: TypeRef) -> TypeRef {
    let mut attrs = AttributeMap::new();
    attrs
        .view_mut(ctx)
        .insert(RESULT_ATTR, Attribute::Type(result));
    adt::Struct::key(ctx, name, attrs).as_type_ref()
}

/// Read the result type only from an explicit frame layout key.
pub fn result_type(ctx: &IrContext, frame: TypeRef) -> Option<TypeRef> {
    adt::Struct::matches(ctx, frame)
        .then(|| ctx.type_attrs(frame).get_type(RESULT_ATTR))
        .flatten()
}

/// Make the exact immutable layout for [`ref_type`]: bind the body of
/// `done`, `dispatch`, and `selected` to that key. `selected` is the
/// [`SelectedLayer::field`] of the frame.
pub fn layout_type(
    ctx: &mut IrContext,
    name: impl Into<StringArg>,
    result: TypeRef,
    done: TypeRef,
    dispatch: TypeRef,
    selected: TypeRef,
) -> TypeRef {
    let mut attrs = AttributeMap::new();
    attrs
        .view_mut(ctx)
        .insert(RESULT_ATTR, Attribute::Type(result));
    adt::Struct::from_fields(ctx, name, [done, dispatch, selected], attrs).as_type_ref()
}

/// The position of each field of a frame layout.
pub mod field {
    pub const DONE: u32 = 0;
    pub const DISPATCH: u32 = 1;
    pub const SELECTED: u32 = 2;
}

/// The types of `Selected<R>`, what a frame that is a selection layer
/// records of itself (`design/cps-effects.md`, "Selection 층").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectedLayer {
    /// The nominal layout `{ selection, beneath }`.
    pub layout: TypeRef,
    /// The frame's `selected` field: a nullable box of `layout`, null in a
    /// frame that is not a selection layer.
    pub field: TypeRef,
    /// The runtime's selection type, the layout's first field.
    pub selection: TypeRef,
}

impl SelectedLayer {
    /// The position of each field of the layout.
    pub const SELECTION: u32 = 0;
    pub const BENEATH: u32 = 1;

    /// Make the `Selected<R>` named `name` of a frame whose dispatcher has
    /// type `dispatch`, over the runtime's `selection` type.
    pub fn new(
        ctx: &mut IrContext,
        name: impl Into<StringArg>,
        selection: TypeRef,
        dispatch: TypeRef,
    ) -> Self {
        let layout =
            adt::Struct::from_fields(ctx, name, [selection, dispatch], AttributeMap::new())
                .as_type_ref();
        let field = heap::Box::params(layout)
            .nullable(true)
            .intern(ctx)
            .expect("a struct layout has a box")
            .as_type_ref();
        Self {
            layout,
            field,
            selection,
        }
    }

    /// Read the layer from the layout of the frame `frame`.
    pub fn of_frame(ctx: &IrContext, frame: TypeRef) -> Option<Self> {
        let field = *adt::Struct::from_type_ref(ctx, frame)?
            .fields(ctx)
            .get(field::SELECTED as usize)?;
        let layout = heap::Box::from_type_ref(ctx, field)?.layout(ctx);
        let selection = *adt::Struct::from_type_ref(ctx, layout)?
            .fields(ctx)
            .get(Self::SELECTION as usize)?;
        Some(Self {
            layout,
            field,
            selection,
        })
    }
}

/// A frame reference that carries its result type: the frame of a CPS
/// callable between frame expansion and physicalization. `Result` is the
/// answer `R`.
pub struct FrameRef;

impl trunk_ir::type_constraint::TypeConstraint for FrameRef {
    const DESC: &'static trunk_ir::type_constraint::ConstraintDesc = {
        use trunk_ir::type_constraint::{
            ConstraintDesc, Projected, ProjectionDesc, ProjectionKind,
        };
        &ConstraintDesc {
            name: "ContinuationFrame",
            exact: false,
            projections: &[ProjectionDesc {
                name: "Result",
                kind: ProjectionKind::One,
            }],
            matches: |ctx, ty| result_type(ctx, ty).is_some(),
            project: |ctx, ty, index| match index {
                0 => result_type(ctx, ty).map(Projected::One),
                _ => None,
            },
            fixed: None,
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use trunk_ir::ops::DialectType;
    use trunk_ir::types::TypeDataBuilder;

    #[test]
    fn frame_reference_and_layout_carry_the_result_type() {
        let mut ctx = IrContext::new();
        let i32_ty = TypeDataBuilder::new("core.i32").intern(&mut ctx);
        let done = TypeDataBuilder::new("test.done").intern(&mut ctx);
        let dispatch = TypeDataBuilder::new("test.dispatch").intern(&mut ctx);
        let name = "ContinuationFrameI32";
        let selection = TypeDataBuilder::new("test.selection").intern(&mut ctx);
        let frame = ref_type(&mut ctx, name, i32_ty);
        let selected = SelectedLayer::new(&mut ctx, "SelectedI32", selection, dispatch);
        let layout = layout_type(&mut ctx, name, i32_ty, done, dispatch, selected.field);

        // The reference is the layout's key.
        assert_eq!(frame, layout);
        assert_eq!(result_type(&ctx, frame), Some(i32_ty));
        assert_eq!(adt::nominal_name(&ctx, frame), Some(name));
        assert_eq!(
            adt::Struct::from_type_ref(&ctx, layout)
                .unwrap()
                .fields(&ctx),
            [done, dispatch, selected.field]
        );
        // The layer is read back from the frame, and holds a selection and
        // the dispatcher beneath it.
        assert_eq!(SelectedLayer::of_frame(&ctx, frame), Some(selected));
        assert_eq!(
            adt::Struct::from_type_ref(&ctx, selected.layout)
                .unwrap()
                .fields(&ctx),
            [selection, dispatch]
        );
        assert!(
            heap::Box::from_type_ref(&ctx, selected.field)
                .unwrap()
                .nullable(&ctx)
        );
    }

    #[test]
    fn result_type_fails_closed_on_unmarked_or_foreign_types() {
        let mut ctx = IrContext::new();
        let unmarked =
            adt::Struct::key(&mut ctx, "ContinuationFrame", AttributeMap::new()).as_type_ref();
        let i32_ty = TypeDataBuilder::new("core.i32").intern(&mut ctx);
        let foreign = TypeDataBuilder::new("test.frame")
            .attr(RESULT_ATTR, Attribute::Type(i32_ty))
            .intern(&mut ctx);

        assert_eq!(result_type(&ctx, unmarked), None);
        assert_eq!(result_type(&ctx, foreign), None);
    }
}
