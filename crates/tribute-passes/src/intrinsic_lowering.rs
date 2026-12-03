//! The driver shared by the passes that lower compiler intrinsics.
//!
//! A pass names the intrinsics it lowers by their verified compiler intrinsic
//! identity, never by a callee's spelling (`design/tribute-dialects.md`,
//! "Named callable과 symbol"). The driver collects the root module's
//! `func.func` declarations that carry one of those identities and resolves
//! every reference to them once, before anything is rewritten. A reference
//! other than the callee of a call the pass lowers is rejected then, unless
//! the pass keeps such a declaration valid. The driver then lowers each call
//! and hands each declaration to the pass, which erases it by default.

use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::ops::ControlFlow;

use tribute_ir::dialect::tribute_control::COMPILER_INTRINSIC_ATTR;
use trunk_ir::context::IrContext;
use trunk_ir::dialect::func;
use trunk_ir::ops::DialectOp;
use trunk_ir::refs::OpRef;
use trunk_ir::rewrite::{
    Module, OpRewritePattern, PatternApplicator, PatternRewriter, TypeConverter,
};
use trunk_ir::symbol_table::SymbolTable;
use trunk_ir::walk::{WalkAction, walk_op};

/// A compiler intrinsic used other than as the callee of a call of its shape.
#[derive(Debug, derive_more::Display, derive_more::Error)]
#[display(
    "the {family} intrinsic `{intrinsic}` is used by {user}, which is not a call of its shape"
)]
pub struct IntrinsicUseError {
    pub family: &'static str,
    pub intrinsic: String,
    pub user: String,
}

/// One pass's lowering of the compiler intrinsics it knows.
pub(crate) trait IntrinsicLowering {
    /// What one declaration lowers to.
    type Intrinsic: Copy;

    /// The intrinsics' family, as a diagnostic names it.
    const FAMILY: &'static str;

    /// Whether [`Self::lower_declaration`] keeps a declaration valid for a
    /// reference other than the callee of a lowered call. Otherwise the
    /// driver rejects such a reference before rewriting anything.
    const KEEPS_OTHER_REFERENCES: bool = false;

    /// What `function`, declared with the compiler intrinsic `identity`,
    /// lowers to, or `None` when this pass does not lower it.
    fn classify(
        &self,
        ctx: &IrContext,
        function: func::Func,
        identity: &str,
    ) -> Option<Self::Intrinsic>;

    /// Whether `call` has the shape [`Self::lower_call`] lowers.
    fn accepts_call(&self, ctx: &IrContext, call: func::Call, intrinsic: Self::Intrinsic) -> bool;

    /// Lower `call`, which [`Self::accepts_call`] accepted.
    fn lower_call(
        &self,
        ctx: &mut IrContext,
        call: func::Call,
        intrinsic: Self::Intrinsic,
        rewriter: &mut PatternRewriter<'_>,
    );

    /// Dispose of the declaration `function` once its calls are lowered.
    /// `referenced` tells whether a reference other than a lowered call
    /// remains, which only a pass that keeps such references sees.
    fn lower_declaration(
        &self,
        ctx: &mut IrContext,
        function: func::Func,
        referenced: bool,
        rewriter: &mut PatternRewriter<'_>,
    ) {
        let _ = (ctx, function, referenced);
        rewriter.erase_op(vec![]);
    }
}

/// Lower every call to an intrinsic `lowering` knows, then its declarations.
///
/// Only a bodyless declaration stands for an intrinsic; a defined function
/// that carries the identity is left alone.
pub(crate) fn lower_intrinsics<L: IntrinsicLowering>(
    lowering: &L,
    ctx: &mut IrContext,
    module: Module,
) -> Result<(), IntrinsicUseError> {
    let declarations: HashMap<OpRef, L::Intrinsic> = module
        .ops(ctx)
        .iter()
        .filter_map(|&op| {
            let function = func::Func::from_op(ctx, op).ok()?;
            if ctx.op_has_regions(op) {
                return None;
            }
            let identity = ctx.op_attrs(op).get_str(COMPILER_INTRINSIC_ATTR)?;
            Some((op, lowering.classify(ctx, function, identity)?))
        })
        .collect();
    if declarations.is_empty() {
        return Ok(());
    }

    let symbols = SymbolTable::collect(ctx, module);
    let mut calls = HashMap::default();
    let mut referenced = HashSet::default();
    let mut rejected = None;
    let _ = walk_op::<()>(ctx, module.op(), &mut |op| {
        let call = func::Call::from_op(ctx, op).ok();
        ctx.op(op).attributes.visit_symbol_refs(&mut |path| {
            let Some((declaration, &intrinsic)) = symbols
                .resolve(ctx, op, path)
                .and_then(|target| declarations.get_key_value(&target))
            else {
                return;
            };
            if let Some(call) = call
                && call.callee(ctx) == path
                && lowering.accepts_call(ctx, call, intrinsic)
            {
                calls.insert(op, intrinsic);
                return;
            }
            referenced.insert(*declaration);
            if !L::KEEPS_OTHER_REFERENCES && rejected.is_none() {
                rejected = Some(IntrinsicUseError {
                    family: L::FAMILY,
                    intrinsic: path.to_string(),
                    user: ctx.op(op).name.display(ctx).to_string(),
                });
            }
        });
        ControlFlow::Continue(WalkAction::Advance)
    });
    if !L::KEEPS_OTHER_REFERENCES
        && let Some(error) = rejected
    {
        return Err(error);
    }

    PatternApplicator::new(TypeConverter::new())
        .add_pattern(CallPattern {
            lowering,
            calls: &calls,
        })
        .add_pattern(DeclarationPattern {
            lowering,
            declarations: &declarations,
            referenced: &referenced,
        })
        .apply_partial(ctx, module);
    Ok(())
}

struct CallPattern<'a, L: IntrinsicLowering> {
    lowering: &'a L,
    calls: &'a HashMap<OpRef, L::Intrinsic>,
}

impl<L: IntrinsicLowering> OpRewritePattern for CallPattern<'_, L> {
    type Op = func::Call;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        call: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let &intrinsic = self.calls.get(&call.op_ref())?;
        self.lowering.lower_call(ctx, call, intrinsic, rewriter);
        Some(())
    }
}

struct DeclarationPattern<'a, L: IntrinsicLowering> {
    lowering: &'a L,
    declarations: &'a HashMap<OpRef, L::Intrinsic>,
    referenced: &'a HashSet<OpRef>,
}

impl<L: IntrinsicLowering> OpRewritePattern for DeclarationPattern<'_, L> {
    type Op = func::Func;

    fn match_and_rewrite(
        &self,
        ctx: &mut IrContext,
        function: Self::Op,
        rewriter: &mut PatternRewriter<'_>,
    ) -> Option<()> {
        let op = function.op_ref();
        if !self.declarations.contains_key(&op) {
            return None;
        }
        let referenced = self.referenced.contains(&op);
        self.lowering
            .lower_declaration(ctx, function, referenced, rewriter);
        Some(())
    }
}
