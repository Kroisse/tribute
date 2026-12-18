//! `#[asm_format(..)]`: check an operation's format elements against its
//! declaration and emit the `OpFormat` table the printer and parser
//! interpret, following `design/ir.md`, "선언적 어셈블리 형식". A rule the
//! format breaks is reported at the element that breaks it.

use proc_macro2::{Delimiter, Span, TokenStream, TokenTree};
use quote::{quote, quote_spanned};

use crate::parse::{AttrKind, OperationDef, RegionOrSuccessor, ResultDef, TypeExpr, ValueExpr};

/// A format rule broken by the element at `span`.
struct FormatError {
    span: Span,
    message: String,
}

impl FormatError {
    /// A `compile_error!` reporting the rule at the element.
    fn to_compile_error(&self) -> TokenStream {
        let message = &self.message;
        quote_spanned!(self.span=> ::core::compile_error!(#message);)
    }
}

fn err<T>(span: Span, message: impl Into<String>) -> Result<T, FormatError> {
    Err(FormatError {
        span,
        message: message.into(),
    })
}

/// The `OpAsmFormatDef` expression for `op`'s format elements, or a
/// `compile_error!` at the element that breaks a rule.
pub fn gen_format(
    crate_path: &TokenStream,
    op: &OperationDef,
    attr_span: Span,
    tokens: &TokenStream,
) -> TokenStream {
    match check(crate_path, op, attr_span, tokens) {
        Ok(expr) => expr,
        Err(error) => {
            let error = error.to_compile_error();
            quote!({ #error None })
        }
    }
}

/// A declared entity a format element writes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Entity {
    Operand(usize),
    Attribute(usize),
    Results,
    Region(usize),
    Successor(usize),
    AttrDict,
}

/// What a `signature(..)` writes the type of.
#[derive(Clone, Copy)]
enum SignatureSource {
    Attribute(usize),
    Operand(usize),
    Result,
}

enum Element {
    Literal(String),
    Operand(usize),
    Attribute(usize),
    /// An optional attribute outside an optional group, which its kind
    /// writes as a keyword.
    OptionalKeyword(usize),
    Symbol(usize),
    ResultType,
    ResultTypes,
    /// `type(x)`: the type of a single operand.
    OperandType(usize),
    /// `args(r)`: the entry block arguments of a region.
    RegionArgs(usize),
    /// `functional_type(xs, results)`: the types of an operand and of the
    /// results as a function type.
    FunctionalType(usize),
    /// `attr_dict`, or `attr_dict_bare` without the `attributes` keyword.
    AttrDict {
        bare: bool,
    },
    Region(usize),
    Successor(usize),
    /// `signature(t, regions..)`, with the bound whose codec spells `t`,
    /// and whether its results are the operation's result types.
    Signature {
        source: SignatureSource,
        regions: Vec<usize>,
        codec: TokenStream,
        results: bool,
    },
    /// `custom(D(entities..))`: entities directive `D` writes by hand.
    Custom {
        directive: TokenStream,
        entities: Vec<Entity>,
    },
    Optional {
        anchor: Anchor,
        elements: Vec<(Element, Span)>,
    },
}

#[derive(Clone, Copy)]
enum Anchor {
    Attribute(usize),
    Flag(usize),
    Operand(usize),
    Results,
}

struct Format<'a> {
    op: &'a OperationDef,
    /// Regions as (name, optional, variadic), by position among regions.
    regions: Vec<(&'a str, bool, bool)>,
    /// Successors as (name, variadic), by position among successors.
    successors: Vec<(&'a str, bool)>,
    written: Vec<Entity>,
    signature: bool,
    /// Whether an element writes a region's entry block arguments.
    entry_args: bool,
}

impl<'a> Format<'a> {
    fn new(op: &'a OperationDef) -> Self {
        let (mut regions, mut successors) = (Vec::new(), Vec::new());
        for item in &op.regions {
            match item {
                RegionOrSuccessor::Region {
                    name,
                    optional,
                    variadic,
                } => regions.push((name.as_str(), *optional, *variadic)),
                RegionOrSuccessor::Successor { name, variadic } => {
                    successors.push((name.as_str(), *variadic))
                }
            }
        }
        Self {
            op,
            regions,
            successors,
            written: Vec::new(),
            entry_args: false,
            signature: false,
        }
    }

    fn result_name(&self) -> Option<&'a str> {
        match &self.op.results {
            ResultDef::None => None,
            ResultDef::Single(name) | ResultDef::Variadic(name) | ResultDef::Optional(name) => {
                Some(name)
            }
        }
    }

    fn lookup(&self, name: &str) -> Option<Entity> {
        if let Some(i) = self.op.operands.iter().position(|o| o.name == name) {
            Some(Entity::Operand(i))
        } else if let Some(i) = self.op.attrs.iter().position(|a| a.name == name) {
            Some(Entity::Attribute(i))
        } else if self.result_name() == Some(name) {
            Some(Entity::Results)
        } else if let Some(i) = self.regions.iter().position(|r| r.0 == name) {
            Some(Entity::Region(i))
        } else {
            self.successors
                .iter()
                .position(|s| s.0 == name)
                .map(Entity::Successor)
        }
    }

    fn describe(&self, entity: Entity) -> String {
        match entity {
            Entity::Operand(i) => format!("operand `{}`", self.op.operands[i].name),
            Entity::Attribute(i) => format!("attribute `{}`", self.op.attrs[i].name),
            Entity::Results => format!("the type of `{}`", self.result_name().unwrap_or_default()),
            Entity::Region(i) => format!("region `{}`", self.regions[i].0),
            Entity::Successor(i) => format!("successor `{}`", self.successors[i].0),
            Entity::AttrDict => "`attr_dict`".to_owned(),
        }
    }

    fn write(&mut self, entity: Entity, span: Span) -> Result<(), FormatError> {
        if self.written.contains(&entity) {
            return err(
                span,
                format!("the format writes {} twice", self.describe(entity)),
            );
        }
        self.written.push(entity);
        Ok(())
    }

    /// Parse format tokens into elements, each with whether it is marked
    /// as an anchor with `^`.
    fn elements(
        &mut self,
        tokens: TokenStream,
        in_group: bool,
    ) -> Result<Vec<(Element, Span, bool)>, FormatError> {
        let tokens: Vec<TokenTree> = tokens.into_iter().collect();
        let mut elements = Vec::new();
        let mut index = 0;
        while let Some(token) = tokens.get(index) {
            index += 1;
            let is_punct = |token: Option<&TokenTree>, c: char| matches!(token, Some(TokenTree::Punct(p)) if p.as_char() == c);
            let span = token.span();
            let element = match token {
                TokenTree::Literal(literal) => {
                    let raw = literal.to_string();
                    let Some(text) = raw
                        .strip_prefix('"')
                        .and_then(|rest| rest.strip_suffix('"'))
                        .filter(|text| {
                            !text.contains(['\\', '"']) && !text.contains(char::is_whitespace)
                        })
                    else {
                        return err(
                            span,
                            "a format literal is one token in a plain string literal, such as `\"(\"`",
                        );
                    };
                    if text.is_empty() {
                        return err(
                            span,
                            "a format literal is not empty; the printer places the spaces",
                        );
                    }
                    // The parser reads a keyword as a whole identifier and
                    // punctuation as text, so a literal is one or the other.
                    let ident_char = |c: char| c.is_ascii_alphanumeric() || c == '_';
                    let keyword = text.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
                        && text.chars().all(ident_char);
                    if !keyword && text.contains(ident_char) {
                        return err(
                            span,
                            "a format literal is an identifier or punctuation; write `\"a\" \".\"` for a mix",
                        );
                    }
                    if text == "attributes" {
                        return err(span, "`attributes` is reserved for `attr_dict`");
                    }
                    Element::Literal(text.to_owned())
                }
                TokenTree::Group(group) if group.delimiter() == Delimiter::Parenthesis => {
                    if !is_punct(tokens.get(index), '?') {
                        return err(
                            span,
                            "a parenthesized group is an optional group `( .. )?`; write punctuation as a string literal",
                        );
                    }
                    index += 1;
                    if in_group {
                        return err(span, "optional groups do not nest");
                    }
                    let inner = self.elements(group.stream(), true)?;
                    self.group(inner, span)?
                }
                TokenTree::Ident(ident) => {
                    let name = ident.to_string();
                    let name = name.strip_prefix("r#").unwrap_or(&name);
                    // `name(..)` is a directive; `name (..)?` is an entity
                    // followed by an optional group.
                    match tokens.get(index) {
                        Some(TokenTree::Group(group))
                            if group.delimiter() == Delimiter::Parenthesis
                                && !is_punct(tokens.get(index + 1), '?') =>
                        {
                            index += 1;
                            self.directive(name, group.stream(), span)?
                        }
                        _ => self.entity(name, span)?,
                    }
                }
                _ => {
                    return err(
                        span,
                        "write punctuation as a string literal, such as `\":\"`",
                    );
                }
            };
            let anchor = is_punct(tokens.get(index), '^');
            if anchor {
                if !in_group {
                    return err(span, "`^` marks the anchor of an optional group");
                }
                index += 1;
            }
            elements.push((element, span, anchor));
        }
        Ok(elements)
    }

    fn entity(&mut self, name: &str, span: Span) -> Result<Element, FormatError> {
        if name == "attr_dict" || name == "attr_dict_bare" {
            self.write(Entity::AttrDict, span)?;
            return Ok(Element::AttrDict {
                bare: name == "attr_dict_bare",
            });
        }
        let Some(entity) = self.lookup(name) else {
            return err(span, format!("the operation declares no `{name}`"));
        };
        let element = match entity {
            Entity::Operand(i) => Element::Operand(i),
            Entity::Attribute(i) => Element::Attribute(i),
            Entity::Results => {
                return err(
                    span,
                    "a result's type is written with `type(..)` or `types(..)`",
                );
            }
            Entity::Region(_) => {
                return err(
                    span,
                    "a region is written with `region(..)` or `regions(..)`",
                );
            }
            Entity::Successor(_) => {
                return err(
                    span,
                    "a successor is written with `successor(..)` or `successors(..)`",
                );
            }
            Entity::AttrDict => unreachable!("`lookup` finds declared entities"),
        };
        self.write(entity, span)?;
        Ok(element)
    }

    fn directive(
        &mut self,
        name: &str,
        args: TokenStream,
        span: Span,
    ) -> Result<Element, FormatError> {
        if name == "attr_dict" || name == "attr_dict_bare" {
            return err(span, format!("`{name}` takes no arguments"));
        }
        if name == "signature" {
            return self.signature(args, span);
        }
        if name == "functional_type" {
            return self.functional_type(args, span);
        }
        if name == "custom" {
            return self.custom(args, span);
        }
        let args: Vec<TokenTree> = args.into_iter().collect();
        let [TokenTree::Ident(arg)] = &args[..] else {
            return err(span, format!("`{name}(..)` takes one name"));
        };
        let arg_span = arg.span();
        let arg = arg.to_string();
        let arg = arg.strip_prefix("r#").unwrap_or(&arg);
        let entity = self.lookup(arg);
        let plural = name.ends_with('s');
        let element = match (name, entity) {
            ("symbol", Some(Entity::Attribute(i))) => {
                let attr = &self.op.attrs[i];
                if !attr.kind.is_string() || attr.list || attr.optional {
                    return err(arg_span, "`symbol(..)` writes a required `Attr<String>`");
                }
                Element::Symbol(i)
            }
            ("type", Some(Entity::Operand(i))) => {
                if self.op.operands[i].variadic {
                    return err(arg_span, "`type(..)` writes the type of a single operand");
                }
                return Ok(Element::OperandType(i));
            }
            ("type" | "types", Some(Entity::Results)) => match (&self.op.results, plural) {
                (ResultDef::Single(_), false) => Element::ResultType,
                (ResultDef::Optional(_), false) | (ResultDef::Variadic(_), true) => {
                    Element::ResultTypes
                }
                (ResultDef::Variadic(_), false) => {
                    return err(span, format!("`{arg}` is variadic; write `types({arg})`"));
                }
                _ => {
                    return err(
                        span,
                        format!("`{arg}` is at most one result; write `type({arg})`"),
                    );
                }
            },
            ("region" | "regions", Some(Entity::Region(i))) => {
                if self.regions[i].2 != plural {
                    return err(
                        span,
                        if plural {
                            "write `region(..)` for one region"
                        } else {
                            "write `regions(..)` for a variadic region list"
                        },
                    );
                }
                Element::Region(i)
            }
            ("successor" | "successors", Some(Entity::Successor(i))) => {
                if self.successors[i].1 != plural {
                    return err(
                        span,
                        if plural {
                            "write `successor(..)` for one successor"
                        } else {
                            "write `successors(..)` for a variadic successor list"
                        },
                    );
                }
                Element::Successor(i)
            }
            ("args", Some(Entity::Region(i))) => {
                if self.regions[i].1 || self.regions[i].2 {
                    return err(
                        arg_span,
                        "`args(..)` writes the entry arguments of a fixed region",
                    );
                }
                if self.entry_args {
                    return err(
                        arg_span,
                        "a format writes the entry arguments of at most one region",
                    );
                }
                self.entry_args = true;
                return Ok(Element::RegionArgs(i));
            }
            (
                "symbol" | "type" | "types" | "region" | "regions" | "successor" | "successors"
                | "args",
                _,
            ) => {
                return err(arg_span, format!("`{name}(..)` cannot write `{arg}`"));
            }
            _ => {
                return err(
                    span,
                    format!(
                        "unknown format directive `{name}`; expected `symbol`, `signature`, `functional_type`, `args`, `type`, `types`, `region`, `regions`, `successor`, `successors`, or `custom`"
                    ),
                );
            }
        };
        self.write(entity.expect("matched above"), arg_span)?;
        Ok(element)
    }

    /// `custom(D(a, b, ..))`: operands, attributes, successors, and regions that
    /// directive `D` writes by hand.
    fn custom(&mut self, args: TokenStream, span: Span) -> Result<Element, FormatError> {
        let mut tokens: Vec<TokenTree> = args.into_iter().collect();
        let Some(TokenTree::Group(group)) = tokens.pop() else {
            return err(
                span,
                "`custom(D(..))` names the entities directive `D` writes",
            );
        };
        if group.delimiter() != Delimiter::Parenthesis || tokens.is_empty() {
            return err(
                span,
                "`custom(D(..))` names the entities directive `D` writes",
            );
        }
        let directive: TokenStream = tokens.into_iter().collect();
        let mut entities = Vec::new();
        let mut tokens = group.stream().into_iter();
        while let Some(token) = tokens.next() {
            let TokenTree::Ident(ident) = token else {
                return err(token.span(), "`custom(D(..))` takes names separated by `,`");
            };
            let name = ident.to_string();
            let name = name.strip_prefix("r#").unwrap_or(&name);
            let entity = match self.lookup(name) {
                Some(
                    entity @ (Entity::Operand(_)
                    | Entity::Attribute(_)
                    | Entity::Successor(_)
                    | Entity::Region(_)),
                ) => entity,
                Some(_) => {
                    return err(
                        ident.span(),
                        "`custom(D(..))` writes operands, attributes, successors, and regions",
                    );
                }
                None => return err(ident.span(), format!("the operation declares no `{name}`")),
            };
            self.write(entity, ident.span())?;
            entities.push(entity);
            match tokens.next() {
                None => break,
                Some(TokenTree::Punct(p)) if p.as_char() == ',' => {}
                Some(other) => {
                    return err(other.span(), "`custom(D(..))` takes names separated by `,`");
                }
            }
        }
        if entities.is_empty() {
            return err(span, "`custom(D(..))` names at least one entity");
        }
        Ok(Element::Custom {
            directive,
            entities,
        })
    }

    /// `functional_type(xs, results)`: the types of operand `xs` and of the
    /// results as `(A, B) -> R`. An operation without results names only the
    /// operand and writes `-> ()`.
    fn functional_type(&mut self, args: TokenStream, span: Span) -> Result<Element, FormatError> {
        let names: Vec<String> = args
            .into_iter()
            .filter_map(|token| match token {
                TokenTree::Ident(name) => {
                    let name = name.to_string();
                    Some(name.strip_prefix("r#").unwrap_or(&name).to_owned())
                }
                _ => None,
            })
            .collect();
        let operand = match names.first().and_then(|name| self.lookup(name)) {
            Some(Entity::Operand(i)) => i,
            _ => return err(span, "`functional_type(..)` names an operand first"),
        };
        match (&names[1..], self.result_name()) {
            ([], None) => {}
            ([results], Some(name)) if results == name => {
                self.write(Entity::Results, span)?;
            }
            _ => {
                return err(
                    span,
                    "`functional_type(xs, results)` names the operation's results after its operand",
                );
            }
        }
        Ok(Element::FunctionalType(operand))
    }

    /// `signature(t, regions..)`: the type attribute `t` in function form,
    /// whose inputs are the entry block arguments of the listed regions.
    fn signature(&mut self, args: TokenStream, span: Span) -> Result<Element, FormatError> {
        if self.signature {
            return err(span, "a format writes at most one `signature(..)`");
        }
        self.signature = true;
        let mut names = Vec::new();
        let mut tokens = args.into_iter().peekable();
        while let Some(token) = tokens.next() {
            let TokenTree::Ident(name) = token else {
                return err(token.span(), "`signature(..)` takes names separated by `,`");
            };
            names.push(name);
            match tokens.next() {
                None => break,
                Some(TokenTree::Punct(p)) if p.as_char() == ',' => {}
                Some(other) => {
                    return err(other.span(), "`signature(..)` takes names separated by `,`");
                }
            }
        }
        let Some((ty, regions)) = names.split_first() else {
            return err(span, "`signature(..)` names a signature type attribute");
        };
        let name = |ident: &proc_macro2::Ident| {
            let name = ident.to_string();
            name.strip_prefix("r#").unwrap_or(&name).to_owned()
        };
        let codec_of = |var: usize| match &self.op.type_vars[var].bounds[..] {
            [bound] => Ok(quote!(#bound)),
            _ => err(
                ty.span(),
                "the signature's type variable has one bound, whose `SignatureCodec` spells it",
            ),
        };
        let (source, codec) = match self.lookup(&name(ty)) {
            Some(Entity::Attribute(attribute)) => {
                let attr = &self.op.attrs[attribute];
                match (&attr.kind, attr.binds) {
                    (crate::parse::AttrKind::BoundType, Some(var))
                        if !attr.list && !attr.optional =>
                    {
                        self.write(Entity::Attribute(attribute), ty.span())?;
                        (SignatureSource::Attribute(attribute), codec_of(var)?)
                    }
                    _ => {
                        return err(
                            ty.span(),
                            "`signature(..)` writes a required `Attr<TypeOf<S>>` attribute",
                        );
                    }
                }
            }
            // The operand itself is written by its own element.
            Some(Entity::Operand(operand)) => match &self.op.operands[operand] {
                crate::parse::Operand {
                    variadic: false,
                    constraint: ValueExpr::Each(TypeExpr::Var(var)),
                    ..
                } => (SignatureSource::Operand(operand), codec_of(*var)?),
                _ => {
                    return err(
                        ty.span(),
                        "`signature(..)` writes the type of a fixed `Value<S>` operand",
                    );
                }
            },
            Some(Entity::Results) => match (&self.op.results, &self.op.result_constraint) {
                (ResultDef::Single(_), ValueExpr::Each(TypeExpr::Var(var))) => {
                    self.write(Entity::Results, ty.span())?;
                    (SignatureSource::Result, codec_of(*var)?)
                }
                _ => {
                    return err(
                        ty.span(),
                        "`signature(..)` writes the type of a single `Value<S>` result",
                    );
                }
            },
            _ => {
                return err(
                    ty.span(),
                    "`signature(..)` writes an `Attr<TypeOf<S>>` attribute, a `Value<S>` operand, or a `Value<S>` result first",
                );
            }
        };
        if !regions.is_empty() {
            if self.entry_args {
                return err(
                    span,
                    "a format writes the entry arguments of at most one region",
                );
            }
            self.entry_args = true;
        }
        let mut listed = Vec::new();
        for region in regions {
            let Some(Entity::Region(i)) = self.lookup(&name(region)) else {
                return err(
                    region.span(),
                    "`signature(..)` lists regions after its attribute",
                );
            };
            if listed.contains(&i) {
                return err(region.span(), "`signature(..)` lists a region twice");
            }
            listed.push(i);
        }
        // The signature's results are the operation's result types, unless
        // the signature is that result's own type.
        let results = !matches!(source, SignatureSource::Result) && self.result_name().is_some();
        if results {
            self.write(Entity::Results, ty.span())?;
        }
        Ok(Element::Signature {
            source,
            regions: listed,
            codec,
            results,
        })
    }

    /// An optional group: a keyword, then literals and one entity, its
    /// anchor. The group is written exactly when its anchor is present.
    fn group(
        &self,
        elements: Vec<(Element, Span, bool)>,
        span: Span,
    ) -> Result<Element, FormatError> {
        if !matches!(elements.first(), Some((Element::Literal(text), ..)) if opens_group(text)) {
            return err(
                span,
                "an optional group begins with a keyword or punctuation that no value begins with",
            );
        }
        let mut entities = elements
            .iter()
            .filter(|e| !matches!(e.0, Element::Literal(_)));
        let (Some((anchor, anchor_span, marked)), None) = (entities.next(), entities.next()) else {
            return err(
                span,
                "an optional group holds literals and exactly one entity, its anchor",
            );
        };
        if !marked {
            return err(
                *anchor_span,
                "mark the group's entity as its anchor with `^`",
            );
        }
        let anchor = match *anchor {
            Element::Attribute(i) if self.op.attrs[i].optional => {
                let attr = &self.op.attrs[i];
                match &attr.kind {
                    AttrKind::Path(path) if !attr.list && path.is_ident("bool") => {
                        // An absent flag reads as `false`.
                        if attr
                            .default
                            .as_ref()
                            .is_some_and(|value| value.to_string() != "false")
                        {
                            return err(
                                *anchor_span,
                                "a flag stands for `true` and its absence for `false`; its only default is `#[default(false)]`",
                            );
                        }
                        Anchor::Flag(i)
                    }
                    _ => Anchor::Attribute(i),
                }
            }
            Element::Operand(i) if self.op.operands[i].variadic => Anchor::Operand(i),
            Element::ResultTypes => Anchor::Results,
            _ => {
                return err(
                    *anchor_span,
                    "an anchor is an optional attribute or a variadic operand or result",
                );
            }
        };
        // A flag stands for the group and writes no value.
        let is_flag = matches!(anchor, Anchor::Flag(_));
        let elements = elements
            .into_iter()
            .filter(|(element, ..)| !(is_flag && matches!(element, Element::Attribute(_))))
            .map(|(element, span, _)| (element, span))
            .collect();
        Ok(Element::Optional { anchor, elements })
    }

    /// Check the elements of one sequence, the format or a group, where
    /// `last` tells whether the sequence ends the format.
    fn check_sequence(&self, elements: &[(Element, Span)], last: bool) -> Result<(), FormatError> {
        for (position, (element, span)) in elements.iter().enumerate() {
            let next = elements.get(position + 1).map(|(next, _)| next);
            let next_text = match next {
                Some(Element::Literal(text)) => Some(text.as_str()),
                _ => None,
            };
            match *element {
                // A list reads items while it sees `,`, so nothing after it
                // may begin with `,` or an operand.
                Element::Operand(i) if self.op.operands[i].variadic => {
                    let opens_with_comma = match next {
                        Some(Element::Literal(text)) => text.starts_with(','),
                        Some(Element::Optional { elements, .. }) => matches!(
                            elements.first(),
                            Some((Element::Literal(text), _)) if text.starts_with(',')
                        ),
                        _ => false,
                    };
                    if opens_with_comma || matches!(next, Some(Element::Operand(_))) {
                        return err(
                            *span,
                            "a variadic operand list is followed by neither an operand nor a literal beginning with `,`",
                        );
                    }
                }
                // A region also begins with `{`.
                Element::AttrDict { bare: true } => {
                    let required = elements[position + 1..]
                        .iter()
                        .find(|(element, _)| !matches!(element, Element::Optional { .. }));
                    if required.is_some_and(|(element, _)| matches!(element, Element::Region(_))) {
                        return err(*span, "`attr_dict_bare` is not followed by a region");
                    }
                }
                Element::Successor(i) if self.successors[i].1 => {
                    if !matches!(next_text, Some(")" | "]")) {
                        return err(
                            *span,
                            "a variadic list is closed by a literal `\")\"` or `\"]\"` right after it",
                        );
                    }
                }
                // A list of types ends at a literal or at the end of the
                // format, so nothing after it reads as one more type.
                Element::ResultTypes
                    if !(last && next.is_none())
                        && !next_text.is_some_and(|text| !text.starts_with(',')) =>
                {
                    return err(
                        *span,
                        "result types that may be absent end the format or come before a literal other than `,`, as `(\":\" types(..)^)?` or `(\"->\" \"(\" types(..)^ \")\")?`",
                    );
                }
                // Optional groups may be omitted, so the first element after
                // them is what the region list could run into.
                Element::Region(i) if self.regions[i].1 || self.regions[i].2 => {
                    let required = elements[position + 1..]
                        .iter()
                        .find(|(element, _)| !matches!(element, Element::Optional { .. }));
                    if required.is_some_and(|(element, _)| {
                        !matches!(element, Element::Literal(text) if !text.starts_with('{'))
                    }) {
                        return err(
                            *span,
                            "an optional or variadic region ends the format or comes before a literal other than `{`, past any optional groups",
                        );
                    }
                }
                Element::Optional { ref elements, .. } => {
                    self.check_sequence(elements, last && next.is_none())?;
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// Whether a literal is a keyword, read as a whole identifier.
fn is_keyword(text: &str) -> bool {
    text.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
}

/// Whether a literal can begin an optional group: the parser tries it where
/// the group may be absent, so no value, `attr_dict`, or next line may begin
/// with it.
fn opens_group(text: &str) -> bool {
    if is_keyword(text) {
        !["true", "false", "unit", "loc", "b"].contains(&text)
    } else {
        !text.is_empty()
            && text != "-"
            && !text.starts_with(['@', '{', '[', '"', '!', '%', '^', '}'])
            && !text.starts_with(|c: char| c.is_ascii_digit())
    }
}

/// Whether the parser could read one literal where it expects the other.
fn overlaps(a: &str, b: &str) -> bool {
    a == b || (!is_keyword(a) && !is_keyword(b) && (a.starts_with(b) || b.starts_with(a)))
}

fn check(
    crate_path: &TokenStream,
    op: &OperationDef,
    attr_span: Span,
    tokens: &TokenStream,
) -> Result<TokenStream, FormatError> {
    let mut format = Format::new(op);
    let mut elements: Vec<(Element, Span)> = format
        .elements(tokens.clone(), false)?
        .into_iter()
        .map(|(element, span, _)| (element, span))
        .collect();

    let has_dict = format.written.contains(&Entity::AttrDict);
    let required = (0..op.operands.len())
        .map(Entity::Operand)
        .chain((0..format.regions.len()).map(Entity::Region))
        .chain((0..format.successors.len()).map(Entity::Successor))
        // The parser takes fixed result types from the schema.
        .chain(
            format
                .result_name()
                .filter(|_| !crate::codegen::results_fixed(op))
                .map(|_| Entity::Results),
        )
        .chain(
            (0..op.attrs.len())
                .filter(|_| !has_dict)
                .map(Entity::Attribute),
        );
    for entity in required {
        if !format.written.contains(&entity) {
            let hint = if matches!(entity, Entity::Attribute(_)) {
                "; write it or add `attr_dict`"
            } else {
                ""
            };
            return err(
                attr_span,
                format!(
                    "the format does not write {}{hint}",
                    format.describe(entity)
                ),
            );
        }
    }

    if elements.is_empty() {
        return err(attr_span, "a format writes at least one element");
    }

    for (element, span) in &elements {
        if let Element::ResultTypes = element {
            return err(
                *span,
                "the operation may have no results; write their types as the anchor of an optional group, such as `(\":\" types(results)^)?`",
            );
        }
    }
    // An optional attribute outside a group is a keyword that the parser
    // tells from its absence by the identifier it begins with, so the next
    // element begins with none.
    let mut keyword_kinds = Vec::new();
    for position in 0..elements.len() {
        let (Element::Attribute(i), span) = elements[position] else {
            continue;
        };
        let attr = &op.attrs[i];
        if !attr.optional {
            continue;
        }
        let begins_without_word = match elements.get(position + 1) {
            Some((Element::Symbol(_), _)) => true,
            Some((Element::Literal(text), _)) => !is_keyword(text),
            _ => false,
        };
        let AttrKind::Path(kind) = &attr.kind else {
            return err(span, OPTIONAL_ATTRIBUTE_OUTSIDE_GROUP);
        };
        if attr.list || !begins_without_word {
            return err(span, OPTIONAL_ATTRIBUTE_OUTSIDE_GROUP);
        }
        // An absent group before it would leave its opener and the
        // attribute's word to be told apart.
        let follows_keyword_group = elements[..position]
            .iter()
            .rev()
            .map_while(|(element, _)| match element {
                Element::Optional { elements, .. } => elements.first(),
                _ => None,
            })
            .any(|(opener, _)| matches!(opener, Element::Literal(text) if is_keyword(text)));
        if follows_keyword_group {
            return err(
                span,
                "an optional attribute outside a group does not follow an optional group that a keyword opens",
            );
        }
        keyword_kinds.push(quote_spanned!(span=> const _: fn() = || {
            fn keyword_kind<K: #crate_path::attr_kind::KeywordKind>() {}
            keyword_kind::<#kind>();
        };));
        elements[position].0 = Element::OptionalKeyword(i);
    }
    format.check_sequence(&elements, true)?;

    // A group is recognized by its first literal, so no other literal may
    // read the same way.
    let mut literals = Vec::new();
    visit_literals(&elements, &mut literals);
    for (element, span) in &elements {
        if let Element::Optional {
            elements: inner, ..
        } = element
            && let Element::Literal(opener) = &inner[0].0
            && literals
                .iter()
                .filter(|text| overlaps(text, opener))
                .count()
                > 1
        {
            return err(
                *span,
                "an optional group's first literal reads like no other literal in the format",
            );
        }
    }

    let fmt = quote!(#crate_path::asm_format::declarative);
    let elements = gen_elements(crate_path, &fmt, &elements);
    Ok(quote!({
        #(#keyword_kinds)*
        Some(#crate_path::asm_format::OpAsmFormatDef::Declarative(
            &#fmt::OpFormat { elements: &[#(#elements),*] }
        ))
    }))
}

const OPTIONAL_ATTRIBUTE_OUTSIDE_GROUP: &str = "an optional attribute is written as the anchor of an optional group `(\"keyword\" .. attr^ ..)?`, or, when its kind writes a keyword, before `symbol(..)` or punctuation";

fn visit_literals<'e>(elements: &'e [(Element, Span)], literals: &mut Vec<&'e String>) {
    for (element, _) in elements {
        match element {
            Element::Literal(text) => literals.push(text),
            Element::Optional { elements, .. } => visit_literals(elements, literals),
            _ => {}
        }
    }
}

fn gen_elements(
    crate_path: &TokenStream,
    fmt: &TokenStream,
    elements: &[(Element, Span)],
) -> Vec<TokenStream> {
    elements
        .iter()
        .map(|(element, _)| match element {
            Element::Literal(text) => quote!(#fmt::FormatElement::Literal(#text)),
            Element::Operand(i) => quote!(#fmt::FormatElement::Operand(#i)),
            Element::Attribute(i) => quote!(#fmt::FormatElement::Attribute(#i)),
            Element::OptionalKeyword(i) => quote!(#fmt::FormatElement::OptionalKeyword(#i)),
            Element::Symbol(i) => quote!(#fmt::FormatElement::Symbol(#i)),
            Element::ResultType => quote!(#fmt::FormatElement::ResultType(0)),
            Element::ResultTypes => quote!(#fmt::FormatElement::ResultTypes),
            Element::OperandType(i) => quote!(#fmt::FormatElement::OperandType(#i)),
            Element::RegionArgs(i) => quote!(#fmt::FormatElement::RegionArgs(#i)),
            Element::FunctionalType(i) => quote!(#fmt::FormatElement::FunctionalType(#i)),
            Element::AttrDict { bare } => quote!(#fmt::FormatElement::AttrDict { bare: #bare }),
            Element::Region(i) => quote!(#fmt::FormatElement::Region(#i)),
            Element::Successor(i) => quote!(#fmt::FormatElement::Successor(#i)),
            Element::Signature {
                source,
                regions,
                codec,
                results,
            } => {
                let source = match *source {
                    SignatureSource::Attribute(i) => quote!(#fmt::SignatureSource::Attribute(#i)),
                    SignatureSource::Operand(i) => quote!(#fmt::SignatureSource::Operand(#i)),
                    SignatureSource::Result => quote!(#fmt::SignatureSource::Result),
                };
                quote!(#fmt::FormatElement::Signature {
                source: #source,
                regions: &[#(#regions),*],
                codec: #crate_path::asm_format::SignatureCodecHooks::of::<#codec>(),
                results: #results,
            })
            }
            Element::Custom {
                directive,
                entities,
            } => {
                let entities = entities.iter().map(|entity| match *entity {
                    Entity::Operand(i) => quote!(#fmt::CustomSlot::Operand(#i)),
                    Entity::Attribute(i) => quote!(#fmt::CustomSlot::Attribute(#i)),
                    Entity::Successor(i) => quote!(#fmt::CustomSlot::Successor(#i)),
                    Entity::Region(i) => quote!(#fmt::CustomSlot::Region(#i)),
                    _ => unreachable!("`custom` writes operands, attributes, successors, and regions"),
                });
                quote!(#fmt::FormatElement::Custom {
                    hooks: #crate_path::asm_format::OpAsmDirectiveHooks::of::<#directive>(),
                    entities: &[#(#entities),*],
                })
            }
            Element::Optional { anchor, elements } => {
                let anchor = match *anchor {
                    Anchor::Attribute(i) => quote!(#fmt::FormatAnchor::Attribute(#i)),
                    Anchor::Flag(i) => quote!(#fmt::FormatAnchor::Flag(#i)),
                    Anchor::Operand(i) => quote!(#fmt::FormatAnchor::Operand(#i)),
                    Anchor::Results => quote!(#fmt::FormatAnchor::Results),
                };
                let elements = gen_elements(crate_path, fmt, elements);
                quote!(#fmt::FormatElement::Optional { anchor: #anchor, elements: &[#(#elements),*] })
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use quote::quote;

    use super::*;
    use crate::parse::{DialectItem, parse_input};

    /// Check the format of the one operation `item` declares.
    fn check_op(item: TokenStream) -> Result<TokenStream, String> {
        let module = parse_input(quote!(), item).expect("the declaration parses");
        let Some(DialectItem::Operation(op)) = module.items.first() else {
            panic!("expected an operation");
        };
        let tokens = op.format.as_ref().expect("a format");
        check(&quote!(::trunk_ir), op, Span::call_site(), tokens).map_err(|error| error.message)
    }

    #[test]
    fn accepted_formats_emit_their_tables() {
        for item in [
            quote!(
                mod t {
                    #[asm_format(symbol(sym_name) "kind" ("on" on^)? attr_dict region(body))]
                    fn op(sym_name: Attr<String>, on: Option<Attr<bool>>) {
                        #[region(body?)]
                        {}
                    }
                }
            ),
            quote!(
                mod t {
                    #[asm_format("to" "[" successors(dests) "]" "(" args ")" regions(bodies) (":" types(results)^)?)]
                    fn op(args: Variadic<_>) -> Variadic<_> {
                        #[successors(dests)]
                        {}
                        #[regions(bodies)]
                        {}
                    }
                }
            ),
            quote!(
                mod t {
                    #[asm_format("tag" tag "on" successor(dest) region(body) ("->" type(result)^)?)]
                    fn op(tag: Attr<SymbolRef>) -> Option<Value<_>> {
                        #[region(body)]
                        {}
                        #[successor(dest)]
                        {}
                    }
                }
            ),
            quote!(
                mod t {
                    #[asm_format(symbol(callee))]
                    fn op(callee: Attr<String>) {}
                }
            ),
            quote!(
                mod t {
                    #[asm_format(symbol(sym_name) signature(r#type, body) attr_dict region(body))]
                    fn op<S: FuncSig>(sym_name: Attr<String>, r#type: Attr<TypeOf<S>>) {
                        #[region(body?)]
                        {}
                    }
                }
            ),
        ] {
            let tokens = check_op(item).expect("the format is accepted").to_string();
            assert!(tokens.contains("OpFormat"), "{tokens}");
        }
    }

    #[test]
    fn broken_rules_are_reported() {
        let cases = [
            (
                quote!(
                    fn op() {}
                ),
                quote!("x" "a b"),
                "one token",
            ),
            (
                quote!(
                    fn op() {}
                ),
                quote!("x" "a.b"),
                "identifier or punctuation",
            ),
            (
                quote!(
                    fn op() {}
                ),
                quote!("x" 'c'),
                "plain string literal",
            ),
            (
                quote!(
                    fn op() {}
                ),
                quote!("x"("y")),
                "optional group `( .. )?`",
            ),
            (
                quote!(
                    fn op() {}
                ),
                quote!("x" ;),
                "punctuation",
            ),
            (
                quote!(
                    fn op(a: Option<Attr<bool>>) {}
                ),
                quote!("x" ("y" ("z" a^)?)?),
                "do not nest",
            ),
            (
                quote!(
                    fn op(a: Value<_>) {}
                ),
                quote!("x" a^),
                "anchor of an optional group",
            ),
            (
                quote!(
                    fn op(a: Value<_>) {}
                ),
                quote!("x" a a),
                "twice",
            ),
            (
                quote!(
                    fn op() -> Value<_> {}
                ),
                quote!("x" result),
                "`type(..)`",
            ),
            (
                quote!(
                    fn op() {
                        #[region(r)]
                        {}
                    }
                ),
                quote!("x" r),
                "`region(..)`",
            ),
            (
                quote!(
                    fn op() {
                        #[successor(s)]
                        {}
                    }
                ),
                quote!("x" s),
                "`successor(..)`",
            ),
            (
                quote!(
                    fn op() {}
                ),
                quote!("x" missing),
                "declares no `missing`",
            ),
            (
                quote!(
                    fn op() {}
                ),
                quote!("x" attr_dict(keyword)),
                "takes no arguments",
            ),
            (
                quote!(
                    fn op() {}
                ),
                quote!("x" type(a, b)),
                "takes one name",
            ),
            (
                quote!(
                    fn op(a: Attr<u32>) {}
                ),
                quote!("x" symbol(a)),
                "`Attr<String>`",
            ),
            (
                quote!(
                    fn op() -> Variadic<_> {}
                ),
                quote!("x" (":" type(results)^)?),
                "write `types",
            ),
            (
                quote!(
                    fn op() -> Value<_> {}
                ),
                quote!("x" ":" types(result)),
                "write `type",
            ),
            (
                quote!(
                    fn op() {
                        #[region(r)]
                        {}
                    }
                ),
                quote!("x" regions(r)),
                "write `region(..)`",
            ),
            (
                quote!(
                    fn op() {
                        #[successor(s)]
                        {}
                    }
                ),
                quote!("x" successors(s)),
                "write `successor(..)`",
            ),
            (
                quote!(
                    fn op(a: Value<_>) {}
                ),
                quote!("x" region(a)),
                "cannot write `a`",
            ),
            (
                quote!(
                    fn op() {}
                ),
                quote!("x" unknown(a)),
                "unknown format directive",
            ),
            (
                quote!(
                    fn op() -> Value<_> {}
                ),
                quote!("x" custom(D(result)) ":" type(result)),
                "writes operands, attributes, successors, and regions",
            ),
            (
                quote!(
                    fn op(a: Value<_>) {}
                ),
                quote!("x" custom(D(a)) a),
                "writes operand `a` twice",
            ),
            (
                quote!(
                    fn op(a: Value<_>) {}
                ),
                quote!("x" custom(D)),
                "names the entities",
            ),
            (
                quote!(
                    fn op(a: Option<Attr<bool>>) {}
                ),
                quote!("x" (a^)?),
                "begins with a keyword or punctuation",
            ),
            (
                quote!(
                    fn op(a: Option<Attr<bool>>) {}
                ),
                quote!("x" ("[" a^)?),
                "begins with a keyword or punctuation",
            ),
            (
                quote!(
                    fn op(a: Option<Attr<K>>) {}
                ),
                quote!("x" a "y"),
                "before `symbol(..)` or punctuation",
            ),
            (
                quote!(
                    fn op(a: Option<Attr<[K]>>) {}
                ),
                quote!("x" a "("),
                "before `symbol(..)` or punctuation",
            ),
            (
                quote!(
                    fn op(a: Option<Attr<_>>) {}
                ),
                quote!("x" a "("),
                "before `symbol(..)` or punctuation",
            ),
            (
                quote!(
                    fn op(a: Option<Attr<K>>, b: Option<Attr<bool>>) {}
                ),
                quote!("x" ("on" b^)? a "("),
                "does not follow an optional group that a keyword opens",
            ),
            (
                quote!(
                    fn op(a: Option<Attr<bool>>) {}
                ),
                quote!("x" ("true" a^)?),
                "begins with a keyword or punctuation",
            ),
            (
                quote!(
                    fn op() {}
                ),
                quote!("x"()?),
                "begins with a keyword or punctuation",
            ),
            (
                quote!(
                    fn op(a: Option<Attr<u32>>, b: Option<Attr<u32>>) {}
                ),
                quote!("x" ("y" a^ b^)?),
                "exactly one entity",
            ),
            (
                quote!(
                    fn op(a: Option<Attr<bool>>) {}
                ),
                quote!("x" ("y" a)?),
                "mark the group's entity",
            ),
            (
                quote!(
                    fn op(a: Attr<String>) {}
                ),
                quote!("x" ("y" a^)?),
                "an anchor is",
            ),
            (
                quote!(
                    fn op() {
                        #[region(r?)]
                        {}
                    }
                ),
                quote!("x" ("y" region(r)^)?),
                "an anchor is",
            ),
            (
                quote!(
                    fn op(a: Value<_>) {}
                ),
                quote!("x"),
                "does not write operand `a`",
            ),
            (
                quote!(
                    fn op(a: Attr<u32>) {}
                ),
                quote!("x"),
                "add `attr_dict`",
            ),
            (
                quote!(
                    fn op() -> Variadic<_> {}
                ),
                quote!("x" ":" types(results)),
                "may have no results",
            ),
            (
                quote!(
                    fn op() -> Variadic<_> {}
                ),
                quote!("x" (":" types(results)^)? "y"),
                "end the format or come before a literal",
            ),
            (
                quote!(
                    fn op(a: Option<Attr<u32>>) {}
                ),
                quote!("x" a),
                "anchor of an optional group `(",
            ),
            (
                quote!(
                    fn op(r: Option<Attr<u32>>) {
                        #[region(body)]
                        {}
                    }
                ),
                quote!("x" attr_dict_bare region(body)),
                "is not followed by a region",
            ),
            (
                quote!(
                    fn op(a: Value<_>, b: Variadic<_>) {}
                ),
                quote!("x" "(" b "," a ")"),
                "followed by neither an operand",
            ),
            (
                quote!(
                    fn op() {
                        #[region(r?)]
                        {}
                    }
                ),
                quote!("x" region(r) attr_dict),
                "optional or variadic region",
            ),
            (
                quote!(
                    fn op(a: Option<Attr<bool>>, b: Option<Attr<bool>>) {}
                ),
                quote!("x" ("f" a^)? attr_dict ("f" b^)?),
                "reads like no other literal",
            ),
            (
                quote!(
                    fn op(a: Option<Attr<u32>>) {}
                ),
                quote!("x" ("-" a^)?),
                "begins with a keyword or punctuation",
            ),
            (
                quote!(
                    fn op(a: Option<Attr<u32>>) {}
                ),
                quote!("x" ("->" a^)? "-"),
                "reads like no other literal",
            ),
            (
                quote!(
                    fn op() {}
                ),
                quote!("run" "" "."),
                "is not empty",
            ),
            (
                quote!(
                    fn op() {}
                ),
                quote!(),
                "at least one element",
            ),
            (
                quote!(
                    fn op() {
                        #[region(extra?)]
                        {}
                    }
                ),
                quote!("run" region(extra) "{" "}"),
                "optional or variadic region",
            ),
            (
                quote!(
                    fn op(on: Option<Attr<bool>>) {
                        #[region(body)]
                        {}
                        #[region(extra?)]
                        {}
                    }
                ),
                quote!("run" region(extra) ("on" on^)? region(body)),
                "past any optional groups",
            ),
            (
                quote!(
                    fn op() {}
                ),
                quote!("run" attr_dict "attributes"),
                "reserved for `attr_dict`",
            ),
            (
                quote!(
                    fn op(on: Option<Attr<bool>>, payload: Attr<_>) {}
                ),
                quote!("run" ("b" on^)? payload),
                "begins with a keyword or punctuation",
            ),
            (
                quote!(
                    fn op(sym_name: Attr<String>, t: Attr<Type>) {}
                ),
                quote!(symbol(sym_name) signature(t)),
                "`Attr<TypeOf<S>>`",
            ),
            (
                quote!(
                    fn op<S: FuncSig>(sym_name: Attr<String>, t: Attr<TypeOf<S>>) {}
                ),
                quote!(symbol(sym_name) signature(t, sym_name)),
                "lists regions",
            ),
            (
                quote!(
                    fn op<S: FuncSig>(sym_name: Attr<String>, t: Attr<TypeOf<S>>) {}
                ),
                quote!(symbol(sym_name) signature(t) t),
                "writes attribute `t` twice",
            ),
            (
                quote!(
                    fn op<S: FuncSig, T: FuncSig>(
                        sym_name: Attr<String>,
                        t: Attr<TypeOf<S>>,
                        u: Attr<TypeOf<T>>,
                    ) {
                    }
                ),
                quote!(symbol(sym_name) signature(t) signature(u)),
                "at most one `signature(..)`",
            ),
        ];
        let failures: Vec<String> = cases
            .into_iter()
            .filter_map(|(op, format, expected)| {
                let item = quote!(mod t { #[asm_format(#format)] #op });
                match check_op(item) {
                    Err(message) if message.contains(expected) => None,
                    Err(message) => Some(format!("{format}: `{message}` lacks `{expected}`")),
                    Ok(_) => Some(format!("{format}: accepted, expected `{expected}`")),
                }
            })
            .collect();
        assert!(failures.is_empty(), "{failures:#?}");
    }
}
