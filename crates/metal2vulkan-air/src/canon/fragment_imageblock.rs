//! A fragment function's explicit imageblock (`[[imageblock_data]]`) as color words.
//!
//! Metal keeps an explicit imageblock as raw bytes per pixel, which a fragment function reads as
//! its argument and writes as its returned struct, in rasterization order. A Vulkan device has no
//! such memory, so the bytes are held in [`COLORS`] color attachments of four 32-bit words each,
//! `[[color(FIRST_COLOR)]]` up (`RGBA32Uint`), which the pipeline and the pass carry for the
//! purpose: the argument becomes the struct built from a framebuffer fetch of those attachments,
//! and the returned struct becomes writes of their words. Each scalar of the struct lies at its
//! Metal offset, so functions that declare the imageblock through different views of one layout
//! read the same bytes. A member the returned struct leaves `undef` is stored as zero (Metal
//! leaves its value undefined), and so is a color output beside the imageblock that the returned
//! constant leaves `undef`.
//!
//! A function this cannot express is left as it was, and lowering refuses its imageblock
//! (`Imageblocks: FragmentData`): a struct past [`BYTES`] bytes, a scalar other than a 16- or
//! 32-bit float or an integer of 8, 16 or 32 bits, a scalar that crosses a word, a color
//! attachment of its own at [`FIRST_COLOR`] or past it, or a returned value that does not hold
//! the imageblock as one of its members.

use std::collections::HashMap;

use crate::abi::{
    AbiInt, ArgTypeInfo, EntryPoint, ImageblockArg, ImageblockKind, OutputBinding, OutputRole,
    ParamBinding, ParamRole, Stage,
};
use crate::budget::Meter;
use crate::error::{DiagName, Error};
use crate::ir::{
    ArgIdx, BinOp, Block, BlockId, Body, CastOp, Const, Constant, FuncId, Idx, Inst, InstId,
    InstKind, ModuleParts, Type, TypeId, TypeLayouts, Value,
};

use super::rewrite::{append_params, invariant};

/// The first color attachment that holds imageblock words.
pub const FIRST_COLOR: u32 = 6;
/// The color attachments that hold imageblock words.
pub const COLORS: u32 = 2;
/// The bytes of imageblock a pixel holds: [`COLORS`] attachments of 16 bytes.
pub const BYTES: u64 = COLORS as u64 * 16;

/// One scalar of the imageblock struct.
struct Leaf {
    /// The `extractvalue` indices of the member that holds it.
    path: Vec<u32>,
    /// Its lane, where that member is a vector: the lane and the vector's type.
    lane: Option<(u32, TypeId)>,
    ty: TypeId,
    bits: u32,
    float: bool,
    offset: u64,
}

/// The scalars of `ty` at `offset`; `false` where one cannot be held.
fn leaves(
    parts: &ModuleParts,
    layouts: &TypeLayouts,
    ty: TypeId,
    path: &mut Vec<u32>,
    offset: u64,
    out: &mut Vec<Leaf>,
) -> bool {
    let scalar = |ty: TypeId| match parts.types.get(ty) {
        Some(Type::Int(b @ (8 | 16 | 32))) => Some((u32::from(*b), false)),
        Some(Type::Half) => Some((16, true)),
        Some(Type::Float) => Some((32, true)),
        _ => None,
    };
    if out.len() > BYTES as usize || path.len() > 8 {
        return false;
    }
    match parts.types.get(ty) {
        Some(Type::Struct { fields, .. }) => {
            let Some(offsets) = layouts.field_offsets(ty) else {
                return false;
            };
            fields.iter().zip(offsets).enumerate().all(|(i, (&f, &at))| {
                path.push(i as u32);
                let held = leaves(parts, layouts, f, path, offset.saturating_add(at), out);
                path.pop();
                held
            })
        }
        Some(&Type::Array { elem, len }) => {
            let Some(stride) = layouts.alloc_size(elem) else {
                return false;
            };
            len <= BYTES
                && (0..len).all(|i| {
                    path.push(i as u32);
                    let at = offset.saturating_add(i.saturating_mul(stride));
                    let held = leaves(parts, layouts, elem, path, at, out);
                    path.pop();
                    held
                })
        }
        Some(&Type::Vector { elem, len }) => {
            let Some((bits, float)) = scalar(elem) else {
                return false;
            };
            u64::from(len) <= BYTES
                && (0..len).all(|lane| {
                    push_leaf(
                        out,
                        Leaf {
                            path: path.clone(),
                            lane: Some((lane, ty)),
                            ty: elem,
                            bits,
                            float,
                            offset: offset + u64::from(lane * bits / 8),
                        },
                    )
                })
        }
        _ => scalar(ty).is_some_and(|(bits, float)| {
            push_leaf(
                out,
                Leaf {
                    path: path.clone(),
                    lane: None,
                    ty,
                    bits,
                    float,
                    offset,
                },
            )
        }),
    }
}

/// Keep `leaf` where it lies within one word of the imageblock.
fn push_leaf(out: &mut Vec<Leaf>, leaf: Leaf) -> bool {
    let bytes = u64::from(leaf.bits / 8);
    let held = leaf.offset % 4 + bytes <= 4 && leaf.offset.saturating_add(bytes) <= BYTES;
    out.push(leaf);
    held
}

/// The instructions being added, each named until the body is rebuilt by an id past the old
/// body's.
struct Added {
    first: usize,
    insts: Vec<Inst>,
}

impl Added {
    fn push(&mut self, ty: TypeId, kind: InstKind) -> Value {
        let id = InstId::new((self.first + self.insts.len()) as u32);
        self.insts.push(Inst { ty, kind });
        Value::Inst(id)
    }
}

fn constant(
    parts: &mut ModuleParts,
    ty: TypeId,
    value: Const,
    m: &mut Meter,
) -> Result<Value, Error> {
    Ok(Value::Const(parts.consts.intern(Constant { ty, value }, m)?))
}

/// The types the rewrite names.
struct Types {
    i32: TypeId,
    words: TypeId,
}

/// The value of `leaf` in the aggregate `value`: what an `insertvalue` or `insertelement` chain
/// or a constant states for it, `None` where that is `undef`; else read from the value.
fn resolve(
    body: &Body,
    parts: &mut ModuleParts,
    types: &Types,
    added: &mut Added,
    mut value: Value,
    leaf: &Leaf,
    m: &mut Meter,
) -> Result<Option<Value>, Error> {
    let mut path: &[u32] = &leaf.path;
    // The aggregate levels.
    let mut steps = body.insts.len() + 1;
    while !path.is_empty() {
        steps = steps.saturating_sub(1);
        match value {
            Value::Inst(i) if steps > 0 => match body.insts.get(i).map(|n| &n.kind) {
                Some(InstKind::InsertValue { agg, val, indices }) => {
                    if path.starts_with(indices) {
                        path = &path[indices.len()..];
                        value = *val;
                    } else if indices.starts_with(path) {
                        break;
                    } else {
                        value = *agg;
                    }
                }
                _ => break,
            },
            Value::Const(c) => match parts.consts.get(c).map(|k| &k.value) {
                Some(Const::Aggregate(elems)) => {
                    let Some(&next) = elems.get(path[0] as usize) else {
                        return Err(invariant("an imageblock constant past its members"));
                    };
                    value = Value::Const(next);
                    path = &path[1..];
                }
                Some(Const::Undef | Const::Poison) => return Ok(None),
                Some(Const::Null) => return Ok(Some(constant(parts, leaf.ty, Const::Null, m)?)),
                _ => return Err(invariant("an imageblock constant of another form")),
            },
            _ => break,
        }
    }
    if !path.is_empty() {
        let member = leaf.lane.map_or(leaf.ty, |(_, v)| v);
        value = added.push(
            member,
            InstKind::ExtractValue {
                agg: value,
                indices: path.into(),
            },
        );
    }
    let Some((lane, _)) = leaf.lane else {
        return Ok(match value {
            Value::Const(c)
                if matches!(
                    parts.consts.get(c).map(|k| &k.value),
                    Some(Const::Undef | Const::Poison)
                ) =>
            {
                None
            }
            v => Some(v),
        });
    };
    // The vector's lane.
    let mut steps = body.insts.len() + 1;
    loop {
        steps = steps.saturating_sub(1);
        match value {
            Value::Inst(i) if steps > 0 => match body.insts.get(i).map(|n| &n.kind) {
                Some(&InstKind::InsertElement { vec, elt, idx }) => {
                    let at = match idx {
                        Value::Const(c) => match parts.consts.get(c).map(|k| &k.value) {
                            Some(&Const::Int(n)) => Some(n),
                            Some(Const::Null) => Some(0),
                            _ => None,
                        },
                        _ => None,
                    };
                    match at {
                        Some(n) if n == u64::from(lane) => {
                            value = elt;
                            return Ok(match value {
                                Value::Const(c)
                                    if matches!(
                                        parts.consts.get(c).map(|k| &k.value),
                                        Some(Const::Undef | Const::Poison)
                                    ) =>
                                {
                                    None
                                }
                                v => Some(v),
                            });
                        }
                        Some(_) => value = vec,
                        None => break,
                    }
                }
                _ => break,
            },
            Value::Const(c) => match parts.consts.get(c).map(|k| &k.value) {
                Some(Const::Aggregate(elems)) => {
                    let Some(&elem) = elems.get(lane as usize) else {
                        return Err(invariant("an imageblock vector constant past its lanes"));
                    };
                    return Ok(match parts.consts.get(elem).map(|k| &k.value) {
                        Some(Const::Undef | Const::Poison) => None,
                        _ => Some(Value::Const(elem)),
                    });
                }
                Some(Const::Undef | Const::Poison) => return Ok(None),
                Some(Const::Null) => return Ok(Some(constant(parts, leaf.ty, Const::Null, m)?)),
                _ => return Err(invariant("an imageblock vector constant of another form")),
            },
            _ => break,
        }
    }
    let idx = constant(parts, types.i32, Const::Int(u64::from(lane)), m)?;
    Ok(Some(added.push(
        leaf.ty,
        InstKind::ExtractElement { vec: value, idx },
    )))
}

fn binary(added: &mut Added, ty: TypeId, op: BinOp, a: Value, b: Value) -> Value {
    added.push(
        ty,
        InstKind::BinOp {
            op,
            flags: Default::default(),
            fmf: Default::default(),
            a,
            b,
        },
    )
}

/// The struct of type `ty` read from the color words `words`.
fn unpack(
    parts: &mut ModuleParts,
    types: &Types,
    added: &mut Added,
    words: &[Value],
    ty: TypeId,
    scalars: &[Leaf],
    m: &mut Meter,
) -> Result<Value, Error> {
    let mut agg = constant(parts, ty, Const::Undef, m)?;
    let mut vector: Option<Value> = None;
    for (at, leaf) in scalars.iter().enumerate() {
        m.tick(1)?;
        let word = leaf.offset / 4;
        let Some(&color) = words.get((word / 4) as usize) else {
            return Err(invariant("an imageblock scalar past its words"));
        };
        let idx = constant(parts, types.i32, Const::Int(word % 4), m)?;
        let mut v = added.push(types.i32, InstKind::ExtractElement { vec: color, idx });
        let shift = leaf.offset % 4 * 8;
        if shift != 0 {
            let by = constant(parts, types.i32, Const::Int(shift), m)?;
            v = binary(added, types.i32, BinOp::LShr, v, by);
        }
        if leaf.bits < 32 {
            let narrow = parts.types.intern(Type::Int(leaf.bits as u8), m)?;
            v = added.push(narrow, InstKind::Cast { op: CastOp::Trunc, v });
        }
        if leaf.float {
            v = added.push(leaf.ty, InstKind::Cast { op: CastOp::Bitcast, v });
        }
        if let Some((lane, vty)) = leaf.lane {
            let base = match vector {
                Some(x) => x,
                None => constant(parts, vty, Const::Undef, m)?,
            };
            let idx = constant(parts, types.i32, Const::Int(u64::from(lane)), m)?;
            let next = added.push(vty, InstKind::InsertElement { vec: base, elt: v, idx });
            if scalars.get(at + 1).is_some_and(|n| n.path == leaf.path) {
                vector = Some(next);
                continue;
            }
            vector = None;
            v = next;
        }
        agg = added.push(
            ty,
            InstKind::InsertValue {
                agg,
                val: v,
                indices: leaf.path.clone().into(),
            },
        );
    }
    Ok(agg)
}

/// The color words that hold the imageblock struct `value`.
fn pack(
    body: &Body,
    parts: &mut ModuleParts,
    types: &Types,
    added: &mut Added,
    value: Value,
    scalars: &[Leaf],
    m: &mut Meter,
) -> Result<Vec<Value>, Error> {
    let mut words: [Option<Value>; BYTES as usize / 4] = Default::default();
    for leaf in scalars {
        m.tick(1)?;
        let Some(mut v) = resolve(body, parts, types, added, value, leaf, m)? else {
            continue;
        };
        if leaf.float {
            let int = parts.types.intern(Type::Int(leaf.bits as u8), m)?;
            v = added.push(int, InstKind::Cast { op: CastOp::Bitcast, v });
        }
        if leaf.bits < 32 {
            v = added.push(types.i32, InstKind::Cast { op: CastOp::ZExt, v });
        }
        let shift = leaf.offset % 4 * 8;
        if shift != 0 {
            let by = constant(parts, types.i32, Const::Int(shift), m)?;
            v = binary(added, types.i32, BinOp::Shl, v, by);
        }
        let word = &mut words[(leaf.offset / 4) as usize];
        *word = Some(match *word {
            Some(w) => binary(added, types.i32, BinOp::Or, w, v),
            None => v,
        });
    }
    let mut colors = Vec::with_capacity(COLORS as usize);
    for color in words.chunks(4) {
        let mut vec = constant(parts, types.words, Const::Null, m)?;
        for (lane, word) in color.iter().enumerate() {
            if let Some(word) = *word {
                let idx = constant(parts, types.i32, Const::Int(lane as u64), m)?;
                vec = added.push(types.words, InstKind::InsertElement { vec, elt: word, idx });
            }
        }
        colors.push(vec);
    }
    Ok(colors)
}

/// Whether member `at` of the returned `value` is a constant's `undef`.
fn undefined(parts: &ModuleParts, value: Value, at: usize) -> bool {
    let Value::Const(c) = value else {
        return false;
    };
    let undef = |c| {
        matches!(
            parts.consts.get(c).map(|k| &k.value),
            Some(Const::Undef | Const::Poison)
        )
    };
    match parts.consts.get(c).map(|k| &k.value) {
        Some(Const::Aggregate(members)) => members.get(at).is_some_and(|&m| undef(m)),
        _ => undef(c),
    }
}

fn color_name() -> ArgTypeInfo {
    ArgTypeInfo {
        size: None,
        align: None,
        name: Some(DiagName::new("uint4")),
    }
}

/// Make the fragment entry `func`'s imageblock argument and result color words (the module), or
/// leave both where they cannot be.
pub(super) fn expand(
    parts: &mut ModuleParts,
    func: FuncId,
    ep: &mut EntryPoint,
    m: &mut Meter,
) -> Result<(), Error> {
    if !matches!(ep.stage, Stage::Fragment { .. }) {
        return Ok(());
    }
    let data = |kind| kind == ImageblockKind::Data;
    let inputs: Vec<u32> = ep
        .params
        .iter()
        .filter(|p| matches!(&p.role, ParamRole::Imageblock(a) if data(a.kind)))
        .map(|p| p.param)
        .collect();
    let output = ep.outputs.iter().position(
        |o| matches!(&o.role, OutputRole::ImageblockData(a) if data(a.kind)),
    );
    if inputs.is_empty() && output.is_none() {
        return Ok(());
    }
    // A view of a master imageblock lays its members by the master's semantics, not by its own
    // struct's offsets: not expressed here.
    let view = |a: &ImageblockArg| a.master.is_some();
    if ep
        .params
        .iter()
        .any(|p| matches!(&p.role, ParamRole::Imageblock(a) if view(a)))
        || ep
            .outputs
            .iter()
            .any(|o| matches!(&o.role, OutputRole::ImageblockData(a) if view(a)))
    {
        return Ok(());
    }
    // The attachments the words take are the function's to name no other way.
    let taken = |i: &AbiInt| !matches!(i, AbiInt::Const(c) if *c < FIRST_COLOR);
    if ep.params.iter().any(|p| {
        matches!(&p.role, ParamRole::ColorInput { index, .. } if taken(index))
    }) || ep.outputs.iter().any(|o| {
        matches!(&o.role, OutputRole::RenderTarget { attachment, .. } if taken(attachment))
    }) {
        return Ok(());
    }
    let (ret, params) = match parts.funcs.get(func).and_then(|f| parts.types.get(f.ty)) {
        Some(Type::Function { ret, params, .. }) => (*ret, params.to_vec()),
        _ => return Err(invariant("the entry's type is not a function")),
    };
    let Some(body) = parts.funcs.get(func).and_then(|f| f.body.clone()) else {
        return Ok(());
    };
    let mut used = vec![false; params.len()];
    for (_, inst) in body.insts.iter() {
        m.tick(1)?;
        inst.kind.clone().for_each_value_mut(|v| {
            if let Value::Arg(a) = *v {
                if let Some(u) = used.get_mut(a.index()) {
                    *u = true;
                }
            }
        });
    }
    let read: Vec<u32> = inputs
        .iter()
        .copied()
        .filter(|&p| used.get(p as usize).copied().unwrap_or(false))
        .collect();
    let layouts = TypeLayouts::new(&parts.data_layout, &parts.types, m)?;
    let scalars_of = |parts: &ModuleParts, ty: TypeId| {
        let mut out = Vec::new();
        let held = matches!(parts.types.get(ty), Some(Type::Struct { .. }))
            && leaves(parts, &layouts, ty, &mut Vec::new(), 0, &mut out);
        held.then_some(out)
    };
    let mut read_scalars = Vec::with_capacity(read.len());
    for &p in &read {
        let Some(&ty) = params.get(p as usize) else {
            return Err(invariant("an imageblock parameter past the entry's"));
        };
        let Some(s) = scalars_of(parts, ty) else {
            return Ok(());
        };
        read_scalars.push((p, ty, s));
    }
    // The result: a struct that holds the imageblock as the output's member.
    let written = match output {
        Some(at) => {
            let field = ep.outputs.get(at).map_or(0, |o| o.field);
            let Some(Type::Struct { fields, packed, .. }) = parts.types.get(ret) else {
                return Ok(());
            };
            let (fields, packed) = (fields.to_vec(), *packed);
            let Some(&ty) = fields.get(field as usize) else {
                return Ok(());
            };
            let Some(s) = scalars_of(parts, ty) else {
                return Ok(());
            };
            Some((field, ty, s, fields, packed))
        }
        None => None,
    };

    let i32_ = parts.types.intern(Type::Int(32), m)?;
    let words = parts.types.intern(Type::Vector { elem: i32_, len: COLORS * 2 }, m)?;
    let types = Types { i32: i32_, words };

    // The fetched words, one parameter an attachment.
    let first_param = if read.is_empty() {
        0
    } else {
        append_params(parts, func, &[words; COLORS as usize], m)?
    };

    let mut added = Added {
        first: body.insts.len(),
        insts: Vec::new(),
    };
    // At the entry: each word vector read once, then each argument's struct built from them.
    let mut built: HashMap<u32, Value> = HashMap::new();
    if !read.is_empty() {
        let fetched: Vec<Value> = (0..COLORS)
            .map(|k| {
                let arg = Value::Arg(ArgIdx::new(first_param + k));
                added.push(words, InstKind::Freeze(arg))
            })
            .collect();
        for (p, ty, scalars) in &read_scalars {
            let v = unpack(parts, &types, &mut added, &fetched, *ty, scalars, m)?;
            built.insert(*p, v);
        }
    }
    let prelude = added.insts.len();

    // Before each return: the result without the imageblock, and its words past it.
    let mut new_ret = None;
    let mut at_ret: HashMap<InstId, (std::ops::Range<usize>, Value)> = HashMap::new();
    if let Some((field, _, scalars, fields, packed)) = &written {
        let mut with = fields.clone();
        with.extend([words; COLORS as usize]);
        let ty = parts.types.intern(
            Type::Struct {
                fields: with.into(),
                packed: *packed,
                name: None,
            },
            m,
        )?;
        new_ret = Some(ty);
        for (i, inst) in body.insts.iter() {
            m.tick(1)?;
            let InstKind::Ret(Some(value)) = inst.kind else {
                continue;
            };
            let start = added.insts.len();
            let mut result = constant(parts, ty, Const::Undef, m)?;
            for (at, &member) in fields.iter().enumerate() {
                if at as u32 == *field {
                    continue;
                }
                // A color the returned constant leaves `undef` (the clear's mask) is written
                // as zero, as the imageblock's own members are: what an OpUndef stores is the
                // device's, and a pixel no later draw covers keeps it.
                let val = if undefined(parts, value, at) {
                    constant(parts, member, Const::Null, m)?
                } else {
                    added.push(
                        member,
                        InstKind::ExtractValue {
                            agg: value,
                            indices: Box::new([at as u32]),
                        },
                    )
                };
                result = added.push(
                    ty,
                    InstKind::InsertValue {
                        agg: result,
                        val,
                        indices: Box::new([at as u32]),
                    },
                );
            }
            // The imageblock's member of the returned value.
            let under: Vec<Leaf> = scalars
                .iter()
                .map(|l| Leaf {
                    path: std::iter::once(*field).chain(l.path.iter().copied()).collect(),
                    lane: l.lane,
                    ty: l.ty,
                    bits: l.bits,
                    float: l.float,
                    offset: l.offset,
                })
                .collect();
            let colors = pack(&body, parts, &types, &mut added, value, &under, m)?;
            for (k, val) in colors.into_iter().enumerate() {
                result = added.push(
                    ty,
                    InstKind::InsertValue {
                        agg: result,
                        val,
                        indices: Box::new([(fields.len() + k) as u32]),
                    },
                );
            }
            at_ret.insert(i, (start..added.insts.len(), result));
        }
    }

    // The new body: each instruction's place, then every operand renamed.
    let total = body.insts.len() + added.insts.len();
    m.charge(total * std::mem::size_of::<InstId>())?;
    let mut order: Vec<usize> = Vec::with_capacity(total);
    let mut ends: Vec<usize> = Vec::with_capacity(body.blocks.len());
    for (b, block) in body.blocks.iter() {
        if b == BlockId::new(0) {
            order.extend(body.insts.len()..body.insts.len() + prelude);
        }
        for i in block.inst_ids() {
            if let Some((range, _)) = at_ret.get(&i) {
                order.extend(range.clone().map(|k| body.insts.len() + k));
            }
            order.push(i.index());
        }
        ends.push(order.len());
    }
    let mut renamed: Vec<Option<InstId>> = vec![None; total];
    for (new, &old) in order.iter().enumerate() {
        renamed[old] = Some(InstId::new(new as u32));
    }
    let mut out = Body::with_capacity(total, body.blocks.len(), m)?;
    for &old in &order {
        m.tick(1)?;
        let id = InstId::new(old as u32);
        let mut inst = match old.checked_sub(body.insts.len()) {
            Some(k) => added.insts.get(k).cloned(),
            None => body.insts.get(id).cloned(),
        }
        .ok_or_else(|| invariant("instruction out of range"))?;
        if let Some((_, result)) = at_ret.get(&id) {
            inst.kind = InstKind::Ret(Some(*result));
        }
        let mut lost = false;
        inst.kind.for_each_value_mut(|v| {
            // An argument's use is the struct built for it.
            if let Value::Arg(a) = *v {
                if let Some(&b) = built.get(&(a.index() as u32)) {
                    *v = b;
                }
            }
            if let Value::Inst(i) = *v {
                match renamed.get(i.index()).copied().flatten() {
                    Some(n) => *v = Value::Inst(n),
                    None => lost = true,
                }
            }
        });
        if lost {
            return Err(invariant("an imageblock rewrite lost a value"));
        }
        out.push_inst(inst, m)?;
    }
    let mut start = 0;
    for ((_, block), &end) in body.blocks.iter().zip(&ends) {
        out.blocks.push(
            Block {
                start: InstId::new(start as u32),
                end: InstId::new(end as u32),
                name: block.name,
            },
            m,
        )?;
        start = end;
    }

    // The function's new result type, its body, and its bindings.
    let f = parts
        .funcs
        .get(func)
        .ok_or_else(|| invariant("entry out of range"))?;
    if let (Some(ret), Some(Type::Function { params, vararg, .. })) =
        (new_ret, parts.types.get(f.ty))
    {
        let (params, vararg) = (params.clone(), *vararg);
        let ty = parts
            .types
            .intern(Type::Function { ret, params, vararg }, m)?;
        if let Some(f) = parts.funcs.get_mut(func) {
            f.ty = ty;
        }
    }
    let f = parts
        .funcs
        .get_mut(func)
        .ok_or_else(|| invariant("entry out of range"))?;
    if let Some(replaced) = f.body.replace(out) {
        replaced.release(m);
    }
    if !read.is_empty() {
        for k in 0..COLORS {
            ep.params.push(ParamBinding {
                param: first_param + k,
                role: ParamRole::ColorInput {
                    index: AbiInt::Const(FIRST_COLOR + k),
                    raster_order_group: None,
                },
                unused: false,
                predicate: None,
                ty: color_name(),
                name: Some(DiagName::new("imageblock words")),
            });
        }
    }
    if let (Some(at), Some((_, _, _, fields, _))) = (output, &written) {
        ep.outputs.remove(at);
        for k in 0..COLORS {
            ep.outputs.push(OutputBinding {
                field: fields.len() as u32 + k,
                role: OutputRole::RenderTarget {
                    attachment: AbiInt::Const(FIRST_COLOR + k),
                    index: 0,
                    raster_order_group: None,
                },
                shared: false,
                predicate: None,
                ty: color_name(),
                name: Some(DiagName::new("imageblock words")),
            });
        }
    }
    Ok(())
}
