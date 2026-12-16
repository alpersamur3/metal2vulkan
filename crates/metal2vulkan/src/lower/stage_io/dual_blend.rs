//! A fragment function's blend of its own first and second outputs into a color attachment, on a
//! device without dual-source blending (`LoweringInputs::dual_source_blends`).
//!
//! Metal blends an attachment's destination with the function's two outputs (`[[color(n)]]` of
//! dual-source index 0 and 1) through the `Source1*` factors. Vulkan's fixed function reads a
//! second output only where the device has `dualSrcBlend`, so where it has none the function
//! evaluates the blend itself, by the equations of Vulkan's "Blending" chapter, which Metal's
//! blend is:
//!
//! - the operands are the first output `S0`, the second `S1`, the destination `D` (the attachment's
//!   texel at the fragment's pixel and sample, read through the attachment's input attachment in
//!   place, where `VK_EXT_rasterization_order_attachment_access` orders it after every earlier
//!   fragment of the draw that covers the pixel, the order a fixed-function blend takes them in)
//!   and the blend constants `K` (`PushField::BlendColor`, the encoder's blend color, which only
//!   the fixed function reads as dynamic state);
//! - each of them, and each factor, clamps to `[0, 1]` for an unsigned normalized or sRGB
//!   attachment and to `[-1, 1]` for a signed normalized one, and does not for a floating-point one
//!   (`BlendRange`), as Vulkan states; a NaN takes the lower bound;
//! - the color term takes the factors' red, green and blue and the alpha term the alpha of the
//!   factor the alpha factors name (a color factor in an alpha term is its alpha: `SRC_COLOR` is
//!   `As`, `SRC1_COLOR` is `As1`, `CONSTANT_COLOR` is `Ac`, `SRC_ALPHA_SATURATE` is 1);
//!   `Sf * S0 + Df * D`, `Sf * S0 - Df * D` or `Df * D - Sf * S0` by the operation, or `min(S0, D)`
//!   or `max(S0, D)`, which take no factor;
//! - the result is the function's first output to the attachment, stored with Vulkan's blend off
//!   and the descriptor's write mask: the unwritten channels keep the destination.
//!
//! A second output the function writes is read from its returned field and declared nowhere, so
//! the module needs neither `dualSrcBlend` nor an attachment below
//! `maxFragmentDualSrcAttachments`. A missing channel of an output is `(0, 0, 0, 1)`'s, as a
//! fixed-function blend's missing channel is undefined. The destination's missing channels are
//! the input attachment's (`(0, 0, 0, 1)`, as Vulkan's blend reads them).
//!
//! The arithmetic is `f32`, in the device's own precision, where a fixed-function blend runs in
//! the device's own blend unit: the same class of answer, which no query states.

use crate::error::{Error, Feature, RuntimeInput, Unsupported};
use crate::lower::arith::extended_range::per_lane_f;
use crate::lower::arith::{FloatFmt, Form};
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::metal::{BlendFactor, BlendOperation};
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::lower_inputs::BlendRange;
use crate::pipeline::sym::{PushField, SampledType, Stage};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value;
use crate::spirv::ir::{BinOp, ConvOp, GlslOp, Type};

use super::Returned;

/// Plan the blend of the first output (dual-source index 0, form `f`) to color attachment
/// `color`, where `LoweringInputs::dual_source_blends` lists it: the attachment's input attachment
/// is read in place at each return, and the interface records the blend the function compiled
/// under (`StageIo::dual_source_blends`) for link to check. An output that is not a `float` or
/// `half` is left as it is, which link refuses (`InvalidDescriptor(ColorAttachment)`).
///
/// `NeedsInput(OrderedColorInput)` where the stage was compiled without the input attachment, as
/// for a no-inputs pass (the runtime keeps the own-inputs form alone); `NotImplemented(
/// FramebufferFetch)` where the color is also fetched through an array view.
pub(super) fn plan_first(cx: &mut SelectCx<'_>, color: u32, f: Form) -> Result<(), Error> {
    if cx.stage != Stage::Fragment {
        return Ok(());
    }
    let Some(blend) = cx.inputs.dual_source_blends.get(&color).copied() else {
        return Ok(());
    };
    cx.families
        .stage_io
        .interface
        .dual_source_blends
        .insert(color, blend);
    if !matches!(f.float_fmt(), Some(FloatFmt::F32 | FloatFmt::Half)) {
        return Ok(());
    }
    if cx.inputs.input_attachments.get(&color) != Some(&SampledType::Float) {
        return Err(Error::NeedsInput(RuntimeInput::OrderedColorInput));
    }
    if cx.inputs.arrayed_fetches.contains(&color) {
        return Err(Unsupported::not_implemented(Feature::FramebufferFetch).into());
    }
    cx.families
        .fragment
        .inputs
        .insert(color, SampledType::Float);
    cx.families.fragment.in_place_colors.insert(color, false);
    cx.facts.insert(RuntimeFact::FramebufferFetch { color });
    // An sRGB attachment's texel reads through the device's decode (`PrecisionNote::SrgbTexelDecode`
    // of the pipeline, `color_writes::pipeline_writes`).
    cx.families.stage_io.interface.decoded_fetches.insert(color);
    crate::lower::fragment::fetch::plan_sample(cx)?;
    if blend.reads_blend_color() {
        cx.push.insert(PushField::BlendColor);
    }
    cx.families.stage_io.dual_blends.insert(color, blend);
    Ok(())
}

/// Plan the second output (dual-source index 1) to color attachment `color`, the returned field
/// `field` of form `f`: where `LoweringInputs::dual_source_blends` lists the attachment it is
/// consumed by the function's own blend and declared nowhere, and the interface records it
/// (`StageIo::dual_source_seconds`). True where it is consumed, which leaves the output out of
/// the stage's variables.
pub(super) fn plan_second(cx: &mut SelectCx<'_>, color: u32, field: u32, f: Form) -> bool {
    if cx.stage != Stage::Fragment || !cx.inputs.dual_source_blends.contains_key(&color) {
        return false;
    }
    cx.families
        .stage_io
        .interface
        .dual_source_seconds
        .insert(color);
    if matches!(f.float_fmt(), Some(FloatFmt::F32 | FloatFmt::Half)) {
        cx.families.stage_io.dual_seconds.insert(color, (field, f));
    }
    true
}

/// The first output `first` (form `f`) to color attachment `color` blended with its second output
/// and the destination (the module docs), where the function blends there: a value of form `f`.
/// `x` is the returned value, of shape `returned`, whose field the second output is.
pub(super) fn blend(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    color: u32,
    (x, returned): (Value, Returned),
    f: Form,
    first: Value,
) -> BResult<Value> {
    let Some(b) = cx.plan.families.stage_io.dual_blends.get(&color).copied() else {
        return Ok(first);
    };
    let second = cx.plan.families.stage_io.dual_seconds.get(&color).copied();
    let s0 = super::extended_color::four_lanes(fb, f, first)?;
    // A missing second output is Metal's pipeline error, which link refuses; zeros here.
    let s1 = match (second, returned) {
        (Some((field, form)), Returned::Struct) => {
            let v = fb.composite_extract(x, &[field])?;
            super::extended_color::four_lanes(fb, form, v)?
        }
        _ => per_lane_f(fb, [0.0, 0.0, 0.0, 1.0])?,
    };
    let d = crate::lower::fragment::input::texel(cx, fb, color)?;
    let k = match b.reads_blend_color() {
        true => {
            let words = cx.push_field(fb, PushField::BlendColor)?;
            let words = fb.composite_extract(words, &[0])?;
            let f32_ = fb.module().ty(Type::Float { width: 32 })?;
            let ft = fb.module().ty(Type::Vector { elem: f32_, len: 4 })?;
            fb.convert(ConvOp::Bitcast, words, ft)?
        }
        false => per_lane_f(fb, [0.0; 4])?,
    };
    let (s0, s1, d, k) = match b.range {
        BlendRange::Unbounded => (s0, s1, d, k),
        range => (
            clamp(fb, range, s0)?,
            clamp(fb, range, s1)?,
            clamp(fb, range, d)?,
            clamp(fb, range, k)?,
        ),
    };
    let operands = Operands { s0, s1, d, k };
    let rgb = term(
        fb,
        (b.source_rgb, b.destination_rgb, b.rgb_operation),
        b.range,
        &operands,
    )?;
    let alpha = term(
        fb,
        (b.source_alpha, b.destination_alpha, b.alpha_operation),
        b.range,
        &operands,
    )?;
    let blended = fb.vector_shuffle(rgb, alpha, &[0, 1, 2, 7])?;
    match f.lanes {
        4 => Ok(blended),
        1 => fb.composite_extract(blended, &[0]),
        n => {
            let lanes: Vec<u32> = (0..u32::from(n)).collect();
            fb.vector_shuffle(blended, blended, &lanes)
        }
    }
}

/// The operands of a blend, each a `vec4` of `f32`.
struct Operands {
    /// The first output.
    s0: Value,
    /// The second output.
    s1: Value,
    /// The destination.
    d: Value,
    /// The blend constants.
    k: Value,
}

/// `v` clamped to the range, a NaN to its lower bound.
fn clamp(fb: &mut FunctionBuilder<'_>, range: BlendRange, v: Value) -> BResult<Value> {
    let low = match range {
        BlendRange::Signed => -1.0,
        _ => 0.0,
    };
    let lo = per_lane_f(fb, [low; 4])?;
    let hi = per_lane_f(fb, [1.0; 4])?;
    fb.glsl(GlslOp::NClamp, &[v, lo, hi])
}

/// One term of the blend, the lanes of which the caller takes the color's or the alpha's of:
/// source factor `src`, destination factor `dst` and operation `op`.
fn term(
    fb: &mut FunctionBuilder<'_>,
    (src, dst, op): (BlendFactor, BlendFactor, BlendOperation),
    range: BlendRange,
    o: &Operands,
) -> BResult<Value> {
    match op {
        BlendOperation::Min => fb.glsl(GlslOp::FMin, &[o.s0, o.d]),
        BlendOperation::Max => fb.glsl(GlslOp::FMax, &[o.s0, o.d]),
        BlendOperation::Add | BlendOperation::Subtract | BlendOperation::ReverseSubtract => {
            let fs = factor(fb, src, range, o)?;
            let fd = factor(fb, dst, range, o)?;
            let s = fb.binary(BinOp::FMul, fs, o.s0)?;
            let d = fb.binary(BinOp::FMul, fd, o.d)?;
            match op {
                BlendOperation::Add => fb.binary(BinOp::FAdd, s, d),
                BlendOperation::Subtract => fb.binary(BinOp::FSub, s, d),
                _ => fb.binary(BinOp::FSub, d, s),
            }
        }
        // Metal's placeholder resolved before the blend reaches here.
        BlendOperation::Unspecialized => Ok(o.s0),
    }
}

/// Metal's blend factor `f` as a `vec4`, in the red, green, blue and alpha of the term that names
/// it (the module docs), clamped to the range where it is signed (`1 - x` leaves `[-1, 1]`).
fn factor(
    fb: &mut FunctionBuilder<'_>,
    f: BlendFactor,
    range: BlendRange,
    o: &Operands,
) -> BResult<Value> {
    use BlendFactor as F;
    let one = per_lane_f(fb, [1.0; 4])?;
    let zero = per_lane_f(fb, [0.0; 4])?;
    let alpha = |fb: &mut FunctionBuilder<'_>, v: Value| fb.vector_shuffle(v, v, &[3, 3, 3, 3]);
    let inverse = |fb: &mut FunctionBuilder<'_>, v: Value| fb.binary(BinOp::FSub, one, v);
    let v = match f {
        F::Zero | F::Unspecialized => zero,
        F::One => one,
        F::SourceColor => o.s0,
        F::OneMinusSourceColor => inverse(fb, o.s0)?,
        F::SourceAlpha => alpha(fb, o.s0)?,
        F::OneMinusSourceAlpha => {
            let a = alpha(fb, o.s0)?;
            inverse(fb, a)?
        }
        F::DestinationColor => o.d,
        F::OneMinusDestinationColor => inverse(fb, o.d)?,
        F::DestinationAlpha => alpha(fb, o.d)?,
        F::OneMinusDestinationAlpha => {
            let a = alpha(fb, o.d)?;
            inverse(fb, a)?
        }
        // `(f, f, f, 1)`, `f = min(As0, 1 - Ad)`.
        F::SourceAlphaSaturated => {
            let source = alpha(fb, o.s0)?;
            let kept = alpha(fb, o.d)?;
            let kept = inverse(fb, kept)?;
            let least = fb.glsl(GlslOp::FMin, &[source, kept])?;
            fb.vector_shuffle(least, one, &[0, 1, 2, 7])?
        }
        F::BlendColor => o.k,
        F::OneMinusBlendColor => inverse(fb, o.k)?,
        F::BlendAlpha => alpha(fb, o.k)?,
        F::OneMinusBlendAlpha => {
            let a = alpha(fb, o.k)?;
            inverse(fb, a)?
        }
        F::Source1Color => o.s1,
        F::OneMinusSource1Color => inverse(fb, o.s1)?,
        F::Source1Alpha => alpha(fb, o.s1)?,
        F::OneMinusSource1Alpha => {
            let a = alpha(fb, o.s1)?;
            inverse(fb, a)?
        }
    };
    match range {
        BlendRange::Signed => clamp(fb, range, v),
        _ => Ok(v),
    }
}
