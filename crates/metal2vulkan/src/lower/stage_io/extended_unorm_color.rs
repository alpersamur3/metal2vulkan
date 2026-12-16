//! A fragment function's color outputs to `BGR10_XR`, `BGRA10_XR` and `RGB10A8_2P_XR10`
//! attachments (`LoweringInputs::extended_unorm_colors`), whose images hold the UNORM codes of the
//! formats' bits (`metal::format::FormatEmulation::ExtendedRangeUnorm`): `A2R10G10B10_UNORM_PACK32`,
//! whose red, green and blue are Metal's (`BGR10_XR`'s, and `RGB10A8_2P_XR10`'s color plane), and
//! `R16G16B16A16_UNORM`, whose red and blue are Metal's blue and red and whose fields hold each
//! code in their top ten bits.
//!
//! `RGB10A8_2P_XR10`'s color plane is written as `BGR10_XR`'s, but for its two alpha bits, zeros
//! as Metal writes them, and its alpha lane, which holds the clamped source alpha where Vulkan
//! blends there, read by the blend's `SRC_ALPHA` factors (`pipeline::extended_blend`) with the
//! bits blended to zeros. Fixed-function multiply uses the alpha lane for XR black instead
//! (`pipeline::extended_blend::fixed_plane_multiply`). Its alpha plane, a color attachment of its own
//! (`ExtendedUnormColor::plane`), takes an output of its own beside it ([`plane_value`]): the
//! alpha's byte (the output rounded to `half`, clamped to `[0, 1]`, a NaN 0, `RoundHalfEven(a *
//! 255)`) over 255, or under a blend of the alpha other than one and zero, added, the clamped
//! alpha, which Vulkan blends natively, in every lane.
//!
//! The function writes each such output through a `float` variable of four components ([`plan`],
//! [`encode`]). Unblended, each channel is the code Metal stores for the output (a `float` output
//! rounded to `half` first, nearest even, then encoded as a kernel write encodes it,
//! `arith::extended_range::write_codes`) as its field's value, over the field's maximum
//! (`metal::format::extended_unorm_field`: a little above the code, which a device's conversion
//! to the UNORM field stores as that code), `BGRA10_XR`'s low six bits zero; `BGR10_XR`'s alpha is
//! 1, its two alpha bits ones, as Metal writes them.
//!
//! Where the pipeline blends there, the output is first clamped as Metal's blend clamps its source
//! (measured, an Apple M3 Max under macOS 27.0.1): each color channel to the values of codes 0 and
//! 1022, a NaN to code 0's, and alpha to `[0, 1]`, a NaN to 0. Under a blend that stores the
//! source as it is (one and zero, added) the function writes the clamped output's codes as an
//! unblended one does, which Metal's store is. Under another, it writes the value `X` that makes
//! Vulkan's blend of the codes, with a source factor of one, Metal's blend of the values
//! (`pipeline::extended_blend`): with `r = 510 / m` and `c = 384 / m`, `X = Fs v r + (1 - Fd) c`
//! under an addition, `Fs v r + (1 + Fd) c` under a subtraction, and `v r + c` under a minimum or a
//! maximum, `Fs` and `Fd` Metal's factors' values from the clamped output; `BGR10_XR`'s alpha is 1.

use crate::device::requirements::VkFeature;
use crate::error::{Error, Feature, FormatCause, RuntimeInput, Unsupported};
use crate::lower::arith::extended_range::{per_lane_f, write_codes};
use crate::lower::arith::narrow;
use crate::lower::arith::{FloatFmt, Form, Held};
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::lower::texture::extended_unorm::Fields;
use crate::metal::format::{extended_unorm_field, ExtendedRange};
use crate::metal::{BlendFactor, BlendOperation, PixelFormat};
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::extended_blend::{
    covered, fixed_plane_multiply, lacks_second_output, notes, plane_multiply,
    shader_blend_needs_dst_alpha, shader_blend_supported,
};
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::lower_inputs::{ExtendedUnormBlend, ExtendedUnormColor};
use crate::pipeline::stage_io::{IoNumeric, IoType};
use crate::pipeline::sym::{SampledType, Stage};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value;
use crate::spirv::ir::{BinOp, ConvOp, GlslOp, Type};

/// Plan for a color attachment (`RGB10A8_2P_XR10` or `BGR10_XR`, and `BGRA10_XR`, whose alpha
/// blend is computed with it) whose RGB blend is computed in
/// the fragment shader over an ordered in-place input attachment read because fixed-function
/// Vulkan blending does not give it on the device: it does not cover it, or covers it from a
/// second output the device does not blend from
/// (`pipeline::extended_blend::shader_blend_supported`), and the active render path guarantees
/// primitive-order reads via `VK_EXT_rasterization_order_attachment_access`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderBlend {
    /// Fields of the attachment's image, its color plane's for `RGB10A8_2P_XR10` (`Fields::Ten`;
    /// `Fields::Sixteen` for `BGRA10_XR`).
    pub(super) fields: Fields,
    /// When the RGB blend factors read destination alpha from `RGB10A8_2P_XR10`'s second plane,
    /// the alpha plane's Vulkan input attachment index (`VariantKey::input_attachments`).
    pub(super) plane_input: Option<u32>,
}

/// The form whose codes a `BGR10_XR` or `BGRA10_XR` output takes: the four linear codes, red
/// first (`BGR10_XR`'s alpha code unused).
const CODES: ExtendedRange = ExtendedRange::Bgra10 { srgb: false };

/// Plan output `f` (dual-source `index`) of a fragment function to color attachment `color`: where
/// `LoweringInputs::extended_unorm_colors` lists the attachment and the output is a first output
/// of `float` or `half`, record the attachment on the interface
/// (`StageIo::extended_unorm_colors`) and the encode each return stores, and give the type the
/// output variable is declared with, four `float`s. `None` where the output is stored as it is:
/// another attachment's, a second output, or an integer output (link refuses its pipeline).
pub(super) fn plan(
    cx: &mut SelectCx<'_>,
    color: u32,
    index: u32,
    f: Form,
) -> Result<Option<IoType>, Error> {
    if cx.stage != Stage::Fragment || index != 0 {
        return Ok(None);
    }
    let Some(e) = cx.inputs.extended_unorm_colors.get(&color).copied() else {
        return Ok(None);
    };
    let Some(fmt) = f.float_fmt() else {
        return Ok(None);
    };
    if !matches!(fmt, FloatFmt::F32 | FloatFmt::Half) {
        return Err(Unsupported::not_implemented(Feature::Format).into());
    }
    if let Some(b) = e.blend {
        let pf = e.pixel_format;
        let shader = shader_blend_supported(pf, &b, e.first_alpha, cx.profile);
        // Vulkan's blend would read a second output, the device blends from none, and the
        // function can blend over an ordered read instead. A device without that read keeps the
        // fixed function's plan, which link refuses as it did.
        let ordered = VkFeature::RasterizationOrderColorAttachmentAccess;
        let own = shader
            && lacks_second_output(pf, &b, e.first_alpha, cx.profile)
            && cx.profile.fields().enabled.features.contains(&ordered);
        if (covered(pf, &b) && !own) || fixed_plane_multiply(pf, &b, cx.profile) {
            cx.precision.extend(notes(pf, &b));
        } else if shader {
            plan_shader_blend(cx, color, e, &b, own)?;
        } else {
            return Err(refused_blend(e));
        }
    }
    let sp = &mut cx.families.stage_io;
    sp.interface.extended_unorm_colors.insert(color, e);
    sp.extended_unorm.insert(color, e);
    Ok(Some(IoType {
        numeric: IoNumeric::Float,
        components: 4,
        source_bits: 32,
    }))
}

fn refused_blend(e: ExtendedUnormColor) -> Error {
    match e.plane {
        Some(_) => Unsupported::format_use(FormatCause::TwoPlaneBlend),
        None => Unsupported::not_implemented(Feature::Format),
    }
    .into()
}

/// Plan a shader-emulated RGB blend for color attachment `color` (`RGB10A8_2P_XR10` or
/// `BGR10_XR`) strictly over the ordered in-place input-attachment path
/// (`VK_EXT_rasterization_order_attachment_access` + `LoweringInputs::input_attachments`).
/// Retains the pipeline refusal whenever primitive-order reads of every destination plane the
/// blend uses cannot be guaranteed (e.g. feedback-loop / dynamic-rendering paths, `bare` passes
/// without input attachments, devices without rasterization-order color attachment access,
/// arrayed fetches, or planes past `IN_PLACE_COLORS`).
///
/// `second`: the blend is one Vulkan's fixed function covers from a second output, planned here
/// because the device blends from none (`pipeline::extended_blend::lacks_second_output`) and has
/// the ordered access. Where the stage was compiled without the attachment's input, as for a
/// no-inputs pass, it answers `NeedsInput(OrderedColorInput)`: the runtime keeps the own-inputs
/// form alone.
fn plan_shader_blend(
    cx: &mut SelectCx<'_>,
    color: u32,
    e: ExtendedUnormColor,
    b: &ExtendedUnormBlend,
    second: bool,
) -> Result<(), Error> {
    let Some(fields) = Fields::of(e.pixel_format) else {
        return Err(cx.invariant("an extended-range color whose fields are not known"));
    };
    if e.plane.is_some() && cx.inputs.multisampled {
        return Err(Unsupported::format_use(FormatCause::TwoPlaneSamples).into());
    }
    let ordered = VkFeature::RasterizationOrderColorAttachmentAccess;
    if !cx.profile.fields().enabled.features.contains(&ordered) {
        return Err(refused_blend(e));
    }
    if cx.inputs.arrayed_fetches.contains(&color) {
        return Err(refused_blend(e));
    }
    if cx.inputs.input_attachments.get(&color) != Some(&SampledType::Float) {
        return Err(match second {
            true => Error::NeedsInput(RuntimeInput::OrderedColorInput),
            false => refused_blend(e),
        });
    }
    let needs_alpha = e.plane.is_some() && shader_blend_needs_dst_alpha(b);
    let plane_input = if needs_alpha {
        let Some(slot) = e
            .plane
            .filter(|slot| cx.inputs.input_attachments.get(slot) == Some(&SampledType::Float))
        else {
            return Err(refused_blend(e));
        };
        Some(slot)
    } else {
        None
    };
    cx.families
        .fragment
        .inputs
        .insert(color, SampledType::Float);
    if let Some(slot) = plane_input {
        cx.families.fragment.inputs.insert(slot, SampledType::Float);
    }
    cx.families.fragment.in_place_colors.insert(color, false);
    cx.facts.insert(RuntimeFact::FramebufferFetch { color });
    crate::lower::fragment::fetch::plan_sample(cx)?;
    cx.precision.insert(PrecisionNote::ExtendedRangeFetch);
    cx.precision.insert(PrecisionNote::ExtendedRangeBlend);
    cx.families.stage_io.extended_unorm_shader_blends.insert(
        color,
        ShaderBlend {
            fields,
            plane_input,
        },
    );
    Ok(())
}

/// The four `float`s the function stores for output `x` (form `f`, `float` or `half` lanes) to
/// the attachment `e`, in its image's channels (the module docs).
pub(super) fn encode(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    color: u32,
    e: ExtendedUnormColor,
    f: Form,
    x: Value,
) -> BResult<Value> {
    let four = e.pixel_format == PixelFormat::BGRA10XR;
    let (scale, max, offset) = extended_unorm_field(four);
    // The code's maximum: 1023, or a 16-bit field's 65535 over the 64 its six low bits count.
    let m = f64::from(max) / f64::from(scale);
    let v = super::extended_color::held(fb, CODES, f, x)?;
    let v = match e.blend {
        Some(_) => clamped(fb, v)?,
        None => v,
    };
    if let Some(sb) = cx
        .plan
        .families
        .stage_io
        .extended_unorm_shader_blends
        .get(&color)
        .copied()
    {
        let Some(b) = e.blend else {
            return Err(cx.fail("shader-emulated extended blend without blend state"));
        };
        let raw_dst = crate::lower::fragment::input::texel(cx, fb, color)?;
        let dst = crate::lower::texture::extended_unorm::fetched(fb, sb.fields, raw_dst)?;
        // The input attachment reads the image's own channels, and `BGRA10_XR`'s image holds
        // Metal's blue in red and its red in blue: back to Metal's order, the source's.
        let dst = match four {
            true => fb.vector_shuffle(dst, dst, &[2, 1, 0, 3])?,
            false => dst,
        };
        let dst = match sb.plane_input {
            Some(slot) => {
                let byte = crate::lower::fragment::input::texel(cx, fb, slot)?;
                let half = Form {
                    held: Held::Float(FloatFmt::Half),
                    lanes: 4,
                };
                let byte = narrow::round(fb, half, byte)?;
                fb.vector_shuffle(dst, byte, &[0, 1, 2, 4])?
            }
            None => dst,
        };
        let dst = clamped(fb, dst)?;
        let result = shader_blend_term(fb, b, false, v, dst)?;
        // `BGRA10_XR` stores its alpha: Metal's alpha equation, in lane 3.
        let result = match four {
            true => {
                let alpha = shader_blend_term(fb, b, true, v, dst)?;
                fb.vector_shuffle(result, alpha, &[0, 1, 2, 7])?
            }
            false => result,
        };
        let codes = write_codes(fb, CODES, result)?;
        let ft = vec4(fb)?;
        let codes = fb.convert(ConvOp::ConvertUToF, codes, ft)?;
        let scale = per_lane_f(fb, [scale; 4])?;
        let offset = per_lane_f(fb, [offset; 4])?;
        let fields = fb.binary(BinOp::FMul, codes, scale)?;
        let fields = fb.binary(BinOp::FAdd, fields, offset)?;
        let k = per_lane_f(fb, [1.0 / max; 4])?;
        let fractions = fb.binary(BinOp::FMul, fields, k)?;
        // The four codes, in the image's channels.
        if four {
            return fb.vector_shuffle(fractions, fractions, &[2, 1, 0, 3]);
        }
        let alpha_val = match e.plane.is_some() {
            true => per_lane_f(fb, [0.0; 4])?,
            false => per_lane_f(fb, [1.0; 4])?,
        };
        return fb.vector_shuffle(fractions, alpha_val, &[0, 1, 2, 7]);
    }
    if e.blend.is_some_and(|b| plane_multiply(e.pixel_format, &b)) {
        let one = per_lane_f(fb, [1.0; 4])?;
        let inv = fb.binary(BinOp::FSub, one, v)?;
        let black = per_lane_f(fb, [(384.0 / m) as f32; 4])?;
        return fb.vector_shuffle(inv, black, &[0, 1, 2, 7]);
    }
    let blended = e.blend.is_some_and(|b| !b.stores_source(e.pixel_format));
    let fractions = match e.blend {
        Some(b) if blended => {
            let color = corrected(
                fb,
                b.source_rgb,
                b.destination_rgb,
                b.rgb_operation,
                false,
                v,
                m,
            )?;
            let alpha = corrected(
                fb,
                b.source_alpha,
                b.destination_alpha,
                b.alpha_operation,
                true,
                v,
                m,
            )?;
            fb.vector_shuffle(color, alpha, &[0, 1, 2, 7])?
        }
        _ => {
            let codes = write_codes(fb, CODES, v)?;
            let ft = vec4(fb)?;
            let codes = fb.convert(ConvOp::ConvertUToF, codes, ft)?;
            let scale = per_lane_f(fb, [scale; 4])?;
            let offset = per_lane_f(fb, [offset; 4])?;
            let fields = fb.binary(BinOp::FMul, codes, scale)?;
            let fields = fb.binary(BinOp::FAdd, fields, offset)?;
            let k = per_lane_f(fb, [1.0 / max; 4])?;
            fb.binary(BinOp::FMul, fields, k)?
        }
    };
    if four {
        return fb.vector_shuffle(fractions, fractions, &[2, 1, 0, 3]);
    }
    // `RGB10A8_2P_XR10`'s color plane: its alpha bits zeros, or under Vulkan's blend the clamped
    // source alpha, which the blend's factors read and its alpha factors of zero store as zeros.
    if e.plane.is_some() {
        return match blended {
            true => fb.vector_shuffle(fractions, v, &[0, 1, 2, 7]),
            false => {
                let zero = per_lane_f(fb, [0.0; 4])?;
                fb.vector_shuffle(fractions, zero, &[0, 1, 2, 7])
            }
        };
    }
    // `BGR10_XR` avoiding dual-source blending: carry the clamped source alpha in output 0's
    // alpha lane so Vulkan's `SRC_ALPHA` / `ONE_MINUS_SRC_ALPHA` blend reads it directly.
    if blended && e.first_alpha {
        return fb.vector_shuffle(fractions, v, &[0, 1, 2, 7]);
    }
    let one = per_lane_f(fb, [1.0; 4])?;
    fb.vector_shuffle(fractions, one, &[0, 1, 2, 7])
}

/// The four `float`s the function stores for output `x` (form `f`, `float` or `half` lanes) to the
/// alpha plane of the `RGB10A8_2P_XR10` attachment `e` (the module docs): the alpha's byte over
/// 255 in every lane, or under a blend of the alpha other than one and zero, added, the alpha
/// clamped as Metal's blend clamps its source.
pub(super) fn plane_value(
    fb: &mut FunctionBuilder<'_>,
    e: ExtendedUnormColor,
    f: Form,
    x: Value,
) -> BResult<Value> {
    let v = super::extended_color::held(fb, CODES, f, x)?;
    let a = fb.vector_shuffle(v, v, &[3, 3, 3, 3])?;
    let zero = per_lane_f(fb, [0.0; 4])?;
    let one = per_lane_f(fb, [1.0; 4])?;
    let a = fb.glsl(GlslOp::NClamp, &[a, zero, one])?;
    if e.blend.is_some_and(|b| !b.stores_alpha()) {
        return Ok(a);
    }
    let bytes = per_lane_f(fb, [255.0; 4])?;
    let a = fb.binary(BinOp::FMul, a, bytes)?;
    let a = fb.glsl(GlslOp::RoundEven, &[a])?;
    let k = per_lane_f(fb, [1.0 / 255.0; 4])?;
    fb.binary(BinOp::FMul, a, k)
}

/// `v` (a `vec4` of `f32`, red first) clamped as Metal's blend clamps its source (the module
/// docs): red, green and blue to the values of codes 0 and 1022, alpha to `[0, 1]`, a NaN to the
/// lower bound.
fn clamped(fb: &mut FunctionBuilder<'_>, v: Value) -> BResult<Value> {
    let low = (-384.0f64 / 510.0) as f32;
    let high = (638.0f64 / 510.0) as f32;
    let lo = per_lane_f(fb, [low, low, low, 0.0])?;
    let hi = per_lane_f(fb, [high, high, high, 1.0])?;
    fb.glsl(GlslOp::NClamp, &[v, lo, hi])
}

/// The `vec4` of `f32` type.
fn vec4(fb: &mut FunctionBuilder<'_>) -> BResult<crate::spirv::ids::TypeId> {
    let f32_ = fb.module().ty(Type::Float { width: 32 })?;
    fb.module().ty(Type::Vector { elem: f32_, len: 4 })
}

/// `X` of the term of Metal's source factor `src`, destination factor `dst` and operation `op`
/// for the `half` output `v` (a `vec4` of `f32`), each lane's, a term of the alpha where `alpha`
/// (whose source color factors read the source's alpha), at codes of maximum `m` (the module
/// docs).
fn corrected(
    fb: &mut FunctionBuilder<'_>,
    src: BlendFactor,
    dst: BlendFactor,
    op: BlendOperation,
    alpha: bool,
    v: Value,
    m: f64,
) -> BResult<Value> {
    let r = per_lane_f(fb, [(510.0 / m) as f32; 4])?;
    let c = per_lane_f(fb, [(384.0 / m) as f32; 4])?;
    let one = per_lane_f(fb, [1.0; 4])?;
    let s = match op {
        BlendOperation::Min | BlendOperation::Max => v,
        _ => {
            let fs = factor(fb, src, alpha, v)?;
            fb.binary(BinOp::FMul, fs, v)?
        }
    };
    let scaled = fb.binary(BinOp::FMul, s, r)?;
    let weight = match op {
        BlendOperation::Min | BlendOperation::Max => one,
        BlendOperation::Subtract => {
            let fd = factor(fb, dst, alpha, v)?;
            fb.binary(BinOp::FAdd, one, fd)?
        }
        _ => {
            let fd = factor(fb, dst, alpha, v)?;
            fb.binary(BinOp::FSub, one, fd)?
        }
    };
    let offset = fb.binary(BinOp::FMul, weight, c)?;
    fb.binary(BinOp::FAdd, scaled, offset)
}

/// The value of Metal's factor `f` in each lane for the `half` output `v`, of a term of the
/// alpha where `alpha`: the factors `pipeline::extended_blend` covers, at a `BGR10_XR` attachment
/// whose destination alpha Metal reads as 1. A factor it does not cover is refused before
/// (`plan`), and reads 0 here.
fn factor(fb: &mut FunctionBuilder<'_>, f: BlendFactor, alpha: bool, v: Value) -> BResult<Value> {
    use BlendFactor as F;
    let a = fb.vector_shuffle(v, v, &[3, 3, 3, 3])?;
    let source = match alpha {
        true => a,
        false => v,
    };
    let one = per_lane_f(fb, [1.0; 4])?;
    let zero = per_lane_f(fb, [0.0; 4])?;
    Ok(match f {
        F::One | F::DestinationAlpha => one,
        F::SourceColor => source,
        F::OneMinusSourceColor => fb.binary(BinOp::FSub, one, source)?,
        F::SourceAlpha => a,
        F::OneMinusSourceAlpha => fb.binary(BinOp::FSub, one, a)?,
        // Metal's saturated source alpha is `min(a, 1 - 1)` in a color term, 1 in an alpha one.
        F::SourceAlphaSaturated if alpha => one,
        F::SourceAlphaSaturated => fb.glsl(GlslOp::FMin, &[a, zero])?,
        _ => zero,
    })
}

/// Evaluates one term of Metal's blend equation `b` in the fragment shader for clamped source
/// `src` and decoded destination `dst` (both `vec4<f32>` in Metal's channel order, with `dst.a`
/// from the alpha plane for `RGB10A8_2P_XR10` when needed, `1.0` for `BGR10_XR`, and the
/// attachment's own for `BGRA10_XR`): the color term, whose result is lanes 0 to 2, or where
/// `alpha` the alpha term, whose result is lane 3 (the other lanes of either are not the term's).
fn shader_blend_term(
    fb: &mut FunctionBuilder<'_>,
    b: ExtendedUnormBlend,
    alpha: bool,
    src: Value,
    dst: Value,
) -> BResult<Value> {
    let (source, destination, operation) = match alpha {
        true => (b.source_alpha, b.destination_alpha, b.alpha_operation),
        false => (b.source_rgb, b.destination_rgb, b.rgb_operation),
    };
    match operation {
        BlendOperation::Min => fb.glsl(GlslOp::FMin, &[src, dst]),
        BlendOperation::Max => fb.glsl(GlslOp::FMax, &[src, dst]),
        BlendOperation::Add | BlendOperation::Subtract | BlendOperation::ReverseSubtract => {
            let fs = shader_factor(fb, source, alpha, src, dst)?;
            let fd = shader_factor(fb, destination, alpha, src, dst)?;
            let s = fb.binary(BinOp::FMul, fs, src)?;
            let d = fb.binary(BinOp::FMul, fd, dst)?;
            match operation {
                BlendOperation::Add => fb.binary(BinOp::FAdd, s, d),
                BlendOperation::Subtract => fb.binary(BinOp::FSub, s, d),
                BlendOperation::ReverseSubtract => fb.binary(BinOp::FSub, d, s),
                _ => unreachable!(),
            }
        }
        BlendOperation::Unspecialized => Ok(src),
    }
}

/// Evaluates Metal's blend factor `f` for clamped source `src` and decoded destination `dst`, in
/// a term of the color, or where `alpha` of the alpha: there a color factor is its alpha (the
/// source's color the source's alpha, the destination's the destination's), and the saturated
/// source alpha is 1.
fn shader_factor(
    fb: &mut FunctionBuilder<'_>,
    f: BlendFactor,
    alpha: bool,
    src: Value,
    dst: Value,
) -> BResult<Value> {
    use BlendFactor as F;
    let one = per_lane_f(fb, [1.0; 4])?;
    let zero = per_lane_f(fb, [0.0; 4])?;
    let src_a = fb.vector_shuffle(src, src, &[3, 3, 3, 3])?;
    let dst_a = fb.vector_shuffle(dst, dst, &[3, 3, 3, 3])?;
    let (src_c, dst_c) = match alpha {
        true => (src_a, dst_a),
        false => (src, dst),
    };
    Ok(match f {
        F::Zero => zero,
        F::One => one,
        F::SourceColor => src_c,
        F::OneMinusSourceColor => fb.binary(BinOp::FSub, one, src_c)?,
        F::SourceAlpha => src_a,
        F::OneMinusSourceAlpha => fb.binary(BinOp::FSub, one, src_a)?,
        F::DestinationColor => dst_c,
        F::OneMinusDestinationColor => fb.binary(BinOp::FSub, one, dst_c)?,
        F::DestinationAlpha => dst_a,
        F::OneMinusDestinationAlpha => fb.binary(BinOp::FSub, one, dst_a)?,
        F::SourceAlphaSaturated if alpha => one,
        F::SourceAlphaSaturated => {
            let inv_dst_a = fb.binary(BinOp::FSub, one, dst_a)?;
            fb.glsl(GlslOp::FMin, &[src_a, inv_dst_a])?
        }
        _ => zero,
    })
}
