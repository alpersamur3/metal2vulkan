//! Extended-range render targets: a fragment function's `float` or `half` output to an attachment
//! of one of Apple's extended-range formats held raw is written as the raw texel Metal stores, and
//! the attachment holds the format's raw texels; to a `BGR10_XR` or `BGRA10_XR` attachment, held
//! as the UNORM codes of its bits, as the codes' fractions, and to an `RGB10A8_2P_XR10` one, its
//! color plane held as `BGR10_XR`'s and its alpha plane a color attachment of its own
//! ([`fragment_outputs_to_unorm_targets_write_codes`], [`two_plane_targets_render_their_alpha_planes_past_the_last_attachment`]).
//!
//! - On every committed profile, a fragment function compiled for a pipeline with such an
//!   attachment (`rt6_fill_rgba32float`, `rt6_fill_rgba16float`) records the attachment
//!   (`StageIo::extended_range_colors`), keeps its interface variable's Metal type, declares the
//!   output variable as the raw format's unsigned components, and links: the attachment takes
//!   the raw format, a write of every raw component
//!   under a full mask and of none under an empty one, no blend, and both modules pass L3.
//! - A blended attachment the function does not write (no fragment function) links with no blend
//!   and an empty mask, as Metal leaves an unwritten attachment; one it writes is refused
//!   `NotImplemented(Format)` on every device (`lower::fragment::fetch::codes_round_the_tile`;
//!   a padded form's blend is `engine_padded_blends`'). A mask of some
//!   of `BGRA10_XR`'s channels is the mask of its fields (red and blue traded; a padded format's
//!   are its raw words, so its mask is theirs).
//!   The two-plane `_sRGB` twin's mask of its three color codes alone is its color word's, of alpha
//!   alone its alpha byte's. A blended attachment no first output writes links so whatever its form, a padded
//!   or bfloat one's too.
//! - Refused, typed: a blended attachment the function writes, a fetch of the attachment
//!   (`NotImplemented(Format)`, on every device), a mask of some of the codes one word holds
//!   (`NotImplemented(FramebufferFetch)`, on every device: their merge over an ordered read of the
//!   attachment is not built, `blended_pipelines`), an
//!   integer or a `float` output (Metal's pipeline errors, `ColorAttachment`), a fragment compiled
//!   without the pipeline's attachments (`NeedsInput(ColorWrites)`).

use super::*;
use crate::error::{Cause, DescriptorError, Error, FormatCause, MetalAnswer, Needs, RuntimeInput};
use crate::metal::ColorWriteMask;
use crate::pipeline::descriptor::ColorAttachmentDescriptor;
use crate::pipeline::link::{link, LinkInputs, RenderLinkInputs};
use crate::pipeline::lower_inputs::ExtendedRangeColor;
use crate::pipeline::relocate::relocate;
use crate::pipeline::stage_io::{IoNumeric, IoRole};
use crate::pipeline::testing::{compile, compile_with, engine_dir, fragment_inputs};
use crate::spirv::testing::{check_words_valid, spirv_dis};
use crate::vk;

/// The committed profiles of the venues: each desktop driver's and MoltenVK's.
const VENUES: [&str; 5] = [
    "amd-780m-radv",
    "intel-irisxe-rplp-anv",
    "lavapipe",
    "moltenvk-m3",
    "nvidia-rtx5080-laptop",
];

/// The three formats held raw and their forms.
const FORMATS: [(PixelFormat, ExtendedRange); 3] = [
    (
        PixelFormat::BGR10XRSRGB,
        ExtendedRange::Bgr10 { srgb: true },
    ),
    (
        PixelFormat::BGRA10XRSRGB,
        ExtendedRange::Bgra10 { srgb: true },
    ),
    (
        PixelFormat::RGB10A82PXR10SRGB,
        ExtendedRange::Planes { srgb: true },
    ),
];

fn fixture() -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join("rt6_samples.ll")) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected rt6_samples.ll: {why}"),
    }
}

fn venue(stem: &str) -> crate::device::profile::DeviceProfile {
    profile(stem).expect("committed profile")
}

/// A render pipeline of one color attachment, `pf`, written under `mask` and blended where
/// `blended` (adding the source to the destination).
fn pipeline_of(pf: PixelFormat, mask: ColorWriteMask, blended: bool) -> RenderLinkInputs {
    let mut a = ColorAttachmentDescriptor::new(pf);
    a.write_mask = mask;
    if blended {
        a.blending_enabled = true;
        a.destination_rgb_blend_factor = metal::BlendFactor::One;
        a.destination_alpha_blend_factor = metal::BlendFactor::One;
    }
    let mut r = RenderLinkInputs::new();
    r.color_attachments[0] = Some(a);
    r
}

/// The form an attachment of `pf` is held in.
fn form_of(pf: PixelFormat) -> ExtendedRange {
    ExtendedRange::of(pf).expect("an extended-range format")
}

fn render(r: &RenderLinkInputs) -> LinkInputs {
    LinkInputs::Render(Box::new(r.clone()))
}

fn is_format_refusal(e: &Error) -> bool {
    matches!(e, Error::Unsupported(u) if u.feature == Feature::Format && u.needs == Needs::NotImplemented)
}

/// The fixture's `float4` and `half4` fills compile for each format's attachment on every venue,
/// write its raw texel through an unsigned output variable, and link with the raw format (the
/// module docs).
#[test]
fn fragment_outputs_to_extended_range_targets_write_raw_texels() {
    let Some(bc) = fixture() else {
        return;
    };
    for stem in VENUES {
        let p = venue(stem);
        let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
        for (pf, form) in FORMATS {
            for entry in ["rt6_fill_rgba32float", "rt6_fill_rgba16float"] {
                for (mask, written) in [
                    (ColorWriteMask::ALL, true),
                    (ColorWriteMask::NONE, false),
                    // `BGR10_XR` has no alpha: a mask of alpha alone keeps none of its channels.
                    (ColorWriteMask::ALPHA, false),
                ] {
                    let what = format!("{stem} {entry} {pf:?} {mask:?}");
                    let r = pipeline_of(pf, mask, false);
                    let inputs = fragment_inputs(&r, &p);
                    let f = compile_with(&bc, entry, &p, &inputs)
                        .unwrap_or_else(|e| panic!("{what}: {e}"));
                    let linked = link(&[&v, &f], &render(&r), &p);
                    // A mask of alpha alone keeps some of a four-channel format's channels:
                    // `BGRA10_XR`'s alpha field, a raw component of its own, and the two-plane
                    // `_sRGB` twin's alpha byte, the second raw component beside the color word.
                    if mask == ColorWriteMask::ALPHA && !matches!(form, ExtendedRange::Bgr10 { .. })
                    {
                        let field = match form {
                            ExtendedRange::Bgra10 { .. } => vk::ColorComponentFlags::A,
                            _ => vk::ColorComponentFlags::G,
                        };
                        let l = linked.unwrap_or_else(|e| panic!("{what}: link: {e}"));
                        let a = l.graphics.as_ref().expect("graphics").color_attachments[0]
                            .expect("attachment");
                        assert_eq!(a.write_mask, field, "{what}");
                        continue;
                    }
                    let l = linked.unwrap_or_else(|e| panic!("{what}: link: {e}"));
                    assert_eq!(
                        f.interface.io.extended_range_colors,
                        BTreeMap::from([(0, ExtendedRangeColor::new(form, false))]),
                        "{what}"
                    );
                    let color = f
                        .interface
                        .io
                        .outputs
                        .iter()
                        .find(|o| {
                            matches!(
                                o.role,
                                IoRole::Color {
                                    attachment: 0,
                                    index: 0
                                }
                            )
                        })
                        .expect("color output");
                    assert_eq!(
                        (color.ty.numeric, color.ty.components),
                        (IoNumeric::Float, 4),
                        "{what}"
                    );
                    let g = l.graphics.as_ref().expect("graphics");
                    let a = g.color_attachments[0].expect("attachment");
                    use vk::ColorComponentFlags as C;
                    let raw = match form.raw_components() {
                        1 => C::R,
                        2 => C::R | C::G,
                        _ => C::R | C::G | C::B | C::A,
                    };
                    assert_eq!(a.format, form.raw_format(), "{what}");
                    assert_eq!(
                        a.write_mask,
                        if written { raw } else { C::empty() },
                        "{what}"
                    );
                    assert!(a.blend.is_none(), "{what}");
                    let words: Vec<Vec<u32>> = [&*v, &*f]
                        .iter()
                        .map(|s| {
                            let w = relocate(s, &l.table).expect("relocate");
                            check_words_valid(&w, &s.requirements, &p)
                                .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                            w
                        })
                        .collect();
                    let text = spirv_dis(&words[1]);
                    let pointer = match form.raw_components() {
                        1 => "%_ptr_Output_uint = OpTypePointer Output %uint",
                        2 => "%_ptr_Output_v2uint = OpTypePointer Output %v2uint",
                        _ => "%_ptr_Output_v4uint = OpTypePointer Output %v4uint",
                    };
                    assert!(text.contains(pointer), "{what}\n{text}");
                }
            }
        }
    }
}

/// The fixture's `float4` and `half4` fills compile for a `BGR10_XR`, a `BGRA10_XR` and an
/// `RGB10A8_2P_XR10` attachment on every venue: the function records the attachment
/// (`StageIo::extended_unorm_colors`, with `RGB10A8_2P_XR10`'s alpha plane at Vulkan's color
/// attachment 1), keeps its interface variable's Metal type, declares four `float`s, and links with
/// the UNORM image's format, Metal's mask on its channels (`BGRA10_XR`'s red and blue traded;
/// `BGR10_XR`'s and the color plane's alpha bits written with its codes) and no blend, both modules
/// passing L3; `RGB10A8_2P_XR10`'s alpha plane is an `R8_UNORM` attachment whose red the mask's
/// alpha bit keeps. Under premultiplied source-over, each format blends with Vulkan's source
/// factor one over one minus the source alpha, which `BGR10_XR` and `BGRA10_XR` read from a second
/// output the function writes, Metal's channels in the image's (every venue blends dual-source),
/// `BGR10_XR`'s alpha bits written as ones, and `RGB10A8_2P_XR10`'s color plane from its first
/// output's alpha lane, its alpha bits blended to zeros, its alpha plane blending Metal's alpha
/// equation in red; a blend reading `BGRA10_XR`'s destination alpha is refused
/// `NotImplemented(Format)`, and `RGB10A8_2P_XR10`'s naming `FormatCause::TwoPlaneBlend`.
#[test]
fn fragment_outputs_to_unorm_targets_write_codes() {
    use crate::metal::BlendFactor as F;
    use crate::pipeline::lower_inputs::{ExtendedUnormBlend, ExtendedUnormColor, FactorLane};
    use vk::BlendFactor as V;
    use vk::ColorComponentFlags as C;
    let Some(bc) = fixture() else {
        return;
    };
    let masks = [
        ColorWriteMask::ALL,
        ColorWriteMask::NONE,
        ColorWriteMask::RED,
        ColorWriteMask::BLUE.union(ColorWriteMask::GREEN),
        ColorWriteMask::ALPHA,
    ];
    for stem in VENUES {
        let p = venue(stem);
        assert!(p.fields().fragment.dual_src_blend, "{stem}");
        let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
        for pf in [
            PixelFormat::BGR10XR,
            PixelFormat::BGRA10XR,
            PixelFormat::RGB10A82PXR10,
        ] {
            let four = pf == PixelFormat::BGRA10XR;
            let planes = pf == PixelFormat::RGB10A82PXR10;
            // The write the function records: `RGB10A8_2P_XR10`'s alpha plane at Vulkan's color
            // attachment 1, past the pipeline's one.
            let recorded = |write: ExtendedUnormColor| match planes {
                true => write.with_plane(1),
                false => write,
            };
            for entry in ["rt6_fill_rgba32float", "rt6_fill_rgba16float"] {
                for mask in masks {
                    let what = format!("{stem} {entry} {pf:?} {mask:?}");
                    let r = pipeline_of(pf, mask, false);
                    let inputs = fragment_inputs(&r, &p);
                    let f = compile_with(&bc, entry, &p, &inputs)
                        .unwrap_or_else(|e| panic!("{what}: {e}"));
                    assert_eq!(
                        f.interface.io.extended_unorm_colors,
                        BTreeMap::from([(0, recorded(ExtendedUnormColor::new(pf)))]),
                        "{what}"
                    );
                    let l = link(&[&v, &f], &render(&r), &p)
                        .unwrap_or_else(|e| panic!("{what}: link: {e}"));
                    let states = &l.graphics.as_ref().expect("graphics").color_attachments;
                    assert_eq!(states.len(), 1 + usize::from(planes), "{what}");
                    let a = states[0].expect("attachment");
                    let format = match four {
                        true => vk::Format::R16G16B16A16_UNORM,
                        false => vk::Format::A2R10G10B10_UNORM_PACK32,
                    };
                    assert_eq!(a.format, format, "{what}");
                    let want = match (four, mask) {
                        (_, m) if m == ColorWriteMask::NONE => C::empty(),
                        (_, m) if m == ColorWriteMask::ALL => C::R | C::G | C::B | C::A,
                        (true, m) if m == ColorWriteMask::RED => C::B,
                        (true, m) if m == ColorWriteMask::ALPHA => C::A,
                        (true, _) => C::R | C::G,
                        (false, m) if m == ColorWriteMask::RED => C::R | C::A,
                        (false, m) if m == ColorWriteMask::ALPHA => C::empty(),
                        (false, _) => C::G | C::B | C::A,
                    };
                    assert_eq!(a.write_mask, want, "{what}");
                    assert!(a.blend.is_none(), "{what}");
                    if planes {
                        let plane = states[1].expect("the alpha plane");
                        assert_eq!(plane.format, vk::Format::R8_UNORM, "{what}");
                        let kept = match mask.contains(ColorWriteMask::ALPHA) {
                            true => C::R,
                            false => C::empty(),
                        };
                        assert_eq!(plane.write_mask, kept, "{what}");
                        assert!(plane.blend.is_none(), "{what}");
                        assert!(
                            f.interface.io.outputs.iter().any(|o| o.role
                                == IoRole::Color {
                                    attachment: 1,
                                    index: 0
                                }),
                            "{what}"
                        );
                    }
                    for s in [&*v, &*f] {
                        let w = relocate(s, &l.table).expect("relocate");
                        check_words_valid(&w, &s.requirements, &p)
                            .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                    }
                }
                // Premultiplied source-over, and destination-over, which reads the destination's
                // alpha.
                for (name, factors) in [
                    ("over", [F::One, F::OneMinusSourceAlpha]),
                    ("destination-over", [F::OneMinusDestinationAlpha, F::One]),
                ] {
                    let what = format!("{stem} {entry} {pf:?} {name}");
                    let mut r = pipeline_of(pf, ColorWriteMask::ALL, true);
                    let c = r.color_attachments[0].as_mut().expect("attachment");
                    c.source_rgb_blend_factor = factors[0];
                    c.destination_rgb_blend_factor = factors[1];
                    c.source_alpha_blend_factor = factors[0];
                    c.destination_alpha_blend_factor = factors[1];
                    let inputs = fragment_inputs(&r, &p);
                    let compiled = compile_with(&bc, entry, &p, &inputs);
                    let looped = p.fields().enabled.features.contains(
                        &crate::device::requirements::VkFeature::AttachmentFeedbackLoopLayout,
                    );
                    if planes && looped && name == "destination-over" {
                        // The destination alpha is the alpha plane's: read through the pushed
                        // elements of the attachment and its plane, where no input attachment
                        // serves, so the color plane carries no Vulkan blend.
                        use crate::pipeline::artifact::PrecisionNote;
                        use crate::pipeline::sym::{PushField, SampledType};
                        let f = compiled.unwrap_or_else(|e| panic!("{what}: {e}"));
                        let pushed = |field: PushField| {
                            f.interface
                                .push
                                .fields
                                .iter()
                                .any(|placed| placed.field == field)
                        };
                        assert!(
                            pushed(PushField::FetchedColor {
                                color: 0,
                                texels: SampledType::Float
                            }),
                            "{what}: the color fetched"
                        );
                        assert!(
                            pushed(PushField::FetchedPlane { color: 0 }),
                            "{what}: the plane"
                        );
                        assert!(
                            f.precision
                                .contains(&PrecisionNote::UnorderedFetchWithinDraw),
                            "{what}"
                        );
                        assert!(f.interface.in_place_colors.is_empty(), "{what}");
                        let l = link(&[&v, &f], &render(&r), &p)
                            .unwrap_or_else(|e| panic!("{what}: link: {e}"));
                        let states = &l.graphics.as_ref().expect("graphics").color_attachments;
                        assert!(states[0].expect("attachment").blend.is_none(), "{what}");
                        for s in [&*v, &*f] {
                            let w = relocate(s, &l.table).expect("relocate");
                            check_words_valid(&w, &s.requirements, &p)
                                .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                        }
                        continue;
                    }
                    if (four || planes) && name == "destination-over" {
                        let e = compiled.expect_err("refused");
                        assert!(is_format_refusal(&e), "{what}: {e:?}");
                        if planes {
                            assert!(
                                matches!(&e, Error::Unsupported(u)
                                    if u.cause == Some(Cause::Format(FormatCause::TwoPlaneBlend))),
                                "{what}: {e:?}"
                            );
                        }
                        continue;
                    }
                    let f = compiled.unwrap_or_else(|e| panic!("{what}: {e}"));
                    let blend = ExtendedUnormBlend::of(r.color_attachments[0].as_ref().unwrap());
                    assert_eq!(
                        f.interface.io.extended_unorm_colors,
                        BTreeMap::from([(
                            0,
                            recorded(ExtendedUnormColor::new(pf).with_blend(blend))
                        )]),
                        "{what}"
                    );
                    let l = link(&[&v, &f], &render(&r), &p)
                        .unwrap_or_else(|e| panic!("{what}: link: {e}"));
                    let states = &l.graphics.as_ref().expect("graphics").color_attachments;
                    let a = states[0].expect("attachment");
                    let b = a.blend.expect("a blend");
                    assert_eq!(b.src_color, V::ONE, "{what}");
                    let (dst, lanes) = match (four, planes, name) {
                        (true, ..) => (
                            V::ONE_MINUS_SRC1_ALPHA,
                            Some([2, 1, 0, 3].map(FactorLane::Output)),
                        ),
                        // The color plane reads the source alpha from the first output's alpha
                        // lane, its alpha bits blended to zeros.
                        (false, true, _) => (V::ONE_MINUS_SRC_ALPHA, None),
                        (false, false, "over") => (
                            V::ONE_MINUS_SRC1_ALPHA,
                            Some([0, 1, 2, 3].map(FactorLane::Output)),
                        ),
                        (false, false, _) => (V::ONE, None),
                    };
                    if planes {
                        assert_eq!((b.src_alpha, b.dst_alpha), (V::ZERO, V::ZERO), "{what}");
                        // The alpha plane: Metal's alpha equation in red.
                        let plane = states[1].expect("the alpha plane");
                        assert_eq!(plane.format, vk::Format::R8_UNORM, "{what}");
                        assert_eq!(plane.write_mask, C::R, "{what}");
                        let pb = plane.blend.expect("the alpha plane's blend");
                        assert_eq!(
                            (pb.src_color, pb.dst_color, pb.color_op),
                            (V::ONE, V::ONE_MINUS_SRC_COLOR, vk::BlendOp::ADD),
                            "{what}"
                        );
                    }
                    let mask = C::R | C::G | C::B | C::A;
                    assert_eq!(b.dst_color, dst, "{what}");
                    assert_eq!(a.write_mask, mask, "{what}");
                    assert_eq!(
                        f.interface.io.rotated_factors.get(&0).copied(),
                        lanes,
                        "{what}"
                    );
                    for s in [&*v, &*f] {
                        let w = relocate(s, &l.table).expect("relocate");
                        check_words_valid(&w, &s.requirements, &p)
                            .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                    }
                }
            }
        }
    }
}

/// A bfloat attachment (`R16Bfloat`, `RG16Bfloat`, `RGBA16Bfloat`) takes the fixture's `float4`
/// and `half4` fills on every venue at either `textureWriteRoundingMode`: the function records
/// the attachment with the mode's rounding (`ExtendedRangeColor::nearest_even`), declares the raw
/// format's unsigned components, and links with the raw format, a write of the format's raw
/// components under a full mask and of none under an empty one, both modules passing L3. A
/// function compiled at the other mode does not link (`NeedsInput(ColorWrites)`). A blend is
/// Metal's pipeline error (`InvalidDescriptor(ColorAttachment)`: Metal's pipeline validation
/// asserts that the format is not blendable), in the function's translation and at link, with no
/// fragment function too.
#[test]
fn fragment_outputs_to_bfloat_targets_write_raw_codes() {
    let Some(bc) = fixture() else {
        return;
    };
    use crate::metal::TextureWriteRoundingMode as Mode;
    let forms = [
        (PixelFormat::R16Bfloat, ExtendedRange::R16Bfloat),
        (PixelFormat::RG16Bfloat, ExtendedRange::Rg16Bfloat),
        (PixelFormat::RGBA16Bfloat, ExtendedRange::Rgba16Bfloat),
    ];
    for stem in VENUES {
        let p = venue(stem);
        let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
        for (pf, form) in forms {
            for entry in ["rt6_fill_rgba32float", "rt6_fill_rgba16float"] {
                for (mode, other) in [
                    (Mode::TowardZero, Mode::NearestEven),
                    (Mode::NearestEven, Mode::TowardZero),
                ] {
                    for (mask, written) in
                        [(ColorWriteMask::ALL, true), (ColorWriteMask::NONE, false)]
                    {
                        let what = format!("{stem} {entry} {pf:?} {mode:?} {mask:?}");
                        let mut r = pipeline_of(pf, mask, false);
                        r.texture_write_rounding_mode = mode;
                        let f = compile_with(&bc, entry, &p, &fragment_inputs(&r, &p))
                            .unwrap_or_else(|e| panic!("{what}: {e}"));
                        let write = f.interface.io.extended_range_colors.get(&0).copied();
                        assert_eq!(
                            write,
                            Some(ExtendedRangeColor::new(form, false).with_rounding(mode)),
                            "{what}"
                        );
                        assert_eq!(
                            write.map(|w| w.nearest_even),
                            Some(mode == Mode::NearestEven),
                            "{what}"
                        );
                        let l = link(&[&v, &f], &render(&r), &p)
                            .unwrap_or_else(|e| panic!("{what}: link: {e}"));
                        let g = l.graphics.as_ref().expect("graphics");
                        let a = g.color_attachments[0].expect("attachment");
                        use vk::ColorComponentFlags as C;
                        let raw = match form.raw_components() {
                            1 => C::R,
                            2 => C::R | C::G,
                            _ => C::R | C::G | C::B | C::A,
                        };
                        assert_eq!(a.format, form.raw_format(), "{what}");
                        assert_eq!(
                            a.write_mask,
                            if written { raw } else { C::empty() },
                            "{what}"
                        );
                        assert!(a.blend.is_none(), "{what}");
                        let words: Vec<Vec<u32>> = [&*v, &*f]
                            .iter()
                            .map(|s| {
                                let w = relocate(s, &l.table).expect("relocate");
                                check_words_valid(&w, &s.requirements, &p)
                                    .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                                w
                            })
                            .collect();
                        let text = spirv_dis(&words[1]);
                        let pointer = match form.raw_components() {
                            1 => "%_ptr_Output_uint = OpTypePointer Output %uint",
                            2 => "%_ptr_Output_v2uint = OpTypePointer Output %v2uint",
                            _ => "%_ptr_Output_v4uint = OpTypePointer Output %v4uint",
                        };
                        assert!(text.contains(pointer), "{what}\n{text}");
                        // The function of the other mode's pipeline.
                        let mut o = r.clone();
                        o.texture_write_rounding_mode = other;
                        let e = link(&[&v, &f], &render(&o), &p).expect_err(&what);
                        assert!(
                            matches!(e, Error::NeedsInput(RuntimeInput::ColorWrites)),
                            "{what} at {other:?}: {e}"
                        );
                    }
                }
            }
            // Blended: Metal's pipeline error, in the lowering and at link, with no fragment
            // function too.
            let what = format!("{stem} {pf:?} blended");
            let invalid = Error::InvalidDescriptor(DescriptorError::ColorAttachment {
                index: 0,
                metal: MetalAnswer::EndsProcess,
            });
            let r = pipeline_of(pf, ColorWriteMask::ALL, true);
            for entry in ["rt6_fill_rgba32float", "rt6_fill_rgba16float"] {
                let e = compile_with(&bc, entry, &p, &fragment_inputs(&r, &p)).expect_err(&what);
                assert_eq!(e, invalid, "{what} {entry}");
            }
            let e = link(&[&v], &render(&r), &p).expect_err(&what);
            assert_eq!(e, invalid, "{what}, unwritten");
            // The negative control: the same pipeline unblended, unwritten, leaves the attachment
            // as Metal leaves an unwritten one, no blend and an empty mask.
            let r = pipeline_of(pf, ColorWriteMask::ALL, false);
            let l =
                link(&[&v], &render(&r), &p).unwrap_or_else(|e| panic!("{what}, unwritten: {e}"));
            let a =
                l.graphics.as_ref().expect("graphics").color_attachments[0].expect("attachment");
            assert_eq!(a.format, form.raw_format(), "{what}, unwritten");
            assert!(
                a.write_mask.is_empty() && a.blend.is_none(),
                "{what}, unwritten"
            );
        }
    }
}

/// A padded attachment (`R10Unorm_X6`, `RG10Unorm_X12`, and their `_sRGB` twins, the store's code
/// through the twin's table) links under every write mask, the fixture's `float4` fill writing the
/// raw words its mask keeps: a channel is a raw word, and one the mask leaves out keeps the word
/// the pass loaded. Each module passes L3. Blended but unwritten (no fragment function, and
/// `RGB10A2Unorm_sRGB` among them), the attachment takes no blend and an empty mask, as Metal
/// leaves an unwritten attachment, where link's format table refused the blend before.
#[test]
fn padded_targets_write_the_words_their_mask_keeps() {
    let Some(bc) = fixture() else {
        return;
    };
    use vk::ColorComponentFlags as C;
    for stem in VENUES {
        let p = venue(stem);
        let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
        for (pf, form) in [
            (PixelFormat::R10UnormX6, ExtendedRange::R10X6),
            (PixelFormat::RG10UnormX12, ExtendedRange::Rg10X12),
            (PixelFormat::R10UnormX6SRGB, ExtendedRange::R10X6Srgb),
            (PixelFormat::RG10UnormX12SRGB, ExtendedRange::Rg10X12Srgb),
        ] {
            let channels = match form.raw_components() {
                1 => C::R,
                _ => C::R | C::G,
            };
            for (mask, kept) in [
                (ColorWriteMask::ALL, C::R | C::G),
                (ColorWriteMask::NONE, C::empty()),
                (ColorWriteMask::RED, C::R),
                (ColorWriteMask::GREEN, C::G),
                (ColorWriteMask::RED.union(ColorWriteMask::BLUE), C::R),
                (ColorWriteMask::ALPHA, C::empty()),
            ] {
                let what = format!("{stem} {pf:?} {mask:?}");
                let r = pipeline_of(pf, mask, false);
                let f = compile_with(&bc, "rt6_fill_rgba32float", &p, &fragment_inputs(&r, &p))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let l = link(&[&v, &f], &render(&r), &p)
                    .unwrap_or_else(|e| panic!("{what}: link: {e}"));
                let g = l.graphics.as_ref().expect("graphics");
                let a = g.color_attachments[0].expect("attachment");
                assert_eq!(a.format, form.raw_format(), "{what}");
                assert_eq!(a.write_mask, kept & channels, "{what}");
                for s in [&*v, &*f] {
                    let w = relocate(s, &l.table).expect("relocate");
                    check_words_valid(&w, &s.requirements, &p)
                        .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                }
            }
        }
        for (pf, form) in [
            (PixelFormat::R10UnormX6, ExtendedRange::R10X6),
            (PixelFormat::RG10UnormX12, ExtendedRange::Rg10X12),
            (PixelFormat::RGB10A2UnormSRGB, ExtendedRange::Rgb10A2Srgb),
        ] {
            let what = format!("{stem} {pf:?} blended, unwritten");
            let r = pipeline_of(pf, ColorWriteMask::ALL, true);
            let l = link(&[&v], &render(&r), &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let a =
                l.graphics.as_ref().expect("graphics").color_attachments[0].expect("attachment");
            assert_eq!(a.format, form.raw_format(), "{what}");
            assert!(a.write_mask.is_empty() && a.blend.is_none(), "{what}");
        }
    }
}

/// What the module docs list as refused is refused, typed.
#[test]
fn unmodelled_extended_range_targets_are_refused() {
    let Some(bc) = fixture() else {
        return;
    };
    for stem in ["lavapipe", "moltenvk-m3"] {
        let p = venue(stem);
        let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
        for (pf, _) in FORMATS {
            let what = format!("{stem} {pf:?}");
            // Blended: refused on every device, whichever form it fetches in.
            let r = pipeline_of(pf, ColorWriteMask::ALL, true);
            match compile_with(&bc, "rt6_fill_rgba32float", &p, &fragment_inputs(&r, &p)) {
                Err(e) => assert!(is_format_refusal(&e), "{what} blended: {e}"),
                Ok(a) => panic!("{what} blended: made, {:?}", a.precision),
            }
            // Blended but not written (no fragment function): the draw leaves the attachment as
            // it is, as Metal leaves an unwritten one, so it takes no blend and an empty mask,
            // under any descriptor mask. Before, link's format table refused the blend.
            for mask in [ColorWriteMask::ALL, ColorWriteMask::RED] {
                let r = pipeline_of(pf, mask, true);
                let l = link(&[&v], &render(&r), &p)
                    .unwrap_or_else(|e| panic!("{what} blended, unwritten: {e}"));
                let a = l.graphics.as_ref().expect("graphics").color_attachments[0]
                    .expect("attachment");
                assert_eq!(a.format, form_of(pf).raw_format(), "{what}");
                assert!(a.write_mask.is_empty(), "{what} blended, unwritten");
                assert!(a.blend.is_none(), "{what} blended, unwritten");
            }
            // A mask of some channels: `BGRA10_XR`'s and its twin's fields are their own raw
            // components (blue, green, red, alpha), so the mask is theirs, red and blue traded;
            // a mask of some of the codes one word holds is refused.
            let r = pipeline_of(pf, ColorWriteMask::RED, false);
            let f = compile_with(&bc, "rt6_fill_rgba32float", &p, &fragment_inputs(&r, &p))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let linked = link(&[&v, &f], &render(&r), &p);
            match form_of(pf) {
                ExtendedRange::Bgra10 { .. } => {
                    let l = linked.unwrap_or_else(|e| panic!("{what} red mask: {e}"));
                    let a = l.graphics.as_ref().expect("graphics").color_attachments[0]
                        .expect("attachment");
                    assert_eq!(a.write_mask, vk::ColorComponentFlags::B, "{what} red mask");
                    let r =
                        pipeline_of(pf, ColorWriteMask::BLUE.union(ColorWriteMask::ALPHA), false);
                    let f = compile_with(&bc, "rt6_fill_rgba32float", &p, &fragment_inputs(&r, &p))
                        .unwrap_or_else(|e| panic!("{what}: {e}"));
                    let l = link(&[&v, &f], &render(&r), &p)
                        .unwrap_or_else(|e| panic!("{what} blue and alpha mask: {e}"));
                    let a = l.graphics.as_ref().expect("graphics").color_attachments[0]
                        .expect("attachment");
                    assert_eq!(
                        a.write_mask,
                        vk::ColorComponentFlags::R | vk::ColorComponentFlags::A,
                        "{what} blue and alpha mask"
                    );
                }
                form => {
                    // Their merge over an ordered read of the attachment is not built.
                    match linked.expect_err(&what) {
                        Error::Unsupported(u) => assert_eq!(
                            (u.feature, u.needs),
                            (Feature::FramebufferFetch, Needs::NotImplemented),
                            "{what} red mask"
                        ),
                        e => panic!("{what} red mask: {e}"),
                    }
                    // The two-plane forms' three color codes alone are the color word, the
                    // first raw component.
                    if let ExtendedRange::Planes { .. } = form {
                        let rgb = ColorWriteMask::RED
                            .union(ColorWriteMask::GREEN)
                            .union(ColorWriteMask::BLUE);
                        let r = pipeline_of(pf, rgb, false);
                        let f =
                            compile_with(&bc, "rt6_fill_rgba32float", &p, &fragment_inputs(&r, &p))
                                .unwrap_or_else(|e| panic!("{what}: {e}"));
                        let l = link(&[&v, &f], &render(&r), &p)
                            .unwrap_or_else(|e| panic!("{what} color mask: {e}"));
                        let a = l.graphics.as_ref().expect("graphics").color_attachments[0]
                            .expect("attachment");
                        assert_eq!(
                            a.write_mask,
                            vk::ColorComponentFlags::R,
                            "{what} color mask"
                        );
                    }
                }
            }
            // Metal's pipeline errors: an integer output, a `float` output to a format of
            // three or four channels.
            let r = pipeline_of(pf, ColorWriteMask::ALL, false);
            for entry in ["rt6_fill_rgba8uint", "rt6_fill_r32float"] {
                let f = compile_with(&bc, entry, &p, &fragment_inputs(&r, &p))
                    .unwrap_or_else(|e| panic!("{what} {entry}: {e}"));
                let e = link(&[&v, &f], &render(&r), &p).expect_err(&what);
                assert!(
                    matches!(
                        e,
                        Error::InvalidDescriptor(DescriptorError::ColorAttachment {
                            index: 0,
                            metal: MetalAnswer::NilWithError,
                        })
                    ),
                    "{what} {entry}: {e}"
                );
            }
            // Compiled without the pipeline's attachments.
            let f = compile(&bc, "rt6_fill_rgba32float", &p).expect("fragment");
            let e = link(&[&v, &f], &render(&r), &p).expect_err(&what);
            assert!(
                matches!(e, Error::NeedsInput(RuntimeInput::ColorWrites)),
                "{what} standalone: {e}"
            );
        }
    }
    // A framebuffer fetch of such an attachment (`exf_fetch_blend` reads `float4 [[color(0)]]`
    // and writes color 0 unblended), on lavapipe, which reads it through a pushed texture
    // (`lower::fragment::color`): refused, as on every device; compiled without the pipeline's
    // attachments, link refuses the attachment's format the same way.
    let Ok(fetch) = llvm_assemble(&engine_dir().join("exf_fetch_blend.ll")) else {
        return;
    };
    let p = venue("lavapipe");
    let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
    for (pf, _) in FORMATS {
        let what = format!("{pf:?} fetch");
        let r = pipeline_of(pf, ColorWriteMask::ALL, false);
        match compile_with(&fetch, "exf_fetch_blend", &p, &fragment_inputs(&r, &p)) {
            Err(e) => assert!(is_format_refusal(&e), "{what}: {e}"),
            Ok(_) => panic!("{what}: made"),
        }
        let f = compile(&fetch, "exf_fetch_blend", &p).expect("fragment");
        let e = link(&[&v, &f], &render(&r), &p).expect_err(&what);
        assert!(is_format_refusal(&e), "{what} standalone: {e}");
    }
}

/// Two `RGB10A8_2P_XR10` attachments, 0 and 2, beside an `RGBA8Unorm` attachment 1, under
/// `color_groups`' `cg_five` (colors 0 to 4, its colors 3 and 4 stored nowhere), on every venue:
/// the function records each with its alpha plane at Vulkan's color attachments 3 and 4, in index
/// order past the last attachment (`metal::format::second_plane_attachments`), and writes an
/// output at each; link gives the planes `R8_UNORM` states there whose red the mask's alpha bit
/// keeps, attachment 0's blended by Metal's alpha equation under premultiplied source-over and
/// attachment 2's unblended, and both modules pass L3. Refused, typed: more than one raster sample
/// (`FormatCause::TwoPlaneSamples`, at link), a plane past the device's `maxColorAttachments` (an
/// `RGB10A8_2P_XR10` attachment at the last index, at link), and a blend reading the destination
/// alpha (destination-over, `FormatCause::TwoPlaneBlend`, in the lowering).
#[test]
fn two_plane_targets_render_their_alpha_planes_past_the_last_attachment() {
    use crate::device::requirements::VkLimit;
    use crate::error::Capability;
    use crate::metal::BlendFactor as F;
    use crate::pipeline::lower_inputs::{ExtendedUnormBlend, ExtendedUnormColor};
    use vk::BlendFactor as V;
    use vk::ColorComponentFlags as C;
    let groups = match llvm_assemble(&engine_dir().join("color_groups.ll")) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected color_groups.ll: {why}"),
    };
    let two = PixelFormat::RGB10A82PXR10;
    // Blended by `factors`, source and destination, in both terms.
    let blended = |factors: [F; 2]| {
        let mut a = ColorAttachmentDescriptor::new(two);
        a.blending_enabled = true;
        a.source_rgb_blend_factor = factors[0];
        a.source_alpha_blend_factor = factors[0];
        a.destination_rgb_blend_factor = factors[1];
        a.destination_alpha_blend_factor = factors[1];
        a
    };
    let over = blended([F::One, F::OneMinusSourceAlpha]);
    let mut r = RenderLinkInputs::new();
    r.color_attachments[0] = Some(over);
    r.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    r.color_attachments[2] = Some(ColorAttachmentDescriptor::new(two));
    // `cg_five`'s colors the pipeline has no attachment for are stored nowhere, as
    // `Device::compile_render_pipeline` asks.
    let inputs = |r: &RenderLinkInputs, p: &crate::device::profile::DeviceProfile| {
        let mut inputs = fragment_inputs(r, p);
        inputs.unattached_colors = (0..5u32)
            .filter(|&c| r.color_attachments[c as usize].is_none())
            .collect();
        inputs
    };
    let is_cause = |e: &Error, cause: FormatCause| matches!(e, Error::Unsupported(u) if u.cause == Some(Cause::Format(cause)));
    for stem in VENUES {
        let p = venue(stem);
        let v = compile(&groups, "cg_cover", &p).expect("vertex");
        let f = compile_with(&groups, "cg_five", &p, &inputs(&r, &p))
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let io = &f.interface.io;
        assert_eq!(
            io.extended_unorm_colors,
            BTreeMap::from([
                (
                    0,
                    ExtendedUnormColor::new(two)
                        .with_blend(ExtendedUnormBlend::of(&over))
                        .with_plane(3)
                ),
                (2, ExtendedUnormColor::new(two).with_plane(4)),
            ]),
            "{stem}"
        );
        assert_eq!(io.unattached_colors, [3, 4], "{stem}");
        for place in [3, 4] {
            assert!(
                io.outputs.iter().any(|o| o.role
                    == IoRole::Color {
                        attachment: place,
                        index: 0
                    }),
                "{stem}: the alpha plane at {place}"
            );
        }
        let l = link(&[&v, &f], &render(&r), &p).unwrap_or_else(|e| panic!("{stem}: link: {e}"));
        let states = &l.graphics.as_ref().expect("graphics").color_attachments;
        assert_eq!(states.len(), 5, "{stem}");
        let state = |at: usize| states[at].unwrap_or_else(|| panic!("{stem}: attachment {at}"));
        assert_eq!(
            state(0)
                .blend
                .map(|b| (b.dst_color, b.src_alpha, b.dst_alpha)),
            Some((V::ONE_MINUS_SRC_ALPHA, V::ZERO, V::ZERO)),
            "{stem}"
        );
        assert_eq!(state(1).format, vk::Format::R8G8B8A8_UNORM, "{stem}");
        assert_eq!(
            state(2).format,
            vk::Format::A2R10G10B10_UNORM_PACK32,
            "{stem}"
        );
        assert!(state(2).blend.is_none(), "{stem}");
        for (at, blend) in [
            (3, Some((V::ONE, V::ONE_MINUS_SRC_COLOR, vk::BlendOp::ADD))),
            (4, None),
        ] {
            let plane = state(at);
            assert_eq!(plane.format, vk::Format::R8_UNORM, "{stem} {at}");
            assert_eq!(plane.write_mask, C::R, "{stem} {at}");
            assert_eq!(
                plane.blend.map(|b| (b.src_color, b.dst_color, b.color_op)),
                blend,
                "{stem} {at}"
            );
        }
        for s in [&*v, &*f] {
            let w = relocate(s, &l.table).expect("relocate");
            check_words_valid(&w, &s.requirements, &p)
                .unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        }
        // More than one raster sample: the alpha plane is an image of one sample.
        let mut multisampled = r.clone();
        multisampled.raster_sample_count = 4;
        let e = link(&[&v, &f], &render(&multisampled), &p).expect_err(stem);
        assert!(is_cause(&e, FormatCause::TwoPlaneSamples), "{stem}: {e}");
        // A plane past the device's color attachments.
        let max = p.fields().limits.max_color_attachments;
        let mut last = RenderLinkInputs::new();
        last.color_attachments[max as usize - 1] = Some(ColorAttachmentDescriptor::new(two));
        let f = compile_with(&groups, "cg_five", &p, &inputs(&last, &p))
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        match link(&[&v, &f], &render(&last), &p) {
            Err(Error::Unsupported(u)) => assert_eq!(
                u.needs,
                Needs::AnyOf(vec![vec![Capability::Limit {
                    limit: VkLimit::MaxColorAttachments,
                    required: u64::from(max) + 1,
                    available: u64::from(max),
                }]]),
                "{stem}"
            ),
            other => panic!("{stem}: a plane past the attachments: {other:?}"),
        }
        // Destination-over reads the destination alpha, which the alpha plane holds.
        let mut under = r.clone();
        under.color_attachments[0] = Some(blended([F::OneMinusDestinationAlpha, F::One]));
        let looped = p
            .fields()
            .enabled
            .features
            .contains(&crate::device::requirements::VkFeature::AttachmentFeedbackLoopLayout);
        match compile_with(&groups, "cg_five", &p, &inputs(&under, &p)) {
            // Past the attachment feedback loop's fetches: the plane's element is pushed.
            Ok(_) => assert!(looped, "{stem}: destination-over without the feedback loop"),
            Err(e) => {
                assert!(!looped, "{stem}: {e}");
                assert!(is_cause(&e, FormatCause::TwoPlaneBlend), "{stem}: {e}");
            }
        }
    }
}

/// Uncovered RGB blends on `RGB10A8_2P_XR10` (such as Core Animation's clip-mask multiply
/// `DestinationColor`/`Zero`, `DestinationOver`, `SourceAtop`, `Screen`, `ReverseSubtract`,
/// `Min`, and `Max`) and `BGR10_XR` lower in the fragment shader over a read of the destination:
/// in place and in primitive order through input attachments, where
/// `VkFeature::RasterizationOrderColorAttachmentAccess` is enabled AND the color plane (plus the
/// alpha plane when reading destination alpha) is in `LoweringInputs::input_attachments`; else,
/// on a device with `VkFeature::AttachmentFeedbackLoopLayout` (dynamic renderings, no input
/// attachments, Turnip on Adreno 7xx), through the pushed elements of the color and its plane
/// (`PushField::FetchedColor`, `PushField::FetchedPlane`), ordered between draws alone.
///
/// Refused: a device with neither (a profile without the feedback loop and no input
/// attachments, or an alpha plane past `IN_PLACE_COLORS`, or without the ordering feature),
/// and arrayed fetches. Devices lacking the ordering feature can still multiply a two-plane
/// target using fixed-function blending.
#[test]
fn uncovered_two_plane_and_bgr10_blends_require_ordered_input_attachments() {
    use crate::device::requirements::VkFeature;
    use crate::metal::{BlendFactor as F, BlendOperation as O};
    use crate::pipeline::artifact::PrecisionNote;
    use crate::pipeline::sym::{PushField, ResourceKind};
    use vk::BlendFactor as V;
    use vk::ColorComponentFlags as C;
    let Some(bc) = fixture() else {
        return;
    };
    let cases = [
        (
            "multiply",
            F::DestinationColor,
            F::Zero,
            O::Add,
            false,
            (V::DST_COLOR, V::ZERO, vk::BlendOp::ADD),
        ),
        (
            "screen",
            F::One,
            F::OneMinusSourceColor,
            O::Add,
            false,
            (V::ONE, V::ONE_MINUS_SRC_COLOR, vk::BlendOp::ADD),
        ),
        (
            "destination-over",
            F::OneMinusDestinationAlpha,
            F::One,
            O::Add,
            true,
            (V::ONE_MINUS_DST_COLOR, V::ONE, vk::BlendOp::ADD),
        ),
        (
            "source-atop",
            F::DestinationAlpha,
            F::OneMinusSourceAlpha,
            O::Add,
            true,
            (V::DST_COLOR, V::ONE_MINUS_SRC_COLOR, vk::BlendOp::ADD),
        ),
        (
            "reverse-subtract",
            F::One,
            F::One,
            O::ReverseSubtract,
            false,
            (V::ONE, V::ONE, vk::BlendOp::REVERSE_SUBTRACT),
        ),
        (
            "xor",
            F::OneMinusDestinationAlpha,
            F::OneMinusSourceAlpha,
            O::Add,
            true,
            (
                V::ONE_MINUS_DST_COLOR,
                V::ONE_MINUS_SRC_COLOR,
                vk::BlendOp::ADD,
            ),
        ),
        (
            "source-alpha-saturated",
            F::SourceAlphaSaturated,
            F::One,
            O::Add,
            true,
            (V::ONE, V::ONE, vk::BlendOp::ADD),
        ),
    ];

    // 1. Ordered profile (`lavapipe`, which enables `RasterizationOrderColorAttachmentAccess`)
    //    with `input_attachments` populated for WebKit/CA's 3-attachment pass
    //    `[RGB10A8_2P_XR10, RGBA16Float, R32Float]` (alpha plane at attachment 3 < 4).
    let ordered = venue("lavapipe");
    assert!(
        ordered
            .fields()
            .enabled
            .features
            .contains(&VkFeature::RasterizationOrderColorAttachmentAccess),
        "lavapipe enables RasterizationOrderColorAttachmentAccess"
    );
    let v_ordered = compile(&bc, "rt6_fill_vertex", &ordered).expect("vertex");
    for (name, src, dst, op, needs_alpha, want_plane_blend) in cases {
        let mut r = RenderLinkInputs::new();
        let mut c0 = ColorAttachmentDescriptor::new(PixelFormat::RGB10A82PXR10);
        c0.blending_enabled = true;
        c0.source_rgb_blend_factor = src;
        c0.destination_rgb_blend_factor = dst;
        c0.rgb_blend_operation = op;
        c0.source_alpha_blend_factor = src;
        c0.destination_alpha_blend_factor = dst;
        c0.alpha_blend_operation = op;
        r.color_attachments[0] = Some(c0);
        r.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float));
        r.color_attachments[2] = Some(ColorAttachmentDescriptor::new(PixelFormat::R32Float));

        let mut inputs = fragment_inputs(&r, &ordered);
        inputs.input_attachments =
            crate::pipeline::color_writes::input_attachments(&r.color_attachments, false, &ordered);
        let f = compile_with(&bc, "rt6_fill_rgba16float", &ordered, &inputs)
            .unwrap_or_else(|e| panic!("ordered {name}: {e}"));
        assert_eq!(f.interface.in_place_colors, [0u32], "ordered {name}");
        assert!(
            !f.interface.push.fields.iter().any(|p| matches!(
                p.field,
                PushField::FetchedColor { .. } | PushField::FetchedPlane { .. }
            )),
            "ordered {name}: reads strictly via input attachments, not sampled heap/set 2"
        );
        assert!(
            !f.precision
                .contains(&PrecisionNote::UnorderedFetchWithinDraw),
            "ordered {name}: primitive-order reads are guaranteed"
        );
        let has_input = |slot: u32| {
            f.interface
                .descriptors
                .iter()
                .any(|desc| desc.slot.kind == ResourceKind::InputAttachment(slot))
        };
        assert!(has_input(0), "ordered {name}: color plane input attachment");
        assert_eq!(
            has_input(3),
            needs_alpha,
            "ordered {name}: alpha plane input attachment"
        );
        let l = link(&[&v_ordered, &f], &render(&r), &ordered)
            .unwrap_or_else(|e| panic!("ordered {name} link: {e}"));
        let states = &l.graphics.as_ref().expect("graphics").color_attachments;
        assert_eq!(states.len(), 4, "ordered {name}");
        let s0 = states[0].expect("color 0");
        assert!(s0.blend.is_none(), "ordered {name}: shader-blended");
        assert_eq!(s0.write_mask, C::R | C::G | C::B | C::A, "ordered {name}");
        let sp = states[3].expect("alpha plane at 3");
        assert_eq!(sp.format, vk::Format::R8_UNORM, "ordered {name}");
        assert_eq!(sp.write_mask, C::R, "ordered {name}");
        let pb = sp.blend.expect("alpha plane blend");
        assert_eq!(
            (pb.src_color, pb.dst_color, pb.color_op),
            want_plane_blend,
            "ordered {name}"
        );
        for s in [&*v_ordered, &*f] {
            let w = relocate(s, &l.table).expect("relocate");
            check_words_valid(&w, &s.requirements, &ordered)
                .unwrap_or_else(|e| panic!("ordered {name} L3: {e}"));
        }

        // Without `input_attachments` (dynamic rendering / feedback-loop path, or `bare` pass), a
        // profile with `AttachmentFeedbackLoopLayout` reads the destination through the pushed
        // elements of the attachment and (where the blend reads destination alpha) its plane;
        // one without it, even with `RasterizationOrderColorAttachmentAccess`, stays refused.
        let bare_inputs = fragment_inputs(&r, &ordered);
        let f = compile_with(&bc, "rt6_fill_rgba16float", &ordered, &bare_inputs)
            .unwrap_or_else(|e| panic!("bare {name}: {e}"));
        assert!(f.interface.in_place_colors.is_empty(), "bare {name}");
        assert!(
            f.precision
                .contains(&PrecisionNote::UnorderedFetchWithinDraw),
            "bare {name}: ordered between draws alone"
        );
        let pushed = |field: PushField| {
            f.interface
                .push
                .fields
                .iter()
                .any(|placed| placed.field == field)
        };
        assert!(
            pushed(PushField::FetchedColor {
                color: 0,
                texels: crate::pipeline::sym::SampledType::Float
            }),
            "bare {name}: the color is fetched"
        );
        assert_eq!(
            pushed(PushField::FetchedPlane { color: 0 }),
            needs_alpha,
            "bare {name}: the alpha plane is fetched where the blend reads it"
        );
        let l = link(&[&v_ordered, &f], &render(&r), &ordered)
            .unwrap_or_else(|e| panic!("bare {name} link: {e}"));
        let states = &l.graphics.as_ref().expect("graphics").color_attachments;
        assert!(states[0].expect("color 0").blend.is_none(), "bare {name}");
        for s in [&*v_ordered, &*f] {
            let w = relocate(s, &l.table).expect("relocate");
            check_words_valid(&w, &s.requirements, &ordered)
                .unwrap_or_else(|e| panic!("bare {name} L3: {e}"));
        }
        let no_loop = crate::pipeline::testing::profile_without(
            "lavapipe",
            &[VkFeature::AttachmentFeedbackLoopLayout],
        )
        .expect("lavapipe without the feedback loop");
        let e = compile_with(
            &bc,
            "rt6_fill_rgba16float",
            &no_loop,
            &fragment_inputs(&r, &no_loop),
        )
        .expect_err("without the loop or input_attachments must refuse");
        assert!(
            matches!(&e, Error::Unsupported(u)
                if u.cause == Some(Cause::Format(FormatCause::TwoPlaneBlend))),
            "no loop {name}: {e:?}"
        );

        // With arrayed fetch on color 0, input attachments cannot serve it: must stay refused.
        let mut arrayed_inputs = inputs.clone();
        arrayed_inputs.arrayed_fetches.insert(0);
        let e = compile_with(&bc, "rt6_fill_rgba16float", &ordered, &arrayed_inputs)
            .expect_err("arrayed fetch must refuse");
        assert!(
            matches!(&e, Error::Unsupported(u)
                if u.cause == Some(Cause::Format(FormatCause::TwoPlaneBlend))),
            "arrayed {name}: {e:?}"
        );
    }

    // 2. When 4 color attachments push the alpha plane to attachment 4 (`>= IN_PLACE_COLORS`),
    //    blends that read destination alpha MUST refuse, while blends that only read RGB succeed.
    {
        let mut r = RenderLinkInputs::new();
        r.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGB10A82PXR10));
        r.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float));
        r.color_attachments[2] = Some(ColorAttachmentDescriptor::new(PixelFormat::R32Float));
        r.color_attachments[3] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));

        let mut dst_over = r.clone();
        let c0 = dst_over.color_attachments[0].as_mut().unwrap();
        c0.blending_enabled = true;
        c0.source_rgb_blend_factor = F::OneMinusDestinationAlpha;
        c0.destination_rgb_blend_factor = F::One;
        c0.source_alpha_blend_factor = F::OneMinusDestinationAlpha;
        c0.destination_alpha_blend_factor = F::One;
        let mut inputs = fragment_inputs(&dst_over, &ordered);
        inputs.input_attachments = crate::pipeline::color_writes::input_attachments(
            &dst_over.color_attachments,
            false,
            &ordered,
        );
        // Past `IN_PLACE_COLORS` no input attachment holds the plane: on a device with the
        // attachment feedback loop its element is pushed and read at the pixel; without it, the
        // blend stays refused.
        let f = compile_with(&bc, "rt6_fill_rgba16float", &ordered, &inputs)
            .expect("alpha plane past IN_PLACE_COLORS is fetched through its pushed element");
        assert!(
            f.interface
                .push
                .fields
                .iter()
                .any(|placed| placed.field == PushField::FetchedPlane { color: 0 }),
            "plane-4 destination-over"
        );
        let no_loop = crate::pipeline::testing::profile_without(
            "lavapipe",
            &[VkFeature::AttachmentFeedbackLoopLayout],
        )
        .expect("lavapipe without the feedback loop");
        let mut no_loop_inputs = fragment_inputs(&dst_over, &no_loop);
        no_loop_inputs.input_attachments = crate::pipeline::color_writes::input_attachments(
            &dst_over.color_attachments,
            false,
            &no_loop,
        );
        let e = compile_with(&bc, "rt6_fill_rgba16float", &no_loop, &no_loop_inputs)
            .expect_err("alpha plane past IN_PLACE_COLORS without the loop must refuse");
        assert!(
            matches!(&e, Error::Unsupported(u)
                if u.cause == Some(Cause::Format(FormatCause::TwoPlaneBlend))),
            "plane-4 destination-over: {e:?}"
        );

        let mut mul = r.clone();
        let c0 = mul.color_attachments[0].as_mut().unwrap();
        c0.blending_enabled = true;
        c0.source_rgb_blend_factor = F::DestinationColor;
        c0.destination_rgb_blend_factor = F::Zero;
        c0.source_alpha_blend_factor = F::DestinationColor;
        c0.destination_alpha_blend_factor = F::Zero;
        let mut inputs = fragment_inputs(&mul, &ordered);
        inputs.input_attachments = crate::pipeline::color_writes::input_attachments(
            &mul.color_attachments,
            false,
            &ordered,
        );
        let f = compile_with(&bc, "rt6_fill_rgba16float", &ordered, &inputs)
            .expect("plane-4 multiply reads only color 0");
        let l = link(&[&v_ordered, &f], &render(&mul), &ordered).expect("plane-4 multiply link");
        let w = relocate(&f, &l.table).expect("relocate");
        check_words_valid(&w, &f.requirements, &ordered).expect("plane-4 multiply L3");
    }

    // 3. Profile WITHOUT `RasterizationOrderColorAttachmentAccess` (`moltenvk-m3`): even WITH
    //    `input_attachments` populated, shader blending MUST refuse because overlapping fragments
    //    within a draw are unordered.
    let unordered = venue("moltenvk-m3");
    assert!(
        !unordered
            .fields()
            .enabled
            .features
            .contains(&VkFeature::RasterizationOrderColorAttachmentAccess),
        "moltenvk-m3 lacks RasterizationOrderColorAttachmentAccess"
    );
    for (name, src, dst, op, _, _) in cases {
        let mut r = pipeline_of(PixelFormat::RGB10A82PXR10, ColorWriteMask::ALL, true);
        let c = r.color_attachments[0].as_mut().unwrap();
        c.source_rgb_blend_factor = src;
        c.destination_rgb_blend_factor = dst;
        c.rgb_blend_operation = op;
        c.source_alpha_blend_factor = src;
        c.destination_alpha_blend_factor = dst;
        c.alpha_blend_operation = op;
        let mut inputs = fragment_inputs(&r, &unordered);
        inputs.input_attachments = crate::pipeline::color_writes::input_attachments(
            &r.color_attachments,
            false,
            &unordered,
        );
        if name == "multiply" {
            inputs.input_attachments.clear();
            let v = compile(&bc, "rt6_fill_vertex", &unordered).expect("vertex");
            let f = compile_with(&bc, "rt6_fill_rgba16float", &unordered, &inputs)
                .expect("fixed-function multiply");
            assert!(f.interface.in_place_colors.is_empty());
            assert!(f
                .precision
                .contains(&PrecisionNote::ExtendedRangeBlendWindow));
            let l = link(&[&v, &f], &render(&r), &unordered).expect("multiply link");
            let states = &l.graphics.as_ref().unwrap().color_attachments;
            let rgb = states[0].unwrap().blend.unwrap();
            assert_eq!(
                (rgb.src_color, rgb.dst_color),
                (V::SRC_ALPHA, V::ONE_MINUS_SRC_COLOR)
            );
            assert_eq!((rgb.src_alpha, rgb.dst_alpha), (V::ZERO, V::ZERO));
            let alpha = states[1].unwrap().blend.unwrap();
            assert_eq!((alpha.src_color, alpha.dst_color), (V::DST_COLOR, V::ZERO));
            let w = relocate(&f, &l.table).expect("relocate");
            check_words_valid(&w, &f.requirements, &unordered).expect("multiply L3");
            continue;
        }
        let e = compile_with(&bc, "rt6_fill_rgba16float", &unordered, &inputs)
            .expect_err("unordered device must refuse shader blend");
        assert!(
            matches!(&e, Error::Unsupported(u)
                if u.cause == Some(Cause::Format(FormatCause::TwoPlaneBlend))),
            "unordered {name}: {e:?}"
        );
    }

    // 4. `BGR10_XR` clip-mask multiply (`DestinationColor`/`Zero`) and `ReverseSubtract`:
    //    succeeds with ordered `input_attachments`, refuses without `input_attachments` or
    //    without `RasterizationOrderColorAttachmentAccess`.
    for (name, src, dst, op) in [
        ("multiply", F::DestinationColor, F::Zero, O::Add),
        ("reverse-subtract", F::One, F::One, O::ReverseSubtract),
    ] {
        let mut r = pipeline_of(PixelFormat::BGR10XR, ColorWriteMask::ALL, true);
        let c = r.color_attachments[0].as_mut().unwrap();
        c.source_rgb_blend_factor = src;
        c.destination_rgb_blend_factor = dst;
        c.rgb_blend_operation = op;

        let mut inputs = fragment_inputs(&r, &ordered);
        inputs.input_attachments =
            crate::pipeline::color_writes::input_attachments(&r.color_attachments, false, &ordered);
        let f = compile_with(&bc, "rt6_fill_rgba16float", &ordered, &inputs)
            .unwrap_or_else(|e| panic!("bgr10 ordered {name}: {e}"));
        assert_eq!(f.interface.in_place_colors, [0u32], "bgr10 {name}");
        let l = link(&[&v_ordered, &f], &render(&r), &ordered)
            .unwrap_or_else(|e| panic!("bgr10 ordered {name} link: {e}"));
        assert!(
            l.graphics.as_ref().expect("graphics").color_attachments[0]
                .unwrap()
                .blend
                .is_none(),
            "bgr10 {name}"
        );
        for s in [&*v_ordered, &*f] {
            let w = relocate(s, &l.table).expect("relocate");
            check_words_valid(&w, &s.requirements, &ordered)
                .unwrap_or_else(|e| panic!("bgr10 {name} L3: {e}"));
        }

        // Bare (no input_attachments) on an ordered profile with the feedback loop: the color is
        // fetched through its pushed element; without the loop, refused.
        let bare_inputs = fragment_inputs(&r, &ordered);
        let f = compile_with(&bc, "rt6_fill_rgba16float", &ordered, &bare_inputs)
            .unwrap_or_else(|e| panic!("bgr10 bare {name}: {e}"));
        assert!(
            f.interface
                .push
                .fields
                .iter()
                .any(|placed| matches!(placed.field, PushField::FetchedColor { color: 0, .. })),
            "bgr10 bare {name}"
        );
        assert!(
            f.precision
                .contains(&PrecisionNote::UnorderedFetchWithinDraw),
            "bgr10 bare {name}"
        );
        let no_loop = crate::pipeline::testing::profile_without(
            "lavapipe",
            &[VkFeature::AttachmentFeedbackLoopLayout],
        )
        .expect("lavapipe without the feedback loop");
        let e = compile_with(
            &bc,
            "rt6_fill_rgba16float",
            &no_loop,
            &fragment_inputs(&r, &no_loop),
        )
        .expect_err("bgr10 bare without the loop must refuse");
        assert!(is_format_refusal(&e), "bgr10 no loop {name}: {e:?}");

        // With input_attachments on unordered profile: refused.
        let mut u_inputs = fragment_inputs(&r, &unordered);
        u_inputs.input_attachments = crate::pipeline::color_writes::input_attachments(
            &r.color_attachments,
            false,
            &unordered,
        );
        let e = compile_with(&bc, "rt6_fill_rgba16float", &unordered, &u_inputs)
            .expect_err("bgr10 unordered must refuse");
        assert!(is_format_refusal(&e), "bgr10 unordered {name}: {e:?}");
    }
}

#[test]
fn ordered_r32_add_reads_the_input_only_without_native_blend() {
    use crate::device::{Device, VkExtension, VkFeature};
    let Some(bc) = fixture() else { return };
    let mut desc = crate::pipeline::testing::description("lavapipe").unwrap();
    desc.features
        .remove(&VkFeature::AttachmentFeedbackLoopLayout);
    desc.extensions
        .insert(VkExtension::ExtRasterizationOrderAttachmentAccess);
    let r = pipeline_of(PixelFormat::R32Float, ColorWriteMask::RED, true);
    for (native, ordered) in [(false, false), (false, true), (true, false), (true, true)] {
        if ordered {
            desc.features
                .insert(VkFeature::RasterizationOrderColorAttachmentAccess);
        } else {
            desc.features
                .remove(&VkFeature::RasterizationOrderColorAttachmentAccess);
        }
        let flags = &mut desc
            .formats
            .formats
            .get_mut(&vk::Format::R32_SFLOAT)
            .unwrap()
            .optimal_tiling;
        let bit = vk::FormatFeatureFlags2::COLOR_ATTACHMENT_BLEND.as_raw();
        *flags = vk::FormatFeatureFlags2::from_raw(if native {
            flags.as_raw() | bit
        } else {
            flags.as_raw() & !bit
        });
        let dev = Device::from_queries(desc.clone()).unwrap();
        let p = dev.profile();
        let v = compile(&bc, "rt6_fill_vertex", p).unwrap();
        let mut inputs = fragment_inputs(&r, p);
        if ordered && !native {
            assert!(matches!(
                compile_with(&bc, "rt6_fill_rgba32float", p, &inputs),
                Err(Error::NeedsInput(RuntimeInput::OrderedColorInput))
            ));
        }
        inputs.input_attachments =
            crate::pipeline::color_writes::input_attachments(&r.color_attachments, false, p);
        let f = compile_with(&bc, "rt6_fill_rgba32float", p, &inputs).unwrap();
        let linked = link(&[&v, &f], &render(&r), p);
        if !native && !ordered {
            assert!(f.interface.in_place_colors.is_empty());
            assert!(matches!(linked, Err(Error::Unsupported(_))));
            continue;
        }
        let linked = linked.unwrap();
        let color = linked.graphics.as_ref().unwrap().color_attachments[0].unwrap();
        assert_eq!(color.format, vk::Format::R32_SFLOAT);
        assert_eq!(color.blend.is_some(), native);
        assert_eq!(
            f.requirements
                .features
                .contains(&VkFeature::RasterizationOrderColorAttachmentAccess),
            !native
        );
        assert_eq!(!f.interface.in_place_colors.is_empty(), !native);
        let words = relocate(&f, &linked.table).unwrap();
        check_words_valid(&words, &f.requirements, p).unwrap();
    }
}

/// What the pipelines of Core Animation's Porter-Duff blends (`destination-atop`, `source-atop`,
/// `xor`, `destination-over`, ...) take on a device like Turnip on Adreno 7xx, whose passes are
/// dynamic renderings in the attachment feedback loop (`AttachmentFeedbackLoopLayout`, and
/// `RasterizationOrderColorAttachmentAccess`, but no input attachments, as
/// `Device::compile_render_pipeline` gives none there): every pair of factors the fragment shader
/// evaluates (`shader_blend_factor`) under every operation, on `RGB10A8_2P_XR10` alone and with
/// three attachments beside it, compiles with the destination fetched through the pushed elements
/// of the attachment (`PushField::FetchedColor`) and, where the blend reads the destination's
/// alpha, of its alpha plane (`PushField::FetchedPlane`), leaves the color plane no Vulkan blend,
/// notes `UnorderedFetchWithinDraw`, and links with a valid module. Refused, naming
/// `FormatCause::TwoPlaneBlend`: a factor of the blend constant, which no push field carries.
#[test]
fn two_plane_blends_without_input_attachments_fetch_the_destination() {
    use crate::device::requirements::VkFeature;
    use crate::metal::{BlendFactor as F, BlendOperation as O};
    use crate::pipeline::artifact::PrecisionNote;
    use crate::pipeline::extended_blend::{covered, shader_blend_needs_dst_alpha};
    use crate::pipeline::lower_inputs::ExtendedUnormBlend;
    use crate::pipeline::sym::{PushField, SampledType};
    let Some(bc) = fixture() else {
        return;
    };
    let p = venue("lavapipe");
    let features = &p.fields().enabled.features;
    assert!(features.contains(&VkFeature::AttachmentFeedbackLoopLayout));
    assert!(features.contains(&VkFeature::RasterizationOrderColorAttachmentAccess));
    let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
    let shader_factors = [
        F::Zero,
        F::One,
        F::SourceColor,
        F::OneMinusSourceColor,
        F::SourceAlpha,
        F::OneMinusSourceAlpha,
        F::DestinationColor,
        F::OneMinusDestinationColor,
        F::DestinationAlpha,
        F::OneMinusDestinationAlpha,
        F::SourceAlphaSaturated,
    ];
    let constants = [
        F::BlendColor,
        F::OneMinusBlendColor,
        F::BlendAlpha,
        F::OneMinusBlendAlpha,
    ];
    let two = PixelFormat::RGB10A82PXR10;
    let pipeline = |src: F, dst: F, op: O, beside: usize| {
        let mut r = RenderLinkInputs::new();
        let mut c0 = ColorAttachmentDescriptor::new(two);
        c0.blending_enabled = true;
        c0.source_rgb_blend_factor = src;
        c0.destination_rgb_blend_factor = dst;
        c0.rgb_blend_operation = op;
        c0.source_alpha_blend_factor = src;
        c0.destination_alpha_blend_factor = dst;
        c0.alpha_blend_operation = op;
        r.color_attachments[0] = Some(c0);
        for i in 0..beside {
            r.color_attachments[1 + i] =
                Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float));
        }
        r
    };
    let mut made = 0;
    for beside in [0usize, 3] {
        for op in [O::Add, O::Subtract, O::ReverseSubtract, O::Min, O::Max] {
            for &src in &shader_factors {
                for &dst in &shader_factors {
                    // Min and Max take no factor: one pipeline of each suffices.
                    if matches!(op, O::Min | O::Max) && (src != F::One || dst != F::One) {
                        continue;
                    }
                    let r = pipeline(src, dst, op, beside);
                    let what = format!("{op:?} {src:?}/{dst:?} beside {beside}");
                    let b = ExtendedUnormBlend::of(r.color_attachments[0].as_ref().unwrap());
                    let inputs = fragment_inputs(&r, &p);
                    assert!(inputs.input_attachments.is_empty(), "{what}");
                    let f = match compile_with(&bc, "rt6_fill_rgba16float", &p, &inputs) {
                        Ok(f) => f,
                        Err(e) => panic!("{what}: {e}"),
                    };
                    let pushed = |field: PushField| {
                        f.interface
                            .push
                            .fields
                            .iter()
                            .any(|placed| placed.field == field)
                    };
                    let blended_here = !covered(two, &b)
                        && !b.stores_source(two)
                        && !crate::pipeline::extended_blend::fixed_plane_multiply(two, &b, &p);
                    if !blended_here {
                        // Vulkan's own blend gives it: nothing is fetched.
                        assert!(
                            !pushed(PushField::FetchedColor {
                                color: 0,
                                texels: SampledType::Float
                            }),
                            "{what}"
                        );
                        continue;
                    }
                    assert!(
                        pushed(PushField::FetchedColor {
                            color: 0,
                            texels: SampledType::Float
                        }),
                        "{what}: the destination's color is fetched"
                    );
                    assert_eq!(
                        pushed(PushField::FetchedPlane { color: 0 }),
                        shader_blend_needs_dst_alpha(&b),
                        "{what}: the alpha plane is fetched where read"
                    );
                    assert!(f.interface.in_place_colors.is_empty(), "{what}");
                    assert!(
                        f.precision
                            .contains(&PrecisionNote::UnorderedFetchWithinDraw),
                        "{what}"
                    );
                    let l = link(&[&v, &f], &render(&r), &p)
                        .unwrap_or_else(|e| panic!("{what}: link: {e}"));
                    let states = &l.graphics.as_ref().expect("graphics").color_attachments;
                    assert!(
                        states[0].expect("the color plane").blend.is_none(),
                        "{what}: the shader blends"
                    );
                    for s in [&*v, &*f] {
                        let w = relocate(s, &l.table).expect("relocate");
                        check_words_valid(&w, &s.requirements, &p)
                            .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                    }
                    made += 1;
                }
            }
        }
    }
    assert!(made > 400, "{made}");
    // The blend constant is dynamic state no push field carries.
    for &constant in &constants {
        for (src, dst) in [(constant, F::Zero), (F::One, constant)] {
            let r = pipeline(src, dst, O::Add, 0);
            let e = compile_with(&bc, "rt6_fill_rgba16float", &p, &fragment_inputs(&r, &p))
                .expect_err("a blend constant factor is refused");
            assert!(
                matches!(&e, Error::Unsupported(u)
                    if u.cause == Some(Cause::Format(FormatCause::TwoPlaneBlend))),
                "{src:?}/{dst:?}: {e:?}"
            );
        }
    }
}

/// `destination-atop` (`1 - Da` of the source, `Sa` of the destination), the Porter-Duff blend of
/// Core Animation's `dap` pipelines: its destination-alpha factor reads the alpha plane, so a
/// device with no input attachment for it fetches the plane (`PushField::FetchedPlane`), and
/// its alpha plane blends Metal's alpha equation natively, `ONE_MINUS_DST_COLOR` and
/// `SRC_COLOR` in the plane's red.
#[test]
fn destination_atop_fetches_the_alpha_plane_and_blends_the_alpha_natively() {
    use crate::metal::BlendFactor as F;
    use crate::pipeline::sym::PushField;
    use vk::BlendFactor as V;
    let Some(bc) = fixture() else {
        return;
    };
    let p = venue("lavapipe");
    let v = compile(&bc, "rt6_fill_vertex", &p).expect("vertex");
    let mut r = RenderLinkInputs::new();
    let mut c0 = ColorAttachmentDescriptor::new(PixelFormat::RGB10A82PXR10);
    c0.blending_enabled = true;
    c0.source_rgb_blend_factor = F::OneMinusDestinationAlpha;
    c0.destination_rgb_blend_factor = F::SourceAlpha;
    c0.source_alpha_blend_factor = F::OneMinusDestinationAlpha;
    c0.destination_alpha_blend_factor = F::SourceAlpha;
    r.color_attachments[0] = Some(c0);
    let f = compile_with(&bc, "rt6_fill_rgba16float", &p, &fragment_inputs(&r, &p))
        .expect("destination-atop");
    let fetched = |field: PushField| {
        f.interface
            .push
            .fields
            .iter()
            .any(|placed| placed.field == field)
    };
    assert!(fetched(PushField::FetchedPlane { color: 0 }));
    let l = link(&[&v, &f], &render(&r), &p).expect("link");
    let states = &l.graphics.as_ref().expect("graphics").color_attachments;
    assert_eq!(states.len(), 2);
    assert!(states[0].expect("color plane").blend.is_none());
    let plane = states[1].expect("alpha plane").blend.expect("a blend");
    assert_eq!(
        (plane.src_color, plane.dst_color, plane.color_op),
        (V::ONE_MINUS_DST_COLOR, V::SRC_COLOR, vk::BlendOp::ADD)
    );
}
