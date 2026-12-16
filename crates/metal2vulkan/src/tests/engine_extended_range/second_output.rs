//! A `BGR10_XR` or `BGRA10_XR` blend whose destination factor Vulkan's fixed function reads from a
//! second output the function writes for it (`pipeline::extended_blend`: the source's color, and
//! on `BGRA10_XR` its alpha), on a device without dual-source blending (ARM's Mali-G78, for one).
//!
//! - With the ordered color access and the attachment's input attachment, the function blends
//!   the attachment itself over its in-place read (`StageInterface::in_place_colors`), and link
//!   gives the attachment no Vulkan blend: the pipeline needs no `dualSrcBlend`.
//! - Asked without the input attachment, as for a no-inputs pass, the function answers
//!   `NeedsInput(OrderedColorInput)`, which the runtime takes as an in-place-only refusal.
//! - Unchanged: a device with dual-source blending blends in fixed function; one without the
//!   ordered access keeps link's refusal naming `dualSrcBlend`; a `BGR10_XR` destination factor of
//!   the source's alpha reads the first output's alpha lane in fixed function; and a `BGRA10_XR`
//!   blend that is not covered stays refused.

use super::*;
use crate::device::VkFeature;
use crate::error::{Capability, Error, Needs, RuntimeInput};
use crate::metal::BlendFactor as F;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::descriptor::ColorAttachmentDescriptor;
use crate::pipeline::link::{link, LinkInputs, RenderLinkInputs};
use crate::pipeline::relocate::relocate;
use crate::pipeline::testing::{compile, compile_with, description, engine_dir, fragment_inputs};
use crate::spirv::testing::check_words_valid;
use crate::vk;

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

/// A device of the lavapipe profile with dual-source blending where `dual` and the
/// rasterization-order color access where `ordered`.
fn device(dual: bool, ordered: bool) -> Device {
    let mut desc = description("lavapipe").expect("the profile");
    for (feature, on) in [
        (VkFeature::DualSrcBlend, dual),
        (VkFeature::RasterizationOrderColorAttachmentAccess, ordered),
    ] {
        match on {
            true => desc.features.insert(feature),
            false => desc.features.remove(&feature),
        };
    }
    Device::from_queries(desc).expect("a device")
}

/// A render pipeline whose color 0, of `pf`, blends by `factors` (color source and destination,
/// alpha source and destination), each added.
fn blended(pf: PixelFormat, factors: [F; 4]) -> RenderLinkInputs {
    let mut c = ColorAttachmentDescriptor::new(pf);
    c.blending_enabled = true;
    c.source_rgb_blend_factor = factors[0];
    c.destination_rgb_blend_factor = factors[1];
    c.source_alpha_blend_factor = factors[2];
    c.destination_alpha_blend_factor = factors[3];
    let mut r = RenderLinkInputs::new();
    r.color_attachments[0] = Some(c);
    r
}

fn render(r: &RenderLinkInputs) -> LinkInputs {
    LinkInputs::Render(Box::new(r.clone()))
}

/// The fragment inputs of `r` on `p` with the pass's input attachments, as the runtime lowers the
/// own inputs form.
fn own_inputs(
    r: &RenderLinkInputs,
    p: &crate::device::DeviceProfile,
) -> crate::pipeline::LoweringInputs {
    let mut inputs = fragment_inputs(r, p);
    inputs.input_attachments =
        crate::pipeline::color_writes::input_attachments(&r.color_attachments, false, p);
    inputs
}

fn names_dual_source(e: &Error) -> bool {
    matches!(e, Error::Unsupported(u)
        if u.feature == Feature::DualSourceBlending
            && u.needs == Needs::AnyOf(vec![vec![Capability::Feature(VkFeature::DualSrcBlend)]]))
}

/// Each format with a blend its fixed function reads from a second output, and the image the
/// attachment is.
const CASES: [(PixelFormat, [F; 4], vk::Format); 3] = [
    // The destination weighed by one minus the source's color: `SRC1_COLOR`'s.
    (
        PixelFormat::BGR10XR,
        [F::One, F::OneMinusSourceColor, F::One, F::OneMinusSourceAlpha],
        vk::Format::A2R10G10B10_UNORM_PACK32,
    ),
    // Source-over: `BGRA10_XR` reads the source's alpha from the second output.
    (
        PixelFormat::BGRA10XR,
        [F::One, F::OneMinusSourceAlpha, F::One, F::OneMinusSourceAlpha],
        vk::Format::R16G16B16A16_UNORM,
    ),
    (
        PixelFormat::BGRA10XR,
        [F::SourceAlpha, F::OneMinusSourceColor, F::One, F::OneMinusSourceColor],
        vk::Format::R16G16B16A16_UNORM,
    ),
];

/// The module docs' first two items.
#[test]
fn without_dual_source_blending_the_function_blends_over_its_ordered_read() {
    let Some(bc) = fixture() else {
        return;
    };
    let dev = device(false, true);
    let p = dev.profile();
    let v = compile(&bc, "rt6_fill_vertex", p).expect("vertex");
    for (pf, factors, image) in CASES {
        let what = format!("{pf:?} {factors:?}");
        let r = blended(pf, factors);
        // The no-inputs form: the stage asks for the attachment's input.
        for fill in ["rt6_fill_rgba16float", "rt6_fill_rgba32float"] {
            match compile_with(&bc, fill, p, &fragment_inputs(&r, p)) {
                Err(Error::NeedsInput(RuntimeInput::OrderedColorInput)) => {}
                other => panic!("{what} {fill} bare: {:?}", other.map(|_| ())),
            }
            let f = compile_with(&bc, fill, p, &own_inputs(&r, p))
                .unwrap_or_else(|e| panic!("{what} {fill}: {e}"));
            assert_eq!(f.interface.in_place_colors, [0u32], "{what} {fill}");
            let has_input = (f.interface.descriptors.iter())
                .any(|d| d.slot.kind == ResourceKind::InputAttachment(0));
            assert!(has_input, "{what} {fill}: the attachment's input");
            assert!(
                !(f.interface.push.fields.iter())
                    .any(|x| matches!(x.field, PushField::FetchedColor { .. })),
                "{what} {fill}: read through the input attachment alone"
            );
            for note in [
                PrecisionNote::ExtendedRangeBlend,
                PrecisionNote::ExtendedRangeFetch,
            ] {
                assert!(f.precision.contains(&note), "{what} {fill}: {note:?}");
            }
            assert!(
                !f.precision
                    .contains(&PrecisionNote::UnorderedFetchWithinDraw),
                "{what} {fill}: read in primitive order"
            );
            let needs = &f.requirements.features;
            assert!(
                needs.contains(&VkFeature::RasterizationOrderColorAttachmentAccess),
                "{what} {fill}"
            );
            assert!(!needs.contains(&VkFeature::DualSrcBlend), "{what} {fill}");
            let linked = link(&[&v, &f], &render(&r), p)
                .unwrap_or_else(|e| panic!("{what} {fill} link: {e}"));
            let graphics = linked.graphics.as_ref().expect("graphics");
            let state = graphics.color_attachments[0].expect("color 0");
            assert_eq!(state.blend, None, "{what} {fill}: the function's blend");
            assert_eq!(state.format, image, "{what} {fill}");
            use vk::ColorComponentFlags as C;
            assert_eq!(state.write_mask, C::R | C::G | C::B | C::A, "{what} {fill}");
            assert!(
                !graphics
                    .color_blend_features()
                    .contains(&VkFeature::DualSrcBlend),
                "{what} {fill}"
            );
            let words = relocate(&f, &linked.table).expect("relocated");
            check_words_valid(&words, &f.requirements, p)
                .unwrap_or_else(|e| panic!("{what} {fill}: {e}"));
        }
    }
}

/// A device with dual-source blending keeps Vulkan's blend from the second output, with or
/// without the ordered access.
#[test]
fn with_dual_source_blending_the_fixed_function_blends() {
    let Some(bc) = fixture() else {
        return;
    };
    for ordered in [false, true] {
        let dev = device(true, ordered);
        let p = dev.profile();
        let v = compile(&bc, "rt6_fill_vertex", p).expect("vertex");
        for (pf, factors, _) in CASES {
            let what = format!("ordered {ordered} {pf:?} {factors:?}");
            let r = blended(pf, factors);
            for inputs in [fragment_inputs(&r, p), own_inputs(&r, p)] {
                let f = compile_with(&bc, "rt6_fill_rgba16float", p, &inputs)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(f.interface.in_place_colors.is_empty(), "{what}");
                let linked =
                    link(&[&v, &f], &render(&r), p).unwrap_or_else(|e| panic!("{what}: {e}"));
                let graphics = linked.graphics.as_ref().expect("graphics");
                let blend = (graphics.color_attachments[0].expect("color 0").blend)
                    .unwrap_or_else(|| panic!("{what}: a blend"));
                assert!(blend.reads_second_output(), "{what}: {blend:?}");
            }
        }
    }
}

/// Without the ordered access the function has no read to blend over: it is compiled for the
/// fixed function's blend, and link's refusal names `dualSrcBlend`, as it did.
#[test]
fn without_the_ordered_access_the_refusal_names_dual_source_blending() {
    let Some(bc) = fixture() else {
        return;
    };
    let dev = device(false, false);
    let p = dev.profile();
    let v = compile(&bc, "rt6_fill_vertex", p).expect("vertex");
    for (pf, factors, _) in CASES {
        let r = blended(pf, factors);
        for inputs in [fragment_inputs(&r, p), own_inputs(&r, p)] {
            let f = compile_with(&bc, "rt6_fill_rgba16float", p, &inputs)
                .unwrap_or_else(|e| panic!("{pf:?} {factors:?}: {e}"));
            assert!(f.interface.in_place_colors.is_empty(), "{pf:?} {factors:?}");
            match link(&[&v, &f], &render(&r), p) {
                Err(e) if names_dual_source(&e) => {}
                other => panic!("{pf:?} {factors:?}: {:?}", other.map(|_| ())),
            }
        }
    }
}

/// What the missing second output does not touch: `BGR10_XR`'s destination factor of the
/// source's alpha reads the first output's alpha lane in fixed function, and a `BGRA10_XR` blend
/// Vulkan's factors do not cover stays refused with the input attachment too.
#[test]
fn blends_that_read_no_second_output_are_as_they_were() {
    let Some(bc) = fixture() else {
        return;
    };
    let dev = device(false, true);
    let p = dev.profile();
    let v = compile(&bc, "rt6_fill_vertex", p).expect("vertex");
    let over = [F::One, F::OneMinusSourceAlpha, F::One, F::OneMinusSourceAlpha];
    let r = blended(PixelFormat::BGR10XR, over);
    for inputs in [fragment_inputs(&r, p), own_inputs(&r, p)] {
        let f = compile_with(&bc, "rt6_fill_rgba16float", p, &inputs).expect("source-over");
        assert!(f.interface.in_place_colors.is_empty());
        let linked = link(&[&v, &f], &render(&r), p).expect("linked");
        let graphics = linked.graphics.as_ref().expect("graphics");
        let blend = graphics.color_attachments[0].expect("color 0").blend;
        let blend = blend.expect("Vulkan's blend");
        assert_eq!(blend.dst_color, vk::BlendFactor::ONE_MINUS_SRC_ALPHA);
        assert!(!blend.reads_second_output());
    }
    let multiply = [F::DestinationColor, F::Zero, F::One, F::Zero];
    let r = blended(PixelFormat::BGRA10XR, multiply);
    for inputs in [fragment_inputs(&r, p), own_inputs(&r, p)] {
        match compile_with(&bc, "rt6_fill_rgba16float", p, &inputs) {
            Err(Error::Unsupported(u)) => {
                assert_eq!(u.feature, Feature::Format, "{u:?}");
                assert_eq!(u.needs, Needs::NotImplemented, "{u:?}");
            }
            other => panic!("BGRA10_XR multiply: {:?}", other.map(|_| ())),
        }
    }
}
