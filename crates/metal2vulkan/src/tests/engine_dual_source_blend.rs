//! A blend that reads the fragment function's second output (`[[color(0), index(1)]]`, Metal's
//! `Source1*` factors) on a device without dual-source blending: the function evaluates the blend
//! itself over an ordered in-place read of the attachment (`lower::stage_io::dual_blend`,
//! `LoweringInputs::dual_source_blends`), on a device with the ordered color access and without
//! the attachment feedback loop (a Mali of the Bifrost and Valhall generations, among others).
//!
//! - The function declares no second output (no `Index` decoration, no `dualSrcBlend`), reads the
//!   attachment's input attachment in place (`StageInterface::in_place_colors`), records the blend
//!   it compiled under and the second output it consumed (`StageIo::dual_source_blends`,
//!   `StageIo::dual_source_seconds`), and requires the ordered access; its module passes L3. Asked
//!   without the input attachment it answers `NeedsInput(OrderedColorInput)`, which the runtime
//!   takes as an in-place-only refusal.
//! - Link gives the attachment no Vulkan blend and the descriptor's write mask, counts the
//!   consumed second output for Metal's rule that a blend that reads it needs both outputs
//!   (`InvalidDescriptor(ColorAttachment)` without), and refuses a stage compiled under another
//!   map than the pipeline's (`NeedsInput(ColorWrites)`).
//! - Every factor and operation of Metal's blend lowers, for each numeric class that Vulkan clamps
//!   (`BlendRange`); a blend that takes the blend color pushes it (`PushField::BlendColor`).
//! - Unchanged: a device with dual-source blending blends in fixed function; one without the
//!   ordered access, or with the feedback loop, keeps the refusal naming `dualSrcBlend`; alpha to
//!   one, and alpha to coverage at color 0, keep it too.

use crate::device::{Device, VkExtension, VkFeature};
use crate::error::{Capability, DescriptorError, Error, Feature, MetalAnswer, Needs, RuntimeInput};
use crate::metal::{BlendFactor, BlendOperation, ColorWriteMask, PixelFormat};
use crate::pipeline::descriptor::ColorAttachmentDescriptor;
use crate::pipeline::link::{link, LinkInputs, RenderLinkInputs};
use crate::pipeline::lower_inputs::{BlendRange, DualSourceBlend};
use crate::pipeline::relocate::relocate;
use crate::pipeline::stage_io::IoRole;
use crate::pipeline::sym::PushField;
use crate::pipeline::testing::{compile, compile_with, description, engine_dir, fragment_inputs};
use crate::spirv::testing::check_words_valid;
use crate::vk;

fn assembled(stem: &str) -> Option<Vec<u8>> {
    let text =
        std::fs::read_to_string(engine_dir().join(format!("{stem}.ll"))).expect("the fixture");
    match metal2vulkan_devtools::llvm_assemble_text(&text) {
        Ok(b) => Some(b),
        Err(crate::pipeline::testing::AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(crate::pipeline::testing::AssembleError::Rejected(why)) => {
            panic!("llvm-as rejected {stem}: {why}")
        }
    }
}

/// A device of the lavapipe profile with dual-source blending where `dual`, the rasterization-order
/// color access where `ordered`, and the attachment feedback loop where `looped`.
fn device(dual: bool, ordered: bool, looped: bool) -> Device {
    let mut desc = description("lavapipe").unwrap();
    let mut set = |feature, on: bool| match on {
        true => {
            desc.features.insert(feature);
        }
        false => {
            desc.features.remove(&feature);
        }
    };
    set(VkFeature::DualSrcBlend, dual);
    set(VkFeature::RasterizationOrderColorAttachmentAccess, ordered);
    set(VkFeature::AttachmentFeedbackLoopLayout, looped);
    desc.extensions
        .insert(VkExtension::ExtRasterizationOrderAttachmentAccess);
    Device::from_queries(desc).unwrap()
}

/// The device of a part of Vulkan 1.1 and 1.2 Mali GPUs: ordered, no dual-source, no loop.
fn mali_like() -> Device {
    device(false, true, false)
}

const SECOND: [BlendFactor; 4] = [
    BlendFactor::One,
    BlendFactor::OneMinusSource1Color,
    BlendFactor::One,
    BlendFactor::OneMinusSource1Alpha,
];

/// Color 0 of `pf` blended by `factors` (color source and destination, alpha source and
/// destination), each added, under `mask`.
fn attachment(
    pf: PixelFormat,
    factors: [BlendFactor; 4],
    mask: ColorWriteMask,
) -> ColorAttachmentDescriptor {
    let mut c = ColorAttachmentDescriptor::new(pf);
    c.blending_enabled = true;
    c.source_rgb_blend_factor = factors[0];
    c.destination_rgb_blend_factor = factors[1];
    c.source_alpha_blend_factor = factors[2];
    c.destination_alpha_blend_factor = factors[3];
    c.write_mask = mask;
    c
}

fn pipeline_of(c: ColorAttachmentDescriptor) -> RenderLinkInputs {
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
    inputs.input_attachments = crate::pipeline::color_writes::input_attachments(
        &r.color_attachments,
        r.alpha_to_coverage,
        p,
    );
    inputs
}

/// The module docs' first two items: the function evaluates the blend and declares no second
/// output, and link blends nothing in fixed function.
#[test]
fn a_blend_of_the_second_source_is_evaluated_in_the_function() {
    let Some(bc) = assembled("xrb_dual") else {
        return;
    };
    let dev = mali_like();
    let p = dev.profile();
    let r = pipeline_of(attachment(
        PixelFormat::RGBA8Unorm,
        SECOND,
        ColorWriteMask::ALL,
    ));
    let v = compile(&bc, "xrb_dual_vertex", p).unwrap();
    let want = DualSourceBlend::of(r.color_attachments[0].as_ref().unwrap(), BlendRange::Unit);
    let mut inputs = fragment_inputs(&r, p);
    assert_eq!(inputs.dual_source_blends.get(&0), Some(&want));
    // The bare form: the stage asks for the input attachment.
    assert!(matches!(
        compile_with(&bc, "xrb_dual_float", p, &inputs),
        Err(Error::NeedsInput(RuntimeInput::OrderedColorInput))
    ));
    inputs = own_inputs(&r, p);
    let f = compile_with(&bc, "xrb_dual_float", p, &inputs).unwrap();
    let io = &f.interface.io;
    assert_eq!(io.dual_source_blends.get(&0), Some(&want));
    assert!(io.dual_source_seconds.contains(&0));
    // One output at color 0, dual-source index 0; none at index 1.
    let colors: Vec<_> = io
        .outputs
        .iter()
        .filter_map(|o| match o.role {
            IoRole::Color { attachment, index } => Some((attachment, index)),
            _ => None,
        })
        .collect();
    assert_eq!(colors, [(0, 0)]);
    assert!(f.interface.in_place_colors.contains(&0));
    assert!(f
        .requirements
        .features
        .contains(&VkFeature::RasterizationOrderColorAttachmentAccess));
    assert!(!f.requirements.features.contains(&VkFeature::DualSrcBlend));
    assert!(
        f.interface.push.fields.is_empty()
            || !f
                .interface
                .push
                .fields
                .iter()
                .any(|x| x.field == PushField::BlendColor)
    );
    let linked = link(&[&v, &f], &render(&r), p).unwrap();
    let graphics = linked.graphics.as_ref().unwrap();
    let state = graphics.color_attachments[0].unwrap();
    assert_eq!(state.blend, None);
    assert_eq!(state.format, vk::Format::R8G8B8A8_UNORM);
    assert_eq!(
        state.write_mask,
        vk::ColorComponentFlags::R
            | vk::ColorComponentFlags::G
            | vk::ColorComponentFlags::B
            | vk::ColorComponentFlags::A
    );
    assert!(!graphics
        .color_blend_features()
        .contains(&VkFeature::DualSrcBlend));
    let words = relocate(&f, &linked.table).unwrap();
    check_words_valid(&words, &f.requirements, p).unwrap();
    // A write mask is the descriptor's, whatever the blend.
    let r = pipeline_of(attachment(
        PixelFormat::RGBA8Unorm,
        SECOND,
        ColorWriteMask::RED | ColorWriteMask::ALPHA,
    ));
    let f = compile_with(&bc, "xrb_dual_float", p, &own_inputs(&r, p)).unwrap();
    let linked = link(&[&v, &f], &render(&r), p).unwrap();
    let state = linked.graphics.as_ref().unwrap().color_attachments[0].unwrap();
    assert_eq!(
        (state.blend, state.write_mask),
        (
            None,
            vk::ColorComponentFlags::R | vk::ColorComponentFlags::A
        )
    );
}

/// A device with dual-source blending keeps its fixed-function blend: the function is compiled
/// as before, and link states the `SRC1` factors.
#[test]
fn a_device_with_dual_source_blending_blends_in_fixed_function() {
    let Some(bc) = assembled("xrb_dual") else {
        return;
    };
    for (ordered, looped) in [(false, false), (true, false), (true, true)] {
        let dev = device(true, ordered, looped);
        let p = dev.profile();
        let r = pipeline_of(attachment(
            PixelFormat::RGBA8Unorm,
            SECOND,
            ColorWriteMask::ALL,
        ));
        let inputs = fragment_inputs(&r, p);
        assert!(inputs.dual_source_blends.is_empty());
        let v = compile(&bc, "xrb_dual_vertex", p).unwrap();
        let f = compile_with(&bc, "xrb_dual_float", p, &inputs).unwrap();
        assert!(f.interface.io.dual_source_blends.is_empty());
        let linked = link(&[&v, &f], &render(&r), p).unwrap();
        let graphics = linked.graphics.as_ref().unwrap();
        let blend = graphics.color_attachments[0].unwrap().blend.unwrap();
        assert!(blend.reads_second_output());
        assert!(graphics
            .color_blend_features()
            .contains(&VkFeature::DualSrcBlend));
    }
}

/// Without the ordered color access, or with the attachment feedback loop (whose pass form reads
/// attachments unordered), the refusal of a second source stands, naming `dualSrcBlend`.
#[test]
fn without_an_ordered_read_the_refusal_names_dual_source_blending() {
    let Some(bc) = assembled("xrb_dual") else {
        return;
    };
    for (ordered, looped) in [(false, false), (true, true), (false, true)] {
        let dev = device(false, ordered, looped);
        let p = dev.profile();
        let r = pipeline_of(attachment(
            PixelFormat::RGBA8Unorm,
            SECOND,
            ColorWriteMask::ALL,
        ));
        let inputs = own_inputs(&r, p);
        assert!(inputs.dual_source_blends.is_empty(), "{ordered} {looped}");
        let refused = compile_with(&bc, "xrb_dual_float", p, &inputs);
        match refused {
            Err(Error::Unsupported(u)) => {
                assert_eq!(u.feature, Feature::DualSourceBlending, "{ordered} {looped}");
                assert_eq!(
                    u.needs,
                    Needs::AnyOf(vec![vec![Capability::Feature(VkFeature::DualSrcBlend)]])
                );
            }
            other => panic!("{ordered} {looped}: {other:?}"),
        }
    }
}

/// Every blend factor and operation of Metal lowers, at each numeric class that Vulkan clamps, to
/// a valid module, and the clamp range follows the format.
#[test]
fn every_factor_and_operation_lowers_for_every_numeric_class() {
    let Some(bc) = assembled("xrb_dual") else {
        return;
    };
    let dev = mali_like();
    let p = dev.profile();
    let v = compile(&bc, "xrb_dual_vertex", p).unwrap();
    let classes = [
        (PixelFormat::RGBA8Unorm, BlendRange::Unit),
        (PixelFormat::RGBA8UnormSRGB, BlendRange::Unit),
        (PixelFormat::BGRA8Unorm, BlendRange::Unit),
        (PixelFormat::RGBA8Snorm, BlendRange::Signed),
        (PixelFormat::RGBA16Float, BlendRange::Unbounded),
        (PixelFormat::RGBA32Float, BlendRange::Unbounded),
    ];
    let factors: Vec<BlendFactor> = BlendFactor::ALL
        .iter()
        .copied()
        .filter(|&f| f != BlendFactor::Unspecialized)
        .collect();
    let mut lowered = 0;
    for (pf, range) in classes {
        for &f in &factors {
            let blends = [
                (
                    [
                        f,
                        BlendFactor::OneMinusSource1Alpha,
                        f,
                        BlendFactor::Source1Color,
                    ],
                    BlendOperation::Add,
                ),
                (
                    [BlendFactor::Source1Color, f, BlendFactor::Source1Alpha, f],
                    BlendOperation::Subtract,
                ),
                ([f, f, f, f], BlendOperation::ReverseSubtract),
            ];
            for (factors, op) in blends {
                // `[f, f, f, f]` reads the second source only where `f` does.
                let mut c = attachment(pf, factors, ColorWriteMask::ALL);
                c.rgb_blend_operation = op;
                c.alpha_blend_operation = op;
                let r = pipeline_of(c);
                let inputs = own_inputs(&r, p);
                let reads_second = factors
                    .iter()
                    .any(|&f| crate::pipeline::lower_inputs::is_second(f));
                assert_eq!(
                    inputs.dual_source_blends.contains_key(&0),
                    reads_second,
                    "{pf:?} {factors:?}"
                );
                if !reads_second {
                    continue;
                }
                assert_eq!(inputs.dual_source_blends[&0].range, range, "{pf:?}");
                let what = format!("{pf:?} {factors:?} {op:?}");
                let f = compile_with(&bc, "xrb_dual_float", p, &inputs)
                    .unwrap_or_else(|e| panic!("{what}: {e:?}"));
                let linked =
                    link(&[&v, &f], &render(&r), p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
                let words = relocate(&f, &linked.table).unwrap();
                check_words_valid(&words, &f.requirements, p)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let pushes = f
                    .interface
                    .push
                    .fields
                    .iter()
                    .any(|x| x.field == PushField::BlendColor);
                let constant = factors.iter().any(|f| {
                    matches!(
                        f,
                        BlendFactor::BlendColor
                            | BlendFactor::OneMinusBlendColor
                            | BlendFactor::BlendAlpha
                            | BlendFactor::OneMinusBlendAlpha
                    )
                });
                assert_eq!(pushes, constant, "{what}");
                lowered += 1;
            }
        }
    }
    assert!(lowered > 100, "{lowered}");
    // A minimum and a maximum take no factor: a second source named only there still blends.
    for op in [BlendOperation::Min, BlendOperation::Max] {
        let mut c = attachment(PixelFormat::RGBA8Unorm, SECOND, ColorWriteMask::ALL);
        c.rgb_blend_operation = op;
        c.alpha_blend_operation = op;
        let r = pipeline_of(c);
        let f = compile_with(&bc, "xrb_dual_float", p, &own_inputs(&r, p)).unwrap();
        let linked = link(&[&v, &f], &render(&r), p).unwrap();
        let words = relocate(&f, &linked.table).unwrap();
        check_words_valid(&words, &f.requirements, p).unwrap();
        assert!(!f
            .interface
            .push
            .fields
            .iter()
            .any(|x| x.field == PushField::BlendColor));
    }
}

/// A second source of a function that writes no second output is Metal's pipeline error, as it
/// is where Vulkan blends it; a stage compiled for another map than the pipeline's is
/// `NeedsInput(ColorWrites)`.
#[test]
fn link_holds_the_pipeline_to_the_functions_outputs_and_map() {
    let (Some(bc), Some(single)) = (assembled("xrb_dual"), assembled("rt6_samples")) else {
        return;
    };
    let dev = mali_like();
    let p = dev.profile();
    let r = pipeline_of(attachment(
        PixelFormat::RGBA32Float,
        SECOND,
        ColorWriteMask::ALL,
    ));
    // One output only.
    let v1 = compile(&single, "rt6_fill_vertex", p).unwrap();
    let f1 = compile_with(&single, "rt6_fill_rgba32float", p, &own_inputs(&r, p)).unwrap();
    assert!(f1.interface.io.dual_source_seconds.is_empty());
    let invalid = Error::InvalidDescriptor(DescriptorError::ColorAttachment {
        index: 0,
        metal: MetalAnswer::NilWithError,
    });
    assert_eq!(link(&[&v1, &f1], &render(&r), p).map(drop), Err(invalid));
    // Compiled for a pipeline that does not blend itself.
    let v = compile(&bc, "xrb_dual_vertex", p).unwrap();
    let plain = pipeline_of(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
    // The plain pipeline's function still declares the second output, which the device cannot.
    assert!(matches!(
        compile_with(&bc, "xrb_dual_float", p, &own_inputs(&plain, p)),
        Err(Error::Unsupported(_))
    ));
    let mut other = own_inputs(&r, p);
    other.dual_source_blends.clear();
    assert!(matches!(
        compile_with(&bc, "xrb_dual_float", p, &other),
        Err(Error::Unsupported(_))
    ));
    let f = compile_with(&bc, "xrb_dual_float", p, &own_inputs(&r, p)).unwrap();
    let mut changed = r.clone();
    changed.color_attachments[0]
        .as_mut()
        .unwrap()
        .source_rgb_blend_factor = BlendFactor::Source1Alpha;
    assert_eq!(
        link(&[&v, &f], &render(&changed), p).map(drop),
        Err(Error::NeedsInput(RuntimeInput::ColorWrites))
    );
    link(&[&v, &f], &render(&r), p).unwrap();
}

/// Alpha to one sets the fragment's alpha before a blend the function would not see, and alpha to
/// coverage at color 0 reads the alpha the function blends: both keep the refusal.
#[test]
fn alpha_to_coverage_and_alpha_to_one_keep_the_refusal() {
    let Some(bc) = assembled("xrb_dual") else {
        return;
    };
    let dev = mali_like();
    let p = dev.profile();
    let mut r = pipeline_of(attachment(
        PixelFormat::RGBA8Unorm,
        SECOND,
        ColorWriteMask::ALL,
    ));
    r.alpha_to_coverage = true;
    let inputs = own_inputs(&r, p);
    assert!(inputs.dual_source_blends.is_empty());
    assert!(matches!(
        compile_with(&bc, "xrb_dual_float", p, &inputs),
        Err(Error::Unsupported(u)) if u.feature == Feature::DualSourceBlending
    ));
    let mut r = pipeline_of(attachment(
        PixelFormat::RGBA8Unorm,
        SECOND,
        ColorWriteMask::ALL,
    ));
    r.alpha_to_one = true;
    let v = compile(&bc, "xrb_dual_vertex", p).unwrap();
    let f = compile_with(&bc, "xrb_dual_float", p, &own_inputs(&r, p)).unwrap();
    assert!(matches!(
        link(&[&v, &f], &render(&r), p),
        Err(Error::Unsupported(u)) if u.feature == Feature::DualSourceBlending
    ));
}

/// Formats the function does not blend in place keep the refusal: integer, rotated and
/// extended-range attachments.
#[test]
fn formats_it_cannot_blend_in_place_keep_the_refusal() {
    let dev = mali_like();
    let p = dev.profile();
    for pf in [
        PixelFormat::RGBA8Uint,
        PixelFormat::ARGB8Unorm,
        PixelFormat::BGR10XR,
        PixelFormat::BGRA10XR,
        PixelFormat::A8Unorm,
        PixelFormat::RG11B10Float,
    ] {
        let r = pipeline_of(attachment(pf, SECOND, ColorWriteMask::ALL));
        let mapped =
            crate::pipeline::color_writes::dual_source_blends(&r.color_attachments, false, p);
        // `RG11B10Float` is a float class and blends in place; the others are not.
        assert_eq!(
            mapped.contains_key(&0),
            pf == PixelFormat::RG11B10Float,
            "{pf:?}"
        );
    }
}
