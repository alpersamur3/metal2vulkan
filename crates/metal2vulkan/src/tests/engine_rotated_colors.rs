//! `ARGB8Unorm` color attachments: an image holding Metal's alpha, red, green and blue in its red,
//! green, blue and alpha.
//!
//! The owned fixture `engine/stage_io`'s render pipeline, its color 0 in `ARGB8Unorm`, goes
//! through `Device::compile_render_pipeline` on every committed profile:
//! - the fragment function writes its `float4` color rotated (an `OpVectorShuffle` of lanes 3, 0,
//!   1, 2) and records the attachment (`StageIo::rotated_colors`);
//! - link gives the attachment `R8G8B8A8_UNORM` and the descriptor's write mask rotated;
//! - a blend the image answers in place keeps Vulkan's factors of it; one whose color factors
//!   read Metal's source alpha (`One` or `SourceAlpha` over `OneMinusSourceAlpha`) reads a second
//!   output of copies of it (`StageIo::rotated_factors`, an output of index 1 the function's
//!   last shuffle fills) through Vulkan's `SRC1` factors where the device blends dual-source and
//!   the device's dual-source limit allows its attachment (the writes of other colors past the
//!   limit stored nowhere), else names the feature or the limit; one no Vulkan factor gives is
//!   refused on every device
//!   (`NotImplemented(FramebufferFetch)`: the function's own blend over an ordered read of the
//!   texel is not built); alpha to coverage over the image is refused `NotImplemented(Format)` at
//!   the attachment;
//! - a blend not exact by construction records `PrecisionNote::RotatedBlendRounding`.
//!
//!
//! A second fixture, inline here, writes three attachments beside a `BGRA10_XR` blend that needs
//! a second output (the shape of Core Animation's path blit).
//!
//! No GPU is used. `llvm-as` assembles the fixtures; a missing tool skips visibly.

use crate::budget::Budget;
use crate::device::requirements::{VkFeature, VkLimit};
use crate::device::{Device, DeviceDescription};
use crate::error::{Attachment, Capability, Error, Feature, Needs};
use crate::library::Library;
use crate::metal::{BlendFactor, BlendOperation, ColorWriteMask, PixelFormat, VertexFormat};
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, VertexAttributeDescriptor, VertexBufferLayoutDescriptor,
    VertexDescriptor,
};
use crate::pipeline::testing::{engine_dir, llvm_assemble, AssembleError};
use crate::pipeline::{
    FunctionDescriptor, PrecisionNote, RenderPipeline, RenderPipelineDescriptor, StageSource,
};
use crate::vk;

/// Every committed profile as a device from `Device::from_queries`, by stem.
fn devices() -> Vec<(String, Device)> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles");
    let mut out = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let path = entry.expect("profile directory entry").path();
        if path.extension().is_none_or(|x| x != "json") {
            continue;
        }
        let stem = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let text = std::fs::read_to_string(&path).expect("read profile");
        let desc = DeviceDescription::from_khronos_json(&text, None).expect("profile parses");
        let dev = Device::from_queries(desc).expect("device derives");
        out.push((stem, dev));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn fixture() -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join("stage_io.ll")) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected stage_io: {why}"),
    }
}

/// `stage_io`'s vertex and fragment functions, color 0 of `color`, color 2 `RGBA32Uint` where
/// `color2` (else the function's color 2 has no attachment, and it writes color 0 alone).
fn descriptor(
    bc: &[u8],
    color: ColorAttachmentDescriptor,
    color2: bool,
) -> RenderPipelineDescriptor {
    let lib = Library::from_air(bc).expect("library");
    let v = lib.function("stage_io_vertex").expect("vertex");
    let f = lib.function("stage_io_fragment").expect("fragment");
    let mut layout = VertexDescriptor::new();
    layout
        .layouts
        .insert(0, VertexBufferLayoutDescriptor::new(Some(24)));
    for (index, format, offset) in [
        (0, VertexFormat::Float3, 0),
        (1, VertexFormat::Half2, 12),
        (4, VertexFormat::UShort2, 16),
        (7, VertexFormat::UChar4, 20),
    ] {
        layout
            .attributes
            .insert(index, VertexAttributeDescriptor::new(format, offset, 0));
    }
    let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(v)));
    d.fragment = Some(StageSource::Function(FunctionDescriptor::new(f)));
    d.vertex_descriptor = Some(layout);
    d.color_attachments[0] = Some(color);
    if color2 {
        d.color_attachments[2] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
    }
    d.depth_format = Some(PixelFormat::Depth32Float);
    d
}

/// The operands of every instruction of opcode `op` in the pipeline's fragment module.
fn fragment_instructions(pipeline: &RenderPipeline, op: crate::spv::Op) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    for s in pipeline
        .stages
        .iter()
        .filter(|s| s.stage == vk::ShaderStage::FRAGMENT)
    {
        let words = &s.spirv;
        let mut at = 5;
        while at < words.len() {
            let count = (words[at] >> 16) as usize;
            if count == 0 {
                break;
            }
            if words[at] & 0xffff == op as u32 {
                out.push(words[at + 1..at + count].to_vec());
            }
            at += count;
        }
    }
    out
}

/// Whether the fragment module shuffles a `float4` into `lanes`.
fn shuffles(pipeline: &RenderPipeline, lanes: [u32; 4]) -> bool {
    fragment_instructions(pipeline, crate::spv::Op::VectorShuffle)
        .iter()
        .any(|o| o.len() == 8 && o[4..] == lanes)
}

/// Whether the fragment module rotates a `float4`: an `OpVectorShuffle` of lanes 3, 0, 1, 2.
fn rotates(pipeline: &RenderPipeline) -> bool {
    shuffles(pipeline, [3, 0, 1, 2])
}

/// Whether the fragment module declares an output of dual-source index 1.
fn second_output(pipeline: &RenderPipeline) -> bool {
    fragment_instructions(pipeline, crate::spv::Op::Decorate)
        .iter()
        .any(|d| d.get(1) == Some(&(crate::spv::Decoration::Index as u32)) && d.get(2) == Some(&1))
}

/// Whether the pipeline's fragment stage records `note`.
fn notes(pipeline: &RenderPipeline, note: PrecisionNote) -> bool {
    pipeline
        .stages
        .iter()
        .filter(|s| s.stage == vk::ShaderStage::FRAGMENT)
        .any(|s| s.precision_notes.contains(&note))
}

/// Whether the pipeline's fragment stage records `PrecisionNote::RotatedBlendRounding`.
fn announces_rounding(pipeline: &RenderPipeline) -> bool {
    notes(pipeline, PrecisionNote::RotatedBlendRounding)
}

fn blended(
    source: BlendFactor,
    destination: BlendFactor,
    rgb: BlendOperation,
    alpha: BlendOperation,
) -> ColorAttachmentDescriptor {
    let mut c = ColorAttachmentDescriptor::new(PixelFormat::ARGB8Unorm);
    c.blending_enabled = true;
    c.source_rgb_blend_factor = source;
    c.source_alpha_blend_factor = source;
    c.destination_rgb_blend_factor = destination;
    c.destination_alpha_blend_factor = destination;
    c.rgb_blend_operation = rgb;
    c.alpha_blend_operation = alpha;
    c
}

#[test]
fn argb8_attachments_take_the_output_mask_and_blend_rotated() {
    let Some(bc) = fixture() else {
        return;
    };
    let mut checked = 0;
    for (stem, dev) in devices() {
        let compile = |c, color2| {
            dev.compile_render_pipeline(&descriptor(&bc, c, color2), &Budget::standard())
        };
        // Red and alpha of Metal's channels: the image's green and red.
        let mut masked = ColorAttachmentDescriptor::new(PixelFormat::ARGB8Unorm);
        masked.write_mask = ColorWriteMask::RED | ColorWriteMask::ALPHA;
        let p = match compile(masked, true) {
            Ok(p) => p,
            // A device without the image's attachment refuses it as a need of the device.
            Err(Error::Unsupported(u)) if u.needs != Needs::NotImplemented => continue,
            Err(e) => panic!("{stem}: {e}"),
        };
        checked += 1;
        let state = p.graphics.color_attachments[0].expect("color 0");
        assert_eq!(state.format, vk::Format::R8G8B8A8_UNORM, "{stem}");
        assert_eq!(
            state.write_mask,
            vk::ColorComponentFlags::R | vk::ColorComponentFlags::G,
            "{stem}"
        );
        assert!(state.blend.is_none(), "{stem}");
        assert!(rotates(&p), "{stem}");
        assert!(!second_output(&p), "{stem}");
        // The same function for `RGBA8Unorm` rotates nothing.
        let plain = compile(
            ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm),
            true,
        )
        .unwrap_or_else(|e| panic!("{stem}: RGBA8Unorm: {e}"));
        assert!(!rotates(&plain), "{stem}");
        use BlendFactor as F;
        use BlendOperation as O;
        // Blends the image answers in place.
        for c in [
            blended(F::SourceColor, F::OneMinusDestinationColor, O::Add, O::Add),
            blended(F::One, F::One, O::ReverseSubtract, O::ReverseSubtract),
            blended(F::SourceAlpha, F::DestinationAlpha, O::Min, O::Min),
        ] {
            match compile(c, true) {
                Ok(p) => {
                    let blend = p.graphics.color_attachments[0].and_then(|s| s.blend);
                    assert!(blend.is_some_and(|b| !b.reads_second_output()), "{stem}");
                    assert!(!second_output(&p), "{stem}: {c:?}");
                    // A product is announced; a minimum, and a difference by factors of one,
                    // are exact by construction.
                    let inexact = c.source_rgb_blend_factor == F::SourceColor;
                    assert_eq!(announces_rounding(&p), inexact, "{stem}: {c:?}");
                }
                Err(Error::Unsupported(u)) if u.needs != Needs::NotImplemented => {}
                Err(e) => panic!("{stem}: {c:?}: {e}"),
            }
        }
        // Blends whose color factors read Metal's source alpha: a second output of copies of it.
        let dual = dev.profile().fragment().dual_src_blend;
        for c in [
            blended(F::One, F::OneMinusSourceAlpha, O::Add, O::Add),
            blended(F::SourceAlpha, F::OneMinusSourceAlpha, O::Add, O::Add),
        ] {
            match compile(c, false) {
                Ok(p) => {
                    assert!(dual, "{stem}");
                    let blend = p.graphics.color_attachments[0].and_then(|s| s.blend);
                    assert!(blend.is_some_and(|b| b.reads_second_output()), "{stem}");
                    assert!(second_output(&p) && rotates(&p), "{stem}: {c:?}");
                    // Copies of Metal's source alpha, under factors that round: announced.
                    assert!(shuffles(&p, [3, 3, 3, 3]), "{stem}: {c:?}");
                    assert!(announces_rounding(&p), "{stem}: {c:?}");
                }
                Err(Error::Unsupported(u)) if !dual => {
                    assert_eq!(u.feature, Feature::DualSourceBlending, "{stem}");
                    assert_eq!(
                        u.needs,
                        Needs::AnyOf(vec![vec![Capability::Feature(VkFeature::DualSrcBlend)]]),
                        "{stem}"
                    );
                }
                Err(Error::Unsupported(u)) if u.needs != Needs::NotImplemented => {}
                Err(e) => panic!("{stem}: {c:?}: {e}"),
            }
            // Beside a second attachment the function writes: at or past the dual-source limit,
            // color 2 is stored nowhere, and color 0 keeps its second-output blend. A device with
            // no attachment within the limit refuses.
            let max = dev.profile().limits().max_fragment_dual_src_attachments;
            match compile(c, true) {
                Ok(p) => {
                    assert!(dual && max >= 1, "{stem}");
                    let blend = p.graphics.color_attachments[0].and_then(|s| s.blend);
                    assert!(blend.is_some_and(|b| b.reads_second_output()), "{stem}");
                    assert!(second_output(&p) && rotates(&p), "{stem}: {c:?}");
                    let state = p.graphics.color_attachments[2].expect("color 2");
                    if max <= 2 {
                        assert!(state.write_mask.is_empty(), "{stem}: {c:?}");
                        assert!(state.blend.is_none(), "{stem}: {c:?}");
                    } else {
                        assert_eq!(
                            state.write_mask,
                            vk::ColorComponentFlags::R
                                | vk::ColorComponentFlags::G
                                | vk::ColorComponentFlags::B
                                | vk::ColorComponentFlags::A,
                            "{stem}: {c:?}"
                        );
                    }
                }
                Err(Error::Unsupported(u)) if dual && max == 0 => {
                    assert_eq!(u.feature, Feature::DualSourceBlending, "{stem}");
                    assert_eq!(
                        u.needs,
                        Needs::AnyOf(vec![vec![Capability::Limit {
                            limit: VkLimit::MaxFragmentDualSrcAttachments,
                            required: 2,
                            available: u64::from(max),
                        }]]),
                        "{stem}"
                    );
                }
                Err(Error::Unsupported(u)) if u.needs != Needs::NotImplemented => {}
                Err(e) => panic!("{stem}: {c:?} beside color 2: {e}"),
            }
        }
        // Blends no Vulkan factor gives on the image: the function's own blend over an ordered read
        // of the texel is not built, refused on every device.
        for c in [
            blended(F::DestinationAlpha, F::Zero, O::Add, O::Add),
            blended(F::BlendColor, F::Zero, O::Add, O::Add),
            blended(F::One, F::One, O::Add, O::Subtract),
            blended(F::One, F::One, O::Min, O::Max),
        ] {
            let d = descriptor(&bc, c, true);
            match dev.compile_render_pipeline(&d, &Budget::standard()) {
                Err(Error::Unsupported(u)) => {
                    assert_eq!(
                        (u.feature, &u.needs),
                        (Feature::FramebufferFetch, &Needs::NotImplemented),
                        "{stem}: {c:?}"
                    );
                    let at = u.location.as_ref().and_then(|l| l.attachment());
                    assert_eq!(at, Some(Attachment::Color(0)), "{stem}: {c:?}");
                }
                other => panic!("{stem}: {c:?}: {:?}", other.map(|_| ())),
            }
        }
        // Alpha to coverage over the image.
        let mut d = descriptor(
            &bc,
            ColorAttachmentDescriptor::new(PixelFormat::ARGB8Unorm),
            true,
        );
        d.alpha_to_coverage = true;
        match dev.compile_render_pipeline(&d, &Budget::standard()) {
            Err(Error::Unsupported(u)) => {
                // The refusal names the attachment's pixel format.
                assert_eq!(u.attachment_format, Some(PixelFormat::ARGB8Unorm), "{stem}");
                assert_eq!(
                    (u.feature, u.needs),
                    (Feature::Format, Needs::NotImplemented)
                );
                let at = u.location.as_ref().and_then(|l| l.attachment());
                assert_eq!(at, Some(Attachment::Color(0)), "{stem}");
            }
            other => panic!("{stem}: alpha to coverage: {:?}", other.map(|_| ())),
        }
    }
    assert!(checked > 0);
}

/// A vertex function and a fragment function that writes colors 0 (`float4`), 1 (`float4`) and 2
/// (`float`).
const THREE_TARGETS: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <4 x float> @three_targets_vertex(i32 %vid) {
  %x = uitofp i32 %vid to float
  %p = insertelement <4 x float> <float 0.000000e+00, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>, float %x, i64 0
  ret <4 x float> %p
}

define <{ <4 x float>, <4 x float>, float }> @three_targets_fragment(<4 x float> %pos) {
  %color = fmul <4 x float> %pos, splat (float 1.250000e-01)
  %side = fadd <4 x float> %pos, splat (float 5.000000e-01)
  %depth = extractelement <4 x float> %pos, i64 1
  %a = insertvalue <{ <4 x float>, <4 x float>, float }> undef, <4 x float> %color, 0
  %b = insertvalue <{ <4 x float>, <4 x float>, float }> %a, <4 x float> %side, 1
  %c = insertvalue <{ <4 x float>, <4 x float>, float }> %b, float %depth, 2
  ret <{ <4 x float>, <4 x float>, float }> %c
}

!air.vertex = !{!0}
!air.fragment = !{!4}
!air.version = !{!12}
!air.language_version = !{!13}
!0 = !{ptr @three_targets_vertex, !1, !2}
!1 = !{!10}
!2 = !{!3}
!3 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}
!4 = !{ptr @three_targets_fragment, !5, !9}
!5 = !{!6, !7, !8}
!6 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!7 = !{!"air.render_target", i32 1, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"side"}
!8 = !{!"air.render_target", i32 2, i32 0, !"air.arg_type_name", !"float", !"air.arg_name", !"depth"}
!9 = !{!11}
!10 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!11 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!12 = !{i32 2, i32 8, i32 0}
!13 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// The bitcode of [`THREE_TARGETS`]; `None` (skipped) without `llvm-as`.
fn three_targets() -> Option<Vec<u8>> {
    let dir = std::env::temp_dir().join(format!("m2v-three-targets-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("three_targets.ll");
    std::fs::write(&ll, THREE_TARGETS).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    match r {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected three_targets: {why}"),
    }
}

/// The description of committed profile `stem`.
fn description(stem: &str) -> DeviceDescription {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles")
        .join(format!("{stem}.json"));
    let text = std::fs::read_to_string(path).expect("read profile");
    DeviceDescription::from_khronos_json(&text, None).expect("profile parses")
}

/// The locations the fragment module decorates: its outputs', as it has no varying input.
fn fragment_locations(pipeline: &RenderPipeline) -> Vec<u32> {
    fragment_instructions(pipeline, crate::spv::Op::Decorate)
        .iter()
        .filter(|d| d.get(1) == Some(&(crate::spv::Decoration::Location as u32)))
        .filter_map(|d| d.get(2).copied())
        .collect()
}

/// Color 0 `BGRA10_XR` under premultiplied source-over (a second output lowering adds), color 1
/// `RGBA16Float` written nowhere by its mask, color 2 `R32Float` masked red, unblended: made
/// wherever the device blends dual-source with an attachment within its limit, the colors at or
/// past that limit stored nowhere, and never refused for a limit of three.
#[test]
fn a_rotated_blend_beside_colors_past_the_dual_source_limit_is_made() {
    let Some(bc) = three_targets() else {
        return;
    };
    let lib = Library::from_air(&bc).expect("library");
    let function = |name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            lib.function(name).expect("function"),
        ))
    };
    let mut d = RenderPipelineDescriptor::new(function("three_targets_vertex"));
    d.fragment = Some(function("three_targets_fragment"));
    let mut blit = ColorAttachmentDescriptor::new(PixelFormat::BGRA10XR);
    blit.blending_enabled = true;
    blit.source_rgb_blend_factor = BlendFactor::One;
    blit.source_alpha_blend_factor = BlendFactor::One;
    blit.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
    blit.destination_alpha_blend_factor = BlendFactor::OneMinusSourceAlpha;
    d.color_attachments[0] = Some(blit);
    let mut side = ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float);
    side.write_mask = ColorWriteMask::NONE;
    d.color_attachments[1] = Some(side);
    let mut depth = ColorAttachmentDescriptor::new(PixelFormat::R32Float);
    depth.write_mask = ColorWriteMask::RED;
    d.color_attachments[2] = Some(depth);

    // Devices that made it, by how many of the three colors their limit leaves out.
    let (mut within, mut past) = (0, 0);
    // No committed profile has a limit of three or more: one raised to four stores color 2.
    let mut roomy = description("gate-lavapipe");
    roomy.limits.max_fragment_dual_src_attachments = 4;
    let roomy = Device::from_queries(roomy).expect("device derives");
    let roomy = ("gate-lavapipe, limit 4".to_owned(), roomy);
    for (stem, dev) in devices().into_iter().chain([roomy]) {
        let dual = dev.profile().fragment().dual_src_blend;
        let max = dev.profile().limits().max_fragment_dual_src_attachments;
        match dev.compile_render_pipeline(&d, &Budget::standard()) {
            Ok(p) => {
                assert!(dual && max >= 1, "{stem}");
                let states: Vec<_> = (0..3)
                    .map(|i| p.graphics.color_attachments[i].expect("attachment"))
                    .collect();
                assert!(
                    states[0].blend.is_some_and(|b| b.reads_second_output()),
                    "{stem}"
                );
                assert!(!states[0].write_mask.is_empty(), "{stem}");
                assert!(second_output(&p), "{stem}");
                assert!(states[1].write_mask.is_empty(), "{stem}");
                let stored = match max {
                    0..=2 => vk::ColorComponentFlags::empty(),
                    _ => vk::ColorComponentFlags::R,
                };
                assert_eq!(states[2].write_mask, stored, "{stem}");
                assert!(states[2].blend.is_none(), "{stem}");
                for (i, state) in states.iter().enumerate().skip(max as usize) {
                    assert!(
                        state.write_mask.is_empty() && state.blend.is_none(),
                        "{stem}: color {i}"
                    );
                }
                let locations = fragment_locations(&p);
                assert!(locations.contains(&0), "{stem}: {locations:?}");
                assert!(
                    locations.iter().all(|&l| l < max),
                    "{stem}: {locations:?} past {max}"
                );
                if max < 3 {
                    past += 1;
                } else {
                    within += 1;
                }
            }
            Err(Error::Unsupported(u)) if u.needs != Needs::NotImplemented => {
                // Never for the dual-source limit of the colors the function writes.
                let limit = matches!(&u.needs, Needs::AnyOf(any) if any.iter().flatten().any(|c| {
                    matches!(c, Capability::Limit {
                        limit: VkLimit::MaxFragmentDualSrcAttachments,
                        required,
                        ..
                    } if *required > 1)
                }));
                assert!(!limit, "{stem}: {u:?}");
                if dual && max >= 1 {
                    // A device without the image `BGRA10_XR` is held in.
                    assert_eq!(u.feature, Feature::Format, "{stem}: {u:?}");
                    eprintln!("{stem}: {u}");
                } else if !dual {
                    assert_eq!(u.feature, Feature::DualSourceBlending, "{stem}: {u:?}");
                }
            }
            Err(e) => panic!("{stem}: {e}"),
        }
    }
    assert!(past > 0 && within > 0, "{past} past, {within} within");
}
