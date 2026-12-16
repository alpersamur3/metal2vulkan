//! A blend of a fragment function's second output on a device without dual-source blending: the
//! function blends in place (`metal2vulkan::pipeline::LoweringInputs::dual_source_blends`) and the
//! texels are those the device's own dual-source blend leaves, within the arithmetic of the
//! device's blend unit (a unit of the last place of an 8-bit target, one part in 100,000 of a
//! float one).
//!
//! The owned fixture `engine/xrb_dual.ll`'s `xrb_dual_float` writes a first and a second output,
//! each read from its own buffer at the fragment's texel. Each case draws its blend over a cleared
//! target twice, on the lab's device as it is and on the same device shown through the adapter
//! without `dualSrcBlend` and without the attachment feedback loop
//! (`crate::tests::validation::adapted_instance`: a device of the Bifrost and Valhall Malis'
//! shape, which the validation layer then holds to what it hides). Both are checked as they are
//! made: the first blends in fixed function, the second in the function, the pass of the own
//! inputs form (`crate::render_pass`).
//!
//! `llvm-as` assembles the fixture; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::on_each_device;
    use crate::tests::draw::on_device::{library, pass, read, run, state, target, Buffers, SIDE};
    use crate::tests::validation::{adapted_instance, instance};
    use crate::{
        ClearColor, ColorAttachmentDescriptor, Error, FunctionDescriptor, Library, PixelFormat,
        PrimitiveType, RenderPipelineDescriptor, StageSource, TextureUsage,
    };
    use ash::vk;
    use metal2vulkan::metal::{BlendFactor as F, BlendOperation as O, ColorWriteMask};
    use metal2vulkan_devtools::engine_dir;

    /// One blend: its factors (color source and destination, alpha source and destination), its
    /// operations (color, alpha), its write mask, and the blend colors its draws are made under.
    struct Case {
        name: &'static str,
        factors: [F; 4],
        ops: [O; 2],
        mask: ColorWriteMask,
        constants: &'static [[f32; 4]],
    }

    const CASES: &[Case] = &[
        Case {
            name: "second source over",
            factors: [
                F::One,
                F::OneMinusSource1Color,
                F::One,
                F::OneMinusSource1Alpha,
            ],
            ops: [O::Add, O::Add],
            mask: ColorWriteMask::ALL,
            constants: &[[0.0; 4]],
        },
        Case {
            name: "second source's alpha weights",
            factors: [
                F::Source1Alpha,
                F::OneMinusSource1Alpha,
                F::Source1Alpha,
                F::OneMinusSource1Alpha,
            ],
            ops: [O::Add, O::Add],
            mask: ColorWriteMask::ALL,
            constants: &[[0.0; 4]],
        },
        Case {
            name: "subtractions, destination and saturated factors",
            factors: [
                F::Source1Color,
                F::OneMinusDestinationAlpha,
                F::DestinationAlpha,
                F::SourceAlphaSaturated,
            ],
            ops: [O::Subtract, O::ReverseSubtract],
            mask: ColorWriteMask::ALL,
            constants: &[[0.0; 4]],
        },
        Case {
            name: "blend color, set twice",
            factors: [
                F::BlendColor,
                F::OneMinusSource1Alpha,
                F::BlendAlpha,
                F::OneMinusBlendAlpha,
            ],
            ops: [O::Add, O::Add],
            mask: ColorWriteMask::ALL,
            constants: &[[0.25, 0.5, 0.75, 0.4], [0.9, 0.1, 0.5, 0.8]],
        },
        Case {
            name: "minimum and maximum",
            factors: [F::Source1Color, F::One, F::Source1Alpha, F::One],
            ops: [O::Min, O::Max],
            mask: ColorWriteMask::ALL,
            constants: &[[0.0; 4]],
        },
        Case {
            name: "write mask of red and alpha",
            factors: [
                F::One,
                F::OneMinusSource1Color,
                F::One,
                F::OneMinusSource1Alpha,
            ],
            ops: [O::Add, O::Add],
            mask: ColorWriteMask::RED.union(ColorWriteMask::ALPHA),
            constants: &[[0.0; 4]],
        },
    ];

    /// The fixture's values: lane `lane` of texel `i` of the first (`salt` 0) or second (`salt`
    /// 1) output, spread over `[-0.2, 1.2]` so the clamps of a normalized target are reached.
    fn value(i: u32, lane: u32, salt: u32) -> f32 {
        ((i * 37 + lane * 11 + salt * 17 + 3) % 29) as f32 / 20.0 - 0.2
    }

    fn values(salt: u32) -> Vec<u8> {
        (0..SIDE * SIDE)
            .flat_map(|i| (0..4).map(move |lane| value(i, lane, salt)))
            .flat_map(f32::to_le_bytes)
            .collect()
    }

    /// Every case's texels on each device `instance` lists, in `format`, and whether the device
    /// blends in the function (`in_function`).
    fn draw_all(
        test: &str,
        instance: &crate::Instance,
        library: &Library,
        format: PixelFormat,
        in_function: bool,
    ) -> Vec<Vec<Vec<u8>>> {
        let unit = match format {
            PixelFormat::RGBA32Float => 16,
            _ => 4,
        };
        let mut devices = Vec::new();
        on_each_device(test, instance, |name, _, device| {
            let profile = device.core().translator.profile();
            assert_eq!(
                profile
                    .enabled()
                    .features
                    .contains(&metal2vulkan::device::VkFeature::DualSrcBlend),
                !in_function,
                "{name}: dual-source blending"
            );
            assert_eq!(
                device.core().feedback_loop,
                !in_function,
                "{name}: the feedback loop"
            );
            let function = |n: &str| {
                StageSource::Function(FunctionDescriptor::new(
                    library.function(n).expect("the function"),
                ))
            };
            let mut buffers = Buffers::new(&device);
            let colors = buffers.of(&device, &values(0));
            let seconds = buffers.of(&device, &values(1));
            let width = buffers.of(&device, &SIDE.to_le_bytes());
            let queue = device.new_command_queue(4).expect("a queue");
            let mut texels = Vec::new();
            for case in CASES {
                let mut d = RenderPipelineDescriptor::new(function("xrb_dual_vertex"));
                d.fragment = Some(function("xrb_dual_float"));
                let mut c = ColorAttachmentDescriptor::new(format);
                c.blending_enabled = true;
                c.source_rgb_blend_factor = case.factors[0];
                c.destination_rgb_blend_factor = case.factors[1];
                c.source_alpha_blend_factor = case.factors[2];
                c.destination_alpha_blend_factor = case.factors[3];
                c.rgb_blend_operation = case.ops[0];
                c.alpha_blend_operation = case.ops[1];
                c.write_mask = case.mask;
                d.color_attachments[0] = Some(c);
                let what = format!("{name} {format:?} {}", case.name);
                let state = state(&what, &device, &d);
                let color = target(&device, format, TextureUsage::RENDER_TARGET);
                let mut p = pass(&color, None);
                p.color_attachments[0].clear_color = ClearColor::new(0.3, 0.6, 0.9, 0.5);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&p))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                let draw =
                    |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{what}: {e}"));
                draw(encoder.set_render_pipeline_state(&state));
                draw(encoder.set_fragment_buffer(Some(&colors), 0, 0));
                draw(encoder.set_fragment_buffer(Some(&width), 0, 1));
                draw(encoder.set_fragment_buffer(Some(&seconds), 0, 2));
                for [r, g, b, a] in case.constants.iter().copied() {
                    encoder.set_blend_color(r, g, b, a);
                    draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                }
                encoder.end_encoding();
                run(&what, &command_buffer);
                texels.push(read(&color, unit));
            }
            devices.push(texels);
        });
        devices
    }

    /// The first byte at which texels `a`, of the device's own blend, and `b`, of the function's,
    /// differ by more than the arithmetic of the device's blend unit allows after `draws` draws: for
    /// a 32-bit float target one part in 100,000; for an 8-bit one a unit of the last place
    /// of a draw, and three after several, lavapipe's own blend working in 8-bit fixed point,
    /// which a second draw reads the rounded result of (the function's is `f32`, exact to the
    /// code it stores).
    fn near(format: PixelFormat, draws: usize, a: &[u8], b: &[u8]) -> Option<usize> {
        let units = if draws == 1 { 1 } else { 3 };
        match format {
            PixelFormat::RGBA32Float => {
                let floats = |x: &[u8]| -> Vec<f32> {
                    x.chunks(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect()
                };
                let (a, b) = (floats(a), floats(b));
                (0..a.len()).find(|&i| (a[i] - b[i]).abs() > 1e-5 * a[i].abs().max(1.0))
            }
            _ => (0..a.len()).find(|&i| a[i].abs_diff(b[i]) > units),
        }
    }

    /// Each case's texels from the device that blends in the function are those of the device that
    /// blends in fixed function (the module docs), and the blend changed the target.
    #[test]
    fn a_device_without_dual_source_blending_blends_the_second_output_itself() {
        let Some(library) = library(&engine_dir().join("xrb_dual.ll")) else {
            return;
        };
        let mask = metal2vulkan_adapter::Mask {
            hidden_extensions: vec![
                "VK_EXT_attachment_feedback_loop_layout".to_owned(),
                "VK_EXT_attachment_feedback_loop_dynamic_state".to_owned(),
            ],
            hidden_features: vk::PhysicalDeviceFeatures {
                dual_src_blend: vk::TRUE,
                ..vk::PhysicalDeviceFeatures::default()
            },
            ..metal2vulkan_adapter::Mask::default()
        };
        for format in [PixelFormat::RGBA8Unorm, PixelFormat::RGBA32Float] {
            let native = {
                let instance = instance(&[]);
                draw_all("dual_source_blend", &instance, &library, format, false)
            };
            let adapted = {
                let instance = adapted_instance(&[], mask.clone());
                draw_all("dual_source_blend", &instance, &library, format, true)
            };
            assert!(!native.is_empty() && native.len() == adapted.len());
            for (native, adapted) in native.iter().zip(&adapted) {
                for (case, (a, b)) in CASES.iter().zip(native.iter().zip(adapted)) {
                    let what = format!("{format:?} {}", case.name);
                    assert_eq!(a.len(), b.len(), "{what}");
                    let unit = a.len() / (SIDE * SIDE) as usize;
                    let at = near(format, case.constants.len(), a, b).map(|i| {
                        let t = i / unit * unit;
                        format!(
                            "byte {i}: texel {} natively {:?}, in the function {:?}",
                            t / unit,
                            &a[t..t + unit],
                            &b[t..t + unit]
                        )
                    });
                    assert_eq!(at, None, "{what}: the texels differ");
                    // The blend wrote something: not every texel is the clear color's.
                    let first = &a[..unit];
                    assert!(
                        a.chunks(unit).any(|t| t != first),
                        "{what}: every texel alike"
                    );
                }
            }
            println!(
                "dual_source_blend: {format:?}: {} blends alike",
                CASES.len()
            );
        }
    }
}
