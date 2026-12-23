//! A fragment function's explicit imageblock, drawn: one pass clears a stack per pixel, draws two
//! overlapping breakers into it in order, and stores it into a half array texture, whose texels are
//! compared with values computed by hand. The functions are `fragment_imageblock.ll` (the
//! translator's fixture); the words lie in two `RGBA32Uint` attachments at colors 6 and 7, which
//! the pass has as the consumer makes it and the pipelines take themselves.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, each_device_with};
    use crate::DeviceOptions;
    use metal2vulkan::library::FunctionConstantValue;
    use metal2vulkan::metal::{DataType, VertexFormat};
    use metal2vulkan::pipeline::{
        VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
    };
    use crate::tests::draw::on_device::{
        examples, floats, run, state, Buffers, SIDE,
    };
    use crate::{
        Buffer, ClearColor, ColorAttachmentDescriptor, Device, FunctionDescriptor, IndexClass, Library,
        LoadAction, PixelFormat, PrimitiveType, Region, RenderPassDescriptor,
        RenderPipelineDescriptor, StageSource, StorageMode, StoreAction, Texture,
        TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

    const FIXTURE: &str =
        include_str!("../../../metal2vulkan/src/tests/fragment_imageblock.ll");

    fn fixture() -> Option<Library> {
        match llvm_assemble_text(FIXTURE) {
            Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the library")),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                None
            }
            Err(error) => panic!("{error:?}"),
        }
    }

    fn half(bits: u16) -> f32 {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exponent = i32::from(bits >> 10 & 0x1f);
        let mantissa = f32::from(bits & 0x3ff);
        match exponent {
            0 => sign * mantissa * 2f32.powi(-24),
            31 => sign * f32::INFINITY,
            e => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(e - 15),
        }
    }

    fn texture(
        device: &Device,
        (kind, format): (TextureType, PixelFormat),
        usage: TextureUsage,
        index: u32,
    ) -> Texture {
        let mut d = TextureDescriptor::new(kind, format, SIDE, SIDE);
        d.usage = usage;
        d.storage_mode = StorageMode::Shared;
        if kind == TextureType::Type2DArray {
            d.array_length = 2;
        }
        (device.new_texture(&d, Some(index))).unwrap_or_else(|e| panic!("{format:?}: {e}"))
    }

    /// The halves of slice `slice` of `texture`, `lanes` a texel.
    fn halves(texture: &Texture, slice: u32, lanes: usize) -> Vec<f32> {
        let row = SIDE as usize * lanes * 2;
        let mut bytes = vec![0; row * SIDE as usize];
        let region = Region {
            origin: [0; 3],
            size: [SIDE, SIDE, 1],
        };
        (texture.get_bytes(
            &mut bytes,
            row as u64,
            (row * SIDE as usize) as u64,
            region,
            0,
            slice,
        ))
        .expect("get_bytes");
        (bytes.chunks_exact(2))
            .map(|b| half(u16::from_le_bytes([b[0], b[1]])))
            .collect()
    }

    /// Clear, two breakers (the second over the left half alone), a draw of a pipeline without
    /// the imageblock, and the store; with `split`, a memory barrier between the draws, which
    /// ends the rendering and begins it again over the words as they are.
    #[test]
    fn a_pass_of_an_imageblock_keeps_each_pixels_stack_in_draw_order() {
        let (Some(engine), Some(examples)) = (fixture(), examples()) else {
            return;
        };
        let function = |library: &Library, name: &str| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let pipeline = |fragment: StageSource| {
            let mut d =
                RenderPipelineDescriptor::new(function(&examples, "colored_vertex"));
            d.fragment = Some(fragment);
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::R16Float));
            d
        };
        each_device("fragment imageblock", |name, _, device| {
            device
                .grant_indices(IndexClass::Texture, 4096, 4)
                .expect("indices");
            let clear = state(name, &device, &pipeline(function(&engine, "clear_stack")));
            let add = state(name, &device, &pipeline(function(&engine, "add_breaker")));
            let store = state(name, &device, &pipeline(function(&engine, "store_stack")));
            assert!(add.holds_imageblock_words() && store.holds_imageblock_words());
            // A pipeline with no imageblock, its color 0 masked off: it leaves the words be.
            let mut plain = pipeline(function(&examples, "colored_fragment"));
            plain.color_attachments[0]
                .as_mut()
                .expect("color 0")
                .write_mask = metal2vulkan::metal::ColorWriteMask::NONE;
            let plain = state(name, &device, &plain);
            assert!(!plain.holds_imageblock_words());

            let target = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            let depth = texture(
                &device,
                (TextureType::Type2D, PixelFormat::R16Float),
                target,
                4096,
            );
            let words = [4097, 4098].map(|index| {
                texture(
                    &device,
                    (TextureType::Type2D, PixelFormat::RGBA32Uint),
                    target,
                    index,
                )
            });
            let layers = texture(
                &device,
                (TextureType::Type2DArray, PixelFormat::RGBA16Float),
                TextureUsage::SHADER_WRITE | TextureUsage::SHADER_READ,
                4099,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            for split in [false, true] {
                let mut buffers = Buffers::new(&device);
                let whole = [-1.0f32, -1.0, 3.0, -1.0, -1.0, 3.0];
                let left = [
                    -1.0f32, -1.0, 0.0, -1.0, -1.0, 1.0, 0.0, -1.0, 0.0, 1.0, -1.0, 1.0,
                ];
                let whole = buffers.of(&device, &floats(&whole));
                let left = buffers.of(&device, &floats(&left));
                let color = |buffers: &mut Buffers, rgba: [f32; 4]| {
                    buffers.of(&device, &floats(&rgba.repeat(6)))
                };
                let none = color(&mut buffers, [0.0; 4]);
                let first = color(&mut buffers, [0.25, 0.5, 0.75, 1.0]);
                let second = color(&mut buffers, [0.5, 0.125, 0.375, 1.0]);

                let mut pass = RenderPassDescriptor::default();
                let c = &mut pass.color_attachments[0];
                c.texture = Some(depth.clone());
                c.load_action = LoadAction::Clear;
                c.clear_color = ClearColor::new(0.0, 0.0, 0.0, 0.0);
                for (at, words) in [6, 7].into_iter().zip(&words) {
                    let c = &mut pass.color_attachments[at];
                    c.texture = Some(words.clone());
                    c.load_action = LoadAction::Clear;
                    c.clear_color = ClearColor::new(0.0, 0.0, 0.0, 0.0);
                    c.store_action = StoreAction::DontCare;
                }
                let command = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command.render_command_encoder(&pass))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                let draws = [
                    (&clear, &whole, &none, 3),
                    (&add, &whole, &first, 3),
                    (&add, &left, &second, 6),
                    (&plain, &whole, &none, 3),
                    (&store, &whole, &none, 3),
                ];
                encoder
                    .set_fragment_texture(Some(&layers), 0)
                    .expect("the layers");
                for (state, positions, colors, vertices) in draws {
                    let set = |r: Result<(), crate::Error>| {
                        r.unwrap_or_else(|e| panic!("{name}: {e}"))
                    };
                    set(encoder.set_render_pipeline_state(state));
                    set(encoder.set_vertex_buffer(Some(positions), 0, 0));
                    set(encoder.set_vertex_buffer(Some(colors), 0, 1));
                    set(encoder.draw_primitives(PrimitiveType::Triangle, 0, vertices, 1, 0));
                    if split {
                        set(encoder.memory_barrier());
                    }
                }
                encoder.end_encoding();
                run(name, &command);

                let mask = halves(&depth, 0, 1);
                let [layer0, layer1] = [0, 1].map(|slice| halves(&layers, slice, 4));
                for y in 0..SIDE as usize {
                    for x in 0..SIDE as usize {
                        let at = y * SIDE as usize + x;
                        let both = x < SIDE as usize / 2;
                        // influence.x, minDepth.y, maxDepth.z, minDepth.x
                        let want0 = match both {
                            true => [0.75, 0.125, 0.5, 1.0],
                            false => [0.25, 0.5, 0.5, 1.0],
                        };
                        // level.x, level.z (level.x before the last breaker), level.w,
                        // depthLevel
                        let want1 = match both {
                            true => [2.0, 1.0, 9.0, 110.0],
                            false => [1.0, 0.0, 9.0, 105.0],
                        };
                        let context = format!("{name} split {split} at {x},{y}");
                        assert_eq!(layer0[4 * at..4 * at + 4], want0, "{context}: layer 0");
                        assert_eq!(layer1[4 * at..4 * at + 4], want1, "{context}: layer 1");
                        let prepass = if both { 0.375 } else { 0.75 };
                        assert_eq!(mask[at], prepass, "{context}: color 0");
                    }
                }
                println!("{name}: split {split}: 64 pixels as computed by hand");
            }
        });
    }

    /// A pass of four samples keeps a stack per sample, as Metal's explicit imageblock does: the
    /// second breaker's edge lies through the middle of column 3, so two of each of that column's
    /// samples hold both breakers and two the first alone; a function that shows its sample's
    /// stack, resolved, is then the mean of the two.
    #[test]
    fn a_multisampled_pass_of_an_imageblock_keeps_a_stack_per_sample() {
        let (Some(engine), Some(examples)) = (fixture(), examples()) else {
            return;
        };
        let function = |library: &Library, name: &str| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let pipeline = |fragment: &str| {
            let mut d = RenderPipelineDescriptor::new(function(&examples, "colored_vertex"));
            d.fragment = Some(function(&engine, fragment));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::R16Float));
            d.raster_sample_count = 4;
            d
        };
        each_device("fragment imageblock, four samples", |name, _, device| {
            device
                .grant_indices(IndexClass::Texture, 4096, 4)
                .expect("indices");
            let clear = state(name, &device, &pipeline("clear_stack"));
            let add = state(name, &device, &pipeline("add_breaker"));
            let show = state(name, &device, &pipeline("show_stack"));
            let many = |format: PixelFormat, index: u32| {
                let mut d =
                    TextureDescriptor::new(TextureType::Type2DMultisample, format, SIDE, SIDE);
                d.sample_count = 4;
                d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                d.storage_mode = StorageMode::Private;
                (device.new_texture(&d, Some(index))).unwrap_or_else(|e| panic!("{format:?}: {e}"))
            };
            let depth = many(PixelFormat::R16Float, 4096);
            let words = [4097, 4098].map(|index| many(PixelFormat::RGBA32Uint, index));
            let resolved = texture(
                &device,
                (TextureType::Type2D, PixelFormat::R16Float),
                TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ,
                4099,
            );
            let mut buffers = Buffers::new(&device);
            let whole = [-1.0f32, -1.0, 3.0, -1.0, -1.0, 3.0];
            // Left of pixel 3.5.
            let edge = -0.125f32;
            let left = [
                -1.0f32, -1.0, edge, -1.0, -1.0, 1.0, edge, -1.0, edge, 1.0, -1.0, 1.0,
            ];
            let whole = buffers.of(&device, &floats(&whole));
            let left = buffers.of(&device, &floats(&left));
            let mut color =
                |rgba: [f32; 4]| buffers.of(&device, &floats(&rgba.repeat(6)));
            let none = color([0.0; 4]);
            let first = color([0.25, 0.5, 0.75, 1.0]);
            let second = color([0.5, 0.125, 0.375, 1.0]);
            let mut pass = RenderPassDescriptor::default();
            let c = &mut pass.color_attachments[0];
            c.texture = Some(depth.clone());
            c.load_action = LoadAction::Clear;
            c.store_action = StoreAction::MultisampleResolve;
            c.resolve_texture = Some(resolved.clone());
            for (at, words) in [6, 7].into_iter().zip(&words) {
                let c = &mut pass.color_attachments[at];
                c.texture = Some(words.clone());
                c.load_action = LoadAction::Clear;
                c.clear_color = ClearColor::new(0.0, 0.0, 0.0, 0.0);
                c.store_action = StoreAction::DontCare;
            }
            let queue = device.new_command_queue(4).expect("a queue");
            let command = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command.render_command_encoder(&pass))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            for (state, positions, colors, vertices) in [
                (&clear, &whole, &none, 3),
                (&add, &whole, &first, 3),
                (&add, &left, &second, 6),
                (&show, &whole, &none, 3),
            ] {
                let set =
                    |r: Result<(), crate::Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
                set(encoder.set_render_pipeline_state(state));
                set(encoder.set_vertex_buffer(Some(positions), 0, 0));
                set(encoder.set_vertex_buffer(Some(colors), 0, 1));
                set(encoder.draw_primitives(PrimitiveType::Triangle, 0, vertices, 1, 0));
            }
            encoder.end_encoding();
            run(name, &command);
            let shown = halves(&resolved, 0, 1);
            for y in 0..SIDE as usize {
                for x in 0..SIDE as usize {
                    let want = match x {
                        0..=2 => 0.75,
                        3 => 0.5,
                        _ => 0.25,
                    };
                    assert_eq!(shown[y * SIDE as usize + x], want, "{name} at {x},{y}");
                }
            }
            println!("{name}: four samples: each sample's stack as computed by hand");
        });
    }

    /// The phone's lost frames (kit 64): a state whose content for the pass is not made fails at its
    /// set, and a consumer that cannot fail skips that pipeline's draws alone. Beside it: a pass of
    /// an imageblock that lacks a colour the pipeline names past its last one is drawn.
    #[test]
    fn a_pipeline_not_made_at_its_set_costs_only_its_draws() {
        let Some(examples) = examples() else {
            return;
        };
        let function = |name: &str| {
            StageSource::Function(FunctionDescriptor::new(
                examples.function(name).expect("the function"),
            ))
        };
        let pipeline = |colors: usize| {
            let mut d = RenderPipelineDescriptor::new(function("colored_vertex"));
            d.fragment = Some(function("colored_fragment"));
            for at in 0..colors {
                d.color_attachments[at] =
                    Some(ColorAttachmentDescriptor::new(PixelFormat::R16Float));
            }
            d
        };
        each_device("a pipeline not made at its set", |name, _, device| {
            device
                .grant_indices(IndexClass::Texture, 4096, 4)
                .expect("indices");
            let good = state(name, &device, &pipeline(1));
            let two = state(name, &device, &pipeline(2));
            let mut deep = pipeline(1);
            deep.depth_format = Some(PixelFormat::Depth32Float);
            let deep = state(name, &device, &deep);

            let target = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            let color = texture(
                &device,
                (TextureType::Type2D, PixelFormat::R16Float),
                target,
                4096,
            );
            let words = [4097, 4098].map(|index| {
                texture(
                    &device,
                    (TextureType::Type2D, PixelFormat::RGBA32Uint),
                    target,
                    index,
                )
            });
            let mut pass = RenderPassDescriptor::default();
            let c = &mut pass.color_attachments[0];
            c.texture = Some(color.clone());
            c.load_action = LoadAction::Clear;
            c.clear_color = ClearColor::new(0.0, 0.0, 0.0, 0.0);
            for (at, words) in [6, 7].into_iter().zip(&words) {
                let c = &mut pass.color_attachments[at];
                c.texture = Some(words.clone());
                c.load_action = LoadAction::Clear;
                c.store_action = StoreAction::DontCare;
            }
            let mut buffers = Buffers::new(&device);
            let whole = buffers.of(&device, &floats(&[-1.0f32, -1.0, 3.0, -1.0, -1.0, 3.0]));
            let value = [0.25f32, 0.5, 0.75, 1.0].repeat(3);
            let value = buffers.of(&device, &floats(&value));
            let queue = device.new_command_queue(4).expect("a queue");
            let command = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command.render_command_encoder(&pass))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            encoder
                .set_vertex_buffer(Some(&whole), 0, 0)
                .expect("positions");
            encoder
                .set_vertex_buffer(Some(&value), 0, 1)
                .expect("colors");
            // A depth format the pass has no attachment for: not made for the pass.
            encoder
                .set_render_pipeline_state(&deep)
                .expect_err("not made for the pass");
            (encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0))
                .expect_err("its draw is refused");
            encoder.skip_draws_until_next_pipeline();
            (encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0))
                .unwrap_or_else(|e| panic!("{name}: skipped: {e}"));
            // The next state draws again, and the colour it names past the pass's is dropped.
            (encoder.set_render_pipeline_state(&two))
                .unwrap_or_else(|e| panic!("{name}: a lacked colour beside the words: {e}"));
            (encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            (encoder.set_render_pipeline_state(&good)).unwrap_or_else(|e| panic!("{name}: {e}"));
            encoder.end_encoding();
            run(name, &command);
            assert!(halves(&color, 0, 1).iter().all(|&v| v == 0.25), "{name}");
        });
    }

    /// A layered pass's programmable blending (the window's shadow, whose set failed with
    /// `needs pipeline input: RenderTargetArrayIndex`): every sample of every layer of two
    /// four-sample 2D array attachments is given its own contents, and a fragment function then
    /// fetches both colors and writes a value that is not linear in them. Each layer resolves to
    /// the mean of its own samples' results, with the layer selected by the vertex function's index
    /// (amplification 1) or by the amplification's offset (2). Color 1 holds in its second channel
    /// the `[[render_target_array_index]]` the fragment function declares, the layer drawn.
    #[test]
    fn a_fetch_from_an_array_attachment_reads_the_drawn_layer() {
        const LAYERED: &str = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <{ <4 x float>, i32 }> @layered_vertex(i32 %0, i32 %1) {
  %3 = and i32 %0, 1
  %4 = shl i32 %3, 2
  %5 = add i32 %4, -1
  %6 = sitofp i32 %5 to float
  %7 = lshr i32 %0, 1
  %8 = shl i32 %7, 2
  %9 = add i32 %8, -1
  %10 = sitofp i32 %9 to float
  %11 = insertelement <4 x float> <float 0.000000e+00, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>, float %6, i32 0
  %12 = insertelement <4 x float> %11, float %10, i32 1
  %13 = insertvalue <{ <4 x float>, i32 }> undef, <4 x float> %12, 0
  %14 = insertvalue <{ <4 x float>, i32 }> %13, i32 %1, 1
  ret <{ <4 x float>, i32 }> %14
}

define <{ float, <2 x float> }> @init_fragment(<4 x float> %0, i32 %1, i32 %2) {
  %4 = shl i32 %2, 2
  %5 = add i32 %4, %1
  %6 = uitofp i32 %5 to float
  %7 = fmul float %6, 0x3FB0101020000000
  %8 = uitofp i32 %2 to float
  %9 = fmul float %8, 5.000000e-01
  %10 = uitofp i32 %1 to float
  %11 = fmul float %10, 1.250000e-01
  %12 = fadd float %9, %11
  %13 = insertelement <2 x float> zeroinitializer, float %12, i32 0
  %14 = insertvalue <{ float, <2 x float> }> undef, float %7, 0
  %15 = insertvalue <{ float, <2 x float> }> %14, <2 x float> %13, 1
  ret <{ float, <2 x float> }> %15
}

define <{ float, <2 x float> }> @blend_fragment(<4 x float> %0, i32 %1, float %2, <2 x float> %3) {
  %5 = extractelement <2 x float> %3, i32 0
  %6 = fmul float %5, %5
  %7 = fmul float %6, 5.000000e-01
  %8 = fmul float %2, 2.500000e-01
  %9 = fadd float %7, %8
  %10 = uitofp i32 %1 to float
  %11 = fmul float %10, 5.000000e-01
  %12 = insertelement <2 x float> %3, float %11, i32 1
  %13 = insertvalue <{ float, <2 x float> }> undef, float %9, 0
  %14 = insertvalue <{ float, <2 x float> }> %13, <2 x float> %12, 1
  ret <{ float, <2 x float> }> %14
}

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8}
!air.vertex = !{!9}
!air.fragment = !{!16, !23}
!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 27, i32 2]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 7, !"frame-pointer", i32 2}
!3 = !{i32 7, !"air.max_device_buffers", i32 31}
!4 = !{i32 7, !"air.max_constant_buffers", i32 31}
!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!6 = !{i32 7, !"air.max_textures", i32 128}
!7 = !{i32 7, !"air.max_read_write_textures", i32 8}
!8 = !{i32 7, !"air.max_samplers", i32 16}
!9 = !{ptr @layered_vertex, !10, !13}
!10 = !{!11, !12}
!11 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!12 = !{!"air.render_target_array_index", !"air.arg_type_name", !"uint", !"air.arg_name", !"layer"}
!13 = !{!14, !15}
!14 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}
!15 = !{i32 1, !"air.instance_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"iid"}
!16 = !{ptr @init_fragment, !17, !20}
!17 = !{!18, !19}
!18 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float"}
!19 = !{!"air.render_target", i32 1, i32 0, !"air.arg_type_name", !"float2"}
!20 = !{!21, !22, !26}
!21 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!22 = !{i32 1, !"air.sample_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"sample"}
!23 = !{ptr @blend_fragment, !17, !24}
!24 = !{!21, !25, !27, !28}
!25 = !{i32 1, !"air.render_target_array_index", !"air.arg_type_name", !"uint", !"air.arg_name", !"layer"}
!26 = !{i32 2, !"air.render_target_array_index", !"air.arg_type_name", !"uint", !"air.arg_name", !"layer"}
!27 = !{i32 2, !"air.render_target", i32 0, !"air.arg_type_name", !"float"}
!28 = !{i32 3, !"air.render_target", i32 1, !"air.arg_type_name", !"float2"}
"#;
        let library = match llvm_assemble_text(LAYERED) {
            Ok(bitcode) => Library::from_air(&bitcode).expect("the library"),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("{error:?}"),
        };
        let function = |name: &str| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let pipeline = |fragment: &str, amp: u32| {
            let mut d = RenderPipelineDescriptor::new(function("layered_vertex"));
            d.fragment = Some(function(fragment));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::R8Unorm));
            d.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RG16Float));
            d.input_primitive_topology = metal2vulkan::metal::PrimitiveTopologyClass::Triangle;
            d.raster_sample_count = 4;
            d.max_vertex_amplification_count = amp;
            d
        };
        each_device("a fetch in a layered pass", |name, _, device| {
            device
                .grant_indices(IndexClass::Texture, 4096, 16)
                .expect("indices");
            let init = state(name, &device, &pipeline("init_fragment", 1));
            for (case, amp) in [1u32, 2].into_iter().enumerate() {
                let blend = state(name, &device, &pipeline("blend_fragment", amp));
                let base = 4096 + 4 * case as u32;
                let many = |format: PixelFormat, index: u32| {
                    let mut d = TextureDescriptor::new(
                        TextureType::Type2DMultisampleArray,
                        format,
                        SIDE,
                        SIDE,
                    );
                    d.sample_count = 4;
                    d.array_length = 2;
                    d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                    d.storage_mode = StorageMode::Private;
                    (device.new_texture(&d, Some(index))).unwrap_or_else(|e| panic!("{format:?}: {e}"))
                };
                let colors = [
                    many(PixelFormat::R8Unorm, base),
                    many(PixelFormat::RG16Float, base + 1),
                ];
                let resolved = [(PixelFormat::R8Unorm, base + 2), (PixelFormat::RG16Float, base + 3)]
                    .map(|(format, index)| {
                        texture(
                            &device,
                            (TextureType::Type2DArray, format),
                            TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ,
                            index,
                        )
                    });
                let mut pass = RenderPassDescriptor::default();
                for at in 0..2 {
                    let c = &mut pass.color_attachments[at];
                    c.texture = Some(colors[at].clone());
                    c.load_action = LoadAction::Clear;
                    c.store_action = StoreAction::MultisampleResolve;
                    c.resolve_texture = Some(resolved[at].clone());
                }
                pass.render_target_array_length = 2;
                let queue = device.new_command_queue(4).expect("a queue");
                let command = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command.render_command_encoder(&pass))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                let set = |r: Result<(), crate::Error>| {
                    r.unwrap_or_else(|e| panic!("{name}: amplification {amp}: {e}"))
                };
                set(encoder.set_render_pipeline_state(&init));
                set(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 2, 0));
                set(encoder.set_render_pipeline_state(&blend));
                if amp == 2 {
                    encoder.set_vertex_amplification(2, &[[0, 0], [1, 0]]);
                }
                // By the vertex function's index, two instances; by the amplification, one.
                set(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 3 - amp, 0));
                encoder.end_encoding();
                run(name, &command);

                for layer in 0..2u32 {
                    let results: Vec<f32> = (0..4)
                        .map(|sample| {
                            let before = ((sample + 4 * layer) * 16) as f32 / 255.0;
                            let x = layer as f32 * 0.5 + sample as f32 * 0.125;
                            ((x * x * 0.5 + before * 0.25) * 255.0).round() / 255.0
                        })
                        .collect();
                    let want = results.iter().sum::<f32>() / 4.0;
                    let mut bytes = vec![0; (SIDE * SIDE) as usize];
                    let region = Region {
                        origin: [0; 3],
                        size: [SIDE, SIDE, 1],
                    };
                    (resolved[0].get_bytes(
                        &mut bytes,
                        u64::from(SIDE),
                        u64::from(SIDE * SIDE),
                        region,
                        0,
                        layer,
                    ))
                    .expect("get_bytes");
                    for &got in &bytes {
                        let got = f32::from(got) / 255.0;
                        assert!(
                            (got - want).abs() < 1.5 / 255.0,
                            "{name}: amplification {amp} layer {layer}: color 0 {got}, not {want}"
                        );
                    }
                    let want = [layer as f32 * 0.5 + 0.1875, layer as f32 * 0.5];
                    for texel in halves(&resolved[1], layer, 2).chunks_exact(2) {
                        assert_eq!(texel, want, "{name}: amplification {amp} layer {layer}: color 1");
                    }
                }
                println!("{name}: amplification {amp}: each layer's samples blended from its own");
            }
        });
    }

    /// The window's shadow (kit 65's rows: `v=vsMeshShadowCaster
    /// f=fsMeshShadowCasterProgrammableBlending s4 c10`, `needs pipeline input:
    /// RenderTargetArrayIndex` at its set): CoreRE's own pair, set in a layered pass of
    /// four-sample 2D array attachments, the fragment function fetching color 1.
    #[test]
    fn corere_mesh_shadow_caster_is_set_in_its_layered_pass() {
        let Ok(path) = std::env::var("METAL2VULKAN_CORERE_METALLIB") else {
            return;
        };
        let library =
            Library::parse(&std::fs::read(path).expect("the metallib")).expect("the library");
        fn options() -> DeviceOptions {
            DeviceOptions {
                described: Some(|_| {
                    let text = include_str!("../../../metal2vulkan/src/tests/turnip_a830.json");
                    metal2vulkan::device::DeviceDescription::from_khronos_json(text, None)
                        .expect("profile parses")
                }),
                ..DeviceOptions::default()
            }
        }
        each_device_with("mesh shadow caster", options, |name, _, device| {
            device.grant_indices(IndexClass::Sampler, 2048, 16).expect("sampler indices");
            device.grant_indices(IndexClass::Texture, 4096, 64).expect("texture indices");
            let mut index = 4096;
            let mut failed = Vec::new();
            for amp in [1u32, 2] {
                let function = |n: &str| {
                    let f = library.function(n).expect("the function");
                    let constants = f.function_constants_dictionary().expect("constants");
                    let mut fd = FunctionDescriptor::new(f);
                    for (name, c) in constants {
                        let ty = c.data_type();
                        let len = if ty == DataType::Bool { 1 } else { 4 };
                        (fd.constants.by_name).insert(name, FunctionConstantValue::new(ty, vec![0u8; len]));
                    }
                    fd.specialized = true;
                    StageSource::Function(fd)
                };
                let mut d = RenderPipelineDescriptor::new(function("vsMeshShadowCaster"));
                d.fragment = Some(function("fsMeshShadowCasterProgrammableBlending"));
                d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::R8Unorm));
                d.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RG16Float));
                d.input_primitive_topology = metal2vulkan::metal::PrimitiveTopologyClass::Triangle;
                d.raster_sample_count = 4;
                d.max_vertex_amplification_count = amp;
                let mut v = VertexDescriptor::new();
                v.attributes.insert(0, VertexAttributeDescriptor::new(VertexFormat::Float3, 0, 1));
                v.layouts.insert(1, VertexBufferLayoutDescriptor::new(Some(12)));
                d.vertex_descriptor = Some(v);
                let number = |samplers: &[crate::NumberedSampler]| {
                    Ok((0..samplers.len()).map(|at| 2048 + at as u32).collect())
                };
                let state = device
                    .new_render_pipeline_state(&d, number)
                    .and_then(|s| s.finish_pipeline().map(|()| s))
                    .unwrap_or_else(|e| panic!("{name}: amp {amp}: create: {e}"));
                for layers in [1u32, 2] {
                    let mut target = |format: PixelFormat| {
                        let mut t = TextureDescriptor::new(TextureType::Type2DMultisampleArray, format, 64, 64);
                        t.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                        t.storage_mode = StorageMode::Private;
                        t.sample_count = 4;
                        t.array_length = layers;
                        index += 1;
                        device.new_texture(&t, Some(index)).expect("a target")
                    };
                    let mut pass = RenderPassDescriptor::default();
                    pass.color_attachments[0].texture = Some(target(PixelFormat::R8Unorm));
                    pass.color_attachments[1].texture = Some(target(PixelFormat::RG16Float));
                    pass.render_target_array_length = if layers > 1 { layers } else { 0 };
                    let queue = device.new_command_queue(4).expect("a queue");
                    let command = queue.command_buffer().expect("a command buffer");
                    let mut encoder = command.render_command_encoder(&pass).expect("an encoder");
                    if let Err(e) = encoder.set_render_pipeline_state(&state) {
                        failed.push(format!("amp {amp} layers {layers}: {e}"));
                    }
                    encoder.end_encoding();
                }
            }
            assert!(failed.is_empty(), "{name}: {failed:#?}");
        });
    }

    /// CoreRE's window breakthrough pipelines made through the runtime, the translator reading the
    /// Galaxy S25's Turnip (`turnip_a830.json`), where `METAL2VULKAN_CORERE_METALLIB` names CoreRE's
    /// metallib (not part of the tree): each vertex amplification, depth format, mask format and
    /// value of the function constants, with a stated vertex descriptor and, for the mesh function,
    /// the one a consumer builds from the function's attributes.
    #[test]
    fn corere_breakthrough_states_are_made() {
        let Ok(path) = std::env::var("METAL2VULKAN_CORERE_METALLIB") else {
            eprintln!("SKIPPED: METAL2VULKAN_CORERE_METALLIB unset");
            return;
        };
        let library =
            Library::parse(&std::fs::read(path).expect("the metallib")).expect("the library");
        let mesh = "vsBreakthroughMeshDraw";
        let full = "vsBreakthroughSceneResolveSDFPass";
        let pipelines = [
            (full, "fsBreakthroughMeshClearImageBlock"),
            (mesh, "fsBreakthroughMeshDrawBreakersProgrammableBlending"),
            (mesh, "fsBreakthroughMeshDrawBreakeesProgrammableBlending"),
            (full, "fsBreakthroughMeshStoreBreakers"),
        ];
        fn options() -> DeviceOptions {
            DeviceOptions {
                described: Some(|_| {
                    let text = include_str!("../../../metal2vulkan/src/tests/turnip_a830.json");
                    metal2vulkan::device::DeviceDescription::from_khronos_json(text, None)
                        .expect("profile parses")
                }),
                ..DeviceOptions::default()
            }
        }
        each_device_with("corere breakthrough", options, |name, _, device| {
            let core = device.core();
            println!(
                "{name}: feedback_loop {} raster_order {} tile_image {}",
                core.feedback_loop, core.raster_order, core.tile_image_color_read
            );
            let first = 2048;
            device
                .grant_indices(IndexClass::Sampler, first, 16)
                .expect("sampler indices");
            let mut made = 0;
            let mut failed: std::collections::BTreeMap<String, Vec<String>> = Default::default();
            for (vertex, fragment) in pipelines {
                for (amplification, samples) in [(1u32, 1u32), (2, 1), (1, 4), (2, 4)] {
                    for depth in [None, Some(PixelFormat::Depth32Float)] {
                        for bits in 0..16u32 {
                            let function = |n: &str| {
                                let mut fd = FunctionDescriptor::new(
                                    library.function(n).expect("the function"),
                                );
                                for (at, index) in [35, 89, 165, 166].into_iter().enumerate() {
                                    fd.constants.by_index.insert(
                                        index,
                                        FunctionConstantValue::new(
                                            DataType::Bool,
                                            vec![u8::from(bits & 1 << at != 0)],
                                        ),
                                    );
                                }
                                fd.specialized = true;
                                StageSource::Function(fd)
                            };
                            let mut d = RenderPipelineDescriptor::new(function(vertex));
                            d.fragment = Some(function(fragment));
                            d.depth_format = depth;
                            d.input_primitive_topology =
                                metal2vulkan::metal::PrimitiveTopologyClass::Triangle;
                            d.max_vertex_amplification_count = amplification;
                            d.raster_sample_count = samples;
                            if bits & 8 != 0 {
                                d.color_attachments[0] =
                                    Some(ColorAttachmentDescriptor::new(PixelFormat::R16Float));
                            }
                            if vertex == mesh {
                                let mut v = VertexDescriptor::new();
                                v.attributes.insert(
                                    0,
                                    VertexAttributeDescriptor::new(VertexFormat::Float3, 0, 0),
                                );
                                v.layouts
                                    .insert(0, VertexBufferLayoutDescriptor::new(Some(12)));
                                d.vertex_descriptor = Some(v);
                            }
                            // Each constexpr sampler (the clipping ones) at an index, as the
                            // consumer's bridge numbers them.
                            let number = |samplers: &[crate::NumberedSampler]| {
                                Ok((0..samplers.len()).map(|at| first + at as u32).collect())
                            };
                            match device
                                .new_render_pipeline_state(&d, number)
                                .and_then(|s| s.finish_pipeline().map(|()| s))
                            {
                                Ok(_) => made += 1,
                                Err(e) => failed.entry(e.to_string()).or_default().push(format!(
                                    "{fragment} amp{amplification} s{samples} depth {} fc {bits:04b}",
                                    depth.is_some()
                                )),
                            }
                        }
                    }
                }
            }
            println!("{name}: {made} states made");
            for (error, which) in &failed {
                println!("{name}: {} x {error}\n    e.g. {}", which.len(), which[0]);
            }
            assert!(failed.is_empty(), "{name}: {} refusals", failed.len());
        });
    }

    /// The mesh pipelines the Galaxy S25 refused at four samples (`bt no MeshDrawBreakers s4
    /// invalid des~hError }`), with what CoreRE's own resources state: the technique of
    /// `breakthroughMaskTechniques.rematerialdefinition` (blending off, its constants) against the
    /// camera graph's main pass (depth and stencil at the camera's samples, here the one format of
    /// both, as the runtime builds no pipeline of two; color 0 the view's color). The mesh functions write one `half` at color 0, so a color 0 of four channels
    /// is Metal's pipeline error ("fragment shader color output does not have enough components",
    /// `DescriptorError::ColorAttachment`), and the breakthrough's own `R16Float` is made. Where
    /// `METAL2VULKAN_CORERE_METALLIB` names CoreRE's metallib.
    #[test]
    fn corere_breakthrough_main_pass_variant_is_refused_as_metal_refuses_it() {
        let Ok(path) = std::env::var("METAL2VULKAN_CORERE_METALLIB") else {
            eprintln!("SKIPPED: METAL2VULKAN_CORERE_METALLIB unset");
            return;
        };
        let library =
            Library::parse(&std::fs::read(path).expect("the metallib")).expect("the library");
        fn options() -> DeviceOptions {
            DeviceOptions {
                described: Some(|_| {
                    let text = include_str!("../../../metal2vulkan/src/tests/turnip_a830.json");
                    metal2vulkan::device::DeviceDescription::from_khronos_json(text, None)
                        .expect("profile parses")
                }),
                ..DeviceOptions::default()
            }
        }
        each_device_with("corere main pass", options, |name, _, device| {
            let first = 2048;
            device
                .grant_indices(IndexClass::Sampler, first, 16)
                .expect("sampler indices");
            for fragment in [
                "fsBreakthroughMeshDrawBreakersProgrammableBlending",
                "fsBreakthroughMeshDrawBreakeesProgrammableBlending",
            ] {
                for color in [
                    PixelFormat::R16Float,
                    PixelFormat::BGRA8Unorm,
                    PixelFormat::BGRA8UnormSRGB,
                    PixelFormat::RGBA16Float,
                ] {
                    let function = |n: &str| {
                        let mut fd =
                            FunctionDescriptor::new(library.function(n).expect("the function"));
                        for (index, value) in [(35, false), (89, true), (165, true), (166, true)] {
                            fd.constants.by_index.insert(
                                index,
                                FunctionConstantValue::new(DataType::Bool, vec![u8::from(value)]),
                            );
                        }
                        fd.specialized = true;
                        StageSource::Function(fd)
                    };
                    let mut d = RenderPipelineDescriptor::new(function("vsBreakthroughMeshDraw"));
                    d.fragment = Some(function(fragment));
                    d.depth_format = Some(PixelFormat::Depth32FloatStencil8);
                    d.stencil_format = Some(PixelFormat::Depth32FloatStencil8);
                    d.input_primitive_topology =
                        metal2vulkan::metal::PrimitiveTopologyClass::Triangle;
                    d.max_vertex_amplification_count = 2;
                    d.raster_sample_count = 4;
                    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(color));
                    let mut v = VertexDescriptor::new();
                    v.attributes.insert(
                        0,
                        VertexAttributeDescriptor::new(VertexFormat::Float3, 0, 0),
                    );
                    v.layouts
                        .insert(0, VertexBufferLayoutDescriptor::new(Some(12)));
                    d.vertex_descriptor = Some(v);
                    let number = |samplers: &[crate::NumberedSampler]| {
                        Ok((0..samplers.len()).map(|at| first + at as u32).collect())
                    };
                    let made = device
                        .new_render_pipeline_state(&d, number)
                        .and_then(|s| s.finish_pipeline().map(|()| s))
                        .map(|_| ())
                        .map_err(|e| e.to_string());
                    println!("{name}: {fragment} s4 color {color:?}: {made:?}");
                    match color {
                        PixelFormat::R16Float => assert_eq!(made, Ok(())),
                        _ => {
                            let text = made.expect_err("four channels, one component");
                            assert!(
                                text.contains(
                                    "invalid descriptor: ColorAttachment { index: 0, metal: NilWithError }"
                                ),
                                "{text}"
                            );
                        }
                    }
                }
            }
        });
    }

    /// CoreRE's own window breakthrough chain, drawn at the phone's 192 x 160, where
    /// `METAL2VULKAN_CORERE_METALLIB` names CoreRE's metallib (not part of the tree): the clear,
    /// three breakers in rasterization order (levels 1, 2 and 5 over different rectangles), the
    /// breakees, the first breaker again, and the store into the layer texture's slices (slots 0
    /// to 4: two slices), with the phone's constants and vertex descriptor, the mask at color 0
    /// beside the imageblock words; then a second frame without the mesh draws; then the three
    /// SDF passes over each frame's layers. Every texel of both slices is compared with values
    /// computed by hand.
    #[test]
    fn corere_breakthrough_chain_stores_what_is_computed_by_hand() {
        let Ok(path) = std::env::var("METAL2VULKAN_CORERE_METALLIB") else {
            eprintln!("SKIPPED: METAL2VULKAN_CORERE_METALLIB unset");
            return;
        };
        const WIDTH: u32 = 192;
        const HEIGHT: u32 = 160;
        let library =
            Library::parse(&std::fs::read(path).expect("the metallib")).expect("the library");
        let function = |name: &str| {
            let mut fd = FunctionDescriptor::new(library.function(name).expect("the function"));
            // The phone's: no clipping, runtime constants, both masks.
            for (index, on) in [(35, false), (89, true), (165, true), (166, true)] {
                fd.constants.by_index.insert(
                    index,
                    FunctionConstantValue::new(DataType::Bool, vec![u8::from(on)]),
                );
            }
            fd.specialized = true;
            StageSource::Function(fd)
        };
        let mesh = "vsBreakthroughMeshDraw";
        let full = "vsBreakthroughSceneResolveSDFPass";
        let pipeline = |vertex: &str, fragment: &str| {
            let mut d = RenderPipelineDescriptor::new(function(vertex));
            d.fragment = Some(function(fragment));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::R16Float));
            if vertex == mesh {
                d.max_vertex_amplification_count = 2;
                let mut v = VertexDescriptor::new();
                v.attributes
                    .insert(0, VertexAttributeDescriptor::new(VertexFormat::Float3, 0, 0));
                v.layouts
                    .insert(0, VertexBufferLayoutDescriptor::new(Some(12)));
                d.vertex_descriptor = Some(v);
            }
            d
        };
        each_device("corere chain", |name, _, device| {
            device
                .grant_indices(IndexClass::Texture, 4096, 16)
                .expect("indices");
            device
                .grant_indices(IndexClass::Sampler, 2048, 64)
                .expect("sampler indices");
            let number = |samplers: &[crate::NumberedSampler]| {
                Ok((0..samplers.len()).map(|at| 2048 + at as u32).collect())
            };
            let state = |vertex: &str, fragment: &str| {
                let state = device
                    .new_render_pipeline_state(&pipeline(vertex, fragment), number)
                    .unwrap_or_else(|e| panic!("{name} {fragment}: {e}"));
                state.finish_pipeline().expect("finished");
                state
            };
            let clear = state(full, "fsBreakthroughMeshClearImageBlock");
            let breakers = state(mesh, "fsBreakthroughMeshDrawBreakersProgrammableBlending");
            let breakees = state(mesh, "fsBreakthroughMeshDrawBreakeesProgrammableBlending");
            let store = state(full, "fsBreakthroughMeshStoreBreakers");

            let make = |kind: TextureType,
                        format: PixelFormat,
                        usage: TextureUsage,
                        layers: u32,
                        index: u32| {
                let mut d = TextureDescriptor::new(kind, format, WIDTH, HEIGHT);
                d.usage = usage;
                d.storage_mode = StorageMode::Shared;
                d.array_length = layers;
                (device.new_texture(&d, Some(index))).unwrap_or_else(|e| panic!("{format:?}: {e}"))
            };
            let target = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            let mask = make(TextureType::Type2D, PixelFormat::R16Float, target, 1, 4096);
            let words = [4097, 4098].map(|index| {
                make(TextureType::Type2D, PixelFormat::RGBA32Uint, target, 1, index)
            });
            let both = TextureUsage::SHADER_WRITE | TextureUsage::SHADER_READ;
            let layers = make(TextureType::Type2DArray, PixelFormat::RGBA16Float, both, 2, 4099);

            let mut buffers = Buffers::sized(&device, 1 << 20);
            // re::BreakthroughGPUData: 448 bytes a focus level; maxOrderedFocusLevel at byte 4
            // of the first, the level's breakerTextureSlot at byte 60 of its own.
            let mut data = vec![0u8; 8 * 448];
            data[4..6].copy_from_slice(&5u16.to_le_bytes());
            for level in 1..=5usize {
                data[level * 448 + 60] = level as u8 - 1;
            }
            let data = buffers.of(&device, &data);
            // BreakthroughTextureSlotsData: maxBreakerTextureSlot.
            let mut slots = vec![0u8; 512];
            slots[0] = 4;
            slots[1] = 2;
            let slots = buffers.of(&device, &slots);
            // EnableBreakthroughMaskGeneration, EnableBlendingMaskGeneration.
            let constants: Vec<u8> = [1u64, 1, 0, 0, 0, 0, 0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let constants = buffers.of(&device, &constants);
            // BreakthroughMeshPerEntityData: the ordered focus level at byte 6, the influence at
            // byte 8, no transform offset.
            let entity = |buffers: &mut Buffers, level: u16, influence: f32| {
                let mut e = vec![0u8; 256];
                e[6..8].copy_from_slice(&level.to_le_bytes());
                e[8..12].copy_from_slice(&influence.to_le_bytes());
                // writeToDepthConflictMask: the breaker's depth goes to the mask.
                e[20] = 1;
                buffers.of(&device, &e)
            };
            let entities = [
                entity(&mut buffers, 1, 0.5),
                entity(&mut buffers, 2, 1.0),
                entity(&mut buffers, 5, 0.25),
            ];
            let zero = buffers.of(&device, &vec![0u8; 4096]);
            let intersections = buffers.of(&device, &vec![0u8; 4096]);
            let identity: Vec<u8> = floats(&[
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]);
            let identity = buffers.of(&device, &identity);
            // Rectangles in NDC at z 0.5, two triangles each.
            let rectangle = |buffers: &mut Buffers, x: [f32; 2], y: [f32; 2]| {
                let [l, r] = x;
                let [b, t] = y;
                let corners = [[l, b], [r, b], [l, t], [r, b], [r, t], [l, t]];
                let bytes: Vec<f32> = corners.iter().flat_map(|c| [c[0], c[1], 0.5]).collect();
                buffers.of(&device, &floats(&bytes))
            };
            // A: x <= 144: CoreRE's vertex function moves each vertex outward by
            // sign(position) * (0.0068, 0.0139) in NDC, so A's right edge at 0.5 covers the
            // centre of column 144. B: x < 96. C: y < 80 (the top half); edges at 0 stay.
            let shapes = [
                rectangle(&mut buffers, [-1.0, 0.5], [-1.0, 1.0]),
                rectangle(&mut buffers, [-1.0, 0.0], [-1.0, 1.0]),
                rectangle(&mut buffers, [-1.0, 1.0], [0.0, 1.0]),
            ];

            let set = |r: Result<(), crate::Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let read = |layers: &Texture| {
                [0u32, 1].map(|slice| {
                    let row = WIDTH as usize * 8;
                    let mut bytes = vec![0; row * HEIGHT as usize];
                    let region = Region {
                        origin: [0; 3],
                        size: [WIDTH, HEIGHT, 1],
                    };
                    layers
                        .get_bytes(
                            &mut bytes,
                            row as u64,
                            (row * HEIGHT as usize) as u64,
                            region,
                            0,
                            slice,
                        )
                        .expect("get_bytes");
                    bytes
                        .chunks_exact(2)
                        .map(|b| half(u16::from_le_bytes([b[0], b[1]])))
                        .collect::<Vec<f32>>()
                })
            };
            let zeros_mask = make(
                TextureType::Type2D,
                PixelFormat::R16Float,
                TextureUsage::SHADER_WRITE | TextureUsage::SHADER_READ,
                1,
                4100,
            );
            let region = Region {
                origin: [0; 3],
                size: [WIDTH, HEIGHT, 1],
            };
            let nothing = vec![0u8; (WIDTH * HEIGHT * 2) as usize];
            zeros_mask
                .replace_region(region, 0, 0, crate::HostBytes::from(&nothing[..]), u64::from(WIDTH) * 2, 0)
                .expect("zeros");
            let between = make(TextureType::Type2DArray, PixelFormat::RGBA16Float, both, 2, 4101);
            let out = make(TextureType::Type2DArray, PixelFormat::RGBA16Float, both, 2, 4102);
            let shown = make(TextureType::Type2D, PixelFormat::R16Float, target, 1, 4103);
            let sdf = [
                "fsBreakthroughSceneResolveSDFPassHorizontal",
                "fsBreakthroughSceneResolveSDFPassVertical",
                "fsBreakthroughSceneResolveSDFPassRefinement",
            ]
            .map(|fragment| state(full, fragment));
            // The second frame draws no mesh: what the store writes where the draws are missing,
            // and over the first frame's texels.
            for meshes in [true, false] {
                let mut pass = RenderPassDescriptor::default();
                for (at, texture) in [(0, &mask), (6, &words[0]), (7, &words[1])] {
                    let c = &mut pass.color_attachments[at];
                    c.texture = Some(texture.clone());
                    c.load_action = LoadAction::Clear;
                    // The mask starts as something else: the clear function must write 0.
                    c.clear_color = ClearColor::new(0.75, 0.0, 0.0, 0.0);
                    if at != 0 {
                        c.clear_color = ClearColor::new(0.0, 0.0, 0.0, 0.0);
                        c.store_action = StoreAction::DontCare;
                    }
                }
                let command = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command.render_command_encoder(&pass))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                let full_draw = |encoder: &mut crate::RenderCommandEncoder,
                                 state: &crate::RenderPipelineState,
                                 fragment: &[&Buffer]| {
                    set(encoder.set_render_pipeline_state(state));
                    for (at, buffer) in fragment.iter().enumerate() {
                        set(encoder.set_fragment_buffer(Some(buffer), 0, at as u32));
                    }
                    set(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                };
                full_draw(&mut encoder, &clear, &[&data, &constants]);
                if meshes {
                    let order = [(0, false), (1, false), (2, false), (0, true), (0, false)];
                    for (which, breakee) in order {
                        let state = if breakee { &breakees } else { &breakers };
                        set(encoder.set_render_pipeline_state(state));
                        set(encoder.set_vertex_buffer(Some(&shapes[which]), 0, 0));
                        set(encoder.set_vertex_buffer(Some(&data), 0, 1));
                        set(encoder.set_vertex_buffer(Some(&zero), 0, 2));
                        set(encoder.set_vertex_buffer(Some(&entities[which]), 0, 3));
                        set(encoder.set_vertex_buffer(Some(&identity), 0, 4));
                        let fragment: Vec<&Buffer> = match breakee {
                            false => vec![
                                &entities[which],
                                &intersections,
                                &zero,
                                &zero,
                                &constants,
                            ],
                            true => vec![
                                &entities[which],
                                &intersections,
                                &intersections,
                                &zero,
                                &zero,
                                &constants,
                                &data,
                            ],
                        };
                        for (at, buffer) in fragment.iter().enumerate() {
                            set(encoder.set_fragment_buffer(Some(buffer), 0, at as u32));
                        }
                        set(encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0));
                    }
                }
                set(encoder.set_fragment_texture(Some(&layers), 0));
                full_draw(&mut encoder, &store, &[&data, &slots, &constants]);
                encoder.end_encoding();
                run(name, &command);

                let [layer0, layer1] = read(&layers);
                let row = WIDTH as usize * 2;
                let mut bytes = vec![0; row * HEIGHT as usize];
                mask.get_bytes(
                    &mut bytes,
                    row as u64,
                    (row * HEIGHT as usize) as u64,
                    Region {
                        origin: [0; 3],
                        size: [WIDTH, HEIGHT, 1],
                    },
                    0,
                    0,
                )
                .expect("the mask");
                for y in 0..HEIGHT {
                    for x in 0..WIDTH {
                        let at = 2 * (y * WIDTH + x) as usize;
                        let got = half(u16::from_le_bytes([bytes[at], bytes[at + 1]]));
                        // The breakers' depth where any covers, else the clear function's 0.
                        let covered = meshes && (x < 145 || y < 80);
                        let want = if covered { 0.5 } else { 0.0 };
                        assert_eq!(got, want, "{name} meshes {meshes}: mask at {x},{y}");
                    }
                }
                let mut wrong = Vec::new();
                for y in 0..HEIGHT {
                    for x in 0..WIDTH {
                        let a = meshes && x < 145;
                        let b = meshes && x < 96;
                        let c = meshes && y < 80;
                        // Slot 0 level 1, slot 1 level 2 (full: negative), slots 2 and 3 levels
                        // 3 and 4 (no breaker), slot 4 level 5 in the second slice.
                        let want0 = [
                            if a { 0.5 } else { 0.0 },
                            if b { -1.0 } else { 0.0 },
                            0.0,
                            0.0,
                        ];
                        let want1 = [if c { 0.25 } else { 0.0 }, 0.0, 0.0, 0.0];
                        let at = 4 * (y * WIDTH + x) as usize;
                        if layer0[at..at + 4] != want0 || layer1[at..at + 4] != want1 {
                            wrong.push((x, y, layer0[at..at + 4].to_vec(), layer1[at..at + 4].to_vec()));
                        }
                    }
                }
                assert!(
                    wrong.is_empty(),
                    "{name} meshes {meshes}: {} texels wrong, e.g. {:?}",
                    wrong.len(),
                    &wrong[..wrong.len().min(6)]
                );
                println!(
                    "{name}: meshes {meshes}: {} texels of both slices as computed by hand",
                    WIDTH * HEIGHT
                );
                // The SDF passes over what the store wrote, their constants zero.
                for (pipeline, (from, to)) in sdf
                    .iter()
                    .zip([(&layers, &between), (&between, &out), (&layers, &out)])
                {
                    let mut pass = RenderPassDescriptor::default();
                    let c = &mut pass.color_attachments[0];
                    c.texture = Some(shown.clone());
                    c.load_action = LoadAction::Clear;
                    let command = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command.render_command_encoder(&pass))
                        .unwrap_or_else(|e| panic!("{name}: {e}"));
                    set(encoder.set_render_pipeline_state(pipeline));
                    for (at, buffer) in [&zero, &zero, &data, &slots, &constants].iter().enumerate()
                    {
                        set(encoder.set_fragment_buffer(Some(buffer), 0, at as u32));
                    }
                    for (at, texture) in [from, to, &zeros_mask].iter().enumerate() {
                        set(encoder.set_fragment_texture(Some(texture), at as u32));
                    }
                    set(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    encoder.end_encoding();
                    run(name, &command);
                    let texels = read(to);
                    let all = || texels.iter().flatten().copied();
                    println!(
                        "{name}: meshes {meshes}: after an SDF pass: {} texels not finite, {} \
                         negative, {} positive, min {:?} max {:?}",
                        all().filter(|v| !v.is_finite()).count(),
                        all().filter(|v| *v < 0.0).count(),
                        all().filter(|v| *v > 0.0).count(),
                        all().fold(f32::INFINITY, f32::min),
                        all().fold(f32::NEG_INFINITY, f32::max),
                    );
                }
            }
        });
    }
}
