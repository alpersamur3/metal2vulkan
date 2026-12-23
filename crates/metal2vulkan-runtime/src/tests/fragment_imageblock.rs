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
        ClearColor, ColorAttachmentDescriptor, Device, FunctionDescriptor, IndexClass, Library,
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
                for amplification in [1u32, 2] {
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
                                    "{fragment} amp{amplification} depth {} fc {bits:04b}",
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
}
