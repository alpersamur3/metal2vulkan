//! Textures of `Memoryless` storage, which are made as Private ones are.
//!
//! - Under a device cfg, on every device of the cfg's kind, as `MTLResource.h` says of memoryless
//!   storage ("Blit operations are disallowed"): a blit that reads or writes a memoryless texture
//!   is `Refusal::MemorylessBlit`, a copy out of it or into it, between it and a texture or a
//!   buffer, with an option or without, of no texel too, and mipmaps of two levels; mipmaps of
//!   one level record nothing, as plain Metal's call fails nothing; the refused calls record
//!   nothing, and the fill after them in the same command buffer runs. Every view of one is
//!   `Refusal::MemorylessView`, as plain Metal answers nil (probe `memoryless_uses.m`), of its own
//!   format, another, a swizzle or a range past its levels, while a Private texture of the same
//!   descriptor makes its view.
//! - Under a device cfg, on every device of the cfg's kind, as `MTLHeap.h` lets a heap of either
//!   mode make a texture of memoryless storage: placed in a Private heap and in a Shared one, at
//!   0, at the heap's end and past it, it is an image of its own, in no heap's memory and in the
//!   heap's use, as plain Metal makes one at any offset of a placement heap, past its end too, and
//!   takes none of the heap (probe `memoryless_load_heap.m`); a Private texture placed past the
//!   heap's end is still `Refusal::HeapTexturePlace`.
//! - Under a device cfg, on every device of the cfg's kind: a memoryless texture's image takes
//!   the bytes a Private one's does, at the lifted walk's shapes (2D, one sample, `RenderTarget`;
//!   `RG16Float`, `Depth32Float_Stencil8`, `RGBA16Float` and `BGRA8Unorm`; 1920 x 1080 and 3840 x
//!   2160), each device's printed as a `memoryless bytes:` line.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::draw::on_device::Buffers;
    use crate::texture::TextureObject;
    use crate::{
        BlitOption, BufferLayout, Error, HeapRange, IndexClass, MemoryClass, PixelFormat, Refusal,
        StorageMode, TextureDescriptor, TexturePlace, TextureSwizzle, TextureSwizzleChannels,
        TextureType, TextureUsage,
    };

    const SIDE: u32 = 16;

    /// A 2D `RGBA8Unorm` render target of `SIDE` x `SIDE` texels, `levels` levels and
    /// `storage_mode`.
    fn target(storage_mode: StorageMode, levels: u32) -> TextureDescriptor {
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
        d.usage = TextureUsage::RENDER_TARGET;
        d.storage_mode = storage_mode;
        d.mipmap_level_count = levels;
        d
    }

    /// Two reads of a memoryless tag, then fold its value into the persistent output.
    /// The second draw repeats the first with no state changes even across a restart.
    #[test]
    fn scratch_is_zero_at_begin_and_survives_rendering_interruptions() {
        use crate::tests::draw::on_device::{
            descriptor, examples, floats, library, read, readable, run, state, SIDE,
        };
        use crate::{
            ColorAttachmentDescriptor, FunctionDescriptor, LoadAction, PrimitiveType,
            RenderPassDescriptor, StageSource, StoreAction,
        };
        let dir = metal2vulkan_devtools::engine_dir();
        let (Some(vertex), Some(tag), Some(fold)) = (
            examples(),
            library(&dir.join("mli_memoryless_step.ll")),
            library(&dir.join("exf2_fetch_unwritten.ll")),
        ) else {
            return;
        };
        let format = PixelFormat::RGBA32Uint;
        let pipeline = |fragment| {
            let mut d = descriptor(&vertex, "colored_fragment", format);
            d.fragment = Some(StageSource::Function(FunctionDescriptor::new(fragment)));
            d.color_attachments[1] = Some(ColorAttachmentDescriptor::new(format));
            d
        };
        let step = pipeline(tag.function("mli_tag_step").unwrap());
        let fold = pipeline(fold.function("exf2_fetch_unwritten").unwrap());
        each_device("memoryless_stores", |name, _, device| {
            if device.core().feedback_loop {
                return;
            }
            device.grant_indices(IndexClass::Texture, 4096, 2).unwrap();
            let output = readable(&device, format, 1, 4096);
            let mut td = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
            td.usage = TextureUsage::RENDER_TARGET;
            td.storage_mode = StorageMode::Memoryless;
            let scratch = device.new_texture(&td, Some(4097)).unwrap();
            let mut pass = RenderPassDescriptor::default();
            pass.color_attachments[0].texture = Some(output.clone());
            pass.color_attachments[1].texture = Some(scratch);
            pass.color_attachments[1].store_action = StoreAction::DontCare;
            let mut buffers = Buffers::new(&device);
            let positions = buffers.of(&device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
            let colors = buffers.of(&device, &floats(&[0.0; 12]));
            let step = state(name, &device, &step);
            let fold = state(name, &device, &fold);
            let queue = device.new_command_queue(4).unwrap();
            for interrupts in [0, 1, 2, 0] {
                let command = queue.command_buffer().unwrap();
                let mut encoder = command.render_command_encoder(&pass).unwrap();
                assert!(encoder.stores_deferred());
                encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                encoder.set_render_pipeline_state(&step).unwrap();
                for i in 0..2 {
                    encoder
                        .draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                        .unwrap();
                    if i < interrupts {
                        encoder.interrupt_for_test().unwrap();
                        assert!(!encoder.stores_deferred());
                    }
                }
                encoder.set_render_pipeline_state(&fold).unwrap();
                encoder
                    .draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .unwrap();
                encoder.end_encoding();
                run(name, &command);
                let pixel: Vec<_> = [2u32, 4, 6, 8]
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                assert_eq!(
                    read(&output, 16),
                    pixel.repeat((SIDE * SIDE) as usize),
                    "{name}: {interrupts} interruptions"
                );
            }
            // A late store, an unknown action and a load must keep the original stores.
            let command = queue.command_buffer().unwrap();
            let mut encoder = command.render_command_encoder(&pass).unwrap();
            encoder
                .set_color_store_action(StoreAction::Store, 1)
                .unwrap();
            assert!(!encoder.stores_deferred());
            encoder.end_encoding();
            pass.color_attachments[1].store_action = StoreAction::Unknown;
            let encoder = command.render_command_encoder(&pass).unwrap();
            assert!(!encoder.stores_deferred());
            encoder.end_encoding();
            pass.color_attachments[1].store_action = StoreAction::DontCare;
            pass.color_attachments[1].load_action = LoadAction::Load;
            let encoder = command.render_command_encoder(&pass).unwrap();
            assert!(!encoder.stores_deferred());
            encoder.end_encoding();
            run(name, &command);
        });
    }

    #[test]
    fn every_device_refuses_a_memoryless_texture_s_blits_and_views_and_runs_the_rest() {
        each_device("memoryless_refusals", |name, _, device| {
            let make = |d: &TextureDescriptor| {
                (device.new_texture_for_views(d))
                    .unwrap_or_else(|error| panic!("{name}: {d:?}: {error}"))
            };
            let memoryless = make(&target(StorageMode::Memoryless, 1));
            let chain = make(&target(StorageMode::Memoryless, 2));
            let private = make(&target(StorageMode::Private, 1));
            let len = (SIDE * SIDE * 4) as usize;
            let mut buffers = Buffers::new(&device);
            let bytes = buffers.of(&device, &vec![0u8; len]);
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: u64::from(SIDE) * 4,
                bytes_per_image: 0,
            };
            let (whole, at) = ([SIDE, SIDE, 1], TexturePlace::default());
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = (command_buffer.blit_command_encoder())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let refused = |what: &str, result: Result<(), Error>| {
                assert!(
                    matches!(result, Err(Error::Refused(Refusal::MemorylessBlit))),
                    "{name}: {what}: {result:?}"
                );
            };
            let none = BlitOption::None;
            refused(
                "out of it",
                blit.copy_from_texture(&memoryless, at, whole, &private, at),
            );
            refused(
                "into it",
                blit.copy_from_texture(&private, at, whole, &memoryless, at),
            );
            refused(
                "no texel",
                blit.copy_from_texture(&memoryless, at, [0, 0, 1], &private, at),
            );
            refused(
                "from a buffer",
                blit.copy_from_buffer(&bytes, layout, whole, &memoryless, at),
            );
            refused(
                "from a buffer with an option",
                blit.copy_from_buffer_with_options(&bytes, layout, whole, &memoryless, at, none),
            );
            refused(
                "into a buffer",
                blit.copy_from_texture_to_buffer(&memoryless, at, whole, &bytes, layout),
            );
            refused("mipmaps of two levels", blit.generate_mipmaps(&chain));
            // One level has none to make, and plain Metal's call fails nothing.
            (blit.generate_mipmaps(&memoryless))
                .unwrap_or_else(|error| panic!("{name}: mipmaps of one level: {error}"));
            // The rest of the command buffer runs.
            (blit.fill_buffer(&bytes, 0..len as u64, 0x5a))
                .unwrap_or_else(|error| panic!("{name}: the fill: {error}"));
            blit.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let contents = bytes.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds `len` bytes, which the finished fill wrote and whose writes
            // reach the host.
            let read = unsafe { std::slice::from_raw_parts(contents.as_ptr(), len) };
            assert!(
                read.iter().all(|&byte| byte == 0x5a),
                "{name}: the fill after the refused blits"
            );

            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let swizzle = TextureSwizzleChannels {
                red: TextureSwizzle::Blue,
                green: TextureSwizzle::Green,
                blue: TextureSwizzle::Red,
                alpha: TextureSwizzle::Alpha,
            };
            let (format, plane) = (PixelFormat::RGBA8Unorm, TextureType::Type2D);
            let views = [
                (
                    "its own format",
                    memoryless.new_texture_view(format, plane, 0..1, 0..1, Some(1)),
                ),
                (
                    "its sRGB sibling",
                    memoryless.new_texture_view(
                        PixelFormat::RGBA8UnormSRGB,
                        plane,
                        0..1,
                        0..1,
                        Some(1),
                    ),
                ),
                (
                    "a swizzle",
                    memoryless.new_texture_view_with_swizzle(
                        format,
                        plane,
                        0..1,
                        0..1,
                        swizzle,
                        Some(1),
                    ),
                ),
                (
                    "a range past its levels",
                    memoryless.new_texture_view(format, plane, 0..2, 0..1, Some(1)),
                ),
            ];
            for (what, view) in views {
                let view = view.map(drop);
                assert!(
                    matches!(view, Err(Error::Refused(Refusal::MemorylessView))),
                    "{name}: a view of {what}: {view:?}"
                );
            }
            let made = private.new_texture_view(format, plane, 0..1, 0..1, Some(1));
            made.unwrap_or_else(|error| panic!("{name}: the Private texture's view: {error}"));
        });
    }

    #[test]
    fn every_device_makes_a_memoryless_texture_in_a_heap_an_image_of_its_own() {
        each_device("memoryless_heap", |name, _, device| {
            let mut d = target(StorageMode::Memoryless, 1);
            (d.width, d.height) = (64, 64);
            for class in [MemoryClass::Private, MemoryClass::Shared] {
                let block = (device.take_block(class, class.block_len()))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let heap = HeapRange {
                    block: block.id,
                    offset: 0,
                    len: 4 << 20,
                };
                for offset in [0, heap.len, 2 * heap.len + 1] {
                    let texture = (device.new_heap_texture_for_views(&d, heap, offset))
                        .unwrap_or_else(|error| panic!("{name}: {class:?} at {offset}: {error}"));
                    let object = TextureObject::object(&texture);
                    assert!(
                        object.placement().is_none() && object.heap_block() == Some(block.id),
                        "{name}: {class:?} at {offset}: an image of its own, in the heap's use"
                    );
                }
                if class == MemoryClass::Private {
                    let twin = target(StorageMode::Private, 1);
                    let past = device.new_heap_texture_for_views(&twin, heap, heap.len);
                    let past = past.map(drop);
                    assert!(
                        matches!(past, Err(Error::Refused(Refusal::HeapTexturePlace { .. }))),
                        "{name}: a Private texture placed past the heap's end: {past:?}"
                    );
                }
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
        });
    }

    #[test]
    fn every_device_holds_a_memoryless_texture_in_a_private_texture_s_bytes() {
        let formats = [
            PixelFormat::RG16Float,
            PixelFormat::Depth32FloatStencil8,
            PixelFormat::RGBA16Float,
            PixelFormat::BGRA8Unorm,
        ];
        each_device("memoryless_bytes", |name, _, device| {
            for pixel_format in formats {
                for (width, height) in [(1920, 1080), (3840, 2160)] {
                    let shaped = |storage_mode| {
                        let mut d = TextureDescriptor::new(
                            TextureType::Type2D,
                            pixel_format,
                            width,
                            height,
                        );
                        d.usage = TextureUsage::RENDER_TARGET;
                        d.storage_mode = storage_mode;
                        d
                    };
                    let shape = format!("{pixel_format:?} {width} x {height}");
                    let [memoryless, private] = [StorageMode::Memoryless, StorageMode::Private]
                        .map(|mode| {
                            (device.image_bytes(&shaped(mode)))
                                .unwrap_or_else(|error| panic!("{name}: {shape}: {error}"))
                        });
                    assert_eq!(
                        memoryless, private,
                        "{name}: {shape}: a Private one's bytes"
                    );
                    let texture = (device.new_texture_for_views(&shaped(StorageMode::Memoryless)))
                        .unwrap_or_else(|error| panic!("{name}: {shape}: {error}"));
                    let (bytes, dedicated) = memoryless;
                    println!(
                        "memoryless bytes: {name}: {shape}: {bytes} bytes ({:.2} MiB){}",
                        bytes as f64 / f64::from(1 << 20),
                        match dedicated {
                            true => ", an allocation of its own",
                            false => "",
                        }
                    );
                    drop(texture);
                }
            }
        });
    }
}
