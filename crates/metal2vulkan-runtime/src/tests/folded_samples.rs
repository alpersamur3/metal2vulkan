//! Metal's 2 samples on a device that has no 2-sample framebuffer count (Vulkan requires 1 and 4
//! and leaves 2 optional; lavapipe lists 1 and 4 alone), where the runtime answers
//! `supportsTextureSampleCount:` yes for 2 as a Mac's Metal does and stores and rasterizes them as
//! Vulkan's 4 (`DeviceProfile::storage_samples`, the translator's `folds_two_samples`).
//!
//! The method, derived from the Vulkan specification's sample locations and sample mask rules:
//! Metal sample `i` (0 or 1) is Vulkan sample `i`; Vulkan samples 2 and 3 repeat 0 and 1. A pass of
//! 2 samples sets Vulkan's four locations to Metal's two in pairs (`VK_EXT_sample_locations`, where
//! the device lists it: the pass's default positions are (0.75, 0.75) and (0.25, 0.25), so the
//! four are those two twice), which makes each pair cover alike and a resolve of the four equal
//! the two's average exactly; a shader folds `[[sample_id]]` as `id & 1`, a coverage mask in as
//! `(m | m >> 2) & 3`, and expands a mask out and a private sample mask as `m | m << 2`.
//!
//! Under a device cfg, on every device of the cfg's kind that answers yes for 2 samples:
//! - A fragment function writes a distinct texel to each sample of a 2-sample `RGBA32Uint` target
//!   by its `[[sample_id]]` (`sample_fill_color`), and a kernel reads each back by sample index
//!   (`sample_read_color`): every sample holds the texel written to it, which is the sample id's
//!   fold and the texture read's identity.
//! - A private sample mask of one sample of the two keeps that sample alone, the other the clear.
//! - A triangle whose edge lies inside a pixel covers the sample at (0.25, 0.25) and not the one at
//!   (0.75, 0.75), and the other way for positions the pass sets, each sample read alone; and the
//!   same triangle resolved gives each pixel's average of the two. Both need the device's custom
//!   sample locations to be exact (`programmableSamplePositionsSupported`); a device without
//!   them draws Vulkan's standard four, which the test prints and checks only where they agree
//!   with Metal's, away from the edge.
//! - A fragment function that reads `[[sample_mask]]` and writes memory runs once per covered
//!   Metal sample, sees Metal's 2-bit coverage, and its `[[sample_mask]]` output keeps the
//!   sample of its run (the translator's coverage loop over Metal's samples).
//!
//! `llvm-as` assembles the fixtures; without it the tests skip visibly.

/// The locations of a pass of Metal's 2 samples that the device stores as 4, with no device.
mod placed {
    use crate::error::{Error, Gap, Refusal, RenderPassKind, SamplePositionsKind};
    use crate::positions::{locations, locations_of, SamplePosition};
    use ash::vk;

    const TWO: vk::SampleCountFlags = vk::SampleCountFlags::TYPE_2;
    const FOUR: vk::SampleCountFlags = vk::SampleCountFlags::TYPE_4;

    fn at(x: f32, y: f32) -> SamplePosition {
        SamplePosition::new(x, y)
    }

    fn coordinates(locations: &[vk::SampleLocationEXT]) -> Vec<(f32, f32)> {
        locations.iter().map(|l| (l.x, l.y)).collect()
    }

    /// Vulkan's four lie at Metal's two in pairs, sample `i` at Metal's `i % 2`, so that each pair
    /// covers alike and a resolve of the four is the two's average.
    #[test]
    fn four_samples_lie_at_metal_s_two_in_pairs() {
        let defaults = vec![(0.75, 0.75), (0.25, 0.25), (0.75, 0.75), (0.25, 0.25)];
        // None set, or the defaults set: the default ones, repeated, where the device takes them.
        for set in [Vec::new(), vec![at(0.75, 0.75), at(0.25, 0.25)]] {
            let (placed, default) = locations_of(Some(FOUR), &set, (2, FOUR), false)
                .expect("placed")
                .expect("locations");
            assert_eq!(coordinates(&placed), defaults, "{set:?}");
            assert!(default, "{set:?}: the defaults");
        }
        // Positions of the pass's own: repeated too, and not the defaults.
        let (placed, default) = locations_of(Some(FOUR), &[at(0.1, 0.5), at(0.9, 0.5)], (2, FOUR), false)
            .expect("placed")
            .expect("locations");
        assert_eq!(
            coordinates(&placed),
            [(0.125, 0.5), (0.875, 0.5), (0.125, 0.5), (0.875, 0.5)],
            "each to the nearest sixteenth"
        );
        assert!(!default);
        // One position: the second at the pixel's corner, as Metal leaves it.
        let (placed, _) = locations_of(Some(FOUR), &[at(0.5, 0.5)], (2, FOUR), false)
            .expect("placed")
            .expect("locations");
        assert_eq!(
            coordinates(&placed),
            [(0.5, 0.5), (0.0, 0.0), (0.5, 0.5), (0.0, 0.0)]
        );
    }

    /// A device that cannot set the locations, or a pass with a depth attachment (no depth image
    /// takes them), draws the 4 at Vulkan's own where the pass sets none; positions of its own are
    /// refused as they are at any count.
    #[test]
    fn a_pass_without_locations_to_set_takes_the_devices_own() {
        for (counts, depth) in [(None, false), (Some(TWO), false), (Some(FOUR), true)] {
            assert!(
                locations_of(counts, &[], (2, FOUR), depth)
                    .expect("placed")
                    .is_none(),
                "{counts:?} {depth:?}: the defaults"
            );
        }
        match locations_of(None, &[at(0.1, 0.5)], (2, FOUR), false) {
            Err(Error::Refused(Refusal::SamplePositions {
                kind: SamplePositionsKind::Unsupported,
                ..
            })) => {}
            other => panic!("a device without locations: {other:?}"),
        }
        match locations_of(Some(FOUR), &[at(0.1, 0.5)], (2, FOUR), true) {
            Err(Error::Unsupported(Gap::RenderPass {
                kind: RenderPassKind::SamplePositions,
            })) => {}
            other => panic!("beside depth: {other:?}"),
        }
        // Metal's own limits: three positions of two samples, a coordinate outside [0, 1).
        for (set, kind) in [
            (vec![at(0.1, 0.1); 3], SamplePositionsKind::Count),
            (vec![at(1.0, 0.5)], SamplePositionsKind::Coordinate),
        ] {
            match locations_of(Some(FOUR), &set, (2, FOUR), false) {
                Err(Error::Refused(Refusal::SamplePositions {
                    kind: k,
                    samples: 2,
                    ..
                })) if k == kind => {}
                other => panic!("{set:?}: {other:?}"),
            }
        }
    }

    /// A pass whose Metal count is Vulkan's is placed as it always was.
    #[test]
    fn a_pass_stored_as_it_is_counted_is_placed_as_before() {
        for (counts, set) in [
            (Some(TWO | FOUR), Vec::new()),
            (Some(TWO | FOUR), vec![at(0.75, 0.75), at(0.25, 0.25)]),
            (Some(TWO | FOUR), vec![at(0.1, 0.5), at(0.9, 0.5)]),
            (None, Vec::new()),
        ] {
            let before = locations(counts, &set, TWO, false).expect("placed");
            let after = locations_of(counts, &set, (2, TWO), false).expect("placed");
            assert_eq!(
                before.as_ref().map(|l| coordinates(l)),
                after.as_ref().map(|(l, _)| coordinates(l)),
                "{counts:?} {set:?}"
            );
            assert!(after.is_none_or(|(_, default)| !default), "{set:?}: no default");
        }
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{examples, floats, library, run, state, Buffers, SIDE};
    use crate::{
        ColorAttachmentDescriptor, ComputePipelineDescriptor, CullMode, DepthStencilDescriptor, Device,
        DispatchType, Error,
        FunctionDescriptor, IndexClass, Library, LoadAction, PixelFormat, PrimitiveType,
        RenderPassDescriptor, RenderPipelineDescriptor, SamplePosition, StageSource, StorageMode,
        StoreAction, Texture, TextureDescriptor, TextureType, TextureUsage,
    };
    use crate::texture::TextureObject as _;
    use metal2vulkan_devtools::engine_dir;

    fn function(library: &Library, name: &str) -> StageSource {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("the function"),
        ))
    }

    /// The texels the fill writes: sample `s` of pixel `p` holds `texel(p, s)`.
    fn texel(p: u32, s: u32) -> [u32; 4] {
        [p * 10 + s + 1, s * 7 + 3, p, 0xa5a5_0000 + p * 2 + s]
    }

    fn bytes_of(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// The 2-sample `RGBA32Uint` `SIDE` square, a render target a kernel reads, at texture index 1.
    fn two(name: &str, device: &Device) -> Option<Texture> {
        // Each target its own index: a process takes the next, the device the grant.
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
        let index = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        (device.grant_indices(IndexClass::Texture, index, 1))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut d = TextureDescriptor::new(
            TextureType::Type2DMultisample,
            PixelFormat::RGBA32Uint,
            SIDE,
            SIDE,
        );
        d.sample_count = 2;
        d.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        d.storage_mode = StorageMode::Private;
        match device.new_texture(&d, Some(index)) {
            Ok(texture) => Some(texture),
            Err(Error::Limit(crate::Limit::TextureSamples { .. })) => {
                println!("{name}: no 2-sample RGBA32Uint target; not run");
                None
            }
            Err(error) => panic!("{name}: {error}"),
        }
    }

    /// The pass that draws into `target`, clearing it, storing it.
    fn clearing(target: &Texture) -> RenderPassDescriptor {
        let mut d = RenderPassDescriptor::default();
        let c = &mut d.color_attachments[0];
        c.texture = Some(target.clone());
        c.load_action = LoadAction::Clear;
        c.clear_color = crate::ClearColor {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 0.0,
        };
        c.store_action = StoreAction::Store;
        d
    }

    /// What `sample_read_color` reads from `texture`: `SIDE` x `SIDE` pixels of `samples` samples,
    /// four words each, in the fixture's order (pixel by pixel, sample by sample).
    fn read_samples(
        name: &str,
        device: &Device,
        fill: &Library,
        texture: &Texture,
        samples: u32,
    ) -> Vec<u32> {
        let kernel = (device.new_compute_pipeline_state(
            &ComputePipelineDescriptor::new(function(fill, "sample_read_color")),
            |samplers| Ok(vec![0; samplers.len()]),
        ))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut buffers = Buffers::new(device);
        let words = (SIDE * SIDE * samples * 4) as usize;
        let out = buffers.of(device, &vec![0xffu8; words * 4]);
        let shape = buffers.of(device, &bytes_of(&[SIDE, samples, 4]));
        let queue = device.new_command_queue(2).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut compute = (command_buffer.compute_command_encoder(DispatchType::Serial))
            .expect("an encoder");
        compute
            .set_compute_pipeline_state(&kernel)
            .expect("the state");
        compute.set_texture(Some(texture), 0).expect("a texture");
        compute.set_buffer(Some(&out), 0, 0).expect("a buffer");
        compute.set_buffer(Some(&shape), 0, 1).expect("a buffer");
        (compute.dispatch_threadgroups([SIDE, SIDE, samples], [1, 1, 1]))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        compute.end_encoding();
        run(name, &command_buffer);
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the buffer holds `words` words, which the finished dispatch wrote and whose
        // writes reach the host.
        unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<u32>(), words) }.to_vec()
    }

    /// The sample fill's state: `vertex` from `vertices` and the fill fragment, 2 samples.
    fn fill_state(
        name: &str,
        device: &Device,
        vertices: (&Library, &str),
        fill: &Library,
        mask: Option<u64>,
    ) -> crate::RenderPipelineState {
        let mut d = RenderPipelineDescriptor::new(function(vertices.0, vertices.1));
        d.fragment = Some(function(fill, "sample_fill_color"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
        d.raster_sample_count = 2;
        if let Some(mask) = mask {
            d.private.sample_mask = mask;
        }
        state(name, device, &d)
    }

    /// The fill buffers: every sample's texel, and the shape.
    fn fill_buffers(device: &Device) -> (Buffers, crate::Buffer, crate::Buffer) {
        let mut buffers = Buffers::new(device);
        let all: Vec<u32> = (0..SIDE * SIDE)
            .flat_map(|p| (0..2).flat_map(move |s| texel(p, s)))
            .collect();
        let texels = buffers.of(device, &bytes_of(&all));
        let shape = buffers.of(device, &bytes_of(&[SIDE, 2, 4]));
        (buffers, texels, shape)
    }

    /// One draw of `state` over `target`, the fill's buffers at the fragment's 0 and 1 and, where
    /// `corners` is given, a vertex function's positions and colors at 0 and 1.
    fn fill(
        name: &str,
        device: &Device,
        state: &crate::RenderPipelineState,
        pass: &RenderPassDescriptor,
        buffers: (&crate::Buffer, &crate::Buffer),
        vertices: Option<(&crate::Buffer, &crate::Buffer)>,
    ) {
        let queue = device.new_command_queue(2).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.render_command_encoder(pass))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let ok = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
        ok(encoder.set_render_pipeline_state(state));
        encoder.set_cull_mode(CullMode::None);
        if let Some((positions, colors)) = vertices {
            ok(encoder.set_vertex_buffer(Some(positions), 0, 0));
            ok(encoder.set_vertex_buffer(Some(colors), 0, 1));
        }
        ok(encoder.set_fragment_buffer(Some(buffers.0), 0, 0));
        ok(encoder.set_fragment_buffer(Some(buffers.1), 0, 1));
        ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
        encoder.end_encoding();
        run(name, &command_buffer);
    }

    /// Every sample of a 2-sample target takes the texel its fragment wrote by `[[sample_id]]`,
    /// and a kernel reads each by sample index: ids 0 and 1 only (a device that stores the 2 as 4
    /// runs the fragment at 4 samples, whose ids the translator folds), samples 0 and 1 of the
    /// texture, whatever Vulkan holds in the others.
    #[test]
    fn every_device_fills_and_reads_each_sample_of_a_2_sample_texture() {
        let Some(fill_library) = library(&engine_dir().join("sample_fill.ll")) else {
            return;
        };
        each_device("two_sample_fill", |name, _, device| {
            if !device.supports_texture_sample_count(2) {
                println!("{name}: no 2 samples; not run");
                return;
            }
            let Some(target) = two(name, &device) else {
                return;
            };
            let state = fill_state(
                name,
                &device,
                (&fill_library, "sample_fill_vertex"),
                &fill_library,
                None,
            );
            let (_keep, texels, shape) = fill_buffers(&device);
            fill(
                name,
                &device,
                &state,
                &clearing(&target),
                (&texels, &shape),
                None,
            );
            let got = read_samples(name, &device, &fill_library, &target, 2);
            let want: Vec<u32> = (0..SIDE * SIDE)
                .flat_map(|p| (0..2).flat_map(move |s| texel(p, s)))
                .collect();
            assert_eq!(got, want, "{name}: every sample holds the texel written to it");
            println!("{name}: 2 samples filled by sample id and read by sample index");
        });
    }

    /// A private sample mask keeps the samples of its bits: `0b01` writes sample 0 and leaves 1 at
    /// the clear, `0b10` the other way (Metal ANDs the mask with the coverage; a device that
    /// stores the 2 as 4 sets the mask's two bits twice, `m | m << 2`).
    #[test]
    fn every_device_keeps_only_the_samples_of_a_private_mask_at_2_samples() {
        let Some(fill_library) = library(&engine_dir().join("sample_fill.ll")) else {
            return;
        };
        each_device("two_sample_mask", |name, _, device| {
            if !device.supports_texture_sample_count(2) {
                println!("{name}: no 2 samples; not run");
                return;
            }
            let (_keep, texels, shape) = fill_buffers(&device);
            for (mask, kept) in [(0b01u64, [true, false]), (0b10, [false, true]), (0b11, [true; 2])]
            {
                let what = format!("{name}: mask {mask:#b}");
                let Some(target) = two(name, &device) else {
                    return;
                };
                let state = fill_state(
                    &what,
                    &device,
                    (&fill_library, "sample_fill_vertex"),
                    &fill_library,
                    Some(mask),
                );
                fill(
                    &what,
                    &device,
                    &state,
                    &clearing(&target),
                    (&texels, &shape),
                    None,
                );
                let got = read_samples(&what, &device, &fill_library, &target, 2);
                for p in 0..SIDE * SIDE {
                    for s in 0..2u32 {
                        let at = ((p * 2 + s) * 4) as usize;
                        let texel_got = &got[at..at + 4];
                        match kept[s as usize] {
                            true => assert_eq!(
                                texel_got,
                                texel(p, s),
                                "{what}: pixel {p} sample {s} is the fill"
                            ),
                            false => assert_ne!(
                                texel_got,
                                texel(p, s),
                                "{what}: pixel {p} sample {s} is not the fill"
                            ),
                        }
                    }
                }
            }
        });
    }

    /// The vertices of a triangle that covers what lies left of the vertical edge `edge` pixels
    /// from the target's left, in clip space.
    fn left_of(device: &Device, buffers: &mut Buffers, edge: f32) -> (crate::Buffer, crate::Buffer) {
        let x = edge / SIDE as f32 * 2.0 - 1.0;
        (
            buffers.of(device, &floats(&[x, -3.0, x, 3.0, -3.0, 0.0])),
            buffers.of(device, &floats(&[1.0; 12])),
        )
    }

    /// Each sample at its own position: a triangle whose edge crosses column 4 covers the sample
    /// at (0.25, 0.25) (Metal's sample 1) where the edge lies right of x 4.25, and the one at
    /// (0.75, 0.75) (sample 0) where it lies right of 4.75, as Metal's default positions put them;
    /// positions the pass sets move them, sample 0 to (0.1, 0.5) and sample 1 to (0.9, 0.5). The
    /// samples are read alone, so the two the device keeps beside them must lie as these two to
    /// agree. Exact on a device with custom sample locations; elsewhere printed, and checked
    /// where no edge sits in the column.
    #[test]
    fn every_device_covers_each_of_two_samples_at_metal_s_positions() {
        let (Some(fill_library), Some(examples)) = (
            library(&engine_dir().join("sample_fill.ll")),
            examples(),
        ) else {
            return;
        };
        each_device("two_sample_positions", |name, _, device| {
            if !device.supports_texture_sample_count(2) {
                println!("{name}: no 2 samples; not run");
                return;
            }
            let exact = device.programmable_sample_positions_supported();
            let mut buffers = Buffers::new(&device);
            let (_keep, texels, shape) = fill_buffers(&device);
            let state = fill_state(
                name,
                &device,
                (&examples, "colored_vertex"),
                &fill_library,
                None,
            );
            // The edge in column 4 (which spans 4 to 5), the positions set, and which of the
            // column's samples are covered.
            let defaults = Vec::new();
            let swapped = vec![SamplePosition::new(0.1, 0.5), SamplePosition::new(0.9, 0.5)];
            let cases: [(&str, f32, Vec<SamplePosition>, [bool; 2]); 6] = [
                ("default, edge 4.2", 4.2, defaults.clone(), [false, false]),
                ("default, edge 4.5", 4.5, defaults.clone(), [false, true]),
                ("default, edge 4.8", 4.8, defaults.clone(), [true, true]),
                ("set 0.1 and 0.9, edge 4.05", 4.05, swapped.clone(), [false, false]),
                ("set 0.1 and 0.9, edge 4.5", 4.5, swapped.clone(), [true, false]),
                ("set 0.1 and 0.9, edge 4.95", 4.95, swapped.clone(), [true, true]),
            ];
            for (case, edge, positions, covered) in cases {
                let what = format!("{name}: {case}");
                if !positions.is_empty() && !exact {
                    println!("{what}: no custom positions; not run");
                    continue;
                }
                let Some(target) = two(name, &device) else {
                    return;
                };
                let (corners, colors) = left_of(&device, &mut buffers, edge);
                let mut pass = clearing(&target);
                pass.sample_positions = positions;
                fill(
                    &what,
                    &device,
                    &state,
                    &pass,
                    (&texels, &shape),
                    Some((&corners, &colors)),
                );
                let got = read_samples(&what, &device, &fill_library, &target, 2);
                let at = |x: u32, y: u32, s: u32| {
                    let p = y * SIDE + x;
                    let i = ((p * 2 + s) * 4) as usize;
                    (got[i..i + 4] == texel(p, s)) as u8
                };
                // Left of the column: both samples; right of it: neither.
                for y in 0..SIDE {
                    for x in 0..4 {
                        assert_eq!([at(x, y, 0), at(x, y, 1)], [1, 1], "{what}: ({x}, {y})");
                    }
                    for x in 5..SIDE {
                        assert_eq!([at(x, y, 0), at(x, y, 1)], [0, 0], "{what}: ({x}, {y})");
                    }
                }
                let column: Vec<[u8; 2]> =
                    (0..SIDE).map(|y| [at(4, y, 0), at(4, y, 1)]).collect();
                println!("{what}: column 4 samples covered {column:?}");
                // Without custom locations the 4 samples lie at Vulkan's standard ones, Metal's
                // sample `i` at Vulkan's `i`: x 0.375 and 0.875 in the column.
                let want = match exact {
                    true => covered,
                    false => [4.0 + 0.375, 4.0 + 0.875].map(|x| x < edge),
                };
                let want = want.map(u8::from);
                for (y, got) in column.iter().enumerate() {
                    assert_eq!(*got, want, "{what}: (4, {y}) covers {want:?}");
                }
            }
        });
    }

    /// The same edges, resolved: a 2-sample `RGBA8Unorm` target whose column 4 an edge crosses
    /// resolves to 0, one half or 255 of each channel by how many of the two samples the edge
    /// covers: the average of the device's four samples, which lie at the two in pairs, equals the
    /// two's average exactly, 127.5 within a code.
    #[test]
    fn every_device_resolves_two_samples_as_their_average() {
        let Some(examples) = examples() else {
            return;
        };
        let mut d = RenderPipelineDescriptor::new(function(&examples, "colored_vertex"));
        d.fragment = Some(function(&examples, "colored_fragment"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        d.raster_sample_count = 2;
        each_device("two_sample_resolve", |name, _, device| {
            if !device.supports_texture_sample_count(2) {
                println!("{name}: no 2 samples; not run");
                return;
            }
            let exact = device.programmable_sample_positions_supported();
            let state = state(name, &device, &d);
            let mut buffers = Buffers::new(&device);
            let queue = device.new_command_queue(2).expect("a queue");
            let target = |samples: u32| {
                let kind = match samples {
                    1 => TextureType::Type2D,
                    _ => TextureType::Type2DMultisample,
                };
                let mut t = TextureDescriptor::new(kind, PixelFormat::RGBA8Unorm, SIDE, SIDE);
                t.sample_count = samples;
                t.usage = TextureUsage::RENDER_TARGET;
                t.storage_mode = match samples {
                    1 => StorageMode::Shared,
                    _ => StorageMode::Private,
                };
                (device.new_texture_for_views(&t)).expect("a target")
            };
            for (edge, want) in [(4.2f32, 0.0f32), (4.5, 127.5), (4.8, 255.0)] {
                let what = format!("{name}: edge {edge}");
                let samples = target(2);
                let resolved = target(1);
                let mut pass = clearing(&samples);
                let c = &mut pass.color_attachments[0];
                c.store_action = StoreAction::MultisampleResolve;
                c.resolve_texture = Some(resolved.clone());
                let (corners, colors) = left_of(&device, &mut buffers, edge);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                let ok = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{what}: {e}"));
                ok(encoder.set_render_pipeline_state(&state));
                encoder.set_cull_mode(CullMode::None);
                ok(encoder.set_vertex_buffer(Some(&corners), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                run(&what, &command_buffer);
                let row = SIDE as usize * 4;
                let mut bytes = vec![0xee; row * SIDE as usize];
                let region = crate::Region {
                    origin: [0; 3],
                    size: [SIDE, SIDE, 1],
                };
                let len = bytes.len() as u64;
                (resolved.get_bytes(&mut bytes, row as u64, len, region, 0, 0)).expect("bytes");
                let reds: Vec<u8> = bytes[..row].chunks(4).map(|t| t[0]).collect();
                println!("{what}: row 0 reds {reds:?}");
                assert!(reds[..4].iter().all(|&r| r == 255), "{what}: left {reds:?}");
                assert!(reds[5..].iter().all(|&r| r == 0), "{what}: right {reds:?}");
                // Without custom locations the average is of Vulkan's standard 4.
                let want = match exact {
                    true => want,
                    false => {
                        let covered = [0.375f32, 0.875, 0.125, 0.625]
                            .iter()
                            .filter(|&&x| 4.0 + x < edge)
                            .count();
                        covered as f32 * 255.0 / 4.0
                    }
                };
                assert!(
                    (f32::from(reds[4]) - want).abs() <= 1.0,
                    "{what}: column 4 is {want} within a code, got {}",
                    reds[4]
                );
            }
        });
    }

    /// A fragment function that reads `[[sample_mask]]` and writes memory (`cvo_masked`) reads
    /// Metal's 2-bit coverage and its `[[sample_mask]]` output of `1 << run` keeps Metal's sample 0
    /// alone: a device that stores the 2 samples as 4 folds the 4 coverage bits to 2 and expands
    /// the 2 output bits to 4.
    #[test]
    fn every_device_folds_the_coverage_a_function_reads_and_expands_the_mask_it_returns() {
        let Some(outputs) = library(&engine_dir().join("coverage_outputs.ll")) else {
            return;
        };
        each_device("two_sample_coverage", |name, _, device| {
            if !device.supports_texture_sample_count(2) {
                println!("{name}: no 2 samples; not run");
                return;
            }
            let Some(target) = two(name, &device) else {
                return;
            };
            let mut d = RenderPipelineDescriptor::new(function(&outputs, "cvo_vertex"));
            d.fragment = Some(function(&outputs, "cvo_masked"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
            d.raster_sample_count = 2;
            let state = match device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers)
            {
                Ok(state) => state,
                Err(error) => {
                    println!("{name}: the coverage reader is not built: {error}");
                    return;
                }
            };
            let mut buffers = Buffers::new(&device);
            let runs = buffers.of(&device, &vec![0u8; (SIDE * SIDE * 4) as usize]);
            let width = buffers.of(&device, &bytes_of(&[SIDE]));
            let queue = device.new_command_queue(2).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&clearing(&target)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let ok = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
            ok(encoder.set_render_pipeline_state(&state));
            encoder.set_cull_mode(CullMode::None);
            ok(encoder.set_fragment_buffer(Some(&runs), 0, 0));
            ok(encoder.set_fragment_buffer(Some(&width), 0, 1));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            let kernel = (device.new_compute_pipeline_state(
                &ComputePipelineDescriptor::new(function(&outputs, "cvo_read")),
                |samplers| Ok(vec![0; samplers.len()]),
            ))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            // `cvo_read` reads `get_num_samples()` samples of each pixel, which the image query
            // answers: the device's 4 where it stores the 2 as 4, whose samples 2 and 3 repeat 0
            // and 1 (a known gap of the method).
            let n = match device.core().translator.metal_properties().folds_two_samples {
                true => 4,
                false => 2,
            };
            let out = buffers.of(&device, &vec![0xffu8; (SIDE * SIDE * n * 4) as usize]);
            let mut compute = (command_buffer.compute_command_encoder(DispatchType::Serial))
                .expect("an encoder");
            compute
                .set_compute_pipeline_state(&kernel)
                .expect("the state");
            compute.set_texture(Some(&target), 0).expect("a texture");
            compute.set_buffer(Some(&out), 0, 0).expect("a buffer");
            (compute.dispatch_threadgroups([SIDE, SIDE, 1], [1, 1, 1]))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            compute.end_encoding();
            run(name, &command_buffer);
            let words = |buffer: &crate::Buffer, len: u32| -> Vec<u32> {
                let contents = buffer.contents().expect("a Shared buffer");
                // SAFETY: the buffer holds `len` words, which the finished work wrote and whose
                // writes reach the host.
                unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<u32>(), len as usize) }
                    .to_vec()
            };
            let runs = words(&runs, SIDE * SIDE);
            let read = words(&out, SIDE * SIDE * n);
            // Vulkan runs the function once a pixel (it has no sample shading), and it reads Metal's
            // 2-bit coverage, not Vulkan's 4 bits: 1, 2 or 3, which the run stores as its green
            // channel beside its count 0. Its mask output `1 << run` keeps Metal's sample 0
            // alone, the Vulkan samples 0 and 2 that store it: sample 0 holds the run where the
            // pixel's coverage has bit 0, and sample 1 is never written.
            let mut whole = 0;
            for p in 0..(SIDE * SIDE) as usize {
                let samples = &read[p * n as usize..][..2];
                assert!(runs[p] <= 1, "{name}: pixel {p} ran {} times", runs[p]);
                assert_eq!(samples[1], 0xffff, "{name}: pixel {p} sample 1 is kept");
                match (runs[p], samples[0]) {
                    (0, 0xffff) => {}
                    (1, 0x0300) => whole += 1,
                    (1, 0x0100 | 0xffff) => {}
                    (runs, sample) => panic!(
                        "{name}: pixel {p} ran {runs} times, sample 0 holds {sample:#x}: not \
                         Metal's coverage of 1, 2 or 3"
                    ),
                }
            }
            println!("{name}: {whole} pixels read both samples covered");
            assert!(whole > 0, "{name}: a pixel both samples cover");
        });
    }

    /// A fragment function that reads `[[sample_mask]]` and `[[sample_id]]` and writes memory
    /// (`cov_loop_union`, drawn over an attachmentless 2 x 2 pass of 2 samples) runs once per
    /// covered Metal sample, each run reading the pixel's whole coverage of 3 and its own sample
    /// id: per pixel the union of the coverages read is 3, the union of the sample ids is 3, the
    /// runs counted are 2, and no run's sample lay outside the coverage it read. A device that
    /// stores the 2 samples as 4 runs the body over the folded coverage, so 2 runs and not 4, and
    /// the ids are Metal's 0 and 1.
    #[test]
    fn every_device_runs_a_looped_coverage_reader_once_per_covered_metal_sample() {
        let Some(cover) = library(&engine_dir().join("coverage_loop.ll")) else {
            return;
        };
        each_device("two_sample_loop", |name, _, device| {
            if !device.supports_texture_sample_count(2) {
                println!("{name}: no 2 samples; not run");
                return;
            }
            let mut d = RenderPipelineDescriptor::new(function(&cover, "cov_cover"));
            d.fragment = Some(function(&cover, "cov_loop_union"));
            d.raster_sample_count = 2;
            let state = match device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers)
            {
                Ok(state) => state,
                Err(error) => {
                    println!("{name}: the looped coverage reader is not built: {error}");
                    return;
                }
            };
            let mut buffers = Buffers::new(&device);
            let words = buffers.of(&device, &[0u8; 64]);
            let pass = RenderPassDescriptor {
                render_target_width: 2,
                render_target_height: 2,
                default_raster_sample_count: 2,
                ..RenderPassDescriptor::default()
            };
            let queue = device.new_command_queue(2).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let ok = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
            ok(encoder.set_render_pipeline_state(&state));
            ok(encoder.set_fragment_buffer(Some(&words), 0, 0));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let contents = words.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds 16 words, which the finished draw wrote and whose writes
            // reach the host.
            let got = unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<u32>(), 16) };
            for pixel in 0..4 {
                assert_eq!(
                    got[pixel * 4..][..4],
                    [3, 3, 2, 0],
                    "{name}: pixel {pixel}: coverage, sample ids, runs, a sample outside its coverage"
                );
            }
            println!("{name}: each pixel ran its body twice, for samples 0 and 1");
        });
    }

    /// A 2-sample depth resolves by each of Metal's filters: an edge in column 4 that covers one
    /// of the two samples (drawn at depth 0 over a clear of 1) resolves to the covered sample's
    /// depth by `Min` (0), the uncovered one's by `Max` (1), and by `Sample0` to sample 0's: the
    /// sample at (0.75, 0.75) is the uncovered one with the pass's locations set to Metal's
    /// (resolve 1), and Vulkan's own first sample lies at x 0.375, which the edge covers
    /// (resolve 0), where the device sets none. The four samples, whose second pair repeats the
    /// first, change none of the three.
    #[test]
    fn every_device_resolves_two_depth_samples_by_each_filter() {
        let Some(examples) = examples() else {
            return;
        };
        let mut d = RenderPipelineDescriptor::new(function(&examples, "colored_vertex"));
        d.fragment = Some(function(&examples, "colored_fragment"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        d.depth_format = Some(PixelFormat::Depth32Float);
        d.raster_sample_count = 2;
        each_device("two_sample_depth_resolve", |name, _, device| {
            if !device.supports_texture_sample_count(2) {
                println!("{name}: no 2 samples; not run");
                return;
            }
            // The edge at 4.5 of column 4: Metal's sample 1 (0.25) lies left of it, sample 0
            // (0.75) right. Without custom locations the device's own first sample is left of it.
            let first = match device.programmable_sample_positions_supported() {
                true => 1.0f32,
                false => 0.0,
            };
            let state = state(name, &device, &d);
            let mut writes = DepthStencilDescriptor::default();
            writes.depth_write_enabled = true;
            let writes = device.new_depth_stencil_state(&writes);
            let multisample = |format| {
                let mut t = TextureDescriptor::new(
                    TextureType::Type2DMultisample,
                    format,
                    SIDE,
                    SIDE,
                );
                t.sample_count = 2;
                t.usage = TextureUsage::RENDER_TARGET;
                t.storage_mode = StorageMode::Private;
                (device.new_texture_for_views(&t)).expect("a 2-sample target")
            };
            let (color, depth) = (
                multisample(PixelFormat::RGBA8Unorm),
                multisample(PixelFormat::Depth32Float),
            );
            let mut buffers = Buffers::new(&device);
            let (corners, colors) = left_of(&device, &mut buffers, 4.5);
            let queue = device.new_command_queue(2).expect("a queue");
            for (filter, want) in [
                (crate::MultisampleDepthResolveFilter::Sample0, first),
                (crate::MultisampleDepthResolveFilter::Min, 0.0),
                (crate::MultisampleDepthResolveFilter::Max, 1.0),
            ] {
                let what = format!("{name}: {filter:?}");
                let mut t = TextureDescriptor::new(
                    TextureType::Type2D,
                    PixelFormat::Depth32Float,
                    SIDE,
                    SIDE,
                );
                t.usage = TextureUsage::RENDER_TARGET;
                t.storage_mode = StorageMode::Shared;
                let into = (device.new_texture_for_views(&t)).expect("a resolve target");
                let mut pass = clearing(&color);
                let z = &mut pass.depth_attachment;
                z.texture = Some(depth.clone());
                z.clear_depth = 1.0;
                z.store_action = StoreAction::MultisampleResolve;
                z.resolve_texture = Some(into.clone());
                z.depth_resolve_filter = filter;
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = match command_buffer.render_command_encoder(&pass) {
                    Ok(encoder) => encoder,
                    Err(error) => {
                        println!("{what}: this device's depth resolve is refused: {error}");
                        continue;
                    }
                };
                let ok = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{what}: {e}"));
                ok(encoder.set_render_pipeline_state(&state));
                ok(encoder.set_depth_stencil_state(Some(&writes)));
                encoder.set_cull_mode(CullMode::None);
                ok(encoder.set_vertex_buffer(Some(&corners), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                run(&what, &command_buffer);
                if into.unit().is_none() {
                    println!("{what}: the depth's bytes are not copied on this device");
                    continue;
                }
                let row = SIDE as usize * 4;
                let mut bytes = vec![0xee; row * SIDE as usize];
                let region = crate::Region {
                    origin: [0; 3],
                    size: [SIDE, SIDE, 1],
                };
                let len = bytes.len() as u64;
                (into.get_bytes(&mut bytes, row as u64, len, region, 0, 0)).expect("bytes");
                let depths: Vec<f32> = bytes[..row]
                    .chunks(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                println!("{what}: row 0 depths {depths:?}");
                assert!(depths[..4].iter().all(|&z| z == 0.0), "{what}: left {depths:?}");
                assert!(depths[5..].iter().all(|&z| z == 1.0), "{what}: right {depths:?}");
                assert_eq!(depths[4], want, "{what}: column 4");
            }
        });
    }
}
