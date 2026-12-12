// SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later
//! A texture over a buffer in a Shared block whose host writes the consumer announces
//! (`Block::announce_host_writes`), under a device cfg, on every device of the cfg's kind. The
//! texture is made at a pitch no driver's linear image of its rows takes, so it lives in an image
//! of its own that the device copies the buffer's bytes into (`OverCause::Pitch`). Over a block
//! whose writes are not announced, each of four submissions that read the texture copies it in,
//! as the host may have written the bytes at any time. Over an announced block, the copies follow
//! the writes, as over an exported block (`crate::over::ExportedOvers`): after a host write and its
//! `Block::host_writes_done`, four reads copy the texture in once; another announced write makes
//! one copy more, a fill of the buffer one more; reads with no write between copy nothing. Each
//! read finds the bytes last written. A Private block, which the host does not map, is refused
//! (`Refusal::NotHostWritable`).

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::{
        Block, Buffer, BufferLayout, CommandQueue, Device, Error, IndexClass, MemoryClass, PixelFormat,
        Refusal, StorageMode, Texture, TextureDescriptor, TexturePlace, TextureType, TextureUsage,
    };

    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 8;
    const ROW: u64 = WIDTH as u64 * 4;
    /// The texture's pitch: no driver's linear image of a 256-byte row has rows this far apart.
    const PITCH: u64 = 4096;
    const LEN: u64 = PITCH * HEIGHT as u64;

    /// Runs `encode` in a command buffer of its own on `queue`, and waits for it.
    fn run(name: &str, queue: &CommandQueue, encode: impl FnOnce(&mut crate::BlitCommandEncoder)) {
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        encode(&mut encoder);
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
    }

    /// `count` submissions that each copy the texture into `out`, every byte of which then is
    /// `byte`: the copies in they made.
    fn reads(
        name: &str,
        (device, queue): (&Device, &CommandQueue),
        (texture, out): (&Texture, &Buffer),
        count: usize,
        byte: u8,
    ) -> u64 {
        let before = device.counters().metrics().over_copies;
        let contents = out.contents().expect("Shared");
        for read in 0..count {
            // SAFETY: no pending command reaches the buffer's bytes.
            unsafe { contents.as_ptr().write_bytes(0xee, out.length() as usize) };
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: ROW,
                bytes_per_image: 0,
            };
            run(name, queue, |encoder| {
                (encoder.copy_from_texture_to_buffer(
                    texture,
                    TexturePlace::default(),
                    [WIDTH, HEIGHT, 1],
                    out,
                    layout,
                ))
                .unwrap_or_else(|error| panic!("{name}: the read: {error}"));
            });
            // SAFETY: the read has completed; nothing else reaches the bytes.
            let bytes =
                unsafe { std::slice::from_raw_parts(contents.as_ptr(), out.length() as usize) };
            let wrong = bytes.iter().position(|&b| b != byte);
            assert_eq!(wrong, None, "{name}: read {read}: byte {byte:#x}");
        }
        device.counters().metrics().over_copies - before
    }

    /// A Shared block of `LEN` bytes, announced where `announced`, its buffer and a texture over
    /// the buffer at `PITCH` with texture index `index`.
    fn over(name: &str, device: &Device, announced: bool, index: u32) -> (Block, Buffer, Texture) {
        let block = (device.take_block(MemoryClass::Shared, LEN))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        if announced {
            (block.announce_host_writes()).unwrap_or_else(|error| panic!("{name}: {error}"));
        }
        let buffer = (device.new_buffer(block.id, 0, LEN, Some(0))).expect("a buffer");
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
        d.usage = TextureUsage::SHADER_READ;
        d.storage_mode = StorageMode::Shared;
        let texture = (buffer.new_texture(&d, Some(index), 0, PITCH))
            .unwrap_or_else(|error| panic!("{name}: a texture over the block: {error}"));
        (block, buffer, texture)
    }

    /// The host writes `byte` into every byte of `buffer`.
    fn write(buffer: &Buffer, byte: u8) {
        let contents = buffer.contents().expect("Shared");
        // SAFETY: no pending command reaches the buffer's bytes.
        unsafe { contents.as_ptr().write_bytes(byte, buffer.length() as usize) };
    }

    #[test]
    fn an_announced_blocks_texture_is_copied_in_once_a_write() {
        each_device("announced_overs", |name, _, device| {
            let align = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8Unorm))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            if PITCH % align != 0 {
                println!("announced_overs: {name}: a pitch of {PITCH} is off the alignment {align}");
                return;
            }
            let first = IndexClass::Texture.range().start;
            let _grant = (device.grant_indices(IndexClass::Texture, first, 2)).expect("a grant");
            let queue = device.new_command_queue(4).expect("a queue");
            let out_block = (device.take_block(MemoryClass::Shared, ROW * u64::from(HEIGHT)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let out = (device.new_buffer(out_block.id, 0, ROW * u64::from(HEIGHT), Some(0)))
                .expect("a buffer");
            let at = (&device, &queue);

            let (_plain_block, plain, plain_texture) = over(name, &device, false, first);
            write(&plain, 0x5a);
            let unannounced = reads(name, at, (&plain_texture, &out), 4, 0x5a);
            if unannounced == 0 {
                println!("announced_overs: {name}: the texture is in place, nothing to copy");
                return;
            }
            assert_eq!(unannounced, 4, "{name}: four reads, writes not announced");

            let (block, buffer, texture) = over(name, &device, true, first + 1);
            let over = (&texture, &out);
            write(&buffer, 0x5a);
            (block.host_writes_done(0, LEN)).unwrap_or_else(|error| panic!("{name}: {error}"));
            let written = reads(name, at, over, 4, 0x5a);
            assert_eq!(written, 1, "{name}: an announced write, four reads");
            write(&buffer, 0xb7);
            (block.host_writes_done(0, PITCH)).unwrap_or_else(|error| panic!("{name}: {error}"));
            let again = reads(name, at, over, 3, 0xb7);
            assert_eq!(again, 1, "{name}: another announced write, three reads");
            run(name, &queue, |encoder| {
                (encoder.fill_buffer(&buffer, 0..LEN, 0x11))
                    .unwrap_or_else(|error| panic!("{name}: the fill: {error}"));
            });
            let filled = reads(name, at, over, 2, 0x11);
            assert_eq!(filled, 1, "{name}: a fill, two reads");
            let unchanged = reads(name, at, over, 2, 0x11);
            assert_eq!(unchanged, 0, "{name}: two reads, no write");
            println!(
                "announced_overs: {name}: copies in over four reads, writes not announced: \
                 {unannounced}; after an announced write, another, a fill and none: {written} \
                 {again} {filled} {unchanged}"
            );

            let private = (device.take_block(MemoryClass::Private, LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(
                matches!(
                    private.announce_host_writes(),
                    Err(Error::Refused(Refusal::NotHostWritable { .. }))
                ),
                "{name}: a Private block's writes are not the host's"
            );
        });
    }
}
