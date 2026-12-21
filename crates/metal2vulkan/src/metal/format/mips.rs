//! The mip levels of an `_sRGB` extended-range texture (`BGR10_XR_sRGB`, `BGRA10_XR_sRGB`), which
//! the device cannot blit-filter (the image holds raw integer codes): each level texel is the box
//! of the (up to) four texels above it, filtered in linear light: each code read as Metal reads
//! it ([`ExtendedRange::read_value`], an `_sRGB` color channel's table step), the four values
//! averaged, and the mean stored as Metal's write stores it ([`ExtendedRange::write_code`]).
//! An odd extent's last texel takes the one texel there is on that side.

use super::ExtendedRange;
use crate::metal::PixelFormat;

/// Bytes of a texel of `pf`'s image, and the channels it holds, for the formats this filters.
fn shape(pf: PixelFormat) -> Option<(ExtendedRange, usize)> {
    match ExtendedRange::of(pf)? {
        e @ ExtendedRange::Bgr10 { srgb: true } => Some((e, 4)),
        e @ ExtendedRange::Bgra10 { srgb: true } => Some((e, 8)),
        _ => None,
    }
}

/// The codes of one texel, blue, green, red then (for `BGRA10_XR`) alpha. `BGR10_XR`'s word holds
/// blue in bits 0 to 9, green 10 to 19 and red 20 to 29; `BGRA10_XR`'s four 16-bit fields hold a
/// code in their upper ten bits.
fn codes(bytes: &[u8], wide: bool) -> [u32; 4] {
    if wide {
        let f = |i: usize| u32::from(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])) >> 6;
        [f(0), f(1), f(2), f(3)]
    } else {
        let w = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        [w & 1023, (w >> 10) & 1023, (w >> 20) & 1023, 0]
    }
}

fn store(out: &mut [u8], c: [u32; 4], wide: bool) {
    if wide {
        for (i, code) in c.iter().enumerate() {
            out[2 * i..2 * i + 2].copy_from_slice(&((code << 6) as u16).to_le_bytes());
        }
    } else {
        out.copy_from_slice(&(c[0] | (c[1] << 10) | (c[2] << 20)).to_le_bytes());
    }
}

/// Levels 1 to `levels - 1` of a `width` by `height` texture of `pf` whose level 0 is `level0`
/// (tightly packed rows), each tightly packed; `None` for a format this does not filter, or short
/// bytes.
pub fn srgb_extended_range_mips(
    pf: PixelFormat,
    width: u32,
    height: u32,
    levels: u32,
    level0: &[u8],
) -> Option<Vec<Vec<u8>>> {
    let (e, texel) = shape(pf)?;
    let wide = texel == 8;
    let channels = if wide { 4 } else { 3 };
    if width == 0 || height == 0 || level0.len() < (width * height) as usize * texel {
        return None;
    }
    let mut above = level0[..(width * height) as usize * texel].to_vec();
    let (mut aw, mut ah) = (width as usize, height as usize);
    let mut out = Vec::new();
    for _ in 1..levels {
        let (w, h) = ((aw / 2).max(1), (ah / 2).max(1));
        let mut level = vec![0u8; w * h * texel];
        for y in 0..h {
            for x in 0..w {
                let mut sum = [0f32; 4];
                let mut n = 0f32;
                for sy in (2 * y)..(2 * y + 2).min(ah) {
                    for sx in (2 * x)..(2 * x + 2).min(aw) {
                        let at = (sy * aw + sx) * texel;
                        let c = codes(&above[at..at + texel], wide);
                        for (k, s) in sum.iter_mut().enumerate().take(channels) {
                            *s += e.read_value(c[k], wide && k == 3)?;
                        }
                        n += 1.0;
                    }
                }
                let mut c = [0u32; 4];
                for k in 0..channels {
                    c[k] = e.write_code(sum[k] / n, wide && k == 3)?;
                }
                let at = (y * w + x) * texel;
                store(&mut level[at..at + texel], c, wide);
            }
        }
        out.push(level.clone());
        above = level;
        (aw, ah) = (w, h);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(c: u32) -> f64 {
        let v = (f64::from(c) - 384.0) / 510.0;
        if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    }
    fn encode(l: f64) -> f64 {
        if l <= 0.0031308 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 }
    }

    /// A 4 by 4 `BGRA10_XR_sRGB` texture, black (code 384) above white (code 894) in every other
    /// row: each level-1 texel is the mean in linear light (code about 759), not the mean of the
    /// codes (639); level 2 of the all-equal level 1 is the same code.
    #[test]
    fn srgb_levels_are_boxes_in_linear_light() {
        let mut level0 = Vec::new();
        for y in 0..4u32 {
            for _ in 0..4 {
                let code = if y % 2 == 0 { 384u32 } else { 894 };
                for _ in 0..3 {
                    level0.extend_from_slice(&((code << 6) as u16).to_le_bytes());
                }
                level0.extend_from_slice(&((894u32 << 6) as u16).to_le_bytes());
            }
        }
        let levels =
            srgb_extended_range_mips(PixelFormat::BGRA10XRSRGB, 4, 4, 3, &level0).unwrap();
        assert_eq!(levels.len(), 2);
        assert_eq!(levels[0].len(), 2 * 2 * 8);
        assert_eq!(levels[1].len(), 8);
        let expect = 384.0 + 510.0 * encode((decode(384) + decode(894)) / 2.0);
        for (k, level) in levels.iter().enumerate() {
            for texel in level.chunks(8) {
                let c = codes(texel, true);
                for ch in 0..3 {
                    assert!((f64::from(c[ch]) - expect).abs() <= 3.0, "level {} channel {ch}: {} against {expect}", k + 1, c[ch]);
                }
                assert_eq!(c[3], 894, "alpha stays");
            }
        }
        assert!(expect > 700.0 && expect < 800.0, "{expect}");
    }

    /// `BGR10_XR_sRGB`'s one word, a 3 by 1 texture (odd width): level 1 is 1 by 1 of the first
    /// two texels' mean, the third taking no part.
    #[test]
    fn a_word_format_and_an_odd_extent() {
        let word = |b: u32, g: u32, r: u32| (b | (g << 10) | (r << 20)).to_le_bytes();
        let mut level0 = Vec::new();
        level0.extend_from_slice(&word(384, 384, 384));
        level0.extend_from_slice(&word(894, 894, 894));
        level0.extend_from_slice(&word(500, 500, 500));
        let levels =
            srgb_extended_range_mips(PixelFormat::BGR10XRSRGB, 3, 1, 2, &level0).unwrap();
        let c = codes(&levels[0], false);
        let expect = 384.0 + 510.0 * encode((decode(384) + decode(894)) / 2.0);
        for ch in 0..3 {
            assert!((f64::from(c[ch]) - expect).abs() <= 3.0, "{} against {expect}", c[ch]);
        }
        assert!(srgb_extended_range_mips(PixelFormat::BGRA10XR, 2, 2, 2, &[0; 32]).is_none());
    }
}
