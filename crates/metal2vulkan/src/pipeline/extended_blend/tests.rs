//! [`window_holds`] and [`notes`] against a dense numeric model of the source term: every factor
//! pair and operation Metal names, at the three formats, so a factor or an operation that is added
//! later is classified here before it reaches a pipeline; and `RGB10A8_2P_XR10`'s two planes'
//! blends ([`extended_blend`], [`plane_blend`]).

use super::*;

/// Metal's factor `f` in a term of the color (`alpha` false) or the alpha at an attachment of
/// `pf`, for the clamped source whose channel in the term is `s` and alpha `a`, as Metal's
/// documentation states each factor, with `BGR10_XR`'s destination alpha 1; `None` for a factor
/// that reads the destination's color, `BGRA10_XR`'s or `RGB10A8_2P_XR10`'s destination alpha, the
/// blend color or a second output.
fn metal_factor(pf: PixelFormat, f: BlendFactor, alpha: bool, s: f64, a: f64) -> Option<f64> {
    use BlendFactor as F;
    let opaque = pf == PixelFormat::BGR10XR;
    match f {
        F::Zero => Some(0.0),
        F::One => Some(1.0),
        F::SourceColor => Some(s),
        F::OneMinusSourceColor => Some(1.0 - s),
        F::SourceAlpha => Some(a),
        F::OneMinusSourceAlpha => Some(1.0 - a),
        F::DestinationAlpha if opaque => Some(1.0),
        F::OneMinusDestinationAlpha if opaque => Some(0.0),
        F::SourceAlphaSaturated if opaque && alpha => Some(1.0),
        // `min(a, 1 - Ad)` with the destination alpha 1.
        F::SourceAlphaSaturated if opaque => Some(a.min(0.0)),
        _ => None,
    }
}

/// Whether the source term of `(src, dst, op)` lies in `[0, 1]`, and Metal's destination factor in
/// `[0, 1]` where Vulkan reads it from the second output, at every point of a dense grid over the
/// clamped source's range; `None` where a factor is not modelled.
fn dense_holds(pf: PixelFormat, b: &ExtendedUnormBlend) -> Option<bool> {
    let wide = pf == PixelFormat::BGRA10XR;
    let m = match wide {
        true => 65535.0 / 64.0,
        false => 1023.0,
    };
    let (low, high) = (-384.0 / 510.0, 638.0 / 510.0);
    let mut terms = vec![(b.source_rgb, b.destination_rgb, b.rgb_operation, false)];
    if wide {
        terms.push((b.source_alpha, b.destination_alpha, b.alpha_operation, true));
    }
    let mut holds = true;
    for (src, dst, op, alpha) in terms {
        // An alpha term's own channel is the alpha.
        let channels = if alpha { 0 } else { 200 };
        for i in 0..=channels {
            for j in 0..=20 {
                let a = f64::from(j) / 20.0;
                let s = match alpha {
                    true => a,
                    false => low + (high - low) * f64::from(i) / 200.0,
                };
                let x = match op {
                    BlendOperation::Min | BlendOperation::Max => (s * 510.0 + 384.0) / m,
                    _ => {
                        let fs = metal_factor(pf, src, alpha, s, a)?;
                        let fd = metal_factor(pf, dst, alpha, s, a)?;
                        if !(0.0..=1.0).contains(&fd) {
                            holds = false;
                        }
                        let weight = match op {
                            BlendOperation::Subtract => 1.0 + fd,
                            _ => 1.0 - fd,
                        };
                        (fs * s * 510.0 + weight * 384.0) / m
                    }
                };
                if !(-1e-9..=1.0 + 1e-9).contains(&x) {
                    holds = false;
                }
            }
        }
    }
    Some(holds)
}

/// A blend of `(src, dst, op)` for the color and the alpha alike.
fn blend(src: BlendFactor, dst: BlendFactor, op: BlendOperation) -> ExtendedUnormBlend {
    let mut c = ColorAttachmentDescriptor::new(PixelFormat::BGRA10XR);
    c.blending_enabled = true;
    c.source_rgb_blend_factor = src;
    c.destination_rgb_blend_factor = dst;
    c.rgb_blend_operation = op;
    c.source_alpha_blend_factor = src;
    c.destination_alpha_blend_factor = dst;
    c.alpha_blend_operation = op;
    ExtendedUnormBlend::of(&c)
}

/// For every factor pair and operation Metal names, at the three formats: a covered blend's corner
/// evaluation is the dense model's, and its notes are none where it stores its source as it is,
/// `ExtendedRangeBlend` elsewhere, with `ExtendedRangeBlendWindow` where the window does not hold;
/// an uncovered one is a factor or an operation the module refuses.
#[test]
fn every_factor_pair_and_operation_is_classified_at_the_corners() {
    let factors: Vec<BlendFactor> = BlendFactor::ALL
        .iter()
        .copied()
        .filter(|f| *f != BlendFactor::Unspecialized)
        .collect();
    let operations: Vec<BlendOperation> = BlendOperation::ALL
        .iter()
        .copied()
        .filter(|o| *o != BlendOperation::Unspecialized)
        .collect();
    let mut counted = [0usize; 4];
    for pf in [
        PixelFormat::BGR10XR,
        PixelFormat::BGRA10XR,
        PixelFormat::RGB10A82PXR10,
    ] {
        for &src in &factors {
            for &dst in &factors {
                for &op in &operations {
                    let b = blend(src, dst, op);
                    let what = format!("{pf:?} {src:?} {dst:?} {op:?}");
                    if !covered(pf, &b) {
                        let refused = op == BlendOperation::ReverseSubtract
                            || (op != BlendOperation::Min
                                && op != BlendOperation::Max
                                && (!folds(pf, src) || read(pf, dst, false, false).is_none()));
                        assert!(refused, "{what}: uncovered");
                        counted[0] += 1;
                        continue;
                    }
                    let dense = dense_holds(pf, &b).unwrap_or_else(|| panic!("{what}: modelled"));
                    assert_eq!(window_holds(pf, &b), dense, "{what}");
                    let n = notes(pf, &b);
                    match (b.stores_source(pf), dense) {
                        (true, _) => {
                            assert!(n.is_empty(), "{what}: {n:?}");
                            counted[1] += 1;
                        }
                        (false, true) => {
                            assert_eq!(n, vec![PrecisionNote::ExtendedRangeBlend], "{what}");
                            counted[2] += 1;
                        }
                        (false, false) => {
                            assert_eq!(
                                n,
                                vec![
                                    PrecisionNote::ExtendedRangeBlend,
                                    PrecisionNote::ExtendedRangeBlendWindow
                                ],
                                "{what}"
                            );
                            counted[3] += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(counted.iter().all(|&c| c > 0), "{counted:?}");
}

/// The blends the notes name: straight alpha-over, a source factor of zero, a minimum and a maximum
/// hold the window; an addition of one and one, premultiplied source-over and a destination factor
/// of the source's color do not; one and zero, added, carries no note.
#[test]
fn the_named_blends_hold_the_window_or_not() {
    use BlendFactor as F;
    use BlendOperation as O;
    for pf in [PixelFormat::BGR10XR, PixelFormat::BGRA10XR] {
        let mut straight = blend(F::SourceAlpha, F::OneMinusSourceAlpha, O::Add);
        straight.source_alpha = F::One;
        for (name, b, holds) in [
            ("straight-over", straight, true),
            (
                "destination-in",
                blend(F::Zero, F::SourceAlpha, O::Add),
                true,
            ),
            (
                "destination-out",
                blend(F::Zero, F::OneMinusSourceAlpha, O::Add),
                true,
            ),
            ("clear", blend(F::Zero, F::Zero, O::Add), true),
            ("minimum", blend(F::One, F::One, O::Min), true),
            ("maximum", blend(F::One, F::One, O::Max), true),
            ("plus", blend(F::One, F::One, O::Add), false),
            (
                "source-over",
                blend(F::One, F::OneMinusSourceAlpha, O::Add),
                false,
            ),
            ("modulate", blend(F::Zero, F::SourceColor, O::Add), false),
        ] {
            assert!(covered(pf, &b), "{pf:?} {name}");
            assert_eq!(window_holds(pf, &b), holds, "{pf:?} {name}");
            assert_eq!(
                notes(pf, &b).contains(&PrecisionNote::ExtendedRangeBlendWindow),
                !holds,
                "{pf:?} {name}"
            );
        }
        let identity = blend(F::One, F::Zero, O::Add);
        assert!(identity.stores_source(pf), "{pf:?}");
        assert!(notes(pf, &identity).is_empty(), "{pf:?}");
    }
}

/// An `RGB10A8_2P_XR10` attachment of `(src, dst, op)` for the color and the alpha alike.
fn two_plane(src: BlendFactor, dst: BlendFactor, op: BlendOperation) -> ColorAttachmentDescriptor {
    let mut c = ColorAttachmentDescriptor::new(PixelFormat::RGB10A82PXR10);
    c.blending_enabled = true;
    c.source_rgb_blend_factor = src;
    c.destination_rgb_blend_factor = dst;
    c.rgb_blend_operation = op;
    c.source_alpha_blend_factor = src;
    c.destination_alpha_blend_factor = dst;
    c.alpha_blend_operation = op;
    c
}

/// `RGB10A8_2P_XR10`'s color plane blends as `BGR10_XR`'s where its destination factors read the
/// source's alpha (`SRC_ALPHA` from the first output, no second output), one or zero, its alpha
/// bits blended to zeros; a destination alpha, the source color as a destination factor and a
/// reverse subtraction are refused naming `FormatCause::TwoPlaneBlend`. Its alpha plane blends
/// Metal's alpha equation in red, every operation natively, a color factor of the source or the
/// destination its alpha there; one and zero added is no blend, and a second output's factor is
/// refused naming the same cause.
#[test]
fn two_plane_blends_split_between_the_planes() {
    use crate::error::{Cause, FormatCause};
    use vk::BlendFactor as V;
    use BlendFactor as F;
    use BlendOperation as O;
    let p = crate::pipeline::testing::profile("lavapipe").expect("profile");
    let two_plane_refusal = |e: &Error| {
        matches!(e, Error::Unsupported(u)
            if u.cause == Some(Cause::Format(FormatCause::TwoPlaneBlend)))
    };
    // The color plane.
    for (name, factors, dst) in [
        (
            "source-over",
            [F::One, F::OneMinusSourceAlpha],
            V::ONE_MINUS_SRC_ALPHA,
        ),
        (
            "straight-over",
            [F::SourceAlpha, F::OneMinusSourceAlpha],
            V::ONE_MINUS_SRC_ALPHA,
        ),
        ("destination-in", [F::Zero, F::SourceAlpha], V::SRC_ALPHA),
        ("plus", [F::One, F::One], V::ONE),
    ] {
        let c = two_plane(factors[0], factors[1], O::Add);
        let b = extended_blend(&c, &p)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .unwrap_or_else(|| panic!("{name}: a blend"));
        assert_eq!(
            (
                b.state.src_color,
                b.state.dst_color,
                b.state.src_alpha,
                b.state.dst_alpha
            ),
            (V::ONE, dst, V::ZERO, V::ZERO),
            "{name}"
        );
        assert!(!b.state.reads_second_output(), "{name}");
        assert_eq!(b.lanes, None, "{name}");
    }
    for (name, c) in [
        (
            "destination-over",
            two_plane(F::OneMinusDestinationAlpha, F::One, O::Add),
        ),
        (
            "source-atop",
            two_plane(F::DestinationAlpha, F::OneMinusSourceAlpha, O::Add),
        ),
        ("modulate", two_plane(F::Zero, F::SourceColor, O::Add)),
        (
            "saturated",
            two_plane(F::SourceAlphaSaturated, F::One, O::Add),
        ),
        ("multiply", two_plane(F::DestinationColor, F::Zero, O::Add)),
        ("constant", two_plane(F::BlendColor, F::One, O::Add)),
        ("second", two_plane(F::One, F::OneMinusSource1Alpha, O::Add)),
        ("reverse", two_plane(F::One, F::One, O::ReverseSubtract)),
    ] {
        let e = extended_blend(&c, &p).expect_err(name);
        assert!(two_plane_refusal(&e), "{name}: {e}");
    }
    // The alpha plane.
    for (name, c, want) in [
        (
            "source-over",
            two_plane(F::One, F::OneMinusSourceAlpha, O::Add),
            Some((V::ONE, V::ONE_MINUS_SRC_COLOR, vk::BlendOp::ADD)),
        ),
        (
            "destination-over",
            two_plane(F::OneMinusDestinationAlpha, F::One, O::Add),
            Some((V::ONE_MINUS_DST_COLOR, V::ONE, vk::BlendOp::ADD)),
        ),
        (
            "multiply",
            two_plane(F::DestinationColor, F::Zero, O::Add),
            Some((V::DST_COLOR, V::ZERO, vk::BlendOp::ADD)),
        ),
        (
            "constant",
            two_plane(F::BlendAlpha, F::OneMinusBlendColor, O::Subtract),
            Some((
                V::CONSTANT_ALPHA,
                V::ONE_MINUS_CONSTANT_ALPHA,
                vk::BlendOp::SUBTRACT,
            )),
        ),
        (
            "reverse",
            two_plane(F::SourceAlphaSaturated, F::One, O::ReverseSubtract),
            Some((V::ONE, V::ONE, vk::BlendOp::REVERSE_SUBTRACT)),
        ),
        (
            "maximum",
            two_plane(F::One, F::One, O::Max),
            Some((V::ONE, V::ONE, vk::BlendOp::MAX)),
        ),
        ("replace", two_plane(F::One, F::Zero, O::Add), None),
    ] {
        let b = plane_blend(&c, &p).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            b.map(|b| (b.src_color, b.dst_color, b.color_op)),
            want,
            "{name}"
        );
        assert_eq!(
            b.map(|b| (b.src_alpha, b.dst_alpha, b.alpha_op)),
            want,
            "{name}: alpha"
        );
    }
    let e = plane_blend(&two_plane(F::One, F::Source1Alpha, O::Add), &p).expect_err("second");
    assert!(two_plane_refusal(&e), "{e}");
}

/// Multi-attachment `BGR10_XR` (and any profile without `dualSrcBlend`) falls back to reading
/// source-alpha destination factors from output 0's alpha lane (`SRC_ALPHA` /
/// `ONE_MINUS_SRC_ALPHA`, `lanes == None`), avoiding `MaxFragmentDualSrcAttachments` refusals
/// while single-attachment `BGR10_XR` on a dual-source profile keeps its dual-source path.
#[test]
fn bgr10_multi_attachment_uses_first_alpha_without_dual_source() {
    use vk::BlendFactor as V;
    use BlendFactor as F;
    use BlendOperation as O;

    let p = crate::pipeline::testing::profile("moltenvk-m3").expect("profile");
    assert!(p.fields().fragment.dual_src_blend);
    assert_eq!(p.fields().limits.max_fragment_dual_src_attachments, 1);

    let mut bgr = ColorAttachmentDescriptor::new(PixelFormat::BGR10XR);
    bgr.blending_enabled = true;
    bgr.source_rgb_blend_factor = F::One;
    bgr.destination_rgb_blend_factor = F::OneMinusSourceAlpha;
    bgr.rgb_blend_operation = O::Add;
    bgr.source_alpha_blend_factor = F::One;
    bgr.destination_alpha_blend_factor = F::OneMinusSourceAlpha;
    bgr.alpha_blend_operation = O::Add;

    // Single BGR10_XR attachment on a dual-source profile keeps dual-source blending.
    let single = [Some(bgr)];
    assert!(!bgr10_uses_first_alpha(0, &single, &p));

    // Two attachments, within a driver's reported limit, still take the first alpha: a driver
    // reporting dual-source blending for several attachments need not compile it (Mali-G715).
    let mut wide = p.clone();
    wide.edit(|f| f.limits.max_fragment_dual_src_attachments = 8);
    let two = [
        Some(bgr),
        Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float)),
    ];
    assert!(bgr10_uses_first_alpha(0, &two, &wide));
    assert!(!bgr10_uses_first_alpha(0, &single, &wide));

    // Three-attachment pass (e.g. CoreGraphics [BGR10_XR, RGBA16Float, R32Float]) exceeds
    // max_dual_src_attachments = 1 and switches to first_alpha.
    let three = [
        Some(bgr),
        Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float)),
        Some(ColorAttachmentDescriptor::new(PixelFormat::R32Float)),
    ];
    assert!(bgr10_uses_first_alpha(0, &three, &p));

    for (name, dst_f, want_dst) in [
        (
            "source-over",
            F::OneMinusSourceAlpha,
            V::ONE_MINUS_SRC_ALPHA,
        ),
        ("dst-in", F::SourceAlpha, V::SRC_ALPHA),
    ] {
        let mut c = bgr;
        c.destination_rgb_blend_factor = dst_f;
        let b = extended_blend_for(&c, true, &p)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .unwrap_or_else(|| panic!("{name}: a blend"));
        assert_eq!(
            (
                b.state.src_color,
                b.state.dst_color,
                b.state.src_alpha,
                b.state.dst_alpha,
                b.state.alpha_op,
            ),
            (
                V::ONE,
                want_dst,
                V::ONE,
                V::ONE_MINUS_SRC_ALPHA,
                vk::BlendOp::ADD
            ),
            "{name}"
        );
        assert!(!b.state.reads_second_output(), "{name}");
        assert_eq!(b.lanes, None, "{name}");
    }

    // Without dual_src_blend, even a single BGR10_XR attachment uses first_alpha and succeeds.
    let floor =
        crate::pipeline::testing::profile_without("runtime-floor", &[VkFeature::DualSrcBlend])
            .expect("profile");
    assert!(!floor.fields().fragment.dual_src_blend);
    assert!(bgr10_uses_first_alpha(0, &single, &floor));
    let b = extended_blend_for(&bgr, true, &floor)
        .expect("no dual_src_blend")
        .expect("a blend");
    assert_eq!(b.lanes, None);
    assert!(!b.state.reads_second_output());
}

/// What the fragment shader evaluates where fixed-function Vulkan blending does not cover a blend
/// into `RGB10A8_2P_XR10` or `BGR10_XR` ([`shader_blend_supported`]): every factor that reads only
/// the source's or the destination's channels, under every operation (Core Animation's
/// `destination-atop`, `source-atop`, `xor`, `destination-over`, multiply, screen and the
/// subtractions); not a covered blend (Vulkan's own gives it), and not a factor of the blend
/// constant (dynamic state no push field carries) or of Metal's second output. Whether the blend
/// reads the destination's alpha ([`shader_blend_needs_dst_alpha`]), `RGB10A8_2P_XR10`'s second
/// plane, follows its destination-alpha factors alone.
#[test]
fn shader_blends_take_every_factor_that_reads_only_the_channels() {
    use BlendFactor as F;
    use BlendOperation as O;
    let channels = [
        F::Zero,
        F::One,
        F::SourceColor,
        F::OneMinusSourceColor,
        F::SourceAlpha,
        F::OneMinusSourceAlpha,
        F::DestinationColor,
        F::OneMinusDestinationColor,
        F::DestinationAlpha,
        F::OneMinusDestinationAlpha,
        F::SourceAlphaSaturated,
    ];
    let outside = [
        F::BlendColor,
        F::OneMinusBlendColor,
        F::BlendAlpha,
        F::OneMinusBlendAlpha,
        F::Source1Color,
        F::OneMinusSource1Color,
        F::Source1Alpha,
        F::OneMinusSource1Alpha,
    ];
    for pf in [PixelFormat::RGB10A82PXR10, PixelFormat::BGR10XR] {
        for op in [O::Add, O::Subtract, O::ReverseSubtract] {
            for &src in &channels {
                for &dst in &channels {
                    let b = blend(src, dst, op);
                    assert_eq!(
                        shader_blend_supported(pf, &b),
                        !covered(pf, &b),
                        "{pf:?} {op:?} {src:?}/{dst:?}"
                    );
                }
            }
            for &factor in &outside {
                for b in [blend(factor, F::One, op), blend(F::One, factor, op)] {
                    assert!(!shader_blend_supported(pf, &b), "{pf:?} {op:?} {factor:?}");
                }
            }
        }
    }
    // Destination alpha: the destination-alpha factors, either side, and the saturated source alpha.
    let atop = blend(F::OneMinusDestinationAlpha, F::SourceAlpha, O::Add);
    assert!(shader_blend_supported(PixelFormat::RGB10A82PXR10, &atop));
    assert!(shader_blend_needs_dst_alpha(&atop));
    assert!(shader_blend_needs_dst_alpha(&blend(
        F::SourceAlphaSaturated,
        F::One,
        O::Add
    )));
    assert!(!shader_blend_needs_dst_alpha(&blend(
        F::DestinationColor,
        F::Zero,
        O::Add
    )));
    assert!(!shader_blend_needs_dst_alpha(&blend(
        F::DestinationAlpha,
        F::OneMinusDestinationAlpha,
        O::Max
    )));
}
