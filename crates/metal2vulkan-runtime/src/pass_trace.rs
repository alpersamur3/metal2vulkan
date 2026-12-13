// SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later
//! Opt-in pass timing. One sampled Metal command buffer owns its queries until retirement.
//! Bottom-to-bottom intervals include stalls on earlier work. A render interval includes every
//! interruption of that encoder. No extra submission, render-pass split or blocking readback.
use crate::device::Core;
use crate::pass::{Pass, RenderPassDescriptor};
use crate::{readback, times};
use ash::vk;
use std::fmt::Write;
use std::io::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

const MAX_SPANS: u32 = 256;

#[derive(Default)]
struct Span {
    label: String,
    interrupts: u32,
}

/// A private, bounded query pool. Dropped command buffers never lend out unwritten queries.
pub(crate) struct Trace {
    pool: vk::QueryPool,
    recording: u64,
    pub(crate) committed: u64,
    spans: Vec<Span>,
    open: bool,
    truncated: bool,
}

fn sampled() -> bool {
    static STEP: OnceLock<usize> = OnceLock::new();
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let step = *STEP.get_or_init(|| {
        std::env::var("M2V_TRACE_PASSES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    });
    step != 0 && NEXT.fetch_add(1, Ordering::Relaxed).is_multiple_of(step)
}

impl Trace {
    pub(crate) fn sample(device: &ash::Device) -> Option<Box<Self>> {
        if !sampled() {
            return None;
        }
        let recording = times::host_time();
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(MAX_SPANS * 2);
        // SAFETY: a live device supporting timestamp queries. Failure only skips a sample.
        let pool = unsafe { device.create_query_pool(&info, None) }.ok()?;
        times::reset(device, pool, 0, MAX_SPANS * 2);
        Some(Box::new(Self {
            pool,
            recording,
            committed: 0,
            spans: Vec::new(),
            open: false,
            truncated: false,
        }))
    }

    fn start(
        &mut self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        label: impl FnOnce() -> String,
    ) {
        debug_assert!(!self.open);
        let index = self.spans.len() as u32;
        if index >= MAX_SPANS {
            self.truncated = true;
            return;
        }
        self.spans.push(Span {
            label: label(),
            ..Span::default()
        });
        self.open = true;
        // SAFETY: outside rendering, in the current primary. Every slot is reset and used once.
        unsafe {
            device.cmd_write_timestamp2(
                command,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                self.pool,
                index * 2,
            );
        }
    }

    pub(crate) fn render(
        &mut self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        pass: &Pass,
        desc: &RenderPassDescriptor,
    ) {
        self.start(device, command, || {
            let [w, h] = pass.reach;
            let mut label = format!("R{w}x{h}");
            for (i, target) in pass.colors.iter().enumerate() {
                let Some(t) = target else { continue };
                let a = &desc.color_attachments[i];
                let d = t.texture.descriptor();
                let _ = write!(
                    label,
                    "/{i}#{},{:?},{:?},{:?}+{:?}>{}+{}",
                    t.texture.gpu_resource_id().index,
                    d.pixel_format,
                    d.storage_mode,
                    a.load_action,
                    a.store_action,
                    t.load.as_raw(),
                    t.store.as_raw()
                );
            }
            label
        });
    }

    pub(crate) fn dispatch(
        &mut self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        groups: Option<[u32; 3]>,
    ) {
        self.start(device, command, || match groups {
            Some([x, y, z]) => format!("C{x}x{y}x{z}"),
            None => "Cindirect".into(),
        });
    }

    /// Colour slots whose final store changed to DONT_CARE, decided at encoder end.
    pub(crate) fn discard(&mut self, mask: u32) {
        if self.open && mask != 0 {
            let _ = write!(self.spans.last_mut().unwrap().label, "~{mask:x}");
        }
    }

    pub(crate) fn interrupt(&mut self) {
        if self.open {
            self.spans.last_mut().unwrap().interrupts += 1;
        }
    }

    pub(crate) fn end(&mut self, device: &ash::Device, command: vk::CommandBuffer) {
        if self.open {
            times::write_end(
                device,
                command,
                self.pool,
                (self.spans.len() as u32 - 1) * 2,
            );
            self.open = false;
        }
    }

    /// A pass's raw ticks give its duration even without a calibrated command-buffer span.
    fn line(
        &self,
        scheduled: Option<u64>,
        gpu_times: Option<(u64, u64)>,
        retiring: u64,
        duration: impl Fn(u32) -> Option<u64>,
    ) -> Option<String> {
        let scheduled = scheduled.filter(|_| !self.spans.is_empty() && !self.open)?;
        let mut line = match gpu_times {
            Some((start, end)) => {
                format!("m2v-passes start={start} ns={}", end.saturating_sub(start))
            }
            None => String::from("m2v-passes start=? ns=?"),
        };
        let _ = write!(
            line,
            " truncated={} recording={} commit={} scheduled={scheduled} retiring={retiring}",
            self.truncated, self.recording, self.committed
        );
        for (i, s) in self.spans.iter().enumerate() {
            let _ = write!(line, " {}@{}=", s.label, s.interrupts);
            if let Some(ns) = duration(i as u32 * 2) {
                let _ = write!(line, "{ns}");
            } else {
                line.push('?');
            }
        }
        Some(line)
    }

    /// Only successful completions pass a scheduling time. Never read failed or dropped work.
    pub(crate) fn retire(
        self,
        core: &Core,
        scheduled: Option<u64>,
        gpu_times: Option<(u64, u64)>,
        retiring: u64,
    ) {
        if let Some(line) = self.line(scheduled, gpu_times, retiring, |first| {
            // SAFETY: both queries belong to this sample, now complete. The read never waits.
            let pair = unsafe { readback::timestamps(&core.device, self.pool, first) };
            pair.map(|(a, b)| core.ticks.span(a, b))
        }) {
            let _ = writeln!(std::io::stderr().lock(), "{line}");
        }
        // SAFETY: only this recording used the pool. It has retired, or was never submitted.
        unsafe { core.device.destroy_query_pool(self.pool, None) };
    }
}

#[test]
fn completed_passes_do_not_need_calibration() {
    let trace = Trace {
        pool: vk::QueryPool::null(),
        recording: 1,
        committed: 2,
        spans: vec![
            Span {
                label: "R".into(),
                interrupts: 1,
            },
            Span {
                label: "C".into(),
                interrupts: 0,
            },
        ],
        open: false,
        truncated: false,
    };
    let duration = |first| match first {
        0 => Some(42),
        2 => None,
        _ => unreachable!(),
    };
    let line = trace.line(Some(3), None, 100, duration).unwrap();
    assert_eq!(
        line,
        "m2v-passes start=? ns=? truncated=false recording=1 commit=2 scheduled=3 retiring=100 R@1=42 C@0=?"
    );
    let line = trace.line(Some(3), Some((4, 95)), 100, duration).unwrap();
    assert!(line.starts_with("m2v-passes start=4 ns=91 "));
    assert!(trace.line(None, None, 0, |_| unreachable!()).is_none());
}
