//! Synchronization 2 on the synchronization of Vulkan 1.0, the way the specification relates them
//! (the "mapping" of the `VK_KHR_synchronization2` appendix): every new bit is one or more old
//! bits that cover at least what it covers, so a conversion never synchronizes less.
//!
//! Everything here is a pure function of its arguments; the commands it feeds live in `layer`.

use ash::vk;
use std::ptr;

/// The old stages a 64-bit stage mask covers. A mask of nothing is the first stage as a source
/// (`TOP_OF_PIPE`: nothing before it) and the last as a destination (`BOTTOM_OF_PIPE`: nothing
/// after it). `mesh` says the mesh shader stages exist, which "all pre-rasterization shaders"
/// then includes.
pub fn stages(s: vk::PipelineStageFlags2, destination: bool, mesh: bool) -> vk::PipelineStageFlags {
    use vk::PipelineStageFlags as F;
    use vk::PipelineStageFlags2 as S;
    if s.is_empty() {
        return if destination { F::BOTTOM_OF_PIPE } else { F::TOP_OF_PIPE };
    }
    // The stages the two versions share keep their bit: the low 32 bits of the new mask are the
    // old mask's, with the same values.
    let mut out = F::from_raw((s.as_raw() & 0xffff_ffff) as u32);
    // The stages only the new version names, each a subset of one old stage.
    if s.intersects(S::COPY | S::RESOLVE | S::BLIT | S::CLEAR) {
        out |= F::TRANSFER;
    }
    if s.intersects(S::INDEX_INPUT | S::VERTEX_ATTRIBUTE_INPUT) {
        out |= F::VERTEX_INPUT;
    }
    if s.intersects(S::PRE_RASTERIZATION_SHADERS) {
        out |= F::VERTEX_SHADER
            | F::TESSELLATION_CONTROL_SHADER
            | F::TESSELLATION_EVALUATION_SHADER
            | F::GEOMETRY_SHADER;
        if mesh {
            out |= F::from_raw(0x0008_0000 | 0x0010_0000);
        }
    }
    // A bit past the ones above that this crate does not know: every stage covers it.
    let known = 0xffff_ffffu64
        | (S::COPY | S::RESOLVE | S::BLIT | S::CLEAR | S::INDEX_INPUT | S::VERTEX_ATTRIBUTE_INPUT
            | S::PRE_RASTERIZATION_SHADERS)
            .as_raw();
    if s.as_raw() & !known != 0 {
        out |= F::ALL_COMMANDS;
    }
    out
}

/// The old access flags a 64-bit access mask covers. A bit this crate does not know is covered by
/// all memory access.
pub fn access(a: vk::AccessFlags2) -> vk::AccessFlags {
    use vk::AccessFlags as F;
    use vk::AccessFlags2 as A;
    let mut out = F::from_raw((a.as_raw() & 0xffff_ffff) as u32);
    if a.intersects(A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ) {
        out |= F::SHADER_READ;
    }
    if a.intersects(A::SHADER_STORAGE_WRITE) {
        out |= F::SHADER_WRITE;
    }
    let known = 0xffff_ffffu64
        | (A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE).as_raw();
    if a.as_raw() & !known != 0 {
        out |= F::MEMORY_READ | F::MEMORY_WRITE;
    }
    out
}

/// The old layout of one of the two layouts Vulkan 1.3 adds, for an image of `aspect`.
pub fn layout(l: vk::ImageLayout, aspect: vk::ImageAspectFlags) -> vk::ImageLayout {
    let depth_stencil = aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
    match l {
        vk::ImageLayout::ATTACHMENT_OPTIMAL if depth_stencil => {
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        }
        vk::ImageLayout::ATTACHMENT_OPTIMAL => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::READ_ONLY_OPTIMAL if depth_stencil => {
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        }
        vk::ImageLayout::READ_ONLY_OPTIMAL => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        other => other,
    }
}

/// Whether `format` has a depth or a stencil aspect.
pub fn has_depth_or_stencil(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::D16_UNORM
            | vk::Format::X8_D24_UNORM_PACK32
            | vk::Format::D32_SFLOAT
            | vk::Format::S8_UINT
            | vk::Format::D16_UNORM_S8_UINT
            | vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT_S8_UINT
    )
}

/// The barriers of one `vkCmdPipelineBarrier` call: the barriers of a dependency that share their
/// stage masks.
#[derive(Default)]
pub struct Group {
    /// The old source stages.
    pub src: vk::PipelineStageFlags,
    /// The old destination stages.
    pub dst: vk::PipelineStageFlags,
    /// Global barriers.
    pub memory: Vec<vk::MemoryBarrier<'static>>,
    /// Buffer barriers.
    pub buffer: Vec<vk::BufferMemoryBarrier<'static>>,
    /// Image barriers.
    pub image: Vec<vk::ImageMemoryBarrier<'static>>,
}

/// A dependency of Vulkan 1.3 as calls of the old command: one per distinct pair of stage masks,
/// in the order the pairs first occur. (The old command takes one pair of masks for all its
/// barriers; the new one gives each barrier its own, so a dependency is as many old calls as it
/// has pairs, back to back in the same command buffer, which orders them as one.)
///
/// # Safety
/// The arrays `dep` points to are valid for their counts.
pub unsafe fn dependency(dep: &vk::DependencyInfo<'_>, mesh: bool) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    fn group(
        groups: &mut Vec<Group>,
        mesh: bool,
        src: vk::PipelineStageFlags2,
        dst: vk::PipelineStageFlags2,
    ) -> usize {
        let (s, d) = (stages(src, false, mesh), stages(dst, true, mesh));
        match groups.iter().position(|g| g.src == s && g.dst == d) {
            Some(i) => i,
            None => {
                groups.push(Group {
                    src: s,
                    dst: d,
                    ..Group::default()
                });
                groups.len() - 1
            }
        }
    }
    // SAFETY: by the caller.
    let memory = unsafe { slice(dep.p_memory_barriers, dep.memory_barrier_count) };
    for b in memory {
        let i = group(&mut groups, mesh, b.src_stage_mask, b.dst_stage_mask);
        groups[i].memory.push(vk::MemoryBarrier {
            src_access_mask: access(b.src_access_mask),
            dst_access_mask: access(b.dst_access_mask),
            ..Default::default()
        });
    }
    // SAFETY: by the caller.
    let buffers = unsafe { slice(dep.p_buffer_memory_barriers, dep.buffer_memory_barrier_count) };
    for b in buffers {
        let i = group(&mut groups, mesh, b.src_stage_mask, b.dst_stage_mask);
        groups[i].buffer.push(vk::BufferMemoryBarrier {
            src_access_mask: access(b.src_access_mask),
            dst_access_mask: access(b.dst_access_mask),
            src_queue_family_index: b.src_queue_family_index,
            dst_queue_family_index: b.dst_queue_family_index,
            buffer: b.buffer,
            offset: b.offset,
            size: b.size,
            ..Default::default()
        });
    }
    // SAFETY: by the caller.
    let images = unsafe { slice(dep.p_image_memory_barriers, dep.image_memory_barrier_count) };
    for b in images {
        let i = group(&mut groups, mesh, b.src_stage_mask, b.dst_stage_mask);
        let aspect = b.subresource_range.aspect_mask;
        groups[i].image.push(vk::ImageMemoryBarrier {
            src_access_mask: access(b.src_access_mask),
            dst_access_mask: access(b.dst_access_mask),
            old_layout: layout(b.old_layout, aspect),
            new_layout: layout(b.new_layout, aspect),
            src_queue_family_index: b.src_queue_family_index,
            dst_queue_family_index: b.dst_queue_family_index,
            image: b.image,
            subresource_range: b.subresource_range,
            ..Default::default()
        });
    }
    groups
}

/// The union of all the source (or destination) stage masks of a dependency, as old stages, for
/// the old event commands, which take one mask for the whole dependency.
///
/// # Safety
/// As [`dependency`].
pub unsafe fn union_stages(dep: &vk::DependencyInfo<'_>, destination: bool, mesh: bool) -> vk::PipelineStageFlags {
    let mut mask = vk::PipelineStageFlags2::empty();
    let pick = |src: vk::PipelineStageFlags2, dst: vk::PipelineStageFlags2| {
        if destination {
            dst
        } else {
            src
        }
    };
    // SAFETY: by the caller.
    unsafe {
        for b in slice(dep.p_memory_barriers, dep.memory_barrier_count) {
            mask |= pick(b.src_stage_mask, b.dst_stage_mask);
        }
        for b in slice(dep.p_buffer_memory_barriers, dep.buffer_memory_barrier_count) {
            mask |= pick(b.src_stage_mask, b.dst_stage_mask);
        }
        for b in slice(dep.p_image_memory_barriers, dep.image_memory_barrier_count) {
            mask |= pick(b.src_stage_mask, b.dst_stage_mask);
        }
    }
    stages(mask, destination, mesh)
}

/// Everything one old `vkQueueSubmit` of an emulated `vkQueueSubmit2` points to; it keeps the
/// arrays alive and at fixed addresses.
pub struct Submits {
    entries: Vec<Box<Entry>>,
    infos: Vec<vk::SubmitInfo<'static>>,
}

struct Entry {
    waits: Vec<vk::Semaphore>,
    stages: Vec<vk::PipelineStageFlags>,
    wait_values: Vec<u64>,
    buffers: Vec<vk::CommandBuffer>,
    signals: Vec<vk::Semaphore>,
    signal_values: Vec<u64>,
    timeline: vk::TimelineSemaphoreSubmitInfo<'static>,
}

impl Submits {
    /// The old submissions, in order. A binary semaphore ignores its value, so every submission
    /// carries the values of its semaphores through `VkTimelineSemaphoreSubmitInfo`; a timeline
    /// semaphore needs them.
    ///
    /// # Safety
    /// The arrays `submits` point to are valid for their counts.
    pub unsafe fn new(submits: &[vk::SubmitInfo2<'_>], mesh: bool) -> Submits {
        let mut entries: Vec<Box<Entry>> = Vec::with_capacity(submits.len());
        for s in submits {
            // SAFETY: by the caller.
            let (waits, buffers, signals) = unsafe {
                (
                    slice(s.p_wait_semaphore_infos, s.wait_semaphore_info_count),
                    slice(s.p_command_buffer_infos, s.command_buffer_info_count),
                    slice(s.p_signal_semaphore_infos, s.signal_semaphore_info_count),
                )
            };
            entries.push(Box::new(Entry {
                waits: waits.iter().map(|w| w.semaphore).collect(),
                stages: waits.iter().map(|w| stages(w.stage_mask, true, mesh)).collect(),
                wait_values: waits.iter().map(|w| w.value).collect(),
                buffers: buffers.iter().map(|b| b.command_buffer).collect(),
                signals: signals.iter().map(|w| w.semaphore).collect(),
                signal_values: signals.iter().map(|w| w.value).collect(),
                timeline: vk::TimelineSemaphoreSubmitInfo::default(),
            }));
        }
        let mut infos = Vec::with_capacity(entries.len());
        for e in &mut entries {
            e.timeline.wait_semaphore_value_count = e.wait_values.len() as u32;
            e.timeline.p_wait_semaphore_values = e.wait_values.as_ptr();
            e.timeline.signal_semaphore_value_count = e.signal_values.len() as u32;
            e.timeline.p_signal_semaphore_values = e.signal_values.as_ptr();
            infos.push(vk::SubmitInfo {
                p_next: ptr::from_ref(&e.timeline).cast(),
                wait_semaphore_count: e.waits.len() as u32,
                p_wait_semaphores: e.waits.as_ptr(),
                p_wait_dst_stage_mask: e.stages.as_ptr(),
                command_buffer_count: e.buffers.len() as u32,
                p_command_buffers: e.buffers.as_ptr(),
                signal_semaphore_count: e.signals.len() as u32,
                p_signal_semaphores: e.signals.as_ptr(),
                ..Default::default()
            });
        }
        Submits { entries, infos }
    }

    /// The old `VkSubmitInfo` array.
    pub fn infos(&self) -> &[vk::SubmitInfo<'static>] {
        let _ = &self.entries;
        &self.infos
    }
}

/// A raw array as a slice; empty for a null pointer or a zero count.
///
/// # Safety
/// `p` is valid for `n` elements where it is not null.
pub unsafe fn slice<'a, T>(p: *const T, n: u32) -> &'a [T] {
    if p.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: by the caller.
        unsafe { std::slice::from_raw_parts(p, n as usize) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;
    use vk::PipelineStageFlags as F;
    use vk::PipelineStageFlags2 as S;

    #[test]
    fn nothing_is_the_first_stage_as_a_source_and_the_last_as_a_destination() {
        assert_eq!(stages(S::NONE, false, false), F::TOP_OF_PIPE);
        assert_eq!(stages(S::NONE, true, false), F::BOTTOM_OF_PIPE);
    }

    #[test]
    fn the_stages_both_versions_name_keep_their_bit() {
        let all = [
            (S::TOP_OF_PIPE, F::TOP_OF_PIPE),
            (S::DRAW_INDIRECT, F::DRAW_INDIRECT),
            (S::VERTEX_INPUT, F::VERTEX_INPUT),
            (S::VERTEX_SHADER, F::VERTEX_SHADER),
            (S::TESSELLATION_CONTROL_SHADER, F::TESSELLATION_CONTROL_SHADER),
            (S::TESSELLATION_EVALUATION_SHADER, F::TESSELLATION_EVALUATION_SHADER),
            (S::GEOMETRY_SHADER, F::GEOMETRY_SHADER),
            (S::FRAGMENT_SHADER, F::FRAGMENT_SHADER),
            (S::EARLY_FRAGMENT_TESTS, F::EARLY_FRAGMENT_TESTS),
            (S::LATE_FRAGMENT_TESTS, F::LATE_FRAGMENT_TESTS),
            (S::COLOR_ATTACHMENT_OUTPUT, F::COLOR_ATTACHMENT_OUTPUT),
            (S::COMPUTE_SHADER, F::COMPUTE_SHADER),
            (S::ALL_TRANSFER, F::TRANSFER),
            (S::BOTTOM_OF_PIPE, F::BOTTOM_OF_PIPE),
            (S::HOST, F::HOST),
            (S::ALL_GRAPHICS, F::ALL_GRAPHICS),
            (S::ALL_COMMANDS, F::ALL_COMMANDS),
        ];
        for (new, old) in all {
            assert_eq!(stages(new, false, false), old, "{new:?}");
        }
    }

    #[test]
    fn the_new_stages_map_to_the_old_stage_they_are_part_of() {
        for s in [S::COPY, S::RESOLVE, S::BLIT, S::CLEAR] {
            assert_eq!(stages(s, false, false), F::TRANSFER, "{s:?}");
        }
        for s in [S::INDEX_INPUT, S::VERTEX_ATTRIBUTE_INPUT] {
            assert_eq!(stages(s, true, false), F::VERTEX_INPUT, "{s:?}");
        }
        let pre = stages(S::PRE_RASTERIZATION_SHADERS, false, false);
        assert!(pre.contains(F::VERTEX_SHADER | F::GEOMETRY_SHADER | F::TESSELLATION_CONTROL_SHADER));
        assert!(!pre.contains(F::FRAGMENT_SHADER));
        // With mesh shading, the task and mesh stages are pre-rasterization shaders too.
        let mesh = stages(S::PRE_RASTERIZATION_SHADERS, false, true);
        assert!(mesh.as_raw() & 0x0018_0000 == 0x0018_0000);
        assert!(pre.as_raw() & 0x0018_0000 == 0);
    }

    #[test]
    fn a_stage_nobody_here_knows_is_covered_by_all_commands() {
        let unknown = S::from_raw(1 << 50);
        assert_eq!(stages(unknown, false, false), F::ALL_COMMANDS);
        // And it does not hide the stages beside it.
        assert_eq!(
            stages(unknown | S::COMPUTE_SHADER, false, false),
            F::ALL_COMMANDS | F::COMPUTE_SHADER
        );
    }

    #[test]
    fn the_new_accesses_are_the_old_shader_accesses() {
        use vk::AccessFlags as F;
        use vk::AccessFlags2 as A;
        assert_eq!(access(A::SHADER_SAMPLED_READ), F::SHADER_READ);
        assert_eq!(access(A::SHADER_STORAGE_READ), F::SHADER_READ);
        assert_eq!(access(A::SHADER_STORAGE_WRITE), F::SHADER_WRITE);
        assert_eq!(access(A::TRANSFER_WRITE | A::HOST_READ), F::TRANSFER_WRITE | F::HOST_READ);
        assert_eq!(access(A::NONE), F::empty());
        assert_eq!(
            access(A::from_raw(1 << 45)),
            F::MEMORY_READ | F::MEMORY_WRITE
        );
    }

    #[test]
    fn the_two_new_layouts_follow_the_image_they_are_for() {
        use vk::ImageAspectFlags as A;
        use vk::ImageLayout as L;
        assert_eq!(layout(L::ATTACHMENT_OPTIMAL, A::COLOR), L::COLOR_ATTACHMENT_OPTIMAL);
        assert_eq!(
            layout(L::ATTACHMENT_OPTIMAL, A::DEPTH | A::STENCIL),
            L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        );
        assert_eq!(layout(L::READ_ONLY_OPTIMAL, A::COLOR), L::SHADER_READ_ONLY_OPTIMAL);
        assert_eq!(
            layout(L::READ_ONLY_OPTIMAL, A::STENCIL),
            L::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        );
        assert_eq!(layout(L::GENERAL, A::COLOR), L::GENERAL);
    }

    #[test]
    fn a_dependency_becomes_one_call_per_pair_of_stage_masks() {
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            level_count: 1,
            layer_count: 1,
            ..Default::default()
        };
        let a = vk::MemoryBarrier2::default()
            .src_stage_mask(S::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(S::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ);
        let b = vk::MemoryBarrier2::default()
            .src_stage_mask(S::BLIT)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(S::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ);
        let c = vk::MemoryBarrier2::default()
            .src_stage_mask(S::FRAGMENT_SHADER)
            .dst_stage_mask(S::NONE);
        let image = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(S::NONE)
            .dst_stage_mask(S::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::ATTACHMENT_OPTIMAL)
            .subresource_range(range);
        let memory = [a, b, c];
        let images = [image];
        let dep = vk::DependencyInfo::default()
            .memory_barriers(&memory)
            .image_memory_barriers(&images);
        // SAFETY: the arrays are the slices above.
        let groups = unsafe { dependency(&dep, false) };
        // COPY and BLIT both are TRANSFER: the first two barriers share a call.
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0].memory.len(), 2);
        assert_eq!(groups[0].src, F::TRANSFER);
        assert_eq!(groups[0].memory[1].src_access_mask, vk::AccessFlags::TRANSFER_WRITE);
        assert_eq!(groups[0].memory[1].dst_access_mask, vk::AccessFlags::SHADER_READ);
        assert_eq!(groups[1].dst, F::BOTTOM_OF_PIPE);
        assert_eq!(groups[2].src, F::TOP_OF_PIPE);
        assert_eq!(groups[2].image[0].new_layout, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
    }

    #[test]
    fn a_submit_keeps_its_semaphore_values_and_old_stages() {
        let wait = [vk::SemaphoreSubmitInfo::default()
            .semaphore(vk::Semaphore::from_raw(7))
            .value(41)
            .stage_mask(S::COPY)];
        let signal = [vk::SemaphoreSubmitInfo::default()
            .semaphore(vk::Semaphore::from_raw(9))
            .value(42)
            .stage_mask(S::ALL_COMMANDS)];
        let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(vk::CommandBuffer::from_raw(3))];
        let submit = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait)
            .signal_semaphore_infos(&signal)
            .command_buffer_infos(&cbs);
        // SAFETY: the arrays are the slices above.
        let s = unsafe { Submits::new(&[submit], false) };
        let info = &s.infos()[0];
        assert_eq!(info.wait_semaphore_count, 1);
        assert_eq!(info.command_buffer_count, 1);
        // SAFETY: the pointers are the converted arrays, alive in `s`.
        unsafe {
            assert_eq!(*info.p_wait_dst_stage_mask, F::TRANSFER);
            let t = &*(info.p_next as *const vk::TimelineSemaphoreSubmitInfo);
            assert_eq!(*t.p_wait_semaphore_values, 41);
            assert_eq!(*t.p_signal_semaphore_values, 42);
        }
    }
}
