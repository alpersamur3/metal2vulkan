//! A Vulkan 1.3 adapter for drivers that expose only Vulkan 1.1 or 1.2 (experimental).
//!
//! It stands in front of a driver's `vkGetInstanceProcAddr` and shows the consumer a Vulkan 1.3
//! device, built from what the driver has:
//!
//! * the facilities Vulkan 1.3 promoted (synchronization 2, dynamic rendering, extended dynamic
//!   state 1 and 2, maintenance 4, copy commands 2, and the Vulkan 1.2 commands before them) come
//!   through the extensions they were promoted from, whose entry points the adapter returns under
//!   the core names;
//! * where there is no extension, the adapter builds the facility from older commands, the way
//!   the specification defines it: synchronization 2 on the synchronization of Vulkan 1.0
//!   (`sync`), dynamic rendering on render pass objects (`render`), maintenance 4's size queries
//!   on a throwaway buffer or image, copy commands 2 on the old copies;
//! * the Vulkan 1.2 and 1.3 feature and property structures are synthesized from the extension
//!   structures of the driver that lacks them (`feat`);
//! * the SPIR-V the translator writes (version 1.5) is rewritten at `vkCreateShaderModule` for what
//!   the device takes (`spirv`): lowered to 1.4 on a Vulkan 1.1 device with `VK_KHR_spirv_1_4`,
//!   with the extensions SPIR-V 1.5 made core named again; `OpTerminateInvocation` becomes
//!   `OpKill` and the initializers of workgroup variables become stores from the entry point where
//!   the driver lacks `shaderTerminateInvocation` and `shaderZeroInitializeWorkgroupMemory`, which
//!   the adapter reports either way (`shader`);
//! * `VK_ARM_rasterization_order_attachment_access` is listed and enabled as
//!   `VK_EXT_rasterization_order_attachment_access`, which it was promoted to under the same
//!   structure types and flag bits.
//!
//! * extended dynamic state 1 and 2 without their extensions is emulated by pipelines made at the
//!   draw (`eds`): a pipeline that names such a state is kept as a description, and the driver's
//!   pipeline is made for the values the command buffer holds at the first draw that uses them.
//!
//! Where nothing builds a facility, the adapter does not present Vulkan 1.3, and says why
//! ([`Plan::refusal`]).
//!
//! The adapter reads no vendor, device or driver identifier: every decision is a function of the
//! version, the extension list and the features the driver reports ([`plan::decide`]).
//!
//! It is written from the Vulkan specification alone.
//!
//! # Limits
//!
//! * It edits the `pNext` chains of `vkCreateDevice`, `vkGetPhysicalDevice*2` and
//!   `vkCreateGraphicsPipelines` in place for the length of the call and restores them (`chain`):
//!   a consumer must not share one chain between threads calling at once.
//! * One process holds at most [`SLOTS`] adapters.
//! * A pipeline that names an emulated dynamic state is made at the draw, not at its creation; its
//!   pipeline cache is the adapter's own (see `eds` for the limits).
//! * Rendering passes it cannot carry out (suspend and resume, secondary command buffers, depth
//!   and stencil of different views or layouts) fail the command buffer at `vkEndCommandBuffer`
//!   with `VK_ERROR_FEATURE_NOT_PRESENT`.
//! * SPIR-V is rewritten only where it arrives through `vkCreateShaderModule`: a module in the
//!   `pNext` of a pipeline stage (no module object) and shader objects are handed to the driver as
//!   they are. A module the rewriter cannot handle (newer than SPIR-V 1.6) is too, with a message
//!   on standard error. A workgroup variable's initializer is stored by one invocation, so a
//!   large workgroup array costs a serial store per workgroup.
//! * It has not run on a Mali; see the notes of the branch.

mod chain;
mod eds;
mod feat;
mod layer;
mod layouts;
pub mod plan;
mod render;
mod shader;
pub mod spirv;
pub mod sync;

pub use eds::Stats as EdsStats;
pub use layer::{install, Adapter, Error, Mask, Vouch, SLOTS};
pub use plan::{decide, DeviceView, Plan, RasterOrder, Route};
