//! Regression for large constants in identity vertex and fragment shaders.

use metal2vulkan::cache::PipelineArtifact;
use metal2vulkan::device::{Device, DeviceDescription};
use metal2vulkan::library::Library;
use metal2vulkan::metal::PixelFormat;
use metal2vulkan::pipeline::{
    ColorAttachmentDescriptor, FunctionDescriptor, PushField, RenderPipeline,
    RenderPipelineDescriptor, Stage, StageSource,
};
use metal2vulkan::Budget;
use metal2vulkan_devtools::spirv::{spirv_val, L3Failure};
use metal2vulkan_devtools::{llvm_assemble, AssembleError};

/// The Flocon-sized tables live in two independently bounded, descriptor-free GPU buffers.
#[test]
fn identity_render_keeps_flocon_sized_constant_blobs_out_of_private_memory() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/air_input/flocon_sized_constants.ll");
    let bc = match llvm_assemble(&path) {
        Ok(bytes) => bytes,
        Err(AssembleError::Missing(why)) => {
            assert!(
                std::env::var_os("ONEIOS_REQUIRE_RENDER_TEST_TOOLS").is_none(),
                "llvm-as is required for oneios-tool metal-rt test: {why}"
            );
            eprintln!("SKIPPED llvm-as: {why}");
            return;
        }
        Err(err) => panic!("could not assemble shader fixture: {err:?}"),
    };
    let lib = Library::from_air(&bc).expect("library");
    let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
        lib.function("blob_vertex").expect("vertex"),
    )));
    d.fragment = Some(StageSource::Function(FunctionDescriptor::new(
        lib.function("blob_fragment").expect("fragment"),
    )));
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    let dev = Device::from_queries(
        DeviceDescription::from_khronos_json(
            include_str!("../../metal2vulkan-validation/profiles/runtime-floor.json"),
            None,
        )
        .expect("Vulkan profile"),
    )
    .expect("device");
    let pipe = dev
        .compile_render_pipeline(&d, &Budget::standard())
        .expect("render pipeline");
    for (at, stage, bytes, last) in [
        (0, Stage::Vertex, 196608, [1, 2, 3, 4]),
        (1, Stage::Fragment, 196612, [5, 6, 7, 8]),
    ] {
        let s = &pipe.stages[at];
        let blob = s
            .constant_blob
            .as_deref()
            .expect("pipeline-owned constant bytes");
        assert_eq!(blob.len(), bytes);
        assert!(blob[..bytes - 4].iter().all(|&byte| byte == 0));
        assert_eq!(&blob[bytes - 4..], &last);
        assert!(pipe.interface.push.iter().any(|p| {
            p.stage == stage
                && p.fields
                    .iter()
                    .any(|f| f.field == PushField::RenderConstantAddress(bytes as u32))
        }));
        // A per-invocation initialized table would expand this module by about 49,152 IDs.
        assert!(s.spirv.len() < 4096, "the blob leaked into the shader");
        match spirv_val(&s.spirv, "vulkan1.3", &[]) {
            Ok(()) => {}
            Err(L3Failure::Tooling(why)) => {
                assert!(
                    std::env::var_os("ONEIOS_REQUIRE_RENDER_TEST_TOOLS").is_none(),
                    "spirv-val is required for oneios-tool metal-rt test: {why}"
                );
                eprintln!("SKIPPED spirv-val: {why}");
            }
            Err(err) => panic!("invalid render constant SPIR-V: {err:?}"),
        }
    }
    assert_eq!(
        RenderPipeline::from_bytes(&pipe.to_bytes(), &dev).expect("decode"),
        pipe
    );
}
