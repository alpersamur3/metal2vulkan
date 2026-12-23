//! A fragment function's explicit imageblock, held in color words (`air::canon::fragment_imageblock`):
//! the hand-written fixture `fragment_imageblock.ll` on every committed profile, the attachments
//! its pipelines take, and, where `METAL2VULKAN_CORERE_METALLIB` names CoreRE's metallib (not part
//! of the tree), the window breakthrough's own functions.

use crate::air::abi::{OutputRole, ParamRole};
use crate::device::Device;
use crate::error::{Error, ImageblockCause};
use crate::library::{FunctionConstantValue, Library};
use crate::metal::{ColorWriteMask, DataType, PixelFormat, VertexFormat};
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
    VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
};
use crate::pipeline::fragment_imageblock_attachments;
use crate::pipeline::testing::compile;
use crate::spirv::testing::committed_profiles;
use metal2vulkan_devtools::{fixtures_dir, llvm_assemble, llvm_assemble_text, AssembleError};

const FIXTURE: &str = include_str!("fragment_imageblock.ll");
const ENTRIES: [&str; 3] = ["clear_stack", "add_breaker", "store_stack"];

fn assembled(r: Result<Vec<u8>, AssembleError>) -> Option<Vec<u8>> {
    match r {
        Ok(bitcode) => Some(bitcode),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(error) => panic!("{error:?}"),
    }
}

/// Each function of the fixture becomes SPIR-V that validates, on every profile that takes its
/// types; the desktop and Lavapipe profiles all do.
#[test]
fn the_imageblock_functions_translate_and_validate() {
    let Some(bc) = assembled(llvm_assemble_text(FIXTURE)) else {
        return;
    };
    let mut ran = Vec::new();
    for (stem, p) in committed_profiles().expect("profiles") {
        for entry in ENTRIES {
            match compile(&bc, entry, &p) {
                Ok(artifact) => {
                    let linked = crate::pipeline::link::link(
                        &[&artifact],
                        &crate::pipeline::link::LinkInputs::standalone(),
                        &p,
                    )
                    .unwrap_or_else(|e| panic!("{stem} {entry}: link: {e}"));
                    let words = crate::pipeline::relocate::relocate(&artifact, &linked.table)
                        .expect("relocate");
                    crate::spirv::testing::check_words_valid(&words, &artifact.requirements, &p)
                        .unwrap_or_else(|e| panic!("{stem} {entry}: {e}"));
                    ran.push(format!("{stem} {entry}"));
                }
                Err(Error::Unsupported(u)) if !matches!(stem.as_str(), "lavapipe") => {
                    println!("{stem} {entry}: {u}");
                }
                Err(e) => panic!("{stem} {entry}: {e}"),
            }
        }
    }
    println!("validated: {}", ran.join(", "));
    assert!(ran.len() >= ENTRIES.len(), "{ran:?}");
}

/// The owned fixtures whose fragment imageblock is the whole struct (no master layout) translate
/// and validate on every committed profile, as the expectation table states them.
#[test]
fn the_owned_fragment_imageblock_fixtures_translate_and_validate() {
    let fixtures: [(&str, &[&str]); 2] = [
        (
            "ibs_sample_imageblocks.ll",
            &[
                "ibs_write",
                "ibs_write_early",
                "ibs_add",
                "ibs_add_discard",
                "ibs_write_masked",
                "ibs_read",
            ],
        ),
        ("rfs_imageblock_cover.ll", &["cover_masked"]),
    ];
    for (fixture, entries) in fixtures {
        let path = metal2vulkan_devtools::engine_dir().join(fixture);
        let Some(bc) = assembled(llvm_assemble(&path)) else {
            return;
        };
        for (stem, p) in committed_profiles().expect("profiles") {
            for entry in entries {
                let artifact =
                    compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem} {entry}: {e}"));
                let linked = crate::pipeline::link::link(
                    &[&artifact],
                    &crate::pipeline::link::LinkInputs::standalone(),
                    &p,
                )
                .unwrap_or_else(|e| panic!("{stem} {entry}: link: {e}"));
                let words = crate::pipeline::relocate::relocate(&artifact, &linked.table)
                    .expect("relocate");
                crate::spirv::testing::check_words_valid(&words, &artifact.requirements, &p)
                    .unwrap_or_else(|e| panic!("{stem} {entry}: {e}"));
            }
        }
    }
}

fn function(library: &Library, name: &str) -> FunctionDescriptor {
    FunctionDescriptor::new(library.function(name).unwrap_or_else(|e| panic!("{name}: {e}")))
}

/// The word attachments a pipeline takes: written where the function returns the imageblock,
/// masked off where it only reads it, the same with four samples, refused beside another format
/// there.
#[test]
fn a_pipeline_of_an_imageblock_takes_the_word_attachments() {
    let (Some(bc), Some(examples)) = (
        assembled(llvm_assemble_text(FIXTURE)),
        assembled(llvm_assemble(
            &fixtures_dir().join("examples/runtime_examples.ll"),
        )),
    ) else {
        return;
    };
    let library = Library::from_air(&bc).expect("the library");
    let examples = Library::from_air(&examples).expect("the examples");
    let descriptor = |fragment: &str| {
        let mut d = RenderPipelineDescriptor::new(StageSource::Function(function(
            &examples,
            "colored_vertex",
        )));
        d.fragment = Some(StageSource::Function(function(&library, fragment)));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::R16Float));
        d
    };
    for (entry, mask) in [
        ("clear_stack", ColorWriteMask::ALL),
        ("add_breaker", ColorWriteMask::ALL),
        ("store_stack", ColorWriteMask::NONE),
    ] {
        let mut d = descriptor(entry);
        let colors = fragment_imageblock_attachments(&d)
            .unwrap_or_else(|e| panic!("{entry}: {e}"))
            .unwrap_or_else(|| panic!("{entry}: no words"));
        for at in [6, 7] {
            let words = colors[at].as_ref().expect("the words");
            assert_eq!(words.pixel_format, PixelFormat::RGBA32Uint, "{entry}");
            assert_eq!(words.write_mask, mask, "{entry}");
        }
        assert!(colors[1..6].iter().all(Option::is_none), "{entry}");
        d.color_attachments = colors;
        assert!(
            fragment_imageblock_attachments(&d).expect("again").is_none(),
            "{entry}: added twice"
        );
    }
    let refused = |d: &RenderPipelineDescriptor| {
        let text = fragment_imageblock_attachments(d)
            .expect_err("refused")
            .to_string();
        let cause = format!("{:?}", ImageblockCause::FragmentData);
        assert!(text.contains("Imageblocks"), "{text} ({cause})");
    };
    let mut d = descriptor("add_breaker");
    d.raster_sample_count = 4;
    let colors = fragment_imageblock_attachments(&d).expect("four samples");
    assert!(colors.is_some_and(|c| c[6].is_some() && c[7].is_some()));
    let mut d = descriptor("add_breaker");
    d.color_attachments[7] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    refused(&d);
}

/// Where the imageblock became color words, the specialized entry names no imageblock output and
/// reads the words as color inputs.
#[test]
fn the_specialized_entry_holds_the_words() {
    let Some(bc) = assembled(llvm_assemble_text(FIXTURE)) else {
        return;
    };
    let mut m = crate::budget::Meter::new(&crate::budget::Budget::standard());
    for entry in ENTRIES {
        let decoded = crate::air::decode(&bc, &mut m).expect("decode");
        let req = crate::air::SpecRequest {
            entry: entry.to_owned(),
            ..Default::default()
        };
        let spec = crate::air::specialize_linked(decoded, &req, &[], &mut m).expect("specialize");
        let inputs = (spec.ep.params.iter())
            .filter(|p| matches!(p.role, ParamRole::ColorInput { .. }) && !p.unused)
            .count();
        let outputs = (spec.ep.outputs.iter())
            .filter(|o| matches!(o.role, OutputRole::RenderTarget { .. }))
            .count();
        assert!(
            (spec.ep.outputs.iter()).all(|o| !matches!(o.role, OutputRole::ImageblockData(_))),
            "{entry}"
        );
        let want = match entry {
            "clear_stack" => (0, 3),
            "add_breaker" => (2, 3),
            _ => (2, 0),
        };
        assert_eq!((inputs, outputs), want, "{entry}");
    }
}

/// The description of the Galaxy S25's Turnip (Adreno 830, Mesa 26.2.6), from its `vulkaninfo`.
fn turnip_a830() -> Device {
    let text = include_str!("turnip_a830.json");
    let description = crate::device::DeviceDescription::from_khronos_json(text, None);
    Device::from_queries(description.expect("profile parses")).expect("device derives")
}

/// CoreRE's window breakthrough, each pipeline it makes of its imageblock functions and its
/// scene's resolve passes, under every value of the function constants they read
/// (`EnableClipping` 35, `EnableRuntimeFunctionConstants` 89,
/// `EnableBreakthroughMaskGeneration` 165, `EnableBlendingMaskGeneration` 166).
#[test]
fn corere_breakthrough_pipelines_compile() {
    let Ok(path) = std::env::var("METAL2VULKAN_CORERE_METALLIB") else {
        eprintln!("SKIPPED: METAL2VULKAN_CORERE_METALLIB unset");
        return;
    };
    let library = Library::parse(&std::fs::read(path).expect("the metallib")).expect("library");
    let device = turnip_a830();
    let mesh = "vsBreakthroughMeshDraw";
    let full = "vsBreakthroughSceneResolveSDFPass";
    // The pipeline's vertex and fragment functions and its color 0 format without and with the
    // blending mask.
    let pipelines = [
        (full, "fsBreakthroughMeshClearImageBlock", PixelFormat::R16Float),
        (mesh, "fsBreakthroughMeshDrawBreakersProgrammableBlending", PixelFormat::R16Float),
        (mesh, "fsBreakthroughMeshDrawBreakeesProgrammableBlending", PixelFormat::R16Float),
        (full, "fsBreakthroughMeshStoreBreakers", PixelFormat::R16Float),
        (full, "fsBreakthroughSceneResolveSDFPassHorizontal", PixelFormat::R16Float),
        (full, "fsBreakthroughSceneResolveSDFPassVertical", PixelFormat::R16Float),
        (full, "fsBreakthroughSceneResolveSDFPassRefinement", PixelFormat::R16Float),
    ];
    let mut made = 0;
    let mut failed = Vec::new();
    for (vertex, fragment, format) in pipelines {
        for (bits, samples) in (0..16u32).flat_map(|bits| [(bits, 1), (bits, 4)]) {
            let constant = |fd: &mut FunctionDescriptor| {
                for (at, index) in [35, 89, 165, 166].into_iter().enumerate() {
                    let on = u8::from(bits & 1 << at != 0);
                    (fd.constants.by_index).insert(
                        index,
                        FunctionConstantValue::new(DataType::Bool, vec![on]),
                    );
                }
                fd.specialized = true;
            };
            let mut vs = function(&library, vertex);
            constant(&mut vs);
            let mut fs = function(&library, fragment);
            constant(&mut fs);
            let mut d = RenderPipelineDescriptor::new(StageSource::Function(vs));
            d.fragment = Some(StageSource::Function(fs));
            d.raster_sample_count = samples;
            // The blending mask is color 0 (`breakerPrepassDepth`).
            if bits & 8 != 0 {
                d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(format));
            }
            if vertex == mesh {
                let mut v = VertexDescriptor::new();
                for at in 0..2 {
                    v.attributes.insert(
                        at,
                        VertexAttributeDescriptor::new(VertexFormat::Float3, 16 * at, 30),
                    );
                }
                v.layouts
                    .insert(30, VertexBufferLayoutDescriptor::new(Some(32)));
                d.vertex_descriptor = Some(v);
            }
            let result = fragment_imageblock_attachments(&d).and_then(|colors| {
                if let Some(colors) = colors {
                    d.color_attachments = colors;
                } else {
                    assert!(fragment.contains("SDF"), "{fragment}: no words");
                }
                device.compile_render_pipeline(&d, &crate::budget::Budget::standard())
            });
            match result {
                Ok(_) => made += 1,
                Err(e) => failed.push(format!("{fragment} fc {bits:04b} s{samples}: {e}")),
            }
        }
    }
    println!("{made} pipelines made, {} failed", failed.len());
    assert!(failed.is_empty(), "{failed:#?}");
}
