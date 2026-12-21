//! Compile a render pipeline of two functions of a metallib on a committed profile; print the refusal.
use metal2vulkan::device::{Device, DeviceDescription};
use metal2vulkan::library::{FunctionConstantValue, FunctionConstantValues, Library};
use metal2vulkan::metal::{PixelFormat, VertexFormat};
use metal2vulkan::pipeline::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
    VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
};
use metal2vulkan::Budget;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("read");
    let library = Library::parse(&bytes).expect("parse");
    let json = std::fs::read_to_string(format!(
        "{}/../../crates/metal2vulkan-validation/profiles/{}.json",
        env!("CARGO_MANIFEST_DIR"),
        a.get(4).map(String::as_str).unwrap_or("moltenvk-m3")
    ))
    .expect("profile");
    let device = Device::from_queries(DeviceDescription::from_khronos_json(&json, None).expect("desc")).expect("dev");
    let mut fc = FunctionConstantValues::defaults();
    for ent in std::env::var("FC").unwrap_or_default().split(',').filter(|e| !e.is_empty()) {
        let p: Vec<&str> = ent.split(':').collect();
        let bytes: Vec<u8> = (0..p[2].len() / 2).map(|i| u8::from_str_radix(&p[2][2 * i..2 * i + 2], 16).unwrap()).collect();
        fc = fc.with_index(p[0].parse().unwrap(), FunctionConstantValue::new(*metal2vulkan::metal::DataType::ALL.iter().find(|t| t.as_raw() == p[1].parse::<u32>().unwrap()).expect("type"), bytes));
    }
    let vs = FunctionDescriptor::new(library.function(&a[2]).expect("vs"));
    if std::env::var("LIST").is_ok() {
        for n in [&a[2], &a[3]] {
            let f = library.function(n).expect("f");
            for (name, c) in f.function_constants_dictionary().expect("dict") {
                println!("{n} {name} {:?}", c);
            }
        }
    }
    if let Ok(path) = std::env::var("DUMP") {
        std::fs::write(&path, library.function(&a[3]).expect("f").bitcode()).expect("w");
    }
    if std::env::var("REFL").is_ok() {
        let f = library.function(&a[2]).expect("f");
        if std::env::var("SCANR").is_ok() {
            for (name, c) in f.function_constants_dictionary().expect("dict") {
                let one = FunctionConstantValues::defaults().with_index(c.index(), FunctionConstantValue::new(c.data_type(), vec![1u8, 0, 0, 0][..if c.data_type() == metal2vulkan::metal::DataType::Bool { 1 } else { 4 }].to_vec()));
                if f.specialized_reflection(&one, &Budget::standard()).is_ok() {
                    println!("alone ok: {name} {}", c.index());
                }
            }
            return;
        }
        if let Ok(v) = std::env::var("ALLB") {
            for (_, c) in f.function_constants_dictionary().expect("dict") {
                if c.data_type() == metal2vulkan::metal::DataType::Bool {
                    fc = fc.with_index(c.index(), FunctionConstantValue::new(metal2vulkan::metal::DataType::Bool, vec![(v == "1") as u8]));
                } else {
                    fc = fc.with_index(c.index(), FunctionConstantValue::new(c.data_type(), vec![0u8; 4]));
                }
            }
        }
        match f.specialized_reflection(&fc, &Budget::standard()) {
            Ok(Some(r)) => println!("REFL OK {} bindings", format!("{r:?}").len()),
            Ok(None) => println!("REFL none"),
            Err(e) => println!("REFL ERR {e}"),
        }
        return;
    }
    let mut fs = FunctionDescriptor::new(library.function(&a[3]).expect("fs"));
    fs.constants = fc;
    let mut d = RenderPipelineDescriptor::new(StageSource::Function(vs));
    let mut vd = VertexDescriptor::new();
    vd.layouts.insert(0, VertexBufferLayoutDescriptor::new(Some(256)));
    let n: u32 = std::env::var("NATTR").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    for i in 0..n {
        vd.attributes.insert(i, VertexAttributeDescriptor::new(VertexFormat::Float4, i * 16, 0));
    }
    d.vertex_descriptor = Some(vd);
    d.fragment = Some(StageSource::Function(fs));
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float));
    d.depth_format = Some(PixelFormat::Depth32Float);
    if std::env::var("SCAN").is_ok() {
        let base = d.fragment.clone();
        let fsn = &a[3];
        let f0 = library.function(fsn).expect("f");
        for (name, c) in f0.function_constants_dictionary().expect("dict") {
            if c.data_type() != metal2vulkan::metal::DataType::Bool { continue; }
            let mut d2 = d.clone();
            d2.fragment = base.clone();
            if let Some(StageSource::Function(f)) = d2.fragment.as_mut() {
                f.constants = f.constants.clone().with_index(c.index(), FunctionConstantValue::new(metal2vulkan::metal::DataType::Bool, vec![1u8]));
            }
            if let Err(e) = device.compile_render_pipeline(&d2, &Budget::standard()) {
                println!("{name} {}: {}", c.index(), format!("{e}").chars().take(160).collect::<String>());
            }
        }
        return;
    }
    if let Ok(list) = std::env::var("BRUTE") {
        let ids: Vec<u32> = list.split(',').map(|x| x.parse().unwrap()).collect();
        for mask in 0..(1u32 << ids.len()) {
            let mut c2 = d.fragment.clone();
            if let Some(StageSource::Function(f)) = c2.as_mut() {
                for (i, id) in ids.iter().enumerate() {
                    let v = ((mask >> i) & 1) as u8;
                    f.constants = f.constants.clone().with_index(*id, FunctionConstantValue::new(metal2vulkan::metal::DataType::Bool, vec![v]));
                }
            }
            let mut d2 = d.clone();
            d2.fragment = c2;
            let r = device.compile_render_pipeline(&d2, &Budget::standard());
            println!("mask {mask:b}: {}", match r { Ok(_) => "OK".to_string(), Err(e) => format!("{e}") });
        }
        return;
    }
    match device.compile_render_pipeline(&d, &Budget::standard()) {
        Ok(p) => println!("OK {} stages", p.stages.len()),
        Err(e) => println!("ERR {e}"),
    }
}
