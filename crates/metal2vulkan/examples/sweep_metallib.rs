//! Sweep every function of a metallib through the translator on one device profile and report, per
//! function, whether it compiled, linked alone, and passed `spirv-val`; or the refusal's exact text.
//!
//! ```sh
//! cargo run --release --example sweep_metallib -- LIB.metallib PROFILE.json [PROFILE_NAME]
//! ```
//!
//! A line per function: `name<TAB>stage<TAB>ok <words> | needs-input <what> | refused <message> | invalid <spirv-val text>`.
//! Needs `spirv-val` on PATH (the profile's own target environments and relaxations are used).
//! Every function compiles under the default lowering inputs; a function that needs a descriptor
//! (vertex or stage-input) answers `needs-input`.

use std::io::Write;
use std::process::{Command, Stdio};

use metal2vulkan::device::{Device, DeviceDescription};
use metal2vulkan::error::Error;
use metal2vulkan::library::{FunctionStage, Library};
use metal2vulkan::pipeline::{FunctionDescriptor, LoweringInputs};
use metal2vulkan::Budget;

fn spirv_val(words: &[u32], env: &str, relax: &[&str]) -> Result<(), String> {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut c = Command::new("spirv-val");
    c.args(["--target-env", env]).args(relax).arg("-");
    c.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = c.spawn().map_err(|e| format!("spirv-val: {e}"))?;
    let mut stdin = child.stdin.take().unwrap();
    let w = std::thread::spawn(move || {
        let _ = stdin.write_all(&bytes);
    });
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    let _ = w.join();
    if out.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().replace('\n', " / "))
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let lib = Library::from_metallib(&std::fs::read(&a[1])?)?;
    let json = std::fs::read_to_string(&a[2])?;
    let desc = DeviceDescription::from_khronos_json(&json, a.get(3).map(String::as_str))?;
    let device = Device::from_queries(desc)?;
    let plan = device.profile().spirv_validation();
    let budget = Budget::standard();
    let names: Vec<(String, FunctionStage)> =
        lib.functions().map(|i| (i.name.to_string(), i.stage)).collect();
    let (mut ok, mut needs, mut refused, mut invalid) = (0, 0, 0, 0);
    for (name, stage) in &names {
        let f = FunctionDescriptor::new(lib.function(name)?);
        let r = device
            .compile_function(&f, &LoweringInputs::new(), &budget)
            .and_then(|c| device.profile().link_standalone(&c));
        let line = match r {
            Ok(m) => {
                let mut bad = None;
                for env in &plan.target_envs {
                    if let Err(e) = spirv_val(&m.words, env, &plan.relaxations) {
                        bad = Some(format!("spirv-val {env}: {e}"));
                        break;
                    }
                }
                match bad {
                    None => {
                        ok += 1;
                        format!("ok {} words", m.words.len())
                    }
                    Some(b) => {
                        invalid += 1;
                        format!("invalid {b}")
                    }
                }
            }
            Err(Error::NeedsInput(i)) => {
                needs += 1;
                format!("needs-input {i:?}")
            }
            Err(e) => {
                refused += 1;
                format!("refused {e}")
            }
        };
        println!("{name}\t{stage:?}\t{}", line.replace('\n', " / "));
    }
    eprintln!("total {} ok {ok} needs-input {needs} refused {refused} invalid {invalid}", names.len());
    Ok(())
}
