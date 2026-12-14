//! Specialize every function of a metallib the way a client does: with function constants set.
//!
//! ```sh
//! cargo run --release --example specialize_scan -- LIB.metallib PROFILE.json [PROFILE_NAME]
//! ```
//!
//! `sweep_metallib` compiles each function with every constant undefined. A client (Core Animation's
//! `fixed_frag_*` shaders, Core Image, RenderBox) calls `newFunctionWithName:constantValues:error:` with a value
//! for each constant, of the constant's declared `MTLDataType` and exactly the packed bytes of that type. This
//! tool does that, offline, for each function that declares constants, in three variants:
//!
//! - `zero`:    every declared constant set to zero (false for a bool);
//! - `one`:     every declared constant set to one in each lane (true for a bool);
//! - `generic`: `fc_generic` (or the first Bool constant) true, the rest zero.
//!
//! Each is compiled and linked alone, and every module is `spirv-val`'d with the profile's environments. A line per
//! (function, variant): `name<TAB>stage<TAB>variant<TAB>ok <words> | needs-input <what> | refused <message> | invalid <text>`;
//! the last line on stderr counts them. A function that declares no constant is made with no values (`none`), as
//! `newFunctionWithName:constantValues:error:` with an empty set does.

use std::io::Write;
use std::process::{Command, Stdio};

use metal2vulkan::device::{Device, DeviceDescription};
use metal2vulkan::error::Error;
use metal2vulkan::library::{FunctionConstantValue, FunctionConstantValues, FunctionStage, Library};
use metal2vulkan::metal::DataType;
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

/// (lane bytes, lane count) of a function constant's `MTLDataType`, the packed layout (a 3-lane vector is three lanes).
fn lanes(raw: u32) -> Option<(usize, usize)> {
    let (first, lane) = match raw {
        3..=6 => (3, 4),
        16..=19 => (16, 2),
        29..=32 => (29, 4),
        33..=36 => (33, 4),
        37..=40 => (37, 2),
        41..=44 => (41, 2),
        45..=48 => (45, 1),
        49..=52 => (49, 1),
        53..=56 => (53, 1),
        81..=84 => (81, 8),
        85..=88 => (85, 8),
        _ => return None,
    };
    Some((lane, (raw - first + 1) as usize))
}

/// The packed bytes of type `ty` with `v` (0 or 1) in each lane; `None` for a type no constant takes. Float lanes get the integer pattern,
/// which is a denormal or a tiny value: the scan is about acceptance, not about numbers.
fn value(ty: DataType, v: u8) -> Option<FunctionConstantValue> {
    let (width, n) = lanes(ty.as_raw() as u32)?;
    let mut bytes = vec![0u8; width * n];
    for lane in 0..n {
        bytes[lane * width] = v;
    }
    Some(FunctionConstantValue::new(ty, bytes))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let lib = Library::from_metallib(&std::fs::read(&a[1])?)?;
    let json = std::fs::read_to_string(&a[2])?;
    let desc = DeviceDescription::from_khronos_json(&json, a.get(3).map(String::as_str))?;
    let device = Device::from_queries(desc)?;
    let plan = device.profile().spirv_validation();
    let budget = Budget::standard();
    let mut jobs = Vec::new();
    for info in lib.functions() {
        jobs.push((info.name.to_string(), info.stage, info.constants.to_vec()));
    }
    let (mut ok, mut needs, mut refused, mut invalid, mut total) = (0, 0, 0, 0, 0);
    for (name, stage, constants) in &jobs {
        let variants: &[&str] = if constants.is_empty() { &["none"] } else { &["zero", "one", "generic"] };
        for &variant in variants {
            total += 1;
            let mut values = FunctionConstantValues::defaults();
            let mut untyped = None;
            let mut first_bool = true;
            for c in constants {
                let Some(ty) = c.ty else {
                    untyped = Some(format!("constant {} has no known type", c.name));
                    break;
                };
                let bool_like = matches!(ty, DataType::Bool);
                let v = match variant {
                    "zero" => 0,
                    "one" => 1,
                    _ => {
                        let on = bool_like && (c.name == "fc_generic" || (first_bool && !constants.iter().any(|k| k.name == "fc_generic")));
                        if bool_like {
                            first_bool = false;
                        }
                        u8::from(on)
                    }
                };
                let Some(val) = value(ty, v) else {
                    untyped = Some(format!("constant {} of type {} has no packed size", c.name, ty.as_raw()));
                    break;
                };
                values = match c.index {
                    Some(i) => values.with_index(i, val),
                    None => values.with_name(c.name.clone(), val),
                };
            }
            let line = if let Some(why) = untyped {
                refused += 1;
                format!("refused scan: {why}")
            } else {
                let mut f = FunctionDescriptor::new(lib.function(name)?).with_specialized(true);
                f.constants = values;
                match device
                    .compile_function(&f, &LoweringInputs::new(), &budget)
                    .and_then(|c| device.profile().link_standalone(&c))
                {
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
                }
            };
            let stage: FunctionStage = *stage;
            println!("{name}\t{stage:?}\t{variant}\t{}", line.replace('\n', " / "));
        }
    }
    eprintln!(
        "functions {} ({} specializations) ok {ok} needs-input {needs} refused {refused} invalid {invalid}",
        jobs.len(),
        total
    );
    Ok(())
}
