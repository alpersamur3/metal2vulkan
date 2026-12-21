//! Every function of a metallib: its reflection, or the refusal's full text (grouped by text).
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use metal2vulkan::library::Library;
use metal2vulkan::Budget;

fn main() {
    let path = std::env::args().nth(1).expect("metallib");
    let bytes = std::fs::read(&path).expect("read");
    let library = Library::parse(&bytes).expect("parse");
    let names: Vec<String> = library.functions().map(|f| f.name.to_string()).collect();
    let mut ok = 0;
    let mut none = 0;
    let mut refused: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for name in &names {
        let function = match library.function(name) {
            Ok(f) => f,
            Err(e) => {
                refused.entry(format!("function: {e}")).or_default().push(name.clone());
                continue;
            }
        };
        let budget = Budget::with_deadline(Instant::now().checked_add(Duration::from_secs(20)));
        match function.reflection(&budget) {
            Ok(Some(_)) => ok += 1,
            Ok(None) => none += 1,
            Err(e) => refused.entry(format!("{e}")).or_default().push(name.clone()),
        }
    }
    println!("{path}: {} functions, {ok} reflected, {none} without data, {} refusal texts", names.len(), refused.len());
    for (text, list) in &refused {
        println!("n{} {}\n    e.g. {}", list.len(), text, list.iter().take(4).cloned().collect::<Vec<_>>().join(", "));
    }
}
