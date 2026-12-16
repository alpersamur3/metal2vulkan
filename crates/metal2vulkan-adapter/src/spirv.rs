//! Rewrites a SPIR-V module for a device that is older than the module needs: pure functions over
//! the module's words, written from the SPIR-V and Vulkan specifications.
//!
//! The translator writes SPIR-V 1.5 and relies on three things an older device lacks. Each is
//! rewritten here, in one pass, from what the device has ([`Target`]):
//!
//! * **The version.** Vulkan 1.1 takes at most SPIR-V 1.3, or 1.4 with `VK_KHR_spirv_1_4`; Vulkan
//!   1.2 takes at most 1.5. A module newer than the device takes is rewritten at the device's
//!   version. SPIR-V 1.5 made five extensions core, and a 1.4 module has to say it uses them:
//!   `SPV_KHR_8bit_storage`, `SPV_EXT_descriptor_indexing`, `SPV_KHR_physical_storage_buffer`,
//!   `SPV_KHR_vulkan_memory_model` and `SPV_EXT_shader_viewport_index_layer`. The last one also
//!   had its capabilities split in 1.5: `ShaderLayer` and `ShaderViewportIndex` are 1.5's, and
//!   `ShaderViewportIndexLayerEXT` is the extension's, which takes both (and is kept in 1.5).
//!   SPIR-V 1.6 made `SPV_EXT_demote_to_helper_invocation`, `SPV_KHR_integer_dot_product` and
//!   `SPV_KHR_terminate_invocation` core; a 1.6 module lowered to 1.5 or 1.4 names them as well.
//!   No other instruction, decoration, storage class or execution mode of 1.5 is missing from 1.4
//!   (the decorations `NonUniform`, `RestrictPointer`, `AliasedPointer`, `NonPrivatePointer`, the
//!   storage class `PhysicalStorageBuffer`, the addressing model `PhysicalStorageBuffer64` and the
//!   memory model `Vulkan` all come with their extension's capability).
//! * **`shaderTerminateInvocation`.** Without it, `OpTerminateInvocation` becomes `OpKill` (both
//!   are operand-less block terminators that end the fragment invocation) and
//!   `SPV_KHR_terminate_invocation` is not declared. The extension has no capability of its own.
//! * **`shaderZeroInitializeWorkgroupMemory`.** Without it, an `OpVariable` in the `Workgroup`
//!   storage class may not have an initializer. The initializer is dropped; the entry point of
//!   every function that can reach the variable stores it in its first block, from the invocation
//!   whose `LocalInvocationIndex` is 0, and then all invocations meet at a workgroup barrier.
//!
//! Anything the module needs beyond that (a SPIR-V version older than 1.4 as the target, a module
//! newer than 1.6) is refused, and the caller hands the original to the driver.

use std::collections::{BTreeSet, HashMap, HashSet};

/// SPIR-V 1.3, as the packed version word of a module's header.
pub const V1_3: u32 = 0x0001_0300;
/// SPIR-V 1.4.
pub const V1_4: u32 = 0x0001_0400;
/// SPIR-V 1.5.
pub const V1_5: u32 = 0x0001_0500;
/// SPIR-V 1.6.
pub const V1_6: u32 = 0x0001_0600;

const MAGIC: u32 = 0x0723_0203;

/// What the device takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target {
    /// The highest SPIR-V version the device takes, as a header word (`0x0001_0400` for 1.4).
    pub version: u32,
    /// The device has `shaderTerminateInvocation` enabled: `OpTerminateInvocation` is left alone.
    pub terminate_invocation: bool,
    /// The device has `shaderZeroInitializeWorkgroupMemory` enabled: initializers of `Workgroup`
    /// variables are left alone.
    pub zero_initialize_workgroup_memory: bool,
}

impl Target {
    /// A device that takes everything (nothing is rewritten).
    pub const ALL: Target = Target {
        version: V1_6,
        terminate_invocation: true,
        zero_initialize_workgroup_memory: true,
    };
}

/// Why a module was not rewritten.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The words are not a SPIR-V module.
    Malformed(&'static str),
    /// The module needs something this rewriter does not do.
    Unsupported(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Malformed(why) => write!(f, "malformed SPIR-V: {why}"),
            Error::Unsupported(why) => write!(f, "cannot rewrite the SPIR-V module: {why}"),
        }
    }
}

impl std::error::Error for Error {}

/// Opcodes.
mod op {
    pub const SOURCE_CONTINUED: u32 = 2;
    pub const SOURCE: u32 = 3;
    pub const SOURCE_EXTENSION: u32 = 4;
    pub const NAME: u32 = 5;
    pub const MEMBER_NAME: u32 = 6;
    pub const STRING: u32 = 7;
    pub const LINE: u32 = 8;
    pub const EXTENSION: u32 = 10;
    pub const EXT_INST_IMPORT: u32 = 11;
    pub const MEMORY_MODEL: u32 = 14;
    pub const ENTRY_POINT: u32 = 15;
    pub const EXECUTION_MODE: u32 = 16;
    pub const CAPABILITY: u32 = 17;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_POINTER: u32 = 32;
    pub const CONSTANT: u32 = 43;
    pub const FUNCTION: u32 = 54;
    pub const FUNCTION_END: u32 = 56;
    pub const FUNCTION_CALL: u32 = 57;
    pub const VARIABLE: u32 = 59;
    pub const LOAD: u32 = 61;
    pub const STORE: u32 = 62;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const DECORATION_GROUP: u32 = 73;
    pub const GROUP_DECORATE: u32 = 74;
    pub const GROUP_MEMBER_DECORATE: u32 = 75;
    pub const I_EQUAL: u32 = 170;
    pub const CONTROL_BARRIER: u32 = 224;
    pub const PHI: u32 = 245;
    pub const SELECTION_MERGE: u32 = 247;
    pub const LABEL: u32 = 248;
    pub const BRANCH: u32 = 249;
    pub const BRANCH_CONDITIONAL: u32 = 250;
    pub const KILL: u32 = 252;
    pub const NO_LINE: u32 = 317;
    pub const MODULE_PROCESSED: u32 = 330;
    pub const EXECUTION_MODE_ID: u32 = 331;
    pub const DECORATE_ID: u32 = 332;
    pub const TERMINATE_INVOCATION: u32 = 4416;
    pub const DECORATE_STRING: u32 = 5632;
    pub const MEMBER_DECORATE_STRING: u32 = 5633;
}

const CAP_SHADER_LAYER: u32 = 69;
const CAP_SHADER_VIEWPORT_INDEX: u32 = 70;
const CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT: u32 = 5254;

/// A capability range of SPIR-V 1.5 (or 1.6) that the extension it came from has to name in an
/// older module.
const CAPABILITY_EXTENSIONS: &[(u32, u32, &str)] = &[
    // StorageBuffer8BitAccess, UniformAndStorageBuffer8BitAccess, StoragePushConstant8.
    (4448, 4450, "SPV_KHR_8bit_storage"),
    (CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT, CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT, "SPV_EXT_shader_viewport_index_layer"),
    // ShaderNonUniform .. StorageTexelBufferArrayNonUniformIndexing.
    (5301, 5312, "SPV_EXT_descriptor_indexing"),
    // VulkanMemoryModel, VulkanMemoryModelDeviceScope.
    (5345, 5346, "SPV_KHR_vulkan_memory_model"),
    // PhysicalStorageBufferAddresses.
    (5347, 5347, "SPV_KHR_physical_storage_buffer"),
    // SPIR-V 1.6: DemoteToHelperInvocation.
    (5379, 5379, "SPV_EXT_demote_to_helper_invocation"),
    // SPIR-V 1.6: DotProductInputAll .. DotProduct.
    (6016, 6019, "SPV_KHR_integer_dot_product"),
];

const EXT_TERMINATE: &str = "SPV_KHR_terminate_invocation";
const EXT_VIEWPORT_INDEX_LAYER: &str = "SPV_EXT_shader_viewport_index_layer";

type Inst = Vec<u32>;

fn opcode(i: &[u32]) -> u32 {
    i[0] & 0xffff
}

fn make(op: u32, operands: &[u32]) -> Inst {
    let mut v = Vec::with_capacity(operands.len() + 1);
    v.push((((operands.len() + 1) as u32) << 16) | op);
    v.extend_from_slice(operands);
    v
}

/// A literal string and the number of words it takes.
fn string_at(words: &[u32]) -> Option<(String, usize)> {
    let mut bytes = Vec::new();
    for (n, w) in words.iter().enumerate() {
        for b in w.to_le_bytes() {
            if b == 0 {
                return Some((String::from_utf8_lossy(&bytes).into_owned(), n + 1));
            }
            bytes.push(b);
        }
    }
    None
}

fn string_words(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    while b.len() % 4 != 0 {
        b.push(0);
    }
    b.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn extension_inst(name: &str) -> Inst {
    make(op::EXTENSION, &string_words(name))
}

struct Module {
    version: u32,
    generator: u32,
    bound: u32,
    schema: u32,
    insts: Vec<Inst>,
}

impl Module {
    fn parse(words: &[u32]) -> Result<Module, Error> {
        if words.len() < 5 || words[0] != MAGIC {
            return Err(Error::Malformed("no SPIR-V header"));
        }
        let mut insts = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let n = (words[at] >> 16) as usize;
            if n == 0 || at + n > words.len() {
                return Err(Error::Malformed("an instruction runs past the end"));
            }
            insts.push(words[at..at + n].to_vec());
            at += n;
        }
        Ok(Module { version: words[1], generator: words[2], bound: words[3], schema: words[4], insts })
    }

    fn words(&self) -> Vec<u32> {
        let mut out = vec![MAGIC, self.version, self.generator, self.bound, self.schema];
        for i in &self.insts {
            out.extend_from_slice(i);
        }
        out
    }

    fn fresh(&mut self) -> u32 {
        let id = self.bound;
        self.bound += 1;
        id
    }

    /// The index of the first function, or the end.
    fn first_function(&self) -> usize {
        self.insts.iter().position(|i| opcode(i) == op::FUNCTION).unwrap_or(self.insts.len())
    }

    /// The index where types, constants and global variables start: after the preamble, the debug
    /// instructions and the annotations.
    fn types_start(&self) -> usize {
        self.insts
            .iter()
            .position(|i| {
                !matches!(
                    opcode(i),
                    op::CAPABILITY
                        | op::EXTENSION
                        | op::EXT_INST_IMPORT
                        | op::MEMORY_MODEL
                        | op::ENTRY_POINT
                        | op::EXECUTION_MODE
                        | op::EXECUTION_MODE_ID
                        | op::SOURCE_CONTINUED
                        | op::SOURCE
                        | op::SOURCE_EXTENSION
                        | op::STRING
                        | op::NAME
                        | op::MEMBER_NAME
                        | op::MODULE_PROCESSED
                        | op::LINE
                        | op::NO_LINE
                        | op::DECORATE
                        | op::MEMBER_DECORATE
                        | op::DECORATION_GROUP
                        | op::GROUP_DECORATE
                        | op::GROUP_MEMBER_DECORATE
                        | op::DECORATE_ID
                        | op::DECORATE_STRING
                        | op::MEMBER_DECORATE_STRING
                )
            })
            .unwrap_or(self.insts.len())
    }

    /// Add a type, constant or global variable after the last one.
    fn add_global(&mut self, inst: Inst) {
        let at = self.first_function();
        self.insts.insert(at, inst);
    }

    fn capabilities(&self) -> BTreeSet<u32> {
        self.insts.iter().filter(|i| opcode(i) == op::CAPABILITY).map(|i| i[1]).collect()
    }

    fn extensions(&self) -> BTreeSet<String> {
        self.insts
            .iter()
            .filter(|i| opcode(i) == op::EXTENSION)
            .filter_map(|i| string_at(&i[1..]).map(|(s, _)| s))
            .collect()
    }

    fn ensure_extension(&mut self, name: &str) {
        if self.extensions().contains(name) {
            return;
        }
        let after = self
            .insts
            .iter()
            .rposition(|i| opcode(i) == op::EXTENSION)
            .or_else(|| self.insts.iter().rposition(|i| opcode(i) == op::CAPABILITY))
            .map_or(0, |p| p + 1);
        self.insts.insert(after, extension_inst(name));
    }

    fn remove_extension(&mut self, name: &str) -> bool {
        let before = self.insts.len();
        self.insts.retain(|i| {
            !(opcode(i) == op::EXTENSION && string_at(&i[1..]).is_some_and(|(s, _)| s == name))
        });
        self.insts.len() != before
    }

    fn vulkan_memory_model(&self) -> bool {
        self.insts.iter().any(|i| opcode(i) == op::MEMORY_MODEL && i.get(2) == Some(&3))
    }

    /// `(function id, index of OpFunction, index of OpFunctionEnd)` of every function.
    fn functions(&self) -> Vec<(u32, usize, usize)> {
        let mut out = Vec::new();
        let mut start = None;
        for (n, i) in self.insts.iter().enumerate() {
            match opcode(i) {
                op::FUNCTION => start = Some((i[2], n)),
                op::FUNCTION_END => {
                    if let Some((id, s)) = start.take() {
                        out.push((id, s, n));
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// The `OpTypeInt` of 32 bits with signedness `signed`, made if absent.
    fn int32(&mut self, signed: u32) -> u32 {
        let found = self
            .insts
            .iter()
            .find(|i| opcode(i) == op::TYPE_INT && i[2] == 32 && i[3] == signed)
            .map(|i| i[1]);
        found.unwrap_or_else(|| {
            let id = self.fresh();
            self.add_global(make(op::TYPE_INT, &[id, 32, signed]));
            id
        })
    }

    fn bool_type(&mut self) -> u32 {
        let found = self.insts.iter().find(|i| opcode(i) == op::TYPE_BOOL).map(|i| i[1]);
        found.unwrap_or_else(|| {
            let id = self.fresh();
            self.add_global(make(op::TYPE_BOOL, &[id]));
            id
        })
    }

    fn pointer_type(&mut self, class: u32, pointee: u32) -> u32 {
        let found = self
            .insts
            .iter()
            .find(|i| opcode(i) == op::TYPE_POINTER && i[2] == class && i[3] == pointee)
            .map(|i| i[1]);
        found.unwrap_or_else(|| {
            let id = self.fresh();
            self.add_global(make(op::TYPE_POINTER, &[id, class, pointee]));
            id
        })
    }

    /// A one-word `OpConstant` of type `ty` (an integer of 32 bits).
    fn constant(&mut self, ty: u32, value: u32) -> u32 {
        let found = self
            .insts
            .iter()
            .find(|i| opcode(i) == op::CONSTANT && i.len() == 4 && i[1] == ty && i[3] == value)
            .map(|i| i[2]);
        found.unwrap_or_else(|| {
            let id = self.fresh();
            self.add_global(make(op::CONSTANT, &[ty, id, value]));
            id
        })
    }
}

/// Whether `rewrite` has anything to do, from the words alone (no allocation).
fn needs_work(words: &[u32], target: &Target) -> Result<bool, Error> {
    if words.len() < 5 || words[0] != MAGIC {
        return Err(Error::Malformed("no SPIR-V header"));
    }
    if words[1] > target.version {
        return Ok(true);
    }
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        if n == 0 || at + n > words.len() {
            return Err(Error::Malformed("an instruction runs past the end"));
        }
        let inst = &words[at..at + n];
        match opcode(inst) {
            op::TERMINATE_INVOCATION if !target.terminate_invocation => return Ok(true),
            op::EXTENSION
                if !target.terminate_invocation
                    && string_at(&inst[1..]).is_some_and(|(s, _)| s == EXT_TERMINATE) =>
            {
                return Ok(true)
            }
            // A workgroup variable with an initializer.
            op::VARIABLE if !target.zero_initialize_workgroup_memory && n == 5 && inst[3] == 4 => {
                return Ok(true)
            }
            // The first function: nothing after it concerns the preamble.
            op::FUNCTION if target.terminate_invocation => return Ok(false),
            _ => {}
        }
        at += n;
    }
    Ok(false)
}

/// Rewrite `words` for `target`. `Ok(None)` means the module needs nothing and is used as it is.
pub fn rewrite(words: &[u32], target: &Target) -> Result<Option<Vec<u32>>, Error> {
    if !needs_work(words, target)? {
        return Ok(None);
    }
    let mut m = Module::parse(words)?;
    let mut changed = false;
    if m.version > target.version {
        lower_version(&mut m, target)?;
        changed = true;
    }
    if !target.terminate_invocation {
        changed |= without_terminate_invocation(&mut m);
    }
    if !target.zero_initialize_workgroup_memory {
        changed |= zero_initialize_workgroup_variables(&mut m)?;
    }
    Ok(changed.then(|| m.words()))
}

/// The module's version down to the target's, with the extensions an older module names.
fn lower_version(m: &mut Module, target: &Target) -> Result<(), Error> {
    if target.version < V1_4 {
        return Err(Error::Unsupported("the device takes SPIR-V older than 1.4"));
    }
    if m.version > V1_6 {
        return Err(Error::Unsupported("the module is newer than SPIR-V 1.6"));
    }
    // ShaderLayer and ShaderViewportIndex (1.5) are ShaderViewportIndexLayerEXT before it.
    let had = m.capabilities();
    let layer = had.contains(&CAP_SHADER_LAYER) || had.contains(&CAP_SHADER_VIEWPORT_INDEX);
    if layer {
        let mut put = had.contains(&CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT);
        let old = std::mem::take(&mut m.insts);
        for inst in old {
            if opcode(&inst) == op::CAPABILITY
                && (inst[1] == CAP_SHADER_LAYER || inst[1] == CAP_SHADER_VIEWPORT_INDEX)
            {
                if !put {
                    m.insts.push(make(op::CAPABILITY, &[CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT]));
                    put = true;
                }
                continue;
            }
            m.insts.push(inst);
        }
        m.ensure_extension(EXT_VIEWPORT_INDEX_LAYER);
    }
    // The extensions the other capabilities came from.
    for c in m.capabilities() {
        if let Some((_, _, name)) = CAPABILITY_EXTENSIONS.iter().find(|(lo, hi, _)| (*lo..=*hi).contains(&c)) {
            m.ensure_extension(name);
        }
    }
    // Version 1.6 has OpTerminateInvocation without the extension; the device that takes it
    // takes it through the extension.
    if target.terminate_invocation
        && m.version >= V1_6
        && m.insts.iter().any(|i| opcode(i) == op::TERMINATE_INVOCATION)
    {
        m.ensure_extension(EXT_TERMINATE);
    }
    m.version = target.version;
    Ok(())
}

/// `OpTerminateInvocation` is `OpKill`, and the extension is not named. Whether anything changed.
fn without_terminate_invocation(m: &mut Module) -> bool {
    let mut changed = false;
    for i in &mut m.insts {
        if opcode(i) == op::TERMINATE_INVOCATION {
            *i = make(op::KILL, &[]);
            changed = true;
        }
    }
    changed | m.remove_extension(EXT_TERMINATE)
}

/// What the entry point's function needs to zero: the variables reachable from it.
struct Reach {
    calls: Vec<u32>,
    uses: HashSet<u32>,
}

/// Drop the initializers of `Workgroup` variables, and store them from the entry points.
fn zero_initialize_workgroup_variables(m: &mut Module) -> Result<bool, Error> {
    // The variables and their initializers.
    let mut vars: Vec<(u32, u32)> = Vec::new();
    for i in &mut m.insts {
        if opcode(i) == op::VARIABLE && i.len() == 5 && i[3] == 4 {
            vars.push((i[2], i[4]));
            i.truncate(4);
            i[0] = (4 << 16) | op::VARIABLE;
        }
    }
    if vars.is_empty() {
        return Ok(false);
    }
    let var_ids: HashSet<u32> = vars.iter().map(|v| v.0).collect();

    // The functions: what they call and which of the variables they name.
    let mut reach: HashMap<u32, Reach> = HashMap::new();
    for (id, s, e) in m.functions() {
        let mut r = Reach { calls: Vec::new(), uses: HashSet::new() };
        for i in &m.insts[s..=e] {
            if opcode(i) == op::FUNCTION_CALL {
                r.calls.push(i[3]);
            }
            for w in &i[1..] {
                if var_ids.contains(w) {
                    r.uses.insert(*w);
                }
            }
        }
        reach.insert(id, r);
    }

    // The variables each entry point's function reaches. One function may stand for several
    // entry points.
    let mut entries: Vec<(u32, Vec<(u32, u32)>)> = Vec::new();
    for i in &m.insts {
        if opcode(i) != op::ENTRY_POINT {
            continue;
        }
        let f = i[2];
        if entries.iter().any(|(g, _)| *g == f) {
            continue;
        }
        let mut seen = HashSet::new();
        let mut used = HashSet::new();
        let mut todo = vec![f];
        while let Some(g) = todo.pop() {
            if !seen.insert(g) {
                continue;
            }
            if let Some(r) = reach.get(&g) {
                used.extend(r.uses.iter().copied());
                todo.extend(r.calls.iter().copied());
            }
        }
        let wanted: Vec<(u32, u32)> = vars.iter().copied().filter(|(v, _)| used.contains(v)).collect();
        entries.push((f, wanted));
    }
    entries.retain(|(_, v)| !v.is_empty());
    if entries.is_empty() {
        return Ok(true);
    }

    // The pieces every entry point shares.
    let (index_var, int_type) = local_invocation_index(m)?;
    let bool_type = m.bool_type();
    let zero = m.constant(int_type, 0);
    let workgroup_scope = m.constant(int_type, 2);
    // AcquireRelease | WorkgroupMemory, and under the Vulkan memory model also MakeAvailable |
    // MakeVisible, so the stores below are visible to the other invocations.
    let vulkan = m.vulkan_memory_model();
    let semantics = m.constant(int_type, if vulkan { 0x8 | 0x100 | 0x2000 | 0x4000 } else { 0x8 | 0x100 });

    // The entry points' interface lists the input.
    for i in &mut m.insts {
        if opcode(i) != op::ENTRY_POINT || !entries.iter().any(|(f, _)| *f == i[2]) {
            continue;
        }
        let (_, used) = string_at(&i[3..]).ok_or(Error::Malformed("an entry point name"))?;
        if !i[3 + used..].contains(&index_var) {
            i.push(index_var);
            i[0] = ((i.len() as u32) << 16) | op::ENTRY_POINT;
        }
    }

    for (f, wanted) in entries {
        let (_, s, e) = *m
            .functions()
            .iter()
            .find(|(g, _, _)| *g == f)
            .ok_or(Error::Malformed("an entry point names no function"))?;
        // The first block: its label, then its variables.
        let label_at = (s..e)
            .find(|&n| opcode(&m.insts[n]) == op::LABEL)
            .ok_or(Error::Malformed("a function without a block"))?;
        let old_label = m.insts[label_at][1];
        let mut at = label_at + 1;
        loop {
            let o = opcode(&m.insts[at]);
            if o == op::VARIABLE {
                at += 1;
            } else if matches!(o, op::LINE | op::NO_LINE)
                && m.insts[at + 1..e].iter().find(|i| !matches!(opcode(i), op::LINE | op::NO_LINE)).is_some_and(|i| opcode(i) == op::VARIABLE)
            {
                at += 1;
            } else {
                break;
            }
        }
        let loaded = m.fresh();
        let is_first = m.fresh();
        let then = m.fresh();
        let merge = m.fresh();
        let mut put = vec![
            make(op::LOAD, &[int_type, loaded, index_var]),
            make(op::I_EQUAL, &[bool_type, is_first, loaded, zero]),
            make(op::SELECTION_MERGE, &[merge, 0]),
            make(op::BRANCH_CONDITIONAL, &[is_first, then, merge]),
            make(op::LABEL, &[then]),
        ];
        for (var, init) in &wanted {
            if vulkan {
                // NonPrivatePointer: the store is to memory the other invocations read.
                put.push(make(op::STORE, &[*var, *init, 0x20]));
            } else {
                put.push(make(op::STORE, &[*var, *init]));
            }
        }
        put.push(make(op::BRANCH, &[merge]));
        put.push(make(op::LABEL, &[merge]));
        put.push(make(op::CONTROL_BARRIER, &[workgroup_scope, workgroup_scope, semantics]));
        // The rest of the block is now the block `merge`: a phi that came from it names it.
        for i in &mut m.insts[s..=e] {
            if opcode(i) == op::PHI {
                for p in (4..i.len()).step_by(2) {
                    if i[p] == old_label {
                        i[p] = merge;
                    }
                }
            }
        }
        m.insts.splice(at..at, put);
    }
    Ok(true)
}

/// The `Input` variable decorated `BuiltIn LocalInvocationIndex` and its 32-bit integer type,
/// made if the module has none.
fn local_invocation_index(m: &mut Module) -> Result<(u32, u32), Error> {
    const BUILT_IN: u32 = 11;
    const LOCAL_INVOCATION_INDEX: u32 = 29;
    const INPUT: u32 = 1;
    let decorated: Vec<u32> = m
        .insts
        .iter()
        .filter(|i| opcode(i) == op::DECORATE && i.len() == 4 && i[2] == BUILT_IN && i[3] == LOCAL_INVOCATION_INDEX)
        .map(|i| i[1])
        .collect();
    for id in decorated {
        let var = m.insts.iter().find(|i| opcode(i) == op::VARIABLE && i[2] == id && i[3] == INPUT);
        let Some(var) = var else { continue };
        let pointer = var[1];
        let pointee = m
            .insts
            .iter()
            .find(|i| opcode(i) == op::TYPE_POINTER && i[1] == pointer)
            .map(|i| i[3])
            .ok_or(Error::Malformed("a variable of no pointer type"))?;
        let is_int32 = m
            .insts
            .iter()
            .any(|i| opcode(i) == op::TYPE_INT && i[1] == pointee && i[2] == 32);
        if !is_int32 {
            return Err(Error::Unsupported("LocalInvocationIndex is not a 32-bit integer"));
        }
        return Ok((id, pointee));
    }
    let int = m.int32(0);
    let pointer = m.pointer_type(INPUT, int);
    let var = m.fresh();
    m.add_global(make(op::VARIABLE, &[pointer, var, INPUT]));
    let at = m.types_start();
    m.insts.insert(at, make(op::DECORATE, &[var, BUILT_IN, LOCAL_INVOCATION_INDEX]));
    Ok((var, int))
}


#[cfg(test)]
mod tests {
    use super::*;

    const ZERO_SHARED: &[u8] = include_bytes!("../tests/shaders/zero_shared.comp.spv");
    const ZERO_NOINDEX: &[u8] = include_bytes!("../tests/shaders/zero_shared_noindex.comp.spv");
    const DISCARD: &[u8] = include_bytes!("../tests/shaders/discard.frag.spv");
    const DISCARD_16: &[u8] = include_bytes!("../tests/shaders/discard16.frag.spv");
    const LAYER: &[u8] = include_bytes!("../tests/shaders/layer.vert.spv");
    const FEATURES: &[u8] = include_bytes!("../tests/shaders/features.comp.spv");
    const MEMMODEL: &[u8] = include_bytes!("../tests/shaders/memmodel.comp.spv");
    const MULTI: &[u8] = include_bytes!("../tests/shaders/multi.spvasm.spv");

    fn words(bytes: &[u8]) -> Vec<u32> {
        bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    fn insts(w: &[u32]) -> Vec<Inst> {
        Module::parse(w).unwrap().insts
    }

    fn count(w: &[u32], o: u32) -> usize {
        insts(w).iter().filter(|i| opcode(i) == o).count()
    }

    fn extensions(w: &[u32]) -> BTreeSet<String> {
        Module::parse(w).unwrap().extensions()
    }

    fn capabilities(w: &[u32]) -> BTreeSet<u32> {
        Module::parse(w).unwrap().capabilities()
    }

    /// The `Workgroup` variables, with whether each has an initializer.
    fn workgroup_variables(w: &[u32]) -> Vec<bool> {
        insts(w)
            .iter()
            .filter(|i| opcode(i) == op::VARIABLE && i[3] == 4)
            .map(|i| i.len() == 5)
            .collect()
    }

    fn target(version: u32, terminate: bool, zero: bool) -> Target {
        Target { version, terminate_invocation: terminate, zero_initialize_workgroup_memory: zero }
    }

    /// `spirv-val` under `env`, where the tool is installed (the test says so where it is not).
    fn validate(w: &[u32], env: &str) -> Result<(), String> {
        use std::io::Write;
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "adapter-spirv-{}-{}.spv",
            std::process::id(),
            N.fetch_add(1, Ordering::SeqCst)
        ));
        let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::File::create(&path).unwrap().write_all(&bytes).unwrap();
        let out = std::process::Command::new("spirv-val").arg("--target-env").arg(env).arg(&path).output();
        let _ = std::fs::remove_file(&path);
        match out {
            Ok(o) if o.status.success() => Ok(()),
            Ok(o) => Err(String::from_utf8_lossy(&o.stderr).into_owned()),
            Err(_) => {
                eprintln!("spirv-val is not installed: {env} validation skipped");
                Ok(())
            }
        }
    }

    #[test]
    fn a_module_the_device_takes_whole_is_left_alone() {
        let all = target(V1_5, true, true);
        for m in [ZERO_SHARED, ZERO_NOINDEX, DISCARD, LAYER, FEATURES, MEMMODEL, MULTI] {
            assert_eq!(rewrite(&words(m), &all), Ok(None));
        }
        assert_eq!(rewrite(&words(DISCARD_16), &Target::ALL), Ok(None));
    }

    #[test]
    fn a_module_of_an_older_version_is_not_raised() {
        let mut one_three = words(DISCARD);
        one_three[1] = V1_3;
        // The terminate rewrite still applies; the version stays.
        let out = rewrite(&one_three, &target(V1_4, false, true)).unwrap().unwrap();
        assert_eq!(out[1], V1_3);
        assert_eq!(count(&out, op::KILL), 1);
    }

    #[test]
    fn the_version_comes_down_and_the_extensions_that_became_core_are_named() {
        let original = words(FEATURES);
        assert_eq!(original[1], V1_5);
        assert!(extensions(&original).is_empty());
        let out = rewrite(&original, &target(V1_4, true, true)).unwrap().unwrap();
        assert_eq!(out[1], V1_4);
        let names = extensions(&out);
        assert_eq!(
            names,
            ["SPV_KHR_8bit_storage", "SPV_EXT_descriptor_indexing", "SPV_KHR_physical_storage_buffer"]
                .iter()
                .map(|s| s.to_string())
                .collect()
        );
        // The capabilities are as they were.
        assert_eq!(capabilities(&out), capabilities(&original));
        validate(&original, "vulkan1.2").unwrap();
        validate(&out, "vulkan1.1spv1.4").unwrap();
        // The extensions are what the validator needs: the version alone is not enough.
        let mut bare = original.clone();
        bare[1] = V1_4;
        assert!(validate(&bare, "vulkan1.1spv1.4").is_err() || no_validator());
    }

    /// Whether `spirv-val` is absent (a test that expects it to refuse cannot say so then).
    fn no_validator() -> bool {
        std::process::Command::new("spirv-val").arg("--version").output().is_err()
    }

    #[test]
    fn the_memory_model_extension_is_named() {
        let original = words(MEMMODEL);
        let out = rewrite(&original, &target(V1_4, true, true)).unwrap().unwrap();
        assert_eq!(out[1], V1_4);
        assert!(extensions(&out).contains("SPV_KHR_vulkan_memory_model"));
        validate(&out, "vulkan1.1spv1.4").unwrap();
        let mut bare = original;
        bare[1] = V1_4;
        assert!(validate(&bare, "vulkan1.1spv1.4").is_err() || no_validator());
    }

    #[test]
    fn the_layer_capabilities_become_the_extensions_one() {
        let original = words(LAYER);
        let before = capabilities(&original);
        assert!(before.contains(&CAP_SHADER_LAYER) && before.contains(&CAP_SHADER_VIEWPORT_INDEX));
        let out = rewrite(&original, &target(V1_4, true, true)).unwrap().unwrap();
        assert_eq!(capabilities(&out), BTreeSet::from([1, CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT]));
        // One instruction, not two.
        assert_eq!(count(&out, op::CAPABILITY), 2);
        assert!(extensions(&out).contains(EXT_VIEWPORT_INDEX_LAYER));
        validate(&out, "vulkan1.1spv1.4").unwrap();
        // The result is a 1.4 module: a 1.4 device has nothing more to do with it.
        assert_eq!(rewrite(&out, &target(V1_4, true, true)), Ok(None));
    }

    #[test]
    fn terminate_invocation_becomes_kill_where_the_device_lacks_it() {
        let original = words(DISCARD);
        assert_eq!(count(&original, op::TERMINATE_INVOCATION), 1);
        assert!(extensions(&original).contains(EXT_TERMINATE));
        for (version, env) in [(V1_5, "vulkan1.2"), (V1_4, "vulkan1.1spv1.4")] {
            let out = rewrite(&original, &target(version, false, true)).unwrap().unwrap();
            assert_eq!(out[1], version);
            assert_eq!(count(&out, op::TERMINATE_INVOCATION), 0);
            assert_eq!(count(&out, op::KILL), 1);
            assert!(!extensions(&out).contains(EXT_TERMINATE));
            // One word shorter for the instruction it replaces, and the extension's name gone.
            assert!(out.len() < original.len());
            validate(&out, env).unwrap();
        }
    }

    #[test]
    fn a_module_of_1_6_names_the_terminate_extension_for_a_device_that_has_it() {
        let original = words(DISCARD_16);
        assert_eq!(original[1], V1_6);
        // glslang names the extension in 1.6 too; take it out, as a 1.6 producer may.
        let mut m = Module::parse(&original).unwrap();
        m.remove_extension(EXT_TERMINATE);
        let bare = m.words();
        let out = rewrite(&bare, &target(V1_5, true, true)).unwrap().unwrap();
        assert_eq!(out[1], V1_5);
        assert!(extensions(&out).contains(EXT_TERMINATE));
        assert_eq!(count(&out, op::TERMINATE_INVOCATION), 1);
        validate(&out, "vulkan1.2").unwrap();
        // A device without the feature gets the kill.
        let out = rewrite(&bare, &target(V1_4, false, true)).unwrap().unwrap();
        assert_eq!((count(&out, op::TERMINATE_INVOCATION), count(&out, op::KILL)), (0, 1));
        validate(&out, "vulkan1.1spv1.4").unwrap();
    }

    #[test]
    fn workgroup_variables_lose_their_initializers_and_are_stored_from_invocation_zero() {
        let original = words(ZERO_SHARED);
        assert_eq!(workgroup_variables(&original), vec![true, true]);
        assert_eq!(count(&original, op::CONTROL_BARRIER), 2);
        for (version, env) in [(V1_5, "vulkan1.2"), (V1_4, "vulkan1.1spv1.4")] {
            let out = rewrite(&original, &target(version, true, false)).unwrap().unwrap();
            assert_eq!(workgroup_variables(&out), vec![false, false]);
            // One barrier of the rewrite beside the shader's own two.
            assert_eq!(count(&out, op::CONTROL_BARRIER), 3);
            // Two stores of the initializers, in a block of their own.
            assert_eq!(count(&out, op::STORE), count(&original, op::STORE) + 2);
            // The shader read the index already: no input is added.
            assert_eq!(count(&out, op::DECORATE), count(&original, op::DECORATE));
            validate(&out, env).unwrap();
        }
        // The device that has the feature takes the module as it is.
        assert_eq!(rewrite(&original, &target(V1_5, true, true)), Ok(None));
    }

    #[test]
    fn the_local_invocation_index_input_is_added_where_the_module_has_none() {
        let original = words(ZERO_NOINDEX);
        let wants = |w: &[u32]| {
            insts(w).iter().any(|i| opcode(i) == op::DECORATE && i[2] == 11 && i[3] == 29)
        };
        assert!(!wants(&original));
        let out = rewrite(&original, &target(V1_5, true, false)).unwrap().unwrap();
        assert!(wants(&out));
        assert!(out[3] > original[3]);
        // The variable is in the entry point's interface.
        let m = Module::parse(&out).unwrap();
        let var = m.insts.iter().find(|i| opcode(i) == op::DECORATE && i[2] == 11 && i[3] == 29).unwrap()[1];
        let entry = m.insts.iter().find(|i| opcode(i) == op::ENTRY_POINT).unwrap();
        assert!(entry.contains(&var));
        validate(&out, "vulkan1.2").unwrap();
        let out = rewrite(&original, &target(V1_4, true, false)).unwrap().unwrap();
        validate(&out, "vulkan1.1spv1.4").unwrap();
    }

    #[test]
    fn every_entry_point_zeroes_what_its_own_call_tree_reaches() {
        let original = words(MULTI);
        assert_eq!(workgroup_variables(&original), vec![true, true]);
        let out = rewrite(&original, &target(V1_5, true, false)).unwrap().unwrap();
        assert_eq!(workgroup_variables(&out), vec![false, false]);
        let m = Module::parse(&out).unwrap();
        // Entry point fa (and the helper it calls) reaches x; fb reaches y: two stores of
        // initializers, one in each, beside the three the module had.
        assert_eq!(count(&out, op::STORE), 3 + 2);
        assert_eq!(count(&out, op::CONTROL_BARRIER), 2);
        // The entry point that had no index input names it now.
        let lii = m.insts.iter().find(|i| opcode(i) == op::DECORATE && i[2] == 11 && i[3] == 29).unwrap()[1];
        for e in m.insts.iter().filter(|i| opcode(i) == op::ENTRY_POINT) {
            assert!(e.contains(&lii), "{e:?}");
        }
        // The phi of the block after fa's entry block names the block the entry was split into
        // (the validator checks it is a predecessor).
        validate(&out, "vulkan1.2").unwrap();
        let out = rewrite(&original, &target(V1_4, true, false)).unwrap().unwrap();
        validate(&out, "vulkan1.1spv1.4").unwrap();
    }

    #[test]
    fn under_the_vulkan_memory_model_the_stores_are_non_private_and_the_barrier_makes_them_visible() {
        let original = words(MEMMODEL);
        let out = rewrite(&original, &target(V1_5, true, false)).unwrap().unwrap();
        assert_eq!(workgroup_variables(&out), vec![false]);
        let stores_with_operand: usize = insts(&out)
            .iter()
            .filter(|i| opcode(i) == op::STORE && i.len() == 4 && i[3] == 0x20)
            .count();
        assert!(stores_with_operand >= 1);
        validate(&out, "vulkan1.2").unwrap();
        let out = rewrite(&original, &target(V1_4, true, false)).unwrap().unwrap();
        assert!(extensions(&out).contains("SPV_KHR_vulkan_memory_model"));
        validate(&out, "vulkan1.1spv1.4").unwrap();
    }

    #[test]
    fn modules_that_cannot_be_rewritten_are_refused() {
        assert_eq!(rewrite(&[], &Target::ALL), Err(Error::Malformed("no SPIR-V header")));
        let mut w = words(DISCARD);
        w[0] = 0;
        assert!(matches!(rewrite(&w, &Target::ALL), Err(Error::Malformed(_))));
        let mut w = words(DISCARD);
        // An instruction of five words with none of them there.
        w.push((5 << 16) | op::STORE);
        assert!(matches!(rewrite(&w, &target(V1_4, true, true)), Err(Error::Malformed(_))));
        // A device that takes less than 1.4 cannot be given a 1.5 module.
        assert!(matches!(rewrite(&words(DISCARD), &target(V1_3, true, true)), Err(Error::Unsupported(_))));
        let mut w = words(DISCARD);
        w[1] = 0x0001_0700;
        assert!(matches!(rewrite(&w, &target(V1_4, true, true)), Err(Error::Unsupported(_))));
    }
}
