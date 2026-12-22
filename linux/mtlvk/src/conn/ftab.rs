//! x86Sim: visible function tables (`MTLVisibleFunctionTable`) and kernels with linked functions
//! on the wire: requests 50-52 and compute command 27 (proto.rs, vkmtl_proto.h); fragment functions
//! with linked functions and their tables: requests 53-54 and render command 28.
//!
//! A native kernel (`--features native-agx`) is Apple's code: the worker compiles its linked
//! functions with it (`tests/metal/native/ftab.py`) and the driver returns each one's device
//! address. Its table is a Shared buffer of 8-byte entries, each such an address or 0, bound at the
//! table's buffer index like any buffer: the kernel's constant program finds it there. A
//! translated kernel uses the runtime's own table (`VisibleFunctionTable`) and function handles.
//!
//! Metal 4 link (requests 70-71): metalhostd sends every list of a pipeline's `MTLLinkedFunctions`
//! (`functions`, `privateFunctions`, `binaryFunctions`, `groups`) in one `vkmtl_linked` block
//! ([`Linked`]): CPS_LINK makes a compute state with them, RPS_LINK gives them to the RPS_NEW of a
//! render state's id. A table holds `functions` then `binaryFunctions` (each has a handle);
//! `privateFunctions` are called by reference only. Natively `linked:` names the table's functions
//! and `private:` the private ones (tests/metal/native/batch.py). `groups` only narrows what a call
//! site through a function pointer may call: the translator drops the call sites' groups too, so
//! neither path's code depends on them, and both check that each names a function of the block.
//!
//! LINK_REACH (72) answers which functions can call through a function table
//! ([`State::reaches_tables`]): metalhostd makes the stage of such a function without the linked
//! functions it could not make (a reference libsimshim had no function for), as it made it before
//! linked functions reached it; a call by name of one it has not fails the compile by name.
//!
//! A fragment table is native only. A translated fragment that takes no table links its
//! functions statically, as a kernel does: the translator resolves its calls by name. Its Shared buffer holds 8 + 8 * count bytes: word 0 is the
//! buffer's own address + 8 - 256 (Apple's fragment code finds entry i at word 0 + 256 + 8 * i),
//! entry i is at byte 8 + 8 * i, each the device address the driver gave that fragment linked
//! function (`RenderPipelineState::native_fragment_functions`) or 0. It is bound at offset 0 as the
//! fragment buffer of the table's index.
use super::*;
use metal2vulkan::pipeline::{LinkedFunction, LinkedFunctions};
use metal2vulkan_runtime::{VisibleFunctionTable, VisibleFunctionTableDescriptor};

/// Refused where the build has no native AGX path.
const NATIVE_ONLY: &str = "fragment function tables need the native path";

/// One table of a compute pipeline state, or (`render`) of a render pipeline state's fragment function.
pub(super) enum Table {
    Native {
        words: Buffer,
        pso: u64,
        count: u32,
        render: bool,
    },
    Plain {
        table: VisibleFunctionTable,
        pso: u64,
    },
}

/// The connection's tables and each linked state's functions (by function object id, in order).
pub(super) struct Tables {
    tables: HashMap<u64, Table>,
    linked: HashMap<u64, Vec<u64>>,
    /// The linked functions of the CPS_NEW_LINKED or CPS_LINK being made, for `State::cps_new`.
    pub(super) next: Linked,
    /// The fragment linked functions RPS_LINKED set for the next RPS_NEW, which takes them (or the
    /// refusal of the RPS_LINKED, which fails that RPS_NEW).
    fragment: Result<Vec<u64>, String>,
    /// By render state id: the fragment linked functions (or refusal) an RPS_LINK gave the RPS_NEW of
    /// that id, and those an RPS_NEW took from RPS_LINKED, until its answer: an RPS_NEW whose compile
    /// runs on (agx_deferring) runs again with them. Natively only `functions`: the table, in table
    /// order (RPS_LINK's `functions` then `binaryFunctions`).
    fragment_for: HashMap<u64, Result<Linked, String>>,
    /// Intersection function tables (conn/rt.rs).
    pub(super) intersection: HashMap<u64, super::rt::IntersectionTable>,
}

impl Default for Tables {
    fn default() -> Self {
        Tables {
            tables: HashMap::new(),
            linked: HashMap::new(),
            next: Linked::default(),
            fragment: Ok(Vec::new()),
            fragment_for: HashMap::new(),
            intersection: HashMap::new(),
        }
    }
}

impl Tables {
    /// Forgets a deleted object (OBJ_DEL).
    pub(super) fn remove(&mut self, id: u64) {
        self.tables.remove(&id);
        self.linked.remove(&id);
        self.fragment_for.remove(&id);
        self.intersection.remove(&id);
    }

    /// RPS_NEW of `id` has answered: its fragment linked functions are spent.
    pub(super) fn fragment_answered(&mut self, id: u64) {
        self.fragment_for.remove(&id);
    }
}

/// The most functions one stage links: the native worker's limit (tests/metal/native/ftab.py
/// MAX_FUNCTIONS) for each of its lines, and the bound of a translated stage's lists.
const MAX_LINKED: u32 = 64;

/// A `vkmtl_linked` block: `MTLLinkedFunctions` by function object id.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Linked {
    pub(super) functions: Vec<u64>,
    pub(super) private: Vec<u64>,
    pub(super) binary: Vec<u64>,
    /// `groups`, by name in the order sent.
    pub(super) groups: Vec<(String, Vec<u64>)>,
}

impl Linked {
    /// `functions` alone (CPS_NEW_LINKED).
    pub(super) fn functions(functions: Vec<u64>) -> Linked {
        Linked { functions, ..Linked::default() }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.functions.is_empty() && self.private.is_empty() && self.binary.is_empty() && self.groups.is_empty()
    }

    /// What a visible-function table of the state holds, in table order: `functions`, then
    /// `binaryFunctions`.
    pub(super) fn table(&self) -> Vec<u64> {
        self.functions.iter().chain(&self.binary).copied().collect()
    }

    /// {u32 nFunctions, u32 nPrivate, u32 nBinary, u32 nGroups, (nFunctions + nPrivate + nBinary) x u64,
    /// nGroups x {u32 count, u32 nameLen, name, count x u64}}.
    pub(super) fn read(r: &mut Rd) -> Res<Linked> {
        let (nf, np, nb, ng) = (r.u32(), r.u32(), r.u32(), r.u32());
        if r.short || nf > MAX_LINKED || np > MAX_LINKED || nb > MAX_LINKED || ng > MAX_LINKED {
            return Err(format!("linked functions: {nf} functions, {np} private, {nb} binary, {ng} groups (at most {MAX_LINKED} each)"));
        }
        let mut list = |n: u32| (0..n).map(|_| r.u64()).collect::<Vec<u64>>();
        let (functions, private, binary) = (list(nf), list(np), list(nb));
        let mut groups: Vec<(String, Vec<u64>)> = Vec::new();
        for _ in 0..ng {
            let (count, len) = (r.u32(), r.u32());
            if count > MAX_LINKED || len > 256 {
                return Err("invalid linked function group".into());
            }
            let name = String::from_utf8(r.bytes(len as usize).to_vec()).map_err(|_| "linked function group name is not UTF-8")?;
            let members = (0..count).map(|_| r.u64()).collect::<Vec<u64>>();
            if groups.iter().any(|(n, _)| *n == name) {
                return Err(format!("linked function group {name} sent twice"));
            }
            groups.push((name, members));
        }
        if r.short {
            return Err("truncated linked functions".into());
        }
        if functions.iter().chain(&private).chain(&binary).chain(groups.iter().flat_map(|(_, m)| m)).any(|&f| f == 0) {
            return Err("a nil linked function".into());
        }
        Ok(Linked { functions, private, binary, groups })
    }
}

impl State {
    /// The native compiler descriptor's lines for a kernel's linked functions: `linked: <names>`
    /// (MTLLinkedFunctions.functions, MTL4 staticLinkingDescriptor.functionDescriptors) and
    /// `private: <names>` (privateFunctions / privateFunctionDescriptors), each only when non-empty,
    /// and the bundle of their libraries other than the kernel's, each once in first use order
    /// (tests/metal/native/batch.py `libraries`), which goes in the request's second stage record.
    /// Linked functions must be made without function constants. Shared with the MTL4 compiler.
    pub(crate) fn linked_request(&self, kernel: u64, linked: &[u64], private: &[u64]) -> Res<(String, Vec<u8>)> {
        self.linked_lines(kernel, &[("linked:", linked), ("private:", private)])
    }

    /// A render request's `frag_linked: <names>` line (empty without linked functions) and the
    /// bundle of their libraries other than the fragment function's, which follows the fragment
    /// library in the request's fragment record.
    pub(super) fn fragment_linked_request(&self, fragment: u64, linked: &[u64]) -> Res<(String, Vec<u8>)> {
        self.linked_lines(fragment, &[("frag_linked:", linked)])
    }

    /// Each `tag` line of `entry`'s request and the bundle of the other libraries of its functions.
    fn linked_lines(&self, entry: u64, tags: &[(&str, &[u64])]) -> Res<(String, Vec<u8>)> {
        let (lib, _) = self.func_src.get(&entry).ok_or("missing entry function")?;
        let mut libs = vec![*lib];
        let mut bundle = Vec::new();
        let mut lines = String::new();
        for &(tag, ids) in tags {
            if ids.is_empty() {
                continue;
            }
            lines.push_str(tag);
            for &f in ids {
                let (flib, name) = self.func_src.get(&f).ok_or_else(|| format!("missing linked function {f:#x}"))?;
                if !self.func(f)?.constants.is_empty() {
                    return Err(format!("linked function {name} has function constants"));
                }
                if !libs.contains(flib) {
                    libs.push(*flib);
                    bundle.extend_from_slice(self.lib_bytes.get(flib).ok_or("missing library")?);
                }
                lines.push(' ');
                lines.push_str(name);
            }
            lines.push('\n');
        }
        Ok((lines, bundle))
    }

    /// `MTLLinkedFunctions` of the translated pipeline: every list of `l`.
    pub(super) fn linked_functions(&self, l: &Linked) -> Res<LinkedFunctions> {
        let mut out = LinkedFunctions::new();
        let list = |ids: &[u64]| ids.iter().map(|&f| self.linked_function(f)).collect::<Res<Vec<_>>>();
        out.functions = list(&l.functions)?;
        out.private_functions = list(&l.private)?;
        out.binary_functions = list(&l.binary)?;
        for (name, members) in &l.groups {
            out.groups.insert(name.clone(), list(members)?);
        }
        Ok(out)
    }

    /// Every function of a `vkmtl_linked` block is a function object of this connection.
    fn linked_known(&self, l: &Linked) -> Res<()> {
        let groups = l.groups.iter().flat_map(|(_, m)| m);
        for &f in l.functions.iter().chain(&l.private).chain(&l.binary).chain(groups) {
            self.func(f).map_err(|_| format!("missing linked function {f:#x}"))?;
        }
        Ok(())
    }

    /// CPS_LINK: a compute pipeline state with every list of its `MTLLinkedFunctions` (request 70).
    /// Answered as CPS_NEW; a compile that runs on (agx_deferring) answers later (`None`).
    pub(super) fn cps_link(&mut self, r: &mut Rd) -> Option<Vec<u8>> {
        let (id, f, max_total, multiple) = (r.u64(), r.u64(), r.u32(), r.u32());
        let mut w = Wr::default();
        let made = Linked::read(r).and_then(|l| {
            // CPS_NEW's optional stage input block follows
            let stage_input = if r.at < r.b.len() { super::stage_input_desc(r)? } else { None };
            self.linked_known(&l)?;
            let table = l.table();
            self.ftab.next = l;
            let made = self.cps_new(id, f, max_total, multiple != 0, stage_input).map_err(String::from);
            self.ftab.next = Linked::default();
            made.map(|m| (m, table))
        });
        match made {
            Ok(((tew, max, stat), table)) => {
                if !table.is_empty() {
                    self.ftab.linked.insert(id, table);
                }
                w.i32(0).u32(tew).u32(max).u32(stat);
            }
            Err(e) => {
                if super::compile_runs_on() {
                    return None;
                }
                let name = self.pso_names.get(&id).map_or("?", String::as_str).to_string();
                eprintln!("mtlvk: {}CPS_LINK {id:#x} {name} failed: {e}", super::refusal());
                self.objs.insert(id, Obj::PsoFailed);
                w.i32(-1).u32(0).u32(0).u32(0).text(&e);
            }
        }
        Some(w.0)
    }

    /// RPS_LINK {u64 renderPipelineState, u32 stage, u32 pad, vkmtl_linked}: the fragment linked
    /// functions of that state's RPS_NEW: natively its table, in table order (`functions`, then
    /// `binaryFunctions`); translated every list, which a fragment that takes no table links
    /// statically (`take_fragment_linked`).
    fn rps_link(&mut self, r: &mut Rd) -> (u64, Res<Linked>) {
        let (id, stage, _) = (r.u64(), r.u32(), r.u32());
        let linked = Linked::read(r).and_then(|l| {
            if stage != 1 {
                return Err(format!("stage {stage}: only fragment functions (1) take linked functions"));
            }
            if !cfg!(feature = "native-agx") {
                // binaryFunctions are reached through a table only, and tables are native only
                if !l.binary.is_empty() {
                    return Err(NATIVE_ONLY.into());
                }
                self.linked_known(&l)?;
                return Ok(l);
            }
            if !l.private.is_empty() {
                return Err("fragment privateFunctions: the native fragment links only functions a table can hold".into());
            }
            self.linked_known(&l)?;
            let table = l.table();
            if table.is_empty() {
                return Err("fragment linked functions: none a table can hold".into());
            }
            self.fragment_linked_check(&table)?;
            Ok(Linked::functions(table))
        });
        (id, linked)
    }

    /// Whether function `f` can call through a function table: it takes a visible or intersection
    /// function table, directly or in a buffer it takes (its argument buffers' members, nested). A
    /// function-pointer call reaches only what a table holds. A function that takes none calls its
    /// pipeline's linked functions by name only (visible-function references), which the compiler
    /// resolves against them where a call survives specialization, and fails by name where none
    /// resolves it (`RuntimeInput::LinkedFunction`), with or without the others.
    pub(super) fn reaches_tables(&self, f: u64) -> Res<bool> {
        use metal2vulkan_air::abi::{MemberKind, ParamRole, StructRef};
        let d = self.func(f)?;
        let budget = metal2vulkan_air::budget::Budget::standard();
        let mut m = metal2vulkan_air::budget::Meter::new(&budget);
        let decoded = metal2vulkan_air::decode(d.function.bitcode(), &mut m).map_err(|e| format!("function {f:#x}: {e}"))?;
        let abi = &decoded.abi;
        let table = |r: &ParamRole| matches!(r, ParamRole::FunctionTable(_) | ParamRole::IntersectionTable(_));
        let layout = |r: &ParamRole| match r {
            ParamRole::Buffer(b) | ParamRole::ArgumentBuffer(b) | ParamRole::Threadgroup(b) => b.layout,
            _ => None,
        };
        for e in &abi.entries {
            if e.params.iter().any(|p| table(&p.role)) {
                return Ok(true);
            }
            let mut seen = vec![false; abi.structs.len()];
            let mut stack: Vec<StructRef> = e.params.iter().filter_map(|p| layout(&p.role)).collect();
            while let Some(r) = stack.pop() {
                match seen.get_mut(r.0 as usize) {
                    Some(s) if !*s => *s = true,
                    _ => continue,
                }
                for member in abi.structs.get(r.0 as usize).map_or(&[][..], |i| &i.members) {
                    if let MemberKind::Indirect(arg) = &member.kind {
                        if table(&arg.role) {
                            return Ok(true);
                        }
                        stack.extend(layout(&arg.role));
                    }
                    stack.extend(member.layout);
                }
            }
        }
        Ok(false)
    }

    /// LINK_REACH {u32 n, u32 pad, n x u64 function}: bit i set when function i can call through a
    /// function table.
    fn link_reach(&self, r: &mut Rd) -> Res<u32> {
        let (n, _) = (r.u32(), r.u32());
        let functions: Vec<u64> = (0..n.min(32)).map(|_| r.u64()).collect();
        if r.short || n == 0 || n > 32 {
            return Err("invalid LINK_REACH".into());
        }
        let mut reach = 0u32;
        for (i, f) in functions.iter().enumerate() {
            let reaches = self.reaches_tables(*f)?;
            if self.log {
                let name = self.func_src.get(f).map_or("?", |s| s.1.as_str());
                eprintln!("mtlvk: LINK_REACH {name}: {}", if reaches { "takes a function table" } else { "takes no function table" });
            }
            reach |= u32::from(reaches) << i;
        }
        Ok(reach)
    }

    fn linked_function(&self, f: u64) -> Res<LinkedFunction> {
        let d = self.func(f)?;
        let mut l = LinkedFunction::new(d.function.clone());
        l.constants = d.constants.clone();
        l.specialized = d.specialized;
        Ok(l)
    }

    /// RPS_NEW's fragment linked functions (`id`, the state; `fragment`, its fragment function: 0
    /// for none): what an RPS_LINK gave that id, else what the last RPS_LINKED set, which this takes.
    /// They stay with the id until RPS_NEW answers (`Tables::fragment_answered`). Translated, a
    /// fragment that takes a function table is refused (tables are native only); one that takes none
    /// links them statically.
    pub(super) fn take_fragment_linked(&mut self, id: u64, fragment: u64) -> Res<Linked> {
        let unkeyed = std::mem::replace(&mut self.ftab.fragment, Ok(Vec::new()));
        if !matches!(&unkeyed, Ok(l) if l.is_empty()) {
            self.ftab.fragment_for.entry(id).or_insert(unkeyed.map(Linked::functions));
        }
        let linked = self.ftab.fragment_for.get(&id).cloned().unwrap_or_else(|| Ok(Linked::default()))?;
        if !linked.is_empty() && fragment == 0 {
            return Err("fragment linked functions without a fragment function".into());
        }
        if !linked.is_empty() && !cfg!(feature = "native-agx") && self.reaches_tables(fragment)? {
            return Err(NATIVE_ONLY.into());
        }
        Ok(linked)
    }

    /// A render pipeline state made with fragment linked functions: its tables' functions (native
    /// only: a translated fragment has no table).
    pub(super) fn fragment_linked_made(&mut self, id: u64, linked: Vec<u64>) {
        if !linked.is_empty() && cfg!(feature = "native-agx") {
            self.ftab.linked.insert(id, linked);
        }
    }

    /// RPS_LINKED {u32 stage, u32 n, n x u64 function}.
    fn rps_linked(&self, r: &mut Rd) -> Res<Vec<u64>> {
        let (stage, n) = (r.u32(), r.u32());
        let linked: Vec<u64> = (0..n.min(64)).map(|_| r.u64()).collect();
        if r.short || n == 0 || n > 64 {
            return Err("invalid RPS_LINKED".into());
        }
        if stage != 1 {
            return Err(format!("stage {stage}: only fragment functions (1) take linked functions"));
        }
        if !cfg!(feature = "native-agx") {
            return Err(NATIVE_ONLY.into());
        }
        self.fragment_linked_check(&linked)?;
        Ok(linked)
    }

    /// Each fragment linked function is known and named once (the worker links them by name).
    fn fragment_linked_check(&self, linked: &[u64]) -> Res<()> {
        for (i, f) in linked.iter().enumerate() {
            let src = self.func_src.get(f).ok_or_else(|| format!("missing linked function {f:#x}"))?;
            if linked[..i].iter().any(|g| g == f || self.func_src.get(g) == Some(src)) {
                return Err(format!("linked function {} named twice", src.1));
            }
        }
        Ok(())
    }

    /// Requests 50-54, 71 and 72. Every reply starts with a status word.
    pub(super) fn ftab_request(&mut self, op: u32, r: &mut Rd) -> Vec<u8> {
        let mut w = Wr::default();
        match op {
            CPS_NEW_LINKED => {
                let (id, f, max_total, multiple, n) = (r.u64(), r.u64(), r.u32(), r.u32(), r.u32());
                let linked: Vec<u64> = (0..n.min(64)).map(|_| r.u64()).collect();
                let made = if r.short || n > 64 || linked.is_empty() {
                    Err("invalid CPS_NEW_LINKED".to_string())
                } else {
                    self.ftab.next = Linked::functions(linked.clone());
                    let made = self.cps_new(id, f, max_total, multiple != 0, None).map_err(String::from);
                    self.ftab.next = Linked::default();
                    made
                };
                match made {
                    Ok((tew, max, stat)) => {
                        self.ftab.linked.insert(id, linked);
                        w.i32(0).u32(tew).u32(max).u32(stat);
                    }
                    Err(e) => {
                        let name = self.pso_names.get(&id).map_or("?", String::as_str).to_string();
                        eprintln!("mtlvk: {}CPS_NEW_LINKED {id:#x} {name}: {e}", super::refusal());
                        self.objs.insert(id, Obj::PsoFailed);
                        w.i32(-1).u32(0).u32(0).u32(0).text(&e);
                    }
                }
            }
            VFT_NEW => {
                let (id, pso, count) = (r.u64(), r.u64(), r.u32());
                match self.vft_new(id, pso, count) {
                    Ok(rid) => {
                        w.i32(0).u32(0).u64(rid);
                    }
                    Err(e) => {
                        eprintln!("mtlvk: {}VFT_NEW {id:#x}: {e}", super::refusal());
                        w.i32(-1).u32(0).u64(0);
                    }
                }
            }
            VFT_SET => {
                let (id, first, count) = (r.u64(), r.u32(), r.u32());
                let functions: Vec<u64> = (0..count.min(1 << 16)).map(|_| r.u64()).collect();
                let set = if r.short || count > 1 << 16 {
                    Err("truncated VFT_SET".to_string())
                } else {
                    self.vft_set(id, first, &functions)
                };
                match set {
                    Ok(()) => {
                        w.i32(0).u32(0);
                    }
                    Err(e) => {
                        eprintln!("mtlvk: {}VFT_SET {id:#x}: {e}", super::refusal());
                        w.i32(-1).u32(0);
                    }
                }
            }
            RPS_LINKED => {
                let linked = self.rps_linked(r);
                match &linked {
                    Ok(_) => w.i32(0).u32(0),
                    Err(e) => {
                        eprintln!("mtlvk: {}RPS_LINKED: {e}", super::refusal());
                        // the reason too, as RPS_LINK gives it (a client reads the status word only)
                        w.i32(-1).u32(0).text(e)
                    }
                };
                self.ftab.fragment = linked;
            }
            VFT_NEW_RENDER => {
                let (id, pso, stage, count) = (r.u64(), r.u64(), r.u32(), r.u32());
                let made = if r.short { Err("truncated VFT_NEW_RENDER".to_string()) } else { self.vft_new_render(id, pso, stage, count) };
                match made {
                    Ok(rid) => {
                        w.i32(0).u32(0).u64(rid);
                    }
                    Err(e) => {
                        eprintln!("mtlvk: {}VFT_NEW_RENDER {id:#x}: {e}", super::refusal());
                        w.i32(-1).u32(0).u64(0);
                    }
                }
            }
            RPS_LINK => {
                let (id, linked) = self.rps_link(r);
                match &linked {
                    Ok(_) => w.i32(0).u32(0),
                    Err(e) => {
                        eprintln!("mtlvk: {}RPS_LINK {id:#x}: {e}", super::refusal());
                        w.i32(-1).u32(0).text(e)
                    }
                };
                // a refusal stays too: the RPS_NEW of that id fails with it
                self.ftab.fragment_for.insert(id, linked);
            }
            LINK_REACH => match self.link_reach(r) {
                Ok(reach) => {
                    w.i32(0).u32(reach);
                }
                Err(e) => {
                    eprintln!("mtlvk: {}LINK_REACH: {e}", super::refusal());
                    w.i32(-1).u32(0).text(&e);
                }
            },
            _ => unreachable!("ftab_request takes requests 50-54, 71 and 72"),
        }
        w.0
    }

    fn vft_new(&mut self, id: u64, pso: u64, count: u32) -> Res<u64> {
        let p = self.pso(pso)?;
        if p.native_intersection_table().is_some() {
            return Err("an intersection function is not a visible function".into());
        }
        let table = if p.native_function_addresses().is_some() {
            let length = 8 * u64::from(count.max(1));
            let words = own_buffer(&self.device, length)?;
            let base = words.contents().ok_or("table words are not mapped")?;
            // SAFETY: the buffer's own Shared memory, `length` bytes from its mapping.
            unsafe { base.as_ptr().write_bytes(0, length as usize) };
            Table::Native { words, pso, count, render: false }
        } else {
            let table = p
                .new_visible_function_table(&VisibleFunctionTableDescriptor::new(count.into()))
                .map_err(err("new_visible_function_table"))?;
            Table::Plain { table, pso }
        };
        let rid = match &table {
            Table::Native { words, .. } => words.gpu_address(),
            Table::Plain { table, .. } => table.gpu_resource_id(),
        };
        self.ftab.tables.insert(id, table);
        Ok(rid)
    }

    /// VFT_NEW_RENDER: a fragment table of `count` null entries (the module's layout).
    fn vft_new_render(&mut self, id: u64, pso: u64, stage: u32, count: u32) -> Res<u64> {
        if stage != 1 {
            return Err(format!("stage {stage}: only fragment function tables (1)"));
        }
        if !cfg!(feature = "native-agx") {
            return Err(NATIVE_ONLY.into());
        }
        if !self.ftab.linked.contains_key(&pso) || self.rps(pso)?.native_fragment_functions().is_none() {
            return Err(format!("render pipeline state {pso:#x} has no fragment linked functions"));
        }
        let length = 8 + 8 * u64::from(count);
        let words = own_buffer(&self.device, length)?;
        let base = words.contents().ok_or("table words are not mapped")?;
        let header = words.gpu_address().wrapping_add(8).wrapping_sub(256);
        // SAFETY: the buffer's own Shared memory, `length` bytes from its mapping, 8-byte aligned.
        unsafe {
            base.as_ptr().write_bytes(0, length as usize);
            base.as_ptr().cast::<u64>().write_volatile(header.to_le());
        }
        let rid = words.gpu_address();
        self.ftab.tables.insert(id, Table::Native { words, pso, count, render: true });
        Ok(rid)
    }

    /// The index of linked function `f` of state `pso`: the same object, or a function of the same
    /// name and library (`functionHandleWithFunction:` takes any function object).
    pub(super) fn linked_index(&self, pso: u64, f: u64) -> Option<usize> {
        let linked = self.ftab.linked.get(&pso)?;
        linked.iter().position(|&g| g == f).or_else(|| {
            let want = self.func_src.get(&f)?;
            linked.iter().position(|g| self.func_src.get(g) == Some(want))
        })
    }

    fn vft_set(&mut self, id: u64, first: u32, functions: &[u64]) -> Res<()> {
        let table = self.ftab.tables.get(&id).ok_or_else(|| format!("no function table {id:#x}"))?;
        match table {
            Table::Native { words, pso, count, render } => {
                if u64::from(first) + functions.len() as u64 > u64::from(*count) {
                    return Err("function table range".into());
                }
                let addresses = if *render {
                    self.rps(*pso)?.native_fragment_functions()
                } else {
                    self.pso(*pso)?.native_function_addresses()
                };
                let addresses = addresses.ok_or("not a native state")?;
                // a fragment table's entries follow its header word
                let start = if *render { 8 } else { 0 };
                let mut entries = Vec::with_capacity(functions.len());
                for &f in functions {
                    // Metal's nil handle (and a function the state does not link) is a null entry.
                    let at = if f == 0 { None } else { self.linked_index(*pso, f) };
                    entries.push(at.and_then(|i| addresses.get(i).copied()).unwrap_or(0));
                }
                let base = words.contents().ok_or("table words are not mapped")?;
                for (i, entry) in entries.into_iter().enumerate() {
                    // SAFETY: inside the table's words (checked above), 8-byte aligned at a
                    // block's start; a dispatch reads each entry whole.
                    unsafe {
                        let at = base.as_ptr().add(start + 8 * (first as usize + i)).cast::<u64>();
                        at.write_volatile(entry.to_le());
                    }
                }
                Ok(())
            }
            Table::Plain { table, pso } => {
                let p = self.pso(*pso)?;
                let mut handles = Vec::with_capacity(functions.len());
                for &f in functions {
                    handles.push(if f == 0 { None } else { p.function_handle(&self.linked_function(f)?) });
                }
                table.set_functions(&handles, first).map_err(err("set_functions"))
            }
        }
    }

    /// C_CS_VFT {u64 table, u32 index}: `setVisibleFunctionTable:atBufferIndex:`.
    pub(super) fn cs_vft(&self, enc: &mut ComputeCommandEncoder, c: &mut Rd) -> Res<()> {
        let (id, index) = (c.u64(), c.u32());
        let e = |e: metal2vulkan_runtime::Error| e.to_string();
        match self.ftab.tables.get(&id) {
            None if id == 0 => enc.set_buffer(None, 0, index).map_err(e),
            None => Err(format!("no function table {id:#x}")),
            Some(Table::Native { words, render: false, .. }) => enc.set_buffer(Some(words), 0, index).map_err(e),
            Some(Table::Native { render: true, .. }) => Err(format!("{id:#x} is a fragment function table")),
            Some(Table::Plain { table, .. }) => enc.set_visible_function_table(Some(table), index).map_err(e),
        }
    }

    /// C_RE_VFT {u64 table, u32 stage, u32 index}: `setFragmentVisibleFunctionTable:atBufferIndex:`,
    /// the table's words bound as fragment buffer `index` at offset 0.
    pub(super) fn re_vft(&self, enc: &mut RenderCommandEncoder, c: &mut Rd) -> Res<()> {
        let (id, stage, index) = (c.u64(), c.u32(), c.u32());
        if c.short {
            return Err("truncated C_RE_VFT".into());
        }
        if stage != 1 {
            return Err(format!("stage {stage}: only fragment function tables (1)"));
        }
        if KNOBS.log_passes {
            eprintln!("mtlvk:   function table {id:#x} stage {stage} index {index}");
        }
        // (the debug record of bound wire buffers: the slot no longer holds one)
        BOUND.with(|m| m.borrow_mut().remove(&(stage, index)));
        let e = |e: metal2vulkan_runtime::Error| e.to_string();
        match self.ftab.tables.get(&id) {
            None if id == 0 => enc.set_fragment_buffer(None, 0, index).map_err(e),
            None => Err(format!("no function table {id:#x}")),
            Some(Table::Native { words, render: true, .. }) => enc.set_fragment_buffer(Some(words), 0, index).map_err(e),
            Some(_) => Err(format!("{id:#x} is not a fragment function table")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `vkmtl_linked` block as metalhostd writes it (vk_put_linked in host/metalhostd/vkmtl.m).
    fn block(functions: &[u64], private: &[u64], binary: &[u64], groups: &[(&str, &[u64])]) -> Vec<u8> {
        let mut w = Wr::default();
        w.u32(functions.len() as u32).u32(private.len() as u32).u32(binary.len() as u32).u32(groups.len() as u32);
        for &f in functions.iter().chain(private).chain(binary) {
            w.u64(f);
        }
        for (name, members) in groups {
            w.u32(members.len() as u32).u32(name.len() as u32).bytes(name.as_bytes());
            for &f in *members {
                w.u64(f);
            }
        }
        w.0
    }

    #[test]
    fn linked_block_reads_every_list_in_table_order() {
        let b = block(&[1, 2], &[3], &[4], &[("g", &[1, 4])]);
        let mut r = Rd::new(&b);
        let l = Linked::read(&mut r).unwrap();
        assert_eq!(r.at, b.len());
        assert_eq!((l.functions.clone(), l.private.clone(), l.binary.clone()), (vec![1, 2], vec![3], vec![4]));
        assert_eq!(l.groups, vec![("g".to_string(), vec![1, 4])]);
        assert_eq!(l.table(), vec![1, 2, 4]);
        assert!(!l.is_empty());
        // what follows the block (CPS_LINK's stage input) is left to the caller
        let mut tail = b.clone();
        tail.extend_from_slice(&[9; 8]);
        let mut r = Rd::new(&tail);
        Linked::read(&mut r).unwrap();
        assert_eq!(r.at, b.len());
    }

    #[test]
    fn linked_block_refuses_truncation_nil_duplicates_and_overflow() {
        let b = block(&[1, 2], &[], &[], &[]);
        assert!(Linked::read(&mut Rd::new(&b[..b.len() - 1])).is_err());
        assert!(Linked::read(&mut Rd::new(&block(&[1, 0], &[], &[], &[]))).is_err());
        assert!(Linked::read(&mut Rd::new(&block(&[1], &[], &[], &[("g", &[1]), ("g", &[1])]))).is_err());
        let many: Vec<u64> = (1..=65).collect();
        assert!(Linked::read(&mut Rd::new(&block(&many, &[], &[], &[]))).is_err());
        assert!(Linked::read(&mut Rd::new(&block(&[], &[], &[], &[]))).unwrap().is_empty());
    }
}
