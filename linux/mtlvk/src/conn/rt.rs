//! Triangle, bounding-box and instance acceleration structures, and intersection function tables,
//! for compute: native, and plain where the translator lowers ray queries (`accel_refusal`). The AS
//! encoder is a wire scope: the runtime records its commands directly, outside render, compute and
//! blit encoders.
use super::*;
use ash::vk;
use metal2vulkan_runtime::{
    AccelerationStructure, AccelerationStructureDescriptor, BoundingBoxGeometry, InstanceGeometry, TriangleGeometry,
    ACCELERATION_STRUCTURE_ALIGNMENT,
};

/// Why this mtlvk makes no acceleration structures on `device`, or None where it makes them. HELLO
/// offers FEATURE_AS (metalhostd's `supportsRaytracing`) exactly where this is None, so an app is
/// told ray tracing is there only where a kernel can use it: the native build where the device
/// enabled acceleration structures, a plain build only where the translator also lowers a kernel's
/// intersections (`Device::lowers_ray_queries`).
pub(super) fn accel_refusal(device: &Device) -> Option<&'static str> {
    if !device.supports_ray_tracing() {
        return Some(if cfg!(feature = "ray-tracing-test") {
            "the Vulkan device offers no VK_KHR_acceleration_structure with its accelerationStructure feature"
        } else {
            "this mtlvk makes no ray tracing state: only a test build (the ray-tracing-test feature) does"
        });
    }
    if !cfg!(feature = "native-agx") && !device.lowers_ray_queries() {
        return Some(
            "no plain ray-query lowering on this device: the translator's profile lacks rayQuery \
             (the runtime enables no VK_KHR_ray_query), so no kernel could intersect it",
        );
    }
    None
}

fn end(r: &Rd) -> Res<()> {
    if r.short || r.at != r.b.len() {
        return Err("bad acceleration structure record length".into());
    }
    Ok(())
}

fn binding(r: &mut Rd) -> Res<(u64, u32)> {
    let (id, index) = (r.u64(), r.u32());
    // Some command writers round the 12-byte payload up to a whole pair of u64s.
    if r.b.len() == 16 && r.u32() != 0 {
        return Err("nonzero AS binding padding".into());
    }
    end(r)?;
    if index >= 31 {
        return Err(format!("invalid AS buffer index {index}"));
    }
    Ok((id, index))
}

#[derive(Debug, PartialEq)]
enum Header {
    /// usage, geometry count: 64 bytes per geometry follow.
    Triangles(u32, u32),
    /// usage, geometry count: 40 bytes per geometry follow.
    Boxes(u32, u32),
    Instances {
        usage: u32, count: u32, buffer: u64, offset: u64, stride: u64, user_id: bool, structures: u32,
    },
}

/// Descriptor kinds (vkmtl_proto.h): 1 triangles, 2 bounding boxes, 3 instances.
fn descriptor_header(r: &mut Rd) -> Res<Header> {
    let kind = r.u32();
    if !matches!(kind, 1..=3) {
        return Err(format!("unsupported acceleration structure kind {kind}"));
    }
    let (usage, count, reserved) = (r.u32(), r.u32(), r.u32());
    if r.short || reserved != 0 || count == 0 {
        return Err("invalid acceleration structure descriptor header".into());
    }
    if kind != 3 {
        let size = if kind == 1 { 64 } else { 40 };
        if r.b.len() - r.at != count as usize * size {
            return Err("invalid acceleration structure descriptor length".into());
        }
        return Ok(if kind == 1 { Header::Triangles(usage, count) } else { Header::Boxes(usage, count) });
    }
    let (buffer, offset, stride) = (r.u64(), r.u64(), r.u64());
    let (ty, structures) = (r.u32(), r.u32());
    if r.short || ty > 1 || structures == 0 || r.b.len() - r.at != structures as usize * 8 {
        return Err("invalid or unsupported instance descriptor".into());
    }
    Ok(Header::Instances { usage, count, buffer, offset, stride, user_id: ty == 1, structures })
}

/// `MTLIntersectionFunctionTable` (requests 38-40). The table of a kernel with linked native
/// intersection functions (a test driver's IF3) is a buffer its launch program reads: E, 16 bytes in,
/// holds each function's address, then the 31 buffer arguments' addresses. The two words before E
/// are the buffer array's address and the function count, where Apple's runtime reads them
/// (tests/metal/native/rt_layout.md, "Linked intersection functions"). The table of any other
/// pipeline keeps what the application set, and binding it is refused: no driver path runs it.
pub(super) struct IntersectionTable {
    pso: u64,
    words: Option<Buffer>,
    /// The address of each function by slot (0: nil).
    functions: Vec<u64>,
    /// Each buffer argument's buffer.
    buffers: HashMap<u32, Buffer>,
}

impl IntersectionTable {
    fn write(&self, index: usize, value: u64) -> Res<()> {
        let Some(words) = &self.words else { return Ok(()) };
        let base = words.contents().ok_or("unmapped intersection function table")?;
        if index >= words.length() as usize / 8 {
            return Err("intersection function table index".into());
        }
        // SAFETY: own_buffer returns the beginning of a Shared block, and
        // the complete 8-byte word is inside its allocation.
        unsafe { base.as_ptr().cast::<u64>().add(index).write_volatile(value.to_le()) };
        Ok(())
    }
}

const MAX_IFT_FUNCTIONS: u32 = 1 << 16;
/// Intersection functions take buffer arguments 0..30, like kernels.
const IFT_BUFFERS: u32 = 31;

impl State {
    pub(super) fn ift_request(&mut self, op: u32, r: &mut Rd) -> Vec<u8> {
        let mut w = Wr::default();
        let done = match op {
            IFT_NEW => {
                let (id, pso, count, zero) = (r.u64(), r.u64(), r.u32(), r.u32());
                end(r).and_then(|_| self.ift_new(id, pso, count, zero))
            }
            IFT_SET => {
                let (id, first, count) = (r.u64(), r.u32(), r.u32());
                let functions: Vec<u64> = (0..count.min(MAX_IFT_FUNCTIONS)).map(|_| r.u64()).collect();
                end(r).and_then(|_| self.ift_set(id, first, count, &functions)).map(|_| 0)
            }
            IFT_SET_BUFFER => {
                let (id, buffer, offset, index, zero) = (r.u64(), r.u64(), r.u64(), r.u32(), r.u32());
                end(r).and_then(|_| self.ift_set_buffer(id, buffer, offset, index, zero)).map(|_| 0)
            }
            _ => unreachable!("ift_request takes requests 38-40"),
        };
        match done {
            Ok(rid) => {
                w.i32(0).u32(0);
                if op == IFT_NEW {
                    w.u64(rid);
                }
            }
            Err(e) => {
                eprintln!("mtlvk: {}intersection function table request {op}: {e}", super::refusal());
                w.i32(-1).u32(0);
                if op == IFT_NEW {
                    w.u64(0);
                }
            }
        }
        w.0
    }

    /// The table's gpuResourceID: E, or 0 for a table no driver path runs.
    fn ift_new(&mut self, id: u64, pso: u64, count: u32, zero: u32) -> Res<u64> {
        let p = self.pso(pso)?;
        if id == 0 || zero != 0 || count > MAX_IFT_FUNCTIONS || self.objs.contains_key(&id)
            || self.ftab.intersection.contains_key(&id)
        {
            return Err("invalid intersection function table id or function count".into());
        }
        if p.native_intersection_table().is_none() {
            let table = IntersectionTable { pso, words: None, functions: vec![0; count as usize], buffers: HashMap::new() };
            self.ftab.intersection.insert(id, table);
            return Ok(0);
        }
        if p.native_function_addresses().map(<[u64]>::len) != Some(count as usize) {
            return Err("intersection table count must match the linked native functions".into());
        }
        let len = 8 * u64::from(2 + count + IFT_BUFFERS);
        let words = own_buffer(&self.device, len)?;
        let address = words.gpu_address() + 16;
        let base = words.contents().ok_or("unmapped intersection function table")?;
        // SAFETY: the fresh Shared allocation has exactly len usable bytes.
        unsafe { base.as_ptr().write_bytes(0, len as usize) };
        let table = IntersectionTable { pso, words: Some(words), functions: vec![0; count as usize], buffers: HashMap::new() };
        table.write(0, address + 8 * u64::from(count))?;
        table.write(1, u64::from(count))?;
        self.ftab.intersection.insert(id, table);
        Ok(address)
    }

    fn ift_set(&mut self, id: u64, first: u32, count: u32, functions: &[u64]) -> Res<()> {
        let table = self.ftab.intersection.get(&id).ok_or_else(|| format!("no intersection function table {id:#x}"))?;
        let at = first as usize;
        if count as usize != functions.len() || at + functions.len() > table.functions.len() {
            return Err("intersection function table range".into());
        }
        // A handle comes from the table's own pipeline state: one of its linked functions.
        let addresses = self.pso(table.pso)?.native_function_addresses().filter(|_| table.words.is_some());
        let entries = functions.iter().map(|&f| {
            if f == 0 {
                return Ok(0);
            }
            let linked = self.linked_index(table.pso, f);
            linked.and_then(|i| addresses.map_or(Some(f), |a| a.get(i).copied()))
                .ok_or_else(|| format!("function {f:#x} is not linked into the table's pipeline state"))
        }).collect::<Res<Vec<_>>>()?;
        let table = self.ftab.intersection.get_mut(&id).expect("checked above");
        for (i, &address) in entries.iter().enumerate() {
            table.write(2 + at + i, address)?;
        }
        table.functions[at..at + entries.len()].copy_from_slice(&entries);
        Ok(())
    }

    fn ift_set_buffer(&mut self, id: u64, buffer: u64, offset: u64, index: u32, zero: u32) -> Res<()> {
        if zero != 0 || index >= IFT_BUFFERS {
            return Err(format!("invalid intersection function table buffer index {index}"));
        }
        let binding = if buffer != 0 {
            let b = self.buf(buffer)?;
            if offset > b.length() {
                return Err("intersection function table buffer offset past the end".into());
            }
            Some(b.clone())
        } else {
            None
        };
        let table = self
            .ftab
            .intersection
            .get_mut(&id)
            .ok_or_else(|| format!("no intersection function table {id:#x}"))?;
        let word = 2 + table.functions.len() + index as usize;
        if let Some(b) = binding {
            table.write(word, b.gpu_address() + offset)?;
            table.buffers.insert(index, b);
        } else {
            table.write(word, 0)?;
            table.buffers.remove(&index);
        }
        Ok(())
    }

    /// C_CS_IFT {u64 table, u32 index}: `setIntersectionFunctionTable:atBufferIndex:`. 0 unbinds.
    pub(super) fn bind_ift(&self, enc: &mut ComputeCommandEncoder, r: &mut Rd) -> Res<()> {
        let (id, index) = binding(r)?;
        if id == 0 {
            return enc.set_buffer(None, 0, index).map_err(err("intersection function table binding"));
        }
        let table = self.ftab.intersection.get(&id).ok_or_else(|| format!("no intersection function table {id:#x}"))?;
        let p = self.pso(table.pso)?;
        let (Some(words), Some((slot, mut required))) = (&table.words, p.native_intersection_table()) else {
            return Err("intersection function tables need linked native intersection functions (rt_layout.md)".into());
        };
        if slot != index || p.native_function_addresses() != Some(&table.functions[..]) {
            return Err("unbound or mismatched intersection function table".into());
        }
        for (&i, b) in &table.buffers {
            required &= !(1 << i);
            enc.use_resource(Resource::Buffer(b), ResourceUsage::READ).map_err(err("intersection buffer"))?;
        }
        if required != 0 {
            return Err(format!("unbound intersection function buffer {}", required.trailing_zeros()));
        }
        enc.set_native_intersection_table(p, words, index).map_err(err("intersection function table binding"))
    }

    fn accel(&self, id: u64) -> Res<&AccelerationStructure> {
        match self.objs.get(&id) {
            Some(Obj::Accel(a)) => Ok(a),
            _ => Err(format!("no acceleration structure {id:#x}")),
        }
    }

    fn accel_desc(&self, r: &mut Rd) -> Res<AccelerationStructureDescriptor> {
        let (boxed, usage, count) = match descriptor_header(r)? {
            Header::Triangles(usage, count) => (false, usage, count),
            Header::Boxes(usage, count) => (true, usage, count),
            Header::Instances { usage, count, buffer, offset, stride, user_id, structures } => {
                let buffer = self.buf(buffer)?.clone();
                let structures = (0..structures).map(|_| self.accel(r.u64()).cloned()).collect::<Res<Vec<_>>>()?;
                let instances = InstanceGeometry { buffer, offset, stride, count, user_id, structures };
                return Ok(AccelerationStructureDescriptor {
                    usage,
                    geometries: Vec::new(),
                    boxes: Vec::new(),
                    instances: Some(instances),
                });
            }
        };
        let mut geometries = Vec::with_capacity(count as usize);
        let mut boxes = Vec::new();
        if boxed {
            for _ in 0..count {
                let (buffer, offset, stride) = (r.u64(), r.u64(), r.u64());
                let (box_count, flags, ift, reserved) = (r.u32(), r.u32(), r.u32(), r.u32());
                if flags & !3 != 0 || reserved != 0 {
                    return Err(format!("unsupported bounding-box flags {flags:#x}"));
                }
                boxes.push(BoundingBoxGeometry {
                    buffer: self.buf(buffer)?.clone(),
                    offset,
                    stride,
                    count: box_count,
                    opaque: flags & 1 != 0,
                    intersection_function_table_offset: ift,
                });
            }
            return Ok(AccelerationStructureDescriptor { usage, geometries, boxes, instances: None });
        }
        for _ in 0..count {
            let (vertex, vertex_offset, vertex_stride) = (r.u64(), r.u64(), r.u64());
            let (format, index_type, index, offset) = (r.u32(), r.u32(), r.u64(), r.u64());
            let (triangle_count, flags, ift, reserved) = (r.u32(), r.u32(), r.u32(), r.u32());
            if ift != 0 {
                return Err("intersection function tables unsupported".into());
            }
            if format != 30 || flags & !3 != 0 || reserved != 0 {
                return Err(format!("unsupported triangle format {format} or flags {flags:#x}"));
            }
            let index = match index_type {
                0 => Some((self.buf(index)?.clone(), offset, vk::IndexType::UINT16)),
                1 => Some((self.buf(index)?.clone(), offset, vk::IndexType::UINT32)),
                u32::MAX => None,
                _ => return Err(format!("unsupported triangle index type {index_type}")),
            };
            geometries.push(TriangleGeometry {
                vertex: self.buf(vertex)?.clone(),
                vertex_offset,
                vertex_stride,
                vertex_format: vk::Format::R32G32B32_SFLOAT,
                index,
                triangle_count,
                opaque: flags & 1 != 0,
                // Duplicate invocation permission has no effect without intersection callbacks.
                intersection_function_table_offset: ift,
            });
        }
        Ok(AccelerationStructureDescriptor { usage, geometries, boxes, instances: None })
    }

    fn accel_new(&mut self, r: &mut Rd) -> Res<u64> {
        let (id, size) = (r.u64(), r.u64());
        end(r)?;
        if crate::hang::is_lost() {
            return Err("acceleration structures unavailable: the device is lost".into());
        }
        if let Some(why) = accel_refusal(&self.device) {
            return Err(format!("acceleration structures unavailable: {why}"));
        }
        if id == 0 || self.objs.contains_key(&id) || size == 0 || size > metal2vulkan_runtime::MAX_BUFFER_LENGTH {
            return Err("invalid AS id or size".into());
        }
        let block = self
            .device
            .take_block(MemoryClass::Private, size + ACCELERATION_STRUCTURE_ALIGNMENT)
            .map_err(err("AS block"))?;
        let base = block.gpu_address.ok_or("missing AS block address")?;
        let offset = base.wrapping_neg() & (ACCELERATION_STRUCTURE_ALIGNMENT - 1);
        let buffer = self.device.new_buffer(block.id, offset, size, None).map_err(err("AS buffer"))?;
        let accel = self.device.new_acceleration_structure(buffer).map_err(err("AS creation"))?;
        let address = accel.gpu_address();
        self.objs.insert(id, Obj::Accel(accel));
        Ok(address)
    }

    pub(super) fn accel_request(&mut self, op: u32, r: &mut Rd) -> Vec<u8> {
        let mut reply = Wr::default();
        match op {
            AS_SIZES => {
                let sizes = self
                    .accel_desc(r)
                    .and_then(|desc| self.device.acceleration_structure_sizes(&desc).map_err(err("AS sizes")))
                    .unwrap_or_else(|e| {
                        eprintln!("mtlvk: AS_SIZES: {e}");
                        Default::default()
                    });
                reply.u64(sizes.size).u64(sizes.build_scratch).u64(sizes.refit_scratch);
            }
            AS_NEW => match self.accel_new(r) {
                Ok(address) => {
                    reply.i32(0).u32(0).u64(address);
                }
                Err(e) => {
                    eprintln!("mtlvk: {}AS_NEW: {e}", super::refusal());
                    reply.i32(-1).u32(0).u64(0);
                }
            },
            AS_RESOURCE_ID => {
                let id = r.u64();
                let value = end(r)
                    .and_then(|_| self.accel(id))
                    .ok()
                    .and_then(AccelerationStructure::resource_id);
                reply.u64(u64::from(value.unwrap_or(0)));
            }
            _ => unreachable!(),
        }
        reply.0
    }

    pub(super) fn accel_command(&self, cb: &CommandBuffer, enc: &mut Enc, kind: u32, r: &mut Rd) -> Res<()> {
        if kind == C_AS_BEGIN {
            end(r)?;
            if matches!(enc, Enc::Accel) {
                return Err("nested AS encoder".into());
            }
            enc.end()?;
            *enc = Enc::Accel;
            return Ok(());
        }
        if !matches!(enc, Enc::Accel) {
            return Err(format!("AS command {kind} outside an AS encoder"));
        }
        match kind {
            C_AS_BUILD | C_AS_REFIT => {
                let first = self.accel(r.u64())?;
                let dst = if kind == C_AS_REFIT { r.u64() } else { 0 };
                let scratch = self.buf(r.u64())?;
                let off = r.u64();
                let desc = self.accel_desc(r)?;
                if kind == C_AS_BUILD {
                    cb.encode_build_acceleration_structure(first, &desc, scratch, off)
                        .map_err(err("AS build"))
                } else {
                    let dst = if dst == 0 { None } else { Some(self.accel(dst)?) };
                    cb.encode_refit_acceleration_structure(first, dst, &desc, scratch, off)
                        .map_err(err("AS refit"))
                }
            }
            C_AS_COPY => {
                let (src, dst) = (r.u64(), r.u64());
                end(r)?;
                cb.encode_copy_acceleration_structure(self.accel(src)?, self.accel(dst)?)
                    .map_err(err("AS copy"))
            }
            C_AS_END => {
                end(r)?;
                *enc = Enc::None;
                Ok(())
            }
            _ => unreachable!(),
        }
    }

    pub(super) fn bind_accel(&self, enc: &mut ComputeCommandEncoder, r: &mut Rd) -> Res<()> {
        let (id, index) = binding(r)?;
        let buffer = if id == 0 { None } else { Some(self.accel(id)?.buffer()) };
        enc.set_buffer(buffer, 0, index).map_err(err("AS binding"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_binding_has_a_u32_index() {
        let mut wire = Wr::default();
        wire.u64(42).u32(30);
        assert_eq!(binding(&mut Rd::new(&wire.0)).unwrap(), (42, 30));
        assert!(binding(&mut Rd::new(&wire.0[..11])).is_err());
        wire.u32(0);
        assert_eq!(binding(&mut Rd::new(&wire.0)).unwrap(), (42, 30));
        wire.0[12] = 1;
        assert!(binding(&mut Rd::new(&wire.0)).is_err());
        wire.0[8] = 31;
        assert!(binding(&mut Rd::new(&wire.0[..12])).is_err());
        assert_eq!(binding(&mut Rd::new(&[0; 12])).unwrap(), (0, 0));
    }

    #[test]
    fn ift_requests_are_exactly_framed() {
        let mut wire = Wr::default();
        wire.u64(7).u64(9).u32(2).u32(0);
        let mut r = Rd::new(&wire.0);
        assert_eq!((r.u64(), r.u64(), r.u32(), r.u32()), (7, 9, 2, 0));
        assert!(end(&r).is_ok());
        let mut r = Rd::new(&wire.0[..20]);
        let _ = (r.u64(), r.u64(), r.u32(), r.u32());
        assert!(end(&r).is_err());
    }

    #[test]
    fn as_encoder_requires_an_explicit_end() {
        assert!(Enc::Accel.end().is_err());
        assert!(Enc::None.end().is_ok());
    }

    #[test]
    fn as_descriptor_is_exactly_framed() {
        let mut wire = Wr::default();
        wire.u32(1).u32(7).u32(2).u32(0).bytes(&[0; 128]);
        assert_eq!(descriptor_header(&mut Rd::new(&wire.0)).unwrap(), Header::Triangles(7, 2));
        assert!(descriptor_header(&mut Rd::new(&wire.0[..143])).is_err());
        wire.u32(0);
        assert!(descriptor_header(&mut Rd::new(&wire.0)).is_err());
        let mut boxes = Wr::default();
        boxes.u32(2).u32(0).u32(2).u32(0).bytes(&[0; 80]);
        assert_eq!(descriptor_header(&mut Rd::new(&boxes.0)).unwrap(), Header::Boxes(0, 2));
        assert!(descriptor_header(&mut Rd::new(&boxes.0[..95])).is_err());
        for kind in [0u32, 4] {
            wire.0[..4].copy_from_slice(&kind.to_le_bytes());
            let mut r = Rd::new(&wire.0);
            assert!(descriptor_header(&mut r).is_err());
            assert_eq!(r.at, 4);
        }
    }

    #[test]
    fn instance_header_counts_blas_handles_separately() {
        let mut wire = Wr::default();
        wire.u32(3).u32(1).u32(2).u32(0).u64(7).u64(64).u64(80).u32(1).u32(1).u64(9);
        let mut r = Rd::new(&wire.0);
        assert_eq!(descriptor_header(&mut r).unwrap(), Header::Instances {
            usage: 1, count: 2, buffer: 7, offset: 64, stride: 80, user_id: true, structures: 1,
        });
        assert_eq!(r.u64(), 9);
        end(&r).unwrap();
        for n in 0..wire.0.len() {
            assert!(descriptor_header(&mut Rd::new(&wire.0[..n])).is_err());
        }
        for (at, byte) in [(12, 1), (40, 2), (44, 0), (44, 2)] {
            let mut bad = wire.0.clone();
            bad[at] = byte;
            assert!(descriptor_header(&mut Rd::new(&bad)).is_err());
        }
        wire.0[40] = 0;
        assert!(matches!(descriptor_header(&mut Rd::new(&wire.0)), Ok(Header::Instances { user_id: false, .. })));
        wire.u32(0);
        assert!(descriptor_header(&mut Rd::new(&wire.0)).is_err());
    }
}
