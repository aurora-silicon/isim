//! x86Sim: buffers bound with an attribute stride, wire commands 85-90 (`proto.rs`): Metal 3.1's
//! `setBuffer:offset:attributeStride:atIndex:` (compute) and `setVertexBuffer:offset:attributeStride:atIndex:`, their
//! offset and bytes forms, and what Metal 4 argument tables' `setAddress:attributeStride:atIndex:` become in the
//! simulator's client. The stride is what a layout of `MTLBufferLayoutStrideDynamic` fetches at, so the runtime gets it
//! with the bind (`*_with_attribute_stride`); dropping it would fetch every element at stride 0.
//!
//! An indirect command buffer that inherits the encoder's buffers is put back from `Shadow`: each handler answers the
//! plain command its bind amounts to, and a compute encoder's shadow also keeps the stride (`Shadow::compute_stride`),
//! so a kernel bind an execution overwrote is put back with it, for the dispatches after it. The runtime refuses an
//! indirect draw through a dynamic-stride layout, so the stride an execution leaves out is never one it would read.
use super::*;

impl State {
    /// A compute encoder's strided bind; answers the plain command for `Shadow`.
    pub(super) fn compute_stride(&self, enc: &mut ComputeCommandEncoder, kind: u32, c: &mut Rd) -> Res<(u32, Vec<u8>)> {
        let e = |e: metal2vulkan_runtime::Error| e.to_string();
        let plain = match kind {
            C_CS_BUFFER_STRIDE => {
                let (b, off, stride, index, _) = (c.u64(), c.u64(), c.u64(), c.u32(), c.u32());
                let buf = if b == 0 { None } else { Some(self.buf(b)?) };
                enc.set_buffer_with_attribute_stride(buf, off, stride, index).map_err(e)?;
                (C_CS_BUFFER, Wr::default().u64(b).u64(off).u32(index).u32(0).0.clone())
            }
            C_CS_BUFFER_OFFSET_STRIDE => {
                let (off, stride, index, _) = (c.u64(), c.u64(), c.u32(), c.u32());
                enc.set_buffer_offset_with_attribute_stride(off, stride, index).map_err(e)?;
                (C_CS_BUFFER_OFFSET, Wr::default().u64(off).u32(index).u32(0).0.clone())
            }
            C_CS_BYTES_STRIDE => {
                let (stride, index, len) = (c.u64(), c.u32(), c.u32());
                let bytes = c.bytes(len as usize);
                self.reach_in_bytes(bytes);
                enc.set_bytes_with_attribute_stride(bytes, stride, index).map_err(e)?;
                (C_CS_BYTES, Wr::default().u32(index).u32(len).bytes(bytes).0.clone())
            }
            k => return Err(format!("not a strided compute bind: {k}")),
        };
        if c.short {
            return Err(format!("truncated command {kind}"));
        }
        Ok(plain)
    }

    /// A render encoder's strided bind (vertex stage: Metal has no other); answers the plain command for `Shadow`.
    pub(super) fn render_stride(&self, enc: &mut RenderCommandEncoder, kind: u32, c: &mut Rd) -> Res<(u32, Vec<u8>)> {
        let e = |e: metal2vulkan_runtime::Error| e.to_string();
        let plain = match kind {
            C_RE_BUFFER_STRIDE => {
                let (b, off, stride, index, _) = (c.u64(), c.u64(), c.u64(), c.u32(), c.u32());
                BOUND.with(|m| {
                    m.borrow_mut().insert((0, index), (b, off));
                });
                if KNOBS.log_passes {
                    eprintln!("mtlvk:   buffer {b:#x} +{off} stride {stride} stage 0 index {index}");
                }
                let buf = if b == 0 { None } else { Some(self.buf(b)?) };
                enc.set_vertex_buffer_with_attribute_stride(buf, off, stride, index).map_err(e)?;
                (C_RE_BUFFER, Wr::default().u64(b).u64(off).u32(0).u32(index).0.clone())
            }
            C_RE_BUFFER_OFFSET_STRIDE => {
                let (off, stride, index, _) = (c.u64(), c.u64(), c.u32(), c.u32());
                BOUND.with(|m| {
                    if let Some(e) = m.borrow_mut().get_mut(&(0, index)) {
                        e.1 = off;
                    }
                });
                enc.set_vertex_buffer_offset_with_attribute_stride(off, stride, index).map_err(e)?;
                (C_RE_BUFFER_OFFSET, Wr::default().u64(off).u32(0).u32(index).0.clone())
            }
            C_RE_BYTES_STRIDE => {
                let (stride, index, len) = (c.u64(), c.u32(), c.u32());
                let bytes = c.bytes(len as usize);
                self.reach_in_bytes(bytes);
                enc.set_vertex_bytes_with_attribute_stride(bytes, stride, index).map_err(e)?;
                (C_RE_BYTES, Wr::default().u32(0).u32(index).u32(len).u32(0).bytes(bytes).0.clone())
            }
            k => return Err(format!("not a strided render bind: {k}")),
        };
        if c.short {
            return Err(format!("truncated command {kind}"));
        }
        Ok(plain)
    }
}
