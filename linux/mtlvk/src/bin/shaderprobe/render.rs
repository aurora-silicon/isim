//! Render through the test ICD or a stock reference, then check every pixel.
use super::{command, submit, symbol, Result, USAGE};
use ash::{ext::shader_object, vk};
use std::{fs, time::Instant};

const STAGES: [vk::ShaderStageFlags; 2] = [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT];
const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
const SAMPLES: vk::SampleCountFlags = vk::SampleCountFlags::TYPE_1;
const W: u32 = 128;
const H: u32 = 96;
const BYTES: u64 = (W * H * 4) as u64;

unsafe fn shaders(
    dev: &ash::Device,
    api: &shader_object::Device,
    args: &[String],
    ranges: &[vk::PushConstantRange],
    sets: &[vk::DescriptorSetLayout],
) -> Result<[vk::ShaderEXT; 2]> {
    let mode = args[0]
        .strip_suffix("-color")
        .or_else(|| args[0].strip_suffix("-quad"))
        .or_else(|| args[0].strip_suffix("-clear"))
        .unwrap_or(&args[0]);
    let (icd, v, f) = match args {
        [_, icd, v, f] if mode == "render" => (Some(icd), v, f),
        [_, v, f] if mode == "render-ref" || mode == "render-replay" => (None, v, f),
        _ => return Err(USAGE.into()),
    };
    let vs = fs::read(v)?;
    let fs = fs::read(f)?;
    let mut handles = [vk::ShaderEXT::null(); 2];
    let start = Instant::now();
    if let Some(icd) = icd {
        type Import =
            unsafe extern "C" fn(vk::Device, *const u8, usize, *const u8, usize, *mut vk::ShaderEXT) -> vk::Result;
        let import = std::mem::transmute::<*mut libc::c_void, Import>(symbol(icd, c"isim_import_render")?);
        import(
            dev.handle(),
            vs.as_ptr(),
            vs.len(),
            fs.as_ptr(),
            fs.len(),
            handles.as_mut_ptr(),
        )
        .result()?;
    } else {
        let kind = if mode == "render-ref" {
            vk::ShaderCodeTypeEXT::SPIRV
        } else {
            vk::ShaderCodeTypeEXT::BINARY
        };
        for (i, input) in [&vs, &fs].into_iter().enumerate() {
            let mut aligned = vec![0u128; input.len().div_ceil(16)];
            let bytes = std::slice::from_raw_parts_mut(aligned.as_mut_ptr().cast::<u8>(), input.len());
            bytes.copy_from_slice(input);
            let info = vk::ShaderCreateInfoEXT::default()
                .stage(STAGES[i])
                .next_stage(if i == 0 {
                    STAGES[1]
                } else {
                    vk::ShaderStageFlags::empty()
                })
                .code_type(kind)
                .set_layouts(sets)
                .push_constant_ranges(ranges)
                .code(bytes)
                .name(c"main");
            handles[i] = api.create_shaders(&[info], None).map_err(|(_, e)| e)?[0];
        }
    }
    println!(
        "{} VS {} B FS {} B, create {} us",
        args[0],
        vs.len(),
        fs.len(),
        start.elapsed().as_micros()
    );
    Ok(handles)
}

unsafe fn bind(api: &shader_object::Device, cb: vk::CommandBuffer, stages: &[vk::ShaderEXT; 2]) {
    api.cmd_bind_shaders(cb, &STAGES, stages);
    api.cmd_set_vertex_input(cb, &[], &[]);
    api.cmd_set_primitive_topology(cb, vk::PrimitiveTopology::TRIANGLE_LIST);
    api.cmd_set_primitive_restart_enable(cb, false);
    api.cmd_set_viewport_with_count(
        cb,
        &[vk::Viewport::default().width(W as f32).height(H as f32).max_depth(1.0)],
    );
    api.cmd_set_rasterizer_discard_enable(cb, false);
    api.cmd_set_polygon_mode(cb, vk::PolygonMode::FILL);
    api.cmd_set_cull_mode(cb, vk::CullModeFlags::NONE);
    api.cmd_set_front_face(cb, vk::FrontFace::COUNTER_CLOCKWISE);
    api.cmd_set_depth_bias_enable(cb, false);
    api.cmd_set_rasterization_samples(cb, SAMPLES);
    api.cmd_set_sample_mask(cb, SAMPLES, &[u32::MAX]);
    api.cmd_set_alpha_to_coverage_enable(cb, false);
    api.cmd_set_depth_test_enable(cb, false);
    api.cmd_set_depth_write_enable(cb, false);
    api.cmd_set_stencil_test_enable(cb, false);
    api.cmd_set_color_blend_enable(cb, 0, &[vk::FALSE]);
    api.cmd_set_color_write_mask(cb, 0, &[vk::ColorComponentFlags::RGBA]);
}

pub(super) unsafe fn run(
    dev: &ash::Device,
    api: &shader_object::Device,
    mem: &vk::PhysicalDeviceMemoryProperties,
    family: u32,
    args: &[String],
) -> Result<()> {
    let clear = args[0].ends_with("-clear");
    let dynamic = args[0].ends_with("-color");
    let quad = args[0].ends_with("-quad");
    let color_push = [vk::PushConstantRange::default().stage_flags(STAGES[1]).size(8)];
    let quad_push = [
        vk::PushConstantRange::default().stage_flags(STAGES[0]).size(16),
        vk::PushConstantRange::default()
            .stage_flags(STAGES[1])
            .offset(16)
            .size(16),
    ];
    let ranges = if quad {
        &quad_push[..]
    } else {
        &color_push[..usize::from(dynamic)]
    };
    let combined = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
    let sets = if quad {
        Some(
            dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[vk::DescriptorSetLayoutBinding::default()
                    .descriptor_type(combined)
                    .descriptor_count(1)
                    .stage_flags(STAGES[1])]),
                None,
            )?,
        )
    } else {
        None
    };
    let stages = shaders(dev, api, args, ranges, sets.as_slice())?;
    let layout = dev.create_pipeline_layout(
        &vk::PipelineLayoutCreateInfo::default()
            .push_constant_ranges(ranges)
            .set_layouts(sets.as_slice()),
        None,
    )?;
    let extent = vk::Extent3D {
        width: W,
        height: H,
        depth: 1,
    };
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1);
    let allocate = |req: vk::MemoryRequirements, flags: vk::MemoryPropertyFlags| -> Result<vk::DeviceMemory> {
        let ty = (0..mem.memory_type_count)
            .find(|&i| {
                req.memory_type_bits & (1 << i) != 0 && mem.memory_types[i as usize].property_flags.contains(flags)
            })
            .ok_or("no compatible memory")?;
        Ok(dev.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(ty),
            None,
        )?)
    };
    let make_image = |extent, usage| -> Result<_> {
        let image = dev.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(FORMAT)
                .extent(extent)
                .mip_levels(1)
                .array_layers(1)
                .samples(SAMPLES)
                .usage(usage),
            None,
        )?;
        let gpu = allocate(
            dev.get_image_memory_requirements(image),
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        dev.bind_image_memory(image, gpu, 0)?;
        let view = dev.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(FORMAT)
                .subresource_range(range),
            None,
        )?;
        Ok((image, gpu, view))
    };
    use vk::{BufferUsageFlags as B, ImageUsageFlags as I};
    let (image, gpu, view) = make_image(extent, I::COLOR_ATTACHMENT | I::TRANSFER_SRC)?;
    // Staging and vertex data follow the readback area.
    const VERTICES: u64 = BYTES + 8 * 8 * 4;
    let size = if quad { VERTICES + 96 } else { BYTES };
    let buf = dev.create_buffer(
        &vk::BufferCreateInfo::default()
            .size(size)
            .usage(B::TRANSFER_DST | B::TRANSFER_SRC | B::VERTEX_BUFFER),
        None,
    )?;
    let host = allocate(
        dev.get_buffer_memory_requirements(buf),
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    dev.bind_buffer_memory(buf, host, 0)?;
    let output = dev.map_memory(host, 0, size, vk::MemoryMapFlags::empty())?.cast::<u8>();
    output.write_bytes(0xaa, BYTES as usize);
    let (pool, cb) = command(dev, family)?;
    dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())?;
    let attachment = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
    let copy = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
    let transition = |image, old, new, src, dst, read, write| {
        let barrier = vk::ImageMemoryBarrier::default()
            .image(image)
            .subresource_range(range)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .old_layout(old)
            .new_layout(new)
            .src_access_mask(read)
            .dst_access_mask(write);
        dev.cmd_pipeline_barrier(cb, src, dst, vk::DependencyFlags::empty(), &[], &[], &[barrier]);
    };
    use vk::{AccessFlags as A, PipelineStageFlags as P};
    transition(
        image,
        vk::ImageLayout::UNDEFINED,
        attachment,
        P::TOP_OF_PIPE,
        P::COLOR_ATTACHMENT_OUTPUT,
        A::empty(),
        A::COLOR_ATTACHMENT_WRITE,
    );
    let region = |extent| {
        vk::BufferImageCopy::default().image_extent(extent).image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1),
        )
    };
    let sampled = if quad {
        let tex_extent = vk::Extent3D {
            width: 8,
            height: 8,
            depth: 1,
        };
        let (texture, allocation, src) = make_image(tex_extent, I::TRANSFER_DST | I::SAMPLED)?;
        let upload = output.add(BYTES as usize);
        for i in 0..64 {
            upload
                .add(i * 4)
                .copy_from_nonoverlapping(texel(i as u8 % 8, i as u8 / 8).as_ptr(), 4);
        }
        let vertices: [[f32; 4]; 6] = [
            [-1., -1., 0., 0.],
            [1., -1., 1., 0.],
            [-1., 1., 0., 1.],
            [-1., 1., 0., 1.],
            [1., -1., 1., 0.],
            [1., 1., 1., 1.],
        ];
        output
            .add(VERTICES as usize)
            .copy_from_nonoverlapping(vertices.as_ptr().cast(), std::mem::size_of_val(&vertices));
        let dst = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        let read = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        transition(
            texture,
            vk::ImageLayout::UNDEFINED,
            dst,
            P::TOP_OF_PIPE,
            P::TRANSFER,
            A::empty(),
            A::TRANSFER_WRITE,
        );
        dev.cmd_copy_buffer_to_image(cb, buf, texture, dst, &[region(tex_extent).buffer_offset(BYTES)]);
        transition(
            texture,
            dst,
            read,
            P::TRANSFER,
            P::FRAGMENT_SHADER,
            A::TRANSFER_WRITE,
            A::SHADER_READ,
        );
        let sampler = dev.create_sampler(&vk::SamplerCreateInfo::default(), None)?;
        let desc_pool = dev.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&[vk::DescriptorPoolSize::default().ty(combined).descriptor_count(1)]),
            None,
        )?;
        let set = dev.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(desc_pool)
                .set_layouts(sets.as_slice()),
        )?[0];
        dev.update_descriptor_sets(
            &[vk::WriteDescriptorSet::default()
                .dst_set(set)
                .descriptor_type(combined)
                .image_info(&[vk::DescriptorImageInfo::default()
                    .sampler(sampler)
                    .image_view(src)
                    .image_layout(read)])],
            &[],
        );
        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
        Some((desc_pool, sampler, src, texture, allocation))
    } else {
        None
    };
    let color = vk::RenderingAttachmentInfo::default()
        .image_view(view)
        .image_layout(attachment)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .clear_value(vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0., 1., 0., 1.],
            },
        });
    let area = vk::Rect2D::default().extent(vk::Extent2D { width: W, height: H });
    // Overlap the rectangles to catch stale per-draw constants and incorrect ordering.
    let draws = [
        (7, 11, 109, 73, if clear { [0; 4] } else { [255, 0, 255, 255] }),
        (32, 0, 96, 41, [0, 0, 255, 255]),
        (0, 20, 58, 76, [255, 0, 0, 0]),
    ];
    let draws = &draws[..if dynamic { draws.len() } else { 1 }];
    dev.cmd_begin_rendering(
        cb,
        &vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .color_attachments(&[color]),
    );
    bind(api, cb, &stages);
    if quad {
        api.cmd_set_vertex_input(
            cb,
            &[vk::VertexInputBindingDescription2EXT::default().stride(16).divisor(1)],
            &[0, 1].map(|i| {
                vk::VertexInputAttributeDescription2EXT::default()
                    .location(i)
                    .offset(8 * i)
                    .format(vk::Format::R32G32_SFLOAT)
            }),
        );
        api.cmd_set_scissor_with_count(cb, &[area]);
        dev.cmd_bind_vertex_buffers(cb, 0, &[buf], &[VERTICES]);
        for (i, values) in [[1f32, 1., 0., 0.], [1., 0.5, 1., 1.]].into_iter().enumerate() {
            dev.cmd_push_constants(
                cb,
                layout,
                STAGES[i],
                16 * i as u32,
                &values.map(f32::to_ne_bytes).concat(),
            );
        }
        dev.cmd_draw(cb, 6, 1, 0, 0);
    } else {
        if clear {
            api.cmd_set_primitive_topology(cb, vk::PrimitiveTopology::TRIANGLE_STRIP);
        }
        for &(x, y, width, height, rgba) in draws {
            let rect = vk::Rect2D {
                offset: vk::Offset2D {
                    x: x as i32,
                    y: y as i32,
                },
                extent: vk::Extent2D { width, height },
            };
            api.cmd_set_scissor_with_count(cb, &[rect]);
            if dynamic {
                let mut halves = [0u8; 8];
                for (pair, byte) in halves.chunks_exact_mut(2).zip(rgba) {
                    pair.copy_from_slice(&if byte == 0 { 0u16 } else { 0x3c00 }.to_ne_bytes());
                }
                dev.cmd_push_constants(cb, layout, STAGES[1], 0, &halves);
            }
            dev.cmd_draw(cb, if clear { 4 } else { 3 }, 1, 0, 0);
        }
    }
    dev.cmd_end_rendering(cb);
    transition(
        image,
        attachment,
        copy,
        P::COLOR_ATTACHMENT_OUTPUT,
        P::TRANSFER,
        A::COLOR_ATTACHMENT_WRITE,
        A::TRANSFER_READ,
    );
    dev.cmd_copy_image_to_buffer(cb, image, copy, buf, &[region(extent)]);
    dev.cmd_pipeline_barrier(
        cb,
        P::TRANSFER,
        P::HOST,
        vk::DependencyFlags::empty(),
        &[vk::MemoryBarrier::default()
            .src_access_mask(A::TRANSFER_WRITE)
            .dst_access_mask(A::HOST_READ)],
        &[],
        &[],
    );
    submit(dev, family, cb)?;
    let pixels = std::slice::from_raw_parts(output, BYTES as usize);
    let mut wrong = 0;
    for (i, pixel) in pixels.chunks_exact(4).enumerate() {
        let (x, y) = (i as u32 % W, i as u32 / W);
        let expected = if quad {
            let mut value = texel((x * 8 / W) as u8, (y * 8 / H) as u8);
            value[1] /= 2;
            value
        } else {
            draws
                .iter()
                .rev()
                .find(|&&(left, top, w, h, _)| x.wrapping_sub(left) < w && y.wrapping_sub(top) < h)
                .map_or([0, 255, 0, 255], |d| d.4)
        };
        if pixel != expected {
            if wrong == 0 {
                eprintln!("first mismatch at ({x},{y}): {pixel:?}, expected {expected:?}");
            }
            wrong += 1;
        }
    }
    if wrong == 0 && !args[0].starts_with("render-replay") {
        for (shader, name) in stages.iter().zip(["vertex.bin", "fragment.bin"]) {
            fs::write(name, api.get_shader_binary_data(*shader)?)?;
        }
    }
    dev.destroy_command_pool(pool, None);
    dev.destroy_pipeline_layout(layout, None);
    if let Some((desc_pool, sampler, src, texture, allocation)) = sampled {
        dev.destroy_descriptor_pool(desc_pool, None);
        dev.destroy_sampler(sampler, None);
        dev.destroy_image_view(src, None);
        dev.destroy_image(texture, None);
        dev.free_memory(allocation, None);
    }
    if let Some(set) = sets {
        dev.destroy_descriptor_set_layout(set, None);
    }
    dev.unmap_memory(host);
    dev.destroy_buffer(buf, None);
    dev.free_memory(host, None);
    dev.destroy_image_view(view, None);
    dev.destroy_image(image, None);
    dev.free_memory(gpu, None);
    for stage in stages {
        api.destroy_shader(stage, None);
    }
    if wrong != 0 {
        return Err(format!("{wrong}/{} wrong pixels", W * H).into());
    }
    println!("PASS {}/{} RGBA pixels", W * H, W * H);
    Ok(())
}

// The asymmetric 8x8 test pattern from tests/metal/mtlprobe.m.
fn texel(x: u8, y: u8) -> [u8; 4] {
    [x * 32 + 16, y * 32 + 8, (x ^ y) * 30, 255]
}
