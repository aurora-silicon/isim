//! Test Vulkan native compute upload in a separate process from shader compilation.
//! Compile tests/metal/shaders/native.comp with glslangValidator --target-env vulkan1.2.
//! shaderprobe compile native.spv device.bin && shaderprobe replay device.bin
//! Only replay binaries exported by this probe on the same device and driver.
use ash::{ext::shader_object, vk};
use std::{env, fs, time::Instant};

const STAGE: vk::ShaderStageFlags = vk::ShaderStageFlags::COMPUTE;
const COUNT: u32 = 4096;
const SIZE: u64 = COUNT as u64 * 4;

// Resolve only the test ICD already loaded by Vulkan. The private entry
// checks the device and matches every instruction against the identity ABI.
unsafe fn import_identity(
    device: vk::Device,
    icd: &str,
    code: &[u8],
) -> Result<vk::ShaderEXT, Box<dyn std::error::Error>> {
    type Import = unsafe extern "C" fn(vk::Device, *const u8, usize, *mut vk::ShaderEXT) -> vk::Result;
    let path = std::ffi::CString::new(icd)?;
    let handle = libc::dlopen(path.as_ptr(), libc::RTLD_NOLOAD | libc::RTLD_NOW);
    if handle.is_null() {
        return Err("test ICD is not loaded".into());
    }
    let symbol = libc::dlsym(handle, c"isim_import_identity".as_ptr());
    if symbol.is_null() {
        libc::dlclose(handle);
        return Err("test ICD lacks isim_import_identity".into());
    }
    let import = std::mem::transmute::<*mut libc::c_void, Import>(symbol);
    let mut shader = vk::ShaderEXT::null();
    let result = import(device, code.as_ptr(), code.len(), &mut shader);
    libc::dlclose(handle);
    result.result()?;
    Ok(shader)
}

// SAFETY: the caller provides a matching, trusted shader with the layout above.
// All device objects outlive the submission and are released after its fence.
unsafe fn run(
    path: &str,
    export: Option<&str>,
    icd: Option<&str>,
    identity: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let loader = ash::Entry::load()?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    let inst = loader.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)?;
    let mut devices = inst.enumerate_physical_devices()?;
    // Borealis reports VK_VENDOR_ID_MESA by default.
    let apple = |pd| {
        inst.get_physical_device_properties(pd)
            .device_name_as_c_str()
            .is_ok_and(|name| name.to_bytes().starts_with(b"Apple "))
    };
    devices.sort_by_key(|&pd| !apple(pd));
    let (pd, family) = devices
        .into_iter()
        .find_map(|pd| {
            if identity && !apple(pd) {
                return None;
            }
            if !inst
                .enumerate_device_extension_properties(pd)
                .ok()?
                .iter()
                .any(|e| e.extension_name_as_c_str().ok() == Some(shader_object::NAME))
            {
                return None;
            }
            inst.get_physical_device_queue_family_properties(pd)
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .map(|i| (pd, i as u32))
        })
        .ok_or("need VK_EXT_shader_object and a compute queue")?;
    let mut props = vk::PhysicalDeviceShaderObjectPropertiesEXT::default();
    let mut query = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
    inst.get_physical_device_properties2(pd, &mut query);
    let p = query.properties;
    println!(
        "GPU {} binary v{} UUID {:02x?}",
        p.device_name_as_c_str()?.to_string_lossy(),
        props.shader_binary_version,
        props.shader_binary_uuid
    );
    let mut shaders = vk::PhysicalDeviceShaderObjectFeaturesEXT::default().shader_object(true);
    let mut bda = vk::PhysicalDeviceBufferDeviceAddressFeatures::default().buffer_device_address(true);
    let ext = [shader_object::NAME.as_ptr()];
    let queues = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(family)
        .queue_priorities(&[1.0])];
    let dev = inst.create_device(
        pd,
        &vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&ext)
            .push_next(&mut shaders)
            .push_next(&mut bda),
        None,
    )?;
    let api = shader_object::Device::new(&inst, &dev);
    let ranges = [vk::PushConstantRange::default().stage_flags(STAGE).size(12)];
    let layout = dev.create_pipeline_layout(
        &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges),
        None,
    )?;
    let input = fs::read(path)?;
    let shader = if let Some(icd) = icd {
        let start = Instant::now();
        let shader = import_identity(dev.handle(), icd, &input)?;
        println!("AGX {} bytes, import {} us", input.len(), start.elapsed().as_micros());
        shader
    } else {
        let kind = if export.is_some() {
            vk::ShaderCodeTypeEXT::SPIRV
        } else {
            vk::ShaderCodeTypeEXT::BINARY
        };
        // VK_EXT_shader_object requires 16-byte aligned binary input.
        let mut words = vec![0u128; input.len().div_ceil(16)];
        let bytes = std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), input.len());
        bytes.copy_from_slice(&input);
        let info = vk::ShaderCreateInfoEXT::default()
            .stage(STAGE)
            .code_type(kind)
            .code(bytes)
            .name(c"main")
            .push_constant_ranges(&ranges);
        let start = Instant::now();
        let shader = api.create_shaders(&[info], None).map_err(|(_, e)| e)?[0];
        println!(
            "{} {} bytes, vkCreateShadersEXT {} us",
            if export.is_some() { "SPIR-V" } else { "binary" },
            bytes.len(),
            start.elapsed().as_micros()
        );
        shader
    };
    if let Some(file) = export {
        fs::write(file, api.get_shader_binary_data(shader)?)?;
    }

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let buf = dev.create_buffer(&vk::BufferCreateInfo::default().size(SIZE).usage(usage), None)?;
    let mem = inst.get_physical_device_memory_properties(pd);
    let req = dev.get_buffer_memory_requirements(buf);
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let ty = (0..mem.memory_type_count)
        .find(|&i| req.memory_type_bits & (1 << i) != 0 && mem.memory_types[i as usize].property_flags.contains(host))
        .ok_or("no coherent memory")?;
    let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let alloc = dev.allocate_memory(
        &vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty)
            .push_next(&mut flags),
        None,
    )?;
    dev.bind_buffer_memory(buf, alloc, 0)?;
    let address = dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
    let output = dev
        .map_memory(alloc, 0, SIZE, vk::MemoryMapFlags::empty())?
        .cast::<u32>();
    output.write_bytes(0xff, COUNT as usize);
    let pool = dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None)?;
    let cb = dev.allocate_command_buffers(
        &vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .command_buffer_count(1),
    )?[0];
    let seed: u32 = if export.is_some() { 0x1234 } else { 0xabc0 };
    let mut args = [0u8; 12];
    args[..8].copy_from_slice(&address.to_ne_bytes());
    args[8..].copy_from_slice(&seed.to_ne_bytes());
    dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())?;
    api.cmd_bind_shaders(cb, &[STAGE], &[shader]);
    dev.cmd_push_constants(cb, layout, STAGE, 0, &args);
    dev.cmd_dispatch(cb, COUNT / 32, 1, 1);
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(vk::AccessFlags::HOST_READ);
    dev.cmd_pipeline_barrier(
        cb,
        vk::PipelineStageFlags::COMPUTE_SHADER,
        vk::PipelineStageFlags::HOST,
        vk::DependencyFlags::empty(),
        &[barrier],
        &[],
        &[],
    );
    dev.end_command_buffer(cb)?;
    let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None)?;
    let batch = [cb];
    dev.queue_submit(
        dev.get_device_queue(family, 0),
        &[vk::SubmitInfo::default().command_buffers(&batch)],
        fence,
    )?;
    dev.wait_for_fences(&[fence], true, 5_000_000_000)?;
    let wrong = (0..COUNT)
        .filter(|&i| {
            let expected = if identity { i } else { (i * 17) ^ seed };
            output.add(i as usize).read() != expected
        })
        .count();
    dev.destroy_fence(fence, None);
    dev.destroy_command_pool(pool, None);
    dev.unmap_memory(alloc);
    dev.destroy_buffer(buf, None);
    dev.free_memory(alloc, None);
    api.destroy_shader(shader, None);
    dev.destroy_pipeline_layout(layout, None);
    dev.destroy_device(None);
    inst.destroy_instance(None);
    if wrong != 0 {
        return Err(format!("{wrong}/{COUNT} wrong values").into());
    }
    let test = if identity {
        "identity".to_owned()
    } else {
        format!("seed {seed:#x}")
    };
    println!("PASS {COUNT}/{COUNT} values, {test}");
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [mode, spv, out] if mode == "compile" => unsafe { run(spv, Some(out), None, false) },
        [mode, bin] if mode == "replay" => unsafe { run(bin, None, None, false) },
        [mode, icd, text, out] if mode == "agx" => unsafe { run(text, Some(out), Some(icd), true) },
        [mode, bin] if mode == "identity" => unsafe { run(bin, None, None, true) },
        _ => Err("usage: shaderprobe compile native.spv device.bin | replay device.bin | agx TEST_ICD.so text.agx identity.bin | identity identity.bin".into()),
    }
}
