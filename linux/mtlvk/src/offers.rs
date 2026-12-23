//! What the GPU offers beyond the floor, for the queries an app asks a device before it uses a feature
//! (`supportsBCTextureCompression` and the like): HELLO's last word, OFFERS_* of proto.rs. Each bit is read from Vulkan's
//! own queries of the device in use, never from its name, so a GPU without a feature answers without it by itself.
use std::sync::OnceLock;

use ash::vk;
use metal2vulkan_runtime::Device;

use crate::proto::*;

/// Metal's BC formats, each in both encodings it has
const BC: [vk::Format; 14] = [
    vk::Format::BC1_RGBA_UNORM_BLOCK,
    vk::Format::BC1_RGBA_SRGB_BLOCK,
    vk::Format::BC2_UNORM_BLOCK,
    vk::Format::BC2_SRGB_BLOCK,
    vk::Format::BC3_UNORM_BLOCK,
    vk::Format::BC3_SRGB_BLOCK,
    vk::Format::BC4_UNORM_BLOCK,
    vk::Format::BC4_SNORM_BLOCK,
    vk::Format::BC5_UNORM_BLOCK,
    vk::Format::BC5_SNORM_BLOCK,
    vk::Format::BC6H_UFLOAT_BLOCK,
    vk::Format::BC6H_SFLOAT_BLOCK,
    vk::Format::BC7_UNORM_BLOCK,
    vk::Format::BC7_SRGB_BLOCK,
];
const FLOAT32: [vk::Format; 3] = [vk::Format::R32_SFLOAT, vk::Format::R32G32_SFLOAT, vk::Format::R32G32B32A32_SFLOAT];
const INT32: [vk::Format; 6] = [
    vk::Format::R32_UINT,
    vk::Format::R32_SINT,
    vk::Format::R32G32_UINT,
    vk::Format::R32G32_SINT,
    vk::Format::R32G32B32A32_UINT,
    vk::Format::R32G32B32A32_SINT,
];

/// The device queries the word is read from
struct Queries<'a> {
    core: vk::PhysicalDeviceFeatures,
    /// a fragment function can read [[barycentric_coord]] (`barycentric`)
    barycentric: bool,
    /// an optimally tiled image's format features
    features: &'a dyn Fn(vk::Format) -> vk::FormatFeatureFlags,
    /// the sample counts of a 2D colour attachment
    samples: &'a dyn Fn(vk::Format) -> vk::SampleCountFlags,
    /// the bytes of tile memory of a pass with several samples a pixel (`tile_memory`)
    tile_memory: u32,
}

impl Queries<'_> {
    fn word(&self) -> u32 {
        use vk::FormatFeatureFlags as F;
        let filtered = |f: &vk::Format| (self.features)(*f).contains(F::SAMPLED_IMAGE | F::SAMPLED_IMAGE_FILTER_LINEAR);
        let four = |f: &vk::Format| (self.samples)(*f).contains(vk::SampleCountFlags::TYPE_4);
        let on = |bit: u32, yes: bool| if yes { bit } else { 0 };
        on(OFFERS_BC, self.core.texture_compression_bc == vk::TRUE && BC.iter().all(filtered))
            | on(OFFERS_FLOAT32_FILTER, FLOAT32.iter().all(filtered))
            | on(OFFERS_BARYCENTRIC, self.barycentric)
            // OpImageQueryLod, which every Vulkan device's fragment shaders have
            | OFFERS_QUERY_LOD
            // InterpolateAtOffset and the others need sampleRateShading
            | on(OFFERS_PULL_MODEL, self.core.sample_rate_shading == vk::TRUE)
            | on(OFFERS_MSAA32, FLOAT32.iter().chain(&INT32).all(four))
            | on(OFFERS_TILE_48K, self.tile_memory >= 48 << 10)
            | on(OFFERS_TILE_64K, self.tile_memory >= 64 << 10)
    }
}

/// The bits of the features `names` has, apart by commas
#[cfg(any(test, feature = "offers-test"))]
fn named(names: &str) -> Result<u32, String> {
    names.split(',').filter(|n| !n.is_empty()).try_fold(0, |bits, n| {
        Ok(bits
            | match n {
                "bc" => OFFERS_BC,
                "float32-filter" => OFFERS_FLOAT32_FILTER,
                "barycentric" => OFFERS_BARYCENTRIC,
                "query-lod" => OFFERS_QUERY_LOD,
                "pull-model" => OFFERS_PULL_MODEL,
                "msaa32" => OFFERS_MSAA32,
                _ => return Err(format!("no feature {n:?}")),
            })
    })
}

/// A test build's switch: the features MTLVK_TEST_OFFERS_OFF names, which HELLO leaves out
#[cfg(feature = "offers-test")]
pub fn off() -> Result<u32, String> {
    named(&std::env::var("MTLVK_TEST_OFFERS_OFF").unwrap_or_default())
}

/// HELLO's word of the device
pub fn word(device: &Device) -> u32 {
    let word = read(device);
    #[cfg(feature = "offers-test")]
    let word = word & !off().expect("main read it");
    word
}

/// Whether a fragment function can read [[barycentric_coord]]. Translated, by the driver's extension, which the device then has.
/// Compiled by Apple (a native build), it reads coefficients of the rasterizer, which a driver binds that says BC in its accept
/// text (tests/metal/native/linkage.py), whatever extensions it has.
fn barycentric(native: bool, accept: Option<&[u8]>, extension: bool) -> bool {
    if native {
        accept.is_some_and(|text| text.split(|&b| b == b' ').any(|form| form == b"BC"))
    } else {
        extension
    }
}

/// The bytes of tile memory that a pass with several samples a pixel has, 32, 48 or 64 KB: the native driver's answer for
/// this GPU and kernel, and 32 KB where it gives none. A client reads the same number from HELLO's word (simshim_features.h
/// `shim_tile_memory`), so the tile size it tells an app is the one conn/tile.rs works out.
pub fn tile_memory(device: &Device) -> u32 {
    static MEMORY: OnceLock<u32> = OnceLock::new();
    *MEMORY.get_or_init(|| tile_step(device.native_tile_memory()))
}

fn tile_step(memory: Option<u32>) -> u32 {
    [64 << 10, 48 << 10].into_iter().find(|&step| memory >= Some(step)).unwrap_or(32 << 10)
}

fn read(device: &Device) -> u32 {
    let raw = device.raw();
    let (vk, gpu) = (raw.instance, raw.physical_device);
    Queries {
        core: unsafe { vk.get_physical_device_features(gpu) },
        barycentric: barycentric(
            cfg!(all(unix, feature = "native-agx")),
            metal2vulkan_runtime::native_accept(),
            // the runtime enables the extension with its feature, and only then names it
            device.extensions().iter().any(|e| e.as_c_str() == ash::khr::fragment_shader_barycentric::NAME),
        ),
        features: &|f| unsafe { vk.get_physical_device_format_properties(gpu, f) }.optimal_tiling_features,
        samples: &|f| {
            let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED;
            unsafe { vk.get_physical_device_image_format_properties(gpu, f, vk::ImageType::TYPE_2D, vk::ImageTiling::OPTIMAL, usage, vk::ImageCreateFlags::empty()) }
                .map_or(vk::SampleCountFlags::empty(), |p| p.sample_counts)
        },
        tile_memory: tile_memory(device),
    }
    .word()
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: u32 = OFFERS_BC | OFFERS_FLOAT32_FILTER | OFFERS_BARYCENTRIC | OFFERS_QUERY_LOD | OFFERS_PULL_MODEL | OFFERS_MSAA32;

    /// the word of a device that has everything but linear filtering of `unfiltered` and 4 samples of `single`
    fn of(bc: bool, rate: bool, barycentric: bool, unfiltered: Option<vk::Format>, single: Option<vk::Format>) -> u32 {
        use vk::FormatFeatureFlags as F;
        Queries {
            core: vk::PhysicalDeviceFeatures { texture_compression_bc: bc.into(), sample_rate_shading: rate.into(), ..Default::default() },
            barycentric,
            features: &|f| if Some(f) == unfiltered { F::SAMPLED_IMAGE } else { F::SAMPLED_IMAGE | F::SAMPLED_IMAGE_FILTER_LINEAR },
            samples: &|f| if Some(f) == single { vk::SampleCountFlags::TYPE_1 } else { vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4 },
            tile_memory: 32 << 10,
        }
        .word()
    }

    #[test]
    fn each_bit_follows_its_own_query() {
        assert_eq!(of(true, true, true, None, None), ALL);
        assert_eq!(of(false, true, true, None, None), ALL & !OFFERS_BC);
        assert_eq!(of(true, false, true, None, None), ALL & !OFFERS_PULL_MODEL);
        assert_eq!(of(true, true, false, None, None), ALL & !OFFERS_BARYCENTRIC);
    }

    /// the driver's extension serves translated fragments, its form BC those that Apple's compiler made
    #[test]
    fn a_native_build_offers_barycentrics_by_the_drivers_form() {
        let with = Some(&b"isim-accept ISR1 L2 TQ3 BC ISC1"[..]);
        let without = Some(&b"isim-accept ISR1 L2 IBC TQ3 ISC1"[..]);
        for extension in [false, true] {
            assert!(barycentric(true, with, extension));
            assert!(!barycentric(true, without, extension));
            assert!(!barycentric(true, None, extension));
            assert_eq!(barycentric(false, None, extension), extension);
        }
    }

    /// one format of a set without the feature is enough: the app's query is of all of them
    #[test]
    fn a_set_of_formats_is_offered_whole() {
        for f in BC {
            assert_eq!(of(true, true, true, Some(f), None), ALL & !OFFERS_BC, "{}", f.as_raw());
        }
        for f in FLOAT32 {
            assert_eq!(of(true, true, true, Some(f), None), ALL & !OFFERS_FLOAT32_FILTER, "{}", f.as_raw());
        }
        for f in FLOAT32.into_iter().chain(INT32) {
            assert_eq!(of(true, true, true, None, Some(f)), ALL & !OFFERS_MSAA32, "{}", f.as_raw());
        }
    }

    /// a driver without the answer, or with less than a step, gets the step below; no step is past what the driver has
    #[test]
    fn the_tile_memory_of_the_word_is_the_drivers() {
        for (memory, step, bits) in [
            (None, 32, 0),
            (Some(0), 32, 0),
            (Some(32 << 10), 32, 0),
            (Some((48 << 10) - 1), 32, 0),
            (Some(48 << 10), 48, OFFERS_TILE_48K),
            (Some(64 << 10), 64, OFFERS_TILE_48K | OFFERS_TILE_64K),
            (Some(96 << 10), 64, OFFERS_TILE_48K | OFFERS_TILE_64K),
        ] {
            let tile_memory = tile_step(memory);
            assert_eq!(tile_memory, step << 10, "{memory:?}");
            let none = &|_| vk::FormatFeatureFlags::empty();
            let one = &|_| vk::SampleCountFlags::TYPE_1;
            let queries = Queries { core: Default::default(), barycentric: false, features: none, samples: one, tile_memory };
            assert_eq!(queries.word(), OFFERS_QUERY_LOD | bits, "{memory:?}");
        }
    }

    #[test]
    fn a_test_build_turns_features_off_by_name() {
        assert_eq!(named(""), Ok(0));
        assert_eq!(named("bc,msaa32"), Ok(OFFERS_BC | OFFERS_MSAA32));
        assert_eq!(named("bc,float32-filter,barycentric,query-lod,pull-model,msaa32"), Ok(63));
        assert!(named("bc, msaa32").is_err());
    }
}
