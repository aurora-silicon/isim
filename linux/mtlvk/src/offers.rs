//! What the GPU offers beyond the floor, for the queries an app asks a device before it uses a feature
//! (`supportsBCTextureCompression` and the like): HELLO's last word, OFFERS_* of proto.rs. Each bit is read from Vulkan's
//! own queries of the device in use, never from its name, so a GPU without a feature answers without it by itself.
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
    /// the device was made with fragmentShaderBarycentric
    barycentric: bool,
    /// Apple's compiler makes the fragments. It reads [[barycentric_coord]] from a coefficient of its own, which the import
    /// refuses by name (tests/metal/native/linkage.py `interface`), whatever the driver has.
    native: bool,
    /// an optimally tiled image's format features
    features: &'a dyn Fn(vk::Format) -> vk::FormatFeatureFlags,
    /// the sample counts of a 2D colour attachment
    samples: &'a dyn Fn(vk::Format) -> vk::SampleCountFlags,
}

impl Queries<'_> {
    fn word(&self) -> u32 {
        use vk::FormatFeatureFlags as F;
        let filtered = |f: &vk::Format| (self.features)(*f).contains(F::SAMPLED_IMAGE | F::SAMPLED_IMAGE_FILTER_LINEAR);
        let four = |f: &vk::Format| (self.samples)(*f).contains(vk::SampleCountFlags::TYPE_4);
        let on = |bit: u32, yes: bool| if yes { bit } else { 0 };
        on(OFFERS_BC, self.core.texture_compression_bc == vk::TRUE && BC.iter().all(filtered))
            | on(OFFERS_FLOAT32_FILTER, FLOAT32.iter().all(filtered))
            | on(OFFERS_BARYCENTRIC, self.barycentric && !self.native)
            // OpImageQueryLod, which every Vulkan device's fragment shaders have
            | OFFERS_QUERY_LOD
            // InterpolateAtOffset and the others need sampleRateShading
            | on(OFFERS_PULL_MODEL, self.core.sample_rate_shading == vk::TRUE)
            | on(OFFERS_MSAA32, FLOAT32.iter().chain(&INT32).all(four))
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

fn read(device: &Device) -> u32 {
    let raw = device.raw();
    let (vk, gpu) = (raw.instance, raw.physical_device);
    Queries {
        core: unsafe { vk.get_physical_device_features(gpu) },
        // the runtime enables the extension with its feature, and only then names it
        barycentric: device.extensions().iter().any(|e| e.as_c_str() == ash::khr::fragment_shader_barycentric::NAME),
        native: cfg!(all(unix, feature = "native-agx")),
        features: &|f| unsafe { vk.get_physical_device_format_properties(gpu, f) }.optimal_tiling_features,
        samples: &|f| {
            let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED;
            unsafe { vk.get_physical_device_image_format_properties(gpu, f, vk::ImageType::TYPE_2D, vk::ImageTiling::OPTIMAL, usage, vk::ImageCreateFlags::empty()) }
                .map_or(vk::SampleCountFlags::empty(), |p| p.sample_counts)
        },
    }
    .word()
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: u32 = OFFERS_BC | OFFERS_FLOAT32_FILTER | OFFERS_BARYCENTRIC | OFFERS_QUERY_LOD | OFFERS_PULL_MODEL | OFFERS_MSAA32;

    /// the word of a device that has everything but linear filtering of `unfiltered` and 4 samples of `single`
    fn of(bc: bool, rate: bool, barycentric: bool, unfiltered: Option<vk::Format>, single: Option<vk::Format>) -> u32 {
        made(false, bc, rate, barycentric, unfiltered, single)
    }

    fn made(native: bool, bc: bool, rate: bool, barycentric: bool, unfiltered: Option<vk::Format>, single: Option<vk::Format>) -> u32 {
        use vk::FormatFeatureFlags as F;
        Queries {
            core: vk::PhysicalDeviceFeatures { texture_compression_bc: bc.into(), sample_rate_shading: rate.into(), ..Default::default() },
            barycentric,
            native,
            features: &|f| if Some(f) == unfiltered { F::SAMPLED_IMAGE } else { F::SAMPLED_IMAGE | F::SAMPLED_IMAGE_FILTER_LINEAR },
            samples: &|f| if Some(f) == single { vk::SampleCountFlags::TYPE_1 } else { vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4 },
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

    /// the driver's extension does not help a fragment that Apple's compiler made
    #[test]
    fn a_native_build_offers_no_barycentrics() {
        assert_eq!(made(true, true, true, true, None, None), ALL & !OFFERS_BARYCENTRIC);
        assert_eq!(made(true, true, true, false, None, None), ALL & !OFFERS_BARYCENTRIC);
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

    #[test]
    fn a_test_build_turns_features_off_by_name() {
        assert_eq!(named(""), Ok(0));
        assert_eq!(named("bc,msaa32"), Ok(OFFERS_BC | OFFERS_MSAA32));
        assert_eq!(named("bc,float32-filter,barycentric,query-lod,pull-model,msaa32"), Ok(63));
        assert!(named("bc, msaa32").is_err());
    }
}
