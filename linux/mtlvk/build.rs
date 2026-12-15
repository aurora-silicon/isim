// isim: a GNU build id in every binary, which keys mtlvk's on-disk caches (src/startup.rs build_id)
fn main() {
    println!("cargo:rustc-link-arg=-Wl,--build-id=sha1");
}
