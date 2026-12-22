#!/usr/bin/env bash
# build.sh OUT_DIR: OUT_DIR/touchlat.app for the arm64 iOS simulator, on Linux (clang, ld64.lld, rcodesign).
# The UIKit headers come from XCODE_DEVELOPER, Xcode.app/Contents/Developer (default: xtool's darwin.xtoolsdk, as
# tests/apps/x86etc2/build.sh finds it).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
xt=.config/xtool/darwin.xtoolsdk/Xcode.app/Contents/Developer
dev=${XCODE_DEVELOPER:-}
for d in "${ISIM_TC:-$HOME/isim-native/toolchain}/home/$xt" "$HOME/$xt"; do
	[ -n "$dev" ] || [ ! -d "$d" ] || dev=$d
done
SDK=$dev/Platforms/iPhoneSimulator.platform/Developer/SDKs/iPhoneSimulator.sdk
[ -f "$SDK/System/Library/Frameworks/UIKit.framework/Headers/UIKit.h" ] || { echo "touchlat: $SDK has no UIKit (XCODE_DEVELOPER)" >&2; exit 2; }
app=$1/touchlat.app
rm -rf "$app"
mkdir -p "$app"
object=$(mktemp)
trap 'rm -f "$object"' EXIT
clang --target=arm64-apple-ios17.0-simulator -Xclang -target-feature -Xclang -pauth -isysroot "$SDK" -O1 -Wall -Wextra -fobjc-arc \
	-c "$here/main.m" -o "$object"
ld64.lld -arch arm64 -platform_version ios-simulator 17.0 27.3 -syslibroot "$SDK" -o "$app/touchlat" "$object" -lSystem -lobjc \
	-framework Foundation -framework UIKit -framework QuartzCore -framework Metal -framework CoreGraphics
cat > "$app/Info.plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>com.x86sim.test.touchlat</string>
<key>CFBundleName</key><string>touchlat</string><key>CFBundleDisplayName</key><string>touchlat</string>
<key>CFBundleExecutable</key><string>touchlat</string><key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>1.0</string><key>CFBundleVersion</key><string>1</string>
<key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
<key>CFBundleSupportedPlatforms</key><array><string>iPhoneSimulator</string></array>
<key>DTPlatformName</key><string>iphonesimulator</string><key>MinimumOSVersion</key><string>17.0</string>
<key>UISupportedInterfaceOrientations</key><array><string>UIInterfaceOrientationPortrait</string><string>UIInterfaceOrientationLandscapeLeft</string><string>UIInterfaceOrientationLandscapeRight</string></array>
<key>UIDeviceFamily</key><array><integer>1</integer></array>
<key>UILaunchScreen</key><dict/><key>UIStatusBarHidden</key><true/>
<key>CADisableMinimumFrameDurationOnPhone</key><true/>
<key>UIApplicationSceneManifest</key><dict><key>UIApplicationSupportsMultipleScenes</key><false/></dict>
</dict></plist>
PL
PATH=$PATH:$HOME/.cargo/bin rcodesign sign "$app"
