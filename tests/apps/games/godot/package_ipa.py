#!/usr/bin/env python3
"""Make Payload/<App>.app from a Godot iOS export (the Xcode project folder) and a linked executable.

Usage: package_ipa.py EXPORT_DIR APP EXE WORK_DIR SDK_VERSION MIN_IOS [ACTOOL]
Writes WORK_DIR/Payload/<APP>.app: the executable, Info.plist (the export's template with Xcode's build settings filled
in, the launch storyboard swapped for a UILaunchScreen dictionary because storyboards need Apple's ibtool), the .pck,
PrivacyInfo.xcprivacy, en.lproj and, when ACTOOL is given and works, Assets.car with the app icon.
Signing and zipping are the caller's (build.sh).
"""
import os
import plistlib
import re
import shutil
import subprocess
import sys


def main():
    exp, app, exe, work, sdkver, min_ios = sys.argv[1:7]
    actool = sys.argv[7] if len(sys.argv) > 7 else ""
    src = os.path.join(exp, app)
    pbx = open(os.path.join(exp, app + ".xcodeproj", "project.pbxproj"), encoding="utf-8").read()

    def setting(key, default=""):
        m = re.search(r"\b%s = (\"?)(.*?)\1;" % re.escape(key), pbx)
        return m.group(2) if m else default

    vals = {
        "EXECUTABLE_NAME": app,
        "PRODUCT_NAME": app,
        "PRODUCT_BUNDLE_IDENTIFIER": setting("PRODUCT_BUNDLE_IDENTIFIER"),
        "INFOPLIST_KEY_CFBundleDisplayName": setting("INFOPLIST_KEY_CFBundleDisplayName", app),
        "MARKETING_VERSION": setting("MARKETING_VERSION", "1.0"),
        "CURRENT_PROJECT_VERSION": setting("CURRENT_PROJECT_VERSION", "1"),
    }
    text = open(os.path.join(src, app + "-Info.plist"), encoding="utf-8").read()
    text = re.sub(r"\$\((\w+)\)", lambda m: vals.get(m.group(1), ""), text)
    info = plistlib.loads(text.encode())
    info.pop("UILaunchStoryboardName", None)
    info["UILaunchScreen"] = {}
    info.update({
        "MinimumOSVersion": min_ios,
        "CFBundleSupportedPlatforms": ["iPhoneOS"],
        "UIDeviceFamily": [1, 2],
        "DTPlatformName": "iphoneos",
        "DTPlatformVersion": sdkver,
        "DTSDKName": "iphoneos" + sdkver,
    })

    out = os.path.join(work, "Payload", app + ".app")
    shutil.rmtree(os.path.join(work, "Payload"), ignore_errors=True)
    os.makedirs(out)
    shutil.copy2(exe, os.path.join(out, app))
    os.chmod(os.path.join(out, app), 0o755)
    shutil.copy2(os.path.join(exp, app + ".pck"), out)
    if os.path.isfile(os.path.join(exp, "PrivacyInfo.xcprivacy")):
        shutil.copy2(os.path.join(exp, "PrivacyInfo.xcprivacy"), out)
    if os.path.isdir(os.path.join(src, "en.lproj")):
        shutil.copytree(os.path.join(src, "en.lproj"), os.path.join(out, "en.lproj"))

    if actool:
        partial = os.path.join(work, "actool-info.plist")
        r = subprocess.run([actool, "--compile", out, "--platform", "iphoneos", "--minimum-deployment-target", min_ios,
                            "--app-icon", "AppIcon", "--target-device", "iphone", "--target-device", "ipad",
                            "--output-partial-info-plist", partial, "--output-format", "human-readable-text",
                            os.path.join(src, "Images.xcassets")], capture_output=True, text=True)
        if r.returncode == 0 and os.path.isfile(os.path.join(out, "Assets.car")):
            if os.path.isfile(partial):
                info.update(plistlib.load(open(partial, "rb")))
            print("actool: Assets.car with the app icon")
        else:
            print("actool failed (no app icon): %s" % (r.stderr or r.stdout).strip()[-400:])
            for f in os.listdir(out):
                if f.endswith(".png") or f == "Assets.car":
                    os.remove(os.path.join(out, f))

    with open(os.path.join(out, "Info.plist"), "wb") as f:
        plistlib.dump(info, f, fmt=plistlib.FMT_BINARY)
    with open(os.path.join(out, "PkgInfo"), "w") as f:
        f.write("APPL????")
    print(out)


if __name__ == "__main__":
    main()
