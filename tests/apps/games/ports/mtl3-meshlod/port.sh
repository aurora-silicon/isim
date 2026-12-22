# "Adjusting the level of detail using Metal mesh shaders", Apple sample code (WWDC22 10162), the public download
# from developer.apple.com (no sign-in). Sample code under Apple's MIT-style LICENSE.txt; metal-cpp under Apache 2.0
# (ACKNOWLEDGEMENTS.txt). A Metal 3 title: object + mesh shader pipelines, drawMeshThreadgroups, function constants.
# We build its C++ renderer (metal-cpp) and Objective-C++ adapter and replace the Objective-C storyboard app.
ARCHIVE_URL=https://docs-assets.developer.apple.com/published/d68116010a56/AdjustingTheLevelOfDetailUsingMetalMeshShaders.zip
ARCHIVE_SHA256=81abacdb58ef860ca34c1df3ef425db699584797cff6ae81796f5638697ffe64
FRAMEWORK=Metal
ORIENTATION=portrait
DISPLAY_NAME="Mesh Shader LOD"
NATIVE=(MeshShadersMetalCPP/Renderer/AAPLRenderer.cpp MeshShadersMetalCPP/Adapter/AAPLRendererAdapter.mm)
NATIVE_FLAGS=(-std=gnu++20 -fno-objc-arc -I{src}/metal-cpp -I{src}/metal-cpp-extensions -I{src}/MeshShadersMetalCPP/Renderer)
BRIDGING_HEADER=MeshShadersMetalCPP/Adapter/AAPLRendererAdapter.h
SHADERS=(MeshShadersMetalCPP/Renderer/AAPLShaders.metal)
SHADER_FLAGS=(-I{src}/MeshShadersMetalCPP/Renderer)
LICENSES=(LICENSE.txt ACKNOWLEDGEMENTS.txt)
