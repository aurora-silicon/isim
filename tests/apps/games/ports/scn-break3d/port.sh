# WSUBreak3D by Erik M. Buck (Wright State University CS-3170 demo), BSD-3-Clause. Break Out in 3D: SceneKit physics
# and one scene file (Break.scn: camera, lights, procedural sky, paddle, ball, bricks). We build its model
# (BreakScene.swift) and replace the storyboard view controller; the Xcode template's ship.scn and texture.png,
# which Break.scn does not use, are left out.
UPSTREAM=https://github.com/erikbuck/WSUBreak3D
COMMIT=4d966244e55eb22fddbec61d82ce870d759abb57
FRAMEWORK=SceneKit
ORIENTATION=landscape
DISPLAY_NAME=WSUBreak3D
SOURCES=(WSUBreak3D/Model/BreakScene.swift)
RESOURCES=(WSUBreak3D/art.scnassets/Break.scn:art.scnassets/Break.scn)
LICENSES=(License.md)
