# Tile shading from the simulator client

Every mode claims Apple4, and tile shading and imageblocks belong to Apple4. An engine that goes by the family
calls the tile API. The iOS 27.3 simulator runtime does not carry it:

- MTLSimDevice's two `newRenderPipelineStateWithTileDescriptor:` entry points abort ("not supported in the
  simulator");
- the render encoder the client gets (MTLSimRenderCommandEncoder, a MetalSerializer render encoder) raises on
  `setTile*`, `setThreadgroupMemoryLength:offset:atIndex:` and `dispatchThreadsPerTile:`;
- MTLSimRenderPipelineState has no `requiredThreadsPerTileThreadgroup`, and answers 0 for `imageblockSampleLength`
  and `imageblockMemoryLengthForDimensions:`.

Phase A (isim/tile-client) made each of these answer the way the API allows, with no abort and no exception, and
refused the pipeline by name. Phase B carries the pipeline. On native AGX (mtlvk `--features native-agx`, `tile.md`)
the app gets a tile render pipeline state, binds it with `setRenderPipelineState:` and its tile dispatches draw. The
plain (translating) build still refuses the pipeline by name. `supportsTileShaders` and `supportsImageBlocks` keep
Metal's own answer, NO.

## The path

| call | libsimshim (`host/simshim/compat/simshim_tile.m`) | metalhostd (`vkmtl.m`) | mtlvk (`conn/tile.rs`) | the app sees |
|---|---|---|---|---|
| `newRenderPipelineStateWithTileDescriptor:options:reflection:error:` | sends the descriptor through MetalSerializer's render pipeline operation (`XT_TILE_RPD_MARKER`, `struct xt_tile_rpd` version 3), the tile function as MetalSerializer's own reference of it (an app's library function has `functionRef` 0 until it is sent: `simshim_link.m`'s `shim_function_ref` sends it once as a function variant of its library's metallib listing it alone, as Metal sends a pipeline's stage functions) | `vk_tile_rpd` resolves the reference through the deserialization context (`functionWithFunctionRef:`), makes an `MTLTileRenderPipelineDescriptor` and asks its tile maker: `TILE_RPS_NEW` | native: compiles the tile function as a tile pipeline. Plain: refuses, `TILE_PIPELINE_ERROR` | native: an `MTLSimRenderPipelineState` (below). Plain or refused: nil, and an NSError (`MTLLibraryErrorDomain`, 3) "x86Sim: tile render pipeline refused: <reason>" |
| `newRenderPipelineStateWithTileDescriptor:options:completionHandler:` | the same, on a global queue | the same | the same | the handler gets the same state, or nil and the same NSError |
| `setRenderPipelineState:` with a tile state | MetalSerializer's own command (0x74, the state's `pipelineRef`) | binds the `VKMTLRenderPipelineState`, which is marked as a tile state; the encoder remembers it | `C_RE_PIPELINE` | - |
| `setTileBuffer:` / `setTileBuffers:` / `setTileBufferOffset:` / `setTileBytes:` / `setTileTexture:` / `setTileTextures:` / `setTileSamplerState:` (four forms) | writes an `XT_*` command into the render stream | records it on the encoder (`vk_tile_record`: the last bind of each slot; an offset moves the buffer recorded there) | at the next tile dispatch: stage 4 binds | nothing: the bind is kept |
| `setThreadgroupMemoryLength:offset:atIndex:` | `XT_TGMEM`, behind `XT_PASS` if it is the encoder's first use of tile memory | native: sends it at once, as draws read it too; plain: records it, and at the next tile dispatch sends it. An encoder that goes on with a pass (a parallel render encoder's later ones, a resumed Metal 4 pass) and sets one after an earlier encoder of the pass did sends 0 as the length: mtlvk then refuses by name what takes the argument, and an encoder that only sets one runs | native: kept for the tile dispatches and draws behind it, in 16-byte steps; a driver without DISPATCH version 4 has already refused the pipeline (`tile.md`). Plain: `TILE_PIPELINE_ERROR` | an encoder that only sets it completes; a tile dispatch whose argument is outside the pass's `threadgroupMemoryLength` fails its command buffer by name |
| `dispatchThreadsPerTile:` with a tile state bound | `XT_PASS` before the encoder's first use of tile memory, if its pass names a tile size or length or has several samples a pixel; `XT_DISPATCH` | `vk_tile_send`: every slot set since the last dispatch, through its own `setTile*` / `setThreadgroupMemoryLength:offset:atIndex:` calls, then `dispatchThreadsPerTile:` | `C_RE_DISPATCH_TILE` (98): the tile function runs | the pixels |
| `dispatchThreadsPerTile:` with no tile state bound | `XT_DISPATCH` | refuses: "dispatchThreadsPerTile:{w, h, d}: no tile render pipeline is bound", `VKMTL_C_RE_REFUSE` (94) | fails the command buffer with the text | the command buffer fails with that error; none of its work runs |
| `requiredThreadsPerTileThreadgroup` | a tile state: the descriptor's; any other: `{0, 0, 0}` | - | - | `{0, 0, 0}`: this runtime's descriptor has no `requiredThreadsPerThreadgroup`, and a nonzero one is refused by name |
| `threadgroupSizeMatchesTileSize` | Metal's own initializer keeps it | - | - | the descriptor's |
| `imageblockSampleLength` | a tile state: metalhostd's answer to a number sent with the descriptor (`XT_ASK_SAMPLE`, on the connection `shim_host_ask` keeps); any other: the runtime's | its colour formats' texels packed as Apple's driver packs them, then the function's explicit imageblock struct (`xt_tile_sample_length`) | the struct's size and alignment, in the answer to `TILE_RPS_NEW` | e.g. 4 for one BGRA8Unorm attachment, 24 beside a struct of 16 bytes |
| `imageblockMemoryLengthForDimensions:` | a tile state: that times width, height and the raster sample count (the depth not counted); any other: the runtime's | the same | - | e.g. 4096 for `{32, 32, 1}` |

The app's tile state is made the way MTLSimDevice makes its render pipeline states (`initWithDevice:pipelineRef:
descriptor:`): Metal's own initializer for the descriptor (`_MTLRenderPipelineState`'s
`initWithDeviceAndTileDesc:tilePipelineStateDescriptor:`), then the device and metalhostd's reference in the reply.
Its `dealloc` is the runtime's, so the reference is released as any other render pipeline state's.

What libsimshim refuses before anything is sent, by name in the NSError:
- a descriptor with no tile function, or one that is not the simulator's;
- `requiredThreadsPerThreadgroup` other than `{0, 0, 0}`;
- linked functions, or preloaded libraries;
- a colour format with no imageblock texel on the native tile path.

metalhostd refuses an unreadable descriptor, a version other than 3, or a function reference it cannot resolve. In
each case it names the reason in its tile maker's error.

libsimshim refuses what it cannot carry in a render encoder with `XT_REFUSE`: an object that is not the simulator's,
more than 16 MiB of bytes, or a size past 32 bits. metalhostd turns that into `VKMTL_C_RE_REFUSE` (94), and mtlvk fails
the command buffer with the text. metalhostd refuses a command it cannot read in the same way.

The sample length beside a struct is measured in Apple's compiler output (applegpu-nt 27.3, g15s and g17s: 240 pipelines,
all equal): the struct starts at the next multiple of 8, or of its own larger alignment, and the end is not rounded.
What macOS answers an app for such a pipeline has not been read from a Mac. Without an answer from metalhostd (a build for
tvOS, watchOS or visionOS does not ask) the state answers for its colours only and one line says so.

## The tile size of a pass

An app names the pass's tile size in `dispatchThreadsPerTile:`, most often as the encoder's own `tileWidth` and
`tileHeight`. MetalSerializer's render encoder declares both, answers them, and never sets them: 0. Nothing comes back
from metalhostd as an encoder is made, so libsimshim works the size out from the descriptor (`xt_tile_size`) and sets
both as MTLSimCommandBuffer makes the encoder. A parallel render encoder's encoders are made there too. A Metal 4
encoder is libsimshim's own and answers by the same function.

- A descriptor that names `tileWidth` and `tileHeight` gets them. mtlvk takes 16x16 and 32x32 and refuses a pass with
  another size by name.
- Otherwise, with one sample a pixel, 32x32 where a pixel holds at most 32 bytes, else 16x16. A pixel holds its colours, or the pass's
  `imageblockSampleLength` where that is more, in steps of 8 bytes. In tile memory a packed 16-bit format takes 6 or 8
  bytes, RGB10A2Uint 8, and R8Unorm_sRGB and RG8Unorm_sRGB 4 (`xt_tile_bytes`).

MetalSerializer's copy of a render pass descriptor has none of `tileWidth`, `tileHeight`, `imageblockSampleLength` and
`threadgroupMemoryLength`: its code reads the other properties and not these (iOS 27.3). libsimshim keeps what the app's
descriptor names on the encoder (`cb_render_encoder`) and sends all four in front of the encoder's first tile dispatch
or threadgroup memory length (`XT_PASS`, `struct xt_pass`). metalhostd puts them into the pass, which goes to mtlvk as
the encoder ends. An encoder with neither sends nothing: nothing it draws depends on them. mtlvk's plain build refuses a
pass that has them, so for that build metalhostd keeps them until a tile dispatch: an encoder that only sets a length
draws. Before `XT_PASS`, a pass with a length above 32 bytes or a named 16x16 tile was begun at
32x32 and its first tile dispatch refused (seen on an M5, coverage test `render/tile_size`, 22 December 2026), and a
tile function with threadgroup memory was refused in any pass: "outside the pass's threadgroupMemoryLength".

mtlvk makes that true. A pass with no tile dispatch and no threadgroup memory keeps the driver's own tile, which nothing
can see. Where the size is 16x16 and the pass's first tile dispatch names it, or it has none and sets threadgroup
memory, mtlvk begins the pass with it (`open_tile`): Borealis alone would take 32x32 for up to 64 bytes a pixel on an
M5, and 32x16 on an M3 or M4. `tile_size.tsv` holds both ends to one list, and the suite's `tile_size_*` cases draw at
each size. For every set of three formats and 800,000 random sets of up to eight, the answer was no larger than the tile
of Borealis's layout, with 32 KB and with 64 KB of tile memory (`agx_tilebuffer.c` of Mesa a99e6baf, on the host).

With more than one sample a pixel Borealis takes a size of its own, whatever a pass asks for, and the answer is that size:
the largest of 32x32, 32x16 and 16x16 whose colours fit the tile memory, with at most 2048 samples in a tile. So it is at most
32x32 at two samples, 32x16 at four, 16x16 at eight. The tile memory differs: 64 KB on an M5, 48 KB on an M3 Pro, M4 or A18
Pro with a kernel that offers it, else 32 KB. The driver says which (`isim_tile_memory`), mtlvk tells the client in its reply
to HELLO, and both work the size out from that one number. A driver that does not say counts as 32 KB. Three RGBA16Float
colours with two samples make 32x32 in 48 KB or more and 32x16 in 32. `imageblockSampleLength` changes nothing here, as
Borealis reserves no more than the colours.

Such a pass names the size its encoder answered to mtlvk, in `XT_PASS` with what the app's descriptor names. mtlvk cannot
tell by itself: a libsimshim from before this, or one that carries nothing (`X86SIM_CARRY=0`), knows of no tile memory and
answers for 32 KB. The first names no size, and mtlvk counts on 32 KB there (`open_sizes`). In a pass whose driver has larger
tiles a function with a barrier then runs in threadgroups of the size the app was told, and one that runs as a draw is refused.
That older libsimshim also answered a smaller tile for an `imageblockSampleLength` larger than the pass's colours. mtlvk does not
follow it there, so a function with a barrier misses part of each tile. The two belong to one build: mtlvk's log says once that
libsimshim named no size and is probably older (`older_client`).
For every set of three of nine formats and 400,000 random sets of up to eight, at two, four and eight samples and with each of
the three sizes of memory, the answer was the tile of Borealis's layout (`agx_tilebuffer.c`, on the host). One case is left
where the two can differ: where Borealis keeps a pass's colours in memory instead of in the tile (more than 8 bytes a sample,
loaded, on an M4 or A18 Pro), its tile can be larger. A tile function that runs as a draw is then refused by name (`tile.md`).

Which sizes macOS answers has not been read from a Mac. A dispatch of another size than the pass's is refused by
Borealis by name, and the app's error has the pass's own size ("threadsPerTile is not the pass's tile size, 32x16"). Apple's
Metal Feature Set Tables (October 2026) allow tiles of at most 32x32 at one and two samples, 32x16 at four and 16x16 at
eight, which are the limits above. How many bytes a pixel macOS puts into a tile before it takes a smaller one they do not say.

Gap: the tile state's `maxTotalThreadsPerThreadgroup` is the runtime's (0).

## The counts of a pass

The same copy lacks two more properties, and these matter to a pass with no tile dispatch too:
- `defaultRasterSampleCount`, the only sample count a pass with no attachment has. mtlvk got 0 and refused every such
  pass (`NoAttachmentPass`). Metal 3 and Metal 4 passes both end here.
- `visibilityResultType`. mtlvk got `Reset` for a pass that accumulates, and its counts replaced those the buffer held:
  fewer samples than were visible, so an app that culls by them could drop what is in view. iOS 27.3's
  `MTLRenderPassDescriptor` has no such property (seen on an M5, coverage test `render/occlusion_not_less`), so only a
  Metal 4 pass can name it. libsimshim keeps it with the Metal 3 descriptor it makes (`shim_pass_visibility`).

libsimshim sends both as the encoder's first command where one is not 0 (`XT_PASS_COUNTS`, `struct xt_pass_counts`).
Apple's decoder makes the encoder from the descriptor before it reads another command, and leaves it open for the next
piece. metalhostd puts both into the pass, which goes to mtlvk as the encoder ends. mtlvk adds the exact number of samples
of a pass that accumulates to what the buffer holds. The coverage tests are `render/no_attachment` and
`mtl4/visibility_accumulates`.

## The stream

`simshim_tilestream.h` is shared by both ends. Its types are 0x58540001 to 0x585400ff ("XT"), registered to
tile-client in modern's `WIRE-NUMBERS.md`. MetalSerializer's render decoder throws on any type past Apple's last
(0x98). metalhostd's hook on `-[MTLDeserializerRenderDecoder decodeWithHeader:withIterator:]` therefore decodes a
segment that holds XT commands in pieces. The decoder takes the commands up to the next XT command, and metalhostd
applies that command to the decoder's render encoder. Every piece but the first continues the encoder, and every
piece but the last leaves it open, so the encoder begins and ends once. The hook wraps whatever decoder is there
when it is made. The mesh client's hook (`simshim_meshstream.h`) is made first, so the tile hook hands each of its
pieces to it, and the mesh hook cuts them again around its own commands.

`struct xt_tile_rpd` version 2 (60 bytes) is version 1 plus `functionRef`. Version 1, from a Phase A client, is
refused by name.

## Installation

`tile_added` runs from dyld's add-image callback and again after each dlopen, through `shim_tile_load`, which
`simshim.c` calls from `shim_metal_dlopen`. It installs once, as soon as MTLSimDriver's classes exist. A method is
replaced or added only where the runtime has what is described above. That means:
- MTLSimDevice's own entry points;
- MetalSerializer's raising methods (or Metal's default);
- no `requiredThreadsPerTileThreadgroup` at all (this runtime's `MTLRenderPipelineState` protocol does not declare it
  either, so it is added with the types the SDK declares);
- MTLSimRenderPipelineState's own `imageblockSampleLength` and `imageblockMemoryLengthForDimensions:`.

The method must also have the type encoding the tables were written for.

The pipeline entry points need more: the tile state initializer (`@@:@@`), `functionRef` on MTLSimFunction (`I@:`),
and MTLSimRenderPipelineState's `_device` and `_pipelineRef` ivars. Without them the runtime's entry points stay.
Anything else is reported on stderr and left as the runtime has it. Neither end reads an environment switch.

## Tests

- `tests/metal/native/test_tile_client.py`: the header and the texel table, through a C driver, checked against
  metal2vulkan's (`isr2_targets`). Also the tile size of each pass in `tile_size.tsv`, the method types, installation,
  how the state is made, the host's tile states, binds and dispatch, and the refusal number shared by both ends.
- `cargo test` in `linux/mtlvk`: `conn::tile` covers `TILE_PIPELINE_ERROR`, the tile commands' refusals and
  `tile_size.tsv`.
- Coverage: `unbound/tile_nil_after_one` and `render/tile_size` dispatch at the encoder's own size.
- `tests/metal/native/test_apicov.py`: the tile entries are carried (`apicov.py IMPL_TABLES`), except
  `setThreadgroupMemoryLength:offset:atIndex:` and the two features, which keep `refuse` lines.
- The suite's `modern_tile_*` cases (`tile.md`) cover the wire mtlvk gets.
- On a device: `mtlprobe features tile-pipeline`.
  - Native, it makes the tile pipeline and prints the state's answers. It then dispatches the tile function twice
    over a 64x64 BGRA8Unorm pass, with 2 x 2 tiles of 32x32: first with `setTileBytes` (set before the pipeline),
    then with `setTileBuffer` + `setTileBufferOffset`. The readback must be exact: every pixel is (R, G, B, A) =
    (4 lx + ly % 4 + 8, 4 lx + ly % 4, 100, 255).
  - Plain, the maker refuses by name.
  - In either mode it then calls the completion handler form (which must answer as the other did) and
    `requiredThreadsPerTileThreadgroup` of a render pipeline. It also calls the eleven tile binds with no tile
    render pipeline bound (the command buffer completes) and `dispatchThreadsPerTile:` with none bound (the command
    buffer fails by name). Each call is named before it is made.
