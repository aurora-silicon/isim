# MetalCoverage

A regression suite for the simulator's Metal: one test per Metal feature, run by an iOS-simulator app that is built on
Linux. Every result is checked on the CPU. The checklist is the iOS SDK itself: `inventory.py` lists every method and
property that the iPhoneSimulator SDK's Metal headers declare for iOS, and the report measures the tests against that
list.

```sh
tests/metal/coverage/run.sh                  # build, install, run on the CLI's device; writes a report
tests/metal/coverage/run.sh --only render/   # one area, or any substring of test names
tests/metal/coverage/build.sh                # just the app: $X86SIM_SCRATCH/mtlcov/MetalCoverage.app
```

`run.sh` uses the device of `x86sim install` (`X86SIM_DEVICE` / `X86SIM_STATE`). It writes `results.tsv`,
`covers.tsv`, the launch logs and `report.html` under `$X86SIM_SCRATCH/mtlcov/run-<time>/` (or `--out DIR`). A test
that crashes or hangs is charged to that test, and the app is relaunched at the next one.

## Results

| status | meaning |
|---|---|
| PASS | the feature works; with `claimed=0`, it works although the device does not advertise it |
| FAIL | this stack gets it wrong (the detail says how) |
| CLIENT | Apple's simulator client (MTLSimDriver, or its shader compiler) deviates from iOS itself, as on a Mac |
| REFUSED | Apple's client or Metal's validation refuses the call (an assertion), as on a Mac's simulator |
| CRASH, HANG | the process died, or the app's watchdog (`MTLCOV_TIMEOUT`, default 20 s) ended a test |

## Ground truth

The same app runs unchanged in Apple's iOS simulator on a Mac. Install it with `xcrun simctl install`, then launch it
with `SIMCTL_CHILD_MTLCOV_EXIT=1 SIMCTL_CHILD_MTLCOV_FROM=<n> xcrun simctl launch --console-pty`, starting again after
a crash from the next index. Copy the `launch-<n>.log` files back and run `collect.py <dir>` and then
`report.py <dir>`. A test that fails on both is probably a test bug, or behaviour of Apple's client (CLIENT). A test
that fails only here is a bug of this stack.

## Writing a test

Tests live in `t_<area>.m`; see the header of `mtlcov.h`. A test lists the `Owner selector` pairs it exercises (the
report counts them against the inventory). It states what the device claims with `MC_CLAIM(...)`. It checks results
with `MC_CHECK`, and uses `MC_CLIENT_CHECK` where Apple's own simulator deviates from iOS. Shaders are compiled from
source at run time (`mc_lib`), so the suite needs no Mac to build.

## apicov: the API coverage check

`apicov.py` lists the public Metal methods an app can call that the simulator answers badly, without running
anything. It works from the iOS SDK headers (clang's AST) and the 27.3 runtime's binaries: MTLSimDriver and
MetalSerializer from disk, and Metal and QuartzCore from the dyld cache through ipsw. `machobjc.py` reads their
Objective-C metadata and arm64 code. It also reads libsimshim's source for the methods libsimshim adds: each
`class_addMethod` whose class and selector it can resolve, and the tables `IMPL_TABLES` names (mesh shaders,
`host/simshim/compat/simshim_mesh.m`), each installed by a function of `IMPL_TABLE_SITES`. For each
protocol an app gets an object of, it takes the live class (checked against the code that makes it) and reports
each required method that is:
- missing: the app dies on "unrecognized selector";
- raises: it only calls -doesNotRecognizeSelector: (Metal's abstract `_MTL*` methods);
- refuses: libsimshim answers it only to refuse its feature by name, with no abort and no exception (the tables
  `TABLES` names: tile shading, `host/simshim/compat/simshim_tile.m`). It stays a gap, tagged `refuse`, until the
  feature is carried;
- aborts: it always ends in MTLReportFailure or an assertion, e.g. "not supported in the simulator" from
  -[MTLSimDevice newRenderPipelineStateWithMeshDescriptor:...]. Apple's runtime answers YES to respondsToSelector:
  for these.

hidden: `host/simshim/compat/simshim_respond.h` is our own table of every method that raises or aborts, by the
class whose own method is the stub. In a user-installed app libsimshim's respondsToSelector: and
+instancesRespondToSelector: answer NO for each while that stub is what the object's class runs, and YES once a real
implementation is in: a lane that closes a gap drops its line here and needs no edit there. MetalTools' wrappers
(MTL_DEBUG_LAYER, API and shader validation) ask the object they wrap. System processes keep Apple's answers.
apicov shows these as `hidden` with the stub's class, and fails on a raises or aborts method the table lacks
(required or optional) and on an entry the runtime does not bear out. `tests/metal/native/test_respond.py` keeps
the table and the raises and aborts lines of `apicov-gaps.txt` in step. Methods that raise or abort only on some
paths (`guarded`, `aborts-if`: an attributeStride setter, -accelerationStructureSizesWithDescriptor:) are
implemented and answer YES.

`apicov-features.txt` (our own table, from Apple's public feature set tables) lists, for each feature, its GPU
families, its public query, the query Metal asks itself, and its entry points. It also lists the families each
mode claims: native profile 10, native profile 12 and the plain build. For every claimed feature the check reads
the queries' answers from the code: _MTLDevice's feature queries mostly end in `supportsFamily:0`, which answers
NO whatever the family, and libsimshim answers some itself per mode (`host/simshim/compat/simshim_features.h`, whose
rows the check reads). A feature is a gap when it is claimed and either an entry point fails, or Metal's own query
answers NO and there is no public query to ask first (sparse textures: Apple6). A feature whose public query answers
NO in a mode that claims it is refused, the API's own way: its `no` line says why, and the check reports a refusal
with no `no` line, and a `no` line for a mode that answers YES.

`apicov-gaps.txt` is our own list of every gap and what we do about it: `refuse`, `fixing`, `must` or `later`.
`tests/metal/native/test_apicov.py` fails on a gap the list lacks and on a line that is no longer a gap. It skips
the full check when the SDK, the runtime, ipsw or clang is missing.

    python3 tests/metal/coverage/apicov.py            # gaps by protocol, then features by mode
    python3 tests/metal/coverage/apicov.py --table    # one line per gap: method, class, state, tag, feature (families: modes)
    python3 tests/metal/coverage/apicov.py --json

ipsw's class dumps are cached by dyld cache UUID in `$APICOV_CACHE` (default `~/scratch/apicov`), never in the
repository. Nothing generated from Apple's binaries is committed.

The live half runs inside a real app. `apicov.py --selectors <file>` writes the selector list from the SDK. Then
`X86SIM_METAL_COVERAGE=<file>` makes libsimshim (`host/simshim/compat/simshim_coverage.m`) ask respondsToSelector:
of the objects the app gets. It does this once at the app's first command queue and once after its first present.
The objects are the device, the queue, a command buffer and each kind of encoder, the drawable, resources, states
and the Metal 4 objects. It writes the dump in the same gap format, to `X86SIM_METAL_COVERAGE_OUT` or
`apicov-live-<program>-<pid>.txt` next to the list. `apicov.py --live <dump>` compares the dump with the static
check: live classes that differ, and methods one side answers and the other does not (a hidden method counts as
missing: the dump runs in an app). `mtlprobe features [<check>...]` runs each feature's entry points on a device and
prints each check's name before calling it. Its `respond` check asks respondsToSelector: and
+instancesRespondToSelector: of live objects (the device, a command buffer, each encoder, a parallel encoder's
render encoder, an argument encoder, a heap, both pipeline states) for every method of the table they inherit, and
for some that must stay YES, and checks -supportsPlacementSparse; `respond-debug` runs it again in a child with
MTL_DEBUG_LAYER=1. Run as a launchd job (a system process) every answer is Apple's; from an app container's bundle
directory the stubs answer NO.
