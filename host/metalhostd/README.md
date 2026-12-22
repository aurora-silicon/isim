# metalhostd (+ vkmtl)

`arm64*/metalhostd` are built binaries, rebuilt once per integration merge from the
merged sources. Kits ship their own clean rebuild instead of committing one.

Rebuild from a commit on Linux (clang + ld64.lld, SDKs from `make sdks`):

```
MH=$(mktemp -d) && git archive <rev> build cli host/metalhostd | tar -x -C "$MH" \
  && ln -s "$PWD/sdks" "$MH/sdks" \
  && (cd "$MH" && X86SIM_ROOT=$MH X86SIM_SCRATCH=$MH/scratch bash build/mac-build-arm64-shims.sh metalhostd)
# result: $MH/host/metalhostd/arm64/metalhostd
```

Run it from a checkout whose `sdks/` holds `MacOSX.sdk` and `iPhoneSimulator.sdk`. Record the
clang and ld64.lld versions in the commit that updates a tracked binary: a different toolchain
gives a different binary from the same source.
