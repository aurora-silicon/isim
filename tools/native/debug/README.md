# Native debugging tools

These come from the first bring-up on a Mac (docs/native/NATIVE-NOTES.md describes how they were used).

| Tool | What it does |
|---|---|
| `stk.sh <pgrep -f pattern> [out]` | attaches gdb (from the holder's namespaces) to a running Darling process, prints each thread's pc/lr and x29 frame chain (symbolize them with cachesym.py) |
| `cachesym.py <cache main file> <addr>...` | finds the image and nearest symbol for unslid dyld shared cache addresses |
| `psamp.c` | user-space IP sampler (perf_event_open cpu-clock, inherited): `psamp <period_us> <out> cmd args...`. Build: `cc -O2 -o psamp psamp.c` |
| `tsdscan.c` | counts Darwin TSD / CPU-number reads in a dyld cache file's executable mappings. Build: `cc -O2 -o tsdscan tsdscan.c` |
| `isdata-sheet.py <IconsCache/<uuid> dir> <out.png>` | a contact sheet of an icon store's bitmaps (iconservices .isdata: RGBA16F or 8-bit), to see what a device or golden will show without booting it (docs/native/GOLDEN.md section 5). Needs ImageMagick |

stk.sh uses `$ISIM_WORK` (default `~/isim-native`) as tools/native/build.sh does.
