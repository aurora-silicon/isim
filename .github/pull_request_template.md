<!--
Fill in every section. Pull requests with sections left blank or deleted are sent back.
Answer these from what you actually did; AGENTS.md has the rules behind each one. No AI attribution (AGENTS.md rule 5).
-->

## What and why

<!-- One change per pull request. What problem does it solve (link the issue), and what does it change? -->

- **On Apple's simulator:** <!-- Does Apple's simulator behave this way? If yes, this change matches it (say how you
  know). If not, what is it for, and who does it help (something only Linux needs, a tool for agents, a stand-in)?
  AGENTS.md section 6. -->

## Fit

- **Existing code searched:** <!-- What already does this job, or something close? Name the files/functions you
  checked (AGENTS.md "Where things live"). If you reuse or extend one, say which. If none exists, write "none" and how
  you searched. -->
- **Layer:** <!-- Why this file/module/repo is the right home (e.g. metal2vulkan runtime vs mtlvk; a per-phone service
  vs host-wide state; core vs hub vs CLI). -->

## Tested

<!-- How you tested it for real, as a user would: commands, device and runtime (e.g. iPhone 17 Pro, iOS 27.2),
before/after numbers or screenshots. "CI passes" is not enough. Say what you could not test and why. -->

- **Apple parity:** <!-- If the change touches behaviour Apple's simulator also has: did you run the same app, check
  or input on Apple's simulator on Mac hardware (e.g. `tests/apps/sdkcov/ref-mac.sh`) and compare? Say what Apple
  does and whether x86Sim now matches; if it deliberately differs, say why and add the PARITY.md row. Write
  "not applicable" (and why) or "no Mac available" if so. -->

## Docs

<!-- Tick only the items this pull request did. Leave the rest unticked, with no note. -->

- [ ] A workaround (something skipped, faked or approximated) has its row in `docs/WORKAROUNDS.md` with the faithful fix
- [ ] New `X86SIM_*` / `MTLVK_*` knobs are documented (docs and `x86sim.env.example`)
- [ ] User-visible behaviour is reflected in USAGE / PARITY / ARCHITECTURE as needed
