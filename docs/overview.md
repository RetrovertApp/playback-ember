# Ember — Project Overview

Ember makes the music of 4k/8k demoscene intros playable on its own. Those intros
carry their soundtrack not as audio data but as a tiny software synthesizer plus a
score, compiled into a few kilobytes of x86 code inside a compressed Windows
executable. The music only exists while that executable runs. Ember pulls the
synthesizer out of the executable and re-hosts it in a portable form, so the song
can be rendered bit-for-bit identical to the original — on any platform, decades
later, with no dependency on the original binary, Windows, or an x86 CPU.

The result is a single self-contained song file, `.emr`, and a small
dependency-free library that plays it.

## The idea

An intro's synth is just code: a routine that, given its embedded instrument and
song data, fills a buffer with audio samples. Rather than emulating the whole
executable, Ember isolates exactly that routine and its data, translates the x86
machine code into a portable intermediate representation, and stores both in the
song file. Playback then means executing that translated code again. Because the
translation is mechanical — every original instruction is preserved, none skipped
or approximated — the rendered audio matches the original synth's output exactly.

## From executable to song file

Producing an `.emr` is an offline process with a few conceptual stages:

1. **Depacking.** Intros are compressed with an executable packer (typically
   Crinkler). The first step recovers the flat, decompressed memory image the
   intro would have after its own unpacker ran.

2. **Detection.** Each supported synthesizer family (4klang, Sointu, Oidos,
   Jingler, Clinkster, kklangzeug, mentor_synth, …) has a recognizable shape in
   memory — characteristic code sequences, data layouts, or constants. A
   per-family detector identifies which synth the intro uses and locates its
   entry points, instrument data, and song data. Everything downstream of
   detection is generator-agnostic: the rest of the pipeline sees a uniform
   description of "code to run, data it needs", never family-specific concepts.

3. **Lifting.** The synth's x86 code is translated instruction by instruction
   into a portable form. This is a strict, mechanical translation: if the
   original CPU executes an instruction, the lifted code executes its
   equivalent. Some synths generate their DSP code at run time; for those, the
   code generation is emulated first and the generated code is what gets lifted.

4. **Serialization.** The lifted code is lowered to EIR (Ember's own compact
   register-based IR), optimized offline, and written into the `.emr` together
   with the player data blob, metadata, and — for synths that have one — a
   decoded tracker model. Sections are individually compressed, so a complete
   song is typically tens of kilobytes.

Every extraction is validated against an oracle: the original x86 code executed
under CPU emulation. A song only counts as extracted when the portable render is
bit-exact against (or within a documented epsilon of) what the original code
produces.

## The `.emr` file

An `.emr` (magic `EMBR`) is a sectioned container:

- **INFO** — optional title / author / comment.
- **META** — playback parameters: sample rate, song length, render shape,
  channel layout.
- **PDAT / PDTS** — the synth's data: whatever the original code read —
  instrument definitions, the song's note/sequence data in the synth's native
  form, precomputed tables (`PDTS` stores sparse chunks to omit large zero gaps).
- **EIR** — the code payload: the lifted synth as Ember IR.
- **TRAK** — optional decoded tracker model (patterns, order lists, rows), for
  synth families that have a tracker structure worth displaying.
- **TRKX** — optional extended tracker metadata and planar streams (volume,
  instrument, effects).

Unlike traditional music players that only parse song data, Ember executes code
embedded in `.emr` files — and by default JIT-compiles that code to native
machine instructions in-process on Linux and macOS (x86-64 and AArch64).
Although payloads are validated at load time and run over an OS guard-banded
memory reservation, a JIT compiler carries a larger attack surface than a purely
data-driven player. Only play `.emr` files from sources you trust, or disable
the JIT (`-DEMBER_JIT_ENABLE=OFF` / `EMBER_EIR_ENGINE=interp`) and isolate
playback in a sandboxed process when handling untrusted files.

## Playback

The player loads an `.emr` and executes its EIR payload to render audio. Two
execution engines exist, with identical observable behavior:

- a **reference interpreter**, portable C, runs anywhere;
- **JIT backends** for x64 and aarch64, which compile EIR to native code at load
  time for near-native rendering speed.

Both are dependency-free — no Wasm runtime, no compiler framework, no
OS-specific services beyond memory allocation and threads. The JITs are
Ember's own code generators: nothing downstream of the `.emr` compiles
through LLVM or any other external backend. The host application owns the audio
device and the real-time clock; the player renders on a background thread and
the host pulls finished frames.

How soon playback can start depends on the synth's **render shape**, a property
of the synth family recorded in the file:

- **Progressive** synths commit frames as they go, so playback begins almost
  immediately while rendering continues ahead of the play cursor.
- **Monolithic** synths fill the entire song in one opaque call, so playback
  waits for the render to finish.

## Playback metadata

Beyond raw audio, Ember surfaces what the synth is *doing*, so a host can
visualize the song as it plays:

- **Tracker view** — for families with pattern/order structure, the current
  row, pattern, and per-track notes, synced to the playback position.
- **Master scope** — a window of the mixed output at the playhead; available
  for every song.
- **Per-channel scopes** — each instrument/voice's pre-mix waveform, captured
  during the single real render (a "tap") so the bit-exact mix is untouched.
  Available where extraction could resolve the synth's per-channel structure;
  songs without it fall back to the master scope.

All metadata queries are driven by the host's playback position, not the render
position, so what is shown matches what is heard.

## Code layout

The project splits into two halves with very different lifetimes:

- **The player** — the `.emr` reader, EIR interpreter, JIT backends, validator,
  and playback engine. Small, portable, dependency-free C; this is the shipping
  code, and the part embedded into host applications (for example as a
  playback plugin, where these sources are vendored directly).
- **The extraction pipeline** — depacker, per-family detectors, lifter,
  serializer, and the validation/oracle harness. Offline tooling; it needs
  heavyweight dependencies the player never sees — Capstone for disassembly,
  CPU emulation for the oracle, and LLVM, whose IR serves as the lifter's
  intermediate form on the way to EIR (that is LLVM's only role: it never
  generates the code that ships in or runs from an `.emr`).

A host that only plays `.emr` files needs only the first half.
