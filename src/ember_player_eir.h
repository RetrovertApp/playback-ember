// Ember player for the EIR section payload (ADR 0005) — the shipping player.
//
// Links only the C runtime, zstd (container decompression) and libm: no external SDK,
// no LLVM.

#ifndef EMBER_PLAYER_EIR_H
#define EMBER_PLAYER_EIR_H

#include "ember_reader.h"
#include "ember_types.h"
#include <stdbool.h>

typedef struct EirPlayerState EirPlayerState;

// What live-visualization data this song exposes.
// Contract: docs/design/playback-metadata-scopes.md.
typedef struct {
    bool has_tracker;    // tracker/pattern model available (4klang TRAK section)
    u32 channel_count;   // per-channel scopes available; 0 = master only
    u32 channel_width;   // samples per channel frame: 2 = stereo, 1 = mono; 0 if no channels
    bool is_progressive; // true = play-while-render; false = must finish rendering first
    u32 sample_rate;
    u32 total_samples;
} Ember_EirPlaybackCaps;

// Safe to call any time after create(); does not require a started worker.
Ember_EirPlaybackCaps eir_player_caps(EirPlayerState* state);

// Master output scope: up to `window` already-rendered mixed frames in a trailing window
// ending at frame `sample` (inclusive) — frames [sample-window+1 .. sample], so out's LAST
// frame is `sample`. Clamps at the start of the song (partial window near sample 0).
// Interleaved f32 (L,R), same int16->f32 conversion as eir_player_read. `out` must hold
// window * num_channels floats. Returns frames written; only rendered frames count.
u32 eir_player_master_scope(EirPlayerState* state, u32 sample, u32 window, f32* out);

// Per-channel scope (4klang): channel `ch`'s pre-mix contribution, same windowing and
// clamping as eir_player_master_scope. ch must be in [0, caps.channel_count); out of range
// or a song with no per-channel scopes returns 0. Interleaved f32, caps.channel_width
// floats per frame; `out` must hold window * caps.channel_width floats.
u32 eir_player_channel_scope(EirPlayerState* state, u32 ch, u32 sample, u32 window, f32* out);

// Render progress in [0.0, 1.0]. Fine-grained for progressive 4klang; binary 0.0-then-1.0
// for the whole-song synths (oidos, kklangzeug, mentor_synth), which commit nothing until
// entry() returns — see ember_gen_is_incremental().
f32 eir_player_render_progress(EirPlayerState* state);

// Parse + validate the EIR module and reserve the flat memory region. The song must have
// an EIR section (every ripped .emr does). Returns NULL on failure.
// EMBER_EIR_ENGINE=interp pins the reference interpreter, skipping the JIT.
EirPlayerState* eir_player_create(Ember_Song* song);

// Start rendering on a background thread; returns 0 on success. The caller is not blocked.
//
// Reading samples concurrently with the worker is racy: the lifted synth code enforces no
// memory ordering between sample stores and the output-cursor update, so a reader can see
// the cursor advanced before the stores are visible. For exact output, wait for
// eir_player_is_done() or eir_player_join().
i32 eir_player_start(EirPlayerState* state);

// Stereo frames (one L+R pair each) committed to flat memory so far, monotonically
// non-decreasing. Per the ordering caveat on eir_player_start(), this can lead the visible
// sample data during a live render — only trust it once the worker has finished.
u32 eir_player_frames_available(EirPlayerState* state);

// Read up to `num_frames` frames from `frame_offset` into `out` as interleaved f32
// (L,R,L,R...), converting int16 synth output to [-1.0, 1.0]. Never blocks; returns frames
// actually read. See the ordering caveat on eir_player_start().
u32 eir_player_read(EirPlayerState* state, u32 frame_offset, u32 num_frames, f32* out);

// True once the background worker has finished (entry returned).
bool eir_player_is_done(EirPlayerState* state);

// Render outcome after completion: 0 on success, -1 on failure. Returns 1 while
// rendering has not finished (including before start).
i32 eir_player_render_result(EirPlayerState* state);

// Block until the background worker has finished. No-op if none was started.
void eir_player_join(EirPlayerState* state);

// Start, join, read the full song into output, which must hold
// total_samples * num_channels floats. Returns 0 on success, -1 on error.
i32 eir_player_render_all(EirPlayerState* state, f32* output);

// Frees player state, joining the worker if still running.
void eir_player_destroy(EirPlayerState* state);

#endif // EMBER_PLAYER_EIR_H
