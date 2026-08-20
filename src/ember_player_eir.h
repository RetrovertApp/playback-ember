/*
 * ember_player_eir.h — Ember player backed by the EIR reference interpreter
 *
 * The shipping player. Loads the custom register-IR payload from the Ember EIR
 * section (ADR 0005) and executes it with the dependency-free C interpreter
 * (ember_eir_interp). The player links only the C runtime, zstd (container
 * decompression) and libm — no external SDK, no LLVM.
 */

#ifndef EMBER_PLAYER_EIR_H
#define EMBER_PLAYER_EIR_H

#include "ember_reader.h"
#include "ember_types.h"
#include <stdbool.h>

typedef struct EirPlayerState EirPlayerState;

/* Playback capabilities — what live-visualization data this song exposes.
 * Contract documented in docs/design/playback-metadata-scopes.md. */
typedef struct {
    bool has_tracker;    /* tracker/pattern model available (4klang TRAK section) */
    u32 channel_count;   /* per-channel scopes available; 0 = master only */
    u32 channel_width;   /* samples per channel frame: 2 = stereo, 1 = mono; 0 if no channels */
    bool is_progressive; /* true = play-while-render; false = must finish rendering first */
    u32 sample_rate;
    u32 total_samples;
} Ember_EirPlaybackCaps;

/* Report the song's playback capabilities. Safe to call any time after
 * create() (does not require the worker to have started). */
Ember_EirPlaybackCaps eir_player_caps(EirPlayerState* state);

/* Master output scope: up to `window` already-rendered mixed frames in a
 * trailing window ending at frame `sample` (inclusive) — i.e. frames
 * [sample-window+1 .. sample], so out's LAST frame corresponds to `sample`.
 * The window clamps at the start of the song (a partial window near sample 0).
 *
 * Written as interleaved f32 (L,R for stereo), mirroring the int16->f32
 * conversion in eir_player_read(). `out` must hold window * num_channels
 * floats. Only frames actually rendered are returned. Returns frames written. */
u32 eir_player_master_scope(EirPlayerState* state, u32 sample, u32 window, f32* out);

/* Per-channel scope (4klang): up to `window` already-rendered frames of channel
 * `ch`'s pre-mix contribution in a trailing window ending at frame `sample`
 * (inclusive) — same windowing/clamping as eir_player_master_scope. ch must
 * be in [0, caps.channel_count); out of range or a song with no per-channel
 * scopes returns 0.
 *
 * Written as interleaved f32 (caps.channel_width floats per frame; L,R for
 * 4klang stereo), int16 source converted to float in [-1, 1] like
 * eir_player_read. `out` must hold window * caps.channel_width floats. Only
 * frames actually rendered are returned. Returns frames written. */
u32 eir_player_channel_scope(EirPlayerState* state, u32 ch, u32 sample, u32 window, f32* out);

/* Render progress in [0.0, 1.0]. Fine-grained for progressive 4klang
 * (advances as frames commit); binary 0.0 until done then 1.0 for the
 * whole-song synths (oidos, kklangzeug, mentor_synth), which commit nothing
 * until entry() returns — see ember_gen_is_incremental(). Reaches
 * 1.0 once rendering completes. */
f32 eir_player_render_progress(EirPlayerState* state);

/* Initialize the EIR player with a loaded song (must have an EIR section —
 * every ripped .emr has one). Parses + validates the EIR module and reserves the flat
 * memory region. Returns NULL on failure.
 *
 * Reads EMBER_EIR_ENGINE from the environment: `interp` pins the reference
 * interpreter, skipping the JIT on an ISA that has a backend. Anything else
 * (or unset) selects the default engine. */
EirPlayerState* eir_player_create(Ember_Song* song);

/* Start rendering on a background thread. Returns 0 on success.
 *
 * After this call returns, a worker thread is interpreting entry() and writing
 * samples directly into the flat memory region. The caller's thread is not
 * blocked and can do other work while the render runs.
 *
 * NOTE: Reading samples concurrently with the worker is racy. The lifted synth
 * code doesn't enforce memory ordering between sample stores and the
 * output-cursor update, so a concurrent
 * reader can observe the cursor "advanced" while the corresponding sample
 * stores haven't reached visibility. For guaranteed-exact output, wait until
 * eir_player_is_done() returns true (or call eir_player_join()) before
 * reading. */
i32 eir_player_start(EirPlayerState* state);

/* Number of stereo frames the worker has committed to flat memory so far.
 * (A frame is one L+R sample pair.)
 *
 * Monotonically non-decreasing. See the ordering caveat on
 * eir_player_start() — this value can lead the actually-visible sample data
 * during a live render, so it should only be trusted once the worker has
 * finished. */
u32 eir_player_frames_available(EirPlayerState* state);

/* Read up to `num_frames` stereo frames starting at `frame_offset` into
 * `out` as interleaved float32 (L,R,L,R...).
 *
 * Int16 synth output is converted to float32 in [-1.0, 1.0] on the fly.
 * Does NOT block: returns the number of frames actually read.
 *
 * See the ordering caveat on eir_player_start(): for reliable output,
 * only read after the worker has finished. */
u32 eir_player_read(EirPlayerState* state, u32 frame_offset, u32 num_frames, f32* out);

/* True if the background worker has finished (entry returned). */
bool eir_player_is_done(EirPlayerState* state);

/* Render outcome after completion: 0 on success, -1 on failure. Returns 1
 * while rendering has not finished (including before start). */
i32 eir_player_render_result(EirPlayerState* state);

/* Block until the background worker has finished.
 * No-op if no worker has been started. */
void eir_player_join(EirPlayerState* state);

/* Convenience: start, join, read the full song into output.
 * Output buffer must hold total_samples * num_channels floats.
 * Returns 0 on success, -1 on error. */
i32 eir_player_render_all(EirPlayerState* state, f32* output);

/* Free player state (joins worker if still running). */
void eir_player_destroy(EirPlayerState* state);

#endif /* EMBER_PLAYER_EIR_H */
