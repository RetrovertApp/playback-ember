#pragma once

// Ember Reader — loads a .emr file into runtime structures for playback

#include "ember_format.h"
#include "ember_types.h"

// Decoded tracker model (4klang), loaded from the optional TRAK section. The
// order_list/rows pointers reference into an owned buffer (trak_section, freed by
// ember_free); they are stable for the song's lifetime. All zero / NULL when the
// song has no TRAK section (see Ember_Song.has_tracker).
typedef struct {
    u32 track_count;           // tracks (4klang: instruments); track index == scope channel
    u32 order_len;             // song length in patterns (order positions per track)
    u32 pattern_size;          // rows per pattern (1 << pattern_size_shift)
    u32 pattern_count;         // distinct patterns
    u32 samples_per_tick;      // audio samples advanced per row/tick
    u32 sample_rate;           // output sample rate (Hz)
    const u8* order_list;      // track_count*order_len bytes; [track*order_len + pos]
    const Ember_TrakRow* rows; // pattern_count*pattern_size rows; [pat*pattern_size + row]
} Ember_Tracker;

// Global tracker cursor at a playback sample: one (order_pos, row) highlights the
// current row across every track (all tracks share the tick clock). At order_pos,
// track t plays pattern order_list[t*order_len + order_pos].
typedef struct {
    u32 order_pos;
    u32 row;
} Ember_TrackerPos;

// Loaded song data (all pointers reference into the loaded file buffer)
typedef struct {
    // Info (optional)
    char title[64];
    char author[64];
    char comment[128];

    // Metadata
    Ember_Meta meta;

    // Player data (writable copy of PDAT blob)
    u8* player_data;
    u32 player_data_size;
    u32 player_data_base_va;

    // Bytecode (BCOD section — legacy bytecode path)
    const u8* bytecode;
    u32 bytecode_size;
    u32 flat_base_va;
    u32 flat_region_size;

    // EIR — custom register-IR code payload (EIR0 section; ADR 0005). The sole
    // code section. eir_section is the owned decompressed buffer (freed by
    // ember_free) and is NULL if the section is absent; eir_data/eir_size point
    // at the serializer wire format inside it (past Ember_EirHeader), which
    // eir_module_parse consumes.
    u8* eir_section;
    const u8* eir_data;
    u32 eir_size;
    // Flat-memory layout from Ember_EirHeader. Zero when there is no EIR section.
    u32 eir_flat_base_va;
    u32 eir_flat_region_size;
    u32 eir_output_va;
    u32 eir_initial_esp;
    u32 eir_cursor_va; // live output write cursor (see Ember_EirHeader.cursor_va)
    // Per-channel scope layout (ADR 0002), copied from the EIR header. All zero
    // when the song exposes no per-channel scopes (master scope only).
    u32 eir_scope_channel_count;  // number of per-channel buffers (0 = none)
    u32 eir_scope_channel_width;  // samples per channel frame (int16): 2 = stereo, 1 = mono
    u32 eir_scope_base_va;        // channel c buffer at eir_scope_base_va + c*eir_scope_channel_stride
    u32 eir_scope_channel_stride; // bytes per channel buffer

    // Tracker model (optional TRAK section; emitted by the generators that have a
    // tracker — 4klang, mentor_synth, kklangzeug, clinkster). has_tracker is
    // 0 when the section is absent, leaving `tracker` zeroed. trak_section is the
    // owned decompressed TRAK buffer the tracker pointers reference (freed by
    // ember_free).
    int has_tracker;
    Ember_Tracker tracker;
    u8* trak_section;

    // The raw file buffer (caller owns this)
    u8* file_data;
    i32 file_size;
} Ember_Song;

// Load a .emr file. Caller must free song->file_data when done.
// Returns 0 on success, -1 on error.
i32 ember_load(Ember_Song* song, const char* path);

// Load a .emr image already resident in memory. The reader takes its own copy,
// so the caller may release data as soon as this function returns.
i32 ember_load_memory(Ember_Song* song, const void* data, u64 size);

// Free loaded song data
void ember_free(Ember_Song* song);

// Global tracker cursor at a playback sample, using the synth's tick clock:
//   tick = sample / samples_per_tick; order_pos = tick / pattern_size; row = tick % pattern_size
// Returns {0, 0} for a song with no tracker. Past the song's end the (order_pos,
// row) keep advancing per the formula — the caller clamps against order_len if it
// only wants in-song positions.
Ember_TrackerPos ember_tracker_position(const Ember_Song* song, u32 sample);
