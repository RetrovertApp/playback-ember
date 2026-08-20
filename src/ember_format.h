#pragma once

#include "ember_types.h"

// Ember file magic and version
#define EMBER_MAGIC 0x52424D45 // "EMBR" little-endian
// v4: the WASM section is gone; EIR is the sole code section and carries the
// runtime layout header that used to live in the WASM one (ADR 0005, issue #64).
// v5: engine_id is reserved-must-be-zero (ADR 0006 §8).
#define EMBER_VERSION 5

// The container is forward-compatible: a reader accepts any version up to its
// own and skips section types it does not know (ADR 0006 §7). Only a *newer*
// file is rejected.
//
// engine_id was written as the generator id through v4 and read by nobody, so
// the must-be-zero rule can only bite on files that were written after it
// existed — hence the separate floor rather than a bare `!= 0` check.
#define EMBER_VERSION_ENGINE_ID_RESERVED 5

// Per-section compression algorithms (Ember_SectionEntry.compression).
#define EMBER_COMP_NONE 0 // stored uncompressed
#define EMBER_COMP_ZSTD 1 // zstd frame (decompressed_size known up front)
// 2/3 reserved for zlib/xz should we ever need them.

// Generator IDs (Ember_Meta.generator_id) — which synth driver produced the song.
// Mirrors the GenDriver.generator_id values in tools/gen_*.c.
#define EMBER_GEN_GENERIC 0
#define EMBER_GEN_4KLANG 1
#define EMBER_GEN_OIDOS 2
#define EMBER_GEN_JINGLER 3
#define EMBER_GEN_MENTOR_SYNTH 4 // Mentor's custom x87 synth (Elevated & later TBC intros)
#define EMBER_GEN_CLINKSTER 5    // Clinkster — Blueberry's pre-Jingler precalc synth (Loonies et al.)
#define EMBER_GEN_KKLANGZEUG 6   // .kklangzeug — Gargaj/tsw (Ümlaüt) hand-written x86 asm softsynth
#define EMBER_GEN_SOINTU 7       // Sointu — vsariola's 386/amd64/wasm bytecode-VM fork of 4klang

// Does this synth fill the output buffer as it renders, so a player could
// consume audio before the render finishes?
//
// A property of the synth, not the song, so generator_id decides it — no
// separate field. Measured with `EMBER_PROBE_OUTPUT=1 snapshot_eir_jit`, which
// tracks the buffer's fill frontier across the render:
//
//   4klang        frontier climbs linearly through the render   yes
//   jingler       "                                             yes
//   sointu        "                                             yes
//   kklangzeug    0% until the end, then all of it              no
//   oidos         "  (tone-major render; see the doc below)     no
//   mentor_synth  whole buffer written in the first 30 ms of a
//                 3.25 s render, then untouched — anomalous,
//                 not understood, treated as non-incremental    no
//   clinkster     untested (no .emr on hand)                    no
//
// Do NOT derive this from the write cursor. The cursor is now wired for all
// three (sointu spills its output pointer to a stack slot 8 bytes below the
// entry ESP, and the lifter publishes jingler's frame index — see
// Ember_EirHeader.cursor_va), but a synth that streams and a synth whose cursor
// happens to be wired are different facts, and it was the second one that was
// wrong for months. Measure the buffer.
//
// Tick count is not a proxy either — kklangzeug renders 1 tick and jingler
// renders 1 tick, yet only jingler streams.
//
// Unknown generators default to non-incremental: that costs a wait, whereas the
// wrong guess the other way plays unrendered silence.
// See docs/history/2026-07-28-oidos-render-shape.md.
static inline int ember_gen_is_incremental(u32 generator_id) {
    return generator_id == EMBER_GEN_4KLANG || generator_id == EMBER_GEN_JINGLER
           || generator_id == EMBER_GEN_SOINTU;
}

// Section type FourCCs (stored as u32 little-endian)
#define EMBER_SECT_INFO 0x4F464E49 // "INFO"
#define EMBER_SECT_META 0x4154454D // "META"
#define EMBER_SECT_BCOD 0x444F4342 // "BCOD"
#define EMBER_SECT_PDAT 0x54414450 // "PDAT"
#define EMBER_SECT_TRAK 0x4B415254 // "TRAK" — decoded tracker model (optional; see decode_tracker drivers)
#define EMBER_SECT_EIR 0x30524945  // "EIR0" — custom register IR code payload (ADR 0005)

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// File header

typedef struct {
    u32 magic;    // EMBER_MAGIC = 0x52424D45 ("EMBR")
    u8 version;   // EMBER_VERSION
    u8 engine_id; // reserved, must be 0 from EMBER_VERSION_ENGINE_ID_RESERVED on
    u16 section_count;
} Ember_FileHeader;

typedef struct {
    u32 type;              // FourCC
    u32 offset;            // from file start, to the (possibly compressed) payload
    u32 size;              // on-disk payload size in bytes (compressed size if compression != NONE)
    u32 compression;       // EMBER_COMP_* — algorithm used for the on-disk payload
    u32 uncompressed_size; // logical size after decompression (== size when compression == NONE)
} Ember_SectionEntry;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// INFO section (optional metadata)

typedef struct {
    char title[64];
    char author[64];
    char comment[128];
} Ember_Info;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// META section

typedef struct {
    u32 generator_id; // which driver produced this (0 = generic)
    u32 sample_rate;
    u32 total_samples;      // total output sample count
    u32 num_channels;       // output channels (typically 2)
    u32 output_sample_size; // bytes per output sample per channel (4=float32, 2=int16)
    u32 workspace_size;
    u32 buffer_size;
    // Tick-based fields (0 if not applicable)
    u32 samples_per_tick;
    u32 max_ticks;
    // Generator-specific fields (0 if not applicable)
    u32 max_instruments;
    u32 max_patterns;
    u32 pattern_size_shift;
    // VA offsets for flat memory layout (needed by player)
    u32 va_base_ptr; // workspace start VA
    u32 va_buf_ofs;  // buf_ofs VA (buffer = va_buf_ofs + 4)
} Ember_Meta;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// PDAT section — generic player data blob

typedef struct {
    u32 data_size;    // total blob size in bytes
    u32 data_base_va; // original VA base (for debugging/reference)
} Ember_PdatHeader;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// BCOD section — raw bytecode blob (legacy, kept for backward compatibility)

typedef struct {
    u32 bytecode_size;    // total size of the bytecode blob
    u32 flat_base_va;     // flat memory base VA (CRINKLER_BASE), for computing flat offsets
    u32 flat_region_size; // total bytes needed for the flat memory region
} Ember_BcodHeader;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// TRAK section — decoded tracker model (optional; tracker generators emit it)
//
// A self-contained, generator-agnostic decode of the synth's pattern/order data
// (see docs/design/playback-metadata-scopes.md). The host needs zero knowledge
// of 4klang's byte layout: it reads the order list and pattern rows directly.
// Adding TRAK is purely additive — older readers skip the unknown section, and a
// newer reader loading a TRAK-less file (Oidos/Jingler, or any pre-TRAK 4klang)
// simply finds no section. No META change / version bump.
//
// On-disk layout: Ember_TrakHeader, then
//   u8          order_list[track_count * order_len]   // [track*order_len + pos]
//   Ember_TrakRow rows[pattern_count * pattern_size]    // [pat*pattern_size + row]

// Row-cell kind classification (mirrors tools/trak_model.h TrakKind; the numeric
// values are pinned here as the on-disk encoding). EMPTY is 0 so a zeroed row
// reads as "no event".
#define EMBER_TRAK_EMPTY 0 // no event this row (the synth's gate/release advances)
#define EMBER_TRAK_NOTE 1  // note trigger; `note` holds the semitone number
#define EMBER_TRAK_HOLD 2  // sustain the currently-playing note unchanged
#define EMBER_TRAK_OFF 3   // explicit note-off (4klang never emits this; EMPTY doubles as off)

typedef struct {
    u8 note; // semitone number — only meaningful when kind == EMBER_TRAK_NOTE
    u8 kind; // EMBER_TRAK_*
} Ember_TrakRow;

typedef struct {
    u32 track_count;      // tracks (4klang: instruments); track index == scope channel
    u32 order_len;        // song length in patterns (order positions per track)
    u32 pattern_size;     // rows per pattern (1 << pattern_size_shift)
    u32 pattern_count;    // distinct patterns (max referenced order index + 1)
    u32 samples_per_tick; // audio samples advanced per row/tick
    u32 sample_rate;      // output sample rate (Hz)
} Ember_TrakHeader;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// EIR section — custom register IR code payload (ADR 0005)
//
// The sole code section. Layout on disk is Ember_EirHeader followed by the
// serializer's wire format (what eir_module_parse consumes). The header carries
// the flat-memory layout a player needs to set up before entering the code —
// this used to live in the WASM section's header, which is gone along with the
// wasm path (issue #64).

typedef struct {
    u32 header_size;      // bytes of this header; the IR payload starts at header_size
    u32 flat_base_va;     // flat memory base VA (for memory layout setup)
    u32 flat_region_size; // total bytes needed for the flat memory region
    u32 output_va;        // VA where audio output is written (offset into flat memory)
    u32 initial_esp;      // initial ESP value (stack pointer in flat memory)
    // Per-channel scope layout (ADR 0002). The lifted code writes each channel's
    // contribution into a full-length int16 buffer in flat memory during render;
    // these fields let the player read channel c's samples back as scope[c][frame].
    // 4klang taps every instrument's post-pan stereo slot; Oidos taps every track
    // (per-track f64 accumulator shadow, converted to global-peak-scaled stereo
    // int16 by an epilogue). All zero when the song has no per-channel tap (Jingler,
    // or 4klang/Oidos where the tap anchors were not located) — master scope only.
    u32 scope_channel_count;  // number of per-channel buffers (0 = none)
    u32 scope_channel_width;  // samples per channel frame (int16): 2 = stereo, 1 = mono
    u32 scope_base_va;        // channel c buffer at scope_base_va + c*scope_channel_stride
    u32 scope_channel_stride; // bytes per channel buffer (= total_samples * channel_width * 2)
    // VA of the guest's live output write cursor: the stack slot the synth
    // re-writes with its advanced output pointer after each committed frame.
    // The player seeds it with output_va and derives frames_available from it.
    // Which slot that is depends on the synth's entry prologue — 4klang reads
    // and writes back [esp+4], sointu's entry pushes ebp and then the output
    // pointer, so its live slot is 8 bytes BELOW the entry ESP. Files written
    // before this field existed have header_size == EMBER_EIR_HEADER_SIZE_V1;
    // readers must fall back to initial_esp + 4 for those.
    u32 cursor_va;
} Ember_EirHeader;

// Size of Ember_EirHeader before cursor_va was appended. Readers accept headers
// this small; anything smaller is malformed.
#define EMBER_EIR_HEADER_SIZE_V1 36
