/*
 * ember_player_eir.c — Ember player backed by the EIR reference interpreter
 *
 * Executes the custom register-IR payload from the Ember EIR section (ADR
 * 0005) with the dependency-free C interpreter. The memory model matches
 * snapshot_eir: the guard-banded reservation of eir_jit_mem_reserve, covering
 * the low 32-bit VA space up to the native stack ceiling, indexed directly by
 * virtual address (the pinned base register holds 0), with the interpreter's
 * private alloca arena above it. The render/consumer split mirrors the snapshot
 * player: a worker thread runs entry() to completion while the consumer reads
 * committed frames through the write cursor named by the EIR header.
 *
 * Env: EMBER_EIR_ENGINE=interp  pin the reference interpreter, skipping the JIT
 *                               on an ISA that has a backend. Any other value
 *                               (or unset) selects the default engine.
 */

#include "ember_player_eir.h"
#include "ember_eir_interp.h"
#include "ember_eir_jit.h"
#include "ember_format.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#endif

/* The native JIT's alloca cursor is process-global. Serializing JIT entry
 * keeps independent plugin instances from corrupting each other's cursor. */
#if defined(_WIN32)
static SRWLOCK g_eir_jit_render_lock = SRWLOCK_INIT;
#define EIR_JIT_RENDER_LOCK() AcquireSRWLockExclusive(&g_eir_jit_render_lock)
#define EIR_JIT_RENDER_UNLOCK() ReleaseSRWLockExclusive(&g_eir_jit_render_lock)
#else
static pthread_mutex_t g_eir_jit_render_lock = PTHREAD_MUTEX_INITIALIZER;
#define EIR_JIT_RENDER_LOCK() pthread_mutex_lock(&g_eir_jit_render_lock)
#define EIR_JIT_RENDER_UNLOCK() pthread_mutex_unlock(&g_eir_jit_render_lock)
#endif

/* Flat-memory geometry, identical to snapshot_eir: every VA the base-relative
 * lift can encode lands below the native stack ceiling (0xF0000000); the
 * interpreter's alloca arena sits in the band above it, unreachable by program
 * addresses but still inside the u32 space alloca_sp/alloca_limit require. */
#define EIR_PLAYER_PROG_TOP 0xF0000000u
#define EIR_PLAYER_ALLOCA_ARENA (1u << 20)

struct EirPlayerState {
    Ember_Song* song;
    EirModule mod;

    /* Flat linear memory, VA-indexed: jit_mem.base, the guard-banded 4 GiB
     * reservation, on BOTH engine paths (ADR 0006 §4) — so a header-supplied VA
     * lands on a PROT_NONE band rather than past the end of a plain mapping,
     * with no per-access checks anywhere. */
    uint8_t* mem;
    uint64_t mem_size;

    /* EIR JIT backend (x64 issue #63, a64 issue #65): the default execution
     * engine on every ISA that has one (EMBER_HAVE_EIR_JIT). The interpreter
     * stays as the fallback/anchor — a failed compile falls back. */
    int use_jit;
    EirJitModule jit;
    EirJitMem jit_mem;

    /* Background render thread state. The worker owns the interpreter context
     * while running; the main (consumer) thread only reads raw bytes from
     * `mem` — the same discipline a sandboxed runtime applies to its linear
     * memory. */
#if defined(_WIN32)
    HANDLE worker;
#else
    pthread_t worker;
#endif
    bool worker_started;
    atomic_bool render_done;
    int render_rc;

    /* Cached for cross-thread reads (set before spawning worker) */
    uint32_t output_va;
    uint32_t cursor_va;
    uint32_t frame_bytes; /* num_channels * output_sample_size */
};

/* ---- Player API ---- */

EirPlayerState* eir_player_create(Ember_Song* song) {
    if (!song->eir_section || song->eir_size == 0) {
        fprintf(stderr, "eir_player: no EIR section in Ember file (rip with --eir?)\n");
        return NULL;
    }
    if (song->eir_cursor_va == 0 || song->eir_output_va == 0) {
        fprintf(stderr, "eir_player: missing EIR-header layout (cursor=0x%x out=0x%x)\n", song->eir_cursor_va,
                song->eir_output_va);
        return NULL;
    }

    EirPlayerState* state = (EirPlayerState*)calloc(1, sizeof(EirPlayerState));
    if (!state)
        return NULL;
    state->song = song;

    char err[256] = { 0 };
    if (eir_module_parse(song->eir_data, song->eir_size, &state->mod, err, sizeof(err)) != 0) {
        fprintf(stderr, "eir_player: bad EIR: %s\n", err);
        free(state);
        return NULL;
    }

    state->mem_size = (uint64_t)EIR_PLAYER_PROG_TOP + EIR_PLAYER_ALLOCA_ARENA;

    /* One memory path for both engines (ADR 0006 §4): the guard-banded
     * reservation. `mem_size` bytes are RW; the rest of the 4 GiB u32 window
     * and the bands around it are PROT_NONE, so every VA this file derives from
     * the EIR header — cursor_va, output_va, scope_base_va — is contained by
     * the OS whatever it says. Pages commit lazily, so this costs address space
     * rather than memory, exactly like the plain mapping it replaces. */
    {
        char merr[256] = { 0 };
        if (eir_jit_mem_reserve(&state->jit_mem, state->mem_size, merr, sizeof(merr)) != 0) {
            fprintf(stderr, "eir_player: cannot reserve %llu bytes of flat memory (%s)\n",
                    (unsigned long long)state->mem_size, merr);
            eir_module_free(&state->mod);
            free(state);
            return NULL;
        }
        state->mem = state->jit_mem.base;
    }

#if defined(EMBER_HAVE_EIR_JIT)
    /* Default engine wherever a backend exists: the single-pass JIT (ADR 0005 —
     * x64 from issue #63, a64 from issue #65). A failed compile falls back to
     * the interpreter — the correctness anchor — instead of failing playback;
     * both run against the reservation taken above.
     *
     * EMBER_EIR_ENGINE=interp pins the interpreter on an ISA that has a backend.
     * Without it the interpreter is unreachable here for any module the JIT can
     * compile, which is every well-formed one — so the engine that is supposed
     * to be the anchor cannot be exercised, or tested, on its own. */
    const char* engine_env = getenv("EMBER_EIR_ENGINE");
    if (engine_env && strcmp(engine_env, "interp") == 0) {
        fprintf(stderr, "eir_player: EMBER_EIR_ENGINE=interp — JIT skipped\n");
    } else {
        char jerr[256] = { 0 };
        if (eir_jit_compile_module(&state->mod, &state->jit, jerr, sizeof(jerr)) == 0) {
            state->use_jit = 1;
            fprintf(stderr, "eir_player: %s JIT ready (%u funcs, %.3f ms compile, %zu bytes code)\n",
                    EMBER_EIR_JIT_ARCH, state->mod.func_count, state->jit.compile_ms, state->jit.code_size);
        } else {
            fprintf(stderr, "eir_player: JIT compile failed (%s), falling back to interpreter\n", jerr);
        }
    }
#endif

    fprintf(stderr, "eir_player: EIR module ready (%u funcs, entry=#%u, %u bytes payload, engine=%s)\n",
            state->mod.func_count, state->mod.entry_func, song->eir_size,
            state->use_jit ? EMBER_EIR_JIT_ARCH "-jit" : "interp");
    return state;
}

/* ---- Background render thread ---- */

#if defined(_WIN32)
static DWORD WINAPI eir_render_thread_func(void* arg) {
#else
static void* eir_render_thread_func(void* arg) {
#endif
    EirPlayerState* state = (EirPlayerState*)arg;

    if (state->use_jit) {
        /* Alloca stack grows down from the top of the arena toward the program
         * ceiling — the same seeding the interpreter path applies below. The
         * globals are process-wide; one player renders at a time. */
        EIR_JIT_RENDER_LOCK();
        eir_jit_set_alloca(state->mem_size, EIR_PLAYER_PROG_TOP);
        state->jit.entry(state->mem);
        EIR_JIT_RENDER_UNLOCK();
        state->render_rc = 0;
        atomic_store(&state->render_done, true);
        return 0;
    }

    EirExecCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.mem = state->mem;
    ctx.mem_size = state->mem_size;
    /* Alloca stack grows down from the top of the arena toward the program
     * ceiling; slots are reclaimed per call frame by the interpreter. */
    ctx.alloca_limit = EIR_PLAYER_PROG_TOP;
    ctx.alloca_sp = (uint32_t)state->mem_size;

    char err[256] = { 0 };
    int rc = eir_exec(&state->mod, state->mod.entry_func, &ctx, err, sizeof(err));
    if (rc != 0) {
        fprintf(stderr, "eir_player: entry failed after %llu instrs: %s\n", (unsigned long long)ctx.instr_count, err);
        state->render_rc = -1;
    } else {
        state->render_rc = 0;
    }

    atomic_store(&state->render_done, true);
    return 0;
}

i32 eir_player_start(EirPlayerState* state) {
    if (!state)
        return -1;
    if (state->worker_started) {
        fprintf(stderr, "eir_player: worker already started\n");
        return -1;
    }

    Ember_Song* song = state->song;

    /* Seed the initialized memory image from PDAT; the rest of the sparse
     * reservation stays zero (BSS). */
    if (song->player_data && song->player_data_size) {
        if ((uint64_t)song->player_data_base_va + song->player_data_size <= state->mem_size) {
            memcpy(state->mem + song->player_data_base_va, song->player_data, song->player_data_size);
        } else {
            fprintf(stderr, "eir_player: PDAT window exceeds flat memory\n");
            return -1;
        }
    }

    /* Initialize buf_ofs — the 4klang cell points just past itself. */
    if (song->meta.va_buf_ofs && (uint64_t)song->meta.va_buf_ofs + 4 <= state->mem_size) {
        uint32_t buf_va = song->meta.va_buf_ofs + 4;
        memcpy(state->mem + song->meta.va_buf_ofs, &buf_va, 4);
    }

    /* Seed the cursor slot with the output pointer (read back by the entry
     * prologue; which slot it is comes from the EIR header). The
     * synth advances an internal register across samples and writes the
     * advanced pointer back to the same slot after every stereo pair; the
     * consumer derives frames_available from it. cursor_va is file-controlled
     * and deliberately unchecked: any u32 lands inside the guard-banded
     * reservation, so a crafted one faults instead of writing out of bounds. */
    uint32_t cursor_va = song->eir_cursor_va;
    uint32_t output_va = song->eir_output_va;
    memcpy(state->mem + (uint64_t)cursor_va, &output_va, 4);

    state->output_va = output_va;
    state->cursor_va = cursor_va;
    state->frame_bytes = song->meta.num_channels * song->meta.output_sample_size;

    atomic_store(&state->render_done, false);
    state->render_rc = 0;

    fprintf(stderr, "eir_player: memory setup done (output=0x%x, cursor=0x%x)\n", output_va, cursor_va);

#if defined(_WIN32)
    state->worker = CreateThread(NULL, 0, eir_render_thread_func, state, 0, NULL);
    if (state->worker == NULL) {
        fprintf(stderr, "eir_player: CreateThread failed\n");
        return -1;
    }
#else
    if (pthread_create(&state->worker, NULL, eir_render_thread_func, state) != 0) {
        fprintf(stderr, "eir_player: pthread_create failed\n");
        return -1;
    }
#endif
    state->worker_started = true;
    return 0;
}

u32 eir_player_frames_available(EirPlayerState* state) {
    if (!state || !state->mem)
        return 0;

    uint32_t total = state->song->meta.total_samples;

    /* Once the render worker has finished, the whole output buffer is filled,
     * so every frame is available. Monolithic whole-song synths render
     * output_va in a single entry() call and never advance the
     * write cursor, so the cursor read below would report 0
     * for them — this completion check is what lets them deliver any audio. */
    if (atomic_load(&state->render_done))
        return total;

    if (state->frame_bytes == 0 || state->cursor_va == 0)
        return 0;

    /* While rendering, progressive synths (4klang, sointu) write the advanced
     * output pointer back to their cursor slot after every stereo sample pair. Read it
     * with a volatile load so the compiler doesn't cache the value. Aligned
     * naturally-aligned 4-byte reads are atomic on both x86-64 and aarch64. */
    volatile uint32_t* write_cursor_ptr = (volatile uint32_t*)(state->mem + state->cursor_va);
    uint32_t current_va = *write_cursor_ptr;

    if (current_va < state->output_va)
        return 0;

    uint32_t frames = (current_va - state->output_va) / state->frame_bytes;
    if (frames > total)
        frames = total;
    return frames;
}

u32 eir_player_read(EirPlayerState* state, u32 frame_offset, u32 num_frames, f32* out) {
    if (!state || !out || !state->mem)
        return 0;
    if (num_frames == 0 || state->frame_bytes == 0)
        return 0;

    u32 available = eir_player_frames_available(state);
    if (frame_offset >= available)
        return 0;

    u32 can_read = available - frame_offset;
    if (can_read > num_frames)
        can_read = num_frames;

    Ember_Song* song = state->song;
    uint8_t* src_base = state->mem + state->output_va + (u64)frame_offset * state->frame_bytes;
    u32 samples_to_read = can_read * song->meta.num_channels;

    if (song->meta.output_sample_size == 2) {
        /* int16 PCM -> float32 in [-1, 1] */
        int16_t* src = (int16_t*)src_base;
        for (u32 i = 0; i < samples_to_read; i++)
            out[i] = (f32)src[i] / 32768.0f;
    } else {
        /* float32 passthrough */
        memcpy(out, src_base, (size_t)samples_to_read * sizeof(f32));
    }
    return can_read;
}

/* ---- Playback metadata API (capability-gated; see design doc) ---- */

Ember_EirPlaybackCaps eir_player_caps(EirPlayerState* state) {
    Ember_EirPlaybackCaps caps = { 0 };
    if (!state || !state->song)
        return caps;

    const Ember_Meta* meta = &state->song->meta;
    /* Whether the synth commits frames as it renders is a property of the
     * generator, and ember_gen_is_incremental owns it (measured fill frontiers,
     * see the table in ember_format.h). Call it rather than restating the rule —
     * a local copy drifted for months and under-reported Jingler and Sointu. */
    caps.is_progressive = ember_gen_is_incremental(meta->generator_id) != 0;
    /* Tracker model: surfaced when the song carries a TRAK section. The host
     * then reads it via the loaded Ember_Song.tracker / ember_tracker_position. */
    caps.has_tracker = state->song->has_tracker != 0;
    /* Per-channel scopes (ADR 0002/0003): the taps are ordinary IR code, so
     * they render through the interpreter exactly like the mix; the layout is
     * recorded in the EIR header by the ripper. */
    caps.channel_count = state->song->eir_scope_channel_count;
    caps.channel_width = state->song->eir_scope_channel_width;
    caps.sample_rate = meta->sample_rate;
    caps.total_samples = meta->total_samples;
    return caps;
}

u32 eir_player_master_scope(EirPlayerState* state, u32 sample, u32 window, f32* out) {
    if (!state || !out || window == 0)
        return 0;

    /* Trailing window ending at `sample` (inclusive): [start .. sample].
     * Clamps at the start of the song, yielding a partial window near sample 0
     * rather than reading before the buffer. The conversion and rendered-extent
     * gating are inherited from eir_player_read. */
    u32 start = (sample + 1u >= window) ? (sample + 1u - window) : 0u;
    u32 count = sample - start + 1u; /* <= window */
    return eir_player_read(state, start, count, out);
}

u32 eir_player_channel_scope(EirPlayerState* state, u32 ch, u32 sample, u32 window, f32* out) {
    if (!state || !out || !state->mem || window == 0)
        return 0;

    Ember_Song* song = state->song;
    u32 channel_count = song->eir_scope_channel_count;
    u32 width = song->eir_scope_channel_width;
    if (channel_count == 0 || ch >= channel_count || width == 0)
        return 0;

    /* Trailing window ending at `sample` (inclusive), clamped at the song start —
     * identical windowing to eir_player_master_scope. */
    u32 start = (sample + 1u >= window) ? (sample + 1u - window) : 0u;
    u32 count = sample - start + 1u; /* <= window */

    /* The channel buffers fill in lockstep with the mixed output (one mix-unit
     * invocation per output frame), so gate reads by the same rendered extent the
     * master path uses — never read frames the synth has not produced yet. */
    u32 available = eir_player_frames_available(state);
    if (start >= available)
        return 0;
    if (count > available - start)
        count = available - start;

    /* channel c buffer: int16 frames (width samples each) at base + c*stride. */
    const int16_t* chan
        = (const int16_t*)(state->mem + song->eir_scope_base_va + (u64)ch * song->eir_scope_channel_stride);
    for (u32 f = 0; f < count; f++)
        for (u32 c = 0; c < width; c++)
            out[(u64)f * width + c] = (f32)chan[(u64)(start + f) * width + c] / 32768.0f;
    return count;
}

f32 eir_player_render_progress(EirPlayerState* state) {
    if (!state || !state->song)
        return 0.0f;

    u32 total = state->song->meta.total_samples;
    if (total == 0)
        return 0.0f;

    /* frames_available() already encodes both the progressive write-cursor
     * read (4klang) and the completion check that snaps to `total` once the
     * worker finishes. So this is fine-grained for 4klang and binary 0->1 for
     * the monolithic synths (whose cursor never advances mid-render). */
    u32 done = eir_player_frames_available(state);
    if (done >= total)
        return 1.0f;
    return (f32)done / (f32)total;
}

bool eir_player_is_done(EirPlayerState* state) {
    if (!state || !state->worker_started)
        return false;
    return atomic_load(&state->render_done);
}

i32 eir_player_render_result(EirPlayerState* state) {
    if (!state || !atomic_load(&state->render_done))
        return 1;
    return state->render_rc == 0 ? 0 : -1;
}

void eir_player_join(EirPlayerState* state) {
    if (!state || !state->worker_started)
        return;
#if defined(_WIN32)
    WaitForSingleObject(state->worker, INFINITE);
    CloseHandle(state->worker);
    state->worker = NULL;
#else
    pthread_join(state->worker, NULL);
#endif
    state->worker_started = false;
}

i32 eir_player_render_all(EirPlayerState* state, f32* output) {
    if (eir_player_start(state) != 0)
        return -1;
    eir_player_join(state);
    if (state->render_rc != 0)
        return state->render_rc;

    u32 total_frames = state->song->meta.total_samples;
    u32 frames_read = eir_player_read(state, 0, total_frames, output);

    fprintf(stderr, "eir_player: render complete (%u frames, %s)\n", frames_read,
            state->song->meta.output_sample_size == 2 ? "int16" : "float32");

    return (frames_read == total_frames) ? 0 : -1;
}

void eir_player_destroy(EirPlayerState* state) {
    if (!state)
        return;
    /* Join worker if still running — it must finish before we unmap the flat
     * memory it is executing against. */
    eir_player_join(state);
#if defined(EMBER_HAVE_EIR_JIT)
    if (state->use_jit)
        eir_jit_module_free(&state->jit);
#endif
    eir_jit_mem_free(&state->jit_mem);
    eir_module_free(&state->mod);
    free(state);
}
