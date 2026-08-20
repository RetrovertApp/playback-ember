#include "ember_reader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// Largest decompressed:on-disk ratio a section may claim (see sect_materialize).
#define EMBER_MAX_DECOMP_RATIO 1024

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static const Ember_SectionEntry* sect_entry(const u8* data, u32 type) {
    const Ember_FileHeader* hdr = (const Ember_FileHeader*)data;
    const Ember_SectionEntry* sects = (const Ember_SectionEntry*)(data + sizeof(Ember_FileHeader));
    for (i32 i = 0; i < hdr->section_count; i++) {
        if (sects[i].type == type)
            return &sects[i];
    }
    return NULL;
}

// In-place pointer to a section's on-disk payload (no decompression). Only use
// for sections the writer never compresses (INFO/META/BCOD); a compressed or
// too-small section is treated as corrupt (NULL). Payload bounds against the
// file were already validated by ember_load's section-table pass.
static const void* sect_find(const u8* data, u32 type, u32 min_size) {
    const Ember_SectionEntry* e = sect_entry(data, type);
    if (!e)
        return NULL;
    if (e->compression != EMBER_COMP_NONE || e->size < min_size) {
        fprintf(stderr, "Ember: section 0x%x malformed (compression %u, size %u, need %u)\n", type, e->compression,
                e->size, min_size);
        return NULL;
    }
    return &data[e->offset];
}

// Materialize a section's logical bytes into a freshly malloc'd buffer the
// caller owns, decompressing per the entry's compression field. Returns NULL if
// the section is absent, allocation fails, or decompression fails; sets
// *out_size on success. Payload bounds against the file were already validated
// by ember_load's section-table pass.
static u8* sect_materialize(const u8* data, u32 type, u32* out_size) {
    const Ember_SectionEntry* e = sect_entry(data, type);
    if (!e)
        return NULL;
    const u8* payload = data + e->offset;

    if (e->compression == EMBER_COMP_NONE) {
        u8* buf = (u8*)malloc(e->size ? e->size : 1);
        if (!buf)
            return NULL;
        memcpy(buf, payload, e->size);
        *out_size = e->size;
        return buf;
    }
    if (e->compression == EMBER_COMP_ZSTD) {
        // uncompressed_size is attacker-controlled and drives the malloc below,
        // so a few-KB file could otherwise demand 4 GB. Cap it against the
        // on-disk size: the worst ratio across the fixture corpus is 190x
        // (jing_cur PDAT, 9 KB -> 1.7 MB), so 1024x leaves real files a wide
        // margin while bounding the ask. A zero-size payload caps to 0 and is
        // rejected here, which is right — it cannot decompress to anything.
        if (e->uncompressed_size > EMBER_MAX_DECOMP_RATIO * (u64)e->size) {
            fprintf(stderr, "Ember: section 0x%x decompression bomb (%u bytes from %u on disk)\n", type,
                    e->uncompressed_size, e->size);
            return NULL;
        }
        u8* buf = (u8*)malloc(e->uncompressed_size ? e->uncompressed_size : 1);
        if (!buf)
            return NULL;
        size_t got = ZSTD_decompress(buf, e->uncompressed_size, payload, e->size);
        if (ZSTD_isError(got) || got != e->uncompressed_size) {
            fprintf(stderr, "Ember: zstd decompress failed for section 0x%x\n", type);
            free(buf);
            return NULL;
        }
        *out_size = e->uncompressed_size;
        return buf;
    }
    fprintf(stderr, "Ember: unknown compression %u for section 0x%x\n", e->compression, type);
    return NULL;
}

// Are the META output dimensions ones a player could act on? A file that lies
// here hands every consumer a bogus buffer size — play_eir sizes its output as
// total_samples * num_channels, which wraps silently into an undersized calloc.
//
// META is an *optional* section: the reader's contract is that a malformed one
// is ignored (song->meta stays zeroed), not that it fails the load — same as a
// too-short META section, which tests/test_ember_reader_bounds.c pins. Bad
// dimensions take that same path, so a song stays readable-but-unrunnable
// (ADR 0006 §7) rather than being rejected wholesale.
//
// Zero means "not applicable" throughout Ember_Meta, so only nonzero garbage is
// rejected here.
static int meta_dims_sane(const Ember_Meta* m) {
    if (m->sample_rate > 768000 || m->num_channels > 8)
        return 0;
    if (m->output_sample_size != 0 && m->output_sample_size != 2 && m->output_sample_size != 4)
        return 0;
    u64 frame = (u64)(m->num_channels ? m->num_channels : 1) * (m->output_sample_size ? m->output_sample_size : 1);
    return (u64)m->total_samples * frame <= 0xffffffffu;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static i32 ember_parse_owned(Ember_Song* song);

i32 ember_load_memory(Ember_Song* song, const void* data, u64 size) {
    memset(song, 0, sizeof(Ember_Song));

    if ((!data && size != 0) || size > 0x7fffffffu) {
        fprintf(stderr, "Bad Ember memory image (%llu bytes)\n", (unsigned long long)size);
        return -1;
    }

    song->file_data = (u8*)malloc(size ? (size_t)size : 1);
    if (!song->file_data)
        return -1;
    if (size)
        memcpy(song->file_data, data, (size_t)size);
    song->file_size = (i32)size;
    return ember_parse_owned(song);
}

i32 ember_load(Ember_Song* song, const char* path) {
    memset(song, 0, sizeof(Ember_Song));

    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Cannot open %s\n", path);
        return -1;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fprintf(stderr, "Cannot seek in %s\n", path);
        fclose(f);
        return -1;
    }
    long fsize = ftell(f);
    if (fsize < 0 || (u64)fsize > 0x7fffffff) {
        fprintf(stderr, "Bad file size for %s\n", path);
        fclose(f);
        return -1;
    }
    fseek(f, 0, SEEK_SET);
    song->file_size = (i32)fsize;
    song->file_data = (u8*)malloc(fsize ? (u64)fsize : 1);
    if (!song->file_data) {
        fprintf(stderr, "Out of memory loading %s (%ld bytes)\n", path, fsize);
        fclose(f);
        return -1;
    }
    if (fread(song->file_data, 1, (u64)fsize, f) != (u64)fsize) {
        fprintf(stderr, "Short read on %s\n", path);
        fclose(f);
        ember_free(song);
        return -1;
    }
    fclose(f);

    return ember_parse_owned(song);
}

static i32 ember_parse_owned(Ember_Song* song) {
    const u8* d = song->file_data;

    // Validate the header and section table before dereferencing anything. Every
    // section's payload extent is checked against the file here, once — the
    // sect_find/sect_materialize helpers below rely on it.
    if ((u64)song->file_size < sizeof(Ember_FileHeader)) {
        fprintf(stderr, "Not an Ember file (too small: %d bytes)\n", song->file_size);
        goto fail;
    }
    const Ember_FileHeader* hdr = (const Ember_FileHeader*)d;
    if (hdr->magic != EMBER_MAGIC) {
        fprintf(stderr, "Not an Ember file (bad magic)\n");
        goto fail;
    }
    // Forward-compatible in one direction only (ADR 0006 §7): older files load
    // (unknown section types are skipped by sect_entry, as they always were), a
    // newer file is rejected rather than half-understood.
    if (hdr->version > EMBER_VERSION) {
        fprintf(stderr, "Ember: file version %u is newer than this reader (%u)\n", hdr->version, EMBER_VERSION);
        goto fail;
    }
    if (hdr->version >= EMBER_VERSION_ENGINE_ID_RESERVED && hdr->engine_id != 0) {
        fprintf(stderr, "Ember: reserved engine_id is %u, must be 0 at version %u\n", hdr->engine_id, hdr->version);
        goto fail;
    }
    if (sizeof(Ember_FileHeader) + (u64)hdr->section_count * sizeof(Ember_SectionEntry) > (u64)song->file_size) {
        fprintf(stderr, "Ember: section table truncated (%u entries, file %d bytes)\n", hdr->section_count,
                song->file_size);
        goto fail;
    }
    const Ember_SectionEntry* sects = (const Ember_SectionEntry*)(d + sizeof(Ember_FileHeader));
    for (i32 i = 0; i < hdr->section_count; i++) {
        if ((u64)sects[i].offset + sects[i].size > (u64)song->file_size) {
            fprintf(stderr, "Ember: section 0x%x out of bounds (offset %u + size %u > file %d)\n", sects[i].type,
                    sects[i].offset, sects[i].size, song->file_size);
            goto fail;
        }
    }

    // INFO (optional). The on-disk fields are fixed-size and need not be
    // NUL-terminated, so a fully-populated title[64] would leave song->title
    // unterminated for the first thing that printed it.
    const Ember_Info* info = (const Ember_Info*)sect_find(d, EMBER_SECT_INFO, sizeof(Ember_Info));
    if (info) {
        memcpy(song->title, info->title, sizeof(song->title));
        memcpy(song->author, info->author, sizeof(song->author));
        memcpy(song->comment, info->comment, sizeof(song->comment));
        song->title[sizeof(song->title) - 1] = 0;
        song->author[sizeof(song->author) - 1] = 0;
        song->comment[sizeof(song->comment) - 1] = 0;
    }

    // META (optional)
    const Ember_Meta* meta = (const Ember_Meta*)sect_find(d, EMBER_SECT_META, sizeof(Ember_Meta));
    if (meta && meta_dims_sane(meta))
        memcpy(&song->meta, meta, sizeof(Ember_Meta));
    else if (meta)
        fprintf(stderr, "Ember: META dimensions implausible (%u Hz, %u samples, %u ch, %u bytes/sample), ignoring\n",
                meta->sample_rate, meta->total_samples, meta->num_channels, meta->output_sample_size);

    // PDAT — player data blob (allocate writable copy — programs may use data region as scratch)
    {
        u32 pdat_size = 0;
        u8* pdat = sect_materialize(d, EMBER_SECT_PDAT, &pdat_size);
        if (pdat && pdat_size >= sizeof(Ember_PdatHeader)) {
            const Ember_PdatHeader* ph = (const Ember_PdatHeader*)pdat;
            if (ph->data_size > pdat_size - sizeof(Ember_PdatHeader)) {
                fprintf(stderr, "Ember: PDAT data_size %u exceeds section payload %u\n", ph->data_size,
                        (u32)(pdat_size - sizeof(Ember_PdatHeader)));
                free(pdat);
                goto fail;
            }
            song->player_data = (u8*)malloc(ph->data_size ? ph->data_size : 1);
            if (!song->player_data) {
                free(pdat);
                goto fail;
            }
            song->player_data_size = ph->data_size;
            song->player_data_base_va = ph->data_base_va;
            memcpy(song->player_data, pdat + sizeof(Ember_PdatHeader), ph->data_size);
        }
        free(pdat);
    }

    // BYTECODE — the blob follows the header inside the section, so its declared
    // size must fit in the remaining payload.
    {
        const Ember_SectionEntry* e = sect_entry(d, EMBER_SECT_BCOD);
        const Ember_BcodHeader* bcod = (const Ember_BcodHeader*)sect_find(d, EMBER_SECT_BCOD, sizeof(Ember_BcodHeader));
        if (bcod) {
            if (bcod->bytecode_size > e->size - sizeof(Ember_BcodHeader)) {
                fprintf(stderr, "Ember: BCOD bytecode_size %u exceeds section payload %u\n", bcod->bytecode_size,
                        (u32)(e->size - sizeof(Ember_BcodHeader)));
                goto fail;
            }
            song->bytecode_size = bcod->bytecode_size;
            song->flat_base_va = bcod->flat_base_va;
            song->flat_region_size = bcod->flat_region_size;
            song->bytecode = (const u8*)(bcod + 1);
        }
    }

    // EIR — custom register-IR code payload (ADR 0005), the sole code section.
    // Decompressed into an owned buffer, since the payload must outlive the file
    // buffer and is parsed in place. Layout is Ember_EirHeader followed by the
    // serializer wire format; header_size locates the payload, so a header that
    // grows later stays readable. Absence is not fatal here — tools that need
    // code report it themselves.
    {
        u32 eir_secsz = 0;
        u8* esec = sect_materialize(d, EMBER_SECT_EIR, &eir_secsz);
        const Ember_EirHeader* eh = (const Ember_EirHeader*)esec;
        if (esec && eir_secsz >= EMBER_EIR_HEADER_SIZE_V1 && eh->header_size >= EMBER_EIR_HEADER_SIZE_V1
            && eh->header_size <= eir_secsz) {
            song->eir_section = esec;
            song->eir_data = esec + eh->header_size;
            song->eir_size = eir_secsz - eh->header_size;
            song->eir_flat_base_va = eh->flat_base_va;
            song->eir_flat_region_size = eh->flat_region_size;
            song->eir_output_va = eh->output_va;
            song->eir_initial_esp = eh->initial_esp;
            /* cursor_va was appended after v1; older files pin it at esp+4. */
            song->eir_cursor_va
                = (eh->header_size >= sizeof(Ember_EirHeader)) ? eh->cursor_va : eh->initial_esp + 4;
            song->eir_scope_channel_count = eh->scope_channel_count;
            song->eir_scope_channel_width = eh->scope_channel_width;
            song->eir_scope_base_va = eh->scope_base_va;
            song->eir_scope_channel_stride = eh->scope_channel_stride;
        } else {
            if (esec)
                fprintf(stderr, "Ember: EIR section too small/inconsistent (size %u), ignoring\n", eir_secsz);
            free(esec);
        }
    }

    // TRAK — decoded tracker model (optional; tracker generators — 4klang,
    // mentor_synth — emit it). Validated
    // against the section's own header so a truncated/garbage section is rejected
    // rather than yielding out-of-bounds pointers. On any failure the song simply
    // has no tracker (has_tracker stays 0), which is also the no-section case.
    {
        u32 trak_size = 0;
        u8* tsec = sect_materialize(d, EMBER_SECT_TRAK, &trak_size);
        if (tsec && trak_size >= sizeof(Ember_TrakHeader)) {
            const Ember_TrakHeader* th = (const Ember_TrakHeader*)tsec;
            // Overflow-safe size validation. Every count is attacker-controlled
            // (a crafted/corrupt file), so account for each region by *shrinking*
            // a budget rather than summing into a `need` — a naive sum lets
            // row_count*sizeof(Ember_TrakRow) wrap u64 (pattern_count/pattern_size
            // near 2^32) and slip a bogus tracker past the check. The two
            // products are u32*u32, so they themselves never overflow u64; only
            // the row-byte scaling and the addition can, and the subtraction
            // form avoids both. avail >= 0 holds because of the size guard above.
            u64 avail = (u64)trak_size - sizeof(Ember_TrakHeader);
            u64 ol_bytes = (u64)th->track_count * th->order_len;
            u64 row_count = (u64)th->pattern_count * th->pattern_size;
            int fits = ol_bytes <= avail && row_count <= (avail - ol_bytes) / sizeof(Ember_TrakRow);
            if (fits) {
                song->trak_section = tsec;
                song->tracker.track_count = th->track_count;
                song->tracker.order_len = th->order_len;
                song->tracker.pattern_size = th->pattern_size;
                song->tracker.pattern_count = th->pattern_count;
                song->tracker.samples_per_tick = th->samples_per_tick;
                song->tracker.sample_rate = th->sample_rate;
                song->tracker.order_list = tsec + sizeof(Ember_TrakHeader);
                song->tracker.rows = (const Ember_TrakRow*)(tsec + sizeof(Ember_TrakHeader) + ol_bytes);
                song->has_tracker = 1;
            } else {
                fprintf(stderr,
                        "Ember: TRAK section too small/inconsistent (size %u, tracks %u x order %u, %u patterns x %u "
                        "rows), ignoring\n",
                        trak_size, th->track_count, th->order_len, th->pattern_count, th->pattern_size);
                free(tsec);
            }
        } else {
            free(tsec);
        }
    }

    return 0;

fail:
    ember_free(song);
    return -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void ember_free(Ember_Song* song) {
    if (song->player_data) {
        free(song->player_data);
        song->player_data = NULL;
    }
    if (song->eir_section) {
        free(song->eir_section);
        song->eir_section = NULL;
        song->eir_data = NULL;
        song->eir_size = 0;
    }
    if (song->trak_section) {
        free(song->trak_section);
        song->trak_section = NULL;
        song->has_tracker = 0;
        memset(&song->tracker, 0, sizeof(song->tracker));
    }
    if (song->file_data) {
        free(song->file_data);
        song->file_data = NULL;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

Ember_TrackerPos ember_tracker_position(const Ember_Song* song, u32 sample) {
    Ember_TrackerPos pos = { 0, 0 };
    if (!song || !song->has_tracker)
        return pos;
    u32 spt = song->tracker.samples_per_tick;
    u32 psize = song->tracker.pattern_size;
    if (spt == 0 || psize == 0)
        return pos;
    u32 tick = sample / spt;
    pos.order_pos = tick / psize;
    pos.row = tick % psize;
    return pos;
}
