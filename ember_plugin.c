///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Retrovert Ember Playback Plugin
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#ifndef nullptr
#define nullptr ((void *)0)
#endif

#include <retrovert/io.h>
#include <retrovert/log.h>
#include <retrovert/metadata.h>
#include <retrovert/playback.h>
#include <retrovert/service.h>

#include "src/ember_eir.h"
#include "src/ember_format.h"
#include "src/ember_player_eir.h"
#include "src/ember_reader.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

RV_PLUGIN_USE_IO_API();
RV_PLUGIN_USE_METADATA_API();
RV_PLUGIN_USE_LOG_API();

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

typedef struct EmberPluginData {
    Ember_Song song;
    EirPlayerState *player;
    Ember_EirPlaybackCaps caps;
    u32 frame_offset;
    bool scope_enabled;
} EmberPluginData;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static const char *ember_supported_extensions(void) { return "emr"; }

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static RVProbeResult ember_probe_can_play(uint8_t *bytes, uint64_t size,
                                          const char *url,
                                          uint64_t total_size) {
    (void)url;

    if (bytes == nullptr || size < sizeof(Ember_FileHeader) ||
        memcmp(bytes, "EMBR", 4) != 0)
        return RVProbeResult_Unsupported;
    if (bytes[4] > EMBER_VERSION || total_size > INT32_MAX)
        return RVProbeResult_Unsupported;
    return RVProbeResult_Supported;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void *ember_create(const RVService *service_api) {
    (void)service_api;
    return calloc(1, sizeof(EmberPluginData));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ember_close(void *user_data) {
    EmberPluginData *data = (EmberPluginData *)user_data;
    if (data == nullptr)
        return;

    if (data->player != nullptr) {
        eir_player_destroy(data->player);
        data->player = nullptr;
    }
    ember_free(&data->song);
    memset(&data->song, 0, sizeof(data->song));
    memset(&data->caps, 0, sizeof(data->caps));
    data->frame_offset = 0;
    data->scope_enabled = false;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int32_t ember_destroy(void *user_data) {
    if (user_data != nullptr) {
        ember_close(user_data);
        free(user_data);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool ember_song_is_playable(const Ember_Song *song) {
    return song->eir_section != nullptr && song->eir_size != 0 &&
           song->meta.sample_rate != 0 && song->meta.total_samples != 0 &&
           song->meta.num_channels > 0 && song->meta.num_channels <= 2 &&
           (song->meta.output_sample_size == 2 ||
            song->meta.output_sample_size == 4);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int32_t ember_open(void *user_data, const char *url, uint32_t subsong,
                          const RVService *service_api) {
    (void)service_api;
    EmberPluginData *data = (EmberPluginData *)user_data;
    if (data == nullptr || url == nullptr || subsong != 0)
        return -1;

    RVIoReadUrlResult read = rv_io_read_url_to_memory(url);
    if (read.data == nullptr) {
        rv_error("Failed to load %s to memory", url);
        return -1;
    }

    ember_close(data);
    int load_rc = ember_load_memory(&data->song, read.data, read.data_size);
    rv_io_free_url_to_memory(read.data);
    if (load_rc != 0 || !ember_song_is_playable(&data->song)) {
        rv_error("Invalid or unplayable Ember file: %s", url);
        ember_close(data);
        return -1;
    }

    data->player = eir_player_create(&data->song);
    if (data->player == nullptr) {
        rv_error("Failed to create Ember EIR player for %s", url);
        ember_close(data);
        return -1;
    }

    data->caps = eir_player_caps(data->player);
    if (eir_player_start(data->player) != 0) {
        rv_error("Failed to start Ember render for %s", url);
        ember_close(data);
        return -1;
    }

    rv_info("Opened Ember song %s (%u frames at %u Hz)", url,
            data->song.meta.total_samples, data->song.meta.sample_rate);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static RVReadInfo ember_read_data(void *user_data, RVReadData dest) {
    EmberPluginData *data = (EmberPluginData *)user_data;
    RVAudioFormat format = {RVAudioStreamFormat_F32, 0, 0};
    if (data != nullptr) {
        format.channel_count = data->song.meta.num_channels;
        format.sample_rate = data->song.meta.sample_rate;
    }

    if (data == nullptr || data->player == nullptr ||
        dest.channels_output == nullptr)
        return (RVReadInfo){format, 0, RVReadStatus_Error};
    if (data->frame_offset >= data->song.meta.total_samples)
        return (RVReadInfo){format, 0, RVReadStatus_Finished};

    bool done = eir_player_is_done(data->player);
    if (done && eir_player_render_result(data->player) != 0)
        return (RVReadInfo){format, 0, RVReadStatus_Error};

    u32 available = done || data->caps.is_progressive
                        ? eir_player_frames_available(data->player)
                        : 0;
    if (available <= data->frame_offset)
        return (RVReadInfo){format, 0, RVReadStatus_DecodingRequest};

    u32 frame_bytes = sizeof(float) * format.channel_count;
    u32 capacity =
        frame_bytes ? dest.channels_output_max_bytes_size / frame_bytes : 0;
    u32 requested =
        dest.info.frame_count < capacity ? dest.info.frame_count : capacity;
    u32 ready = available - data->frame_offset;
    if (requested > ready)
        requested = ready;
    if (requested == 0)
        return (RVReadInfo){format, 0, RVReadStatus_Ok};

    u32 read = eir_player_read(data->player, data->frame_offset, requested,
                               (float *)dest.channels_output);
    if (read == 0) {
        if (eir_player_is_done(data->player) &&
            eir_player_render_result(data->player) < 0)
            return (RVReadInfo){format, 0, RVReadStatus_Error};
        return (RVReadInfo){format, 0, RVReadStatus_DecodingRequest};
    }
    data->frame_offset += read;
    return (RVReadInfo){format, read, RVReadStatus_Ok};
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int64_t ember_seek(void *user_data, int64_t ms) {
    EmberPluginData *data = (EmberPluginData *)user_data;
    if (data == nullptr || data->player == nullptr ||
        data->song.meta.sample_rate == 0)
        return 0;

    if (ms <= 0) {
        data->frame_offset = 0;
    } else {
        u64 target;
        u64 last_ms = ((u64)data->song.meta.total_samples * 1000u +
                       data->song.meta.sample_rate - 1) /
                      data->song.meta.sample_rate;
        if ((u64)ms >= last_ms)
            target = data->song.meta.total_samples;
        else
            target = (u64)ms * data->song.meta.sample_rate / 1000u;
        data->frame_offset = (u32)target;
    }
    return (int64_t)((u64)data->frame_offset * 1000u /
                     data->song.meta.sample_rate);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int32_t ember_metadata(const char *url, const RVService *service_api) {
    (void)service_api;
    RVIoReadUrlResult read = rv_io_read_url_to_memory(url);
    if (read.data == nullptr)
        return -1;

    Ember_Song song;
    int rc = ember_load_memory(&song, read.data, read.data_size);
    rv_io_free_url_to_memory(read.data);
    if (rc != 0) {
        return -1;
    }

    RVMetadataId id = rv_metadata_create_url(url);
    rv_metadata_set_tag(id, RV_METADATA_SONGTYPE_TAG, "Ember");
    rv_metadata_set_tag(id, RV_METADATA_AUTHORINGTOOL_TAG, "Ember");
    if (song.title[0] != '\0')
        rv_metadata_set_tag(id, RV_METADATA_TITLE_TAG, song.title);
    if (song.author[0] != '\0')
        rv_metadata_set_tag(id, RV_METADATA_ARTIST_TAG, song.author);
    if (song.comment[0] != '\0')
        rv_metadata_set_tag(id, RV_METADATA_MESSAGE_TAG, song.comment);
    double length = song.meta.sample_rate
                        ? (double)song.meta.total_samples / song.meta.sample_rate
                        : 0.0;
    rv_metadata_set_tag_f64(id, RV_METADATA_LENGTH_TAG, length);
    ember_free(&song);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ember_event(void *user_data, uint8_t *event_data, uint64_t len) {
    (void)user_data;
    (void)event_data;
    (void)len;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ember_static_init(const RVService *service_api) {
    rv_init_log_api(service_api);
    rv_init_io_api(service_api);
    rv_init_metadata_api(service_api);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Visualization API

static bool ember_get_structure(void *user_data, RVVizInfo *out) {
    EmberPluginData *data = (EmberPluginData *)user_data;
    if (data == nullptr || data->player == nullptr || out == nullptr)
        return false;

    out->caps = RVVizCaps_Scope;
    out->scroll_mode = RVScrollMode_Synchronized;
    out->pattern_channel_count = 0;
    out->scope_channel_count = 1 + data->caps.channel_count;
    out->column_count = 0;
    if (data->song.has_tracker && data->song.tracker.track_count > 0) {
        out->caps |= RVVizCaps_PatternCells | RVVizCaps_WholeSongKnown |
                     RVVizCaps_SeekablePreview | RVVizCaps_FutureKnown;
        out->pattern_channel_count = data->song.tracker.track_count;
        out->column_count = 1;
    }
    return true;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t ember_get_columns(void *user_data, RVColumnDesc *out,
                                  uint32_t cap) {
    EmberPluginData *data = (EmberPluginData *)user_data;
    if (data == nullptr || !data->song.has_tracker || out == nullptr || cap == 0)
        return 0;
    memset(out, 0, sizeof(*out));
    memcpy(out->label, "Note", 4);
    out->char_width = 3;
    out->kind = RVColumnKind_Note;
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t ember_fill_channels(uint32_t total, const char *prefix,
                                    uint8_t width, RVChannelDesc *out,
                                    uint32_t cap) {
    if (out == nullptr)
        return 0;
    uint32_t count = total < cap ? total : cap;
    for (uint32_t i = 0; i < count; i++) {
        memset(&out[i], 0, sizeof(out[i]));
        snprintf((char *)out[i].name, sizeof(out[i].name), "%s %u", prefix, i + 1);
        out[i].scope_width = width;
    }
    return count;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t ember_get_pattern_channels(void *user_data, RVChannelDesc *out,
                                           uint32_t cap) {
    EmberPluginData *data = (EmberPluginData *)user_data;
    if (data == nullptr || !data->song.has_tracker)
        return 0;
    return ember_fill_channels(data->song.tracker.track_count, "Track", 0, out,
                               cap);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t ember_get_scope_channels(void *user_data, RVChannelDesc *out,
                                         uint32_t cap) {
    EmberPluginData *data = (EmberPluginData *)user_data;
    if (data == nullptr || data->player == nullptr || out == nullptr || cap == 0)
        return 0;

    memset(&out[0], 0, sizeof(out[0]));
    memcpy(out[0].name, "Master", 6);
    out[0].scope_width = (uint8_t)data->song.meta.num_channels;
    if (cap == 1)
        return 1;
    return 1 + ember_fill_channels(data->caps.channel_count, "Channel",
                                   (uint8_t)data->caps.channel_width, out + 1,
                                   cap - 1);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static u32 ember_playhead_sample(const EmberPluginData *data) {
    if (data->frame_offset < data->song.meta.total_samples)
        return data->frame_offset;
    return data->song.meta.total_samples ? data->song.meta.total_samples - 1 : 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool ember_get_position(void *user_data, RVTrackerPosition *out) {
    EmberPluginData *data = (EmberPluginData *)user_data;
    if (data == nullptr || !data->song.has_tracker || out == nullptr)
        return false;

    const Ember_Tracker *tracker = &data->song.tracker;
    Ember_TrackerPos pos =
        ember_tracker_position(&data->song, ember_playhead_sample(data));
    if (tracker->track_count == 0 || pos.order_pos >= tracker->order_len ||
        tracker->pattern_size == 0)
        return false;

    out->order = pos.order_pos;
    out->pattern = tracker->order_list[pos.order_pos];
    out->row = pos.row;
    out->window_lo = 0;
    out->window_hi = tracker->pattern_size;
    return true;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t ember_get_channel_rows(void *user_data, uint32_t *out,
                                       uint32_t cap) {
    (void)user_data;
    (void)out;
    (void)cap;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ember_render_note(const Ember_TrakRow *row, RVPatternCell *cell) {
    static const char *names[12] = {"C-", "C#", "D-", "D#", "E-", "F-",
                                    "F#", "G-", "G#", "A-", "A#", "B-"};
    memset(cell, 0, sizeof(*cell));
    switch (row->kind) {
    case EMBER_TRAK_NOTE:
        cell->raw = row->note;
        if (row->note / 12 <= 9)
            snprintf((char *)cell->text, sizeof(cell->text), "%s%u",
                   names[row->note % 12], row->note / 12);
        else
            memcpy(cell->text, "???", 3);
        break;
    case EMBER_TRAK_HOLD:
        memcpy(cell->text, "---", 3);
        break;
    case EMBER_TRAK_OFF:
        memcpy(cell->text, "===", 3);
        break;
    case EMBER_TRAK_EMPTY:
    default:
        memcpy(cell->text, "...", 3);
        break;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t ember_get_cells(void *user_data, int32_t channel,
                                uint32_t row_lo, uint32_t row_hi,
                                RVPatternCell *out, uint32_t cap) {
    EmberPluginData *data = (EmberPluginData *)user_data;
    if (data == nullptr || !data->song.has_tracker || out == nullptr)
        return 0;

    const Ember_Tracker *tracker = &data->song.tracker;
    Ember_TrackerPos pos =
        ember_tracker_position(&data->song, ember_playhead_sample(data));
    if (pos.order_pos >= tracker->order_len)
        return 0;
    if (row_hi > tracker->pattern_size)
        row_hi = tracker->pattern_size;
    if (row_lo >= row_hi)
        return 0;

    uint32_t channel_lo = channel < 0 ? 0 : (uint32_t)channel;
    uint32_t channel_hi = channel < 0 ? tracker->track_count : channel_lo + 1;
    if (channel_lo >= tracker->track_count)
        return 0;

    uint32_t written = 0;
    for (uint32_t row = row_lo; row < row_hi; row++) {
        for (uint32_t ch = channel_lo; ch < channel_hi; ch++) {
            if (written >= cap)
                return written;
            uint32_t pattern =
                tracker->order_list[(u64)ch * tracker->order_len + pos.order_pos];
            if (pattern >= tracker->pattern_count) {
                memset(&out[written++], 0, sizeof(*out));
                continue;
            }
            const Ember_TrakRow *source =
                &tracker->rows[(u64)pattern * tracker->pattern_size + row];
            ember_render_note(source, &out[written++]);
        }
    }
    return written;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ember_set_scope_enabled(void *user_data, bool on) {
    EmberPluginData *data = (EmberPluginData *)user_data;
    if (data != nullptr)
        data->scope_enabled = on;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t ember_get_scope_samples(void *user_data, int32_t channel,
                                        float *out, uint32_t cap) {
    EmberPluginData *data = (EmberPluginData *)user_data;
    if (data == nullptr || data->player == nullptr || !data->scope_enabled ||
        channel < 0 || out == nullptr || data->frame_offset == 0)
        return 0;

    u32 end = data->frame_offset - 1;
    if (channel == 0) {
        u32 width = data->song.meta.num_channels;
        u32 frames = width ? cap / width : 0;
        return eir_player_master_scope(data->player, end, frames, out) * width;
    }

    u32 scope_channel = (u32)channel - 1;
    u32 width = data->caps.channel_width;
    if (scope_channel >= data->caps.channel_count || width == 0)
        return 0;
    u32 frames = cap / width;
    return eir_player_channel_scope(data->player, scope_channel, end, frames,
                                    out) *
           width;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static RVPlaybackPlugin g_ember_plugin = {
        RV_PLAYBACK_PLUGIN_API_VERSION,
        "ember",
        "0.0.1",
        "Ember EIR 5",
        ember_probe_can_play,
        ember_supported_extensions,
        ember_create,
        ember_destroy,
        ember_event,
        ember_open,
        ember_close,
        ember_read_data,
        ember_seek,
        ember_metadata,
        ember_static_init,
        nullptr, // settings_updated
        nullptr, // static_destroy
        ember_get_structure,
        ember_get_columns,
        ember_get_pattern_channels,
        ember_get_scope_channels,
        ember_get_position,
        ember_get_channel_rows,
        ember_get_cells,
        ember_set_scope_enabled,
        ember_get_scope_samples,
        nullptr, // vu_levels
};

RV_EXPORT RVPlaybackPlugin *rv_playback_plugin(void) { return &g_ember_plugin; }
