///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Retrovert Ember Playback Plugin
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#if !defined(_WIN32) && !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif

#ifndef nullptr
#define nullptr ((void*)0)
#endif

#include <ember/ember.h>
#include <retrovert/io.h>
#include <retrovert/log.h>
#include <retrovert/metadata.h>
#include <retrovert/playback.h>
#include <retrovert/service.h>

#include "ember_format.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <time.h>
#endif

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

RV_PLUGIN_USE_IO_API();
RV_PLUGIN_USE_METADATA_API();
RV_PLUGIN_USE_LOG_API();

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

typedef struct EmberPluginData {
    EmSong* song;
    EmPlayer* player;
    EmSongInfo info;
    EmPlaybackCaps caps;
    const EmTracker* tracker;
    uint32_t frame_offset;
    bool scope_enabled;
} EmberPluginData;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ember_log_cb(EmLogLevel level, const char* msg, void* user_data) {
    (void)user_data;
    if (g_rv_log == nullptr || msg == nullptr)
        return;

    switch (level) {
        case EMBER_LOG_ERROR:
            rv_error("%s", msg);
            break;
        case EMBER_LOG_WARN:
            rv_warn("%s", msg);
            break;
        case EMBER_LOG_INFO:
            rv_info("%s", msg);
            break;
        default:
            break;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static const char* ember_supported_extensions(void) {
    return "emr";
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static RVProbeResult ember_probe_can_play(uint8_t* bytes, uint64_t size, const char* url, uint64_t total_size) {
    (void)url;

    if (bytes == nullptr || size < sizeof(EmFileHeader) || memcmp(bytes, "EMBR", 4) != 0)
        return RVProbeResult_Unsupported;
    if (bytes[4] > EMBER_VERSION || total_size > INT32_MAX)
        return RVProbeResult_Unsupported;

    return RVProbeResult_Supported;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void* ember_create(const RVService* service_api) {
    (void)service_api;
    return calloc(1, sizeof(EmberPluginData));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ember_close(void* user_data) {
    EmberPluginData* data = (EmberPluginData*)user_data;
    if (data == nullptr)
        return;

    if (data->player != nullptr) {
        ember_player_destroy(data->player);
        data->player = nullptr;
    }

    if (data->song != nullptr) {
        ember_free(data->song);
        data->song = nullptr;
    }

    memset(&data->info, 0, sizeof(data->info));
    memset(&data->caps, 0, sizeof(data->caps));
    data->tracker = nullptr;
    data->frame_offset = 0;
    data->scope_enabled = false;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int32_t ember_destroy(void* user_data) {
    if (user_data != nullptr) {
        ember_close(user_data);
        free(user_data);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool ember_song_is_playable(const EmSongInfo* info) {
    return info->sample_rate != 0 && info->total_samples != 0 && info->num_channels > 0 && info->num_channels <= 2;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int32_t ember_open(void* user_data, const char* url, uint32_t subsong, const RVService* service_api) {
    (void)service_api;
    EmberPluginData* data = (EmberPluginData*)user_data;
    if (data == nullptr || url == nullptr || subsong != 0)
        return -1;

    RVIoReadUrlResult read = rv_io_read_url_to_memory(url);
    if (read.data == nullptr) {
        rv_error("Failed to load %s to memory", url);
        return -1;
    }

    ember_close(data);
    EmLoadResult load = ember_load_memory(read.data, read.data_size);
    rv_io_free_url_to_memory(read.data);
    if (load.status != EMBER_LOAD_OK || load.song == nullptr) {
        rv_error("Invalid or unplayable Ember file: %s", url);
        ember_free(load.song);
        return -1;
    }

    data->song = load.song;
    data->info = ember_song_info(data->song);
    if (!ember_song_is_playable(&data->info)) {
        rv_error("Invalid or unplayable Ember file: %s", url);
        ember_close(data);
        return -1;
    }

    data->tracker = ember_song_tracker(data->song);
    data->player = ember_player_create(data->song);
    if (data->player == nullptr) {
        rv_error("Failed to create Ember player for %s", url);
        ember_close(data);
        return -1;
    }

    data->caps = ember_player_caps(data->player);
    if (ember_player_start(data->player) != 0) {
        rv_error("Failed to start Ember render for %s", url);
        ember_close(data);
        return -1;
    }

    rv_info("Opened Ember song %s (%u frames at %u Hz)", url, data->caps.total_samples, data->caps.sample_rate);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ember_sleep_ms(uint32_t ms) {
#ifdef _WIN32
    Sleep(ms);
#else
    struct timespec ts;
    ts.tv_sec = ms / 1000u;
    ts.tv_nsec = (long)(ms % 1000u) * 1000000L;
    nanosleep(&ts, nullptr);
#endif
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static RVReadInfo ember_read_data(void* user_data, RVReadData dest) {
    EmberPluginData* data = (EmberPluginData*)user_data;
    RVAudioFormat format = { RVAudioStreamFormat_F32, 0, 0 };
    if (data != nullptr && data->player != nullptr) {
        // Ember always outputs interleaved stereo float32.
        format.channel_count = 2;
        format.sample_rate = data->caps.sample_rate;
    }

    if (data == nullptr || data->player == nullptr || dest.channels_output == nullptr)
        return (RVReadInfo) { format, 0, RVReadStatus_Error };
    if (data->frame_offset >= data->caps.total_samples)
        return (RVReadInfo) { format, 0, RVReadStatus_Finished };

    // Wait for the background render worker to publish frames so hosts that do
    // not retry RVReadStatus_DecodingRequest with backoff still stream cleanly.
    bool done = ember_player_is_done(data->player);
    uint32_t available = (done || data->caps.is_progressive) ? ember_player_frames_available(data->player) : 0;
    while (available <= data->frame_offset && !done) {
        ember_sleep_ms(1u);
        done = ember_player_is_done(data->player);
        available = (done || data->caps.is_progressive) ? ember_player_frames_available(data->player) : 0;
    }
    if (available <= data->frame_offset)
        return (RVReadInfo) { format, 0, RVReadStatus_Error };

    uint32_t frame_bytes = sizeof(float) * format.channel_count;
    uint32_t capacity = dest.channels_output_max_bytes_size / frame_bytes;
    uint32_t requested = dest.info.frame_count < capacity ? dest.info.frame_count : capacity;
    uint32_t ready = available - data->frame_offset;
    if (requested > ready)
        requested = ready;
    if (requested == 0)
        return (RVReadInfo) { format, 0, RVReadStatus_Ok };

    uint32_t read = ember_player_read(data->player, data->frame_offset, requested, (float*)dest.channels_output);
    if (read == 0)
        return (RVReadInfo) { format, 0, RVReadStatus_Error };

    data->frame_offset += read;
    return (RVReadInfo) { format, read, RVReadStatus_Ok };
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int64_t ember_seek(void* user_data, int64_t ms) {
    EmberPluginData* data = (EmberPluginData*)user_data;
    if (data == nullptr || data->player == nullptr || data->caps.sample_rate == 0)
        return 0;

    uint32_t target;
    if (ms <= 0) {
        target = 0;
    } else {
        uint64_t last_ms
            = ((uint64_t)data->caps.total_samples * 1000u + data->caps.sample_rate - 1) / data->caps.sample_rate;
        if ((uint64_t)ms >= last_ms)
            target = data->caps.total_samples;
        else
            target = (uint32_t)((uint64_t)ms * data->caps.sample_rate / 1000u);
    }

    if (ember_player_seek(data->player, target) == 0)
        data->frame_offset = target;
    else
        rv_error("Failed to seek Ember song to %u frames", target);

    return (int64_t)((uint64_t)data->frame_offset * 1000u / data->caps.sample_rate);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int32_t ember_metadata(const char* url, const RVService* service_api) {
    (void)service_api;
    RVIoReadUrlResult read = rv_io_read_url_to_memory(url);
    if (read.data == nullptr)
        return -1;

    EmLoadResult load = ember_load_memory(read.data, read.data_size);
    rv_io_free_url_to_memory(read.data);
    if (load.status == EMBER_LOAD_ERROR || load.song == nullptr) {
        ember_free(load.song);
        return -1;
    }

    EmSongInfo info = ember_song_info(load.song);
    RVMetadataId id = rv_metadata_create_url(url);
    rv_metadata_set_tag(id, RV_METADATA_SONGTYPE_TAG, "Ember");
    rv_metadata_set_tag(id, RV_METADATA_AUTHORINGTOOL_TAG, "Ember");
    if (info.title[0] != '\0')
        rv_metadata_set_tag(id, RV_METADATA_TITLE_TAG, info.title);
    if (info.author[0] != '\0')
        rv_metadata_set_tag(id, RV_METADATA_ARTIST_TAG, info.author);
    if (info.comment[0] != '\0')
        rv_metadata_set_tag(id, RV_METADATA_MESSAGE_TAG, info.comment);
    double length = info.sample_rate ? (double)info.total_samples / info.sample_rate : 0.0;
    rv_metadata_set_tag_f64(id, RV_METADATA_LENGTH_TAG, length);
    ember_free(load.song);

    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ember_event(void* user_data, uint8_t* event_data, uint64_t len) {
    (void)user_data;
    (void)event_data;
    (void)len;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ember_static_init(const RVService* service_api) {
    rv_init_log_api(service_api);
    rv_init_io_api(service_api);
    rv_init_metadata_api(service_api);
    ember_set_log_level(EMBER_LOG_WARN);
    ember_set_log_callback(ember_log_cb, nullptr);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ember_static_destroy(void) {
    ember_set_log_callback(nullptr, nullptr);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Visualization API

static bool ember_get_structure(void* user_data, RVVizInfo* out) {
    EmberPluginData* data = (EmberPluginData*)user_data;

    if (data == nullptr || data->player == nullptr || out == nullptr)
        return false;

    out->caps = RVVizCaps_Scope;
    out->scroll_mode = RVScrollMode_Synchronized;
    out->pattern_channel_count = 0;
    out->scope_channel_count = 1 + data->caps.channel_count;
    out->column_count = 0;

    if (data->tracker != nullptr && data->tracker->track_count > 0) {
        out->caps
            |= RVVizCaps_PatternCells | RVVizCaps_WholeSongKnown | RVVizCaps_SeekablePreview | RVVizCaps_FutureKnown;
        out->pattern_channel_count = data->tracker->track_count;
        out->column_count = 1;
    }

    return true;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t ember_get_columns(void* user_data, RVColumnDesc* out, uint32_t cap) {
    EmberPluginData* data = (EmberPluginData*)user_data;
    if (data == nullptr || data->tracker == nullptr || out == nullptr || cap == 0)
        return 0;
    memset(out, 0, sizeof(*out));
    memcpy(out->label, "Note", 4);
    out->char_width = 3;
    out->kind = RVColumnKind_Note;
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t ember_fill_channels(uint32_t total, const char* prefix, uint8_t width, RVChannelDesc* out,
                                    uint32_t cap) {
    if (out == nullptr)
        return 0;

    uint32_t count = total < cap ? total : cap;
    for (uint32_t i = 0; i < count; i++) {
        memset(&out[i], 0, sizeof(out[i]));
        snprintf((char*)out[i].name, sizeof(out[i].name), "%s %u", prefix, i + 1);
        out[i].scope_width = width;
    }

    return count;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t ember_get_pattern_channels(void* user_data, RVChannelDesc* out, uint32_t cap) {
    EmberPluginData* data = (EmberPluginData*)user_data;

    if (data == nullptr || data->tracker == nullptr)
        return 0;

    return ember_fill_channels(data->tracker->track_count, "Track", 0, out, cap);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t ember_get_scope_channels(void* user_data, RVChannelDesc* out, uint32_t cap) {
    EmberPluginData* d = (EmberPluginData*)user_data;
    if (d == nullptr || d->player == nullptr || out == nullptr || cap == 0)
        return 0;

    memset(&out[0], 0, sizeof(out[0]));
    memcpy(out[0].name, "Master", 6);
    out[0].scope_width = 2;

    if (cap == 1)
        return 1;

    return ember_fill_channels(d->caps.channel_count, "Channel", (uint8_t)d->caps.channel_width, out + 1, cap - 1) + 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t ember_playhead_sample(const EmberPluginData* data) {
    if (data->frame_offset < data->caps.total_samples)
        return data->frame_offset;
    return data->caps.total_samples ? data->caps.total_samples - 1 : 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool ember_get_position(void* user_data, RVTrackerPosition* out) {
    EmberPluginData* data = (EmberPluginData*)user_data;
    if (data == nullptr || data->tracker == nullptr || out == nullptr)
        return false;

    const EmTracker* tracker = data->tracker;
    EmTrackerPos pos = ember_tracker_position(data->song, ember_playhead_sample(data));
    if (tracker->track_count == 0 || tracker->order_list == nullptr || pos.order_pos >= tracker->order_len
        || tracker->pattern_size == 0)
        return false;

    out->order = pos.order_pos;
    out->pattern = tracker->order_list[pos.order_pos];
    out->row = pos.row;
    out->window_lo = 0;
    out->window_hi = tracker->pattern_size;
    return true;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t ember_get_channel_rows(void* user_data, uint32_t* out, uint32_t cap) {
    (void)user_data;
    (void)out;
    (void)cap;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ember_render_note(const EmTrakRow* row, RVPatternCell* cell) {
    static const char* names[12] = { "C-", "C#", "D-", "D#", "E-", "F-", "F#", "G-", "G#", "A-", "A#", "B-" };
    memset(cell, 0, sizeof(*cell));
    switch (row->kind) {
        case EMBER_TRAK_NOTE:
            cell->raw = row->note;
            if (row->note / 12 <= 9)
                snprintf((char*)cell->text, sizeof(cell->text), "%s%u", names[row->note % 12], row->note / 12);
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

static uint32_t ember_get_cells(void* user_data, int32_t channel, uint32_t row_lo, uint32_t row_hi, RVPatternCell* out,
                                uint32_t cap) {
    EmberPluginData* data = (EmberPluginData*)user_data;
    if (data == nullptr || data->tracker == nullptr || out == nullptr)
        return 0;

    const EmTracker* tracker = data->tracker;
    if (tracker->order_list == nullptr || tracker->rows == nullptr)
        return 0;

    EmTrackerPos pos = ember_tracker_position(data->song, ember_playhead_sample(data));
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
            uint32_t pattern = tracker->order_list[(uint64_t)ch * tracker->order_len + pos.order_pos];
            if (pattern >= tracker->pattern_count) {
                memset(&out[written++], 0, sizeof(*out));
                continue;
            }
            const EmTrakRow* source = &tracker->rows[(uint64_t)pattern * tracker->pattern_size + row];
            ember_render_note(source, &out[written++]);
        }
    }
    return written;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ember_set_scope_enabled(void* user_data, bool on) {
    EmberPluginData* data = (EmberPluginData*)user_data;
    if (data != nullptr)
        data->scope_enabled = on;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t ember_get_scope_samples(void* user_data, int32_t channel, float* out, uint32_t cap) {
    EmberPluginData* data = (EmberPluginData*)user_data;
    if (data == nullptr || data->player == nullptr || !data->scope_enabled || channel < 0 || out == nullptr
        || data->frame_offset == 0)
        return 0;

    uint32_t end = data->frame_offset - 1;
    if (channel == 0) {
        const uint32_t width = 2;
        uint32_t frames = cap / width;
        return ember_player_master_scope(data->player, end, frames, out) * width;
    }

    uint32_t scope_channel = (uint32_t)channel - 1;
    uint32_t width = data->caps.channel_width;
    if (scope_channel >= data->caps.channel_count || width == 0)
        return 0;
    uint32_t frames = cap / width;
    return ember_player_channel_scope(data->player, scope_channel, end, frames, out) * width;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static RVPlaybackPlugin g_ember_plugin = {
    RV_PLAYBACK_PLUGIN_API_VERSION,
    "ember",
    "0.0.1",
    "Ember EIR 6",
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
    ember_static_destroy,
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

RV_EXPORT RVPlaybackPlugin* rv_playback_plugin(void) {
    return &g_ember_plugin;
}
