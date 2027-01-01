// Vita3K emulator project
// Copyright (C) 2026 Manic EMU team
//
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License along
// with this program; if not, write to the Free Software Foundation, Inc.,
// 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

#pragma once

// vita3K.framework core bridge. Plain C++ with no Vita3K or Apple headers, so the Objective-C++
// layer never sees Vita3K's types (its Ptr clashes with Apple headers).

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace v3k_framework {

enum class SessionState : int {
    Stopped = 0,
    Starting,
    Running,
    Paused,
    Stopping,
};

enum class Backend : int {
    Interpreter = 0,
    Dynarmic = 1,
};

// Matches Vita3KButton in Vita3KCore.h
enum Button : int {
    ButtonUp = 0,
    ButtonRight,
    ButtonDown,
    ButtonLeft,
    ButtonTriangle,
    ButtonCircle,
    ButtonCross,
    ButtonSquare,
    ButtonSelect,
    ButtonStart,
    ButtonL1,
    ButtonR1,
    ButtonL2,
    ButtonR2,
    ButtonL3,
    ButtonR3,
    ButtonPS,
    ButtonCount,
};

enum class TouchPhase : int {
    Began = 0,
    Moved,
    Ended,
    Cancelled,
};

struct AppInfo {
    std::string title_id;
    std::string title;
    std::string short_title;
    std::string category;
    std::string version;
    std::string content_id;
    std::string app_path;
    std::string icon_path;
};

struct TrophyInfo {
    int id = 0;
    std::string name;
    std::string detail;
    /// 1 platinum, 2 gold, 3 silver, 4 bronze. 0 is unknown.
    int grade = 0;
    bool unlocked = false;
    /// Trophy PNG. Empty when the icon file is missing.
    std::vector<uint8_t> icon;
};

struct TrophyCollectionInfo {
    /// NP communication id, e.g. NPWR01234_00. One game can own several (base game and add-ons).
    std::string communication_id;
    std::string title_id;
    std::string title;
    int total = 0;
    int unlocked = 0;
    int platinum_unlocked = 0;
    int gold_unlocked = 0;
    int silver_unlocked = 0;
    int bronze_unlocked = 0;
    std::vector<TrophyInfo> trophies;
};

struct FirmwareInfo {
    bool preinstalled_package = false;
    bool main_firmware = false;
    bool font_package = false;
};

struct Viewport {
    // Game image inside the drawable, normalized to 0..1
    float x = 0, y = 0, w = 1, h = 1;
};

using StateCallback = std::function<void(SessionState)>;
using MessageCallback = std::function<void(const std::string &)>;
using ImeCallback = std::function<void(bool active)>;
using ProgressCallback = std::function<void(float)>;
/// `grade`: 1 platinum, 2 gold, 3 silver, 4 bronze. `icon` is the trophy's PNG (may be empty).
using TrophyCallback = std::function<void(const std::string &name, const std::string &detail, int grade, std::vector<uint8_t> icon)>;

// MARK: Setup

/// Loads logging, config, the apps list and the user. Idempotent. `resources_dir` holds data/ and shaders-builtin/.
bool initialize(const std::string &data_dir, const std::string &resources_dir, std::string &error);
bool is_initialized();
std::string log_path();
std::string vita_fs_path();
/// When false (the default), every core log is dropped before it is formatted.
void set_logging_enabled(bool enabled);
bool logging_enabled();

void set_callbacks(StateCallback state, MessageCallback error, ImeCallback ime, TrophyCallback trophy);

// MARK: CPU

bool interpreter_available();
void set_backend(Backend backend);
Backend backend();
/// Prepares the iOS 26 JIT region pool through the attached debugger script. Call early, while it is attached.
bool prepare_jit();
void set_fast_cpu(bool enabled);
bool fast_cpu();
void set_accurate_cpu(bool enabled);
bool accurate_cpu();

// MARK: Settings

/// `key` is a config.yml key (e.g. "resolution-multiplier"). Saved to config.yml unless `save` is false.
bool set_setting(const std::string &key, const std::string &value, bool save = true);
bool set_settings(const std::map<std::string, std::string> &values);
bool get_setting(const std::string &key, std::string &value);
std::vector<std::string> setting_keys();

// MARK: Content

FirmwareInfo firmware_info();
/// Installs a .pup, .vpk/.zip or .pkg. Returns the installed apps (empty for firmware) or false with `error` set.
bool install_file(const std::string &path, const std::string &zrif, const ProgressCallback &progress, std::vector<AppInfo> &installed, std::string &error);
/// True when a .pkg can install without asking: a sidecar .zrif, a license already in ux0, or a theme.
bool package_has_license(const std::string &path);
/// Copies a work.bin or .rif (512 or 1024 bytes), or a .zrif text file, into ux0/license.
bool install_license_file(const std::string &path, std::string &error);
std::vector<AppInfo> installed_apps();
bool refresh_apps();
bool delete_app(const std::string &title_id);
/// Trophy sets written for this game. Empty until the game has opened its trophy context once.
/// `title_id` is the title ID or the app folder name.
std::vector<TrophyCollectionInfo> trophy_collections(const std::string &title_id);

// MARK: Session

/// Boots `title_id` on its own thread. `metal_layer` is a CAMetalLayer that outlives the session.
bool start(const std::string &title_id, void *metal_layer, std::string &error);
/// Stops the running game and waits for its thread. Safe to call when nothing runs.
void stop();
SessionState state();
void set_user_paused(bool paused);
/// The host left the screen (or came back): pauses the game and stops GPU work.
void set_app_active(bool active);
/// Closes or reopens the game's audio device. Can block for seconds on iOS: call it off the main thread.
void set_audio_output_enabled(bool enabled);
void set_drawable_size(int width, int height);
void set_camera_rotation(int degrees);
Viewport viewport();
uint32_t fps();
std::string running_title_id();

// MARK: Input

void set_button(int button, bool pressed);
/// -1..1, positive y is up
void set_left_stick(float x, float y);
void set_right_stick(float x, float y);
/// x/y normalized to the drawable (0..1). `rear` routes the touch to the back touchpad.
void touch(TouchPhase phase, uint64_t finger, float x, float y, bool rear);
/// Device rotation for motion input: 0, 90, 180 or 270 degrees.
void set_display_rotation(int degrees);

// MARK: IME

bool ime_active();
void ime_insert_text(const std::string &utf8);
void ime_backspace();
void ime_submit();
void ime_cancel();

// MARK: Audio and system

void set_volume(float volume);
float volume();
void set_muted(bool muted);
bool muted();
void set_keep_cool(bool enabled);
bool keep_cool();
void set_thermal_state(int level, bool low_power);
/// iOS memory warning: the texture cache gives back part of its budget.
void memory_warning();
void save_caches();

} // namespace v3k_framework
