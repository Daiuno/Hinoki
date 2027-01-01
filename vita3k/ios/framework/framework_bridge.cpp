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

// vita3K.framework session layer: the same init and launch sequence as ios/ios_session.cpp and
// sdl-frontend/src/session.cpp, but rendering into a host-owned CAMetalLayer and taking input from
// the host instead of SDL windows and gamepads.

#include "framework_bridge.h"

#include "archive.h"
#include "ios/cheats.h"

#include <app/functions.h>
#include <app/session_controller.h>
#include <audio/state.h>
#include <camera/state.h>
#include <compat/functions.h>
#include <config/functions.h>
#include <config/state.h>
#include <config/version.h>
#include <cpu/functions.h>
#include <ctrl/ctrl.h>
#include <ctrl/state.h>
#include <display/state.h>
#include <emuenv/app_launch_request.h>
#include <emuenv/state.h>
#include <ime/functions.h>
#include <io/state.h>
#include <mem/functions.h>
#include <modules/module_parent.h>
#include <motion/event_handler.h>
#include <motion/functions.h>
#include <motion/state.h>
#include <np/trophy/collection.h>
#include <packages/functions.h>
#include <packages/license.h>
#include <packages/pkg.h>
#include <packages/sfo.h>
#include <renderer/frame_host.h>
#include <renderer/functions.h>
#include <renderer/state.h>
#include <renderer/vulkan/device_lost.h>
#include <touch/functions.h>
#include <touch/state.h>
#include <util/app_activity.h>
#include <util/fs.h>
#include <util/log.h>
#include <util/string_utils.h>
#include <util/sysinfo.h>
#include <util/gpu_memory.h>
#include <util/thermal.h>

#define SDL_MAIN_HANDLED
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#include <vulkan/vulkan_metal.h>

#include <fmt/format.h>

#include <miniz.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <thread>
#include <type_traits>

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char *pName);

namespace v3k_framework {

namespace {

struct Globals {
    std::mutex lifecycle_mutex;
    std::unique_ptr<EmuEnvState> emuenv;
    Root root_paths;
    std::string data_dir;

    std::mutex callback_mutex;
    StateCallback on_state;
    MessageCallback on_error;
    ImeCallback on_ime;
    TrophyCallback on_trophy;

    std::atomic<SessionState> state{ SessionState::Stopped };
    std::thread session_thread;
    std::atomic<bool> stop_requested{ false };
    std::atomic<app::AppSessionController *> controller{ nullptr };
    std::mutex title_mutex;
    std::string running_title;

    std::atomic<int> drawable_w{ 0 };
    std::atomic<int> drawable_h{ 0 };
    std::atomic<bool> user_paused{ false };
    std::atomic<bool> app_active{ true };

    std::mutex input_mutex;
    std::array<bool, ButtonCount> buttons{};
    float axes[4] = {};

    std::mutex touch_mutex;

    // The game's audio device exists between load_and_run and stop
    std::mutex audio_mutex;
    bool audio_allowed = false;
    bool audio_output_wanted = true;

    std::atomic<float> volume{ 1.f };
    std::atomic<bool> muted{ false };
    std::atomic<bool> keep_cool{ false };
    std::atomic<bool> fast_cpu{ false };
    std::atomic<bool> accurate_cpu{ false };
    // Renderer switches read from the environment at launch (not config.yml keys)
    std::atomic<bool> native_pvrtc{ true };
    std::atomic<bool> vertex_realign{ true };
};

Globals &g() {
    static Globals globals;
    return globals;
}

EmuEnvState *emuenv_ptr() {
    return g().emuenv.get();
}

void publish_state(SessionState state) {
    auto &globals = g();
    if (globals.state.exchange(state) == state)
        return;
    StateCallback callback;
    {
        const std::lock_guard lock(globals.callback_mutex);
        callback = globals.on_state;
    }
    if (callback)
        callback(state);
}

void report_error(const std::string &message) {
    LOG_ERROR("{}", message);
    MessageCallback callback;
    {
        const std::lock_guard lock(g().callback_mutex);
        callback = g().on_error;
    }
    if (callback)
        callback(message);
}

void report_ime(bool active) {
    ImeCallback callback;
    {
        const std::lock_guard lock(g().callback_mutex);
        callback = g().on_ime;
    }
    if (callback)
        callback(active);
}

// Renders into the host's CAMetalLayer through VK_EXT_metal_surface. The drawable size comes from
// the host view (it changes on rotation and split view); the renderer polls it every frame.
class MetalFrameHost final : public renderer::FrameHost, public renderer::VulkanSurfaceProvider {
public:
    explicit MetalFrameHost(void *metal_layer)
        : metal_layer(metal_layer) {
    }

    renderer::DisplayHandle handle() const override {
        return {};
    }

    const renderer::VulkanSurfaceProvider *vulkan_surface_provider() const override {
        return this;
    }

    std::vector<const char *> instance_extensions() const override {
        return { VK_KHR_SURFACE_EXTENSION_NAME, VK_EXT_METAL_SURFACE_EXTENSION_NAME };
    }

    VkSurfaceKHR create_surface(VkInstance instance) const override {
        if (!metal_layer)
            return VK_NULL_HANDLE;
        const auto create = reinterpret_cast<PFN_vkCreateMetalSurfaceEXT>(vkGetInstanceProcAddr(instance, "vkCreateMetalSurfaceEXT"));
        if (!create) {
            LOG_ERROR("vkCreateMetalSurfaceEXT is not available");
            return VK_NULL_HANDLE;
        }
        VkMetalSurfaceCreateInfoEXT info{};
        info.sType = VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT;
        info.pLayer = static_cast<const CAMetalLayer *>(metal_layer);
        VkSurfaceKHR surface = VK_NULL_HANDLE;
        if (create(instance, &info, nullptr, &surface) != VK_SUCCESS) {
            LOG_ERROR("vkCreateMetalSurfaceEXT failed");
            return VK_NULL_HANDLE;
        }
        return surface;
    }

    void destroy_surface(VkInstance instance, VkSurfaceKHR surface) const override {
        const auto destroy = reinterpret_cast<PFN_vkDestroySurfaceKHR>(vkGetInstanceProcAddr(instance, "vkDestroySurfaceKHR"));
        if (destroy && surface)
            destroy(instance, surface, nullptr);
    }

    int drawable_width() const override {
        return g().drawable_w.load(std::memory_order_relaxed);
    }

    int drawable_height() const override {
        return g().drawable_h.load(std::memory_order_relaxed);
    }

    std::vector<std::string> font_dirs() const override {
        return { "/System/Library/Fonts/", "/System/Library/Fonts/Core/" };
    }

private:
    void *metal_layer = nullptr;
};

AppInfo to_app_info(const app::AppEntry &entry) {
    AppInfo info;
    info.title_id = entry.title_id;
    info.title = entry.title;
    info.short_title = entry.stitle;
    info.category = entry.category;
    info.version = entry.app_ver;
    info.content_id = entry.content_id;
    info.app_path = entry.path;
    info.icon_path = entry.icon_path;
    return info;
}

std::vector<uint8_t> read_file_bytes(const std::string &path) {
    if (path.empty())
        return {};
    std::ifstream in(fs::path(path), std::ios::binary);
    if (!in)
        return {};
    return { std::istreambuf_iterator<char>(in), {} };
}

int unlocked_of_grade(const np::trophy::CollectionSnapshot &snapshot, np::trophy::SceNpTrophyGrade grade) {
    const auto index = static_cast<size_t>(grade);
    if (index >= snapshot.grade_unlocked.size())
        return 0;
    return snapshot.grade_unlocked[index];
}

std::optional<app::AppEntry> find_app(EmuEnvState &emuenv, const std::string &title_id) {
    for (const auto &entry : app::get_apps(emuenv)) {
        if (entry.title_id == title_id || entry.path == title_id)
            return entry;
    }
    return std::nullopt;
}

// -1: the fixes list has no value for this game, 0: off, 1: on
int game_fix_flag(EmuEnvState &emuenv, const std::string &title_id, const char *key) {
    app::GameFix fix;
    if (!app::find_game_fix(fs::path(emuenv.cache_path.string()) / "game-fixes.txt", title_id, fix))
        return -1;
    for (const auto &[k, v] : fix.settings) {
        if (k == key)
            return (v == "on" || v == "true" || v == "1" || v == "yes") ? 1 : 0;
    }
    return -1;
}

// Per-launch switches the renderer and the CPU read when the game starts (as ios/main_ios.cpp does)
void apply_launch_overrides(EmuEnvState &emuenv, const std::string &title_id) {
    auto &globals = g();
    const int pvrtc = game_fix_flag(emuenv, title_id, "native-pvrtc");
    setenv("V3K_NATIVE_PVRTC", (pvrtc == -1 ? globals.native_pvrtc.load() : pvrtc == 1) ? "1" : "0", 1);
    setenv("V3K_CLIP_PLANES", game_fix_flag(emuenv, title_id, "clip-planes") == 0 ? "0" : "1", 1);
    const bool realign_off = game_fix_flag(emuenv, title_id, "vertex-realign") == 0 || !globals.vertex_realign.load();
    setenv("V3K_VERTEX_REALIGN", realign_off ? "0" : "1", 1);
    if (game_fix_flag(emuenv, title_id, "precise-math") == 1)
        setenv("V3K_PRECISE_SHADER_MATH", "1", 1);
    else
        unsetenv("V3K_PRECISE_SHADER_MATH");
    set_ios_accurate_cpu(globals.accurate_cpu.load() || game_fix_flag(emuenv, title_id, "accurate-cpu") == 1);
    set_ios_fast_cpu(globals.fast_cpu.load() && game_fix_flag(emuenv, title_id, "fast-cpu") != 0);
    thermal::keep_cool() = globals.keep_cool.load();
}

void apply_volume(EmuEnvState &emuenv) {
    emuenv.audio.set_global_volume(g().muted.load() ? 0.f : std::clamp(g().volume.load(), 0.f, 1.f));
}

void push_input_locked(EmuEnvState &emuenv) {
    auto &globals = g();
    const auto &b = globals.buttons;
    uint32_t common = 0;
    const auto set = [&](int button, uint32_t bit, uint32_t &mask) {
        if (b[button])
            mask |= bit;
    };
    set(ButtonSelect, SCE_CTRL_SELECT, common);
    set(ButtonStart, SCE_CTRL_START, common);
    set(ButtonUp, SCE_CTRL_UP, common);
    set(ButtonRight, SCE_CTRL_RIGHT, common);
    set(ButtonDown, SCE_CTRL_DOWN, common);
    set(ButtonLeft, SCE_CTRL_LEFT, common);
    set(ButtonTriangle, SCE_CTRL_TRIANGLE, common);
    set(ButtonCircle, SCE_CTRL_CIRCLE, common);
    set(ButtonCross, SCE_CTRL_CROSS, common);
    set(ButtonSquare, SCE_CTRL_SQUARE, common);
    set(ButtonPS, SCE_CTRL_PSBUTTON, common);

    // The Vita has only L/R; the extended (PS TV / DS4) layout has all six shoulder and stick buttons
    uint32_t buttons = common;
    set(ButtonL1, SCE_CTRL_L, buttons);
    set(ButtonR1, SCE_CTRL_R, buttons);
    uint32_t buttons_ext = common;
    set(ButtonL1, SCE_CTRL_L1, buttons_ext);
    set(ButtonR1, SCE_CTRL_R1, buttons_ext);
    set(ButtonL2, SCE_CTRL_L2, buttons_ext);
    set(ButtonR2, SCE_CTRL_R2, buttons_ext);
    set(ButtonL3, SCE_CTRL_L3, buttons_ext);
    set(ButtonR3, SCE_CTRL_R3, buttons_ext);

    const std::lock_guard lock(emuenv.ctrl.mutex);
    auto &kb = emuenv.ctrl.keyboard_state;
    kb.buttons = buttons;
    kb.buttons_ext = buttons_ext;
    for (int i = 0; i < 4; i++)
        kb.axes[i] = globals.axes[i];
}

void clear_input(EmuEnvState &emuenv) {
    {
        const std::lock_guard lock(g().input_mutex);
        g().buttons.fill(false);
        std::fill(std::begin(g().axes), std::end(g().axes), 0.f);
        push_input_locked(emuenv);
    }
    const std::lock_guard lock(g().touch_mutex);
    emuenv.touch.finger_count = 0;
    emuenv.ctrl.overlay_mouse.pressed.store(false, std::memory_order_relaxed);
}

// SDL_Quit at the end of a session stops the audio device, so the next session opens a new one
void reset_session_audio(EmuEnvState &emuenv) {
    if (!emuenv.audio.adapter)
        return;
    emuenv.audio.adapter.reset();
    emuenv.audio.audio_backend.clear();
}

void pump_sdl_events(EmuEnvState &emuenv) {
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
        if (event.type == SDL_EVENT_SENSOR_UPDATE)
            handle_motion_event(emuenv, SDL_GetSensorTypeForID(event.sensor.which), event.sensor);
    }
}

// MARK: Settings helpers

bool parse_bool(const std::string &text, bool &out) {
    const std::string v = string_utils::tolower(text);
    if (v == "1" || v == "true" || v == "yes" || v == "on") {
        out = true;
        return true;
    }
    if (v == "0" || v == "false" || v == "no" || v == "off") {
        out = false;
        return true;
    }
    return false;
}

template <typename T>
bool parse_scalar(const std::string &text, T &out) {
    if constexpr (std::is_same_v<T, bool>) {
        return parse_bool(text, out);
    } else if constexpr (std::is_same_v<T, std::string>) {
        out = text;
        return true;
    } else if constexpr (std::is_floating_point_v<T>) {
        char *end = nullptr;
        const double value = std::strtod(text.c_str(), &end);
        if (end == text.c_str())
            return false;
        out = static_cast<T>(value);
        return true;
    } else if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
        char *end = nullptr;
        const long long value = std::strtoll(text.c_str(), &end, 0);
        if (end == text.c_str())
            return false;
        out = static_cast<T>(value);
        return true;
    } else if constexpr (std::is_integral_v<T>) {
        char *end = nullptr;
        const unsigned long long value = std::strtoull(text.c_str(), &end, 0);
        if (end == text.c_str())
            return false;
        out = static_cast<T>(value);
        return true;
    } else {
        return false;
    }
}

template <typename T>
struct is_vector : std::false_type {};
template <typename T>
struct is_vector<std::vector<T>> : std::true_type {};

// Vectors are comma separated
template <typename T>
bool parse_setting(const std::string &text, T &out) {
    if constexpr (is_vector<T>::value) {
        T values;
        std::stringstream stream(text);
        std::string item;
        while (std::getline(stream, item, ',')) {
            item.erase(0, item.find_first_not_of(" \t"));
            item.erase(item.find_last_not_of(" \t") + 1);
            if (item.empty())
                continue;
            typename T::value_type value{};
            if (!parse_scalar(item, value))
                return false;
            values.push_back(value);
        }
        out = std::move(values);
        return true;
    } else {
        return parse_scalar(text, out);
    }
}

template <typename T>
bool format_scalar(const T &value, std::string &out) {
    if constexpr (std::is_same_v<T, bool>) {
        out = value ? "true" : "false";
        return true;
    } else if constexpr (std::is_same_v<T, std::string>) {
        out = value;
        return true;
    } else if constexpr (std::is_arithmetic_v<T>) {
        out = fmt::format("{}", value);
        return true;
    } else {
        return false;
    }
}

template <typename T>
bool format_setting(const T &value, std::string &out) {
    if constexpr (is_vector<T>::value) {
        std::string text;
        for (const auto &item : value) {
            std::string part;
            if (!format_scalar(item, part))
                return false;
            text += (text.empty() ? "" : ",") + part;
        }
        out = text;
        return true;
    } else {
        return format_scalar(value, out);
    }
}

bool set_setting_locked(EmuEnvState &emuenv, const std::string &key, const std::string &value) {
    auto &globals = g();
    if (key == "native-pvrtc" || key == "vertex-realign") {
        bool on = false;
        if (!parse_bool(value, on))
            return false;
        (key == "native-pvrtc" ? globals.native_pvrtc : globals.vertex_realign) = on;
        return true;
    }

    auto &cfg = emuenv.cfg;
    // The running game reads current_config, so a setting it has is written there too
#define V3K_SET_SETTING(option_type, option_name, option_default, member_name)                          \
    if (key == option_name) {                                                                         \
        if (!parse_setting(value, cfg.member_name))                                                   \
            return false;                                                                             \
        [&](auto &current) {                                                                          \
            if constexpr (requires { current.member_name = cfg.member_name; })                        \
                current.member_name = cfg.member_name;                                                \
        }(cfg.current_config);                                                                        \
        return true;                                                                                  \
    }
    CONFIG_LIST(V3K_SET_SETTING)
#undef V3K_SET_SETTING
    return false;
}

} // namespace

// MARK: Setup

bool initialize(const std::string &data_dir, const std::string &resources_dir, std::string &error) {
    auto &globals = g();
    const std::lock_guard lock(globals.lifecycle_mutex);
    if (globals.emuenv)
        return true;

    // MoltenVK reads these when the Vulkan instance is created
    setenv("MVK_CONFIG_FULL_IMAGE_VIEW_SWIZZLE", "1", 0);
    setenv("MVK_CONFIG_SYNCHRONOUS_QUEUE_SUBMITS", "0", 0);
    setenv("MVK_CONFIG_SHOULD_MAXIMIZE_CONCURRENT_COMPILATION", "1", 0);
    setenv("MVK_CONFIG_SEMAPHORE_SUPPORT_STYLE", "0", 0);
    setenv("MVK_CONFIG_SHADER_COMPRESSION_ALGORITHM", "1", 0);

    // SDL only runs audio and sensors here; the host owns the UIApplication
    SDL_SetMainReady();
    SDL_SetAppMetadata("Vita3K", nullptr, "com.aoshuang.vita3k");

    try {
        const fs::path storage = fs_utils::utf8_to_path(data_dir);
        Root root_paths;
        root_paths.set_static_assets_path(fs_utils::utf8_to_path(resources_dir));
        root_paths.set_vita_fs_path(storage / "vita");
        root_paths.set_log_path(storage);
        root_paths.set_config_path(storage);
        root_paths.set_shared_path(storage);
        root_paths.set_cache_path(storage / "cache");
        root_paths.set_patch_path(storage / "patch");

        fs::create_directories(root_paths.get_vita_fs_path());
        fs::create_directories(root_paths.get_config_path());
        fs::create_directories(root_paths.get_cache_path());
        fs::create_directories(root_paths.get_log_path() / "shaderlog");
        fs::create_directories(root_paths.get_log_path() / "texturelog");
        fs::create_directories(root_paths.get_patch_path());
        fs::create_directories(root_paths.get_shared_path() / "textures");

        if (logging::init(root_paths, false) != Success) {
            error = "Failed to initialise logging.";
            return false;
        }
        // init installs a new logger at the default level. Put the host's switch back before any line is built.
        set_logging_enabled(logging_enabled());

        LOG_INFO("{} (vita3K.framework)", window_title);
        LOG_INFO("CPU: {}", util::get_system_info());
        LOG_INFO("Available ram memory: {} MiB", SDL_GetSystemRAM());

        auto emuenv = std::make_unique<EmuEnvState>();

        Config cfg{};
        char arg0[] = "vita3k";
        char *argv[] = { arg0, nullptr };
        if (config::init_config(cfg, 1, argv, root_paths, false) != Success) {
            error = "Failed to initialise config.";
            return false;
        }
        // The storage location belongs to the host, never to config.yml
        cfg.set_vita_fs_path(root_paths.get_vita_fs_path());
        fs::create_directories(cfg.get_vita_fs_path());

        // Trace logging (the desktop default) writes every file access and costs a lot of speed
        if (cfg.log_level < static_cast<int>(spdlog::level::info)) {
            cfg.log_level = static_cast<int>(spdlog::level::info);
            logging::set_level(spdlog::level::info);
        }
        // config.yml may have raised the level. The host switch still wins.
        set_logging_enabled(logging_enabled());

        if (!app::init(*emuenv, cfg, root_paths)) {
            error = "Failed to initialise the emulated environment.";
            return false;
        }

        emuenv->vulkan_device_info = std::make_unique<renderer::VulkanDeviceInfo>(renderer::enumerate_vulkan_devices());

        init_libraries(*emuenv);

        if (!app::init_apps_list(*emuenv))
            LOG_ERROR("Failed to initialise apps list.");

        app::load_users(*emuenv);
        if (!app::ensure_current_user(*emuenv)) {
            error = "Failed to initialise the active user.";
            return false;
        }
        compat::load_from_disk(emuenv->compat, std::filesystem::path(emuenv->cache_path.string()));

        globals.root_paths = std::move(root_paths);
        globals.data_dir = data_dir;
        globals.emuenv = std::move(emuenv);
        LOG_INFO("vita3K.framework initialised. Storage: {}, CPU: {}", globals.emuenv->vita_fs_path,
            get_cpu_backend() == CPUBackend::Interpreter ? "interpreter" : "Dynarmic JIT");
        return true;
    } catch (const std::exception &e) {
        error = fmt::format("Failed to initialise storage '{}': {}", data_dir, e.what());
        return false;
    }
}

bool is_initialized() {
    return emuenv_ptr() != nullptr;
}

void set_logging_enabled(bool enabled) {
    logging::set_output_enabled(enabled);
}

bool logging_enabled() {
    return logging::output_enabled();
}

std::string log_path() {
    return g().data_dir.empty() ? std::string() : fs_utils::path_to_utf8(fs_utils::utf8_to_path(g().data_dir) / "vita3k.log");
}

std::string vita_fs_path() {
    auto *emuenv = emuenv_ptr();
    return emuenv ? fs_utils::path_to_utf8(emuenv->vita_fs_path) : std::string();
}

void set_callbacks(StateCallback state, MessageCallback error, ImeCallback ime, TrophyCallback trophy) {
    const std::lock_guard lock(g().callback_mutex);
    g().on_state = std::move(state);
    g().on_error = std::move(error);
    g().on_ime = std::move(ime);
    g().on_trophy = std::move(trophy);
}

// MARK: CPU

bool interpreter_available() {
    return cpu_interpreter_available();
}

void set_backend(Backend backend) {
    set_cpu_backend(backend == Backend::Interpreter ? CPUBackend::Interpreter : CPUBackend::Dynarmic);
}

Backend backend() {
    return get_cpu_backend() == CPUBackend::Interpreter ? Backend::Interpreter : Backend::Dynarmic;
}

bool prepare_jit() {
#if defined(__aarch64__)
    return prewarm_ios_jit_code_cache_pool();
#else
    return false;
#endif
}

void set_fast_cpu(bool enabled) {
    g().fast_cpu = enabled;
    set_ios_fast_cpu(enabled);
}

bool fast_cpu() {
    return g().fast_cpu.load();
}

void set_accurate_cpu(bool enabled) {
    g().accurate_cpu = enabled;
    set_ios_accurate_cpu(enabled);
}

bool accurate_cpu() {
    return g().accurate_cpu.load();
}

// MARK: Settings

bool set_setting(const std::string &key, const std::string &value, bool save) {
    auto *emuenv = emuenv_ptr();
    if (!emuenv)
        return false;
    if (!set_setting_locked(*emuenv, key, value)) {
        LOG_WARN("Unknown setting or bad value: {}={}", key, value);
        return false;
    }
    if (save)
        return config::serialize_config(emuenv->cfg, emuenv->cfg.config_path) == Success;
    return true;
}

bool set_settings(const std::map<std::string, std::string> &values) {
    auto *emuenv = emuenv_ptr();
    if (!emuenv)
        return false;
    bool ok = true;
    for (const auto &[key, value] : values) {
        if (!set_setting_locked(*emuenv, key, value)) {
            LOG_WARN("Unknown setting or bad value: {}={}", key, value);
            ok = false;
        }
    }
    return config::serialize_config(emuenv->cfg, emuenv->cfg.config_path) == Success && ok;
}

bool get_setting(const std::string &key, std::string &value) {
    auto *emuenv = emuenv_ptr();
    if (!emuenv)
        return false;
    if (key == "native-pvrtc" || key == "vertex-realign") {
        value = (key == "native-pvrtc" ? g().native_pvrtc.load() : g().vertex_realign.load()) ? "true" : "false";
        return true;
    }
    const auto &cfg = emuenv->cfg;
#define V3K_GET_SETTING(option_type, option_name, option_default, member_name) \
    if (key == option_name)                                                  \
        return format_setting(cfg.member_name, value);
    CONFIG_LIST(V3K_GET_SETTING)
#undef V3K_GET_SETTING
    return false;
}

std::vector<std::string> setting_keys() {
    std::vector<std::string> keys{ "native-pvrtc", "vertex-realign" };
#define V3K_SETTING_KEY(option_type, option_name, option_default, member_name) keys.emplace_back(option_name);
    CONFIG_LIST(V3K_SETTING_KEY)
#undef V3K_SETTING_KEY
    return keys;
}

// MARK: Content

bool install_license_file(const std::string &path, std::string &error);

FirmwareInfo firmware_info() {
    FirmwareInfo info;
    if (auto *emuenv = emuenv_ptr()) {
        const auto state = app::get_firmware_state(*emuenv);
        info.preinstalled_package = state.preinstalled_package;
        info.main_firmware = state.main_firmware;
        info.font_package = state.font_package;
    }
    return info;
}

namespace {

std::string trimmed_license_text(std::string text) {
    text.erase(std::remove_if(text.begin(), text.end(), [](unsigned char c) { return std::isspace(static_cast<unsigned char>(c)); }), text.end());
    return text;
}

std::string sidecar_zrif(const fs::path &pkg_path) {
    fs::path zrif_path = pkg_path;
    zrif_path.replace_extension(".zrif");
    std::ifstream in(zrif_path);
    if (!in)
        return {};
    std::string license;
    std::getline(in, license);
    return trimmed_license_text(std::move(license));
}

// work.bin / .rif / .zrif sitting next to a dump (not inside sce_sys/package, which the dump uses itself).
void install_bundled_zip_licenses(EmuEnvState &emuenv, const fs::path &zip_path) {
    mz_zip_archive zip{};
    if (!mz_zip_reader_init_file(&zip, fs_utils::path_to_utf8(zip_path).c_str(), 0))
        return;
    const fs::path temp = emuenv.cache_path / "zip-license";
    std::error_code ec;
    const mz_uint count = mz_zip_reader_get_num_files(&zip);
    for (mz_uint i = 0; i < count; i++) {
        mz_zip_archive_file_stat stat;
        if (!mz_zip_reader_file_stat(&zip, i, &stat) || stat.m_is_directory)
            continue;
        std::string name = stat.m_filename;
        std::replace(name.begin(), name.end(), '\\', '/');
        const std::string lower = string_utils::tolower(name);
        if (lower.find("__macosx") != std::string::npos || lower.find("sce_sys/package/") != std::string::npos)
            continue;
        const bool license = lower.ends_with(".zrif")
            || ((lower.ends_with(".bin") || lower.ends_with(".rif")) && (stat.m_uncomp_size == sizeof(SceNpDrmLicense) || stat.m_uncomp_size == 1024));
        if (!license)
            continue;
        fs::create_directories(temp, ec);
        const fs::path out = temp / fs::path(name).filename();
        if (!mz_zip_reader_extract_to_file(&zip, i, fs_utils::path_to_utf8(out).c_str(), 0))
            continue;
        std::string ignored;
        install_license_file(fs_utils::path_to_utf8(out), ignored);
    }
    mz_zip_reader_end(&zip);
    fs::remove_all(temp, ec);
}

} // namespace

bool package_has_license(const std::string &path) {
    auto *emuenv = emuenv_ptr();
    if (!emuenv)
        return false;
    const fs::path file = fs_utils::utf8_to_path(path);
    if (string_utils::tolower(file.extension().string()) != ".pkg")
        return false;
    PkgInfo info;
    if (!read_pkg_info(file, info))
        return false;
    if (info.kind == "theme")
        return true;
    if (!sidecar_zrif(file).empty())
        return true;
    if (info.title_id.empty())
        return false;
    return !find_title_zrif(emuenv->vita_fs_path, info.title_id, info.content_id).empty();
}

bool install_license_file(const std::string &path, std::string &error) {
    auto *emuenv = emuenv_ptr();
    if (!emuenv) {
        error = "The emulator is not initialised.";
        return false;
    }
    const fs::path file = fs_utils::utf8_to_path(path);
    const std::string ext = string_utils::tolower(file.extension().string());
    emuenv->license_title_id.clear();
    emuenv->license_content_id.clear();
    bool ok = false;
    try {
        if (ext == ".zrif") {
            std::ifstream in(file);
            std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            text = trimmed_license_text(std::move(text));
            if (!validate_zrif(text)) {
                error = "That is not a valid zRIF.";
                return false;
            }
            ok = create_license(*emuenv, text);
        } else {
            std::error_code ec;
            const auto size = fs::file_size(file, ec);
            if (ec || (size != sizeof(SceNpDrmLicense) && size != 1024)) {
                error = "The license could not be read. A work.bin is 512 bytes; take it from the game's sce_sys/package folder.";
                return false;
            }
            ok = copy_license(*emuenv, file);
        }
    } catch (const std::exception &e) {
        LOG_ERROR("License install failed: {}", e.what());
        error = "The license could not be read.";
        return false;
    }
    if (!ok || emuenv->license_title_id.empty()) {
        error = "The license could not be read. A work.bin is 512 bytes; take it from the game's sce_sys/package folder.";
        return false;
    }
    LOG_INFO("License installed: {} ({})", emuenv->license_title_id, emuenv->license_content_id);
    return true;
}

bool install_file(const std::string &path, const std::string &zrif, const ProgressCallback &progress, std::vector<AppInfo> &installed, std::string &error) {
    auto *emuenv = emuenv_ptr();
    if (!emuenv) {
        error = "The emulator is not initialised.";
        return false;
    }
    if (g().state.load() != SessionState::Stopped) {
        error = "Stop the running game before installing.";
        return false;
    }
    const fs::path file = fs_utils::utf8_to_path(path);
    const std::string ext = string_utils::tolower(file.extension().string());
    const auto report = [&](float value) {
        if (progress)
            progress(std::clamp(value, 0.f, 1.f));
    };

    try {
        if (ext == ".pup") {
            LOG_INFO("Installing firmware {}", file);
            const std::string version = install_pup(emuenv->vita_fs_path, file, [&](uint32_t pct) { report(pct / 100.f); });
            if (version.empty()) {
                error = "The firmware could not be installed.";
                return false;
            }
            report(1.f);
            return true;
        }

        std::set<std::string> before;
        for (const auto &entry : app::get_apps(*emuenv))
            before.insert(entry.path);

        if (fs::is_directory(file)) {
            if (!install_game_folder(*emuenv, file, error))
                return false;
        } else if (ext == ".pkg") {
            std::string license = zrif;
            if (license.empty()) {
                fs::path zrif_path = file;
                zrif_path.replace_extension(".zrif");
                std::ifstream in(zrif_path);
                if (in)
                    std::getline(in, license);
                license.erase(std::remove_if(license.begin(), license.end(), [](unsigned char c) { return std::isspace(c); }), license.end());
            }
            if (license.empty())
                license = find_pkg_zrif(file, emuenv->vita_fs_path);
            LOG_INFO("Installing package {}", file);
            if (!install_pkg(file, *emuenv, license, [&](float pct) { report(pct / 100.f); })) {
                error = "The package could not be installed (missing or wrong zRIF license?).";
                return false;
            }
        } else if (ext == ".vpk" || ext == ".zip" || ext == ".vci") {
            LOG_INFO("Installing archive {}", file);
            if (ext != ".vci")
                install_bundled_zip_licenses(*emuenv, file);
            const auto on_progress = [&](ArchiveContents contents) {
                const float count = contents.count.value_or(1.f);
                const float current = contents.current.value_or(0.f);
                const float within = contents.progress.value_or(0.f) / 100.f;
                report(count > 0 ? (std::max(current - 1.f, 0.f) + within) / count : within);
            };
            const auto reinstall = [](const std::string &, const std::string &) { return true; };
            const auto contents = install_archive(*emuenv, file, on_progress, reinstall);
            if (!std::ranges::any_of(contents, [](const ContentInfo &content) { return content.state; })) {
                error = "Nothing could be installed from this archive.";
                for (const auto &content : contents) {
                    if (!content.error.empty()) {
                        error = content.error;
                        break;
                    }
                }
                return false;
            }
        } else {
            error = "Unsupported file type: " + ext;
            return false;
        }

        app::scan_apps(*emuenv);
        const std::string installed_id = emuenv->app_info.app_title_id;
        for (const auto &entry : app::get_apps(*emuenv)) {
            if (!before.contains(entry.path) || entry.title_id == installed_id)
                installed.push_back(to_app_info(entry));
        }
        report(1.f);
        return true;
    } catch (const std::exception &e) {
        error = fmt::format("Install failed: {}", e.what());
        return false;
    }
}

std::vector<AppInfo> installed_apps() {
    std::vector<AppInfo> apps;
    if (auto *emuenv = emuenv_ptr()) {
        for (const auto &entry : app::get_apps(*emuenv))
            apps.push_back(to_app_info(entry));
    }
    return apps;
}

bool refresh_apps() {
    auto *emuenv = emuenv_ptr();
    return emuenv && app::scan_apps(*emuenv);
}

bool delete_app(const std::string &title_id) {
    auto *emuenv = emuenv_ptr();
    if (!emuenv || g().state.load() != SessionState::Stopped)
        return false;
    const auto entry = find_app(*emuenv, title_id);
    if (!entry)
        return false;
    app::delete_app(*emuenv, entry->path);
    app::scan_apps(*emuenv);
    return true;
}

std::vector<TrophyCollectionInfo> trophy_collections(const std::string &title_id) {
    std::vector<TrophyCollectionInfo> result;
    auto *emuenv = emuenv_ptr();
    if (!emuenv || title_id.empty())
        return result;
    const auto entry = find_app(*emuenv, title_id);
    if (!entry)
        return result;

    np::trophy::CollectionSource source;
    source.io = &emuenv->io;
    source.vita_fs_path = emuenv->vita_fs_path;
    source.user_id = emuenv->io.user_id.empty() ? std::string("00") : emuenv->io.user_id;
    source.lang = static_cast<uint32_t>(emuenv->cfg.sys_lang);

    // Folder names under sce_sys/trophy are the NP communication ids (NPWR#####_##).
    std::error_code ec;
    std::vector<std::string> ids;
    const fs::path trophy_root = emuenv->vita_fs_path / "ux0/app" / entry->path / "sce_sys/trophy";
    for (const auto &dir : fs::directory_iterator(trophy_root, ec)) {
        if (dir.is_directory(ec))
            ids.push_back(dir.path().filename().string());
    }
    std::sort(ids.begin(), ids.end());

    for (const auto &id : ids) {
        np::trophy::CollectionSnapshot snapshot;
        if (!np::trophy::load_collection(source, id, snapshot))
            continue;
        TrophyCollectionInfo info;
        info.communication_id = snapshot.np_com_id;
        info.title_id = entry->title_id;
        info.title = snapshot.title;
        info.total = snapshot.total;
        info.unlocked = snapshot.unlocked;
        info.platinum_unlocked = unlocked_of_grade(snapshot, np::trophy::SceNpTrophyGrade::SCE_NP_TROPHY_GRADE_PLATINUM);
        info.gold_unlocked = unlocked_of_grade(snapshot, np::trophy::SceNpTrophyGrade::SCE_NP_TROPHY_GRADE_GOLD);
        info.silver_unlocked = unlocked_of_grade(snapshot, np::trophy::SceNpTrophyGrade::SCE_NP_TROPHY_GRADE_SILVER);
        info.bronze_unlocked = unlocked_of_grade(snapshot, np::trophy::SceNpTrophyGrade::SCE_NP_TROPHY_GRADE_BRONZE);
        info.trophies.reserve(snapshot.trophies.size());
        for (const auto &trophy : snapshot.trophies) {
            TrophyInfo item;
            item.id = trophy.id;
            item.name = trophy.name;
            item.detail = trophy.detail;
            item.grade = trophy.grade;
            item.unlocked = trophy.earned;
            item.icon = read_file_bytes(trophy.icon_path);
            info.trophies.push_back(std::move(item));
        }
        result.push_back(std::move(info));
    }
    return result;
}

// MARK: Session

namespace {

void run_session(std::string title_id, void *metal_layer) {
    auto &globals = g();
    EmuEnvState &emuenv = *globals.emuenv;
    MetalFrameHost frame_host(metal_layer);
    app::AppSessionController session(emuenv);
    session.set_pause_state_changed_callback([&session] {
        if (g().state.load() == SessionState::Running || g().state.load() == SessionState::Paused)
            publish_state(session.is_paused() ? SessionState::Paused : SessionState::Running);
    });
    globals.controller = &session;

    renderer::vulkan::reset_device_lost();
    renderer::vulkan::on_persistent_device_lost() = +[] {
        report_error("The GPU stopped responding, so the game was closed.");
        g().stop_requested = true;
    };

    // A clean guest address range for every boot, like the first one
    prereserve_guest_memory();
    clear_input(emuenv);

    AppLaunchRequest launch_request{ .app_path = title_id };
    bool relaunch = false;
    do {
        relaunch = false;
        bool sdl_ready = false;
        const auto fail = [&](const std::string &message) {
            report_error(message);
            session.stop(app::AppSessionStopReason::LaunchFailure);
            reset_session_audio(emuenv);
            if (sdl_ready)
                SDL_Quit();
        };

        // Audio and motion only: video, gamepads and the window belong to the host
#if defined(VITA3K_PLATFORM_TVOS)
        // No accelerometer or gyroscope. Audio stays; recording is refused in SceAudioIn.
        if (!SDL_Init(SDL_INIT_AUDIO)) {
#else
        if (!SDL_Init(SDL_INIT_AUDIO | SDL_INIT_SENSOR)) {
#endif
            fail(fmt::format("SDL_Init failed: {}", SDL_GetError()));
            break;
        }
        sdl_ready = true;

        apply_launch_overrides(emuenv, launch_request.app_path);
        LOG_INFO("Booting '{}' on the {}", launch_request.app_path, get_cpu_backend() == CPUBackend::Interpreter ? "interpreter" : "Dynarmic JIT");
        if (!session.begin_launch(launch_request, launch_request.reason != AppLaunchReason::LoadExec)) {
            fail(fmt::format("'{}' is not installed.", launch_request.app_path));
            break;
        }
        if (!session.initialize_renderer(frame_host)) {
            fail("Failed to initialise the renderer.");
            break;
        }
        if (!session.initialize_runtime()) {
            fail("Failed to initialise the emulator runtime.");
            break;
        }
        if (!session.load_and_run()) {
            fail(fmt::format("Failed to load or start '{}'.", launch_request.app_path));
            break;
        }

        apply_volume(emuenv);
        {
            const std::lock_guard lock(globals.audio_mutex);
            globals.audio_allowed = true;
            if (!globals.audio_output_wanted)
                emuenv.audio.suspend_output();
        }
        if (globals.user_paused.load())
            session.set_pause_reason(app::AppSessionPauseReason::User, true);
        if (!globals.app_active.load())
            session.set_pause_reason(app::AppSessionPauseReason::Background, true);
        {
            const std::lock_guard lock(globals.title_mutex);
            globals.running_title = launch_request.app_path;
        }
        publish_state(session.is_paused() ? SessionState::Paused : SessionState::Running);
        LOG_INFO("Game started: {} ({})", emuenv.current_app_title, launch_request.app_path);
        // Cheats read the enabled list once, then write guest memory on this session thread.
        ios::cheats::session_started(emuenv);

        std::optional<AppLaunchRequest> pending = emuenv.take_app_launch_request();
        app::LaunchRuntimeMetrics metrics{};
        bool ime_was_active = false;
        while (!pending && !globals.stop_requested.load()) {
            ios::cheats::frame(emuenv);
            pump_sdl_events(emuenv);
            if (auto request = emuenv.take_app_launch_request()) {
                pending = std::move(request);
                break;
            }
            app::update_runtime_metrics(emuenv, metrics);
            const bool ime_active = is_any_ime_active(emuenv);
            if (ime_active != ime_was_active) {
                ime_was_active = ime_active;
                report_ime(ime_active);
            }
            if (session.stop_requested() || !session.is_running()) {
                session.reset_stop_request();
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(16));
        }
        ios::cheats::session_ended(emuenv);
        if (ime_was_active)
            report_ime(false);

        publish_state(SessionState::Stopping);
        if (pending && pending->reason != AppLaunchReason::ProcessExit && !globals.stop_requested.load()) {
            launch_request = std::move(*pending);
            relaunch = true;
            LOG_INFO("Relaunching in-process with self '{}'", launch_request.self_path);
        } else if (pending) {
            LOG_INFO("The app exited with code {}", pending->exit_code);
        }

        {
            const std::lock_guard lock(globals.audio_mutex);
            globals.audio_allowed = false;
        }
        session.stop(relaunch ? app::AppSessionStopReason::Relaunch : app::AppSessionStopReason::UserRequest);
        reset_session_audio(emuenv);
        SDL_Quit();
        if (relaunch)
            publish_state(SessionState::Starting);
    } while (relaunch);

    clear_input(emuenv);
    renderer::vulkan::on_persistent_device_lost() = nullptr;
    globals.controller = nullptr;
    {
        const std::lock_guard lock(globals.title_mutex);
        globals.running_title.clear();
    }
    publish_state(SessionState::Stopped);
}

} // namespace

bool start(const std::string &title_id, void *metal_layer, std::string &error) {
    auto &globals = g();
    const std::lock_guard lock(globals.lifecycle_mutex);
    auto *emuenv = globals.emuenv.get();
    if (!emuenv) {
        error = "The emulator is not initialised.";
        return false;
    }
    if (!metal_layer) {
        error = "No CAMetalLayer to draw into.";
        return false;
    }
    if (globals.state.load() != SessionState::Stopped) {
        error = "A game is already running.";
        return false;
    }
    if (globals.session_thread.joinable())
        globals.session_thread.join();
    const auto entry = find_app(*emuenv, title_id);
    if (!entry) {
        error = fmt::format("'{}' is not installed.", title_id);
        return false;
    }
    globals.stop_requested = false;
    publish_state(SessionState::Starting);
    globals.session_thread = std::thread(run_session, entry->path, metal_layer);
    return true;
}

void stop() {
    auto &globals = g();
    const std::lock_guard lock(globals.lifecycle_mutex);
    globals.stop_requested = true;
    if (globals.session_thread.joinable())
        globals.session_thread.join();
    globals.stop_requested = false;
}

SessionState state() {
    return g().state.load();
}

void set_user_paused(bool paused) {
    g().user_paused = paused;
    if (auto *session = g().controller.load())
        session->set_pause_reason(app::AppSessionPauseReason::User, paused);
}

void set_app_active(bool active) {
    auto &globals = g();
    if (globals.app_active.exchange(active) == active)
        return;
    // iOS refuses GPU work from an app that is not on screen: stop it before the next submit
    app_activity::gpu_allowed() = active;
    if (auto *session = globals.controller.load()) {
        session->set_pause_reason(app::AppSessionPauseReason::Background, !active);
        if (!active)
            save_caches();
    }
}

void set_audio_output_enabled(bool enabled) {
    auto &globals = g();
    const std::lock_guard lock(globals.audio_mutex);
    globals.audio_output_wanted = enabled;
    auto *emuenv = emuenv_ptr();
    if (!emuenv || !globals.audio_allowed)
        return;
    if (enabled)
        emuenv->audio.resume_output();
    else
        emuenv->audio.suspend_output();
}

void set_drawable_size(int width, int height) {
    g().drawable_w = std::max(width, 0);
    g().drawable_h = std::max(height, 0);
}

void set_camera_rotation(int degrees) {
    if (auto *emuenv = emuenv_ptr()) {
        // Front-facing frames turn in the opposite direction from the landscape basis.
        emuenv->camera.back()->rotation.store(degrees, std::memory_order_relaxed);
        emuenv->camera.front()->rotation.store((360 - degrees) % 360, std::memory_order_relaxed);
    }
}

Viewport viewport() {
    Viewport result;
    auto *emuenv = emuenv_ptr();
    if (!emuenv)
        return result;
    const auto &display = emuenv->display;
    if (display.viewport_drawable_w > 0 && display.viewport_drawable_h > 0 && display.viewport_w > 0 && display.viewport_h > 0) {
        result.x = display.viewport_x / display.viewport_drawable_w;
        result.y = display.viewport_y / display.viewport_drawable_h;
        result.w = display.viewport_w / display.viewport_drawable_w;
        result.h = display.viewport_h / display.viewport_drawable_h;
    }
    return result;
}

uint32_t fps() {
    auto *emuenv = emuenv_ptr();
    return emuenv && g().state.load() != SessionState::Stopped ? emuenv->fps : 0;
}

std::string running_title_id() {
    const std::lock_guard lock(g().title_mutex);
    return g().running_title;
}

// MARK: Input

void set_button(int button, bool pressed) {
    auto *emuenv = emuenv_ptr();
    if (!emuenv || button < 0 || button >= ButtonCount)
        return;
    const std::lock_guard lock(g().input_mutex);
    g().buttons[button] = pressed;
    push_input_locked(*emuenv);
}

void set_left_stick(float x, float y) {
    auto *emuenv = emuenv_ptr();
    if (!emuenv)
        return;
    const std::lock_guard lock(g().input_mutex);
    g().axes[0] = std::clamp(x, -1.f, 1.f);
    g().axes[1] = std::clamp(-y, -1.f, 1.f);
    push_input_locked(*emuenv);
}

void set_right_stick(float x, float y) {
    auto *emuenv = emuenv_ptr();
    if (!emuenv)
        return;
    const std::lock_guard lock(g().input_mutex);
    g().axes[2] = std::clamp(x, -1.f, 1.f);
    g().axes[3] = std::clamp(-y, -1.f, 1.f);
    push_input_locked(*emuenv);
}

void touch(TouchPhase phase, uint64_t finger, float x, float y, bool rear) {
    auto *emuenv = emuenv_ptr();
    if (!emuenv)
        return;
    SDL_TouchFingerEvent event{};
    switch (phase) {
    case TouchPhase::Began: event.type = SDL_EVENT_FINGER_DOWN; break;
    case TouchPhase::Moved: event.type = SDL_EVENT_FINGER_MOTION; break;
    case TouchPhase::Ended: event.type = SDL_EVENT_FINGER_UP; break;
    default: event.type = SDL_EVENT_FINGER_CANCELED; break;
    }
    event.timestamp = SDL_GetTicksNS();
    event.touchID = 0x5649544133ull;
    event.fingerID = finger ? finger : 1;
    event.x = std::clamp(x, 0.f, 1.f);
    event.y = std::clamp(y, 0.f, 1.f);
    event.pressure = (phase == TouchPhase::Ended || phase == TouchPhase::Cancelled) ? 0.f : 1.f;

    const std::lock_guard lock(g().touch_mutex);
    if (phase == TouchPhase::Began)
        set_rear_touchscreen(emuenv->touch, rear);
    handle_touch_event(emuenv->touch, event);

    // Overlays (common dialogs) read a mouse in Vita screen coordinates, through the letterboxed viewport
    const auto &display = emuenv->display;
    auto &mouse = emuenv->ctrl.overlay_mouse;
    if (display.viewport_w > 0 && display.viewport_h > 0) {
        mouse.x.store((event.x * display.viewport_drawable_w - display.viewport_x) * 960.f / display.viewport_w, std::memory_order_relaxed);
        mouse.y.store((event.y * display.viewport_drawable_h - display.viewport_y) * 544.f / display.viewport_h, std::memory_order_relaxed);
    } else {
        mouse.x.store(event.x * 960.f, std::memory_order_relaxed);
        mouse.y.store(event.y * 544.f, std::memory_order_relaxed);
    }
    mouse.pressed.store(phase == TouchPhase::Began || phase == TouchPhase::Moved, std::memory_order_relaxed);
}

void set_display_rotation(int degrees) {
    auto *emuenv = emuenv_ptr();
    if (!emuenv)
        return;
    const int normalized = ((degrees % 360) + 360) % 360;
    ::set_display_rotation(emuenv->motion, normalized / 90);
}

// MARK: IME

bool ime_active() {
    auto *emuenv = emuenv_ptr();
    return emuenv && is_any_ime_active(*emuenv);
}

void ime_insert_text(const std::string &utf8) {
    auto *emuenv = emuenv_ptr();
    if (!emuenv || !is_any_ime_active(*emuenv) || utf8.empty())
        return;
    std::string filtered;
    for (const char c : utf8) {
        if (c != '\n' && c != '\r')
            filtered.push_back(c);
    }
    if (filtered.empty())
        return;
    const std::lock_guard lock(emuenv->ime.mutex);
    ime_commit_text(emuenv->ime, string_utils::utf8_to_utf16(filtered));
}

void ime_backspace() {
    auto *emuenv = emuenv_ptr();
    if (!emuenv || !is_any_ime_active(*emuenv))
        return;
    const std::lock_guard lock(emuenv->ime.mutex);
    ::ime_backspace(emuenv->ime);
}

void ime_submit() {
    if (auto *emuenv = emuenv_ptr(); emuenv && is_any_ime_active(*emuenv))
        submit_current_ime(*emuenv);
}

void ime_cancel() {
    if (auto *emuenv = emuenv_ptr(); emuenv && is_any_ime_active(*emuenv))
        dismiss_current_ime(*emuenv);
}

// MARK: Audio and system

void set_volume(float value) {
    g().volume = std::clamp(value, 0.f, 1.f);
    if (auto *emuenv = emuenv_ptr(); emuenv && g().state.load() != SessionState::Stopped)
        apply_volume(*emuenv);
}

float volume() {
    return g().volume.load();
}

void set_muted(bool value) {
    g().muted = value;
    if (auto *emuenv = emuenv_ptr(); emuenv && g().state.load() != SessionState::Stopped)
        apply_volume(*emuenv);
}

bool muted() {
    return g().muted.load();
}

void set_keep_cool(bool enabled) {
    g().keep_cool = enabled;
    thermal::keep_cool() = enabled;
}

bool keep_cool() {
    return g().keep_cool.load();
}

void set_thermal_state(int level, bool low_power) {
    thermal::thermal_level() = std::clamp(level, 0, 3);
    thermal::phone_is_hot() = level >= 2;
    thermal::low_power_mode() = low_power;
}

void memory_warning() {
    gpu_memory::pressure()++;
}

void save_caches() {
    auto *emuenv = emuenv_ptr();
    if (emuenv && emuenv->renderer && g().controller.load())
        emuenv->renderer->save_caches();
}

} // namespace v3k_framework

// Called by SceNpTrophy (modules/SceNpTrophy) on the game's thread when a trophy unlocks
extern "C" void v3k_trophy_unlocked(const char *name, const char *detail, int grade, const std::uint8_t *icon, std::uint32_t icon_size) {
    v3k_framework::TrophyCallback callback;
    {
        const std::lock_guard lock(v3k_framework::g().callback_mutex);
        callback = v3k_framework::g().on_trophy;
    }
    if (!callback)
        return;
    std::vector<uint8_t> png;
    if (icon && icon_size > 0)
        png.assign(icon, icon + icon_size);
    callback(name ? name : "", detail ? detail : "", grade, std::move(png));
}
