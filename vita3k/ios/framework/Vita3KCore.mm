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

// Objective-C face of vita3K.framework. Only framework_bridge.h is included from the core: Vita3K's
// headers clash with Apple's (Ptr), so every call goes through that plain C++ layer.

#import <vita3K/Vita3KCore.h>

#import <QuartzCore/CAMetalLayer.h>

#include "framework_bridge.h"

#include <sys/types.h>
#include <unistd.h>

extern "C" int csops(pid_t pid, unsigned int ops, void *useraddr, size_t usersize);

NSErrorDomain const Vita3KErrorDomain = @"Vita3KErrorDomain";

namespace {

NSString *to_ns(const std::string &text) {
    return [NSString stringWithUTF8String:text.c_str()] ?: @"";
}

std::string to_std(NSString *text) {
    const char *utf8 = text.UTF8String;
    return utf8 ? utf8 : "";
}

NSError *make_error(NSInteger code, const std::string &message) {
    return [NSError errorWithDomain:Vita3KErrorDomain code:code userInfo:@{ NSLocalizedDescriptionKey : to_ns(message) }];
}

} // namespace

// MARK: - Vita3KApp

@interface Vita3KApp ()
- (instancetype)initWithInfo:(const v3k_framework::AppInfo &)info;
@end

@implementation Vita3KApp

- (instancetype)initWithInfo:(const v3k_framework::AppInfo &)info {
    if ((self = [super init])) {
        _titleID = to_ns(info.title_id);
        _title = to_ns(info.title);
        _shortTitle = to_ns(info.short_title);
        _category = to_ns(info.category);
        _version = to_ns(info.version);
        _contentID = to_ns(info.content_id);
        _appPath = to_ns(info.app_path);
        _iconPath = info.icon_path.empty() ? nil : to_ns(info.icon_path);
    }
    return self;
}

- (NSString *)description {
    return [NSString stringWithFormat:@"<Vita3KApp %@ \"%@\" %@>", _titleID, _title, _version];
}

@end

static NSArray<Vita3KApp *> *wrap_apps(const std::vector<v3k_framework::AppInfo> &apps) {
    NSMutableArray<Vita3KApp *> *result = [NSMutableArray arrayWithCapacity:apps.size()];
    for (const auto &info : apps)
        [result addObject:[[Vita3KApp alloc] initWithInfo:info]];
    return result;
}

static NSData *data_or_nil(const std::vector<uint8_t> &bytes) {
    if (bytes.empty())
        return nil;
    return [NSData dataWithBytes:bytes.data() length:bytes.size()];
}

static Vita3KTrophyGrade trophy_grade(int grade) {
    switch (grade) {
    case static_cast<int>(Vita3KTrophyGradePlatinum):
        return Vita3KTrophyGradePlatinum;
    case static_cast<int>(Vita3KTrophyGradeGold):
        return Vita3KTrophyGradeGold;
    case static_cast<int>(Vita3KTrophyGradeSilver):
        return Vita3KTrophyGradeSilver;
    case static_cast<int>(Vita3KTrophyGradeBronze):
        return Vita3KTrophyGradeBronze;
    default:
        return Vita3KTrophyGradeUnknown;
    }
}

// MARK: - Vita3KTrophy

@interface Vita3KTrophy ()
- (instancetype)initWithInfo:(const v3k_framework::TrophyInfo &)info;
@end

@implementation Vita3KTrophy

- (instancetype)initWithInfo:(const v3k_framework::TrophyInfo &)info {
    if ((self = [super init])) {
        _trophyID = info.id;
        _name = to_ns(info.name);
        _detail = to_ns(info.detail);
        _grade = trophy_grade(info.grade);
        _unlocked = info.unlocked;
        _icon = data_or_nil(info.icon);
    }
    return self;
}

@end

// MARK: - Vita3KTrophyCollection

@interface Vita3KTrophyCollection ()
- (instancetype)initWithInfo:(const v3k_framework::TrophyCollectionInfo &)info;
@end

@implementation Vita3KTrophyCollection

- (instancetype)initWithInfo:(const v3k_framework::TrophyCollectionInfo &)info {
    if ((self = [super init])) {
        _communicationID = to_ns(info.communication_id);
        _titleID = to_ns(info.title_id);
        _title = to_ns(info.title);
        _totalCount = info.total;
        _unlockedCount = info.unlocked;
        _platinumUnlockedCount = info.platinum_unlocked;
        _goldUnlockedCount = info.gold_unlocked;
        _silverUnlockedCount = info.silver_unlocked;
        _bronzeUnlockedCount = info.bronze_unlocked;
        NSMutableArray<Vita3KTrophy *> *trophies = [NSMutableArray arrayWithCapacity:info.trophies.size()];
        for (const auto &trophy : info.trophies)
            [trophies addObject:[[Vita3KTrophy alloc] initWithInfo:trophy]];
        _trophies = trophies;
    }
    return self;
}

@end

// MARK: - Vita3KMetalView

@implementation Vita3KMetalView

+ (Class)layerClass {
    return CAMetalLayer.class;
}

- (instancetype)initWithFrame:(CGRect)frame {
    if ((self = [super initWithFrame:frame]))
        [self commonInit];
    return self;
}

- (instancetype)initWithCoder:(NSCoder *)coder {
    if ((self = [super initWithCoder:coder]))
        [self commonInit];
    return self;
}

- (void)commonInit {
    self.opaque = YES;
    self.backgroundColor = UIColor.blackColor;
#if !TARGET_OS_TV
    // tvOS UIView has no multi-touch; the Siri Remote and controllers do not use this flag.
    self.multipleTouchEnabled = YES;
#endif
    CAMetalLayer *layer = (CAMetalLayer *)self.layer;
    layer.opaque = YES;
    layer.contentsScale = UIScreen.mainScreen.nativeScale;
}

- (void)didMoveToWindow {
    [super didMoveToWindow];
    if (self.window)
        self.layer.contentsScale = self.window.screen.nativeScale;
    [self setNeedsLayout];
}

- (void)layoutSubviews {
    [super layoutSubviews];
    [self reportDrawableSize];
}

- (void)reportDrawableSize {
#if !TARGET_OS_TV
    // Read the game window's orientation on the main thread, including after rotation.
    UIWindowScene *scene = self.window.windowScene;
    UIInterfaceOrientation orientation;
    if (@available(iOS 16.0, *))
        orientation = scene.effectiveGeometry.interfaceOrientation;
    else
        orientation = scene.interfaceOrientation;
    switch (orientation) {
    case UIInterfaceOrientationPortrait: v3k_framework::set_camera_rotation(90); break;
    case UIInterfaceOrientationPortraitUpsideDown: v3k_framework::set_camera_rotation(270); break;
    case UIInterfaceOrientationLandscapeLeft: v3k_framework::set_camera_rotation(180); break;
    case UIInterfaceOrientationLandscapeRight: v3k_framework::set_camera_rotation(0); break;
    default: break;
    }
#endif
    const CGFloat scale = self.layer.contentsScale;
    const int width = static_cast<int>(self.bounds.size.width * scale);
    const int height = static_cast<int>(self.bounds.size.height * scale);
    if (width > 0 && height > 0)
        v3k_framework::set_drawable_size(width, height);
}

@end

// MARK: - Vita3KCore

@implementation Vita3KCore {
    // Strong while a game runs: the core renders into its layer from its own thread
    Vita3KMetalView *_view;
    BOOL _userPaused;
    dispatch_queue_t _audioQueue;
}

+ (Vita3KCore *)sharedInstance {
    static Vita3KCore *instance;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        instance = [[Vita3KCore alloc] init];
    });
    return instance;
}

- (instancetype)init {
    if ((self = [super init])) {
        NSString *documents = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
        _dataDirectory = [documents stringByAppendingPathComponent:@"Vita3K"];
        _audioQueue = dispatch_queue_create("com.aoshuang.vita3k.audio", DISPATCH_QUEUE_SERIAL);
        [self installCallbacks];
        [self observeSystem];
    }
    return self;
}

- (void)installCallbacks {
    __weak Vita3KCore *weakSelf = self;
    v3k_framework::set_callbacks(
        [weakSelf](v3k_framework::SessionState state) {
            dispatch_async(dispatch_get_main_queue(), ^{
                Vita3KCore *core = weakSelf;
                if (!core)
                    return;
                if (state == v3k_framework::SessionState::Stopped)
                    core->_view = nil;
                if (core.stateHandler)
                    core.stateHandler(static_cast<Vita3KState>(state));
            });
        },
        [weakSelf](const std::string &message) {
            NSString *text = to_ns(message);
            dispatch_async(dispatch_get_main_queue(), ^{
                Vita3KCore *core = weakSelf;
                if (core.errorHandler)
                    core.errorHandler(text);
            });
        },
        [weakSelf](bool active) {
            dispatch_async(dispatch_get_main_queue(), ^{
                Vita3KCore *core = weakSelf;
                if (core.imeHandler)
                    core.imeHandler(active);
            });
        },
        [weakSelf](const std::string &name, const std::string &detail, int grade, std::vector<uint8_t> icon) {
            NSString *title = to_ns(name);
            NSString *text = to_ns(detail);
            NSData *png = icon.empty() ? nil : [NSData dataWithBytes:icon.data() length:icon.size()];
            const Vita3KTrophyGrade trophyGrade = (grade >= 1 && grade <= 4) ? static_cast<Vita3KTrophyGrade>(grade) : Vita3KTrophyGradeUnknown;
            dispatch_async(dispatch_get_main_queue(), ^{
                Vita3KCore *core = weakSelf;
                if (core.trophyHandler)
                    core.trophyHandler(title, text, trophyGrade, png);
            });
        });
}

- (void)observeSystem {
    NSNotificationCenter *center = NSNotificationCenter.defaultCenter;
    [center addObserver:self selector:@selector(updateThermalState) name:NSProcessInfoThermalStateDidChangeNotification object:nil];
    [center addObserver:self selector:@selector(updateThermalState) name:NSProcessInfoPowerStateDidChangeNotification object:nil];
    [center addObserver:self selector:@selector(applicationWillResignActive) name:UIApplicationWillResignActiveNotification object:nil];
    [center addObserver:self selector:@selector(applicationDidBecomeActive) name:UIApplicationDidBecomeActiveNotification object:nil];
    [center addObserver:self selector:@selector(memoryWarning) name:UIApplicationDidReceiveMemoryWarningNotification object:nil];
    [self updateThermalState];
}

- (void)updateThermalState {
    NSProcessInfo *info = NSProcessInfo.processInfo;
    v3k_framework::set_thermal_state(static_cast<int>(info.thermalState), info.lowPowerModeEnabled);
}

// iOS refuses GPU work in the background: the game pauses before the app leaves the screen
- (void)applicationWillResignActive {
    [self setAppActive:NO];
}

- (void)applicationDidBecomeActive {
    [self setAppActive:YES];
}

- (void)setAppActive:(BOOL)active {
    v3k_framework::set_app_active(active);
    // Opening or closing the audio device waits on iOS's audio system (seconds while the app changes
    // state): never on the main thread, which iOS watches during the move to the background
    dispatch_async(_audioQueue, ^{
        v3k_framework::set_audio_output_enabled(active);
    });
}

- (void)memoryWarning {
    v3k_framework::memory_warning();
}

// MARK: Setup

- (void)setDataDirectory:(NSString *)dataDirectory {
    if (v3k_framework::is_initialized())
        return;
    _dataDirectory = [dataDirectory copy];
}

- (NSString *)resourcesDirectory {
    NSBundle *bundle = [NSBundle bundleForClass:Vita3KCore.class];
    return [bundle.bundlePath stringByAppendingPathComponent:@"Vita3KResources"];
}

- (BOOL)setupWithError:(NSError **)error {
    if (v3k_framework::is_initialized())
        return YES;
    std::string message;
    if (!v3k_framework::initialize(to_std(_dataDirectory), to_std([self resourcesDirectory]), message)) {
        if (error)
            *error = make_error(1, message);
        return NO;
    }
    return YES;
}

- (BOOL)ensureSetUp {
    return [self setupWithError:nil];
}

- (BOOL)isSetUp {
    return v3k_framework::is_initialized();
}

- (NSString *)logPath {
    if (!v3k_framework::is_initialized())
        return nil;
    return to_ns(v3k_framework::log_path());
}

- (BOOL)enableLog {
    return v3k_framework::logging_enabled();
}

- (void)setEnableLog:(BOOL)enableLog {
    v3k_framework::set_logging_enabled(enableLog);
}

- (NSString *)vitaFileSystemPath {
    if (!v3k_framework::is_initialized())
        return nil;
    return to_ns(v3k_framework::vita_fs_path());
}

// MARK: CPU

- (Vita3KCPUBackend)cpuBackend {
    return v3k_framework::backend() == v3k_framework::Backend::Interpreter ? Vita3KCPUBackendInterpreter : Vita3KCPUBackendJIT;
}

- (void)setCpuBackend:(Vita3KCPUBackend)cpuBackend {
    v3k_framework::set_backend(cpuBackend == Vita3KCPUBackendJIT ? v3k_framework::Backend::Dynarmic : v3k_framework::Backend::Interpreter);
}

- (BOOL)interpreterAvailable {
    return v3k_framework::interpreter_available();
}

- (BOOL)jitAvailable {
    constexpr unsigned int CS_OPS_STATUS = 0;
    constexpr uint32_t CS_DEBUGGED = 0x10000000;
    uint32_t flags = 0;
    if (csops(getpid(), CS_OPS_STATUS, &flags, sizeof(flags)) != 0)
        return NO;
    return (flags & CS_DEBUGGED) != 0;
}

- (BOOL)prepareJIT {
    if (!self.jitAvailable)
        return NO;
    return v3k_framework::prepare_jit();
}

- (BOOL)fastCPU {
    return v3k_framework::fast_cpu();
}

- (void)setFastCPU:(BOOL)fastCPU {
    v3k_framework::set_fast_cpu(fastCPU);
}

- (BOOL)accurateCPU {
    return v3k_framework::accurate_cpu();
}

- (void)setAccurateCPU:(BOOL)accurateCPU {
    v3k_framework::set_accurate_cpu(accurateCPU);
}

// MARK: Settings

- (BOOL)setSettingValue:(NSString *)value forKey:(NSString *)key {
    if (![self ensureSetUp])
        return NO;
    return v3k_framework::set_setting(to_std(key), to_std(value));
}

- (BOOL)setSettingValues:(NSDictionary<NSString *, NSString *> *)values {
    if (![self ensureSetUp])
        return NO;
    std::map<std::string, std::string> settings;
    for (NSString *key in values)
        settings[to_std(key)] = to_std(values[key]);
    return v3k_framework::set_settings(settings);
}

- (NSString *)settingValueForKey:(NSString *)key {
    if (![self ensureSetUp])
        return nil;
    std::string value;
    if (!v3k_framework::get_setting(to_std(key), value))
        return nil;
    return to_ns(value);
}

- (NSArray<NSString *> *)settingKeys {
    NSMutableArray<NSString *> *keys = [NSMutableArray array];
    for (const auto &key : v3k_framework::setting_keys())
        [keys addObject:to_ns(key)];
    return keys;
}

// MARK: Content

- (BOOL)firmwareInstalled {
    if (![self ensureSetUp])
        return NO;
    return v3k_framework::firmware_info().main_firmware;
}

- (BOOL)fontPackageInstalled {
    if (![self ensureSetUp])
        return NO;
    return v3k_framework::firmware_info().font_package;
}

- (BOOL)packageHasLicenseAtPath:(NSString *)path {
    if (![self ensureSetUp])
        return NO;
    return v3k_framework::package_has_license(to_std(path));
}

- (BOOL)installLicenseAtPath:(NSString *)path error:(NSError **)error {
    if (![self setupWithError:error])
        return NO;
    std::string message;
    if (!v3k_framework::install_license_file(to_std(path), message)) {
        if (error)
            *error = make_error(3, message);
        return NO;
    }
    return YES;
}

- (NSArray<Vita3KApp *> *)installFileAtPath:(NSString *)path
                                       zRIF:(NSString *)zRIF
                                   progress:(void (^)(float))progress
                                      error:(NSError **)error {
    if (![self setupWithError:error])
        return nil;
    void (^handler)(float) = [progress copy];
    v3k_framework::ProgressCallback callback;
    if (handler)
        callback = [handler](float value) { handler(value); };
    std::vector<v3k_framework::AppInfo> installed;
    std::string message;
    if (!v3k_framework::install_file(to_std(path), zRIF ? to_std(zRIF) : std::string(), callback, installed, message)) {
        if (error)
            *error = make_error(2, message);
        return nil;
    }
    return wrap_apps(installed);
}

- (NSArray<Vita3KApp *> *)installedApps {
    if (![self ensureSetUp])
        return @[];
    return wrap_apps(v3k_framework::installed_apps());
}

- (void)refreshInstalledApps {
    if ([self ensureSetUp])
        v3k_framework::refresh_apps();
}

- (BOOL)deleteAppWithTitleID:(NSString *)titleID {
    if (![self ensureSetUp])
        return NO;
    return v3k_framework::delete_app(to_std(titleID));
}

- (NSArray<Vita3KTrophyCollection *> *)trophyCollectionsForTitleID:(NSString *)titleID {
    if (![self ensureSetUp])
        return @[];
    const auto collections = v3k_framework::trophy_collections(to_std(titleID));
    NSMutableArray<Vita3KTrophyCollection *> *result = [NSMutableArray arrayWithCapacity:collections.size()];
    for (const auto &info : collections)
        [result addObject:[[Vita3KTrophyCollection alloc] initWithInfo:info]];
    return result;
}

// MARK: State

- (Vita3KState)state {
    return static_cast<Vita3KState>(v3k_framework::state());
}

- (BOOL)isRunning {
    const Vita3KState state = self.state;
    return state == Vita3KStateRunning || state == Vita3KStatePaused || state == Vita3KStateStarting;
}

- (BOOL)isPaused {
    return self.state == Vita3KStatePaused;
}

- (NSString *)runningTitleID {
    const std::string title = v3k_framework::running_title_id();
    return title.empty() ? nil : to_ns(title);
}

- (NSUInteger)fps {
    return v3k_framework::fps();
}

- (CGRect)gameViewport {
    const auto viewport = v3k_framework::viewport();
    return CGRectMake(viewport.x, viewport.y, viewport.w, viewport.h);
}

// MARK: Lifecycle

- (BOOL)startWithTitleID:(NSString *)titleID view:(Vita3KMetalView *)view error:(NSError **)error {
    if (![self setupWithError:error])
        return NO;
    if (!view) {
        if (error)
            *error = make_error(3, "No view to render into");
        return NO;
    }
    [view layoutIfNeeded];
    [view reportDrawableSize];
    _view = view;
    _userPaused = NO;
    v3k_framework::set_user_paused(false);
    v3k_framework::set_app_active(UIApplication.sharedApplication.applicationState == UIApplicationStateActive);
    std::string message;
    if (!v3k_framework::start(to_std(titleID), (__bridge void *)view.layer, message)) {
        _view = nil;
        if (error)
            *error = make_error(4, message);
        return NO;
    }
    return YES;
}

- (void)stop {
    v3k_framework::stop();
    _view = nil;
    _userPaused = NO;
}

- (void)pause {
    _userPaused = YES;
    v3k_framework::set_user_paused(true);
}

- (void)resume {
    _userPaused = NO;
    v3k_framework::set_user_paused(false);
}

// MARK: Input

- (void)setButton:(Vita3KButton)button pressed:(BOOL)pressed {
    v3k_framework::set_button(static_cast<int>(button), pressed);
}

- (void)setLeftStickX:(float)x y:(float)y {
    v3k_framework::set_left_stick(x, y);
}

- (void)setRightStickX:(float)x y:(float)y {
    v3k_framework::set_right_stick(x, y);
}

- (void)touchWithPhase:(Vita3KTouchPhase)phase identifier:(NSUInteger)identifier point:(CGPoint)point inView:(UIView *)view rear:(BOOL)rear {
    const CGSize size = view.bounds.size;
    if (size.width <= 0 || size.height <= 0)
        return;
    [self touchWithPhase:phase identifier:identifier normalizedX:point.x / size.width y:point.y / size.height rear:rear];
}

- (void)touchWithPhase:(Vita3KTouchPhase)phase identifier:(NSUInteger)identifier normalizedX:(float)x y:(float)y rear:(BOOL)rear {
    v3k_framework::touch(static_cast<v3k_framework::TouchPhase>(phase), identifier, x, y, rear);
}

- (void)setDisplayRotation:(NSInteger)degrees {
    v3k_framework::set_display_rotation(static_cast<int>(degrees));
}

// MARK: Text input

- (BOOL)isIMEActive {
    return v3k_framework::ime_active();
}

- (void)imeInsertText:(NSString *)text {
    v3k_framework::ime_insert_text(to_std(text));
}

- (void)imeDeleteBackward {
    v3k_framework::ime_backspace();
}

- (void)imeSubmit {
    v3k_framework::ime_submit();
}

- (void)imeCancel {
    v3k_framework::ime_cancel();
}

// MARK: Audio / system

- (BOOL)isMuted {
    return v3k_framework::muted();
}

- (void)setMuted:(BOOL)muted {
    v3k_framework::set_muted(muted);
}

- (float)volume {
    return v3k_framework::volume();
}

- (void)setVolume:(float)volume {
    v3k_framework::set_volume(volume);
}

- (BOOL)keepCool {
    return v3k_framework::keep_cool();
}

- (void)setKeepCool:(BOOL)keepCool {
    v3k_framework::set_keep_cool(keepCool);
}

- (void)saveCaches {
    v3k_framework::save_caches();
}

@end
