#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>
#include <sys/sysctl.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <signal.h>

static pid_t g_child_engine_pid = 0;

static void CleanupChildOnSignal(int sig) {
    if (g_child_engine_pid > 0) {
        kill(g_child_engine_pid, SIGTERM);
    }
    _exit(128 + sig);
}

static BOOL IsLocalPortFree(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return NO;
    int yes = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int rc = bind(fd, (struct sockaddr*)&addr, sizeof(addr));
    close(fd);
    return (rc == 0);
}

static int PickAvailablePort(int preferred) {
    if (IsLocalPortFree(preferred)) return preferred;
    for (int p = preferred + 2; p < preferred + 40; p += 2) {
        if (IsLocalPortFree(p)) return p;
    }
    return preferred;
}

static NSString* DetectAppleChipName(void) {
    char buf[256] = {0};
    size_t sz = sizeof(buf) - 1;
    if (sysctlbyname("machdep.cpu.brand_string", buf, &sz, NULL, 0) == 0 && buf[0] != '\0') {
        return [NSString stringWithUTF8String:buf];
    }
    return @"Apple Silicon";
}

static int DetectUnifiedMemoryGB(void) {
    uint64_t mem = 0;
    size_t sz = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &sz, NULL, 0) == 0 && mem > 0) {
        return (int)((mem + (512ULL * 1024 * 1024)) / (1024ULL * 1024 * 1024));
    }
    return 16;
}

@interface MoecherAppDelegate : NSObject <NSApplicationDelegate, NSWindowDelegate, WKUIDelegate, WKNavigationDelegate, WKScriptMessageHandler>
@property (nonatomic, strong) NSWindow* window;
@property (nonatomic, strong) WKWebView* webView;
@property (nonatomic, strong) NSStatusItem* statusItem;
@property (nonatomic, strong) NSMenuItem* statusLineItem;
@property (nonatomic, strong) NSMenuItem* securityLineItem;
@property (nonatomic, strong) NSMenu* quickSwitchMenu;

@property (nonatomic, strong) NSTask* engineTask;
@property (nonatomic, strong) NSPipe* enginePipe;
@property (nonatomic, strong) NSTask* downloadTask;
@property (nonatomic, strong) NSPipe* downloadPipe;
@property (nonatomic, strong) NSTimer* healthPollTimer;

@property (nonatomic, copy) NSString* appSupportDir;
@property (nonatomic, copy) NSString* modelsDir;
@property (nonatomic, copy) NSString* defaultWorkspaceDir;
@property (nonatomic, copy) NSString* workspaceDir;
@property (nonatomic, copy) NSString* logsDir;
@property (nonatomic, copy) NSString* logFilePath;
@property (nonatomic, copy) NSString* stateFilePath;

@property (nonatomic, copy) NSString* activeManifestPath;
@property (nonatomic, copy) NSString* activeModelName;
@property (nonatomic, assign) int activePort;
@property (nonatomic, assign) BOOL engineReady;
@property (nonatomic, assign) BOOL showingHub;
@property (nonatomic, assign) BOOL autoLaunchLast;
@property (nonatomic, assign) BOOL isQuitting;

// Agentic & Tooling Runtime Security Flags
@property (nonatomic, assign) BOOL agenticMode;       // --mode agentic vs --mode chat
@property (nonatomic, assign) BOOL enableTools;       // --tools vs --no-tools
@property (nonatomic, assign) BOOL allowFileWrite;    // --allow-file-write (inside workspaceDir)
@property (nonatomic, assign) BOOL allowHostExec;     // --allow-host-exec (DANGEROUS: resets OFF on cold launch)
@property (nonatomic, assign) BOOL headlessBrowsing;  // --headless-browsing (DANGEROUS: resets OFF on cold launch)
@property (nonatomic, copy) NSString* launchedConfigSignature;

@property (nonatomic, strong) NSMutableArray<NSString*>* extraModelDirs;
@property (nonatomic, strong) NSArray<NSDictionary*>* discoveredModels;
@end

@implementation MoecherAppDelegate

- (void)applicationDidFinishLaunching:(NSNotification*)notification {
    (void)notification;
    signal(SIGTERM, CleanupChildOnSignal);
    signal(SIGINT, CleanupChildOnSignal);

    [self initDirectoriesAndState];
    [self setupMainMenu];
    [self setupStatusItem];
    [self setupMainWindow];
    [self rescanModels];
    [self updateMenuBarSecurityIndicators];

    if (self.autoLaunchLast && self.activeManifestPath.length > 0 &&
        [[NSFileManager defaultManager] fileExistsAtPath:self.activeManifestPath]) {
        NSString* name = [self displayNameForManifest:self.activeManifestPath];
        [self showHubInWebView];
        [self startEngineWithManifest:self.activeManifestPath displayName:name];
    } else {
        [self showHubInWebView];
    }

    [NSApp activateIgnoringOtherApps:YES];
}

- (BOOL)applicationShouldHandleReopen:(NSApplication*)sender hasVisibleWindows:(BOOL)flag {
    (void)sender;
    if (!flag) {
        [self.window makeKeyAndOrderFront:nil];
    }
    [NSApp activateIgnoringOtherApps:YES];
    return YES;
}

- (BOOL)windowShouldClose:(NSWindow*)sender {
    // Keep menu-bar status item & local OpenAI server alive when closing window (Cmd+W / red button)
    [sender orderOut:nil];
    return NO;
}

- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication*)sender {
    (void)sender;
    self.isQuitting = YES;
    [self stopDownloadTask];
    [self stopEngineTask];
    return NSTerminateNow;
}

- (void)initDirectoriesAndState {
    NSArray<NSString*>* paths = NSSearchPathForDirectoriesInDomains(NSApplicationSupportDirectory, NSUserDomainMask, YES);
    NSString* base = paths.firstObject ?: [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Application Support"];
    self.appSupportDir       = [base stringByAppendingPathComponent:@"MinnieTheMoEcher"];
    self.modelsDir           = [self.appSupportDir stringByAppendingPathComponent:@"models"];
    self.defaultWorkspaceDir = [self.appSupportDir stringByAppendingPathComponent:@"workspace"];
    self.workspaceDir        = self.defaultWorkspaceDir;
    self.logsDir             = [self.appSupportDir stringByAppendingPathComponent:@"logs"];
    self.logFilePath         = [self.logsDir stringByAppendingPathComponent:@"moecher.log"];
    self.stateFilePath       = [self.appSupportDir stringByAppendingPathComponent:@"launcher_state.json"];

    NSFileManager* fm = [NSFileManager defaultManager];
    for (NSString* dir in @[self.appSupportDir, self.modelsDir, self.defaultWorkspaceDir, self.logsDir]) {
        [fm createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
    }

    self.activePort = 8001;
    self.autoLaunchLast = NO;
    self.agenticMode = NO;
    self.enableTools = NO;
    self.allowFileWrite = NO;
    // Security invariant: high-risk host OS command execution ALWAYS starts OFF on cold app launch
    self.allowHostExec = NO;
    self.headlessBrowsing = NO;
    self.launchedConfigSignature = @"";
    self.extraModelDirs = [NSMutableArray array];

    NSData* data = [NSData dataWithContentsOfFile:self.stateFilePath];
    if (data) {
        NSDictionary* st = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if ([st isKindOfClass:[NSDictionary class]]) {
            if ([st[@"lastManifest"] isKindOfClass:[NSString class]]) {
                self.activeManifestPath = st[@"lastManifest"];
            }
            if ([st[@"autoLaunch"] respondsToSelector:@selector(boolValue)]) {
                self.autoLaunchLast = [st[@"autoLaunch"] boolValue];
            }
            if ([st[@"port"] respondsToSelector:@selector(intValue)]) {
                int p = [st[@"port"] intValue];
                if (p >= 1024 && p < 65535) self.activePort = p;
            }
            if ([st[@"workspaceDir"] isKindOfClass:[NSString class]] && [st[@"workspaceDir"] length] > 0) {
                BOOL isDir = NO;
                if ([fm fileExistsAtPath:st[@"workspaceDir"] isDirectory:&isDir] && isDir) {
                    self.workspaceDir = st[@"workspaceDir"];
                }
            }
            if ([st[@"agenticMode"] respondsToSelector:@selector(boolValue)]) {
                self.agenticMode = [st[@"agenticMode"] boolValue];
            }
            if ([st[@"enableTools"] respondsToSelector:@selector(boolValue)]) {
                self.enableTools = [st[@"enableTools"] boolValue];
            }
            if ([st[@"allowFileWrite"] respondsToSelector:@selector(boolValue)]) {
                self.allowFileWrite = [st[@"allowFileWrite"] boolValue];
            }
            if (self.agenticMode || self.allowFileWrite) {
                self.enableTools = YES;
            }
            if ([st[@"extraModelDirs"] isKindOfClass:[NSArray class]]) {
                for (id item in st[@"extraModelDirs"]) {
                    if ([item isKindOfClass:[NSString class]] && [item length] > 0) {
                        [self.extraModelDirs addObject:item];
                    }
                }
            }
        }
    }
}

- (void)saveState {
    // Note: allowHostExec & headlessBrowsing are intentionally NOT persisted across app restarts
    // so dangerous host shell execution always requires an explicit opt-in confirmation per session.
    NSDictionary* st = @{
        @"lastManifest": self.activeManifestPath ?: @"",
        @"autoLaunch": @(self.autoLaunchLast),
        @"port": @(self.activePort),
        @"workspaceDir": self.workspaceDir ?: self.defaultWorkspaceDir,
        @"agenticMode": @(self.agenticMode),
        @"enableTools": @(self.enableTools),
        @"allowFileWrite": @(self.allowFileWrite),
        @"extraModelDirs": self.extraModelDirs ?: @[]
    };
    NSData* d = [NSJSONSerialization dataWithJSONObject:st options:NSJSONWritingPrettyPrinted error:nil];
    if (d) [d writeToFile:self.stateFilePath atomically:YES];
}

- (NSString*)currentConfigSignature {
    return [NSString stringWithFormat:@"%d|%d|%d|%d|%d|%@",
            (int)self.agenticMode,
            (int)self.enableTools,
            (int)self.allowFileWrite,
            (int)self.allowHostExec,
            (int)self.headlessBrowsing,
            self.workspaceDir ?: @""];
}

- (NSString*)securitySummaryLabel {
    if (self.allowHostExec || self.headlessBrowsing) {
        return @"⚠️ UNSAFE HOST EXEC ENABLED (Shell / Local MCP)";
    }
    if (self.allowFileWrite) {
        return [NSString stringWithFormat:@"🔧 %@ + Workspace File Write", self.agenticMode ? @"Agentic" : @"Tools"];
    }
    if (self.enableTools || self.agenticMode) {
        return [NSString stringWithFormat:@"🔍 %@ (Read-Only Workspace & Web Tools)", self.agenticMode ? @"Agentic" : @"Chat + Tools"];
    }
    return @"🛡️ Safe Mode (Pure Chat — Tools & Host Exec Disabled)";
}

- (void)updateMenuBarSecurityIndicators {
    if (!self.statusItem) return;
    if (self.engineReady || (self.engineTask && self.engineTask.isRunning)) {
        if (self.allowHostExec || self.headlessBrowsing) {
            self.statusItem.button.title = @"⚡ Moecher [EXEC]";
        } else if (self.allowFileWrite) {
            self.statusItem.button.title = @"⚡ Moecher [WRITE]";
        } else if (self.enableTools || self.agenticMode) {
            self.statusItem.button.title = @"⚡ Moecher [TOOLS]";
        } else {
            self.statusItem.button.title = @"⚡ Moecher";
        }
    } else {
        self.statusItem.button.title = @"⚡ Moecher";
    }
    if (self.securityLineItem) {
        self.securityLineItem.title = [self securitySummaryLabel];
    }
}

- (NSString*)resolveBinPath:(NSString*)relOrAbs baseDir:(NSString*)baseDir {
    if (relOrAbs.length == 0) return nil;
    NSFileManager* fm = [NSFileManager defaultManager];
    BOOL isDir = NO;
    if ([relOrAbs hasPrefix:@"/"] && [fm fileExistsAtPath:relOrAbs isDirectory:&isDir] && !isDir) {
        return relOrAbs;
    }
    NSString* full = [baseDir stringByAppendingPathComponent:relOrAbs];
    if ([fm fileExistsAtPath:full isDirectory:&isDir] && !isDir) return full;
    NSString* up2 = [[baseDir stringByAppendingPathComponent:@"../.."] stringByAppendingPathComponent:relOrAbs];
    if ([fm fileExistsAtPath:up2 isDirectory:&isDir] && !isDir) return [up2 stringByStandardizingPath];
    return nil;
}

- (NSDictionary*)inspectManifestAtPath:(NSString*)manifestPath {
    NSString* fname = [manifestPath lastPathComponent];
    if (![fname hasPrefix:@"moecher_manifest"] || ![fname hasSuffix:@".json"]) return nil;
    NSData* data = [NSData dataWithContentsOfFile:manifestPath];
    if (!data) return nil;
    NSDictionary* j = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    if (![j isKindOfClass:[NSDictionary class]] || ![j[@"model_config"] isKindOfClass:[NSDictionary class]]) {
        return nil;
    }
    NSDictionary* mc = j[@"model_config"];
    NSString* baseDir = [manifestPath stringByDeletingLastPathComponent];
    NSFileManager* fm = [NSFileManager defaultManager];

    uint64_t totalBytes = 0;
    NSString* denseResolved = [self resolveBinPath:j[@"dense_bin"] baseDir:baseDir];
    if (denseResolved) {
        totalBytes += [[fm attributesOfItemAtPath:denseResolved error:nil] fileSize];
    } else if ([j[@"gguf_shard1"] isKindOfClass:[NSString class]]) {
        NSString* s1 = [self resolveBinPath:j[@"gguf_shard1"] baseDir:baseDir];
        if (!s1) return nil;
        totalBytes += [[fm attributesOfItemAtPath:s1 error:nil] fileSize];
        NSString* s2 = [self resolveBinPath:j[@"gguf_shard2"] baseDir:baseDir];
        if (s2) totalBytes += [[fm attributesOfItemAtPath:s2 error:nil] fileSize];
    } else {
        return nil;
    }

    int nRouted = [mc[@"n_routed_experts"] respondsToSelector:@selector(intValue)] ? [mc[@"n_routed_experts"] intValue] : 0;
    NSString* edtype = [mc[@"expert_dtype"] isKindOfClass:[NSString class]] ? mc[@"expert_dtype"] : @"";
    if (nRouted > 0 && ![edtype isEqualToString:@"mixed_nvfp4_iq2"]) {
        NSString* expBin = [j[@"expert_bin"] isKindOfClass:[NSString class]] ? j[@"expert_bin"] : @"";
        if (expBin.length > 0) {
            NSString* expResolved = [self resolveBinPath:expBin baseDir:baseDir];
            if (!expResolved) return nil;
            totalBytes += [[fm attributesOfItemAtPath:expResolved error:nil] fileSize];
        }
    }
    for (NSString* optKey in @[@"ple_bin", @"vision_bin", @"mmproj_gguf"]) {
        if ([j[optKey] isKindOfClass:[NSString class]]) {
            NSString* p = [self resolveBinPath:j[optKey] baseDir:baseDir];
            if (p) totalBytes += [[fm attributesOfItemAtPath:p error:nil] fileSize];
        }
    }

    NSString* name = [mc[@"model_name"] isKindOfClass:[NSString class]] ? mc[@"model_name"] : @"";
    if (name.length == 0 && [mc[@"model_id"] isKindOfClass:[NSString class]]) name = mc[@"model_id"];
    if (name.length == 0) name = [baseDir lastPathComponent];

    NSString* stem = [fname stringByDeletingPathExtension];
    if ([stem hasPrefix:@"moecher_manifest_"] && stem.length > 17) {
        NSString* variant = [stem substringFromIndex:17];
        if ([name rangeOfString:variant].location == NSNotFound) {
            name = [NSString stringWithFormat:@"%@ [%@]", name, variant];
        }
    }
    NSString* arch = [mc[@"architecture"] isKindOfClass:[NSString class]] ? mc[@"architecture"] : @"moe";
    BOOL hasVision = [mc[@"has_vision"] boolValue] || (j[@"visual_config"] != nil) || (j[@"vision_bin"] != nil) || (j[@"mmproj_gguf"] != nil);
    double gb = (double)totalBytes / (1024.0 * 1024.0 * 1024.0);

    return @{
        @"manifest": [manifestPath stringByStandardizingPath],
        @"name": name,
        @"architecture": arch,
        @"dtype": edtype.length > 0 ? edtype : (nRouted > 0 ? @"iq2" : @"dense"),
        @"sizeGB": @(round(gb * 10.0) / 10.0),
        @"vision": @(hasVision)
    };
}

- (void)rescanModels {
    NSMutableArray<NSString*>* roots = [NSMutableArray array];
    NSFileManager* fm = [NSFileManager defaultManager];
    NSString* home = NSHomeDirectory();
    NSArray<NSString*>* candidates = @[
        self.modelsDir,
        [home stringByAppendingPathComponent:@"Moecher/models"],
        [home stringByAppendingPathComponent:@"Models"],
        [home stringByAppendingPathComponent:@"Developer/MinnieTheMoEcher/models"]
    ];
    for (NSString* c in candidates) {
        BOOL isDir = NO;
        if ([fm fileExistsAtPath:c isDirectory:&isDir] && isDir) [roots addObject:c];
    }
    for (NSString* extra in self.extraModelDirs) {
        BOOL isDir = NO;
        if ([fm fileExistsAtPath:extra isDirectory:&isDir] && isDir) [roots addObject:extra];
    }

    NSMutableSet<NSString*>* seen = [NSMutableSet set];
    NSMutableArray<NSDictionary*>* found = [NSMutableArray array];

    void (^tryManifest)(NSString*) = ^(NSString* path) {
        NSString* canon = [[path stringByResolvingSymlinksInPath] stringByStandardizingPath];
        if ([seen containsObject:canon]) return;
        NSDictionary* info = [self inspectManifestAtPath:canon];
        if (info) {
            [seen addObject:canon];
            [found addObject:info];
        }
    };

    for (NSString* root in roots) {
        tryManifest([root stringByAppendingPathComponent:@"moecher_manifest.json"]);
        NSArray<NSString*>* lvl1 = [fm contentsOfDirectoryAtPath:root error:nil];
        for (NSString* e1 in lvl1) {
            if ([e1 hasPrefix:@"."]) continue;
            NSString* p1 = [root stringByAppendingPathComponent:e1];
            BOOL d1 = NO;
            if ([fm fileExistsAtPath:p1 isDirectory:&d1]) {
                if (!d1) {
                    tryManifest(p1);
                } else {
                    NSArray<NSString*>* lvl2 = [fm contentsOfDirectoryAtPath:p1 error:nil];
                    for (NSString* e2 in lvl2) {
                        if ([e2 hasPrefix:@"."]) continue;
                        NSString* p2 = [p1 stringByAppendingPathComponent:e2];
                        BOOL d2 = NO;
                        if ([fm fileExistsAtPath:p2 isDirectory:&d2] && !d2) {
                            tryManifest(p2);
                        }
                    }
                }
            }
        }
    }

    [found sortUsingComparator:^NSComparisonResult(NSDictionary* a, NSDictionary* b) {
        return [a[@"name"] localizedCaseInsensitiveCompare:b[@"name"]];
    }];
    self.discoveredModels = found;
    [self rebuildQuickSwitchMenu];
}

- (NSString*)displayNameForManifest:(NSString*)manifest {
    for (NSDictionary* m in self.discoveredModels) {
        if ([m[@"manifest"] isEqualToString:[manifest stringByStandardizingPath]]) {
            return m[@"name"];
        }
    }
    return [[manifest stringByDeletingLastPathComponent] lastPathComponent];
}

- (void)setupMainMenu {
    NSMenu* menubar = [[NSMenu alloc] init];
    [NSApp setMainMenu:menubar];

    // 1. Application Menu
    NSMenuItem* appMenuItem = [[NSMenuItem alloc] init];
    [menubar addItem:appMenuItem];
    NSMenu* appMenu = [[NSMenu alloc] init];
    [appMenu addItemWithTitle:@"About MinnieTheMoEcher" action:@selector(orderFrontStandardAboutPanel:) keyEquivalent:@""];
    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:@"Launcher, Agentic Permissions & Models..." action:@selector(actionShowModelHub:) keyEquivalent:@"m"];
    [appMenu addItemWithTitle:@"Add Existing Model Folder..." action:@selector(actionChooseModelFolder:) keyEquivalent:@"o"];
    [appMenu addItemWithTitle:@"Choose Agentic Workspace Folder..." action:@selector(actionChooseWorkspaceFolder:) keyEquivalent:@""];
    [appMenu addItemWithTitle:@"Install 'moecher' CLI to ~/.local/bin..." action:@selector(actionInstallCLI:) keyEquivalent:@""];
    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:@"Hide MinnieTheMoEcher" action:@selector(hide:) keyEquivalent:@"h"];
    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:@"Quit MinnieTheMoEcher" action:@selector(terminate:) keyEquivalent:@"q"];
    [appMenuItem setSubmenu:appMenu];

    // 2. Edit Menu (required for Cmd+C / Cmd+V / Cmd+A / Cmd+Z in WKWebView)
    NSMenuItem* editMenuItem = [[NSMenuItem alloc] init];
    [menubar addItem:editMenuItem];
    NSMenu* editMenu = [[NSMenu alloc] initWithTitle:@"Edit"];
    [editMenu addItemWithTitle:@"Undo" action:@selector(undo:) keyEquivalent:@"z"];
    [editMenu addItemWithTitle:@"Redo" action:@selector(redo:) keyEquivalent:@"Z"];
    [editMenu addItem:[NSMenuItem separatorItem]];
    [editMenu addItemWithTitle:@"Cut" action:@selector(cut:) keyEquivalent:@"x"];
    [editMenu addItemWithTitle:@"Copy" action:@selector(copy:) keyEquivalent:@"c"];
    [editMenu addItemWithTitle:@"Paste" action:@selector(paste:) keyEquivalent:@"v"];
    [editMenu addItemWithTitle:@"Select All" action:@selector(selectAll:) keyEquivalent:@"a"];
    [editMenuItem setSubmenu:editMenu];

    // 3. Server Menu
    NSMenuItem* srvMenuItem = [[NSMenuItem alloc] init];
    [menubar addItem:srvMenuItem];
    NSMenu* srvMenu = [[NSMenu alloc] initWithTitle:@"Server"];
    [srvMenu addItemWithTitle:@"Open Active Workbench" action:@selector(actionShowWorkbench:) keyEquivalent:@"1"];
    [srvMenu addItemWithTitle:@"Configure Agentic & Tooling Mode..." action:@selector(actionShowModelHub:) keyEquivalent:@"2"];
    [srvMenu addItemWithTitle:@"Open in Default Browser" action:@selector(actionOpenInBrowser:) keyEquivalent:@"b"];
    [srvMenu addItemWithTitle:@"Reload Page" action:@selector(actionReloadWebView:) keyEquivalent:@"r"];
    [srvMenu addItem:[NSMenuItem separatorItem]];
    [srvMenu addItemWithTitle:@"Open Workspace Folder in Finder" action:@selector(actionOpenWorkspaceFolder:) keyEquivalent:@""];
    [srvMenu addItemWithTitle:@"Open Models Folder in Finder" action:@selector(actionOpenModelsFolder:) keyEquivalent:@""];
    [srvMenu addItemWithTitle:@"View Engine Log (moecher.log)" action:@selector(actionOpenLogFile:) keyEquivalent:@"l"];
    [srvMenu addItem:[NSMenuItem separatorItem]];
    [srvMenu addItemWithTitle:@"Stop Active Model Server" action:@selector(actionStopServer:) keyEquivalent:@""];
    [srvMenuItem setSubmenu:srvMenu];

    // 4. Window Menu
    NSMenuItem* winMenuItem = [[NSMenuItem alloc] init];
    [menubar addItem:winMenuItem];
    NSMenu* winMenu = [[NSMenu alloc] initWithTitle:@"Window"];
    [winMenu addItemWithTitle:@"Minimize" action:@selector(performMiniaturize:) keyEquivalent:@"m"];
    [winMenu addItemWithTitle:@"Close Window (Keep Server in Menu Bar)" action:@selector(performClose:) keyEquivalent:@"w"];
    [winMenuItem setSubmenu:winMenu];
    [NSApp setWindowsMenu:winMenu];
}

- (void)setupStatusItem {
    self.statusItem = [[NSStatusBar systemStatusBar] statusItemWithLength:NSVariableStatusItemLength];
    self.statusItem.button.title = @"⚡ Moecher";
    self.statusItem.button.toolTip = @"MinnieTheMoEcher Local AI Runtime";

    NSMenu* menu = [[NSMenu alloc] init];
    self.statusLineItem = [[NSMenuItem alloc] initWithTitle:@"○ Server Idle — Select a Model" action:nil keyEquivalent:@""];
    self.statusLineItem.enabled = NO;
    [menu addItem:self.statusLineItem];

    self.securityLineItem = [[NSMenuItem alloc] initWithTitle:[self securitySummaryLabel] action:nil keyEquivalent:@""];
    self.securityLineItem.enabled = NO;
    [menu addItem:self.securityLineItem];
    [menu addItem:[NSMenuItem separatorItem]];

    [menu addItemWithTitle:@"Show MinnieTheMoEcher Window" action:@selector(actionShowWindow:) keyEquivalent:@""];
    [menu addItemWithTitle:@"Open Web UI in Browser" action:@selector(actionOpenInBrowser:) keyEquivalent:@""];
    [menu addItemWithTitle:@"Launcher, Agentic Mode & Models..." action:@selector(actionShowModelHub:) keyEquivalent:@""];

    NSMenuItem* switchRoot = [[NSMenuItem alloc] initWithTitle:@"Quick Switch Local Model" action:nil keyEquivalent:@""];
    self.quickSwitchMenu = [[NSMenu alloc] initWithTitle:@"Quick Switch Local Model"];
    [switchRoot setSubmenu:self.quickSwitchMenu];
    [menu addItem:switchRoot];

    [menu addItem:[NSMenuItem separatorItem]];
    [menu addItemWithTitle:@"Open Workspace Folder" action:@selector(actionOpenWorkspaceFolder:) keyEquivalent:@""];
    [menu addItemWithTitle:@"Open Models Folder" action:@selector(actionOpenModelsFolder:) keyEquivalent:@""];
    [menu addItemWithTitle:@"View Engine Log" action:@selector(actionOpenLogFile:) keyEquivalent:@""];
    [menu addItemWithTitle:@"Stop Model Server" action:@selector(actionStopServer:) keyEquivalent:@""];
    [menu addItem:[NSMenuItem separatorItem]];
    [menu addItemWithTitle:@"Quit MinnieTheMoEcher" action:@selector(terminate:) keyEquivalent:@""];

    self.statusItem.menu = menu;
}

- (void)rebuildQuickSwitchMenu {
    [self.quickSwitchMenu removeAllItems];
    if (self.discoveredModels.count == 0) {
        NSMenuItem* empty = [[NSMenuItem alloc] initWithTitle:@"No local models yet — click Launcher..." action:@selector(actionShowModelHub:) keyEquivalent:@""];
        empty.target = self;
        [self.quickSwitchMenu addItem:empty];
        return;
    }
    for (NSUInteger i = 0; i < self.discoveredModels.count; ++i) {
        NSDictionary* m = self.discoveredModels[i];
        NSString* title = [NSString stringWithFormat:@"%@ (%.1f GB)", m[@"name"], [m[@"sizeGB"] doubleValue]];
        NSMenuItem* item = [[NSMenuItem alloc] initWithTitle:title action:@selector(actionQuickSwitchModel:) keyEquivalent:@""];
        item.target = self;
        item.representedObject = m[@"manifest"];
        if (self.engineReady && [self.activeManifestPath isEqualToString:m[@"manifest"]]) {
            item.state = NSControlStateValueOn;
        }
        [self.quickSwitchMenu addItem:item];
    }
}

- (void)setupMainWindow {
    NSRect frame = NSMakeRect(0, 0, 1360, 880);
    NSUInteger style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
    self.window = [[NSWindow alloc] initWithContentRect:frame styleMask:style backing:NSBackingStoreBuffered defer:NO];
    self.window.title = @"MinnieTheMoEcher — Bare-Metal Apple Silicon AI Runtime";
    self.window.minSize = NSMakeSize(920, 660);
    self.window.backgroundColor = [NSColor colorWithCalibratedRed:0.055 green:0.063 blue:0.090 alpha:1.0];
    self.window.delegate = self;
    [self.window center];

    WKWebViewConfiguration* cfg = [[WKWebViewConfiguration alloc] init];
    [cfg.userContentController addScriptMessageHandler:self name:@"moecherHost"];
    [cfg.preferences setValue:@YES forKey:@"allowFileAccessFromFileURLs"];

    self.webView = [[WKWebView alloc] initWithFrame:self.window.contentView.bounds configuration:cfg];
    self.webView.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    self.webView.UIDelegate = self;
    self.webView.navigationDelegate = self;
    [self.webView setValue:@NO forKey:@"drawsBackground"];

    [self.window.contentView addSubview:self.webView];
    [self.window makeKeyAndOrderFront:nil];
}

#pragma mark - Security Confirmation Alerts

- (BOOL)confirmFileWritePermission {
    NSAlert* alert = [[NSAlert alloc] init];
    alert.alertStyle = NSAlertStyleWarning;
    alert.messageText = @"Enable AI File Creation & Editing in Workspace?";
    alert.informativeText = [NSString stringWithFormat:
        @"This allows the model to create, edit, and overwrite files inside your selected Workspace Sandbox folder:\n\n%@\n\n"
        @"Risks:\n"
        @"• Model mistakes or prompt injection from untrusted documents/web pages can modify or overwrite files inside this workspace folder.\n\n"
        @"Recommendation: Point the workspace only at an isolated scratch directory or a Git-tracked project with clean commits.",
        self.workspaceDir ?: self.defaultWorkspaceDir];
    [alert addButtonWithTitle:@"Cancel (Keep Read-Only)"];
    [alert addButtonWithTitle:@"I Understand — Allow Workspace Writes"];
    return ([alert runModal] == NSAlertSecondButtonReturn);
}

- (BOOL)confirmHostExecPermissionForHeadless:(BOOL)isHeadless {
    NSAlert* alert = [[NSAlert alloc] init];
    alert.alertStyle = NSAlertStyleCritical;
    alert.messageText = isHeadless
        ? @"⚠️ SECURITY WARNING: Enable Headless Browser & Host Execution?"
        : @"⚠️ SECURITY WARNING: Enable Host OS Shell & Local MCP Execution?";
    alert.informativeText =
        @"Enabling this option allows commands generated by the AI model (and local stdio MCP server processes) to execute directly on macOS under your user account!\n\n"
        @"Understand the risks before proceeding:\n"
        @"• Indirect prompt injection from untrusted files, repos, or web pages can trick the model into running arbitrary shell commands.\n"
        @"• Shell commands are NOT confined to the workspace folder — they run with your macOS user permissions.\n"
        @"• Never expose a host-exec server port to untrusted networks (the launcher binds strictly to 127.0.0.1 loopback).\n\n"
        @"For your safety, Host Execution automatically resets to OFF whenever you quit MinnieTheMoEcher.";
    [alert addButtonWithTitle:@"Keep Disabled (Safe Mode)"];
    NSButton* enableBtn = [alert addButtonWithTitle:@"I Accept the Risks — Enable Host Execution"];
    if ([enableBtn respondsToSelector:@selector(setHasDestructiveAction:)]) {
        enableBtn.hasDestructiveAction = YES;
    }
    return ([alert runModal] == NSAlertSecondButtonReturn);
}

#pragma mark - WKUIDelegate (Native File Upload & Popups)

- (void)webView:(WKWebView*)webView
runOpenPanelWithParameters:(WKOpenPanelParameters*)parameters
initiatedByFrame:(WKFrameInfo*)frame
completionHandler:(void (^)(NSArray<NSURL*>* _Nullable URLs))completionHandler {
    (void)webView; (void)frame;
    NSOpenPanel* panel = [NSOpenPanel openPanel];
    panel.canChooseFiles = YES;
    panel.canChooseDirectories = parameters.allowsDirectories;
    panel.allowsMultipleSelection = parameters.allowsMultipleSelection;
    [panel beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse result) {
        if (result == NSModalResponseOK) {
            completionHandler(panel.URLs);
        } else {
            completionHandler(nil);
        }
    }];
}

- (WKWebView*)webView:(WKWebView*)webView
createWebViewWithConfiguration:(WKWebViewConfiguration*)configuration
  forNavigationAction:(WKNavigationAction*)navigationAction
       windowFeatures:(WKWindowFeatures*)windowFeatures {
    (void)webView; (void)configuration; (void)windowFeatures;
    if (navigationAction.targetFrame == nil && navigationAction.request.URL != nil) {
        [[NSWorkspace sharedWorkspace] openURL:navigationAction.request.URL];
    }
    return nil;
}

#pragma mark - Built-in Model Hub & Agentic Permissions HTML

- (NSString*)hubStateJSONString {
    BOOL pendingRestart = self.engineReady &&
                          self.launchedConfigSignature.length > 0 &&
                          ![self.launchedConfigSignature isEqualToString:[self currentConfigSignature]];
    NSDictionary* payload = @{
        @"chip": DetectAppleChipName(),
        @"ramGB": @(DetectUnifiedMemoryGB()),
        @"modelsDir": self.modelsDir ?: @"",
        @"workspaceDir": self.workspaceDir ?: self.defaultWorkspaceDir,
        @"defaultWorkspaceDir": self.defaultWorkspaceDir ?: @"",
        @"activeManifest": self.activeManifestPath ?: @"",
        @"activeModelName": self.activeModelName ?: @"",
        @"activePort": @(self.activePort),
        @"engineReady": @(self.engineReady),
        @"engineBooting": @(self.engineTask != nil && self.engineTask.isRunning && !self.engineReady),
        @"downloading": @(self.downloadTask != nil && self.downloadTask.isRunning),
        @"autoLaunch": @(self.autoLaunchLast),
        @"agenticMode": @(self.agenticMode),
        @"enableTools": @(self.enableTools),
        @"allowFileWrite": @(self.allowFileWrite),
        @"allowHostExec": @(self.allowHostExec),
        @"headlessBrowsing": @(self.headlessBrowsing),
        @"pendingRestart": @(pendingRestart),
        @"securitySummary": [self securitySummaryLabel],
        @"models": self.discoveredModels ?: @[]
    };
    NSData* d = [NSJSONSerialization dataWithJSONObject:payload options:0 error:nil];
    return d ? [[NSString alloc] initWithData:d encoding:NSUTF8StringEncoding] : @"{}";
}

- (void)pushHubStateToJS {
    [self updateMenuBarSecurityIndicators];
    if (!self.showingHub) return;
    NSString* js = [NSString stringWithFormat:@"window.onMoecherState && window.onMoecherState(%@);", [self hubStateJSONString]];
    [self.webView evaluateJavaScript:js completionHandler:nil];
}

- (void)appendConsoleLineToJS:(NSString*)line {
    if (!self.showingHub || line.length == 0) return;
    NSData* d = [NSJSONSerialization dataWithJSONObject:@[line] options:0 error:nil];
    if (!d) return;
    NSString* arrStr = [[NSString alloc] initWithData:d encoding:NSUTF8StringEncoding];
    NSString* js = [NSString stringWithFormat:@"window.onMoecherLog && window.onMoecherLog((%@)[0]);", arrStr];
    [self.webView evaluateJavaScript:js completionHandler:nil];
}

- (void)showHubInWebView {
    [self rescanModels];
    self.showingHub = YES;
    NSString* initialState = [self hubStateJSONString];

    NSString* html = [NSString stringWithFormat:@
"<!DOCTYPE html><html><head><meta charset='utf-8'><title>MinnieTheMoEcher Hub</title>"
"<style>"
":root{color-scheme:dark;--bg:#0e1017;--card:#161a26;--card2:#1c2131;--border:#2a3147;--txt:#eef2ff;--muted:#94a3b8;--acc:#7c3aed;--acc2:#2563eb;--ok:#10b981;--warn:#f59e0b;--danger:#ef4444;}"
"*{box-sizing:border-box;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Text',sans-serif;}"
"body{margin:0;padding:26px 34px;background:radial-gradient(circle at top right,#1e1b4b 0%%,var(--bg) 52%%);color:var(--txt);min-height:100vh;}"
".top{display:flex;align-items:center;justify-content:space-between;gap:16px;padding-bottom:18px;border-bottom:1px solid var(--border);flex-wrap:wrap;}"
".brand h1{margin:0;font-size:23px;font-weight:700;letter-spacing:-0.02em;}"
".brand p{margin:4px 0 0;color:var(--muted);font-size:13px;}"
".hw-pill{background:var(--card2);border:1px solid var(--border);padding:7px 13px;border-radius:999px;font-size:12.5px;color:#cbd5e1;font-weight:600;}"
".bar{display:flex;align-items:center;justify-content:space-between;margin:20px 0 10px;flex-wrap:wrap;gap:10px;}"
"h2{font-size:14px;text-transform:uppercase;letter-spacing:0.06em;color:#a5b4fc;margin:0;}"
".btn{border:1px solid var(--border);background:var(--card2);color:var(--txt);padding:7px 13px;border-radius:8px;font-size:12.5px;font-weight:600;cursor:pointer;transition:0.15s;}"
".btn:hover{border-color:#6366f1;background:#23293d;}"
".btn-primary{background:linear-gradient(135deg,var(--acc),var(--acc2));border-color:transparent;color:#fff;}"
".btn-primary:hover{filter:brightness(1.1);}"
".btn-ok{background:rgba(16,185,129,0.16);border-color:#059669;color:#6ee7b7;}"
".btn-warn{background:rgba(245,158,11,0.18);border-color:#d97706;color:#fde68a;}"
".btn-danger{background:rgba(239,68,68,0.16);border-color:#dc2626;color:#fca5a5;}"
".sec-panel{margin-top:18px;background:rgba(22,26,38,0.92);border:1px solid var(--border);border-radius:12px;padding:16px 18px;}"
".sec-head{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:12px;}"
".sec-pill{font-size:12px;font-weight:700;padding:5px 12px;border-radius:999px;border:1px solid #334155;}"
".sec-safe{background:rgba(16,185,129,0.14);color:#6ee7b7;border-color:#059669;}"
".sec-tools{background:rgba(59,130,246,0.15);color:#93c5fd;border-color:#2563eb;}"
".sec-write{background:rgba(245,158,11,0.16);color:#fcd34d;border-color:#d97706;}"
".sec-exec{background:rgba(239,68,68,0.18);color:#fca5a5;border-color:#dc2626;}"
".perm-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:10px;}"
".perm-item{background:var(--card2);border:1px solid var(--border);border-radius:10px;padding:11px 13px;display:flex;align-items:flex-start;gap:10px;cursor:pointer;}"
".perm-item.danger{border-color:rgba(239,68,68,0.45);background:rgba(127,29,29,0.14);}"
".perm-item.warn{border-color:rgba(245,158,11,0.45);}"
".perm-item input{margin-top:3px;transform:scale(1.1);cursor:pointer;}"
".perm-title{font-size:13px;font-weight:650;display:flex;align-items:center;gap:6px;flex-wrap:wrap;}"
".perm-desc{font-size:11.5px;color:var(--muted);margin-top:3px;line-height:1.4;}"
".ws-row{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-top:12px;padding-top:12px;border-top:1px solid var(--border);flex-wrap:wrap;}"
".ws-path{font-family:'SF Mono',Menlo,monospace;font-size:11.5px;color:#cbd5e1;background:#0b0e15;border:1px solid var(--border);padding:6px 10px;border-radius:7px;flex:1;min-width:240px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}"
".risk-banner{margin-top:12px;padding:11px 14px;border-radius:10px;font-size:12px;line-height:1.45;display:none;}"
".risk-banner.warn{display:block;background:rgba(245,158,11,0.12);border:1px solid #d97706;color:#fde68a;}"
".risk-banner.danger{display:block;background:rgba(239,68,68,0.14);border:1px solid #dc2626;color:#fecaca;}"
".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:14px;margin-top:10px;}"
".card{background:rgba(22,26,38,0.88);border:1px solid var(--border);border-radius:12px;padding:16px;display:flex;flex-direction:column;justify-content:space-between;gap:12px;}"
".card h3{margin:0;font-size:15.5px;font-weight:650;line-height:1.3;}"
".meta{font-size:12px;color:var(--muted);margin-top:4px;line-height:1.45;word-break:break-all;}"
".badges{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px;}"
".badge{font-size:11px;padding:2px 8px;border-radius:999px;background:#232a3e;color:#cbd5e1;border:1px solid #334155;font-weight:600;}"
".badge-rec{background:rgba(16,185,129,0.16);color:#6ee7b7;border-color:#059669;}"
".badge-vis{background:rgba(59,130,246,0.16);color:#93c5fd;border-color:#2563eb;}"
".badge-risk{background:rgba(239,68,68,0.2);color:#fca5a5;border-color:#dc2626;}"
".badge-med{background:rgba(245,158,11,0.18);color:#fcd34d;border-color:#d97706;}"
".actions{display:flex;gap:8px;align-items:center;justify-content:flex-end;flex-wrap:wrap;}"
".empty{background:rgba(22,26,38,0.6);border:1px dashed var(--border);border-radius:12px;padding:20px;color:var(--muted);font-size:13.5px;}"
".console-box{margin-top:18px;background:#090b10;border:1px solid var(--border);border-radius:12px;padding:14px;display:none;}"
".console-box.visible{display:block;}"
".console-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;font-size:12.5px;color:#a5b4fc;font-weight:600;}"
"pre{margin:0;max-height:200px;overflow:auto;font-family:'SF Mono',Menlo,monospace;font-size:11.5px;color:#cbd5e1;white-space:pre-wrap;line-height:1.45;}"
"label.chk{font-size:12.5px;color:var(--muted);display:flex;align-items:center;gap:6px;cursor:pointer;}"
"</style></head><body>"
"<div class='top'>"
"  <div class='brand'><h1>⚡ MinnieTheMoEcher</h1><p>Bare-Metal Apple Silicon Metal 4 + TensorOps Inference Engine &amp; Agentic Workbench</p></div>"
"  <div style='display:flex;gap:10px;align-items:center;'>"
"    <div id='hwPill' class='hw-pill'>Detecting Mac...</div>"
"    <button id='restartApplyBtn' class='btn btn-warn' style='display:none;' onclick='post(\"restartActive\",{})'>↻ Restart Server to Apply New Permissions</button>"
"    <button id='backToChatBtn' class='btn btn-ok' style='display:none;' onclick='post(\"openChat\",{})'>Return to Running Chat →</button>"
"  </div>"
"</div>"
"<div class='sec-panel'>"
"  <div class='sec-head'>"
"    <div><h2>Runtime Mode, Agentic &amp; Tooling Permissions</h2><div style='font-size:12px;color:var(--muted);margin-top:3px;'>Safe Chat Mode is active by default. Enable Agentic &amp; Tooling options below only for capabilities you trust.</div></div>"
"    <div style='display:flex;gap:8px;align-items:center;'>"
"      <span id='secPill' class='sec-pill sec-safe'>🛡️ Safe Mode</span>"
"      <button class='btn' onclick='post(\"resetSafeMode\",{})'>Reset to Safe Mode</button>"
"    </div>"
"  </div>"
"  <div class='perm-grid'>"
"    <label class='perm-item'>"
"      <input type='checkbox' id='chkTools' onchange='post(\"setPerm\",{field:\"enableTools\",value:this.checked})'>"
"      <div><div class='perm-title'>Enable Tool Calling (Read &amp; Web) <span class='badge'>Low Risk</span></div>"
"      <div class='perm-desc'>Enables tool schemas: read/search files inside Workspace Sandbox, web search/fetch, and configured HTTP MCP tools (<code>--tools</code>).</div></div>"
"    </label>"
"    <label class='perm-item'>"
"      <input type='checkbox' id='chkAgentic' onchange='post(\"setPerm\",{field:\"agenticMode\",value:this.checked})'>"
"      <div><div class='perm-title'>Autonomous Agentic Mode <span class='badge'>Multi-Step</span></div>"
"      <div class='perm-desc'>Disables chat intent-gating so the model autonomously plans and chains up to 25 sequential tool calls per turn (<code>--mode agentic</code>).</div></div>"
"    </label>"
"    <label id='cardWrite' class='perm-item'>"
"      <input type='checkbox' id='chkWrite' onchange='post(\"setPerm\",{field:\"allowFileWrite\",value:this.checked})'>"
"      <div><div class='perm-title'>Workspace File Write &amp; Edit <span class='badge badge-med'>Medium Risk</span></div>"
"      <div class='perm-desc'>Allows creating, editing, and overwriting files strictly inside the Workspace Sandbox directory below (<code>--allow-file-write</code>).</div></div>"
"    </label>"
"    <label id='cardExec' class='perm-item'>"
"      <input type='checkbox' id='chkExec' onchange='post(\"setPerm\",{field:\"allowHostExec\",value:this.checked})'>"
"      <div><div class='perm-title'>Host OS Shell &amp; Local MCP <span class='badge badge-risk'>High Risk</span></div>"
"      <div class='perm-desc'>Allows AI-generated macOS shell commands and local stdio MCP child processes to execute under your user account (<code>--allow-host-exec</code>).</div></div>"
"    </label>"
"    <label id='cardHeadless' class='perm-item'>"
"      <input type='checkbox' id='chkHeadless' onchange='post(\"setPerm\",{field:\"headlessBrowsing\",value:this.checked})'>"
"      <div><div class='perm-title'>Headless Browser Automation <span class='badge badge-risk'>High Risk</span></div>"
"      <div class='perm-desc'>Spawns a local headless browser for client-rendered JS web pages; implies host process execution (<code>--headless-browsing</code>).</div></div>"
"    </label>"
"  </div>"
"  <div class='ws-row'>"
"    <span style='font-size:12px;font-weight:600;color:#cbd5e1;'>Workspace Sandbox Folder:</span>"
"    <div id='wsPath' class='ws-path'></div>"
"    <button class='btn' onclick='post(\"chooseWorkspace\",{})'>Choose Folder...</button>"
"    <button class='btn' onclick='post(\"resetWorkspace\",{})'>Default Sandbox</button>"
"    <button class='btn' onclick='post(\"openWorkspaceDir\",{})'>Reveal</button>"
"  </div>"
"  <div id='riskBanner' class='risk-banner'></div>"
"</div>"
"<div id='consoleBox' class='console-box'>"
"  <div class='console-head'><span id='consoleTitle'>Activity Output</span><button id='cancelTaskBtn' class='btn btn-danger' style='padding:4px 10px;font-size:11.5px;' onclick='post(\"cancelTask\",{})'>Stop</button></div>"
"  <pre id='consolePre'></pre>"
"</div>"
"<div class='bar'>"
"  <h2>Installed Local Models</h2>"
"  <div style='display:flex;gap:12px;align-items:center;flex-wrap:wrap;'>"
"    <label class='chk'><input type='checkbox' id='autoChk' onchange='post(\"setAutoLaunch\",{value:this.checked})'> Auto-launch last model on app startup</label>"
"    <button class='btn' onclick='post(\"addFolder\",{})'>+ Add Existing Model Folder...</button>"
"    <button class='btn' onclick='post(\"openModelsDir\",{})'>Open Models Folder</button>"
"    <button class='btn' onclick='post(\"rescan\",{})'>Rescan</button>"
"  </div>"
"</div>"
"<div id='localContainer'></div>"
"<div class='bar' style='margin-top:26px;'>"
"  <h2>1-Click Download from Hugging Face</h2>"
"  <span id='destLabel' style='font-size:12px;color:var(--muted);'></span>"
"</div>"
"<div id='catalogGrid' class='grid'></div>"
"<script>"
"const CATALOG=["
"  {key:'qwen4_16g',name:'Qwen4 35B-A3B Vision + NextN MTP (16G_FAST)',desc:'Hybrid Gated DeltaNet + Sparse Attention + 256 Experts + ViT + Lossless NextN MTP. 100%% GPU-resident on 24GB+ Macs (~40-45 tok/s).',size:'~24.8 GB disk (13.8 GB GPU)',minRam:24,vision:true},"
"  {key:'qwen_13g',name:'Qwen 3.8 27B Vision (13G Apple Silicon)',desc:'Dense 27B multimodal model with DeltaNet linear attention + MTP speculative decoding. Fits comfortably on 16GB+ Macs.',size:'~13.8 GB',minRam:16,vision:true},"
"  {key:'qwen4_q4',name:'Qwen4 35B-A3B Vision + NextN MTP (Q4_K)',desc:'Higher-bitwidth Q4_K expert pack for 32GB+ Unified Memory Macs.',size:'~32.1 GB',minRam:32,vision:true},"
"  {key:'nemotron',name:'NVIDIA Nemotron 3.5 Lightning (30B-A3B + Vision)',desc:'Hybrid Mamba-2 SSM + GQA + ReLU² MoE with FrankensTin Vision delegate.',size:'~21.6 GB',minRam:24,vision:true},"
"  {key:'nemotron_bolt_24gb',name:'NVIDIA Nemotron 3.5 Bolt (74B-A9B IQ2_XXS)',desc:'74B-parameter hybrid Mamba-2 + MoE compressed to ~30 GB for 32GB+ Macs.',size:'~30.0 GB',minRam:32,vision:false},"
"  {key:'qwen_flash_next',name:'Qwen 3.8 Flash-Next (GSQ-RCO-IQ1_M + DFlash2)',desc:'125B+ class MoE with PLE N-gram MMap and DFlash2 block speculative drafter (36GB+ Macs recommended).',size:'~55.2 GB',minRam:36,vision:true}"
"];"
"function post(action,data){window.webkit.messageHandlers.moecherHost.postMessage(Object.assign({action},data||{}));}"
"function esc(s){return String(s||'').replace(/[&<>\"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',\"'\":'&#39;'}[c]));}"
"window.onMoecherLog=function(txt){"
"  const box=document.getElementById('consoleBox'); box.classList.add('visible');"
"  const pre=document.getElementById('consolePre'); pre.textContent += txt;"
"  if(pre.textContent.length>24000) pre.textContent=pre.textContent.slice(-24000);"
"  pre.scrollTop=pre.scrollHeight;"
"};"
"window.onMoecherState=function(st){"
"  document.getElementById('hwPill').textContent = st.chip + ' • ' + st.ramGB + ' GB Unified Memory';"
"  document.getElementById('autoChk').checked = !!st.autoLaunch;"
"  document.getElementById('destLabel').textContent = 'Downloads save to: ' + st.modelsDir;"
"  document.getElementById('wsPath').textContent = st.workspaceDir;"
"  document.getElementById('backToChatBtn').style.display = st.engineReady ? 'inline-block' : 'none';"
"  document.getElementById('restartApplyBtn').style.display = st.pendingRestart ? 'inline-block' : 'none';"
"  document.getElementById('chkTools').checked = !!st.enableTools;"
"  document.getElementById('chkAgentic').checked = !!st.agenticMode;"
"  document.getElementById('chkWrite').checked = !!st.allowFileWrite;"
"  document.getElementById('chkExec').checked = !!st.allowHostExec;"
"  document.getElementById('chkHeadless').checked = !!st.headlessBrowsing;"
"  document.getElementById('cardWrite').className = 'perm-item' + (st.allowFileWrite ? ' warn' : '');"
"  document.getElementById('cardExec').className = 'perm-item' + (st.allowHostExec ? ' danger' : '');"
"  document.getElementById('cardHeadless').className = 'perm-item' + (st.headlessBrowsing ? ' danger' : '');"
"  const pill = document.getElementById('secPill');"
"  pill.textContent = st.securitySummary;"
"  const rb = document.getElementById('riskBanner');"
"  if(st.allowHostExec || st.headlessBrowsing){"
"    pill.className = 'sec-pill sec-exec';"
"    rb.className = 'risk-banner danger';"
"    rb.innerHTML = '<b>⚠️ HIGH-RISK HOST EXECUTION ACTIVE:</b> Model-generated shell commands and local stdio MCP servers can run directly on macOS with your user permissions (not confined to the workspace folder). Prompt injection from untrusted files or web pages can execute arbitrary commands. Host execution automatically resets to OFF when you quit the app.';"
"  } else if(st.allowFileWrite){"
"    pill.className = 'sec-pill sec-write';"
"    rb.className = 'risk-banner warn';"
"    rb.innerHTML = '<b>🔧 WORKSPACE FILE WRITE ENABLED:</b> The model can create, edit, and overwrite files inside <code>'+esc(st.workspaceDir)+'</code>. Host OS shell execution remains blocked. Use a dedicated scratch folder or a Git-tracked project.';"
"  } else if(st.enableTools || st.agenticMode){"
"    pill.className = 'sec-pill sec-tools';"
"    rb.className = 'risk-banner';"
"    rb.innerHTML = '';"
"  } else {"
"    pill.className = 'sec-pill sec-safe';"
"    rb.className = 'risk-banner';"
"    rb.innerHTML = '';"
"  }"
"  const box=document.getElementById('consoleBox');"
"  if(st.engineBooting){ box.classList.add('visible'); document.getElementById('consoleTitle').textContent='Starting Model Server ('+st.activeModelName+')...'; }"
"  else if(st.downloading){ box.classList.add('visible'); document.getElementById('consoleTitle').textContent='Downloading Model from Hugging Face...'; }"
"  const lc=document.getElementById('localContainer');"
"  if(!st.models || st.models.length===0){"
"    lc.innerHTML=\"<div class='empty'>No local models found yet. Click <b>Download</b> on a recommended package below, or click <b>+ Add Existing Model Folder...</b> if you already have weights on disk.</div>\";"
"  } else {"
"    let h=\"<div class='grid'>\";"
"    for(const m of st.models){"
"      const active = st.engineReady && st.activeManifest===m.manifest;"
"      h += `<div class='card'><div><h3>${esc(m.name)}</h3><div class='meta'>${esc(m.manifest)}</div>` +"
"           `<div class='badges'><span class='badge'>${esc(m.architecture)}</span><span class='badge'>${esc(m.dtype)}</span><span class='badge'>${m.sizeGB} GB</span>` +"
"           (m.vision?\"<span class='badge badge-vis'>Vision</span>\":\"\") + (active?\"<span class='badge badge-rec'>● Running</span>\":\"\") + `</div></div>` +"
"           `<div class='actions'><button class='btn' onclick='post(\"reveal\",{path:${JSON.stringify(m.manifest)}})'>Reveal</button>` +"
"           (active && st.pendingRestart ? `<button class='btn btn-warn' onclick='post(\"restartActive\",{})'>↻ Restart with New Mode</button>` : '') +"
"           (active ? `<button class='btn btn-ok' onclick='post(\"openChat\",{})'>Open Workbench →</button>`"
"                   : `<button class='btn btn-primary' onclick='post(\"launch\",{manifest:${JSON.stringify(m.manifest)},name:${JSON.stringify(m.name)}})'>Launch Server</button>`) +"
"           `</div></div>`;"
"    }"
"    h += '</div>'; lc.innerHTML = h;"
"  }"
"  let ch='';"
"  for(const c of CATALOG){"
"    const rec = (st.ramGB >= 24 && c.key==='qwen4_16g') || (st.ramGB < 24 && c.key==='qwen_13g');"
"    const fits = st.ramGB >= c.minRam;"
"    ch += `<div class='card'><div><h3>${esc(c.name)}</h3><div class='meta'>${esc(c.desc)}</div>` +"
"          `<div class='badges'><span class='badge'>${esc(c.size)}</span>` +"
"          (rec?\"<span class='badge badge-rec'>★ Recommended for your Mac</span>\":\"\") +"
"          (!fits?`<span class='badge' style='color:#fcd34d;border-color:#b45309;'>${c.minRam}GB+ RAM ideal</span>`:'') +"
"          (c.vision?\"<span class='badge badge-vis'>Vision</span>\":'') + `</div></div>` +"
"          `<div class='actions'><button class='btn btn-primary' ${st.downloading?'disabled':''} onclick='post(\"download\",{key:${JSON.stringify(c.key)}})'>${st.downloading?'Downloading...':'Download from HF'}</button></div></div>`;"
"  }"
"  document.getElementById('catalogGrid').innerHTML = ch;"
"};"
"window.onMoecherState(%@);"
"</script></body></html>", initialState];

    [self.webView loadHTMLString:html baseURL:[NSURL URLWithString:@"http://localhost/"]];
}

#pragma mark - JS Bridge Actions

- (void)userContentController:(WKUserContentController*)userContentController
      didReceiveScriptMessage:(WKScriptMessage*)message {
    (void)userContentController;
    if (![message.body isKindOfClass:[NSDictionary class]]) return;
    NSDictionary* body = message.body;
    NSString* action = body[@"action"];

    if ([action isEqualToString:@"launch"]) {
        NSString* mf = body[@"manifest"];
        NSString* nm = body[@"name"] ?: [self displayNameForManifest:mf];
        if ([mf isKindOfClass:[NSString class]] && mf.length > 0) {
            [self startEngineWithManifest:mf displayName:nm];
        }
    } else if ([action isEqualToString:@"restartActive"]) {
        if (self.activeManifestPath.length > 0) {
            [self startEngineWithManifest:self.activeManifestPath displayName:self.activeModelName];
        }
    } else if ([action isEqualToString:@"setPerm"]) {
        NSString* field = body[@"field"];
        BOOL val = [body[@"value"] boolValue];
        if ([field isEqualToString:@"enableTools"]) {
            self.enableTools = val;
            if (!val) {
                self.agenticMode = NO;
                self.allowFileWrite = NO;
                self.allowHostExec = NO;
                self.headlessBrowsing = NO;
            }
        } else if ([field isEqualToString:@"agenticMode"]) {
            self.agenticMode = val;
            if (val) self.enableTools = YES;
        } else if ([field isEqualToString:@"allowFileWrite"]) {
            if (val) {
                if ([self confirmFileWritePermission]) {
                    self.allowFileWrite = YES;
                    self.enableTools = YES;
                }
            } else {
                self.allowFileWrite = NO;
            }
        } else if ([field isEqualToString:@"allowHostExec"]) {
            if (val) {
                if ([self confirmHostExecPermissionForHeadless:NO]) {
                    self.allowHostExec = YES;
                    self.enableTools = YES;
                }
            } else {
                self.allowHostExec = NO;
                self.headlessBrowsing = NO;
            }
        } else if ([field isEqualToString:@"headlessBrowsing"]) {
            if (val) {
                if (self.allowHostExec || [self confirmHostExecPermissionForHeadless:YES]) {
                    self.headlessBrowsing = YES;
                    self.allowHostExec = YES;
                    self.enableTools = YES;
                }
            } else {
                self.headlessBrowsing = NO;
            }
        }
        [self saveState];
        [self pushHubStateToJS];
    } else if ([action isEqualToString:@"resetSafeMode"]) {
        self.agenticMode = NO;
        self.enableTools = NO;
        self.allowFileWrite = NO;
        self.allowHostExec = NO;
        self.headlessBrowsing = NO;
        [self saveState];
        [self pushHubStateToJS];
    } else if ([action isEqualToString:@"chooseWorkspace"]) {
        [self actionChooseWorkspaceFolder:nil];
    } else if ([action isEqualToString:@"resetWorkspace"]) {
        self.workspaceDir = self.defaultWorkspaceDir;
        [self saveState];
        [self pushHubStateToJS];
    } else if ([action isEqualToString:@"openWorkspaceDir"]) {
        [self actionOpenWorkspaceFolder:nil];
    } else if ([action isEqualToString:@"openChat"]) {
        [self loadActiveWorkbenchInWebView];
    } else if ([action isEqualToString:@"rescan"]) {
        [self rescanModels];
        [self pushHubStateToJS];
    } else if ([action isEqualToString:@"addFolder"]) {
        [self actionChooseModelFolder:nil];
    } else if ([action isEqualToString:@"openModelsDir"]) {
        [self actionOpenModelsFolder:nil];
    } else if ([action isEqualToString:@"reveal"]) {
        NSString* p = body[@"path"];
        if ([p isKindOfClass:[NSString class]] && p.length > 0) {
            [[NSWorkspace sharedWorkspace] activateFileViewerSelectingURLs:@[[NSURL fileURLWithPath:p]]];
        }
    } else if ([action isEqualToString:@"setAutoLaunch"]) {
        self.autoLaunchLast = [body[@"value"] boolValue];
        [self saveState];
    } else if ([action isEqualToString:@"download"]) {
        NSString* key = body[@"key"];
        if ([key isKindOfClass:[NSString class]] && key.length > 0) {
            [self startDownloadForModelKey:key];
        }
    } else if ([action isEqualToString:@"cancelTask"]) {
        if (self.downloadTask && self.downloadTask.isRunning) {
            [self stopDownloadTask];
            [self appendConsoleLineToJS:@"\n[Cancelled model download]\n"];
        } else if (self.engineTask && self.engineTask.isRunning && !self.engineReady) {
            [self stopEngineTask];
            [self appendConsoleLineToJS:@"\n[Stopped model startup]\n"];
        }
        [self pushHubStateToJS];
    }
}

#pragma mark - Engine Process & Health Polling

- (NSString*)bundledEngineExecutablePath {
    NSString* macosDir = [[NSBundle mainBundle] executablePath].stringByDeletingLastPathComponent;
    return [macosDir stringByAppendingPathComponent:@"moecher"];
}

- (void)startEngineWithManifest:(NSString*)manifestPath displayName:(NSString*)displayName {
    [self stopEngineTask];

    NSString* engineExe = [self bundledEngineExecutablePath];
    if (![[NSFileManager defaultManager] isExecutableFileAtPath:engineExe]) {
        [self appendConsoleLineToJS:[NSString stringWithFormat:@"[ERROR] Engine binary not found at %@\n", engineExe]];
        return;
    }

    NSString* wsDir = (self.workspaceDir.length > 0) ? self.workspaceDir : self.defaultWorkspaceDir;
    [[NSFileManager defaultManager] createDirectoryAtPath:wsDir withIntermediateDirectories:YES attributes:nil error:nil];

    self.activePort = PickAvailablePort(self.activePort > 0 ? self.activePort : 8001);
    self.activeManifestPath = [manifestPath stringByStandardizingPath];
    self.activeModelName = displayName ?: @"Model";
    self.engineReady = NO;
    self.launchedConfigSignature = [self currentConfigSignature];
    [self saveState];

    NSMutableArray<NSString*>* args = [NSMutableArray arrayWithArray:@[
        @"-m", self.activeManifestPath,
        @"--host", @"127.0.0.1",
        @"--port", [NSString stringWithFormat:@"%d", self.activePort],
        @"--proxy-port", [NSString stringWithFormat:@"%d", self.activePort + 1],
        @"--workspace", wsDir,
        @"--log", self.logFilePath,
        @"--mode", self.agenticMode ? @"agentic" : @"chat"
    ]];
    if (self.enableTools || self.agenticMode || self.allowFileWrite || self.allowHostExec || self.headlessBrowsing) {
        [args addObject:@"--tools"];
    } else {
        [args addObject:@"--no-tools"];
    }
    if (self.allowFileWrite)   [args addObject:@"--allow-file-write"];
    if (self.allowHostExec)    [args addObject:@"--allow-host-exec"];
    if (self.headlessBrowsing) [args addObject:@"--headless-browsing"];

    self.statusLineItem.title = [NSString stringWithFormat:@"◐ Loading %@...", self.activeModelName];
    self.window.title = [NSString stringWithFormat:@"MinnieTheMoEcher — Loading %@...", self.activeModelName];
    [self updateMenuBarSecurityIndicators];
    if (!self.showingHub) [self showHubInWebView];

    [self.webView evaluateJavaScript:@"document.getElementById('consolePre').textContent='';" completionHandler:nil];
    [self appendConsoleLineToJS:[NSString stringWithFormat:@">>> Launching %@\n>>> Security: %@\n>>> Workspace: %@\n>>> Local API: http://127.0.0.1:%d\n\n",
                                 self.activeModelName, [self securitySummaryLabel], wsDir, self.activePort]];

    NSTask* task = [[NSTask alloc] init];
    task.executableURL = [NSURL fileURLWithPath:engineExe];
    task.currentDirectoryURL = [NSURL fileURLWithPath:self.appSupportDir];
    task.arguments = args;
    NSMutableDictionary* env = [[[NSProcessInfo processInfo] environment] mutableCopy];
    env[@"MOECHER_MODELS_DIR"] = self.modelsDir;
    task.environment = env;

    NSPipe* pipe = [NSPipe pipe];
    task.standardOutput = pipe;
    task.standardError = pipe;
    self.enginePipe = pipe;
    self.engineTask = task;

    __weak MoecherAppDelegate* weakSelf = self;
    pipe.fileHandleForReading.readabilityHandler = ^(NSFileHandle* fh) {
        NSData* chunk = [fh availableData];
        if (chunk.length == 0) return;
        NSString* s = [[NSString alloc] initWithData:chunk encoding:NSUTF8StringEncoding];
        if (!s) s = [[NSString alloc] initWithData:chunk encoding:NSISOLatin1StringEncoding];
        if (s.length > 0) {
            dispatch_async(dispatch_get_main_queue(), ^{
                [weakSelf appendConsoleLineToJS:s];
            });
        }
    };

    task.terminationHandler = ^(NSTask* t) {
        g_child_engine_pid = 0;
        dispatch_async(dispatch_get_main_queue(), ^{
            MoecherAppDelegate* strongSelf = weakSelf;
            if (!strongSelf || strongSelf.isQuitting) return;
            if (strongSelf.engineTask == t) {
                strongSelf.enginePipe.fileHandleForReading.readabilityHandler = nil;
                strongSelf.engineReady = NO;
                [strongSelf.healthPollTimer invalidate];
                strongSelf.healthPollTimer = nil;
                strongSelf.statusLineItem.title = @"○ Server Stopped";
                strongSelf.window.title = @"MinnieTheMoEcher — Model Hub";
                [strongSelf updateMenuBarSecurityIndicators];
                [strongSelf rebuildQuickSwitchMenu];
                if (!strongSelf.showingHub) [strongSelf showHubInWebView];
                [strongSelf appendConsoleLineToJS:[NSString stringWithFormat:@"\n[Engine exited with status %d]\n", t.terminationStatus]];
                [strongSelf pushHubStateToJS];
            }
        });
    };

    NSError* launchErr = nil;
    if (![task launchAndReturnError:&launchErr]) {
        [self appendConsoleLineToJS:[NSString stringWithFormat:@"[ERROR] Failed to start engine: %@\n", launchErr.localizedDescription]];
        self.engineTask = nil;
        return;
    }
    g_child_engine_pid = task.processIdentifier;
    [self pushHubStateToJS];

    [self.healthPollTimer invalidate];
    self.healthPollTimer = [NSTimer scheduledTimerWithTimeInterval:0.30
                                                            target:self
                                                          selector:@selector(pollEngineHealth:)
                                                          userInfo:nil
                                                           repeats:YES];
}

- (void)pollEngineHealth:(NSTimer*)timer {
    (void)timer;
    if (!self.engineTask || !self.engineTask.isRunning) {
        [self.healthPollTimer invalidate];
        self.healthPollTimer = nil;
        return;
    }
    NSURL* url = [NSURL URLWithString:[NSString stringWithFormat:@"http://127.0.0.1:%d/v1/models", self.activePort]];
    NSURLSessionConfiguration* sc = [NSURLSessionConfiguration ephemeralSessionConfiguration];
    sc.timeoutIntervalForRequest = 0.8;
    NSURLSession* session = [NSURLSession sessionWithConfiguration:sc];
    __weak MoecherAppDelegate* weakSelf = self;
    [[session dataTaskWithURL:url completionHandler:^(NSData* data, NSURLResponse* resp, NSError* err) {
        (void)data;
        NSHTTPURLResponse* http = (NSHTTPURLResponse*)resp;
        if (!err && [http isKindOfClass:[NSHTTPURLResponse class]] && http.statusCode == 200) {
            dispatch_async(dispatch_get_main_queue(), ^{
                MoecherAppDelegate* strongSelf = weakSelf;
                if (!strongSelf || strongSelf.engineReady) return;
                strongSelf.engineReady = YES;
                [strongSelf.healthPollTimer invalidate];
                strongSelf.healthPollTimer = nil;
                strongSelf.statusLineItem.title = [NSString stringWithFormat:@"● %@ (127.0.0.1:%d)", strongSelf.activeModelName, strongSelf.activePort];
                NSString* modeTag = (strongSelf.allowHostExec || strongSelf.headlessBrowsing) ? @" [HOST EXEC]"
                                  : (strongSelf.allowFileWrite ? @" [Agentic/Write]"
                                  : ((strongSelf.enableTools || strongSelf.agenticMode) ? @" [Tools]" : @""));
                strongSelf.window.title = [NSString stringWithFormat:@"MinnieTheMoEcher — %@%@ (http://127.0.0.1:%d)",
                                           strongSelf.activeModelName, modeTag, strongSelf.activePort];
                [strongSelf updateMenuBarSecurityIndicators];
                [strongSelf rebuildQuickSwitchMenu];
                [strongSelf loadActiveWorkbenchInWebView];
            });
        }
    }] resume];
    [session finishTasksAndInvalidate];
}

- (void)loadActiveWorkbenchInWebView {
    if (!self.engineReady) return;
    self.showingHub = NO;
    NSURL* url = [NSURL URLWithString:[NSString stringWithFormat:@"http://127.0.0.1:%d/", self.activePort]];
    [self.webView loadRequest:[NSURLRequest requestWithURL:url]];
}

- (void)stopEngineTask {
    [self.healthPollTimer invalidate];
    self.healthPollTimer = nil;
    if (self.enginePipe) {
        self.enginePipe.fileHandleForReading.readabilityHandler = nil;
        self.enginePipe = nil;
    }
    if (self.engineTask) {
        NSTask* t = self.engineTask;
        self.engineTask = nil;
        if (t.isRunning) {
            [t terminate];
            for (int i = 0; i < 30 && t.isRunning; ++i) {
                usleep(100000);
            }
            if (t.isRunning && t.processIdentifier > 0) {
                kill(t.processIdentifier, SIGKILL);
            }
        }
    }
    g_child_engine_pid = 0;
    self.engineReady = NO;
    self.launchedConfigSignature = @"";
    self.statusLineItem.title = @"○ Server Idle — Select a Model";
    [self updateMenuBarSecurityIndicators];
    [self rebuildQuickSwitchMenu];
}

#pragma mark - Hugging Face Model Downloader

- (void)startDownloadForModelKey:(NSString*)modelKey {
    if (self.downloadTask && self.downloadTask.isRunning) return;

    NSString* scriptPath = [[[NSBundle mainBundle] resourcePath] stringByAppendingPathComponent:@"scripts/download_model.py"];
    if (![[NSFileManager defaultManager] fileExistsAtPath:scriptPath]) {
        [self appendConsoleLineToJS:[NSString stringWithFormat:@"[ERROR] Bundled downloader missing at %@\n", scriptPath]];
        return;
    }

    NSString* pyExe = @"/usr/bin/python3";
    if (![[NSFileManager defaultManager] isExecutableFileAtPath:pyExe]) {
        pyExe = @"/opt/homebrew/bin/python3";
    }

    [self.webView evaluateJavaScript:@"document.getElementById('consolePre').textContent='';" completionHandler:nil];
    [self appendConsoleLineToJS:[NSString stringWithFormat:@">>> Downloading '%@' into %@...\n", modelKey, self.modelsDir]];

    NSTask* task = [[NSTask alloc] init];
    task.executableURL = [NSURL fileURLWithPath:@"/usr/bin/env"];
    task.currentDirectoryURL = [NSURL fileURLWithPath:self.appSupportDir];
    task.arguments = @[@"PYTHONUNBUFFERED=1", pyExe, scriptPath, @"--model", modelKey, @"--models-root", self.modelsDir];

    NSPipe* pipe = [NSPipe pipe];
    task.standardOutput = pipe;
    task.standardError = pipe;
    self.downloadPipe = pipe;
    self.downloadTask = task;

    __weak MoecherAppDelegate* weakSelf = self;
    pipe.fileHandleForReading.readabilityHandler = ^(NSFileHandle* fh) {
        NSData* chunk = [fh availableData];
        if (chunk.length == 0) return;
        NSString* s = [[NSString alloc] initWithData:chunk encoding:NSUTF8StringEncoding];
        if (s.length > 0) {
            NSString* cleaned = [s stringByReplacingOccurrencesOfString:@"\r" withString:@"\n"];
            dispatch_async(dispatch_get_main_queue(), ^{
                [weakSelf appendConsoleLineToJS:cleaned];
            });
        }
    };

    task.terminationHandler = ^(NSTask* t) {
        dispatch_async(dispatch_get_main_queue(), ^{
            MoecherAppDelegate* strongSelf = weakSelf;
            if (!strongSelf) return;
            strongSelf.downloadPipe.fileHandleForReading.readabilityHandler = nil;
            strongSelf.downloadPipe = nil;
            strongSelf.downloadTask = nil;
            [strongSelf rescanModels];
            if (t.terminationStatus == 0) {
                [strongSelf appendConsoleLineToJS:@"\n[SUCCESS] Download complete! Ready to launch above.\n"];
            } else {
                [strongSelf appendConsoleLineToJS:[NSString stringWithFormat:@"\n[Download exited with code %d]\n", t.terminationStatus]];
            }
            [strongSelf pushHubStateToJS];
        });
    };

    NSError* err = nil;
    if (![task launchAndReturnError:&err]) {
        [self appendConsoleLineToJS:[NSString stringWithFormat:@"[ERROR] Could not run python3 downloader (%@). Install Xcode Command Line Tools (`xcode-select --install`).\n", err.localizedDescription]];
        self.downloadTask = nil;
    }
    [self pushHubStateToJS];
}

- (void)stopDownloadTask {
    if (self.downloadPipe) {
        self.downloadPipe.fileHandleForReading.readabilityHandler = nil;
        self.downloadPipe = nil;
    }
    if (self.downloadTask) {
        if (self.downloadTask.isRunning) [self.downloadTask terminate];
        self.downloadTask = nil;
    }
}

#pragma mark - Menu Actions

- (void)actionShowWindow:(id)sender {
    (void)sender;
    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
}

- (void)actionShowModelHub:(id)sender {
    [self actionShowWindow:sender];
    [self showHubInWebView];
}

- (void)actionShowWorkbench:(id)sender {
    [self actionShowWindow:sender];
    if (self.engineReady) {
        [self loadActiveWorkbenchInWebView];
    } else {
        [self showHubInWebView];
    }
}

- (void)actionOpenInBrowser:(id)sender {
    (void)sender;
    if (!self.engineReady) {
        [self actionShowModelHub:nil];
        return;
    }
    NSURL* url = [NSURL URLWithString:[NSString stringWithFormat:@"http://127.0.0.1:%d/", self.activePort]];
    [[NSWorkspace sharedWorkspace] openURL:url];
}

- (void)actionReloadWebView:(id)sender {
    (void)sender;
    if (self.showingHub) {
        [self rescanModels];
        [self pushHubStateToJS];
    } else {
        [self.webView reload];
    }
}

- (void)actionChooseWorkspaceFolder:(id)sender {
    (void)sender;
    [self actionShowWindow:nil];
    NSOpenPanel* panel = [NSOpenPanel openPanel];
    panel.title = @"Choose Agentic Workspace Sandbox Directory";
    panel.canChooseDirectories = YES;
    panel.canChooseFiles = NO;
    panel.canCreateDirectories = YES;
    panel.allowsMultipleSelection = NO;
    if (self.workspaceDir.length > 0) {
        panel.directoryURL = [NSURL fileURLWithPath:self.workspaceDir];
    }
    [panel beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse result) {
        if (result != NSModalResponseOK || !panel.URL) return;
        self.workspaceDir = [panel.URL.path stringByStandardizingPath];
        [self saveState];
        [self pushHubStateToJS];
    }];
}

- (void)actionOpenWorkspaceFolder:(id)sender {
    (void)sender;
    NSString* ws = (self.workspaceDir.length > 0) ? self.workspaceDir : self.defaultWorkspaceDir;
    [[NSFileManager defaultManager] createDirectoryAtPath:ws withIntermediateDirectories:YES attributes:nil error:nil];
    [[NSWorkspace sharedWorkspace] openURL:[NSURL fileURLWithPath:ws]];
}

- (void)actionChooseModelFolder:(id)sender {
    (void)sender;
    [self actionShowWindow:nil];
    NSOpenPanel* panel = [NSOpenPanel openPanel];
    panel.title = @"Select a Model Folder or moecher_manifest.json";
    panel.canChooseDirectories = YES;
    panel.canChooseFiles = YES;
    panel.allowsMultipleSelection = NO;
    [panel beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse result) {
        if (result != NSModalResponseOK || !panel.URL) return;
        NSString* chosen = panel.URL.path;
        BOOL isDir = NO;
        [[NSFileManager defaultManager] fileExistsAtPath:chosen isDirectory:&isDir];
        NSString* dirToTrack = isDir ? chosen : [chosen stringByDeletingLastPathComponent];
        if (![self.extraModelDirs containsObject:dirToTrack]) {
            [self.extraModelDirs addObject:dirToTrack];
            [self saveState];
        }
        [self rescanModels];
        if (!isDir && [[chosen lastPathComponent] hasPrefix:@"moecher_manifest"]) {
            [self startEngineWithManifest:chosen displayName:[self displayNameForManifest:chosen]];
        } else {
            NSString* directMf = [chosen stringByAppendingPathComponent:@"moecher_manifest.json"];
            if ([self inspectManifestAtPath:directMf] != nil) {
                [self startEngineWithManifest:directMf displayName:[self displayNameForManifest:directMf]];
            } else {
                [self showHubInWebView];
            }
        }
    }];
}

- (void)actionQuickSwitchModel:(NSMenuItem*)sender {
    NSString* mf = sender.representedObject;
    if ([mf isKindOfClass:[NSString class]] && mf.length > 0) {
        [self actionShowWindow:nil];
        [self startEngineWithManifest:mf displayName:[self displayNameForManifest:mf]];
    }
}

- (void)actionOpenModelsFolder:(id)sender {
    (void)sender;
    [[NSWorkspace sharedWorkspace] openURL:[NSURL fileURLWithPath:self.modelsDir]];
}

- (void)actionOpenLogFile:(id)sender {
    (void)sender;
    if (![[NSFileManager defaultManager] fileExistsAtPath:self.logFilePath]) {
        [@"" writeToFile:self.logFilePath atomically:YES encoding:NSUTF8StringEncoding error:nil];
    }
    [[NSWorkspace sharedWorkspace] openURL:[NSURL fileURLWithPath:self.logFilePath]];
}

- (void)actionStopServer:(id)sender {
    (void)sender;
    [self stopEngineTask];
    [self showHubInWebView];
}

- (void)actionInstallCLI:(id)sender {
    (void)sender;
    NSString* targetExe = [self bundledEngineExecutablePath];
    NSString* localBin = [NSHomeDirectory() stringByAppendingPathComponent:@".local/bin"];
    [[NSFileManager defaultManager] createDirectoryAtPath:localBin withIntermediateDirectories:YES attributes:nil error:nil];
    NSString* linkPath = [localBin stringByAppendingPathComponent:@"moecher"];
    [[NSFileManager defaultManager] removeItemAtPath:linkPath error:nil];
    NSError* err = nil;
    BOOL ok = [[NSFileManager defaultManager] createSymbolicLinkAtPath:linkPath withDestinationPath:targetExe error:&err];
    NSAlert* alert = [[NSAlert alloc] init];
    if (ok) {
        alert.messageText = @"Installed 'moecher' CLI Symlink";
        alert.informativeText = [NSString stringWithFormat:@"Linked:\n%@\n→ %@\n\nMake sure ~/.local/bin is in your shell PATH.", linkPath, targetExe];
    } else {
        alert.messageText = @"Could Not Create CLI Symlink";
        alert.informativeText = err.localizedDescription ?: @"Unknown error";
    }
    [alert runModal];
}

@end

int main(int argc, const char* argv[]) {
    (void)argc; (void)argv;
    @autoreleasepool {
        NSApplication* app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        MoecherAppDelegate* delegate = [[MoecherAppDelegate alloc] init];
        app.delegate = delegate;
        [app run];
    }
    return 0;
}
