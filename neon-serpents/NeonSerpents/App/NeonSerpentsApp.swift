import SwiftUI

@main
struct NeonSerpentsApp: App {
    @Environment(\.scenePhase) private var scenePhase

    init() {
        SettingsKey.registerDefaults()
    }

    var body: some Scene {
        WindowGroup {
            HomeView()
                .preferredColorScheme(.dark)
        }
        .onChange(of: scenePhase) { _, phase in
            switch phase {
            case .active: SoundManager.shared.refreshMusic()
            case .background: SoundManager.shared.stopMusic()
            default: break
            }
        }
    }
}
