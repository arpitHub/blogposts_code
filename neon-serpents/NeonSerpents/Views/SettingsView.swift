import SwiftUI

struct SettingsView: View {
    @Environment(\.dismiss) private var dismiss
    @AppStorage(SettingsKey.music) private var music = true
    @AppStorage(SettingsKey.sfx) private var sfx = true
    @AppStorage(SettingsKey.haptics) private var haptics = true
    @AppStorage("themeID") private var themeID = BoardTheme.neonNoir.id
    @State private var confirmReset = false

    private var theme: BoardTheme { BoardTheme.named(themeID) }

    var body: some View {
        NavigationStack {
            ZStack {
                theme.backgroundGradient.ignoresSafeArea()
                ScrollView {
                    VStack(spacing: 18) {
                        GlassCard {
                            VStack(alignment: .leading, spacing: 16) {
                                SectionLabel(text: "Sound & feel")
                                Toggle("Music", isOn: $music)
                                    .onChange(of: music) { _, _ in SoundManager.shared.refreshMusic() }
                                Toggle("Sound effects", isOn: $sfx)
                                Toggle("Haptics", isOn: $haptics)
                            }
                            .font(.system(size: 17, weight: .semibold, design: .rounded))
                            .foregroundStyle(.white)
                        }

                        GlassCard {
                            VStack(alignment: .leading, spacing: 14) {
                                SectionLabel(text: "Stats")
                                Button(role: .destructive) { confirmReset = true } label: {
                                    Label("Reset stats", systemImage: "arrow.counterclockwise")
                                        .font(.system(size: 17, weight: .semibold, design: .rounded))
                                }
                            }
                        }

                        GlassCard {
                            VStack(alignment: .leading, spacing: 8) {
                                SectionLabel(text: "About")
                                Text("Neon Serpents 1.0")
                                    .font(.system(size: 17, weight: .semibold, design: .rounded))
                                    .foregroundStyle(.white)
                                Text("Every board, sound and effect is generated on the device.")
                                    .font(.system(size: 14, weight: .medium, design: .rounded))
                                    .foregroundStyle(.white.opacity(0.6))
                            }
                        }
                    }
                    .padding(18)
                    .tint(theme.accentColor)
                }
            }
            .navigationTitle("Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbarColorScheme(.dark, for: .navigationBar)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }.fontWeight(.semibold)
                }
            }
            .confirmationDialog("Reset all stats?", isPresented: $confirmReset, titleVisibility: .visible) {
                Button("Reset", role: .destructive) { StatsStore.reset() }
            }
        }
        .presentationDetents([.medium, .large])
        .presentationBackground(.clear)
    }
}
