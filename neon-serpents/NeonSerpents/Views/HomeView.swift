import SwiftUI

struct HomeView: View {
    @AppStorage(StatsStore.gamesKey) private var games = 0
    @AppStorage(StatsStore.winsKey) private var wins = 0
    @AppStorage(StatsStore.bestKey) private var bestTurns = 0
    @AppStorage("themeID") private var themeID = BoardTheme.neonNoir.id

    @State private var showSetup = false
    @State private var showSettings = false
    @State private var appear = false

    private var theme: BoardTheme { BoardTheme.named(themeID) }

    var body: some View {
        NavigationStack {
            ZStack {
                AmbientBackground(theme: theme)

                VStack(spacing: 0) {
                    HStack {
                        Spacer()
                        IconButton(systemName: "gearshape.fill") { showSettings = true }
                    }
                    .padding(.horizontal, 20)

                    Spacer()

                    heroBoard
                        .padding(.bottom, 28)

                    title

                    Spacer()

                    statsRow
                        .padding(.horizontal, 24)
                        .padding(.bottom, 24)

                    Button {
                        SoundManager.shared.play(.tap)
                        Haptics.tap()
                        showSetup = true
                    } label: {
                        Label("Play", systemImage: "play.fill")
                    }
                    .buttonStyle(NeonButtonStyle(colors: [theme.accentColor, Color(theme.finish)]))
                    .padding(.horizontal, 32)
                    .padding(.bottom, 24)
                }
                .opacity(appear ? 1 : 0)
                .offset(y: appear ? 0 : 20)
            }
            .navigationDestination(isPresented: $showSetup) { SetupView() }
            .sheet(isPresented: $showSettings) { SettingsView() }
            .onAppear {
                SoundManager.shared.startMusic()
                withAnimation(.easeOut(duration: 0.8)) { appear = true }
            }
        }
        .tint(theme.accentColor)
    }

    private var heroBoard: some View {
        TimelineView(.animation) { timeline in
            let t = timeline.date.timeIntervalSinceReferenceDate
            Image(uiImage: BoardRenderer.image(board: .classic, theme: theme, scale: 0.6))
                .resizable()
                .aspectRatio(1, contentMode: .fit)
                .frame(width: 230, height: 230)
                .clipShape(RoundedRectangle(cornerRadius: 26, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 26, style: .continuous)
                    .strokeBorder(.white.opacity(0.2), lineWidth: 1))
                .rotation3DEffect(.degrees(48), axis: (x: 1, y: 0, z: 0), perspective: 0.55)
                .rotationEffect(.degrees(sin(t / 3) * 4 - 8))
                .offset(y: sin(t / 1.8) * 6)
                .shadow(color: theme.accentColor.opacity(0.45), radius: 30, y: 20)
        }
        .frame(height: 200)
        .accessibilityHidden(true)
    }

    private var title: some View {
        VStack(spacing: 6) {
            Text("NEON")
                .font(.display(56, weight: .black))
                .kerning(10)
                .foregroundStyle(LinearGradient(colors: [.white, theme.accentColor], startPoint: .top, endPoint: .bottom))
                .shadow(color: theme.accentColor.opacity(0.8), radius: 18)
            Text("SERPENTS")
                .font(.display(30, weight: .heavy))
                .kerning(8)
                .foregroundStyle(Color(theme.finish))
                .shadow(color: Color(theme.finish).opacity(0.7), radius: 12)
            Text("Snakes & ladders, after dark")
                .font(.system(size: 15, weight: .medium, design: .rounded))
                .foregroundStyle(.white.opacity(0.6))
                .padding(.top, 6)
        }
        .accessibilityElement(children: .combine)
    }

    private var statsRow: some View {
        GlassCard(padding: 16) {
            HStack {
                stat(value: "\(games)", label: "Games")
                Divider().frame(height: 32).overlay(.white.opacity(0.15))
                stat(value: "\(wins)", label: "Wins")
                Divider().frame(height: 32).overlay(.white.opacity(0.15))
                stat(value: games == 0 ? "—" : "\(Int((Double(wins) / Double(games) * 100).rounded()))%", label: "Win rate")
                Divider().frame(height: 32).overlay(.white.opacity(0.15))
                stat(value: bestTurns == 0 ? "—" : "\(bestTurns)", label: "Best rolls")
            }
        }
    }

    private func stat(value: String, label: String) -> some View {
        VStack(spacing: 2) {
            Text(value)
                .font(.display(22, weight: .heavy))
                .foregroundStyle(.white)
                .monospacedDigit()
            Text(label)
                .font(.system(size: 11, weight: .semibold, design: .rounded))
                .foregroundStyle(.white.opacity(0.5))
        }
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .combine)
    }
}
