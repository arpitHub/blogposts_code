import SpriteKit
import SwiftUI

struct GameView: View {
    @Environment(\.dismiss) private var dismiss
    @StateObject private var model: GameViewModel
    @State private var confirmQuit = false

    init(config: GameConfig) {
        _model = StateObject(wrappedValue: GameViewModel(config: config))
    }

    private var theme: BoardTheme { model.config.theme }

    var body: some View {
        ZStack {
            AmbientBackground(theme: theme)

            VStack(spacing: 16) {
                topBar
                playerStrip
                board
                Spacer(minLength: 0)
                controls
            }
            .padding(.horizontal, 16)
            .padding(.bottom, 8)

            bannerLayer

            if let winner = model.winner {
                WinOverlay(winner: winner, standings: model.players, theme: theme,
                           onRematch: { model.rematch() },
                           onHome: { dismiss() })
                    .transition(.opacity.combined(with: .scale(scale: 0.96)))
            }
        }
        .animation(.easeInOut(duration: 0.4), value: model.winner?.id)
        .onAppear {
            model.start()
            SoundManager.shared.startMusic()
        }
        .onDisappear { model.stop() }
        .alert("Leave this game?", isPresented: $confirmQuit) {
            Button("Keep playing", role: .cancel) {}
            Button("Leave", role: .destructive) { dismiss() }
        } message: {
            Text("Progress in this game will be lost.")
        }
        .statusBarHidden(false)
    }

    // MARK: - Sections

    private var topBar: some View {
        HStack {
            IconButton(systemName: "xmark") {
                if model.winner == nil { confirmQuit = true } else { dismiss() }
            }
            Spacer()
            VStack(spacing: 2) {
                Text(model.config.board.name)
                    .font(.display(18, weight: .bold))
                    .foregroundStyle(.white)
                Text(theme.name.uppercased())
                    .font(.system(size: 11, weight: .bold, design: .rounded))
                    .kerning(2)
                    .foregroundStyle(theme.accentColor.opacity(0.8))
            }
            Spacer()
            SoundToggle()
        }
        .padding(.top, 4)
    }

    private var playerStrip: some View {
        HStack(spacing: 8) {
            ForEach(Array(model.players.enumerated()), id: \.element.id) { index, player in
                PlayerChip(player: player,
                           isActive: index == model.activeIndex && model.winner == nil,
                           accent: theme.accentColor)
            }
        }
    }

    private var board: some View {
        SpriteView(scene: model.scene, options: [.allowsTransparency])
            .aspectRatio(1, contentMode: .fit)
            .clipShape(RoundedRectangle(cornerRadius: 22, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 22, style: .continuous)
                    .strokeBorder(LinearGradient(colors: [theme.accentColor.opacity(0.6), .white.opacity(0.05),
                                                          Color(theme.finish).opacity(0.5)],
                                                 startPoint: .topLeading, endPoint: .bottomTrailing),
                                  lineWidth: 1.5)
            )
            .shadow(color: theme.accentColor.opacity(0.25), radius: 24)
            .shadow(color: .black.opacity(0.6), radius: 16, y: 10)
            .accessibilityLabel(boardAccessibilityLabel)
    }

    private var boardAccessibilityLabel: String {
        model.players.map { "\($0.name) on square \($0.position)" }.joined(separator: ", ")
    }

    private var controls: some View {
        VStack(spacing: 6) {
            Text(model.statusText)
                .font(.display(17, weight: .semibold))
                .foregroundStyle(.white.opacity(0.85))
                .contentTransition(.opacity)
                .animation(.easeInOut(duration: 0.2), value: model.statusText)

            Button {
                model.rollTapped()
            } label: {
                DiceView(value: model.diceValue,
                         rolling: model.isRolling,
                         enabled: model.canRoll,
                         accent: Color(TokenPalette.color(model.activePlayer.colorIndex)))
            }
            .buttonStyle(.plain)
            .disabled(!model.canRoll)
        }
    }

    private var bannerLayer: some View {
        VStack {
            if let banner = model.banner {
                BannerView(banner: banner, theme: theme)
                    .transition(.move(edge: .top).combined(with: .opacity))
                    .id(banner.id)
            }
            Spacer()
        }
        .padding(.top, 60)
        .allowsHitTesting(false)
    }
}

// MARK: - Pieces

struct PlayerChip: View {
    let player: Player
    let isActive: Bool
    let accent: Color

    var body: some View {
        let color = Color(TokenPalette.color(player.colorIndex))
        VStack(spacing: 6) {
            HStack(spacing: 6) {
                TokenDot(color: color, size: 14)
                Text(player.name)
                    .font(.system(size: 13, weight: .semibold, design: .rounded))
                    .foregroundStyle(.white.opacity(isActive ? 1 : 0.7))
                    .lineLimit(1)
                    .minimumScaleFactor(0.7)
                if !player.isHuman {
                    Image(systemName: "cpu")
                        .font(.system(size: 9, weight: .bold))
                        .foregroundStyle(.white.opacity(0.4))
                }
            }
            Text(player.position == 0 ? "—" : "\(player.position)")
                .font(.display(22, weight: .heavy))
                .monospacedDigit()
                .foregroundStyle(isActive ? color : .white.opacity(0.85))
                .contentTransition(.numericText())
                .animation(.snappy, value: player.position)
        }
        .padding(.vertical, 10)
        .frame(maxWidth: .infinity)
        .background(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .fill(.white.opacity(isActive ? 0.1 : 0.04))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .strokeBorder(isActive ? color.opacity(0.9) : .white.opacity(0.08), lineWidth: isActive ? 1.5 : 1)
        )
        .shadow(color: isActive ? color.opacity(0.45) : .clear, radius: 12)
        .scaleEffect(isActive ? 1.03 : 1)
        .animation(.spring(response: 0.35, dampingFraction: 0.7), value: isActive)
        .accessibilityElement(children: .combine)
    }
}

struct BannerView: View {
    let banner: Banner
    let theme: BoardTheme

    private var tint: Color {
        switch banner.style {
        case .ladder: return Color(theme.ladder)
        case .snake: return Color(hex: 0xFF3B5C)
        case .info: return theme.accentColor
        }
    }

    private var icon: String {
        switch banner.style {
        case .ladder: return "arrow.up.forward"
        case .snake: return "arrow.down.right"
        case .info: return "sparkles"
        }
    }

    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: icon)
                .font(.system(size: 15, weight: .black))
                .foregroundStyle(.black)
                .frame(width: 30, height: 30)
                .background(Circle().fill(tint))
            VStack(alignment: .leading, spacing: 1) {
                Text(banner.title)
                    .font(.display(17, weight: .heavy))
                    .foregroundStyle(.white)
                Text(banner.detail)
                    .font(.system(size: 13, weight: .semibold, design: .rounded))
                    .foregroundStyle(.white.opacity(0.7))
            }
        }
        .padding(.leading, 10)
        .padding(.trailing, 20)
        .padding(.vertical, 10)
        .background(.ultraThinMaterial, in: Capsule())
        .overlay(Capsule().strokeBorder(tint.opacity(0.7), lineWidth: 1))
        .shadow(color: tint.opacity(0.5), radius: 16)
    }
}

struct SoundToggle: View {
    @AppStorage(SettingsKey.sfx) private var sfx = true
    @AppStorage(SettingsKey.music) private var music = true

    var body: some View {
        IconButton(systemName: sfx || music ? "speaker.wave.2.fill" : "speaker.slash.fill") {
            let on = !(sfx || music)
            sfx = on
            music = on
            SoundManager.shared.refreshMusic()
        }
    }
}

struct WinOverlay: View {
    let winner: Player
    let standings: [Player]
    let theme: BoardTheme
    let onRematch: () -> Void
    let onHome: () -> Void

    @State private var appear = false

    var body: some View {
        let color = Color(TokenPalette.color(winner.colorIndex))
        let ranked = standings.sorted { lhs, rhs in
            if lhs.id == winner.id { return true }
            if rhs.id == winner.id { return false }
            return lhs.position > rhs.position
        }

        ZStack {
            Color.black.opacity(0.55).ignoresSafeArea()

            VStack(spacing: 22) {
                ZStack {
                    Circle()
                        .fill(RadialGradient(colors: [color.opacity(0.6), .clear], center: .center,
                                             startRadius: 0, endRadius: 90))
                        .frame(width: 180, height: 180)
                        .scaleEffect(appear ? 1.1 : 0.6)
                    Image(systemName: winner.isHuman ? "crown.fill" : "flag.checkered")
                        .font(.system(size: 56, weight: .bold))
                        .foregroundStyle(LinearGradient(colors: [.white, color], startPoint: .top, endPoint: .bottom))
                        .shadow(color: color, radius: 16)
                        .scaleEffect(appear ? 1 : 0.3)
                        .rotationEffect(.degrees(appear ? 0 : -25))
                }
                .frame(height: 140)

                VStack(spacing: 6) {
                    Text(winner.isHuman ? "Victory" : "\(winner.name) wins")
                        .font(.display(40, weight: .black))
                        .foregroundStyle(.white)
                    Text(winner.isHuman ? "You climbed to the top." : "So close. Run it back?")
                        .font(.system(size: 16, weight: .medium, design: .rounded))
                        .foregroundStyle(.white.opacity(0.7))
                }

                GlassCard(padding: 14) {
                    VStack(spacing: 10) {
                        ForEach(Array(ranked.enumerated()), id: \.element.id) { place, player in
                            HStack {
                                Text("\(place + 1)")
                                    .font(.display(16, weight: .heavy))
                                    .foregroundStyle(.white.opacity(0.5))
                                    .frame(width: 22)
                                TokenDot(color: Color(TokenPalette.color(player.colorIndex)), size: 16)
                                Text(player.name)
                                    .font(.system(size: 16, weight: .semibold, design: .rounded))
                                    .foregroundStyle(.white)
                                Spacer()
                                Text("\(player.position)")
                                    .font(.display(16, weight: .bold))
                                    .monospacedDigit()
                                    .foregroundStyle(.white.opacity(0.8))
                            }
                        }
                    }
                }

                VStack(spacing: 12) {
                    Button("Rematch", action: onRematch)
                        .buttonStyle(NeonButtonStyle(colors: [color, Color(theme.finish)]))
                    Button("Home", action: onHome)
                        .buttonStyle(GhostButtonStyle())
                }
            }
            .padding(28)
            .frame(maxWidth: 420)
            .opacity(appear ? 1 : 0)
            .offset(y: appear ? 0 : 30)
        }
        .onAppear {
            withAnimation(.spring(response: 0.6, dampingFraction: 0.65).delay(0.5)) { appear = true }
        }
    }
}
