import SwiftUI

struct SetupView: View {
    @Environment(\.dismiss) private var dismiss

    @AppStorage("playerName") private var playerName = ""
    @AppStorage("playerColor") private var playerColor = 0
    @AppStorage("opponents") private var opponents = 2
    @AppStorage("boardID") private var boardID = BoardLayout.classic.id
    @AppStorage("randomSeed") private var randomSeed = 2026
    @AppStorage("themeID") private var themeID = BoardTheme.neonNoir.id
    @AppStorage("finishRule") private var finishRuleRaw = FinishRule.bounce.rawValue
    @AppStorage("sixExtraTurn") private var sixExtraTurn = true
    @AppStorage("threeSixesForfeit") private var threeSixesForfeit = true

    @State private var game: GameConfig?

    private static let randomID = "random"

    private var theme: BoardTheme { BoardTheme.named(themeID) }

    private var randomBoard: BoardLayout {
        BoardLayout.random(seed: UInt64(truncatingIfNeeded: randomSeed))
    }

    private var selectedBoard: BoardLayout {
        if boardID == Self.randomID { return randomBoard }
        return BoardLayout.presets.first { $0.id == boardID } ?? .classic
    }

    private var rules: GameRules {
        GameRules(finishRule: FinishRule(rawValue: finishRuleRaw) ?? .bounce,
                  sixGivesExtraTurn: sixExtraTurn,
                  threeSixesForfeit: threeSixesForfeit)
    }

    var body: some View {
        ZStack {
            AmbientBackground(theme: theme)

            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    header
                    playerSection
                    opponentSection
                    boardSection
                    themeSection
                    rulesSection
                }
                .padding(.horizontal, 18)
                .padding(.bottom, 110)
            }
            .scrollIndicators(.hidden)

            VStack {
                Spacer()
                Button {
                    SoundManager.shared.play(.tap)
                    Haptics.tap()
                    game = GameConfig.make(playerName: playerName, playerColor: playerColor,
                                           opponents: opponents, board: selectedBoard,
                                           theme: theme, rules: rules)
                } label: {
                    Label("Start game", systemImage: "die.face.5.fill")
                }
                .buttonStyle(NeonButtonStyle(colors: [theme.accentColor, Color(theme.finish)]))
                .padding(.horizontal, 24)
                .padding(.bottom, 12)
                .background(
                    LinearGradient(colors: [.clear, Color(theme.backgroundBottom)], startPoint: .top, endPoint: .bottom)
                        .frame(height: 140)
                        .allowsHitTesting(false),
                    alignment: .bottom
                )
            }
        }
        .navigationBarBackButtonHidden()
        .fullScreenCover(item: $game) { config in
            GameView(config: config)
        }
    }

    // MARK: - Sections

    private var header: some View {
        HStack {
            IconButton(systemName: "chevron.left") { dismiss() }
            Spacer()
            Text("New game")
                .font(.display(22, weight: .bold))
                .foregroundStyle(.white)
            Spacer()
            Color.clear.frame(width: 42, height: 42)
        }
        .padding(.top, 4)
    }

    private var playerSection: some View {
        GlassCard {
            VStack(alignment: .leading, spacing: 14) {
                SectionLabel(text: "You")
                TextField("", text: $playerName, prompt: Text("Your name").foregroundStyle(.white.opacity(0.35)))
                    .font(.display(20, weight: .semibold))
                    .foregroundStyle(.white)
                    .textInputAutocapitalization(.words)
                    .autocorrectionDisabled()
                    .submitLabel(.done)
                    .padding(.vertical, 12)
                    .padding(.horizontal, 14)
                    .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(.white.opacity(0.06)))
                    .onChange(of: playerName) { _, newValue in
                        if newValue.count > 12 { playerName = String(newValue.prefix(12)) }
                    }

                HStack(spacing: 0) {
                    ForEach(TokenPalette.colors.indices, id: \.self) { index in
                        let color = Color(TokenPalette.color(index))
                        Button {
                            Haptics.tap()
                            withAnimation(.spring(response: 0.3, dampingFraction: 0.6)) { playerColor = index }
                        } label: {
                            ZStack {
                                Circle()
                                    .strokeBorder(color, lineWidth: 2)
                                    .frame(width: 44, height: 44)
                                    .opacity(playerColor == index ? 1 : 0)
                                    .scaleEffect(playerColor == index ? 1 : 0.6)
                                TokenDot(color: color, size: 30)
                            }
                            .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Token color \(index + 1)")
                        .accessibilityAddTraits(playerColor == index ? .isSelected : [])
                    }
                }
            }
        }
    }

    private var opponentSection: some View {
        GlassCard {
            VStack(alignment: .leading, spacing: 14) {
                SectionLabel(text: "Opponents")
                HStack(spacing: 10) {
                    ForEach(1...3, id: \.self) { count in
                        let selected = opponents == count
                        Button {
                            Haptics.tap()
                            withAnimation(.snappy) { opponents = count }
                        } label: {
                            VStack(spacing: 6) {
                                HStack(spacing: -6) {
                                    ForEach(0..<count, id: \.self) { _ in
                                        Image(systemName: "person.fill")
                                            .font(.system(size: 14, weight: .bold))
                                    }
                                }
                                Text(count == 1 ? "1 rival" : "\(count) rivals")
                                    .font(.system(size: 13, weight: .semibold, design: .rounded))
                            }
                            .foregroundStyle(selected ? .black : .white.opacity(0.8))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 14)
                            .background(RoundedRectangle(cornerRadius: 14, style: .continuous)
                                .fill(selected ? AnyShapeStyle(theme.accentColor) : AnyShapeStyle(Color.white.opacity(0.06))))
                            .shadow(color: selected ? theme.accentColor.opacity(0.5) : .clear, radius: 10)
                        }
                        .buttonStyle(.plain)
                    }
                }
                let config = GameConfig.make(playerName: playerName, playerColor: playerColor, opponents: opponents,
                                             board: .classic, theme: theme, rules: rules)
                HStack(spacing: 14) {
                    ForEach(config.players.filter { !$0.isHuman }) { rival in
                        HStack(spacing: 6) {
                            TokenDot(color: Color(TokenPalette.color(rival.colorIndex)), size: 14)
                            Text(rival.name)
                                .font(.system(size: 14, weight: .semibold, design: .rounded))
                                .foregroundStyle(.white.opacity(0.75))
                        }
                    }
                }
            }
        }
    }

    private var boardSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            SectionLabel(text: "Board").padding(.leading, 6)
            ScrollView(.horizontal) {
                HStack(spacing: 12) {
                    ForEach(BoardLayout.presets) { board in
                        BoardCard(board: board, theme: theme, selected: boardID == board.id) {
                            Haptics.tap()
                            withAnimation(.snappy) { boardID = board.id }
                        }
                    }
                    BoardCard(board: randomBoard, theme: theme, selected: boardID == Self.randomID,
                              onShuffle: {
                                  Haptics.diceLand()
                                  SoundManager.shared.play(.diceLand)
                                  withAnimation(.snappy) {
                                      randomSeed = Int.random(in: 1...999_999)
                                      boardID = Self.randomID
                                  }
                              }) {
                        Haptics.tap()
                        withAnimation(.snappy) { boardID = Self.randomID }
                    }
                }
                .padding(.horizontal, 2)
                .padding(.vertical, 8)
            }
            .scrollIndicators(.hidden)
        }
    }

    private var themeSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            SectionLabel(text: "Theme").padding(.leading, 6)
            ScrollView(.horizontal) {
                HStack(spacing: 10) {
                    ForEach(BoardTheme.all) { option in
                        let selected = option.id == themeID
                        Button {
                            Haptics.tap()
                            withAnimation(.easeInOut(duration: 0.35)) { themeID = option.id }
                        } label: {
                            HStack(spacing: 8) {
                                Circle()
                                    .fill(AngularGradient(colors: [Color(option.accent), Color(option.finish),
                                                                   Color(option.ladder), Color(option.accent)],
                                                          center: .center))
                                    .frame(width: 22, height: 22)
                                Text(option.name)
                                    .font(.system(size: 14, weight: .semibold, design: .rounded))
                                    .foregroundStyle(.white)
                            }
                            .padding(.vertical, 10)
                            .padding(.horizontal, 14)
                            .background(Capsule().fill(.white.opacity(selected ? 0.14 : 0.05)))
                            .overlay(Capsule().strokeBorder(selected ? Color(option.accent) : .white.opacity(0.1),
                                                            lineWidth: selected ? 1.5 : 1))
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 2)
            }
            .scrollIndicators(.hidden)
        }
    }

    private var rulesSection: some View {
        GlassCard {
            VStack(alignment: .leading, spacing: 14) {
                SectionLabel(text: "Rules")
                Picker("Finish", selection: $finishRuleRaw) {
                    ForEach(FinishRule.allCases) { rule in
                        Text(rule.title).tag(rule.rawValue)
                    }
                }
                .pickerStyle(.segmented)
                Text((FinishRule(rawValue: finishRuleRaw) ?? .bounce).explanation)
                    .font(.system(size: 13, weight: .medium, design: .rounded))
                    .foregroundStyle(.white.opacity(0.55))

                Divider().overlay(.white.opacity(0.1))

                Toggle(isOn: $sixExtraTurn) {
                    ruleLabel("Six rolls again", detail: "Rolling a 6 gives another turn")
                }
                Toggle(isOn: $threeSixesForfeit) {
                    ruleLabel("Three sixes lose the turn", detail: "Keeps lucky streaks in check")
                }
                .disabled(!sixExtraTurn)
                .opacity(sixExtraTurn ? 1 : 0.45)
            }
            .tint(theme.accentColor)
        }
    }

    private func ruleLabel(_ title: String, detail: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.system(size: 16, weight: .semibold, design: .rounded))
                .foregroundStyle(.white)
            Text(detail)
                .font(.system(size: 13, weight: .medium, design: .rounded))
                .foregroundStyle(.white.opacity(0.5))
        }
    }
}

// MARK: - Board card

struct BoardCard: View {
    let board: BoardLayout
    let theme: BoardTheme
    let selected: Bool
    var onShuffle: (() -> Void)?
    let onSelect: () -> Void

    @State private var image: UIImage?

    var body: some View {
        Button(action: onSelect) {
            VStack(alignment: .leading, spacing: 10) {
                ZStack(alignment: .topTrailing) {
                    Group {
                        if let image {
                            Image(uiImage: image).resizable().aspectRatio(1, contentMode: .fit)
                        } else {
                            RoundedRectangle(cornerRadius: 14).fill(Color(theme.boardBase))
                                .aspectRatio(1, contentMode: .fit)
                        }
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))

                    if let onShuffle {
                        Button(action: onShuffle) {
                            Image(systemName: "shuffle")
                                .font(.system(size: 14, weight: .bold))
                                .foregroundStyle(.black)
                                .frame(width: 34, height: 34)
                                .background(Circle().fill(theme.accentColor))
                                .shadow(color: theme.accentColor, radius: 8)
                        }
                        .padding(8)
                        .accessibilityLabel("Shuffle board")
                    }
                }
                VStack(alignment: .leading, spacing: 3) {
                    Text(onShuffle == nil ? board.name : "Random")
                        .font(.display(16, weight: .bold))
                        .foregroundStyle(.white)
                    Text("\(board.snakes.count) snakes · \(board.ladders.count) ladders")
                        .font(.system(size: 12, weight: .medium, design: .rounded))
                        .foregroundStyle(.white.opacity(0.55))
                }
            }
            .padding(10)
            .frame(width: 168)
            .background(RoundedRectangle(cornerRadius: 20, style: .continuous).fill(.white.opacity(selected ? 0.12 : 0.04)))
            .overlay(RoundedRectangle(cornerRadius: 20, style: .continuous)
                .strokeBorder(selected ? theme.accentColor : .white.opacity(0.1), lineWidth: selected ? 2 : 1))
            .shadow(color: selected ? theme.accentColor.opacity(0.45) : .clear, radius: 14)
            .scaleEffect(selected ? 1 : 0.97)
        }
        .buttonStyle(.plain)
        .task(id: "\(board.id)-\(theme.id)") {
            let board = board, theme = theme
            let rendered = await Task.detached(priority: .userInitiated) {
                BoardRenderer.image(board: board, theme: theme, scale: 0.4)
            }.value
            withAnimation(.easeIn(duration: 0.2)) { image = rendered }
        }
    }
}
