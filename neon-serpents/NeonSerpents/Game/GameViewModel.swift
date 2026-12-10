import SwiftUI
import UIKit

struct GameConfig: Identifiable {
    let id = UUID()
    var players: [Player]
    var board: BoardLayout
    var theme: BoardTheme
    var rules: GameRules

    static let opponentNames = ["Viper", "Nova", "Onyx"]

    static func make(playerName: String, playerColor: Int, opponents: Int,
                     board: BoardLayout, theme: BoardTheme, rules: GameRules) -> GameConfig {
        let name = playerName.trimmingCharacters(in: .whitespaces)
        var players = [Player(id: 0, name: name.isEmpty ? "You" : name, colorIndex: playerColor, isHuman: true)]
        let freeColors = TokenPalette.colors.indices.filter { $0 != playerColor }
        for i in 0..<max(1, min(3, opponents)) {
            players.append(Player(id: i + 1, name: opponentNames[i], colorIndex: freeColors[i], isHuman: false))
        }
        return GameConfig(players: players, board: board, theme: theme, rules: rules)
    }
}

struct Banner: Identifiable, Equatable {
    enum Style { case ladder, snake, info }
    let id = UUID()
    let title: String
    let detail: String
    let style: Style
}

@MainActor
final class GameViewModel: ObservableObject {
    let config: GameConfig
    let scene: BoardScene

    @Published private(set) var players: [Player]
    @Published private(set) var activeIndex = 0
    @Published private(set) var diceValue = 6
    @Published private(set) var isRolling = false
    @Published private(set) var isMoving = false
    @Published private(set) var winner: Player?
    @Published private(set) var lastRoll: Int?
    @Published var banner: Banner?

    private var engine: GameEngine
    private var turnTask: Task<Void, Never>?
    private var bannerTask: Task<Void, Never>?
    private let sound = SoundManager.shared

    init(config: GameConfig) {
        self.config = config
        engine = GameEngine(board: config.board, rules: config.rules, players: config.players)
        players = engine.players
        scene = BoardScene(board: config.board, theme: config.theme,
                           playerColors: config.players.map { TokenPalette.color($0.colorIndex) })
        scene.onEvent = { [weak self] event in self?.handle(event) }
    }

    var activePlayer: Player { players[activeIndex] }

    var canRoll: Bool {
        winner == nil && !isRolling && !isMoving && activePlayer.isHuman
    }

    var statusText: String {
        if let winner { return winner.isHuman ? "You reached 100!" : "\(winner.name) reached 100" }
        if isRolling { return activePlayer.isHuman ? "Rolling…" : "\(activePlayer.name) is rolling…" }
        if isMoving { return "\(activePlayer.isHuman ? "You" : activePlayer.name) moving…" }
        return activePlayer.isHuman ? "Your turn · tap the die" : "\(activePlayer.name)'s turn"
    }

    func start() {
        scene.setActivePlayer(activeIndex)
        Haptics.prepare()
        scheduleComputerTurnIfNeeded()
    }

    func stop() {
        turnTask?.cancel()
        bannerTask?.cancel()
    }

    func rollTapped() {
        guard canRoll else { return }
        turnTask = Task { await runTurn() }
    }

    func rematch() {
        stop()
        engine = GameEngine(board: config.board, rules: config.rules, players: config.players)
        players = engine.players
        activeIndex = 0
        winner = nil
        lastRoll = nil
        banner = nil
        isRolling = false
        isMoving = false
        scene.reset()
        start()
    }

    // MARK: - Turn flow

    private func runTurn() async {
        isRolling = true
        sound.play(.diceRoll)

        let roll = Int.random(in: 1...6)
        for tick in 0..<10 {
            var face = Int.random(in: 1...6)
            if face == diceValue { face = face % 6 + 1 }
            diceValue = face
            Haptics.diceTick()
            try? await Task.sleep(nanoseconds: UInt64(45_000_000 + tick * 9_000_000))
            if Task.isCancelled { return }
        }
        diceValue = roll
        lastRoll = roll
        sound.play(.diceLand)
        Haptics.diceLand()
        isRolling = false

        try? await Task.sleep(nanoseconds: 250_000_000)
        if Task.isCancelled { return }

        isMoving = true
        let result = engine.play(roll: roll)
        await scene.animate(result)
        if Task.isCancelled { return }
        isMoving = false

        players = engine.players
        if result.isWin {
            finish(winnerIndex: result.playerIndex)
            return
        }

        if result.forfeited {
            showBanner(Banner(title: "Three sixes", detail: "Turn lost", style: .info))
        } else if result.extraTurn {
            showBanner(Banner(title: "Six!", detail: "Roll again", style: .info))
        } else if result.blocked {
            showBanner(Banner(title: "Too far", detail: "Need exactly \(BoardLayout.finalSquare - result.start)", style: .info))
        }

        activeIndex = engine.currentIndex
        scene.setActivePlayer(activeIndex)
        scheduleComputerTurnIfNeeded()
    }

    private func scheduleComputerTurnIfNeeded() {
        guard winner == nil, !activePlayer.isHuman else { return }
        turnTask = Task {
            try? await Task.sleep(nanoseconds: 750_000_000)
            if Task.isCancelled { return }
            await runTurn()
        }
    }

    private func finish(winnerIndex: Int) {
        let player = engine.players[winnerIndex]
        winner = player
        scene.setActivePlayer(nil)
        scene.celebrate(playerIndex: winnerIndex,
                        colors: config.players.map { TokenPalette.color($0.colorIndex) })
        sound.play(player.isHuman ? .win : .lose)
        if player.isHuman { Haptics.win() }
        StatsStore.record(won: player.isHuman, rolls: engine.rollCounts[winnerIndex])
    }

    // MARK: - Scene events

    private func handle(_ event: SceneEvent) {
        switch event {
        case .step:
            sound.play(.step, volume: 0.8)
            Haptics.step()
        case .ladder(let jump):
            sound.play(.ladder)
            Haptics.ladder()
            showBanner(Banner(title: "Ladder", detail: "\(jump.from) → \(jump.to)  ·  +\(jump.distance)", style: .ladder))
        case .snake(let jump):
            sound.play(.snake)
            Haptics.snake()
            showBanner(Banner(title: "Snake bite", detail: "\(jump.from) → \(jump.to)  ·  −\(jump.distance)", style: .snake))
        case .bounce:
            sound.play(.bounce)
        case .blocked:
            sound.play(.blocked)
            Haptics.blocked()
        }
    }

    private func showBanner(_ newBanner: Banner) {
        bannerTask?.cancel()
        withAnimation(.spring(response: 0.4, dampingFraction: 0.75)) { banner = newBanner }
        bannerTask = Task {
            try? await Task.sleep(nanoseconds: 1_600_000_000)
            if Task.isCancelled { return }
            withAnimation(.easeInOut(duration: 0.3)) { banner = nil }
        }
    }
}

/// Lifetime stats stored on the device.
enum StatsStore {
    static let gamesKey = "statsGames"
    static let winsKey = "statsWins"
    static let bestKey = "statsBestTurns"

    static func record(won: Bool, rolls: Int) {
        let defaults = UserDefaults.standard
        defaults.set(defaults.integer(forKey: gamesKey) + 1, forKey: gamesKey)
        if won {
            defaults.set(defaults.integer(forKey: winsKey) + 1, forKey: winsKey)
            let best = defaults.integer(forKey: bestKey)
            if best == 0 || rolls < best { defaults.set(rolls, forKey: bestKey) }
        }
    }

    static func reset() {
        [gamesKey, winsKey, bestKey].forEach { UserDefaults.standard.removeObject(forKey: $0) }
    }
}
