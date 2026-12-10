import Foundation

enum FinishRule: String, CaseIterable, Codable, Identifiable {
    case exact, bounce, overshoot

    var id: String { rawValue }

    var title: String {
        switch self {
        case .exact: return "Exact"
        case .bounce: return "Bounce"
        case .overshoot: return "Any roll"
        }
    }

    var explanation: String {
        switch self {
        case .exact: return "You need the exact number to land on 100."
        case .bounce: return "Extra steps bounce you back from 100."
        case .overshoot: return "Any roll that reaches 100 wins."
        }
    }
}

struct GameRules: Codable, Hashable {
    var finishRule: FinishRule = .bounce
    var sixGivesExtraTurn = true
    var threeSixesForfeit = true
}

struct Player: Identifiable, Hashable {
    let id: Int
    var name: String
    var colorIndex: Int
    var isHuman: Bool
    /// 0 means the token has not entered the board yet.
    var position: Int = 0
}

/// Everything that happened in one roll, worked out before it is animated.
struct TurnResult: Equatable {
    let playerIndex: Int
    let roll: Int
    let start: Int
    /// Each square stepped on, in order. Empty when the move was blocked.
    let path: [Int]
    let jump: Jump?
    let end: Int
    let bounced: Bool
    let blocked: Bool
    let forfeited: Bool
    let extraTurn: Bool
    let isWin: Bool
}

struct Move: Equatable {
    let path: [Int]
    let jump: Jump?
    let end: Int
    let bounced: Bool
    let blocked: Bool

    static func blocked(at square: Int) -> Move {
        Move(path: [], jump: nil, end: square, bounced: false, blocked: true)
    }
}

struct GameEngine {
    let board: BoardLayout
    let rules: GameRules
    private(set) var players: [Player]
    private(set) var currentIndex = 0
    private(set) var winnerIndex: Int?
    private(set) var consecutiveSixes = 0
    private(set) var turnCount = 0
    /// How many times each player has rolled.
    private(set) var rollCounts: [Int]

    init(board: BoardLayout, rules: GameRules, players: [Player]) {
        precondition(!players.isEmpty, "A game needs at least one player")
        self.board = board
        self.rules = rules
        self.players = players.map { var p = $0; p.position = 0; return p }
        self.rollCounts = Array(repeating: 0, count: players.count)
    }

    var currentPlayer: Player { players[currentIndex] }
    var isOver: Bool { winnerIndex != nil }

    /// Where a roll takes a token, without changing any state.
    static func resolve(from start: Int, roll: Int, board: BoardLayout, finishRule: FinishRule) -> Move {
        let goal = BoardLayout.finalSquare
        let target = start + roll
        var path: [Int]
        var bounced = false

        if target <= goal {
            path = Array((start + 1)...target)
        } else {
            switch finishRule {
            case .exact:
                return .blocked(at: start)
            case .overshoot:
                path = Array((start + 1)...goal)
            case .bounce:
                let over = target - goal
                path = Array((start + 1)...goal) + (1...over).map { goal - $0 }
                bounced = true
            }
        }

        let landing = path.last ?? start
        let jump = board.jump(from: landing)
        return Move(path: path, jump: jump, end: jump?.to ?? landing, bounced: bounced, blocked: false)
    }

    @discardableResult
    mutating func play(roll: Int) -> TurnResult {
        precondition(!isOver, "The game is already over")
        precondition((1...6).contains(roll), "A die roll is 1 to 6")

        let index = currentIndex
        let start = players[index].position
        var move = Self.resolve(from: start, roll: roll, board: board, finishRule: rules.finishRule)
        var forfeited = false

        consecutiveSixes = roll == 6 ? consecutiveSixes + 1 : 0
        if rules.threeSixesForfeit && consecutiveSixes == 3 {
            move = .blocked(at: start)
            forfeited = true
        }

        players[index].position = move.end
        let isWin = move.end == BoardLayout.finalSquare
        if isWin { winnerIndex = index }

        let extraTurn = !isWin && !forfeited && roll == 6 && rules.sixGivesExtraTurn
        if !extraTurn {
            currentIndex = (index + 1) % players.count
            consecutiveSixes = 0
        }
        turnCount += 1
        rollCounts[index] += 1

        return TurnResult(
            playerIndex: index,
            roll: roll,
            start: start,
            path: move.path,
            jump: move.jump,
            end: move.end,
            bounced: move.bounced,
            blocked: move.blocked && !forfeited,
            forfeited: forfeited,
            extraTurn: extraTurn,
            isWin: isWin
        )
    }

    /// Players ordered for the results screen: the winner, then by position.
    var standings: [Player] {
        players.enumerated().sorted { lhs, rhs in
            if lhs.offset == winnerIndex { return true }
            if rhs.offset == winnerIndex { return false }
            return lhs.element.position > rhs.element.position
        }.map(\.element)
    }
}
