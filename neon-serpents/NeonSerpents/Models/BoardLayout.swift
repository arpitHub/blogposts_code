import Foundation

/// A snake or ladder that moves a token when it lands on `from`.
struct Jump: Hashable {
    enum Kind: Hashable { case snake, ladder }
    let kind: Kind
    let from: Int
    let to: Int

    var distance: Int { abs(to - from) }
}

/// The squares and the snakes and ladders on a 10×10 board.
struct BoardLayout: Hashable, Codable, Identifiable {
    static let finalSquare = 100

    var id: String
    var name: String
    var subtitle: String
    /// head → tail
    var snakes: [Int: Int]
    /// bottom → top
    var ladders: [Int: Int]

    func jump(from square: Int) -> Jump? {
        if let tail = snakes[square] { return Jump(kind: .snake, from: square, to: tail) }
        if let top = ladders[square] { return Jump(kind: .ladder, from: square, to: top) }
        return nil
    }

    /// Snakes and ladders in a stable order (used for drawing and colors).
    var sortedSnakes: [Jump] {
        snakes.keys.sorted().map { Jump(kind: .snake, from: $0, to: snakes[$0]!) }
    }

    var sortedLadders: [Jump] {
        ladders.keys.sorted().map { Jump(kind: .ladder, from: $0, to: ladders[$0]!) }
    }

    var isValid: Bool { BoardValidator.problems(in: self).isEmpty }

    static func row(of square: Int) -> Int { (square - 1) / 10 }
}

// MARK: - Validation

enum BoardValidator {
    static func problems(in board: BoardLayout) -> [String] {
        var problems: [String] = []
        var endpoints: [Int] = []

        for (head, tail) in board.snakes {
            endpoints += [head, tail]
            if head <= tail { problems.append("Snake \(head)→\(tail) does not go down") }
            if BoardLayout.row(of: head) <= BoardLayout.row(of: tail) {
                problems.append("Snake \(head)→\(tail) stays in one row")
            }
        }
        for (bottom, top) in board.ladders {
            endpoints += [bottom, top]
            if top <= bottom { problems.append("Ladder \(bottom)→\(top) does not go up") }
            if BoardLayout.row(of: top) <= BoardLayout.row(of: bottom) {
                problems.append("Ladder \(bottom)→\(top) stays in one row")
            }
        }
        for square in endpoints where !(2...99).contains(square) {
            problems.append("Square \(square) cannot hold a snake or ladder")
        }
        if Set(endpoints).count != endpoints.count {
            problems.append("Two snakes or ladders share a square")
        }
        return problems
    }
}

// MARK: - Presets

extension BoardLayout {
    static let classic = BoardLayout(
        id: "classic",
        name: "Classic",
        subtitle: "Balanced and familiar",
        snakes: [27: 5, 40: 3, 43: 18, 54: 31, 66: 45, 76: 58, 89: 53, 99: 41],
        ladders: [4: 25, 13: 46, 33: 49, 42: 63, 50: 69, 62: 81, 74: 92]
    )

    static let serpentsDen = BoardLayout(
        id: "serpents-den",
        name: "Serpent's Den",
        subtitle: "Ten snakes. Good luck.",
        snakes: [17: 7, 34: 12, 47: 26, 56: 37, 64: 44, 73: 53, 87: 24, 93: 68, 95: 75, 98: 79],
        ladders: [8: 30, 21: 42, 36: 57, 51: 72, 71: 91]
    )

    static let ladderHeaven = BoardLayout(
        id: "ladder-heaven",
        name: "Skyline",
        subtitle: "Fast climbs, short games",
        snakes: [32: 10, 52: 29, 65: 46, 83: 58, 92: 72, 99: 80],
        ladders: [2: 23, 9: 31, 16: 45, 28: 67, 39: 60, 48: 86, 61: 79, 70: 94, 77: 97]
    )

    static let presets: [BoardLayout] = [.classic, .serpentsDen, .ladderHeaven]

    /// A new board from a seed. The same seed always gives the same board.
    static func random(seed: UInt64, snakeCount: Int = 8, ladderCount: Int = 8) -> BoardLayout {
        var rng = SeededGenerator(seed: seed)
        var used: Set<Int> = [1, finalSquare]
        var snakes: [Int: Int] = [:]
        var ladders: [Int: Int] = [:]
        var attempts = 0

        while (snakes.count < snakeCount || ladders.count < ladderCount) && attempts < 10_000 {
            attempts += 1
            let a = Int.random(in: 2...99, using: &rng)
            let b = Int.random(in: 2...99, using: &rng)
            guard a != b, !used.contains(a), !used.contains(b) else { continue }

            let high = max(a, b), low = min(a, b)
            let rowGap = row(of: high) - row(of: low)
            guard (1...5).contains(rowGap) else { continue }

            let wantSnake: Bool
            if snakes.count >= snakeCount { wantSnake = false }
            else if ladders.count >= ladderCount { wantSnake = true }
            else { wantSnake = Bool.random(using: &rng) }

            if wantSnake { snakes[high] = low } else { ladders[low] = high }
            used.insert(a)
            used.insert(b)
        }

        return BoardLayout(
            id: "random-\(seed)",
            name: "Random #\(seed % 10_000)",
            subtitle: "A fresh layout every shuffle",
            snakes: snakes,
            ladders: ladders
        )
    }
}

// MARK: - Seeded random numbers

/// SplitMix64: small, fast, and repeatable for a given seed.
struct SeededGenerator: RandomNumberGenerator {
    private var state: UInt64

    init(seed: UInt64) { state = seed &+ 0x9E37_79B9_7F4A_7C15 }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
