import XCTest
@testable import NeonSerpents

final class GameEngineTests: XCTestCase {
    private let empty = BoardLayout(id: "empty", name: "Empty", subtitle: "", snakes: [:], ladders: [:])

    private func players(_ count: Int) -> [Player] {
        (0..<count).map { Player(id: $0, name: "P\($0)", colorIndex: $0, isHuman: $0 == 0) }
    }

    func testPresetBoardsAreValid() {
        for board in BoardLayout.presets {
            XCTAssertEqual(BoardValidator.problems(in: board), [], board.name)
        }
    }

    func testRandomBoardsAreValidAndRepeatable() {
        for seed in UInt64(0)..<200 {
            let board = BoardLayout.random(seed: seed)
            XCTAssertTrue(board.isValid, "seed \(seed): \(BoardValidator.problems(in: board))")
            XCTAssertEqual(board.snakes.count, 8)
            XCTAssertEqual(board.ladders.count, 8)
            XCTAssertEqual(board, BoardLayout.random(seed: seed))
        }
    }

    func testEnteringBoardWalksEverySquare() {
        let move = GameEngine.resolve(from: 0, roll: 4, board: empty, finishRule: .exact)
        XCTAssertEqual(move.path, [1, 2, 3, 4])
        XCTAssertEqual(move.end, 4)
    }

    func testLadderAndSnake() {
        let up = GameEngine.resolve(from: 1, roll: 3, board: .classic, finishRule: .exact)
        XCTAssertEqual(up.jump, Jump(kind: .ladder, from: 4, to: 25))
        XCTAssertEqual(up.end, 25)

        let down = GameEngine.resolve(from: 95, roll: 4, board: .classic, finishRule: .exact)
        XCTAssertEqual(down.jump?.kind, .snake)
        XCTAssertEqual(down.end, 41)
    }

    func testFinishRules() {
        let exact = GameEngine.resolve(from: 97, roll: 5, board: empty, finishRule: .exact)
        XCTAssertTrue(exact.blocked)
        XCTAssertEqual(exact.end, 97)

        let bounce = GameEngine.resolve(from: 97, roll: 5, board: empty, finishRule: .bounce)
        XCTAssertEqual(bounce.path, [98, 99, 100, 99, 98])
        XCTAssertTrue(bounce.bounced)
        XCTAssertEqual(bounce.end, 98)

        let overshoot = GameEngine.resolve(from: 97, roll: 5, board: empty, finishRule: .overshoot)
        XCTAssertEqual(overshoot.end, 100)
    }

    func testSixGivesExtraTurn() {
        var engine = GameEngine(board: empty, rules: GameRules(), players: players(2))
        let result = engine.play(roll: 6)
        XCTAssertTrue(result.extraTurn)
        XCTAssertEqual(engine.currentIndex, 0)
        engine.play(roll: 2)
        XCTAssertEqual(engine.currentIndex, 1)
    }

    func testThreeSixesForfeitTurn() {
        var engine = GameEngine(board: empty, rules: GameRules(), players: players(2))
        engine.play(roll: 6)
        engine.play(roll: 6)
        let third = engine.play(roll: 6)
        XCTAssertTrue(third.forfeited)
        XCTAssertEqual(engine.players[0].position, 12)
        XCTAssertEqual(engine.currentIndex, 1)
    }

    func testWinEndsGame() {
        var engine = GameEngine(board: empty, rules: GameRules(finishRule: .overshoot), players: players(2))
        // Walk player 0 to 96 while player 1 also moves.
        while engine.players[0].position < 96 {
            engine.play(roll: engine.currentIndex == 0 ? 4 : 1)
        }
        if engine.currentIndex == 1 { engine.play(roll: 1) }
        let result = engine.play(roll: 5)
        XCTAssertTrue(result.isWin)
        XCTAssertEqual(engine.winnerIndex, 0)
        XCTAssertEqual(engine.standings.first?.id, 0)
    }
}
