import SpriteKit
import UIKit

enum SceneEvent {
    case step(Int)
    case ladder(Jump)
    case snake(Jump)
    case bounce
    case blocked
}

/// Shows the board and animates each turn. It holds no game rules; it plays
/// back the `TurnResult` the engine already worked out.
final class BoardScene: SKScene {
    let board: BoardLayout
    let theme: BoardTheme
    var onEvent: ((SceneEvent) -> Void)?

    private let world = SKNode()
    private let flash = SKSpriteNode(color: .red, size: CGSize(width: BoardGeometry.size, height: BoardGeometry.size))
    private var tokens: [TokenNode] = []
    private var positions: [Int] = []

    init(board: BoardLayout, theme: BoardTheme, playerColors: [UIColor]) {
        self.board = board
        self.theme = theme
        super.init(size: CGSize(width: BoardGeometry.size, height: BoardGeometry.size))
        scaleMode = .aspectFit
        backgroundColor = .clear
        anchorPoint = .zero
        build(playerColors: playerColors)
    }

    @available(*, unavailable)
    required init?(coder aDecoder: NSCoder) { fatalError("init(coder:) is not supported") }

    // MARK: - Setup

    private func build(playerColors: [UIColor]) {
        addChild(world)

        let art = SKSpriteNode(texture: SKTexture(image: BoardRenderer.image(board: board, theme: theme)))
        art.size = CGSize(width: BoardGeometry.size, height: BoardGeometry.size)
        art.anchorPoint = .zero
        art.zPosition = 0
        world.addChild(art)

        world.addChild(makeAmbientDust())
        addHeadGlints()

        flash.anchorPoint = .zero
        flash.alpha = 0
        flash.blendMode = .add
        flash.zPosition = 50
        world.addChild(flash)

        tokens = playerColors.map { TokenNode(color: $0) }
        positions = Array(repeating: 0, count: tokens.count)
        for token in tokens {
            token.zPosition = 10
            world.addChild(token)
        }
        layoutTokens(animated: false)
    }

    private func makeAmbientDust() -> SKEmitterNode {
        let dust = SKEmitterNode()
        dust.particleTexture = TextureFactory.softCircle
        dust.particleBirthRate = 4
        dust.particleLifetime = 9
        dust.particleLifetimeRange = 4
        dust.particlePositionRange = CGVector(dx: BoardGeometry.size, dy: BoardGeometry.size)
        dust.position = CGPoint(x: BoardGeometry.size / 2, y: BoardGeometry.size / 2)
        dust.particleSpeed = 12
        dust.particleSpeedRange = 8
        dust.emissionAngleRange = .pi * 2
        dust.particleScale = 0.12
        dust.particleScaleRange = 0.1
        dust.particleAlpha = 0
        dust.particleAlphaSequence = SKKeyframeSequence(keyframeValues: [0.0, 0.35, 0.0] as [NSNumber],
                                                        times: [0.0, 0.5, 1.0] as [NSNumber])
        dust.particleColor = theme.accent
        dust.particleColorBlendFactor = 1
        dust.particleBlendMode = .add
        dust.zPosition = 5
        dust.advanceSimulationTime(9)
        return dust
    }

    /// A slow breathing glow over each snake head and ladder top, so the board feels alive.
    private func addHeadGlints() {
        for (index, snake) in board.sortedSnakes.enumerated() {
            let glint = glow(color: theme.snakePalette(at: index).head, at: BoardGeometry.center(of: snake.from), size: 90)
            glint.run(.repeatForever(.sequence([
                .wait(forDuration: Double(index) * 0.37),
                .fadeAlpha(to: 0.55, duration: 1.4),
                .fadeAlpha(to: 0.12, duration: 1.4),
            ])))
        }
        for (index, ladder) in board.sortedLadders.enumerated() {
            let glint = glow(color: theme.ladder, at: BoardGeometry.center(of: ladder.to), size: 70)
            glint.run(.repeatForever(.sequence([
                .wait(forDuration: Double(index) * 0.29 + 0.6),
                .fadeAlpha(to: 0.4, duration: 1.6),
                .fadeAlpha(to: 0.08, duration: 1.6),
            ])))
        }
    }

    private func glow(color: UIColor, at point: CGPoint, size: CGFloat) -> SKSpriteNode {
        let node = SKSpriteNode(texture: TextureFactory.softCircle)
        node.color = color
        node.colorBlendFactor = 1
        node.blendMode = .add
        node.alpha = 0.12
        node.size = CGSize(width: size, height: size)
        node.position = point
        node.zPosition = 4
        world.addChild(node)
        return node
    }

    // MARK: - Token layout

    private func spot(for square: Int) -> CGPoint { BoardGeometry.center(of: max(square, 1)) }

    private func clusterOffsets(count: Int) -> [CGPoint] {
        switch count {
        case 2: return [CGPoint(x: -17, y: 0), CGPoint(x: 17, y: 0)]
        case 3: return [CGPoint(x: -17, y: -10), CGPoint(x: 17, y: -10), CGPoint(x: 0, y: 17)]
        case 4: return [CGPoint(x: -17, y: -17), CGPoint(x: 17, y: -17), CGPoint(x: -17, y: 17), CGPoint(x: 17, y: 17)]
        default: return [.zero]
        }
    }

    private func layoutTokens(animated: Bool) {
        let groups = Dictionary(grouping: tokens.indices, by: { max(positions[$0], 1) })
        for (square, members) in groups {
            let offsets = clusterOffsets(count: members.count)
            let scale: CGFloat = members.count > 1 ? 0.78 : 1
            for (slot, index) in members.enumerated() {
                let base = spot(for: square)
                let target = CGPoint(x: base.x + offsets[slot].x, y: base.y + offsets[slot].y)
                let token = tokens[index]
                token.alpha = positions[index] == 0 ? 0.75 : 1
                if animated {
                    let move = SKAction.group([.move(to: target, duration: 0.18), .scale(to: scale, duration: 0.18)])
                    move.timingMode = .easeOut
                    token.run(move)
                } else {
                    token.position = target
                    token.setScale(scale)
                }
            }
        }
    }

    func setActivePlayer(_ index: Int?) {
        for (i, token) in tokens.enumerated() {
            token.setActive(i == index)
            token.zPosition = i == index ? 11 : 10
        }
    }

    func reset() {
        positions = Array(repeating: 0, count: tokens.count)
        tokens.forEach { $0.removeAllActions(); $0.reset() }
        world.childNode(withName: "confetti")?.removeFromParent()
        layoutTokens(animated: true)
    }

    // MARK: - Turn animation

    @MainActor
    func animate(_ result: TurnResult) async {
        guard tokens.indices.contains(result.playerIndex) else { return }
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            let token = tokens[result.playerIndex]
            token.zPosition = 20
            var actions: [SKAction] = [.scale(to: 1, duration: 0.1)]

            if result.blocked || result.forfeited {
                actions.append(.run { [weak self] in self?.onEvent?(.blocked) })
                actions.append(shake(distance: 8, count: 3))
            }

            for (step, square) in result.path.enumerated() {
                actions.append(token.hop(to: spot(for: square), duration: step == 0 ? 0.24 : 0.2))
                actions.append(.run { [weak self] in self?.onEvent?(.step(square)) })
                if result.bounced && square == BoardLayout.finalSquare && step < result.path.count - 1 {
                    actions.append(.run { [weak self] in self?.onEvent?(.bounce) })
                }
            }

            if let jump = result.jump {
                actions.append(.wait(forDuration: 0.12))
                switch jump.kind {
                case .ladder: actions.append(contentsOf: ladderClimb(token: token, jump: jump))
                case .snake: actions.append(contentsOf: snakeSlide(token: token, jump: jump))
                }
            }

            token.run(.sequence(actions)) { [weak self] in
                guard let self else { continuation.resume(); return }
                self.positions[result.playerIndex] = result.end
                token.zPosition = 11
                self.layoutTokens(animated: true)
                self.run(.wait(forDuration: 0.2)) { continuation.resume() }
            }
        }
    }

    private func ladderClimb(token: TokenNode, jump: Jump) -> [SKAction] {
        let target = spot(for: jump.to)
        let duration = min(1.2, 0.45 + Double(jump.distance) * 0.018)
        let climb = SKAction.move(to: target, duration: duration)
        climb.timingMode = .easeInEaseOut

        return [
            .run { [weak self, weak token] in
                guard let self, let token else { return }
                self.onEvent?(.ladder(jump))
                let trail = self.sparkleTrail(color: self.theme.ladder)
                trail.name = "trail"
                token.addChild(trail)
                self.burst(at: self.spot(for: jump.from), color: self.theme.ladder, count: 24)
            },
            .group([climb, .sequence([.scale(to: 1.25, duration: duration / 2), .scale(to: 1, duration: duration / 2)])]),
            .run { [weak self, weak token] in
                guard let self, let token else { return }
                if let trail = token.childNode(withName: "trail") as? SKEmitterNode {
                    trail.particleBirthRate = 0
                    trail.run(.sequence([.wait(forDuration: 1), .removeFromParent()]))
                }
                self.burst(at: target, color: self.theme.ladder, count: 40)
            },
        ]
    }

    private func snakeSlide(token: TokenNode, jump: Jump) -> [SKAction] {
        let points = BoardGeometry.snakePoints(head: jump.from, tail: jump.to, samples: 80)
        let path = BoardGeometry.path(through: points)
        let duration = min(1.6, 0.7 + Double(jump.distance) * 0.016)
        let slide = SKAction.follow(path, asOffset: false, orientToPath: false, duration: duration)
        slide.timingMode = .easeIn
        let headColor = theme.snakePalette(at: board.sortedSnakes.firstIndex(of: jump) ?? 0).head

        return [
            .run { [weak self] in
                guard let self else { return }
                self.onEvent?(.snake(jump))
                self.flashScreen(color: UIColor(hex: 0xFF2E4D))
                self.world.run(self.shake(distance: 14, count: 6))
                self.burst(at: self.spot(for: jump.from), color: headColor, count: 30)
            },
            .group([slide, .sequence([.scale(to: 0.7, duration: duration * 0.3),
                                      .wait(forDuration: duration * 0.5),
                                      .scale(to: 1, duration: duration * 0.2)])]),
            .run { [weak self] in
                guard let self else { return }
                self.burst(at: self.spot(for: jump.to), color: headColor, count: 16)
            },
        ]
    }

    // MARK: - Effects

    private func shake(distance: CGFloat, count: Int) -> SKAction {
        var moves: [SKAction] = []
        for i in 0..<count {
            let falloff = 1 - CGFloat(i) / CGFloat(count)
            let dx = (i % 2 == 0 ? distance : -distance) * falloff
            moves.append(.moveBy(x: dx, y: dx * 0.4, duration: 0.035))
            moves.append(.moveBy(x: -dx, y: -dx * 0.4, duration: 0.035))
        }
        return .sequence(moves)
    }

    private func flashScreen(color: UIColor) {
        flash.color = color
        flash.removeAllActions()
        flash.run(.sequence([.fadeAlpha(to: 0.28, duration: 0.06), .fadeAlpha(to: 0, duration: 0.45)]))
    }

    private func burst(at point: CGPoint, color: UIColor, count: Int) {
        let emitter = SKEmitterNode()
        emitter.particleTexture = TextureFactory.sparkle
        emitter.numParticlesToEmit = count
        emitter.particleBirthRate = CGFloat(count) * 8
        emitter.particleLifetime = 0.7
        emitter.particleLifetimeRange = 0.3
        emitter.particleSpeed = 220
        emitter.particleSpeedRange = 120
        emitter.emissionAngleRange = .pi * 2
        emitter.particleScale = 0.6
        emitter.particleScaleRange = 0.4
        emitter.particleScaleSpeed = -0.8
        emitter.particleRotationSpeed = 4
        emitter.particleAlphaSpeed = -1.4
        emitter.particleColor = color
        emitter.particleColorBlendFactor = 1
        emitter.particleBlendMode = .add
        emitter.position = point
        emitter.zPosition = 30
        world.addChild(emitter)
        emitter.run(.sequence([.wait(forDuration: 1.4), .removeFromParent()]))
    }

    private func sparkleTrail(color: UIColor) -> SKEmitterNode {
        let emitter = SKEmitterNode()
        emitter.particleTexture = TextureFactory.sparkle
        emitter.particleBirthRate = 90
        emitter.particleLifetime = 0.6
        emitter.particleSpeed = 30
        emitter.emissionAngleRange = .pi * 2
        emitter.particleScale = 0.45
        emitter.particleScaleRange = 0.25
        emitter.particleScaleSpeed = -0.6
        emitter.particleAlphaSpeed = -1.6
        emitter.particleColor = color
        emitter.particleColorBlendFactor = 1
        emitter.particleBlendMode = .add
        emitter.targetNode = world
        emitter.zPosition = -1
        return emitter
    }

    func celebrate(playerIndex: Int, colors: [UIColor]) {
        guard tokens.indices.contains(playerIndex) else { return }
        tokens[playerIndex].celebrate()
        burst(at: spot(for: BoardLayout.finalSquare), color: tokens[playerIndex].color, count: 80)

        // One emitter per player color, grouped so reset() can remove them together.
        let confettiLayer = SKNode()
        confettiLayer.name = "confetti"
        confettiLayer.zPosition = 60
        world.addChild(confettiLayer)

        let palette = colors.isEmpty ? [theme.accent] : colors
        for color in palette {
            let confetti = SKEmitterNode()
            confetti.particleTexture = TextureFactory.confetti
            confetti.particleBirthRate = 160 / CGFloat(palette.count)
            confetti.numParticlesToEmit = 440 / palette.count
            confetti.particleLifetime = 4
            confetti.particlePositionRange = CGVector(dx: BoardGeometry.size, dy: 0)
            confetti.position = CGPoint(x: BoardGeometry.size / 2, y: BoardGeometry.size + 20)
            confetti.emissionAngle = -.pi / 2
            confetti.emissionAngleRange = .pi / 5
            confetti.particleSpeed = 260
            confetti.particleSpeedRange = 120
            confetti.yAcceleration = -120
            confetti.particleRotationSpeed = 5
            confetti.particleRotationRange = .pi * 2
            confetti.particleScale = 1
            confetti.particleScaleRange = 0.5
            confetti.particleColor = color
            confetti.particleColorBlendFactor = 1
            confetti.particleAlphaSequence = SKKeyframeSequence(keyframeValues: [1.0, 1.0, 0.0] as [NSNumber],
                                                                times: [0.0, 0.8, 1.0] as [NSNumber])
            confettiLayer.addChild(confetti)
        }
    }
}
