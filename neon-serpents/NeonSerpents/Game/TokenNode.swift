import SpriteKit

/// A player's piece: a glossy sphere with a colored glow and a ground shadow.
/// The sphere and glow sit in `lift`, so a hop can raise them while the shadow
/// stays on the board.
final class TokenNode: SKNode {
    static let liftName = "lift"
    static let shadowName = "shadow"

    let color: UIColor
    private let lift = SKNode()
    private let glow: SKSpriteNode
    private let body: SKSpriteNode
    private let shadow: SKSpriteNode
    private let ring: SKShapeNode

    init(color: UIColor, diameter: CGFloat = 52) {
        self.color = color

        shadow = SKSpriteNode(texture: TextureFactory.softCircle)
        shadow.color = .black
        shadow.colorBlendFactor = 1
        shadow.alpha = 0.6
        shadow.size = CGSize(width: diameter * 1.05, height: diameter * 0.45)
        shadow.position = CGPoint(x: 0, y: -diameter * 0.42)
        shadow.name = Self.shadowName

        glow = SKSpriteNode(texture: TextureFactory.softCircle)
        glow.color = color
        glow.colorBlendFactor = 1
        glow.blendMode = .add
        glow.alpha = 0.35
        glow.size = CGSize(width: diameter * 2.2, height: diameter * 2.2)

        body = SKSpriteNode(texture: TextureFactory.token(color: color))
        body.size = CGSize(width: diameter, height: diameter)

        ring = SKShapeNode(circleOfRadius: diameter * 0.68)
        ring.strokeColor = color.lighter(0.4)
        ring.lineWidth = 3
        ring.glowWidth = 4
        ring.fillColor = .clear
        ring.alpha = 0

        super.init()
        lift.name = Self.liftName
        addChild(shadow)
        addChild(lift)
        lift.addChild(glow)
        lift.addChild(ring)
        lift.addChild(body)
    }

    @available(*, unavailable)
    required init?(coder aDecoder: NSCoder) { fatalError("init(coder:) is not supported") }

    func setActive(_ active: Bool) {
        glow.removeAction(forKey: "pulse")
        ring.removeAction(forKey: "pulse")
        if active {
            let pulse = SKAction.sequence([
                .group([.fadeAlpha(to: 0.85, duration: 0.7), .scale(to: 1.15, duration: 0.7)]),
                .group([.fadeAlpha(to: 0.45, duration: 0.7), .scale(to: 1.0, duration: 0.7)]),
            ])
            glow.run(.repeatForever(pulse), withKey: "pulse")
            let ringPulse = SKAction.sequence([
                .group([.fadeAlpha(to: 0.9, duration: 0.7), .scale(to: 1.08, duration: 0.7)]),
                .group([.fadeAlpha(to: 0.3, duration: 0.7), .scale(to: 0.96, duration: 0.7)]),
            ])
            ring.run(.repeatForever(ringPulse), withKey: "pulse")
        } else {
            glow.run(.group([.fadeAlpha(to: 0.3, duration: 0.25), .scale(to: 1, duration: 0.25)]), withKey: "pulse")
            ring.run(.fadeOut(withDuration: 0.25), withKey: "pulse")
        }
    }

    /// A single arc from the current spot to `point`.
    func hop(to point: CGPoint, duration: TimeInterval = 0.2, height: CGFloat = 26) -> SKAction {
        let move = SKAction.move(to: point, duration: duration)
        move.timingMode = .easeInEaseOut

        let up = SKAction.moveBy(x: 0, y: height, duration: duration / 2)
        up.timingMode = .easeOut
        let down = SKAction.moveBy(x: 0, y: -height, duration: duration / 2)
        down.timingMode = .easeIn
        let squash = SKAction.sequence([
            .scaleX(to: 1.12, y: 0.88, duration: 0.05),
            .scale(to: 1, duration: 0.07),
        ])
        let shadowShrink = SKAction.sequence([.scale(to: 0.7, duration: duration / 2),
                                              .scale(to: 1, duration: duration / 2)])

        return .group([
            move,
            .run(.sequence([up, down, squash]), onChildWithName: Self.liftName),
            .run(shadowShrink, onChildWithName: Self.shadowName),
        ])
    }

    func celebrate() {
        let spin = SKAction.sequence([
            .group([.scale(to: 1.5, duration: 0.25), .rotate(byAngle: .pi * 2, duration: 0.5)]),
            .scale(to: 1.2, duration: 0.25),
        ])
        lift.run(spin)
        glow.run(.repeatForever(.sequence([.fadeAlpha(to: 1, duration: 0.35), .fadeAlpha(to: 0.5, duration: 0.35)])),
                 withKey: "pulse")
    }

    func reset() {
        lift.removeAllActions()
        lift.setScale(1)
        lift.zRotation = 0
        lift.position = .zero
    }
}
