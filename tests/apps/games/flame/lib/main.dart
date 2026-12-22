// SPDX-License-Identifier: MIT
import 'dart:math';
import 'dart:ui' as ui;

import 'package:flame/components.dart';
import 'package:flame/game.dart';
import 'package:flutter/widgets.dart';

import 'stats.dart';

void main() => runApp(Flight(CometCurrent(openGameLog())));

class Flight extends StatelessWidget {
  const Flight(this.game, {super.key});
  final CometCurrent game;

  @override
  Widget build(BuildContext context) {
    game.insets = MediaQuery.viewPaddingOf(context);
    return Listener(
      behavior: HitTestBehavior.opaque,
      onPointerDown: (e) {
        game.pointers.add(e.pointer);
        game.target = e.localPosition;
        game.log('GAMESTAT touch down');
      },
      onPointerMove: (e) => game.target = e.localPosition,
      onPointerUp: (e) => game.pointers.remove(e.pointer),
      onPointerCancel: (e) => game.pointers.remove(e.pointer),
      child: GameWidget(game: game),
    );
  }
}

const ice = Color(0xff60ffeb);
const gold = Color(0xffffce55);
const red = Color(0xffff5674);
const white = Color(0xffffffff);

Path star(int points, double r, double inner) {
  final path = Path();
  for (var i = 0; i < points * 2; i++) {
    final p = Offset.fromDirection(
      pi * i / points - pi / 2,
      i.isEven ? r : inner,
    );
    if (i == 0) {
      path.moveTo(p.dx, p.dy);
    } else {
      path.lineTo(p.dx, p.dy);
    }
  }
  return path..close();
}

class Drifter extends Component {
  Drifter(this.game, this.hazard) {
    reset(initial: true);
  }
  final CometCurrent game;
  final bool hazard;
  static final shard = star(4, 11, 4), mine = star(8, 16, 10);
  late double x, y, speed, angle;

  void reset({bool initial = false}) {
    final random = game.random.nextDouble;
    x = 18 + random() * (game.size.x - 36);
    y = initial ? random() * game.size.y : -20 - random() * 190;
    angle = random() * 2 * pi;
    speed = 95 + random() * 105;
  }

  @override
  void update(double dt) {
    y += speed * min(dt, .05);
    angle += dt * (hazard ? -1.8 : 2.2);
    if (y > game.size.y + 20) reset();
    if ((Offset(x, y) - game.ship).distanceSquared < (hazard ? 625 : 484)) {
      game.score = max(0, game.score + (hazard ? -25 : 10));
      game.burst(Offset(x, y), hazard ? red : gold);
      reset();
    }
  }

  @override
  void render(Canvas canvas) {
    final color = hazard ? red : gold;
    final paint = Paint();
    canvas.save();
    canvas.translate(x, y);
    canvas.rotate(angle);
    canvas.drawCircle(
      Offset.zero,
      hazard ? 20 : 14,
      paint..color = color.withAlpha(40),
    );
    canvas.drawPath(hazard ? mine : shard, paint..color = color);
    canvas.drawCircle(
      Offset.zero,
      hazard ? 7 : 3,
      paint..color = hazard ? const Color(0xff581b43) : white,
    );
    canvas.restore();
  }
}

class Spark {
  Spark(this.p, this.v, this.color, this.life);
  Offset p, v;
  Color color;
  double life;
}

class CometCurrent extends FlameGame {
  CometCurrent(this.log) : stats = FrameStats(log);
  final void Function(String) log;
  final FrameStats stats;
  final pointers = <int>{};
  final random = Random(17);
  final sparks = <Spark>[];
  final wing = Path()
    ..moveTo(0, -22)
    ..lineTo(19, 16)
    ..lineTo(0, 9)
    ..lineTo(-19, 16)
    ..close();
  final cockpit = Path()
    ..moveTo(0, -13)
    ..lineTo(7, 10)
    ..lineTo(0, 5)
    ..lineTo(-7, 10)
    ..close();
  EdgeInsets insets = EdgeInsets.zero;
  Offset ship = Offset.zero;
  Offset? target;
  double time = 0;
  int score = 0;
  bool _rendered = false;

  @override
  Future<void> onLoad() async {
    await super.onLoad();
    ship = Offset(size.x / 2, size.y * .76);
    addAll(List.generate(32, (i) => Drifter(this, i % 4 == 0)));
  }

  void burst(Offset center, Color color) {
    for (var i = 0; i < 20; i++) {
      final velocity = Offset.fromDirection(
        i * pi / 10,
        40 + random.nextDouble() * 150,
      );
      sparks.add(Spark(center, velocity, color, .42));
    }
  }

  @override
  void update(double dt) {
    if (_rendered) stats.add(dt);
    final step = min(dt, .05);
    time += step;
    final aim = target ?? Offset(size.x * (.5 + .32 * sin(time)), size.y * .76);
    final goal = Offset(
      aim.dx.clamp(20, max(20, size.x - 20)).toDouble(),
      aim.dy.clamp(22, max(22, size.y - insets.bottom - 20)).toDouble(),
    );
    ship = Offset.lerp(ship, goal, 1 - exp(-12 * step))!;
    super.update(dt);
    sparks.add(
      Spark(
        ship + const Offset(0, 10),
        Offset(random.nextDouble() * 32 - 16, 125),
        ice,
        .32,
      ),
    );
    for (final spark in sparks) {
      spark.p += spark.v * step;
      spark.life -= step;
    }
    sparks.removeWhere((s) => s.life <= 0);
  }

  @override
  void render(Canvas canvas) {
    final paint = Paint();
    final bounds = Rect.fromLTWH(0, 0, size.x, size.y);
    canvas.drawRect(
      bounds,
      Paint()
        ..shader = ui.Gradient.linear(
          bounds.topLeft,
          bounds.bottomRight,
          const [Color(0xff080d28), Color(0xff27346a), Color(0xff081631)],
          const [0, .5, 1],
        ),
    );
    for (var i = 1; i <= 150; i++) {
      final p = Offset(
        (i * 73.63) % size.x,
        (i * 169.7 + time * (20 + i % 90)) % size.y,
      );
      canvas.drawLine(
        p,
        p + Offset(0, 1.0 + i % 4),
        paint
          ..strokeWidth = 1 + i % 3 * .25
          ..color = white.withAlpha(55 + i % 110),
      );
    }
    super.render(canvas);
    for (final s in sparks) {
      canvas.drawCircle(
        s.p,
        s.life * 9,
        paint..color = s.color.withAlpha((s.life * 550).round()),
      );
    }
    canvas.save();
    canvas.translate(ship.dx, ship.dy);
    canvas.drawPath(wing, paint..color = ice);
    canvas.drawPath(cockpit, paint..color = const Color(0xff143966));
    canvas.restore();

    final text = TextPainter(
      text: TextSpan(
        text: '✦  ${score.toString().padLeft(5, '0')}',
        style: const TextStyle(
          color: white,
          fontSize: 26,
          fontWeight: FontWeight.bold,
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    text.paint(
      canvas,
      Offset(size.x - insets.right - 18 - text.width, insets.top + 28),
    );
    text.dispose();
    canvas.drawRect(
      Rect.fromLTWH(insets.left + 16, insets.top + 16, 64, 64),
      paint..color = pointers.isEmpty ? const Color(0xff000000) : white,
    );
    if (!_rendered) {
      _rendered = true;
      WidgetsBinding.instance.addPostFrameCallback(
        (_) => log('GAMESTAT ready'),
      );
    }
  }
}
