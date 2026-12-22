// SPDX-License-Identifier: MIT
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rogue_shooter/aurora_gamestats.dart';
import 'package:rogue_shooter/components/player_component.dart';
import 'package:rogue_shooter/main.dart';
import 'package:rogue_shooter/rogue_shooter_game.dart';

import 'harness.dart';

void main() {
  test('percentiles retain slow frames and reset each second', () {
    final lines = <String>[];
    final stats = FrameStats('flame-rogueshooter', lines.add);
    stats.add(0);
    for (var i = 0; i < 99; i++) {
      stats.add(.009);
    }
    stats.add(.109);
    stats.add(1);
    expect(lines, [
      'GAMESTAT name=flame-rogueshooter t=1 frames=100 fps=100.00 p50_ms=9.00 p99_ms=9.00 max_ms=109.00',
      'GAMESTAT name=flame-rogueshooter t=2 frames=1 fps=1.00 p50_ms=1000.00 p99_ms=1000.00 max_ms=1000.00',
    ]);
  });

  testWidgets('autopilot fires, a drag moves the ship, marker', (tester) async {
    final lines = <String>[];
    await start(tester, rogueShooter(lines.add), lines);
    final stats = tester
        .widget<GameStatsShell>(find.byType(GameStatsShell))
        .stats;
    final game = stats.game as RogueShooterGame;
    final player = game.children.whereType<PlayerComponent>().single;
    await play(tester, 1.2);
    expect(game.bulletGroup.children, isNotEmpty);
    expect(game.enemyGroup.children, isNotEmpty);
    expectStats(lines, 'flame-rogueshooter');
    await touchMarker(tester, lines, const Offset(400, 300));
    final x = player.x;
    final drag = await tester.startGesture(const Offset(400, 300));
    for (var i = 0; i < 10; i++) {
      await drag.moveBy(const Offset(-10, 0));
      await tester.pump(const Duration(milliseconds: 16));
    }
    await drag.up();
    await play(tester, .1);
    expect(player.x, lessThan(x - 40));
    await tester.pumpWidget(const SizedBox());
  });
}
