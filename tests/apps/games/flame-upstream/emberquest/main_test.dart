// SPDX-License-Identifier: MIT
import 'package:ember_quest/actors/ember.dart';
import 'package:ember_quest/aurora_gamestats.dart';
import 'package:ember_quest/ember_quest.dart';
import 'package:ember_quest/main.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';

import 'harness.dart';

void main() {
  testWidgets('menu, autopilot, touch controls, marker and restart', (
    tester,
  ) async {
    // The test font's square glyphs wrap the main menu's help text onto more lines than its 300 px box holds.
    final onError = FlutterError.onError;
    FlutterError.onError = (details) {
      if (!details.exceptionAsString().contains('A RenderFlex overflowed')) {
        onError?.call(details);
      }
    };
    final lines = <String>[];
    await start(tester, emberQuest(lines.add), lines);
    final stats = tester
        .widget<GameStatsShell>(find.byType(GameStatsShell))
        .stats;
    final game = stats.game as EmberQuestGame;
    EmberPlayer ember() => game.world.children.whereType<EmberPlayer>().single;

    expect(game.overlays.isActive('MainMenu'), isTrue);
    await play(tester, 1.5);
    expect(game.overlays.isActive('MainMenu'), isFalse);
    final x = ember().x;
    await play(tester, 1);
    expect(ember().horizontalDirection, 1);
    expect(ember().x, greaterThan(x));
    expectStats(lines, 'flame-emberquest');

    // A tap in the middle third jumps; the marker follows the finger.
    await touchMarker(tester, lines, const Offset(400, 300));
    expect(stats.idle, isFalse);
    // Holding the left third runs left, the right third right.
    final left = await tester.startGesture(const Offset(100, 300));
    await play(tester, .1);
    expect(ember().horizontalDirection, -1);
    await left.up();
    await play(tester, .1);
    expect(ember().horizontalDirection, 0);
    final right = await tester.startGesture(const Offset(700, 300));
    await play(tester, .1);
    expect(ember().horizontalDirection, 1);
    await right.up();
    await play(tester, 3.2);
    expect(stats.idle, isTrue);

    // Game Over restarts by itself.
    game.health = 0;
    await play(tester, .2);
    expect(game.overlays.isActive('GameOver'), isTrue);
    await play(tester, 2.5);
    expect(game.overlays.isActive('GameOver'), isFalse);
    expect(game.health, 3);
    await play(tester, .5);
    expect(ember().horizontalDirection, 1);
    await tester.pumpWidget(const SizedBox());
    FlutterError.onError = onError;
  });

  testWidgets('the autopilot keeps going for a minute', (tester) async {
    final onError = FlutterError.onError;
    FlutterError.onError = (details) {
      if (!details.exceptionAsString().contains('A RenderFlex overflowed')) {
        onError?.call(details);
      }
    };
    final lines = <String>[];
    await start(tester, emberQuest(lines.add), lines);
    final stats = tester
        .widget<GameStatsShell>(find.byType(GameStatsShell))
        .stats;
    final game = stats.game as EmberQuestGame;
    var scrolling = 0, gameOvers = 0, wasOver = false;
    for (var i = 0; i < 60 * 4; i++) {
      await play(tester, .25);
      if (game.objectSpeed < 0) scrolling++;
      final over = game.overlays.isActive('GameOver');
      if (over && !wasOver) gameOvers++;
      wasOver = over;
    }
    // ignore: avoid_print
    print('60 s: scrolling ${scrolling / 4} s, $gameOvers game overs');
    // The level is random; on the build host a minute scrolled for 38 to 46 s, with up to two game overs.
    expect(scrolling / 4, greaterThan(25));
    expect(gameOvers, lessThan(4));
    await tester.pumpWidget(const SizedBox());
    FlutterError.onError = onError;
  });
}
