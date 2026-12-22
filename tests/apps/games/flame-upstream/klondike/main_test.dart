// SPDX-License-Identifier: MIT
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:klondike/aurora_gamestats.dart';
import 'package:klondike/main.dart';
import 'package:klondike/step5/components/foundation_pile.dart';
import 'package:klondike/step5/components/stock_pile.dart';
import 'package:klondike/step5/klondike_game.dart';

import 'harness.dart';

void main() {
  testWidgets('marker, autoplay moves cards and deals again', (tester) async {
    final lines = <String>[];
    await start(tester, klondike(lines.add), lines);
    final stats = tester
        .widget<GameStatsShell>(find.byType(GameStatsShell))
        .stats;
    final game = stats.game as KlondikeGame;
    final deal = game.world;
    // Off the play area, right of the tableau.
    await touchMarker(tester, lines, const Offset(790, 590));
    final stock = deal.cards.where((c) => c.pile is StockPile).length;
    expect(stock, 24);
    // Idle again after 3 s, the deal done after about 5.5 s, then a move every 0.7 s.
    await play(tester, 3 + 2.5 + 10);
    expectStats(lines, 'flame-klondike');
    // A draw, and a move that uncovers a card, each turn one more card face up.
    final faceUp = deal.cards.where((c) => c.isFaceUp).length;
    final left = deal.cards.where((c) => c.pile is StockPile).length;
    expect(
      faceUp > 7 || left < stock,
      isTrue,
      reason: '$faceUp face up, $left in the stock',
    );
    // Every deal ends, won or stuck, with the celebration and a new deal.
    var seconds = 0;
    var foundation = 0;
    while (identical(game.world, deal) && seconds < 900) {
      foundation = deal.cards.where((c) => c.pile is FoundationPile).length;
      await play(tester, 5);
      seconds += 5;
    }
    expect(
      identical(game.world, deal),
      isFalse,
      reason: 'no new deal in $seconds s',
    );
    // ignore: avoid_print
    print(
      'deal ended after $seconds s with $foundation cards on the foundations',
    );
    // The new deal's 28 cards fly out 0.15 s apart, then the top ones turn over.
    await play(tester, 8);
    expect(
      game.world.cards.where((c) => c.isFaceUp).length,
      greaterThanOrEqualTo(7),
    );
    await tester.pumpWidget(const SizedBox());
  });
}
