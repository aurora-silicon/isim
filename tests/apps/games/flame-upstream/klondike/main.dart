// SPDX-License-Identifier: MIT
// Klondike (flame-engine/flame doc/tutorials/klondike, the finished step 5) for the isim games corpus. It replaces the
// tutorial's lib/main.dart (a web page router over the tutorial steps) with step 5's game, the harness hooks
// (aurora_gamestats.dart) and an autoplay.
//
// Touch is the tutorial's own: drag cards between piles, tap a card to send it to its foundation, tap the stock to
// draw, and the four buttons at the top deal again or celebrate. While nobody has touched the screen for three
// seconds, the autoplay makes one legal move every 0.7 s: a card to its foundation, a run that uncovers a face-down
// card to another tableau pile, the waste card to a tableau pile, else a draw from the stock. A deal it cannot finish
// (a whole pass through the stock without a move) ends with the tutorial's win animation and a new deal, as the
// "Have fun" button does.
import 'package:flame/components.dart';
import 'package:flame/effects.dart';
import 'package:flame/game.dart';
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import 'aurora_gamestats.dart';
import 'step5/components/card.dart';
import 'step5/components/stock_pile.dart';
import 'step5/components/tableau_pile.dart';
import 'step5/components/waste_pile.dart';
import 'step5/klondike_game.dart';
import 'step5/klondike_world.dart';
import 'step5/pile.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await SystemChrome.setPreferredOrientations([
    DeviceOrientation.landscapeLeft,
    DeviceOrientation.landscapeRight,
  ]);
  runApp(klondike(openGameLog()));
}

Widget klondike(void Function(String) log) {
  final game = KlondikeGame();
  final stats = GameStats('flame-klondike', log);
  game
    ..add(stats)
    ..add(KlondikeAutoplay(stats));
  return GameStatsShell(
    stats: stats,
    child: GameWidget(game: game),
  );
}

class KlondikeAutoplay extends Component with HasGameReference<KlondikeGame> {
  KlondikeAutoplay(this.stats);

  final GameStats stats;
  KlondikeWorld? _deal;
  double _wait = 0;
  bool _moved = false;

  @override
  void update(double dt) {
    final world = game.world;
    if (!identical(world, _deal)) {
      // A new deal: let its cards fly out first.
      _deal = world;
      _wait = 2.5;
      _moved = false;
    }
    if (!stats.ready || !world.isMounted || !stats.idle) {
      if (_wait < 0.7) _wait = 0.7;
      return;
    }
    if ((_wait -= dt) > 0) return;
    if (world.cards.any((c) => c.children.any((e) => e is Effect))) return;
    _wait = 0.7;
    _step(world);
  }

  void _step(KlondikeWorld world) {
    final cards = world.cards;
    // A card to its foundation, as tapping it does.
    for (final card in cards) {
      final pile = card.pile;
      if (pile == null || pile is StockPile || card.isFaceDown) continue;
      if (pile.canMoveCard(card, MoveMethod.tap) &&
          !world.foundations.contains(pile) &&
          world.foundations[card.suit.value].canAcceptCard(card)) {
        card.handleTapUp();
        _moved = true;
        return;
      }
    }
    // A face-up run that covers a face-down card, onto another tableau pile.
    for (final from in world.tableauPiles) {
      final mine = cards.where((c) => c.pile == from);
      if (!mine.any((c) => c.isFaceDown)) continue;
      Card? run;
      for (final card in mine.where((c) => c.isFaceUp)) {
        if (run == null ||
            from.cardsOnTop(card).length > from.cardsOnTop(run).length) {
          run = card;
        }
      }
      if (run == null) continue;
      for (final to in world.tableauPiles) {
        if (to != from && to.canAcceptCard(run)) {
          _drop(from, run, to);
          return;
        }
      }
    }
    // The waste's top card onto a tableau pile.
    for (final card in cards) {
      if (card.pile is! WastePile ||
          !card.pile!.canMoveCard(card, MoveMethod.tap)) {
        continue;
      }
      for (final to in world.tableauPiles) {
        if (to.canAcceptCard(card)) {
          _drop(world.waste, card, to);
          return;
        }
      }
    }
    // Draw, or turn the waste over; a whole pass without a move ends the deal.
    if (!cards.any((c) => c.pile is StockPile)) {
      if (!_moved) {
        world.letsCelebrate();
        _wait = 1e9; // until the new deal
        return;
      }
      _moved = false;
    }
    final base = world.children.whereType<Card>().firstWhere(
      (c) => c.isBaseCard,
    );
    world.stock.handleTapUp(base);
  }

  /// What a successful drag and drop does.
  void _drop(Pile from, Card card, TableauPile to) {
    final attached = from is TableauPile ? from.cardsOnTop(card) : <Card>[];
    from.removeCard(card, MoveMethod.drag);
    to.dropCards(card, attached);
    _moved = true;
  }
}
