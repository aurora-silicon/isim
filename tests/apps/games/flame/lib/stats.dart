// SPDX-License-Identifier: MIT
import 'dart:io';

/// Uses the Flame ticker interval, before any simulation time step limits.
class FrameStats {
  FrameStats(this.log);

  final void Function(String) log;
  final _samples = <double>[];
  double _elapsed = 0, _window = 0;
  int _next = 1;

  void add(double dt) {
    if (dt <= 0) return;
    _elapsed += dt;
    _window += dt;
    _samples.add(dt * 1000);
    if (_elapsed < _next) return;
    _samples.sort();
    final n = _samples.length;
    String percentile(double fraction) =>
        _samples[(n * fraction).ceil() - 1].toStringAsFixed(2);
    log(
      'GAMESTAT name=flame t=${_elapsed.floor()} frames=$n '
      'fps=${(n / _window).toStringAsFixed(2)} '
      'p50_ms=${percentile(.5)} p99_ms=${percentile(.99)} '
      'max_ms=${_samples.last.toStringAsFixed(2)}',
    );
    _next = _elapsed.floor() + 1;
    _samples.clear();
    _window = 0;
  }
}

void Function(String) openGameLog() {
  final home = Platform.environment['HOME'] ?? Directory.systemTemp.parent.path;
  final file = File('$home/Documents/gamestats.txt');
  Future<void> writes = Future.value();
  return (line) {
    print(line);
    // Serialize appends off the render path, including rapid touch events.
    writes = writes.then((_) async {
      try {
        await file.parent.create(recursive: true);
        await file.writeAsString('$line\n', mode: FileMode.append, flush: true);
      } on FileSystemException catch (error) {
        stderr.writeln(error);
      }
    });
  };
}
