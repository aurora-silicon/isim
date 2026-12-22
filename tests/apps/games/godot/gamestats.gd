extends Node
## GAMESTAT autoload for the Godot test titles (tests/apps/games/godot).
##
## Every second it prints (and appends to user://gamestats.txt, flushed)
##   GAMESTAT name=<name> t=<sec> frames=<n> fps=<f> p50_ms=<x> p99_ms=<y> max_ms=<z>
## from the per-frame `_process` deltas of that second, plus `GAMESTAT ready` once the first frame is drawn and
## `GAMESTAT renderer ...` with the rendering method and driver Godot actually runs.
##
## Touch-to-photon marker: a 64x64 px square (16 px from the top-left corner, CanvasLayer 128) that is black, and
## white while a touch or joypad button 0 (A) is held; every press prints `GAMESTAT touch down`.
##
## Project settings it reads (build.sh writes them):
##   gamestats/name                   the name in the GAMESTAT lines
##   gamestats/autostart              "NodePath:method" (relative to the current scene, or absolute such as
##                                    "/root/GameStats:reload_scene"), called once the first frame is drawn, so the
##                                    game starts without a menu tap
##   gamestats/autorestart_visible    NodePath of a control: while it is visible (a game-over "Start" button), the
##                                    autorestart call is made after 2 s
##   gamestats/autorestart            "NodePath:method" for that restart (default: the autostart call)
##   gamestats/touch_dirs             "left,right,up,down" action names: a held touch presses the actions toward the
##                                    touch point, seen from the screen center (games without their own touch controls);
##                                    an empty name leaves that direction unbound ("move_left,move_right,jump,")
##   gamestats/touch_tap              an action pressed for 100 ms by a tap (a touch released within 250 ms that barely
##                                    moved)
##   gamestats/joy_drop_buttons       joypad button indices ("11,12,13,14,15") removed from every action first: demos
##                                    that still carry Godot 3 button numbers (Start 11, d-pad 12-15) map them to the
##                                    wrong Godot 4 buttons (d-pad up 11, d-pad down/left/right 12-14, misc 15)
##   gamestats/joy_dirs               "left,right,up,down" action names that get the left stick and the d-pad added
##                                    (empty names allowed, as in touch_dirs)
##   gamestats/joy_a                  an action that gets joypad button 0 (A) added

const MARKER_PX := 64.0
const MARKER_OFFSET_PX := 16.0

var game_name := "godot"
var start_ms := 0
var window_start_ms := 0
var deltas_ms := PackedFloat64Array()
var total_frames := 0
var out: FileAccess
var ready_done := false
var touches := {}
var joy_held := false
var layer: CanvasLayer
var marker: ColorRect
var autostart := ""
var autorestart := ""
var autorestart_path := ""
var restart_visible_ms := 0
var touch_dirs := PackedStringArray()
var dirs_down := {}
var touch_tap := ""
var tap_starts := {}
var tap_release_ms := 0

const TAP_MAX_MS := 250
const TAP_HOLD_MS := 100


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	process_priority = -1000
	game_name = str(ProjectSettings.get_setting("gamestats/name", ProjectSettings.get_setting("application/config/name", "godot")))
	game_name = game_name.replace(" ", "_")
	autostart = str(ProjectSettings.get_setting("gamestats/autostart", ""))
	autorestart = str(ProjectSettings.get_setting("gamestats/autorestart", autostart))
	autorestart_path = str(ProjectSettings.get_setting("gamestats/autorestart_visible", ""))
	var dirs := str(ProjectSettings.get_setting("gamestats/touch_dirs", ""))
	if dirs != "":
		touch_dirs = dirs.split(",")
	touch_tap = str(ProjectSettings.get_setting("gamestats/touch_tap", ""))
	if touch_tap != "" and not InputMap.has_action(touch_tap):
		_emit("GAMESTAT touch_tap missing action %s" % touch_tap)
		touch_tap = ""
	_bind_joypad()
	_mute_all()
	layer = CanvasLayer.new()
	layer.layer = 128
	add_child(layer)
	marker = ColorRect.new()
	marker.color = Color.BLACK
	marker.mouse_filter = Control.MOUSE_FILTER_IGNORE
	layer.add_child(marker)
	_place_marker()
	get_tree().root.size_changed.connect(_place_marker)
	if FileAccess.file_exists("user://gamestats.txt"):
		out = FileAccess.open("user://gamestats.txt", FileAccess.READ_WRITE)
		if out:
			out.seek_end()
	else:
		out = FileAccess.open("user://gamestats.txt", FileAccess.WRITE)
	start_ms = Time.get_ticks_msec()
	window_start_ms = start_ms


func _bind_joypad() -> void:
	var drop := str(ProjectSettings.get_setting("gamestats/joy_drop_buttons", "")).split(",", false)
	if not drop.is_empty():
		for action in InputMap.get_actions():
			for ev in InputMap.action_get_events(action):
				if ev is InputEventJoypadButton and drop.has(str(ev.button_index)):
					InputMap.action_erase_event(action, ev)
	var dirs := str(ProjectSettings.get_setting("gamestats/joy_dirs", "")).split(",")
	if dirs.size() == 4:
		var axes := [[JOY_AXIS_LEFT_X, -1.0], [JOY_AXIS_LEFT_X, 1.0], [JOY_AXIS_LEFT_Y, -1.0], [JOY_AXIS_LEFT_Y, 1.0]]
		var pads := [JOY_BUTTON_DPAD_LEFT, JOY_BUTTON_DPAD_RIGHT, JOY_BUTTON_DPAD_UP, JOY_BUTTON_DPAD_DOWN]
		for i in 4:
			if dirs[i] == "":
				continue
			if not InputMap.has_action(dirs[i]):
				InputMap.add_action(dirs[i])
			var m := InputEventJoypadMotion.new()
			m.device = -1
			m.axis = axes[i][0]
			m.axis_value = axes[i][1]
			InputMap.action_add_event(dirs[i], m)
			var b := InputEventJoypadButton.new()
			b.device = -1
			b.button_index = pads[i]
			InputMap.action_add_event(dirs[i], b)
	var a := str(ProjectSettings.get_setting("gamestats/joy_a", ""))
	if a != "":
		if not InputMap.has_action(a):
			InputMap.add_action(a)
		var b := InputEventJoypadButton.new()
		b.device = -1
		b.button_index = JOY_BUTTON_A
		InputMap.action_add_event(a, b)


func _mute_all() -> void:
	for i in AudioServer.bus_count:
		AudioServer.set_bus_mute(i, true)
		AudioServer.set_bus_volume_db(i, -80.0)


func _emit(line: String) -> void:
	print(line)
	if out:
		out.store_line(line)
		out.flush()


# the marker's size and offset in physical pixels: undo the window's stretch transform
func _place_marker() -> void:
	if marker == null:
		return
	var xf := get_tree().root.get_final_transform()
	var s := xf.get_scale()
	var sx := s.x if s.x > 0.0 else 1.0
	var sy := s.y if s.y > 0.0 else 1.0
	marker.size = Vector2(MARKER_PX / sx, MARKER_PX / sy)
	marker.position = Vector2((MARKER_OFFSET_PX - xf.origin.x) / sx, (MARKER_OFFSET_PX - xf.origin.y) / sy)


func _update_marker() -> void:
	marker.color = Color.WHITE if (not touches.is_empty() or joy_held) else Color.BLACK


func _input(event: InputEvent) -> void:
	if event is InputEventScreenTouch:
		if event.pressed:
			if not touches.has(event.index):
				_emit("GAMESTAT touch down")
				tap_starts[event.index] = [Time.get_ticks_msec(), event.position]
			touches[event.index] = event.position
		else:
			touches.erase(event.index)
			_tap_end(event.index, event.position)
		_update_marker()
		_steer()
	elif event is InputEventScreenDrag:
		if touches.has(event.index):
			touches[event.index] = event.position
			_steer()
	elif event is InputEventJoypadButton and event.button_index == JOY_BUTTON_A:
		if event.pressed and not joy_held:
			_emit("GAMESTAT touch down")
		joy_held = event.pressed
		_update_marker()


# a held touch steers through the touch_dirs actions (left,right,up,down)
func _steer() -> void:
	if touch_dirs.size() < 4:
		return
	var want := {}
	if not touches.is_empty():
		# _input gets touch positions in the viewport's coordinates
		var vp := get_viewport().get_visible_rect()
		var p: Vector2 = touches.values()[0]
		var d := p - vp.get_center()
		var dead := minf(vp.size.x, vp.size.y) * 0.08
		if d.x < -dead:
			want[touch_dirs[0]] = true
		if d.x > dead:
			want[touch_dirs[1]] = true
		if d.y < -dead:
			want[touch_dirs[2]] = true
		if d.y > dead:
			want[touch_dirs[3]] = true
	for a in touch_dirs:
		if a == "":
			continue
		var on := want.has(a)
		if on != dirs_down.has(a):
			if on:
				Input.action_press(a)
				dirs_down[a] = true
			else:
				Input.action_release(a)
				dirs_down.erase(a)


# a short touch that barely moved presses the touch_tap action for TAP_HOLD_MS (_process releases it)
func _tap_end(index: int, pos: Vector2) -> void:
	var start: Array = tap_starts.get(index, [])
	tap_starts.erase(index)
	if touch_tap == "" or start.is_empty():
		return
	var vp := get_viewport().get_visible_rect()
	var slop := minf(vp.size.x, vp.size.y) * 0.05
	var t0: int = start[0]
	var start_pos: Vector2 = start[1]
	if Time.get_ticks_msec() - t0 <= TAP_MAX_MS and pos.distance_to(start_pos) <= slop:
		Input.action_press(touch_tap)
		tap_release_ms = Time.get_ticks_msec() + TAP_HOLD_MS


## for "/root/GameStats:reload_scene" as an autostart or autorestart call: restart a game that has no restart method
func reload_scene() -> void:
	get_tree().reload_current_scene()


func _run_autostart(spec: String) -> void:
	if spec == "" or not spec.contains(":"):
		return
	var scene := get_tree().current_scene
	if scene == null:
		return
	var parts := spec.rsplit(":", true, 1)
	var node: Node = scene.get_node_or_null(NodePath(parts[0])) if parts[0] != "." else scene
	if node and node.has_method(parts[1]):
		_emit("GAMESTAT autostart %s" % spec)
		node.call(parts[1])
	else:
		_emit("GAMESTAT autostart missing %s" % spec)


func _first_frame() -> void:
	# the headless display server (the Linux smoke run) draws nothing, so frame_post_draw never comes
	if DisplayServer.get_name() == "headless":
		await get_tree().process_frame
	else:
		await RenderingServer.frame_post_draw
	_emit("GAMESTAT ready")
	_emit("GAMESTAT renderer method=%s driver=%s adapter=%s" % [
		RenderingServer.get_current_rendering_method(),
		RenderingServer.get_current_rendering_driver_name(),
		RenderingServer.get_video_adapter_name().replace(" ", "_")])
	_mute_all()
	_run_autostart(autostart)


func _process(delta: float) -> void:
	if not ready_done:
		ready_done = true
		_first_frame()
	total_frames += 1
	deltas_ms.append(delta * 1000.0)
	var now := Time.get_ticks_msec()
	if tap_release_ms != 0 and now >= tap_release_ms:
		tap_release_ms = 0
		Input.action_release(touch_tap)
	if autorestart_path != "":
		var scene := get_tree().current_scene
		var c: Node = scene.get_node_or_null(NodePath(autorestart_path)) if scene else null
		if c is CanvasItem and c.is_visible_in_tree():
			if restart_visible_ms == 0:
				restart_visible_ms = now
			elif now - restart_visible_ms > 2000:
				restart_visible_ms = 0
				_run_autostart(autorestart)
		else:
			restart_visible_ms = 0
	if now - window_start_ms >= 1000:
		_report(now)


func _report(now: int) -> void:
	var n := deltas_ms.size()
	var sorted := deltas_ms.duplicate()
	sorted.sort()
	var p50: float = sorted[int(floor((n - 1) * 0.5))] if n > 0 else 0.0
	var p99: float = sorted[int(floor((n - 1) * 0.99))] if n > 0 else 0.0
	var mx: float = sorted[n - 1] if n > 0 else 0.0
	var fps := n * 1000.0 / float(now - window_start_ms)
	_emit("GAMESTAT name=%s t=%.1f frames=%d fps=%.1f p50_ms=%.2f p99_ms=%.2f max_ms=%.2f" % [
		game_name, (now - start_ms) / 1000.0, total_frames, fps, p50, p99, mx])
	deltas_ms.clear()
	window_start_ms = now
