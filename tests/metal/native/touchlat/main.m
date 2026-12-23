// touchlat: an app whose every frame says which touch it answers, for touchlat.py.
//
// 16 x 4 black or white cells near the top of the screen spell 64 bits, most significant first: 0xb2, the display
// link's tick (16), the newest touch's x and y in 1/1024 of the screen (10 each), whether a finger is down (1), touches
// so far (7), the CRC-8 of those 52 bits (as 7 bytes, four zero bits in front), four zero bits. A display link redraws
// them every refresh, and a touch redraws them at once, in the same transaction as any app's answer to it. A square
// follows the finger. When a touch longer than 5 s ends, standard output gets a "touch <seconds> <x> <y>" line for each
// position of it, with the time the app got it.
//
// touchlat -pipelines N: instead, three rounds of N new render pipelines (a new constant each, so none is cached):
// one after the other, all at once through the completion handler, and from N threads; each with its times. A thread of
// its own draws meanwhile, and its longest pause is printed: a compile must not stop an app's drawing. The last line
// says how many times faster the N pipelines were ready when asked for at once.
//
// touchlat -stress CASE [N]: stress.m.
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

int stress(const char* self, NSString* what, unsigned n);

enum { COLUMNS = 16, ROWS = 4, KEEP = 65536 };

static struct { double t; uint16_t x, y; } moves[KEEP];

static uint8_t crc8(uint64_t v) {
	uint8_t c = 0;
	for (int i = 48; i >= 0; i -= 8) {
		c ^= (uint8_t)(v >> i);
		for (int b = 0; b < 8; b++) c = (uint8_t)(c & 0x80 ? c << 1 ^ 7 : c << 1);
	}
	return c;
}

@interface CodeView : UIView
@end

@implementation CodeView {
	CALayer* _cells[COLUMNS * ROWS];
	CALayer* _finger;
	uint64_t _shown;
	uint32_t _tick, _x, _y, _down, _touches;
	CADisplayLink* _link;
	double _began;
	size_t _kept;
}
- (instancetype)initWithFrame:(CGRect)r {
	self = [super initWithFrame:r];
	self.backgroundColor = UIColor.darkGrayColor;
	_finger = [CALayer layer];
	_finger.backgroundColor = UIColor.orangeColor.CGColor;
	[self.layer addSublayer:_finger];
	for (int i = 0; i < COLUMNS * ROWS; i++) {
		_cells[i] = [CALayer layer];
		_cells[i].backgroundColor = UIColor.blackColor.CGColor;
		[self.layer addSublayer:_cells[i]];
	}
	return self;
}
- (void)layoutSubviews {
	[super layoutSubviews];
	CGFloat w = self.bounds.size.width / 18, h = self.bounds.size.height / 40;
	printf("size %g %g\n", self.bounds.size.width, self.bounds.size.height);
	[CATransaction begin];
	[CATransaction setDisableActions:YES];
	for (int i = 0; i < COLUMNS * ROWS; i++) _cells[i].frame = CGRectMake((1 + i % COLUMNS) * w, (4 + i / COLUMNS) * h, w, h);
	_finger.bounds = CGRectMake(0, 0, 60, 60);
	[CATransaction commit];
}
- (void)didMoveToWindow {
	if (!self.window || _link) return;
	_link = [CADisplayLink displayLinkWithTarget:self selector:@selector(refresh:)];
	float hz = self.window.screen.maximumFramesPerSecond;
	_link.preferredFrameRateRange = CAFrameRateRangeMake(hz, hz, hz);
	[_link addToRunLoop:NSRunLoop.mainRunLoop forMode:NSRunLoopCommonModes];
	printf("ready %g Hz\n", hz);
}
- (void)refresh:(CADisplayLink*)l {
	// the refresh this frame is for: one the app missed leaves a gap in the ticks
	_tick = (uint32_t)llround(l.targetTimestamp * self.window.screen.maximumFramesPerSecond) & 0xffff;
	[self draw];
}
- (void)draw {
	uint64_t v = 0xb2ull << 44 | (uint64_t)_tick << 28 | _x << 18 | _y << 8 | _down << 7 | (_touches & 0x7f);
	v = v << 12 | (uint64_t)crc8(v) << 4;
	uint64_t changed = v ^ _shown;
	[CATransaction begin];
	[CATransaction setDisableActions:YES];
	for (int i = 0; i < COLUMNS * ROWS; i++) {
		uint64_t bit = 1ull << (63 - i);
		if (changed & bit) _cells[i].backgroundColor = (v & bit ? UIColor.whiteColor : UIColor.blackColor).CGColor;
	}
	_finger.position = CGPointMake(_x * self.bounds.size.width / 1024, _y * self.bounds.size.height / 1024);
	[CATransaction commit];
	_shown = v;
}
- (void)at:(NSSet<UITouch*>*)touches {
	CGPoint p = [touches.anyObject locationInView:self];
	_x = (uint32_t)MIN(MAX(p.x / self.bounds.size.width * 1024, 0), 1023);
	_y = (uint32_t)MIN(MAX(p.y / self.bounds.size.height * 1024, 0), 1023);
	if (_kept < KEEP) {
		moves[_kept].t = CACurrentMediaTime();
		moves[_kept].x = (uint16_t)_x;
		moves[_kept++].y = (uint16_t)_y;
	}
	[self draw];
}
- (void)touchesBegan:(NSSet<UITouch*>*)touches withEvent:(UIEvent*)event {
	(void)event;
	_began = CACurrentMediaTime();
	_kept = 0;
	_down = 1;
	_touches++;
	[self at:touches];
}
- (void)touchesMoved:(NSSet<UITouch*>*)touches withEvent:(UIEvent*)event {
	(void)event;
	[self at:touches];
}
- (void)touchesEnded:(NSSet<UITouch*>*)touches withEvent:(UIEvent*)event {
	(void)event;
	_down = 0;
	[self at:touches];
	if (CACurrentMediaTime() - _began < 5) return;
	for (size_t i = 0; i < _kept; i++) printf("touch %.6f %u %u\n", moves[i].t, moves[i].x, moves[i].y);
	printf("touches %zu\n", _kept);
	fflush(stdout);
}
- (void)touchesCancelled:(NSSet<UITouch*>*)touches withEvent:(UIEvent*)event {
	printf("touch cancelled\n");
	[self touchesEnded:touches withEvent:event];
}
@end

static NSString* const SHADER =
	@"#include <metal_stdlib>\nusing namespace metal;\nconstant uint k [[function_constant(0)]];\n"
	 "vertex float4 v(uint i [[vertex_id]]) { return float4(float(i & 1) * 4 - 1, float(i >> 1) * 4 - 1, 0, 1); }\n"
	 "fragment float4 f(float4 p [[position]]) {\n"
	 "  float4 c = float4(p.xy / 1000, 0, 1);\n"
	 "  for (uint i = 0; i < 4; i++) c = fract(c * 1.7 + sin(c.yzwx + float(k) * 1e-6));\n  return c;\n}\n";

static struct { _Atomic unsigned frames; _Atomic double longest, since; _Atomic int stop; } drawn;
// From now on only pauses from now on count, also of the frame that is under way.
static void drawn_anew(double now) { drawn.since = now; drawn.frames = 0; drawn.longest = 0; }

// Clears a small texture every 4 ms, on a command queue of its own, and waits for each frame.
static void draw_on(id<MTLDevice> dev) {
	id<MTLCommandQueue> queue = [dev newCommandQueue];
	MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:64 height:64 mipmapped:NO];
	d.usage = MTLTextureUsageRenderTarget;
	d.storageMode = MTLStorageModePrivate;
	id<MTLTexture> target = [dev newTextureWithDescriptor:d];
	double last = CACurrentMediaTime();
	while (!drawn.stop) {
		@autoreleasepool {
			MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
			pass.colorAttachments[0].texture = target;
			pass.colorAttachments[0].loadAction = MTLLoadActionClear;
			pass.colorAttachments[0].storeAction = MTLStoreActionStore;
			id<MTLCommandBuffer> b = [queue commandBuffer];
			[[b renderCommandEncoderWithDescriptor:pass] endEncoding];
			[b commit];
			[b waitUntilCompleted];
		}
		double now = CACurrentMediaTime();
		double from = MAX(last, drawn.since);
		if (now - from > drawn.longest) drawn.longest = now - from;
		last = now;
		drawn.frames++;
		usleep(4000);
	}
}

static void pipelines(unsigned n) {
	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	double walls[4];
	[NSThread detachNewThreadWithBlock:^{ draw_on(dev); }];
	NSError* e = nil;
	id<MTLLibrary> lib = [dev newLibraryWithSource:SHADER options:nil error:&e];
	if (!lib) { printf("pipelines: no library: %s\npipelines done\n", e.localizedDescription.UTF8String); return; }
	id<MTLFunction> v = [lib newFunctionWithName:@"v"];
	const char* names[] = { "warm-up", "one after the other", "completion handlers", "threads" };
	uint32_t key = arc4random();
	for (int round = 0; round < 4; round++) {
		drawn_anew(CACurrentMediaTime());
		NSMutableArray* descriptors = [NSMutableArray array];
		for (unsigned i = 0; i < n; i++) {
			MTLFunctionConstantValues* c = [MTLFunctionConstantValues new];
			uint32_t k = key++;
			[c setConstantValue:&k type:MTLDataTypeUInt atIndex:0];
			id<MTLFunction> f = [lib newFunctionWithName:@"f" constantValues:c error:&e];
			if (!f) { printf("pipelines: no function: %s\npipelines done\n", e.localizedDescription.UTF8String); return; }
			MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
			d.vertexFunction = v;
			d.fragmentFunction = f;
			d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
			[descriptors addObject:d];
		}
		double* t = calloc(2 * n, sizeof *t);
		__block _Atomic int failed = 0;
		double functions = drawn.longest, begun = CACurrentMediaTime(), issued = 0;
		drawn_anew(begun);
		if (round == 2) {
			dispatch_group_t g = dispatch_group_create();
			for (unsigned i = 0; i < n; i++) {
				dispatch_group_enter(g);
				t[2 * i] = CACurrentMediaTime();
				[dev newRenderPipelineStateWithDescriptor:descriptors[i] completionHandler:^(id<MTLRenderPipelineState> p, NSError* why) {
					(void)why;
					t[2 * i + 1] = CACurrentMediaTime();
					if (!p) failed++;
					dispatch_group_leave(g);
				}];
			}
			issued = CACurrentMediaTime();
			dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
		} else {
			void (^one)(size_t) = ^(size_t i) {
				t[2 * i] = CACurrentMediaTime();
				if (![dev newRenderPipelineStateWithDescriptor:descriptors[i] error:NULL]) failed++;
				t[2 * i + 1] = CACurrentMediaTime();
			};
			if (round == 3) {   // a thread each: dispatch_apply would stop at the cores
				dispatch_group_t g = dispatch_group_create();
				for (unsigned i = 0; i < n; i++) {
					dispatch_group_enter(g);
					[NSThread detachNewThreadWithBlock:^{ one(i); dispatch_group_leave(g); }];
				}
				dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
			} else for (unsigned i = 0; i < n; i++) one(i);
		}
		double wall = CACurrentMediaTime() - begun, sum = 0;
		for (unsigned i = 0; i < n; i++) sum += t[2 * i + 1] - t[2 * i];
		printf("pipelines: %s: %u in %.1f ms, %.1f ms each, %d failed", names[round], n, wall * 1e3, sum / n * 1e3, failed);
		if (issued) printf(", the calls returned after %.1f ms", (issued - begun) * 1e3);
		printf("; ended at");
		for (unsigned i = 0; i < n; i++) printf(" %.0f", (t[2 * i + 1] - begun) * 1e3);
		printf("\npipelines drawing: %s: %u frames meanwhile, longest pause %.0f ms (%.0f ms while their functions were made)\n", names[round],
			drawn.frames, drawn.longest * 1e3, functions * 1e3);
		fflush(stdout);
		free(t);
		walls[round] = wall;
	}
	drawn.stop = 1;
	printf("pipelines at once: %.1f times faster through completion handlers, %.1f times from threads\n", walls[1] / walls[2], walls[1] / walls[3]);
	printf("pipelines done\n");
	fflush(stdout);
}

@interface Scene : UIResponder <UIWindowSceneDelegate>
@property(nonatomic, strong) UIWindow* window;
@end
@implementation Scene
- (void)scene:(UIScene*)scene willConnectToSession:(UISceneSession*)session options:(UISceneConnectionOptions*)options {
	(void)session, (void)options;
	self.window = [[UIWindow alloc] initWithWindowScene:(UIWindowScene*)scene];
	UIViewController* c = [UIViewController new];
	NSInteger n = [NSUserDefaults.standardUserDefaults integerForKey:@"pipelines"];
	if (n <= 0) c.view = [[CodeView alloc] initWithFrame:self.window.bounds];
	self.window.rootViewController = c;
	[self.window makeKeyAndVisible];
	if (n > 0) dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ pipelines((unsigned)MIN(n, 64)); });
}
@end

@interface App : UIResponder <UIApplicationDelegate>
@end
@implementation App
- (UISceneConfiguration*)application:(UIApplication*)app configurationForConnectingSceneSession:(UISceneSession*)session
	options:(UISceneConnectionOptions*)options {
	(void)app, (void)options;
	UISceneConfiguration* c = [[UISceneConfiguration alloc] initWithName:nil sessionRole:session.role];
	c.delegateClass = Scene.class;
	return c;
}
@end

int main(int argc, char** argv) {
	setvbuf(stdout, NULL, _IOLBF, 0);
	if (argc > 2 && !strcmp(argv[1], "-stress")) return stress(argv[0], @(argv[2]), argc > 3 ? (unsigned)atoi(argv[3]) : 0);
	@autoreleasepool { return UIApplicationMain(argc, argv, nil, NSStringFromClass(App.class)); }
}
