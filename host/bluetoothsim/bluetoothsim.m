// x86Sim: Bluetooth LE with virtual peripherals, a stand-in for bluetoothd's com.apple.server.bluetooth.le.att.xpc.
//
// Apple's simulators have no Bluetooth: MobileGestalt answers "bluetooth" true (the device type's capabilities), so an
// app's CBCentralManager connects to com.apple.server.bluetooth.le.att.xpc (-[CBXpcConnection
// initWithDelegate:queue:options:sessionType:]); no simulator runs bluetoothd, the connection is invalid at once and
// -[CBManager xpcConnectionIsInvalid] sets the state to .unsupported. This job (x86sim-ctl boot:
// com.x86sim.bluetoothsim, MachServices com.apple.server.bluetooth.le.att.xpc, started at the first lookup; only on a
// device with the "bluetooth" feature, which x86sim bluetooth add turns on) answers that connection with the messages
// bluetoothd sends, for peripherals described in JSON files.
//
// Wire format (CoreBluetooth 2701.7.1 in the iOS 27.2 simulator runtime, CBXpcConnection): every message is
// {kCBMsgId: int64, kCBMsgArgs: dictionary}; the ids are kXpcMsgNames' indexes (CBMsgIdCheckIn = 1, ...). A client
// checks in (1); the answer CBMsgIdReadyForTCC (3) {kCBMsgArgRequiresTCC} makes it send CBMsgIdTCCDone (4) (the
// simulator's CoreBluetooth has no TCC check: -[CBManager checkBTTCCAuth]), after which CBMsgIdStateUpdated (6)
// {kCBMsgArgState} sets CBManager.state. Then, central side:
//   -> Scan 77 {kCBMsgArgUUIDs: [service UUID data], kCBMsgArgOptions}   <- PeripheralDiscovered 92 {kCBMsgArgDeviceUUID,
//      kCBMsgArgName, kCBMsgArgRssi, kCBMsgArgAdvertisementData (service UUIDs as data; service data as a flat
//      [uuid, value, ...] array: XPC keys are strings)}                 -> StopScan 79
//   -> ConnectPeripheral 80 / CancelPeripheralConnection 81 {kCBMsgArgDeviceUUID}  <- PeripheralConnectionCompleted 93 /
//      PeripheralDisconnectionCompleted 95 {kCBMsgArgDeviceUUID, kCBMsgArgResult (0; 313 = CBError.peripheralDisconnected)}
//   -> PeripheralDiscoverServices 193 / ServiceDiscoverCharacteristics 208 / CharacteristicDiscoverDescriptors 215
//      <- 198 {kCBMsgArgServices} / 210 {kCBMsgArgServiceStartHandle, kCBMsgArgCharacteristics} / 220 {kCBMsgArgDescriptors}
//   -> CharacteristicReadValue 211 / WriteValue 212 {kCBMsgArgData, kCBMsgArgType} / NotifyValue 214 {kCBMsgArgState}
//      <- CharacteristicValueUpdated 216 {kCBMsgArgData} (reads and notifications) / ValueWritten 217 / ValueNotifying 219;
//      a write without response is acknowledged by ReadyForUpdates 62 (canSendWriteWithoutResponse comes back)
//   -> PeripheralReadRSSI 192  <- PeripheralRSSIUpdated 197 {kCBMsgArgData: rssi}
//   -> RetrievePeripheralsWithIdentifiers 69 / RetrieveConnectedPeripheralsWithServices 73 (synchronous: the reply's
//      kCBMsgArgDevices)
// Attributes are addressed by GATT handles this job assigns (a service's start/end handle, a characteristic's
// declaration and value handle, a descriptor's handle), as on a real link; errors are kCBMsgArgResult codes
// (+[NSError(CoreBluetooth) errorWithInfo:]: 1000 + an ATT error, e.g. 1002 read not permitted).
//
// State lives in <data>/x86sim-bluetooth (the device's data directory, SIMULATOR_SHARED_RESOURCES_DIRECTORY here):
//   power             "off": CBManager.state .poweredOff; else .poweredOn. (A device without the "bluetooth" feature,
//                     the default, has no such job: as in Apple's simulators, the service does not exist.)
//   peripherals/*.json  one virtual peripheral each (docs/protocols/BLUETOOTH.md)
//   commands/*.json   one-shot requests from x86sim bluetooth notify: {peripheral, characteristic, value (hex)}
//   log.jsonl         what apps did (scan, connect, read, write, subscribe, notify, disconnect), one JSON line each
//   status.json       clients, connections and subscriptions now
// A Linux inotify watch on the directory (Darling processes make Linux syscalls directly: openurl's "svc #0xfffe")
// picks up changes at once; a peripheral file removed while connected disconnects it (313), one added while a client
// scans is discovered, a pending connection to it completes.
#import <Foundation/Foundation.h>
#include <xpc/xpc.h>
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

// marked unavailable in the simulator SDKs' headers, but libxpc has them (as host/nisimhost)
extern xpc_connection_t bt_create_mach_service(const char*, dispatch_queue_t, uint64_t) __asm__("_xpc_connection_create_mach_service");
extern pid_t bt_get_pid(xpc_connection_t) __asm__("_xpc_connection_get_pid");

#define SERVICE "com.apple.server.bluetooth.le.att.xpc"
#define LOG(...) do { fprintf(stderr, "bluetoothsim: " __VA_ARGS__); fputc('\n', stderr); } while (0)

enum {
	MsgStartAdvertising = 38, MsgStopAdvertising = 39, MsgAddService = 42, MsgRemoveService = 43, MsgRemoveAllServices = 44,
	MsgRespondToRequest = 45, MsgSendValueNotification = 46, MsgAdvertisingStarted = 53, MsgAdvertisingStopped = 54,
	MsgServiceAdded = 57, MsgGetAttribute = 58, MsgSetAttributes = 59, MsgNotificationAdded = 60, MsgNotificationRemoved = 61,
	MsgCheckIn = 1, MsgCheckOut = 2, MsgReadyForTCC = 3, MsgTCCDone = 4, MsgStateUpdated = 6, MsgReadyForUpdates = 62,
	MsgRetrieveWithIdentifiers = 69, MsgRetrieveConnected = 73, MsgScan = 77, MsgUpdateScan = 78, MsgStopScan = 79,
	MsgConnect = 80, MsgCancelConnection = 81, MsgDiscovered = 92, MsgConnected = 93, MsgDisconnected = 95,
	MsgReadRSSI = 192, MsgDiscoverServices = 193, MsgRSSIUpdated = 197, MsgServicesDiscovered = 198,
	MsgDiscoverIncluded = 207, MsgDiscoverCharacteristics = 208, MsgIncludedDiscovered = 209, MsgCharacteristicsDiscovered = 210,
	MsgReadValue = 211, MsgWriteValue = 212, MsgNotifyValue = 214, MsgDiscoverDescriptors = 215, MsgValueUpdated = 216,
	MsgValueWritten = 217, MsgValueNotifying = 219, MsgDescriptorsDiscovered = 220, MsgReadDescriptor = 221,
	MsgWriteDescriptor = 222, MsgDescriptorUpdated = 223, MsgDescriptorWritten = 224,
};
enum { StatePoweredOff = 4, StatePoweredOn = 5 };
enum { ResultOK = 0, ResultDisconnected = 313, ResultInvalidHandle = 1001, ResultReadNotPermitted = 1002,
	ResultWriteNotPermitted = 1003 };

static dispatch_queue_t q;
static NSString* dir;

// MARK: values

static NSString* hexOf(NSData* d)
{
	NSMutableString* s = [NSMutableString stringWithCapacity:d.length * 2];
	const uint8_t* b = d.bytes;
	for (NSUInteger i = 0; i < d.length; i++)
		[s appendFormat:@"%02x", b[i]];
	return s;
}
static NSData* dataFromHex(NSString* h)
{
	h = [[h stringByReplacingOccurrencesOfString:@" " withString:@""] stringByReplacingOccurrencesOfString:@":" withString:@""];
	if ([h hasPrefix:@"0x"] || [h hasPrefix:@"0X"])
		h = [h substringFromIndex:2];
	if (h.length % 2)
		return nil;
	NSMutableData* d = [NSMutableData dataWithCapacity:h.length / 2];
	for (NSUInteger i = 0; i < h.length; i += 2) {
		unsigned v;
		NSScanner* sc = [NSScanner scannerWithString:[h substringWithRange:NSMakeRange(i, 2)]];
		if (![sc scanHexInt:&v])
			return nil;
		uint8_t b = v;
		[d appendBytes:&b length:1];
	}
	return d;
}
// a JSON value: "0a1b" (hex), {"hex": "..."}, {"text": "..."} (UTF-8), {"base64": "..."}, a number (one byte)
static NSData* valueData(id v)
{
	if ([v isKindOfClass:NSString.class])
		return dataFromHex(v);
	if ([v isKindOfClass:NSNumber.class]) {
		uint8_t b = [v unsignedCharValue];
		return [NSData dataWithBytes:&b length:1];
	}
	if ([v isKindOfClass:NSDictionary.class]) {
		if (v[@"text"])
			return [v[@"text"] dataUsingEncoding:NSUTF8StringEncoding];
		if (v[@"base64"])
			return [[NSData alloc] initWithBase64EncodedString:v[@"base64"] options:0];
		if (v[@"hex"])
			return dataFromHex(v[@"hex"]);
	}
	return nil;
}
// a UUID string as CBUUID.data: 16-bit and 32-bit forms (and 128-bit ones on the Bluetooth base UUID) shortened, as
// +[CBUUID UUIDWithString:] does, so the data compares equal to what an app's CBUUID sends
static NSData* uuidData(NSString* s)
{
	s = s.uppercaseString;
	if (s.length == 36 && [s hasSuffix:@"-0000-1000-8000-00805F9B34FB"])
		s = [[s substringToIndex:8] hasPrefix:@"0000"] ? [s substringWithRange:NSMakeRange(4, 4)] : [s substringToIndex:8];
	if (s.length == 4 || s.length == 8)
		return dataFromHex(s);
	NSUUID* u = [[NSUUID alloc] initWithUUIDString:s];
	if (!u)
		return nil;
	uuid_t b;
	[u getUUIDBytes:b];
	return [NSData dataWithBytes:b length:16];
}
static NSString* uuidString(NSData* d)
{
	if (d.length != 16)
		return hexOf(d).uppercaseString;
	const uint8_t* b = d.bytes;
	return [[[NSUUID alloc] initWithUUIDBytes:b] UUIDString];
}
// a stable identifier for a peripheral without one: a name-based (v5-style) UUID, so the same file gives the same
// CBPeripheral.identifier across restarts (retrievePeripherals(withIdentifiers:) works as with a bonded device)
static NSUUID* nameUUID(NSString* name)
{
	uint8_t h[16] = { 0x78, 0x38, 0x36, 0x53, 0x69, 0x6d, 0x42, 0x54 };   // "x86SimBT"
	const char* s = name.UTF8String;
	uint64_t a = 0xcbf29ce484222325ull, b = 0x84222325cbf29ce4ull;
	for (; *s; s++) {
		a = (a ^ (uint8_t) *s) * 0x100000001b3ull;
		b = (b ^ (uint8_t) *s) * 0x100000001b3ull + 0x9e3779b97f4a7c15ull;
	}
	memcpy(h, &a, 8);
	memcpy(h + 8, &b, 8);
	h[6] = (h[6] & 0x0f) | 0x50;
	h[8] = (h[8] & 0x3f) | 0x80;
	return [[NSUUID alloc] initWithUUIDBytes:h];
}

// Foundation <-> XPC, as CBXpcCreateXPCObjectWithNSObject / CBXpcCreateNSObjectWithXpcObject do on the app's side
static xpc_object_t toXPC(id o)
{
	if ([o isKindOfClass:NSNumber.class]) {
		if (CFGetTypeID((__bridge CFTypeRef) o) == CFBooleanGetTypeID())
			return xpc_bool_create([o boolValue]);
		if (CFNumberIsFloatType((__bridge CFNumberRef) o))
			return xpc_double_create([o doubleValue]);
		return xpc_int64_create([o longLongValue]);
	}
	if ([o isKindOfClass:NSString.class])
		return xpc_string_create([o UTF8String]);
	if ([o isKindOfClass:NSData.class])
		return xpc_data_create([o bytes], [o length]);
	if ([o isKindOfClass:NSUUID.class]) {
		uuid_t b;
		[o getUUIDBytes:b];
		return xpc_uuid_create(b);
	}
	if ([o isKindOfClass:NSArray.class]) {
		xpc_object_t a = xpc_array_create(NULL, 0);
		for (id e in o) {
			xpc_object_t x = toXPC(e);
			if (x)
				xpc_array_append_value(a, x);
		}
		return a;
	}
	if ([o isKindOfClass:NSDictionary.class]) {
		xpc_object_t d = xpc_dictionary_create(NULL, NULL, 0);
		for (NSString* k in o) {
			xpc_object_t x = toXPC(o[k]);
			if (x)
				xpc_dictionary_set_value(d, k.UTF8String, x);
		}
		return d;
	}
	return nil;
}
static id fromXPC(xpc_object_t x)
{
	if (!x)
		return nil;
	xpc_type_t t = xpc_get_type(x);
	if (t == XPC_TYPE_INT64)
		return @(xpc_int64_get_value(x));
	if (t == XPC_TYPE_UINT64)
		return @(xpc_uint64_get_value(x));
	if (t == XPC_TYPE_BOOL)
		return @(xpc_bool_get_value(x));
	if (t == XPC_TYPE_DOUBLE)
		return @(xpc_double_get_value(x));
	if (t == XPC_TYPE_STRING)
		return @(xpc_string_get_string_ptr(x));
	if (t == XPC_TYPE_DATA)
		return [NSData dataWithBytes:xpc_data_get_bytes_ptr(x) length:xpc_data_get_length(x)];
	if (t == XPC_TYPE_UUID)
		return [[NSUUID alloc] initWithUUIDBytes:xpc_uuid_get_bytes(x)];
	if (t == XPC_TYPE_ARRAY) {
		NSMutableArray* a = [NSMutableArray array];
		xpc_array_apply(x, ^bool(size_t i, xpc_object_t e) {
			id o = fromXPC(e);
			if (o)
				[a addObject:o];
			return true;
		});
		return a;
	}
	if (t == XPC_TYPE_DICTIONARY) {
		NSMutableDictionary* d = [NSMutableDictionary dictionary];
		xpc_dictionary_apply(x, ^bool(const char* k, xpc_object_t e) {
			id o = fromXPC(e);
			if (o)
				d[@(k)] = o;
			return true;
		});
		return d;
	}
	return nil;
}

// MARK: the model

@interface VDescriptor : NSObject
@property NSData* uuid;
@property uint16_t handle;
@property NSData* value;
@end
@implementation VDescriptor
@end

@interface VCharacteristic : NSObject
@property NSData* uuid;
@property NSString* name;   // as written in the file (what x86sim bluetooth notify takes)
@property NSUInteger properties;
@property uint16_t handle, valueHandle;
@property NSData* value;
@property NSArray<VDescriptor*>* descriptors;
@property NSArray<NSData*>* stream;   // "notify": {"values": [...], "interval": s}
@property double interval;
@property NSUInteger next;
@property dispatch_source_t timer;      // the stream, while an app subscribes
@property NSNumber* attributeID;        // a CBPeripheralManager's characteristic: its ID there
@property BOOL dynamic;                 // ... without a cached value: reads go to that app
@end
@implementation VCharacteristic
@end

@interface VService : NSObject
@property NSNumber* attributeID;
@property NSData* uuid;
@property BOOL primary;
@property uint16_t start, end;
@property NSArray<VCharacteristic*>* characteristics;
@end
@implementation VService
@end

@class Client;
@interface VPeripheral : NSObject
@property NSString *name, *file;
@property (weak) Client* owner;         // an app's CBPeripheralManager (not a file)
@property NSUUID* identifier;
@property NSInteger rssi;
@property BOOL connectable;
@property NSDictionary* advertisement;   // kCBAdvData* keys, values as CoreBluetooth receives them
@property NSArray<NSData*>* advertised;  // service UUIDs a scan filter matches
@property NSArray<VService*>* services;
@property NSDate* mtime;
@end
@implementation VPeripheral
- (VCharacteristic*)characteristicForHandle:(uint16_t)h
{
	for (VService* s in self.services)
		for (VCharacteristic* c in s.characteristics)
			if (c.handle == h || c.valueHandle == h)
				return c;
	return nil;
}
- (VDescriptor*)descriptorForHandle:(uint16_t)h
{
	for (VService* s in self.services)
		for (VCharacteristic* c in s.characteristics)
			for (VDescriptor* d in c.descriptors)
				if (d.handle == h)
					return d;
	return nil;
}
- (VCharacteristic*)characteristicWithID:(NSNumber*)i
{
	for (VService* s in self.services)
		for (VCharacteristic* c in s.characteristics)
			if ([c.attributeID isEqual:i])
				return c;
	return nil;
}
- (VCharacteristic*)characteristicNamed:(NSString*)n
{
	NSData* u = uuidData(n);
	for (VService* s in self.services)
		for (VCharacteristic* c in s.characteristics)
			if ([c.name caseInsensitiveCompare:n] == NSOrderedSame || (u && [c.uuid isEqual:u]))
				return c;
	return nil;
}
@end

static NSUInteger propertyBits(NSArray* names)
{
	static NSDictionary* bits;
	if (!bits)
		bits = @{ @"broadcast": @0x01, @"read": @0x02, @"writeWithoutResponse": @0x04, @"write": @0x08, @"notify": @0x10,
			@"indicate": @0x20, @"authenticatedSignedWrites": @0x40, @"extendedProperties": @0x80 };
	NSUInteger p = 0;
	for (id n in names)
		p |= [n isKindOfClass:NSNumber.class] ? [n unsignedIntegerValue] : [bits[n] unsignedIntegerValue];
	return p;
}

// Parses one peripheral file; nil (logged) when it isn't a usable description
static VPeripheral* parsePeripheral(NSString* path, NSString** why)
{
	NSData* raw = [NSData dataWithContentsOfFile:path];
	NSDictionary* j = raw ? [NSJSONSerialization JSONObjectWithData:raw options:0 error:nil] : nil;
	if (![j isKindOfClass:NSDictionary.class] || ![j[@"name"] isKindOfClass:NSString.class]) {
		*why = @"not a JSON object with a \"name\"";
		return nil;
	}
	VPeripheral* p = [VPeripheral new];
	p.file = path;
	p.name = j[@"name"];
	p.identifier = [j[@"identifier"] isKindOfClass:NSString.class] ? [[NSUUID alloc] initWithUUIDString:j[@"identifier"]] : nil;
	if (!p.identifier)
		p.identifier = nameUUID(p.name);
	p.rssi = j[@"rssi"] ? [j[@"rssi"] integerValue] : -50;
	p.connectable = j[@"connectable"] ? [j[@"connectable"] boolValue] : YES;
	uint16_t h = 1;
	NSMutableArray* services = [NSMutableArray array];
	for (NSDictionary* sj in j[@"services"] ?: @[]) {
		VService* s = [VService new];
		s.uuid = uuidData(sj[@"uuid"] ?: @"");
		if (!s.uuid) {
			*why = [NSString stringWithFormat:@"service UUID %@", sj[@"uuid"]];
			return nil;
		}
		s.primary = sj[@"primary"] ? [sj[@"primary"] boolValue] : YES;
		s.start = h++;
		NSMutableArray* chars = [NSMutableArray array];
		for (NSDictionary* cj in sj[@"characteristics"] ?: @[]) {
			VCharacteristic* c = [VCharacteristic new];
			c.name = cj[@"uuid"];
			c.uuid = uuidData(cj[@"uuid"] ?: @"");
			if (!c.uuid) {
				*why = [NSString stringWithFormat:@"characteristic UUID %@", cj[@"uuid"]];
				return nil;
			}
			c.properties = propertyBits(cj[@"properties"] ?: @[ @"read" ]);
			c.handle = h++;
			c.valueHandle = h++;
			c.value = cj[@"value"] ? valueData(cj[@"value"]) : [NSData data];
			if (!c.value) {
				*why = [NSString stringWithFormat:@"value of %@ (hex, or {\"text\": ...})", c.name];
				return nil;
			}
			NSMutableArray* descs = [NSMutableArray array];
			BOOL cccd = NO;
			for (NSDictionary* dj in cj[@"descriptors"] ?: @[]) {
				VDescriptor* d = [VDescriptor new];
				d.uuid = uuidData(dj[@"uuid"] ?: @"");
				if (!d.uuid) {
					*why = [NSString stringWithFormat:@"descriptor UUID %@", dj[@"uuid"]];
					return nil;
				}
				d.handle = h++;
				d.value = dj[@"value"] ? valueData(dj[@"value"]) ?: [NSData data] : [NSData data];
				cccd |= [d.uuid isEqual:uuidData(@"2902")];
				[descs addObject:d];
			}
			// a characteristic that notifies has its Client Characteristic Configuration descriptor, as on any device
			if ((c.properties & 0x30) && !cccd) {
				VDescriptor* d = [VDescriptor new];
				d.uuid = uuidData(@"2902");
				d.handle = h++;
				d.value = [NSData dataWithBytes:"\0\0" length:2];
				[descs addObject:d];
			}
			c.descriptors = descs;
			NSDictionary* nj = cj[@"notify"];
			if ([nj isKindOfClass:NSDictionary.class]) {
				NSMutableArray* vs = [NSMutableArray array];
				for (id v in nj[@"values"] ?: @[]) {
					NSData* d = valueData(v);
					if (d)
						[vs addObject:d];
				}
				c.stream = vs;
				c.interval = nj[@"interval"] ? [nj[@"interval"] doubleValue] : 1.0;
			}
			[chars addObject:c];
		}
		s.characteristics = chars;
		s.end = h - 1;
		[services addObject:s];
	}
	p.services = services;
	NSDictionary* aj = [j[@"advertisement"] isKindOfClass:NSDictionary.class] ? j[@"advertisement"] : @{};
	NSMutableDictionary* ad = [NSMutableDictionary dictionary];
	ad[@"kCBAdvDataLocalName"] = aj[@"localName"] ?: p.name;
	NSMutableArray* adv = [NSMutableArray array];
	if (aj[@"serviceUUIDs"]) {
		for (NSString* u in aj[@"serviceUUIDs"]) {
			NSData* d = uuidData(u);
			if (d)
				[adv addObject:d];
		}
	} else {
		for (VService* s in p.services)
			if (s.primary)
				[adv addObject:s.uuid];
	}
	p.advertised = adv;
	if (adv.count)
		ad[@"kCBAdvDataServiceUUIDs"] = adv;
	if (aj[@"manufacturerData"])
		ad[@"kCBAdvDataManufacturerData"] = valueData(aj[@"manufacturerData"]) ?: [NSData data];
	if (aj[@"txPowerLevel"])
		ad[@"kCBAdvDataTxPowerLevel"] = @([aj[@"txPowerLevel"] integerValue]);
	if ([aj[@"serviceData"] isKindOfClass:NSDictionary.class]) {
		NSMutableArray* sd = [NSMutableArray array];
		for (NSString* k in aj[@"serviceData"]) {
			NSData* u = uuidData(k), *v = valueData(aj[@"serviceData"][k]);
			if (u && v)
				[sd addObjectsFromArray:@[ u, v ]];
		}
		ad[@"kCBAdvDataServiceData"] = sd;
	}
	ad[@"kCBAdvDataIsConnectable"] = @(p.connectable);
	p.advertisement = ad;
	return p;
}

// MARK: clients

@interface Client : NSObject
@property xpc_connection_t conn;
@property pid_t pid;
@property NSString* name;
@property BOOL ready, scanning, duplicates;
@property NSArray<NSData*>* filter;
@property NSMutableSet<NSUUID*> *connected, *pending, *announced;
@property NSMutableSet<NSString*>* subscriptions;   // "<identifier> <value handle>"
@property NSUUID* centralID;                        // what a peripheral manager sees as this client's CBCentral
@property VPeripheral* pm;                          // this client's CBPeripheralManager as a peripheral
@property BOOL advertising;
@end
@implementation Client
@end

static NSMutableArray<Client*>* clients;
static NSMutableDictionary<NSString*, VPeripheral*>* peripherals;   // by file path
static int state = StatePoweredOn;
static FILE* logf_;
// requests of a central to a peripheral manager, waiting for its respondToRequest: (transaction ID -> who asked)
static NSMutableDictionary<NSNumber*, NSDictionary*>* transactions;
static int64_t lastTransaction;

static void event(NSString* what, Client* c, NSDictionary* extra)
{
	NSMutableDictionary* e = [NSMutableDictionary dictionaryWithDictionary:extra ?: @{}];
	e[@"t"] = @([NSDate date].timeIntervalSince1970);
	e[@"event"] = what;
	if (c) {
		e[@"app"] = c.name ?: @"?";
		e[@"pid"] = @(c.pid);
	}
	NSData* d = [NSJSONSerialization dataWithJSONObject:e options:0 error:nil];
	if (!d)
		return;
	if (!logf_)
		logf_ = fopen([dir stringByAppendingPathComponent:@"log.jsonl"].fileSystemRepresentation, "a");
	if (logf_) {
		fwrite(d.bytes, 1, d.length, logf_);
		fputc('\n', logf_);
		fflush(logf_);
	}
}

static void writeStatus(void)
{
	NSMutableArray* cs = [NSMutableArray array];
	for (Client* c in clients) {
		NSMutableArray* conns = [NSMutableArray array];
		for (VPeripheral* p in peripherals.allValues)
			if ([c.connected containsObject:p.identifier])
				[conns addObject:p.name];
		[cs addObject:@{ @"app": c.name ?: @"?", @"pid": @(c.pid), @"scanning": @(c.scanning), @"connected": conns,
			@"subscriptions": @(c.subscriptions.count) }];
	}
	NSMutableArray* ps = [NSMutableArray array];
	for (VPeripheral* p in peripherals.allValues)
		[ps addObject:@{ @"name": p.name, @"identifier": p.identifier.UUIDString, @"file": p.file.lastPathComponent }];
	NSDictionary* s = @{ @"state": state == StatePoweredOn ? @"poweredOn" : @"poweredOff",
		@"clients": cs, @"peripherals": ps, @"pid": @(getpid()) };
	NSData* d = [NSJSONSerialization dataWithJSONObject:s options:NSJSONWritingPrettyPrinted error:nil];
	NSString* tmp = [dir stringByAppendingPathComponent:@"status.json.new"];
	if ([d writeToFile:tmp atomically:NO])
		rename(tmp.fileSystemRepresentation, [dir stringByAppendingPathComponent:@"status.json"].fileSystemRepresentation);
}

static void send(Client* c, int64_t msg, NSDictionary* args)
{
	xpc_object_t m = xpc_dictionary_create(NULL, NULL, 0);
	xpc_dictionary_set_int64(m, "kCBMsgId", msg);
	xpc_object_t a = toXPC(args ?: @{});
	xpc_dictionary_set_value(m, "kCBMsgArgs", a);
	xpc_connection_send_message(c.conn, m);
}

static VPeripheral* peripheralWithIdentifier(NSUUID* u)
{
	for (VPeripheral* p in peripherals.allValues)
		if ([p.identifier isEqual:u])
			return p;
	return nil;
}
static NSDictionary* info(VPeripheral* p)
{
	return @{ @"kCBMsgArgDeviceUUID": p.identifier, @"kCBMsgArgName": p.name };
}

static void announce(Client* c, VPeripheral* p)
{
	if (!c.scanning || state != StatePoweredOn || (p.owner && !p.owner.advertising))
		return;
	if (c.filter.count) {
		BOOL match = NO;
		for (NSData* u in c.filter)
			match |= [p.advertised containsObject:u];
		if (!match)
			return;
	}
	if (!c.duplicates && [c.announced containsObject:p.identifier])
		return;
	[c.announced addObject:p.identifier];
	NSMutableDictionary* a = [info(p) mutableCopy];
	a[@"kCBMsgArgRssi"] = @(p.rssi);
	a[@"kCBMsgArgAdvertisementData"] = p.advertisement;
	send(c, MsgDiscovered, a);
}

static void completeConnection(Client* c, VPeripheral* p)
{
	[c.pending removeObject:p.identifier];
	[c.connected addObject:p.identifier];
	send(c, MsgConnected, @{ @"kCBMsgArgDeviceUUID": p.identifier, @"kCBMsgArgResult": @(ResultOK), @"kCBMsgArgATTMTU": @185,
		@"kCBMsgArgIsLinkEncrypted": @NO, @"kCBMsgArgConnectionTransport": @1, @"kCBMsgArgConnectionRole": @0 });
	event(@"connect", c, @{ @"peripheral": p.name });
	writeStatus();
}

static void disconnect(Client* c, VPeripheral* p, NSUUID* u, int result)
{
	[c.connected removeObject:u];
	[c.pending removeObject:u];
	NSString* prefix = [u.UUIDString stringByAppendingString:@" "];
	for (NSString* s in c.subscriptions.allObjects)
		if ([s hasPrefix:prefix]) {
			[c.subscriptions removeObject:s];
			VCharacteristic* ch = p.owner ? [p characteristicForHandle:(uint16_t)[s substringFromIndex:prefix.length].intValue] : nil;
			if (ch)   // as on a phone: the peripheral manager's central unsubscribes when the link goes
				send(p.owner, MsgNotificationRemoved, @{ @"kCBMsgArgDeviceUUID": c.centralID, @"kCBMsgArgAttributeID": ch.attributeID ?: @0 });
		}
	send(c, MsgDisconnected, @{ @"kCBMsgArgDeviceUUID": u, @"kCBMsgArgResult": @(result) });
	event(@"disconnect", c, @{ @"peripheral": p.name ?: u.UUIDString, @"by": result == ResultOK ? @"app" : @"peripheral" });
	writeStatus();
}

// only: the CBCentral identifiers a peripheral manager named (updateValue:forCharacteristic:onSubscribedCentrals:)
static void notifySubscribers(VPeripheral* p, VCharacteristic* ch, NSString* why, NSArray* only)
{
	NSString* key = [NSString stringWithFormat:@"%@ %u", p.identifier.UUIDString, ch.valueHandle];
	for (Client* c in clients)
		if ([c.subscriptions containsObject:key] && (!only.count || [only containsObject:c.centralID])) {
			send(c, MsgValueUpdated, @{ @"kCBMsgArgDeviceUUID": p.identifier, @"kCBMsgArgCharacteristicHandle": @(ch.handle),
				@"kCBMsgArgCharacteristicValueHandle": @(ch.valueHandle), @"kCBMsgArgData": ch.value, @"kCBMsgArgResult": @(ResultOK) });
			event(@"notify", c, @{ @"peripheral": p.name, @"characteristic": uuidString(ch.uuid), @"value": hexOf(ch.value), @"from": why });
		}
}

// a characteristic's notify stream runs while some app subscribes to it
static void updateStreams(VPeripheral* p)
{
	for (VService* s in p.services)
		for (VCharacteristic* ch in s.characteristics) {
			if (!ch.stream.count)
				continue;
			NSString* key = [NSString stringWithFormat:@"%@ %u", p.identifier.UUIDString, ch.valueHandle];
			BOOL any = NO;
			for (Client* c in clients)
				any |= [c.subscriptions containsObject:key];
			if (any && !ch.timer) {
				uint64_t every = (uint64_t)(MAX(ch.interval, 0.02) * NSEC_PER_SEC);
				dispatch_source_t t = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, q);
				dispatch_source_set_timer(t, dispatch_time(DISPATCH_TIME_NOW, (int64_t) every), every, every / 10);
				__weak VPeripheral* wp = p;
				__weak VCharacteristic* wc = ch;
				dispatch_source_set_event_handler(t, ^{
					VPeripheral* sp = wp;
					VCharacteristic* sc = wc;
					if (!sp || !sc)
						return;
					sc.value = sc.stream[sc.next++ % sc.stream.count];
					notifySubscribers(sp, sc, @"stream", nil);
				});
				dispatch_resume(t);
				ch.timer = t;
			} else if (!any && ch.timer) {
				dispatch_source_cancel(ch.timer);
				ch.timer = nil;
			}
		}
}
static void stopStreams(VPeripheral* p)
{
	for (VService* s in p.services)
		for (VCharacteristic* ch in s.characteristics)
			if (ch.timer) {
				dispatch_source_cancel(ch.timer);
				ch.timer = nil;
			}
}

// MARK: CBPeripheralManager
//
// An app's CBPeripheralManager checks in on the same service (kCBMsgArgType 1). Its services (AddService 42: the
// attributes with the IDs it numbered, characteristic values when cached) make it a peripheral that apps scanning see
// while it advertises (StartAdvertising 38). Centrals' requests go to it: a read of a characteristic without a cached
// value as GetAttribute 58, a write as SetAttributes 59, a subscription as NotificationAdded 60 / NotificationRemoved
// 61, each with the central's identifier; its respondToRequest: answers (RespondToRequest 45, by transaction ID) go back
// to the central, its updateValue: (SendValueNotification 46) to the subscribed centrals, after which ReadyForUpdates
// 62 lets it send the next. Unlike one iPhone, an app on the phone sees another app's (or its own) advertising.

static void pmLayout(VPeripheral* p)
{
	uint16_t h = 1;
	for (VService* s in p.services) {
		s.start = h++;
		for (VCharacteristic* ch in s.characteristics) {
			ch.handle = h++;
			ch.valueHandle = h++;
			for (VDescriptor* d in ch.descriptors)
				d.handle = h++;
		}
		s.end = h - 1;
	}
}

static VPeripheral* pmPeripheral(Client* c)
{
	if (!c.pm) {
		VPeripheral* p = [VPeripheral new];
		p.owner = c;
		p.name = c.name;
		p.identifier = nameUUID([@"peripheral manager " stringByAppendingString:c.name ?: @"?"]);
		p.rssi = -40;
		p.connectable = YES;
		p.services = @[];
		p.advertised = @[];
		p.advertisement = @{};
		p.file = [NSString stringWithFormat:@"pm:%p", (__bridge void*) c];
		c.pm = p;
	}
	return c.pm;
}

static VService* pmService(NSDictionary* a)
{
	VService* s = [VService new];
	s.attributeID = a[@"kCBMsgArgAttributeID"];
	s.uuid = [a[@"kCBMsgArgUUID"] isKindOfClass:NSData.class] ? a[@"kCBMsgArgUUID"] : [NSData data];
	s.primary = [a[@"kCBMsgArgType"] boolValue];
	NSMutableArray* chars = [NSMutableArray array];
	for (NSDictionary* cj in a[@"kCBMsgArgCharacteristics"] ?: @[]) {
		VCharacteristic* ch = [VCharacteristic new];
		ch.attributeID = cj[@"kCBMsgArgAttributeID"];
		ch.uuid = [cj[@"kCBMsgArgUUID"] isKindOfClass:NSData.class] ? cj[@"kCBMsgArgUUID"] : [NSData data];
		ch.name = uuidString(ch.uuid);
		ch.properties = [cj[@"kCBMsgArgCharacteristicProperties"] unsignedIntegerValue];
		NSData* v = [cj[@"kCBMsgArgData"] isKindOfClass:NSData.class] ? cj[@"kCBMsgArgData"] : nil;   // NSNull: no cached value
		ch.value = v ?: [NSData data];
		ch.dynamic = v == nil;
		NSMutableArray* descs = [NSMutableArray array];
		BOOL cccd = NO;
		for (NSDictionary* dj in cj[@"kCBMsgArgDescriptors"] ?: @[]) {
			VDescriptor* d = [VDescriptor new];
			d.uuid = [dj[@"kCBMsgArgUUID"] isKindOfClass:NSData.class] ? dj[@"kCBMsgArgUUID"] : [NSData data];
			id dv = dj[@"kCBMsgArgData"];   // a CBMutableDescriptor's value: NSData, or an NSString (2901)
			d.value = [dv isKindOfClass:NSData.class] ? dv : [dv isKindOfClass:NSString.class] ? [dv dataUsingEncoding:NSUTF8StringEncoding] : [NSData data];
			cccd |= [d.uuid isEqual:uuidData(@"2902")];
			[descs addObject:d];
		}
		if ((ch.properties & 0x30) && !cccd) {
			VDescriptor* d = [VDescriptor new];
			d.uuid = uuidData(@"2902");
			d.value = [NSData dataWithBytes:"\0\0" length:2];
			[descs addObject:d];
		}
		ch.descriptors = descs;
		[chars addObject:ch];
	}
	s.characteristics = chars;
	return s;
}

// a peripheral manager's app went away (or turned it off): its peripheral goes with it
static void pmGone(Client* c)
{
	VPeripheral* p = c.pm;
	if (!p)
		return;
	[peripherals removeObjectForKey:p.file];
	for (Client* o in clients)
		if (o != c && [o.connected containsObject:p.identifier])
			disconnect(o, p, p.identifier, ResultDisconnected);
	for (NSNumber* t in transactions.allKeys)
		if (transactions[t][@"peripheral"] == p)
			[transactions removeObjectForKey:t];
}

// a central's request that a peripheral manager answers: its transaction ID
static NSNumber* pmRequest(Client* central, VPeripheral* p, uint16_t handle, NSString* kind)
{
	NSNumber* t = @(++lastTransaction);
	transactions[t] = @{ @"central": central, @"peripheral": p, @"handle": @(handle), @"kind": kind };
	return t;
}

static BOOL pmMessage(Client* c, int64_t msg, NSDictionary* a)
{
	switch (msg) {
	case MsgAddService: {
		VPeripheral* p = pmPeripheral(c);
		VService* s = pmService(a);
		p.services = [p.services arrayByAddingObject:s];
		pmLayout(p);
		send(c, MsgServiceAdded, @{ @"kCBMsgArgAttributeID": s.attributeID ?: @0, @"kCBMsgArgResult": @(ResultOK) });
		NSMutableArray* cs = [NSMutableArray array];
		for (VCharacteristic* ch in s.characteristics)
			[cs addObject:ch.name];
		event(@"add-service", c, @{ @"service": uuidString(s.uuid), @"characteristics": cs });
		return YES;
	}
	case MsgRemoveService:
	case MsgRemoveAllServices: {
		NSMutableArray* keep = [NSMutableArray array];
		for (VService* s in c.pm.services)
			if (msg == MsgRemoveService && ![s.attributeID isEqual:a[@"kCBMsgArgAttributeID"]])
				[keep addObject:s];
		c.pm.services = keep;
		pmLayout(c.pm);
		return YES;
	}
	case MsgStartAdvertising: {
		VPeripheral* p = pmPeripheral(c);
		NSMutableDictionary* ad = [NSMutableDictionary dictionary];
		if ([a[@"kCBAdvDataLocalName"] isKindOfClass:NSString.class]) {
			ad[@"kCBAdvDataLocalName"] = a[@"kCBAdvDataLocalName"];
			p.name = a[@"kCBAdvDataLocalName"];
		}
		NSMutableArray* adv = [NSMutableArray array];
		NSMutableArray* names = [NSMutableArray array];
		for (id u in a[@"kCBAdvDataServiceUUIDs"] ?: @[])
			if ([u isKindOfClass:NSData.class]) {
				[adv addObject:u];
				[names addObject:uuidString(u)];
			}
		if (adv.count)
			ad[@"kCBAdvDataServiceUUIDs"] = adv;
		ad[@"kCBAdvDataIsConnectable"] = @YES;
		p.advertisement = ad;
		p.advertised = adv;
		c.advertising = YES;
		peripherals[p.file] = p;
		send(c, MsgAdvertisingStarted, @{ @"kCBMsgArgResult": @(ResultOK) });
		event(@"advertise", c, @{ @"peripheral": p.name ?: @"", @"identifier": p.identifier.UUIDString, @"services": names });
		for (Client* o in clients)
			announce(o, p);
		writeStatus();
		return YES;
	}
	case MsgStopAdvertising:
		c.advertising = NO;
		send(c, MsgAdvertisingStopped, @{ @"kCBMsgArgResult": @(ResultOK) });
		event(@"stop-advertising", c, nil);
		writeStatus();
		return YES;
	case MsgRespondToRequest: {
		NSNumber* tid = a[@"kCBMsgArgTransactionID"];
		NSDictionary* t = tid ? transactions[tid] : nil;
		if (!t)
			return YES;
		[transactions removeObjectForKey:tid];
		Client* central = t[@"central"];
		VPeripheral* p = t[@"peripheral"];
		if (![clients containsObject:central] || ![central.connected containsObject:p.identifier])
			return YES;
		NSInteger res = [a[@"kCBMsgArgResult"] integerValue];   // a CBATTError: the central's result is 1000 + it
		NSMutableDictionary* r = [NSMutableDictionary dictionaryWithDictionary:@{ @"kCBMsgArgDeviceUUID": p.identifier,
			@"kCBMsgArgCharacteristicHandle": t[@"handle"], @"kCBMsgArgResult": @(res ? 1000 + res : ResultOK) }];
		VCharacteristic* ch = [p characteristicForHandle:[t[@"handle"] unsignedShortValue]];
		if ([t[@"kind"] isEqual:@"read"]) {
			NSData* d = [a[@"kCBMsgArgData"] isKindOfClass:NSData.class] ? a[@"kCBMsgArgData"] : [NSData data];
			if (!res)
				r[@"kCBMsgArgData"] = d;
			send(central, MsgValueUpdated, r);
			event(@"read", central, @{ @"peripheral": p.name ?: @"", @"characteristic": ch.name ?: @"", @"value": hexOf(d), @"result": r[@"kCBMsgArgResult"],
				@"answered": c.name ?: @"" });
		} else
			send(central, MsgValueWritten, r);
		return YES;
	}
	case MsgSendValueNotification: {
		VCharacteristic* ch = [c.pm characteristicWithID:a[@"kCBMsgArgAttributeID"]];
		NSData* d = a[@"kCBMsgArgData"];
		if (ch && [d isKindOfClass:NSData.class]) {
			ch.value = d;
			NSArray* only = [a[@"kCBMsgArgUUIDs"] isKindOfClass:NSArray.class] ? a[@"kCBMsgArgUUIDs"] : nil;
			notifySubscribers(c.pm, ch, c.name ?: @"peripheral manager", only);
		}
		send(c, MsgReadyForUpdates, @{});
		return YES;
	}
	default:
		return NO;
	}
}

// MARK: messages

static void reply(xpc_object_t m, Client* c, NSDictionary* r)
{
	xpc_object_t x = xpc_dictionary_create_reply(m);
	if (!x)
		return;
	xpc_object_t d = toXPC(r);
	xpc_dictionary_apply(d, ^bool(const char* k, xpc_object_t v) {
		xpc_dictionary_set_value(x, k, v);
		return true;
	});
	xpc_connection_send_message(c.conn, x);
}

static void message(Client* c, xpc_object_t m)
{
	int64_t msg = xpc_dictionary_get_int64(m, "kCBMsgId");
	NSDictionary* a = fromXPC(xpc_dictionary_get_value(m, "kCBMsgArgs")) ?: @{};
	NSUUID* u = [a[@"kCBMsgArgDeviceUUID"] isKindOfClass:NSUUID.class] ? a[@"kCBMsgArgDeviceUUID"] : nil;
	VPeripheral* p = u ? peripheralWithIdentifier(u) : nil;
	BOOL linked = u && [c.connected containsObject:u] && p;
	uint16_t ch = [a[@"kCBMsgArgCharacteristicHandle"] unsignedShortValue];
	if (pmMessage(c, msg, a))
		return;
	switch (msg) {
	case MsgCheckIn:
		c.name = [a[@"kCBMsgArgName"] isKindOfClass:NSString.class] ? a[@"kCBMsgArgName"] : @"?";
		send(c, MsgReadyForTCC, @{ @"kCBMsgArgRequiresTCC": @NO });
		event(@"checkin", c, @{ @"type": a[@"kCBMsgArgType"] ?: @0 });
		return;
	case MsgTCCDone:
		c.ready = YES;
		event(@"ready", c, @{ @"state": @(state) });
		send(c, MsgStateUpdated, @{ @"kCBMsgArgState": @(state), @"kCBMsgArgName": @(getenv("SIMULATOR_DEVICE_NAME") ?: "x86Sim"),
			@"kCBMsgArgAddressString": @"00:1C:42:86:51:4D" });
		writeStatus();
		return;
	case MsgCheckOut:
		return;
	case MsgScan:
	case MsgUpdateScan: {
		NSMutableArray* f = [NSMutableArray array];
		for (id x in a[@"kCBMsgArgUUIDs"] ?: @[])
			if ([x isKindOfClass:NSData.class])
				[f addObject:x];
		c.filter = f;
		c.duplicates = [a[@"kCBMsgArgOptions"][@"kCBScanOptionAllowDuplicates"] boolValue];
		if (!c.scanning || msg == MsgScan)
			[c.announced removeAllObjects];
		c.scanning = YES;
		NSMutableArray* fs = [NSMutableArray array];
		for (NSData* d in f)
			[fs addObject:uuidString(d)];
		event(@"scan", c, @{ @"services": fs, @"duplicates": @(c.duplicates) });
		for (VPeripheral* vp in peripherals.allValues)
			announce(c, vp);
		writeStatus();
		return;
	}
	case MsgStopScan:
		c.scanning = NO;
		event(@"stop-scan", c, nil);
		writeStatus();
		return;
	case MsgConnect:
		if (!u)
			return;
		event(@"connect-request", c, @{ @"peripheral": p.name ?: u.UUIDString });
		if (p && p.connectable && state == StatePoweredOn && (!p.owner || p.owner.advertising))
			completeConnection(c, p);
		else
			[c.pending addObject:u];   // as on a phone: the connection waits until the peripheral is there
		return;
	case MsgCancelConnection:
		if (u && ([c.connected containsObject:u] || [c.pending containsObject:u])) {
			disconnect(c, p, u, ResultOK);
			if (p)
				updateStreams(p);
		}
		return;
	case MsgRetrieveWithIdentifiers: {
		NSMutableArray* devs = [NSMutableArray array];
		for (id x in a[@"kCBMsgArgUUIDs"] ?: @[]) {
			VPeripheral* vp = [x isKindOfClass:NSUUID.class] ? peripheralWithIdentifier(x) : nil;
			if (vp)
				[devs addObject:info(vp)];
		}
		reply(m, c, @{ @"kCBMsgArgDevices": devs });
		return;
	}
	case MsgRetrieveConnected: {
		NSMutableArray* devs = [NSMutableArray array];
		NSArray* want = a[@"kCBMsgArgUUIDs"] ?: @[];
		for (VPeripheral* vp in peripherals.allValues) {
			BOOL linkedAny = NO;
			for (Client* o in clients)
				linkedAny |= [o.connected containsObject:vp.identifier];
			BOOL has = !want.count;
			for (VService* s in vp.services)
				has |= [want containsObject:s.uuid];
			if (linkedAny && has)
				[devs addObject:info(vp)];
		}
		reply(m, c, @{ @"kCBMsgArgDevices": devs });
		return;
	}
	default:
		break;
	}
	if (!linked) {
		if (u)
			LOG("%s (pid %d): message %lld for %s, which is not connected", c.name.UTF8String, c.pid, msg, u.UUIDString.UTF8String);
		else
			LOG("%s (pid %d): message %lld not handled", c.name.UTF8String, c.pid, msg);
		return;
	}
	NSMutableDictionary* r = [NSMutableDictionary dictionaryWithDictionary:@{ @"kCBMsgArgDeviceUUID": u, @"kCBMsgArgResult": @(ResultOK) }];
	switch (msg) {
	case MsgReadRSSI:
		r[@"kCBMsgArgData"] = @(p.rssi);
		send(c, MsgRSSIUpdated, r);
		return;
	case MsgDiscoverServices: {
		NSArray* want = a[@"kCBMsgArgUUIDs"];
		NSMutableArray* ss = [NSMutableArray array];
		NSMutableArray* names = [NSMutableArray array];
		for (VService* s in p.services)
			if (![want isKindOfClass:NSArray.class] || !want.count || [want containsObject:s.uuid]) {
				[ss addObject:@{ @"kCBMsgArgUUID": s.uuid, @"kCBMsgArgType": @(s.primary), @"kCBMsgArgServiceStartHandle": @(s.start),
					@"kCBMsgArgServiceEndHandle": @(s.end) }];
				[names addObject:uuidString(s.uuid)];
			}
		r[@"kCBMsgArgServices"] = ss;
		send(c, MsgServicesDiscovered, r);
		event(@"discover-services", c, @{ @"peripheral": p.name, @"services": names });
		return;
	}
	case MsgDiscoverIncluded:
		r[@"kCBMsgArgServiceStartHandle"] = a[@"kCBMsgArgServiceStartHandle"] ?: @0;
		r[@"kCBMsgArgServices"] = @[];
		send(c, MsgIncludedDiscovered, r);
		return;
	case MsgDiscoverCharacteristics: {
		uint16_t start = [a[@"kCBMsgArgServiceStartHandle"] unsignedShortValue];
		NSArray* want = a[@"kCBMsgArgUUIDs"];
		NSMutableArray* cs = [NSMutableArray array];
		for (VService* s in p.services)
			if (s.start == start)
				for (VCharacteristic* vc in s.characteristics)
					if (![want isKindOfClass:NSArray.class] || !want.count || [want containsObject:vc.uuid])
						[cs addObject:@{ @"kCBMsgArgUUID": vc.uuid, @"kCBMsgArgCharacteristicProperties": @(vc.properties),
							@"kCBMsgArgCharacteristicHandle": @(vc.handle), @"kCBMsgArgCharacteristicValueHandle": @(vc.valueHandle) }];
		r[@"kCBMsgArgServiceStartHandle"] = @(start);
		r[@"kCBMsgArgCharacteristics"] = cs;
		send(c, MsgCharacteristicsDiscovered, r);
		return;
	}
	case MsgDiscoverDescriptors: {
		VCharacteristic* vc = [p characteristicForHandle:ch];
		NSMutableArray* ds = [NSMutableArray array];
		for (VDescriptor* d in vc.descriptors)
			[ds addObject:@{ @"kCBMsgArgUUID": d.uuid, @"kCBMsgArgDescriptorHandle": @(d.handle) }];
		r[@"kCBMsgArgCharacteristicHandle"] = @(ch);
		r[@"kCBMsgArgDescriptors"] = ds;
		if (!vc)
			r[@"kCBMsgArgResult"] = @(ResultInvalidHandle);
		send(c, MsgDescriptorsDiscovered, r);
		return;
	}
	case MsgReadValue: {
		VCharacteristic* vc = [p characteristicForHandle:ch];
		r[@"kCBMsgArgCharacteristicHandle"] = @(ch);
		if (!vc)
			r[@"kCBMsgArgResult"] = @(ResultInvalidHandle);
		else if (!(vc.properties & 0x02))
			r[@"kCBMsgArgResult"] = @(ResultReadNotPermitted);
		else if (p.owner && vc.dynamic) {   // the peripheral manager answers (respondToRequest:)
			send(p.owner, MsgGetAttribute, @{ @"kCBMsgArgTransactionID": pmRequest(c, p, ch, @"read"), @"kCBMsgArgAttributeID": vc.attributeID ?: @0,
				@"kCBMsgArgOffset": @0, @"kCBMsgArgDeviceUUID": c.centralID, @"kCBMsgArgATTMTU": @185 });
			return;
		} else
			r[@"kCBMsgArgData"] = vc.value;
		send(c, MsgValueUpdated, r);
		event(@"read", c, @{ @"peripheral": p.name, @"characteristic": vc ? (id) uuidString(vc.uuid) : (id) @(ch), @"value": vc ? hexOf(vc.value) : @"",
			@"result": r[@"kCBMsgArgResult"] });
		return;
	}
	case MsgWriteValue: {
		VCharacteristic* vc = [p characteristicForHandle:ch];
		NSData* d = [a[@"kCBMsgArgData"] isKindOfClass:NSData.class] ? a[@"kCBMsgArgData"] : [NSData data];
		BOOL noResponse = [a[@"kCBMsgArgType"] integerValue] == 1;
		int res = !vc ? ResultInvalidHandle : !(vc.properties & (noResponse ? 0x04 : 0x08)) ? ResultWriteNotPermitted : ResultOK;
		if (res == ResultOK)
			vc.value = d;   // what was written is the value a read or notification gives next
		event(noResponse ? @"write-without-response" : @"write", c, @{ @"peripheral": p.name,
			@"characteristic": vc ? (id) uuidString(vc.uuid) : (id) @(ch), @"value": hexOf(d), @"result": @(res) });
		if (p.owner && res == ResultOK) {   // to the peripheral manager (didReceiveWriteRequests:), which answers a write with response
			NSNumber* t = noResponse ? @(++lastTransaction) : pmRequest(c, p, ch, @"write");
			send(p.owner, MsgSetAttributes, @{ @"kCBMsgArgTransactionID": t, @"kCBMsgArgDeviceUUID": c.centralID, @"kCBMsgArgATTMTU": @185,
				@"kCBMsgArgATTWrites": @[ @{ @"kCBMsgArgAttributeID": vc.attributeID ?: @0, @"kCBMsgArgOffset": @0, @"kCBMsgArgData": d,
					@"kCBMsgArgIgnoreResponse": @(noResponse) } ] });
			if (noResponse)
				send(c, MsgReadyForUpdates, @{});
			return;
		}
		if (noResponse) {
			send(c, MsgReadyForUpdates, @{});
			return;
		}
		r[@"kCBMsgArgCharacteristicHandle"] = @(ch);
		r[@"kCBMsgArgResult"] = @(res);
		send(c, MsgValueWritten, r);
		return;
	}
	case MsgNotifyValue: {
		VCharacteristic* vc = [p characteristicForHandle:ch];
		BOOL on = [a[@"kCBMsgArgState"] boolValue];
		r[@"kCBMsgArgCharacteristicHandle"] = @(ch);
		if (!vc || !(vc.properties & 0x30)) {
			r[@"kCBMsgArgResult"] = @(vc ? 1006 : ResultInvalidHandle);   // ATT "request not supported"
			r[@"kCBMsgArgState"] = @NO;
		} else {
			NSString* key = [NSString stringWithFormat:@"%@ %u", u.UUIDString, vc.valueHandle];
			if (on)
				[c.subscriptions addObject:key];
			else
				[c.subscriptions removeObject:key];
			r[@"kCBMsgArgState"] = @(on);
			if (p.owner)   // peripheralManager:central:didSubscribeToCharacteristic: / didUnsubscribeFromCharacteristic:
				send(p.owner, on ? MsgNotificationAdded : MsgNotificationRemoved, @{ @"kCBMsgArgDeviceUUID": c.centralID,
					@"kCBMsgArgAttributeID": vc.attributeID ?: @0, @"kCBMsgArgATTMTU": @185 });
		}
		send(c, MsgValueNotifying, r);
		event(on ? @"subscribe" : @"unsubscribe", c, @{ @"peripheral": p.name, @"characteristic": vc ? (id) uuidString(vc.uuid) : (id) @(ch),
			@"result": r[@"kCBMsgArgResult"] });
		updateStreams(p);
		writeStatus();
		return;
	}
	case MsgReadDescriptor:
	case MsgWriteDescriptor: {
		uint16_t dh = [a[@"kCBMsgArgDescriptorHandle"] unsignedShortValue];
		VDescriptor* d = [p descriptorForHandle:dh];
		r[@"kCBMsgArgDescriptorHandle"] = @(dh);
		if (!d)
			r[@"kCBMsgArgResult"] = @(ResultInvalidHandle);
		if (msg == MsgReadDescriptor) {
			if (d)
				r[@"kCBMsgArgData"] = d.value;
			send(c, MsgDescriptorUpdated, r);
		} else {
			if (d && [a[@"kCBMsgArgData"] isKindOfClass:NSData.class])
				d.value = a[@"kCBMsgArgData"];
			send(c, MsgDescriptorWritten, r);
		}
		return;
	}
	default:
		LOG("%s (pid %d): message %lld not handled", c.name.UTF8String, c.pid, msg);
	}
}

// MARK: the directory

static int readPower(void)
{
	NSString* s = [NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:@"power"] encoding:NSUTF8StringEncoding error:nil];
	return [[s stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet] isEqualToString:@"off"] ? StatePoweredOff : StatePoweredOn;
}

static void reload(void)
{
	int ns = readPower();
	if (ns != state) {
		int old = state;
		state = ns;
		LOG("state %d -> %d", old, ns);
		for (Client* c in clients) {
			if (ns != StatePoweredOn) {
				for (NSUUID* u in c.connected.allObjects)
					disconnect(c, peripheralWithIdentifier(u), u, ResultDisconnected);
				c.advertising = NO;
			}
			if (c.ready)
				send(c, MsgStateUpdated, @{ @"kCBMsgArgState": @(ns) });
		}
		event(@"power", nil, @{ @"state": ns == StatePoweredOn ? @"on" : @"off" });
	}
	NSString* pd = [dir stringByAppendingPathComponent:@"peripherals"];
	NSMutableSet* seen = [NSMutableSet set];
	for (NSString* f in [NSFileManager.defaultManager contentsOfDirectoryAtPath:pd error:nil] ?: @[]) {
		if (![f hasSuffix:@".json"])
			continue;
		NSString* path = [pd stringByAppendingPathComponent:f];
		[seen addObject:path];
		NSDate* mt = [[NSFileManager.defaultManager attributesOfItemAtPath:path error:nil] fileModificationDate];
		VPeripheral* old = peripherals[path];
		if (old && [old.mtime isEqual:mt])
			continue;
		NSString* why = nil;
		VPeripheral* p = nil;
		@try {   // a hand-written file with a wrong type (a string for a list) is a bad file, not a crash at every start
			p = parsePeripheral(path, &why);
		} @catch (id x) {
			why = [x description];
		}
		if (!p) {
			LOG("%s: %s", path.UTF8String, why.UTF8String);
			event(@"bad-peripheral", nil, @{ @"file": f, @"error": why ?: @"?" });
			continue;
		}
		p.mtime = mt;
		if (old)   // changed: the same identifier keeps its connections; values and attributes are the new file's
			stopStreams(old);
		peripherals[path] = p;
		event(old ? @"peripheral-changed" : @"peripheral-added", nil, @{ @"peripheral": p.name, @"identifier": p.identifier.UUIDString });
		for (Client* c in clients) {
			if (old && ![old.identifier isEqual:p.identifier] && [c.connected containsObject:old.identifier])
				disconnect(c, old, old.identifier, ResultDisconnected);
			if (state == StatePoweredOn && p.connectable && [c.pending containsObject:p.identifier])
				completeConnection(c, p);
			announce(c, p);
		}
		updateStreams(p);
	}
	for (NSString* path in peripherals.allKeys) {
		if ([seen containsObject:path] || peripherals[path].owner)
			continue;
		VPeripheral* p = peripherals[path];
		stopStreams(p);
		[peripherals removeObjectForKey:path];
		event(@"peripheral-removed", nil, @{ @"peripheral": p.name });
		for (Client* c in clients) {
			[c.announced removeObject:p.identifier];
			if ([c.connected containsObject:p.identifier])
				disconnect(c, p, p.identifier, ResultDisconnected);
		}
	}
	// x86sim bluetooth notify: {peripheral, characteristic, value}
	NSString* cd = [dir stringByAppendingPathComponent:@"commands"];
	NSArray* cmds = [[NSFileManager.defaultManager contentsOfDirectoryAtPath:cd error:nil] sortedArrayUsingSelector:@selector(compare:)];
	for (NSString* f in cmds ?: @[]) {
		if (![f hasSuffix:@".json"])
			continue;
		NSString* path = [cd stringByAppendingPathComponent:f];
		NSData* raw = [NSData dataWithContentsOfFile:path];
		unlink(path.fileSystemRepresentation);
		NSDictionary* j = raw ? [NSJSONSerialization JSONObjectWithData:raw options:0 error:nil] : nil;
		if (![j isKindOfClass:NSDictionary.class])
			continue;
		VPeripheral* p = nil;
		for (VPeripheral* vp in peripherals.allValues)
			if ([vp.name isEqualToString:j[@"peripheral"]] || [vp.identifier.UUIDString isEqualToString:[j[@"peripheral"] uppercaseString]])
				p = vp;
		VCharacteristic* vc = [p characteristicNamed:j[@"characteristic"] ?: @""];
		NSData* v = valueData(j[@"value"]);
		if (!vc || !v) {
			event(@"notify-failed", nil, @{ @"peripheral": j[@"peripheral"] ?: @"", @"characteristic": j[@"characteristic"] ?: @"",
				@"error": !p ? @"no such peripheral" : !vc ? @"no such characteristic" : @"value" });
			continue;
		}
		vc.value = v;
		notifySubscribers(p, vc, @"command", nil);
	}
	writeStatus();
}

// isim: natively (Darling on an arm64 Linux kernel, no JIT) "svc #0xfffe" is an ordinary arm64 Linux system call (the
// kernel ignores the immediate), so x8 takes the arm64 number, not the x86_64 one. Probed once: 178 is gettid on arm64
// (> 0) and the long-removed query_module on x86_64 (-ENOSYS under libarm64jit).
static long isim_linux_nr(long n) {
	static int native = -1;
	if (native < 0) {
		register long p0 __asm__("x0") = 0;
		register long p8 __asm__("x8") = 178;
		__asm__ volatile("svc #0xfffe" : "+r"(p0) : "r"(p8) : "memory");
		native = p0 > 0;
	}
	if (!native) return n;
	switch (n) {
	case 0: return 63;     // read
	case 16: return 29;    // ioctl
	case 28: return 233;   // madvise
	case 55: return 209;   // getsockopt
	case 202: return 98;   // futex
	case 254: return 27;   // inotify_add_watch
	case 255: return 28;   // inotify_rm_watch
	case 294: return 26;   // inotify_init1
	default: return -1;    // not mapped: -ENOSYS
	}
}

static long linux_syscall3(long n, long a, long b, long c)
{
	register long x0 __asm__("x0") = a, x1 __asm__("x1") = b, x2 __asm__("x2") = c;
	register long x8 __asm__("x8") = isim_linux_nr(n);
	__asm__ volatile("svc #0xfffe" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x8) : "memory");
	return x0;
}

// a thread blocked in read() on a Linux inotify descriptor watching the directory and its two subdirectories (a
// dispatch read source on it delivered only the first event under Darling: host/openurl)
static void* watch(void* arg)
{
	long ifd = (long) arg;
	char buf[4096];
	for (;;) {
		long n = linux_syscall3(0 /* read: a Linux descriptor, not one Darling's read() knows */, ifd, (long) buf, sizeof buf);
		if (n == -4 /* EINTR */)
			continue;
		if (n <= 0) {
			sleep(1);
			continue;
		}
		usleep(20000);   // a burst (rename + close) is one reload
		dispatch_async(q, ^{ reload(); });
	}
	return NULL;
}

static BOOL addWatch(long ifd, NSString* path)
{
	int fd = open(path.fileSystemRepresentation, O_RDONLY);
	if (fd < 0) {
		LOG("open %s: %s", path.UTF8String, strerror(errno));
		return NO;
	}
	char fdpath[64];
	snprintf(fdpath, sizeof fdpath, "/proc/self/fd/%d", fd);
	// IN_CLOSE_WRITE | IN_MOVED_FROM | IN_MOVED_TO | IN_CREATE | IN_DELETE
	long w = linux_syscall3(254 /* inotify_add_watch */, ifd, (long) fdpath, 0x8 | 0x40 | 0x80 | 0x100 | 0x200);
	if (w < 0)
		LOG("inotify on %s (%s) failed: %ld", path.UTF8String, fdpath, w);
	// (fd stays open: the watch was added through its /proc path, as host/openurl does)
	return w >= 0;
}

static void newClient(xpc_connection_t conn)
{
	Client* c = [Client new];
	c.conn = conn;
	c.pid = bt_get_pid(conn);
	c.connected = [NSMutableSet set];
	c.pending = [NSMutableSet set];
	c.announced = [NSMutableSet set];
	c.subscriptions = [NSMutableSet set];
	c.centralID = [NSUUID UUID];
	[clients addObject:c];
	xpc_connection_set_target_queue(conn, q);
	xpc_connection_set_event_handler(conn, ^(xpc_object_t e) {
		if (xpc_get_type(e) == XPC_TYPE_DICTIONARY) {
			@autoreleasepool {
				@try {   // an argument of an unexpected type (an app's message) costs that message, not the job
					message(c, e);
				} @catch (id x) {
					LOG("%s (pid %d): bad message: %s", c.name.UTF8String, c.pid, [x description].UTF8String);
				}
			}
			return;
		}
		if (e == XPC_ERROR_CONNECTION_INVALID) {   // the app (or its CBManager) went away
			event(@"checkout", c, nil);
			for (NSUUID* u in c.connected.allObjects) {
				VPeripheral* p = peripheralWithIdentifier(u);
				if (p.owner)
					disconnect(c, p, u, ResultOK);   // (its peripheral manager hears of the unsubscriptions)
			}
			pmGone(c);
			[clients removeObject:c];
			for (NSUUID* u in c.connected) {
				VPeripheral* p = peripheralWithIdentifier(u);
				if (p)
					updateStreams(p);
			}
			writeStatus();
		}
	});
	xpc_connection_activate(conn);
}

int main(void)
{
	@autoreleasepool {
		setvbuf(stderr, NULL, _IOLBF, 0);
		const char* data = getenv("SIMULATOR_SHARED_RESOURCES_DIRECTORY") ?: getenv("HOME");
		dir = [@(data ?: "/tmp") stringByAppendingPathComponent:@"x86sim-bluetooth"];
		for (NSString* sub in @[ @"", @"peripherals", @"commands" ])
			[NSFileManager.defaultManager createDirectoryAtPath:[dir stringByAppendingPathComponent:sub] withIntermediateDirectories:YES
				attributes:nil error:nil];
		q = dispatch_queue_create("bluetoothsim", DISPATCH_QUEUE_SERIAL);
		clients = [NSMutableArray array];
		peripherals = [NSMutableDictionary dictionary];
		transactions = [NSMutableDictionary dictionary];
		dispatch_sync(q, ^{ reload(); });
		long ifd = linux_syscall3(294 /* inotify_init1 */, 02000000 /* IN_CLOEXEC */, 0, 0);
		BOOL watched = ifd >= 0 && addWatch(ifd, dir) && addWatch(ifd, [dir stringByAppendingPathComponent:@"peripherals"]) &&
			addWatch(ifd, [dir stringByAppendingPathComponent:@"commands"]);
		if (watched) {
			pthread_t th;
			pthread_create(&th, NULL, watch, (void*) ifd);
			pthread_detach(th);
		} else {   // no inotify (EMFILE once the user's fs.inotify.max_user_instances, 128 by default, are used up): look every half second
			LOG("no inotify (%ld): polling", ifd);
			static dispatch_source_t poll;   // kept: a released timer stops
			poll = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, q);
			dispatch_source_set_timer(poll, DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC, 100 * NSEC_PER_MSEC);
			dispatch_source_set_event_handler(poll, ^{ reload(); });
			dispatch_resume(poll);
		}
		xpc_connection_t l = bt_create_mach_service(SERVICE, q, XPC_CONNECTION_MACH_SERVICE_LISTENER);
		xpc_connection_set_event_handler(l, ^(xpc_object_t e) {
			if (xpc_get_type(e) == XPC_TYPE_CONNECTION)
				newClient((xpc_connection_t) e);
			else
				LOG("listener event %p", (__bridge void*) e);
		});
		xpc_connection_activate(l);
		LOG("serving %s from %s (%lu peripheral(s), state %d)", SERVICE, dir.UTF8String, (unsigned long) peripherals.count, state);
	}
	dispatch_main();
}
