#!/usr/bin/env python3
# pngstat.py PNG [X,Y,W,H]: pixel statistics of an 8-bit RGB/RGBA PNG without third-party modules: mean RGB, the share
# of pure black (0,0,0) pixels, the number of distinct colours and the five most common ones (optionally of a region).
import struct
import sys
import zlib
from collections import Counter


def read_png(path):
	data = open(path, 'rb').read()
	if data[:8] != b'\x89PNG\r\n\x1a\n':
		raise SystemExit(f'{path}: not a PNG')
	pos, idat, w = 8, [], 0
	while pos < len(data):
		n, kind = struct.unpack('>I4s', data[pos:pos + 8])
		body = data[pos + 8:pos + 8 + n]
		if kind == b'IHDR':
			w, h, depth, ctype, _, _, interlace = struct.unpack('>IIBBBBB', body)
			if depth != 8 or ctype not in (2, 6) or interlace:
				raise SystemExit(f'{path}: only 8-bit RGB/RGBA, not interlaced (depth {depth}, type {ctype})')
			bpp = 3 if ctype == 2 else 4
		elif kind == b'IDAT':
			idat.append(body)
		pos += 12 + n
	raw = zlib.decompress(b''.join(idat))
	stride = w * bpp
	rows, prev = [], bytearray(stride)
	for y in range(h):
		f = raw[y * (stride + 1)]
		line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
		for x in range(stride):
			a = line[x - bpp] if x >= bpp else 0
			b = prev[x]
			c = prev[x - bpp] if x >= bpp else 0
			if f == 1:
				line[x] = (line[x] + a) & 255
			elif f == 2:
				line[x] = (line[x] + b) & 255
			elif f == 3:
				line[x] = (line[x] + ((a + b) >> 1)) & 255
			elif f == 4:
				p = a + b - c
				pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
				line[x] = (line[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
		rows.append(line)
		prev = line
	return w, h, bpp, rows


def main():
	w, h, bpp, rows = read_png(sys.argv[1])
	x0, y0, rw, rh = 0, 0, w, h
	if len(sys.argv) > 2:
		x0, y0, rw, rh = (int(v) for v in sys.argv[2].split(','))
	cnt = Counter()
	for y in range(y0, min(h, y0 + rh)):
		r = rows[y]
		for x in range(x0, min(w, x0 + rw)):
			cnt[bytes(r[x * bpp:x * bpp + 3])] += 1
	n = sum(cnt.values())
	mean = [sum(c[i] * k for c, k in cnt.items()) / n for i in range(3)]
	black = cnt.get(b'\0\0\0', 0)
	top = ' '.join(f'{c.hex()}:{k * 100 / n:.1f}%' for c, k in cnt.most_common(5))
	print(f'{w}x{h} mean=({mean[0]:.0f},{mean[1]:.0f},{mean[2]:.0f}) black={black * 100 / n:.1f}% colours={len(cnt)} top={top}')


main()
