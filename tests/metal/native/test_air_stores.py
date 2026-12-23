"""CPU tests of air_stores.py: what of a mesh function's AIR stores to device memory."""
import unittest

from air_stores import stores

# Written for these tests, no compiler output: a mesh function that hands on its primitives' records in a loop and stores nothing itself.
# BODY: more of the loop's body. The memory it does write is its own (%kept) and the threadgroup's (@seen).
LOOP = """
define void @records(%mesh addrspace(7)* %out, <4 x float> addrspace(2)* %colours, i32 addrspace(1)* %counter, i32 %count) {
entry:
  %kept = alloca i32 addrspace(1)*
  store i32 addrspace(1)* %counter, i32 addrspace(1)** %kept, align 8
  br label %each

each:
  %index = phi i32 [ 0, %entry ], [ %next, %each ]
  %colour = load <4 x float>, <4 x float> addrspace(2)* %colours
  call void @air.set_primitive_data_mesh.v4f32(%mesh addrspace(7)* %out, i32 0, i32 %index, <4 x float> %colour)
  store i32 %index, i32 addrspace(3)* @seen
BODY
  %next = add i32 %index, 1
  %more = icmp ult i32 %next, %count
  br i1 %more, label %each, label %done

done:
  tail call void @air.set_primitive_count_mesh(%mesh addrspace(7)* %out, i32 %count)
  ret void
}

declare void @air.set_primitive_count_mesh(%mesh addrspace(7)*, i32)
"""


def loop(*body):
    return LOOP.replace("BODY", "\n".join("  " + line for line in body))


class AirStores(unittest.TestCase):
    def test_a_function_that_stores_nothing(self):
        for body in (
            (),
            ("%old = load i32, i32 addrspace(1)* %counter",),
            ("%texel = tail call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(%texture addrspace(1)* %image, i32 0)",),
            ("%texel = tail call { <4 x i32>, i8 } @air.read_texture_2d.u.v4i32(%texture addrspace(1)* %image, <2 x i32> %place, i32 0, i32 1)",),
            ("call void @llvm.memcpy.p0i8.p1i8.i64(i8* %mine, i8 addrspace(1)* %bytes, i64 64, i1 false)",),
            ("call void @llvm.lifetime.start.p0i8(i64 8, i8* %mine)",),
            ("%old = tail call i32 @air.atomic.local.add.u.i32(i32 addrspace(3)* @seen, i32 1, i32 0, i32 1, i1 true)",),
            ("tail call void @air.wg.barrier(i32 2, i32 1)",),
        ):
            with self.subTest(body):
                self.assertFalse(stores(loop(*body)))

    def test_a_function_that_stores(self):
        for body in (
            ("store i32 %index, i32 addrspace(1)* %counter, align 4, !note !0",),
            ("store <4 x float> <float 0.0, float 1.0, float 0.0, float 1.0>, <4 x float> addrspace(1)* %green",),
            ("store i32 %index, ptr addrspace(1) %counter",),
            ("store volatile i32 %index, i32 addrspace(1)* %counter",),
            ("store atomic i32 %index, i32 addrspace(1)* %counter seq_cst, align 4",),
            ("store i32 %index, i32 addrspace(1)* getelementptr (i32, i32 addrspace(1)* null, i64 4)",),
            ("%old = atomicrmw add i32 addrspace(1)* %counter, i32 1 monotonic",),
            ("%old = tail call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* %counter, i32 1, i32 0, i32 2, i1 true)",),
            ("tail call void @air.write_texture_2d.v4f32(%texture addrspace(1)* %image, <2 x i32> %place, <4 x float> %colour, i32 0, i32 2)",),
            ("call void @llvm.memcpy.p1i8.p0i8.i64(i8 addrspace(1)* %bytes, i8* %mine, i64 64, i1 false)",),
            ("call void @llvm.memset.p1i8.i64(i8 addrspace(1)* %bytes, i8 0, i64 64, i1 false)",),
            ("call void @llvm.memcpy.element.unordered.atomic.p1i8.p0i8.i64(i8 addrspace(1)* align 4 %bytes, i8* align 4 %mine, i64 64, i32 4)",),
            # Code that is not here: a dynamic library's function, a function table's.
            ("call void @library_function(i32 %index)",),
            ("%answer = call float %chosen(i32 %index)",),
            ('%answer = call i32 asm "", ""()',),
        ):
            with self.subTest(body):
                self.assertTrue(stores(loop(*body)))

    def test_a_function_the_module_defines(self):
        call = 'call void @"helper(int)"(i32 addrspace(1)* %counter)'
        helper = '\ndefine internal void @"helper(int)"(i32 addrspace(1)* %where) {\n  BODY\n  ret void\n}\n'
        self.assertFalse(stores(loop(call) + helper.replace("BODY", "%old = load i32, i32 addrspace(1)* %where")))
        self.assertTrue(stores(loop(call) + helper.replace("BODY", "store i32 1, i32 addrspace(1)* %where")))
        self.assertTrue(stores(loop(call)))


if __name__ == "__main__":
    unittest.main()
