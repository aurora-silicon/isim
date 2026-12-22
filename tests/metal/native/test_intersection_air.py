"""Synthetic AIR signatures for the private launch entries."""
import unittest

import intersection_air as air

DEVICE = {"float": "float addrspace(1)*", "float4": "<4 x float> addrspace(1)*", "Ball": "%struct.Ball addrspace(1)*"}
FLAGS = ["!llvm.module.flags = !{!0}"]


def module(name, returns, types, params, result, tags):
    first = 10 + len(params)
    return "\n".join([
        *FLAGS, "!air.intersection = !{!1}", '!0 = !{i32 1, !"test", i32 4}',
        f"!1 = !{{{returns} ({', '.join(types)})* @{name}, !2, !3, {tags}}}",
        "!2 = !{" + ", ".join(f"!{first + i}" for i in range(len(result))) + "}",
        "!3 = !{" + ", ".join(f"!{10 + i}" for i in range(len(params))) + "}",
        *(f"!{10 + i} = !{{i32 {i}, {p}}}" for i, p in enumerate(params)),
        *(f"!{first + i} = !{{{r}}}" for i, r in enumerate(result))])


def box(name, slot):
    params = [f'!"air.{attr}", !"air.arg_name", !"a{i}"' for i, attr in enumerate(air.PREFIX)]
    params.append(f'!"air.buffer", !"air.location_index", i32 {slot}, i32 1, !"air.read", !"air.address_space", '
                  'i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"b"')
    return module(name, air.BOX_RESULT, (*air.COMMON, DEVICE["float"]), params,
                  ('!"air.accept_intersection", !"air.arg_name", !"ok"', '!"air.distance", !"air.arg_name", !"t"'),
                  '!"air.bounding_box"')


def alpha(name="alpha", ids=("primitive_id", "instance_id")):
    params = [f'!"air.{i}", !"air.arg_type_name", !"uint", !"air.arg_name", !"{i}"' for i in ids]
    return module(name, "i1", ["i32"] * len(ids), params, ('!"air.accept_intersection", !"air.arg_name", !"ok"',),
                  air.TRIANGLE_TAGS)


class DispatchTests(unittest.TestCase):
    def test_direct_calls_keep_buffer_indices(self):
        name, ir = air.launch(["abc", "xyz"], [box("abc", 4), box("xyz", 1)])
        self.assertEqual(name, air.BOX_LAUNCH)
        for name, arg, index in (("abc", 5, 4), ("xyz", 6, 1)):
            call, = [line for line in ir.splitlines() if " = call " in line and "@" + name in line]
            self.assertTrue(call.endswith(f"addrspace(1)* %{arg})"))
            self.assertIn(f'i32 {arg}, !"air.buffer", !"air.location_index", i32 {index},', ir)
        self.assertIn('i32 7, !"air.geometry_id"', ir)
        self.assertIn('icmp eq i32 %7, 0', ir)

    def test_reject_unsupported_signatures(self):
        a, b = box("abc", 0), box("xyz", 1)
        for other in (a, box("xyz", 0), box("xyz", 31), alpha("xyz"),
                      b.replace("air.read", "air.write"), b.replace("air.bounding_box", "air.triangle"),
                      b.replace("air.origin", "air.direction"), b.replace("i32 4}", "i32 8}")):
            with self.assertRaises(ValueError):
                air.launch(["abc", "xyz"], [a, other])
        for names, sources in (([], []), (["abc", "xyz", "third"], [a, b, b]), (["abc", "abc"], [a, a]),
                               ([air.BOX_LAUNCH], [box(air.BOX_LAUNCH, 0)]), (["abc"], [b])):
            with self.assertRaises(ValueError):
                air.launch(names, sources)

    def test_one_box_function_is_its_own_entry(self):
        self.assertIsNone(air.launch(["abc"], [box("abc", 0)]))


def behind(name, args=("origin", "instance_id"), slot=None, kind="float"):
    """A box function behind an instance: any scalars, then at most one buffer."""
    params = [f'!"air.{a}", !"air.arg_name", !"a{i}"' for i, a in enumerate(args)]
    types = [air.SCALARS.get(a, "i32") for a in args]
    if slot is not None:
        params.append(f'!"air.buffer", !"air.location_index", i32 {slot}, i32 1, !"air.read", !"air.address_space", '
                      f'i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"{kind}", !"air.arg_name", !"b"')
        types.append(DEVICE[kind])
    return module(name, air.BOX_RESULT, types, params,
                  ('!"air.accept_intersection", !"air.arg_name", !"ok"', '!"air.distance", !"air.arg_name", !"t"'),
                  air.INSTANCE_BOX_TAGS)


class InstanceBoxTests(unittest.TestCase):
    def test_one_function_still_goes_through_the_sum_of_both_offsets(self):
        name, ir = air.launch(["f"], [behind("f")])
        self.assertEqual(name, air.INSTANCE_BOX_LAUNCH)
        lines = ir.splitlines()
        self.assertIn(f"declare {air.BOX_RESULT} @f(<3 x float>, i32)", lines)
        self.assertIn("  %index = add i32 %2, %3", lines)
        self.assertIn("  switch i32 %index, label %none [i32 0, label %entry0]", lines)
        self.assertIn(f"  ret {air.BOX_RESULT} zeroinitializer", lines)
        self.assertIn('i32 2, !"air.instance_intersection_function_table_offset"', ir)
        self.assertIn('i32 3, !"air.geometry_intersection_function_table_offset"', ir)
        self.assertIn(f"!102, !104, {air.INSTANCE_BOX_TAGS}}}".replace("!102", "!101"), ir)

    def test_functions_share_arguments_in_any_order(self):
        geometry = "geometry_intersection_function_table_offset"
        _, ir = air.launch(["f", "g", "h"], [behind("f", ("primitive_id", "origin"), 3),
                                             behind("g", ("origin", geometry, "primitive_id"), 3), behind("h", ())])
        lines = ir.splitlines()
        self.assertIn(f"  %r0 = call {air.BOX_RESULT} @f(i32 %0, <3 x float> %1, float addrspace(1)* %2)", lines)
        self.assertIn(f"  %r1 = call {air.BOX_RESULT} @g(<3 x float> %1, i32 %3, i32 %0, float addrspace(1)* %2)", lines)
        self.assertIn(f"  %r2 = call {air.BOX_RESULT} @h()", lines)
        # The function's own offset argument serves the lookup too.
        self.assertIn("  %index = add i32 %4, %3", lines)
        self.assertIn("[i32 0, label %entry0 i32 1, label %entry1 i32 2, label %entry2]", ir)

    def test_struct_buffers_bring_their_definitions(self):
        ball, inner = "%struct.Ball = type { %struct.Inner, float }", "%struct.Inner = type { [3 x float] }"
        source = behind("f", slot=2, kind="Ball").replace('!"air.arg_type_size"', '!"air.struct_type_info", !99, !"air.arg_type_size"')
        defined = "\n".join([ball, inner, "%struct.Unused = type { i32 }", source])
        _, ir = air.launch(["f"], [defined])
        self.assertEqual([line for line in ir.splitlines() if " = type " in line], [ball, inner])
        self.assertNotIn("!99", ir)
        self.assertIn(f"declare {air.BOX_RESULT} @f(<3 x float>, i32, %struct.Ball addrspace(1)*)", ir)
        other = "\n".join([ball.replace("float }", "i32 }"), inner, behind("g", slot=3, kind="Ball")])
        with self.assertRaisesRegex(ValueError, "define struct.Ball differently"):
            air.launch(["f", "g"], [defined, other])

    def test_refusals_say_why(self):
        names = ["a", "b", "c", "d", "e"]
        for fs, sources, why in (
                (names, [behind(n) for n in names], "1 to 4 distinct"),
                (["a", "a"], [behind("a")] * 2, "1 to 4 distinct"),
                (["a", "b"], [behind("a"), box("b", 0)], "different kinds"),
                (["a", "b"], [behind("a"), alpha("b")], "different kinds"),
                (["a", "b"], [behind("a", slot=1), behind("b", slot=1, kind="float4")], "table buffer 1 as different types"),
                (["a", "b"], [behind("a"), behind("b").replace("i32 4}", "i32 8}")], "incompatible"),
                (["a"], [behind("a", ("origin", "origin"))], "signature of intersection function a"),
                (["a"], [behind("a", ("payload",))], "unsupported payload argument of intersection function a"),
                (["a"], [behind("a", slot=0).replace("air.read", "air.read_write")], "a writes table buffer 0"),
                (["a"], [behind("a", slot=0).replace('space", i32 1', 'space", i32 2')], "signature of intersection function a"),
                (["a"], [behind("a").replace("<3 x float>, i32", "<3 x float>, float")], "signature of intersection function a"),
                ([air.INSTANCE_BOX_LAUNCH], [behind(air.INSTANCE_BOX_LAUNCH)], "signature")):
            with self.subTest(why=why, functions=fs), self.assertRaisesRegex(ValueError, why):
                air.launch(fs, sources)


class FilterTests(unittest.TestCase):
    def test_opaque_primitive_bypasses_the_function(self):
        name, ir = air.launch(["alpha"], [alpha()])
        self.assertEqual(name, air.TRIANGLE_LAUNCH)
        lines = ir.splitlines()
        self.assertIn("declare i1 @alpha(i32, i32)", lines)
        self.assertIn(f"define i1 @{air.TRIANGLE_LAUNCH}(i32 %0, i32 %1, i1 %opaque) {{", lines)
        self.assertIn("  %accept = call i1 @alpha(i32 %0, i32 %1)", lines)
        self.assertIn("  %result = or i1 %accept, %opaque", lines)
        self.assertIn(f"!100 = !{{i1 (i32, i32, i1)* @{air.TRIANGLE_LAUNCH}, !101, !103, {air.TRIANGLE_TAGS}}}", lines)
        self.assertIn("!103 = !{!104, !105, !106}", lines)
        self.assertIn('!106 = !{i32 2, !"air.opaque_primitive", !"air.arg_type_name", !"bool", '
                      '!"air.arg_name", !"opaque"}', lines)

    def test_subsets_of_the_two_ids(self):
        for ids in ((), ("primitive_id",), ("instance_id",), ("instance_id", "primitive_id")):
            _, ir = air.launch(["alpha"], [alpha(ids=ids)])
            for i, name in enumerate((*ids, "opaque_primitive")):
                self.assertIn(f'!{{i32 {i}, !"air.{name}",', ir)

    def test_other_filters_are_refused(self):
        good = alpha()
        for bad in (alpha(ids=("primitive_id", "primitive_id")), alpha(ids=("primitive_id", "geometry_id")),
                    alpha(ids=("opaque_primitive",)), good.replace(", !\"air.instancing\"", ""),
                    good.replace("i1 (i32", "i32 (i32"), good.replace("(i32, i32)*", "(i32, i64)*"),
                    good.replace("accept_intersection", "distance"), good.replace("!{!1}", "!{!1, !1}")):
            with self.assertRaises(ValueError):
                air.launch(["alpha"], [bad])


if __name__ == "__main__":
    unittest.main()
