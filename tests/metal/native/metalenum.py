"""Metal enumerations, read from metal2vulkan's own table of the Metal SDK.

Each table maps the runtime's Rust Debug name to (MTL raw value, Metal name).
mtlvk captures name values the Rust way; Apple's pipeline scripts use Metal names.
"""
from pathlib import Path
import re

SOURCE = (Path(__file__).resolve().parents[3] /
          "external/metal2vulkan/crates/metal2vulkan/src/metal/generated.rs")
ENTRY = re.compile(r'\s*(\w+) = (0x[0-9a-fA-F]+|\d+), "(\w+)";')


def _tables(text):
    tables, name, prefix = {}, None, None
    for line in text.splitlines():
        if (head := re.fullmatch(r'\s*(\w+) = "(MTL\w+)" \{', line)):
            name, prefix = head[1], head[2]
            tables[name] = {}
        elif name and (entry := ENTRY.fullmatch(line)):
            # Flag sets name their members in the singular (MTLFunctionOption...).
            metal = entry[3].removeprefix(prefix)
            tables[name][entry[1]] = (int(entry[2], 0), metal)
        elif name and line.strip() == "}":
            name = None
    return tables


_ALL = _tables(SOURCE.read_text())
for _table in ("PixelFormat", "VertexFormat", "BlendFactor", "BlendOperation",
               "VertexStepFunction", "PrimitiveTopologyClass", "AttributeFormat", "StepFunction",
               "IndexType"):
    if not _ALL.get(_table) or any(m.startswith("MTL") for _, m in _ALL[_table].values()):
        raise ImportError(f"metal2vulkan's {_table} table changed shape")
PIXELFORMAT = _ALL["PixelFormat"]
VERTEXFORMAT = _ALL["VertexFormat"]
BLENDFACTOR = _ALL["BlendFactor"]
BLENDOPERATION = _ALL["BlendOperation"]
VERTEXSTEPFUNCTION = _ALL["VertexStepFunction"]
PRIMITIVETOPOLOGYCLASS = _ALL["PrimitiveTopologyClass"]
ATTRIBUTEFORMAT = _ALL["AttributeFormat"]
STEPFUNCTION = _ALL["StepFunction"]
INDEXTYPE = _ALL["IndexType"]
