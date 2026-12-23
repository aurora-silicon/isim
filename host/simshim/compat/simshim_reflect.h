// x86Sim: shader reflection the simulator's client leaves out (simshim_reflect.m)
#ifndef SIMSHIM_REFLECT_H
#define SIMSHIM_REFLECT_H
#include <objc/objc.h>
#include <stdbool.h>

// MTLPipelineOptionBindingInfo and MTLPipelineOptionBufferTypeInfo, which MTL4ShaderReflection's BindingInfo and
// BufferTypeInfo equal: either asks for a reflection
#define SHIM_REFLECTION_OPTIONS 3ul

static inline bool shim_reflection_asked(unsigned long options)
{
	return (options & SHIM_REFLECTION_OPTIONS) != 0;
}

// The MTLRenderPipelineReflection of a tile render pipeline of `function`, autoreleased; nil where `options`
// (MTLPipelineOption) ask for none, or where Metal's compiler gives none (said on stderr)
id shim_tile_reflection(id dev, id function, unsigned long options);

// Keeps what -reflection of a pipeline state answers (retained; nil: Metal's own answer, nil)
void shim_state_keep_reflection(id state, id reflection);

#endif
