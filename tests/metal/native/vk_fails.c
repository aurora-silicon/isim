/* A Vulkan layer for tests: while the file $VK_FAILS exists, its first word says what fails: "end" vkEndCommandBuffer
 * (VK_ERROR_UNKNOWN: a commit that cannot be made), "lost" vkQueueSubmit2 (VK_ERROR_DEVICE_LOST). Everything else goes through.
 * Build: cc -shared -fPIC -o libvk_fails.so vk_fails.c (test_event_stall.py). One instance and one device. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vk_layer.h>

static PFN_vkGetInstanceProcAddr next_instance;
static PFN_vkGetDeviceProcAddr next_device;
static VkInstance the_instance;
static PFN_vkEndCommandBuffer end_command_buffer;
static PFN_vkQueueSubmit2 queue_submit2;

static int fails(const char* what)
{
	char is[8] = "";
	FILE* f = fopen(getenv("VK_FAILS"), "r");
	if (!f) return 0;
	if (fscanf(f, "%7s", is) != 1) is[0] = 0;
	fclose(f);
	return !strcmp(is, what);
}
static VKAPI_ATTR VkResult VKAPI_CALL end(VkCommandBuffer c)
{
	VkResult r = end_command_buffer(c);
	return r == VK_SUCCESS && fails("end") ? VK_ERROR_UNKNOWN : r;
}
static VKAPI_ATTR VkResult VKAPI_CALL submit2(VkQueue q, uint32_t n, const VkSubmitInfo2* s, VkFence f)
{
	return fails("lost") ? VK_ERROR_DEVICE_LOST : queue_submit2(q, n, s, f);
}

/* the loader's link to the next layer: in the chain of the create info, moved on for that layer */
#define LINK(name, info, type, of) \
	of* name = (of*) (info)->pNext; \
	while (name && !(name->sType == type && name->function == VK_LAYER_LINK_INFO)) name = (of*) name->pNext; \
	if (!name) return VK_ERROR_INITIALIZATION_FAILED;

static VKAPI_ATTR VkResult VKAPI_CALL create_instance(const VkInstanceCreateInfo* info, const VkAllocationCallbacks* a, VkInstance* out)
{
	LINK(link, info, VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO, VkLayerInstanceCreateInfo)
	next_instance = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
	link->u.pLayerInfo = link->u.pLayerInfo->pNext;
	VkResult r = ((PFN_vkCreateInstance) next_instance(NULL, "vkCreateInstance"))(info, a, out);
	the_instance = *out;
	return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL create_device(VkPhysicalDevice p, const VkDeviceCreateInfo* info, const VkAllocationCallbacks* a, VkDevice* out)
{
	LINK(link, info, VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO, VkLayerDeviceCreateInfo)
	PFN_vkGetInstanceProcAddr next = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
	next_device = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
	link->u.pLayerInfo = link->u.pLayerInfo->pNext;
	VkResult r = ((PFN_vkCreateDevice) next(the_instance, "vkCreateDevice"))(p, info, a, out);
	if (r != VK_SUCCESS) return r;
	end_command_buffer = (PFN_vkEndCommandBuffer) next_device(*out, "vkEndCommandBuffer");
	queue_submit2 = (PFN_vkQueueSubmit2) next_device(*out, "vkQueueSubmit2");
	if (!queue_submit2) queue_submit2 = (PFN_vkQueueSubmit2) next_device(*out, "vkQueueSubmit2KHR");
	return r;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL device_proc(VkDevice d, const char* name)
{
	if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction) device_proc;
	if (!strcmp(name, "vkEndCommandBuffer")) return (PFN_vkVoidFunction) end;
	if (!strcmp(name, "vkQueueSubmit2") || !strcmp(name, "vkQueueSubmit2KHR")) return (PFN_vkVoidFunction) submit2;
	return next_device(d, name);
}
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL instance_proc(VkInstance i, const char* name)
{
	if (!strcmp(name, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction) instance_proc;
	if (!strcmp(name, "vkCreateInstance")) return (PFN_vkVoidFunction) create_instance;
	if (!strcmp(name, "vkCreateDevice")) return (PFN_vkVoidFunction) create_device;
	if (!strcmp(name, "vkGetDeviceProcAddr") || !strcmp(name, "vkEndCommandBuffer") || !strncmp(name, "vkQueueSubmit2", 14)) return device_proc(NULL, name);
	return next_instance ? next_instance(i, name) : NULL;
}
__attribute__((visibility("default"))) VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* v)
{
	v->loaderLayerInterfaceVersion = 2;
	v->pfnGetInstanceProcAddr = instance_proc;
	v->pfnGetDeviceProcAddr = device_proc;
	v->pfnGetPhysicalDeviceProcAddr = NULL;
	return VK_SUCCESS;
}
