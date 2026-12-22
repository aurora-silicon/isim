/* importcheck: hand one native AGX worker reply (AGX1) to the driver's own
 * import entry point, offline, the way mtlvk's render/agx/mesh.rs load()
 * does on the Mac.
 *
 *    importcheck ICD mesh REPLY X Y Z [OX OY OZ]
 *
 * ICD is an x86 build of the kit driver's source for one chip (its
 * hk_isim_generated.h and hk_isim_target.h), run on the asahi no-op DRM shim
 * for that chip: LD_PRELOAD=libasahi_noop_drm_shim.so ASAHI_SHIM_CHIP=<chip>.
 * X Y Z is the draw's threadsPerMeshThreadgroup, OX OY OZ its
 * threadsPerObjectThreadgroup: with an object function (nonzero object
 * threads) the reply goes to isim_import_object_mesh, else to
 * isim_import_mesh.
 *
 * The reply is parsed as mtlvk's render/agx/dynamic.rs parse(): AGX1, the
 * request digest, four mask words, the imageblock byte count, the buffer
 * slots, then the driver blob, the mesh text and the fragment text.
 *
 * Prints "<device name>: <entry point> <VkResult>". Exit status 0: the
 * driver imported the reply; 1: the driver refused it; 2: the check itself
 * could not run (no device, malformed reply, missing entry point).
 *
 * Build: cc -O1 -I<mesa>/include -o importcheck importcheck.c -ldl
 */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

typedef VkResult (*mesh_import)(VkDevice, const void *, size_t, const void *,
                                size_t, const uint32_t *, VkShaderEXT *,
                                const uint8_t *, size_t);
typedef VkResult (*object_mesh_import)(VkDevice, const void *, size_t,
                                       const void *, size_t, const uint32_t *,
                                       const uint32_t *, VkShaderEXT *,
                                       const uint8_t *, size_t);

struct part {
   const uint8_t *data;
   uint32_t size;
};

/* dynamic.rs part(): u32 length (1 .. 1 MiB) and the bytes. */
static int
part(const uint8_t **at, const uint8_t *end, struct part *p)
{
   if (end - *at < 4)
      return 0;
   memcpy(&p->size, *at, 4);
   *at += 4;
   if (!p->size || p->size > (1u << 20) || (size_t)(end - *at) < p->size)
      return 0;
   p->data = *at;
   *at += p->size;
   return 1;
}

static uint8_t *
slurp(const char *path, size_t *size)
{
   FILE *f = fopen(path, "rb");
   uint8_t *data = NULL;
   long n = -1;
   if (f && !fseek(f, 0, SEEK_END) && (n = ftell(f)) > 0 && !fseek(f, 0, SEEK_SET) &&
       (data = malloc(n)) && fread(data, 1, n, f) != (size_t)n) {
      free(data);
      data = NULL;
   }
   if (f)
      fclose(f);
   *size = data ? (size_t)n : 0;
   return data;
}

static const char *
result_name(VkResult r)
{
   switch (r) {
   case VK_SUCCESS: return "VK_SUCCESS";
   case VK_INCOMPATIBLE_SHADER_BINARY_EXT: return "VK_INCOMPATIBLE_SHADER_BINARY_EXT";
   case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
   case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
   case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
   case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
   default: return "VkResult";
   }
}

int
main(int argc, char **argv)
{
   if ((argc != 7 && argc != 10) || strcmp(argv[2], "mesh")) {
      fprintf(stderr, "usage: %s ICD mesh REPLY X Y Z [OX OY OZ]\n", argv[0]);
      return 2;
   }
   uint32_t threads[3], object[3] = {0, 0, 0};
   for (unsigned i = 0; i < 3; i++) {
      threads[i] = strtoul(argv[4 + i], NULL, 0);
      if (argc == 10)
         object[i] = strtoul(argv[7 + i], NULL, 0);
   }
   const int with_object = object[0] || object[1] || object[2];

   size_t size;
   uint8_t *reply = slurp(argv[3], &size);
   const uint8_t *at = reply, *end = reply + size;
   if (!reply || size < 4 + 32 + 16 + 2 || memcmp(reply, "AGX1", 4)) {
      fprintf(stderr, "importcheck: %s is not an AGX1 reply\n", argv[3]);
      return 2;
   }
   at += 4 + 32 + 16;
   const unsigned count = at[1];
   at += 2 + 2 * count;
   struct part driver, ms, fs;
   if (at > end || !part(&at, end, &driver) || !part(&at, end, &ms) ||
       !part(&at, end, &fs) || at != end) {
      fprintf(stderr, "importcheck: %s: malformed reply parts\n", argv[3]);
      return 2;
   }

   void *icd = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
   if (!icd) {
      fprintf(stderr, "importcheck: %s\n", dlerror());
      return 2;
   }
   const char *entry = with_object ? "isim_import_object_mesh" : "isim_import_mesh";
   PFN_vkGetInstanceProcAddr gipa =
      (PFN_vkGetInstanceProcAddr)dlsym(icd, "vk_icdGetInstanceProcAddr");
   void *import = dlsym(icd, entry);
   if (!gipa || !import) {
      fprintf(stderr, "importcheck: %s lacks vk_icdGetInstanceProcAddr or %s\n", argv[1],
              entry);
      return 2;
   }
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   if (!create_instance || create_instance(&ici, NULL, &instance) != VK_SUCCESS) {
      fprintf(stderr, "importcheck: no Vulkan instance\n");
      return 2;
   }
   PFN_vkEnumeratePhysicalDevices enumerate =
      (PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
   PFN_vkGetPhysicalDeviceProperties properties =
      (PFN_vkGetPhysicalDeviceProperties)gipa(instance, "vkGetPhysicalDeviceProperties");
   PFN_vkCreateDevice create_device = (PFN_vkCreateDevice)gipa(instance, "vkCreateDevice");
   PFN_vkGetDeviceProcAddr gdpa =
      (PFN_vkGetDeviceProcAddr)gipa(instance, "vkGetDeviceProcAddr");
   uint32_t n = 1;
   VkPhysicalDevice pdev;
   VkResult r = enumerate(instance, &n, &pdev);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || !n) {
      fprintf(stderr, "importcheck: no physical device (is the DRM shim preloaded?)\n");
      return 2;
   }
   VkPhysicalDeviceProperties props;
   properties(pdev, &props);
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
   };
   VkDevice device;
   if (create_device(pdev, &dci, NULL, &device) != VK_SUCCESS) {
      fprintf(stderr, "importcheck: no Vulkan device\n");
      return 2;
   }

   VkShaderEXT out[3] = {0};
   if (with_object)
      r = ((object_mesh_import)import)(device, ms.data, ms.size, fs.data, fs.size,
                                       threads, object, out, driver.data, driver.size);
   else
      r = ((mesh_import)import)(device, ms.data, ms.size, fs.data, fs.size, threads, out,
                                driver.data, driver.size);
   printf("%s: %s %s (%d)\n", props.deviceName, entry, result_name(r), r);
   if (r == VK_SUCCESS) {
      PFN_vkDestroyShaderEXT destroy =
         (PFN_vkDestroyShaderEXT)gdpa(device, "vkDestroyShaderEXT");
      for (unsigned i = 0; destroy && i < 3; i++)
         if (out[i])
            destroy(device, out[i], NULL);
   }
   return r == VK_SUCCESS ? 0 : 1;
}
