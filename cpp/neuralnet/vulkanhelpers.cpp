#ifdef USE_VULKAN_BACKEND

#include "../neuralnet/vulkanhelpers.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>

#include "../core/test.h"

using namespace std;

// Set this environment variable to print how long each kind of dispatch took on the GPU at the end.
// This makes all dispatches run one after the other, so things will be a bit slower.
static bool isProfiling() {
  static const bool profiling = std::getenv("KATAGO_VULKAN_PROFILE") != NULL;
  return profiling;
}

static const char* getErrorName(VkResult result) {
  switch(result) {
  case VK_NOT_READY: return "VK_NOT_READY";
  case VK_TIMEOUT: return "VK_TIMEOUT";
  case VK_INCOMPLETE: return "VK_INCOMPLETE";
  case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
  case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
  case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
  case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
  case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
  case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
  case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
  case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
  case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
  case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
  case VK_ERROR_FRAGMENTED_POOL: return "VK_ERROR_FRAGMENTED_POOL";
  case VK_ERROR_OUT_OF_POOL_MEMORY: return "VK_ERROR_OUT_OF_POOL_MEMORY";
  default: return "unknown error";
  }
}

void VulkanHelpers::checkErrors(VkResult result, const char* file, const char* func, int line) {
  if(result != VK_SUCCESS) {
    throw StringError(
      string("Vulkan error at ") + file + ", func " + func + ", line " + Global::intToString(line) +
      ", error " + getErrorName(result) + " (" + Global::intToString((int)result) + ")"
    );
  }
}

// VulkanInstance ------------------------------------------------------------------------------------------------------

static bool hasExtension(const vector<VkExtensionProperties>& extensions, const char* name) {
  for(const VkExtensionProperties& extension: extensions) {
    if(strcmp(extension.extensionName, name) == 0)
      return true;
  }
  return false;
}

// All the features that we know about, chained together. Used both to query and to enable them.
struct DeviceFeatures {
  VkPhysicalDeviceFeatures2 core = {};
  VkPhysicalDeviceVulkan11Features vulkan11 = {};
  VkPhysicalDeviceVulkan12Features vulkan12 = {};
  VkPhysicalDeviceVulkan13Features vulkan13 = {};
#ifdef VK_KHR_cooperative_matrix
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopMat = {};
#endif
#ifdef VK_NV_cooperative_matrix2
  VkPhysicalDeviceCooperativeMatrix2FeaturesNV coopMat2 = {};
#endif

  DeviceFeatures(bool includeCoopMat, bool includeCoopMat2) {
    core.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    vulkan11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    vulkan12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    vulkan13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    core.pNext = &vulkan11;
    vulkan11.pNext = &vulkan12;
    vulkan12.pNext = &vulkan13;
    void** tail = &vulkan13.pNext;
#ifdef VK_KHR_cooperative_matrix
    coopMat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    if(includeCoopMat) {
      *tail = &coopMat;
      tail = &coopMat.pNext;
    }
#endif
#ifdef VK_NV_cooperative_matrix2
    coopMat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV;
    if(includeCoopMat2) {
      *tail = &coopMat2;
      tail = &coopMat2.pNext;
    }
#endif
    (void)includeCoopMat;
    (void)includeCoopMat2;
    (void)tail;
  }
  DeviceFeatures(const DeviceFeatures&) = delete;
  DeviceFeatures& operator=(const DeviceFeatures&) = delete;
};

#ifdef VK_KHR_cooperative_matrix
// Picks the dimensions to use for FP16 matrices
static void fillCoopMatInfo(VkInstance instance, VulkanDeviceInfo& info, const VkPhysicalDeviceVulkan13Properties& properties13, uint32_t subgroupSize) {
  auto getProperties = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
    vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
  if(getProperties == NULL)
    return;
  uint32_t numProperties = 0;
  if(getProperties(info.physicalDevice, &numProperties, NULL) != VK_SUCCESS)
    return;
  VkCooperativeMatrixPropertiesKHR emptyProperties = {};
  emptyProperties.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
  vector<VkCooperativeMatrixPropertiesKHR> properties(numProperties, emptyProperties);
  if(getProperties(info.physicalDevice, &numProperties, properties.data()) != VK_SUCCESS)
    return;

  for(const VkCooperativeMatrixPropertiesKHR& prop: properties) {
    const bool isFP16 =
      prop.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && prop.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
      prop.CType == VK_COMPONENT_TYPE_FLOAT16_KHR && prop.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR;
    // gemm_coop.comp works for any dimensions that meet this
    const bool isUsable = (prop.MSize == 8 || prop.MSize == 16) && prop.NSize == 16 && prop.KSize == 16;
    if(!isFP16 || !isUsable || prop.scope != VK_SCOPE_SUBGROUP_KHR)
      continue;
    if(info.supportsCoopMat && prop.MSize <= info.coopM)
      continue;
    info.supportsCoopMat = true;
    info.coopM = prop.MSize;
    info.coopN = prop.NSize;
    info.coopK = prop.KSize;
  }
  if(!info.supportsCoopMat)
    return;

  // Cooperative matrices get used with the default subgroup size, which we need to be able to insist on
  info.coopSubgroupSize = subgroupSize;
  info.canRequireSubgroupSize = (properties13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
  if(!info.canRequireSubgroupSize && properties13.minSubgroupSize != properties13.maxSubgroupSize)
    info.supportsCoopMat = false;

  // What the tiles of GemmLayer in vulkanbackend.cpp need at most
  const VkPhysicalDeviceLimits& limits = info.properties.limits;
  const uint32_t groupSize = 4 * subgroupSize;
  if(
    limits.maxComputeSharedMemorySize < 20 * 1024 ||
    limits.maxComputeWorkGroupInvocations < groupSize || limits.maxComputeWorkGroupSize[0] < groupSize
  )
    info.supportsCoopMat = false;
}
#endif

static VulkanDeviceInfo getDeviceInfo(VkInstance instance, VkPhysicalDevice physicalDevice, int gpuIdx) {
  VulkanDeviceInfo info = {};
  info.gpuIdx = gpuIdx;
  info.physicalDevice = physicalDevice;
  vkGetPhysicalDeviceProperties(physicalDevice, &info.properties);
  info.name = info.properties.deviceName;

  switch(info.properties.deviceType) {
  case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: info.defaultDesirability = 4; break;
  case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: info.defaultDesirability = 3; break;
  case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: info.defaultDesirability = 2; break;
  case VK_PHYSICAL_DEVICE_TYPE_CPU: info.defaultDesirability = 0; break;
  default: info.defaultDesirability = 1; break;
  }

  if(info.properties.apiVersion < VK_API_VERSION_1_3) {
    info.unusableReason = "only supports Vulkan " +
      Global::intToString(VK_API_VERSION_MAJOR(info.properties.apiVersion)) + "." +
      Global::intToString(VK_API_VERSION_MINOR(info.properties.apiVersion)) + " but 1.3 is needed, maybe the driver can be updated";
    return info;
  }

  uint32_t numFamilies = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &numFamilies, NULL);
  vector<VkQueueFamilyProperties> families(numFamilies);
  vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &numFamilies, families.data());
  for(uint32_t i = 0; i < numFamilies; i++) {
    if((families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0)
      continue;
    // Prefer a family without graphics, if there is one, so that we get in the way of the desktop a bit less.
    const bool isComputeOnly = (families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0;
    if(info.numQueues == 0 || isComputeOnly) {
      info.queueFamilyIdx = i;
      info.numQueues = families[i].queueCount;
      if(isComputeOnly)
        break;
    }
  }
  if(info.numQueues == 0) {
    info.unusableReason = "doesn't support compute";
    return info;
  }

  uint32_t numExtensions = 0;
  CHECK_VK(vkEnumerateDeviceExtensionProperties(physicalDevice, NULL, &numExtensions, NULL));
  vector<VkExtensionProperties> extensions(numExtensions);
  CHECK_VK(vkEnumerateDeviceExtensionProperties(physicalDevice, NULL, &numExtensions, extensions.data()));

  const bool hasCoopMat = hasExtension(extensions, "VK_KHR_cooperative_matrix");
  const bool hasCoopMat2 = hasExtension(extensions, "VK_NV_cooperative_matrix2");
  DeviceFeatures features(hasCoopMat, hasCoopMat2);
  vkGetPhysicalDeviceFeatures2(physicalDevice, &features.core);
  info.supportsFP16 = features.vulkan11.storageBuffer16BitAccess && features.vulkan12.shaderFloat16;

  VkPhysicalDeviceVulkan13Properties properties13 = {};
  properties13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
  VkPhysicalDeviceVulkan12Properties properties12 = {};
  properties12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
  properties12.pNext = &properties13;
  VkPhysicalDeviceVulkan11Properties properties11 = {};
  properties11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
  properties11.pNext = &properties12;
  VkPhysicalDeviceProperties2 properties2 = {};
  properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  properties2.pNext = &properties11;
  vkGetPhysicalDeviceProperties2(physicalDevice, &properties2);
  info.driverDesc = string(properties12.driverName) + " " + properties12.driverInfo;

#ifdef VK_KHR_cooperative_matrix
  if(info.supportsFP16 && hasCoopMat && features.coopMat.cooperativeMatrix && features.vulkan12.vulkanMemoryModel && features.vulkan13.computeFullSubgroups)
    fillCoopMatInfo(instance, info, properties13, properties11.subgroupSize);
#endif
#if defined(VK_NV_cooperative_matrix2) && !defined(VULKAN_NO_COOPMAT2_SHADERS)
  info.supportsCoopMat2 =
    info.supportsCoopMat && hasCoopMat2 && features.coopMat2.cooperativeMatrixFlexibleDimensions &&
    features.coopMat2.cooperativeMatrixReductions && features.coopMat2.cooperativeMatrixConversions &&
    features.coopMat2.cooperativeMatrixPerElementOperations && features.coopMat2.cooperativeMatrixTensorAddressing;
#endif
  (void)instance;
  return info;
}

VulkanInstance::VulkanInstance() {
  VkApplicationInfo appInfo = {};
  appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  appInfo.pApplicationName = "KataGo";
  appInfo.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo createInfo = {};
  createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  createInfo.pApplicationInfo = &appInfo;

  VkResult result = vkCreateInstance(&createInfo, NULL, &instance);
  if(result == VK_ERROR_INCOMPATIBLE_DRIVER)
    throw StringError("No Vulkan driver was found on this system. Are the GPU drivers installed?");
  CHECK_VK(result);

  uint32_t numDevices = 0;
  CHECK_VK(vkEnumeratePhysicalDevices(instance, &numDevices, NULL));
  vector<VkPhysicalDevice> physicalDevices(numDevices);
  CHECK_VK(vkEnumeratePhysicalDevices(instance, &numDevices, physicalDevices.data()));
  for(uint32_t i = 0; i < numDevices; i++)
    deviceInfos.push_back(::getDeviceInfo(instance, physicalDevices[i], (int)i));
}

VulkanInstance::~VulkanInstance() {
  vkDestroyInstance(instance, NULL);
}

const VulkanDeviceInfo& VulkanInstance::getDeviceInfo(int gpuIdx) const {
  if(deviceInfos.empty())
    throw StringError("No Vulkan devices were found on this system. Are the GPU drivers installed?");
  if(gpuIdx == -1) {
    const VulkanDeviceInfo* best = NULL;
    for(const VulkanDeviceInfo& info: deviceInfos) {
      if(info.unusableReason.empty() && (best == NULL || info.defaultDesirability > best->defaultDesirability))
        best = &info;
    }
    if(best == NULL)
      throw StringError("Can't use any of the Vulkan devices. Device 0: " + deviceInfos[0].name + " " + deviceInfos[0].unusableReason);
    return *best;
  }
  if(gpuIdx < 0 || gpuIdx >= (int)deviceInfos.size())
    throw StringError(
      "Requested Vulkan device " + Global::intToString(gpuIdx) + " does not exist, valid devices range from 0 to " +
      Global::intToString((int)deviceInfos.size() - 1)
    );
  const VulkanDeviceInfo& info = deviceInfos[gpuIdx];
  if(!info.unusableReason.empty())
    throw StringError("Can't use Vulkan device " + Global::intToString(gpuIdx) + ": " + info.name + " " + info.unusableReason);
  return info;
}

// VulkanDevice --------------------------------------------------------------------------------------------------------

VulkanDevice::VulkanDevice(const VulkanDeviceInfo& i)
  : info(i),
    nextQueueIdx(0)
{
  vector<float> priorities(info.numQueues, 1.0f);
  VkDeviceQueueCreateInfo queueInfo = {};
  queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  queueInfo.queueFamilyIndex = info.queueFamilyIdx;
  queueInfo.queueCount = info.numQueues;
  queueInfo.pQueuePriorities = priorities.data();

  DeviceFeatures features(info.supportsCoopMat, info.supportsCoopMat2);
  features.vulkan13.maintenance4 = VK_TRUE;
  vector<const char*> extensions;
  if(info.supportsFP16) {
    features.vulkan11.storageBuffer16BitAccess = VK_TRUE;
    features.vulkan12.shaderFloat16 = VK_TRUE;
  }
#ifdef VK_KHR_cooperative_matrix
  if(info.supportsCoopMat) {
    extensions.push_back("VK_KHR_cooperative_matrix");
    features.coopMat.cooperativeMatrix = VK_TRUE;
    features.vulkan12.vulkanMemoryModel = VK_TRUE;
    features.vulkan13.subgroupSizeControl = VK_TRUE;
    features.vulkan13.computeFullSubgroups = VK_TRUE;
  }
#endif
#ifdef VK_NV_cooperative_matrix2
  if(info.supportsCoopMat2) {
    extensions.push_back("VK_NV_cooperative_matrix2");
    features.coopMat2.cooperativeMatrixFlexibleDimensions = VK_TRUE;
    features.coopMat2.cooperativeMatrixReductions = VK_TRUE;
    features.coopMat2.cooperativeMatrixConversions = VK_TRUE;
    features.coopMat2.cooperativeMatrixPerElementOperations = VK_TRUE;
    features.coopMat2.cooperativeMatrixTensorAddressing = VK_TRUE;
  }
#endif

  VkDeviceCreateInfo createInfo = {};
  createInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  createInfo.pNext = &features.core;
  createInfo.queueCreateInfoCount = 1;
  createInfo.pQueueCreateInfos = &queueInfo;
  createInfo.enabledExtensionCount = (uint32_t)extensions.size();
  createInfo.ppEnabledExtensionNames = extensions.data();
  CHECK_VK(vkCreateDevice(info.physicalDevice, &createInfo, NULL, &device));

  for(uint32_t q = 0; q < info.numQueues; q++) {
    queues.push_back(std::make_unique<VulkanQueue>());
    vkGetDeviceQueue(device, info.queueFamilyIdx, q, &queues.back()->queue);
  }
  vkGetPhysicalDeviceMemoryProperties(info.physicalDevice, &memoryProperties);
}

VulkanDevice::~VulkanDevice() {
  for(auto& iter: pipelines) {
    vkDestroyPipeline(device, iter.second->pipeline, NULL);
    vkDestroyPipelineLayout(device, iter.second->pipelineLayout, NULL);
    vkDestroyDescriptorSetLayout(device, iter.second->descriptorSetLayout, NULL);
  }
  vkDestroyDevice(device, NULL);
}

VulkanQueue* VulkanDevice::getNextQueue() {
  std::lock_guard<std::mutex> lock(mutex);
  VulkanQueue* queue = queues[nextQueueIdx].get();
  nextQueueIdx = (nextQueueIdx + 1) % queues.size();
  return queue;
}

const VulkanPipeline* VulkanDevice::getPipeline(const VulkanShader& shader, const vector<uint32_t>& specialization, uint32_t subgroupSize) {
  string key = string(shader.name) + " sg" + Global::uint32ToString(subgroupSize);
  for(uint32_t value: specialization)
    key += " " + Global::uint32ToString(value);

  std::lock_guard<std::mutex> lock(mutex);
  auto iter = pipelines.find(key);
  if(iter != pipelines.end())
    return iter->second.get();

  std::unique_ptr<VulkanPipeline> pipeline = std::make_unique<VulkanPipeline>();
  pipeline->numBindings = shader.numBindings;

  vector<VkDescriptorSetLayoutBinding> bindings(shader.numBindings);
  for(int i = 0; i < shader.numBindings; i++) {
    bindings[i] = {};
    bindings[i].binding = (uint32_t)i;
    bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo setLayoutInfo = {};
  setLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  setLayoutInfo.bindingCount = (uint32_t)bindings.size();
  setLayoutInfo.pBindings = bindings.data();
  CHECK_VK(vkCreateDescriptorSetLayout(device, &setLayoutInfo, NULL, &pipeline->descriptorSetLayout));

  VkPushConstantRange pushConstantRange = {};
  pushConstantRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  pushConstantRange.size = 2 * sizeof(uint32_t);
  VkPipelineLayoutCreateInfo layoutInfo = {};
  layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  layoutInfo.setLayoutCount = 1;
  layoutInfo.pSetLayouts = &pipeline->descriptorSetLayout;
  layoutInfo.pushConstantRangeCount = 1;
  layoutInfo.pPushConstantRanges = &pushConstantRange;
  CHECK_VK(vkCreatePipelineLayout(device, &layoutInfo, NULL, &pipeline->pipelineLayout));

  VkShaderModuleCreateInfo moduleInfo = {};
  moduleInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  moduleInfo.codeSize = shader.codeBytes;
  moduleInfo.pCode = shader.code;
  VkShaderModule module;
  CHECK_VK(vkCreateShaderModule(device, &moduleInfo, NULL, &module));

  vector<VkSpecializationMapEntry> entries(specialization.size());
  for(size_t i = 0; i < specialization.size(); i++) {
    entries[i].constantID = (uint32_t)i;
    entries[i].offset = (uint32_t)(i * sizeof(uint32_t));
    entries[i].size = sizeof(uint32_t);
  }
  VkSpecializationInfo specializationInfo = {};
  specializationInfo.mapEntryCount = (uint32_t)entries.size();
  specializationInfo.pMapEntries = entries.data();
  specializationInfo.dataSize = specialization.size() * sizeof(uint32_t);
  specializationInfo.pData = specialization.data();

  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroupSizeInfo = {};
  subgroupSizeInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
  subgroupSizeInfo.requiredSubgroupSize = subgroupSize;

  VkComputePipelineCreateInfo pipelineInfo = {};
  pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipelineInfo.layout = pipeline->pipelineLayout;
  pipelineInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pipelineInfo.stage.module = module;
  pipelineInfo.stage.pName = "main";
  pipelineInfo.stage.pSpecializationInfo = &specializationInfo;
  if(subgroupSize != 0) {
    pipelineInfo.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    if(info.canRequireSubgroupSize)
      pipelineInfo.stage.pNext = &subgroupSizeInfo;
  }
  VkResult result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, NULL, &pipeline->pipeline);
  vkDestroyShaderModule(device, module, NULL);
  CHECK_VK(result);

  const VulkanPipeline* ret = pipeline.get();
  pipelines[key] = std::move(pipeline);
  return ret;
}

uint32_t VulkanDevice::findMemoryType(uint32_t allowedTypeBits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) const {
  for(VkMemoryPropertyFlags flags: {required | preferred, required}) {
    for(uint32_t i = 0; i < memoryProperties.memoryTypeCount; i++) {
      if((allowedTypeBits & ((uint32_t)1 << i)) != 0 && (memoryProperties.memoryTypes[i].propertyFlags & flags) == flags)
        return i;
    }
  }
  throw StringError("Vulkan backend: no suitable type of memory found");
}

static VkCommandPool createCommandPool(const VulkanDevice* device) {
  VkCommandPoolCreateInfo poolInfo = {};
  poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  poolInfo.queueFamilyIndex = device->info.queueFamilyIdx;
  VkCommandPool commandPool;
  CHECK_VK(vkCreateCommandPool(device->device, &poolInfo, NULL, &commandPool));
  return commandPool;
}

static VkCommandBuffer beginCommandBuffer(const VulkanDevice* device, VkCommandPool commandPool) {
  VkCommandBufferAllocateInfo allocateInfo = {};
  allocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  allocateInfo.commandPool = commandPool;
  allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  allocateInfo.commandBufferCount = 1;
  VkCommandBuffer commandBuffer;
  CHECK_VK(vkAllocateCommandBuffers(device->device, &allocateInfo, &commandBuffer));
  VkCommandBufferBeginInfo beginInfo = {};
  beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  CHECK_VK(vkBeginCommandBuffer(commandBuffer, &beginInfo));
  return commandBuffer;
}

static void submitAndWait(const VulkanDevice* device, VulkanQueue* queue, VkCommandBuffer commandBuffer, VkFence fence) {
  VkSubmitInfo submitInfo = {};
  submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submitInfo.commandBufferCount = 1;
  submitInfo.pCommandBuffers = &commandBuffer;
  {
    std::lock_guard<std::mutex> lock(queue->mutex);
    CHECK_VK(vkQueueSubmit(queue->queue, 1, &submitInfo, fence));
  }
  CHECK_VK(vkWaitForFences(device->device, 1, &fence, VK_TRUE, UINT64_MAX));
  CHECK_VK(vkResetFences(device->device, 1, &fence));
}

static VkFence createFence(const VulkanDevice* device) {
  VkFenceCreateInfo fenceInfo = {};
  fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  VkFence fence;
  CHECK_VK(vkCreateFence(device->device, &fenceInfo, NULL, &fence));
  return fence;
}

static void recordBarrier(
  VkCommandBuffer commandBuffer,
  VkPipelineStageFlags srcStage, VkAccessFlags srcAccess, VkPipelineStageFlags dstStage, VkAccessFlags dstAccess
) {
  VkMemoryBarrier barrier = {};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = srcAccess;
  barrier.dstAccessMask = dstAccess;
  vkCmdPipelineBarrier(commandBuffer, srcStage, dstStage, 0, 1, &barrier, 0, NULL, 0, NULL);
}

static void recordCopy(VkCommandBuffer commandBuffer, const VulkanBuffer* src, const VulkanBuffer* dst, size_t numBytes) {
  testAssert(numBytes <= src->numBytes && numBytes <= dst->numBytes);
  VkBufferCopy region = {};
  region.size = numBytes;
  vkCmdCopyBuffer(commandBuffer, src->buffer, dst->buffer, 1, &region);
}

void VulkanDevice::copy(const VulkanBuffer* src, const VulkanBuffer* dst, size_t numBytes) {
  VkCommandPool commandPool = createCommandPool(this);
  VkFence fence = createFence(this);
  VkCommandBuffer commandBuffer = beginCommandBuffer(this, commandPool);
  recordCopy(commandBuffer, src, dst, numBytes);
  recordBarrier(
    commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT
  );
  CHECK_VK(vkEndCommandBuffer(commandBuffer));
  submitAndWait(this, queues[0].get(), commandBuffer, fence);
  vkDestroyFence(device, fence, NULL);
  vkDestroyCommandPool(device, commandPool, NULL);
}

// VulkanArena ---------------------------------------------------------------------------------------------------------

VulkanArena::VulkanArena(VulkanDevice* d, bool h)
  : device(d),
    hostVisible(h),
    staging(NULL)
{}

VulkanArena::~VulkanArena() {
  for(auto& buffer: buffers)
    vkDestroyBuffer(device->device, buffer->buffer, NULL);
  for(Block& block: blocks)
    vkFreeMemory(device->device, block.memory, NULL);
}

VulkanBuffer* VulkanArena::allocate(size_t numBytes) {
  std::unique_ptr<VulkanBuffer> buffer = std::make_unique<VulkanBuffer>();
  buffer->numBytes = numBytes;
  buffer->mapped = NULL;

  VkBufferCreateInfo bufferInfo = {};
  bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.size = std::max(numBytes, (size_t)16);
  bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  CHECK_VK(vkCreateBuffer(device->device, &bufferInfo, NULL, &buffer->buffer));
  VkMemoryRequirements requirements;
  vkGetBufferMemoryRequirements(device->device, buffer->buffer, &requirements);

  const uint32_t memoryTypeIdx = hostVisible ?
    device->findMemoryType(
      requirements.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT
    ) :
    device->findMemoryType(requirements.memoryTypeBits, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

  // Drivers only guarantee a limited number of allocations, so put many buffers into one.
  auto getOffset = [&requirements](const Block& block) {
    return (block.usedBytes + requirements.alignment - 1) / requirements.alignment * requirements.alignment;
  };
  if(blocks.empty() || blocks.back().memoryTypeIdx != memoryTypeIdx || getOffset(blocks.back()) + requirements.size > blocks.back().numBytes) {
    constexpr size_t MIN_BLOCK_BYTES = (size_t)1 << 25;
    Block block = {};
    block.memoryTypeIdx = memoryTypeIdx;
    block.numBytes = hostVisible ? (size_t)requirements.size : std::max((size_t)requirements.size, MIN_BLOCK_BYTES);
    VkMemoryAllocateInfo allocateInfo = {};
    allocateInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocateInfo.allocationSize = block.numBytes;
    allocateInfo.memoryTypeIndex = memoryTypeIdx;
    CHECK_VK(vkAllocateMemory(device->device, &allocateInfo, NULL, &block.memory));
    if(hostVisible)
      CHECK_VK(vkMapMemory(device->device, block.memory, 0, VK_WHOLE_SIZE, 0, &block.mapped));
    blocks.push_back(block);
  }
  Block& block = blocks.back();
  const size_t offset = getOffset(block);
  block.usedBytes = offset + requirements.size;
  CHECK_VK(vkBindBufferMemory(device->device, buffer->buffer, block.memory, offset));
  if(hostVisible)
    buffer->mapped = (char*)block.mapped + offset;

  buffers.push_back(std::move(buffer));
  return buffers.back().get();
}

VulkanBuffer* VulkanArena::allocateFilled(const void* data, size_t numBytes) {
  VulkanBuffer* buffer = allocate(numBytes);
  if(stagingArena == nullptr || staging->numBytes < numBytes) {
    stagingArena = std::make_unique<VulkanArena>(device, true);
    staging = stagingArena->allocate(numBytes);
  }
  memcpy(staging->mapped, data, numBytes);
  device->copy(staging, buffer, numBytes);
  return buffer;
}

// VulkanProgram -------------------------------------------------------------------------------------------------------

VulkanProgram::VulkanProgram(VulkanDevice* d, int xy)
  : device(d),
    xyLen(xy),
    finalized(false),
    descriptorPool(VK_NULL_HANDLE),
    commandPool(createCommandPool(d)),
    fence(createFence(d)),
    queryPool(VK_NULL_HANDLE),
    profileCount(0)
{}

VulkanProgram::~VulkanProgram() {
  if(profileCount > 0)
    printProfile();
  vkDestroyQueryPool(device->device, queryPool, NULL);
  vkDestroyFence(device->device, fence, NULL);
  vkDestroyCommandPool(device->device, commandPool, NULL);
  vkDestroyDescriptorPool(device->device, descriptorPool, NULL);
}

uint32_t VulkanProgram::Extent::getNumGroups(int batchSize) const {
  const size_t total = numInvocations * (perBoard ? batchSize : 1);
  return (uint32_t)((total + invocationsPerGroup - 1) / invocationsPerGroup);
}

void VulkanProgram::addUpload(const VulkanBuffer* hostBuffer, const VulkanBuffer* buffer, size_t bytesPerBoard) {
  uploads.push_back({hostBuffer, buffer, bytesPerBoard});
}

void VulkanProgram::addDownload(const VulkanBuffer* buffer, const VulkanBuffer* hostBuffer, size_t bytesPerBoard) {
  downloads.push_back({buffer, hostBuffer, bytesPerBoard});
}

void VulkanProgram::addDispatch(
  const string& name,
  const VulkanPipeline* pipeline,
  const vector<const VulkanBuffer*>& bindings,
  const vector<const VulkanBuffer*>& written,
  const Extents& extents
) {
  testAssert(!finalized);
  testAssert((int)bindings.size() == pipeline->numBindings);
  Dispatch dispatch = {name, pipeline, bindings, written, extents, 0, VK_NULL_HANDLE};

  auto contains = [](const vector<const VulkanBuffer*>& buffers, const VulkanBuffer* buffer) {
    return std::find(buffers.begin(), buffers.end(), buffer) != buffers.end();
  };
  for(const Dispatch& other: dispatches) {
    bool conflict = isProfiling();
    for(const VulkanBuffer* buffer: written)
      conflict = conflict || contains(other.bindings, buffer);
    for(const VulkanBuffer* buffer: other.written)
      conflict = conflict || contains(bindings, buffer);
    if(conflict)
      dispatch.level = std::max(dispatch.level, other.level + 1);
  }
  dispatches.push_back(std::move(dispatch));
}

void VulkanProgram::finalize() {
  testAssert(!finalized);
  finalized = true;

  // Dispatches with conflicts always are on different levels in the right order, so this is fine.
  std::stable_sort(dispatches.begin(), dispatches.end(), [](const Dispatch& a, const Dispatch& b) { return a.level < b.level; });

  if(dispatches.empty())
    return;

  VkDescriptorPoolSize poolSize = {};
  poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  for(const Dispatch& dispatch: dispatches)
    poolSize.descriptorCount += (uint32_t)dispatch.bindings.size();
  VkDescriptorPoolCreateInfo poolInfo = {};
  poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  poolInfo.maxSets = (uint32_t)dispatches.size();
  poolInfo.poolSizeCount = 1;
  poolInfo.pPoolSizes = &poolSize;
  CHECK_VK(vkCreateDescriptorPool(device->device, &poolInfo, NULL, &descriptorPool));

  for(Dispatch& dispatch: dispatches) {
    VkDescriptorSetAllocateInfo allocateInfo = {};
    allocateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocateInfo.descriptorPool = descriptorPool;
    allocateInfo.descriptorSetCount = 1;
    allocateInfo.pSetLayouts = &dispatch.pipeline->descriptorSetLayout;
    CHECK_VK(vkAllocateDescriptorSets(device->device, &allocateInfo, &dispatch.descriptorSet));

    vector<VkDescriptorBufferInfo> bufferInfos(dispatch.bindings.size());
    vector<VkWriteDescriptorSet> writes(dispatch.bindings.size());
    for(size_t i = 0; i < dispatch.bindings.size(); i++) {
      bufferInfos[i] = {};
      bufferInfos[i].buffer = dispatch.bindings[i]->buffer;
      bufferInfos[i].range = VK_WHOLE_SIZE;
      writes[i] = {};
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = dispatch.descriptorSet;
      writes[i].dstBinding = (uint32_t)i;
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &bufferInfos[i];
    }
    vkUpdateDescriptorSets(device->device, (uint32_t)writes.size(), writes.data(), 0, NULL);
  }

  if(isProfiling()) {
    VkQueryPoolCreateInfo queryPoolInfo = {};
    queryPoolInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    queryPoolInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    queryPoolInfo.queryCount = (uint32_t)dispatches.size() + 1;
    CHECK_VK(vkCreateQueryPool(device->device, &queryPoolInfo, NULL, &queryPool));
    profileTimes.resize(dispatches.size(), 0.0);
  }
}

VkCommandBuffer VulkanProgram::recordCommandBuffer(int batchSize) {
  VkCommandBuffer commandBuffer = beginCommandBuffer(device, commandPool);
  if(queryPool != VK_NULL_HANDLE)
    vkCmdResetQueryPool(commandBuffer, queryPool, 0, (uint32_t)dispatches.size() + 1);

  for(const Copy& upload: uploads)
    recordCopy(commandBuffer, upload.src, upload.dst, upload.bytesPerBoard * batchSize);
  recordBarrier(
    commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
  );
  if(queryPool != VK_NULL_HANDLE)
    vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, 0);

  const uint32_t pushConstants[2] = {(uint32_t)batchSize, (uint32_t)(batchSize * xyLen)};
  for(size_t i = 0; i < dispatches.size(); i++) {
    const Dispatch& dispatch = dispatches[i];
    if(i > 0 && dispatch.level != dispatches[i-1].level) {
      recordBarrier(
        commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
      );
    }
    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, dispatch.pipeline->pipeline);
    vkCmdBindDescriptorSets(
      commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, dispatch.pipeline->pipelineLayout, 0, 1, &dispatch.descriptorSet, 0, NULL
    );
    vkCmdPushConstants(
      commandBuffer, dispatch.pipeline->pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pushConstants), pushConstants
    );
    uint32_t groupCounts[3];
    for(int d = 0; d < 3; d++) {
      groupCounts[d] = dispatch.extents[d].getNumGroups(batchSize);
      if(groupCounts[d] > device->info.properties.limits.maxComputeWorkGroupCount[d])
        throw StringError("Vulkan backend: batch size " + Global::intToString(batchSize) + " is too large for this neural net on this device");
    }
    vkCmdDispatch(commandBuffer, groupCounts[0], groupCounts[1], groupCounts[2]);
    if(queryPool != VK_NULL_HANDLE)
      vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, (uint32_t)i + 1);
  }

  recordBarrier(
    commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT
  );
  for(const Copy& download: downloads)
    recordCopy(commandBuffer, download.src, download.dst, download.bytesPerBoard * batchSize);
  recordBarrier(
    commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT
  );
  CHECK_VK(vkEndCommandBuffer(commandBuffer));
  return commandBuffer;
}

void VulkanProgram::run(VulkanQueue* queue, int batchSize) {
  if(!finalized)
    finalize();
  if((int)commandBufferByBatchSize.size() <= batchSize)
    commandBufferByBatchSize.resize(batchSize + 1, VK_NULL_HANDLE);
  if(commandBufferByBatchSize[batchSize] == VK_NULL_HANDLE)
    commandBufferByBatchSize[batchSize] = recordCommandBuffer(batchSize);
  submitAndWait(device, queue, commandBufferByBatchSize[batchSize], fence);
  if(queryPool != VK_NULL_HANDLE)
    recordProfile();
}

void VulkanProgram::recordProfile() {
  vector<uint64_t> timestamps(dispatches.size() + 1);
  CHECK_VK(vkGetQueryPoolResults(
    device->device, queryPool, 0, (uint32_t)timestamps.size(), timestamps.size() * sizeof(uint64_t), timestamps.data(), sizeof(uint64_t),
    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT
  ));
  for(size_t i = 0; i < dispatches.size(); i++)
    profileTimes[i] += (double)(timestamps[i+1] - timestamps[i]) * device->info.properties.limits.timestampPeriod * 1e-3;
  profileCount += 1;
}

void VulkanProgram::printProfile() const {
  struct Entry {
    int count = 0;
    double time = 0.0;
  };
  std::map<string, Entry> entries;
  double total = 0.0;
  for(size_t i = 0; i < dispatches.size(); i++) {
    Entry& entry = entries[dispatches[i].name];
    entry.count += 1;
    entry.time += profileTimes[i] / profileCount;
    total += profileTimes[i] / profileCount;
  }
  vector<std::pair<string, Entry>> sorted(entries.begin(), entries.end());
  std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.second.time > b.second.time; });
  cerr << Global::strprintf("Vulkan profile, average over %d runs, %.1f us per run:", profileCount, total) << endl;
  for(const auto& iter: sorted) {
    cerr << Global::strprintf(
      "%9.1f us %5.1f%%  %4d x %8.2f us  %s",
      iter.second.time, 100.0 * iter.second.time / total, iter.second.count, iter.second.time / iter.second.count, iter.first.c_str()
    ) << endl;
  }
}

#endif  // USE_VULKAN_BACKEND
