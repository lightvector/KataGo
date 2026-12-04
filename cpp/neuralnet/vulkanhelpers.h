#ifndef NEURALNET_VULKANHELPERS_H_
#define NEURALNET_VULKANHELPERS_H_

#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include "../core/global.h"
#include "../core/logger.h"

#define CHECK_VK(x) { VulkanHelpers::checkErrors((x),__FILE__,#x,__LINE__); }

namespace VulkanHelpers {
  void checkErrors(VkResult result, const char* file, const char* func, int line);
}

// What we need to know about a physical device
struct VulkanDeviceInfo {
  // Index in the order in which the Vulkan loader lists the devices
  int gpuIdx;
  VkPhysicalDevice physicalDevice;
  VkPhysicalDeviceProperties properties;
  std::string name;
  std::string driverDesc;
  int defaultDesirability;

  // Reason for which the backend can't run on this device, empty if it can
  std::string unusableReason;

  uint32_t queueFamilyIdx;
  uint32_t numQueues;

  // FP16 storage and arithmetic
  bool supportsFP16;

  // VK_KHR_cooperative_matrix with FP16 matrices of dimensions coopM x coopK times coopK x coopN, in subgroups of coopSubgroupSize
  bool supportsCoopMat;
  uint32_t coopM;
  uint32_t coopN;
  uint32_t coopK;
  uint32_t coopSubgroupSize;
  // Whether pipelines can ask for a specific subgroup size. If not then all of them run with the same size anyways.
  bool canRequireSubgroupSize;

  // VK_NV_cooperative_matrix2 with everything that attention_coop.comp needs
  bool supportsCoopMat2;
};

// The Vulkan instance and the devices that it has
struct VulkanInstance {
  VkInstance instance;
  std::vector<VulkanDeviceInfo> deviceInfos;

  VulkanInstance();
  ~VulkanInstance();
  VulkanInstance(const VulkanInstance&) = delete;
  VulkanInstance& operator=(const VulkanInstance&) = delete;

  // Looks up a user-provided index, where -1 is the default device. Throws if there is no such device or it can't be used.
  const VulkanDeviceInfo& getDeviceInfo(int gpuIdx) const;
};

// A compiled shader, as embedded into the executable
struct VulkanShader {
  const char* name;
  const uint32_t* code;
  size_t codeBytes;
  int numBindings;
};

struct VulkanPipeline {
  VkPipeline pipeline;
  VkPipelineLayout pipelineLayout;
  VkDescriptorSetLayout descriptorSetLayout;
  int numBindings;
};

struct VulkanBuffer {
  VkBuffer buffer;
  size_t numBytes;
  // NULL unless allocated as host visible
  void* mapped;
};

struct VulkanQueue {
  VkQueue queue;
  std::mutex mutex;
};

// A logical device, shared by all the threads that use the same gpu.
struct VulkanDevice {
  const VulkanDeviceInfo info;
  VkDevice device;

  VulkanDevice(const VulkanDeviceInfo& info);
  ~VulkanDevice();
  VulkanDevice(const VulkanDevice&) = delete;
  VulkanDevice& operator=(const VulkanDevice&) = delete;

  // Thread-safe. Hands out the queues of the device in turn, so that threads can submit independently if there are enough.
  VulkanQueue* getNextQueue();

  // Thread-safe. The specialization constants get the ids 0, 1, 2, ..
  // If subgroupSize is nonzero, the shader will run with full subgroups of that size.
  const VulkanPipeline* getPipeline(const VulkanShader& shader, const std::vector<uint32_t>& specialization, uint32_t subgroupSize);

  // Thread-safe. Blocks until done.
  void copy(const VulkanBuffer* src, const VulkanBuffer* dst, size_t numBytes);

  uint32_t findMemoryType(uint32_t allowedTypeBits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) const;

private:
  VkPhysicalDeviceMemoryProperties memoryProperties;
  std::vector<std::unique_ptr<VulkanQueue>> queues;
  size_t nextQueueIdx;
  std::map<std::string, std::unique_ptr<VulkanPipeline>> pipelines;
  std::mutex mutex;
};

// Allocates buffers that all get freed at once
struct VulkanArena {
  VulkanDevice* const device;

  VulkanArena(VulkanDevice* device, bool hostVisible);
  ~VulkanArena();
  VulkanArena(const VulkanArena&) = delete;
  VulkanArena& operator=(const VulkanArena&) = delete;

  VulkanBuffer* allocate(size_t numBytes);
  // Allocate a buffer and fill it. Blocks until done. Only for arenas that are not host visible.
  VulkanBuffer* allocateFilled(const void* data, size_t numBytes);

private:
  const bool hostVisible;
  struct Block {
    VkDeviceMemory memory;
    uint32_t memoryTypeIdx;
    size_t numBytes;
    size_t usedBytes;
    void* mapped;
  };
  std::vector<Block> blocks;
  std::vector<std::unique_ptr<VulkanBuffer>> buffers;
  std::unique_ptr<VulkanArena> stagingArena;
  VulkanBuffer* staging;
};

// A fixed sequence of shader dispatches, including uploading the inputs before and downloading the outputs after.
struct VulkanProgram {
  // How many invocations a dispatch needs along one dimension
  struct Extent {
    size_t numInvocations;
    size_t invocationsPerGroup;
    // Whether numInvocations gets multiplied with the batch size
    bool perBoard;
    uint32_t getNumGroups(int batchSize) const;
  };
  typedef std::array<Extent,3> Extents;

  VulkanProgram(VulkanDevice* device, int xyLen);
  ~VulkanProgram();
  VulkanProgram(const VulkanProgram&) = delete;
  VulkanProgram& operator=(const VulkanProgram&) = delete;

  void addUpload(const VulkanBuffer* hostBuffer, const VulkanBuffer* buffer, size_t bytesPerBoard);
  void addDownload(const VulkanBuffer* buffer, const VulkanBuffer* hostBuffer, size_t bytesPerBoard);

  // The written buffers are the subset of the bindings that the shader writes to.
  // Dispatches run in order, or concurrently if no buffer that one of them writes is used by the other.
  void addDispatch(
    const std::string& name,
    const VulkanPipeline* pipeline,
    const std::vector<const VulkanBuffer*>& bindings,
    const std::vector<const VulkanBuffer*>& written,
    const Extents& extents
  );

  // Run everything for this batch size and block until done.
  void run(VulkanQueue* queue, int batchSize);

private:
  struct Copy {
    const VulkanBuffer* src;
    const VulkanBuffer* dst;
    size_t bytesPerBoard;
  };
  struct Dispatch {
    std::string name;
    const VulkanPipeline* pipeline;
    std::vector<const VulkanBuffer*> bindings;
    std::vector<const VulkanBuffer*> written;
    Extents extents;
    // Everything on the same level can run concurrently, and needs to wait for the previous levels
    int level;
    VkDescriptorSet descriptorSet;
  };

  VulkanDevice* const device;
  const int xyLen;
  bool finalized;
  std::vector<Copy> uploads;
  std::vector<Copy> downloads;
  std::vector<Dispatch> dispatches;

  VkDescriptorPool descriptorPool;
  VkCommandPool commandPool;
  VkFence fence;
  std::vector<VkCommandBuffer> commandBufferByBatchSize;

  // Only if profiling
  VkQueryPool queryPool;
  std::vector<double> profileTimes;
  int profileCount;

  void finalize();
  VkCommandBuffer recordCommandBuffer(int batchSize);
  void recordProfile();
  void printProfile() const;
};

#endif  // NEURALNET_VULKANHELPERS_H_
