import Foundation
import CoreML
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

/// A class that handles output to standard error.
class StandardError: TextOutputStream {
    func write(_ string: String) {
        try? FileHandle.standardError.write(contentsOf: Data(string.utf8))
    }
}

/// Print to standard error
func printError(_ item: Any) {
    var instance = StandardError()
    print(item, to: &instance)
}

// NOTE: Model caching and conversion are now handled in C++ using the native katagocoreml library.
// The Python-based CoreMLConverter and ModelCacheManager have been removed to eliminate Python dependency.

/// Context storing board dimensions and settings
public class MetalComputeContext {
    public let nnXLen: Int32
    public let nnYLen: Int32
    public let useFP16: Bool

    /// Compiled CoreML bundle shared across ANE server threads created from this context, keyed by
    /// `(modelPath, requireExactNNLen)`. Access is serialized by `computeHandleMutex` on the C++ side.
    var sharedCompiledCoreMLBundle: SharedCompiledCoreMLBundle?
    var sharedCompiledCoreMLModelPath: String?
    var sharedCompiledCoreMLRequireExactNNLen: Bool?

    init(nnXLen: Int32, nnYLen: Int32, useFP16: Bool) {
        self.nnXLen = nnXLen
        self.nnYLen = nnYLen
        self.useFP16 = useFP16
    }

    deinit {
        sharedCompiledCoreMLBundle = nil
    }
}

/// Owns a compiled `.mlmodelc` directory on disk and deletes it once all `MLModel` instances loaded
/// from it (and the `MetalComputeContext` caching it) have been released.
final class SharedCompiledCoreMLBundle {
    let url: URL

    init(url: URL) {
        self.url = url
    }

    deinit {
        try? FileManager.default.removeItem(at: url)
    }
}

/// Create a Metal compute context
public func createMetalComputeContext(
    nnXLen: Int32,
    nnYLen: Int32,
    useFP16: Bool
) -> MetalComputeContext {
    return MetalComputeContext(nnXLen: nnXLen, nnYLen: nnYLen, useFP16: useFP16)
}

/// Check whether this context already holds a compiled CoreML bundle for `(modelPath, requireExactNNLen)`.
public func hasSharedCoreMLBundle(
    context: MetalComputeContext,
    modelPath: String,
    requireExactNNLen: Bool
) -> Bool {
    guard let bundle = context.sharedCompiledCoreMLBundle,
          context.sharedCompiledCoreMLModelPath == modelPath,
          context.sharedCompiledCoreMLRequireExactNNLen == requireExactNNLen else {
        return false
    }
    return FileManager.default.fileExists(atPath: bundle.url.path)
}

/// Handle that wraps the loaded MLModel for inference
public class CoreMLComputeHandle {
    // Optional only so that deinit releases MLModel before compiledBundle's deinit deletes the .mlmodelc.
    private var model: MLModel?
    /// Reference-counted owner of the compiled .mlmodelc that the model was loaded from. MLModel may
    /// read it lazily while alive, so the bundle is deleted only after the last handle and context release it.
    private var compiledBundle: SharedCompiledCoreMLBundle?
    let nnXLen: Int32
    let nnYLen: Int32
    let optimizeIdentityMask: Bool
    let numInputChannels: Int
    let numInputGlobalChannels: Int
    let numInputMetaChannels: Int
    let numPolicyChannels: Int
    let numValueChannels: Int
    let numScoreValueChannels: Int
    let numOwnershipChannels: Int

    /// Model input/output names matching KataGoCoremltools output
    struct IONames {
        static let spatialInput = "spatial_input"
        static let globalInput = "global_input"
        static let inputMask = "input_mask"
        static let metaInput = "meta_input"

        static let policyOutput = "policy_p2_conv"
        static let policyPassOutput = "policy_pass"
        static let valueOutput = "value_v3_bias"
        static let ownershipOutput = "value_ownership_conv"
        static let scoreValueOutput = "value_sv3_bias"
    }

    init(model: MLModel, compiledBundle: SharedCompiledCoreMLBundle, nnXLen: Int32, nnYLen: Int32,
         optimizeIdentityMask: Bool,
         numInputChannels: Int,
         numInputGlobalChannels: Int,
         numInputMetaChannels: Int,
         numPolicyChannels: Int,
         numValueChannels: Int,
         numScoreValueChannels: Int,
         numOwnershipChannels: Int) {
        self.model = model
        self.compiledBundle = compiledBundle
        self.nnXLen = nnXLen
        self.nnYLen = nnYLen
        self.optimizeIdentityMask = optimizeIdentityMask
        self.numInputChannels = numInputChannels
        self.numInputGlobalChannels = numInputGlobalChannels
        self.numInputMetaChannels = numInputMetaChannels
        self.numPolicyChannels = numPolicyChannels
        self.numValueChannels = numValueChannels
        self.numScoreValueChannels = numScoreValueChannels
        self.numOwnershipChannels = numOwnershipChannels
    }

    deinit {
        model = nil
        compiledBundle = nil
    }

    /// Run inference on a batch of inputs
    public func apply(
        spatialInput: UnsafeMutablePointer<Float32>,
        globalInput: UnsafeMutablePointer<Float32>,
        metaInput: UnsafeMutablePointer<Float32>,
        maskInput: UnsafeMutablePointer<Float32>,
        policy: UnsafeMutablePointer<Float32>,
        policyPass: UnsafeMutablePointer<Float32>,
        value: UnsafeMutablePointer<Float32>,
        scoreValue: UnsafeMutablePointer<Float32>,
        ownership: UnsafeMutablePointer<Float32>,
        batchSize: Int
    ) {
        // Process batch elements in parallel using Grand Central Dispatch
        // Each inference is independent, reading/writing to different buffer offsets
        DispatchQueue.concurrentPerform(iterations: batchSize) { b in
            autoreleasepool {
                do {
                    try runSingleInference(
                        batchIndex: b,
                        spatialInput: spatialInput,
                        globalInput: globalInput,
                        metaInput: metaInput,
                        maskInput: maskInput,
                        policy: policy,
                        policyPass: policyPass,
                        value: value,
                        scoreValue: scoreValue,
                        ownership: ownership
                    )
                } catch {
                    fatalError("Metal backend: CoreML inference error: \(error)")
                }
            }
        }
    }

    private func runSingleInference(
        batchIndex: Int,
        spatialInput: UnsafeMutablePointer<Float32>,
        globalInput: UnsafeMutablePointer<Float32>,
        metaInput: UnsafeMutablePointer<Float32>,
        maskInput: UnsafeMutablePointer<Float32>,
        policy: UnsafeMutablePointer<Float32>,
        policyPass: UnsafeMutablePointer<Float32>,
        value: UnsafeMutablePointer<Float32>,
        scoreValue: UnsafeMutablePointer<Float32>,
        ownership: UnsafeMutablePointer<Float32>
    ) throws {
        let spatialSize = Int(nnXLen) * Int(nnYLen) * numInputChannels
        let spatialOffset = batchIndex * spatialSize

        // Create MLMultiArray for spatial input (1, C, H, W)
        let spatialArray = try MLMultiArray(
            shape: [1, NSNumber(value: numInputChannels),
                   NSNumber(value: nnYLen), NSNumber(value: nnXLen)],
            dataType: .float32)

        // Copy spatial data using fast memcpy
        let spatialPtr = spatialArray.dataPointer.assumingMemoryBound(to: Float32.self)
        memcpy(spatialPtr, spatialInput.advanced(by: spatialOffset), spatialSize * MemoryLayout<Float32>.size)

        // Create global input array (1, C) - rank 2 as expected by converter
        let globalArray = try MLMultiArray(
            shape: [1, NSNumber(value: numInputGlobalChannels)],
            dataType: .float32)
        let globalPtr = globalArray.dataPointer.assumingMemoryBound(to: Float32.self)
        let globalOffset = batchIndex * numInputGlobalChannels
        memcpy(globalPtr, globalInput.advanced(by: globalOffset), numInputGlobalChannels * MemoryLayout<Float32>.size)

        // Build feature provider dictionary
        var inputDict: [String: MLFeatureValue] = [
            IONames.spatialInput: MLFeatureValue(multiArray: spatialArray),
            IONames.globalInput: MLFeatureValue(multiArray: globalArray)
        ]

        // Add mask input (always required, even with optimize_identity_mask=True)
        // When optimize_identity_mask=True, the mask is still required as input but
        // internal mask operations are optimized away for ~6.5% speedup
        let maskArray = try MLMultiArray(
            shape: [1, 1, NSNumber(value: nnYLen), NSNumber(value: nnXLen)],
            dataType: .float32)
        let maskPtr = maskArray.dataPointer.assumingMemoryBound(to: Float32.self)
        let maskSize = Int(nnXLen) * Int(nnYLen)
        let maskOffset = batchIndex * maskSize
        memcpy(maskPtr, maskInput.advanced(by: maskOffset), maskSize * MemoryLayout<Float32>.size)
        inputDict[IONames.inputMask] = MLFeatureValue(multiArray: maskArray)

        // Add meta input if model has it
        if numInputMetaChannels > 0 {
            let metaArray = try MLMultiArray(
                shape: [1, NSNumber(value: numInputMetaChannels)],
                dataType: .float32)
            let metaPtr = metaArray.dataPointer.assumingMemoryBound(to: Float32.self)
            let metaOffset = batchIndex * numInputMetaChannels
            memcpy(metaPtr, metaInput.advanced(by: metaOffset), numInputMetaChannels * MemoryLayout<Float32>.size)
            inputDict[IONames.metaInput] = MLFeatureValue(multiArray: metaArray)
        }

        // Run prediction
        let featureProvider = try MLDictionaryFeatureProvider(dictionary: inputDict)
        let prediction = try model!.prediction(from: featureProvider)

        // Extract outputs and copy to output buffers
        extractOutputs(
            prediction: prediction,
            batchIndex: batchIndex,
            policy: policy,
            policyPass: policyPass,
            value: value,
            scoreValue: scoreValue,
            ownership: ownership
        )
    }

    /// Copy MLMultiArray data to destination buffer, respecting strides.
    /// Core ML may return non-contiguous arrays, especially for spatial outputs after GPU computation.
    private func copyMultiArray(
        _ array: MLMultiArray,
        to dest: UnsafeMutablePointer<Float32>,
        destOffset: Int
    ) {
        let shape = array.shape.map { $0.intValue }
        let strides = array.strides.map { $0.intValue }
        let ptr = array.dataPointer.assumingMemoryBound(to: Float32.self)
        let totalElements = shape.reduce(1, *)

        // Check if contiguous (strides match expected for row-major C-order)
        var isContiguous = true
        var expectedStride = 1
        for i in (0..<shape.count).reversed() {
            if strides[i] != expectedStride {
                isContiguous = false
                break
            }
            expectedStride *= shape[i]
        }

        if isContiguous {
            // Fast path: direct memcpy
            memcpy(dest.advanced(by: destOffset), ptr, totalElements * MemoryLayout<Float32>.size)
        } else {
            // Slow path: copy with strides (handles non-contiguous layouts)
            copyWithStrides(
                from: ptr,
                to: dest,
                destOffset: destOffset,
                shape: shape,
                strides: strides,
                dim: 0,
                srcOffset: 0,
                destIdx: 0
            )
        }
    }

    /// Recursively copy array elements respecting strides (NCHW order)
    @discardableResult
    private func copyWithStrides(
        from src: UnsafePointer<Float32>,
        to dest: UnsafeMutablePointer<Float32>,
        destOffset: Int,
        shape: [Int],
        strides: [Int],
        dim: Int,
        srcOffset: Int,
        destIdx: Int
    ) -> Int {
        var currentDestIdx = destIdx

        if dim == shape.count - 1 {
            // Innermost dimension: copy elements
            for i in 0..<shape[dim] {
                dest[destOffset + currentDestIdx] = src[srcOffset + i * strides[dim]]
                currentDestIdx += 1
            }
        } else {
            // Recurse into next dimension
            for i in 0..<shape[dim] {
                currentDestIdx = copyWithStrides(
                    from: src,
                    to: dest,
                    destOffset: destOffset,
                    shape: shape,
                    strides: strides,
                    dim: dim + 1,
                    srcOffset: srcOffset + i * strides[dim],
                    destIdx: currentDestIdx
                )
            }
        }

        return currentDestIdx
    }

    private func extractOutputs(
        prediction: MLFeatureProvider,
        batchIndex: Int,
        policy: UnsafeMutablePointer<Float32>,
        policyPass: UnsafeMutablePointer<Float32>,
        value: UnsafeMutablePointer<Float32>,
        scoreValue: UnsafeMutablePointer<Float32>,
        ownership: UnsafeMutablePointer<Float32>
    ) {
        // Fail loud if any expected output is missing from the prediction.
        // Silently skipping would leave the caller's buffer uninitialized and
        // search would consume garbage policy/value/ownership data.
        func requireOutput(_ name: String) -> MLMultiArray {
            guard let array = prediction.featureValue(for: name)?.multiArrayValue else {
                fatalError("Metal backend: CoreML prediction missing expected output: \(name)")
            }
            return array
        }

        // Extract policy output (1, policyChannels, H, W)
        // Must use stride-aware copy as Core ML may return non-contiguous arrays
        let policyArray = requireOutput(IONames.policyOutput)
        let policyOffset = batchIndex * Int(nnXLen) * Int(nnYLen) * numPolicyChannels
        copyMultiArray(policyArray, to: policy, destOffset: policyOffset)

        // Extract policy pass output (1, numPolicyChannels)
        let passArray = requireOutput(IONames.policyPassOutput)
        let passOffset = batchIndex * numPolicyChannels
        copyMultiArray(passArray, to: policyPass, destOffset: passOffset)

        // Extract value output (1, 3)
        let valueArray = requireOutput(IONames.valueOutput)
        let valueOffset = batchIndex * numValueChannels
        copyMultiArray(valueArray, to: value, destOffset: valueOffset)

        // Extract score value output (1, numScoreValueChannels)
        let svArray = requireOutput(IONames.scoreValueOutput)
        let svOffset = batchIndex * numScoreValueChannels
        copyMultiArray(svArray, to: scoreValue, destOffset: svOffset)

        // Extract ownership output (1, 1, H, W)
        // Must use stride-aware copy as Core ML may return non-contiguous arrays
        let ownArray = requireOutput(IONames.ownershipOutput)
        let ownOffset = batchIndex * Int(nnXLen) * Int(nnYLen) * numOwnershipChannels
        copyMultiArray(ownArray, to: ownership, destOffset: ownOffset)
    }
}

/// Delete the source .mlpackage after compilation
/// CoreML caches the compiled model, so the source is no longer needed
private func deleteSourceModel(at url: URL, serverThreadIdx: Int) {
    do {
        try FileManager.default.removeItem(at: url)
        printError("Metal backend \(serverThreadIdx): Deleted temp model")
    } catch {
        printError("Metal backend \(serverThreadIdx): Warning: Failed to delete temp model: \(error)")
    }
}

private func makeCoreMLComputeHandle(
    from compiledBundle: SharedCompiledCoreMLBundle,
    serverThreadIdx: Int,
    requireExactNNLen: Bool,
    numInputChannels: Int32,
    numInputGlobalChannels: Int32,
    numInputMetaChannels: Int32,
    numPolicyChannels: Int32,
    numValueChannels: Int32,
    numScoreValueChannels: Int32,
    numOwnershipChannels: Int32,
    context: MetalComputeContext
) throws -> CoreMLComputeHandle {
    let config = MLModelConfiguration()
    config.computeUnits = .cpuAndNeuralEngine  // Exclude GPU for hybrid mode

    printError("Metal backend \(serverThreadIdx): Loading compiled model...")
    let model = try MLModel(contentsOf: compiledBundle.url, configuration: config)
    printError("Metal backend \(serverThreadIdx): Model loaded successfully, \(context.nnXLen)x\(context.nnYLen)")

    return CoreMLComputeHandle(
        model: model,
        compiledBundle: compiledBundle,
        nnXLen: context.nnXLen,
        nnYLen: context.nnYLen,
        optimizeIdentityMask: requireExactNNLen,
        numInputChannels: Int(numInputChannels),
        numInputGlobalChannels: Int(numInputGlobalChannels),
        numInputMetaChannels: Int(numInputMetaChannels),
        numPolicyChannels: Int(numPolicyChannels),
        numValueChannels: Int(numValueChannels),
        numScoreValueChannels: Int(numScoreValueChannels),
        numOwnershipChannels: Int(numOwnershipChannels)
    )
}

/// Create a CoreML compute handle by reusing the context's already-compiled `.mlmodelc` bundle.
/// Because `MLModel(contentsOf:)` loads the exact same path within the same process, Core ML's
/// `e5rt` runtime hits its ANE program cache directly instead of recompiling.
public func createCoreMLComputeHandleFromSharedBundle(
    modelPath: String,
    serverThreadIdx: Int,
    requireExactNNLen: Bool,
    numInputChannels: Int32,
    numInputGlobalChannels: Int32,
    numInputMetaChannels: Int32,
    numPolicyChannels: Int32,
    numValueChannels: Int32,
    numScoreValueChannels: Int32,
    numOwnershipChannels: Int32,
    context: MetalComputeContext
) -> CoreMLComputeHandle? {
    guard hasSharedCoreMLBundle(context: context, modelPath: modelPath, requireExactNNLen: requireExactNNLen),
          let sharedBundle = context.sharedCompiledCoreMLBundle else {
        return nil
    }
    do {
        printError("Metal backend \(serverThreadIdx): Reusing compiled Core ML model...")
        return try makeCoreMLComputeHandle(
            from: sharedBundle,
            serverThreadIdx: serverThreadIdx,
            requireExactNNLen: requireExactNNLen,
            numInputChannels: numInputChannels,
            numInputGlobalChannels: numInputGlobalChannels,
            numInputMetaChannels: numInputMetaChannels,
            numPolicyChannels: numPolicyChannels,
            numValueChannels: numValueChannels,
            numScoreValueChannels: numScoreValueChannels,
            numOwnershipChannels: numOwnershipChannels,
            context: context
        )
    } catch {
        printError("Metal backend \(serverThreadIdx): Failed to load shared compiled model: \(error)")
        return nil
    }
}

/// Create compute handle - loads pre-converted Core ML model and caches the compiled `.mlmodelc`
/// on `context` so additional ANE server threads reuse it without re-converting or recompiling.
/// Model conversion is handled in C++ using the native katagocoreml library.
public func createCoreMLComputeHandle(
    coremlModelPath: String,
    sourceModelPath: String,
    serverThreadIdx: Int,
    requireExactNNLen: Bool,
    numInputChannels: Int32,
    numInputGlobalChannels: Int32,
    numInputMetaChannels: Int32,
    numPolicyChannels: Int32,
    numValueChannels: Int32,
    numScoreValueChannels: Int32,
    numOwnershipChannels: Int32,
    context: MetalComputeContext
) -> CoreMLComputeHandle? {

    let mlpackagePath = URL(fileURLWithPath: coremlModelPath)

    // Ensure temp file is deleted regardless of success/failure
    defer { deleteSourceModel(at: mlpackagePath, serverThreadIdx: serverThreadIdx) }

    // The compiled bundle, once it exists, so that a failed load below can delete it.
    var compiledBundleURL: URL? = nil

    // Load Core ML model (already converted by C++ katagocoreml library)
    do {
        printError("Metal backend \(serverThreadIdx): Compiling model...")
        let compiledURL = try MLModel.compileModel(at: mlpackagePath)
        compiledBundleURL = compiledURL

        // compileModel(at:) writes the .mlmodelc into NSTemporaryDirectory(), which
        // ignores TMPDIR. Move it next to the .mlpackage the C++ side passed in
        // (temp_directory_path(), which honors TMPDIR) before loading, so the bundle
        // shares that directory's lifetime. Derive the destination from that path
        // rather than resolving the temp directory again here.
        // A failed move is not fatal: load from where compileModel left the bundle.
        // SharedCompiledCoreMLBundle deletes the bundle once all handles and the context release it.
        let stagedURL = mlpackagePath.deletingLastPathComponent()
            .appendingPathComponent(compiledURL.lastPathComponent)
        let modelURL: URL
        do {
            try FileManager.default.moveItem(at: compiledURL, to: stagedURL)
            modelURL = stagedURL
            compiledBundleURL = stagedURL
        } catch {
            printError("Metal backend \(serverThreadIdx): Warning: Failed to move compiled model to \(stagedURL.path), loading it from \(compiledURL.path): \(error)")
            modelURL = compiledURL
        }

        let sharedBundle = SharedCompiledCoreMLBundle(url: modelURL)
        compiledBundleURL = nil  // Ownership transferred to sharedBundle (cleans up in deinit on throw)

        let handle = try makeCoreMLComputeHandle(
            from: sharedBundle,
            serverThreadIdx: serverThreadIdx,
            requireExactNNLen: requireExactNNLen,
            numInputChannels: numInputChannels,
            numInputGlobalChannels: numInputGlobalChannels,
            numInputMetaChannels: numInputMetaChannels,
            numPolicyChannels: numPolicyChannels,
            numValueChannels: numValueChannels,
            numScoreValueChannels: numScoreValueChannels,
            numOwnershipChannels: numOwnershipChannels,
            context: context
        )

        context.sharedCompiledCoreMLBundle = sharedBundle
        context.sharedCompiledCoreMLModelPath = sourceModelPath
        context.sharedCompiledCoreMLRequireExactNNLen = requireExactNNLen
        return handle
    } catch {
        printError("Metal backend: Failed to load model: \(error)")
        if let url = compiledBundleURL {
            try? FileManager.default.removeItem(at: url)
        }
        return nil
    }
}

/// Print available Metal compute devices
public func printMetalDevices() {
    printError("Metal backend: Available devices: 0 = GPU, 100 = Apple Neural Engine (through Core ML)")
}

// MARK: - MPSGraph-based Model for GPU Inference

/// GPU-based model using MPSGraph for inference
public class MPSGraphModelHandle {
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let graph: MPSGraph
    let nnXLen: Int32
    let nnYLen: Int32
    let numInputChannels: Int
    let numInputGlobalChannels: Int
    let numInputMetaChannels: Int
    let numPolicyChannels: Int
    let numValueChannels: Int
    let numScoreValueChannels: Int
    let numOwnershipChannels: Int

    // Layers
    let input: InputLayer
    let inputGlobal: InputGlobalLayer
    let inputMeta: InputMetaLayer
    let mask: MaskLayer
    let trunk: Trunk
    let policyHead: PolicyHead
    let valueHead: ValueHead
    let targetTensors: [MPSGraphTensor]
    let executionDescriptor: MPSGraphExecutionDescriptor

    public init?(
        modelDesc: SWModelDesc,
        nnXLen: Int32,
        nnYLen: Int32,
        optimizeIdentityMask: Bool = false,
        useFP16: Bool = false
    ) {
        guard let device = MTLCreateSystemDefaultDevice() else {
            printError("Metal backend: Failed to create Metal device")
            return nil
        }

        self.device = device
        guard let queue = device.makeCommandQueue() else {
            printError("Metal backend: Failed to create command queue")
            return nil
        }
        self.commandQueue = queue
        self.graph = MPSGraph()
        self.nnXLen = nnXLen
        self.nnYLen = nnYLen
        self.numInputChannels = modelDesc.numInputChannels.intValue
        self.numInputGlobalChannels = modelDesc.numInputGlobalChannels.intValue
        self.numInputMetaChannels = modelDesc.numInputMetaChannels.intValue
        self.numPolicyChannels = modelDesc.numPolicyChannels.intValue
        self.numValueChannels = modelDesc.numValueChannels.intValue
        self.numScoreValueChannels = modelDesc.numScoreValueChannels.intValue
        self.numOwnershipChannels = modelDesc.numOwnershipChannels.intValue

        let nnXLenNS = nnXLen as NSNumber
        let nnYLenNS = nnYLen as NSNumber

        input = InputLayer(
            graph: graph,
            nnXLen: nnXLenNS,
            nnYLen: nnYLenNS,
            numChannels: modelDesc.numInputChannels)

        inputGlobal = InputGlobalLayer(
            graph: graph,
            numGlobalFeatures: modelDesc.numInputGlobalChannels)

        inputMeta = InputMetaLayer(
            graph: graph,
            numMetaFeatures: modelDesc.numInputMetaChannels)

        mask = MaskLayer(
            graph: graph,
            nnXLen: nnXLenNS,
            nnYLen: nnYLenNS)

        // Use constant tensors when mask is all 1s (requireExactNNLen=true)
        let maskSum: MaskSumLayer
        let maskSumSqrtS14M01: MaskSumSqrtS14M01Layer
        let maskSumSqrtS14M01SquareS01: MaskSumSqrtS14M01SquareS01Layer

        if optimizeIdentityMask {
            maskSum = MaskSumLayer(
                graph: graph,
                nnXLen: nnXLenNS,
                nnYLen: nnYLenNS)
            maskSumSqrtS14M01 = MaskSumSqrtS14M01Layer(
                graph: graph,
                nnXLen: nnXLenNS,
                nnYLen: nnYLenNS)
            maskSumSqrtS14M01SquareS01 = MaskSumSqrtS14M01SquareS01Layer(
                graph: graph,
                nnXLen: nnXLenNS,
                nnYLen: nnYLenNS)
        } else {
            maskSum = MaskSumLayer(
                graph: graph,
                maskTensor: mask.tensor)
            maskSumSqrtS14M01 = MaskSumSqrtS14M01Layer(
                graph: graph,
                maskSum: maskSum)
            maskSumSqrtS14M01SquareS01 = MaskSumSqrtS14M01SquareS01Layer(
                graph: graph,
                maskSumSqrtS14M01: maskSumSqrtS14M01)
        }

        // With FP16, the inputs are cast to FP16 at the start of the trunk, and the trunk runs in
        // FP16 except for the sums in global pooling and RMSNorm, and Mish, which run in FP32.
        // Attention scores and their softmax are FP16. The mask sums and the heads
        // stay FP32. The heads cost little and produce the outputs that the search uses directly.
        // Unlike the CUDA and OpenCL backends, this does not apply applyScale8ToReduceActivations:
        // FP16 errors measured no worse than CUDA's on the deepest convolutional nets without it.
        let computeType: MPSDataType = useFP16 ? .float16 : .float32
        trunk = Trunk(
            graph: graph,
            descriptor: modelDesc.trunk,
            inputTensor: graph.castIfNeeded(input.tensor, to: computeType),
            inputGlobalTensor: graph.castIfNeeded(inputGlobal.tensor, to: computeType),
            inputMetaTensor: graph.castIfNeeded(inputMeta.tensor, to: computeType),
            maskTensor: graph.castIfNeeded(mask.tensor, to: computeType),
            maskSumTensor: maskSum.tensor,
            maskSumSqrtS14M01Tensor: maskSumSqrtS14M01.tensor,
            nnXLen: nnXLenNS,
            nnYLen: nnYLenNS,
            optimizeIdentityMask: optimizeIdentityMask)
        let trunkOutput = graph.castIfNeeded(trunk.resultTensor, to: .float32)

        policyHead = PolicyHead(
            graph: graph,
            descriptor: modelDesc.policyHead,
            sourceTensor: trunkOutput,
            maskTensor: mask.tensor,
            maskSumTensor: maskSum.tensor,
            maskSumSqrtS14M01Tensor: maskSumSqrtS14M01.tensor,
            nnXLen: nnXLenNS,
            nnYLen: nnYLenNS,
            optimizeIdentityMask: optimizeIdentityMask)

        valueHead = ValueHead(
            graph: graph,
            descriptor: modelDesc.valueHead,
            sourceTensor: trunkOutput,
            maskTensor: mask.tensor,
            maskSumTensor: maskSum.tensor,
            maskSumSqrtS14M01Tensor: maskSumSqrtS14M01.tensor,
            maskSumSqrtS14M01SquareS01Tensor: maskSumSqrtS14M01SquareS01.tensor,
            nnXLen: nnXLenNS,
            nnYLen: nnYLenNS,
            optimizeIdentityMask: optimizeIdentityMask)

        targetTensors = [
            policyHead.policyTensor,
            policyHead.policyPassTensor,
            valueHead.valueTensor,
            valueHead.scoreValueTensor,
            valueHead.ownershipTensor,
        ]

        // The default optimization level, level1, adds a placement pass that may move parts of an
        // FP16 graph to the Neural Engine. On some Macs that made the outputs much less accurate
        // and slower, so keep the whole graph on the GPU. Core ML threads are the way to use the
        // Neural Engine.
        let compilationDescriptor = MPSGraphCompilationDescriptor()
        compilationDescriptor.optimizationLevel = .level0
        executionDescriptor = MPSGraphExecutionDescriptor()
        executionDescriptor.compilationDescriptor = compilationDescriptor

        printError("Metal backend: MPSGraph initialized on \(device.name)\(optimizeIdentityMask ? " (mask optimized)" : "")\(useFP16 ? " (FP16)" : " (FP32)")")
    }

    /// Run inference on a batch using MPSGraph (GPU).
    public func apply(
        input inputPointer: UnsafeMutablePointer<Float32>,
        inputGlobal inputGlobalPointer: UnsafeMutablePointer<Float32>,
        inputMeta inputMetaPointer: UnsafeMutablePointer<Float32>,
        policy: UnsafeMutablePointer<Float32>,
        policyPass: UnsafeMutablePointer<Float32>,
        value: UnsafeMutablePointer<Float32>,
        scoreValue: UnsafeMutablePointer<Float32>,
        ownership: UnsafeMutablePointer<Float32>,
        batchSize: Int
    ) {
      // Drain the per-call MPS objects (command buffer, the MPSNDArray / MPSGraphTensorData input
      // feeds, and the encode result tensors) on every invocation. Without this pool they are
      // autoreleased onto the long-lived NN-eval server thread, which never exits during a
      // multi-game run (e.g. tunehuman), so they accumulate unboundedly — ~1 GB leaked per game.
      // Mirrors the per-inference autoreleasepool in the CoreML apply() above.
      autoreleasepool {
        let channelAxis = InputShape.getChannelAxis()
        let numInputChannelsNS = input.shape[channelAxis]
        let numInputGlobalChannelsNS = inputGlobal.shape[channelAxis]
        let numInputMetaChannelsNS = inputMeta.shape[channelAxis]
        let nnXLenNS = nnXLen as NSNumber
        let nnYLenNS = nnYLen as NSNumber

        // Mask strides describe the source (input) memory layout for extracting channel 0.
        var maskStrideArray = [
            MemoryLayout<Float32>.size,
            Int(nnXLen) * MemoryLayout<Float32>.size,
            Int(nnYLen) * Int(nnXLen) * MemoryLayout<Float32>.size,
            numInputChannels * Int(nnYLen) * Int(nnXLen) * MemoryLayout<Float32>.size,
        ]

        guard let mtlCommandBuffer = commandQueue.makeCommandBuffer() else {
            fatalError("Metal backend: Failed to create command buffer")
        }
        let commandBuffer = MPSCommandBuffer(commandBuffer: mtlCommandBuffer)

        // Spatial input
        let inputShape = InputShape.create(
            batchSize: batchSize as NSNumber,
            numChannels: numInputChannelsNS,
            nnYLen: nnYLenNS,
            nnXLen: nnXLenNS)
        let inputDescriptor = MPSNDArrayDescriptor(dataType: input.tensor.dataType, shape: inputShape)
        let inputArray = MPSNDArray(device: device, descriptor: inputDescriptor)
        inputArray.writeBytes(inputPointer)

        // Global input
        let inputGlobalShape = InputShape.create(
            batchSize: batchSize as NSNumber,
            numChannels: numInputGlobalChannelsNS,
            nnYLen: 1,
            nnXLen: 1)
        let inputGlobalDescriptor = MPSNDArrayDescriptor(dataType: inputGlobal.tensor.dataType, shape: inputGlobalShape)
        let inputGlobalArray = MPSNDArray(device: device, descriptor: inputGlobalDescriptor)
        inputGlobalArray.writeBytes(inputGlobalPointer)

        // Meta input
        let inputMetaShape = InputShape.create(
            batchSize: batchSize as NSNumber,
            numChannels: numInputMetaChannelsNS,
            nnYLen: 1,
            nnXLen: 1)
        let inputMetaDescriptor = MPSNDArrayDescriptor(dataType: inputMeta.tensor.dataType, shape: inputMetaShape)
        let inputMetaArray = MPSNDArray(device: device, descriptor: inputMetaDescriptor)
        inputMetaArray.writeBytes(inputMetaPointer)

        // Mask (extracted from first channel of spatial input)
        let maskShape = InputShape.create(
            batchSize: batchSize as NSNumber,
            numChannels: 1,
            nnYLen: nnYLenNS,
            nnXLen: nnXLenNS)
        let maskDescriptor = MPSNDArrayDescriptor(dataType: mask.tensor.dataType, shape: maskShape)
        let maskArray = MPSNDArray(device: device, descriptor: maskDescriptor)
        maskArray.writeBytes(inputPointer, strideBytes: &maskStrideArray)

        let feeds = [
            input.tensor: MPSGraphTensorData(inputArray),
            inputGlobal.tensor: MPSGraphTensorData(inputGlobalArray),
            inputMeta.tensor: MPSGraphTensorData(inputMetaArray),
            mask.tensor: MPSGraphTensorData(maskArray),
        ]

        let fetch = graph.encode(
            to: commandBuffer,
            feeds: feeds,
            targetTensors: targetTensors,
            targetOperations: nil,
            executionDescriptor: executionDescriptor)

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        if let error = commandBuffer.error {
            fatalError("Metal backend: GPU error: \(error)")
        }

        // Copy results into output buffers. Fail loud if any expected output
        // tensor is missing from the graph result: a silent skip would leave
        // the caller's buffer uninitialized and search would consume garbage.
        func readOrDie(_ tensor: MPSGraphTensor, _ dest: UnsafeMutableRawPointer, _ name: String) {
            guard let result = fetch[tensor] else {
                fatalError("Metal backend: MPSGraph fetch missing expected output tensor: \(name)")
            }
            result.mpsndarray().readBytes(dest)
        }
        readOrDie(policyHead.policyTensor, policy, "policy")
        readOrDie(policyHead.policyPassTensor, policyPass, "policyPass")
        readOrDie(valueHead.valueTensor, value, "value")
        readOrDie(valueHead.scoreValueTensor, scoreValue, "scoreValue")
        readOrDie(valueHead.ownershipTensor, ownership, "ownership")
      }
    }
}

/// Create a GPU-only compute handle using MPSGraph
public func createMPSGraphOnlyHandle(
    modelDesc: SWModelDesc,
    serverThreadIdx: Int,
    requireExactNNLen: Bool,
    context: MetalComputeContext
) -> MPSGraphModelHandle? {
    guard let mpsGraphHandle = MPSGraphModelHandle(
        modelDesc: modelDesc,
        nnXLen: context.nnXLen,
        nnYLen: context.nnYLen,
        optimizeIdentityMask: requireExactNNLen,
        useFP16: context.useFP16
    ) else {
        printError("Metal backend \(serverThreadIdx): Failed to create MPSGraph handle")
        return nil
    }

    printError("Metal backend \(serverThreadIdx): Initialized MPSGraph GPU-only mode")
    return mpsGraphHandle
}
