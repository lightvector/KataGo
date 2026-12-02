// MPSGraph layer implementations shared between Metal and CoreML backends
// Extracted from metalbackend.swift to enable hybrid CoreML + MPSGraph execution

import Accelerate
import Foundation
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

// MARK: - Helper Extensions

extension MPSGraph {
    /// A constant tensor of the given shape and dataType (.float32 or .float16), from the Float32
    /// values at floats. For .float32 the values are not copied, so they must outlive the graph,
    /// as the model descriptor weights do. For .float16 they are converted into a new buffer.
    func floatConstant(
        _ floats: UnsafePointer<Float32>,
        shape: [NSNumber],
        dataType: MPSDataType
    ) -> MPSGraphTensor {
        let count = shape.countElements()
        if dataType == .float32 {
            let data = Data(
                bytesNoCopy: UnsafeMutableRawPointer(mutating: floats),
                count: count * MemoryLayout<Float32>.size,
                deallocator: .none)
            return constant(data, shape: shape, dataType: .float32)
        }
        precondition(dataType == .float16, "unsupported constant data type \(dataType)")
        var halfData = Data(count: count * 2)
        halfData.withUnsafeMutableBytes { (dst: UnsafeMutableRawBufferPointer) in
            var srcBuffer = vImage_Buffer(
                data: UnsafeMutableRawPointer(mutating: floats), height: 1,
                width: vImagePixelCount(count), rowBytes: count * 4)
            var dstBuffer = vImage_Buffer(
                data: dst.baseAddress, height: 1,
                width: vImagePixelCount(count), rowBytes: count * 2)
            let err = vImageConvert_PlanarFtoPlanar16F(&srcBuffer, &dstBuffer, vImage_Flags(kvImageNoFlags))
            precondition(err == kvImageNoError, "FP16 weight conversion failed: \(err)")
        }
        return constant(halfData, shape: shape, dataType: .float16)
    }

    /// Like floatConstant, for values held in a Swift array, which is always copied.
    func floatConstant(_ floats: [Float32], shape: [NSNumber], dataType: MPSDataType) -> MPSGraphTensor {
        precondition(floats.count == shape.countElements())
        if dataType == .float32 {
            let data = floats.withUnsafeBufferPointer { Data(buffer: $0) }
            return constant(data, shape: shape, dataType: .float32)
        }
        return floats.withUnsafeBufferPointer { floatConstant($0.baseAddress!, shape: shape, dataType: dataType) }
    }

    /// Cast x to dataType, or return x unchanged if it already has that type.
    func castIfNeeded(_ x: MPSGraphTensor, to dataType: MPSDataType) -> MPSGraphTensor {
        return x.dataType == dataType ? x : cast(x, to: dataType, name: nil)
    }
}

/// Extension to MPSNDArray to convert from MPSGraphTensor, and to read/write bytes from/to UnsafeMutableRawPointer
extension MPSNDArray {
    /// Read bytes from the buffer
    func readBytes(_ buffer: UnsafeMutableRawPointer) {
        self.readBytes(buffer, strideBytes: nil)
    }

    /// Write bytes to the buffer
    func writeBytes(_ buffer: UnsafeMutableRawPointer) {
        self.writeBytes(buffer, strideBytes: nil)
    }
}

/// Extension to Array to count number of elements
extension Array where Element == NSNumber {
    /// Count number of elements
    func countElements() -> Int {
        return reduce(1, { $0 * $1.intValue })
    }
}

/// Extension to MPSGraph to the mish activation function
extension MPSGraph {
    /// Mish activation: x * tanh(softplus(x)). Always computed in FP32: in FP16, log(1 + exp(x))
    /// loses most of its precision for negative x, which measurably hurts accuracy on small boards.
    /// Elementwise work costs about the same in either precision here, so the casts are nearly free.
    func mish(tensor: MPSGraphTensor) -> MPSGraphTensor {
        if tensor.dataType == .float32 {
            return mishFP32(tensor: tensor)
        }
        return cast(mishFP32(tensor: cast(tensor, to: .float32, name: nil)), to: tensor.dataType, name: nil)
    }

    private func mishFP32(tensor: MPSGraphTensor) -> MPSGraphTensor {
        assert(tensor.dataType == .float32)

        let one = 1.0
        // Above the threshold, mish(x) is x to within FP32 rounding.
        let threshold = 20.0
        let thresholdTensor = constant(threshold, dataType: tensor.dataType)
        let minimumTensor = minimum(tensor, thresholdTensor, name: nil)
        let expTensor = exponent(with: minimumTensor, name: nil)
        let oneTensor = constant(one, dataType: tensor.dataType)
        let addTensor = addition(expTensor, oneTensor, name: nil)
        let logTensor = logarithm(with: addTensor, name: nil)
        let lessTensor = lessThan(tensor, thresholdTensor, name: nil)
        let selectTensor = select(
            predicate: lessTensor, trueTensor: logTensor, falseTensor: tensor, name: nil)
        let tanhTensor = tanh(with: selectTensor, name: nil)
        let mulTensor = multiplication(tensor, tanhTensor, name: nil)

        return mulTensor
    }

    /// SiLU / Swish activation: x * sigmoid(x). Numerically stable across FP16/FP32.
    func silu(tensor: MPSGraphTensor) -> MPSGraphTensor {
        return multiplication(tensor, sigmoid(with: tensor, name: nil), name: nil)
    }
}

// MARK: - Input Shape Utilities

/// A structure that represents the input shape (internal - not exposed to C++)
struct InputShape {
    /// Create a shape for the input tensor
    static func create(
        batchSize: NSNumber,
        numChannels: NSNumber,
        nnYLen: NSNumber,
        nnXLen: NSNumber
    ) -> [NSNumber] {
        return [batchSize, numChannels, nnYLen, nnXLen]
    }

    /// Get the channel axis
    static func getChannelAxis() -> Int {
        return 1
    }

    /// Get the HW axes
    static func getHWAxes() -> [NSNumber] {
        return [2, 3] as [NSNumber]
    }
}

// MARK: - Input Layers

/// A structure that represents the input layer
struct InputLayer {
    let tensor: MPSGraphTensor
    let shape: [NSNumber]

    init(
        graph: MPSGraph,
        nnXLen: NSNumber,
        nnYLen: NSNumber,
        numChannels: NSNumber,
        dataType: MPSDataType = .float32
    ) {
        shape = InputShape.create(
            batchSize: -1,
            numChannels: numChannels,
            nnYLen: nnYLen,
            nnXLen: nnXLen)

        self.tensor = graph.placeholder(
            shape: shape,
            dataType: dataType,
            name: nil)

        assert(self.tensor.shape?.count == 4)
    }
}

/// A structure that represents an input global layer for a neural network model.
struct InputGlobalLayer {
    let tensor: MPSGraphTensor
    let shape: [NSNumber]

    init(
        graph: MPSGraph,
        numGlobalFeatures: NSNumber,
        dataType: MPSDataType = .float32
    ) {
        shape = InputShape.create(
            batchSize: -1,
            numChannels: numGlobalFeatures,
            nnYLen: 1,
            nnXLen: 1)

        self.tensor = graph.placeholder(
            shape: shape,
            dataType: dataType,
            name: nil)

        assert(self.tensor.shape?.count == 4)
    }
}

/// A structure representing the input meta layer for a neural network graph.
struct InputMetaLayer {
    let tensor: MPSGraphTensor
    let shape: [NSNumber]

    init(
        graph: MPSGraph,
        numMetaFeatures: NSNumber,
        dataType: MPSDataType = .float32
    ) {
        shape = InputShape.create(
            batchSize: -1,
            numChannels: numMetaFeatures,
            nnYLen: 1,
            nnXLen: 1)

        self.tensor = graph.placeholder(
            shape: shape,
            dataType: dataType,
            name: nil)
    }
}

/// A structure that represents a mask layer for a neural network model.
struct MaskLayer {
    let tensor: MPSGraphTensor
    let shape: [NSNumber]

    init(
        graph: MPSGraph,
        nnXLen: NSNumber,
        nnYLen: NSNumber,
        dataType: MPSDataType = .float32
    ) {
        shape = InputShape.create(
            batchSize: -1,
            numChannels: 1,
            nnYLen: nnYLen,
            nnXLen: nnXLen)

        self.tensor = graph.placeholder(
            shape: shape,
            dataType: dataType,
            name: nil)

        assert(self.tensor.shape?.count == 4)
    }
}

// MARK: - Mask Processing Layers

/// A structure that represents a layer which performs the summation operation on a mask layer.
struct MaskSumLayer {
    let tensor: MPSGraphTensor

    init(tensor: MPSGraphTensor) {
        self.tensor = tensor
        assert(self.tensor.shape?.count == 4)
    }

    init(
        graph: MPSGraph,
        maskTensor: MPSGraphTensor
    ) {
        let hwAxes = InputShape.getHWAxes()

        self.tensor = graph.reductionSum(
            with: maskTensor,
            axes: hwAxes,
            name: nil)

        assert(self.tensor.shape?.count == 4)
    }

    /// Optimized init for when mask is all 1s (requireExactNNLen=true)
    /// Returns constant tensor with boardSize value
    init(
        graph: MPSGraph,
        nnXLen: NSNumber,
        nnYLen: NSNumber,
        dataType: MPSDataType = .float32
    ) {
        let boardSize = Double(nnXLen.intValue * nnYLen.intValue)
        self.tensor = graph.constant(
            boardSize,
            shape: [1, 1, 1, 1],
            dataType: dataType)

        assert(self.tensor.shape?.count == 4)
    }
}

/// A structure that represents sqrt(maskSum) * 0.1 - 1.4
struct MaskSumSqrtS14M01Layer {
    let tensor: MPSGraphTensor

    init(tensor: MPSGraphTensor) {
        self.tensor = tensor
        assert(self.tensor.shape?.count == 4)
    }

    init(
        graph: MPSGraph,
        maskSum: MaskSumLayer
    ) {
        let sqrtMaskSum = graph.squareRoot(with: maskSum.tensor, name: nil)

        let fourTeen = graph.constant(
            14.0,
            shape: [1],
            dataType: maskSum.tensor.dataType)

        let subtracted = graph.subtraction(sqrtMaskSum, fourTeen, name: nil)

        let zeroPointone = graph.constant(
            0.1,
            shape: [1],
            dataType: maskSum.tensor.dataType)

        self.tensor = graph.multiplication(
            subtracted,
            zeroPointone,
            name: nil)

        assert(self.tensor.shape?.count == 4)
    }

    /// Optimized init for when mask is all 1s (requireExactNNLen=true)
    /// Returns constant tensor: (sqrt(boardSize) - 14) * 0.1
    init(
        graph: MPSGraph,
        nnXLen: NSNumber,
        nnYLen: NSNumber,
        dataType: MPSDataType = .float32
    ) {
        let boardSize = Double(nnXLen.intValue * nnYLen.intValue)
        let value = (sqrt(boardSize) - 14.0) * 0.1
        self.tensor = graph.constant(
            value,
            shape: [1, 1, 1, 1],
            dataType: dataType)

        assert(self.tensor.shape?.count == 4)
    }
}

/// A structure for (sqrt(maskSum) * 0.1 - 1.4)^2 - 0.1
struct MaskSumSqrtS14M01SquareS01Layer {
    let tensor: MPSGraphTensor

    init(tensor: MPSGraphTensor) {
        self.tensor = tensor
        assert(self.tensor.shape?.count == 4)
    }

    init(
        graph: MPSGraph,
        maskSumSqrtS14M01: MaskSumSqrtS14M01Layer
    ) {
        let squared = graph.square(with: maskSumSqrtS14M01.tensor, name: nil)

        let zeroPointone = graph.constant(
            0.1,
            shape: [1],
            dataType: maskSumSqrtS14M01.tensor.dataType)

        self.tensor = graph.subtraction(
            squared,
            zeroPointone,
            name: nil)

        assert(self.tensor.shape?.count == 4)
    }

    /// Optimized init for when mask is all 1s (requireExactNNLen=true)
    /// Returns constant tensor: ((sqrt(boardSize) - 14) * 0.1)^2 - 0.1
    init(
        graph: MPSGraph,
        nnXLen: NSNumber,
        nnYLen: NSNumber,
        dataType: MPSDataType = .float32
    ) {
        let boardSize = Double(nnXLen.intValue * nnYLen.intValue)
        let sqrtS14M01 = (sqrt(boardSize) - 14.0) * 0.1
        let value = sqrtS14M01 * sqrtS14M01 - 0.1
        self.tensor = graph.constant(
            value,
            shape: [1, 1, 1, 1],
            dataType: dataType)

        assert(self.tensor.shape?.count == 4)
    }
}

// MARK: - Layer Descriptors

/// An enumeration of the different kinds of activation function.
public enum ActivationKind {
    case identity
    case relu
    case mish
    case silu
}

/// A struct that represents a description of convolutional layer.
public struct SWConvLayerDesc {
    let convYSize: NSNumber
    let convXSize: NSNumber
    let inChannels: NSNumber
    let outChannels: NSNumber
    let dilationY: Int
    let dilationX: Int
    let weights: UnsafeMutablePointer<Float32>

    init(
        convYSize: NSNumber,
        convXSize: NSNumber,
        inChannels: NSNumber,
        outChannels: NSNumber,
        dilationY: Int,
        dilationX: Int,
        weights: UnsafeMutablePointer<Float32>
    ) {
        self.convYSize = convYSize
        self.convXSize = convXSize
        self.inChannels = inChannels
        self.outChannels = outChannels
        self.dilationY = dilationY
        self.dilationX = dilationX
        self.weights = weights
    }
}

public func createSWConvLayerDesc(
    convYSize: Int32,
    convXSize: Int32,
    inChannels: Int32,
    outChannels: Int32,
    dilationY: Int32,
    dilationX: Int32,
    weights: UnsafeMutablePointer<Float32>
) -> SWConvLayerDesc {
    return SWConvLayerDesc(
        convYSize: convYSize as NSNumber,
        convXSize: convXSize as NSNumber,
        inChannels: inChannels as NSNumber,
        outChannels: outChannels as NSNumber,
        dilationY: Int(dilationY),
        dilationX: Int(dilationX),
        weights: weights)
}

/// A struct that represents a description of a batch normalization layer.
public struct SWBatchNormLayerDesc {
    let numChannels: NSNumber
    let mergedScale: UnsafeMutablePointer<Float32>
    let mergedBias: UnsafeMutablePointer<Float32>

    init(
        numChannels: NSNumber,
        mergedScale: UnsafeMutablePointer<Float32>,
        mergedBias: UnsafeMutablePointer<Float32>
    ) {
        self.numChannels = numChannels
        self.mergedScale = mergedScale
        self.mergedBias = mergedBias
    }
}

public func createSWBatchNormLayerDesc(
    numChannels: Int32,
    mergedScale: UnsafeMutablePointer<Float32>,
    mergedBias: UnsafeMutablePointer<Float32>
) -> SWBatchNormLayerDesc {
    return SWBatchNormLayerDesc(
        numChannels: numChannels as NSNumber,
        mergedScale: mergedScale,
        mergedBias: mergedBias)
}

/// A struct that represents a matrix multiplication layer descriptor
public struct SWMatMulLayerDesc {
    let inChannels: NSNumber
    let outChannels: NSNumber
    let weights: UnsafeMutablePointer<Float32>

    init(
        inChannels: NSNumber,
        outChannels: NSNumber,
        weights: UnsafeMutablePointer<Float32>
    ) {
        self.inChannels = inChannels
        self.outChannels = outChannels
        self.weights = weights
    }
}

public func createSWMatMulLayerDesc(
    inChannels: Int32,
    outChannels: Int32,
    weights: UnsafeMutablePointer<Float32>
) -> SWMatMulLayerDesc {
    return SWMatMulLayerDesc(
        inChannels: inChannels as NSNumber,
        outChannels: outChannels as NSNumber,
        weights: weights)
}

/// A struct that represents the bias layer description.
public struct SWMatBiasLayerDesc {
    let numChannels: NSNumber
    let weights: UnsafeMutablePointer<Float32>

    init(
        numChannels: NSNumber,
        weights: UnsafeMutablePointer<Float32>
    ) {
        self.numChannels = numChannels
        self.weights = weights
    }
}

public func createSWMatBiasLayerDesc(
    numChannels: Int32,
    weights: UnsafeMutablePointer<Float32>
) -> SWMatBiasLayerDesc {
    return SWMatBiasLayerDesc(
        numChannels: numChannels as NSNumber,
        weights: weights)
}

/// A lightweight RMSNorm description used inside transformer blocks (weight only, no bias).
public struct SWTransformerRMSNormDesc {
    let numChannels: NSNumber
    let epsilon: Float
    let weight: UnsafeMutablePointer<Float32>

    init(numChannels: NSNumber, epsilon: Float, weight: UnsafeMutablePointer<Float32>) {
        self.numChannels = numChannels
        self.epsilon = epsilon
        self.weight = weight
    }
}

public func createSWTransformerRMSNormDesc(
    numChannels: Int32,
    epsilon: Float,
    weight: UnsafeMutablePointer<Float32>
) -> SWTransformerRMSNormDesc {
    return SWTransformerRMSNormDesc(
        numChannels: numChannels as NSNumber,
        epsilon: epsilon,
        weight: weight)
}

/// A full-featured RMSNorm description (gamma/beta, spatial mode), used at the trunk tip.
public struct SWRMSNormLayerDesc {
    let numChannels: NSNumber
    let epsilon: Float
    let spatial: Bool
    let gamma: UnsafeMutablePointer<Float32>?
    let beta: UnsafeMutablePointer<Float32>?

    init(numChannels: NSNumber, epsilon: Float, spatial: Bool,
         gamma: UnsafeMutablePointer<Float32>?, beta: UnsafeMutablePointer<Float32>?) {
        self.numChannels = numChannels
        self.epsilon = epsilon
        self.spatial = spatial
        self.gamma = gamma
        self.beta = beta
    }
}

public func createSWRMSNormLayerDesc(
    numChannels: Int32,
    epsilon: Float,
    spatial: Bool,
    gamma: UnsafeMutablePointer<Float32>?,
    beta: UnsafeMutablePointer<Float32>?
) -> SWRMSNormLayerDesc {
    return SWRMSNormLayerDesc(
        numChannels: numChannels as NSNumber,
        epsilon: epsilon,
        spatial: spatial,
        gamma: gamma,
        beta: beta)
}

// MARK: - Core Layers

/// A class that represents a convolutional layer using MPSGraph
class ConvLayer {
    let resultTensor: MPSGraphTensor
    let convDescriptor = MPSGraphConvolution2DOpDescriptor(
        strideInX: 1,
        strideInY: 1,
        dilationRateInX: 1,
        dilationRateInY: 1,
        groups: 1,
        paddingStyle: .TF_SAME,
        dataLayout: .NCHW,
        weightsLayout: .OIHW)!

    init(
        graph: MPSGraph,
        sourceTensor: MPSGraphTensor,
        descriptor: SWConvLayerDesc,
        nnXLen: NSNumber,
        nnYLen: NSNumber
    ) {
        assert(descriptor.dilationX == 1 && descriptor.dilationY == 1)

        let weightsShape = [
            descriptor.outChannels,
            descriptor.inChannels,
            descriptor.convYSize,
            descriptor.convXSize,
        ]

        let weightsTensor = graph.floatConstant(
            descriptor.weights,
            shape: weightsShape,
            dataType: sourceTensor.dataType)

        resultTensor = graph.convolution2D(
            sourceTensor,
            weights: weightsTensor,
            descriptor: convDescriptor,
            name: nil)

        assert(resultTensor.shape?.count == 4)
    }
}

/// A class that represents a batch normalization layer.
class BatchNormLayer {
    let resultTensor: MPSGraphTensor

    init(
        graph: MPSGraph,
        sourceTensor: MPSGraphTensor,
        maskTensor: MPSGraphTensor,
        descriptor: SWBatchNormLayerDesc,
        nnXLen: NSNumber,
        nnYLen: NSNumber,
        optimizeIdentityMask: Bool = false
    ) {
        let scaleBiasShape = InputShape.create(
            batchSize: 1,
            numChannels: descriptor.numChannels,
            nnYLen: 1,
            nnXLen: 1)

        let scaleTensor = graph.floatConstant(
            descriptor.mergedScale,
            shape: scaleBiasShape,
            dataType: sourceTensor.dataType)

        let biasTensor = graph.floatConstant(
            descriptor.mergedBias,
            shape: scaleBiasShape,
            dataType: sourceTensor.dataType)

        let scaled = graph.multiplication(
            sourceTensor,
            scaleTensor,
            name: nil)

        let normalized = graph.addition(
            scaled,
            biasTensor,
            name: nil)

        // Skip mask multiplication when all mask values are 1
        if optimizeIdentityMask {
            resultTensor = normalized
        } else {
            resultTensor = graph.multiplication(
                normalized,
                maskTensor,
                name: nil)
        }

        assert(resultTensor.shape?.count == 4)
    }
}

/// A structure that represents an activation layer
struct ActivationLayer {
    let resultTensor: MPSGraphTensor

    init(
        graph: MPSGraph,
        sourceTensor: MPSGraphTensor,
        activationKind: ActivationKind
    ) {
        switch activationKind {
        case .relu:
            resultTensor = graph.reLU(with: sourceTensor, name: nil)
        case .mish:
            resultTensor = graph.mish(tensor: sourceTensor)
        case .silu:
            resultTensor = graph.silu(tensor: sourceTensor)
        default:
            resultTensor = sourceTensor
        }

        assert(resultTensor.shape == sourceTensor.shape)
    }
}

/// A structure representing a matrix multiplication layer.
struct MatMulLayer {
    let resultTensor: MPSGraphTensor

    init(
        graph: MPSGraph,
        descriptor: SWMatMulLayerDesc,
        sourceTensor: MPSGraphTensor
    ) {
        let weightsShape = [
            descriptor.inChannels,
            descriptor.outChannels,
        ]

        let weightsTensor = graph.floatConstant(
            descriptor.weights,
            shape: weightsShape,
            dataType: sourceTensor.dataType)

        let shape = [-1, descriptor.inChannels]

        let reshapedSource = graph.reshape(
            sourceTensor,
            shape: shape,
            name: nil)

        resultTensor = graph.matrixMultiplication(
            primary: reshapedSource,
            secondary: weightsTensor,
            name: nil)

        assert(resultTensor.shape?.count == 2)
    }
}

/// A structure that performs matrix bias operations
struct MatBiasLayer {
    let resultTensor: MPSGraphTensor

    init(
        graph: MPSGraph,
        descriptor: SWMatBiasLayerDesc,
        sourceTensor: MPSGraphTensor
    ) {
        assert(
            (sourceTensor.shape?.count == 2) && (sourceTensor.shape?[1] == descriptor.numChannels))

        let weightsShape = [1, descriptor.numChannels]

        let weightsTensor = graph.floatConstant(
            descriptor.weights,
            shape: weightsShape,
            dataType: sourceTensor.dataType)

        resultTensor = graph.addition(
            sourceTensor,
            weightsTensor,
            name: nil)
    }
}

/// A structure that performs bias operations in NC coordinates.
struct AddNCBiasLayer {
    let resultTensor: MPSGraphTensor

    init(
        graph: MPSGraph,
        sourceTensor: MPSGraphTensor,
        biasTensor: MPSGraphTensor,
        nnXLen: NSNumber,
        nnYLen: NSNumber,
        numChannels: NSNumber
    ) {
        let shape = InputShape.create(
            batchSize: -1,
            numChannels: numChannels,
            nnYLen: 1,
            nnXLen: 1)

        assert(biasTensor.shape?[1] == shape[1])

        let reshaped = graph.reshape(biasTensor, shape: shape, name: nil)
        resultTensor = graph.addition(sourceTensor, reshaped, name: nil)

        assert(resultTensor.shape?.count == 4)
        assert(resultTensor.shape?[2] == nnYLen)
        assert(resultTensor.shape?[3] == nnXLen)
    }
}

// MARK: - Pooling Layers

/// A structure that represents a global pooling layer
struct GlobalPoolingLayer {
    let resultTensor: MPSGraphTensor

    init(
        graph: MPSGraph,
        sourceTensor: MPSGraphTensor,
        maskTensor: MPSGraphTensor,
        maskSumTensor: MPSGraphTensor,
        maskSumSqrtS14M01Tensor: MPSGraphTensor,
        optimizeIdentityMask: Bool = false
    ) {
        let hwAxes = InputShape.getHWAxes()
        let channelAxis = InputShape.getChannelAxis()

        // Pool in FP32 even when the source is FP16, since a sum over the board can lose
        // precision or overflow in FP16. The mask sum tensors are always FP32.
        let source32 = graph.castIfNeeded(sourceTensor, to: .float32)

        let sumTensor = graph.reductionSum(
            with: source32,
            axes: hwAxes,
            name: nil)

        let meanTensor = graph.division(sumTensor, maskSumTensor, name: nil)

        let meanMaskTensor = graph.multiplication(
            meanTensor,
            maskSumSqrtS14M01Tensor,
            name: nil)

        let maxTensor: MPSGraphTensor
        if optimizeIdentityMask {
            // When all mask values are 1, directly compute max without mask adjustment
            maxTensor = graph.reductionMaximum(
                with: source32,
                axes: hwAxes,
                name: nil)
        } else {
            // Mask out invalid positions by subtracting 1 (making them very negative)
            let oneTensor = graph.constant(1.0, dataType: .float32)
            let maskM1Tensor = graph.subtraction(graph.castIfNeeded(maskTensor, to: .float32), oneTensor, name: nil)
            let addition = graph.addition(source32, maskM1Tensor, name: nil)

            maxTensor = graph.reductionMaximum(
                with: addition,
                axes: hwAxes,
                name: nil)
        }

        let concat = graph.concatTensors(
            [
                meanTensor,
                meanMaskTensor,
                maxTensor,
            ],
            dimension: channelAxis,
            name: nil)
        resultTensor = graph.castIfNeeded(concat, to: sourceTensor.dataType)

        assert(resultTensor.shape?.count == 4)
        assert(resultTensor.shape?[2] == 1)
        assert(resultTensor.shape?[3] == 1)
    }
}

/// A structure that represents a layer that performs global pooling on the input tensor
struct GlobalPoolingValueLayer {
    let resultTensor: MPSGraphTensor

    init(
        graph: MPSGraph,
        sourceTensor: MPSGraphTensor,
        maskSumTensor: MPSGraphTensor,
        maskSumSqrtS14M01Tensor: MPSGraphTensor,
        maskSumSqrtS14M01SquareS01Tensor: MPSGraphTensor
    ) {
        let hwAxes = InputShape.getHWAxes()
        let channelAxis = InputShape.getChannelAxis()

        // The value head runs in FP32, so no casting is needed here.
        precondition(sourceTensor.dataType == .float32)

        let sumTensor = graph.reductionSum(
            with: sourceTensor,
            axes: hwAxes,
            name: nil)

        let meanTensor = graph.division(sumTensor, maskSumTensor, name: nil)

        let meanMaskTensor = graph.multiplication(
            meanTensor,
            maskSumSqrtS14M01Tensor,
            name: nil)

        let meanMaskSquareTensor = graph.multiplication(
            meanTensor,
            maskSumSqrtS14M01SquareS01Tensor,
            name: nil)

        resultTensor = graph.concatTensors(
            [
                meanTensor,
                meanMaskTensor,
                meanMaskSquareTensor,
            ],
            dimension: channelAxis,
            name: nil)

        assert(resultTensor.shape?.count == 4)
        assert(resultTensor.shape?[2] == 1)
        assert(resultTensor.shape?[3] == 1)
    }
}

// MARK: - Block Descriptors

/// Base class for block descriptors
public class BlockDescriptor {
}

/// A class that represents a residual block.
public class SWResidualBlockDesc: BlockDescriptor {
    let preBN: SWBatchNormLayerDesc
    let preActivation: ActivationKind
    let regularConv: SWConvLayerDesc
    let midBN: SWBatchNormLayerDesc
    let midActivation: ActivationKind
    let finalConv: SWConvLayerDesc

    init(
        preBN: SWBatchNormLayerDesc,
        preActivation: ActivationKind,
        regularConv: SWConvLayerDesc,
        midBN: SWBatchNormLayerDesc,
        midActivation: ActivationKind,
        finalConv: SWConvLayerDesc
    ) {
        self.preBN = preBN
        self.preActivation = preActivation
        self.regularConv = regularConv
        self.midBN = midBN
        self.midActivation = midActivation
        self.finalConv = finalConv
    }
}

public func createSWResidualBlockDesc(
    preBN: SWBatchNormLayerDesc,
    preActivation: ActivationKind,
    regularConv: SWConvLayerDesc,
    midBN: SWBatchNormLayerDesc,
    midActivation: ActivationKind,
    finalConv: SWConvLayerDesc
) -> SWResidualBlockDesc {
    return SWResidualBlockDesc(
        preBN: preBN,
        preActivation: preActivation,
        regularConv: regularConv,
        midBN: midBN,
        midActivation: midActivation,
        finalConv: finalConv)
}

/// A class that represents a residual block with global pooling.
public class SWGlobalPoolingResidualBlockDesc: BlockDescriptor {
    let preBN: SWBatchNormLayerDesc
    let preActivation: ActivationKind
    let regularConv: SWConvLayerDesc
    let gpoolConv: SWConvLayerDesc
    let gpoolBN: SWBatchNormLayerDesc
    let gpoolActivation: ActivationKind
    let gpoolToBiasMul: SWMatMulLayerDesc
    let midBN: SWBatchNormLayerDesc
    let midActivation: ActivationKind
    let finalConv: SWConvLayerDesc

    init(
        preBN: SWBatchNormLayerDesc,
        preActivation: ActivationKind,
        regularConv: SWConvLayerDesc,
        gpoolConv: SWConvLayerDesc,
        gpoolBN: SWBatchNormLayerDesc,
        gpoolActivation: ActivationKind,
        gpoolToBiasMul: SWMatMulLayerDesc,
        midBN: SWBatchNormLayerDesc,
        midActivation: ActivationKind,
        finalConv: SWConvLayerDesc
    ) {
        self.preBN = preBN
        self.preActivation = preActivation
        self.regularConv = regularConv
        self.gpoolConv = gpoolConv
        self.gpoolBN = gpoolBN
        self.gpoolActivation = gpoolActivation
        self.gpoolToBiasMul = gpoolToBiasMul
        self.midBN = midBN
        self.midActivation = midActivation
        self.finalConv = finalConv
    }
}

public func createSWGlobalPoolingResidualBlockDesc(
    preBN: SWBatchNormLayerDesc,
    preActivation: ActivationKind,
    regularConv: SWConvLayerDesc,
    gpoolConv: SWConvLayerDesc,
    gpoolBN: SWBatchNormLayerDesc,
    gpoolActivation: ActivationKind,
    gpoolToBiasMul: SWMatMulLayerDesc,
    midBN: SWBatchNormLayerDesc,
    midActivation: ActivationKind,
    finalConv: SWConvLayerDesc
) -> SWGlobalPoolingResidualBlockDesc {
    return SWGlobalPoolingResidualBlockDesc(
        preBN: preBN,
        preActivation: preActivation,
        regularConv: regularConv,
        gpoolConv: gpoolConv,
        gpoolBN: gpoolBN,
        gpoolActivation: gpoolActivation,
        gpoolToBiasMul: gpoolToBiasMul,
        midBN: midBN,
        midActivation: midActivation,
        finalConv: finalConv)
}

/// A class that represents a nested bottleneck residual block
public class SWNestedBottleneckResidualBlockDesc: BlockDescriptor {
    let preBN: SWBatchNormLayerDesc
    let preActivation: ActivationKind
    let preConv: SWConvLayerDesc
    let blockDescriptors: [BlockDescriptor]
    let postBN: SWBatchNormLayerDesc
    let postActivation: ActivationKind
    let postConv: SWConvLayerDesc

    init(
        preBN: SWBatchNormLayerDesc,
        preActivation: ActivationKind,
        preConv: SWConvLayerDesc,
        blockDescriptors: [BlockDescriptor],
        postBN: SWBatchNormLayerDesc,
        postActivation: ActivationKind,
        postConv: SWConvLayerDesc
    ) {
        self.preBN = preBN
        self.preActivation = preActivation
        self.preConv = preConv
        self.blockDescriptors = blockDescriptors
        self.postBN = postBN
        self.postActivation = postActivation
        self.postConv = postConv
    }
}

public func createSWNestedBottleneckResidualBlockDesc(
    preBN: SWBatchNormLayerDesc,
    preActivation: ActivationKind,
    preConv: SWConvLayerDesc,
    blockDescriptors: [BlockDescriptor],
    postBN: SWBatchNormLayerDesc,
    postActivation: ActivationKind,
    postConv: SWConvLayerDesc
) -> SWNestedBottleneckResidualBlockDesc {
    return SWNestedBottleneckResidualBlockDesc(
        preBN: preBN,
        preActivation: preActivation,
        preConv: preConv,
        blockDescriptors: blockDescriptors,
        postBN: postBN,
        postActivation: postActivation,
        postConv: postConv)
}

public class SWTransformerAttentionBlockDesc: BlockDescriptor {
    let numHeads: Int
    let numKVHeads: Int
    let qHeadDim: Int
    let vHeadDim: Int
    let useRope: Bool
    let learnableRope: Bool
    let preLN: SWTransformerRMSNormDesc
    let qProj: SWMatMulLayerDesc
    let kProj: SWMatMulLayerDesc
    let vProj: SWMatMulLayerDesc
    let outProj: SWMatMulLayerDesc
    let ropeNumKVHeads: Int
    let ropeNumPairs: Int
    let ropeFreqs: UnsafeMutablePointer<Float32>?  // learnable: (numKVHeads, numPairs, 2) flattened
    let ropeTheta: Float

    init(
        numHeads: Int,
        numKVHeads: Int,
        qHeadDim: Int,
        vHeadDim: Int,
        useRope: Bool,
        learnableRope: Bool,
        preLN: SWTransformerRMSNormDesc,
        qProj: SWMatMulLayerDesc,
        kProj: SWMatMulLayerDesc,
        vProj: SWMatMulLayerDesc,
        outProj: SWMatMulLayerDesc,
        ropeNumKVHeads: Int,
        ropeNumPairs: Int,
        ropeFreqs: UnsafeMutablePointer<Float32>?,
        ropeTheta: Float
    ) {
        self.numHeads = numHeads
        self.numKVHeads = numKVHeads
        self.qHeadDim = qHeadDim
        self.vHeadDim = vHeadDim
        self.useRope = useRope
        self.learnableRope = learnableRope
        self.preLN = preLN
        self.qProj = qProj
        self.kProj = kProj
        self.vProj = vProj
        self.outProj = outProj
        self.ropeNumKVHeads = ropeNumKVHeads
        self.ropeNumPairs = ropeNumPairs
        self.ropeFreqs = ropeFreqs
        self.ropeTheta = ropeTheta
    }
}

public func createSWTransformerAttentionBlockDesc(
    numHeads: Int32,
    numKVHeads: Int32,
    qHeadDim: Int32,
    vHeadDim: Int32,
    useRope: Bool,
    learnableRope: Bool,
    preLN: SWTransformerRMSNormDesc,
    qProj: SWMatMulLayerDesc,
    kProj: SWMatMulLayerDesc,
    vProj: SWMatMulLayerDesc,
    outProj: SWMatMulLayerDesc,
    ropeNumKVHeads: Int32,
    ropeNumPairs: Int32,
    ropeFreqs: UnsafeMutablePointer<Float32>?,
    ropeTheta: Float
) -> SWTransformerAttentionBlockDesc {
    return SWTransformerAttentionBlockDesc(
        numHeads: Int(numHeads),
        numKVHeads: Int(numKVHeads),
        qHeadDim: Int(qHeadDim),
        vHeadDim: Int(vHeadDim),
        useRope: useRope,
        learnableRope: learnableRope,
        preLN: preLN,
        qProj: qProj,
        kProj: kProj,
        vProj: vProj,
        outProj: outProj,
        ropeNumKVHeads: Int(ropeNumKVHeads),
        ropeNumPairs: Int(ropeNumPairs),
        ropeFreqs: ropeFreqs,
        ropeTheta: ropeTheta)
}

public class SWTransformerFFNBlockDesc: BlockDescriptor {
    let numChannels: Int
    let ffnChannels: Int
    let useSwiGLU: Bool
    let preLN: SWTransformerRMSNormDesc
    let linear1: SWMatMulLayerDesc
    let linearGate: SWMatMulLayerDesc
    let linear2: SWMatMulLayerDesc

    init(
        numChannels: Int,
        ffnChannels: Int,
        useSwiGLU: Bool,
        preLN: SWTransformerRMSNormDesc,
        linear1: SWMatMulLayerDesc,
        linearGate: SWMatMulLayerDesc,
        linear2: SWMatMulLayerDesc
    ) {
        self.numChannels = numChannels
        self.ffnChannels = ffnChannels
        self.useSwiGLU = useSwiGLU
        self.preLN = preLN
        self.linear1 = linear1
        self.linearGate = linearGate
        self.linear2 = linear2
    }
}

public func createSWTransformerFFNBlockDesc(
    numChannels: Int32,
    ffnChannels: Int32,
    useSwiGLU: Bool,
    preLN: SWTransformerRMSNormDesc,
    linear1: SWMatMulLayerDesc,
    linearGate: SWMatMulLayerDesc,
    linear2: SWMatMulLayerDesc
) -> SWTransformerFFNBlockDesc {
    return SWTransformerFFNBlockDesc(
        numChannels: Int(numChannels),
        ffnChannels: Int(ffnChannels),
        useSwiGLU: useSwiGLU,
        preLN: preLN,
        linear1: linear1,
        linearGate: linearGate,
        linear2: linear2)
}

public class BlockDescriptorBuilder {
    public var blockDescriptors: [BlockDescriptor] = []

    init() {}

    public func enque(with descriptor: BlockDescriptor) {
        blockDescriptors.append(descriptor)
    }
}

public func createBlockDescriptorBuilder() -> BlockDescriptorBuilder {
    return BlockDescriptorBuilder()
}

// MARK: - Transformer Layers

/// Full-featured RMSNorm for the trunk tip: gamma/beta, spatial or per-position mode, and a
/// fused activation. Input/output are NCHW [B, C, H, W]. Mirrors the Eigen RMSNormLayer.
struct TrunkRMSNormLayer {
    let resultTensor: MPSGraphTensor

    init(
        graph: MPSGraph,
        sourceTensor: MPSGraphTensor,
        maskTensor: MPSGraphTensor,
        descriptor: SWRMSNormLayerDesc,
        activationKind: ActivationKind
    ) {
        let dataType = sourceTensor.dataType
        let numChannels = descriptor.numChannels

        // Zero invalid positions before accumulating sum of squares. Accumulated in FP32, since a
        // sum of squares can overflow FP16.
        let mask32 = graph.castIfNeeded(maskTensor, to: .float32)
        let masked = graph.multiplication(graph.castIfNeeded(sourceTensor, to: .float32), mask32, name: nil)
        let sq = graph.square(with: masked, name: nil)

        let meanSq: MPSGraphTensor
        if descriptor.spatial {
            // Normalize over channels AND valid spatial positions per batch element.
            let sumSq = graph.reductionSum(with: sq, axes: [1, 2, 3], name: nil)      // [B,1,1,1]
            let count = graph.reductionSum(with: mask32, axes: [1, 2, 3], name: nil)  // valid positions
            let cTensor = graph.constant(numChannels.doubleValue, dataType: .float32)
            let totalElts = graph.multiplication(count, cTensor, name: nil)
            meanSq = graph.division(sumSq, totalElts, name: nil)
        } else {
            // Per-position normalization across channels.
            let sumSq = graph.reductionSum(with: sq, axes: [1], name: nil)            // [B,1,H,W]
            let invC = graph.constant(1.0 / numChannels.doubleValue, dataType: .float32)
            meanSq = graph.multiplication(sumSq, invC, name: nil)
        }

        let epsTensor = graph.constant(Double(descriptor.epsilon), dataType: .float32)
        let denom = graph.squareRoot(with: graph.addition(meanSq, epsTensor, name: nil), name: nil)
        // Divide the masked FP32 values. In per-position mode, off-board positions have a zero sum
        // of squares, so dividing their unmasked values by sqrt(epsilon) could overflow FP16 to
        // infinity, which the final mask multiplication would turn into NaN.
        let normalized = graph.castIfNeeded(graph.division(masked, denom, name: nil), to: dataType)

        let gammaShape: [NSNumber] = [1, numChannels, 1, 1]
        let gammaTensor = graph.floatConstant(descriptor.gamma!, shape: gammaShape, dataType: dataType)
        let betaTensor = graph.floatConstant(descriptor.beta!, shape: gammaShape, dataType: dataType)
        let scaled = graph.addition(graph.multiplication(normalized, gammaTensor, name: nil), betaTensor, name: nil)

        let activated = ActivationLayer(graph: graph, sourceTensor: scaled, activationKind: activationKind).resultTensor
        resultTensor = graph.multiplication(activated, maskTensor, name: nil)
    }
}

// MARK: - Token-major Layers

/// Conversions between NCHW [B, C, H, W] and the token-major layout [B*H*W, C], where each row
/// holds the channels of one board position (row order b, y, x). Transformer blocks run in the
/// token-major layout, where every projection is a plain matrix multiplication, and a run of
/// consecutive token-major blocks converts only at its two ends.
struct TokenLayout {
    static func fromNCHW(_ graph: MPSGraph, _ x: MPSGraphTensor) -> MPSGraphTensor {
        let numChannels = x.shape![1]
        let nhwc = graph.transpose(x, permutation: [0, 2, 3, 1], name: nil)
        return graph.reshape(nhwc, shape: [-1, numChannels], name: nil)
    }

    static func toNCHW(_ graph: MPSGraph, _ x: MPSGraphTensor, nnXLen: NSNumber, nnYLen: NSNumber) -> MPSGraphTensor {
        let numChannels = x.shape![1]
        let nhwc = graph.reshape(x, shape: [-1, nnYLen, nnXLen, numChannels], name: nil)
        return graph.transpose(nhwc, permutation: [0, 3, 1, 2], name: nil)
    }

    /// The NCHW mask [B, 1, H, W] as a token-major column [B*H*W, 1].
    static func mask(_ graph: MPSGraph, _ maskTensor: MPSGraphTensor) -> MPSGraphTensor {
        return graph.reshape(maskTensor, shape: [-1, 1], name: nil)
    }

    /// Whether this block (or every block inside it) has a token-major implementation.
    static func supports(_ descriptor: BlockDescriptor) -> Bool {
        switch descriptor {
        case is SWTransformerAttentionBlockDesc, is SWTransformerFFNBlockDesc:
            return true
        case let nested as SWNestedBottleneckResidualBlockDesc:
            return nested.preConv.convXSize == 1 && nested.preConv.convYSize == 1
                && nested.postConv.convXSize == 1 && nested.postConv.convYSize == 1
                && nested.blockDescriptors.allSatisfy { supports($0) }
        default:
            return false
        }
    }
}

/// Shared inputs of the token-major blocks.
struct TokenContext {
    let graph: MPSGraph
    /// Mask [B*H*W, 1] in the compute data type, or nil when every position is on the board.
    let tokenMask: MPSGraphTensor?
    /// Additive attention key bias [B, 1, 1, H*W]: 0 on the board, a large negative value off it.
    /// Nil when every position is on the board.
    let keyBias: MPSGraphTensor?
    let nnXLen: NSNumber
    let nnYLen: NSNumber

    var seqLen: Int { nnXLen.intValue * nnYLen.intValue }

    init(graph: MPSGraph, maskTensor: MPSGraphTensor, nnXLen: NSNumber, nnYLen: NSNumber, optimizeIdentityMask: Bool) {
        self.graph = graph
        self.nnXLen = nnXLen
        self.nnYLen = nnYLen
        if optimizeIdentityMask {
            tokenMask = nil
            keyBias = nil
        } else {
            tokenMask = TokenLayout.mask(graph, maskTensor)
            let dataType = maskTensor.dataType
            let seq = nnXLen.intValue * nnYLen.intValue
            let maskSeq = graph.reshape(maskTensor, shape: [-1, 1, 1, seq as NSNumber], name: nil)
            let one = graph.constant(1.0, dataType: dataType)
            // 1e9 overflows FP16 to +inf, and (mask - 1) * inf = 0 * inf = NaN at every valid key,
            // so FP16 uses 3e4 as the CoreML MIL builder does.
            let big = graph.constant(dataType == .float16 ? 3.0e4 : 1.0e9, dataType: dataType)
            keyBias = graph.multiplication(graph.subtraction(maskSeq, one, name: nil), big, name: nil)
        }
    }

    func applyMask(_ x: MPSGraphTensor) -> MPSGraphTensor {
        guard let tokenMask else { return x }
        return graph.multiplication(x, tokenMask, name: nil)
    }

    /// x [N, inChannels] times a weight matrix [inChannels, outChannels].
    func matmul(_ x: MPSGraphTensor, _ weights: MPSGraphTensor) -> MPSGraphTensor {
        return graph.matrixMultiplication(primary: x, secondary: weights, name: nil)
    }

    /// Weights [inChannels, outChannels] that are several matmul descriptors with the same
    /// inChannels concatenated along outChannels, so that one multiplication computes them all.
    /// If given, scales[i] multiplies the weights of descs[i], in FP32 before any FP16 conversion.
    func concatenatedWeights(_ descs: [SWMatMulLayerDesc], dataType: MPSDataType, scales: [Float32]? = nil) -> MPSGraphTensor {
        precondition(scales == nil || scales!.count == descs.count)
        let inChannels = descs[0].inChannels.intValue
        let outTotal = descs.reduce(0) { $0 + $1.outChannels.intValue }
        if descs.count == 1 && scales == nil {
            return graph.floatConstant(descs[0].weights, shape: [inChannels as NSNumber, outTotal as NSNumber], dataType: dataType)
        }
        var combined = [Float32](repeating: 0, count: inChannels * outTotal)
        var colOffset = 0
        for (i, desc) in descs.enumerated() {
            precondition(desc.inChannels.intValue == inChannels)
            let outChannels = desc.outChannels.intValue
            let scale = scales?[i] ?? 1
            for row in 0..<inChannels {
                for col in 0..<outChannels {
                    combined[row * outTotal + colOffset + col] = desc.weights[row * outChannels + col] * scale
                }
            }
            colOffset += outChannels
        }
        return graph.floatConstant(combined, shape: [inChannels as NSNumber, outTotal as NSNumber], dataType: dataType)
    }

    /// A 1x1 convolution as weights [inChannels, outChannels] for matmul.
    func conv1x1Weights(_ desc: SWConvLayerDesc, dataType: MPSDataType) -> MPSGraphTensor {
        precondition(desc.convXSize == 1 && desc.convYSize == 1)
        let inChannels = desc.inChannels.intValue
        let outChannels = desc.outChannels.intValue
        // Conv weights are OIHW, here [outChannels, inChannels], so transpose.
        var transposed = [Float32](repeating: 0, count: inChannels * outChannels)
        for o in 0..<outChannels {
            for i in 0..<inChannels {
                transposed[i * outChannels + o] = desc.weights[o * inChannels + i]
            }
        }
        return graph.floatConstant(transposed, shape: [inChannels as NSNumber, outChannels as NSNumber], dataType: dataType)
    }

    /// Batch norm (per-channel scale and bias) followed by the mask.
    func batchNorm(_ x: MPSGraphTensor, _ desc: SWBatchNormLayerDesc) -> MPSGraphTensor {
        let shape: [NSNumber] = [1, desc.numChannels]
        let scale = graph.floatConstant(desc.mergedScale, shape: shape, dataType: x.dataType)
        let bias = graph.floatConstant(desc.mergedBias, shape: shape, dataType: x.dataType)
        let normalized = graph.addition(graph.multiplication(x, scale, name: nil), bias, name: nil)
        return applyMask(normalized)
    }

    /// RMSNorm across channels, scaled by a per-channel weight, followed by the mask. The sum of
    /// squares is accumulated in FP32, since over all channels it can overflow FP16.
    func rmsNorm(_ x: MPSGraphTensor, _ desc: SWTransformerRMSNormDesc) -> MPSGraphTensor {
        let x32 = graph.castIfNeeded(x, to: .float32)
        let sumSq = graph.reductionSum(with: graph.square(with: x32, name: nil), axis: 1, name: nil)
        let invC = graph.constant(1.0 / desc.numChannels.doubleValue, dataType: .float32)
        let eps = graph.constant(Double(desc.epsilon), dataType: .float32)
        let meanSqPlusEps = graph.addition(graph.multiplication(sumSq, invC, name: nil), eps, name: nil)
        let rms = graph.squareRoot(with: meanSqPlusEps, name: nil)
        let normalized = graph.division(x, graph.castIfNeeded(rms, to: x.dataType), name: nil)
        let weight = graph.floatConstant(desc.weight, shape: [1, desc.numChannels], dataType: x.dataType)
        return applyMask(graph.multiplication(normalized, weight, name: nil))
    }
}

/// Transformer self-attention block (pre-norm, multi-head, optional 2D RoPE, GQA) in the
/// token-major layout. Mirrors the Eigen reference: RMSNorm -> Q/K/V projections -> RoPE ->
/// scaled dot-product attention over the board positions, with off-board keys masked out ->
/// output projection -> masked residual.
struct TokenAttentionBlock {
    let resultTensor: MPSGraphTensor

    init(_ ctx: TokenContext, sourceTensor: MPSGraphTensor, descriptor: SWTransformerAttentionBlockDesc) {
        let graph = ctx.graph
        let dataType = sourceTensor.dataType
        let numHeads = descriptor.numHeads
        let numKVHeads = descriptor.numKVHeads
        let qHeadDim = descriptor.qHeadDim
        let vHeadDim = descriptor.vHeadDim
        let seq = ctx.seqLen

        let normed = ctx.rmsNorm(sourceTensor, descriptor.preLN)

        // One multiplication computes Q, K and V: [N, (numHeads + numKVHeads) * qHeadDim + numKVHeads * vHeadDim].
        // The attention scale 1/sqrt(qHeadDim) is folded into the Q weights, which commutes with
        // RoPE since RoPE is a rotation. Scaling Q before Q K^T, rather than the scores after it,
        // keeps the FP16 scores away from overflow.
        let scale = Float32(1.0 / Double(qHeadDim).squareRoot())
        let qkvWeights = ctx.concatenatedWeights(
            [descriptor.qProj, descriptor.kProj, descriptor.vProj], dataType: dataType, scales: [scale, 1, 1])
        let qkv = ctx.matmul(normed, qkvWeights)
        let qWidth = numHeads * qHeadDim
        let kWidth = numKVHeads * qHeadDim
        let vWidth = numKVHeads * vHeadDim
        let split = graph.split(qkv, splitSizes: [qWidth as NSNumber, kWidth as NSNumber, vWidth as NSNumber], axis: 1, name: nil)
        var q = split[0]
        var k = split[1]
        let v = split[2]

        if descriptor.useRope {
            // Query head h uses the frequencies of KV head h * numKVHeads / numHeads (matches Eigen).
            // Without GQA that is KV head h, so Q and K share one pair of tables.
            let nnX = ctx.nnXLen.intValue
            let qTables = TokenAttentionBlock.makeRopeTables(
                graph, descriptor: descriptor, numHeads: numHeads, seq: seq, nnX: nnX, dataType: dataType,
                kvIndexForHead: { h in (h * numKVHeads) / numHeads })
            let kTables = numKVHeads == numHeads ? qTables : TokenAttentionBlock.makeRopeTables(
                graph, descriptor: descriptor, numHeads: numKVHeads, seq: seq, nnX: nnX, dataType: dataType,
                kvIndexForHead: { h in h })
            q = TokenAttentionBlock.applyRope(ctx, q, tables: qTables, numHeads: numHeads, headDim: qHeadDim)
            k = TokenAttentionBlock.applyRope(ctx, k, tables: kTables, numHeads: numKVHeads, headDim: qHeadDim)
        }

        // [N, heads * dim] -> [B, heads, seq, dim]
        func toHeads(_ x: MPSGraphTensor, heads: Int, dim: Int) -> MPSGraphTensor {
            let reshaped = graph.reshape(x, shape: [-1, seq as NSNumber, heads as NSNumber, dim as NSNumber], name: nil)
            return graph.transpose(reshaped, permutation: [0, 2, 1, 3], name: nil)
        }
        let qh = toHeads(q, heads: numHeads, dim: qHeadDim)
        var kh = toHeads(k, heads: numKVHeads, dim: qHeadDim)
        var vh = toHeads(v, heads: numKVHeads, dim: vHeadDim)
        if numKVHeads != numHeads {
            let groupSize = numHeads / numKVHeads
            kh = TokenAttentionBlock.repeatKVHeads(graph, kh, numKVHeads: numKVHeads, groupSize: groupSize)
            vh = TokenAttentionBlock.repeatKVHeads(graph, vh, numKVHeads: numKVHeads, groupSize: groupSize)
        }

        // Dot-product attention, with the scale already in Q. MPSGraph's fused
        // scaledDotProductAttention op (macOS 15+) measured no faster than this on M1 and M4 Max.
        let khT = graph.transpose(kh, permutation: [0, 1, 3, 2], name: nil)
        var scores = graph.matrixMultiplication(primary: qh, secondary: khT, name: nil)
        if let keyBias = ctx.keyBias {
            scores = graph.addition(scores, keyBias, name: nil)
        }
        let attn = graph.softMax(with: scores, axis: 3, name: nil)
        let attnOut = graph.matrixMultiplication(primary: attn, secondary: vh, name: nil)  // [B, heads, seq, vHeadDim]

        // [B, heads, seq, vHeadDim] -> [N, heads * vHeadDim]
        let outHeadsLast = graph.transpose(attnOut, permutation: [0, 2, 1, 3], name: nil)
        let outFlat = graph.reshape(outHeadsLast, shape: [-1, (numHeads * vHeadDim) as NSNumber], name: nil)

        let outWeights = ctx.concatenatedWeights([descriptor.outProj], dataType: dataType)
        let proj = ctx.matmul(outFlat, outWeights)
        resultTensor = graph.addition(sourceTensor, ctx.applyMask(proj), name: nil)
    }

    /// Repeat each KV head groupSize times consecutively along the head axis, so that query head h
    /// uses KV head h / groupSize as in the Eigen reference: [B, numKVHeads, seq, dim] ->
    /// [B, numKVHeads * groupSize, seq, dim]. Slice and concat avoids a broadcast with a dynamic
    /// batch dimension, which MPSGraph cannot infer and which hits an NDArray INT_MAX assertion.
    static func repeatKVHeads(_ graph: MPSGraph, _ x: MPSGraphTensor, numKVHeads: Int, groupSize: Int) -> MPSGraphTensor {
        var heads: [MPSGraphTensor] = []
        heads.reserveCapacity(numKVHeads * groupSize)
        for kv in 0..<numKVHeads {
            let head = graph.sliceTensor(x, dimension: 1, start: kv, length: 1, name: nil)
            for _ in 0..<groupSize {
                heads.append(head)
            }
        }
        return graph.concatTensors(heads, dimension: 1, name: nil)
    }

    /// Apply interleaved-pair RoPE to x [N, numHeads * headDim]. Each pair (x0, x1) becomes
    /// (x0 cos - x1 sin, x1 cos + x0 sin), computed as x * cosTable + swapPairs(x) * signedSinTable.
    static func applyRope(
        _ ctx: TokenContext, _ x: MPSGraphTensor, tables: (MPSGraphTensor, MPSGraphTensor),
        numHeads: Int, headDim: Int
    ) -> MPSGraphTensor {
        let graph = ctx.graph
        let width = numHeads * headDim
        let seq = ctx.seqLen
        let (cosTable, sinTable) = tables

        let x3 = graph.reshape(x, shape: [-1, seq as NSNumber, width as NSNumber], name: nil)
        let pairs = graph.reshape(x, shape: [-1, seq as NSNumber, (width / 2) as NSNumber, 2], name: nil)
        let swapped = graph.reshape(
            graph.reverse(pairs, axes: [3], name: nil), shape: [-1, seq as NSNumber, width as NSNumber], name: nil)
        let rotated = graph.addition(
            graph.multiplication(x3, cosTable, name: nil),
            graph.multiplication(swapped, sinTable, name: nil), name: nil)
        return graph.reshape(rotated, shape: [-1, width as NSNumber], name: nil)
    }

    /// RoPE tables [1, seq, numHeads * headDim]. Both elements of a pair share its cosine, and
    /// the sine is negated on the first element of each pair.
    static func makeRopeTables(
        _ graph: MPSGraph, descriptor: SWTransformerAttentionBlockDesc,
        numHeads: Int, seq: Int, nnX: Int, dataType: MPSDataType, kvIndexForHead: (Int) -> Int
    ) -> (MPSGraphTensor, MPSGraphTensor) {
        // desc.cpp validates that learnable-rope models always carry frequencies; without this check
        // a nil pointer would silently fall through to the fixed-theta branch with theta=0 (NaN tables).
        precondition(!descriptor.learnableRope || descriptor.ropeFreqs != nil,
                     "learnableRope requires ropeFreqs")
        let headDim = descriptor.qHeadDim
        let numPairs = headDim / 2
        let numPairsPerDim = numPairs / 2
        let dimHalf = headDim / 2
        let width = numHeads * headDim
        var cosBuf = [Float32](repeating: 0, count: seq * width)
        var sinBuf = [Float32](repeating: 0, count: seq * width)
        for xy in 0..<seq {
            let y = xy / nnX
            let x = xy % nnX
            for h in 0..<numHeads {
                let kvh = kvIndexForHead(h)
                for p in 0..<numPairs {
                    var angle: Float = 0
                    if descriptor.learnableRope, let freqs = descriptor.ropeFreqs {
                        let freqX = freqs[(kvh * numPairs + p) * 2 + 0]
                        let freqY = freqs[(kvh * numPairs + p) * 2 + 1]
                        angle = Float(x) * freqX + Float(y) * freqY
                    } else {
                        let theta = descriptor.ropeTheta
                        if p < numPairsPerDim {
                            let freq = 1.0 / powf(theta, Float(2 * p) / Float(dimHalf))
                            angle = Float(y) * freq
                        } else {
                            let pAdj = p - numPairsPerDim
                            let freq = 1.0 / powf(theta, Float(2 * pAdj) / Float(dimHalf))
                            angle = Float(x) * freq
                        }
                    }
                    let idx = xy * width + h * headDim + 2 * p
                    cosBuf[idx] = cosf(angle)
                    cosBuf[idx + 1] = cosf(angle)
                    sinBuf[idx] = -sinf(angle)
                    sinBuf[idx + 1] = sinf(angle)
                }
            }
        }
        let shape: [NSNumber] = [1, seq as NSNumber, width as NSNumber]
        return (graph.floatConstant(cosBuf, shape: shape, dataType: dataType),
                graph.floatConstant(sinBuf, shape: shape, dataType: dataType))
    }
}

/// Transformer feed-forward block (pre-norm, SwiGLU) in the token-major layout:
/// RMSNorm -> SiLU(linear1) * gate -> linear2 -> masked residual.
struct TokenFFNBlock {
    let resultTensor: MPSGraphTensor

    init(_ ctx: TokenContext, sourceTensor: MPSGraphTensor, descriptor: SWTransformerFFNBlockDesc) {
        // The C++ conversion layer throws for non-SwiGLU FFN models; this block only implements
        // the SwiGLU path, so fail loudly if that guard is ever bypassed.
        precondition(descriptor.useSwiGLU, "non-SwiGLU transformer FFN is not supported")
        let graph = ctx.graph
        let dataType = sourceTensor.dataType
        let ffnChannels = descriptor.ffnChannels

        let normed = ctx.rmsNorm(sourceTensor, descriptor.preLN)
        // One multiplication computes linear1 and the gate: [N, 2 * ffnChannels].
        let weights1 = ctx.concatenatedWeights([descriptor.linear1, descriptor.linearGate], dataType: dataType)
        let both = graph.split(ctx.matmul(normed, weights1), splitSizes: [ffnChannels as NSNumber, ffnChannels as NSNumber], axis: 1, name: nil)
        let hidden = graph.multiplication(graph.silu(tensor: both[0]), both[1], name: nil)
        let weights2 = ctx.concatenatedWeights([descriptor.linear2], dataType: dataType)
        let out = ctx.matmul(hidden, weights2)
        resultTensor = graph.addition(sourceTensor, ctx.applyMask(out), name: nil)
    }
}

/// Nested bottleneck residual block in the token-major layout, for blocks whose outer
/// convolutions are 1x1 and whose inner blocks all have token-major implementations.
struct TokenNestedBottleneckBlock {
    let resultTensor: MPSGraphTensor

    init(_ ctx: TokenContext, sourceTensor: MPSGraphTensor, descriptor: SWNestedBottleneckResidualBlockDesc) {
        let graph = ctx.graph
        let dataType = sourceTensor.dataType
        let preActivated = ActivationLayer(
            graph: graph, sourceTensor: ctx.batchNorm(sourceTensor, descriptor.preBN),
            activationKind: descriptor.preActivation).resultTensor
        var x = ctx.matmul(preActivated, ctx.conv1x1Weights(descriptor.preConv, dataType: dataType))
        x = TokenBlocks.apply(ctx, x, descriptor.blockDescriptors)
        let postActivated = ActivationLayer(
            graph: graph, sourceTensor: ctx.batchNorm(x, descriptor.postBN),
            activationKind: descriptor.postActivation).resultTensor
        let out = ctx.matmul(postActivated, ctx.conv1x1Weights(descriptor.postConv, dataType: dataType))
        resultTensor = graph.addition(sourceTensor, out, name: nil)
    }
}

struct TokenBlocks {
    /// Apply blocks that all satisfy TokenLayout.supports to token-major x.
    static func apply(_ ctx: TokenContext, _ x: MPSGraphTensor, _ blocks: [BlockDescriptor]) -> MPSGraphTensor {
        var x = x
        for block in blocks {
            switch block {
            case let attn as SWTransformerAttentionBlockDesc:
                x = TokenAttentionBlock(ctx, sourceTensor: x, descriptor: attn).resultTensor
            case let ffn as SWTransformerFFNBlockDesc:
                x = TokenFFNBlock(ctx, sourceTensor: x, descriptor: ffn).resultTensor
            case let nested as SWNestedBottleneckResidualBlockDesc:
                x = TokenNestedBottleneckBlock(ctx, sourceTensor: x, descriptor: nested).resultTensor
            default:
                fatalError("Block has no token-major implementation: \(type(of: block))")
            }
        }
        return x
    }
}

// MARK: - Block Implementations

/// A class that represents a Residual Block layer
class ResidualBlock {
    let resultTensor: MPSGraphTensor

    init(
        graph: MPSGraph,
        sourceTensor: MPSGraphTensor,
        maskTensor: MPSGraphTensor,
        descriptor: SWResidualBlockDesc,
        nnXLen: NSNumber,
        nnYLen: NSNumber,
        optimizeIdentityMask: Bool = false
    ) {
        let preBN = BatchNormLayer(
            graph: graph,
            sourceTensor: sourceTensor,
            maskTensor: maskTensor,
            descriptor: descriptor.preBN,
            nnXLen: nnXLen,
            nnYLen: nnYLen,
            optimizeIdentityMask: optimizeIdentityMask)

        let preActivation = ActivationLayer(
            graph: graph,
            sourceTensor: preBN.resultTensor,
            activationKind: descriptor.preActivation)

        let regularConv = ConvLayer(
            graph: graph,
            sourceTensor: preActivation.resultTensor,
            descriptor: descriptor.regularConv,
            nnXLen: nnXLen,
            nnYLen: nnYLen)

        let midBN = BatchNormLayer(
            graph: graph,
            sourceTensor: regularConv.resultTensor,
            maskTensor: maskTensor,
            descriptor: descriptor.midBN,
            nnXLen: nnXLen,
            nnYLen: nnYLen,
            optimizeIdentityMask: optimizeIdentityMask)

        let midActivation = ActivationLayer(
            graph: graph,
            sourceTensor: midBN.resultTensor,
            activationKind: descriptor.midActivation)

        let finalConv = ConvLayer(
            graph: graph,
            sourceTensor: midActivation.resultTensor,
            descriptor: descriptor.finalConv,
            nnXLen: nnXLen,
            nnYLen: nnYLen)

        resultTensor = graph.addition(
            sourceTensor,
            finalConv.resultTensor,
            name: nil)

        assert(resultTensor.shape?.count == 4)
    }
}

/// A class representing a residual block with global pooling
class GlobalPoolingResidualBlock {
    let resultTensor: MPSGraphTensor

    init(
        graph: MPSGraph,
        sourceTensor: MPSGraphTensor,
        maskTensor: MPSGraphTensor,
        maskSumTensor: MPSGraphTensor,
        maskSumSqrtS14M01Tensor: MPSGraphTensor,
        descriptor: SWGlobalPoolingResidualBlockDesc,
        nnXLen: NSNumber,
        nnYLen: NSNumber,
        optimizeIdentityMask: Bool = false
    ) {
        let maskSum = MaskSumLayer(tensor: maskSumTensor)
        let maskSumSqrtS14M01 = MaskSumSqrtS14M01Layer(tensor: maskSumSqrtS14M01Tensor)

        let preBN = BatchNormLayer(
            graph: graph,
            sourceTensor: sourceTensor,
            maskTensor: maskTensor,
            descriptor: descriptor.preBN,
            nnXLen: nnXLen,
            nnYLen: nnYLen,
            optimizeIdentityMask: optimizeIdentityMask)

        let preActivation = ActivationLayer(
            graph: graph,
            sourceTensor: preBN.resultTensor,
            activationKind: descriptor.preActivation)

        let regularConv = ConvLayer(
            graph: graph,
            sourceTensor: preActivation.resultTensor,
            descriptor: descriptor.regularConv,
            nnXLen: nnXLen,
            nnYLen: nnYLen)

        let gpoolConv = ConvLayer(
            graph: graph,
            sourceTensor: preActivation.resultTensor,
            descriptor: descriptor.gpoolConv,
            nnXLen: nnXLen,
            nnYLen: nnYLen)

        let gpoolBN = BatchNormLayer(
            graph: graph,
            sourceTensor: gpoolConv.resultTensor,
            maskTensor: maskTensor,
            descriptor: descriptor.gpoolBN,
            nnXLen: nnXLen,
            nnYLen: nnYLen,
            optimizeIdentityMask: optimizeIdentityMask)

        let gpoolActivation = ActivationLayer(
            graph: graph,
            sourceTensor: gpoolBN.resultTensor,
            activationKind: descriptor.gpoolActivation)

        let gpoolConcat = GlobalPoolingLayer(
            graph: graph,
            sourceTensor: gpoolActivation.resultTensor,
            maskTensor: maskTensor,
            maskSumTensor: maskSum.tensor,
            maskSumSqrtS14M01Tensor: maskSumSqrtS14M01.tensor,
            optimizeIdentityMask: optimizeIdentityMask)

        assert(gpoolConcat.resultTensor.shape?[1] == descriptor.gpoolToBiasMul.inChannels)

        let gpoolToBiasMul = MatMulLayer(
            graph: graph,
            descriptor: descriptor.gpoolToBiasMul,
            sourceTensor: gpoolConcat.resultTensor)

        let added = AddNCBiasLayer(
            graph: graph,
            sourceTensor: regularConv.resultTensor,
            biasTensor: gpoolToBiasMul.resultTensor,
            nnXLen: nnXLen,
            nnYLen: nnYLen,
            numChannels: descriptor.gpoolToBiasMul.outChannels)

        let midBN = BatchNormLayer(
            graph: graph,
            sourceTensor: added.resultTensor,
            maskTensor: maskTensor,
            descriptor: descriptor.midBN,
            nnXLen: nnXLen,
            nnYLen: nnYLen,
            optimizeIdentityMask: optimizeIdentityMask)

        let midActivation = ActivationLayer(
            graph: graph,
            sourceTensor: midBN.resultTensor,
            activationKind: descriptor.midActivation)

        let finalConv = ConvLayer(
            graph: graph,
            sourceTensor: midActivation.resultTensor,
            descriptor: descriptor.finalConv,
            nnXLen: nnXLen,
            nnYLen: nnYLen)

        resultTensor = graph.addition(
            sourceTensor,
            finalConv.resultTensor,
            name: nil)

        assert(resultTensor.shape?.count == 4)
    }
}

/// A structure that represents a block stack
struct BlockStack {
    let resultTensor: MPSGraphTensor

    init(
        graph: MPSGraph,
        sourceTensor: MPSGraphTensor,
        maskTensor: MPSGraphTensor,
        maskSumTensor: MPSGraphTensor,
        maskSumSqrtS14M01Tensor: MPSGraphTensor,
        blockDescriptors: [BlockDescriptor],
        nnXLen: NSNumber,
        nnYLen: NSNumber,
        optimizeIdentityMask: Bool = false
    ) {
        var x = sourceTensor
        var tokenContext: TokenContext? = nil
        var i = 0
        while i < blockDescriptors.count {
            // A run of consecutive blocks with token-major implementations converts layouts only at its ends.
            var runEnd = i
            while runEnd < blockDescriptors.count && TokenLayout.supports(blockDescriptors[runEnd]) {
                runEnd += 1
            }
            if runEnd > i {
                if tokenContext == nil {
                    tokenContext = TokenContext(
                        graph: graph, maskTensor: maskTensor, nnXLen: nnXLen, nnYLen: nnYLen,
                        optimizeIdentityMask: optimizeIdentityMask)
                }
                let tokens = TokenLayout.fromNCHW(graph, x)
                let out = TokenBlocks.apply(tokenContext!, tokens, Array(blockDescriptors[i..<runEnd]))
                x = TokenLayout.toNCHW(graph, out, nnXLen: nnXLen, nnYLen: nnYLen)
                i = runEnd
                continue
            }

            switch blockDescriptors[i] {
            case let globalPoolingDescriptor as SWGlobalPoolingResidualBlockDesc:
                x = GlobalPoolingResidualBlock(
                    graph: graph,
                    sourceTensor: x,
                    maskTensor: maskTensor,
                    maskSumTensor: maskSumTensor,
                    maskSumSqrtS14M01Tensor: maskSumSqrtS14M01Tensor,
                    descriptor: globalPoolingDescriptor,
                    nnXLen: nnXLen,
                    nnYLen: nnYLen,
                    optimizeIdentityMask: optimizeIdentityMask).resultTensor
            case let nestedBottleneckDescriptor as SWNestedBottleneckResidualBlockDesc:
                x = NestedBottleneckResidualBlock(
                    graph: graph,
                    sourceTensor: x,
                    maskTensor: maskTensor,
                    maskSumTensor: maskSumTensor,
                    maskSumSqrtS14M01Tensor: maskSumSqrtS14M01Tensor,
                    descriptor: nestedBottleneckDescriptor,
                    nnXLen: nnXLen,
                    nnYLen: nnYLen,
                    optimizeIdentityMask: optimizeIdentityMask).resultTensor
            case let residualBlockDescriptor as SWResidualBlockDesc:
                x = ResidualBlock(
                    graph: graph,
                    sourceTensor: x,
                    maskTensor: maskTensor,
                    descriptor: residualBlockDescriptor,
                    nnXLen: nnXLen,
                    nnYLen: nnYLen,
                    optimizeIdentityMask: optimizeIdentityMask).resultTensor
            default:
                // Every BlockDescriptor subclass the C++ conversion layer can enqueue is handled
                // above or by TokenLayout.supports. Silently passing the input through would skip
                // a block and corrupt outputs.
                fatalError("Unhandled block descriptor type: \(type(of: blockDescriptors[i]))")
            }
            i += 1
        }
        resultTensor = x
    }
}

/// A structure that represents a nested bottleneck residual block
struct NestedBottleneckResidualBlock {
    let resultTensor: MPSGraphTensor

    init(
        graph: MPSGraph,
        sourceTensor: MPSGraphTensor,
        maskTensor: MPSGraphTensor,
        maskSumTensor: MPSGraphTensor,
        maskSumSqrtS14M01Tensor: MPSGraphTensor,
        descriptor: SWNestedBottleneckResidualBlockDesc,
        nnXLen: NSNumber,
        nnYLen: NSNumber,
        optimizeIdentityMask: Bool = false
    ) {
        let preBN = BatchNormLayer(
            graph: graph,
            sourceTensor: sourceTensor,
            maskTensor: maskTensor,
            descriptor: descriptor.preBN,
            nnXLen: nnXLen,
            nnYLen: nnYLen,
            optimizeIdentityMask: optimizeIdentityMask)

        let preActivation = ActivationLayer(
            graph: graph,
            sourceTensor: preBN.resultTensor,
            activationKind: descriptor.preActivation)

        let preConv = ConvLayer(
            graph: graph,
            sourceTensor: preActivation.resultTensor,
            descriptor: descriptor.preConv,
            nnXLen: nnXLen,
            nnYLen: nnYLen)

        let blocks = BlockStack(
            graph: graph,
            sourceTensor: preConv.resultTensor,
            maskTensor: maskTensor,
            maskSumTensor: maskSumTensor,
            maskSumSqrtS14M01Tensor: maskSumSqrtS14M01Tensor,
            blockDescriptors: descriptor.blockDescriptors,
            nnXLen: nnXLen,
            nnYLen: nnYLen,
            optimizeIdentityMask: optimizeIdentityMask)

        let postBN = BatchNormLayer(
            graph: graph,
            sourceTensor: blocks.resultTensor,
            maskTensor: maskTensor,
            descriptor: descriptor.postBN,
            nnXLen: nnXLen,
            nnYLen: nnYLen,
            optimizeIdentityMask: optimizeIdentityMask)

        let postActivation = ActivationLayer(
            graph: graph,
            sourceTensor: postBN.resultTensor,
            activationKind: descriptor.postActivation)

        let postConv = ConvLayer(
            graph: graph,
            sourceTensor: postActivation.resultTensor,
            descriptor: descriptor.postConv,
            nnXLen: nnXLen,
            nnYLen: nnYLen)

        resultTensor = graph.addition(
            sourceTensor,
            postConv.resultTensor,
            name: nil)

        assert(resultTensor.shape?.count == 4)
    }
}

// MARK: - SGF Metadata Encoder

/// Class representing the description of the SGF Metadata Encoder.
public class SWSGFMetadataEncoderDesc {
    let version: Int
    let numInputMetaChannels: Int
    let mul1: SWMatMulLayerDesc
    let bias1: SWMatBiasLayerDesc
    let act1: ActivationKind
    let mul2: SWMatMulLayerDesc
    let bias2: SWMatBiasLayerDesc
    let act2: ActivationKind
    let mul3: SWMatMulLayerDesc

    init(
        version: Int,
        numInputMetaChannels: Int,
        mul1: SWMatMulLayerDesc,
        bias1: SWMatBiasLayerDesc,
        act1: ActivationKind,
        mul2: SWMatMulLayerDesc,
        bias2: SWMatBiasLayerDesc,
        act2: ActivationKind,
        mul3: SWMatMulLayerDesc
    ) {
        self.version = version
        self.numInputMetaChannels = numInputMetaChannels
        self.mul1 = mul1
        self.bias1 = bias1
        self.act1 = act1
        self.mul2 = mul2
        self.bias2 = bias2
        self.act2 = act2
        self.mul3 = mul3
    }
}

public func createSWSGFMetadataEncoderDesc(
    version: Int32,
    numInputMetaChannels: Int32,
    mul1: SWMatMulLayerDesc,
    bias1: SWMatBiasLayerDesc,
    act1: ActivationKind,
    mul2: SWMatMulLayerDesc,
    bias2: SWMatBiasLayerDesc,
    act2: ActivationKind,
    mul3: SWMatMulLayerDesc
) -> SWSGFMetadataEncoderDesc? {
    return SWSGFMetadataEncoderDesc(
        version: Int(version),
        numInputMetaChannels: Int(numInputMetaChannels),
        mul1: mul1,
        bias1: bias1,
        act1: act1,
        mul2: mul2,
        bias2: bias2,
        act2: act2,
        mul3: mul3)
}

/// A class that encodes SGF metadata.
class SGFMetadataEncoder {
    let resultTensor: MPSGraphTensor

    init(
        graph: MPSGraph,
        descriptor: SWSGFMetadataEncoderDesc,
        sourceTensor: MPSGraphTensor
    ) {
        let mul1 = MatMulLayer(
            graph: graph,
            descriptor: descriptor.mul1,
            sourceTensor: sourceTensor)

        let bias1 = MatBiasLayer(
            graph: graph,
            descriptor: descriptor.bias1,
            sourceTensor: mul1.resultTensor)

        let act1 = ActivationLayer(
            graph: graph,
            sourceTensor: bias1.resultTensor,
            activationKind: descriptor.act1)

        let mul2 = MatMulLayer(
            graph: graph,
            descriptor: descriptor.mul2,
            sourceTensor: act1.resultTensor)

        let bias2 = MatBiasLayer(
            graph: graph,
            descriptor: descriptor.bias2,
            sourceTensor: mul2.resultTensor)

        let act2 = ActivationLayer(
            graph: graph,
            sourceTensor: bias2.resultTensor,
            activationKind: descriptor.act2)

        let mul3 = MatMulLayer(
            graph: graph,
            descriptor: descriptor.mul3,
            sourceTensor: act2.resultTensor)

        resultTensor = mul3.resultTensor

        assert(resultTensor.shape?.count == 2)
    }
}

// MARK: - Trunk

/// Trunk-tip normalization kind, mirroring desc.h TRUNK_NORM_KIND_* (the value is serialized in the model).
let TRUNK_NORM_KIND_STANDARD = 0  // BatchNorm or BiasMask (existing)
let TRUNK_NORM_KIND_RMSNORM = 1   // RMSNorm

/// A class that describes a trunk for a neural network
public class SWTrunkDesc {
    let version: Int
    let trunkNumChannels: NSNumber
    let midNumChannels: NSNumber
    let regularNumChannels: NSNumber
    let gpoolNumChannels: NSNumber
    let initialConv: SWConvLayerDesc
    let initialMatMul: SWMatMulLayerDesc
    let sgfMetadataEncoder: SWSGFMetadataEncoderDesc?
    let blockDescriptors: [BlockDescriptor]
    let trunkNormKind: Int
    let trunkTipBN: SWBatchNormLayerDesc
    let trunkTipRMSNorm: SWRMSNormLayerDesc
    let trunkTipActivation: ActivationKind

    init(
        version: Int,
        trunkNumChannels: NSNumber,
        midNumChannels: NSNumber,
        regularNumChannels: NSNumber,
        gpoolNumChannels: NSNumber,
        initialConv: SWConvLayerDesc,
        initialMatMul: SWMatMulLayerDesc,
        sgfMetadataEncoder: SWSGFMetadataEncoderDesc?,
        blockDescriptors: [BlockDescriptor],
        trunkNormKind: Int,
        trunkTipBN: SWBatchNormLayerDesc,
        trunkTipRMSNorm: SWRMSNormLayerDesc,
        trunkTipActivation: ActivationKind
    ) {
        self.version = version
        self.trunkNumChannels = trunkNumChannels
        self.midNumChannels = midNumChannels
        self.regularNumChannels = regularNumChannels
        self.gpoolNumChannels = gpoolNumChannels
        self.initialConv = initialConv
        self.initialMatMul = initialMatMul
        self.sgfMetadataEncoder = sgfMetadataEncoder
        self.blockDescriptors = blockDescriptors
        self.trunkNormKind = trunkNormKind
        self.trunkTipBN = trunkTipBN
        self.trunkTipRMSNorm = trunkTipRMSNorm
        self.trunkTipActivation = trunkTipActivation
    }
}

public func createSWTrunkDesc(
    version: Int32,
    trunkNumChannels: Int32,
    midNumChannels: Int32,
    regularNumChannels: Int32,
    gpoolNumChannels: Int32,
    initialConv: SWConvLayerDesc,
    initialMatMul: SWMatMulLayerDesc,
    sgfMetadataEncoder: SWSGFMetadataEncoderDesc?,
    blockDescriptors: [BlockDescriptor],
    trunkNormKind: Int32,
    trunkTipBN: SWBatchNormLayerDesc,
    trunkTipRMSNorm: SWRMSNormLayerDesc,
    trunkTipActivation: ActivationKind
) -> SWTrunkDesc {
    return SWTrunkDesc(
        version: Int(version),
        trunkNumChannels: trunkNumChannels as NSNumber,
        midNumChannels: midNumChannels as NSNumber,
        regularNumChannels: regularNumChannels as NSNumber,
        gpoolNumChannels: gpoolNumChannels as NSNumber,
        initialConv: initialConv,
        initialMatMul: initialMatMul,
        sgfMetadataEncoder: sgfMetadataEncoder,
        blockDescriptors: blockDescriptors,
        trunkNormKind: Int(trunkNormKind),
        trunkTipBN: trunkTipBN,
        trunkTipRMSNorm: trunkTipRMSNorm,
        trunkTipActivation: trunkTipActivation)
}

/// A structure representing a ResNet trunk for a neural network
struct Trunk {
    let resultTensor: MPSGraphTensor

    static func getBlockSourceTensor(
        graph: MPSGraph,
        descriptor: SWSGFMetadataEncoderDesc?,
        initialAdd: AddNCBiasLayer,
        inputMetaTensor: MPSGraphTensor?,
        nnXLen: NSNumber,
        nnYLen: NSNumber,
        numChannels: NSNumber
    ) -> MPSGraphTensor {
        var blockSourceTensor: MPSGraphTensor

        if let inputMetaTensor,
            let descriptor, descriptor.numInputMetaChannels > 0
        {
            let encoded = SGFMetadataEncoder(
                graph: graph,
                descriptor: descriptor,
                sourceTensor: inputMetaTensor)

            let encodedAdd = AddNCBiasLayer(
                graph: graph,
                sourceTensor: initialAdd.resultTensor,
                biasTensor: encoded.resultTensor,
                nnXLen: nnXLen,
                nnYLen: nnYLen,
                numChannels: numChannels)

            blockSourceTensor = encodedAdd.resultTensor
        } else {
            blockSourceTensor = initialAdd.resultTensor
        }

        return blockSourceTensor
    }

    init(
        graph: MPSGraph,
        descriptor: SWTrunkDesc,
        inputTensor: MPSGraphTensor,
        inputGlobalTensor: MPSGraphTensor,
        inputMetaTensor: MPSGraphTensor?,
        maskTensor: MPSGraphTensor,
        maskSumTensor: MPSGraphTensor,
        maskSumSqrtS14M01Tensor: MPSGraphTensor,
        nnXLen: NSNumber,
        nnYLen: NSNumber,
        optimizeIdentityMask: Bool = false
    ) {
        let initialConv = ConvLayer(
            graph: graph,
            sourceTensor: inputTensor,
            descriptor: descriptor.initialConv,
            nnXLen: nnXLen,
            nnYLen: nnYLen)

        let initialMatMul = MatMulLayer(
            graph: graph,
            descriptor: descriptor.initialMatMul,
            sourceTensor: inputGlobalTensor)

        let initialAdd = AddNCBiasLayer(
            graph: graph,
            sourceTensor: initialConv.resultTensor,
            biasTensor: initialMatMul.resultTensor,
            nnXLen: nnXLen,
            nnYLen: nnYLen,
            numChannels: descriptor.initialMatMul.outChannels)

        let blockSourceTensor = Trunk.getBlockSourceTensor(
            graph: graph,
            descriptor: descriptor.sgfMetadataEncoder,
            initialAdd: initialAdd,
            inputMetaTensor: inputMetaTensor,
            nnXLen: nnXLen,
            nnYLen: nnYLen,
            numChannels: descriptor.initialMatMul.outChannels)

        let blocks = BlockStack(
            graph: graph,
            sourceTensor: blockSourceTensor,
            maskTensor: maskTensor,
            maskSumTensor: maskSumTensor,
            maskSumSqrtS14M01Tensor: maskSumSqrtS14M01Tensor,
            blockDescriptors: descriptor.blockDescriptors,
            nnXLen: nnXLen,
            nnYLen: nnYLen,
            optimizeIdentityMask: optimizeIdentityMask)

        // RMSNorm trunk tip uses a fused activation; standard uses BatchNorm followed by a separate activation.
        if descriptor.trunkNormKind == TRUNK_NORM_KIND_RMSNORM {
            let trunkTipRMSNorm = TrunkRMSNormLayer(
                graph: graph,
                sourceTensor: blocks.resultTensor,
                maskTensor: maskTensor,
                descriptor: descriptor.trunkTipRMSNorm,
                activationKind: descriptor.trunkTipActivation)

            resultTensor = trunkTipRMSNorm.resultTensor
        } else {
            let trunkTipBN = BatchNormLayer(
                graph: graph,
                sourceTensor: blocks.resultTensor,
                maskTensor: maskTensor,
                descriptor: descriptor.trunkTipBN,
                nnXLen: nnXLen,
                nnYLen: nnYLen,
                optimizeIdentityMask: optimizeIdentityMask)

            let trunkTipActivation = ActivationLayer(
                graph: graph,
                sourceTensor: trunkTipBN.resultTensor,
                activationKind: descriptor.trunkTipActivation)

            resultTensor = trunkTipActivation.resultTensor
        }

        assert(resultTensor.shape?.count == 4)
    }
}

// MARK: - Policy Head

/// A class that describes a policy head for a neural network
public struct SWPolicyHeadDesc {
    let version: Int
    let p1Conv: SWConvLayerDesc
    let g1Conv: SWConvLayerDesc
    let g1BN: SWBatchNormLayerDesc
    let g1Activation: ActivationKind
    let gpoolToBiasMul: SWMatMulLayerDesc
    let p1BN: SWBatchNormLayerDesc
    let p1Activation: ActivationKind
    let p2Conv: SWConvLayerDesc
    let gpoolToPassMul: SWMatMulLayerDesc
    let gpoolToPassBias: SWMatBiasLayerDesc?
    let passActivation: ActivationKind?
    let gpoolToPassMul2: SWMatMulLayerDesc?

    init(
        version: Int,
        p1Conv: SWConvLayerDesc,
        g1Conv: SWConvLayerDesc,
        g1BN: SWBatchNormLayerDesc,
        g1Activation: ActivationKind,
        gpoolToBiasMul: SWMatMulLayerDesc,
        p1BN: SWBatchNormLayerDesc,
        p1Activation: ActivationKind,
        p2Conv: SWConvLayerDesc,
        gpoolToPassMul: SWMatMulLayerDesc,
        gpoolToPassBias: SWMatBiasLayerDesc?,
        passActivation: ActivationKind?,
        gpoolToPassMul2: SWMatMulLayerDesc?
    ) {
        self.version = version
        self.p1Conv = p1Conv
        self.g1Conv = g1Conv
        self.g1BN = g1BN
        self.g1Activation = g1Activation
        self.gpoolToBiasMul = gpoolToBiasMul
        self.p1BN = p1BN
        self.p1Activation = p1Activation
        self.p2Conv = p2Conv
        self.gpoolToPassMul = gpoolToPassMul
        self.gpoolToPassBias = gpoolToPassBias
        self.passActivation = passActivation
        self.gpoolToPassMul2 = gpoolToPassMul2

        assert(
            (version >= 15)
                || ((gpoolToPassBias == nil) && (passActivation == nil) && (gpoolToPassMul2 == nil))
        )
        assert(
            (version < 15)
                || ((gpoolToPassBias != nil) && (passActivation != nil) && (gpoolToPassMul2 != nil))
        )
    }
}

public func createSWPolicyHeadDesc(
    version: Int32,
    p1Conv: SWConvLayerDesc,
    g1Conv: SWConvLayerDesc,
    g1BN: SWBatchNormLayerDesc,
    g1Activation: ActivationKind,
    gpoolToBiasMul: SWMatMulLayerDesc,
    p1BN: SWBatchNormLayerDesc,
    p1Activation: ActivationKind,
    p2Conv: SWConvLayerDesc,
    gpoolToPassMul: SWMatMulLayerDesc,
    gpoolToPassBias: SWMatBiasLayerDesc,
    passActivation: ActivationKind,
    gpoolToPassMul2: SWMatMulLayerDesc
) -> SWPolicyHeadDesc {
    if version >= 15 {
        return SWPolicyHeadDesc(
            version: Int(version),
            p1Conv: p1Conv,
            g1Conv: g1Conv,
            g1BN: g1BN,
            g1Activation: g1Activation,
            gpoolToBiasMul: gpoolToBiasMul,
            p1BN: p1BN,
            p1Activation: p1Activation,
            p2Conv: p2Conv,
            gpoolToPassMul: gpoolToPassMul,
            gpoolToPassBias: gpoolToPassBias,
            passActivation: passActivation,
            gpoolToPassMul2: gpoolToPassMul2)
    } else {
        return SWPolicyHeadDesc(
            version: Int(version),
            p1Conv: p1Conv,
            g1Conv: g1Conv,
            g1BN: g1BN,
            g1Activation: g1Activation,
            gpoolToBiasMul: gpoolToBiasMul,
            p1BN: p1BN,
            p1Activation: p1Activation,
            p2Conv: p2Conv,
            gpoolToPassMul: gpoolToPassMul,
            gpoolToPassBias: nil,
            passActivation: nil,
            gpoolToPassMul2: nil)
    }
}

/// A structure that represents a policy head of a neural network.
struct PolicyHead {
    let policyTensor: MPSGraphTensor
    let policyPassTensor: MPSGraphTensor

    init(
        graph: MPSGraph,
        descriptor: SWPolicyHeadDesc,
        sourceTensor: MPSGraphTensor,
        maskTensor: MPSGraphTensor,
        maskSumTensor: MPSGraphTensor,
        maskSumSqrtS14M01Tensor: MPSGraphTensor,
        nnXLen: NSNumber,
        nnYLen: NSNumber,
        optimizeIdentityMask: Bool = false
    ) {
        let p1Conv = ConvLayer(
            graph: graph,
            sourceTensor: sourceTensor,
            descriptor: descriptor.p1Conv,
            nnXLen: nnXLen,
            nnYLen: nnYLen)

        let g1Conv = ConvLayer(
            graph: graph,
            sourceTensor: sourceTensor,
            descriptor: descriptor.g1Conv,
            nnXLen: nnXLen,
            nnYLen: nnYLen)

        let g1BN = BatchNormLayer(
            graph: graph,
            sourceTensor: g1Conv.resultTensor,
            maskTensor: maskTensor,
            descriptor: descriptor.g1BN,
            nnXLen: nnXLen,
            nnYLen: nnYLen,
            optimizeIdentityMask: optimizeIdentityMask)

        let g1Activation = ActivationLayer(
            graph: graph,
            sourceTensor: g1BN.resultTensor,
            activationKind: descriptor.g1Activation)

        let g1Concat = GlobalPoolingLayer(
            graph: graph,
            sourceTensor: g1Activation.resultTensor,
            maskTensor: maskTensor,
            maskSumTensor: maskSumTensor,
            maskSumSqrtS14M01Tensor: maskSumSqrtS14M01Tensor,
            optimizeIdentityMask: optimizeIdentityMask)

        assert(g1Concat.resultTensor.shape?[1] == descriptor.gpoolToBiasMul.inChannels)

        let gpoolToBiasMul = MatMulLayer(
            graph: graph,
            descriptor: descriptor.gpoolToBiasMul,
            sourceTensor: g1Concat.resultTensor)

        let added = AddNCBiasLayer(
            graph: graph,
            sourceTensor: p1Conv.resultTensor,
            biasTensor: gpoolToBiasMul.resultTensor,
            nnXLen: nnXLen,
            nnYLen: nnYLen,
            numChannels: descriptor.gpoolToBiasMul.outChannels)

        let p1BN = BatchNormLayer(
            graph: graph,
            sourceTensor: added.resultTensor,
            maskTensor: maskTensor,
            descriptor: descriptor.p1BN,
            nnXLen: nnXLen,
            nnYLen: nnYLen,
            optimizeIdentityMask: optimizeIdentityMask)

        let p1Activation = ActivationLayer(
            graph: graph,
            sourceTensor: p1BN.resultTensor,
            activationKind: descriptor.p1Activation)

        let p2Conv = ConvLayer(
            graph: graph,
            sourceTensor: p1Activation.resultTensor,
            descriptor: descriptor.p2Conv,
            nnXLen: nnXLen,
            nnYLen: nnYLen)

        policyTensor = p2Conv.resultTensor

        assert(g1Concat.resultTensor.shape?[1] == descriptor.gpoolToPassMul.inChannels)

        let gpoolToPassMul = MatMulLayer(
            graph: graph,
            descriptor: descriptor.gpoolToPassMul,
            sourceTensor: g1Concat.resultTensor)

        if let gpoolToPassBias = descriptor.gpoolToPassBias,
            let passActivation = descriptor.passActivation,
            let gpoolToPassMul2 = descriptor.gpoolToPassMul2
        {
            assert(descriptor.version >= 15)

            let gpoolToPassBiasLayer = MatBiasLayer(
                graph: graph,
                descriptor: gpoolToPassBias,
                sourceTensor: gpoolToPassMul.resultTensor)

            let passActivationLayer = ActivationLayer(
                graph: graph,
                sourceTensor: gpoolToPassBiasLayer.resultTensor,
                activationKind: passActivation)

            let gpoolToPassMul2Layer = MatMulLayer(
                graph: graph,
                descriptor: gpoolToPassMul2,
                sourceTensor: passActivationLayer.resultTensor)

            policyPassTensor = gpoolToPassMul2Layer.resultTensor
        } else {
            assert(descriptor.version < 15)
            policyPassTensor = gpoolToPassMul.resultTensor
        }

        assert(policyTensor.shape?.count == 4)
        assert(policyPassTensor.shape?.count == 2)
    }
}

// MARK: - Value Head

/// A struct that describes the value head of a neural network
public struct SWValueHeadDesc {
    let version: Int
    let v1Conv: SWConvLayerDesc
    let v1BN: SWBatchNormLayerDesc
    let v1Activation: ActivationKind
    let v2Mul: SWMatMulLayerDesc
    let v2Bias: SWMatBiasLayerDesc
    let v2Activation: ActivationKind
    let v3Mul: SWMatMulLayerDesc
    let v3Bias: SWMatBiasLayerDesc
    let sv3Mul: SWMatMulLayerDesc
    let sv3Bias: SWMatBiasLayerDesc
    let vOwnershipConv: SWConvLayerDesc

    init(
        version: Int,
        v1Conv: SWConvLayerDesc,
        v1BN: SWBatchNormLayerDesc,
        v1Activation: ActivationKind,
        v2Mul: SWMatMulLayerDesc,
        v2Bias: SWMatBiasLayerDesc,
        v2Activation: ActivationKind,
        v3Mul: SWMatMulLayerDesc,
        v3Bias: SWMatBiasLayerDesc,
        sv3Mul: SWMatMulLayerDesc,
        sv3Bias: SWMatBiasLayerDesc,
        vOwnershipConv: SWConvLayerDesc
    ) {
        self.version = version
        self.v1Conv = v1Conv
        self.v1BN = v1BN
        self.v1Activation = v1Activation
        self.v2Mul = v2Mul
        self.v2Bias = v2Bias
        self.v2Activation = v2Activation
        self.v3Mul = v3Mul
        self.v3Bias = v3Bias
        self.sv3Mul = sv3Mul
        self.sv3Bias = sv3Bias
        self.vOwnershipConv = vOwnershipConv
    }
}

public func createSWValueHeadDesc(
    version: Int32,
    v1Conv: SWConvLayerDesc,
    v1BN: SWBatchNormLayerDesc,
    v1Activation: ActivationKind,
    v2Mul: SWMatMulLayerDesc,
    v2Bias: SWMatBiasLayerDesc,
    v2Activation: ActivationKind,
    v3Mul: SWMatMulLayerDesc,
    v3Bias: SWMatBiasLayerDesc,
    sv3Mul: SWMatMulLayerDesc,
    sv3Bias: SWMatBiasLayerDesc,
    vOwnershipConv: SWConvLayerDesc
) -> SWValueHeadDesc {
    return SWValueHeadDesc(
        version: Int(version),
        v1Conv: v1Conv,
        v1BN: v1BN,
        v1Activation: v1Activation,
        v2Mul: v2Mul,
        v2Bias: v2Bias,
        v2Activation: v2Activation,
        v3Mul: v3Mul,
        v3Bias: v3Bias,
        sv3Mul: sv3Mul,
        sv3Bias: sv3Bias,
        vOwnershipConv: vOwnershipConv)
}

/// A structure that creates a value head for the neural network
struct ValueHead {
    let valueTensor: MPSGraphTensor
    let scoreValueTensor: MPSGraphTensor
    let ownershipTensor: MPSGraphTensor

    init(
        graph: MPSGraph,
        descriptor: SWValueHeadDesc,
        sourceTensor: MPSGraphTensor,
        maskTensor: MPSGraphTensor,
        maskSumTensor: MPSGraphTensor,
        maskSumSqrtS14M01Tensor: MPSGraphTensor,
        maskSumSqrtS14M01SquareS01Tensor: MPSGraphTensor,
        nnXLen: NSNumber,
        nnYLen: NSNumber,
        optimizeIdentityMask: Bool = false
    ) {
        let v1Conv = ConvLayer(
            graph: graph,
            sourceTensor: sourceTensor,
            descriptor: descriptor.v1Conv,
            nnXLen: nnXLen,
            nnYLen: nnYLen)

        let v1BN = BatchNormLayer(
            graph: graph,
            sourceTensor: v1Conv.resultTensor,
            maskTensor: maskTensor,
            descriptor: descriptor.v1BN,
            nnXLen: nnXLen,
            nnYLen: nnYLen,
            optimizeIdentityMask: optimizeIdentityMask)

        let v1Activation = ActivationLayer(
            graph: graph,
            sourceTensor: v1BN.resultTensor,
            activationKind: descriptor.v1Activation)

        let v1Mean =
            GlobalPoolingValueLayer(
                graph: graph,
                sourceTensor: v1Activation.resultTensor,
                maskSumTensor: maskSumTensor,
                maskSumSqrtS14M01Tensor: maskSumSqrtS14M01Tensor,
                maskSumSqrtS14M01SquareS01Tensor: maskSumSqrtS14M01SquareS01Tensor)

        assert(v1Mean.resultTensor.shape?[1] == descriptor.v2Mul.inChannels)

        let v2Mul = MatMulLayer(
            graph: graph,
            descriptor: descriptor.v2Mul,
            sourceTensor: v1Mean.resultTensor)

        let v2Bias = MatBiasLayer(
            graph: graph,
            descriptor: descriptor.v2Bias,
            sourceTensor: v2Mul.resultTensor)

        let v2Activation = ActivationLayer(
            graph: graph,
            sourceTensor: v2Bias.resultTensor,
            activationKind: descriptor.v2Activation)

        let v3Mul = MatMulLayer(
            graph: graph,
            descriptor: descriptor.v3Mul,
            sourceTensor: v2Activation.resultTensor)

        let v3Bias = MatBiasLayer(
            graph: graph,
            descriptor: descriptor.v3Bias,
            sourceTensor: v3Mul.resultTensor)

        let sv3Mul = MatMulLayer(
            graph: graph,
            descriptor: descriptor.sv3Mul,
            sourceTensor: v2Activation.resultTensor)

        let sv3Bias = MatBiasLayer(
            graph: graph,
            descriptor: descriptor.sv3Bias,
            sourceTensor: sv3Mul.resultTensor)

        let vOwnershipConv = ConvLayer(
            graph: graph,
            sourceTensor: v1Activation.resultTensor,
            descriptor: descriptor.vOwnershipConv,
            nnXLen: nnXLen,
            nnYLen: nnYLen)

        valueTensor = v3Bias.resultTensor
        scoreValueTensor = sv3Bias.resultTensor
        ownershipTensor = vOwnershipConv.resultTensor

        assert(valueTensor.shape?.count == 2)
        assert(scoreValueTensor.shape?.count == 2)
        assert(ownershipTensor.shape?.count == 4)
    }
}

// MARK: - Model Descriptor

/// A struct that describes a neural network model used for playing the game of Go.
public struct SWModelDesc {
    let version: Int
    let name: String
    let numInputChannels: NSNumber
    let numInputGlobalChannels: NSNumber
    let numInputMetaChannels: NSNumber
    let numValueChannels: NSNumber
    let numScoreValueChannels: NSNumber
    let numOwnershipChannels: NSNumber
    let numPolicyChannels: NSNumber
    let trunk: SWTrunkDesc
    let policyHead: SWPolicyHeadDesc
    let valueHead: SWValueHeadDesc

    init(
        version: Int,
        name: String,
        numInputChannels: NSNumber,
        numInputGlobalChannels: NSNumber,
        numInputMetaChannels: NSNumber,
        numValueChannels: NSNumber,
        numScoreValueChannels: NSNumber,
        numOwnershipChannels: NSNumber,
        numPolicyChannels: NSNumber,
        trunk: SWTrunkDesc,
        policyHead: SWPolicyHeadDesc,
        valueHead: SWValueHeadDesc
    ) {
        self.version = version
        self.name = name
        self.numInputChannels = numInputChannels
        self.numInputGlobalChannels = numInputGlobalChannels
        self.numInputMetaChannels = numInputMetaChannels
        self.numValueChannels = numValueChannels
        self.numScoreValueChannels = numScoreValueChannels
        self.numOwnershipChannels = numOwnershipChannels
        self.numPolicyChannels = numPolicyChannels
        self.trunk = trunk
        self.policyHead = policyHead
        self.valueHead = valueHead
    }
}

public func createSWModelDesc(
    version: Int32,
    name: String,
    numInputChannels: Int32,
    numInputGlobalChannels: Int32,
    numInputMetaChannels: Int32,
    numValueChannels: Int32,
    numScoreValueChannels: Int32,
    numOwnershipChannels: Int32,
    numPolicyChannels: Int32,
    trunk: SWTrunkDesc,
    policyHead: SWPolicyHeadDesc,
    valueHead: SWValueHeadDesc
) -> SWModelDesc {
    return SWModelDesc(
        version: Int(version),
        name: name,
        numInputChannels: numInputChannels as NSNumber,
        numInputGlobalChannels: numInputGlobalChannels as NSNumber,
        numInputMetaChannels: numInputMetaChannels as NSNumber,
        numValueChannels: numValueChannels as NSNumber,
        numScoreValueChannels: numScoreValueChannels as NSNumber,
        numOwnershipChannels: numOwnershipChannels as NSNumber,
        numPolicyChannels: numPolicyChannels as NSNumber,
        trunk: trunk,
        policyHead: policyHead,
        valueHead: valueHead)
}

// MARK: - Test Infrastructure

/// Helper struct for testing individual network layers using MPSGraph
struct NetworkTester {
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let graph: MPSGraph
    let inputTensor: MPSGraphTensor
    let maskTensor: MPSGraphTensor
    let outputTensor: MPSGraphTensor
    let inputShape: [NSNumber]
    let maskShape: [NSNumber]
    let outputShape: [NSNumber]

    /// Initialize a network tester for testing a single layer
    init(
        device: MTLDevice,
        graph: MPSGraph,
        inputTensor: MPSGraphTensor,
        maskTensor: MPSGraphTensor,
        outputTensor: MPSGraphTensor,
        batchSize: NSNumber,
        nnXLen: NSNumber,
        nnYLen: NSNumber,
        inChannels: NSNumber,
        outChannels: NSNumber
    ) {
        self.device = device
        self.commandQueue = device.makeCommandQueue()!
        self.graph = graph
        self.inputTensor = inputTensor
        self.maskTensor = maskTensor
        self.outputTensor = outputTensor
        self.inputShape = InputShape.create(
            batchSize: batchSize,
            numChannels: inChannels,
            nnYLen: nnYLen,
            nnXLen: nnXLen)
        self.maskShape = InputShape.create(
            batchSize: batchSize,
            numChannels: 1,
            nnYLen: nnYLen,
            nnXLen: nnXLen)
        self.outputShape = InputShape.create(
            batchSize: batchSize,
            numChannels: outChannels,
            nnYLen: nnYLen,
            nnXLen: nnXLen)
    }

    /// Run the test with given input and mask data, writing results to output
    func run(
        inputPointer: UnsafePointer<Float32>,
        maskPointer: UnsafePointer<Float32>,
        outputPointer: UnsafeMutablePointer<Float32>
    ) {
        let inputDescriptor = MPSNDArrayDescriptor(
            dataType: .float32,
            shape: inputShape)

        let inputArray = MPSNDArray(
            device: device,
            descriptor: inputDescriptor)

        inputArray.writeBytes(UnsafeMutableRawPointer(mutating: inputPointer))

        let maskDescriptor = MPSNDArrayDescriptor(
            dataType: .float32,
            shape: maskShape)

        let maskArray = MPSNDArray(
            device: device,
            descriptor: maskDescriptor)

        maskArray.writeBytes(UnsafeMutableRawPointer(mutating: maskPointer))

        let feeds = [
            inputTensor: MPSGraphTensorData(inputArray),
            maskTensor: MPSGraphTensorData(maskArray),
        ]

        let fetch = graph.run(
            with: commandQueue,
            feeds: feeds,
            targetTensors: [outputTensor],
            targetOperations: nil)

        fetch[outputTensor]?.mpsndarray().readBytes(outputPointer)
    }
}

// MARK: - ConvLayer Test Extension

extension ConvLayer {
    /// Test the convolution layer with given parameters
    static func test(
        descriptor: SWConvLayerDesc,
        batchSize: Int32,
        nnXLen: Int32,
        nnYLen: Int32,
        inputPointer: UnsafePointer<Float32>,
        outputPointer: UnsafeMutablePointer<Float32>
    ) -> Bool {
        guard let device = MTLCreateSystemDefaultDevice() else {
            return false
        }

        let graph = MPSGraph()

        let inputShape = InputShape.create(
            batchSize: -1 as NSNumber,
            numChannels: descriptor.inChannels,
            nnYLen: nnYLen as NSNumber,
            nnXLen: nnXLen as NSNumber)

        let inputTensor = graph.placeholder(
            shape: inputShape,
            dataType: .float32,
            name: nil)

        let convLayer = ConvLayer(
            graph: graph,
            sourceTensor: inputTensor,
            descriptor: descriptor,
            nnXLen: nnXLen as NSNumber,
            nnYLen: nnYLen as NSNumber)

        // Run the graph
        let commandQueue = device.makeCommandQueue()!

        let actualInputShape = InputShape.create(
            batchSize: batchSize as NSNumber,
            numChannels: descriptor.inChannels,
            nnYLen: nnYLen as NSNumber,
            nnXLen: nnXLen as NSNumber)

        let inputDescriptor = MPSNDArrayDescriptor(
            dataType: .float32,
            shape: actualInputShape)

        let inputArray = MPSNDArray(
            device: device,
            descriptor: inputDescriptor)

        inputArray.writeBytes(UnsafeMutableRawPointer(mutating: inputPointer))

        let feeds = [inputTensor: MPSGraphTensorData(inputArray)]

        let fetch = graph.run(
            with: commandQueue,
            feeds: feeds,
            targetTensors: [convLayer.resultTensor],
            targetOperations: nil)

        fetch[convLayer.resultTensor]?.mpsndarray().readBytes(outputPointer)

        return true
    }
}

// MARK: - BatchNormLayer Test Extension

extension BatchNormLayer {
    /// Test the batch normalization layer with given parameters
    static func test(
        descriptor: SWBatchNormLayerDesc,
        batchSize: Int32,
        nnXLen: Int32,
        nnYLen: Int32,
        inputPointer: UnsafePointer<Float32>,
        maskPointer: UnsafePointer<Float32>,
        outputPointer: UnsafeMutablePointer<Float32>
    ) -> Bool {
        guard let device = MTLCreateSystemDefaultDevice() else {
            return false
        }

        let graph = MPSGraph()

        let inputShape = InputShape.create(
            batchSize: -1 as NSNumber,
            numChannels: descriptor.numChannels,
            nnYLen: nnYLen as NSNumber,
            nnXLen: nnXLen as NSNumber)

        let inputTensor = graph.placeholder(
            shape: inputShape,
            dataType: .float32,
            name: nil)

        let maskShape = InputShape.create(
            batchSize: -1 as NSNumber,
            numChannels: 1,
            nnYLen: nnYLen as NSNumber,
            nnXLen: nnXLen as NSNumber)

        let maskTensor = graph.placeholder(
            shape: maskShape,
            dataType: .float32,
            name: nil)

        let bnLayer = BatchNormLayer(
            graph: graph,
            sourceTensor: inputTensor,
            maskTensor: maskTensor,
            descriptor: descriptor,
            nnXLen: nnXLen as NSNumber,
            nnYLen: nnYLen as NSNumber)

        // Run the graph
        let commandQueue = device.makeCommandQueue()!

        let actualInputShape = InputShape.create(
            batchSize: batchSize as NSNumber,
            numChannels: descriptor.numChannels,
            nnYLen: nnYLen as NSNumber,
            nnXLen: nnXLen as NSNumber)

        let inputDescriptor = MPSNDArrayDescriptor(
            dataType: .float32,
            shape: actualInputShape)

        let inputArray = MPSNDArray(
            device: device,
            descriptor: inputDescriptor)

        inputArray.writeBytes(UnsafeMutableRawPointer(mutating: inputPointer))

        let actualMaskShape = InputShape.create(
            batchSize: batchSize as NSNumber,
            numChannels: 1,
            nnYLen: nnYLen as NSNumber,
            nnXLen: nnXLen as NSNumber)

        let maskDescriptor = MPSNDArrayDescriptor(
            dataType: .float32,
            shape: actualMaskShape)

        let maskArray = MPSNDArray(
            device: device,
            descriptor: maskDescriptor)

        maskArray.writeBytes(UnsafeMutableRawPointer(mutating: maskPointer))

        let feeds = [
            inputTensor: MPSGraphTensorData(inputArray),
            maskTensor: MPSGraphTensorData(maskArray),
        ]

        let fetch = graph.run(
            with: commandQueue,
            feeds: feeds,
            targetTensors: [bnLayer.resultTensor],
            targetOperations: nil)

        fetch[bnLayer.resultTensor]?.mpsndarray().readBytes(outputPointer)

        return true
    }
}

// MARK: - ResidualBlock Test Extension

extension ResidualBlock {
    /// Test the residual block with given parameters
    static func test(
        descriptor: SWResidualBlockDesc,
        batchSize: Int32,
        nnXLen: Int32,
        nnYLen: Int32,
        inputPointer: UnsafePointer<Float32>,
        maskPointer: UnsafePointer<Float32>,
        outputPointer: UnsafeMutablePointer<Float32>
    ) -> Bool {
        guard let device = MTLCreateSystemDefaultDevice() else {
            return false
        }

        let graph = MPSGraph()

        let inputShape = InputShape.create(
            batchSize: -1 as NSNumber,
            numChannels: descriptor.preBN.numChannels,
            nnYLen: nnYLen as NSNumber,
            nnXLen: nnXLen as NSNumber)

        let inputTensor = graph.placeholder(
            shape: inputShape,
            dataType: .float32,
            name: nil)

        let maskShape = InputShape.create(
            batchSize: -1 as NSNumber,
            numChannels: 1,
            nnYLen: nnYLen as NSNumber,
            nnXLen: nnXLen as NSNumber)

        let maskTensor = graph.placeholder(
            shape: maskShape,
            dataType: .float32,
            name: nil)

        let resBlock = ResidualBlock(
            graph: graph,
            sourceTensor: inputTensor,
            maskTensor: maskTensor,
            descriptor: descriptor,
            nnXLen: nnXLen as NSNumber,
            nnYLen: nnYLen as NSNumber)

        // Run the graph
        let commandQueue = device.makeCommandQueue()!

        let actualInputShape = InputShape.create(
            batchSize: batchSize as NSNumber,
            numChannels: descriptor.preBN.numChannels,
            nnYLen: nnYLen as NSNumber,
            nnXLen: nnXLen as NSNumber)

        let inputDescriptor = MPSNDArrayDescriptor(
            dataType: .float32,
            shape: actualInputShape)

        let inputArray = MPSNDArray(
            device: device,
            descriptor: inputDescriptor)

        inputArray.writeBytes(UnsafeMutableRawPointer(mutating: inputPointer))

        let actualMaskShape = InputShape.create(
            batchSize: batchSize as NSNumber,
            numChannels: 1,
            nnYLen: nnYLen as NSNumber,
            nnXLen: nnXLen as NSNumber)

        let maskDescriptor = MPSNDArrayDescriptor(
            dataType: .float32,
            shape: actualMaskShape)

        let maskArray = MPSNDArray(
            device: device,
            descriptor: maskDescriptor)

        maskArray.writeBytes(UnsafeMutableRawPointer(mutating: maskPointer))

        let feeds = [
            inputTensor: MPSGraphTensorData(inputArray),
            maskTensor: MPSGraphTensorData(maskArray),
        ]

        let fetch = graph.run(
            with: commandQueue,
            feeds: feeds,
            targetTensors: [resBlock.resultTensor],
            targetOperations: nil)

        fetch[resBlock.resultTensor]?.mpsndarray().readBytes(outputPointer)

        return true
    }
}

// MARK: - GlobalPoolingResidualBlock Test Extension

extension GlobalPoolingResidualBlock {
    /// Test the global pooling residual block with given parameters
    static func test(
        descriptor: SWGlobalPoolingResidualBlockDesc,
        batchSize: Int32,
        nnXLen: Int32,
        nnYLen: Int32,
        inputPointer: UnsafePointer<Float32>,
        maskPointer: UnsafePointer<Float32>,
        outputPointer: UnsafeMutablePointer<Float32>
    ) -> Bool {
        guard let device = MTLCreateSystemDefaultDevice() else {
            return false
        }

        let graph = MPSGraph()

        let inputShape = InputShape.create(
            batchSize: -1 as NSNumber,
            numChannels: descriptor.preBN.numChannels,
            nnYLen: nnYLen as NSNumber,
            nnXLen: nnXLen as NSNumber)

        let inputTensor = graph.placeholder(
            shape: inputShape,
            dataType: .float32,
            name: nil)

        let maskShape = InputShape.create(
            batchSize: -1 as NSNumber,
            numChannels: 1,
            nnYLen: nnYLen as NSNumber,
            nnXLen: nnXLen as NSNumber)

        let maskTensor = graph.placeholder(
            shape: maskShape,
            dataType: .float32,
            name: nil)

        // Compute mask sum and related tensors from mask
        let maskSum = MaskSumLayer(graph: graph, maskTensor: maskTensor)
        let maskSumSqrtS14M01 = MaskSumSqrtS14M01Layer(graph: graph, maskSum: maskSum)

        let gpoolBlock = GlobalPoolingResidualBlock(
            graph: graph,
            sourceTensor: inputTensor,
            maskTensor: maskTensor,
            maskSumTensor: maskSum.tensor,
            maskSumSqrtS14M01Tensor: maskSumSqrtS14M01.tensor,
            descriptor: descriptor,
            nnXLen: nnXLen as NSNumber,
            nnYLen: nnYLen as NSNumber)

        // Run the graph
        let commandQueue = device.makeCommandQueue()!

        let actualInputShape = InputShape.create(
            batchSize: batchSize as NSNumber,
            numChannels: descriptor.preBN.numChannels,
            nnYLen: nnYLen as NSNumber,
            nnXLen: nnXLen as NSNumber)

        let inputDescriptor = MPSNDArrayDescriptor(
            dataType: .float32,
            shape: actualInputShape)

        let inputArray = MPSNDArray(
            device: device,
            descriptor: inputDescriptor)

        inputArray.writeBytes(UnsafeMutableRawPointer(mutating: inputPointer))

        let actualMaskShape = InputShape.create(
            batchSize: batchSize as NSNumber,
            numChannels: 1,
            nnYLen: nnYLen as NSNumber,
            nnXLen: nnXLen as NSNumber)

        let maskDescriptor = MPSNDArrayDescriptor(
            dataType: .float32,
            shape: actualMaskShape)

        let maskArray = MPSNDArray(
            device: device,
            descriptor: maskDescriptor)

        maskArray.writeBytes(UnsafeMutableRawPointer(mutating: maskPointer))

        let feeds = [
            inputTensor: MPSGraphTensorData(inputArray),
            maskTensor: MPSGraphTensorData(maskArray),
        ]

        let fetch = graph.run(
            with: commandQueue,
            feeds: feeds,
            targetTensors: [gpoolBlock.resultTensor],
            targetOperations: nil)

        fetch[gpoolBlock.resultTensor]?.mpsndarray().readBytes(outputPointer)

        return true
    }
}

// MARK: - Public Test Functions (callable from C++)

/// Test the convolution layer
public func testConvLayer(
    descriptor: SWConvLayerDesc,
    batchSize: Int32,
    nnXLen: Int32,
    nnYLen: Int32,
    inputPointer: UnsafePointer<Float32>,
    outputPointer: UnsafeMutablePointer<Float32>
) -> Bool {
    return ConvLayer.test(
        descriptor: descriptor,
        batchSize: batchSize,
        nnXLen: nnXLen,
        nnYLen: nnYLen,
        inputPointer: inputPointer,
        outputPointer: outputPointer)
}

/// Test the batch normalization layer
public func testBatchNormLayer(
    descriptor: SWBatchNormLayerDesc,
    batchSize: Int32,
    nnXLen: Int32,
    nnYLen: Int32,
    inputPointer: UnsafePointer<Float32>,
    maskPointer: UnsafePointer<Float32>,
    outputPointer: UnsafeMutablePointer<Float32>
) -> Bool {
    return BatchNormLayer.test(
        descriptor: descriptor,
        batchSize: batchSize,
        nnXLen: nnXLen,
        nnYLen: nnYLen,
        inputPointer: inputPointer,
        maskPointer: maskPointer,
        outputPointer: outputPointer)
}

/// Test the residual block
public func testResidualBlock(
    descriptor: SWResidualBlockDesc,
    batchSize: Int32,
    nnXLen: Int32,
    nnYLen: Int32,
    inputPointer: UnsafePointer<Float32>,
    maskPointer: UnsafePointer<Float32>,
    outputPointer: UnsafeMutablePointer<Float32>
) -> Bool {
    return ResidualBlock.test(
        descriptor: descriptor,
        batchSize: batchSize,
        nnXLen: nnXLen,
        nnYLen: nnYLen,
        inputPointer: inputPointer,
        maskPointer: maskPointer,
        outputPointer: outputPointer)
}

/// Test the global pooling residual block
public func testGlobalPoolingResidualBlock(
    descriptor: SWGlobalPoolingResidualBlockDesc,
    batchSize: Int32,
    nnXLen: Int32,
    nnYLen: Int32,
    inputPointer: UnsafePointer<Float32>,
    maskPointer: UnsafePointer<Float32>,
    outputPointer: UnsafeMutablePointer<Float32>
) -> Bool {
    return GlobalPoolingResidualBlock.test(
        descriptor: descriptor,
        batchSize: batchSize,
        nnXLen: nnXLen,
        nnYLen: nnYLen,
        inputPointer: inputPointer,
        maskPointer: maskPointer,
        outputPointer: outputPointer)
}
