import java.util.Random;

/**
 * 2D Convolution layer using im2col for efficient computation.
 * Uses 'valid' padding, stride 1. NHWC format: [batch, H, W, C].
 * Weights: [outChannels, inChannels * kH * kW] (reshaped for im2col matmul).
 * Bias: [outChannels].
 */
public class Conv2D implements Layer {

    private final int filters;
    private final int kernelSize;

    private Tensor weights; // [inC * kH * kW, outC] for matmul with im2col
    private Tensor bias;    // [outC]
    private Tensor gradWeights;
    private Tensor gradBias;

    private boolean built = false;
    private int inChannels;

    // Cached for backward
    private Tensor inputCol;  // im2col result
    private int batchSize;
    private int inH, inW;

    public Conv2D(int filters, int kernelSize) {
        this.filters = filters;
        this.kernelSize = kernelSize;
    }

    @Override
    public void build(int[] inputShape) {
        // inputShape: [H, W, C] (no batch)
        if (built) return;
        inChannels = inputShape[2];
        int fanIn = inChannels * kernelSize * kernelSize;

        Random rng = new Random(42);
        // Weight shape for im2col matmul: [C*kH*kW, outC]
        weights = Tensor.heInit(rng, fanIn, fanIn, filters);
        bias = Tensor.zeros(filters);
        gradWeights = Tensor.zeros(fanIn, filters);
        gradBias = Tensor.zeros(filters);
        built = true;
    }

    @Override
    public Tensor forward(Tensor input) {
        // input: [batch, H, W, C]
        if (!built) build(new int[]{input.shape[1], input.shape[2], input.shape[3]});

        batchSize = input.shape[0];
        inH = input.shape[1];
        inW = input.shape[2];
        int outH = inH - kernelSize + 1;
        int outW = inW - kernelSize + 1;

        // im2col: [batch*outH*outW, C*kH*kW]
        inputCol = input.im2col(kernelSize, kernelSize);

        // matmul: [batch*outH*outW, C*kH*kW] × [C*kH*kW, filters] → [batch*outH*outW, filters]
        Tensor out = inputCol.matmul(weights);

        // Add bias (broadcast over rows)
        out = out.add(bias);

        // Reshape to [batch, outH, outW, filters]
        return out.reshape(batchSize, outH, outW, filters);
    }

    @Override
    public Tensor backward(Tensor gradOutput) {
        // gradOutput: [batch, outH, outW, filters]
        int outH = gradOutput.shape[1];
        int outW = gradOutput.shape[2];

        // Reshape grad to [batch*outH*outW, filters]
        Tensor gradFlat = gradOutput.reshape(batchSize * outH * outW, filters);

        // Gradient for bias: sum over batch*spatial dims → [filters]
        gradBias.fill(0);
        for (int i = 0; i < gradFlat.shape[0]; i++) {
            int off = i * filters;
            for (int f = 0; f < filters; f++) {
                gradBias.data[f] += gradFlat.data[off + f];
            }
        }

        // Gradient for weights: inputCol^T × gradFlat → [C*kH*kW, filters]
        Tensor inputColT = inputCol.transpose();
        Tensor gw = inputColT.matmul(gradFlat);
        System.arraycopy(gw.data, 0, gradWeights.data, 0, gradWeights.size);

        // Gradient for input: gradFlat × weights^T → [batch*outH*outW, C*kH*kW]
        Tensor weightsT = weights.transpose();
        Tensor gradCol = gradFlat.matmul(weightsT);

        // col2im: scatter back to [batch, H, W, C]
        return gradCol.col2im(batchSize, inH, inW, inChannels, kernelSize, kernelSize);
    }

    @Override
    public Tensor[] getWeights() { return new Tensor[]{weights, bias}; }

    @Override
    public Tensor[] getGradients() { return new Tensor[]{gradWeights, gradBias}; }

    @Override
    public int[] outputShape(int[] inputShape) {
        int outH = inputShape[0] - kernelSize + 1;
        int outW = inputShape[1] - kernelSize + 1;
        return new int[]{outH, outW, filters};
    }

    @Override
    public String name() { return "Conv2D(filters=" + filters + ", k=" + kernelSize + ")"; }
}
