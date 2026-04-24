import java.util.Random;

/**
 * Fully-connected (Dense) layer.
 * Forward: output = input × W + b
 * Weight: [inputSize, outputSize], Bias: [outputSize].
 * Xavier initialization.
 */
public class Dense implements Layer {

    private final int units;
    private boolean built = false;

    private Tensor weights;     // [inputSize, units]
    private Tensor bias;        // [units]
    private Tensor gradWeights;
    private Tensor gradBias;

    // Cached for backward
    private Tensor input;

    public Dense(int units) {
        this.units = units;
    }

    @Override
    public void build(int[] inputShape) {
        if (built) return;
        int inputSize = inputShape[0]; // after flatten, inputShape is [flatSize]
        Random rng = new Random(42);
        weights = Tensor.xavierInit(rng, inputSize, units, inputSize, units);
        bias = Tensor.zeros(units);
        gradWeights = Tensor.zeros(inputSize, units);
        gradBias = Tensor.zeros(units);
        built = true;
    }

    @Override
    public Tensor forward(Tensor input) {
        // input: [batch, inputSize]
        if (!built) build(new int[]{input.shape[1]});
        this.input = input;

        // matmul: [batch, inputSize] × [inputSize, units] → [batch, units]
        Tensor out = input.matmul(weights);
        // add bias (broadcast)
        out = out.add(bias);
        return out;
    }

    @Override
    public Tensor backward(Tensor gradOutput) {
        // gradOutput: [batch, units]
        int batch = gradOutput.shape[0];

        // Gradient for bias: sum over batch → [units]
        gradBias.fill(0);
        for (int b = 0; b < batch; b++) {
            int off = b * units;
            for (int u = 0; u < units; u++) {
                gradBias.data[u] += gradOutput.data[off + u];
            }
        }

        // Gradient for weights: input^T × gradOutput → [inputSize, units]
        Tensor inputT = input.transpose();
        Tensor gw = inputT.matmul(gradOutput);
        System.arraycopy(gw.data, 0, gradWeights.data, 0, gradWeights.size);

        // Gradient for input: gradOutput × weights^T → [batch, inputSize]
        Tensor weightsT = weights.transpose();
        return gradOutput.matmul(weightsT);
    }

    @Override
    public Tensor[] getWeights() { return new Tensor[]{weights, bias}; }

    @Override
    public Tensor[] getGradients() { return new Tensor[]{gradWeights, gradBias}; }

    @Override
    public int[] outputShape(int[] inputShape) {
        return new int[]{units};
    }

    @Override
    public String name() { return "Dense(" + units + ")"; }
}
