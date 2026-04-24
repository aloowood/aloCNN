/**
 * Max Pooling 2D layer with 2×2 window, stride 2.
 * Input: [batch, H, W, C], Output: [batch, H/2, W/2, C].
 * Caches argmax positions for backward pass.
 */
public class MaxPooling2D implements Layer {

    private final int poolSize;
    private int[] cachedInputShape;
    private int[] maxIndices; // flat indices into input for each output element

    public MaxPooling2D() {
        this(2);
    }

    public MaxPooling2D(int poolSize) {
        this.poolSize = poolSize;
    }

    @Override
    public Tensor forward(Tensor input) {
        // input: [batch, H, W, C]
        cachedInputShape = input.shape.clone();
        int batch = input.shape[0];
        int H = input.shape[1];
        int W = input.shape[2];
        int C = input.shape[3];
        int outH = H / poolSize;
        int outW = W / poolSize;

        Tensor output = new Tensor(batch, outH, outW, C);
        maxIndices = new int[output.size];

        for (int b = 0; b < batch; b++) {
            for (int i = 0; i < outH; i++) {
                for (int j = 0; j < outW; j++) {
                    for (int c = 0; c < C; c++) {
                        double maxVal = Double.NEGATIVE_INFINITY;
                        int maxIdx = -1;
                        for (int pi = 0; pi < poolSize; pi++) {
                            for (int pj = 0; pj < poolSize; pj++) {
                                int hi = i * poolSize + pi;
                                int wi = j * poolSize + pj;
                                int idx = input.flatIndex(b, hi, wi, c);
                                if (input.data[idx] > maxVal) {
                                    maxVal = input.data[idx];
                                    maxIdx = idx;
                                }
                            }
                        }
                        int outIdx = output.flatIndex(b, i, j, c);
                        output.data[outIdx] = maxVal;
                        maxIndices[outIdx] = maxIdx;
                    }
                }
            }
        }
        return output;
    }

    @Override
    public Tensor backward(Tensor gradOutput) {
        Tensor gradInput = Tensor.zeros(cachedInputShape);
        for (int i = 0; i < gradOutput.size; i++) {
            gradInput.data[maxIndices[i]] += gradOutput.data[i];
        }
        return gradInput;
    }

    @Override
    public Tensor[] getWeights() { return new Tensor[0]; }

    @Override
    public Tensor[] getGradients() { return new Tensor[0]; }

    @Override
    public int[] outputShape(int[] inputShape) {
        return new int[]{inputShape[0] / poolSize, inputShape[1] / poolSize, inputShape[2]};
    }

    @Override
    public String name() { return "MaxPooling2D(" + poolSize + "x" + poolSize + ")"; }
}
