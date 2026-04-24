/**
 * Softmax activation over the last axis.
 * When combined with SparseCategoricalCrossEntropy, the backward pass
 * is handled by the loss (softmax - oneHot), so backward here is identity.
 */
public class Softmax implements Layer {

    private Tensor output; // cached for potential standalone backward

    @Override
    public Tensor forward(Tensor input) {
        // input shape: [batch, classes]
        int batch = input.shape[0];
        int classes = input.shape[1];
        output = new Tensor(batch, classes);

        for (int b = 0; b < batch; b++) {
            int off = b * classes;
            // Numerical stability: subtract max
            double max = Double.NEGATIVE_INFINITY;
            for (int c = 0; c < classes; c++) {
                if (input.data[off + c] > max) max = input.data[off + c];
            }
            double sumExp = 0;
            for (int c = 0; c < classes; c++) {
                output.data[off + c] = Math.exp(input.data[off + c] - max);
                sumExp += output.data[off + c];
            }
            for (int c = 0; c < classes; c++) {
                output.data[off + c] /= sumExp;
            }
        }
        return output;
    }

    @Override
    public Tensor backward(Tensor gradOutput) {
        // When paired with cross-entropy, the combined gradient (softmax - oneHot)
        // is already computed by the loss function. Just pass it through.
        return gradOutput;
    }

    @Override
    public Tensor[] getWeights() { return new Tensor[0]; }

    @Override
    public Tensor[] getGradients() { return new Tensor[0]; }

    @Override
    public int[] outputShape(int[] inputShape) { return inputShape.clone(); }

    @Override
    public String name() { return "Softmax"; }
}
