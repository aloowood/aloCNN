/**
 * Sparse Categorical Cross-Entropy loss.
 * Works with integer labels (not one-hot).
 * Combined with softmax for numerical stability:
 *   loss = -log(softmax(logits)[trueClass])
 *   gradient = softmax - oneHot
 */
public class SparseCategoricalCrossEntropy {

    /**
     * Compute mean loss over a batch.
     * @param predicted softmax probabilities [batch, classes]
     * @param labels   integer labels [batch] (stored as doubles)
     * @return mean loss scalar
     */
    public double loss(Tensor predicted, Tensor labels) {
        int batch = predicted.shape[0];
        double totalLoss = 0;
        int classes = predicted.shape[1];
        for (int b = 0; b < batch; b++) {
            int trueClass = (int) labels.data[b];
            double prob = predicted.data[b * classes + trueClass];
            // Clip for numerical stability
            prob = Math.max(prob, 1e-7);
            totalLoss -= Math.log(prob);
        }
        return totalLoss / batch;
    }

    /**
     * Compute gradient of loss w.r.t. softmax input (combined softmax + cross-entropy gradient).
     * grad = (softmax_output - one_hot) / batch_size
     * @param predicted softmax output [batch, classes]
     * @param labels   integer labels [batch]
     * @return gradient [batch, classes]
     */
    public Tensor gradient(Tensor predicted, Tensor labels) {
        int batch = predicted.shape[0];
        int classes = predicted.shape[1];
        Tensor grad = predicted.copy();

        for (int b = 0; b < batch; b++) {
            int trueClass = (int) labels.data[b];
            grad.data[b * classes + trueClass] -= 1.0;
        }

        // Average over batch
        grad.mulInPlace(1.0 / batch);
        return grad;
    }
}
