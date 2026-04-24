import java.io.*;
import java.util.*;

/**
 * Sequential model: holds a stack of layers, handles compile/fit/predict/save/load.
 */
public class Sequential {

    private final List<Layer> layers = new ArrayList<>();
    private Adam optimizer;
    private SparseCategoricalCrossEntropy lossFunction;
    private boolean compiled = false;

    // ─── Build ──────────────────────────────────────────────────────

    public void addLayer(Layer layer) {
        layers.add(layer);
    }

    public void compile(Adam optimizer, SparseCategoricalCrossEntropy loss) {
        this.optimizer = optimizer;
        this.lossFunction = loss;
        this.compiled = true;
    }

    /** Trigger shape inference and weight initialization through all layers. */
    public void buildModel(int[] inputShape) {
        int[] currentShape = inputShape; // without batch dim
        for (Layer layer : layers) {
            layer.build(currentShape);
            currentShape = layer.outputShape(currentShape);
        }
        System.out.println("Model built. Layer summary:");
        currentShape = inputShape;
        for (Layer layer : layers) {
            int[] outShape = layer.outputShape(currentShape);
            int params = 0;
            for (Tensor w : layer.getWeights()) params += w.size;
            System.out.printf("  %-35s  output=%-20s  params=%d%n",
                layer.name(), Arrays.toString(outShape), params);
            currentShape = outShape;
        }
        int totalParams = 0;
        for (Layer l : layers) for (Tensor w : l.getWeights()) totalParams += w.size;
        System.out.println("Total trainable parameters: " + totalParams);
    }

    // ─── Forward / Predict ──────────────────────────────────────────

    public Tensor forward(Tensor input) {
        Tensor current = input;
        for (Layer layer : layers) {
            current = layer.forward(current);
        }
        return current;
    }

    public Tensor predict(Tensor input) {
        return forward(input);
    }

    /** Predict class index for a single sample. */
    public int predictClass(Tensor input) {
        Tensor out = predict(input);
        return out.argmax();
    }

    // ─── Training ───────────────────────────────────────────────────

    /**
     * Train the model.
     * @param trainX training images [N, 28, 28]
     * @param trainY training labels [N]
     * @param epochs number of epochs
     * @param batchSize mini-batch size
     */
    public void fit(Tensor trainX, Tensor trainY, int epochs, int batchSize) {
        if (!compiled) throw new IllegalStateException("Model not compiled. Call compile() first.");

        int N = trainX.shape[0];
        int numBatches = (N + batchSize - 1) / batchSize;
        Random rng = new Random(123);

        for (int epoch = 0; epoch < epochs; epoch++) {
            long epochStart = System.currentTimeMillis();
            double epochLoss = 0;
            int correct = 0;
            int total = 0;

            // Shuffle indices
            int[] indices = new int[N];
            for (int i = 0; i < N; i++) indices[i] = i;
            for (int i = N - 1; i > 0; i--) {
                int j = rng.nextInt(i + 1);
                int tmp = indices[i]; indices[i] = indices[j]; indices[j] = tmp;
            }

            for (int batch = 0; batch < numBatches; batch++) {
                int start = batch * batchSize;
                int end = Math.min(start + batchSize, N);
                int currentBatchSize = end - start;

                // Gather batch
                Tensor batchX = gatherBatch(trainX, indices, start, end);
                Tensor batchY = gatherLabels(trainY, indices, start, end);

                // Forward pass
                Tensor output = forward(batchX);

                // Compute loss
                double loss = lossFunction.loss(output, batchY);
                epochLoss += loss * currentBatchSize;

                // Compute accuracy
                for (int i = 0; i < currentBatchSize; i++) {
                    int predicted = argmaxRow(output, i);
                    int actual = (int) batchY.data[i];
                    if (predicted == actual) correct++;
                    total++;
                }

                // Backward pass
                Tensor gradOutput = lossFunction.gradient(output, batchY);
                for (int l = layers.size() - 1; l >= 0; l--) {
                    gradOutput = layers.get(l).backward(gradOutput);
                }

                // Optimizer step
                optimizer.step(layers);

                // Print progress
                if ((batch + 1) % 50 == 0 || batch == numBatches - 1) {
                    System.out.printf("  Epoch %d/%d - Batch %d/%d - Loss: %.4f - Acc: %.2f%%%n",
                        epoch + 1, epochs, batch + 1, numBatches, loss, 100.0 * correct / total);
                }
            }

            long elapsed = System.currentTimeMillis() - epochStart;
            System.out.printf("Epoch %d/%d completed in %.1fs - Avg Loss: %.4f - Accuracy: %.2f%%%n",
                epoch + 1, epochs, elapsed / 1000.0, epochLoss / N, 100.0 * correct / total);
        }
    }

    /** Evaluate on test data, returns accuracy. */
    public double evaluate(Tensor testX, Tensor testY, int batchSize) {
        int N = testX.shape[0];
        int correct = 0;
        for (int start = 0; start < N; start += batchSize) {
            int end = Math.min(start + batchSize, N);
            Tensor batchX = testX.sliceBatch(start, end);
            Tensor batchY = testY.sliceBatch(start, end);
            Tensor output = forward(batchX);
            int bs = end - start;
            for (int i = 0; i < bs; i++) {
                int predicted = argmaxRow(output, i);
                int actual = (int) batchY.data[i];
                if (predicted == actual) correct++;
            }
        }
        double accuracy = (double) correct / N;
        System.out.printf("Test Accuracy: %.2f%% (%d/%d)%n", accuracy * 100, correct, N);
        return accuracy;
    }

    // ─── Save / Load ────────────────────────────────────────────────

    /**
     * Save all weights to a custom binary file.
     * Format per tensor: [ndim(int)][shape_d0(int)]...[shape_dn(int)][data_0(double)]...[data_n(double)]
     */
    public void save(String path) throws IOException {
        try (DataOutputStream dos = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(path)))) {
            // Write number of weight tensors
            int count = 0;
            for (Layer l : layers) count += l.getWeights().length;
            dos.writeInt(count);

            for (Layer layer : layers) {
                for (Tensor w : layer.getWeights()) {
                    dos.writeInt(w.shape.length);
                    for (int d : w.shape) dos.writeInt(d);
                    for (int i = 0; i < w.size; i++) dos.writeDouble(w.data[i]);
                }
            }
        }
        System.out.println("Model saved to " + path);
    }

    /**
     * Load weights from a custom binary file.
     */
    public void load(String path) throws IOException {
        try (DataInputStream dis = new DataInputStream(new BufferedInputStream(new FileInputStream(path)))) {
            int count = dis.readInt();
            int idx = 0;
            for (Layer layer : layers) {
                Tensor[] weights = layer.getWeights();
                for (Tensor w : weights) {
                    int ndim = dis.readInt();
                    int[] shape = new int[ndim];
                    int size = 1;
                    for (int d = 0; d < ndim; d++) {
                        shape[d] = dis.readInt();
                        size *= shape[d];
                    }
                    if (size != w.size) {
                        throw new IOException("Shape mismatch at tensor " + idx +
                            ": expected " + w.size + " got " + size);
                    }
                    for (int i = 0; i < size; i++) {
                        w.data[i] = dis.readDouble();
                    }
                    idx++;
                }
            }
        }
        System.out.println("Model loaded from " + path);
        if (optimizer != null) optimizer.reset();
    }

    // ─── Helpers ────────────────────────────────────────────────────

    private Tensor gatherBatch(Tensor data, int[] indices, int start, int end) {
        int batchStride = data.strides[0];
        int count = end - start;
        int[] newShape = data.shape.clone();
        newShape[0] = count;
        Tensor batch = new Tensor(newShape);
        for (int i = 0; i < count; i++) {
            System.arraycopy(data.data, indices[start + i] * batchStride,
                             batch.data, i * batchStride, batchStride);
        }
        return batch;
    }

    private Tensor gatherLabels(Tensor labels, int[] indices, int start, int end) {
        int count = end - start;
        Tensor batch = new Tensor(count);
        for (int i = 0; i < count; i++) {
            batch.data[i] = labels.data[indices[start + i]];
        }
        return batch;
    }

    private int argmaxRow(Tensor tensor, int row) {
        int classes = tensor.shape[1];
        int off = row * classes;
        int best = 0;
        double bestVal = Double.NEGATIVE_INFINITY;
        for (int c = 0; c < classes; c++) {
            if (tensor.data[off + c] > bestVal) {
                bestVal = tensor.data[off + c];
                best = c;
            }
        }
        return best;
    }

    public List<Layer> getLayers() {
        return layers;
    }
}
