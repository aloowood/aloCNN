import java.util.Arrays;
import java.util.Random;

/**
 * Multi-dimensional array (1D–4D) backed by a flat double[].
 * Supports element-wise ops, matrix multiply, reshaping, im2col/col2im for convolution.
 */
public class Tensor {

    public final double[] data;
    public final int[] shape;
    public final int[] strides;
    public final int size;

    // ─── Constructors ───────────────────────────────────────────────

    public Tensor(int... shape) {
        this.shape = shape.clone();
        this.size = computeSize(shape);
        this.strides = computeStrides(shape);
        this.data = new double[size];
    }

    public Tensor(double[] data, int... shape) {
        this.shape = shape.clone();
        this.size = computeSize(shape);
        if (data.length != this.size) {
            throw new IllegalArgumentException(
                "Data length " + data.length + " doesn't match shape " + Arrays.toString(shape) + " (size " + size + ")");
        }
        this.strides = computeStrides(shape);
        this.data = data;
    }

    // ─── Factory Methods ────────────────────────────────────────────

    public static Tensor zeros(int... shape) {
        return new Tensor(shape);
    }

    public static Tensor ones(int... shape) {
        Tensor t = new Tensor(shape);
        Arrays.fill(t.data, 1.0);
        return t;
    }

    public static Tensor random(Random rng, int... shape) {
        Tensor t = new Tensor(shape);
        for (int i = 0; i < t.size; i++) {
            t.data[i] = rng.nextGaussian();
        }
        return t;
    }

    /** He initialization: N(0, sqrt(2/fanIn)) */
    public static Tensor heInit(Random rng, int fanIn, int... shape) {
        Tensor t = new Tensor(shape);
        double std = Math.sqrt(2.0 / fanIn);
        for (int i = 0; i < t.size; i++) {
            t.data[i] = rng.nextGaussian() * std;
        }
        return t;
    }

    /** Xavier/Glorot initialization: N(0, sqrt(2/(fanIn+fanOut))) */
    public static Tensor xavierInit(Random rng, int fanIn, int fanOut, int... shape) {
        Tensor t = new Tensor(shape);
        double std = Math.sqrt(2.0 / (fanIn + fanOut));
        for (int i = 0; i < t.size; i++) {
            t.data[i] = rng.nextGaussian() * std;
        }
        return t;
    }

    // ─── Indexing ───────────────────────────────────────────────────

    public int flatIndex(int... indices) {
        int idx = 0;
        for (int d = 0; d < indices.length; d++) {
            idx += indices[d] * strides[d];
        }
        return idx;
    }

    public double get(int... indices) {
        return data[flatIndex(indices)];
    }

    public void set(double value, int... indices) {
        data[flatIndex(indices)] = value;
    }

    public void addAt(double value, int... indices) {
        data[flatIndex(indices)] += value;
    }

    // ─── Shape Operations ───────────────────────────────────────────

    public Tensor reshape(int... newShape) {
        int newSize = computeSize(newShape);
        if (newSize != this.size) {
            throw new IllegalArgumentException(
                "Cannot reshape " + Arrays.toString(shape) + " to " + Arrays.toString(newShape));
        }
        return new Tensor(data.clone(), newShape);
    }

    public Tensor copy() {
        return new Tensor(data.clone(), shape.clone());
    }

    public void fill(double value) {
        Arrays.fill(data, value);
    }

    public int ndim() {
        return shape.length;
    }

    // ─── Element-Wise Operations ────────────────────────────────────

    public Tensor add(Tensor other) {
        if (Arrays.equals(this.shape, other.shape)) {
            Tensor result = new Tensor(shape.clone());
            for (int i = 0; i < size; i++) {
                result.data[i] = this.data[i] + other.data[i];
            }
            return result;
        }
        // Broadcast: other has fewer dims (e.g. bias addition)
        return broadcastOp(other, (a, b) -> a + b);
    }

    public Tensor sub(Tensor other) {
        if (Arrays.equals(this.shape, other.shape)) {
            Tensor result = new Tensor(shape.clone());
            for (int i = 0; i < size; i++) {
                result.data[i] = this.data[i] - other.data[i];
            }
            return result;
        }
        return broadcastOp(other, (a, b) -> a - b);
    }

    public Tensor mul(Tensor other) {
        if (Arrays.equals(this.shape, other.shape)) {
            Tensor result = new Tensor(shape.clone());
            for (int i = 0; i < size; i++) {
                result.data[i] = this.data[i] * other.data[i];
            }
            return result;
        }
        return broadcastOp(other, (a, b) -> a * b);
    }

    /** Scalar operations */
    public Tensor add(double scalar) {
        Tensor result = new Tensor(shape.clone());
        for (int i = 0; i < size; i++) result.data[i] = this.data[i] + scalar;
        return result;
    }

    public Tensor sub(double scalar) {
        return add(-scalar);
    }

    public Tensor mul(double scalar) {
        Tensor result = new Tensor(shape.clone());
        for (int i = 0; i < size; i++) result.data[i] = this.data[i] * scalar;
        return result;
    }

    public Tensor div(double scalar) {
        return mul(1.0 / scalar);
    }

    /** In-place add */
    public void addInPlace(Tensor other) {
        if (Arrays.equals(this.shape, other.shape)) {
            for (int i = 0; i < size; i++) this.data[i] += other.data[i];
        } else {
            throw new IllegalArgumentException("Shape mismatch for in-place add");
        }
    }

    /** In-place scalar multiply */
    public void mulInPlace(double scalar) {
        for (int i = 0; i < size; i++) this.data[i] *= scalar;
    }

    // ─── Reduction Operations ───────────────────────────────────────

    public double sum() {
        double s = 0;
        for (int i = 0; i < size; i++) s += data[i];
        return s;
    }

    public double max() {
        double m = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < size; i++) if (data[i] > m) m = data[i];
        return m;
    }

    public int argmax() {
        int idx = 0;
        double m = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < size; i++) {
            if (data[i] > m) { m = data[i]; idx = i; }
        }
        return idx;
    }

    /** Sum along axis, keeping that dimension collapsed. Returns tensor with one fewer dimension. */
    public Tensor sumAxis(int axis) {
        if (axis < 0) axis += shape.length;
        int[] newShape = new int[shape.length - 1];
        int k = 0;
        for (int d = 0; d < shape.length; d++) {
            if (d != axis) newShape[k++] = shape[d];
        }
        Tensor result = new Tensor(newShape);
        int[] srcIdx = new int[shape.length];
        sumAxisRecursive(result, srcIdx, axis, 0, new int[newShape.length], 0);
        return result;
    }

    private void sumAxisRecursive(Tensor result, int[] srcIdx, int axis, int srcDim, int[] dstIdx, int dstDim) {
        if (srcDim == shape.length) {
            result.data[result.flatIndex(dstIdx)] += data[flatIndex(srcIdx)];
            return;
        }
        if (srcDim == axis) {
            for (int i = 0; i < shape[srcDim]; i++) {
                srcIdx[srcDim] = i;
                sumAxisRecursive(result, srcIdx, axis, srcDim + 1, dstIdx, dstDim);
            }
        } else {
            for (int i = 0; i < shape[srcDim]; i++) {
                srcIdx[srcDim] = i;
                dstIdx[dstDim] = i;
                sumAxisRecursive(result, srcIdx, axis, srcDim + 1, dstIdx, dstDim + 1);
            }
        }
    }

    // ─── Matrix Multiply ────────────────────────────────────────────

    /** 2D matrix multiply: [M,K] × [K,N] → [M,N] */
    public Tensor matmul(Tensor other) {
        if (this.ndim() != 2 || other.ndim() != 2) {
            throw new IllegalArgumentException("matmul requires 2D tensors");
        }
        int M = this.shape[0], K = this.shape[1], N = other.shape[1];
        if (K != other.shape[0]) {
            throw new IllegalArgumentException("matmul inner dimensions mismatch: " + K + " vs " + other.shape[0]);
        }
        Tensor result = new Tensor(M, N);
        for (int i = 0; i < M; i++) {
            int iOff = i * K;
            int rOff = i * N;
            for (int k = 0; k < K; k++) {
                double aik = this.data[iOff + k];
                int kOff = k * N;
                for (int j = 0; j < N; j++) {
                    result.data[rOff + j] += aik * other.data[kOff + j];
                }
            }
        }
        return result;
    }

    /** Transpose a 2D tensor */
    public Tensor transpose() {
        if (ndim() != 2) throw new IllegalArgumentException("transpose requires 2D tensor");
        int rows = shape[0], cols = shape[1];
        Tensor result = new Tensor(cols, rows);
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                result.data[j * rows + i] = this.data[i * cols + j];
            }
        }
        return result;
    }

    // ─── Convolution Helpers (im2col / col2im) ──────────────────────

    /**
     * im2col for a 4D input [batch, H, W, C] with kernel (kH, kW), valid padding, stride 1.
     * Output: [batch * outH * outW, C * kH * kW]
     */
    public Tensor im2col(int kH, int kW) {
        int batch = shape[0], H = shape[1], W = shape[2], C = shape[3];
        int outH = H - kH + 1;
        int outW = W - kW + 1;
        int colRows = batch * outH * outW;
        int colCols = C * kH * kW;
        Tensor col = new Tensor(colRows, colCols);

        int row = 0;
        for (int b = 0; b < batch; b++) {
            int bOff = b * H * W * C;
            for (int i = 0; i < outH; i++) {
                for (int j = 0; j < outW; j++) {
                    int colIdx = 0;
                    for (int ki = 0; ki < kH; ki++) {
                        int hIdx = i + ki;
                        for (int kj = 0; kj < kW; kj++) {
                            int wIdx = j + kj;
                            int pixOff = bOff + (hIdx * W + wIdx) * C;
                            int rOff = row * colCols;
                            for (int c = 0; c < C; c++) {
                                col.data[rOff + colIdx++] = this.data[pixOff + c];
                            }
                        }
                    }
                    row++;
                }
            }
        }
        return col;
    }

    /**
     * col2im: inverse of im2col. Scatters columns back to a 4D tensor [batch, H, W, C].
     * this is [batch*outH*outW, C*kH*kW].
     */
    public Tensor col2im(int batch, int H, int W, int C, int kH, int kW) {
        int outH = H - kH + 1;
        int outW = W - kW + 1;
        Tensor result = Tensor.zeros(batch, H, W, C);
        int colCols = C * kH * kW;

        int row = 0;
        for (int b = 0; b < batch; b++) {
            int bOff = b * H * W * C;
            for (int i = 0; i < outH; i++) {
                for (int j = 0; j < outW; j++) {
                    int colIdx = 0;
                    for (int ki = 0; ki < kH; ki++) {
                        int hIdx = i + ki;
                        for (int kj = 0; kj < kW; kj++) {
                            int wIdx = j + kj;
                            int pixOff = bOff + (hIdx * W + wIdx) * C;
                            int rOff = row * colCols;
                            for (int c = 0; c < C; c++) {
                                result.data[pixOff + c] += this.data[rOff + colIdx++];
                            }
                        }
                    }
                    row++;
                }
            }
        }
        return result;
    }

    // ─── Slicing / Sub-tensor ───────────────────────────────────────

    /** Extract a batch slice: tensor[from:to] along axis 0 */
    public Tensor sliceBatch(int from, int to) {
        int batchStride = strides[0];
        int count = to - from;
        int[] newShape = shape.clone();
        newShape[0] = count;
        Tensor result = new Tensor(newShape);
        System.arraycopy(data, from * batchStride, result.data, 0, count * batchStride);
        return result;
    }

    /** Extract a single sample: tensor[index] along axis 0, result has one fewer dim */
    public Tensor getRow(int index) {
        int batchStride = strides[0];
        int[] newShape = new int[shape.length - 1];
        System.arraycopy(shape, 1, newShape, 0, newShape.length);
        double[] rowData = new double[batchStride];
        System.arraycopy(data, index * batchStride, rowData, 0, batchStride);
        return new Tensor(rowData, newShape);
    }

    // ─── Broadcast Helper ───────────────────────────────────────────

    @FunctionalInterface
    interface BinaryOp {
        double apply(double a, double b);
    }

    private Tensor broadcastOp(Tensor other, BinaryOp op) {
        // Simple broadcast: other is 1D matching last dim
        if (other.ndim() == 1 && other.shape[0] == this.shape[this.shape.length - 1]) {
            Tensor result = new Tensor(this.shape.clone());
            int lastDim = this.shape[this.shape.length - 1];
            for (int i = 0; i < this.size; i++) {
                result.data[i] = op.apply(this.data[i], other.data[i % lastDim]);
            }
            return result;
        }
        throw new IllegalArgumentException(
            "Cannot broadcast " + Arrays.toString(other.shape) + " to " + Arrays.toString(this.shape));
    }

    // ─── Utility ────────────────────────────────────────────────────

    private static int computeSize(int[] shape) {
        int s = 1;
        for (int d : shape) s *= d;
        return s;
    }

    private static int[] computeStrides(int[] shape) {
        int[] strides = new int[shape.length];
        if (shape.length > 0) {
            strides[shape.length - 1] = 1;
            for (int i = shape.length - 2; i >= 0; i--) {
                strides[i] = strides[i + 1] * shape[i + 1];
            }
        }
        return strides;
    }

    /** Apply a unary function element-wise */
    public Tensor apply(java.util.function.DoubleUnaryOperator fn) {
        Tensor result = new Tensor(shape.clone());
        for (int i = 0; i < size; i++) {
            result.data[i] = fn.applyAsDouble(data[i]);
        }
        return result;
    }

    @Override
    public String toString() {
        if (size <= 20) {
            return "Tensor" + Arrays.toString(shape) + " " + Arrays.toString(data);
        }
        return "Tensor" + Arrays.toString(shape) + " [" + data[0] + ", " + data[1] + ", ..., " + data[size - 1] + "]";
    }
}
