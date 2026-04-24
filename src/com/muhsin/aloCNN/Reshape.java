import java.util.Arrays;

/**
 * Reshape layer: changes tensor shape without altering data.
 * E.g., (batch, 28, 28) → (batch, 28, 28, 1)
 */
public class Reshape implements Layer {

    private final int[] targetShape; // without batch dim
    private int[] inputShape;        // cached for backward

    public Reshape(int... targetShape) {
        this.targetShape = targetShape;
    }

    @Override
    public Tensor forward(Tensor input) {
        this.inputShape = Arrays.copyOfRange(input.shape, 1, input.shape.length);
        int batch = input.shape[0];
        int[] fullShape = new int[targetShape.length + 1];
        fullShape[0] = batch;
        System.arraycopy(targetShape, 0, fullShape, 1, targetShape.length);
        return input.reshape(fullShape);
    }

    @Override
    public Tensor backward(Tensor gradOutput) {
        int batch = gradOutput.shape[0];
        int[] fullShape = new int[inputShape.length + 1];
        fullShape[0] = batch;
        System.arraycopy(inputShape, 0, fullShape, 1, inputShape.length);
        return gradOutput.reshape(fullShape);
    }

    @Override
    public Tensor[] getWeights() { return new Tensor[0]; }

    @Override
    public Tensor[] getGradients() { return new Tensor[0]; }

    @Override
    public int[] outputShape(int[] inputShape) {
        return targetShape.clone();
    }

    @Override
    public String name() { return "Reshape" + Arrays.toString(targetShape); }
}
