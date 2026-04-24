import java.util.Arrays;

/**
 * Flatten layer: reshapes [batch, ...] → [batch, prod(remaining dims)].
 */
public class Flatten implements Layer {

    private int[] inputShape; // cached for backward (without batch)

    @Override
    public Tensor forward(Tensor input) {
        this.inputShape = Arrays.copyOfRange(input.shape, 1, input.shape.length);
        int batch = input.shape[0];
        int flatSize = 1;
        for (int d : inputShape) flatSize *= d;
        return input.reshape(batch, flatSize);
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
        int flat = 1;
        for (int d : inputShape) flat *= d;
        return new int[]{flat};
    }

    @Override
    public String name() { return "Flatten"; }
}
