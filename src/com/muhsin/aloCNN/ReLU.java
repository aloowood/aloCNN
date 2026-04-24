/**
 * ReLU activation: max(0, x).
 * Backward: gradient is passed through where input > 0, zeroed otherwise.
 */
public class ReLU implements Layer {

    private Tensor input; // cached for backward

    @Override
    public Tensor forward(Tensor input) {
        this.input = input;
        Tensor output = new Tensor(input.shape.clone());
        for (int i = 0; i < input.size; i++) {
            output.data[i] = Math.max(0, input.data[i]);
        }
        return output;
    }

    @Override
    public Tensor backward(Tensor gradOutput) {
        Tensor gradInput = new Tensor(gradOutput.shape.clone());
        for (int i = 0; i < gradOutput.size; i++) {
            gradInput.data[i] = input.data[i] > 0 ? gradOutput.data[i] : 0;
        }
        return gradInput;
    }

    @Override
    public Tensor[] getWeights() { return new Tensor[0]; }

    @Override
    public Tensor[] getGradients() { return new Tensor[0]; }

    @Override
    public int[] outputShape(int[] inputShape) { return inputShape.clone(); }

    @Override
    public String name() { return "ReLU"; }
}
