import java.util.ArrayList;
import java.util.List;

/**
 * Adam optimizer.
 * Maintains first moment (m) and second moment (v) for each parameter tensor.
 * lr=0.001, β1=0.9, β2=0.999, ε=1e-8.
 */
public class Adam {

    private final double lr;
    private final double beta1;
    private final double beta2;
    private final double epsilon;
    private int t; // timestep

    // First and second moments for each parameter tensor
    private List<double[]> m;
    private List<double[]> v;
    private boolean initialized = false;

    public Adam() {
        this(0.001);
    }

    public Adam(double lr) {
        this(lr, 0.9, 0.999, 1e-8);
    }

    public Adam(double lr, double beta1, double beta2, double epsilon) {
        this.lr = lr;
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.epsilon = epsilon;
        this.t = 0;
    }

    /**
     * Initialize moment arrays based on layer parameters.
     */
    private void initialize(List<Layer> layers) {
        m = new ArrayList<>();
        v = new ArrayList<>();
        for (Layer layer : layers) {
            Tensor[] weights = layer.getWeights();
            for (Tensor w : weights) {
                m.add(new double[w.size]);
                v.add(new double[w.size]);
            }
        }
        initialized = true;
    }

    /**
     * Update all parameters of all layers using their accumulated gradients.
     */
    public void step(List<Layer> layers) {
        if (!initialized) initialize(layers);
        t++;

        int paramIdx = 0;
        for (Layer layer : layers) {
            Tensor[] weights = layer.getWeights();
            Tensor[] grads = layer.getGradients();

            for (int p = 0; p < weights.length; p++) {
                Tensor w = weights[p];
                Tensor g = grads[p];
                double[] mi = m.get(paramIdx);
                double[] vi = v.get(paramIdx);

                for (int i = 0; i < w.size; i++) {
                    // Update biased first moment
                    mi[i] = beta1 * mi[i] + (1 - beta1) * g.data[i];
                    // Update biased second moment
                    vi[i] = beta2 * vi[i] + (1 - beta2) * g.data[i] * g.data[i];

                    // Bias-corrected moments
                    double mHat = mi[i] / (1 - Math.pow(beta1, t));
                    double vHat = vi[i] / (1 - Math.pow(beta2, t));

                    // Update parameter
                    w.data[i] -= lr * mHat / (Math.sqrt(vHat) + epsilon);
                }
                paramIdx++;
            }
        }
    }

    /** Reset optimizer state (useful when loading new weights). */
    public void reset() {
        initialized = false;
        t = 0;
    }
}
