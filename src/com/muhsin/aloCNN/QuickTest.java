/**
 * Minimal test to isolate where the CNN forward pass might fail or hang.
 */
public class QuickTest {
    public static void main(String[] args) {
        System.out.println("Starting QuickTest...");
        System.out.flush();

        try {
            // Step 1: Build model
            System.out.println("Step 1: Building model...");
            System.out.flush();
            Sequential model = new Sequential();
            model.addLayer(new Reshape(28, 28, 1));
            model.addLayer(new Conv2D(32, 3));
            model.addLayer(new ReLU());
            model.addLayer(new MaxPooling2D());
            model.addLayer(new Conv2D(64, 3));
            model.addLayer(new ReLU());
            model.addLayer(new MaxPooling2D());
            model.addLayer(new Flatten());
            model.addLayer(new Dense(128));
            model.addLayer(new ReLU());
            model.addLayer(new Dense(10));
            model.addLayer(new Softmax());
            model.buildModel(new int[]{28, 28});
            System.out.println("Model built OK.");
            System.out.flush();

            // Step 2: Create 1 sample
            System.out.println("Step 2: Creating input tensor [1,28,28]...");
            System.out.flush();
            java.util.Random rng = new java.util.Random(42);
            Tensor input = new Tensor(1, 28, 28);
            for (int i = 0; i < input.size; i++) input.data[i] = rng.nextDouble();
            System.out.println("Input created. size=" + input.size);
            System.out.flush();

            // Step 3: Forward pass layer by layer
            Tensor current = input;
            for (Layer layer : model.getLayers()) {
                System.out.print("  Forward through " + layer.name() + " input=" + java.util.Arrays.toString(current.shape) + " ... ");
                System.out.flush();
                long t0 = System.currentTimeMillis();
                current = layer.forward(current);
                long dt = System.currentTimeMillis() - t0;
                System.out.println("output=" + java.util.Arrays.toString(current.shape) + " (" + dt + "ms)");
                System.out.flush();
            }

            System.out.println("Final output: " + current);
            System.out.println("Sum = " + current.sum());
            System.out.println("Argmax = " + current.argmax());
            System.out.println("QuickTest PASSED.");

        } catch (Exception e) {
            System.err.println("QuickTest FAILED: " + e.getMessage());
            e.printStackTrace();
        }
    }
}
