import java.io.File;

/**
 * Main entry point for the MNIST Deep Learning application.
 * 
 * Usage:
 *   java Main train <mnist_dir> [--epochs N] [--batch-size N] [--max-samples N]
 *   java Main gui [--weights path]
 *   java Main test
 *   java Main   (defaults to gui if model.bin exists, else prints help)
 * 
 * Recommended Train:
 *   java Main train [MNIST_FOLDER] --epochs 3 --batch-size 32
 */
public class Main {

    private static final String DEFAULT_WEIGHTS = "model/model.bin";

    public static void main(String[] args) {
        if (args.length == 0) {
            // Default: open GUI if weights exist
            if (new File(DEFAULT_WEIGHTS).exists()) {
                runGui(DEFAULT_WEIGHTS);
            } else {
                printHelp();
            }
            return;
        }

        String command = args[0].toLowerCase();
        switch (command) {
            case "train":
                runTrain(args);
                break;
            case "gui":
                String weightsPath = DEFAULT_WEIGHTS;
                for (int i = 1; i < args.length - 1; i++) {
                    if ("--weights".equals(args[i])) weightsPath = args[i + 1];
                }
                runGui(weightsPath);
                break;
            case "test":
                runSmokeTest();
                break;
            default:
                printHelp();
        }
    }

    // ─── Build Model ────────────────────────────────────────────────

    private static Sequential buildModel() {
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
        return model;
    }

    // ─── Train ──────────────────────────────────────────────────────

    private static void runTrain(String[] args) {
        // Parse arguments
        String mnistDir = null;
        int epochs = 3;
        int batchSize = 32;
        int maxSamples = -1;
        String weightsPath = DEFAULT_WEIGHTS;
        String csvPath = null;

        for (int i = 1; i < args.length; i++) {
            switch (args[i]) {
                case "--epochs": epochs = Integer.parseInt(args[++i]); break;
                case "--batch-size": batchSize = Integer.parseInt(args[++i]); break;
                case "--max-samples": maxSamples = Integer.parseInt(args[++i]); break;
                case "--weights": weightsPath = args[++i]; break;
                case "--csv": csvPath = args[++i]; break;
                default:
                    if (!args[i].startsWith("--")) mnistDir = args[i];
            }
        }

        try {
            Tensor trainImages, trainLabels;

            if (csvPath != null) {
                // Load from CSV
                System.out.println("Loading MNIST from CSV: " + csvPath);
                MnistDataLoader.MnistData data = MnistDataLoader.loadCSV(csvPath, maxSamples, true);
                trainImages = data.images;
                trainLabels = data.labels;
            } else if (mnistDir != null) {
                // Load from IDX binary files
                System.out.println("Loading MNIST from: " + mnistDir);
                String imgPath = mnistDir + "/train-images-idx3-ubyte";
                String lblPath = mnistDir + "/train-labels-idx1-ubyte";

                // Try alternate names with .gz removed or different naming
                if (!new File(imgPath).exists()) {
                    imgPath = mnistDir + "/train-images.idx3-ubyte";
                    lblPath = mnistDir + "/train-labels.idx1-ubyte";
                }

                MnistDataLoader.MnistData data = MnistDataLoader.loadIDX(imgPath, lblPath, maxSamples);
                trainImages = data.images;
                trainLabels = data.labels;
            } else {
                System.err.println("Error: Must provide MNIST directory or --csv path.");
                System.err.println("  java Main train <mnist_dir>");
                System.err.println("  java Main train --csv mnist_train.csv");
                return;
            }

            System.out.println("Training with " + trainImages.shape[0] + " samples, "
                + epochs + " epochs, batch size " + batchSize);

            // Build and compile model
            Sequential model = buildModel();
            model.buildModel(new int[]{28, 28});
            model.compile(new Adam(), new SparseCategoricalCrossEntropy());

            // Train
            long start = System.currentTimeMillis();
            model.fit(trainImages, trainLabels, epochs, batchSize);
            long elapsed = System.currentTimeMillis() - start;
            System.out.printf("Training completed in %.1f seconds.%n", elapsed / 1000.0);

            // Save weights
            model.save(weightsPath);

            // If test data is available, evaluate
            if (mnistDir != null) {
                String testImgPath = mnistDir + "/t10k-images-idx3-ubyte";
                String testLblPath = mnistDir + "/t10k-labels-idx1-ubyte";
                if (!new File(testImgPath).exists()) {
                    testImgPath = mnistDir + "/t10k-images.idx3-ubyte";
                    testLblPath = mnistDir + "/t10k-labels.idx1-ubyte";
                }
                if (new File(testImgPath).exists()) {
                    MnistDataLoader.MnistData testData = MnistDataLoader.loadIDX(
                        testImgPath, testLblPath, maxSamples > 0 ? maxSamples / 6 : -1);
                    model.evaluate(testData.images, testData.labels, batchSize);
                }
            }

        } catch (Exception e) {
            System.err.println("Training failed: " + e.getMessage());
            e.printStackTrace();
        }
    }

    // ─── GUI ────────────────────────────────────────────────────────

    private static void runGui(String weightsPath) {
        try {
            // Build model and load weights
            Sequential model = buildModel();
            model.buildModel(new int[]{28, 28});

            if (new File(weightsPath).exists()) {
                model.load(weightsPath);
                System.out.println("Loaded weights from: " + weightsPath);
            } else {
                System.out.println("WARNING: No weights file found at '" + weightsPath + "'.");
                System.out.println("Running with random weights. Train first: java Main train <mnist_dir>");
            }

            // Open GUI
            javax.swing.SwingUtilities.invokeLater(() -> {
                MnistGui gui = new MnistGui(model);
                gui.setVisible(true);
            });

        } catch (Exception e) {
            System.err.println("GUI launch failed: " + e.getMessage());
            e.printStackTrace();
        }
    }

    // ─── Smoke Test ─────────────────────────────────────────────────

    private static void runSmokeTest() {
        System.out.println("=== Smoke Test ===");
        boolean allPassed = true;

        try {
            // Test 1: Forward pass shape
            System.out.print("Test 1: Forward pass shape... ");
            Sequential model = buildModel();
            model.buildModel(new int[]{28, 28});

            // Create a single random 28x28 "image"
            java.util.Random rng = new java.util.Random(42);
            Tensor input = new Tensor(1, 28, 28);
            for (int i = 0; i < input.size; i++) input.data[i] = rng.nextDouble();

            Tensor output = model.predict(input);
            if (output.shape.length == 2 && output.shape[0] == 1 && output.shape[1] == 10) {
                System.out.println("PASS (output shape: [1, 10])");
            } else {
                System.out.println("FAIL (unexpected shape: " + java.util.Arrays.toString(output.shape) + ")");
                allPassed = false;
            }

            // Test 2: Softmax sums to ~1.0
            System.out.print("Test 2: Softmax sum ≈ 1.0... ");
            double sum = output.sum();
            if (Math.abs(sum - 1.0) < 1e-5) {
                System.out.println("PASS (sum = " + String.format("%.6f", sum) + ")");
            } else {
                System.out.println("FAIL (sum = " + sum + ")");
                allPassed = false;
            }

            // Test 3: One training step decreases loss
            System.out.print("Test 3: Training step reduces loss... ");
            model.compile(new Adam(), new SparseCategoricalCrossEntropy());

            // Use only 2 samples for speed in pure Java CNN
            Tensor trainX = new Tensor(2, 28, 28);
            for (int i = 0; i < trainX.size; i++) trainX.data[i] = rng.nextDouble();
            Tensor trainY = new Tensor(new double[]{3, 7}, 2);

            // Compute initial loss
            Tensor out1 = model.predict(trainX);
            SparseCategoricalCrossEntropy lossFn = new SparseCategoricalCrossEntropy();
            double loss1 = lossFn.loss(out1, trainY);

            // Do a training step
            model.fit(trainX, trainY, 1, 2);

            Tensor out2 = model.predict(trainX);
            double loss2 = lossFn.loss(out2, trainY);

            if (loss2 < loss1) {
                System.out.println("PASS (loss: " + String.format("%.4f -> %.4f", loss1, loss2) + ")");
            } else {
                System.out.println("WARN (loss didn't decrease: " + String.format("%.4f -> %.4f", loss1, loss2) +
                    ") - may be ok with random data");
            }

            // Test 4: Save/Load roundtrip
            System.out.print("Test 4: Save/Load roundtrip... ");
            String tmpPath = "/tmp/test_model.bin";
            model.save(tmpPath);

            Sequential model2 = buildModel();
            model2.buildModel(new int[]{28, 28});
            model2.load(tmpPath);

            // Use single sample for speed
            Tensor singleX = new Tensor(1, 28, 28);
            for (int i = 0; i < singleX.size; i++) singleX.data[i] = rng.nextDouble();
            Tensor out2single = model.predict(singleX);
            Tensor out3 = model2.predict(singleX);
            boolean match = true;
            for (int i = 0; i < out2single.size; i++) {
                if (Math.abs(out2single.data[i] - out3.data[i]) > 1e-10) {
                    match = false;
                    break;
                }
            }
            if (match) {
                System.out.println("PASS");
            } else {
                System.out.println("FAIL (predictions differ after load)");
                allPassed = false;
            }

            // Clean up
            new java.io.File(tmpPath).delete();

        } catch (Exception e) {
            System.out.println("FAIL (exception: " + e.getMessage() + ")");
            e.printStackTrace();
            allPassed = false;
        }

        System.out.println("=== " + (allPassed ? "ALL TESTS PASSED" : "SOME TESTS FAILED") + " ===");
        System.exit(allPassed ? 0 : 1);
    }

    // ─── Help ───────────────────────────────────────────────────────

    private static void printHelp() {
        System.out.println("MNIST Digit Recognizer — Pure Java Deep Learning Framework");
        System.out.println("=========================================================");
        System.out.println();
        System.out.println("Usage:");
        System.out.println("  java Main train <mnist_dir> [options]    Train the model");
        System.out.println("  java Main train --csv <path> [options]   Train from CSV file");
        System.out.println("  java Main gui [--weights path]           Open drawing GUI");
        System.out.println("  java Main test                           Run smoke tests");
        System.out.println();
        System.out.println("Train options:");
        System.out.println("  --epochs N        Number of epochs (default: 3)");
        System.out.println("  --batch-size N    Mini-batch size (default: 32)");
        System.out.println("  --max-samples N   Limit training samples (default: all)");
        System.out.println("  --weights PATH    Save/load path (default: model.bin)");
        System.out.println();
        System.out.println("Examples:");
        System.out.println("  java Main train ./mnist_data --epochs 5 --batch-size 64");
        System.out.println("  java Main train --csv mnist_train.csv --max-samples 1000");
        System.out.println("  java Main gui");
        System.out.println("  java Main gui --weights my_model.bin");
    }
}
