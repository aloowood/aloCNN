import java.io.*;

/**
 * Loads MNIST data from standard IDX binary files or CSV format.
 * Returns Tensor objects normalized to [0, 1].
 * 
 * IDX file format:
 *   Images: magic=2051, count, rows, cols, pixel_data (unsigned bytes)
 *   Labels: magic=2049, count, label_data (unsigned bytes)
 * 
 * CSV format: each row is "label,pixel0,pixel1,...,pixel783"
 */
public class MnistDataLoader {

    /** Result container for loaded data. */
    public static class MnistData {
        public final Tensor images; // [N, 28, 28]
        public final Tensor labels; // [N]
        public final int count;

        public MnistData(Tensor images, Tensor labels, int count) {
            this.images = images;
            this.labels = labels;
            this.count = count;
        }
    }

    // ─── IDX Binary Format ──────────────────────────────────────────

    /**
     * Load images from an IDX3 file (e.g., train-images-idx3-ubyte).
     * @param path file path
     * @param maxSamples max samples to load (-1 for all)
     * @return Tensor [N, 28, 28] normalized to [0,1]
     */
    public static Tensor loadImages(String path, int maxSamples) throws IOException {
        try (DataInputStream dis = new DataInputStream(new BufferedInputStream(new FileInputStream(path)))) {
            int magic = dis.readInt();
            if (magic != 2051) throw new IOException("Invalid image file magic: " + magic);
            int count = dis.readInt();
            int rows = dis.readInt();
            int cols = dis.readInt();

            if (maxSamples > 0 && maxSamples < count) count = maxSamples;

            Tensor images = new Tensor(count, rows, cols);
            for (int i = 0; i < count; i++) {
                int base = i * rows * cols;
                for (int p = 0; p < rows * cols; p++) {
                    images.data[base + p] = (dis.readUnsignedByte()) / 255.0;
                }
            }
            System.out.println("Loaded " + count + " images from " + path);
            return images;
        }
    }

    /**
     * Load labels from an IDX1 file (e.g., train-labels-idx1-ubyte).
     * @param path file path
     * @param maxSamples max samples to load (-1 for all)
     * @return Tensor [N] with integer labels as doubles
     */
    public static Tensor loadLabels(String path, int maxSamples) throws IOException {
        try (DataInputStream dis = new DataInputStream(new BufferedInputStream(new FileInputStream(path)))) {
            int magic = dis.readInt();
            if (magic != 2049) throw new IOException("Invalid label file magic: " + magic);
            int count = dis.readInt();

            if (maxSamples > 0 && maxSamples < count) count = maxSamples;

            Tensor labels = new Tensor(count);
            for (int i = 0; i < count; i++) {
                labels.data[i] = dis.readUnsignedByte();
            }
            System.out.println("Loaded " + count + " labels from " + path);
            return labels;
        }
    }

    /**
     * Convenience: load both images and labels.
     */
    public static MnistData loadIDX(String imagePath, String labelPath, int maxSamples) throws IOException {
        Tensor images = loadImages(imagePath, maxSamples);
        Tensor labels = loadLabels(labelPath, maxSamples);
        int count = images.shape[0];
        return new MnistData(images, labels, count);
    }

    // ─── CSV Format ─────────────────────────────────────────────────

    /**
     * Load MNIST from a CSV file.
     * Each row: label, pixel0, pixel1, ..., pixel783
     * @param path CSV file path
     * @param maxSamples max samples (-1 for all)
     * @param hasHeader true if first line is a header
     * @return MnistData with images [N, 28, 28] and labels [N]
     */
    public static MnistData loadCSV(String path, int maxSamples, boolean hasHeader) throws IOException {
        // First pass: count lines
        int totalLines = 0;
        try (BufferedReader br = new BufferedReader(new FileReader(path))) {
            if (hasHeader) br.readLine();
            while (br.readLine() != null) totalLines++;
        }

        int count = (maxSamples > 0 && maxSamples < totalLines) ? maxSamples : totalLines;
        Tensor images = new Tensor(count, 28, 28);
        Tensor labels = new Tensor(count);

        try (BufferedReader br = new BufferedReader(new FileReader(path))) {
            if (hasHeader) br.readLine();
            for (int i = 0; i < count; i++) {
                String line = br.readLine();
                if (line == null) break;
                String[] parts = line.split(",");
                labels.data[i] = Double.parseDouble(parts[0]);
                int base = i * 784;
                for (int p = 0; p < 784; p++) {
                    images.data[base + p] = Double.parseDouble(parts[p + 1]) / 255.0;
                }
            }
        }
        System.out.println("Loaded " + count + " samples from CSV: " + path);
        return new MnistData(images, labels, count);
    }
}
