import java.awt.*;
import java.awt.event.*;
import java.awt.image.BufferedImage;
import javax.swing.*;

/**
 * Swing-based MNIST digit recognizer GUI.
 * Features:
 *   - 280×280 black canvas with white brush for drawing
 *   - Predict button: downscales to 28×28, normalizes, feeds to model
 *   - Clear button: resets canvas
 *   - Confidence bar chart for all 10 digits
 */
public class MnistGui extends JFrame {

    private static final int CANVAS_SIZE = 280;
    private static final int CELL_SIZE = CANVAS_SIZE / 28; // 10
    private static final int BRUSH_RADIUS = 16;

    private final BufferedImage canvas;
    private final Graphics2D canvasGraphics;
    private final Sequential model;

    private final JLabel predictionLabel;
    private final ConfidencePanel confidencePanel;
    private final DrawPanel drawPanel;

    private int lastX = -1, lastY = -1;

    public MnistGui(Sequential model) {
        super("aloCNN");
        this.model = model;

        // Set up canvas image
        canvas = new BufferedImage(CANVAS_SIZE, CANVAS_SIZE, BufferedImage.TYPE_INT_RGB);
        canvasGraphics = canvas.createGraphics();
        canvasGraphics.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        clearCanvas();

        // Main layout
        setLayout(new BorderLayout(10, 10));
        setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);

        // ─── Drawing Panel ──────────────────────────────────────────
        drawPanel = new DrawPanel();
        drawPanel.setPreferredSize(new Dimension(CANVAS_SIZE, CANVAS_SIZE));
        drawPanel.setBorder(BorderFactory.createLineBorder(new Color(100, 100, 255), 2));

        drawPanel.addMouseListener(new MouseAdapter() {
            @Override
            public void mousePressed(MouseEvent e) {
                lastX = e.getX();
                lastY = e.getY();
                drawDot(lastX, lastY);
                drawPanel.repaint();
            }

            @Override
            public void mouseReleased(MouseEvent e) {
                lastX = -1;
                lastY = -1;
            }
        });

        drawPanel.addMouseMotionListener(new MouseMotionAdapter() {
            @Override
            public void mouseDragged(MouseEvent e) {
                int x = e.getX();
                int y = e.getY();
                if (lastX >= 0) {
                    drawLine(lastX, lastY, x, y);
                }
                lastX = x;
                lastY = y;
                drawPanel.repaint();
            }
        });

        // ─── Right Side: Prediction + Confidence ────────────────────
        JPanel rightPanel = new JPanel();
        rightPanel.setLayout(new BorderLayout(5, 5));
        rightPanel.setBackground(new Color(30, 30, 40));
        rightPanel.setBorder(BorderFactory.createEmptyBorder(10, 10, 10, 10));

        predictionLabel = new JLabel("Draw a digit", SwingConstants.CENTER);
        predictionLabel.setFont(new Font("SansSerif", Font.BOLD, 28));
        predictionLabel.setForeground(new Color(100, 200, 255));
        predictionLabel.setPreferredSize(new Dimension(250, 60));
        rightPanel.add(predictionLabel, BorderLayout.NORTH);

        confidencePanel = new ConfidencePanel();
        confidencePanel.setPreferredSize(new Dimension(250, CANVAS_SIZE - 60));
        rightPanel.add(confidencePanel, BorderLayout.CENTER);

        // ─── Bottom: Buttons ────────────────────────────────────────
        JPanel buttonPanel = new JPanel(new FlowLayout(FlowLayout.CENTER, 20, 10));
        buttonPanel.setBackground(new Color(30, 30, 40));

        JButton predictBtn = createStyledButton("Predict", new Color(50, 150, 80));
        predictBtn.addActionListener(e -> doPrediction());

        JButton clearBtn = createStyledButton("Clear", new Color(180, 60, 60));
        clearBtn.addActionListener(e -> {
            clearCanvas();
            predictionLabel.setText("Draw a digit");
            confidencePanel.setConfidences(null);
            drawPanel.repaint();
            confidencePanel.repaint();
        });

        buttonPanel.add(predictBtn);
        buttonPanel.add(clearBtn);

        // ─── Assembly ───────────────────────────────────────────────
        JPanel centerPanel = new JPanel(new FlowLayout(FlowLayout.CENTER, 15, 15));
        centerPanel.setBackground(new Color(30, 30, 40));
        centerPanel.add(drawPanel);
        centerPanel.add(rightPanel);

        add(centerPanel, BorderLayout.CENTER);
        add(buttonPanel, BorderLayout.SOUTH);

        getContentPane().setBackground(new Color(30, 30, 40));

        pack();
        setLocationRelativeTo(null);
        setResizable(false);
    }

    // ─── Drawing ────────────────────────────────────────────────────

    private void drawDot(int x, int y) {
        canvasGraphics.setColor(Color.WHITE);
        canvasGraphics.fillOval(x - BRUSH_RADIUS, y - BRUSH_RADIUS,
                                BRUSH_RADIUS * 2, BRUSH_RADIUS * 2);
    }

    private void drawLine(int x1, int y1, int x2, int y2) {
        canvasGraphics.setColor(Color.WHITE);
        canvasGraphics.setStroke(new BasicStroke(BRUSH_RADIUS * 2, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
        canvasGraphics.drawLine(x1, y1, x2, y2);
    }

    private void clearCanvas() {
        canvasGraphics.setColor(Color.BLACK);
        canvasGraphics.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    }

    // ─── Prediction ─────────────────────────────────────────────────

    private void doPrediction() {
        // Downscale 280×280 → 28×28 using area averaging
        double[] pixels = new double[28 * 28];
        for (int i = 0; i < 28; i++) {
            for (int j = 0; j < 28; j++) {
                double sum = 0;
                for (int di = 0; di < CELL_SIZE; di++) {
                    for (int dj = 0; dj < CELL_SIZE; dj++) {
                        int px = j * CELL_SIZE + dj;
                        int py = i * CELL_SIZE + di;
                        if (px < CANVAS_SIZE && py < CANVAS_SIZE) {
                            int rgb = canvas.getRGB(px, py);
                            int gray = (rgb >> 16) & 0xFF; // Red channel (grayscale)
                            sum += gray;
                        }
                    }
                }
                pixels[i * 28 + j] = (sum / (CELL_SIZE * CELL_SIZE)) / 255.0;
            }
        }

        // Create input tensor [1, 28, 28]
        Tensor input = new Tensor(pixels, 1, 28, 28);

        // Predict
        Tensor output = model.predict(input);

        // Find argmax and display
        int predicted = output.argmax();
        double confidence = output.data[predicted];
        predictionLabel.setText("Predicted: " + predicted + " (" + String.format("%.1f%%", confidence * 100) + ")");

        // Update confidence bars
        double[] confs = new double[10];
        System.arraycopy(output.data, 0, confs, 0, 10);
        confidencePanel.setConfidences(confs);
        confidencePanel.repaint();
    }

    // ─── Inner Classes ──────────────────────────────────────────────

    private class DrawPanel extends JPanel {
        @Override
        protected void paintComponent(Graphics g) {
            super.paintComponent(g);
            g.drawImage(canvas, 0, 0, null);
        }
    }

    private static class ConfidencePanel extends JPanel {
        private double[] confidences;

        ConfidencePanel() {
            setBackground(new Color(30, 30, 40));
        }

        void setConfidences(double[] confidences) {
            this.confidences = confidences;
        }

        @Override
        protected void paintComponent(Graphics g) {
            super.paintComponent(g);
            Graphics2D g2 = (Graphics2D) g;
            g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);

            int w = getWidth();
            int h = getHeight();
            int barHeight = (h - 20) / 10 - 4;
            int maxBarWidth = w - 60;

            g2.setFont(new Font("SansSerif", Font.BOLD, 14));

            for (int digit = 0; digit < 10; digit++) {
                int y = 10 + digit * (barHeight + 4);
                double conf = (confidences != null) ? confidences[digit] : 0;

                // Label
                g2.setColor(new Color(200, 200, 220));
                g2.drawString(String.valueOf(digit), 5, y + barHeight - 3);

                // Background bar
                g2.setColor(new Color(60, 60, 80));
                g2.fillRoundRect(30, y, maxBarWidth, barHeight, 6, 6);

                // Confidence fill
                int barW = (int) (conf * maxBarWidth);
                if (barW > 0) {
                    Color barColor = (confidences != null && digit == maxIndex(confidences))
                        ? new Color(80, 200, 120) : new Color(80, 140, 220);
                    g2.setColor(barColor);
                    g2.fillRoundRect(30, y, barW, barHeight, 6, 6);
                }

                // Percentage text
                if (confidences != null) {
                    g2.setColor(new Color(220, 220, 240));
                    g2.setFont(new Font("SansSerif", Font.PLAIN, 11));
                    String pct = String.format("%.1f%%", conf * 100);
                    g2.drawString(pct, 32 + barW + 3, y + barHeight - 3);
                    g2.setFont(new Font("SansSerif", Font.BOLD, 14));
                }
            }
        }

        private int maxIndex(double[] arr) {
            int idx = 0;
            for (int i = 1; i < arr.length; i++) {
                if (arr[i] > arr[idx]) idx = i;
            }
            return idx;
        }
    }

    // ─── Styled Button ──────────────────────────────────────────────

    private JButton createStyledButton(String text, Color bgColor) {
        JButton btn = new JButton(text);
        btn.setFont(new Font("SansSerif", Font.BOLD, 16));
        btn.setForeground(Color.WHITE);
        btn.setBackground(bgColor);
        btn.setFocusPainted(false);
        btn.setBorderPainted(false);
        btn.setOpaque(true);
        btn.setPreferredSize(new Dimension(120, 40));
        btn.setCursor(new Cursor(Cursor.HAND_CURSOR));

        btn.addMouseListener(new MouseAdapter() {
            @Override
            public void mouseEntered(MouseEvent e) {
                btn.setBackground(bgColor.brighter());
            }
            @Override
            public void mouseExited(MouseEvent e) {
                btn.setBackground(bgColor);
            }
        });

        return btn;
    }
}
