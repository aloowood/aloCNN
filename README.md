# aloCNN - Java Deep Learning Framework

## About The Project
aloCNN is a modular Deep Learning framework built entirely from scratch in Java (pure Java) for MNIST digit recognition. This project does not rely on any third-party machine learning libraries (such as Keras, TensorFlow, PyTorch). Everything from multi-dimensional tensor mathematics to layer architectures, activation functions, and optimization algorithms has been implemented from the ground up using pure Java.

## Features
- **Core Layers:** `Conv2D`, `MaxPooling2D`, `Dense`, `Flatten`, `Reshape`
- **Activations & Loss:** `ReLU`, `Softmax`, `SparseCategoricalCrossEntropy`
- **Optimization:** `Adam` optimizer
- **Mathematics:** Multi-dimensional `Tensor` operations
- **Model Architecture:** Sequential model structure (`Sequential`)
- **Drawing and Inference GUI:** A Java Swing-based interface that allows users to draw digits and receive real-time predictions from the model.
- **Command Line Interface (CLI):** Flexibility to perform operations like model training, architecture verification tests (smoke testing), and launching the GUI directly from the terminal.

## Requirements
- Java SE (JDK 8 or newer recommended)
- MNIST dataset folder (Binary IDX or CSV format)

## Setup and Execution

To compile the project files and run the application on Linux/macOS, you can use the provided `run.sh` helper script:

```bash
./run.sh [command] [arguments]
```

Alternatively, you can manually compile and run the project using standard Java commands:
```bash
# Compile source files into the bin/ directory
mkdir -p bin
javac -d bin src/com/muhsin/aloCNN/*.java

# Run the application
java -Xss8m -Xmx512m -cp bin Main [command] [arguments]
```

## CLI Usage

### 1. Launching the GUI
To start the digit drawing application with a pre-trained model (default location: `model/model.bin`), you can simply run:
```bash
./run.sh gui
```
If you want to use a specific weights file (e.g., `my_model.bin`), you can provide the `--weights` parameter:
```bash
./run.sh gui --weights my_model.bin
```

### 2. Model Training
You can start training by specifying the target directory containing the MNIST dataset:
```bash
./run.sh train ./mnist_data --epochs 3 --batch-size 32
```

Alternatively, the model can be trained using an MNIST dataset in **CSV format**:
```bash
./run.sh train --csv mnist_train.csv --max-samples 1000
```
By default, the resulting model weights will be saved as `model.bin`. If you want to specify a different path, use the `--weights` option:
```bash
./run.sh train ./mnist_data --weights model/cnn_model.bin
```

### 3. Smoke Test and Verification
A system smoke test is provided to verify network architecture, mathematical operations, tensor transformations, forward pass shapes, and model save/load functionality:
```bash
./run.sh test
```
This command tests the model's structure and will output an "ALL TESTS PASSED" message upon success, helping to quickly identify any faults.

## Project Structure
- `src/com/muhsin/aloCNN/`: Main workspace containing the Java source code.
- `model/`: Recommended folder to store model weights (`model.bin`) trained by the application.
- `data/`: Location to store MNIST IDX or CSV data required for training.
- `bin/`: Directory where the compiled `.class` files are placed.
- `run.sh`: Wrapper shell script for compiling the source code and launching the Main class.

---

*This educational project was developed from scratch to demonstrate how deep learning frameworks (like TensorFlow/Keras) operate under the hood, and to transparently examine weight optimization processes using object-oriented principles in Java.*
