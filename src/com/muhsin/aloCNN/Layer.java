/**
 * Interface for all neural network layers.
 * Each layer must support forward propagation, backward propagation,
 * and expose its trainable parameters for the optimizer.
 */
public interface Layer {

    /** Forward pass: compute output from input, caching what's needed for backward. */
    Tensor forward(Tensor input);

    /** Backward pass: compute gradient w.r.t. input given gradient of output. 
     *  Must also accumulate gradients for any trainable weights. */
    Tensor backward(Tensor gradOutput);

    /** Return trainable weight tensors (empty array if none). */
    Tensor[] getWeights();

    /** Return gradient tensors corresponding to weights (same order). */
    Tensor[] getGradients();

    /** Compute output shape given input shape (without batch dimension). */
    int[] outputShape(int[] inputShape);

    /** Layer name for display. */
    String name();

    /** Initialize weights given the resolved input shape (without batch dim). */
    default void build(int[] inputShape) { }
}
