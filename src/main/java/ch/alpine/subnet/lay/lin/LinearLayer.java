// code by jph
package ch.alpine.subnet.lay.lin;

import java.util.random.RandomGenerator;

import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.ext.PackageTestAccess;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.red.Total;

/** inspired by
 * <a href="https://reference.wolfram.com/language/ref/LinearLayer.html">LinearLayer</a> */
public class LinearLayer extends MatrixLayer {
  /** Dimensions: d_out */
  @PackageTestAccess
  Tensor b;
  // ---
  /** Dimensions: d_out */
  private transient Tensor gb;

  public LinearLayer(int d_in, int d_out) {
    super(d_in, d_out);
    b = ConstantArray.of(DoubleScalar.INDETERMINATE, d_out);
  }

  @Override
  public Tensor forward(Tensor x) {
    return outputCache = super.forward(x).add(b);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    return outputCache = TensorMap.of(b::add, super.forwardBatch(X));
  }

  /** Backward pass: computes gradients with respect to weights, bias, and i[...]
   * - grad_output shape: (batch_size, out_features) -> dL/dY */
  @Override
  public Tensor back(Tensor gradOutput) {
    gb = gradOutput;
    return super.back(gradOutput);
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    // Dimensions[gb] = d_out
    gb = Total.of(gradOutput);
    return super.backBatch(gradOutput);
  }

  @Override
  public void initialize(RandomGenerator randomGenerator) {
    super.initialize(randomGenerator);
    b = b.maps(Scalar::zero);
  }

  @Override // from ParametricLayer
  public Tensor parameters() {
    return Tensors.byRef(super.parameters(), b);
  }

  @Override // from ParametricLayer
  public Tensor gradient(boolean decayInLoss) {
    return Tensors.byRef(super.gradient(decayInLoss), gb);
  }

  @Override // from ParametricLayer
  public void step(boolean decayInLoss, Tensor delta, Scalar eta) {
    Tensor[] deltas = delta.stream().toArray(Tensor[]::new);
    super.step(decayInLoss, deltas[0], eta);
    b = b.add(deltas[1].multiply(eta.negate()));
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("LinearLayer", Dimensions.of(W), Dimensions.of(b), netRegularization);
  }
}
