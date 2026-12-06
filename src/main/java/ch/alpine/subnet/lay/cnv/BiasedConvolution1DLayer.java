// code by gemini
package ch.alpine.subnet.lay.cnv;

import java.util.List;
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

/** A 1D convolutional layer with bias extending {@link Convolution1DLayer}.
 *
 * <p>inspired by
 * <a href="https://reference.wolfram.com/language/ref/ConvolutionLayer.html">ConvolutionLayer</a> */
class BiasedConvolution1DLayer extends Convolution1DLayer {
  /** Dimensions: d_out */
  @PackageTestAccess
  Tensor b;
  // ---
  /** Dimensions: d_out */
  private transient Tensor gb;

  protected BiasedConvolution1DLayer(int... dims) {
    super(dims);
    List<Integer> d_out = dims.length <= 2 //
        ? List.of()
        : List.of(dims[2]);
    b = ConstantArray.of(DoubleScalar.INDETERMINATE, d_out);
  }

  private Tensor addBias(Tensor seq) {
    return TensorMap.of(b::add, seq);
  }

  @Override
  public Tensor forward(Tensor x) {
    return addBias(super.forward(x));
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    return TensorMap.of(this::addBias, super.forwardBatch(X));
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    gb = Total.of(gradOutput);
    return super.back(gradOutput);
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    gb = gradOutput.stream() //
        .map(Total::of) //
        .reduce(Tensor::add) //
        .orElseThrow();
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
    return MathematicaFormat.concise("ConvolutionLayer", Dimensions.of(W), Dimensions.of(b), netRegularization);
  }
}
