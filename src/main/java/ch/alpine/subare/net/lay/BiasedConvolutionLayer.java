// code by gemini
package ch.alpine.subare.net.lay;

import java.util.random.RandomGenerator;

import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Slash;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.Unprotect;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.ext.PackageTestAccess;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.red.Total;

/** A 1D convolutional layer with bias extending {@link ConvolutionLayer}.
 *
 * <p>inspired by
 * <a href="https://reference.wolfram.com/language/ref/ConvolutionLayer.html">ConvolutionLayer</a> */
public class BiasedConvolutionLayer extends ConvolutionLayer {
  // String tempDir = System.getProperty("java.io.tmpdir");
  // TODO more constructors
  /** Dimensions: d_out */
  @PackageTestAccess
  Tensor b;
  // ---
  /** Dimensions: d_out */
  private transient Tensor gb;

  public BiasedConvolutionLayer(int kernelSize, int d_in, int d_out) {
    super(kernelSize, d_in, d_out);
    b = ConstantArray.of(DoubleScalar.INDETERMINATE, d_out);
  }

  private Tensor addBias(Tensor seq) {
    return Slash.of(seq, b::add);
  }

  @Override
  public Tensor forward(Tensor x) {
    return outputCache = addBias(super.forward(x));
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    // TODO refactor
    Tensor out = Tensors.empty();
    for (Tensor seq : super.forwardBatch(X)) {
      out.append(addBias(seq));
    }
    return outputCache = out;
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    gb = Total.of(gradOutput);
    return super.back(gradOutput);
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    Tensor acc = ConstantArray.of(RealScalar.ZERO, b.length());
    for (Tensor seqGrad : gradOutput) {
      acc = acc.add(Total.of(seqGrad));
    }
    gb = acc;
    return super.backBatch(gradOutput);
  }

  @Override
  public void initialize(RandomGenerator randomGenerator) {
    super.initialize(randomGenerator);
    b = b.maps(Scalar::zero);
  }

  @Override // from ParametricLayer
  public Tensor parameters() {
    return Unprotect.byRef(super.parameters(), b);
  }

  @Override // from ParametricLayer
  public Tensor gradient(boolean decayInLoss) {
    return Unprotect.byRef(super.gradient(decayInLoss), gb);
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
