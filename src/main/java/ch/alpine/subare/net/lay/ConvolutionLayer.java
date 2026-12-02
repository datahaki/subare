// code by gemini
package ch.alpine.subare.net.lay;

import java.io.Serializable;
import java.util.List;
import java.util.random.RandomGenerator;

import ch.alpine.subare.net.reg.L2Regularization;
import ch.alpine.subare.net.reg.NetRegularization;
import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Slash;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.ext.Integers;
import ch.alpine.tensor.ext.PackageTestAccess;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.lie.TensorProduct;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.sca.pow.Sqrt;

/** A 1D convolutional layer without bias.
 *
 * <p>inspired by
 * <a href="https://reference.wolfram.com/language/ref/ConvolutionLayer.html">ConvolutionLayer</a> */
public class ConvolutionLayer implements TrainableNetLayer, Serializable {
  private static final Scalar _0 = RealScalar.of(0.0);
  private final List<Integer> dimsW;
  /** Dimensions: kernelSize x d_in x d_out */
  @PackageTestAccess
  Tensor W;
  // ---
  public NetRegularization netRegularization = new L2Regularization(RealScalar.of(0.001));
  private final int kernelSize;
  private final int d_in;
  /** Dimensions: length x d_in, or batch_size x length x d_in */
  private transient Tensor inputCache;
  /** Dimensions: out_length x d_out, or batch_size x out_length x d_out */
  transient Tensor outputCache;
  /** Dimensions: kernelSize x d_in x d_out */
  private transient Tensor gW;

  /** @param kernelSize
   * @param d_in
   * @param d_out */
  public ConvolutionLayer(int... dims) {
    this.kernelSize = Integers.requirePositive(dims[0]);
    this.d_in = Integers.requirePositive(dims[1]);
    dimsW = Integers.asList(dims);
    W = ConstantArray.of(DoubleScalar.INDETERMINATE, dimsW);
  }

  private Tensor convolveSingle(Tensor x) {
    return Tensors.vector( //
        t -> Slash.sum(Tensor::dot, x.block(List.of(t), List.of(kernelSize)), W), //
        Integers.requirePositive(x.length() - kernelSize + 1));
  }

  private Tensor backSingle(Tensor x, Tensor gradOutput) {
    int length = x.length();
    int outLen = gradOutput.length();
    Tensor gradInput = Array.same(_0, length, d_in);
    for (int t = 0; t < outLen; t++) {
      Tensor go = gradOutput.byRef(t);
      for (int k = 0; k < kernelSize; k++) {
        int tk = t + k;
        gW.set(TensorProduct.of(x.byRef(tk), go)::add, k);
        if (dimsW.size() == 3)
          gradInput.set(W.byRef(k).dot(go)::add, tk);
        else {
          gradInput.set(W.byRef(k).multiply((Scalar) go)::add, tk);
        }
      }
    }
    return gradInput;
  }

  @Override
  public Tensor forward(Tensor x) {
    return outputCache = convolveSingle(inputCache = x);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    return outputCache = Slash.of(inputCache = X, this::convolveSingle);
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    gW = Array.same(_0, dimsW);
    return backSingle(inputCache, gradOutput);
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    gW = Array.same(_0, dimsW);
    return Slash.of(this::backSingle, inputCache, gradOutput);
  }

  @Override
  public void initialize(RandomGenerator randomGenerator) {
    int fanIn = kernelSize * d_in;
    Scalar sigma = Sqrt.FUNCTION.apply(Rational.of(2, fanIn));
    Distribution distribution = NormalDistribution.of(sigma.zero(), sigma);
    W = RandomVariate.of(distribution, randomGenerator, dimsW);
  }

  @Override // from ParametricLayer
  public Tensor parameters() {
    return W;
  }

  @Override // from ParametricLayer
  public Tensor gradient(boolean decayInLoss) {
    return gW.add(netRegularization.gradient(decayInLoss, W));
  }

  @Override // from ParametricLayer
  public void step(boolean decayInLoss, Tensor delta, Scalar eta) {
    Scalar eta_negate = eta.negate();
    Tensor dW = delta.add(netRegularization.sneakDecay(decayInLoss, W));
    W = W.add(dW.multiply(eta_negate));
  }

  @Override
  public final Scalar reg_loss(boolean weightDecay) {
    return netRegularization.penalty(weightDecay, W);
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("ConvolutionLayer", dimsW, netRegularization);
  }
}
