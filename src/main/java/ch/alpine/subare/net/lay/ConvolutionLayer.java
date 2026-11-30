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
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.alg.Dimensions;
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
  /** Dimensions: kernelSize x d_in x d_out */
  @PackageTestAccess
  Tensor W;
  // ---
  public NetRegularization netRegularization = new L2Regularization(RealScalar.of(0.001));
  private final int kernelSize;
  private final int d_in;
  private final int d_out;
  /** Dimensions: length x d_in, or batch_size x length x d_in */
  private transient Tensor inputCache;
  /** Dimensions: out_length x d_out, or batch_size x out_length x d_out */
  transient Tensor outputCache;
  /** Dimensions: kernelSize x d_in x d_out */
  private transient Tensor gW;

  public ConvolutionLayer(int kernelSize, int d_in, int d_out) {
    Integers.requirePositive(kernelSize);
    Integers.requirePositive(d_in);
    Integers.requirePositive(d_out);
    this.kernelSize = kernelSize;
    this.d_in = d_in;
    this.d_out = d_out;
    W = ConstantArray.of(DoubleScalar.INDETERMINATE, kernelSize, d_in, d_out);
  }

  private int outLength(int inputLength) {
    int outLen = inputLength - kernelSize + 1;
    if (outLen <= 0) {
      throw new IllegalArgumentException("Input length " + inputLength + " < kernelSize " + kernelSize);
    }
    return outLen;
  }

  private Tensor convolveSingle(Tensor x) {
    int outLen = outLength(x.length());
    Tensor out = Tensors.empty();
    for (int t = 0; t < outLen; t++) {
      Tensor acc = ConstantArray.of(RealScalar.ZERO, d_out);
      for (int k = 0; k < kernelSize; k++) {
        acc = acc.add(x.get(t + k).dot(W.get(k)));
      }
      out.append(acc);
    }
    return out;
  }

  private Tensor backSingle(Tensor x, Tensor gradOutput, Tensor gradWeightAcc) {
    int length = x.length();
    int outLen = gradOutput.length();
    Tensor gradInput = ConstantArray.of(RealScalar.ZERO, length, d_in).copy();
    for (int t = 0; t < outLen; t++) {
      Tensor go = gradOutput.get(t);
      for (int k = 0; k < kernelSize; k++) {
        gradWeightAcc.set(gradWeightAcc.get(k).add(TensorProduct.of(x.get(t + k), go)), k);
        gradInput.set(gradInput.get(t + k).add(W.get(k).dot(go)), t + k);
      }
    }
    return gradInput;
  }

  @Override
  public Tensor forward(Tensor x) {
    inputCache = x;
    return outputCache = convolveSingle(x);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    inputCache = X;
    Tensor out = Tensors.empty();
    for (Tensor x : X) {
      out.append(convolveSingle(x));
    }
    return outputCache = out;
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    gW = ConstantArray.of(RealScalar.ZERO, Dimensions.of(W)).copy();
    return backSingle(inputCache, gradOutput, gW);
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    int batchSize = inputCache.length();
    gW = ConstantArray.of(RealScalar.ZERO, Dimensions.of(W)).copy();
    Tensor gradBatch = Tensors.empty();
    for (int b = 0; b < batchSize; b++) {
      gradBatch.append(backSingle(inputCache.get(b), gradOutput.get(b), gW));
    }
    return gradBatch;
  }

  @Override
  public void initialize(RandomGenerator randomGenerator) {
    List<Integer> dims = Dimensions.of(W);
    int fanIn = kernelSize * d_in;
    Scalar sigma = Sqrt.FUNCTION.apply(Rational.of(2, fanIn));
    Distribution distribution = NormalDistribution.of(RealScalar.ZERO, sigma);
    W = RandomVariate.of(distribution, randomGenerator, dims);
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
    return MathematicaFormat.concise("ConvolutionLayer", Dimensions.of(W), netRegularization);
  }
}
