// code by gemini
package ch.alpine.subare.net.lay;

import java.io.Serializable;
import java.util.random.RandomGenerator;

import ch.alpine.subare.net.reg.L2Regularization;
import ch.alpine.subare.net.reg.NetRegularization;
import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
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

public class ImprovedConvolution1DLayer implements TrainableNetLayer, Serializable {
  /** Dimensions: kernelSize x inChannels x outChannels */
  @PackageTestAccess
  Tensor W;
  public NetRegularization netRegularization = new L2Regularization(RealScalar.of(0.001));
  private final int kernelSize;
  private final int inChannels;
  private final int outChannels;
  private transient Tensor inputCache;
  transient Tensor outputCache;
  private transient Tensor gW;

  public ImprovedConvolution1DLayer(int kernelSize, int inChannels, int outChannels) {
    this.kernelSize = Integers.requirePositive(kernelSize);
    this.inChannels = Integers.requirePositive(inChannels);
    this.outChannels = Integers.requirePositive(outChannels);
    this.W = ConstantArray.of(DoubleScalar.INDETERMINATE, kernelSize, inChannels, outChannels);
  }

  private Tensor forwardSingle(Tensor x) {
    int outLength = Integers.requirePositive(x.length() - kernelSize + 1);
    return Tensors.vector(t -> {
      Tensor sum = ConstantArray.of(RealScalar.ZERO, outChannels);
      for (int j = 0; j < kernelSize; ++j) {
        sum = sum.add(x.get(t + j).dot(W.get(j)));
      }
      return sum;
    }, outLength);
  }

  private Tensor backSingle(Tensor x, Tensor gradOutput) {
    int length = x.length();
    int expectedOutLength = Integers.requirePositive(length - kernelSize + 1);
    if (gradOutput.length() != expectedOutLength) {
      throw new IllegalArgumentException("Invalid gradOutput length");
    }
    Tensor gWLocal = ConstantArray.of(RealScalar.ZERO, kernelSize, inChannels, outChannels).copy();
    Tensor gXLocal = ConstantArray.of(RealScalar.ZERO, length, inChannels).copy();
    for (int t = 0; t < expectedOutLength; ++t) {
      Tensor gy = gradOutput.get(t);
      for (int j = 0; j < kernelSize; ++j) {
        int idx = t + j;
        Tensor dw = TensorProduct.of(x.get(idx), gy);
        Tensor dx = W.get(j).dot(gy);
        gWLocal.set(gWLocal.get(j).add(dw), j);
        gXLocal.set(gXLocal.get(idx).add(dx), idx);
      }
    }
    gW = gW.add(gWLocal);
    return gXLocal;
  }

  @Override
  public Tensor forward(Tensor x) {
    inputCache = x;
    return outputCache = forwardSingle(x);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    inputCache = X;
    return outputCache = Tensor.of(X.stream().map(this::forwardSingle));
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    gW = ConstantArray.of(RealScalar.ZERO, kernelSize, inChannels, outChannels);
    return backSingle(inputCache, gradOutput);
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    gW = ConstantArray.of(RealScalar.ZERO, kernelSize, inChannels, outChannels);
    return Array.of(b -> backSingle(inputCache.get(b), gradOutput.get(b)), inputCache.length());
  }

  @Override
  public void initialize(RandomGenerator randomGenerator) {
    Scalar sigma = Sqrt.FUNCTION.apply(Rational.of(2, kernelSize * inChannels));
    Distribution distribution = NormalDistribution.of(RealScalar.ZERO, sigma);
    W = RandomVariate.of(distribution, randomGenerator, kernelSize, inChannels, outChannels);
  }

  @Override
  public Tensor parameters() {
    return W;
  }

  @Override
  public Tensor gradient(boolean decayInLoss) {
    return gW.add(netRegularization.gradient(decayInLoss, W));
  }

  @Override
  public void step(boolean decayInLoss, Tensor delta, Scalar eta) {
    W = W.add(delta.add(netRegularization.sneakDecay(decayInLoss, W)).multiply(eta.negate()));
  }

  @Override
  public final Scalar reg_loss(boolean weightDecay) {
    return netRegularization.penalty(weightDecay, W);
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("Convolution1DLayer", Dimensions.of(W), netRegularization);
  }
}
