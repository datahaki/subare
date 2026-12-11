// code by gemini
// adapted by jph
package ch.alpine.subnet.lay.cnv;

import java.io.Serializable;
import java.util.List;
import java.util.function.IntFunction;
import java.util.random.RandomGenerator;

import ch.alpine.subnet.lay.TrainableNetLayer;
import ch.alpine.subnet.reg.NetRegularization;
import ch.alpine.subnet.reg.NetRegularizations;
import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.TensorSum;
import ch.alpine.tensor.TensorZip;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.api.TensorBinaryOperator;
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
public class Convolution1DLayer implements TrainableNetLayer, Serializable {
  private static final TensorBinaryOperator DOT_INNER = (a, b) -> b instanceof Scalar scalar //
      ? a.multiply(scalar)
      : a.dot(b);

  public static Convolution1DLayer of(boolean bias, int kernelSize, int d_in, int d_out) {
    return bias //
        ? new BiasedConvolution1DLayer(kernelSize, d_in, d_out)
        : new Convolution1DLayer(kernelSize, d_in, d_out);
  }

  public static Convolution1DLayer toScalar(boolean bias, int kernelSize, int d_in) {
    return bias //
        ? new BiasedConvolution1DLayer(kernelSize, d_in)
        : new Convolution1DLayer(kernelSize, d_in);
  }

  public static Convolution1DLayer scalar2scalar(boolean bias, int kernelSize) {
    return bias //
        ? new BiasedConvolution1DLayer(kernelSize)
        : new Convolution1DLayer(kernelSize);
  }

  private final List<Integer> dimsW;
  /** Dimensions: kernelSize x d_in x d_out */
  @PackageTestAccess
  Tensor W;
  // ---
  private final int kernelSize;
  NetRegularization netRegularization = NetRegularizations.l2(0.001);
  /** Dimensions: {length [, d_in]}, or {batch_size, length [, d_in]} */
  private transient Tensor inputCache;
  /** Dimensions: {kernelSize}, or {kernelSize, d_in}, or {kernelSize, d_in, d_out} */
  private transient Tensor gW;

  /** @param [dims[0]==kernelSize [, dims[1]==d_in [, dims[2]==d_out]]] */
  protected Convolution1DLayer(int... dims) {
    this.kernelSize = dims[0];
    dimsW = Integers.asList(dims);
    dimsW.forEach(Integers::requirePositive);
    W = ConstantArray.of(DoubleScalar.INDETERMINATE, dimsW);
  }

  private Tensor convolveSingle(Tensor x) {
    IntFunction<? extends Tensor> function = dimsW.size() == 1 //
        ? t -> x.block(List.of(t), List.of(kernelSize)).dot(W)
        : t -> TensorSum.sum(Tensor::dot, x.block(List.of(t), List.of(kernelSize)), W);
    return Tensors.vector(function, Integers.requirePositive(x.length() - kernelSize + 1));
  }

  private Tensor backSingle(Tensor x, Tensor gradOutput) {
    int length = x.length();
    int outLen = gradOutput.length();
    List<Integer> dgradIn = dimsW.size() == 1 //
        ? List.of(length)
        : List.of(length, dimsW.get(1));
    Tensor gradInput = Array.numericZeros(dgradIn);
    for (int t = 0; t < outLen; t++) {
      Tensor go = gradOutput.ref(t);
      for (int k = 0; k < kernelSize; k++) {
        int tk = t + k;
        gW.set(TensorProduct.of(x.ref(tk), go)::add, k);
        gradInput.set(DOT_INNER.apply(W.ref(k), go)::add, tk);
      }
    }
    return gradInput;
  }

  @Override // from NetLayer
  public Tensor forward(Tensor x) {
    return convolveSingle(inputCache = x);
  }

  @Override // from NetLayer
  public Tensor forwardBatch(Tensor X) {
    return TensorMap.of(this::convolveSingle, inputCache = X);
  }

  @Override // from NetLayer
  public Tensor back(Tensor gradOutput) {
    gW = Array.numericZeros(dimsW);
    return backSingle(inputCache, gradOutput);
  }

  @Override // from NetLayer
  public Tensor backBatch(Tensor gradOutput) {
    gW = Array.numericZeros(dimsW);
    return TensorZip.of(this::backSingle, inputCache, gradOutput);
  }

  @Override
  public void setRegularization(NetRegularization netRegularization) {
    this.netRegularization = netRegularization;
  }

  @Override // from TrainableNetLayer
  public void initialize(RandomGenerator randomGenerator) {
    int fanIn = dimsW.stream().limit(2).reduce(Math::multiplyExact).orElseThrow();
    Scalar sigma = Sqrt.FUNCTION.apply(Rational.of(2, fanIn));
    Distribution distribution = NormalDistribution.of(sigma.zero(), sigma);
    W = RandomVariate.of(distribution, randomGenerator, dimsW);
  }

  @Override // from TrainableNetLayer
  public Tensor parameters() {
    return W;
  }

  @Override // from TrainableNetLayer
  public final Scalar reg_loss(boolean weightDecay) {
    return netRegularization.penalty(weightDecay, W);
  }

  @Override // from NetOptimizable
  public Tensor gradient(boolean decayInLoss) {
    Tensor regGrad = netRegularization.gradient(decayInLoss, parameters());
    return gW.add(regGrad);
  }

  @Override // from NetOptimizable
  public void step(boolean decayInLoss, Tensor delta, Scalar eta) {
    Scalar eta_negate = eta.negate();
    Tensor dW = delta.add(netRegularization.sneakDecay(decayInLoss, W));
    W = W.add(dW.multiply(eta_negate));
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("ConvolutionLayer", dimsW, netRegularization);
  }
}
