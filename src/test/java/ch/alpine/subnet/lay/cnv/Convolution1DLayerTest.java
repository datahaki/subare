// code by gemini
package ch.alpine.subnet.lay.cnv;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.function.Function;
import java.util.random.RandomGenerator;

import org.junit.jupiter.api.Test;

import ch.alpine.subnet.reg.L2Regularization;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.alg.Flatten;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.red.Total;
import ch.alpine.tensor.sca.Abs;

class Convolution1DLayerTest {
  private static final double EPS = 1e-6;
  private static final double TOL = 1e-4;

  private static Scalar scalarLoss(Tensor output) {
    Tensor squared = output.maps(s -> s.multiply(s));
    return (Scalar) Total.of(Flatten.of(squared));
  }

  private static int[] unflattenIndex(int flatIdx, List<Integer> dims) {
    int[] coords = new int[dims.size()];
    int rem = flatIdx;
    for (int i = dims.size() - 1; i >= 0; i--) {
      int dim = dims.get(i);
      coords[i] = rem % dim;
      rem /= dim;
    }
    return coords;
  }

  private static Tensor numericalGradTensor(Tensor param, Function<Tensor, Scalar> evalLoss) {
    List<Integer> dims = Dimensions.of(param);
    Tensor grad = ConstantArray.of(RealScalar.ZERO, dims).copy();
    int totalElements = dims.stream().reduce(1, (a, b) -> a * b);
    Scalar twoEps = RealScalar.of(2.0 * EPS);
    Scalar epsScalar = RealScalar.of(EPS);
    for (int flatIdx = 0; flatIdx < totalElements; flatIdx++) {
      int[] coords = unflattenIndex(flatIdx, dims);
      Tensor plus = param.copy();
      Tensor minus = param.copy();
      Scalar orig = (Scalar) param.get(coords);
      plus.set(orig.add(epsScalar), coords);
      minus.set(orig.subtract(epsScalar), coords);
      Scalar central = evalLoss.apply(plus).subtract(evalLoss.apply(minus)).divide(twoEps);
      grad.set(central, coords);
    }
    return grad;
  }

  private static double maxAbsDiff(Tensor a, Tensor b) {
    Tensor diff = a.subtract(b).maps(Abs.FUNCTION);
    return Flatten.of(diff).stream().mapToDouble(t -> ((Scalar) t).number().doubleValue()).max().orElse(0.0);
  }

  private static void assertCloseToNumerical(Tensor actual, Tensor param, Function<Tensor, Scalar> evalLoss) {
    Tensor numerical = numericalGradTensor(param, evalLoss);
    assertTrue(maxAbsDiff(actual, numerical) < TOL);
  }

  @Test
  void testConvolutionLayerSingle() {
    RandomGenerator rng = new Random(42);
    int kernelSize = 3;
    int d_in = 2;
    int d_out = 4;
    int length = 6;
    Convolution1DLayer layer = new Convolution1DLayer(kernelSize, d_in, d_out);
    layer.netRegularization = new L2Regularization(RealScalar.of(0.05));
    layer.initialize(rng);
    Tensor x = RandomVariate.of(NormalDistribution.standard(), rng, length, d_in);
    Tensor y = layer.forward(x);
    assertEquals(Arrays.asList(length - kernelSize + 1, d_out), Dimensions.of(y));
    Tensor gradOutput = y.maps(s -> s.multiply(RealScalar.TWO));
    Tensor gradInputActual = layer.back(gradOutput);
    assertEquals(Dimensions.of(x), Dimensions.of(gradInputActual));
    Tensor gradWeightActual = layer.gradient(true);
    Tensor baseW = layer.W.copy();
    assertCloseToNumerical(gradWeightActual, baseW, w -> {
      layer.W = w;
      return scalarLoss(layer.forward(x)).add(layer.reg_loss(true));
    });
    layer.W = baseW;
    assertCloseToNumerical(gradInputActual, x, inp -> scalarLoss(layer.forward(inp)));
  }

  @Test
  void testConvolutionLayerBatch() {
    RandomGenerator rng = new Random(123);
    int kernelSize = 2;
    int d_in = 3;
    int d_out = 2;
    int batchSize = 3;
    int length = 5;
    Convolution1DLayer layer = new Convolution1DLayer(kernelSize, d_in, d_out);
    layer.netRegularization = new L2Regularization(RealScalar.of(0.02));
    layer.initialize(rng);
    Tensor X = RandomVariate.of(NormalDistribution.standard(), rng, batchSize, length, d_in);
    Tensor Y = layer.forwardBatch(X);
    assertEquals(Arrays.asList(batchSize, length - kernelSize + 1, d_out), Dimensions.of(Y));
    Tensor gradOutput = Y.maps(s -> s.multiply(RealScalar.TWO));
    Tensor gradInputActual = layer.backBatch(gradOutput);
    assertEquals(Dimensions.of(X), Dimensions.of(gradInputActual));
    Tensor gradWeightActual = layer.gradient(true);
    Tensor baseW = layer.W.copy();
    assertCloseToNumerical(gradWeightActual, baseW, w -> {
      layer.W = w;
      return scalarLoss(layer.forwardBatch(X)).add(layer.reg_loss(true));
    });
    layer.W = baseW;
    assertCloseToNumerical(gradInputActual, X, inp -> scalarLoss(layer.forwardBatch(inp)));
  }

  @Test
  void testBiasedConvolutionLayerSingle() {
    RandomGenerator rng = new Random(77);
    int kernelSize = 3;
    int d_in = 2;
    int d_out = 3;
    int length = 6;
    BiasedConvolution1DLayer layer = new BiasedConvolution1DLayer(kernelSize, d_in, d_out);
    layer.netRegularization = new L2Regularization(RealScalar.of(0.01));
    layer.initialize(rng);
    layer.b = RandomVariate.of(NormalDistribution.standard(), rng, d_out);
    Tensor x = RandomVariate.of(NormalDistribution.standard(), rng, length, d_in);
    Tensor y = layer.forward(x);
    Tensor gradOutput = y.maps(s -> s.multiply(RealScalar.TWO));
    Tensor gradInputActual = layer.back(gradOutput);
    Tensor grads = layer.gradient(true);
    Tensor gradWeightActual = grads.get(0);
    Tensor gradBiasActual = grads.get(1);
    Tensor baseW = layer.W.copy();
    Tensor baseB = layer.b.copy();
    assertCloseToNumerical(gradWeightActual, baseW, w -> {
      layer.W = w;
      return scalarLoss(layer.forward(x)).add(layer.reg_loss(true));
    });
    layer.W = baseW;
    assertCloseToNumerical(gradBiasActual, baseB, bias -> {
      layer.b = bias;
      return scalarLoss(layer.forward(x)).add(layer.reg_loss(true));
    });
    layer.b = baseB;
    assertCloseToNumerical(gradInputActual, x, inp -> scalarLoss(layer.forward(inp)));
  }

  @Test
  void testBiasedConvolutionLayerBatch() {
    RandomGenerator rng = new Random(99);
    int kernelSize = 3;
    int d_in = 2;
    int d_out = 3;
    int batchSize = 2;
    int length = 6;
    BiasedConvolution1DLayer layer = new BiasedConvolution1DLayer(kernelSize, d_in, d_out);
    layer.netRegularization = new L2Regularization(RealScalar.of(0.01));
    layer.initialize(rng);
    layer.b = RandomVariate.of(NormalDistribution.standard(), rng, d_out);
    Tensor X = RandomVariate.of(NormalDistribution.standard(), rng, batchSize, length, d_in);
    Tensor Y = layer.forwardBatch(X);
    Tensor gradOutput = Y.maps(s -> s.multiply(RealScalar.TWO));
    Tensor gradInputActual = layer.backBatch(gradOutput);
    Tensor grads = layer.gradient(true);
    Tensor gradWeightActual = grads.get(0);
    Tensor gradBiasActual = grads.get(1);
    Tensor baseW = layer.W.copy();
    Tensor baseB = layer.b.copy();
    assertCloseToNumerical(gradWeightActual, baseW, w -> {
      layer.W = w;
      return scalarLoss(layer.forwardBatch(X)).add(layer.reg_loss(true));
    });
    layer.W = baseW;
    assertCloseToNumerical(gradBiasActual, baseB, bias -> {
      layer.b = bias;
      return scalarLoss(layer.forwardBatch(X)).add(layer.reg_loss(true));
    });
    layer.b = baseB;
    assertCloseToNumerical(gradInputActual, X, inp -> scalarLoss(layer.forwardBatch(inp)));
  }
}
