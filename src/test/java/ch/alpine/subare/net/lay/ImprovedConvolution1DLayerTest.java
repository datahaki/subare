// code by gemini
package ch.alpine.subare.net.lay;

import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Random;
import java.util.function.UnaryOperator;
import java.util.random.RandomGenerator;

import org.junit.jupiter.api.Test;

import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.alg.Flatten;
import ch.alpine.tensor.jet.Jet;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.sca.Chop;

class ImprovedConvolution1DLayerTest {
  private static Scalar loss(Tensor y) {
    return Flatten.scalars(y).map(s -> s.multiply(s)).reduce(Scalar::add).orElse(RealScalar.ZERO).multiply(Rational.of(1, 2));
  }

  private static int[] coords(int flatIdx, List<Integer> dims) {
    int[] result = new int[dims.size()];
    int rem = flatIdx;
    for (int d = dims.size() - 1; d >= 0; --d) {
      int size = dims.get(d);
      result[d] = rem % size;
      rem /= size;
    }
    return result;
  }

  private static Tensor jetGrad(Tensor target, UnaryOperator<Tensor> evalLoss) {
    List<Integer> dims = Dimensions.of(target);
    int total = dims.stream().reduce(1, Math::multiplyExact);
    Tensor grad = ConstantArray.of(RealScalar.ZERO, dims).copy();
    for (int idx = 0; idx < total; ++idx) {
      int[] pos = coords(idx, dims);
      Tensor perturbed = target.copy();
      perturbed.set(Jet.identity((Scalar) target.get(pos), 2), pos);
      Jet jetLoss = (Jet) evalLoss.apply(perturbed);
      grad.set(jetLoss.derivative(1), pos);
    }
    return grad;
  }

  @Test
  void testSimple() {
    ImprovedConvolution1DLayer layer = new ImprovedConvolution1DLayer(3, 1, 1);
    layer.initialize(new Random(42));
    // layer.forward(Tensors.of(Tensors.of(Tensors.vector(1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1))));
  }

  @Test
  void testSingleGradientsWithJet() {
    RandomGenerator rng = new Random(42);
    ImprovedConvolution1DLayer layer = new ImprovedConvolution1DLayer(3, 2, 4);
    layer.initialize(rng);
    Tensor savedW = layer.W.copy();
    Tensor x = RandomVariate.of(NormalDistribution.standard(), rng, 6, 2);
    Tensor y = layer.forward(x);
    Tensor actualGx = layer.back(y);
    Tensor actualGw = layer.gradient(true);
    Tensor expectedGx = jetGrad(x, input -> loss(layer.forward(input)));
    Tensor expectedGw = jetGrad(savedW, weights -> {
      layer.W = weights;
      return loss(layer.forward(x));
    });
    layer.W = savedW;
    assertTrue(Chop._10.allZero(actualGx.subtract(expectedGx)));
    Chop._03.requireClose(actualGw, expectedGw);
  }

  @Test
  void testBatchGradientsWithJet() {
    RandomGenerator rng = new Random(99);
    ImprovedConvolution1DLayer layer = new ImprovedConvolution1DLayer(2, 3, 2);
    layer.initialize(rng);
    Tensor savedW = layer.W.copy();
    Tensor X = RandomVariate.of(NormalDistribution.standard(), rng, 4, 5, 3);
    Tensor Y = layer.forwardBatch(X);
    Tensor actualGx = layer.backBatch(Y);
    Tensor actualGw = layer.gradient(true);
    Tensor expectedGx = jetGrad(X, batch -> loss(layer.forwardBatch(batch)));
    Tensor expectedGw = jetGrad(savedW, weights -> {
      layer.W = weights;
      return loss(layer.forwardBatch(X));
    });
    layer.W = savedW;
    assertTrue(Chop._10.allZero(actualGx.subtract(expectedGx)));
    Chop._01.requireClose(actualGw, expectedGw);
  }
}
