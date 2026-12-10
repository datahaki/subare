// code by jph
package ch.alpine.subnet.lay;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;
import java.util.random.RandomGenerator;
import java.util.random.RandomGeneratorFactory;

import org.junit.jupiter.api.Test;

import ch.alpine.subnet.awi.MaxPooling1D;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.alg.Flatten;
import ch.alpine.tensor.mat.DiagonalMatrix;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.UniformDistribution;
import ch.alpine.tensor.red.Total;
import ch.alpine.tensor.sca.Chop;

class MaxPooling1DTest {
  @Test
  void test() {
    MaxPooling1D maxPooling1D = MaxPooling1D.of(3);
    Tensor y = maxPooling1D.forward(Tensors.vector(1, 4, -1));
    assertEquals(y, Tensors.vector(4));
    Tensor back = maxPooling1D.back(y);
    assertEquals(back, Tensors.vector(0, 4, 0));
  }

  @Test
  void testM() {
    MaxPooling1D maxPooling1D = MaxPooling1D.of(3);
    Tensor x = DiagonalMatrix.of(3, 2, 1);
    Tensor xP = x.copy();
    xP.set(Rational.HALF, 0, 1);
    Tensor y = maxPooling1D.forward(xP);
    // IO.println(y);
    // assertEquals(y, Tensors.vector(4));
    Tensor back = maxPooling1D.back(y);
    // IO.println(back);
    assertEquals(back, x);
  }

  private static final Scalar EPS = RealScalar.of(1e-6);
  //
  // private static Tensor batchLoss(MaxPooling1D layer, Tensor X) {
  // return Total.of(layer.forwardBatch(X));
  // }

  private static Scalar batchLoss(MaxPooling1D layer, Tensor X) {
    return (Scalar) Total.of(Flatten.of(layer.forwardBatch(X)));
  }

  private static Tensor numericalGradBatch(MaxPooling1D layer, Tensor X) {
    Tensor grad = Array.same(RealScalar.of(0.0), Dimensions.of(X));
    Scalar twoEps = RealScalar.of(2.0).multiply(EPS);
    for (int b = 0; b < X.length(); b++) {
      for (int t = 0; t < X.get(b).length(); t++) {
        for (int c = 0; c < X.get(b).get(t).length(); c++) {
          Tensor xp = X.copy();
          Tensor xm = X.copy();
          xp.set(s -> s.add(EPS), b, t, c);
          xm.set(s -> s.subtract(EPS), b, t, c);
          Tensor diff = batchLoss(layer, xp).subtract(batchLoss(layer, xm));
          grad.set(diff.divide(twoEps), b, t, c);
        }
      }
    }
    return grad;
  }

  @Test
  void testForwardAndBack1DWithTies() {
    MaxPooling1D layer = MaxPooling1D.of(2, 2, 0);
    Tensor x = Tensors.vector(5, 5, 3, 7);
    assertEquals(layer.forward(x), Tensors.vector(5, 7));
    assertEquals(layer.back(Tensors.vector(2, 4)), Tensors.vector(2, 0, 0, 4));
  }

  @Test
  void testForwardAndBackWithPadding() {
    MaxPooling1D layer = MaxPooling1D.of(3, 1, 1);
    Tensor x = Tensors.vector(-2, 4, 1);
    assertEquals(layer.forward(x), Tensors.vector(4, 4, 4));
    assertEquals(layer.back(Tensors.vector(1, 2, 3)), Tensors.vector(0, 6, 0));
  }

  @Test
  void testForwardBatchAndBackBatchChannels() {
    MaxPooling1D layer = MaxPooling1D.of(2, 1, 0);
    Tensor s0 = Tensors.fromString("{{1, 6}, {4, 2}, {3, 5}}");
    Tensor s1 = Tensors.fromString("{{8, 1}, {2, 7}, {5, 3}}");
    Tensor batch = Tensors.of(s0, s1);
    Tensor outBatch = layer.forwardBatch(batch);
    assertEquals(outBatch.get(0), Tensors.fromString("{{4, 6}, {4, 5}}"));
    assertEquals(outBatch.get(1), Tensors.fromString("{{8, 7}, {5, 7}}"));
    Tensor gradOutBatch = Tensors.fromString("{{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}}");
    Tensor gradInBatch = layer.backBatch(gradOutBatch);
    assertEquals(gradInBatch.get(0), Tensors.fromString("{{0, 2}, {4, 0}, {0, 4}}"));
    assertEquals(gradInBatch.get(1), Tensors.fromString("{{5, 0}, {0, 14}, {7, 0}}"));
  }

  @Test
  void testFiniteDifferenceBatchGradients() {
    RandomGenerator rng = RandomGeneratorFactory.of("L64X256MixRandom").create(42L);
    Distribution dist = UniformDistribution.of(-2.0, 2.0);
    MaxPooling1D layer = MaxPooling1D.of(2, 1, 1);
    Tensor X = RandomVariate.of(dist, rng, 3, 5, 2);
    Tensor Y = layer.forwardBatch(X);
    Tensor gradOut = Array.same(RealScalar.ONE, Dimensions.of(Y));
    Tensor analyticGrad = layer.backBatch(gradOut);
    Tensor numGrad = numericalGradBatch(layer, X);
    layer.forwardBatch(X);
    List<Integer> expect = List.of(3, 5, 2);
    assertEquals(Dimensions.of(analyticGrad), expect);
    assertEquals(Dimensions.of(numGrad), expect);
    Chop._04.requireClose(analyticGrad, numGrad);
  }
}
