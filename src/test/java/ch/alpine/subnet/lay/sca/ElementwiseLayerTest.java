// code by jph
package ch.alpine.subnet.lay.sca;

import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.jet.Jet;
import ch.alpine.tensor.mat.Tolerance;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;

class ElementwiseLayerTest {
  static void check(NetLayer netLayer) {
    Tensor xx = RandomVariate.of(NormalDistribution.standard(), 2);
    Scalar y_bar = RandomVariate.of(NormalDistribution.standard());
    // ---
    Jet y = (Jet) netLayer.forward(Jet.of(xx));
    Scalar z = (Scalar) netLayer.back(y_bar);
    Scalar r1 = y.derivative(1).multiply(y_bar);
    Scalar r2 = z.multiply(xx.Get(1));
    if (r2 instanceof Jet js)
      r2 = js.derivative(0);
    Tolerance.CHOP.requireClose(r1, r2);
  }

  static void batch(NetLayer netLayer) {
    Tensor xx = RandomVariate.of(NormalDistribution.standard(), 2);
    Scalar y_bar = RandomVariate.of(NormalDistribution.standard());
    // ---
    Jet y = (Jet) netLayer.forwardBatch(Jet.of(xx));
    Scalar z = (Scalar) netLayer.backBatch(y_bar);
    Scalar r1 = y.derivative(1).multiply(y_bar);
    Scalar r2 = z.multiply(xx.Get(1));
    if (r2 instanceof Jet js)
      r2 = js.derivative(0);
    Tolerance.CHOP.requireClose(r1, r2);
  }
}
