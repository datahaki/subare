// code by jph
package ch.alpine.subnet.opt;

import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.io.MathematicaFormat;

/** simple gradient descent */
class GradientDescentOptimizer extends AbstractNetOptimizer {
  public GradientDescentOptimizer(NetLayer netLayer, Scalar eta) {
    super(netLayer, true, eta);
  }

  @Override
  Runnable create(NetOptimizable netOptimizable) {
    return () -> netOptimizable.step(netOptimizable.gradient(weightDecay), weightDecay, eta());
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("GradientDescentOptimizer", eta());
  }
}
