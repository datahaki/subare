// code by jph
package ch.alpine.subnet.opt;

import java.util.Objects;

import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.io.MathematicaFormat;

class MomentumOptimizer extends AbstractNetOptimizer {
  private class Updater implements Runnable {
    private final NetOptimizable netOptimizable;
    Tensor v = null;

    public Updater(NetOptimizable netOptimizable) {
      this.netOptimizable = netOptimizable;
    }

    @Override
    public void run() {
      Tensor g = netOptimizable.gradient(weightDecay);
      v = Objects.isNull(v) ? g : v.multiply(beta).add(g);
      netOptimizable.step(v, weightDecay, eta());
    }
  }

  private final Scalar beta;

  public MomentumOptimizer(NetLayer netLayer, boolean weightDecay, Scalar eta, Scalar beta) {
    super(netLayer, weightDecay, eta);
    this.beta = beta;
  }

  @Override
  Runnable create(NetOptimizable netOptimizable) {
    return new Updater(netOptimizable);
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("MomentumOptimizer", eta(), beta);
  }
}
