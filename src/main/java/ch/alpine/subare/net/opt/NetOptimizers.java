// code by jph
package ch.alpine.subare.net.opt;

import java.util.stream.DoubleStream;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;

public enum NetOptimizers {
  SIMPLE {
    @Override
    public NetOptimizerFactory with(Scalar eta, Scalar... scalars) {
      return netLayer -> new GradientDescentOptimizer(netLayer, eta);
    }
  },
  MOMENT {
    @Override
    public NetOptimizerFactory with(Scalar eta, Scalar... scalars) {
      return netLayer -> new MomentumOptimizer(netLayer, true, eta, scalars[0]);
    }
  },
  MOMENT_W {
    @Override
    public NetOptimizerFactory with(Scalar eta, Scalar... scalars) {
      return netLayer -> new MomentumOptimizer(netLayer, false, eta, scalars[0]);
    }
  },
  ADAM {
    @Override
    public NetOptimizerFactory with(Scalar eta, Scalar... scalars) {
      return netLayer -> new AdamOptimizer(netLayer, true, eta, scalars[0], scalars[1]);
    }
  },
  /** 0.003, 0.9, 0.99 */
  ADAM_W {
    @Override
    public NetOptimizerFactory with(Scalar eta, Scalar... scalars) {
      return netLayer -> new AdamOptimizer(netLayer, false, eta, scalars[0], scalars[1]);
    }
  };

  /** @param eta
   * @param scalars
   * @return */
  public abstract NetOptimizerFactory with(Scalar eta, Scalar... scalars);

  public final NetOptimizerFactory with(double eta, double... scalars) {
    return with(RealScalar.of(eta), DoubleStream.of(scalars).mapToObj(RealScalar::of).toArray(Scalar[]::new));
  }
}
