// code by jph
package ch.alpine.subnet.opt;

import java.io.Serializable;
import java.util.function.Function;

import ch.alpine.subnet.lay.NetLayer;

public interface NetOptimizerFactory extends Function<NetLayer, NetOptimizer>, Serializable {
}
