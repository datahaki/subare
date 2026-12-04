// code by jph
package ch.alpine.subnet.mod;

import java.io.Serializable;

import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.los.LossFunction;

public record NetModel(NetLayer netLayer, LossFunction lossFunction) implements Serializable {
}
