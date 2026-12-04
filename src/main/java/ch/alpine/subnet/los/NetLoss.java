// code by jph
package ch.alpine.subnet.los;

import java.io.Serializable;

import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;

public record NetLoss(Scalar loss, Tensor gradOutput) implements Serializable {
}
