// code by jph
package ch.alpine.subare.mod;

import java.io.Serializable;

import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;

public record SaResult(Scalar expectedReward, Tensor next, Scalar probability) implements Serializable {
}
