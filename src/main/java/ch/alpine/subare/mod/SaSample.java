// code by jph
package ch.alpine.subare.mod;

import java.io.Serializable;

import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;

public record SaSample(Scalar reward, Tensor next, boolean isTerminal) implements Serializable {
}
