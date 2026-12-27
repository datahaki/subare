// code by jph
package ch.alpine.subare.api;

import java.io.Serializable;

import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;

/** important:
 * 
 * @param expectedReward mean of reward distribution
 * @param nextState
 * @param probability */
public record SaResult(Scalar expectedReward, Tensor nextState, Scalar probability) implements Serializable {
}
