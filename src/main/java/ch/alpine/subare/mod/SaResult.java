// code by jph
package ch.alpine.subare.mod;

import java.io.Serializable;

import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;

/** important:
 * 
 * @param expectedReward mean of reward distribution
 * @param next
 * @param probability */
public record SaResult(Scalar expectedReward, Tensor next, Scalar probability) implements Serializable {
}
