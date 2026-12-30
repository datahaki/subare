// code by jph
package ch.alpine.subare.api;

import java.io.Serializable;

import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;

/** record provides the four entries (s, a, r, s') as well as whether s' is terminal
 * 
 * @param prevState previous state
 * @param action that was taken to reach next state
 * @param reward
 * @param nextState
 * @param isTerminal */
public record StepRecord( //
    Tensor prevState, //
    Tensor action, //
    Scalar reward, //
    Tensor nextState, //
    boolean isTerminal) implements Serializable {
}
