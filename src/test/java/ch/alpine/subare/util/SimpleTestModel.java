// code by jph
package ch.alpine.subare.util;

import java.util.List;

import ch.alpine.subare.api.ActionValueInterface;
import ch.alpine.subare.api.MonteCarloInterface;
import ch.alpine.subare.api.SaResult;
import ch.alpine.subare.api.StandardModel;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.num.Boole;

/** states = 0 1 2 with start = 0 and terminal = 2
 * 
 * only single action is possible */
// DO NOT MODIFY THIS IMPLEMENTATION
// MODIFY AND ADAPT A COPY IF NEEDED
public enum SimpleTestModel implements MonteCarloInterface, StandardModel, ActionValueInterface {
  INSTANCE;

  private static final Scalar TWO = RealScalar.of(2);

  @Override // from DiscreteModel
  public Tensor states() {
    return Range.of(0, 3);
  }

  @Override // from DiscreteModel
  public Tensor actions(Tensor state) {
    return Tensors.of(Boole.of(!isTerminal(state)));
  }

  @Override // from DiscreteModel
  public Scalar gamma() {
    return RealScalar.ONE;
  }
  // ---

  @Override
  public List<SaResult> saResults(Tensor state, Tensor action) {
    return List.of(new SaResult( //
        TWO.subtract(state), //
        state.add(action), //
        RealScalar.ONE));
  }

  @Override
  public StepRecord sample(Tensor state, Tensor action) {
    Tensor next = state.add(action);
    return new StepRecord(state, action, TWO.subtract(state), next, isTerminal(next));
  }

  private static boolean isTerminal(Tensor state) {
    return state.equals(TWO);
  }

  @Override // from MonteCarloInterface
  public Tensor startStates() {
    return Tensors.of(RealScalar.ZERO);
  }
}
