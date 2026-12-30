// code by jph
package ch.alpine.subare.api;

import java.util.List;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;

/** applicable for models that have deterministic move and reward */
public abstract class DeterministicDiscreteModel implements DiscreteModel {
  @Override
  public final List<SaResult> saResults(Tensor state, Tensor action) {
    StepRecord stepRecord = sample(state, action);
    return List.of(new SaResult( //
        stepRecord.reward(), // deterministic reward
        stepRecord.nextState(), // equals to move(state, action)
        RealScalar.ONE));
  }

  /** @param state
   * @param action
   * @return new unique state as consequence of given state and action
   * @apiNote repeated calls with equal input produce equal output */
  public abstract Tensor move(Tensor state, Tensor action);
}
