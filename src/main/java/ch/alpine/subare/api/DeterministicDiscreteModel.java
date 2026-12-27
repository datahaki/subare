// code by jph
package ch.alpine.subare.api;

import java.util.List;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;

/** applicable for models that have deterministic move and reward */
public abstract class DeterministicDiscreteModel implements DiscreteModel, ActionValueInterface {
  @Override
  public final List<SaResult> saResults(Tensor state, Tensor action) {
    StepRecord stepRecord = sample(state, action);
    return List.of(new SaResult( //
        stepRecord.reward(), // deterministic reward
        stepRecord.nextState(), //
        RealScalar.ONE));
  }
}
