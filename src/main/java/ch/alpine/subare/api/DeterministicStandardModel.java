// code by jph
package ch.alpine.subare.api;

import java.util.List;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;

/** applicable for models that have deterministic move and reward */
public abstract class DeterministicStandardModel implements ActionValueInterface, DiscreteModel {
  @Override
  public final List<SaResult> saResults(Tensor state, Tensor action) {
    StepRecord saSample = sample(state, action);
    return List.of(new SaResult( //
        saSample.reward(), // deterministic reward
        saSample.nextState(), //
        RealScalar.ONE));
  }
}
