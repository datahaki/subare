// code by jph
package ch.alpine.subare.mod;

import java.util.List;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;

/** applicable for models that have deterministic move and reward */
public abstract class DeterministicStandardModel implements ActionValueInterface, DiscreteModel {
  @Override
  public final List<SaResult> saResult(Tensor state, Tensor action) {
    SaSample saSample = saSample(state, action);
    return List.of(new SaResult( //
        saSample.reward(), // deterministic reward
        saSample.next(), //
        RealScalar.ONE));
  }
}
