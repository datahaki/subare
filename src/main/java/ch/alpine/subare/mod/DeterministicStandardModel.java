// code by jph
package ch.alpine.subare.mod;

import java.util.List;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;

/** applicable for models that have deterministic move and reward */
public abstract class DeterministicStandardModel implements StandardModel, SampleModel {
  @Override
  public final List<SaResult> saResult(Tensor state, Tensor action) {
    Tensor next = move(state, action);
    return List.of(new SaResult( //
        reward(state, action, next), // deterministic reward
        next, //
        RealScalar.ONE));
  }
}
