// code by jph
package ch.alpine.subare.api;

import java.util.List;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.Throw;

/** applicable for models that have deterministic move.
 * 
 * the reward is either probabilistic or deterministic. */
public abstract class DeterministicDiscreteModel implements DiscreteModel {
  @Override
  public final List<SaResult> saResults(Tensor state, Tensor action) {
    Tensor next = move(state, action);
    Scalar expectedReward = expectedReward(state, action, next);
    return List.of(new SaResult(expectedReward, next, RealScalar.ONE));
  }

  @Override
  public final StepRecord sample(Tensor state, Tensor action) {
    Throw.unless(!isTerminal(state));
    Tensor next = move(state, action);
    return new StepRecord(state, action, sampleReward(state, action, next), next, isTerminal(next));
  }

  @Override
  public final Tensor actions(Tensor state) {
    return isTerminal(state) //
        ? Tensors.unmodifiableEmpty()
        : actionsOfNonTerminal(state);
  }

  /** @param state
   * @return */
  protected abstract Tensor actionsOfNonTerminal(Tensor state);

  /** @param state
   * @param action
   * @return new unique state as consequence of given state and action
   * @apiNote repeated calls with equal input produce equal output */
  protected abstract Tensor move(Tensor state, Tensor action);

  /** @param state
   * @param action
   * @param next
   * @return */
  protected abstract Scalar expectedReward(Tensor state, Tensor action, Tensor next);

  /** @param state
   * @param action
   * @param next
   * @return */
  protected abstract Scalar sampleReward(Tensor state, Tensor action, Tensor next);

  /** @param state
   * @return */
  protected abstract boolean isTerminal(Tensor state);
}
