// code by jph
package ch.alpine.subare.mc;

import java.util.Queue;

import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.epi.EpisodeInterface;
import ch.alpine.subare.pol.Policies;
import ch.alpine.subare.pol.Policy;
import ch.alpine.tensor.Tensor;

/** useful to generate a trajectory/episode that is result of taking
 * actions according to a given policy from a given start state */
public final class MonteCarloEpisode implements EpisodeInterface {
  private final Policy policy;
  private final Queue<Tensor> openingActions;
  private StepRecord stepRecord;

  /** @param discreteModel
   * @param policy
   * @param state start of episode
   * @param openingActions */
  public MonteCarloEpisode(Policy policy, Tensor state, Queue<Tensor> openingActions) {
    this.policy = policy;
    this.openingActions = openingActions;
    this.stepRecord = new StepRecord(null, null, null, state, false);
  }

  @Override // from EpisodeInterface
  public StepRecord step() {
    Tensor action = openingActions.isEmpty() //
        ? Policies.sample(policy, stepRecord.nextState())
        : openingActions.poll();
    return stepRecord = policy.discreteModel().sample(stepRecord.nextState(), action);
  }

  @Override // from EpisodeInterface
  public boolean hasNext() {
    return !stepRecord.isTerminal();
  }
}
