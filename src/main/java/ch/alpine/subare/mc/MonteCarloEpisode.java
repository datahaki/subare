// code by jph
package ch.alpine.subare.mc;

import java.util.Objects;
import java.util.Queue;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.epi.EpisodeInterface;
import ch.alpine.subare.pol.Policy;
import ch.alpine.subare.pol.PolicyWrap;
import ch.alpine.tensor.Tensor;

/** useful to generate a trajectory/episode that is result of taking
 * actions according to a given policy from a given start state */
public final class MonteCarloEpisode implements EpisodeInterface {
  private final DiscreteModel discreteModel;
  private final Policy policy;
  private StepRecord saSample;
  // TODO API ideally saSample and state are one too many
  private Tensor state;
  private final Queue<Tensor> openingActions;

  /** @param discreteModel
   * @param policy
   * @param state start of episode
   * @param openingActions */
  public MonteCarloEpisode(DiscreteModel discreteModel, Policy policy, //
      Tensor state, Queue<Tensor> openingActions) {
    this.discreteModel = discreteModel;
    this.policy = policy;
    this.state = state;
    this.openingActions = openingActions;
  }

  @Override // from EpisodeInterface
  public StepRecord step() {
    final Tensor action;
    if (openingActions.isEmpty()) {
      PolicyWrap policyWrap = new PolicyWrap(policy);
      action = policyWrap.next(state, discreteModel);
    } else {
      action = openingActions.poll();
    }
    // IO.println("MonteCarloEpisode="+prev);
    saSample = discreteModel.sample(state, action);
    state = saSample.nextState();
    return saSample;
  }

  @Override // from EpisodeInterface
  public boolean hasNext() {
    return Objects.isNull(saSample) || !saSample.isTerminal();
  }
}
