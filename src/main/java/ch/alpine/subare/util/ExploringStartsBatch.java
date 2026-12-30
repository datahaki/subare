// code by jph
package ch.alpine.subare.util;

import java.util.ArrayDeque;
import java.util.Collections;
import java.util.List;
import java.util.Queue;
import java.util.stream.Collectors;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.epi.EpisodeInterface;
import ch.alpine.subare.math.Index;
import ch.alpine.subare.mc.MonteCarloEpisode;
import ch.alpine.subare.pol.Policy;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Throw;

class ExploringStartsBatch {
  private final DiscreteModel discreteModel;
  /** list contains all starting start-action pairs, shuffled randomly */
  private final List<Tensor> list;
  private int index = 0;

  ExploringStartsBatch(DiscreteModel discreteModel) {
    this.discreteModel = discreteModel;
    Index index = DiscreteUtils.build(discreteModel, discreteModel.startStates());
    list = index.keys().stream().collect(Collectors.toList());
    Collections.shuffle(list);
  }

  /** @return true if call to nextEpisode is valid */
  public boolean hasNext() {
    return index < list.size();
  }

  /** @param policy
   * @return
   * @throws Exception if hasNext() == false */
  public EpisodeInterface nextEpisode(Policy policy) {
    Throw.unless(discreteModel == policy.discreteModel());
    Tensor key = list.get(index);
    Tensor state = key.get(0); // first state
    Tensor action = key.get(1); // first action
    // if (discreteModel.isTerminal(state)) // consistency check
    // throw new IllegalStateException();
    Queue<Tensor> queue = new ArrayDeque<>();
    queue.add(action);
    ++index;
    return new MonteCarloEpisode(policy, state, queue);
  }
}
