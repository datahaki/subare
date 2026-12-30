// code by jph
package ch.alpine.subare.util;

import java.util.ArrayList;
import java.util.Deque;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.SaResult;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.epi.EpisodeDigest;
import ch.alpine.subare.epi.EpisodeInterface;
import ch.alpine.subare.pol.DequeDigest;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.num.Boole;

/** class digests (s, a, r, s') and maintains a statistic to estimate
 * 
 * 1) (s, a) -> E[r]
 * 2) (s, a) -> union of move(s, a) == all possible states that can follow (s, a)
 * 3) (s, a) -> p(s'|s, a)
 * 
 * the three (estimated) functions constitute {@link DiscreteModel}
 * 
 * (s, a, r, s') originate from episodes, or single step trials */
public class ActionValueStatistics implements DequeDigest, EpisodeDigest {
  private final Map<Tensor, TransitionTracker> transitionTrackers = new HashMap<>();
  private final DiscreteModel discreteModel;

  public ActionValueStatistics(DiscreteModel discreteModel) {
    this.discreteModel = discreteModel;
  }

  @Override
  public void digest(StepRecord stepRecord) {
    transitionTrackers.computeIfAbsent(StateAction.key(stepRecord), _ -> new TransitionTracker()).digest(stepRecord);
  }

  @Override
  public void digest(Deque<StepRecord> deque) {
    digest(deque.getFirst()); // only track first
  }

  @Override
  public void digest(EpisodeInterface episodeInterface) {
    StepRecord stepRecord = null;
    while (episodeInterface.hasNext()) {
      stepRecord = episodeInterface.step();
      digest(stepRecord);
    }
    Objects.requireNonNull(stepRecord); // episode start should not be terminal
  }

  /** @return true, if all states from model have been digested at least once
   * otherwise false */
  public boolean isComplete() {
    return coverage().equals(RealScalar.ONE);
  }

  /** @return ratio of (state, action) pairs visited vs total */
  public Scalar coverage() {
    int num = 0;
    int den = 0;
    for (Tensor state : discreteModel.allStates())
      for (Tensor action : discreteModel.actions(state)) {
        Tensor key = StateAction.key(state, action);
        num += Boole.intValue(transitionTrackers.containsKey(key));
        ++den;
      }
    return Rational.of(num, den);
  }

  // ---
  public List<SaResult> saResults(Tensor state, Tensor action) {
    List<SaResult> list = new ArrayList<>();
    Tensor key = StateAction.key(state, action);
    for (Tensor next : _transitions(state, action)) {
      list.add(new SaResult( //
          transitionTrackers.get(key).expectedReward(next), //
          next, //
          _transitionProbability(state, action, next)));
    }
    return list;
  }

  public Tensor _transitions(Tensor state, Tensor action) {
    Tensor key = StateAction.key(state, action);
    return transitionTrackers.get(key).transitions();
  }

  public Scalar _transitionProbability(Tensor state, Tensor action, Tensor next) {
    Tensor key = StateAction.key(state, action);
    return transitionTrackers.get(key).transitionProbability(next);
  }
}
