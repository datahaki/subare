// code by jph
package ch.alpine.subare.util;

import java.util.LinkedHashMap;
import java.util.Map;

import ch.alpine.extern.Integers;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.pol.StepDigest;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.red.MeanSummaryStatistics;

/** tracks rewards and statistics of next states for a fixed (state, action) pair
 * 
 * utility class for {@link ActionValueStatistics} */
class TransitionTracker implements StepDigest {
  private final Map<Tensor, MeanSummaryStatistics> map = new LinkedHashMap<>();
  private int total = 0;

  @Override
  public void digest(StepRecord stepRecord) {
    // it is imperative that state0 and action do not change per transition tracker, maybe check this!?
    // Tensor state0 = stepRecord.prevState();
    // Tensor action = stepRecord.action();
    Scalar reward = stepRecord.reward();
    Tensor next = stepRecord.nextState();
    // ---
    map.computeIfAbsent(next, _ -> new MeanSummaryStatistics()).accept(reward);
    ++total;
  }

  public Scalar expectedReward(Tensor next) {
    return map.get(next).getMeanScalar();
  }

  public Tensor transitions() {
    return TensorMap.id(map.keySet());
  }

  public Scalar transitionProbability(Tensor next) {
    Integers.requirePositive(total);
    if (map.containsKey(next))
      return map.get(next).getCount().divide(RealScalar.of(total));
    return RealScalar.ZERO;
  }
}
