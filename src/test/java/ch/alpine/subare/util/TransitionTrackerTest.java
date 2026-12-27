// code by jph
package ch.alpine.subare.util;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.HashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;

import ch.alpine.subare.api.StepRecord;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;

class TransitionTrackerTest {
  @Test
  void testSimple() {
    Map<Integer, Integer> map = new HashMap<>();
    map.merge(10, 101, Integer::sum);
    map.merge(10, 1, Integer::sum);
    map.merge(10, 1, Integer::sum);
    assertEquals(map.get(10).intValue(), 103);
  }

  @Test
  void testTracker() {
    TransitionTracker transitionTracker = new TransitionTracker();
    transitionTracker.digest(new StepRecord( //
        RealScalar.ZERO, RealScalar.ZERO, RealScalar.ONE, RealScalar.ZERO, false));
    transitionTracker.digest(new StepRecord( //
        RealScalar.ZERO, RealScalar.ZERO, RealScalar.of(9), RealScalar.ZERO, false));
    Scalar expectedReward = transitionTracker.expectedReward(RealScalar.ZERO);
    assertEquals(expectedReward, RealScalar.of(5));
  }
}
