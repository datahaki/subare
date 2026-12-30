package ch.alpine.subare.alg;

import java.util.List;

import ch.alpine.subare.api.ActionValueInterface;
import ch.alpine.subare.api.SaResult;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Throw;
import ch.alpine.tensor.mat.Tolerance;
import ch.alpine.tensor.sca.N;

enum StaticHelper {
  ;
  // test that probabilities add up to 1
  public static void assertConsistent(ActionValueInterface avi, Tensor keys) {
    keys.stream().parallel() //
        .forEach(pair -> _isConsistent(avi, pair.get(0), pair.get(1)));
  }

  private static void _isConsistent(ActionValueInterface avi, Tensor state, Tensor action) {
    List<SaResult> list = avi.saResults(state, action);
    Scalar norm = list.stream().map(sar -> sar.probability()).reduce(Scalar::add).orElseThrow();
    // Scalar norm = actionValueInterface.transitions(state, action).stream() //
    // .map(next -> transitionProbability(state, action, next)) //
    // .map(Sign::requirePositiveOrZero) //
    // .reduce(Scalar::add) //
    // .orElseThrow();
    if (!Tolerance.CHOP.isClose(N.DOUBLE.apply(norm), RealScalar.ONE)) {
      IO.println("state =" + state);
      IO.println("action=" + action);
      list.forEach(IO::println);
      throw new Throw(norm, state, action); // probabilities have to sum up to 1
    }
  }
}
