// code by jph
package ch.alpine.subare.api;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import ch.alpine.subare.val.VsInterface;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Throw;
import ch.alpine.tensor.chq.AffineVectorQ;
import ch.alpine.tensor.chq.DeterminateScalarQ;
import ch.alpine.tensor.mat.Tolerance;
import ch.alpine.tensor.sca.N;

public record AviUtil(ActionValueInterface actionValueInterface) {
  /** @param state
   * @param action
   * @param next
   * @return probability to reach next as a result of taking action in given state */
  public Scalar transitionProbability(Tensor state, Tensor action, Tensor next) {
    return actionValueInterface.saResults(state, action).stream() //
        .filter(sar -> sar.nextState().equals(next)) //
        .map(SaResult::probability) //
        .reduce(Scalar::add) //
        .orElse(RealScalar.ZERO);
  }

  public Map<Tensor, Scalar> transitionProbabilities(Tensor state, Tensor action) {
    Map<Tensor, Scalar> map = new HashMap<>();
    for (SaResult saResult : actionValueInterface.saResults(state, action))
      map.merge(saResult.nextState(), saResult.probability(), Scalar::add);
    return map;
  }

  /** function implements the formula
   * Sum_{s', r} p(s', r | s, a) * [r + gamma * v_*(s')]
   * 
   * general term in bellman equation:
   * Sum_{s', r} p(s', r | s, a) * (r + gamma * v_pi(s'))
   * 
   * where
   * v_*(s) == max_a q_*(s, a)
   * 
   * general term in bellman equation:
   * Sum_{s', r} p(s', r | s, a) * (r + gamma * v_pi(s'))
   * for deterministic move and reward the formula simplifies to
   * 1 * (r + gamma * v_pi(s'))
   * 
   * @param state
   * @param action
   * @param gvalues value function already discounted by gamma
   * @return expected return for the best action for that state */
  public Scalar qsa(Tensor state, Tensor action, VsInterface gvalues) {
    List<SaResult> list = actionValueInterface.saResults(state, action);
    Map<Tensor, Scalar> gQn = new HashMap<>();
    for (Tensor next : list.stream().map(SaResult::nextState).distinct().toList()) {
      Scalar value = gvalues.value(next);
      if (DeterminateScalarQ.of(value))
        gQn.put(next, value);
    }
    Tensor weights = Tensor.of(list.stream().map(SaResult::probability), list.size());
    AffineVectorQ.INSTANCE.require(weights);
    Tensor sequence = Tensor.of(list.stream() //
        .map(saResult -> {
          Scalar value = saResult.expectedReward();
          Scalar max_gamma = gQn.get(saResult.nextState());
          return Objects.isNull(max_gamma) //
              ? value
              : value.add(max_gamma);
        }), list.size());
    return (Scalar) weights.dot(sequence);
  }

  // test that probabilities add up to 1
  public void assertConsistent(Tensor keys) {
    keys.stream().parallel() //
        .forEach(pair -> _isConsistent(pair.get(0), pair.get(1)));
  }

  private void _isConsistent(Tensor state, Tensor action) {
    List<SaResult> list = actionValueInterface.saResults(state, action);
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
