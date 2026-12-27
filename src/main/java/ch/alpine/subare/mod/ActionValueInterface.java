// code by jph
package ch.alpine.subare.mod;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import ch.alpine.subare.val.VsInterface;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.chq.AffineVectorQ;
import ch.alpine.tensor.chq.DeterminateScalarQ;

public interface ActionValueInterface {
  List<SaResult> saResult(Tensor state, Tensor action);

  /** @param state
   * @param action
   * @return all states that are a possible result of taking action in given state */
  Tensor transitions(Tensor state, Tensor action);

  /** @param state
   * @param action
   * @param next
   * @return probability to reach next as a result of taking action in given state */
  default Scalar transitionProbability(Tensor state, Tensor action, Tensor next) {
    return saResult(state, action).stream() //
        .filter(sar -> sar.next().equals(next)) //
        .map(SaResult::probability) //
        .reduce(Scalar::add) //
        .orElse(RealScalar.ZERO);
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
  default Scalar qsa(Tensor state, Tensor action, VsInterface gvalues) {
    List<SaResult> list = saResult(state, action);
    Map<Tensor, Scalar> gQn = new HashMap<>();
    for (Tensor next : list.stream().map(SaResult::next).distinct().toList()) {
      Scalar value = gvalues.value(next);
      if (DeterminateScalarQ.of(value))
        gQn.put(next, value);
    }
    Tensor weights = Tensor.of(list.stream().map(SaResult::probability), list.size());
    AffineVectorQ.INSTANCE.require(weights);
    Tensor sequence = Tensor.of(list.stream() //
        .map(saResult -> {
          Scalar value = saResult.expectedReward();
          Scalar max_gamma = gQn.get(saResult.next());
          return Objects.isNull(max_gamma) //
              ? value
              : value.add(max_gamma);
        }), list.size());
    return (Scalar) weights.dot(sequence);
  }
}
