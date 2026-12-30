// code by jph
package ch.alpine.subare.alg;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.SaResult;
import ch.alpine.subare.val.VsInterface;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.chq.AffineVectorQ;
import ch.alpine.tensor.chq.DeterminateScalarQ;

public enum AviUtil {
  ;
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
  public static Scalar qsa(DiscreteModel discreteModel, Tensor state, Tensor action, VsInterface gvalues) {
    List<SaResult> list = discreteModel.saResults(state, action);
    Map<Tensor, Scalar> gQn = new HashMap<>();
    for (Tensor next : list.stream().map(SaResult::nextState).distinct().toList()) {
      Scalar value = gvalues.value(next);
      if (DeterminateScalarQ.of(value))
        gQn.put(next, value);
    }
    return dot(list, gQn);
  }

  static Scalar dot(List<SaResult> list, Map<Tensor, Scalar> gQn) {
    // TODO can be improved!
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
}
