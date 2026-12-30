// code by jph
package ch.alpine.subare.alg;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.SaResult;
import ch.alpine.subare.val.VsInterface;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.chq.DeterminateScalarQ;
import ch.alpine.tensor.io.TableBuilder;
import ch.alpine.tensor.qty.Quantity;

public abstract class BaseIteration {
  static final Scalar LIMIT = Quantity.of(3e9, "ns");
  // ---
  protected final DiscreteModel discreteModel;
  protected final Scalar gamma;

  public BaseIteration(DiscreteModel discreteModel) {
    this.discreteModel = discreteModel;
    this.gamma = discreteModel.gamma();
  }

  private final TableBuilder tableBuilder = new TableBuilder();
  private int iterations = 0;

  protected void appendRow(Scalar delta) {
    tableBuilder.appendRow(RealScalar.of(iterations), delta);
    ++iterations;
  }

  public final TableBuilder tableBuilder() {
    return tableBuilder;
  }

  public final int iterations() {
    return iterations;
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
    return list.stream() //
        .map(saResult -> {
          Scalar value = saResult.expectedReward();
          Scalar max_gamma = gQn.get(saResult.nextState());
          Scalar total = Objects.isNull(max_gamma) //
              ? value
              : value.add(max_gamma);
          return saResult.probability().multiply(total);
        }) //
        .reduce(Scalar::add) //
        .orElseThrow();
  }
}
