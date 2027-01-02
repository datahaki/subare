// code by jph
package ch.alpine.subare.val;

import java.util.HashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.api.ScalarBinaryOperator;
import ch.alpine.tensor.api.ScalarUnaryOperator;
import ch.alpine.tensor.red.FirstPosition;

public class DiscreteModelFunc {
  private final Map<Tensor, Tensor> map = new HashMap<>();
  private final DiscreteModel discreteModel;
  private final Scalar fallback;

  /** @param discreteModel
   * @param fallback */
  public DiscreteModelFunc(DiscreteModel discreteModel, Scalar fallback) {
    this.discreteModel = discreteModel;
    this.fallback = fallback;
  }

  /** Careful:
   * function does not check if state is a valid member of the discreteModel
   * 
   * @param state
   * @return */
  public Tensor get(Tensor state) {
    return _get(state).copy();
  }

  private Tensor _get(Tensor state) {
    Tensor values = map.get(state);
    return Objects.isNull(values) //
        ? computeIfAbsent(state, discreteModel.actions(state))
        : values;
  }

  public Optional<Scalar> reduce(Tensor state, ScalarBinaryOperator reduce) {
    return _get(state).stream() //
        .map(Scalar.class::cast) //
        .reduce(reduce);
  }

  public Scalar Get(Tensor state, Tensor action) {
    Tensor actions = discreteModel.actions(state);
    Tensor values = computeIfAbsent(state, actions);
    int index = FirstPosition.of(actions, action).orElseThrow();
    return values.Get(index);
  }

  /** @param state
   * @param action
   * @param suo for instance RealScalar.ONE::add for counting
   * @return */
  public Scalar merge(Tensor state, Tensor action, ScalarUnaryOperator suo) {
    Tensor actions = discreteModel.actions(state);
    Tensor values = computeIfAbsent(state, actions);
    int index = FirstPosition.of(actions, action).orElseThrow();
    values.set(suo, index);
    return values.Get(index);
  }

  private Tensor computeIfAbsent(Tensor state, Tensor actions) {
    return map.computeIfAbsent(state, _ -> Array.same(fallback, actions.length()));
  }
}
