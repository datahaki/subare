// code by jph
package ch.alpine.subare.val;

import java.io.Serializable;
import java.util.stream.Stream;

import ch.alpine.extern.Integers;
import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.math.Index;
import ch.alpine.subare.util.DiscreteUtils;
import ch.alpine.subare.util.StateAction;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.itp.LinearBinaryAverage;
import ch.alpine.tensor.red.Max;
import ch.alpine.tensor.red.Min;

public class DiscreteQsa implements QsaInterface, DiscreteValueFunction, Serializable {
  /** @param discreteModel
   * @return qsa with q(s, a) == 0 for all state-action pairs */
  public static DiscreteQsa build(DiscreteModel discreteModel) {
    Index index = buildIndex(discreteModel);
    return new DiscreteQsa(index, Array.zeros(index.size()));
  }

  public static DiscreteQsa build(DiscreteModel discreteModel, Scalar init) {
    Index index = buildIndex(discreteModel);
    return new DiscreteQsa(index, Array.same(init, index.size()));
  }

  /** collects all possible state-action pairs that can be built with {@code states}
   * 
   * @param discreteModel
   * @param states
   * @return index for state-action */
  private static Index buildIndex(DiscreteModel discreteModel) {
    return Index.build(Tensor.of(DiscreteUtils.keys(discreteModel, discreteModel.allStates())));
  }

  // ---
  private final Index index;
  private final Tensor values;

  private DiscreteQsa(Index index, Tensor values) {
    Integers.requireEquals(index.size(), values.length());
    this.index = index;
    this.values = values;
  }

  @Override // from QsaInterface
  public Scalar value(Tensor state, Tensor action) {
    return values.Get(index.of(StateAction.key(state, action)));
  }

  @Override // from QsaInterface
  public void assign(Tensor state, Tensor action, Scalar value) {
    values.set(value, index.of(StateAction.key(state, action)));
  }

  @Override // from QsaInterface
  public void blend(Tensor state, Tensor action, Scalar value, Scalar alpha) {
    Tensor key = StateAction.key(state, action);
    if (!index.containsKey(key))
      System.err.println("unknown: " + key);
    int i = index.of(key);
    // IO.println(myI);
    // if (Objects.isNull(myI))
    // System.err.println("unknown "+key);
    // the function has to permits "Infinity", or NaN as initial qsa value
    // and return value for alpha == 1
    values.set(v_old -> LinearBinaryAverage.INSTANCE.split(v_old, value, alpha), i);
  }

  @Override // from QsaInterface
  public DiscreteQsa copy() {
    return new DiscreteQsa(index, values.copy());
  }

  // ---
  @Override // from DiscreteValueFunction
  public Tensor keys() {
    return index.keys();
  }

  @Override // from DiscreteValueFunction
  public Tensor values() {
    return values.unmodifiable();
  }

  @Override // from DiscreteValueFunction
  public DiscreteQsa create(Stream<? extends Tensor> stream) {
    return new DiscreteQsa(index, Tensor.of(stream, index.size()));
  }

  // ---
  // TODO strictly speaking, the presence of these functions here is not requires
  public Scalar getMin() {
    return (Scalar) Min.of(values);
  }

  public Scalar getMax() {
    return (Scalar) Max.of(values);
  }

  public int size() {
    return index.size();
  }
}
